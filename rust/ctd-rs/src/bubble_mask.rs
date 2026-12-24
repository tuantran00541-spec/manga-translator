//! Native Rust kernel for `app/detector/bubble_mask.py::_derive_from_crop`.
//!
//! Replaces the per-seed `edges.copy()` + `cv2.floodFill` + `findContours` +
//! `morphologyEx` + `_interior_row_spans` + `_rows_from_spans` + `_exact_spans`
//! chain with a single zero-copy PyO3 call:
//!   - One reusable `visited: Vec<u32>` stamp array + BFS queue across all seeds
//!     (zero image copies, every pixel visited at most once).
//!   - Hole-filling, vertical 7x1 morphological close, 13x13 letter-union
//!     refill, 9x9/3x3 rim contrast, and 8-connected hole-area check all run on
//!     the tight flooded sub-box instead of the full crop.
//!   - Direct band-sweep `_rows_from_spans` and RLE `_exact_spans` in Rust.

#[cfg(feature = "python")]
use pyo3::buffer::PyBuffer;
#[cfg(feature = "python")]
use pyo3::prelude::*;

const MASK_ROWS: usize = 24;
const MASK_INSET_PX: i32 = 4;
const FLOOD_MIN_BOX_SHARE: f64 = 0.15;
const FLOOD_MAX_BOX_SHARE: f64 = 9.0;
const FLOOD_MAX_BOX_SHARE_SHORT: f64 = 24.0;
const SHORT_TEXT_MAX_BOX_AREA: f64 = 12_000.0;
const SHORT_TEXT_MAX_PAGE_SHARE: f64 = 0.18;
const SHORT_TEXT_MIN_FILL_RATIO: f64 = 0.45;
const SHORT_TEXT_MAX_ASPECT: f64 = 3.5;
const MIN_NONEMPTY_ROWS: usize = 20;
const MIN_FILL_RATIO: f64 = 0.25;

const FLOOD_RINGS: [i32; 6] = [1, 2, 3, 5, 8, 12];

#[inline]
fn flood_seed(edges: &[u8], cw: usize, ch: usize, sx: i32, sy: i32) -> Option<(usize, usize)> {
    let w = cw as i32;
    let h = ch as i32;
    if sx >= 0 && sx < w && sy >= 0 && sy < h && edges[(sy as usize) * cw + (sx as usize)] == 0 {
        return Some((sx as usize, sy as usize));
    }
    for &r in &FLOOD_RINGS {
        for dy in -r..=r {
            let y = sy + dy;
            if y < 0 || y >= h {
                continue;
            }
            let row = (y as usize) * cw;
            let ady = dy.abs();
            if ady == r {
                let x_lo = (sx - r).max(0);
                let x_hi = (sx + r).min(w - 1);
                for x in x_lo..=x_hi {
                    if edges[row + (x as usize)] == 0 {
                        return Some((x as usize, y as usize));
                    }
                }
            } else {
                let x_left = sx - r;
                if x_left >= 0 && x_left < w && edges[row + (x_left as usize)] == 0 {
                    return Some((x_left as usize, y as usize));
                }
                let x_right = sx + r;
                if x_right >= 0 && x_right < w && edges[row + (x_right as usize)] == 0 {
                    return Some((x_right as usize, y as usize));
                }
            }
        }
    }
    None
}

fn seed_candidates(x1: i32, y1: i32, x2: i32, y2: i32, sx: i32, sy: i32) -> Vec<(i32, i32)> {
    let mut base = Vec::with_capacity(11);
    base.push((sx, sy));
    base.push(((x1 + x2) / 2, (y1 + y2) / 2));
    let bw = (x2 - x1) as f64;
    let bh = (y2 - y1) as f64;
    for &fy in &[0.25_f64, 0.5, 0.75] {
        for &fx in &[0.25_f64, 0.5, 0.75] {
            base.push((
                (x1 as f64 + fx * bw) as i32,
                (y1 as f64 + fy * bh) as i32,
            ));
        }
    }
    let mut seen: Vec<(i32, i32)> = Vec::with_capacity(55);
    for (px, py) in base {
        for &(ox, oy) in &[(0, 0), (12, 0), (-12, 0), (0, 12), (0, -12)] {
            let cand = (px + ox, py + oy);
            if !seen.contains(&cand) {
                seen.push(cand);
            }
        }
    }
    seen
}

/// Fill internal holes of a binary mask `src` (sw x sh) via 4-connected
/// exterior flood-fill on a 1px-padded frame. Equivalent to
/// `findContours(RETR_EXTERNAL) + drawContours(-1)`.
fn fill_holes_sub(src: &[u8], sw: usize, sh: usize, out: &mut Vec<u8>, queue: &mut Vec<u32>) {
    let pw = sw + 2;
    let ph = sh + 2;
    let mut ext = vec![0u8; pw * ph];
    queue.clear();
    ext[0] = 1;
    queue.push(0);
    let mut head = 0usize;
    while head < queue.len() {
        let idx = queue[head] as usize;
        head += 1;
        let py = idx / pw;
        let px = idx - py * pw;
        let check_push = |nx: usize, ny: usize, ext: &mut [u8], queue: &mut Vec<u32>| {
            let nidx = ny * pw + nx;
            if ext[nidx] != 0 {
                return;
            }
            if nx >= 1 && nx <= sw && ny >= 1 && ny <= sh {
                if src[(ny - 1) * sw + (nx - 1)] != 0 {
                    return;
                }
            }
            ext[nidx] = 1;
            queue.push(nidx as u32);
        };
        if px > 0 {
            check_push(px - 1, py, &mut ext, queue);
        }
        if px + 1 < pw {
            check_push(px + 1, py, &mut ext, queue);
        }
        if py > 0 {
            check_push(px, py - 1, &mut ext, queue);
        }
        if py + 1 < ph {
            check_push(px, py + 1, &mut ext, queue);
        }
    }
    out.clear();
    out.resize(sw * sh, 0);
    for y in 0..sh {
        let erow = (y + 1) * pw + 1;
        let drow = y * sw;
        for x in 0..sw {
            out[drow + x] = if ext[erow + x] == 0 { 1 } else { 0 };
        }
    }
}

/// Exact vertical morphological close with kernel (7, 1) (radius 3).
fn morph_close_v7(mask: &mut [u8], sw: usize, sh: usize, tmp: &mut Vec<u8>) {
    tmp.clear();
    tmp.resize(sw * sh, 0);
    // Vertical dilate radius 3
    for y in 0..sh {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 3).min(sh - 1);
        let dst = y * sw;
        for x in 0..sw {
            let mut v = 0u8;
            for yy in y0..=y1 {
                if mask[yy * sw + x] != 0 {
                    v = 1;
                    break;
                }
            }
            tmp[dst + x] = v;
        }
    }
    // Vertical erode radius 3 (OpenCV BORDER_CONSTANT = 0 outside image, except
    // morphologyEx uses BORDER_CONSTANT with max/min? Actually OpenCV default
    // morph border is BORDER_CONSTANT with borderValue = morphologyDefaultBorderValue()
    // which is +inf for erode -> border pixels don't shrink at edges!).
    for y in 0..sh {
        let y0 = y.saturating_sub(3);
        let y1 = (y + 3).min(sh - 1);
        let dst = y * sw;
        for x in 0..sw {
            let mut v = 1u8;
            for yy in y0..=y1 {
                if tmp[yy * sw + x] == 0 {
                    v = 0;
                    break;
                }
            }
            mask[dst + x] = v;
        }
    }
}

/// Separable square box dilate of radius `rad` (kernel size 2*rad + 1).
fn dilate_box(src: &[u8], sw: usize, sh: usize, rad: usize, tmp: &mut Vec<u8>, out: &mut Vec<u8>) {
    tmp.clear();
    tmp.resize(sw * sh, 0);
    // Horizontal pass with sliding count
    for y in 0..sh {
        let row = y * sw;
        let mut cnt = 0i32;
        let init_hi = rad.min(sw - 1);
        for x in 0..=init_hi {
            if src[row + x] != 0 {
                cnt += 1;
            }
        }
        for x in 0..sw {
            tmp[row + x] = if cnt > 0 { 1 } else { 0 };
            let add_x = x + rad + 1;
            if add_x < sw && src[row + add_x] != 0 {
                cnt += 1;
            }
            if x >= rad && src[row + (x - rad)] != 0 {
                cnt -= 1;
            }
        }
    }
    // Vertical pass
    out.clear();
    out.resize(sw * sh, 0);
    for x in 0..sw {
        let mut cnt = 0i32;
        let init_hi = rad.min(sh - 1);
        for y in 0..=init_hi {
            if tmp[y * sw + x] != 0 {
                cnt += 1;
            }
        }
        for y in 0..sh {
            out[y * sw + x] = if cnt > 0 { 1 } else { 0 };
            let add_y = y + rad + 1;
            if add_y < sh && tmp[add_y * sw + x] != 0 {
                cnt += 1;
            }
            if y >= rad && tmp[(y - rad) * sw + x] != 0 {
                cnt -= 1;
            }
        }
    }
}

fn median_and_std_u8(vals: &mut [u8]) -> (f64, f64) {
    let n = vals.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for &v in vals.iter() {
        let f = v as f64;
        sum += f;
        sum2 += f * f;
    }
    let mean = sum / (n as f64);
    let var = (sum2 / (n as f64) - mean * mean).max(0.0);
    let std = var.sqrt();
    let mid = n / 2;
    let (_, med_hi, _) = vals.select_nth_unstable(mid);
    let med = if n % 2 == 1 {
        *med_hi as f64
    } else {
        let hi_val = *med_hi as f64;
        let lo_val = *vals[..mid].iter().max().unwrap_or(&0) as f64;
        0.5 * (lo_val + hi_val)
    };
    (med, std)
}

fn max_cc8_area(mask: &[u8], sw: usize, sh: usize, queue: &mut Vec<u32>) -> usize {
    let mut seen = vec![0u8; sw * sh];
    let mut best = 0usize;
    for y in 0..sh {
        for x in 0..sw {
            let idx = y * sw + x;
            if mask[idx] == 0 || seen[idx] != 0 {
                continue;
            }
            seen[idx] = 1;
            queue.clear();
            queue.push(idx as u32);
            let mut head = 0usize;
            while head < queue.len() {
                let cur = queue[head] as usize;
                head += 1;
                let cy = cur / sw;
                let cx = cur - cy * sw;
                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(sh - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(sw - 1);
                for ny in y0..=y1 {
                    let nrow = ny * sw;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if mask[nidx] != 0 && seen[nidx] == 0 {
                            seen[nidx] = 1;
                            queue.push(nidx as u32);
                        }
                    }
                }
            }
            if queue.len() > best {
                best = queue.len();
            }
        }
    }
    best
}

fn merge_intervals(mut intervals: Vec<(i32, i32)>) -> Vec<(i32, i32)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_unstable();
    let mut out: Vec<(i32, i32)> = Vec::with_capacity(intervals.len());
    for (a, b) in intervals {
        if b <= a {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if a <= last.1 {
                if b > last.1 {
                    last.1 = b;
                }
                continue;
            }
        }
        out.push((a, b));
    }
    out
}

fn intersect_interval_lists(a: &[(i32, i32)], b: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

type RowRuns = Vec<Vec<[i32; 2]>>;
type PixelSpans = Vec<(i32, i32, Vec<[i32; 2]>)>;

fn build_rows_and_exact(
    sub_mask: &[u8],
    sw: usize,
    sh: usize,
    sub_ox: i32,
    sub_oy: i32,
) -> Option<([i32; 4], RowRuns, PixelSpans)> {
    // Tight bbox of sub_mask
    let mut min_x = sw;
    let mut max_x = 0usize;
    let mut min_y = sh;
    let mut max_y = 0usize;
    let mut sum_px = 0usize;
    for y in 0..sh {
        let row = y * sw;
        for x in 0..sw {
            if sub_mask[row + x] != 0 {
                sum_px += 1;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }
    if sum_px == 0 {
        return None;
    }
    let bw = (max_x - min_x + 1) as i32;
    let bh = (max_y - min_y + 1) as i32;
    let bx1 = sub_ox + min_x as i32;
    let by1 = sub_oy + min_y as i32;
    let bx2 = bx1 + bw;
    let by2 = by1 + bh;
    if (sum_px as f64) < MIN_FILL_RATIO * ((bw as f64) * (bh as f64)) {
        return None;
    }

    // Per-row runs (in absolute coordinates, matching _interior_row_spans)
    let mut spans: Vec<(i32, i32, Vec<(i32, i32)>)> = Vec::with_capacity(bh as usize);
    for y in min_y..=max_y {
        let row = y * sw;
        let mut runs: Vec<(i32, i32)> = Vec::new();
        let mut x = min_x;
        while x <= max_x {
            if sub_mask[row + x] != 0 {
                let start = x;
                x += 1;
                while x <= max_x && sub_mask[row + x] != 0 {
                    x += 1;
                }
                runs.push((sub_ox + start as i32, sub_ox + x as i32));
            } else {
                x += 1;
            }
        }
        if !runs.is_empty() {
            let ay = sub_oy + y as i32;
            spans.push((ay, ay + 1, runs));
        }
    }

    // _rows_from_spans (exact 24-band sweep, spans already sorted by sy1)
    let height = bh.max(1);
    let mut rows: RowRuns = Vec::with_capacity(MASK_ROWS);
    let mut ptr = 0usize;
    let mut active_idx: Vec<usize> = Vec::new();
    let mut nonempty_rows = 0usize;
    for i in 0..MASK_ROWS {
        let band_y1 = by1 + ((i as i32) * height) / (MASK_ROWS as i32);
        let band_y2 = by1 + (((i as i32) + 1) * height) / (MASK_ROWS as i32);
        while ptr < spans.len() && spans[ptr].0 < band_y2 {
            active_idx.push(ptr);
            ptr += 1;
        }
        active_idx.retain(|&k| spans[k].1 > band_y1);
        if active_idx.is_empty() {
            rows.push(Vec::new());
            continue;
        }
        let mut pts: Vec<i32> = Vec::with_capacity(active_idx.len() * 2 + 2);
        pts.push(band_y1);
        pts.push(band_y2);
        for &k in &active_idx {
            pts.push(band_y1.max(spans[k].0));
            pts.push(band_y2.min(spans[k].1));
        }
        pts.sort_unstable();
        pts.dedup();

        let mut common: Option<Vec<(i32, i32)>> = None;
        for win in pts.windows(2) {
            let (ya, yb) = (win[0], win[1]);
            if yb <= ya {
                continue;
            }
            let mut slice_xs: Vec<(i32, i32)> = Vec::new();
            for &k in &active_idx {
                if spans[k].0 <= ya && spans[k].1 >= yb {
                    slice_xs.extend_from_slice(&spans[k].2);
                }
            }
            let merged = merge_intervals(slice_xs);
            if merged.is_empty() {
                continue;
            }
            common = Some(match common {
                None => merged,
                Some(prev) => intersect_interval_lists(&prev, &merged),
            });
            if common.as_ref().map(|c| c.is_empty()).unwrap_or(false) {
                break;
            }
        }
        let mut final_common = common.unwrap_or_default();
        if final_common.is_empty() && pts.len() > 2 {
            let mid_y = (band_y1 + band_y2) / 2;
            let mut slice_xs: Vec<(i32, i32)> = Vec::new();
            for &k in &active_idx {
                if spans[k].0 <= mid_y && mid_y < spans[k].1 {
                    slice_xs.extend_from_slice(&spans[k].2);
                }
            }
            if slice_xs.is_empty() {
                for win in pts.windows(2) {
                    let (ya, yb) = (win[0], win[1]);
                    for &k in &active_idx {
                        if spans[k].0 <= ya && spans[k].1 >= yb {
                            slice_xs.extend_from_slice(&spans[k].2);
                        }
                    }
                    if !slice_xs.is_empty() {
                        break;
                    }
                }
            }
            final_common = merge_intervals(slice_xs);
        }
        let mut kept: Vec<[i32; 2]> = Vec::with_capacity(final_common.len());
        for (a, b) in final_common {
            let mut a2 = a + MASK_INSET_PX;
            let mut b2 = b - MASK_INSET_PX;
            if b2 - a2 <= 0 {
                a2 = a;
                b2 = b;
            }
            if b2 > a2 {
                kept.push([a2 - bx1, b2 - bx1]);
            }
        }
        if !kept.is_empty() {
            nonempty_rows += 1;
        }
        rows.push(kept);
    }
    if nonempty_rows < MIN_NONEMPTY_ROWS {
        return None;
    }

    // _exact_spans (inset = MASK_INSET_PX)
    let mut pixel_spans: PixelSpans = Vec::new();
    for (top, bottom, intervals) in &spans {
        let a = by1.max(*top) - by1;
        let b = by2.min(*bottom) - by1;
        if a >= b {
            continue;
        }
        let mut runs: Vec<[i32; 2]> = Vec::new();
        for &(left, right) in intervals {
            if right - left > 2 * MASK_INSET_PX {
                runs.push([
                    (left - bx1 + MASK_INSET_PX).max(0),
                    (right - bx1 - MASK_INSET_PX).min(bw),
                ]);
            }
        }
        if runs.is_empty() {
            continue;
        }
        if let Some(last) = pixel_spans.last_mut() {
            if last.1 == a && last.2 == runs {
                last.1 = b;
                continue;
            }
        }
        pixel_spans.push((a, b, runs));
    }

    Some(([bx1, by1, bx2, by2], rows, pixel_spans))
}

#[allow(clippy::too_many_arguments)]
fn derive_bubble_core(
    gray: &[u8],
    gray_stride: usize,
    gray_base_offset: usize,
    edges: &[u8],
    cw: usize,
    ch: usize,
    ox1: i32,
    oy1: i32,
    ox2: i32,
    oy2: i32,
    width: i32,
    height: i32,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    seed_x: i32,
    seed_y: i32,
    letters: Option<(&[u8], usize, usize)>,
) -> (bool, Option<([i32; 4], RowRuns, PixelSpans)>) {
    let box_area = ((x2 - x1) * (y2 - y1)).max(1) as f64;
    let page_area = ((width as f64) * (height as f64)).max(1.0);
    let box_diag = ((x2 - x1).max(y2 - y1).max(1)) as f64;

    // Optional letter points + crop mask
    let mut letter_pts: Vec<(i32, i32)> = Vec::new();
    let mut letter_crop: Option<Vec<u8>> = None;
    if let Some((lbuf, lw, lh)) = letters {
        if lw == (x2 - x1).max(0) as usize && lh == (y2 - y1).max(0) as usize {
            let mut lmask = vec![0u8; cw * ch];
            let mut any = false;
            for ly in 0..lh {
                let lrow = ly * lw;
                let cy = y1 + (ly as i32) - oy1;
                for lx in 0..lw {
                    if lbuf[lrow + lx] != 0 {
                        any = true;
                        let cx = x1 + (lx as i32) - ox1;
                        letter_pts.push((cx, cy));
                        if cx >= 0 && cx < cw as i32 && cy >= 0 && cy < ch as i32 {
                            lmask[(cy as usize) * cw + (cx as usize)] = 1;
                        }
                    }
                }
            }
            if any {
                letter_crop = Some(lmask);
            }
        }
    }

    let mut visited = vec![0u8; cw * ch];
    let mut queue: Vec<u32> = Vec::with_capacity(4096);
    let mut flooded_pts: Vec<u32> = Vec::with_capacity(4096);
    let mut vals_scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut sub_tmp: Vec<u8> = Vec::new();
    let mut sub_dil1: Vec<u8> = Vec::new();
    let mut sub_dil2: Vec<u8> = Vec::new();
    let mut sub_queue: Vec<u32> = Vec::new();

    let mut crop_edge_leak = false;
    let mut best_key: Option<(f64, i64)> = None;
    let mut best_sub: Option<(Vec<u8>, usize, usize, i32, i32)> = None;

    let candidates = seed_candidates(x1, y1, x2, y2, seed_x, seed_y);
    let mut stamp: u8 = 0;

    for (csx, csy) in candidates {
        let Some((stx, sty)) = flood_seed(edges, cw, ch, csx - ox1, csy - oy1) else {
            continue;
        };
        let start_idx = sty * cw + stx;
        if visited[start_idx] != 0 {
            continue;
        }
        stamp += 1;
        visited[start_idx] = stamp;
        queue.clear();
        flooded_pts.clear();
        queue.push(start_idx as u32);
        let mut head = 0usize;
        let (mut fx1, mut fy1, mut fx2, mut fy2) = (stx, sty, stx, sty);

        while head < queue.len() {
            let idx = queue[head] as usize;
            head += 1;
            flooded_pts.push(idx as u32);
            let py = idx / cw;
            let px = idx - py * cw;
            if px < fx1 {
                fx1 = px;
            }
            if px > fx2 {
                fx2 = px;
            }
            if py < fy1 {
                fy1 = py;
            }
            if py > fy2 {
                fy2 = py;
            }
            if px > 0 {
                let n = idx - 1;
                if visited[n] == 0 && edges[n] == 0 {
                    visited[n] = stamp;
                    queue.push(n as u32);
                }
            }
            if px + 1 < cw {
                let n = idx + 1;
                if visited[n] == 0 && edges[n] == 0 {
                    visited[n] = stamp;
                    queue.push(n as u32);
                }
            }
            if py > 0 {
                let n = idx - cw;
                if visited[n] == 0 && edges[n] == 0 {
                    visited[n] = stamp;
                    queue.push(n as u32);
                }
            }
            if py + 1 < ch {
                let n = idx + cw;
                if visited[n] == 0 && edges[n] == 0 {
                    visited[n] = stamp;
                    queue.push(n as u32);
                }
            }
        }

        let retval = flooded_pts.len() as f64;
        if retval < FLOOD_MIN_BOX_SHARE * box_area {
            continue;
        }
        let mut is_short = false;
        if retval > FLOOD_MAX_BOX_SHARE * box_area {
            if box_area <= SHORT_TEXT_MAX_BOX_AREA
                && retval <= FLOOD_MAX_BOX_SHARE_SHORT * box_area
                && retval <= SHORT_TEXT_MAX_PAGE_SHARE * page_area
            {
                is_short = true;
            } else {
                crop_edge_leak = true;
                continue;
            }
        }
        let fw = fx2 - fx1 + 1;
        let fh = fy2 - fy1 + 1;
        if is_short {
            if fx1 == 0 || fy1 == 0 || fx1 + fw >= cw || fy1 + fh >= ch {
                crop_edge_leak = true;
                continue;
            }
            let max_s = fw.max(fh) as f64;
            let min_s = fw.min(fh).max(1) as f64;
            if max_s > SHORT_TEXT_MAX_ASPECT * min_s {
                continue;
            }
            let fcx = ox1 as f64 + fx1 as f64 + (fw as f64) * 0.5;
            let fcy = oy1 as f64 + fy1 as f64 + (fh as f64) * 0.5;
            let bcx = (x1 + x2) as f64 * 0.5;
            let bcy = (y1 + y2) as f64 * 0.5;
            if (bcx - fcx).abs() > 0.38 * (fw as f64) || (bcy - fcy).abs() > 0.38 * (fh as f64) {
                continue;
            }
        } else if retval > 2.8 * box_area {
            let fcx = ox1 as f64 + fx1 as f64 + (fw as f64) * 0.5;
            let fcy = oy1 as f64 + fy1 as f64 + (fh as f64) * 0.5;
            if (fcx - seed_x as f64)
                .abs()
                .max((fcy - seed_y as f64).abs())
                > 0.95 * box_diag
            {
                continue;
            }
        }

        // Dark-interior check
        let gray_at = |idx: usize| -> u8 {
            let py = idx / cw;
            let px = idx - py * cw;
            gray[gray_base_offset + py * gray_stride + px]
        };
        let dark_cnt = flooded_pts
            .iter()
            .filter(|&&idx| gray_at(idx as usize) < 100)
            .count();
        if (dark_cnt as f64) / retval >= 0.5 {
            vals_scratch.clear();
            if let Some(ref lmask) = letter_crop {
                for &idx in &flooded_pts {
                    if lmask[idx as usize] == 0 {
                        vals_scratch.push(gray_at(idx as usize));
                    }
                }
            }
            if vals_scratch.is_empty() {
                for &idx in &flooded_pts {
                    vals_scratch.push(gray_at(idx as usize));
                }
            }
            let (med, std) = median_and_std_u8(&mut vals_scratch);
            if med >= 70.0 || std >= 22.0 {
                continue;
            }
        }

        // Build tight padded sub-box:
        // - pad=6 without letters: 3px dilate + 3px zero border for erode in vertical 7x1 morph_close.
        // - pad=10 with letters: 6px for 13x13 letter dilate + 4px margin so subsequent vertical 7x1
        //   morph_close and 9x9 rim-contrast ring never hit the artificial sub-box border.
        let pad = if letter_crop.is_some() { 10usize } else { 6usize };
        let sx0 = fx1.saturating_sub(pad);
        let sy0 = fy1.saturating_sub(pad);
        let sx1 = (fx2 + pad).min(cw - 1);
        let sy1 = (fy2 + pad).min(ch - 1);
        let sw = sx1 - sx0 + 1;
        let sh = sy1 - sy0 + 1;

        let mut flooded_sub = vec![0u8; sw * sh];
        for &idx in &flooded_pts {
            let py = (idx as usize) / cw;
            let px = (idx as usize) - py * cw;
            flooded_sub[(py - sy0) * sw + (px - sx0)] = 1;
        }

        let mut filled = Vec::new();
        fill_holes_sub(&flooded_sub, sw, sh, &mut filled, &mut sub_queue);
        morph_close_v7(&mut filled, sw, sh, &mut sub_tmp);

        let mut refilled_opt: Option<Vec<u8>> = None;
        if let Some(ref lmask) = letter_crop {
            dilate_box(&filled, sw, sh, 6, &mut sub_tmp, &mut sub_dil1);
            let mut changed = false;
            for y in 0..sh {
                let srow = y * sw;
                let crow = (sy0 + y) * cw + sx0;
                for x in 0..sw {
                    if filled[srow + x] == 0 && sub_dil1[srow + x] != 0 && lmask[crow + x] != 0 {
                        sub_dil1[srow + x] = 2;
                        changed = true;
                    } else {
                        sub_dil1[srow + x] = filled[srow + x];
                    }
                }
            }
            if changed {
                let mut refilled = Vec::new();
                fill_holes_sub(&sub_dil1, sw, sh, &mut refilled, &mut sub_queue);
                morph_close_v7(&mut refilled, sw, sh, &mut sub_tmp);
                refilled_opt = Some(refilled);
            }
        }
        let interior: &[u8] = refilled_opt.as_deref().unwrap_or(&filled);

        let filled_area = interior.iter().filter(|&&v| v != 0).count();
        let max_share = if is_short {
            FLOOD_MAX_BOX_SHARE_SHORT
        } else {
            FLOOD_MAX_BOX_SHARE
        };
        if (filled_area as f64) > max_share * box_area {
            crop_edge_leak = true;
            continue;
        }
        if is_short {
            if (filled_area as f64) > SHORT_TEXT_MAX_PAGE_SHARE * page_area {
                continue;
            }
            if (filled_area as f64) / ((fw * fh).max(1) as f64) < SHORT_TEXT_MIN_FILL_RATIO {
                continue;
            }
            vals_scratch.clear();
            if let Some(ref lmask) = letter_crop {
                for &idx in &flooded_pts {
                    if lmask[idx as usize] == 0 {
                        vals_scratch.push(gray_at(idx as usize));
                    }
                }
            }
            if vals_scratch.is_empty() {
                for &idx in &flooded_pts {
                    vals_scratch.push(gray_at(idx as usize));
                }
            }
            let (med_interior, std_val) = median_and_std_u8(&mut vals_scratch);
            if std_val > 28.0 {
                continue;
            }
            // Match Python bubble_mask.py: rim-contrast ring (9x9 \ 3x3) uses pre-refill `filled`.
            dilate_box(&filled, sw, sh, 4, &mut sub_tmp, &mut sub_dil1);
            dilate_box(&filled, sw, sh, 1, &mut sub_tmp, &mut sub_dil2);
            let mut ring_cnt = 0usize;
            let mut ring_hi = 0usize;
            for y in 0..sh {
                let srow = y * sw;
                let grow = gray_base_offset + (sy0 + y) * gray_stride + sx0;
                for x in 0..sw {
                    if sub_dil1[srow + x] != 0 && sub_dil2[srow + x] == 0 {
                        ring_cnt += 1;
                        if ((gray[grow + x] as f64) - med_interior).abs() >= 25.0 {
                            ring_hi += 1;
                        }
                    }
                }
            }
            if ring_cnt == 0 || (ring_hi as f64) / (ring_cnt as f64) < 0.45 {
                continue;
            }
        }

        // Hollow-frame check (holes_outside = interior & ~flooded_mask outside box+12)
        let bx0 = (x1 - ox1 - 12).max(0) as usize;
        let by0 = (y1 - oy1 - 12).max(0) as usize;
        let bx1_c = (x2 - ox1 + 12).min(cw as i32).max(0) as usize;
        let by1_c = (y2 - oy1 + 12).min(ch as i32).max(0) as usize;
        let mut holes_cnt = 0usize;
        for y in 0..sh {
            let cy = sy0 + y;
            let in_by = cy >= by0 && cy < by1_c;
            let srow = y * sw;
            for x in 0..sw {
                if interior[srow + x] != 0 && flooded_sub[srow + x] == 0 {
                    let cx = sx0 + x;
                    if !(in_by && cx >= bx0 && cx < bx1_c) {
                        holes_cnt += 1;
                    }
                }
            }
        }
        if (holes_cnt as f64) > (0.20 * filled_area as f64).max(0.30 * box_area) {
            sub_tmp.clear();
            sub_tmp.resize(sw * sh, 0);
            for y in 0..sh {
                let cy = sy0 + y;
                let in_by = cy >= by0 && cy < by1_c;
                let srow = y * sw;
                for x in 0..sw {
                    if interior[srow + x] != 0 && flooded_sub[srow + x] == 0 {
                        let cx = sx0 + x;
                        if !(in_by && cx >= bx0 && cx < bx1_c) {
                            sub_tmp[srow + x] = 1;
                        }
                    }
                }
            }
            let max_hole = max_cc8_area(&sub_tmp, sw, sh, &mut sub_queue);
            if (max_hole as f64) > (0.18 * filled_area as f64).max(0.28 * box_area) {
                continue;
            }
        }

        let mut coverage = 1.0f64;
        if !letter_pts.is_empty() {
            let mut covered = 0usize;
            for &(lx, ly) in &letter_pts {
                if lx >= sx0 as i32 && lx <= sx1 as i32 && ly >= sy0 as i32 && ly <= sy1 as i32 {
                    if interior[(ly as usize - sy0) * sw + (lx as usize - sx0)] != 0 {
                        covered += 1;
                    }
                }
            }
            coverage = (covered as f64) / (letter_pts.len() as f64);
            if coverage < 0.7 {
                continue;
            }
        }

        if (ox1 > 0 && fx1 == 0) || (oy1 > 0 && fy1 == 0) {
            crop_edge_leak = true;
            continue;
        }
        if (ox2 < width && fx1 + fw >= cw) || (oy2 < height && fy1 + fh >= ch) {
            crop_edge_leak = true;
            continue;
        }
        let image_borders = (if ox1 == 0 && fx1 == 0 { 1 } else { 0 })
            + (if oy1 == 0 && fy1 == 0 { 1 } else { 0 })
            + (if ox2 == width && fx1 + fw >= cw { 1 } else { 0 })
            + (if oy2 == height && fy1 + fh >= ch { 1 } else { 0 });
        if image_borders >= 3 {
            continue;
        }

        let key = (coverage, -(flooded_pts.len() as i64));
        let better = match best_key {
            None => true,
            Some(bk) => key.0 > bk.0 || (key.0 == bk.0 && key.1 > bk.1),
        };
        if better {
            best_key = Some(key);
            best_sub = Some((refilled_opt.unwrap_or(filled), sw, sh, ox1 + sx0 as i32, oy1 + sy0 as i32));
            if coverage >= 0.9 {
                break;
            }
        }
    }

    let Some((interior, sw, sh, sub_ox, sub_oy)) = best_sub else {
        return (crop_edge_leak, None);
    };
    (crop_edge_leak, build_rows_and_exact(&interior, sw, sh, sub_ox, sub_oy))
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn derive_bubble_from_edges(
    py: Python<'_>,
    gray: PyBuffer<u8>,
    gray_is_full_page: bool,
    edges: PyBuffer<u8>,
    ox1: i32,
    oy1: i32,
    ox2: i32,
    oy2: i32,
    width: i32,
    height: i32,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    seed_x: i32,
    seed_y: i32,
    letters: Option<PyBuffer<u8>>,
) -> PyResult<(bool, Option<([i32; 4], RowRuns, PixelSpans)>)> {
    let ch = (oy2 - oy1).max(0) as usize;
    let cw = (ox2 - ox1).max(0) as usize;
    if ch == 0 || cw == 0 {
        return Ok((false, None));
    }
    let gray_cow = super::u8_cow(&gray, py)?;
    let edges_cow = super::u8_cow(&edges, py)?;
    let (gray_stride, gray_base_offset) = if gray_is_full_page {
        if width <= 0 || height <= 0 || ox1 < 0 || oy1 < 0 || ox2 > width || oy2 > height || ox2 < ox1 || oy2 < oy1 {
            return Ok((false, None));
        }
        let pw = width as usize;
        let ph = height as usize;
        let Some(page_len) = pw.checked_mul(ph) else {
            return Ok((false, None));
        };
        if gray_cow.len() < page_len {
            return Ok((false, None));
        }
        (pw, (oy1 as usize) * pw + (ox1 as usize))
    } else {
        let Some(crop_len) = ch.checked_mul(cw) else {
            return Ok((false, None));
        };
        if gray_cow.len() < crop_len {
            return Ok((false, None));
        }
        (cw, 0)
    };
    let Some(crop_len) = ch.checked_mul(cw) else {
        return Ok((false, None));
    };
    if edges_cow.len() < crop_len {
        return Ok((false, None));
    }
    let letters_owned = match letters {
        Some(ref buf) => {
            let shape = buf.shape();
            if shape.len() == 2 {
                let lh = shape[0];
                let lw = shape[1];
                let v = super::u8_cow(buf, py)?.into_owned();
                Some((v, lw, lh))
            } else {
                None
            }
        }
        None => None,
    };
    let gray_slice = gray_cow.as_ref();
    let edges_slice = &edges_cow[..crop_len];
    // Hold the GIL while reading borrowed writable PyBuffer views (matches ctd-rs contract).
    let lref = letters_owned
        .as_ref()
        .map(|(v, lw, lh)| (v.as_slice(), *lw, *lh));
    let res = derive_bubble_core(
        gray_slice, gray_stride, gray_base_offset, edges_slice, cw, ch, ox1, oy1, ox2, oy2,
        width, height, x1, y1, x2, y2, seed_x, seed_y, lref,
    );
    Ok(res)
}
