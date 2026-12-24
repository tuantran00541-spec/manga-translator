//! Native Rust implementation of Zero-Font source typography geometry extraction
//! (`extract_source_typography_style` core: core-ink thresholding, 8-CC border stripping & aspect,
//! line-height bands, OpenCV-exact 5x5 chamfer L2 distance transform, 7x7 Gaussian + 3x3 Sobel
//! slant & directional nib contrast).
//!
//! Runs completely outside the Python GIL via `py.detach()`.

use std::collections::VecDeque;

/// Linear-interpolation percentile matching `numpy.percentile(..., method="linear")`.
fn percentile_f32(vals: &mut [f32], q: f64) -> f32 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return vals[0];
    }
    let pos = (q / 100.0).clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - (lo as f64)) as f32;
    vals.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let v_lo = vals[lo];
    if hi == lo {
        return v_lo;
    }
    // After partitioning at lo, minimum of vals[lo+1..] is the element at hi=lo+1
    let mut v_hi = vals[lo + 1];
    for &v in &vals[lo + 2..] {
        if v < v_hi {
            v_hi = v;
        }
    }
    v_lo + (v_hi - v_lo) * frac
}

fn median_f32(vals: &mut [f32]) -> f32 {
    percentile_f32(vals, 50.0)
}

/// 8-connected components on binary `mask` (w x h).
/// Returns `(labels, stats)` where `stats[ci] = (min_x, min_y, width, height, area)` for ci >= 1.
fn connected_components_8(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, Vec<(usize, usize, usize, usize, usize)>) {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut stats: Vec<(usize, usize, usize, usize, usize)> = vec![(0, 0, 0, 0, 0)];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(256);
    let mut next_lbl = 1u32;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if mask[idx] == 0 || labels[idx] != 0 {
                continue;
            }
            let lbl = next_lbl;
            next_lbl += 1;
            labels[idx] = lbl;
            queue.push_back(idx);
            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut area = 0usize;

            while let Some(cur) = queue.pop_front() {
                area += 1;
                let cy = cur / w;
                let cx = cur - cy * w;
                if cx < min_x { min_x = cx; }
                if cx > max_x { max_x = cx; }
                if cy < min_y { min_y = cy; }
                if cy > max_y { max_y = cy; }

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(h - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(w - 1);
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let nidx = nrow + nx;
                        if mask[nidx] != 0 && labels[nidx] == 0 {
                            labels[nidx] = lbl;
                            queue.push_back(nidx);
                        }
                    }
                }
            }
            stats.push((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area));
        }
    }
    (labels, stats)
}

/// OpenCV-exact 5x5 chamfer L2 distance transform (`cv2.distanceTransform(mask, DIST_L2, 5)`).
/// Uses OpenCV's exact mask constants: a = 1.0, b = 1.4, c = 2.1969 (Borgefors 5x5 L2).
fn distance_transform_l2_5x5(mask: &[u8], w: usize, h: usize) -> Vec<f32> {
    const A: f32 = 1.0;
    const B: f32 = 1.4;
    const C: f32 = 2.1969;
    const INF: f32 = 1e9;

    // Pad by 2 on all sides with INF (OpenCV ignores out-of-bounds pixels in chamfer passes)
    let pw = w + 4;
    let ph = h + 4;
    let mut d = vec![INF; pw * ph];
    for y in 0..h {
        let src_row = y * w;
        let dst_row = (y + 2) * pw + 2;
        for x in 0..w {
            if mask[src_row + x] == 0 {
                d[dst_row + x] = 0.0;
            }
        }
    }

    // Forward pass
    for y in 2..(h + 2) {
        let r0 = y * pw;
        let r1 = (y - 1) * pw;
        let r2 = (y - 2) * pw;
        for x in 2..(w + 2) {
            let cur = d[r0 + x];
            if cur == 0.0 {
                continue;
            }
            let mut v = cur;
            let t = d[r0 + x - 1] + A; if t < v { v = t; }
            let t = d[r1 + x] + A; if t < v { v = t; }
            let t = d[r1 + x - 1] + B; if t < v { v = t; }
            let t = d[r1 + x + 1] + B; if t < v { v = t; }
            let t = d[r2 + x - 1] + C; if t < v { v = t; }
            let t = d[r2 + x + 1] + C; if t < v { v = t; }
            let t = d[r1 + x - 2] + C; if t < v { v = t; }
            let t = d[r1 + x + 2] + C; if t < v { v = t; }
            d[r0 + x] = v;
        }
    }

    // Backward pass
    for y in (2..(h + 2)).rev() {
        let r0 = y * pw;
        let r1 = (y + 1) * pw;
        let r2 = (y + 2) * pw;
        for x in (2..(w + 2)).rev() {
            let cur = d[r0 + x];
            if cur == 0.0 {
                continue;
            }
            let mut v = cur;
            let t = d[r0 + x + 1] + A; if t < v { v = t; }
            let t = d[r1 + x] + A; if t < v { v = t; }
            let t = d[r1 + x + 1] + B; if t < v { v = t; }
            let t = d[r1 + x - 1] + B; if t < v { v = t; }
            let t = d[r2 + x + 1] + C; if t < v { v = t; }
            let t = d[r2 + x - 1] + C; if t < v { v = t; }
            let t = d[r1 + x + 2] + C; if t < v { v = t; }
            let t = d[r1 + x - 2] + C; if t < v { v = t; }
            d[r0 + x] = v;
        }
    }

    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let src_row = (y + 2) * pw + 2;
        out[y * w..(y + 1) * w].copy_from_slice(&d[src_row..src_row + w]);
    }
    out
}

#[inline]
fn border_reflect_101(mut i: isize, len: usize) -> usize {
    let n = len as isize;
    if n <= 1 {
        return 0;
    }
    while i < 0 || i >= n {
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * n - 2 - i;
        }
    }
    i as usize
}

/// Separable 7x7 GaussianBlur with sigma=1.6, BORDER_REFLECT_101 (matching OpenCV default).
fn gaussian_blur_7x7_sigma16(src: &[u8], w: usize, h: usize) -> Vec<f32> {
    let sigma = 1.6f64;
    let mut k = [0.0f32; 7];
    let mut sum = 0.0f64;
    for i in 0..7 {
        let x = (i as f64) - 3.0;
        let v = (-x * x / (2.0 * sigma * sigma)).exp();
        k[i] = v as f32;
        sum += v;
    }
    for v in &mut k {
        *v = (*v as f64 / sum) as f32;
    }

    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for j in 0..7 {
                let sx = border_reflect_101(x as isize + (j as isize - 3), w);
                acc += (src[row + sx] as f32) * k[j];
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        let ys: [usize; 7] = [
            border_reflect_101(y as isize - 3, h) * w,
            border_reflect_101(y as isize - 2, h) * w,
            border_reflect_101(y as isize - 1, h) * w,
            y * w,
            border_reflect_101(y as isize + 1, h) * w,
            border_reflect_101(y as isize + 2, h) * w,
            border_reflect_101(y as isize + 3, h) * w,
        ];
        for x in 0..w {
            out[row + x] = tmp[ys[0] + x] * k[0]
                + tmp[ys[1] + x] * k[1]
                + tmp[ys[2] + x] * k[2]
                + tmp[ys[3] + x] * k[3]
                + tmp[ys[4] + x] * k[4]
                + tmp[ys[5] + x] * k[5]
                + tmp[ys[6] + x] * k[6];
        }
    }
    out
}

/// 3x3 Sobel gradients (gx, gy) with BORDER_REFLECT_101 (matching `cv2.Sobel(..., ksize=3)`).
fn sobel_3x3(src: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = border_reflect_101(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp = border_reflect_101(y as isize + 1, h) * w;
        for x in 0..w {
            let xm = border_reflect_101(x as isize - 1, w);
            let xp = border_reflect_101(x as isize + 1, w);
            let a = src[ym + xm];
            let b = src[ym + x];
            let c = src[ym + xp];
            let d = src[y0 + xm];
            let f = src[y0 + xp];
            let g = src[yp + xm];
            let hv = src[yp + x];
            let iv = src[yp + xp];
            gx[y0 + x] = (c + 2.0 * f + iv) - (a + 2.0 * d + g);
            gy[y0 + x] = (g + 2.0 * hv + iv) - (a + 2.0 * b + c);
        }
    }
    (gx, gy)
}

/// Separable 5x5 binary box dilation (radius=2), matching `cv2.dilate(u8, np.ones((5, 5)))`.
fn dilate_box_5x5(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            let mut any = 0u8;
            for sx in x0..=x1 {
                if src[row + sx] != 0 {
                    any = 1;
                    break;
                }
            }
            tmp[row + x] = any;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        let dst_row = y * w;
        for x in 0..w {
            let mut any = 0u8;
            for sy in y0..=y1 {
                if tmp[sy * w + x] != 0 {
                    any = 1;
                    break;
                }
            }
            out[dst_row + x] = any;
        }
    }
    out
}

pub struct TypographyGeometry {
    pub thickness: f64,
    pub variation: f64,
    pub slant: f64,
    pub nib_contrast: f64,
    pub aspect: f64,
    pub is_serif: bool,
    pub core_ink: Vec<u8>,
}

pub fn extract_typography_geometry_core(
    gray: &[f32],
    raw_ink: &[u8],
    w: usize,
    h: usize,
    bg_lum: f32,
    dark_text: bool,
    is_sfx: bool,
) -> TypographyGeometry {
    let n = w * h;
    let mut thickness = 0.068f64;
    let mut variation = 2.0f64;
    let mut slant = 0.0f64;
    let mut nib_contrast = 1.0f64;
    let mut aspect = 0.64f64;
    let mut is_serif = false;

    let raw_sum: usize = raw_ink.iter().filter(|&&v| v > 0).count();
    if raw_sum < 15 || w == 0 || h == 0 {
        return TypographyGeometry {
            thickness,
            variation,
            slant,
            nib_contrast,
            aspect,
            is_serif,
            core_ink: raw_ink.to_vec(),
        };
    }

    // 1. Core ink threshold
    let mut core_ink = vec![0u8; n];
    if dark_text && raw_sum > 20 {
        let mut vals_in: Vec<f32> = Vec::with_capacity(raw_sum);
        for i in 0..n {
            if raw_ink[i] > 0 {
                vals_in.push(gray[i]);
            }
        }
        let ink_p10 = percentile_f32(&mut vals_in, 10.0);
        let core_thr = (bg_lum - 45.0).min(ink_p10 + 0.35 * (bg_lum - ink_p10));
        let mut core_sum = 0usize;
        for i in 0..n {
            if raw_ink[i] > 0 && gray[i] <= core_thr {
                core_ink[i] = 1;
                core_sum += 1;
            }
        }
        if (core_sum as f64) < 0.25 * (raw_sum as f64) {
            for i in 0..n {
                core_ink[i] = if raw_ink[i] > 0 { 1 } else { 0 };
            }
        }
    } else {
        for i in 0..n {
            core_ink[i] = if raw_ink[i] > 0 { 1 } else { 0 };
        }
    }

    // 2. Single 8-CC pass: strip edge-touching bubble borders AND keep surviving CC stats for aspect
    let (labels, stats) = connected_components_8(&core_ink, w, h);
    let mut removed = vec![false; stats.len()];
    let mut any_removed = false;
    let mut clean_sum = 0usize;
    let w_thr = (w as f64) * 0.65;
    let h_thr = (h as f64) * 0.65;
    for ci in 1..stats.len() {
        let (sx, sy, sw, sh, area) = stats[ci];
        let touches_edge = sx <= 1 || sy <= 1 || (sx + sw) >= w.saturating_sub(1) || (sy + sh) >= h.saturating_sub(1);
        if touches_edge && ((sw as f64) > w_thr || (sh as f64) > h_thr) {
            removed[ci] = true;
            any_removed = true;
        } else {
            clean_sum += area;
        }
    }
    let applied_strip = any_removed && clean_sum >= 20;
    if applied_strip {
        for i in 0..n {
            let lbl = labels[i] as usize;
            if lbl > 0 && removed[lbl] {
                core_ink[i] = 0;
            }
        }
    }

    // 3. Line height from active row bands
    let row_thr = 2usize.max(((w as f64) * 0.03) as usize);
    let mut bands: Vec<f32> = Vec::new();
    let mut in_b = false;
    let mut b_start = 0usize;
    for y in 0..h {
        let row = y * w;
        let mut rsum = 0usize;
        for x in 0..w {
            rsum += core_ink[row + x] as usize;
        }
        let active = rsum > row_thr;
        if active && !in_b {
            in_b = true;
            b_start = y;
        } else if !active && in_b {
            in_b = false;
            if y - b_start >= 8 {
                bands.push((y - b_start) as f32);
            }
        }
    }
    if in_b && h - b_start >= 8 {
        bands.push((h - b_start) as f32);
    }
    let line_h: f64 = if !bands.is_empty() {
        median_f32(&mut bands) as f64
    } else {
        20.0f64.max((h as f64) * 0.45)
    };

    // 4. Thickness & brush variation via 5x5 chamfer L2 distance transform
    let dist = distance_transform_l2_5x5(&core_ink, w, h);
    let mut dvals: Vec<f32> = Vec::new();
    for i in 0..n {
        if core_ink[i] > 0 {
            dvals.push(dist[i]);
        }
    }
    let core_cnt = dvals.len();
    if core_cnt > 10 {
        let q25 = percentile_f32(&mut dvals, 25.0) as f64;
        let q80 = percentile_f32(&mut dvals, 80.0) as f64;
        let q90 = percentile_f32(&mut dvals, 90.0) as f64;
        thickness = (q80 / 12.0f64.max(line_h)).clamp(0.048, 0.132);
        variation = (q90 / 1.0f64.max(q25)).clamp(1.1, 4.2);
    }

    // 5. Slant & directional stroke contrast (Gaussian 7x7 + Sobel 3x3)
    let smooth = gaussian_blur_7x7_sigma16(&core_ink, w, h);
    let (gx, gy) = sobel_3x3(&smooth, w, h);
    let mut mag = vec![0.0f32; n];
    let mut mag_pos: Vec<f32> = Vec::new();
    for i in 0..n {
        let m = gx[i].hypot(gy[i]);
        mag[i] = m;
        if m > 0.05 {
            mag_pos.push(m);
        }
    }
    if mag_pos.len() > 30 {
        let thr40 = percentile_f32(&mut mag_pos, 40.0);
        let mut ratios: Vec<f32> = Vec::new();
        let mut vert_cnt = 0usize;
        for i in 0..n {
            if mag[i] > thr40 && gx[i].abs() > gy[i].abs() * 1.35 {
                vert_cnt += 1;
                let gxv = gx[i];
                let denom = if gxv >= 0.0 { gxv.max(1e-4) } else { gxv.min(-1e-4) };
                let r = gy[i] / denom;
                if r.abs() <= 0.45 {
                    ratios.push(r);
                }
            }
        }
        if vert_cnt > 20 && ratios.len() > 15 {
            let sl = median_f32(&mut ratios) as f64;
            slant = if sl.abs() < 0.045 { 0.0 } else { sl.clamp(-0.30, 0.30) };
        }

        if core_cnt > 40 {
            let thr45 = percentile_f32(&mut mag_pos, 45.0);
            let mut v_e = vec![0u8; n];
            let mut h_e = vec![0u8; n];
            for i in 0..n {
                if mag[i] > thr45 {
                    let ax = gx[i].abs();
                    let ay = gy[i].abs();
                    if ax > ay * 1.5 {
                        v_e[i] = 1;
                    }
                    if ay > ax * 1.5 {
                        h_e[i] = 1;
                    }
                }
            }
            let dv = dilate_box_5x5(&v_e, w, h);
            let dh = dilate_box_5x5(&h_e, w, h);
            let mut v_dists: Vec<f32> = Vec::new();
            let mut h_dists: Vec<f32> = Vec::new();
            for i in 0..n {
                if core_ink[i] > 0 {
                    if dv[i] > 0 && dh[i] == 0 {
                        v_dists.push(dist[i]);
                    } else if dh[i] > 0 && dv[i] == 0 {
                        h_dists.push(dist[i]);
                    }
                }
            }
            if v_dists.len() >= 15 && h_dists.len() >= 15 {
                let v_w = percentile_f32(&mut v_dists, 80.0) as f64;
                let h_w = percentile_f32(&mut h_dists, 80.0) as f64;
                let hv_ratio = v_w / 0.6f64.max(h_w);
                if hv_ratio >= 1.38 {
                    nib_contrast = hv_ratio.clamp(1.35, 2.5);
                    if slant.abs() < 0.08 {
                        is_serif = true;
                    }
                }
            }
        }
    }

    // 6. Aspect from surviving CCs (reuses step-2 CC stats — 0 second CC pass!)
    let mut cc_ratios: Vec<f64> = Vec::new();
    for ci in 1..stats.len() {
        if applied_strip && removed[ci] {
            continue;
        }
        let (_, _, sw, sh, area) = stats[ci];
        let sh_f = sh as f64;
        let ratio = (sw as f64) / sh_f.max(1.0);
        if area >= 15 && sh_f >= line_h * 0.45 && sh_f <= line_h * 1.35 && (0.25..=1.35).contains(&ratio) {
            cc_ratios.push(ratio);
        }
    }
    if cc_ratios.len() >= 4 {
        cc_ratios.sort_by(|a, b| a.total_cmp(b));
        let mid = cc_ratios.len() / 2;
        let med = if cc_ratios.len() % 2 == 1 {
            cc_ratios[mid]
        } else {
            0.5 * (cc_ratios[mid - 1] + cc_ratios[mid])
        };
        aspect = med.clamp(0.54, 0.78);
    }

    // 7. Guard against tiny/punctuation-only crops
    if line_h < 16.0 || cc_ratios.len() < 2 {
        thickness = 0.068;
        slant = 0.0;
        nib_contrast = 1.0;
        is_serif = false;
    } else if !is_sfx {
        thickness = thickness.min(0.095);
    }

    TypographyGeometry {
        thickness,
        variation,
        slant,
        nib_contrast,
        aspect,
        is_serif,
        core_ink,
    }
}
