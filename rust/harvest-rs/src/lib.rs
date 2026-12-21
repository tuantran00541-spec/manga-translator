//! Rust proof ports of manga-translator harvest/render hot loops.
//! Targets (app/render/harvest_font.py @ 6d05f44ca):
//!   - render_glyph_alpha stamp loop  -> stamp_canvas / stamp_batch
//!   - _stroke_alpha stamp loop       -> stroke_canvas
//!   - _skeleton_graph+_trace_skeleton -> trace_skeleton (numpy-direct, one crossing)
//!   - _merged_strokes                -> merged_strokes (setorder | sorted modes)
//!   - _split_word_chars_dp           -> split_dp_cuts
//! Float op order mirrors the Python source; Python round() is half-even
//! (f64::round_ties_even). Stamp AA uses cv2-extracted templates (templates.rs)
//! with round-to-nearest alpha blending (cv2's exact blend is not a fixed
//! per-pixel alpha function; measured max err 2/255 on the ss canvas).

mod templates;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::HashSet;

const RADIUS_MIN: f64 = 0.6;
const RADIUS_SHRINK: f64 = 0.65;

#[inline]
fn blend1024(bg: u8, a: u16) -> u8 {
    // (255*A + bg*(1024-A) + 512) >> 10
    let a = a as u32;
    let bg = bg as u32;
    ((255 * a + bg * (1024 - a) + 512) >> 10) as u8
}

#[inline]
fn stamp(canvas: &mut [u8], cw: i64, ch: i64, cx: i64, cy: i64, r: i64) -> Result<(), String> {
    if r < 1 {
        return Ok(());
    }
    if r > templates::RMAX {
        return Err(format!("radius {r} > {}", templates::RMAX));
    }
    let rows = templates::TEMPLATES[(r - 1) as usize];
    for &(dy, fx0, fx1, edges) in rows {
        let y = cy + dy as i64;
        if y < 0 || y >= ch {
            continue;
        }
        let base = (y * cw) as usize;
        if fx1 >= fx0 {
            let x0 = (cx + fx0 as i64).max(0);
            let x1 = (cx + fx1 as i64).min(cw - 1);
            if x1 >= x0 {
                for x in x0..=x1 {
                    canvas[base + x as usize] = 255;
                }
            }
        }
        for &(dx, a1, a2) in edges {
            let x = cx + dx as i64;
            if x >= 0 && x < cw {
                let idx = base + x as usize;
                canvas[idx] = blend1024(blend1024(canvas[idx], a1), a2);
            }
        }
    }
    Ok(())
}

#[inline]
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// render_glyph_alpha stamp loop for one glyph.
/// pts: flat f64 (x,y)*N in glyph-box coords; widths: f64 N;
/// starts: i64 M+1 stroke point ranges. Canvas is (h*ss) x (w*ss).
fn stamp_one(
    pts: &[f64],
    widths: &[f64],
    starts: &[i64],
    scale: f64,
    pad: i64,
    ss: i64,
    h: i64,
    w: i64,
) -> Result<Vec<u8>, String> {
    let cw = w * ss;
    let ch = h * ss;
    let mut canvas = vec![0u8; (cw * ch) as usize];
    let ssf = ss as f64;
    let padf = pad as f64;
    for s in 0..starts.len() - 1 {
        let a = starts[s] as usize;
        let b = starts[s + 1] as usize;
        let n = b - a;
        if n == 0 {
            continue;
        }
        // ptl = ((pts*scale + pad) * ss); wl = widths*scale
        let px = |i: usize| (pts[2 * (a + i)] * scale + padf) * ssf;
        let py = |i: usize| (pts[2 * (a + i) + 1] * scale + padf) * ssf;
        let wl = |i: usize| widths[a + i] * scale;
        if n == 1 {
            let r_out = RADIUS_MIN.max(wl(0) / 2.0 - RADIUS_SHRINK);
            let r = 1.max(py_round(r_out * ssf));
            stamp(&mut canvas, cw, ch, py_round(px(0)), py_round(py(0)), r)?;
            continue;
        }
        for i in 0..n - 1 {
            let (x0, y0) = (px(i), py(i));
            let (x1, y1) = (px(i + 1), py(i + 1));
            let (w0, w1) = (wl(i), wl(i + 1));
            let dist = (x1 - x0).hypot(y1 - y0);
            let denom = (1.0f64).max(w0.min(w1) * ssf * 0.35);
            let nsub = 1.max((dist / denom) as i64);
            let (dx, dy, dw) = (x1 - x0, y1 - y0, w1 - w0);
            let inv = 1.0 / nsub as f64;
            for k in 0..=nsub {
                let u = k as f64 * inv;
                let r_out = RADIUS_MIN.max((w0 + dw * u) / 2.0 - RADIUS_SHRINK);
                let r = 1.max(py_round(r_out * ssf));
                stamp(
                    &mut canvas,
                    cw,
                    ch,
                    py_round(x0 + dx * u),
                    py_round(y0 + dy * u),
                    r,
                )?;
            }
        }
    }
    Ok(canvas)
}

fn buf_f64(py: Python<'_>, b: &PyBuffer<f64>) -> PyResult<Vec<f64>> {
    b.to_vec(py)
}
fn buf_i64(py: Python<'_>, b: &PyBuffer<i64>) -> PyResult<Vec<i64>> {
    b.to_vec(py)
}
fn buf_u8(py: Python<'_>, b: &PyBuffer<u8>) -> PyResult<Vec<u8>> {
    b.to_vec(py)
}

#[pyfunction]
fn stamp_canvas(
    py: Python<'_>,
    pts: PyBuffer<f64>,
    widths: PyBuffer<f64>,
    starts: PyBuffer<i64>,
    scale: f64,
    pad: i64,
    ss: i64,
    h: i64,
    w: i64,
) -> PyResult<Py<PyBytes>> {
    let canvas = stamp_one(&buf_f64(py, &pts)?, &buf_f64(py, &widths)?, &buf_i64(py, &starts)?, scale, pad, ss, h, w)
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &canvas).unbind())
}

/// Batched stamp: many glyphs, one crossing. Per-glyph params in flat arrays:
/// gparams f64: [scale, pad, ss, h, w] * G; gstarts i64 G+1 = stroke-index ranges
/// into the shared starts array. Returns concatenated canvases + sizes (i64 pairs).
#[pyfunction]
fn stamp_batch(
    py: Python<'_>,
    pts: PyBuffer<f64>,
    widths: PyBuffer<f64>,
    starts: PyBuffer<i64>,
    gstarts: PyBuffer<i64>,
    gparams: PyBuffer<f64>,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    let pts = buf_f64(py, &pts)?;
    let widths = buf_f64(py, &widths)?;
    let starts = buf_i64(py, &starts)?;
    let gstarts = buf_i64(py, &gstarts)?;
    let gparams = buf_f64(py, &gparams)?;
    let mut out: Vec<u8> = Vec::new();
    let mut sizes: Vec<i64> = Vec::new();
    for g in 0..gstarts.len() - 1 {
        let sa = gstarts[g] as usize;
        let sb = gstarts[g + 1] as usize;
        let sub_starts = &starts[sa..=sb];
        let (scale, pad, ss, h, w) = (
            gparams[5 * g],
            gparams[5 * g + 1] as i64,
            gparams[5 * g + 2] as i64,
            gparams[5 * g + 3] as i64,
            gparams[5 * g + 4] as i64,
        );
        let canvas = stamp_one(&pts, &widths, sub_starts, scale, pad, ss, h, w)
            .map_err(PyValueError::new_err)?;
        sizes.push(h * ss);
        sizes.push(w * ss);
        out.extend_from_slice(&canvas);
    }
    let sizes_bytes: Vec<u8> = sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok((PyBytes::new(py, &out).unbind(), PyBytes::new(py, &sizes_bytes).unbind()))
}

/// _stroke_alpha kernel: pts flat f64, starts i64 M+1, widths f64 M (per stroke).
#[pyfunction]
fn stroke_canvas(
    py: Python<'_>,
    pts: PyBuffer<f64>,
    starts: PyBuffer<i64>,
    widths: PyBuffer<f64>,
    h: i64,
    w: i64,
    ss: i64,
) -> PyResult<Py<PyBytes>> {
    let pts = buf_f64(py, &pts)?;
    let starts = buf_i64(py, &starts)?;
    let widths = buf_f64(py, &widths)?;
    let ssf = ss as f64;
    let cw = w * ss;
    let ch = h * ss;
    let mut canvas = vec![0u8; (cw * ch) as usize];
    for s in 0..starts.len() - 1 {
        let a = starts[s] as usize;
        let b = starts[s + 1] as usize;
        let n = b - a;
        if n < 2 {
            continue;
        }
        let wdt = (1.0f64).max(widths[s] * ssf);
        let r = 1.max(py_round(wdt / 2.0));
        for i in 0..n - 1 {
            let x0 = pts[2 * (a + i)] * ssf;
            let y0 = pts[2 * (a + i) + 1] * ssf;
            let x1 = pts[2 * (a + i + 1)] * ssf;
            let y1 = pts[2 * (a + i + 1) + 1] * ssf;
            let dist = (x1 - x0).hypot(y1 - y0);
            let nsub = 1.max((dist / (1.0f64).max(wdt * 0.35)) as i64);
            for k in 0..=nsub {
                let u = k as f64 / nsub as f64;
                let cx = x0 + (x1 - x0) * u;
                let cy = y0 + (y1 - y0) * u;
                stamp(&mut canvas, cw, ch, py_round(cx), py_round(cy), r)
                    .map_err(PyValueError::new_err)?;
            }
        }
    }
    Ok(PyBytes::new(py, &canvas).unbind())
}

// ---------------------------------------------------------------------------
// Skeleton graph / trace / merged strokes
// ---------------------------------------------------------------------------

struct Graph {
    pts: Vec<(i64, i64)>, // (y, x), row-major like np.argwhere
    neigh: Vec<Vec<i64>>,
}

fn skeleton_graph(skel: &[u8], h: i64, w: i64) -> Graph {
    let mut idx = vec![-1i64; (h * w) as usize];
    let mut pts: Vec<(i64, i64)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if skel[(y * w + x) as usize] > 0 {
                idx[(y * w + x) as usize] = pts.len() as i64;
                pts.push((y, x));
            }
        }
    }
    let mut neigh: Vec<Vec<i64>> = Vec::with_capacity(pts.len());
    for &(y, x) in &pts {
        let mut nb = Vec::new();
        for dy in -1..=1i64 {
            for dx in -1..=1i64 {
                if dy == 0 && dx == 0 {
                    continue;
                }
                let (yy, xx) = (y + dy, x + dx);
                if yy >= 0 && yy < h && xx >= 0 && xx < w {
                    let v = idx[(yy * w + xx) as usize];
                    if v >= 0 {
                        nb.push(v);
                    }
                }
            }
        }
        neigh.push(nb);
    }
    Graph { pts, neigh }
}

#[inline]
fn ek(a: i64, b: i64) -> (i64, i64) {
    (a.min(b), a.max(b))
}

fn trace_paths(g: &Graph, starts: &[i64]) -> Vec<Vec<i64>> {
    let deg: Vec<i64> = g.neigh.iter().map(|n| n.len() as i64).collect();
    let mut visited: HashSet<(i64, i64)> = HashSet::new();
    let mut lines: Vec<Vec<i64>> = Vec::new();
    for &s in starts {
        for &nb in &g.neigh[s as usize] {
            if visited.contains(&ek(s, nb)) {
                continue;
            }
            let mut path = vec![s, nb];
            visited.insert(ek(s, nb));
            let (mut prev, mut cur) = (s, nb);
            while deg[cur as usize] == 2 {
                let nxt: Vec<i64> = g.neigh[cur as usize]
                    .iter()
                    .copied()
                    .filter(|&q| q != prev)
                    .collect();
                if nxt.is_empty() {
                    break;
                }
                let q = nxt[0];
                if visited.contains(&ek(cur, q)) {
                    break;
                }
                visited.insert(ek(cur, q));
                path.push(q);
                prev = cur;
                cur = q;
            }
            lines.push(path);
        }
    }
    lines
}

fn paths_to_xy(g: &Graph, paths: &[Vec<i64>]) -> (Vec<f64>, Vec<i64>) {
    let mut flat: Vec<f64> = Vec::new();
    let mut offs: Vec<i64> = vec![0];
    for p in paths {
        for &i in p {
            let (y, x) = g.pts[i as usize];
            flat.push(x as f64);
            flat.push(y as f64);
        }
        offs.push(flat.len() as i64 / 2);
    }
    (flat, offs)
}

fn pack_xy(py: Python<'_>, flat: &[f64], offs: &[i64]) -> (Py<PyBytes>, Py<PyBytes>) {
    let fb: Vec<u8> = flat.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ob: Vec<u8> = offs.iter().flat_map(|v| v.to_le_bytes()).collect();
    (PyBytes::new(py, &fb).unbind(), PyBytes::new(py, &ob).unbind())
}

#[pyfunction]
fn trace_skeleton(
    py: Python<'_>,
    skel: PyBuffer<u8>,
    h: i64,
    w: i64,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    let skel = buf_u8(py, &skel)?;
    let g = skeleton_graph(&skel, h, w);
    if g.pts.is_empty() {
        return Ok(pack_xy(py, &[], &[0]));
    }
    let deg: Vec<i64> = g.neigh.iter().map(|n| n.len() as i64).collect();
    let mut starts: Vec<i64> = (0..g.pts.len() as i64)
        .filter(|&i| deg[i as usize] != 2)
        .collect();
    if starts.is_empty() {
        starts = vec![0];
    }
    let lines = trace_paths(&g, &starts);
    let (flat, offs) = paths_to_xy(&g, &lines);
    Ok(pack_xy(py, &flat, &offs))
}

/// CPython set iteration order for a set built by inserting `items` (non-negative
/// ints, ascending) into an empty set. Simulates CPython's open-addressing set:
/// perturb probing, growth when fill*5 >= mask*3 to smallest pow2 >= used*4
/// (used*2 above 50000), reinsertion in old-slot order. Iteration = slot order.
fn cpython_int_set_order(items: &[i64]) -> Vec<i64> {
    // Exact CPython set probing (Objects/setobject.c): blocks of up to 10
    // linear probes (i..i+9 when i+9<=mask), then perturb jump from block i.
    fn find_slot(table: &[i64], mask: usize, key: i64) -> usize {
        let mut i = (key as usize) & mask;
        let mut perturb = key as usize;
        loop {
            let mut probes: i64 = if i + 9 <= mask { 9 } else { 0 };
            let mut e = i;
            loop {
                if table[e] == -1 || table[e] == key {
                    return e;
                }
                e += 1;
                if probes == 0 {
                    break;
                }
                probes -= 1;
            }
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & mask;
        }
    }
    let mut size: usize = 8;
    let mut table: Vec<i64> = vec![-1; size];
    let mut used: usize = 0;
    let mut fill: usize = 0;
    for &key in items {
        let mask = size - 1;
        let e = find_slot(&table, mask, key);
        if table[e] == key {
            continue;
        }
        table[e] = key;
        fill += 1;
        used += 1;
        if fill * 5 >= mask * 3 {
            let minused = used * 4;
            let mut newsize: usize = 8;
            while newsize <= minused {
                newsize <<= 1;
            }
            let mut nt = vec![-1i64; newsize];
            let nmask = newsize - 1;
            for &v in table.iter() {
                if v != -1 {
                    let s = find_slot(&nt, nmask, v);
                    nt[s] = v;
                }
            }
            table = nt;
            size = newsize;
        }
    }
    table.into_iter().filter(|&v| v != -1).collect()
}

fn end_dir(g: &Graph, path: &[i64], at_start: bool) -> (f64, f64) {
    let (a, b) = if at_start {
        (
            g.pts[path[0] as usize],
            g.pts[path[2.min(path.len() - 1)] as usize],
        )
    } else {
        (
            g.pts[path[path.len() - 1] as usize],
            g.pts[path[path.len().saturating_sub(3)] as usize],
        )
    };
    let v = (b.0 as f64 - a.0 as f64, b.1 as f64 - a.1 as f64);
    let n = v.0.hypot(v.1);
    if n > 0.0 {
        (v.0 / n, v.1 / n)
    } else {
        v
    }
}

#[pyfunction]
fn merged_strokes(
    py: Python<'_>,
    skel: PyBuffer<u8>,
    h: i64,
    w: i64,
    sorted_mode: bool,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    let skel = buf_u8(py, &skel)?;
    let g = skeleton_graph(&skel, h, w);
    if g.pts.is_empty() {
        return Ok(pack_xy(py, &[], &[0]));
    }
    let deg: Vec<i64> = g.neigh.iter().map(|n| n.len() as i64).collect();
    let special: Vec<i64> = (0..g.pts.len() as i64)
        .filter(|&i| deg[i as usize] != 2)
        .collect();
    let starts: Vec<i64> = if special.is_empty() {
        vec![0]
    } else if sorted_mode {
        special.clone()
    } else {
        cpython_int_set_order(&special)
    };
    let edges = trace_paths(&g, &starts);
    if special.is_empty() {
        let (flat, offs) = paths_to_xy(&g, &edges);
        return Ok(pack_xy(py, &flat, &offs));
    }
    // inc: insertion-ordered map node -> [(edge, end)]
    let mut inc: Vec<(i64, Vec<(i64, i64)>)> = Vec::new();
    for (ei, e) in edges.iter().enumerate() {
        for (end, node) in [(0i64, e[0]), (1i64, e[e.len() - 1])] {
            if deg[node as usize] >= 3 {
                if let Some(slot) = inc.iter_mut().find(|(n, _)| *n == node) {
                    slot.1.push((ei as i64, end));
                } else {
                    inc.push((node, vec![(ei as i64, end)]));
                }
            }
        }
    }
    let mut link: std::collections::HashMap<(i64, i64), (i64, i64)> =
        std::collections::HashMap::new();
    for (_, lst) in &inc {
        let mut remaining: Vec<(i64, i64)> = lst.clone();
        while remaining.len() >= 2 {
            let mut best: Option<(f64, usize, usize)> = None;
            for x in 0..remaining.len() {
                for y in x + 1..remaining.len() {
                    let (ex, ax) = remaining[x];
                    let (ey, ay) = remaining[y];
                    if ex == ey {
                        continue;
                    }
                    let dxv = end_dir(&g, &edges[ex as usize], ax == 0);
                    let dyv = end_dir(&g, &edges[ey as usize], ay == 0);
                    let dot = dxv.0 * dyv.0 + dxv.1 * dyv.1;
                    if best.is_none() || dot < best.unwrap().0 {
                        best = Some((dot, x, y));
                    }
                }
            }
            match best {
                None => break,
                Some((dot, _, _)) if dot >= -0.2 => break,
                Some((_, x, y)) => {
                    let (ex, ax) = remaining[x];
                    let (ey, ay) = remaining[y];
                    link.insert((ex, ax), (ey, ay));
                    link.insert((ey, ay), (ex, ax));
                    remaining = remaining
                        .iter()
                        .enumerate()
                        .filter(|(k, _)| *k != x && *k != y)
                        .map(|(_, &r)| r)
                        .collect();
                }
            }
        }
    }
    let mut used: HashSet<i64> = HashSet::new();
    let mut strokes: Vec<Vec<i64>> = Vec::new();
    for ei in 0..edges.len() as i64 {
        if used.contains(&ei) {
            continue;
        }
        let mut chain: Vec<i64> = vec![ei];
        used.insert(ei);
        let (mut cur_e, mut cur_end) = (ei, 1i64);
        while let Some(&(ne, nend)) = link.get(&(cur_e, cur_end)) {
            if used.contains(&ne) {
                break;
            }
            chain.push(ne);
            used.insert(ne);
            cur_e = ne;
            cur_end = 1 - nend;
        }
        let (mut cur_e, mut cur_end) = (ei, 0i64);
        while let Some(&(ne, nend)) = link.get(&(cur_e, cur_end)) {
            if used.contains(&ne) {
                break;
            }
            chain.insert(0, ne);
            used.insert(ne);
            cur_e = ne;
            cur_end = 1 - nend;
        }
        let mut pts: Vec<i64> = Vec::new();
        for &eidx in &chain {
            let mut e = edges[eidx as usize].clone();
            if !pts.is_empty() && e[0] != pts[pts.len() - 1] {
                e.reverse();
            }
            if pts.is_empty() {
                pts.extend_from_slice(&e);
            } else {
                pts.extend_from_slice(&e[1..]);
            }
        }
        if pts.len() >= 2 {
            strokes.push(pts);
        }
    }
    let (flat, offs) = paths_to_xy(&g, &strokes);
    Ok(pack_xy(py, &flat, &offs))
}

// ---------------------------------------------------------------------------
// _split_word_chars_dp: returns cuts (bounds incl 0 and W) or None
// ---------------------------------------------------------------------------

#[pyfunction]
fn split_dp_cuts(
    py: Python<'_>,
    mask: PyBuffer<u8>,
    h: i64,
    w: i64,
    n_chars: i64,
) -> PyResult<Option<Vec<i64>>> {
    let m = buf_u8(py, &mask)?;
    let (hh, ww) = (h as usize, w as usize);
    let ink_total: i64 = m.iter().map(|&v| (v > 0) as i64).sum();
    if n_chars <= 0 || w < n_chars * 2 || ink_total < 3 {
        return Ok(None);
    }
    // colsum f64
    let mut colsum = vec![0f64; ww];
    for y in 0..hh {
        for x in 0..ww {
            if m[y * ww + x] > 0 {
                colsum[x] += 1.0;
            }
        }
    }
    // smooth = convolve(edge-pad colsum, [1/3,1/3,1/3], valid)
    let k = 1.0f64 / 3.0;
    let mut smooth = vec![0f64; ww];
    for x in 0..ww {
        let c0 = colsum[x.saturating_sub(1)];
        let c1 = colsum[x];
        let c2 = colsum[(x + 1).min(ww - 1)];
        smooth[x] = c0 * k + c1 * k + c2 * k;
    }
    // 8-connected components (labeling-invariant use only)
    let mut lbl = vec![0i64; hh * ww];
    let mut cur = 0i64;
    let mut stack: Vec<usize> = Vec::new();
    for s in 0..hh * ww {
        if m[s] == 0 || lbl[s] != 0 {
            continue;
        }
        cur += 1;
        lbl[s] = cur;
        stack.push(s);
        while let Some(p) = stack.pop() {
            let (py, px) = (p / ww, p % ww);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let (yy, xx) = (py as i64 + dy, px as i64 + dx);
                    if yy >= 0 && yy < h && xx >= 0 && xx < w {
                        let q = yy as usize * ww + xx as usize;
                        if m[q] > 0 && lbl[q] == 0 {
                            lbl[q] = cur;
                            stack.push(q);
                        }
                    }
                }
            }
        }
    }
    // cross_pen[b] = |labels(col b-1) ∩ labels(col b)|
    let mut cross_pen = vec![0f64; ww + 1];
    for b in 1..ww {
        let mut left: HashSet<i64> = HashSet::new();
        let mut right: HashSet<i64> = HashSet::new();
        for y in 0..hh {
            let l = lbl[y * ww + b - 1];
            if l > 0 {
                left.insert(l);
            }
            let r = lbl[y * ww + b];
            if r > 0 {
                right.insert(r);
            }
        }
        cross_pen[b] = left.intersection(&right).count() as f64;
    }
    // candidates
    let mut cand: Vec<i64> = Vec::new();
    for x in 1..ww {
        let is_min = smooth[x] <= smooth[x - 1] && (x == ww - 1 || smooth[x] <= smooth[x + 1]);
        if is_min || colsum[x] == 0.0 {
            cand.push(x as i64);
        }
    }
    if cand.len() > 48 {
        let mut by_smooth = cand.clone();
        by_smooth.sort_by(|&a, &b| {
            smooth[a as usize]
                .partial_cmp(&smooth[b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        cand = by_smooth[..48].to_vec();
        cand.sort_unstable();
    }
    let mut bounds: Vec<i64> = vec![0];
    bounds.extend_from_slice(&cand);
    bounds.push(w);
    bounds.sort_unstable();
    bounds.dedup();
    let exp_w = w as f64 / n_chars as f64;
    let mut ink_prefix = vec![0f64; ww + 1];
    for x in 0..ww {
        ink_prefix[x + 1] = ink_prefix[x] + colsum[x];
    }
    const INF: f64 = 1e18;
    let bnd = bounds.len();
    let nc = n_chars as usize;
    let mut dp = vec![vec![INF; bnd]; nc + 1];
    let mut par = vec![vec![-1i64; bnd]; nc + 1];
    dp[0][0] = 0.0;
    let denom_w = (1.0f64).max(exp_w);
    let denom_h = (1.0f64).max(h as f64);
    for kk in 1..=nc {
        for j in 1..bnd {
            let b = bounds[j];
            for i in 0..j {
                if dp[kk - 1][i] >= INF {
                    continue;
                }
                let a = bounds[i];
                let wd = b - a;
                if wd < 2 || ink_prefix[b as usize] - ink_prefix[a as usize] < 3.0 {
                    continue;
                }
                let t = (wd as f64 - exp_w) / denom_w;
                let width_cost = t * t * 2.0;
                let mut cut_cost = 0.0;
                if b < w {
                    cut_cost = (smooth[b as usize] / denom_h) * 3.0 + cross_pen[b as usize] * 0.8;
                }
                let cost = dp[kk - 1][i] + width_cost + cut_cost;
                if cost < dp[kk][j] {
                    dp[kk][j] = cost;
                    par[kk][j] = i as i64;
                }
            }
        }
    }
    if dp[nc][bnd - 1] >= INF {
        return Ok(None);
    }
    let mut cuts: Vec<i64> = Vec::new();
    let mut j = bnd - 1;
    for kk in (1..=nc).rev() {
        let i = par[kk][j];
        cuts.push(bounds[i as usize]);
        j = i as usize;
    }
    cuts.sort_unstable();
    cuts.push(w);
    Ok(Some(cuts))
}

/// Improved boundary: strokes passed as a list of (pts, widths) buffers;
/// concatenation + pad/W/H computation happen in Rust. Returns
/// (canvas_bytes, pad, h, w) with canvas (h*ss) x (w*ss).
#[pyfunction]
fn stamp_canvas2(
    py: Python<'_>,
    strokes: Vec<(PyBuffer<f64>, PyBuffer<f64>)>,
    target_h: i64,
    glyph_h: i64,
    glyph_w: i64,
    ss: i64,
) -> PyResult<(Py<PyBytes>, i64, i64, i64)> {
    let scale = target_h as f64 / (1.max(glyph_h)) as f64;
    let mut pts: Vec<f64> = Vec::new();
    let mut widths: Vec<f64> = Vec::new();
    let mut starts: Vec<i64> = vec![0];
    let mut max_r = 0.0f64;
    for (pb, wb) in &strokes {
        let p = buf_f64(py, pb)?;
        let w = buf_f64(py, wb)?;
        for &v in &w {
            let r = v * scale / 2.0;
            if r > max_r {
                max_r = r;
            }
        }
        pts.extend_from_slice(&p);
        widths.extend_from_slice(&w);
        starts.push(starts[starts.len() - 1] + (p.len() / 2) as i64);
    }
    let pad = max_r.ceil() as i64 + 1;
    let w0 = 4.max(py_round(glyph_w as f64 * scale));
    let w = w0 + 2 * pad;
    let h = target_h + 2 * pad;
    let canvas = stamp_one(&pts, &widths, &starts, scale, pad, ss, h, w)
        .map_err(PyValueError::new_err)?;
    Ok((PyBytes::new(py, &canvas).unbind(), pad, h, w))
}


// ---------------------------------------------------------------------------
// _render_ellipse (fidelity lane): densify+seed, then field eval after cv2 DT
// ---------------------------------------------------------------------------

fn interp_linspace(fp: &[f64], m: usize) -> Vec<f64> {
    // np.interp(np.linspace(0, n-1, m), np.arange(n), fp)
    let n = fp.len();
    if n == 0 || m == 0 {
        return vec![0.0; m];
    }
    if n == 1 {
        return vec![fp[0]; m];
    }
    let step = (n - 1) as f64 / (m - 1).max(1) as f64;
    let mut out = Vec::with_capacity(m);
    for j in 0..m {
        let x = if m == 1 {
            0.0
        } else if j == m - 1 {
            (n - 1) as f64
        } else {
            j as f64 * step
        };
        if x <= 0.0 {
            out.push(fp[0]);
        } else if x >= (n - 1) as f64 {
            out.push(fp[n - 1]);
        } else {
            let i = x.floor() as usize;
            let slope = fp[i + 1] - fp[i];
            out.push(fp[i] + slope * (x - i as f64));
        }
    }
    out
}

type StrokeBufs = (
    PyBuffer<f64>, // pts (n,2)
    PyBuffer<f64>, // left
    PyBuffer<f64>, // right
    PyBuffer<f64>, // normals (n,2)
    PyBuffer<f64>, // r0 (empty if None)
    PyBuffer<f64>, // darkness (empty if None)
);

#[pyfunction]
fn ellipse_seed(
    py: Python<'_>,
    strokes: Vec<StrokeBufs>,
    scale: f64,
    pad: i64,
    ss: i64,
    hs: i64,
    ws: i64,
) -> PyResult<(
    Py<PyBytes>,
    Py<PyBytes>,
    Py<PyBytes>,
    Py<PyBytes>,
    Py<PyBytes>,
    Py<PyBytes>,
    Py<PyBytes>,
)> {
    let ssf = ss as f64;
    let padf = pad as f64;
    let mut idmap = vec![-1i32; (hs * ws) as usize];
    let mut centers: Vec<f64> = Vec::new();
    let mut normals_l: Vec<f64> = Vec::new();
    let mut offs: Vec<f64> = Vec::new();
    let mut aa: Vec<f64> = Vec::new();
    let mut bb: Vec<f64> = Vec::new();
    let mut dark: Vec<f64> = Vec::new();
    let mut sid: i32 = 0;
    for (pb, lb, rb, nb, r0b, db) in &strokes {
        let pts = buf_f64(py, pb)?;
        let left = buf_f64(py, lb)?;
        let right = buf_f64(py, rb)?;
        let normals = buf_f64(py, nb)?;
        let r0 = buf_f64(py, r0b)?;
        let darkness = buf_f64(py, db)?;
        let n = left.len();
        if n == 0 {
            continue;
        }
        // _densify(spacing=1.0)
        let mut dp: Vec<f64> = Vec::new();
        let mut dl: Vec<f64> = Vec::new();
        let mut dr: Vec<f64> = Vec::new();
        let mut dn: Vec<f64> = Vec::new();
        for i in 0..n - 1 {
            let (x0, y0) = (pts[2 * i], pts[2 * i + 1]);
            let (x1, y1) = (pts[2 * i + 2], pts[2 * i + 3]);
            let dist = (x1 - x0).hypot(y1 - y0);
            let nsub = 1.max(dist.ceil() as i64);
            for k in 0..nsub {
                let u = k as f64 / nsub as f64;
                dp.push(x0 + (x1 - x0) * u);
                dp.push(y0 + (y1 - y0) * u);
                dl.push(left[i] + (left[i + 1] - left[i]) * u);
                dr.push(right[i] + (right[i + 1] - right[i]) * u);
                let nvx = normals[2 * i] + (normals[2 * i + 2] - normals[2 * i]) * u;
                let nvy = normals[2 * i + 1] + (normals[2 * i + 3] - normals[2 * i + 1]) * u;
                let nn = nvx.hypot(nvy);
                if nn > 0.0 {
                    dn.push(nvx / nn);
                    dn.push(nvy / nn);
                } else {
                    dn.push(normals[2 * i]);
                    dn.push(normals[2 * i + 1]);
                }
            }
        }
        dp.push(pts[2 * (n - 1)]);
        dp.push(pts[2 * (n - 1) + 1]);
        dl.push(left[n - 1]);
        dr.push(right[n - 1]);
        dn.push(normals[2 * (n - 1)]);
        dn.push(normals[2 * (n - 1) + 1]);
        let m = dl.len();
        let r0d: Vec<f64> = if !r0.is_empty() {
            interp_linspace(&r0, m)
        } else {
            (0..m).map(|j| (dl[j] + dr[j]) / 2.0).collect()
        };
        let darkd: Vec<f64> = if !darkness.is_empty() {
            interp_linspace(&darkness, m)
        } else {
            Vec::new()
        };
        for j in 0..m {
            let (x, y) = (dp[2 * j], dp[2 * j + 1]);
            let (l, r) = (dl[j], dr[j]);
            let (nx, ny) = (dn[2 * j], dn[2 * j + 1]);
            let rr = r0d[j];
            let cx = (x * scale + padf) * ssf;
            let cy = (y * scale + padf) * ssf;
            let xi = py_round(cx).clamp(0, ws - 1);
            let yi = py_round(cy).clamp(0, hs - 1);
            let idx = (yi * ws + xi) as usize;
            if idmap[idx] >= 0 {
                continue;
            }
            idmap[idx] = sid;
            centers.push(cx);
            centers.push(cy);
            normals_l.push(nx);
            normals_l.push(ny);
            offs.push((r - l) / 2.0 * scale * ssf);
            aa.push((0.8f64).max((l + r) / 2.0 * scale * ssf));
            bb.push((1.2f64).max(rr * 0.9 * scale * ssf));
            dark.push(if darkd.is_empty() { 1.0 } else { darkd[j] });
            sid += 1;
        }
    }
    let pack32 = |v: &[i32]| -> Py<PyBytes> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        PyBytes::new(py, &b).unbind()
    };
    let pack64 = |v: &[f64]| -> Py<PyBytes> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        PyBytes::new(py, &b).unbind()
    };
    Ok((
        pack32(&idmap),
        pack64(&centers),
        pack64(&normals_l),
        pack64(&offs),
        pack64(&aa),
        pack64(&bb),
        pack64(&dark),
    ))
}

#[pyfunction]
fn ellipse_field(
    py: Python<'_>,
    idmap: PyBuffer<i32>,
    labels: PyBuffer<i32>,
    centers: PyBuffer<f64>,
    normals_l: PyBuffer<f64>,
    offs: PyBuffer<f64>,
    aa: PyBuffer<f64>,
    bb: PyBuffer<f64>,
    dark: PyBuffer<f64>,
    hs: i64,
    ws: i64,
    darkness: bool,
) -> PyResult<Py<PyBytes>> {
    let idmap = idmap.to_vec(py)?;
    let labels = labels.to_vec(py)?;
    let centers = buf_f64(py, &centers)?;
    let normals_l = buf_f64(py, &normals_l)?;
    let offs = buf_f64(py, &offs)?;
    let aa = buf_f64(py, &aa)?;
    let bb = buf_f64(py, &bb)?;
    let dark = buf_f64(py, &dark)?;
    // coords = argwhere(idmap >= 0) row-major; ids = idmap[coords[clip(label-1)]]
    let mut coords: Vec<usize> = Vec::new();
    for (i, &v) in idmap.iter().enumerate() {
        if v >= 0 {
            coords.push(i);
        }
    }
    let nc = coords.len() as i64;
    let mut out_f32: Vec<u8> = Vec::new();
    let mut out_u8: Vec<u8> = Vec::new();
    if darkness {
        out_f32 = vec![0u8; (hs * ws * 4) as usize];
    } else {
        out_u8 = vec![0u8; (hs * ws) as usize];
    }
    for y in 0..hs {
        for x in 0..ws {
            let p = (y * ws + x) as usize;
            let li = (labels[p] as i64 - 1).clamp(0, nc - 1);
            let id = idmap[coords[li as usize]] as usize;
            let dx = x as f64 - centers[2 * id];
            let dy = y as f64 - centers[2 * id + 1];
            let nx = normals_l[2 * id];
            let ny = normals_l[2 * id + 1];
            let u = dx * nx + dy * ny;
            let v = -dx * ny + dy * nx;
            let tu = (u - offs[id]) / aa[id];
            let tv = v / bb[id];
            let inside = tu * tu + tv * tv <= 1.0;
            if darkness {
                let d = dark[id].clamp(0.15, 1.0);
                let val = ((if inside { 1.0 } else { 0.0 }) * d * 255.0) as f32;
                out_f32[p * 4..p * 4 + 4].copy_from_slice(&val.to_le_bytes());
            } else {
                out_u8[p] = if inside { 1 } else { 0 };
            }
        }
    }
    Ok(PyBytes::new(py, if darkness { &out_f32 } else { &out_u8 }).unbind())
}

#[pymodule]
fn harvest_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stamp_canvas, m)?)?;
    m.add_function(wrap_pyfunction!(stamp_canvas2, m)?)?;
    m.add_function(wrap_pyfunction!(stamp_batch, m)?)?;
    m.add_function(wrap_pyfunction!(stroke_canvas, m)?)?;
    m.add_function(wrap_pyfunction!(trace_skeleton, m)?)?;
    m.add_function(wrap_pyfunction!(merged_strokes, m)?)?;
    m.add_function(wrap_pyfunction!(split_dp_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(ellipse_seed, m)?)?;
    m.add_function(wrap_pyfunction!(ellipse_field, m)?)?;
    Ok(())
}
