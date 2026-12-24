//! ctd_rs — production Rust kernels for the CTD mask path (Shape A adoption,
//! rust-lama-io study 2026-12-21 §5). One PyO3 crossing per kernel; numpy
//! buffers are read zero-copy via the buffer protocol and outputs are
//! written into caller-owned buffers wherever the API allows.
//!
//! Exported surface (minimal, production only):
//!   - ctd_post / CtdPostSession.post — fused letter_mask post chain
//!     (faint letters -> ring bg -> text size -> grow -> edge fragments ->
//!     plate) on a recorded probability map.
//!   - distance_min_into — _distance: sqrt of min squared distance to
//!     k-means centres. Bit-identical to the numpy einsum form.
//!   - blob_pack_into — BGR HWC u8 -> RGB NCHW f32 /255 into a caller
//!     buffer. Bit-exact vs (transpose/255).astype(f32) (division path).
//!   - merge_coarse_prob_into — _merge_coarse_prob elementwise fusion.
//!     Bit-identical to the numpy where() form.
//!   - png_encode — BGR/gray u8 -> PNG bytes (png crate, Fast compression
//!     + adaptive min-sum filter). Decodes pixel-exact; byte delta vs
//!     cv2 PNG compression 1 is image-dependent (+17.9% colour page,
//!     -8.5% gray, measured 2026-12-21).
//!   - rs_threads — size of the shared rayon pool (diagnostics).
//!
//! Parity honesty: ctd_post is tolerance-class, not bit-identical — LAB is
//! float sRGB/D65 (cv2 uses fixed-point, <=~1 unit), distanceTransform is
//! exact Felzenszwalb EDT (cv2 DIST_L2 mask-3 approximates), ellipse
//! dilates become EDT disks (<=1px ring), k-means uses an own xorshift
//! k-means++ stream (cv2.kmeans RNG differs). Measured on the 14 recorded
//! cases: seed IoU 1.0, grown IoU 0.958-0.990. The other kernels are
//! bit-identical / decode-exact as noted above.
//!
//! Threading: one global rayon pool, built once. Size = env
//! MANGA_RS_THREADS if set and parseable (>=1), else
//! min(4, available_parallelism). ORT intra-op threads are separate; the
//! cap keeps the two pools from oversubscribing the machine. All parallel
//! kernels run inside pool.install(...). The GIL is held during calls
//! (inputs are borrowed buffer views); parallelism is internal.

#[cfg(feature = "python")]
use pyo3::buffer::PyBuffer;
#[cfg(feature = "python")]
use pyo3::exceptions::{PyRuntimeError, PyValueError};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;

mod bubble_mask;
mod inpaint_ops;

// ---------- helpers ----------

/// Zero-copy read view over a contiguous numpy buffer (falls back to copy).
#[cfg(feature = "python")]
fn f32_cow<'a>(b: &'a PyBuffer<f32>, py: Python<'_>) -> PyResult<std::borrow::Cow<'a, [f32]>> {
    if b.is_c_contiguous() {
        if let Some(nn) = b.as_slice_ptr() {
            let s = unsafe { std::slice::from_raw_parts(nn.as_ptr() as *const f32, b.item_count()) };
            return Ok(std::borrow::Cow::Borrowed(s));
        }
    }
    Ok(std::borrow::Cow::Owned(b.to_vec(py)?))
}

#[cfg(feature = "python")]
fn u8_cow<'a>(b: &'a PyBuffer<u8>, py: Python<'_>) -> PyResult<std::borrow::Cow<'a, [u8]>> {
    if b.is_c_contiguous() {
        if let Some(nn) = b.as_slice_ptr() {
            let s = unsafe { std::slice::from_raw_parts(nn.as_ptr() as *const u8, b.item_count()) };
            return Ok(std::borrow::Cow::Borrowed(s));
        }
    }
    Ok(std::borrow::Cow::Owned(b.to_vec(py)?))
}

/// Exact squared EDT (Felzenszwalb): distance to nearest zero pixel of `fg`
/// (fg != 0 is foreground), returned as Euclidean distance.
// ---------- shared rayon pool ----------

static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();

fn pool_threads() -> usize {
    if let Ok(v) = std::env::var("MANGA_RS_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n >= 1 {
                return n;
            }
        }
    }
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    avail.min(4).max(1)
}

/// The one global rayon pool. Built once on first use; every parallel
/// kernel in this crate runs inside `pool().install(...)`.
fn pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(pool_threads())
            .thread_name(|i| format!("ctd-rs-{i}"))
            .build()
            .expect("ctd_rs: failed to build rayon pool")
    })
}

/// Direct mutable view over a caller-owned output buffer (no copy, no
/// per-element Cell writes). Errors unless writable + C-contiguous.
#[cfg(feature = "python")]
fn out_mut<'a, T: pyo3::buffer::Element>(buf: &'a PyBuffer<T>, py: Python<'a>) -> PyResult<&'a mut [T]> {
    let _ = py;
    if buf.readonly() {
        return Err(PyValueError::new_err("output buffer is read-only"));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("output buffer not C-contiguous"));
    }
    let nn = buf.as_slice_ptr().ok_or_else(|| PyValueError::new_err("no buffer slice"))?;
    let len = buf.item_count();
    Ok(unsafe { std::slice::from_raw_parts_mut(nn.as_ptr() as *mut T, len) })
}

/// x/255 lookup, bit-exact vs numpy (uint8 / 255).astype(f32): numpy
/// divides in float64 then rounds to f32, so the table is built the same
/// way ((i as f64 / 255.0) as f32).
fn div255_lut() -> [f32; 256] {
    let mut l = [0f32; 256];
    for (i, v) in l.iter_mut().enumerate() {
        *v = (i as f64 / 255.0) as f32;
    }
    l
}

pub fn edt(fg: &[u8], h: usize, w: usize) -> Vec<f32> {
    const INF: f32 = 1e20;
    let mut d = vec![0f32; h * w];
    // columns pass
    let mut f = vec![0f32; h.max(w)];
    let mut dd = vec![0f32; h.max(w)];
    let mut v = vec![0usize; h.max(w)];
    let mut z = vec![0f32; h.max(w) + 1];
    for x in 0..w {
        for y in 0..h {
            f[y] = if fg[y * w + x] == 0 { 0.0 } else { INF };
        }
        edt_1d(&f[..h], &mut dd[..h], &mut v, &mut z);
        for y in 0..h {
            d[y * w + x] = dd[y];
        }
    }
    // rows pass
    for y in 0..h {
        f[..w].copy_from_slice(&d[y * w..y * w + w]);
        edt_1d(&f[..w], &mut dd[..w], &mut v, &mut z);
        d[y * w..y * w + w].copy_from_slice(&dd[..w]);
    }
    for x in d.iter_mut() {
        *x = x.sqrt();
    }
    d
}

pub fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let mut s = ((f[q] + (q * q) as f32) - (f[v[k]] + (v[k] * v[k]) as f32))
            / (2.0 * (q - v[k]) as f32);
        while s <= z[k] {
            k -= 1;
            s = ((f[q] + (q * q) as f32) - (f[v[k]] + (v[k] * v[k]) as f32))
                / (2.0 * (q - v[k]) as f32);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f32::INFINITY;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let dq = q as f32 - v[k] as f32;
        d[q] = dq * dq + f[v[k]];
    }
}

pub fn dilate_disk(mask: &[u8], h: usize, w: usize, r: f32) -> Vec<u8> {
    // dilate by disk radius r == EDT(~mask) <= r. Border: outside
    // counts as 0 (only interior mask pixels are distance sources) —
    // cv2.dilate's effective default, matching every Python dilate
    // call site in ctd_mask.py (all use the default border).
    let inv: Vec<u8> = mask.iter().map(|&m| if m == 0 { 1 } else { 0 }).collect();
    let d = edt(&inv, h, w);
    d.iter().map(|&x| if x <= r { 1 } else { 0 }).collect()
}

pub fn percentile_linear(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p / 100.0) * (sorted.len() - 1) as f32;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = rank - lo as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn median_of(mut vals: Vec<f32>) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        (vals[n / 2 - 1] + vals[n / 2]) * 0.5
    }
}

fn spread_bfs_impl(region: &[u8], open: &[u8], h: usize, w: usize, steps: usize) -> Vec<u8> {
    let mut grown = region.to_vec();
    // passable = open | region0 ; BFS layers from region0, depth <= steps
    let mut dist = vec![u32::MAX; h * w];
    let mut frontier: Vec<usize> = Vec::new();
    for i in 0..h * w {
        if region[i] != 0 {
            dist[i] = 0;
            frontier.push(i);
        }
    }
    let mut depth = 0usize;
    while depth < steps && !frontier.is_empty() {
        let mut next: Vec<usize> = Vec::new();
        for &i in &frontier {
            let y = i / w;
            let x = i % w;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let yy = y as i32 + dy;
                    let xx = x as i32 + dx;
                    if yy < 0 || yy >= h as i32 || xx < 0 || xx >= w as i32 {
                        continue;
                    }
                    let j = yy as usize * w + xx as usize;
                    if dist[j] == u32::MAX && (open[j] != 0 || region[j] != 0) {
                        dist[j] = (depth + 1) as u32;
                        grown[j] = 1;
                        next.push(j);
                    }
                }
            }
        }
        frontier = next;
        depth += 1;
    }
    grown
}

pub fn gaussian_blur(img: &[f32], h: usize, w: usize, sigma: f32) -> Vec<f32> {
    // OpenCV auto ksize: round(sigma*8+1)|1
    let ksize = ((sigma * 8.0 + 1.0).round() as i32) | 1;
    let rad = (ksize / 2) as usize;
    let mut kern = vec![0f32; ksize as usize];
    let mut sum = 0f64;
    for i in 0..ksize as usize {
        let x = i as f64 - rad as f64;
        let v = (-(x * x) / (2.0 * sigma as f64 * sigma as f64)).exp();
        kern[i] = v as f32;
        sum += v;
    }
    for v in kern.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
    let reflect = |idx: i32, n: i32| -> usize {
        let mut i = idx;
        loop {
            if i < 0 {
                i = -i;
            } else if i >= n {
                i = 2 * n - 2 - i;
            } else {
                break;
            }
        }
        i as usize
    };
    let mut tmp = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (ki, &kv) in kern.iter().enumerate() {
                let xx = reflect(x as i32 + ki as i32 - rad as i32, w as i32);
                acc += img[y * w + xx] * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (ki, &kv) in kern.iter().enumerate() {
                let yy = reflect(y as i32 + ki as i32 - rad as i32, h as i32);
                acc += tmp[yy * w + x] * kv;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

pub fn fringe_impl(
    lab: &[f32],
    seed: &[u8],
    region: &[u8],
    h: usize,
    w: usize,
    reach: i32,
    fringe_k: f32,
    fringe_near: f32,
    fringe_fade: f32,
    fringe_tol: f32,
    fringe_flat_share: f32,
    fringe_ink_share: f32,
) -> Vec<u8> {
    let n = h * w;
    let mut width = (3).max((reach as f32 * fringe_near) as i32);
    let far = width.max((reach as f32 * fringe_k) as i32);
    // band = dilate(region, far+2w) & ~dilate(region, far); one EDT serves
    // band and the later gap map: gap = EDT(~region)
    let inv_region: Vec<u8> = region.iter().map(|&r| if r == 0 { 1 } else { 0 }).collect();
    let gap = edt(&inv_region, h, w);
    let mut band: Vec<usize> = Vec::new();
    for i in 0..n {
        if gap[i] > far as f32 && gap[i] <= (far + 2 * width) as f32 {
            band.push(i);
        }
    }
    let seed_any = seed.iter().any(|&s| s != 0);
    if band.len() < 50 || !seed_any {
        return region.to_vec();
    }
    // mode of round(lab/4) over band, lexicographic tie-break (np.unique order)
    let mut hist = vec![0u32; 64 * 64 * 64];
    for &i in &band {
        let b0 = ((lab[i * 3] / 4.0).round_ties_even() as i32).clamp(0, 63) as usize;
        let b1 = ((lab[i * 3 + 1] / 4.0).round_ties_even() as i32).clamp(0, 63) as usize;
        let b2 = ((lab[i * 3 + 2] / 4.0).round_ties_even() as i32).clamp(0, 63) as usize;
        hist[(b0 * 64 + b1) * 64 + b2] += 1;
    }
    let mut best_bin = 0usize;
    let mut best_count = 0u32;
    for (idx, &c) in hist.iter().enumerate() {
        if c > best_count {
            best_count = c;
            best_bin = idx;
        }
    }
    let mut back = [
        (best_bin / (64 * 64)) as f32 * 4.0,
        ((best_bin / 64) % 64) as f32 * 4.0,
        (best_bin % 64) as f32 * 4.0,
    ];
    let norm_to = |back: &[f32; 3]| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let dx = lab[i * 3] - back[0];
                let dy = lab[i * 3 + 1] - back[1];
                let dz = lab[i * 3 + 2] - back[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .collect()
    };
    let mut to_back = norm_to(&back);
    let mut tolerance = fringe_tol;
    let flat_share = band.iter().filter(|&&i| to_back[i] <= fringe_tol).count() as f32 / band.len() as f32;
    if flat_share < fringe_flat_share {
        for c in 0..3 {
            back[c] = median_of(band.iter().map(|&i| lab[i * 3 + c]).collect());
        }
        to_back = norm_to(&back);
        let mut band_vals: Vec<f32> = band.iter().map(|&i| to_back[i]).collect();
        band_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        tolerance = fringe_tol.max(percentile_linear(&band_vals, 75.0));
        width = 0;
    }
    let ink = median_of((0..n).filter(|&i| seed[i] != 0).map(|i| to_back[i]).collect());
    let shade: Vec<u8> = (0..n)
        .map(|i| if to_back[i] > tolerance && to_back[i] < fringe_ink_share * ink { 1 } else { 0 })
        .collect();
    let smooth = gaussian_blur(&to_back, h, w, if width != 0 { 1.0 } else { 2.0 });

    // frontier loop with synchronous layer semantics
    let mut grown = region.to_vec();
    let mut ring: Vec<usize> = Vec::new();
    let mut in_ring = vec![false; n];
    let push_ring = |grown: &[u8], ring: &mut Vec<usize>, in_ring: &mut [bool]| {
        ring.clear();
        for i in 0..n {
            if grown[i] != 0 {
                let y = i / w;
                let x = i % w;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let yy = y as i32 + dy;
                        let xx = x as i32 + dx;
                        if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                            let j = yy as usize * w + xx as usize;
                            if grown[j] == 0 && !in_ring[j] {
                                in_ring[j] = true;
                                ring.push(j);
                            }
                        }
                    }
                }
            }
        }
    };
    push_ring(&grown, &mut ring, &mut in_ring);
    for _ in 0..far {
        let mut admitted: Vec<usize> = Vec::new();
        for &j in &ring {
            if shade[j] == 0 || gap[j] > far as f32 {
                continue;
            }
            // inner = max over 3x3 of (grown ? smooth : 0)
            let y = j / w;
            let x = j % w;
            let mut inner = 0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let yy = y as i32 + dy;
                    let xx = x as i32 + dx;
                    if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                        let k = yy as usize * w + xx as usize;
                        if grown[k] != 0 && smooth[k] > inner {
                            inner = smooth[k];
                        }
                    }
                }
            }
            let fading = gap[j] <= width as f32 || smooth[j] <= inner - fringe_fade;
            if fading {
                admitted.push(j);
            }
        }
        if admitted.is_empty() {
            break;
        }
        for &j in &admitted {
            grown[j] = 1;
            in_ring[j] = false;
        }
        // extend ring from newly grown
        let mut new_ring: Vec<usize> = Vec::new();
        for &j in &ring {
            if grown[j] == 0 {
                new_ring.push(j);
            }
        }
        for &j in &admitted {
            let y = j / w;
            let x = j % w;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let yy = y as i32 + dy;
                    let xx = x as i32 + dx;
                    if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                        let k = yy as usize * w + xx as usize;
                        if grown[k] == 0 && !in_ring[k] {
                            in_ring[k] = true;
                            new_ring.push(k);
                        }
                    }
                }
            }
        }
        ring = new_ring;
    }
    grown
}

pub fn sobel_mag(l: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    let reflect = |idx: i32, n: i32| -> usize {
        let mut i = idx;
        loop {
            if i < 0 {
                i = -i;
            } else if i >= n {
                i = 2 * n - 2 - i;
            } else {
                break;
            }
        }
        i as usize
    };
    let at = |y: i32, x: i32| -> f32 { l[reflect(y, h as i32) * w + reflect(x, w as i32)] };
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let gx = -at(y - 1, x - 1) + at(y - 1, x + 1) - 2.0 * at(y, x - 1) + 2.0 * at(y, x + 1)
                - at(y + 1, x - 1) + at(y + 1, x + 1);
            let gy = -at(y - 1, x - 1) - 2.0 * at(y - 1, x) - at(y - 1, x + 1)
                + at(y + 1, x - 1) + 2.0 * at(y + 1, x) + at(y + 1, x + 1);
            out[y as usize * w + x as usize] = (gx * gx + gy * gy).sqrt();
        }
    }
    out
}

pub fn cc_stats(mask: &[u8], h: usize, w: usize) -> (Vec<i32>, Vec<(usize, usize, usize, usize, usize)>) {
    // 8-connectivity labeling; returns labels (0=bg) and per-label (x,y,w,h,area)
    let n = h * w;
    let mut labels = vec![0i32; n];
    let mut stats: Vec<(usize, usize, usize, usize, usize)> = vec![(0, 0, 0, 0, 0)];
    let mut cur = 0i32;
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..n {
        if mask[i] == 0 || labels[i] != 0 {
            continue;
        }
        cur += 1;
        let (mut minx, mut miny) = (w, h);
        let (mut maxx, mut maxy) = (0usize, 0usize);
        let mut area = 0usize;
        stack.clear();
        stack.push(i);
        labels[i] = cur;
        while let Some(j) = stack.pop() {
            area += 1;
            let y = j / w;
            let x = j % w;
            minx = minx.min(x);
            maxx = maxx.max(x);
            miny = miny.min(y);
            maxy = maxy.max(y);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let yy = y as i32 + dy;
                    let xx = x as i32 + dx;
                    if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                        let k = yy as usize * w + xx as usize;
                        if mask[k] != 0 && labels[k] == 0 {
                            labels[k] = cur;
                            stack.push(k);
                        }
                    }
                }
            }
        }
        stats.push((minx, miny, maxx - minx + 1, maxy - miny + 1, area));
    }
    (labels, stats)
}

// ---------- PyO3 surface ----------

/// BGR HWC u8 -> RGB NCHW f32 /255, writing into a caller-owned buffer
/// (no output copy). Bit-exact vs (transpose(2,0,1)/255).astype(f32).
/// Returns 0 on success.
#[cfg(feature = "python")]
#[pyfunction]
fn blob_pack_into(py: Python<'_>, img: PyBuffer<u8>, out: PyBuffer<f32>, h: usize, w: usize) -> PyResult<i64> {
    let img = u8_cow(&img, py)?;
    let n = h * w;
    if img.len() < n * 3 {
        return Err(PyValueError::new_err("input buffer too small"));
    }
    let dst = out_mut(&out, py)?;
    if dst.len() < n * 3 {
        return Err(PyValueError::new_err("output buffer too small"));
    }
    let lut = div255_lut();
    let src: &[u8] = &img;
    pool().install(|| {
        let (r, rest) = dst[..n * 3].split_at_mut(n);
        let (g, b) = rest.split_at_mut(n);
        // one task per row across all three planes
        let mut rows: Vec<(&mut [f32], &mut [f32], &mut [f32])> = Vec::with_capacity(h);
        let mut rit = r.chunks_mut(w);
        let mut git = g.chunks_mut(w);
        let mut bit = b.chunks_mut(w);
        while let (Some(rr), Some(gg), Some(bb)) = (rit.next(), git.next(), bit.next()) {
            rows.push((rr, gg, bb));
        }
        rows.into_par_iter().enumerate().for_each(|(y, (rr, gg, bb))| {
            let row = y * w;
            for x in 0..w {
                let i = (row + x) * 3;
                rr[x] = lut[src[i + 2] as usize];
                gg[x] = lut[src[i + 1] as usize];
                bb[x] = lut[src[i] as usize];
            }
        });
    });
    Ok(0)
}

/// _merge_coarse_prob into a caller-owned buffer: out = where(fill,
/// coarse, sharp) with fill = (sharp < threshold) & ((coarse >=
/// min_coarse) | ((coarse >= threshold) & (sharp >= 0.08))).
/// Bit-identical to the numpy form. Returns 0 on success.
#[cfg(feature = "python")]
#[pyfunction]
fn merge_coarse_prob_into(
    py: Python<'_>,
    sharp: PyBuffer<f32>,
    coarse: PyBuffer<f32>,
    out: PyBuffer<f32>,
    threshold: f64,
    min_coarse: f64,
) -> PyResult<i64> {
    let s = f32_cow(&sharp, py)?;
    let c = f32_cow(&coarse, py)?;
    let dst = out_mut(&out, py)?;
    let n = s.len().min(c.len()).min(dst.len());
    if n == 0 {
        return Err(PyValueError::new_err("empty buffers"));
    }
    let t = threshold as f32;
    let mc = min_coarse as f32;
    let (sv, cv): (&[f32], &[f32]) = (&s, &c);
    pool().install(|| {
        dst[..n].par_chunks_mut(8192).enumerate().for_each(|(ci, chunk)| {
            let base = ci * 8192;
            for (j, o) in chunk.iter_mut().enumerate() {
                let i = base + j;
                let (a, b) = (sv[i], cv[i]);
                let fill = (a < t) && ((b >= mc) || ((b >= t) && (a >= 0.08f32)));
                *o = if fill { b } else { a };
            }
        });
    });
    Ok(0)
}

/// PNG encode: BGR u8 (channels=3, h*w*3) or gray u8 (channels=1, h*w)
/// -> PNG bytes. png crate Fast compression + adaptive min-sum filter
/// (the coordinator settings). Decodes pixel-exact; byte delta vs cv2
/// PNG compression 1 is image-dependent (measured 2026-12-21: +17.9%
/// on a colour 690x1280 page at 7.8x encode speed, -8.5% on its gray
/// version at 10.3x; the study's +1.6% was over a 146-page set).
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (img, h, w, channels=3))]
fn png_encode(py: Python<'_>, img: PyBuffer<u8>, h: usize, w: usize, channels: usize) -> PyResult<Py<PyBytes>> {
    let src = u8_cow(&img, py)?;
    let (color, data): (png::ColorType, std::borrow::Cow<'_, [u8]>) = match channels {
        1 => {
            if src.len() < h * w {
                return Err(PyValueError::new_err("img too small"));
            }
            (png::ColorType::Grayscale, std::borrow::Cow::Borrowed(&src[..h * w]))
        }
        3 => {
            if src.len() < h * w * 3 {
                return Err(PyValueError::new_err("img too small"));
            }
            // BGR -> RGB swap (PNG stores RGB)
            let mut rgb = vec![0u8; h * w * 3];
            pool().install(|| {
                rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
                    let base = y * w * 3;
                    for x in 0..w {
                        row[x * 3] = src[base + x * 3 + 2];
                        row[x * 3 + 1] = src[base + x * 3 + 1];
                        row[x * 3 + 2] = src[base + x * 3];
                    }
                });
            });
            (png::ColorType::Rgb, std::borrow::Cow::Owned(rgb))
        }
        _ => return Err(PyValueError::new_err("channels must be 1 (gray) or 3 (BGR)")),
    };
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(png::Compression::Fast);
        enc.set_adaptive_filter(png::AdaptiveFilterType::Adaptive);
        let mut wr = enc.write_header().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        wr.write_image_data(&data).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    Ok(PyBytes::new(py, &out).unbind())
}

/// Size of the shared rayon pool (MANGA_RS_THREADS or min(4, cores)).
#[cfg(feature = "python")]
#[pyfunction]
fn rs_threads() -> usize {
    pool().current_num_threads()
}

// ================= v2: zero-copy + rayon + fused CTD post =================

use rayon::prelude::*;

pub fn distance_min_par(a: &[f32], centers: &[f32], out: &mut [f32]) {
    let k = centers.len() / 3;
    out.par_chunks_mut(8192).enumerate().for_each(|(ci, chunk)| {
        let base = ci * 8192;
        for (j, o) in chunk.iter_mut().enumerate() {
            let i = base + j;
            let (x, y, z) = (a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
            let mut best = f32::INFINITY;
            for c in 0..k {
                let dx = x - centers[c * 3];
                let dy = y - centers[c * 3 + 1];
                let dz = z - centers[c * 3 + 2];
                let s = dx * dx + dy * dy + dz * dz;
                if s < best {
                    best = s;
                }
            }
            *o = best.sqrt();
        }
    });
}

pub fn lab_rows(img: &[u8], page_w: usize, x0: usize, y0: usize, _h: usize, w: usize, out: &mut [f32]) {
    let mut lut = [0f32; 256];
    for (c, v) in lut.iter_mut().enumerate() {
        let x = c as f32 / 255.0;
        *v = if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
    }
    let f = |t: f32| -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    out.par_chunks_mut(w * 3).enumerate().for_each(|(yy, row)| {
        let src_row = (y0 + yy) * page_w + x0;
        for xx in 0..w {
            let i = (src_row + xx) * 3;
            let b = lut[img[i] as usize];
            let g = lut[img[i + 1] as usize];
            let r = lut[img[i + 2] as usize];
            let x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
            let y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
            let z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
            let (fx, fy, fz) = (f(x), f(y), f(z));
            row[xx * 3] = ((116.0 * fy - 16.0) * 255.0 / 100.0).clamp(0.0, 255.0);
            row[xx * 3 + 1] = (500.0 * (fx - fy) + 128.0).clamp(0.0, 255.0);
            row[xx * 3 + 2] = (200.0 * (fy - fz) + 128.0).clamp(0.0, 255.0);
        }
    });
}

pub fn dilate_cheb(mask: &[u8], h: usize, w: usize, r: usize) -> Vec<u8> {
    // separable sliding max, radius r (Chebyshev / square kernel).
    // Border: outside counts as 0 (clipped window) — cv2.dilate's
    // effective default (morphologyDefaultBorderValue acts as -inf
    // for dilation) and BORDER_CONSTANT 0 alike.
    let mut tmp = vec![0u8; h * w];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut v = 0u8;
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            for xx in x0..=x1 {
                v |= mask[y * w + xx];
            }
            row[x] = v;
        }
    });
    let mut out = vec![0u8; h * w];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut v = 0u8;
            for yy in y0..=y1 {
                v |= tmp[yy * w + x];
            }
            row[x] = v;
        }
    });
    out
}

/// Chebyshev erosion, radius r. `border_one` selects the cv2 border
/// semantics: true = outside counts as 1 (cv2's default erosion border,
/// morphologyDefaultBorderValue = +inf: border pixels do not erode
/// away); false = outside counts as 0 (BORDER_CONSTANT borderValue=0:
/// any window reaching outside erodes to 0, zeroing an r-wide band).
/// The plate CLOSE in ctd_mask._plate passes borderValue=0 explicitly,
/// so its erosion half must use border_one=false; using the default
/// there leaves foreground in the crop-edge band, the opened body then
/// touches the edge and plate_rs's inner-edge rejection fires where
/// Python accepts (badge within ~2px of the crop edge).
pub fn erode_cheb(mask: &[u8], h: usize, w: usize, r: usize, border_one: bool) -> Vec<u8> {
    let inv: Vec<u8> = mask.iter().map(|&m| if m == 0 { 1 } else { 0 }).collect();
    let d = dilate_cheb(&inv, h, w, r);
    let mut out: Vec<u8> = d.iter().map(|&m| if m == 0 { 1 } else { 0 }).collect();
    if !border_one && r > 0 {
        // outside=0: a pixel survives only if its full window is inside
        for y in 0..h {
            for x in 0..w {
                if x < r || x + r >= w || y < r || y + r >= h {
                    out[y * w + x] = 0;
                }
            }
        }
    }
    out
}

pub fn erode_disk(mask: &[u8], h: usize, w: usize, r: f32) -> Vec<u8> {
    // Border: outside counts as 1 — edt measures distance to the
    // nearest interior zero only, so edge-touching foreground does not
    // erode from the border. That is cv2's default erosion border,
    // which is what the plate MORPH_OPEN (no explicit border) uses.
    let d = edt(mask, h, w); // distance to nearest zero
    d.iter().map(|&x| if x > r { 1 } else { 0 }).collect()
}

struct XorShift(u64);
impl XorShift {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// kmeans++ + Lloyd, mirroring cv2.kmeans(KMEANS_PP_CENTERS, 10 iter, eps 1.0,
/// 2 attempts) semantics with own RNG (centres differ from cv2's RNG stream).
pub fn kmeans_pp(data: &[f32], k_req: usize, seed: u64) -> Vec<f32> {
    let n = data.len() / 3;
    let k = k_req.min(n).max(1);
    let mut best: Option<(f32, Vec<f32>)> = None;
    for attempt in 0..2 {
        let mut rng = XorShift(seed.wrapping_add(attempt * 0x9E3779B97F4A7C15));
        // PP seeding
        let mut centers: Vec<f32> = Vec::with_capacity(k * 3);
        let first = (rng.next_u64() as usize) % n;
        centers.extend_from_slice(&data[first * 3..first * 3 + 3]);
        let mut d2 = vec![f32::INFINITY; n];
        for _ in 1..k {
            let mut total = 0f64;
            for i in 0..n {
                let c = centers.len() / 3 - 1;
                let dx = data[i * 3] - centers[c * 3];
                let dy = data[i * 3 + 1] - centers[c * 3 + 1];
                let dz = data[i * 3 + 2] - centers[c * 3 + 2];
                let s = dx * dx + dy * dy + dz * dz;
                if s < d2[i] {
                    d2[i] = s;
                }
                total += d2[i] as f64;
            }
            let mut pick = (rng.next_f32() as f64) * total;
            let mut idx = n - 1;
            for i in 0..n {
                pick -= d2[i] as f64;
                if pick <= 0.0 {
                    idx = i;
                    break;
                }
            }
            centers.extend_from_slice(&data[idx * 3..idx * 3 + 3]);
        }
        // Lloyd
        let mut labels = vec![0usize; n];
        for _ in 0..10 {
            for i in 0..n {
                let mut bi = 0usize;
                let mut bd = f32::INFINITY;
                for c in 0..k {
                    let dx = data[i * 3] - centers[c * 3];
                    let dy = data[i * 3 + 1] - centers[c * 3 + 1];
                    let dz = data[i * 3 + 2] - centers[c * 3 + 2];
                    let s = dx * dx + dy * dy + dz * dz;
                    if s < bd {
                        bd = s;
                        bi = c;
                    }
                }
                labels[i] = bi;
            }
            let mut sums = vec![0f64; k * 3];
            let mut counts = vec![0usize; k];
            for i in 0..n {
                let c = labels[i];
                counts[c] += 1;
                for j in 0..3 {
                    sums[c * 3 + j] += data[i * 3 + j] as f64;
                }
            }
            let mut shift = 0f32;
            for c in 0..k {
                if counts[c] > 0 {
                    for j in 0..3 {
                        let nv = (sums[c * 3 + j] / counts[c] as f64) as f32;
                        shift = shift.max((nv - centers[c * 3 + j]).abs());
                        centers[c * 3 + j] = nv;
                    }
                }
            }
            if shift < 1.0 {
                break;
            }
        }
        let mut inertia = 0f32;
        for i in 0..n {
            let c = labels[i];
            let dx = data[i * 3] - centers[c * 3];
            let dy = data[i * 3 + 1] - centers[c * 3 + 1];
            let dz = data[i * 3 + 2] - centers[c * 3 + 2];
            inertia += dx * dx + dy * dy + dz * dz;
        }
        if best.as_ref().map(|(bi, _)| inertia < *bi).unwrap_or(true) {
            best = Some((inertia, centers));
        }
    }
    best.unwrap().1
}

pub fn text_size_rs(seed: &[u8], prob: &[f32], h: usize, w: usize) -> i32 {
    let mut ink = vec![0i32; h];
    for y in 0..h {
        let mut c = 0i32;
        for x in 0..w {
            if prob[y * w + x] > 0.8 {
                c += 1;
            }
        }
        ink[y] = c;
    }
    let mx = *ink.iter().max().unwrap_or(&0);
    if mx > 0 {
        let thresh = 0.15 * mx as f32;
        let mut lines: Vec<i32> = Vec::new();
        let mut start: Option<usize> = None;
        for y in 0..=h {
            let on = y < h && (ink[y] as f32) > thresh;
            if on && start.is_none() {
                start = Some(y);
            }
            if !on {
                if let Some(s) = start {
                    if y - s >= 6 {
                        lines.push((y - s) as i32);
                    }
                    start = None;
                }
            }
        }
        if !lines.is_empty() {
            lines.sort();
            let m = lines.len();
            return if m % 2 == 1 {
                lines[m / 2]
            } else {
                ((lines[m / 2 - 1] + lines[m / 2]) as f32 * 0.5) as i32
            };
        }
    }
    let (_, stats) = cc_stats(seed, h, w);
    let mut heights: Vec<i32> = stats.iter().skip(1).map(|s| s.3 as i32).filter(|&x| x >= 6).collect();
    if heights.is_empty() {
        return 0;
    }
    heights.sort();
    let m = heights.len();
    if m % 2 == 1 {
        heights[m / 2]
    } else {
        ((heights[m / 2 - 1] + heights[m / 2]) as f32 * 0.5) as i32
    }
}

pub fn faint_letters_rs(seed: &[u8], prob: &[f32], h: usize, w: usize, chain: f32) -> Vec<u8> {
    if !seed.iter().any(|&s| s != 0) {
        return seed.to_vec();
    }
    let size = text_size_rs(seed, prob, h, w);
    let faint: Vec<u8> = (0..h * w)
        .map(|i| if prob[i] > 0.12 && seed[i] == 0 { 1 } else { 0 })
        .collect();
    if !faint.iter().any(|&s| s != 0) || size < 4 {
        return seed.to_vec();
    }
    let r = (3).max((chain * size as f32) as i32);
    let near = dilate_disk(seed, h, w, r as f32);
    let (labels, stats) = cc_stats(&faint, h, w);
    let mut keep = vec![false; stats.len()];
    for i in 0..h * w {
        if faint[i] != 0 && near[i] != 0 && labels[i] > 0 {
            keep[labels[i] as usize] = true;
        }
    }
    let mut out = seed.to_vec();
    for i in 0..h * w {
        let l = labels[i];
        if l > 0 && keep[l as usize] {
            let (_, _, pw, ph, _) = stats[l as usize];
            if ph as i32 <= 2 * size && pw as i32 <= 2 * size {
                out[i] = 1;
            }
        }
    }
    out
}

pub fn edge_fragments_rs(
    lab: &[f32],
    seed: &[u8],
    grown: &[u8],
    h: usize,
    w: usize,
    size: i32,
    at_top: bool,
    at_bottom: bool,
) -> Vec<u8> {
    if size < 4 || !seed.iter().any(|&s| s != 0) || !(at_top || at_bottom) {
        return grown.to_vec();
    }
    let depth = (3).max(size / 2) as usize;
    let cols: Vec<usize> = (0..w).filter(|&x| (0..h).any(|y| seed[y * w + x] != 0)).collect();
    let rows: Vec<usize> = (0..h).filter(|&y| (0..w).any(|x| seed[y * w + x] != 0)).collect();
    if cols.is_empty() || rows.is_empty() {
        return grown.to_vec();
    }
    let around_d = dilate_cheb(grown, h, w, 4);
    let mut around: Vec<usize> = Vec::new();
    for i in 0..h * w {
        if grown[i] == 0 && around_d[i] != 0 {
            around.push(i);
        }
    }
    if around.is_empty() {
        return grown.to_vec();
    }
    let mut hist = vec![0u32; 64 * 64 * 64];
    for &i in &around {
        let b0 = ((lab[i * 3] / 4.0).round_ties_even() as i32).clamp(0, 63) as usize;
        let b1 = ((lab[i * 3 + 1] / 4.0).round_ties_even() as i32).clamp(0, 63) as usize;
        let b2 = ((lab[i * 3 + 2] / 4.0).round_ties_even() as i32).clamp(0, 63) as usize;
        hist[(b0 * 64 + b1) * 64 + b2] += 1;
    }
    let mut best_bin = 0usize;
    let mut best_count = 0u32;
    for (idx, &c) in hist.iter().enumerate() {
        if c > best_count {
            best_count = c;
            best_bin = idx;
        }
    }
    let paper = [
        (best_bin / (64 * 64)) as f32 * 4.0,
        ((best_bin / 64) % 64) as f32 * 4.0,
        (best_bin % 64) as f32 * 4.0,
    ];
    let left = cols[0].saturating_sub(size as usize);
    let right = (cols[cols.len() - 1] + 1 + size as usize).min(w);
    let mut area = vec![0u8; h * w];
    if at_top && rows[0] < depth {
        for y in 0..depth.min(h) {
            for x in left..right {
                area[y * w + x] = 1;
            }
        }
    }
    if at_bottom && rows[rows.len() - 1] >= h - depth {
        for y in h.saturating_sub(depth)..h {
            for x in left..right {
                area[y * w + x] = 1;
            }
        }
    }
    let cand: Vec<u8> = (0..h * w)
        .map(|i| {
            let dx = lab[i * 3] - paper[0];
            let dy = lab[i * 3 + 1] - paper[1];
            let dz = lab[i * 3 + 2] - paper[2];
            if (dx * dx + dy * dy + dz * dz).sqrt() > 40.0 && area[i] != 0 {
                1
            } else {
                0
            }
        })
        .collect();
    let (labels, stats) = cc_stats(&cand, h, w);
    let mut touching = vec![false; stats.len()];
    for x in 0..w {
        if area[x] != 0 && labels[x] > 0 {
            touching[labels[x] as usize] = true;
        }
        let b = (h - 1) * w + x;
        if area[b] != 0 && labels[b] > 0 {
            touching[labels[b] as usize] = true;
        }
    }
    if !touching.iter().any(|&t| t) {
        return grown.to_vec();
    }
    let touch_mask: Vec<u8> = (0..h * w)
        .map(|i| if labels[i] > 0 && touching[labels[i] as usize] { 1 } else { 0 })
        .collect();
    let pad = dilate_cheb(&touch_mask, h, w, 3);
    (0..h * w)
        .map(|i| if grown[i] != 0 || (pad[i] != 0 && area[i] != 0) { 1 } else { 0 })
        .collect()
}

pub fn fill_external(part: &[u8], h: usize, w: usize) -> Vec<u8> {
    // filled = part | (pixels not 4-connected to border through ~part)
    let mut bg = vec![false; h * w];
    let mut stack: Vec<usize> = Vec::new();
    for x in 0..w {
        for &y in &[0usize, h - 1] {
            let i = y * w + x;
            if part[i] == 0 && !bg[i] {
                bg[i] = true;
                stack.push(i);
            }
        }
    }
    for y in 0..h {
        for &x in &[0usize, w - 1] {
            let i = y * w + x;
            if part[i] == 0 && !bg[i] {
                bg[i] = true;
                stack.push(i);
            }
        }
    }
    while let Some(i) = stack.pop() {
        let y = i / w;
        let x = i % w;
        for (dy, dx) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
            let yy = y as i32 + dy;
            let xx = x as i32 + dx;
            if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                let j = yy as usize * w + xx as usize;
                if part[j] == 0 && !bg[j] {
                    bg[j] = true;
                    stack.push(j);
                }
            }
        }
    }
    (0..h * w).map(|i| if bg[i] { 0 } else { 1 }).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn plate_rs(
    lab: &[f32],
    seed: &[u8],
    grown: &[u8],
    bg: &[f32],
    h: usize,
    w: usize,
    size: i32,
    inner: (bool, bool, bool, bool),
) -> Option<Vec<u8>> {
    if bg.len() / 3 < 20 || !seed.iter().any(|&s| s != 0) || size < 4 {
        return None;
    }
    let n = h * w;
    let centers = kmeans_pp(bg, 4, 1234);
    let mut dmap = vec![0f32; n];
    distance_min_par(lab, &centers, &mut dmap);
    let mut bgd = vec![0f32; bg.len() / 3];
    distance_min_par(bg, &centers, &mut bgd);
    bgd.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let thresh = percentile_linear(&bgd, 95.0) + 8.0;
    let unlike: Vec<u8> = (0..n).map(|i| if dmap[i] > thresh { 1 } else { 0 }).collect();
    // cv2 MORPH_CLOSE 5x5 with borderType=BORDER_CONSTANT borderValue=0:
    // dilate border 0 (dilate_cheb) then erode border 0 (border_one=false)
    let closed = erode_cheb(&dilate_cheb(&unlike, h, w, 2), h, w, 2, false);
    let thin_r = (((3).max(size / 2)) | 1) as f32;
    let thin_rad = (thin_r - 1.0) / 2.0;
    let raw: Vec<u8> = (0..n).map(|i| if closed[i] != 0 || grown[i] != 0 { 1 } else { 0 }).collect();
    // cv2 MORPH_OPEN ellipse, default border: erode border 1 (erode_disk)
    // then dilate border 0 (dilate_disk); the final part dilate below is
    // likewise a default-border cv2.dilate (border 0)
    let body = dilate_disk(&erode_disk(&raw, h, w, thin_rad), h, w, thin_rad);
    let (labels, stats) = cc_stats(&body, h, w);
    let mut ids = vec![false; stats.len()];
    for i in 0..n {
        if seed[i] != 0 && body[i] != 0 && labels[i] > 0 {
            ids[labels[i] as usize] = true;
        }
    }
    let mut part: Vec<u8> = (0..n).map(|i| if labels[i] > 0 && ids[labels[i] as usize] { 1 } else { 0 }).collect();
    if !part.iter().any(|&p| p != 0) {
        return None;
    }
    let (left, top, right, bottom) = inner;
    let row_any = |y: usize| (0..w).any(|x| part[y * w + x] != 0);
    let col_any = |x: usize| (0..h).any(|y| part[y * w + x] != 0);
    if (top && row_any(0)) || (bottom && row_any(h - 1)) || (left && col_any(0)) || (right && col_any(w - 1)) {
        return None;
    }
    let under_l: Vec<f32> = (0..n).filter(|&i| part[i] != 0 && grown[i] == 0).map(|i| lab[i * 3]).collect();
    if !under_l.is_empty() && median_of(under_l) > 200.0 {
        return None;
    }
    let ys: Vec<usize> = (0..h).filter(|&y| row_any(y)).collect();
    let xs: Vec<usize> = (0..w).filter(|&x| col_any(x)).collect();
    let height = ys[ys.len() - 1] - ys[0] + 1;
    let width = xs[xs.len() - 1] - xs[0] + 1;
    let sx: Vec<usize> = (0..w).filter(|&x| (0..h).any(|y| seed[y * w + x] != 0)).collect();
    let seed_w = sx[sx.len() - 1] - sx[0] + 1;
    if height as f32 > 4.0 * size as f32 || width as f32 > 1.6 * seed_w as f32 {
        return None;
    }
    let part_sum: usize = part.iter().map(|&p| p as usize).sum();
    if (part_sum as f32) < 0.6 * (height * width) as f32 {
        return None;
    }
    let dil = dilate_disk(&part, h, w, thin_rad);
    for i in 0..n {
        if dil[i] != 0 && raw[i] != 0 {
            part[i] = 1;
        }
    }
    Some(fill_external(&part, h, w))
}

#[derive(Default)]
pub struct Scratch {
    lab: Vec<f32>,
    dmap: Vec<f32>,
    lchan: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub fn grow_fused(
    scratch: &mut Scratch,
    img: &[u8],
    page_w: usize,
    cx: usize,
    cy: usize,
    seed: &[u8],
    bg: &[f32],
    h: usize,
    w: usize,
    reach_in: i32,
    outline: f32,
    edge: f32,
    fringe_k: f32,
    fringe_near: f32,
    fringe_fade: f32,
    fringe_tol: f32,
    fringe_flat_share: f32,
    fringe_ink_share: f32,
) -> Vec<u8> {
    let n = h * w;
    let reach = reach_in.min(48);
    if reach < 1 || !seed.iter().any(|&s| s != 0) || bg.len() / 3 < 20 {
        return seed.to_vec();
    }
    scratch.lab.resize(n * 3, 0.0);
    lab_rows(img, page_w, cx, cy, h, w, &mut scratch.lab);
    let lab = scratch.lab.clone();
    // bg augmentation (mirrors Python grow)
    let inv_seed: Vec<u8> = seed.iter().map(|&s| if s == 0 { 1 } else { 0 }).collect();
    let far_d = edt(&inv_seed, h, w);
    let mut bg_aug: Vec<f32> = bg.to_vec();
    let mut extra_count = 0usize;
    let mut seen = 0usize;
    for i in 0..n {
        if far_d[i] > reach as f32 {
            if seen % 7 == 0 {
                bg_aug.extend_from_slice(&lab[i * 3..i * 3 + 3]);
                extra_count += 1;
            }
            seen += 1;
        }
    }
    let centers = kmeans_pp(&bg_aug, if extra_count >= 20 { 6 } else { 4 }, 1234);
    let r = (2).max((reach as f32 * outline) as i32);
    let start = dilate_disk(seed, h, w, r as f32);
    scratch.dmap.resize(n, 0.0);
    distance_min_par(&lab, &centers, &mut scratch.dmap);
    let dmap = scratch.dmap.clone();
    let mut bgd = vec![0f32; bg_aug.len() / 3];
    distance_min_par(&bg_aug, &centers, &mut bgd);
    bgd.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let thresh = percentile_linear(&bgd, 90.0) + 6.0;
    scratch.lchan.resize(n, 0.0);
    for i in 0..n {
        scratch.lchan[i] = lab[i * 3];
    }
    let smag = sobel_mag(&scratch.lchan, h, w);
    let open: Vec<u8> = (0..n)
        .map(|i| if (dmap[i] > thresh && smag[i] < edge) || seed[i] != 0 { 1 } else { 0 })
        .collect();
    let region = spread_bfs_impl(&start, &open, h, w, reach as usize);
    let further_full = spread_bfs_impl(&region, &open, h, w, reach as usize);
    let further: Vec<u8> = (0..n).map(|i| if further_full[i] != 0 && region[i] == 0 { 1 } else { 0 }).collect();
    let inv_start: Vec<u8> = start.iter().map(|&s| if s == 0 { 1 } else { 0 }).collect();
    let far2 = edt(&inv_start, h, w);
    let far_thresh = (2.0f32).max(reach as f32 * 0.4);
    let cand: Vec<u8> = (0..n)
        .map(|i| if region[i] != 0 && start[i] == 0 && far2[i] > far_thresh { 1 } else { 0 })
        .collect();
    let (labels, stats) = cc_stats(&cand, h, w);
    let mut region = region;
    if stats.len() > 2 {
        for (li, &(px, py, pw, ph, area)) in stats.iter().enumerate().skip(1) {
            let part_at = |yy: usize, xx: usize| -> bool { labels[yy * w + xx] == li as i32 };
            let mut edge_hit = false;
            if py < 2 {
                let rows = (2 - py).min(ph);
                'a: for yy in py..py + rows {
                    for xx in px..px + pw {
                        if part_at(yy, xx) {
                            edge_hit = true;
                            break 'a;
                        }
                    }
                }
            }
            if !edge_hit && py + ph > h - 2 {
                let y0 = (h - 2).max(py);
                'b: for yy in y0..py + ph {
                    for xx in px..px + pw {
                        if part_at(yy, xx) {
                            edge_hit = true;
                            break 'b;
                        }
                    }
                }
            }
            if !edge_hit && px < 2 {
                let cols = (2 - px).min(pw);
                'c: for yy in py..py + ph {
                    for xx in px..px + cols {
                        if part_at(yy, xx) {
                            edge_hit = true;
                            break 'c;
                        }
                    }
                }
            }
            if !edge_hit && px + pw > w - 2 {
                let x0 = (w - 2).max(px);
                'd: for yy in py..py + ph {
                    for xx in x0..px + pw {
                        if part_at(yy, xx) {
                            edge_hit = true;
                            break 'd;
                        }
                    }
                }
            }
            let mut roi_mask = vec![0u8; pw * ph];
            for yy in 0..ph {
                for xx in 0..pw {
                    if part_at(py + yy, px + xx) {
                        roi_mask[yy * pw + xx] = 1;
                    }
                }
            }
            let near_mask = dilate_cheb(&roi_mask, ph, pw, 2);
            let mut near_count = 0usize;
            for yy in 0..ph {
                for xx in 0..pw {
                    if near_mask[yy * pw + xx] != 0 && further[(py + yy) * w + px + xx] != 0 {
                        near_count += 1;
                    }
                }
            }
            if edge_hit || near_count as f32 > 0.3 * area as f32 {
                for yy in py..py + ph {
                    for xx in px..px + pw {
                        if part_at(yy, xx) {
                            region[yy * w + xx] = 0;
                        }
                    }
                }
            }
        }
    }
    fringe_impl(&lab, seed, &region, h, w, reach, fringe_k, fringe_near, fringe_fade, fringe_tol, fringe_flat_share, fringe_ink_share)
}

#[allow(clippy::too_many_arguments)]
pub fn ctd_post_impl(
    scratch: &mut Scratch,
    img: &[u8],
    page_w: usize,
    page_h: usize,
    bx1: usize,
    by1: usize,
    bx2: usize,
    by2: usize,
    prob: &[f32],
    threshold: f32,
    ring: i32,
    reach_k: f32,
    outline: f32,
    edge: f32,
    chain: f32,
    fringe_k: f32,
    fringe_near: f32,
    fringe_fade: f32,
    fringe_tol: f32,
    fringe_flat_share: f32,
    fringe_ink_share: f32,
) -> (Vec<u8>, Vec<u8>, i32) {
    let h = by2 - by1;
    let w = bx2 - bx1;
    let n = h * w;
    let seed0: Vec<u8> = (0..n).map(|i| if prob[i] > threshold { 1 } else { 0 }).collect();
    let seed = faint_letters_rs(&seed0, prob, h, w, chain);
    // ring bg: LAB of ring-expanded crop, ring pixels only
    let ex1 = bx1.saturating_sub(ring as usize);
    let ey1 = by1.saturating_sub(ring as usize);
    let ex2 = (bx2 + ring as usize).min(page_w);
    let ey2 = (by2 + ring as usize).min(page_h);
    let (rh, rw) = (ey2 - ey1, ex2 - ex1);
    let mut ring_lab = vec![0f32; rh * rw * 3];
    lab_rows(img, page_w, ex1, ey1, rh, rw, &mut ring_lab);
    let mut bg: Vec<f32> = Vec::new();
    for y in 0..rh {
        for x in 0..rw {
            let in_crop = (ex1 + x) >= bx1 && (ex1 + x) < bx2 && (ey1 + y) >= by1 && (ey1 + y) < by2;
            if !in_crop {
                let i = (y * rw + x) * 3;
                bg.extend_from_slice(&ring_lab[i..i + 3]);
            }
        }
    }
    let size = text_size_rs(&seed, prob, h, w);
    let reach = (size as f32 * reach_k) as i32;
    let mut grown = grow_fused(
        scratch, img, page_w, bx1, by1, &seed, &bg, h, w, reach, outline, edge,
        fringe_k, fringe_near, fringe_fade, fringe_tol, fringe_flat_share, fringe_ink_share,
    );
    // edge_fragments needs crop LAB
    scratch.lab.resize(n * 3, 0.0);
    lab_rows(img, page_w, bx1, by1, h, w, &mut scratch.lab);
    let lab = scratch.lab.clone();
    grown = edge_fragments_rs(&lab, &seed, &grown, h, w, size, by1 == 0, by2 == page_h);
    if let Some(plate) = plate_rs(&lab, &seed, &grown, &bg, h, w, size, (bx1 > 0, by1 > 0, bx2 < page_w, by2 < page_h)) {
        for i in 0..n {
            if plate[i] != 0 {
                grown[i] = 1;
            }
        }
    }
    (grown, seed, size)
}

#[cfg(feature = "python")]
#[pyclass]
#[cfg(feature = "python")]
struct CtdPostSession {
    scratch: Scratch,
}

#[cfg(feature = "python")]
#[pymethods]
impl CtdPostSession {
    #[new]
    fn new() -> Self {
        CtdPostSession { scratch: Scratch::default() }
    }

    #[allow(clippy::too_many_arguments)]
    fn post(
        &mut self,
        py: Python<'_>,
        img: PyBuffer<u8>,
        page_w: usize,
        page_h: usize,
        bx1: usize,
        by1: usize,
        bx2: usize,
        by2: usize,
        prob: PyBuffer<f32>,
        threshold: f32,
        ring: i32,
        reach_k: f32,
        outline: f32,
        edge: f32,
        chain: f32,
        fringe_k: f32,
        fringe_near: f32,
        fringe_fade: f32,
        fringe_tol: f32,
        fringe_flat_share: f32,
        fringe_ink_share: f32,
    ) -> PyResult<(Py<PyBytes>, Py<PyBytes>, i32)> {
        let img = u8_cow(&img, py)?;
        let prob = f32_cow(&prob, py)?;
        let (grown, seed, size) = pool().install(|| {
            ctd_post_impl(
                &mut self.scratch, &img, page_w, page_h, bx1, by1, bx2, by2, &prob,
                threshold, ring, reach_k, outline, edge, chain,
                fringe_k, fringe_near, fringe_fade, fringe_tol, fringe_flat_share, fringe_ink_share,
            )
        });
        Ok((PyBytes::new(py, &grown).unbind(), PyBytes::new(py, &seed).unbind(), size))
    }
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ctd_post(
    py: Python<'_>,
    img: PyBuffer<u8>,
    page_w: usize,
    page_h: usize,
    bx1: usize,
    by1: usize,
    bx2: usize,
    by2: usize,
    prob: PyBuffer<f32>,
    threshold: f32,
    ring: i32,
    reach_k: f32,
    outline: f32,
    edge: f32,
    chain: f32,
    fringe_k: f32,
    fringe_near: f32,
    fringe_fade: f32,
    fringe_tol: f32,
    fringe_flat_share: f32,
    fringe_ink_share: f32,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>, i32)> {
    let img = u8_cow(&img, py)?;
    let prob = f32_cow(&prob, py)?;
    let mut scratch = Scratch::default();
    let (grown, seed, size) = pool().install(|| {
        ctd_post_impl(
            &mut scratch, &img, page_w, page_h, bx1, by1, bx2, by2, &prob,
            threshold, ring, reach_k, outline, edge, chain,
            fringe_k, fringe_near, fringe_fade, fringe_tol, fringe_flat_share, fringe_ink_share,
        )
    });
    Ok((PyBytes::new(py, &grown).unbind(), PyBytes::new(py, &seed).unbind(), size))
}

/// _distance into a caller-owned buffer: out[i] = sqrt(min over centres
/// of squared LAB distance). Writes directly into `out` (no scratch
/// copy). Bit-identical to the numpy einsum form. Returns 0 on success.
#[cfg(feature = "python")]
#[pyfunction]
fn distance_min_into(py: Python<'_>, a: PyBuffer<f32>, centers: PyBuffer<f32>, out: PyBuffer<f32>) -> PyResult<i64> {
    let a = f32_cow(&a, py)?;
    let centers = f32_cow(&centers, py)?;
    let n = a.len() / 3;
    if centers.len() < 3 {
        return Err(PyValueError::new_err("centers empty"));
    }
    let dst = out_mut(&out, py)?;
    if dst.len() < n {
        return Err(PyValueError::new_err("output buffer too small"));
    }
    pool().install(|| distance_min_par(&a, &centers, &mut dst[..n]));
    Ok(0)
}

#[cfg(feature = "python")]
#[pymodule]
fn ctd_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ctd_post, m)?)?;
    m.add_function(wrap_pyfunction!(distance_min_into, m)?)?;
    m.add_function(wrap_pyfunction!(blob_pack_into, m)?)?;
    m.add_function(wrap_pyfunction!(merge_coarse_prob_into, m)?)?;
    m.add_function(wrap_pyfunction!(png_encode, m)?)?;
    m.add_function(wrap_pyfunction!(rs_threads, m)?)?;
    m.add_function(wrap_pyfunction!(bubble_mask::derive_bubble_from_edges, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::screentone_low_chroma_spread, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::screentone_score_lattice_shifts, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::cleanup_retained_stats, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::cleanup_residual_mask, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::smart_fill_surface_rs, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::smart_fill_gradient_rs, m)?)?;
    m.add_function(wrap_pyfunction!(inpaint_ops::slicer_row_std_and_transitions, m)?)?;
    m.add_class::<CtdPostSession>()?;
    Ok(())
}
