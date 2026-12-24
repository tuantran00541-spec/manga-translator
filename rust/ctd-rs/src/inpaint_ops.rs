//! Native Rust kernels for #3 inpaint CPU hot spots:
//!   - `screentone_low_chroma_spread` & `screentone_score_lattice_shifts`
//!   - `cleanup_retained_stats` & `cleanup_residual_mask`
//!   - `smart_fill_surface_core` & `smart_fill_gradient_core`
//!
//! All kernels release the Python GIL via `py.detach()` and use zero-copy
//! `PyBuffer` reads wherever contiguous.

use std::collections::VecDeque;

#[cfg(feature = "python")]
use pyo3::buffer::PyBuffer;
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;

#[cfg(feature = "python")]
use crate::{f32_cow, u8_cow};

// =========================================================================
// 1. Screentone kernels
// =========================================================================

/// Single-pass u8 RGB spread check over `mask`:
/// Returns `(has_pixels, low_spread)` where `low_spread = (max_{p in mask}(max(b,g,r)-min(b,g,r)) <= max_spread)`.
pub fn screentone_low_chroma_spread_impl(bgr: &[u8], mask: &[u8], max_spread: u8) -> (bool, bool) {
    let n = mask.len();
    let Some(expected_bgr) = n.checked_mul(3) else {
        return (false, false);
    };
    if bgr.len() != expected_bgr {
        return (false, false);
    }
    let mut has_any = false;
    for i in 0..n {
        if mask[i] == 0 {
            continue;
        }
        has_any = true;
        let p = i * 3;
        let b = bgr[p];
        let g = bgr[p + 1];
        let r = bgr[p + 2];
        let hi = b.max(g).max(r);
        let lo = b.min(g).min(r);
        if hi - lo > max_spread {
            return (true, false);
        }
    }
    (has_any, has_any)
}

#[inline]
fn ncc_shift_impl(gray: &[f32], ctx: &[u8], h: usize, w: usize, dx: i32, dy: i32) -> f64 {
    let w_i = w as i32;
    let h_i = h as i32;
    let (Some(adx), Some(ady)) = (dx.checked_abs(), dy.checked_abs()) else {
        return 0.0;
    };
    if adx >= w_i - 4 || ady >= h_i - 4 {
        return 0.0;
    }
    let sx0 = 0i32.max(-dx) as usize;
    let sx1 = w_i.min(w_i - dx) as usize;
    let sy0 = 0i32.max(-dy) as usize;
    let sy1 = h_i.min(h_i - dy) as usize;
    let dx_i = dx as isize;
    let dy_i = dy as isize;

    let mut count = 0usize;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_a2 = 0.0f64;
    let mut sum_b2 = 0.0f64;
    let mut sum_ab = 0.0f64;

    for sy in sy0..sy1 {
        let ty = (sy as isize + dy_i) as usize;
        let srow = sy * w;
        let trow = ty * w;
        for sx in sx0..sx1 {
            let tx = (sx as isize + dx_i) as usize;
            let si = srow + sx;
            let ti = trow + tx;
            if ctx[si] != 0 && ctx[ti] != 0 {
                let a = gray[si] as f64;
                let b = gray[ti] as f64;
                count += 1;
                sum_a += a;
                sum_b += b;
                sum_a2 += a * a;
                sum_b2 += b * b;
                sum_ab += a * b;
            }
        }
    }
    if count < 96 {
        return 0.0;
    }
    let inv_n = 1.0 / (count as f64);
    let var_a = (sum_a2 - sum_a * sum_a * inv_n).max(0.0);
    let var_b = (sum_b2 - sum_b * sum_b * inv_n).max(0.0);
    let denom = (var_a * var_b).sqrt();
    if denom < 1e-3 {
        return 0.0;
    }
    (sum_ab - sum_a * sum_b * inv_n) / denom
}

pub fn screentone_score_lattice_shifts_impl(
    gray: &[f32],
    ctx: &[u8],
    h: usize,
    w: usize,
    raw_shifts: &[(i32, i32)],
    ncc_min: f64,
) -> Vec<(f64, i32, i32)> {
    let mut seen: Vec<(i32, i32)> = Vec::with_capacity(raw_shifts.len() * 9);
    let mut scored: Vec<(f64, i32, i32)> = Vec::new();
    for &(bdx, bdy) in raw_shifts {
        for oy in -1..=1 {
            for ox in -1..=1 {
                let (Some(cx), Some(cy)) = (bdx.checked_add(ox), bdy.checked_add(oy)) else {
                    continue;
                };
                let cand = (cx, cy);
                if cand == (0, 0) || seen.contains(&cand) {
                    continue;
                }
                seen.push(cand);
                let score = ncc_shift_impl(gray, ctx, h, w, cand.0, cand.1);
                if score >= ncc_min {
                    scored.push((score, cand.0, cand.1));
                }
            }
        }
    }
    scored
}

// =========================================================================
// 2. Cleanup Verification kernels
// =========================================================================

pub fn cleanup_retained_stats_impl(before: &[u8], after: &[u8], fg: &[u8]) -> (usize, usize, f64) {
    let n = fg.len();
    let mut ink_count = 0usize;
    let mut retained_count = 0usize;
    let mut abs_sum = 0u64;
    for i in 0..n {
        let p = i * 3;
        let db = before[p].abs_diff(after[p]);
        let dg = before[p + 1].abs_diff(after[p + 1]);
        let dr = before[p + 2].abs_diff(after[p + 2]);
        abs_sum += (db as u64) + (dg as u64) + (dr as u64);
        if fg[i] != 0 {
            ink_count += 1;
            if db.max(dg).max(dr) <= 8 {
                retained_count += 1;
            }
        }
    }
    let mean_diff = if n > 0 {
        (abs_sum as f64) / ((n * 3) as f64)
    } else {
        0.0
    };
    (ink_count, retained_count, mean_diff)
}

/// Separable 5x5 binary box dilation (radius 2).
fn dilate_box_5x5_bin(src: &[u8], h: usize, w: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; h * w];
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
    let mut out = vec![0u8; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        let row = y * w;
        for x in 0..w {
            let mut any = 0u8;
            for sy in y0..=y1 {
                if tmp[sy * w + x] != 0 {
                    any = 1;
                    break;
                }
            }
            out[row + x] = any;
        }
    }
    out
}

pub fn cleanup_residual_mask_impl(
    before: &[u8],
    after: &[u8],
    fg_raw: &[u8],
    fg_clean: &[u8],
    h: usize,
    w: usize,
) -> (Vec<u8>, usize) {
    let n = h * w;
    let near_raw = dilate_box_5x5_bin(fg_raw, h, w);
    let mut residual = vec![0u8; n];
    let mut any_res = false;
    for i in 0..n {
        let fr = fg_raw[i] != 0;
        let fc = fg_clean[i] != 0;
        let nr = near_raw[i] != 0;
        if !fr && !(fc && nr) {
            continue;
        }
        let p = i * 3;
        let delta = before[p]
            .abs_diff(after[p])
            .max(before[p + 1].abs_diff(after[p + 1]))
            .max(before[p + 2].abs_diff(after[p + 2]));
        if (fr && delta <= 16) || (fc && nr && (delta <= 48 || fr)) {
            residual[i] = 1;
            any_res = true;
        }
    }
    if !any_res {
        return (residual, 0);
    }

    // 8-CC filter: drop isolated specks with area < 4
    let mut visited = vec![0u8; n];
    let mut keep = vec![0u8; n];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(64);
    let mut comp: Vec<usize> = Vec::with_capacity(64);
    let mut res_count = 0usize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let start = row + x;
            if residual[start] == 0 || visited[start] != 0 {
                continue;
            }
            visited[start] = 1;
            queue.clear();
            comp.clear();
            queue.push_back(start);
            while let Some(cur) = queue.pop_front() {
                comp.push(cur);
                let cy = cur / w;
                let cx = cur - cy * w;
                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(h - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(w - 1);
                for ny in y0..=y1 {
                    let nrow = ny * w;
                    for nx in x0..=x1 {
                        let ni = nrow + nx;
                        if residual[ni] != 0 && visited[ni] == 0 {
                            visited[ni] = 1;
                            queue.push_back(ni);
                        }
                    }
                }
            }
            if comp.len() >= 4 {
                for &idx in &comp {
                    keep[idx] = 1;
                }
                res_count += comp.len();
            }
        }
    }
    (keep, res_count)
}

// =========================================================================
// 3. Smart-Fill 6x6 Quadratic Surface & Gradient IRLS kernels
// =========================================================================

/// Solve 6x6 linear system `A * X = B` (B has 3 RHS columns) via Gaussian elimination
/// with partial pivoting + 1 iterative refinement step.
/// Returns `None` if pivot ratio indicates near-singular / rank-deficient matrix.
fn solve_6x6_3rhs(ata: &[[f64; 6]; 6], atb: &[[f64; 3]; 6], n_rows: usize) -> Option<[[f64; 3]; 6]> {
    let mut max_diag = 0.0f64;
    for i in 0..6 {
        if ata[i][i] > max_diag {
            max_diag = ata[i][i];
        }
    }
    if max_diag <= 0.0 {
        return None;
    }
    let cutoff = 4.0 * (f32::EPSILON as f64) * (n_rows.max(6) as f64);
    let piv_floor = max_diag * cutoff * cutoff;

    let solve_once = |rhs: &[[f64; 3]; 6]| -> Option<[[f64; 3]; 6]> {
        let mut a = *ata;
        let mut b = *rhs;
        for col in 0..6 {
            let mut piv = col;
            let mut best = a[col][col].abs();
            for r in (col + 1)..6 {
                let v = a[r][col].abs();
                if v > best {
                    best = v;
                    piv = r;
                }
            }
            if best <= piv_floor || !best.is_finite() {
                return None;
            }
            if piv != col {
                a.swap(col, piv);
                b.swap(col, piv);
            }
            let inv_p = 1.0 / a[col][col];
            for r in (col + 1)..6 {
                let factor = a[r][col] * inv_p;
                a[r][col] = 0.0;
                for c in (col + 1)..6 {
                    a[r][c] -= factor * a[col][c];
                }
                for k in 0..3 {
                    b[r][k] -= factor * b[col][k];
                }
            }
        }
        let mut x = [[0.0f64; 3]; 6];
        for r in (0..6).rev() {
            let inv_d = 1.0 / a[r][r];
            for k in 0..3 {
                let mut s = b[r][k];
                for c in (r + 1)..6 {
                    s -= a[r][c] * x[c][k];
                }
                x[r][k] = s * inv_d;
                if !x[r][k].is_finite() {
                    return None;
                }
            }
        }
        Some(x)
    };

    let mut x = solve_once(atb)?;
    // One iterative refinement step
    let mut res = [[0.0f64; 3]; 6];
    for r in 0..6 {
        for k in 0..3 {
            let mut ax = 0.0f64;
            for c in 0..6 {
                ax += ata[r][c] * x[c][k];
            }
            res[r][k] = atb[r][k] - ax;
        }
    }
    let dx = solve_once(&res)?;
    for r in 0..6 {
        for k in 0..3 {
            x[r][k] += dx[r][k];
            if !x[r][k].is_finite() {
                return None;
            }
        }
    }
    Some(x)
}

#[inline]
fn quad_row(x: usize, y: usize, inv_w: f32, inv_h: f32) -> [f32; 6] {
    let nx = ((x as f32) + 0.5) * inv_w * 2.0 - 1.0;
    let ny = ((y as f32) + 0.5) * inv_h * 2.0 - 1.0;
    [1.0, nx, ny, nx * nx, nx * ny, ny * ny]
}

fn median_f32_inplace(vals: &mut [f32]) -> f32 {
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        vals[mid]
    } else {
        let mut lo = vals[0];
        for &v in &vals[1..mid] {
            if v > lo {
                lo = v;
            }
        }
        0.5 * (lo + vals[mid])
    }
}

/// Return status:
///   0 => accepted, returns flat u8 BGR bytes of length `mask_count * 3`
///   1 => rejected (valid None)
///   2 => rank-deficient fallback needed (caller falls back to Python np.linalg.lstsq)
pub fn smart_fill_surface_impl(
    crop: &[u8],
    mask: &[u8],
    ring: &[u8],
    fill_color: [f32; 3],
    h: usize,
    w: usize,
    seed_tol: f32,
    residual_max: f32,
    min_range: f32,
    min_ring_px: usize,
) -> (u8, Vec<u8>) {
    let inv_w = 1.0 / (w.max(1) as f32);
    let inv_h = 1.0 / (h.max(1) as f32);

    // Collect ring points (row-major, matching np.nonzero(ring))
    let mut r_design: Vec<[f32; 6]> = Vec::new();
    let mut r_vals: Vec<[f32; 3]> = Vec::new();
    let mut inliers: Vec<bool> = Vec::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if ring[idx] != 0 {
                let p = idx * 3;
                let v = [crop[p] as f32, crop[p + 1] as f32, crop[p + 2] as f32];
                let dmax = (v[0] - fill_color[0])
                    .abs()
                    .max((v[1] - fill_color[1]).abs())
                    .max((v[2] - fill_color[2]).abs());
                r_design.push(quad_row(x, y, inv_w, inv_h));
                r_vals.push(v);
                inliers.push(dmax <= seed_tol);
            }
        }
    }
    let n_ring = r_vals.len();
    if n_ring < min_ring_px.max(24) {
        return (1, Vec::new());
    }

    let mut coef_f32 = [[0.0f32; 3]; 6];
    let mut have_coef = false;
    for _ in 0..3 {
        let mut ata = [[0.0f64; 6]; 6];
        let mut atb = [[0.0f64; 3]; 6];
        let mut n_in = 0usize;
        for i in 0..n_ring {
            if !inliers[i] {
                continue;
            }
            n_in += 1;
            let d = r_design[i];
            let v = r_vals[i];
            for r in 0..6 {
                let dr = d[r] as f64;
                for c in r..6 {
                    ata[r][c] += dr * (d[c] as f64);
                }
                atb[r][0] += dr * (v[0] as f64);
                atb[r][1] += dr * (v[1] as f64);
                atb[r][2] += dr * (v[2] as f64);
            }
        }
        if n_in < 24 {
            return (1, Vec::new());
        }
        for r in 0..6 {
            for c in 0..r {
                ata[r][c] = ata[c][r];
            }
        }
        let Some(coef) = solve_6x6_3rhs(&ata, &atb, n_in) else {
            return (2, Vec::new());
        };
        for r in 0..6 {
            for k in 0..3 {
                coef_f32[r][k] = coef[r][k] as f32;
            }
        }
        have_coef = true;

        let thr = residual_max * 2.0;
        let mut changed = false;
        for i in 0..n_ring {
            let d = r_design[i];
            let v = r_vals[i];
            let mut max_r = 0.0f32;
            for k in 0..3 {
                let pred = d[0] * coef_f32[0][k]
                    + d[1] * coef_f32[1][k]
                    + d[2] * coef_f32[2][k]
                    + d[3] * coef_f32[3][k]
                    + d[4] * coef_f32[4][k]
                    + d[5] * coef_f32[5][k];
                let diff = (pred - v[k]).abs();
                if diff > max_r {
                    max_r = diff;
                }
            }
            let keep = max_r <= thr;
            if keep != inliers[i] {
                inliers[i] = keep;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if !have_coef {
        return (1, Vec::new());
    }

    // RMS on inliers + channel bounds
    let mut sq_sum = 0.0f64;
    let mut n_in = 0usize;
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for i in 0..n_ring {
        if !inliers[i] {
            continue;
        }
        n_in += 1;
        let d = r_design[i];
        let v = r_vals[i];
        for k in 0..3 {
            if v[k] < low[k] { low[k] = v[k]; }
            if v[k] > high[k] { high[k] = v[k]; }
            let pred = d[0] * coef_f32[0][k]
                + d[1] * coef_f32[1][k]
                + d[2] * coef_f32[2][k]
                + d[3] * coef_f32[3][k]
                + d[4] * coef_f32[4][k]
                + d[5] * coef_f32[5][k];
            let diff = (pred - v[k]) as f64;
            sq_sum += diff * diff;
        }
    }
    if n_in == 0 {
        return (1, Vec::new());
    }
    let rms = (sq_sum / ((n_in * 3) as f64)).sqrt() as f32;
    if rms > residual_max {
        return (1, Vec::new());
    }
    for k in 0..3 {
        low[k] -= 1.0;
        high[k] += 1.0;
    }

    // Evaluate over mask pixels (row-major, matching np.nonzero(mask_bool))
    let mut out_f = Vec::new();
    let mut smin = [f32::INFINITY; 3];
    let mut smax = [f32::NEG_INFINITY; 3];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] > 127 {
                let d = quad_row(x, y, inv_w, inv_h);
                for k in 0..3 {
                    let pred = (d[0] * coef_f32[0][k]
                        + d[1] * coef_f32[1][k]
                        + d[2] * coef_f32[2][k]
                        + d[3] * coef_f32[3][k]
                        + d[4] * coef_f32[4][k]
                        + d[5] * coef_f32[5][k])
                        .clamp(low[k], high[k]);
                    if pred < smin[k] { smin[k] = pred; }
                    if pred > smax[k] { smax[k] = pred; }
                    out_f.push(pred);
                }
            }
        }
    }
    if out_f.is_empty() {
        return (1, Vec::new());
    }
    let ptp = (smax[0] - smin[0]).max(smax[1] - smin[1]).max(smax[2] - smin[2]);
    if ptp < min_range {
        return (1, Vec::new());
    }
    let mut out_u8 = Vec::with_capacity(out_f.len());
    for v in out_f {
        // Match np.rint (round half to even)
        out_u8.push(v.round_ties_even().clamp(0.0, 255.0) as u8);
    }
    (0, out_u8)
}

/// Huber-IRLS 2D quadratic gradient surface fit.
/// Return status: 0=ok, 1=rejected(None), 2=rank-deficient fallback.
pub fn smart_fill_gradient_impl(
    crop: &[u8],
    mask: &[u8],
    ring: &[u8],
    h: usize,
    w: usize,
    residual_max: f32,
    min_range: f32,
) -> (u8, Vec<u8>) {
    let inv_w = 1.0 / (w.max(1) as f32);
    let inv_h = 1.0 / (h.max(1) as f32);

    let mut r_xy: Vec<(usize, usize)> = Vec::new();
    let mut r_design: Vec<[f32; 6]> = Vec::new();
    let mut r_vals: Vec<[f32; 3]> = Vec::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if ring[idx] != 0 {
                let p = idx * 3;
                r_xy.push((x, y));
                r_design.push(quad_row(x, y, inv_w, inv_h));
                r_vals.push([crop[p] as f32, crop[p + 1] as f32, crop[p + 2] as f32]);
            }
        }
    }
    let n_ring = r_vals.len();
    if n_ring < 48 {
        return (1, Vec::new());
    }

    let mut weights = vec![1.0f32; n_ring];
    let mut res_buf = vec![0.0f32; n_ring];
    let mut coef_f32 = [[0.0f32; 3]; 6];

    for _ in 0..4 {
        let mut ata = [[0.0f64; 6]; 6];
        let mut atb = [[0.0f64; 3]; 6];
        for i in 0..n_ring {
            let wi = weights[i] as f64;
            let d = r_design[i];
            let v = r_vals[i];
            for r in 0..6 {
                let dr = (d[r] as f64) * wi;
                for c in r..6 {
                    ata[r][c] += dr * (d[c] as f64);
                }
                atb[r][0] += dr * (v[0] as f64);
                atb[r][1] += dr * (v[1] as f64);
                atb[r][2] += dr * (v[2] as f64);
            }
        }
        for r in 0..6 {
            for c in 0..r {
                ata[r][c] = ata[c][r];
            }
        }
        let Some(coef) = solve_6x6_3rhs(&ata, &atb, n_ring) else {
            return (2, Vec::new());
        };
        for r in 0..6 {
            for k in 0..3 {
                coef_f32[r][k] = coef[r][k] as f32;
            }
        }
        for i in 0..n_ring {
            let d = r_design[i];
            let v = r_vals[i];
            let mut s2 = 0.0f32;
            for k in 0..3 {
                let pred = d[0] * coef_f32[0][k]
                    + d[1] * coef_f32[1][k]
                    + d[2] * coef_f32[2][k]
                    + d[3] * coef_f32[3][k]
                    + d[4] * coef_f32[4][k]
                    + d[5] * coef_f32[5][k];
                let diff = pred - v[k];
                s2 += diff * diff;
            }
            res_buf[i] = s2.sqrt();
        }
        let mut med_tmp = res_buf.clone();
        let scale = 1.5f32.max(1.4826 * median_f32_inplace(&mut med_tmp));
        let thr = 2.5 * scale;
        for i in 0..n_ring {
            let r = res_buf[i];
            weights[i] = if r <= thr { 1.0 } else { thr / r.max(1e-3) };
        }
    }

    // Inlier check + RMS + mask centroid
    let mut n_in = 0usize;
    let mut sq_sum = 0.0f64;
    let mut inliers = vec![false; n_ring];
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for i in 0..n_ring {
        let d = r_design[i];
        let v = r_vals[i];
        let mut max_r = 0.0f32;
        let mut row_sq = 0.0f64;
        for k in 0..3 {
            let pred = d[0] * coef_f32[0][k]
                + d[1] * coef_f32[1][k]
                + d[2] * coef_f32[2][k]
                + d[3] * coef_f32[3][k]
                + d[4] * coef_f32[4][k]
                + d[5] * coef_f32[5][k];
            let diff = pred - v[k];
            let ad = diff.abs();
            if ad > max_r {
                max_r = ad;
            }
            row_sq += (diff as f64) * (diff as f64);
        }
        if max_r <= 8.0 {
            inliers[i] = true;
            n_in += 1;
            sq_sum += row_sq;
            for k in 0..3 {
                if v[k] < low[k] { low[k] = v[k]; }
                if v[k] > high[k] { high[k] = v[k]; }
            }
        }
    }
    if ((n_in as f64) / (n_ring as f64)) < 0.85 || n_in < 32 {
        return (1, Vec::new());
    }
    let rms = (sq_sum / ((n_in * 3) as f64)).sqrt() as f32;
    if rms > residual_max {
        return (1, Vec::new());
    }

    let mut mx_sum = 0u64;
    let mut my_sum = 0u64;
    let mut m_cnt = 0usize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] > 127 {
                mx_sum += x as u64;
                my_sum += y as u64;
                m_cnt += 1;
            }
        }
    }
    if m_cnt == 0 {
        return (1, Vec::new());
    }
    let cx = (mx_sum as f64) / (m_cnt as f64);
    let cy = (my_sum as f64) / (m_cnt as f64);

    let mut q = [false; 4];
    for i in 0..n_ring {
        if !inliers[i] {
            continue;
        }
        let (x, y) = r_xy[i];
        let xf = x as f64;
        let yf = y as f64;
        if yf < cy && xf < cx { q[0] = true; }
        else if yf < cy && xf >= cx { q[1] = true; }
        else if yf >= cy && xf < cx { q[2] = true; }
        else { q[3] = true; }
    }
    if !(q[0] && q[1] && q[2] && q[3]) {
        return (1, Vec::new());
    }

    for k in 0..3 {
        low[k] -= 2.0;
        high[k] += 2.0;
    }

    let mut out_f = Vec::with_capacity(m_cnt * 3);
    let mut smin = [f32::INFINITY; 3];
    let mut smax = [f32::NEG_INFINITY; 3];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] > 127 {
                let d = quad_row(x, y, inv_w, inv_h);
                for k in 0..3 {
                    let pred = (d[0] * coef_f32[0][k]
                        + d[1] * coef_f32[1][k]
                        + d[2] * coef_f32[2][k]
                        + d[3] * coef_f32[3][k]
                        + d[4] * coef_f32[4][k]
                        + d[5] * coef_f32[5][k])
                        .clamp(low[k], high[k]);
                    if pred < smin[k] { smin[k] = pred; }
                    if pred > smax[k] { smax[k] = pred; }
                    out_f.push(pred);
                }
            }
        }
    }
    let ptp = (smax[0] - smin[0]).max(smax[1] - smin[1]).max(smax[2] - smin[2]);
    if ptp < min_range {
        return (1, Vec::new());
    }
    let mut out_u8 = Vec::with_capacity(out_f.len());
    for v in out_f {
        out_u8.push(v.round_ties_even().clamp(0.0, 255.0) as u8);
    }
    (0, out_u8)
}

// =========================================================================
// 4. Webtoon Slicer parallel row_std + row_transitions kernel
// =========================================================================

#[cfg(feature = "python")]
use rayon::prelude::*;

pub fn slicer_row_std_and_transitions_impl(
    gray: &[u8],
    h: usize,
    w: usize,
    threshold: u8,
) -> (Vec<f32>, Vec<f32>) {
    if h == 0 || w == 0 {
        return (vec![0.0; h], vec![0.0; h]);
    }
    let inv_w2 = 1.0 / ((w as f64) * (w as f64));
    let w_i64 = w as i64;
    let mut stds = vec![0.0f32; h];
    let mut trans = vec![0.0f32; h];

    #[cfg(feature = "python")]
    crate::pool().install(|| {
        stds.par_iter_mut()
            .zip(trans.par_iter_mut())
            .enumerate()
            .for_each(|(y, (s_out, t_out))| {
                let row = &gray[y * w..(y + 1) * w];
                let mut sum: i64 = 0;
                let mut sq: i64 = 0;
                let mut cnt: u32 = 0;
                let mut prev = row[0];
                sum += prev as i64;
                sq += (prev as i64) * (prev as i64);
                for &v in &row[1..] {
                    let vi = v as i64;
                    sum += vi;
                    sq += vi * vi;
                    if v.abs_diff(prev) > threshold {
                        cnt += 1;
                    }
                    prev = v;
                }
                let var = (((w_i64 * sq - sum * sum) as f64) * inv_w2).max(0.0);
                *s_out = var.sqrt() as f32;
                *t_out = cnt as f32;
            });
    });

    #[cfg(not(feature = "python"))]
    for y in 0..h {
        let row = &gray[y * w..(y + 1) * w];
        let mut sum: i64 = 0;
        let mut sq: i64 = 0;
        let mut cnt: u32 = 0;
        let mut prev = row[0];
        sum += prev as i64;
        sq += (prev as i64) * (prev as i64);
        for &v in &row[1..] {
            let vi = v as i64;
            sum += vi;
            sq += vi * vi;
            if v.abs_diff(prev) > threshold {
                cnt += 1;
            }
            prev = v;
        }
        let var = (((w_i64 * sq - sum * sum) as f64) * inv_w2).max(0.0);
        stds[y] = var.sqrt() as f32;
        trans[y] = cnt as f32;
    }

    (stds, trans)
}

// Hold the GIL during calls that borrow writable PyBuffer slices (matches
// the ctd-rs contract in lib.rs); rayon parallelism stays internal.
#[cfg(feature = "python")]
#[pyfunction]
pub fn slicer_row_std_and_transitions<'py>(
    py: Python<'py>,
    gray: PyBuffer<u8>,
    h: usize,
    w: usize,
    threshold: u8,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let n = h
        .checked_mul(w)
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    let g = u8_cow(&gray, py)?;
    if g.len() != n {
        return Err(PyValueError::new_err("gray buffer length mismatch for h*w"));
    }
    let (stds, trans) = slicer_row_std_and_transitions_impl(&g, h, w, threshold);
    let s_bytes: Vec<u8> = stds.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t_bytes: Vec<u8> = trans.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok((PyBytes::new(py, &s_bytes), PyBytes::new(py, &t_bytes)))
}

// =========================================================================
// PyO3 bindings
// =========================================================================

#[cfg(feature = "python")]
#[pyfunction]
pub fn screentone_low_chroma_spread(
    py: Python<'_>,
    bgr: PyBuffer<u8>,
    mask: PyBuffer<u8>,
    max_spread: u8,
) -> PyResult<(bool, bool)> {
    let b = u8_cow(&bgr, py)?;
    let m = u8_cow(&mask, py)?;
    let expected_bgr = m
        .len()
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("mask dimensions overflow"))?;
    if b.len() != expected_bgr {
        return Err(PyValueError::new_err("bgr buffer must be exact 3-channel HxWx3"));
    }
    Ok(screentone_low_chroma_spread_impl(&b, &m, max_spread))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn screentone_score_lattice_shifts(
    py: Python<'_>,
    gray: PyBuffer<f32>,
    context: PyBuffer<u8>,
    h: usize,
    w: usize,
    raw_shifts: Vec<(i32, i32)>,
    ncc_min: f64,
) -> PyResult<Vec<(f64, i32, i32)>> {
    let n = h
        .checked_mul(w)
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    let g = f32_cow(&gray, py)?;
    let c = u8_cow(&context, py)?;
    if g.len() != n || c.len() != n {
        return Err(PyValueError::new_err("buffer length mismatch for h*w"));
    }
    Ok(screentone_score_lattice_shifts_impl(&g, &c, h, w, &raw_shifts, ncc_min))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn cleanup_retained_stats(
    py: Python<'_>,
    before: PyBuffer<u8>,
    after: PyBuffer<u8>,
    fg: PyBuffer<u8>,
) -> PyResult<(usize, usize, f64)> {
    let b = u8_cow(&before, py)?;
    let a = u8_cow(&after, py)?;
    let f = u8_cow(&fg, py)?;
    let expected_bgr = f
        .len()
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("fg dimensions overflow"))?;
    if b.len() != expected_bgr || a.len() != expected_bgr {
        return Err(PyValueError::new_err("before/after buffer must be exact 3-channel HxWx3"));
    }
    Ok(cleanup_retained_stats_impl(&b, &a, &f))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn cleanup_residual_mask<'py>(
    py: Python<'py>,
    before: PyBuffer<u8>,
    after: PyBuffer<u8>,
    fg_raw: PyBuffer<u8>,
    fg_clean: PyBuffer<u8>,
    h: usize,
    w: usize,
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    let n = h
        .checked_mul(w)
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    let n3 = n
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("image byte length overflow"))?;
    let b = u8_cow(&before, py)?;
    let a = u8_cow(&after, py)?;
    let fr = u8_cow(&fg_raw, py)?;
    let fc = u8_cow(&fg_clean, py)?;
    if b.len() != n3 || a.len() != n3 || fr.len() != n || fc.len() != n {
        return Err(PyValueError::new_err("buffer length mismatch for h*w (BGR HxWx3 required)"));
    }
    let (mask, cnt) = cleanup_residual_mask_impl(&b, &a, &fr, &fc, h, w);
    Ok((PyBytes::new(py, &mask), cnt))
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn smart_fill_surface_rs<'py>(
    py: Python<'py>,
    crop: PyBuffer<u8>,
    mask: PyBuffer<u8>,
    ring: PyBuffer<u8>,
    fill_b: f32,
    fill_g: f32,
    fill_r: f32,
    h: usize,
    w: usize,
    seed_tol: f32,
    residual_max: f32,
    min_range: f32,
    min_ring_px: usize,
) -> PyResult<(u8, Bound<'py, PyBytes>)> {
    let n = h
        .checked_mul(w)
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    let n3 = n
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("image byte length overflow"))?;
    let c = u8_cow(&crop, py)?;
    let m = u8_cow(&mask, py)?;
    let r = u8_cow(&ring, py)?;
    if c.len() != n3 || m.len() != n || r.len() != n {
        return Err(PyValueError::new_err("buffer length mismatch for h*w (BGR HxWx3 required)"));
    }
    let (status, out) = smart_fill_surface_impl(
        &c,
        &m,
        &r,
        [fill_b, fill_g, fill_r],
        h,
        w,
        seed_tol,
        residual_max,
        min_range,
        min_ring_px,
    );
    Ok((status, PyBytes::new(py, &out)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn smart_fill_gradient_rs<'py>(
    py: Python<'py>,
    crop: PyBuffer<u8>,
    mask: PyBuffer<u8>,
    ring: PyBuffer<u8>,
    h: usize,
    w: usize,
    residual_max: f32,
    min_range: f32,
) -> PyResult<(u8, Bound<'py, PyBytes>)> {
    let n = h
        .checked_mul(w)
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    let n3 = n
        .checked_mul(3)
        .ok_or_else(|| PyValueError::new_err("image byte length overflow"))?;
    let c = u8_cow(&crop, py)?;
    let m = u8_cow(&mask, py)?;
    let r = u8_cow(&ring, py)?;
    if c.len() != n3 || m.len() != n || r.len() != n {
        return Err(PyValueError::new_err("buffer length mismatch for h*w (BGR HxWx3 required)"));
    }
    let (status, out) = smart_fill_gradient_impl(&c, &m, &r, h, w, residual_max, min_range);
    Ok((status, PyBytes::new(py, &out)))
}
