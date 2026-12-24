//! Native Zero-Font spline evaluation and anti-aliased stroke rasterization.
//!
//! Pure Rust / PyO3 (abi3-py311) with zero external crate dependencies beyond pyo3.
//! Mirrors the exact math of `app/render/zero_font.py` (`_catmull_rom`,
//! `_resample_linear`, `_morph_stroke_pts`, `_draw_styled_stroke`,
//! `_rasterize_styled_line_into`) + 2x2 box downsampling in a single native call.

use std::collections::VecDeque;
use std::f32::consts::PI;

mod style_extract;

#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;

#[inline]
fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn catmull_rom_core(pts: &[(f32, f32)], samples_per_seg: usize) -> Vec<f32> {
    let n = pts.len();
    if n < 3 || samples_per_seg == 0 {
        let mut out = Vec::with_capacity(n * 2);
        for &(x, y) in pts {
            out.push(x);
            out.push(y);
        }
        return out;
    }
    let mut ext = Vec::with_capacity(n + 2);
    ext.push((2.0 * pts[0].0 - pts[1].0, 2.0 * pts[0].1 - pts[1].1));
    ext.extend_from_slice(pts);
    ext.push((
        2.0 * pts[n - 1].0 - pts[n - 2].0,
        2.0 * pts[n - 1].1 - pts[n - 2].1,
    ));

    let segs = ext.len() - 3;
    let mut out = Vec::with_capacity((segs * samples_per_seg + 1) * 2);
    let inv_s = 1.0 / (samples_per_seg as f32);
    for i in 1..(ext.len() - 2) {
        let (p0x, p0y) = ext[i - 1];
        let (p1x, p1y) = ext[i];
        let (p2x, p2y) = ext[i + 1];
        let (p3x, p3y) = ext[i + 2];

        let ax = 2.0 * p1x;
        let bx = -p0x + p2x;
        let cx = 2.0 * p0x - 5.0 * p1x + 4.0 * p2x - p3x;
        let dx = -p0x + 3.0 * p1x - 3.0 * p2x + p3x;

        let ay = 2.0 * p1y;
        let by = -p0y + p2y;
        let cy = 2.0 * p0y - 5.0 * p1y + 4.0 * p2y - p3y;
        let dy = -p0y + 3.0 * p1y - 3.0 * p2y + p3y;

        for s in 0..samples_per_seg {
            let t = (s as f32) * inv_s;
            let t2 = t * t;
            let t3 = t2 * t;
            out.push(0.5 * (ax + bx * t + cx * t2 + dx * t3));
            out.push(0.5 * (ay + by * t + cy * t2 + dy * t3));
        }
    }
    let last = pts[n - 1];
    out.push(last.0);
    out.push(last.1);
    out
}

pub fn resample_linear_core(pts: &[(f32, f32)], step: f32) -> Vec<f32> {
    let n = pts.len();
    if n < 2 || step <= 0.0 {
        let mut out = Vec::with_capacity(n * 2);
        for &(x, y) in pts {
            out.push(x);
            out.push(y);
        }
        return out;
    }
    let mut out = Vec::with_capacity(n * 8);
    out.push(pts[0].0);
    out.push(pts[0].1);
    for i in 0..(n - 1) {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[i + 1];
        let dist = (x1 - x0).hypot(y1 - y0);
        let seg_n = (dist / step).ceil().max(1.0) as usize;
        let inv_n = 1.0 / (seg_n as f32);
        for k in 1..=seg_n {
            let t = (k as f32) * inv_n;
            out.push(x0 + (x1 - x0) * t);
            out.push(y0 + (y1 - y0) * t);
        }
    }
    out
}

#[inline]
fn draw_aa_circle(buf: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, r: f32) {
    let r = r.max(0.5);
    let x0 = ((cx - r - 1.0).floor() as isize).max(0) as usize;
    let x1 = ((cx + r + 1.0).ceil() as isize).min(w as isize - 1);
    let y0 = ((cy - r - 1.0).floor() as isize).max(0) as usize;
    let y1 = ((cy + r + 1.0).ceil() as isize).min(h as isize - 1);
    if x1 < x0 as isize || y1 < y0 as isize {
        return;
    }
    let x1 = x1 as usize;
    let y1 = y1 as usize;
    let r_out = r + 1.0;
    let r_out2 = r_out * r_out;
    let r_in = r;
    let r_in2 = r_in * r_in;

    for y in y0..=y1 {
        let dy = (y as f32) - cy;
        let dy2 = dy * dy;
        let row = y * w;
        for x in x0..=x1 {
            let dx = (x as f32) - cx;
            let d2 = dx * dx + dy2;
            if d2 <= r_in2 {
                buf[row + x] = 255;
            } else if d2 < r_out2 {
                let cov = (r_out - d2.sqrt()).clamp(0.0, 1.0);
                let val = (cov * 255.0 + 0.5) as u8;
                if val > buf[row + x] {
                    buf[row + x] = val;
                }
            }
        }
    }
}

#[inline]
fn draw_aa_capsule(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    r: f32,
) {
    let vx = x1 - x0;
    let vy = y1 - y0;
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-6 {
        draw_aa_circle(buf, w, h, x0, y0, r);
        return;
    }
    let r = r.max(0.5);
    let min_x = ((x0.min(x1) - r - 1.0).floor() as isize).max(0) as usize;
    let max_x = ((x0.max(x1) + r + 1.0).ceil() as isize).min(w as isize - 1);
    let min_y = ((y0.min(y1) - r - 1.0).floor() as isize).max(0) as usize;
    let max_y = ((y0.max(y1) + r + 1.0).ceil() as isize).min(h as isize - 1);
    if max_x < min_x as isize || max_y < min_y as isize {
        return;
    }
    let max_x = max_x as usize;
    let max_y = max_y as usize;

    let inv_len2 = 1.0 / len2;
    let r_out = r + 1.0;
    let r_out2 = r_out * r_out;
    let r_in = r;
    let r_in2 = r_in * r_in;

    for py in min_y..=max_y {
        let wy = (py as f32) - y0;
        let row = py * w;
        for px in min_x..=max_x {
            let wx = (px as f32) - x0;
            let t = ((wx * vx + wy * vy) * inv_len2).clamp(0.0, 1.0);
            let dx = wx - vx * t;
            let dy = wy - vy * t;
            let d2 = dx * dx + dy * dy;
            if d2 <= r_in2 {
                buf[row + px] = 255;
            } else if d2 < r_out2 {
                let cov = (r_out - d2.sqrt()).clamp(0.0, 1.0);
                let val = (cov * 255.0 + 0.5) as u8;
                if val > buf[row + px] {
                    buf[row + px] = val;
                }
            }
        }
    }
}

#[inline]
fn draw_aa_ellipse(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    cos_a: f32,
    sin_a: f32,
) {
    let rx = rx.max(0.5);
    let ry = ry.max(0.5);
    let rmax = rx.max(ry);
    let x0 = ((cx - rmax - 1.0).floor() as isize).max(0) as usize;
    let x1 = ((cx + rmax + 1.0).ceil() as isize).min(w as isize - 1);
    let y0 = ((cy - rmax - 1.0).floor() as isize).max(0) as usize;
    let y1 = ((cy + rmax + 1.0).ceil() as isize).min(h as isize - 1);
    if x1 < x0 as isize || y1 < y0 as isize {
        return;
    }
    let x1 = x1 as usize;
    let y1 = y1 as usize;
    let inv_rx = 1.0 / rx;
    let inv_ry = 1.0 / ry;
    let aa_scale = rx.min(ry);

    for py in y0..=y1 {
        let dy = (py as f32) - cy;
        let row = py * w;
        for px in x0..=x1 {
            let dx = (px as f32) - cx;
            let ux = (dx * cos_a + dy * sin_a) * inv_rx;
            let uy = (-dx * sin_a + dy * cos_a) * inv_ry;
            let d = (ux * ux + uy * uy).sqrt();
            let dist_px = (d - 1.0) * aa_scale;
            if dist_px <= -0.5 {
                buf[row + px] = 255;
            } else if dist_px < 0.5 {
                let cov = (0.5 - dist_px).clamp(0.0, 1.0);
                let val = (cov * 255.0 + 0.5) as u8;
                if val > buf[row + px] {
                    buf[row + px] = val;
                }
            }
        }
    }
}

#[inline]
fn draw_rect(buf: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, rx: i32, ry: i32) {
    if w == 0 || h == 0 {
        return;
    }
    let rx = rx.max(0);
    let ry = ry.max(0);
    let x0_i = cx.saturating_sub(rx).max(0);
    let x1_i = cx.saturating_add(rx).min((w - 1).min(i32::MAX as usize) as i32);
    let y0_i = cy.saturating_sub(ry).max(0);
    let y1_i = cy.saturating_add(ry).min((h - 1).min(i32::MAX as usize) as i32);
    if x1_i < x0_i || y1_i < y0_i {
        return;
    }
    let x0 = x0_i as usize;
    let x1 = x1_i as usize;
    let y0 = y0_i as usize;
    let y1 = y1_i as usize;
    for py in y0..=y1 {
        let row = py * w;
        for px in x0..=x1 {
            buf[row + px] = 255;
        }
    }
}

#[inline]
fn morph_point(
    mut x: f32,
    mut y: f32,
    is_curved: bool,
    is_lower: bool,
    superellipse: f32,
    x_height: f32,
) -> (f32, f32) {
    // Match app/render/zero_font.py::_morph_stroke_pts exactly.
    if is_lower && (x_height - 0.66).abs() > 0.01 {
        let y_top_new = 1.0 - x_height.clamp(0.54, 0.78);
        if y >= 0.34 && y <= 1.00 {
            y = y_top_new + (y - 0.34) / 0.66 * (1.0 - y_top_new);
        } else if y < 0.34 && y_top_new > 0.02 {
            y = y / 0.34 * y_top_new;
        }
    }
    if is_curved && superellipse > 0.02 {
        let cy = if is_lower { 0.67_f32 } else { 0.50_f32 };
        let ry = if is_lower { 0.33_f32 } else { 0.50_f32 };
        let dx = (x - 0.50) / 0.42;
        let dy = (y - cy) / ry.max(0.15);
        let r_euc = dx.hypot(dy);
        let r_inf = dx.abs().max(dy.abs());
        let push = if r_inf > 1e-4 {
            r_euc / r_inf.max(1e-4)
        } else {
            1.0
        };
        let gain = 1.0 + superellipse.clamp(0.0, 1.0) * 0.36 * (push - 1.0).clamp(0.0, 0.45);
        x = (0.50 + (x - 0.50) * gain).clamp(0.02, 0.98);
        let y_lo = if is_lower { 0.30 } else { 0.0 };
        y = (cy + (y - cy) * gain).clamp(y_lo, 1.02);
    }
    (x, y)
}

#[allow(clippy::too_many_arguments)]
fn draw_styled_stroke_core(
    buf: &mut [u8],
    w: usize,
    h: usize,
    pts: &[(f32, f32)],
    base_rad_ss: f32,
    is_mark: bool,
    contrast: f32,
    nib_angle_deg: f32,
    taper: f32,
    terminal_flat: bool,
) {
    let n_p = pts.len();
    if n_p == 0 {
        return;
    }
    let r_base = (base_rad_ss * if is_mark { 0.76 } else { 1.0 }).max(1.0);
    if n_p == 1 {
        draw_aa_circle(buf, w, h, pts[0].0, pts[0].1, r_base);
        return;
    }

    let use_nib = (contrast >= 1.18) || (taper >= 0.15) || terminal_flat;
    if !use_nib {
        for i in 0..(n_p - 1) {
            draw_aa_capsule(buf, w, h, pts[i].0, pts[i].1, pts[i + 1].0, pts[i + 1].1, r_base);
        }
        return;
    }

    let inv_c = 1.0 / contrast.clamp(1.0, 2.8);
    let min_r = (r_base * inv_c * (1.0 - 0.38 * taper.max(0.0))).max(0.8);
    let step_px = (min_r * 0.55).max(1.0);
    let rad_a = nib_angle_deg.to_radians();
    let cos_a = rad_a.cos();
    let sin_a = rad_a.sin();
    let denom = (n_p - 1).max(1) as f32;

    for i in 0..(n_p - 1) {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[i + 1];
        let dist = (x1 - x0).hypot(y1 - y0);
        let n_sub = (dist / step_px).ceil().max(1.0) as usize;
        let t0 = (i as f32) / denom;
        let t1 = ((i + 1) as f32) / denom;
        let end_k = if i == n_p - 2 { n_sub + 1 } else { n_sub };
        let inv_sub = 1.0 / (n_sub as f32);

        for k in 0..end_k {
            let u = (k as f32) * inv_sub;
            let t = t0 + (t1 - t0) * u;
            let p_mult = if taper > 0.05 {
                1.0 - taper * 0.38 * (1.0 - (PI * t).sin().max(0.0).powf(0.65))
            } else {
                1.0
            };
            let rx = (r_base * p_mult).max(1.0);
            let ry = (r_base * p_mult * inv_c).max(1.0);
            let cx = x0 + (x1 - x0) * u;
            let cy = y0 + (y1 - y0) * u;
            if terminal_flat && contrast <= 1.25 {
                draw_rect(
                    buf,
                    w,
                    h,
                    cx.round() as i32,
                    cy.round() as i32,
                    rx.round().max(1.0) as i32,
                    ry.round().max(1.0) as i32,
                );
            } else {
                draw_aa_ellipse(buf, w, h, cx, cy, rx, ry, cos_a, sin_a);
            }
        }
    }
}

fn box_downsample(hi: &[u8], w_px: usize, h_px: usize, ss: usize) -> Vec<u8> {
    if ss <= 1 {
        return hi.to_vec();
    }
    let hi_w = w_px * ss;
    let mut out = vec![0u8; w_px * h_px];
    if ss == 2 {
        for y in 0..h_px {
            let r0 = (y * 2) * hi_w;
            let r1 = r0 + hi_w;
            let dst_row = y * w_px;
            for x in 0..w_px {
                let x2 = x * 2;
                let s = hi[r0 + x2] as u32
                    + hi[r0 + x2 + 1] as u32
                    + hi[r1 + x2] as u32
                    + hi[r1 + x2 + 1] as u32;
                out[dst_row + x] = ((s + 2) >> 2) as u8;
            }
        }
        return out;
    }
    let area = (ss * ss) as u32;
    let half = area >> 1;
    for y in 0..h_px {
        let dst_row = y * w_px;
        for x in 0..w_px {
            let mut s = 0u32;
            for dy in 0..ss {
                let row = (y * ss + dy) * hi_w + x * ss;
                for dx in 0..ss {
                    s += hi[row + dx] as u32;
                }
            }
            out[dst_row + x] = ((s + half) / area) as u8;
        }
    }
    out
}

#[cfg(feature = "python")]
#[pyfunction]
fn catmull_rom<'py>(
    py: Python<'py>,
    pts: Vec<(f32, f32)>,
    samples_per_seg: usize,
) -> Bound<'py, PyBytes> {
    let vals = catmull_rom_core(&pts, samples_per_seg);
    let bytes = f32_slice_to_bytes(&vals);
    PyBytes::new(py, &bytes)
}

#[cfg(feature = "python")]
#[pyfunction]
fn resample_linear<'py>(
    py: Python<'py>,
    pts: Vec<(f32, f32)>,
    step: f32,
) -> Bound<'py, PyBytes> {
    let vals = resample_linear_core(&pts, step);
    let bytes = f32_slice_to_bytes(&vals);
    PyBytes::new(py, &bytes)
}

/// Build OpenCV-exact MORPH_ELLIPSE row half-widths for kernel (2*r+1, 2*r+1).
/// Matches `cv::getStructuringElement(MORPH_ELLIPSE, Size(2*r+1, 2*r+1))` bit-for-bit.
fn ellipse_row_half_widths(r: usize) -> Vec<i32> {
    let mut widths = Vec::with_capacity(2 * r + 1);
    let r_f = r as f64;
    let inv_r2 = 1.0 / (r_f * r_f);
    let r_i = r as i32;
    for dy in -r_i..=r_i {
        let dy_f = dy as f64;
        let dx = (r_f * ((r_f * r_f - dy_f * dy_f) * inv_r2).max(0.0).sqrt()).round() as i32;
        widths.push(dx);
    }
    widths
}

/// 1D horizontal sliding-window maximum of radius `rad` over `src[y0..y1, x0..x1]`.
/// Output has shape `(rh, rw)` where `rh = y1 - y0`, `rw = x1 - x0`.
fn sliding_max_h_roi(
    src: &[u8],
    full_w: usize,
    x0: usize,
    y0: usize,
    rw: usize,
    rh: usize,
    rad: usize,
    out: &mut [u8],
    deque: &mut VecDeque<(usize, u8)>,
) {
    if rad == 0 {
        for ry in 0..rh {
            let s_off = (y0 + ry) * full_w + x0;
            let d_off = ry * rw;
            out[d_off..d_off + rw].copy_from_slice(&src[s_off..s_off + rw]);
        }
        return;
    }
    let full_w_i = full_w as isize;
    for ry in 0..rh {
        let s_row = (y0 + ry) * full_w;
        let d_row = ry * rw;
        deque.clear();
        // Seed window for rx = 0: covers [x0 - rad ..= x0 + rad]
        let x0_i = x0 as isize;
        let init_lo = (x0_i - rad as isize).max(0) as usize;
        let init_hi = (x0_i + rad as isize).min(full_w_i - 1) as usize;
        for sx in init_lo..=init_hi {
            let v = src[s_row + sx];
            while let Some(&(_, back_v)) = deque.back() {
                if back_v <= v {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back((sx, v));
        }
        out[d_row] = deque.front().map_or(0, |&(_, v)| v);
        for rx in 1..rw {
            let cx = x0 + rx;
            let enter = cx + rad;
            if enter < full_w {
                let v = src[s_row + enter];
                while let Some(&(_, back_v)) = deque.back() {
                    if back_v <= v {
                        deque.pop_back();
                    } else {
                        break;
                    }
                }
                deque.push_back((enter, v));
            }
            if cx > rad {
                let leave = cx - rad - 1;
                if let Some(&(front_x, _)) = deque.front() {
                    if front_x <= leave {
                        deque.pop_front();
                    }
                }
            }
            out[d_row + rx] = deque.front().map_or(0, |&(_, v)| v);
        }
    }
}

/// Fast O(roi_h * roi_w * r) OpenCV-exact elliptical dilation restricted to the active ROI.
/// Returns `(dilated_roi, roi_x0, roi_y0, roi_w, roi_h)`.
fn dilate_ellipse_tight(
    src: &[u8],
    w: usize,
    h: usize,
    sw: usize,
    nz_x0: usize,
    nz_y0: usize,
    nz_x1: usize,
    nz_y1: usize,
) -> (Vec<u8>, usize, usize, usize, usize) {
    let half_w = ellipse_row_half_widths(sw);
    let rx0 = nz_x0.saturating_sub(sw);
    let ry0 = nz_y0.saturating_sub(sw);
    let rx1 = (nz_x1 + sw).min(w);
    let ry1 = (nz_y1 + sw).min(h);
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;

    // Collect unique horizontal radii in half_w (at most sw+1 values)
    let mut uniq_r: Vec<usize> = Vec::with_capacity(sw + 1);
    for &dx in &half_w {
        let r_u = dx.max(0) as usize;
        if !uniq_r.contains(&r_u) {
            uniq_r.push(r_u);
        }
    }
    let mut h_bufs: Vec<Vec<u8>> = Vec::with_capacity(uniq_r.len());
    let mut deque: VecDeque<(usize, u8)> = VecDeque::with_capacity(2 * sw + 4);
    for &r_u in &uniq_r {
        let mut hbuf = vec![0u8; rw * rh];
        sliding_max_h_roi(src, w, rx0, ry0, rw, rh, r_u, &mut hbuf, &mut deque);
        h_bufs.push(hbuf);
    }

    let r_i = sw as isize;
    let rh_i = rh as isize;
    let mut dst = vec![0u8; rw * rh];
    for (idx, &dx) in half_w.iter().enumerate() {
        let dy = (idx as isize) - r_i;
        let r_u = dx.max(0) as usize;
        let buf_idx = uniq_r.iter().position(|&v| v == r_u).unwrap();
        let hbuf = &h_bufs[buf_idx];
        let y_start = (0isize).max(-dy) as usize;
        let y_end = rh_i.min(rh_i - dy).max(0) as usize;
        if y_start >= y_end {
            continue;
        }
        for ry in y_start..y_end {
            let sy = (ry as isize + dy) as usize;
            let s_slice = &hbuf[sy * rw..(sy + 1) * rw];
            let d_slice = &mut dst[ry * rw..(ry + 1) * rw];
            for (d, &s) in d_slice.iter_mut().zip(s_slice.iter()) {
                if s > *d {
                    *d = s;
                }
            }
        }
    }
    (dst, rx0, ry0, rw, rh)
}

struct StrokeMeta {
    off: usize,
    len: usize,
    x_cur: f32,
    y_cur: f32,
    adv: f32,
    rad_ss: f32,
    flags: u8,
}

#[allow(clippy::too_many_arguments)]
fn rasterize_line_core(
    h_px: usize,
    w_px: usize,
    ss: usize,
    cap_h: f32,
    slant: f32,
    contrast: f32,
    nib_angle: f32,
    taper: f32,
    superellipse: f32,
    x_height: f32,
    terminal_flat: bool,
    pts_blob: &[u8],
    strokes: &[StrokeMeta],
    extra_lines: &[(f32, f32, f32, f32, f32)],
    downsample: bool,
) -> Vec<u8> {
    let ss = ss.max(1);
    let hi_h = h_px * ss;
    let hi_w = w_px * ss;
    let ss_f = ss as f32;
    let need_morph = (superellipse > 0.02) || ((x_height - 0.66).abs() > 0.01);

    let mut buf = vec![0u8; hi_h * hi_w];
    let mut scratch: Vec<(f32, f32)> = Vec::with_capacity(64);

    for st in strokes {
        let pts_bytes = &pts_blob[st.off..st.off + st.len];
        let is_mark = (st.flags & 1) != 0;
        let is_curved = (st.flags & 2) != 0;
        let is_lower = (st.flags & 4) != 0;
        let allow_morph = (st.flags & 8) != 0;

        let n_pts = pts_bytes.len() / 8;
        scratch.clear();
        scratch.reserve(n_pts);
        for chunk in pts_bytes.chunks_exact(8) {
            let mut nx = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let mut ny = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            if need_morph && allow_morph && !is_mark {
                let (mx, my) = morph_point(nx, ny, is_curved, is_lower, superellipse, x_height);
                nx = mx;
                ny = my;
            }
            let px = (st.x_cur + nx * st.adv + (0.5 - ny) * cap_h * slant) * ss_f;
            let py = (st.y_cur + ny * cap_h) * ss_f;
            scratch.push((px, py));
        }
        draw_styled_stroke_core(
            &mut buf,
            hi_w,
            hi_h,
            &scratch,
            st.rad_ss,
            is_mark,
            if is_mark { 1.0 } else { contrast },
            nib_angle,
            if is_mark { 0.0 } else { taper },
            if is_mark { false } else { terminal_flat },
        );
    }

    for &(x0, y0, x1, y1, rad_ss) in extra_lines {
        draw_aa_capsule(&mut buf, hi_w, hi_h, x0, y0, x1, y1, rad_ss);
    }

    if downsample && ss > 1 {
        box_downsample(&buf, w_px, h_px, ss)
    } else {
        buf
    }
}

#[cfg(feature = "python")]
fn pack_strokes<'py>(
    strokes: Vec<(Bound<'py, PyBytes>, f32, f32, f32, f32, u8)>,
) -> (Vec<u8>, Vec<StrokeMeta>) {
    let mut total_bytes = 0usize;
    for (b, _, _, _, _, _) in &strokes {
        total_bytes += b.as_bytes().len();
    }
    let mut blob = Vec::with_capacity(total_bytes);
    let mut metas = Vec::with_capacity(strokes.len());
    for (pts_py, x_cur, y_cur, adv, rad_ss, flags) in strokes {
        let slice = pts_py.as_bytes();
        let off = blob.len();
        blob.extend_from_slice(slice);
        metas.push(StrokeMeta {
            off,
            len: slice.len(),
            x_cur,
            y_cur,
            adv,
            rad_ss,
            flags,
        });
    }
    (blob, metas)
}

/// Rasterize all strokes + optional straight lines (serif feet / arabic joins)
/// for a full line of text, returning a downsampled uint8 mask of shape (h_px, w_px).
/// Releases the Python GIL during rasterization.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rasterize_line<'py>(
    py: Python<'py>,
    h_px: usize,
    w_px: usize,
    ss: usize,
    cap_h: f32,
    slant: f32,
    contrast: f32,
    nib_angle: f32,
    taper: f32,
    superellipse: f32,
    x_height: f32,
    terminal_flat: bool,
    strokes: Vec<(Bound<'py, PyBytes>, f32, f32, f32, f32, u8)>,
    extra_lines: Vec<(f32, f32, f32, f32, f32)>,
    downsample: bool,
) -> Bound<'py, PyBytes> {
    let (blob, metas) = pack_strokes(strokes);
    let out = py.detach(|| {
        rasterize_line_core(
            h_px,
            w_px,
            ss,
            cap_h,
            slant,
            contrast,
            nib_angle,
            taper,
            superellipse,
            x_height,
            terminal_flat,
            &blob,
            &metas,
            &extra_lines,
            downsample,
        )
    });
    PyBytes::new(py, &out)
}

/// Rasterize + optional elliptical stroke dilation + tight bbox crop (`alpha > 12`)
/// completely outside the GIL. Returns `(tight_bytes, x0, y0, x1, y1)`.
/// If no pixel exceeds 12, returns `(b"", 0, 0, 0, 0)`.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rasterize_line_tight<'py>(
    py: Python<'py>,
    h_px: usize,
    w_px: usize,
    ss: usize,
    cap_h: f32,
    slant: f32,
    contrast: f32,
    nib_angle: f32,
    taper: f32,
    superellipse: f32,
    x_height: f32,
    terminal_flat: bool,
    strokes: Vec<(Bound<'py, PyBytes>, f32, f32, f32, f32, u8)>,
    extra_lines: Vec<(f32, f32, f32, f32, f32)>,
    stroke_width: usize,
) -> (Bound<'py, PyBytes>, usize, usize, usize, usize) {
    let (blob, metas) = pack_strokes(strokes);
    let (tight, x0, y0, x1, y1) = py.detach(|| {
        let alpha = rasterize_line_core(
            h_px,
            w_px,
            ss,
            cap_h,
            slant,
            contrast,
            nib_angle,
            taper,
            superellipse,
            x_height,
            terminal_flat,
            &blob,
            &metas,
            &extra_lines,
            true,
        );
        // First pass: find bounding box of non-zero pixels (and >12 if sw==0)
        let mut nz_min_x = w_px;
        let mut nz_min_y = h_px;
        let mut nz_max_x = 0usize;
        let mut nz_max_y = 0usize;
        let mut found_nz = false;
        let thr = if stroke_width > 0 { 0u8 } else { 12u8 };
        for y in 0..h_px {
            let row = y * w_px;
            for x in 0..w_px {
                if alpha[row + x] > thr {
                    if x < nz_min_x { nz_min_x = x; }
                    if x > nz_max_x { nz_max_x = x; }
                    if y < nz_min_y { nz_min_y = y; }
                    if y > nz_max_y { nz_max_y = y; }
                    found_nz = true;
                }
            }
        }
        if !found_nz {
            return (Vec::new(), 0, 0, 0, 0);
        }
        if stroke_width == 0 {
            let x0 = nz_min_x;
            let y0 = nz_min_y;
            let x1 = nz_max_x + 1;
            let y1 = nz_max_y + 1;
            let tw = x1 - x0;
            let th = y1 - y0;
            let mut out = Vec::with_capacity(tw * th);
            for y in y0..y1 {
                let start = y * w_px + x0;
                out.extend_from_slice(&alpha[start..start + tw]);
            }
            return (out, x0, y0, x1, y1);
        }

        let (dil, rx0, ry0, rw, rh) = dilate_ellipse_tight(
            &alpha,
            w_px,
            h_px,
            stroke_width,
            nz_min_x,
            nz_min_y,
            nz_max_x + 1,
            nz_max_y + 1,
        );
        let mut min_x = rw;
        let mut min_y = rh;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut found = false;
        for ry in 0..rh {
            let row = ry * rw;
            for rx in 0..rw {
                if dil[row + rx] > 12 {
                    if rx < min_x { min_x = rx; }
                    if rx > max_x { max_x = rx; }
                    if ry < min_y { min_y = ry; }
                    if ry > max_y { max_y = ry; }
                    found = true;
                }
            }
        }
        if !found {
            return (Vec::new(), 0, 0, 0, 0);
        }
        let tx0 = min_x;
        let ty0 = min_y;
        let tx1 = max_x + 1;
        let ty1 = max_y + 1;
        let tw = tx1 - tx0;
        let th = ty1 - ty0;
        let mut out = Vec::with_capacity(tw * th);
        for ry in ty0..ty1 {
            let start = ry * rw + tx0;
            out.extend_from_slice(&dil[start..start + tw]);
        }
        (out, rx0 + tx0, ry0 + ty0, rx0 + tx1, ry0 + ty1)
    });
    (PyBytes::new(py, &tight), x0, y0, x1, y1)
}

/// Extract Zero-Font source typography geometry outside the GIL.
/// Input: `gray_f32_bytes` (w*h f32 LE), `raw_ink_bytes` (w*h u8), `w`, `h`, `bg_lum`, `dark_text`, `is_sfx`, `return_core_ink`.
/// Returns `(thickness, variation, slant, nib_contrast, aspect, is_serif, core_ink_bytes)`.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn extract_typography_geometry<'py>(
    py: Python<'py>,
    gray_f32_bytes: &Bound<'py, PyBytes>,
    raw_ink_bytes: &Bound<'py, PyBytes>,
    w: usize,
    h: usize,
    bg_lum: f32,
    dark_text: bool,
    is_sfx: bool,
    return_core_ink: bool,
) -> PyResult<(f64, f64, f64, f64, f64, bool, Bound<'py, PyBytes>)> {
    let n = w
        .checked_mul(h)
        .ok_or_else(|| PyValueError::new_err("image dimensions overflow"))?;
    let expected_g = n
        .checked_mul(4)
        .ok_or_else(|| PyValueError::new_err("gray byte length overflow"))?;
    let g_bytes = gray_f32_bytes.as_bytes();
    let ink_bytes = raw_ink_bytes.as_bytes();
    if g_bytes.len() != expected_g || ink_bytes.len() != n {
        return Err(PyValueError::new_err("gray/raw_ink buffer length mismatch"));
    }
    let mut gray = Vec::with_capacity(n);
    for chunk in g_bytes.chunks_exact(4) {
        gray.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let raw_ink = ink_bytes.to_vec();
    let res = py.detach(|| {
        style_extract::extract_typography_geometry_core(&gray, &raw_ink, w, h, bg_lum, dark_text, is_sfx)
    });
    let core_py = if return_core_ink {
        PyBytes::new(py, &res.core_ink)
    } else {
        PyBytes::new(py, &[])
    };
    Ok((
        res.thickness,
        res.variation,
        res.slant,
        res.nib_contrast,
        res.aspect,
        res.is_serif,
        core_py,
    ))
}

#[cfg(feature = "python")]
#[pymodule]
fn zerofont_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(catmull_rom, m)?)?;
    m.add_function(wrap_pyfunction!(resample_linear, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize_line, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize_line_tight, m)?)?;
    m.add_function(wrap_pyfunction!(extract_typography_geometry, m)?)?;
    Ok(())
}
