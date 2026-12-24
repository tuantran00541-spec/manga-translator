//! Native Zero-Font spline evaluation and anti-aliased stroke rasterization.
//!
//! Pure Rust / PyO3 (abi3-py311) with zero external crate dependencies beyond pyo3.
//! Mirrors the exact math of `app/render/zero_font.py` (`_catmull_rom`,
//! `_resample_linear`, `_morph_stroke_pts`, `_draw_styled_stroke`,
//! `_rasterize_styled_line_into`) + 2x2 box downsampling in a single native call.

use std::f32::consts::PI;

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
    let x0 = (cx - rx).max(0) as usize;
    let x1 = (cx + rx).min(w as i32 - 1);
    let y0 = (cy - ry).max(0) as usize;
    let y1 = (cy + ry).min(h as i32 - 1);
    if x1 < x0 as i32 || y1 < y0 as i32 {
        return;
    }
    for py in y0..=(y1 as usize) {
        let row = py * w;
        for px in x0..=(x1 as usize) {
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
    if is_lower && (x_height - 0.66).abs() > 0.01 {
        let old_top = 0.34_f32;
        let new_top = (1.0 - x_height).clamp(0.18, 0.44);
        if y >= 0.25 && y <= 1.05 {
            let t = (y - old_top) / (1.0 - old_top);
            y = new_top + t * (1.0 - new_top);
        } else if y < 0.25 {
            y += new_top - old_top;
        }
    }
    if is_curved && superellipse > 0.02 {
        let cy = if is_lower { 0.67_f32 } else { 0.50_f32 };
        let dx = (x - 0.50).abs() * 2.0;
        let dy = (y - cy).abs() * (if is_lower { 3.0 } else { 2.0 });
        let diag = (dx.min(1.0) * dy.min(1.0)).powf(0.85);
        let gain = 1.0 + superellipse * 0.24 * diag;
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

/// Rasterize all strokes + optional straight lines (serif feet / arabic joins)
/// for a full line of text, returning a downsampled uint8 mask of shape (h_px, w_px).
///
/// Each stroke tuple is:
///   (pts_f32_bytes, x_cur, y_cur, adv, rad_ss, flags)
/// where flags bitmask:
///   bit 0: is_mark
///   bit 1: is_curved
///   bit 2: is_lower
///   bit 3: allow_morph
///
/// Each extra line tuple is:
///   (x0, y0, x1, y1, rad_ss)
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
    let ss = ss.max(1);
    let hi_h = h_px * ss;
    let hi_w = w_px * ss;
    let ss_f = ss as f32;
    let need_morph = (superellipse > 0.02) || ((x_height - 0.66).abs() > 0.01);

    let mut buf = vec![0u8; hi_h * hi_w];
    let mut scratch: Vec<(f32, f32)> = Vec::with_capacity(64);

    for (pts_py, x_cur, y_cur, adv, rad_ss, flags) in strokes {
        let pts_bytes = pts_py.as_bytes();
        let is_mark = (flags & 1) != 0;
        let is_curved = (flags & 2) != 0;
        let is_lower = (flags & 4) != 0;
        let allow_morph = (flags & 8) != 0;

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
            let px = (x_cur + nx * adv + (0.5 - ny) * cap_h * slant) * ss_f;
            let py = (y_cur + ny * cap_h) * ss_f;
            scratch.push((px, py));
        }
        draw_styled_stroke_core(
            &mut buf,
            hi_w,
            hi_h,
            &scratch,
            rad_ss,
            is_mark,
            if is_mark { 1.0 } else { contrast },
            nib_angle,
            if is_mark { 0.0 } else { taper },
            if is_mark { false } else { terminal_flat },
        );
    }

    for (x0, y0, x1, y1, rad_ss) in extra_lines {
        draw_aa_capsule(&mut buf, hi_w, hi_h, x0, y0, x1, y1, rad_ss);
    }

    if downsample && ss > 1 {
        let out = box_downsample(&buf, w_px, h_px, ss);
        PyBytes::new(py, &out)
    } else {
        PyBytes::new(py, &buf)
    }
}

#[cfg(feature = "python")]
#[pymodule]
fn zerofont_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(catmull_rom, m)?)?;
    m.add_function(wrap_pyfunction!(resample_linear, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize_line, m)?)?;
    Ok(())
}
