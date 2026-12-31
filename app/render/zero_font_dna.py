"""Zero-Font spline resampling and 12-axis source typography StyleDNA extractor."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from app.render.source_ink import source_ink
from app.render import zero_font_native as _zfn


def _catmull_rom(pts: list[tuple[float, float]], samples_per_seg: int = 8) -> np.ndarray:
    rs_out = _zfn.catmull_rom_rs(pts, samples_per_seg)
    if rs_out is not None:
        return rs_out
    arr = np.array(pts, dtype=np.float32)
    if len(arr) < 3:
        return arr
    ext = np.vstack([2 * arr[0] - arr[1], arr, 2 * arr[-1] - arr[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(arr[-1])
    return np.array(out, dtype=np.float32)


def _resample_linear(pts: list[tuple[float, float]], step: float = 0.05) -> np.ndarray:
    rs_out = _zfn.resample_linear_rs(pts, step)
    if rs_out is not None:
        return rs_out
    if len(pts) < 2:
        return np.array(pts, dtype=np.float32)
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return np.array(out, dtype=np.float32)


_SERIF_FEET: dict[str, list[tuple[float, float]]] = {
    "A": [(0.06, 1.0), (0.94, 1.0)],
    "E": [(0.16, 0.0), (0.16, 1.0)],
    "F": [(0.16, 0.0), (0.16, 1.0)],
    "H": [(0.16, 0.0), (0.16, 1.0), (0.84, 0.0), (0.84, 1.0)],
    "I": [(0.50, 0.0), (0.50, 1.0)],
    "K": [(0.16, 0.0), (0.16, 1.0), (0.86, 1.0)],
    "L": [(0.18, 0.0), (0.18, 1.0)],
    "M": [(0.08, 1.0), (0.92, 1.0)],
    "N": [(0.16, 1.0), (0.84, 0.0)],
    "P": [(0.16, 0.0), (0.16, 1.0)],
    "R": [(0.16, 0.0), (0.16, 1.0), (0.86, 1.0)],
    "T": [(0.50, 1.0)],
    "Y": [(0.50, 1.0)],
}


# ---------------------------------------------------------------------------
# 4. 12-Axis MetaFont Style DNA & Source Extractor
# ---------------------------------------------------------------------------
def _default_style() -> dict[str, Any]:
    return {
        "aspect": 0.64,
        "thickness": 0.068,
        "variation": 2.0,
        "slant": 0.0,
        "nib_contrast": 1.0,
        "nib_angle": 0.0,
        "taper": 0.0,
        "superellipse": 0.0,
        "terminal": "round",  # "round" | "flat" | "serif"
        "x_height": 0.66,     # lowercase x-height ratio [0.56..0.76]
        "jitter": 0.0,
        "c_top": [18.0, 18.0, 18.0],
        "c_bot": [18.0, 18.0, 18.0],
        "outline_color": None,
        "shadow": False,
        "shadow_vertical": False,
    }


def extract_source_typography_style(
    raw_bgr: np.ndarray | None,
    box: tuple[int, int, int, int],
    *,
    is_sfx: bool = False,
    include_color: bool = True,
) -> dict[str, Any]:
    st = _default_style()
    if raw_bgr is None or raw_bgr.ndim < 2 or raw_bgr.size == 0:
        return st
    H, W = raw_bgr.shape[:2]
    x1, y1, x2, y2 = (max(0, min(W, int(box[0]))), max(0, min(H, int(box[1]))),
                      max(0, min(W, int(box[2]))), max(0, min(H, int(box[3]))))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return st
    reg = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    pad = max(3, min(10, (y2 - y1) // 6))
    sub = raw_bgr[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
    if sub.size == 0:
        return st
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(np.float32) if sub.ndim == 3 else sub.astype(np.float32)
    b_ring = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_lum = float(np.median(b_ring))
    dark_text = bg_lum > 128.0

    raw_ink = source_ink(raw_bgr, {"region": reg})
    if raw_ink is None or raw_ink.shape != gray.shape or int(raw_ink.sum()) < 15:
        return st

    rs_geom = _zfn.extract_typography_geometry_rs(
        gray, raw_ink, bg_lum, dark_text, is_sfx, return_core_ink=include_color
    )
    if rs_geom is not None:
        thickness, variation, slant, nib_contrast, aspect, is_serif, core_ink_rs = rs_geom
        st["thickness"] = thickness
        st["variation"] = variation
        st["slant"] = slant
        st["nib_contrast"] = nib_contrast
        st["aspect"] = aspect
        st["terminal"] = "serif" if is_serif else "round"
        if not include_color:
            return st
        core_ink = core_ink_rs if core_ink_rs is not None else raw_ink
    else:
        vals_in = gray[raw_ink > 0]
        if dark_text and len(vals_in) > 20:
            ink_p10 = float(np.percentile(vals_in, 10))
            core_thr = min(bg_lum - 45.0, ink_p10 + 0.35 * (bg_lum - ink_p10))
            core_ink = ((raw_ink > 0) & (gray <= core_thr)).astype(np.uint8)
            if int(core_ink.sum()) < 0.25 * int(raw_ink.sum()):
                core_ink = raw_ink
        else:
            core_ink = raw_ink

        # Strip edge-touching bubble borders
        num_l, lbls, st_all, _ = cv2.connectedComponentsWithStats(core_ink, 8)
        ch_h, ch_w = core_ink.shape[:2]
        clean_core = core_ink.copy()
        for ci in range(1, num_l):
            sx, sy, sw, sh, _ = st_all[ci]
            if (sx <= 1 or sy <= 1 or sx + sw >= ch_w - 1 or sy + sh >= ch_h - 1) and (sw > ch_w * 0.65 or sh > ch_h * 0.65):
                clean_core[lbls == ci] = 0
        if int(clean_core.sum()) >= 20:
            core_ink = clean_core

        # Line height
        row_sum = core_ink.sum(axis=1)
        active = row_sum > max(2, int(core_ink.shape[1] * 0.03))
        bands, in_b, b_start = [], False, 0
        for i, a in enumerate(active):
            if a and not in_b:
                in_b, b_start = True, i
            elif not a and in_b:
                in_b = False
                if i - b_start >= 8:
                    bands.append(i - b_start)
        if in_b and len(active) - b_start >= 8:
            bands.append(len(active) - b_start)
        line_h = float(np.median(bands)) if bands else max(20.0, float(core_ink.shape[0]) * 0.45)

        # Thickness & brush variation
        dist = cv2.distanceTransform(core_ink, cv2.DIST_L2, 5)
        dvals = dist[core_ink > 0]
        if len(dvals) > 10:
            q25, q80, q90 = np.percentile(dvals, (25, 80, 90))
            st["thickness"] = float(np.clip(float(q80) / max(12.0, line_h), 0.048, 0.132))
            st["variation"] = float(np.clip(float(q90 / max(1.0, q25)), 1.1, 4.2))

        # Slant (smoothed Sobel orientation on vertical edges)
        smooth_ink = cv2.GaussianBlur(core_ink.astype(np.float32), (7, 7), 1.6)
        gx = cv2.Sobel(smooth_ink, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth_ink, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        if int((mag > 0.05).sum()) > 30:
            edge_sel = mag > float(np.percentile(mag[mag > 0.05], 40))
            vert_mask = np.abs(gx[edge_sel]) > np.abs(gy[edge_sel]) * 1.35
            if int(vert_mask.sum()) > 20:
                gx_v, gy_v = gx[edge_sel][vert_mask], gy[edge_sel][vert_mask]
                ratios = gy_v / np.where(gx_v >= 0, np.maximum(gx_v, 1e-4), np.minimum(gx_v, -1e-4))
                ratios = ratios[np.abs(ratios) <= 0.45]
                if len(ratios) > 15:
                    sl = float(np.median(ratios))
                    st["slant"] = 0.0 if abs(sl) < 0.045 else float(np.clip(sl, -0.30, 0.30))

        # Directional stroke contrast (vertical stem vs horizontal bar -> nib_contrast & serif)
        if int(core_ink.sum()) > 40 and int((mag > 0.05).sum()) > 30:
            edge_hi = mag > float(np.percentile(mag[mag > 0.05], 45))
            v_e = ((np.abs(gx) > np.abs(gy) * 1.5) & edge_hi).astype(np.uint8)
            h_e = ((np.abs(gy) > np.abs(gx) * 1.5) & edge_hi).astype(np.uint8)
            k_nb = np.ones((5, 5), np.uint8)
            v_band = (cv2.dilate(v_e, k_nb) > 0) & (core_ink > 0) & (cv2.dilate(h_e, k_nb) == 0)
            h_band = (cv2.dilate(h_e, k_nb) > 0) & (core_ink > 0) & (cv2.dilate(v_e, k_nb) == 0)
            if int(v_band.sum()) >= 15 and int(h_band.sum()) >= 15:
                v_w = float(np.percentile(dist[v_band], 80))
                h_w = float(np.percentile(dist[h_band], 80))
                hv_ratio = v_w / max(0.6, h_w)
                if hv_ratio >= 1.38:
                    st["nib_contrast"] = float(np.clip(hv_ratio, 1.35, 2.5))
                    if abs(float(st["slant"])) < 0.08:
                        st["terminal"] = "serif"

        # Aspect
        _, _, stats_cc, _ = cv2.connectedComponentsWithStats(core_ink, 8)
        cc_ratios = [
            s[2] / s[3] for s in stats_cc[1:]
            if s[4] >= 15 and line_h * 0.45 <= s[3] <= line_h * 1.35 and 0.25 <= (s[2] / s[3]) <= 1.35
        ]
        if len(cc_ratios) >= 4:
            st["aspect"] = float(np.clip(float(np.median(cc_ratios)), 0.54, 0.78))

        # Guard against tiny/punctuation-only crops (e.g. "..." thought bubbles) spiking thickness
        if line_h < 16.0 or len(cc_ratios) < 2:
            st["thickness"] = 0.068
            st["slant"] = 0.0
            st["nib_contrast"] = 1.0
            st["terminal"] = "round"
        elif not is_sfx:
            st["thickness"] = min(0.095, float(st["thickness"]))

        if not include_color:
            return st

    # Color / gradient / outline / shadow
    if sub.ndim == 3 and int(core_ink.sum()) > 15:
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        colored_mask = (core_ink > 0) & (hsv[:, :, 1] >= 125) & (hsv[:, :, 2] >= 105)
        dark_mask = (core_ink > 0) & (hsv[:, :, 2] <= 75)
        has_colored_dark_out = False
        if int(colored_mask.sum()) >= 40 and int(dark_mask.sum()) >= 40 and not is_sfx:
            c_border = (cv2.dilate(colored_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~colored_mask
            if float((c_border & dark_mask).sum()) / max(1, int(c_border.sum())) >= 0.55:
                has_colored_dark_out = True
        if has_colored_dark_out:
            fill_pix = sub[colored_mask].astype(np.float32)
            ys_c, _ = np.nonzero(colored_mask)
            yn = (ys_c - ys_c.min()) / max(1.0, float(ys_c.max() - ys_c.min()))
            tp, bp = fill_pix[yn < 0.35], fill_pix[yn > 0.65]
            st["c_top"] = (np.median(tp, axis=0) if len(tp) else np.median(fill_pix, axis=0)).tolist()
            st["c_bot"] = (np.median(bp, axis=0) if len(bp) else np.median(fill_pix, axis=0)).tolist()
            st["outline_color"] = np.median(sub[dark_mask].astype(np.float32), axis=0).tolist()
        else:
            ys, _ = np.nonzero(core_ink)
            ink_pix = sub[core_ink > 0].astype(np.float32)
            yn = (ys - ys.min()) / max(1.0, float(ys.max() - ys.min()))
            tp, bp = ink_pix[yn < 0.35], ink_pix[yn > 0.65]
            st["c_top"] = (np.median(tp, axis=0) if len(tp) else np.median(ink_pix, axis=0)).tolist()
            st["c_bot"] = (np.median(bp, axis=0) if len(bp) else np.median(ink_pix, axis=0)).tolist()
            ink_lum = float(np.median(ink_pix.mean(axis=1)))
            d1 = cv2.dilate(core_ink, np.ones((7, 7), np.uint8)) & (1 - core_ink)
            d2 = cv2.dilate(core_ink, np.ones((21, 21), np.uint8)) & (1 - cv2.dilate(core_ink, np.ones((9, 9), np.uint8)))
            r1 = sub[d1 > 0].astype(np.float32)
            r2 = sub[d2 > 0].astype(np.float32)
            if len(r1) > 20 and len(r2) > 20:
                if (float(np.median(r1.mean(axis=1))) > 235 and float(np.median(r2.mean(axis=1))) < 215 and ink_lum < 160) or is_sfx:
                    st["outline_color"] = [255.0, 255.0, 255.0]
                mid1 = (gray > ink_lum + 35.0) & (gray < bg_lum - 18.0) & (d1 > 0)
                mid2 = (gray > ink_lum + 35.0) & (gray < bg_lum - 18.0) & (d2 > 0)
                if bg_lum > 220 and float(mid1.sum()) / max(1, int(d1.sum())) > 0.22 and float(mid2.sum()) / max(1, int(d2.sum())) > 0.05:
                    st["shadow"] = True
                    sy_m, sx_m = np.nonzero(mid2)
                    if len(sy_m) > 20:
                        st["shadow_vertical"] = float(np.std(sy_m)) > float(np.std(sx_m)) * 0.72
    return st



