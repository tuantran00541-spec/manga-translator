"""Zero-Font stroke rasterizer, line wrapping, and spline/stroke caches."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from app.render import zero_font_native as _zfn
from app.render.zero_font_dna import _SERIF_FEET, _catmull_rom, _resample_linear
from app.render.zero_font_glyphs import (
    KERNING,
    _ARABIC_NON_JOIN_LEFT,
    _decompose_vi_char_checked,
    _is_arabic_char,
    _is_cjk_char,
    _visual_line_order,
    decompose_vi_char,
    get_glyph_strokes,
)

# ---------------------------------------------------------------------------
# 4b. 12-Axis Geometry Morphing & Inverse Style Fitter (glyph_crawler DT/Dice)
# ---------------------------------------------------------------------------
def _morph_stroke_pts(
    pts: np.ndarray,
    *,
    is_curved: bool,
    is_lower: bool,
    superellipse: float,
    x_height: float,
) -> np.ndarray:
    out = pts.copy()
    if is_lower and abs(x_height - 0.66) > 0.01:
        y_top_new = 1.0 - float(np.clip(x_height, 0.54, 0.78))
        lo_mask = (out[:, 1] >= 0.34) & (out[:, 1] <= 1.00)
        hi_mask = out[:, 1] < 0.34
        out[lo_mask, 1] = y_top_new + (out[lo_mask, 1] - 0.34) / 0.66 * (1.0 - y_top_new)
        if y_top_new > 0.02:
            out[hi_mask, 1] = out[hi_mask, 1] / 0.34 * y_top_new

    if is_curved and superellipse > 0.02:
        cy = 0.67 if is_lower else 0.50
        ry = 0.33 if is_lower else 0.50
        dx = (out[:, 0] - 0.50) / 0.42
        dy = (out[:, 1] - cy) / max(0.15, ry)
        r_euc = np.hypot(dx, dy)
        r_inf = np.maximum(np.abs(dx), np.abs(dy))
        push = np.where(r_inf > 1e-4, r_euc / np.maximum(r_inf, 1e-4), 1.0)
        gain = 1.0 + float(np.clip(superellipse, 0.0, 1.0)) * 0.36 * np.clip(push - 1.0, 0.0, 0.45)
        out[:, 0] = np.clip(0.50 + (out[:, 0] - 0.50) * gain, 0.02, 0.98)
        out[:, 1] = np.clip(cy + (out[:, 1] - cy) * gain, 0.0 if not is_lower else 0.30, 1.02)
    return out


def _draw_styled_stroke(
    mask_hi: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    *,
    base_rad_ss: float,
    is_mark: bool,
    contrast: float,
    nib_angle: float,
    taper: float,
    terminal: str,
) -> None:
    n_p = len(px)
    r_base = max(1.0, base_rad_ss * (0.76 if is_mark else 1.0))
    if n_p == 1:
        cv2.circle(mask_hi, (int(round(px[0])), int(round(py[0]))), max(1, int(round(r_base))), 255, -1, cv2.LINE_AA)
        return

    use_nib = (contrast >= 1.18) or (taper >= 0.15) or (terminal == "flat")
    if not use_nib:
        t_px = max(1, int(round(r_base * 2.0)))
        pts_i = np.round(np.column_stack([px, py])).astype(np.int32)
        cv2.polylines(mask_hi, [pts_i], False, 255, thickness=t_px, lineType=cv2.LINE_AA)
        return

    inv_c = 1.0 / float(np.clip(contrast, 1.0, 2.8))
    min_r = max(0.8, r_base * inv_c * (1.0 - 0.38 * max(0.0, taper)))
    step_px = max(1.0, min_r * 0.55)
    for i in range(n_p - 1):
        x0, y0 = float(px[i]), float(py[i])
        x1, y1 = float(px[i + 1]), float(py[i + 1])
        dist = math.hypot(x1 - x0, y1 - y0)
        n_sub = max(1, int(math.ceil(dist / step_px)))
        t0 = i / max(1, n_p - 1)
        t1 = (i + 1) / max(1, n_p - 1)
        end_k = n_sub + 1 if i == n_p - 2 else n_sub
        for k in range(end_k):
            u = k / n_sub
            t = t0 + (t1 - t0) * u
            p_mult = (1.0 - taper * 0.38 * (1.0 - math.sin(math.pi * t) ** 0.65)) if taper > 0.05 else 1.0
            rx = max(1, int(round(r_base * p_mult)))
            ry = max(1, int(round(r_base * p_mult * inv_c)))
            cx_i = int(round(x0 + (x1 - x0) * u))
            cy_i = int(round(y0 + (y1 - y0) * u))
            if terminal == "flat" and contrast <= 1.25:
                cv2.rectangle(mask_hi, (cx_i - rx, cy_i - ry), (cx_i + rx, cy_i + ry), 255, -1)
            else:
                cv2.ellipse(mask_hi, (cx_i, cy_i), (rx, ry), nib_angle, 0, 360, 255, -1, cv2.LINE_AA)


_CAP_H_RATIO = 0.60
_CAP_TOP_RATIO = 0.30
_ASCENT_RATIO = 0.92
_DESCENT_RATIO = 0.24


def _stroke_radius(cap_h: float, dna: dict[str, Any], *, min_rad: float = 0.85) -> float:
    # The radius floor scales with cap height: a fixed 0.85px floor made
    # the effective stroke ~5.7px against a ~5.4px advance at size 14,
    # merging glyphs and closing counters (2026-12-28 manga audit).
    floor = min(min_rad, cap_h * 0.045)
    return max(floor, cap_h * float(dna.get("thickness", 0.068)) * 0.86)


def _mark_geometry(
    cap_h: float, dna: dict[str, Any], *, ss: int = 2, min_rad: float = 0.85
) -> tuple[float, float, float]:
    """Normalized base/mark stroke radii and ink gap for mark placement."""
    base_rad = _stroke_radius(cap_h, dna, min_rad=min_rad)
    r_base = max(1.0, base_rad * ss) / ss / cap_h
    r_mark = max(1.0, base_rad * ss * 0.76) / ss / cap_h
    ramp = min(1.0, max(0.0, (cap_h - 7.2) / 1.8))
    clear = max(2.9 * ramp, 0.56 * base_rad * ramp) / cap_h
    return round(r_base, 4), round(r_mark, 4), round(clear, 4)




def _rasterize_styled_line_into(
    canvas: np.ndarray,
    vis_ln: str,
    x_start: float,
    y_start: float,
    cap_h: float,
    dna: dict[str, Any],
    *,
    ss: int = 2,
    min_rad: float = 0.85,
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    draw_arabic_join: bool = True,
) -> None:
    """Single-source styled line rasterizer shared by probe, box renderer, and ZeroFontFace."""
    aspect = float(dna.get("aspect", 0.66))
    slant = float(dna.get("slant", 0.0))
    contrast = float(dna.get("nib_contrast", 1.0))
    nib_angle = float(dna.get("nib_angle", 0.0))
    taper = float(dna.get("taper", 0.0))
    superellipse = float(dna.get("superellipse", 0.0))
    terminal = str(dna.get("terminal", "round"))
    x_height = float(dna.get("x_height", 0.66))
    need_morph = (superellipse > 0.02) or (abs(x_height - 0.66) > 0.01)

    is_rtl_line = any(_is_arabic_char(c) for c in vis_ln)
    mark_geom = _mark_geometry(cap_h, dna, ss=ss, min_rad=min_rad)
    cached_chars = [_cached_glyph_splines(c, mark_geom) for c in vis_ln]
    advs = [cc[0] * aspect * cap_h for cc in cached_chars]
    sp = (0.04 if is_rtl_line else 0.16) * aspect * cap_h
    base_rad = _stroke_radius(cap_h, dna, min_rad=min_rad)

    x_cur = float(x_start)
    y_cur = float(y_start)
    prev_b = ""
    for idx, (ch, cc, adv) in enumerate(zip(vis_ln, cached_chars, advs)):
        b = decompose_vi_char(ch)[0].upper()
        if idx > 0:
            x_cur += sp + (0.0 if is_rtl_line else KERNING.get((prev_b, b), 0.0) * aspect * cap_h)
        if ch != " ":
            _, is_lo, is_cjk_ch, is_hangul, _, _, strokes = cc
            y_jit = float(rng.uniform(-jitter, jitter) * cap_h * 0.06) if (rng is not None and jitter > 0.01) else 0.0
            rad_ch = base_rad * (0.78 if is_cjk_ch else 1.0)
            for is_mark, is_c, pts in strokes:
                if need_morph and not is_mark and not is_rtl_line and not is_cjk_ch and not is_hangul:
                    pts = _morph_stroke_pts(
                        pts, is_curved=is_c, is_lower=is_lo,
                        superellipse=superellipse, x_height=x_height,
                    )
                px = (x_cur + pts[:, 0] * adv + (0.5 - pts[:, 1]) * cap_h * slant) * ss
                py = (y_cur + y_jit + pts[:, 1] * cap_h) * ss
                _draw_styled_stroke(
                    canvas, px, py,
                    base_rad_ss=rad_ch * ss,
                    is_mark=is_mark,
                    contrast=contrast if not is_mark else 1.0,
                    nib_angle=nib_angle,
                    taper=taper if not is_mark else 0.0,
                    terminal=terminal if not is_mark else "round",
                )
            if terminal == "serif" and not is_lo and not is_cjk_ch and b in _SERIF_FEET:
                foot_w = max(0.15 * adv, base_rad * 1.95)
                foot_t = max(1, int(round(base_rad * 0.44 * ss)))
                for fx, fy in _SERIF_FEET[b]:
                    cx_f = x_cur + fx * adv + (0.5 - fy) * cap_h * slant
                    cy_f = y_cur + y_jit + fy * cap_h
                    cv2.line(
                        canvas,
                        (int(round((cx_f - foot_w) * ss)), int(round(cy_f * ss))),
                        (int(round((cx_f + foot_w) * ss)), int(round(cy_f * ss))),
                        255, thickness=max(1, foot_t * 2), lineType=cv2.LINE_AA,
                    )
            if draw_arabic_join and is_rtl_line and idx > 0 and _is_arabic_char(ch) and _is_arabic_char(vis_ln[idx - 1]):
                if ch not in _ARABIC_NON_JOIN_LEFT and vis_ln[idx - 1] not in ("،", "؟"):
                    y_join = int(round((y_cur + 0.78 * cap_h) * ss))
                    x_j0 = int(round((x_cur - sp - 0.14 * advs[idx - 1]) * ss))
                    x_j1 = int(round((x_cur + 0.16 * adv) * ss))
                    cv2.line(
                        canvas, (x_j0, y_join), (x_j1, y_join),
                        255, thickness=max(1, int(round(base_rad * ss * 1.6))), lineType=cv2.LINE_AA,
                    )
        x_cur += adv
        prev_b = b


# ---------------------------------------------------------------------------
# 5. Layout, Wrapping & Main Entry Point
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2048)
def _char_advance_and_base(ch: str) -> tuple[float, str]:
    _, _, rw = get_glyph_strokes(ch)
    b = _decompose_vi_char_checked(ch)[0].upper()
    return float(rw), b


@lru_cache(maxsize=8192)
def _line_units(line: str) -> float:
    u = 0.0
    prev = ""
    for idx, ch in enumerate(line):
        rw, b = _char_advance_and_base(ch)
        u += rw
        if idx > 0:
            u += 0.16 + KERNING.get((prev, b), 0.0)
        prev = b
    return u


def _wrap_text(text: str, max_units: float) -> list[str]:
    lines: list[str] = []
    for para in str(text or "").splitlines():
        words = para.split()
        if not words:
            continue
        # Split long spaceless tokens (e.g. CJK sentences) into char chunks that fit max_units
        tokens: list[tuple[str, bool]] = []
        for w in words:
            if _line_units(w) <= max_units or len(w) <= 1:
                tokens.append((w, True))
            else:
                chunk = ""
                for ch in w:
                    cand = chunk + ch
                    if chunk and _line_units(cand) > max_units:
                        tokens.append((chunk, False))
                        chunk = ch
                    else:
                        chunk = cand
                if chunk:
                    tokens.append((chunk, True))
        cur = tokens[0][0]
        cur_need_space = tokens[0][1]
        for tok, need_space in tokens[1:]:
            sep = " " if cur_need_space else ""
            cand = f"{cur}{sep}{tok}"
            if _line_units(cand) <= max_units:
                cur = cand
            else:
                lines.append(cur)
                cur = tok
            cur_need_space = need_space
        lines.append(cur)
    return lines or [str(text or "").strip()]






@lru_cache(maxsize=4096)
def _cached_glyph_splines(
    ch: str,
    mark_geom: tuple[float, float, float] | None = None,
) -> tuple[float, bool, bool, bool, float, float, tuple[tuple[bool, bool, np.ndarray], ...]]:
    """Precompute and cache Catmull-Rom / resampled stroke arrays and vertical bounds per char."""
    base_ch, is_lo, marks = decompose_vi_char(ch)
    if not marks and mark_geom is not None:
        return _cached_glyph_splines(ch, None)
    is_cjk_ch = _is_cjk_char(ch)
    is_hangul = 0xAC00 <= ord(ch) <= 0xD7A3
    bs, ms, adv_u = get_glyph_strokes(ch, mark_geom=mark_geom)
    strokes: list[tuple[bool, bool, np.ndarray]] = []
    y_min, y_max = 1.0, 0.0
    for is_mark, s_list in ((False, bs), (True, ms)):
        for is_c, raw_pts in s_list:
            pts = _catmull_rom(raw_pts, 4 if is_cjk_ch else 6) if is_c else _resample_linear(raw_pts, 0.10 if is_cjk_ch else 0.06)
            pts.setflags(write=False)
            y_min = min(y_min, float(pts[:, 1].min()))
            y_max = max(y_max, float(pts[:, 1].max()))
            strokes.append((is_mark, is_c, pts))
    if not strokes:
        y_min, y_max = 0.0, 1.0
    return adv_u, is_lo, is_cjk_ch, is_hangul, y_min, y_max, tuple(strokes)


@lru_cache(maxsize=4096)
def _cached_glyph_stroke_bytes(
    ch: str,
    mark_geom: tuple[float, float, float] | None = None,
) -> tuple[float, bool, bool, bool, tuple[tuple[bytes, int], ...]]:
    """Pre-packed f32 stroke bytes + bitflags for the native zerofont_rs lane."""
    adv_u, is_lo, is_cjk_ch, is_hangul, _, _, strokes = _cached_glyph_splines(ch, mark_geom)
    packed = []
    for is_mark, is_c, pts in strokes:
        flags = (1 if is_mark else 0) | (2 if is_c else 0) | (4 if is_lo else 0)
        packed.append((np.ascontiguousarray(pts, dtype=np.float32).tobytes(), flags))
    return adv_u, is_lo, is_cjk_ch, is_hangul, tuple(packed)


def _build_rs_line_inputs(
    vis_ln: str,
    cap_h: float,
    dna: dict[str, Any],
    *,
    ss: int = 2,
    stroke_width: int = 0,
) -> tuple[int, int, int, int, list[tuple[bytes, float, float, float, float, int]], list[tuple[float, float, float, float, float]]]:
    aspect = float(dna.get("aspect", 0.66))
    slant = float(dna.get("slant", 0.0))
    sw = max(0, int(stroke_width or 0))
    is_rtl_line = any(_is_arabic_char(c) for c in vis_ln)
    advs = [_char_advance_and_base(c)[0] * aspect * cap_h for c in vis_ln]
    sp = (0.04 if is_rtl_line else 0.16) * aspect * cap_h
    lw = sum(advs) + sp * max(0, len(vis_ln) - 1) if is_rtl_line else _line_units(vis_ln) * aspect * cap_h
    pad_x = max(6, int(math.ceil(abs(slant) * cap_h + cap_h * 0.25))) + sw
    r_b, r_m, clr = _mark_geometry(cap_h, dna, ss=ss, min_rad=0.85)
    pad_top = max(6, int(math.ceil(cap_h * (r_b + 2 * clr + 4 * r_m + 0.48)))) + sw
    pad_bot = max(6, int(math.ceil(cap_h * (1.28 + r_b + clr + 2 * r_m + 0.08)))) + sw
    w_px = max(8, int(math.ceil(lw)) + 2 * pad_x)
    h_px = max(8, int(math.ceil(cap_h)) + pad_top + pad_bot)

    mark_geom = (r_b, r_m, clr)
    base_rad = _stroke_radius(cap_h, dna, min_rad=0.85)
    terminal = str(dna.get("terminal", "round"))
    rs_strokes: list[tuple[bytes, float, float, float, float, int]] = []
    extra_lines: list[tuple[float, float, float, float, float]] = []
    x_cur = float(pad_x)
    y_cur = float(pad_top)
    prev_b = ""
    for idx, (ch, adv) in enumerate(zip(vis_ln, advs)):
        b = _char_advance_and_base(ch)[1]
        if idx > 0:
            x_cur += sp + (0.0 if is_rtl_line else KERNING.get((prev_b, b), 0.0) * aspect * cap_h)
        if ch != " ":
            _, is_lo, is_cjk_ch, is_hangul, packed = _cached_glyph_stroke_bytes(ch, mark_geom)
            rad_ss = base_rad * (0.78 if is_cjk_ch else 1.0) * ss
            allow_morph = 8 if (not is_rtl_line and not is_cjk_ch and not is_hangul) else 0
            for pts_bytes, flags in packed:
                rs_strokes.append((pts_bytes, x_cur, y_cur, adv, rad_ss, flags | allow_morph))
            if terminal == "serif" and not is_lo and not is_cjk_ch and b in _SERIF_FEET:
                foot_w = max(0.15 * adv, base_rad * 1.95)
                foot_r = max(1.0, base_rad * 0.44 * ss)
                for fx, fy in _SERIF_FEET[b]:
                    cx_f = x_cur + fx * adv + (0.5 - fy) * cap_h * slant
                    cy_f = y_cur + fy * cap_h
                    extra_lines.append(((cx_f - foot_w) * ss, cy_f * ss, (cx_f + foot_w) * ss, cy_f * ss, foot_r))
            if is_rtl_line and idx > 0 and _is_arabic_char(ch) and _is_arabic_char(vis_ln[idx - 1]):
                if ch not in _ARABIC_NON_JOIN_LEFT and vis_ln[idx - 1] not in ("،", "؟"):
                    y_join = (y_cur + 0.78 * cap_h) * ss
                    x_j0 = (x_cur - sp - 0.14 * advs[idx - 1]) * ss
                    x_j1 = (x_cur + 0.16 * adv) * ss
                    extra_lines.append((x_j0, y_join, x_j1, y_join, max(1.0, base_rad * ss * 0.8)))
        x_cur += adv
        prev_b = b
    return h_px, w_px, pad_x, pad_top, rs_strokes, extra_lines


def _rasterize_line_mask(
    text: str,
    cap_h: float,
    dna: dict[str, Any],
    *,
    stroke_width: int = 0,
) -> tuple[np.ndarray, int, int]:
    """Rasterize a single line of text into a tight uint8 alpha mask and return (mask, x_off, y_off_from_top)."""
    vis_ln = _visual_line_order(str(text or ""))
    if not vis_ln.strip():
        return np.zeros((1, 1), dtype=np.uint8), 0, 0
    ss = 2
    sw = max(0, int(stroke_width or 0))
    if _zfn.use_rs():
        h_px, w_px, pad_x, pad_top, rs_strokes, extra_lines = _build_rs_line_inputs(
            vis_ln, cap_h, dna, ss=ss, stroke_width=sw
        )
        alpha = _zfn.rasterize_line_rs(
            h_px, w_px, ss, cap_h, dna, rs_strokes, extra_lines, downsample=True
        )
        if alpha is not None:
            return alpha, pad_x, pad_top

    aspect = float(dna.get("aspect", 0.66))
    slant = float(dna.get("slant", 0.0))
    is_rtl_line = any(_is_arabic_char(c) for c in vis_ln)
    advs = [_char_advance_and_base(c)[0] * aspect * cap_h for c in vis_ln]
    sp = (0.04 if is_rtl_line else 0.16) * aspect * cap_h
    lw = sum(advs) + sp * max(0, len(vis_ln) - 1) if is_rtl_line else _line_units(vis_ln) * aspect * cap_h
    pad_x = max(6, int(math.ceil(abs(slant) * cap_h + cap_h * 0.25))) + sw
    r_b, r_m, clr = _mark_geometry(cap_h, dna, ss=ss, min_rad=0.85)
    pad_top = max(6, int(math.ceil(cap_h * (r_b + 2 * clr + 4 * r_m + 0.48)))) + sw
    pad_bot = max(6, int(math.ceil(cap_h * (1.28 + r_b + clr + 2 * r_m + 0.08)))) + sw
    w_px = max(8, int(math.ceil(lw)) + 2 * pad_x)
    h_px = max(8, int(math.ceil(cap_h)) + pad_top + pad_bot)

    mask_hi = np.zeros((h_px * ss, w_px * ss), dtype=np.uint8)
    _rasterize_styled_line_into(
        mask_hi, vis_ln, float(pad_x), float(pad_top), cap_h, dna,
        ss=ss, min_rad=0.85, draw_arabic_join=True,
    )
    alpha = cv2.resize(mask_hi, (w_px, h_px), interpolation=cv2.INTER_AREA)
    return alpha, pad_x, pad_top


