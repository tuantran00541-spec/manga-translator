"""Rotated and vertical-rotated text-in-box rendering helpers."""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.detector.bubble_mask import mask_inscribed_rect
from app.render.font_catalog import is_zero_font_spec
from app.render.layout_plan import LayoutPlan, RasterLayer
from app.render.composition import compose_text, _interior, _exclude_art
from app.parameters import (
    MAX_FONT_SIZE,
    RENDER_AUTO_STROKE_WIDTH,
    RENDER_DEFAULT_PADDING,
    RENDER_MIN_READABLE_FONT_SIZE,
    RENDER_PADDING_RATIO_MAX,
    RENDER_SAFE_CAPTION_EXPANSION,
    RENDER_SAFE_CAPTION_EXPANSION_RATIO,
    RENDER_STROKE_WIDTH_MAX,
)
from app.render.font_metrics import (
    LOW_CONTRAST_RATIO,
    MAX_RASTER_FONT_PX,
    LOW_CONTRAST_STROKE_WIDTH,
    MinimumReadableLayoutError,
    _calc_line_height,
    _contrast,
    _light_background_grey,
    _line_start_x,
    _luminance,
    auto_detect_text_color,
    drawable,
    font_draws_text,
    get_font_object,
    get_font_path,
    list_available_fonts,
    measure_line_ink,
    parse_color,
)
from app.render.text_fitting import (
    DEFAULT_BODY_FONT_SIZE,
    ENLARGED_MIN_FONT_SIZE,
    ENLARGE_GROW_RATIO,
    REFERENCE_PAGE_WIDTH,
    SOURCE_FLOOR_RATIO,
    SOURCE_MATCH_MAX_FONT_SIZE,
    _CURVED_CONTAINERS,
    _anchored_top,
    _band_line_centres,
    _band_line_spans,
    _box_frame,
    _derived_mask,
    _fit_text,
    _fits,
    _preserves_wrapped_text,
    _lines_fit_ellipse,
    _lines_fit_spans,
    _mask_bands,
    _mask_centroid,
    _mask_layout_y,
    _resolve_mask,
    _screen_frame,
    _trim_mask_to_letters,
    _wrap_text,
)

from app.render.text_effects import _composite_rgba, _parse_color_profile

def _get_render_text_in_box():
    from app.render.text_box_draw import render_text_in_box
    return render_text_in_box


def _normalize_render_angle(angle_deg: float | None) -> float:
    if not angle_deg:
        return 0.0
    try:
        val = float(angle_deg)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val):
        return 0.0
    norm = ((val + 90.0) % 180.0) - 90.0
    if abs(norm) <= 2.0 or abs(norm) > 75.0:
        return 0.0
    return norm


def _rotated_virtual_frame(
    box: tuple[int, int, int, int],
    norm_deg: float,
    obb: list | tuple | None,
    letters=None,
    letters_box: tuple[int, int, int, int] | None = None,
) -> tuple[float, float, int, int] | None:
    """Return (ocx, ocy, obb_w, obb_h) for upright rendering inside a tilted region."""
    x1, y1, x2, y2 = box
    raw_w, raw_h = x2 - x1, y2 - y1
    theta = math.radians(norm_deg)
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    ocx, ocy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    obb_w = 0.0
    obb_h = 0.0

    if isinstance(obb, (list, tuple)) and len(obb) == 4:
        try:
            pts = [(float(p[0]), float(p[1])) for p in obb]
            obb_w = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            obb_h = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
            ocx = sum(p[0] for p in pts) * 0.25
            ocy = sum(p[1] for p in pts) * 0.25
            ocx = max(float(x1 + 4), min(float(x2 - 4), ocx))
            ocy = max(float(y1 + 4), min(float(y2 - 4), ocy))
        except (TypeError, ValueError, IndexError):
            obb_w = obb_h = 0.0

    if (obb_w < 16.0 or obb_h < 12.0) and letters is not None and letters_box is not None:
        arr = np.asarray(letters) > 0
        if arr.ndim == 2 and arr.any():
            ys, xs = np.nonzero(arr)
            px = xs.astype(np.float64) + float(letters_box[0])
            py = ys.astype(np.float64) + float(letters_box[1])
            ct, st = math.cos(theta), math.sin(theta)
            ocx = max(float(x1 + 4), min(float(x2 - 4), float(px.mean())))
            ocy = max(float(y1 + 4), min(float(y2 - 4), float(py.mean())))
            dx, dy = px - ocx, py - ocy
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            obb_w = float(np.percentile(u, 99.5) - np.percentile(u, 0.5)) + 8.0
            obb_h = float(np.percentile(v, 99.5) - np.percentile(v, 0.5)) + 8.0

    if obb_w < 16.0 or obb_h < 12.0:
        max_h = min(raw_w / max(2.0 * s, 1e-6), raw_h / max(2.0 * c, 1e-6))
        obb_h = max(16.0, min(min(raw_w, raw_h) * 0.48, max_h))
        obb_w = min(
            (raw_w - obb_h * s) / max(c, 1e-6),
            (raw_h - obb_h * c) / max(s, 1e-6),
        )

    avail_x = max(1.0, min(ocx - x1, x2 - ocx) - 1.0)
    avail_y = max(1.0, min(ocy - y1, y2 - ocy) - 1.0)
    half_aabb_w = 0.5 * (obb_w * c + obb_h * s)
    half_aabb_h = 0.5 * (obb_w * s + obb_h * c)
    if half_aabb_w > avail_x or half_aabb_h > avail_y:
        scale = min(
            1.0,
            avail_x / max(half_aabb_w, 1e-6),
            avail_y / max(half_aabb_h, 1e-6),
        )
        obb_w *= scale
        obb_h *= scale

    iw, ih = int(round(obb_w)), int(round(obb_h))
    if iw < 16 or ih < 12:
        return None
    return ocx, ocy, iw, ih


def _render_rotated_text_in_box(
    image: Image.Image,
    text: str,
    box: tuple[int, int, int, int],
    norm_deg: float,
    obb: list | tuple | None,
    kwargs: dict,
) -> Image.Image:
    x1, y1, x2, y2 = box
    frame = _rotated_virtual_frame(
        box, norm_deg, obb,
        letters=kwargs.get("letters"),
        letters_box=kwargs.get("letters_box"),
    )
    if frame is None:
        return _get_render_text_in_box()(image, text, box, **{**kwargs, "angle_deg": 0.0, "obb": None})

    ocx, ocy, iw, ih = frame
    theta = math.radians(norm_deg)
    ct, st = math.cos(theta), math.sin(theta)
    affine = (
        ct, -st, ocx - (iw * 0.5) * ct + (ih * 0.5) * st,
        st, ct, ocy - (iw * 0.5) * st - (ih * 0.5) * ct,
    )
    patch = image.transform((iw, ih), Image.Transform.AFFINE, affine, resample=Image.Resampling.BILINEAR)

    inner_stats: dict = {}
    inner_kwargs = {
        **kwargs,
        "angle_deg": 0.0,
        "obb": None,
        "bubble_mask": None,
        "letters": None,
        "letters_box": None,
        "source_letter_box": None,
        "safe_surface": None,
        "reserved_boxes": (),
        "verified_balloon": False,
        "lock_frame": False,
        "compose_layout": False,
        "anchor_center": None,
        "wrap_width": None,
        "stats": inner_stats,
    }
    _get_render_text_in_box()(patch, text, (0, 0, iw, ih), **inner_kwargs)
    inner_plan = inner_stats.get("layout_plan")
    if inner_plan is None or not inner_plan.layers:
        raise MinimumReadableLayoutError("minimum readable layout: no drawable glyphs")

    margin = 0
    for layer in inner_plan.layers:
        lx0, ly0, lx1, ly1 = layer.box
        margin = max(margin, -lx0, -ly0, lx1 - iw, ly1 - ih)
    pad_w, pad_h = iw + 2 * margin, ih + 2 * margin

    rotated_layers: list[RasterLayer] = []
    for layer in inner_plan.layers:
        stage = Image.new("RGBA", (pad_w, pad_h), (0, 0, 0, 0))
        stage.paste(layer.image(), (layer.box[0] + margin, layer.box[1] + margin))
        rot_img = stage.rotate(-norm_deg, resample=Image.Resampling.BICUBIC, expand=True)
        bbox = rot_img.getbbox()
        if bbox is None:
            continue
        bx0, by0, bx1, by1 = bbox
        ox = int(round(ocx - rot_img.width * 0.5)) + bx0
        oy = int(round(ocy - rot_img.height * 0.5)) + by0
        rotated_layers.append(RasterLayer.from_image(layer.kind, (ox, oy), rot_img.crop(bbox)))

    if not rotated_layers:
        raise MinimumReadableLayoutError("minimum readable layout: no drawable glyphs")

    plan = LayoutPlan(inner_plan.font, inner_plan.size, inner_plan.lines, (x1, y1, x2, y2), tuple(rotated_layers))
    fp = plan.footprint()
    if fp is None:
        raise MinimumReadableLayoutError("minimum readable layout: no drawable glyphs")
    (fx0, fy0, fx1, fy1), glyph = fp
    if not glyph.any():
        raise MinimumReadableLayoutError("minimum readable layout: no drawable glyphs")

    # Tiny 1-3px bicubic anti-alias nudge into (x1, y1, x2, y2) if needed.
    nudge_x = 0
    if fx1 - fx0 <= (x2 - x1):
        if fx0 < x1:
            nudge_x = x1 - fx0
        elif fx1 > x2:
            nudge_x = x2 - fx1
    nudge_y = 0
    if fy1 - fy0 <= (y2 - y1):
        if fy0 < y1:
            nudge_y = y1 - fy0
        elif fy1 > y2:
            nudge_y = y2 - fy1
    if nudge_x or nudge_y:
        plan = plan.shifted(nudge_x, nudge_y)
        (fx0, fy0, fx1, fy1), glyph = plan.footprint()

    inside = np.zeros(glyph.shape, dtype=bool)
    left, top, right, bottom = max(x1, fx0), max(y1, fy0), min(x2, fx1), min(y2, fy1)
    if left < right and top < bottom:
        inside[top - fy0:bottom - fy0, left - fx0:right - fx0] = True
    verified_balloon = bool(kwargs.get("verified_balloon"))
    bubble_mask = kwargs.get("bubble_mask")
    if verified_balloon and isinstance(bubble_mask, dict) and bubble_mask.get("kind") == "bubble":
        inside &= _interior((fx0, fy0, fx1, fy1), bubble_mask, False).astype(bool)
    safe_surface = kwargs.get("safe_surface")
    if safe_surface is not None:
        (sx0, sy0, sx1, sy1), surface = safe_surface
        clipped = np.zeros(glyph.shape, dtype=bool)
        ax0, ay0, ax1, ay1 = max(sx0, fx0), max(sy0, fy0), min(sx1, fx1), min(sy1, fy1)
        if ax0 < ax1 and ay0 < ay1:
            clipped[ay0 - fy0:ay1 - fy0, ax0 - fx0:ax1 - fx0] = surface[ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0]
        inside &= clipped
    for bx1, by1, bx2, by2 in kwargs.get("reserved_boxes") or ():
        a, b = max(0, bx1 - fx0), min(fx1 - fx0, bx2 - fx0)
        c_y, d_y = max(0, by1 - fy0), min(fy1 - fy0, by2 - fy0)
        if a < b and c_y < d_y:
            inside[c_y:d_y, a:b] = False
    if not kwargs.get("allow_below_readable_fallback") and np.any(glyph & ~inside):
        raise MinimumReadableLayoutError("minimum readable layout: raster glyph outside safe frame")

    visible_box = (max(0, fx0), max(0, fy0), min(image.width, fx1), min(image.height, fy1))
    vx0, vy0, vx1, vy1 = visible_box
    before_ink = np.asarray(image.crop(visible_box)).copy() if vx0 < vx1 and vy0 < vy1 else None
    plan.paint(image)

    stats = kwargs.get("stats")
    if isinstance(stats, dict):
        stats.update(inner_stats)
        stats["layout_plan"] = plan
        stats["raster_footprint"] = ((fx0, fy0, fx1, fy1), glyph)
        stats["ink_box"] = (fx0, fy0, fx1, fy1)
        stats["draw_box"] = (fx0, fy0, fx1, fy1)
        stats["fit_box"] = (x1, y1, x2, y2)
        stats["frame"] = (x1, y1, x2, y2)
        stats["angle_deg"] = round(norm_deg, 1)
        if before_ink is not None:
            after_ink = np.asarray(image.crop(visible_box))
            visible = np.any(before_ink != after_ink, axis=2)
            stats["visible_glyph"] = bool(np.any(visible & glyph[vy0 - fy0:vy1 - fy0, vx0 - fx0:vx1 - fx0]))
        else:
            stats["visible_glyph"] = False
    return image


VERTICAL_ASPECT_MIN = 1.6


def _vertical_safe_frame(box: tuple[int, int, int, int], mask) -> tuple[int, int, int, int]:
    """Largest mask-inscribed rectangle inside the box for vertical lettering."""
    x1, y1, x2, y2 = (int(v) for v in box)
    if isinstance(mask, dict) and mask.get("kind") == "bubble":
        ix1, iy1, ix2, iy2 = mask_inscribed_rect(mask)
        x1, y1, x2, y2 = max(x1, ix1), max(y1, iy1), min(x2, ix2), min(y2, iy2)
    return x1, y1, x2, y2


def _horizontal_block_fits_frame(
    draw, lines, font, *, stroke_w: int, bold: bool, frame, positioned,
    line_centres, draw_spans, h_align, centred, curved, pad, box_w, box_h,
) -> bool:
    """Check the horizontal preview stays inside its frame before vertical fallback."""
    if not lines:
        return False
    x1, y1, x2, y2 = frame
    if positioned:
        bx0 = by0 = 10 ** 9
        bx1 = by1 = -10 ** 9
        for px, py, line in positioned:
            gx0, gy0, gx1, gy1 = draw.textbbox((px, py), line, font=font, stroke_width=stroke_w)
            if bold:
                gx1 += 1
                gy1 += 1
            bx0, by0 = min(bx0, gx0), min(by0, gy0)
            bx1, by1 = max(bx1, gx1), max(by1, gy1)
        return bx0 >= x1 and by0 >= y1 and bx1 <= x2 and by1 <= y2
    line_height = _calc_line_height(draw, font, stroke_w=stroke_w)
    bold_extra = 1 if bold else 0
    metrics = [measure_line_ink(draw, line, font, stroke_w=stroke_w, bold=bold) for line in lines]
    if max((m[4] for m in metrics), default=0) > box_w:
        return False
    ink_min = min((i * line_height + m[1] for i, m in enumerate(metrics)), default=0)
    ink_max = max((i * line_height + m[3] for i, m in enumerate(metrics)), default=0)
    if max(line_height * len(lines), ink_max - ink_min) > box_h:
        return False
    for i, line in enumerate(lines):
        start_x, _ = _line_start_x(
            draw, line, font, x1=x1, pad=pad, box_w=box_w, h_align=h_align, centred=centred,
            curved=curved, line_centres=line_centres, draw_spans=draw_spans, i=i,
            line_count=len(lines), stroke_w=stroke_w, bold_extra=bold_extra,
        )
        gx0, _, gx1, _ = draw.textbbox((start_x, 0), line, font=font, stroke_width=stroke_w)
        if bold:
            gx1 += 1
        if gx0 < x1 or gx1 > x2:
            return False
    return True


def _render_vertical_rotated_text_in_box(
    image: Image.Image,
    text: str,
    work_box: tuple[int, int, int, int],
    rotation_deg: float,
    kwargs: dict,
    *,
    target_box: tuple[int, int, int, int] | None = None,
    min_size: int = 0,
):
    """Render horizontal text in a transposed patch then rotate the ink by 90 degrees."""
    x1, y1, x2, y2 = (int(v) for v in work_box)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 8 or abs(rotation_deg) != 90.0:
        return None
    vw, vh = h, w
    patch = image.crop(work_box).rotate(-rotation_deg, resample=Image.Resampling.BILINEAR, expand=True)
    if patch.size != (vw, vh):
        return None
    inner_stats: dict = {}
    inner_kwargs = dict(kwargs)
    inner_kwargs.update(
        angle_deg=0.0,
        obb=None,
        bubble_mask=None,
        letters=None,
        letters_box=None,
        source_letter_box=None,
        safe_surface=None,
        reserved_boxes=(),
        verified_balloon=False,
        lock_frame=False,
        compose_layout=False,
        anchor_center=None,
        wrap_width=None,
        bg_color="transparent",
        shape="rectangle",
        container=None,
        patterned_bg_halo=False,
        horizontal_align="center",
        vertical_align="middle",
        allow_below_readable_fallback=False,
        stats=inner_stats,
    )
    try:
        _get_render_text_in_box()(patch, text, (0, 0, vw, vh), **inner_kwargs)
    except (MinimumReadableLayoutError, ValueError):
        return None
    inner_plan = inner_stats.get("layout_plan")
    if inner_plan is None or not inner_plan.layers:
        return None
    inner_size = int(inner_plan.size)
    if inner_size < min_size:
        return None

    virtual = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
    inner_plan.paint(virtual)
    rot = virtual.rotate(rotation_deg, resample=Image.Resampling.BICUBIC, expand=True)
    if rot.size != (w, h):
        return None
    rot_alpha = np.asarray(rot)[:, :, 3]
    ys, xs = np.nonzero(rot_alpha > 0)
    if xs.size == 0:
        return None
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if bx1 - bx0 > w or by1 - by0 > h:
        return None
    tb = target_box if target_box is not None else work_box
    want_cx = (tb[0] + tb[2]) * 0.5
    want_cy = (tb[1] + tb[3]) * 0.5
    cur_cx = x1 + (bx0 + bx1) * 0.5
    cur_cy = y1 + (by0 + by1) * 0.5
    dx = int(round(want_cx - cur_cx))
    dy = int(round(want_cy - cur_cy))
    dx = max(-bx0, min(w - bx1, dx))
    dy = max(-by0, min(h - by1, dy))
    content_alpha = rot_alpha[by0:by1, bx0:bx1] > 0
    if not content_alpha.any():
        return None

    lx0, ly0 = bx0 + dx, by0 + dy
    inside_box = np.ones((h, w), dtype=bool)
    inside = np.zeros((h, w), dtype=bool)
    inside[ly0:ly0 + content_alpha.shape[0], lx0:lx0 + content_alpha.shape[1]] = content_alpha
    bubble_mask = kwargs.get("bubble_mask")
    if kwargs.get("verified_balloon") and isinstance(bubble_mask, dict) and bubble_mask.get("kind") == "bubble":
        inside_box &= _interior((x1, y1, x2, y2), bubble_mask, False).astype(bool)
    safe_surface = kwargs.get("safe_surface")
    if safe_surface is not None:
        (sx0, sy0, sx1, sy1), surface = safe_surface
        clipped = np.zeros((h, w), dtype=bool)
        ax0, ay0 = max(sx0, x1), max(sy0, y1)
        ax1, ay1 = min(sx1, x2), min(sy1, y2)
        if ax0 < ax1 and ay0 < ay1:
            clipped[ay0 - y1:ay1 - y1, ax0 - x1:ax1 - x1] = surface[ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0]
        inside_box &= clipped
    for rx1, ry1, rx2, ry2 in kwargs.get("reserved_boxes") or ():
        ax0, ay0 = max(rx1, x1), max(ry1, y1)
        ax1, ay1 = min(rx2, x2), min(ry2, y2)
        if ax0 < ax1 and ay0 < ay1:
            inside_box[ay0 - y1:ay1 - y1, ax0 - x1:ax1 - x1] = False
    if np.any(inside & ~inside_box):
        return None

    fb = (x1 + lx0, y1 + ly0, x1 + lx0 + (bx1 - bx0), y1 + ly0 + (by1 - by0))
    out = image.copy()
    out.paste(rot, (x1 + dx, y1 + dy), rot)
    before = np.asarray(image.crop(fb))
    after = np.asarray(out.crop(fb))
    changed = np.any(before != after, axis=2)
    if not np.any(changed & content_alpha):
        return None

    vlines = []
    for px, py, ln in inner_plan.lines:
        if rotation_deg < 0:
            lx = (vh - 1 - int(py)) + dx
            ly = int(px) + dy
        else:
            lx = int(py) + dx
            ly = (vw - 1 - int(px)) + dy
        vlines.append((x1 + lx, y1 + ly, ln))
    layer_rot = rot.crop((lx0, ly0, lx0 + (bx1 - bx0), ly0 + (by1 - by0)))
    layer = RasterLayer.from_image("glyph", (fb[0], fb[1]), layer_rot)
    plan = LayoutPlan(inner_plan.font, inner_size, tuple(vlines), (x1, y1, x2, y2), (layer,))
    footprint = plan.footprint()

    vstats = dict(inner_stats)
    vstats.update(
        size=inner_size,
        lines=inner_stats.get("lines", len(inner_plan.lines)),
        frame=(x1, y1, x2, y2),
        fit_box=(x1, y1, x2, y2),
        frame_source="mask" if isinstance(bubble_mask, dict) and bubble_mask.get("kind") == "bubble" else "region_no_frame",
        ink_box=fb,
        draw_box=fb,
        raster_footprint=footprint,
        layout_plan=plan,
        visible_glyph=True,
        angle_deg=round(float(rotation_deg), 1),
        vertical_rotated=True,
        writing_mode="vertical-rotated",
        columns=int(inner_stats.get("lines") or len(inner_plan.lines) or 1),
        below_readable_floor=False,
        lines_source="vertical_rotated",
        fallbacks=list(inner_stats.get("fallbacks") or []),
    )
    return out, vstats

