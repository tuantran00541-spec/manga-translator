"""RGBA compositing, gradient/glow effects, contrast palette adaptation, and art-ink helpers."""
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

FRAME_MATCH_SLACK = 1.13
ANCHOR_SHIFT_CAP = 64


def _composite_rgba(image: Image.Image, patch_rgba: Image.Image, ox: int, oy: int) -> None:
    iw, ih = image.size
    pw, ph = patch_rgba.size
    dx0 = max(0, ox)
    dy0 = max(0, oy)
    dx1 = min(iw, ox + pw)
    dy1 = min(ih, oy + ph)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0 = dx0 - ox
    sy0 = dy0 - oy
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)
    dst = image.crop((dx0, dy0, dx1, dy1)).convert("RGBA")
    src = patch_rgba.crop((sx0, sy0, sx1, sy1))
    blended = Image.alpha_composite(dst, src)
    image.paste(blended if image.mode == "RGBA" else blended.convert(image.mode), (dx0, dy0))


def _gradient_rgb_array(
    height: int,
    width: int,
    direction: str,
    stops_rgb: list[tuple[int, int, int]],
    extent: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    h = max(1, int(height))
    w = max(1, int(width))
    xp = np.linspace(0.0, 1.0, len(stops_rgb))
    stops_arr = np.asarray(stops_rgb, dtype=np.float32)
    if direction == "horizontal":
        t = np.linspace(*extent, w)
        ramp = np.stack([np.interp(t, xp, stops_arr[:, ch]) for ch in range(3)], axis=1)
        rgb = np.broadcast_to(ramp[None, :, :], (h, w, 3))
    else:
        t = np.linspace(*extent, h)
        ramp = np.stack([np.interp(t, xp, stops_arr[:, ch]) for ch in range(3)], axis=1)
        rgb = np.broadcast_to(ramp[:, None, :], (h, w, 3))
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _draw_outer_glow(
    image: Image.Image,
    line_layouts: list[tuple[int, int, str]],
    ink_box: tuple[int, int, int, int],
    font,
    offsets: list[tuple[int, int]],
    glow_rgb: tuple[int, int, int],
    glow_radius: int,
    stroke_w: int,
) -> tuple[int, int, int, int]:
    radius = max(2, min(12, int(glow_radius)))
    pad_g = max(4, int(math.ceil(radius * 3.0)) + stroke_w + 2)
    px0 = ink_box[0] - pad_g
    py0 = ink_box[1] - pad_g
    pw = max(1, (ink_box[2] + pad_g) - px0)
    ph = max(1, (ink_box[3] + pad_g) - py0)
    mask = Image.new("L", (pw, ph), 0)
    mdraw = ImageDraw.Draw(mask)
    for start_x, cur_y, line in line_layouts:
        for dx, dy in offsets:
            mdraw.text(
                (start_x - px0 + dx, cur_y - py0 + dy),
                line,
                font=font,
                fill=255,
                stroke_width=stroke_w,
                stroke_fill=255,
            )
    blurred = mask.filter(ImageFilter.GaussianBlur(radius=radius))
    alpha = np.clip(np.asarray(blurred, dtype=np.float32) * 1.35, 0.0, 255.0).astype(np.uint8)
    rgba = np.empty((ph, pw, 4), dtype=np.uint8)
    rgba[:, :, 0] = glow_rgb[0]
    rgba[:, :, 1] = glow_rgb[1]
    rgba[:, :, 2] = glow_rgb[2]
    rgba[:, :, 3] = alpha
    _composite_rgba(image, Image.fromarray(rgba, mode="RGBA"), px0, py0)
    return px0, py0, px0 + pw, py0 + ph


def _draw_gradient_line(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    start_x: int,
    cur_y: int,
    line: str,
    font,
    offsets: list[tuple[int, int]],
    is_bold: bool,
    direction: str,
    stops_rgb: list[tuple[int, int, int]],
    gradient_box: tuple[int, int, int, int] | None = None,
) -> None:
    gx0, gy0, gx1, gy1 = draw.textbbox((start_x, cur_y), line, font=font)
    bold = 1 if is_bold else 0
    lx0 = gx0 - 2
    ly0 = gy0 - 2
    lw = max(1, (gx1 + bold + 2) - lx0)
    lh = max(1, (gy1 + bold + 2) - ly0)
    mask = Image.new("L", (lw, lh), 0)
    mdraw = ImageDraw.Draw(mask)
    for dx, dy in offsets:
        mdraw.text((start_x - lx0 + dx, cur_y - ly0 + dy), line, font=font, fill=255)
    alpha = np.asarray(mask, dtype=np.uint8)
    ys, xs = np.nonzero(alpha)
    if ys.size == 0:
        return
    ny0, ny1 = int(ys.min()), int(ys.max()) + 1
    nx0, nx1 = int(xs.min()), int(xs.max()) + 1
    sub_alpha = alpha[ny0:ny1, nx0:nx1]
    extent = (0.0, 1.0)
    if gradient_box is not None:
        if direction == "horizontal":
            start, end = lx0 + nx0, lx0 + nx1
            lo, hi = gradient_box[0], gradient_box[2]
        else:
            start, end = ly0 + ny0, ly0 + ny1
            lo, hi = gradient_box[1], gradient_box[3]
        length = max(1, hi - lo - 1)
        extent = ((start - lo) / length, (end - 1 - lo) / length)
    grad_rgb = _gradient_rgb_array(ny1 - ny0, nx1 - nx0, direction, stops_rgb, extent)
    rgba = np.dstack([grad_rgb, sub_alpha])
    _composite_rgba(image, Image.fromarray(rgba, mode="RGBA"), lx0 + nx0, ly0 + ny0)


def _parse_color_profile(color_profile: dict | None) -> tuple[
    tuple[int, int, int] | None,
    str | None,
    list[tuple[int, int, int]] | None,
    tuple[int, int, int] | None,
    tuple[int, int, int] | None,
    int,
]:
    if not isinstance(color_profile, dict):
        return None, None, None, None, None, 0
    prof_fill = parse_color(color_profile.get("fill"), default=None) if color_profile.get("fill") else None
    grad_dir: str | None = None
    grad_stops: list[tuple[int, int, int]] | None = None
    grad = color_profile.get("gradient")
    if isinstance(grad, dict):
        d = str(grad.get("direction") or "").strip().lower()
        raw_stops = grad.get("stops") or []
        if d in ("vertical", "horizontal") and isinstance(raw_stops, (list, tuple)) and len(raw_stops) >= 2:
            parsed = [parse_color(s, default=None) for s in raw_stops[:5]]
            if all(p is not None for p in parsed):
                grad_dir = d
                grad_stops = parsed
    prof_stroke = (
        parse_color(color_profile.get("stroke_color"), default=None)
        if color_profile.get("stroke_color")
        else None
    )
    prof_glow = (
        parse_color(color_profile.get("glow_color"), default=None)
        if color_profile.get("glow_color")
        else None
    )
    glow_radius = 0
    if prof_glow is not None:
        try:
            glow_radius = max(2, min(12, int(round(float(color_profile.get("glow_radius") or 5)))))
        except (TypeError, ValueError):
            glow_radius = 5
    return prof_fill, grad_dir, grad_stops, prof_stroke, prof_glow, glow_radius


_SRGB_LUMINANCE = np.array([_luminance((v, v, v)) for v in range(256)])


def _background_luminances(image, glyph_boxes, line_layouts=None, font=None, stroke=0):
    samples = []
    for i, (x1, y1, x2, y2) in enumerate(glyph_boxes):
        bounds = (max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            continue
        crop = image.crop(bounds).convert("RGB")
        if line_layouts is not None:
            x, y, line = line_layouts[i]
            footprint = Image.new("L", crop.size)
            ImageDraw.Draw(footprint).text((x - bounds[0], y - bounds[1]), line, font=font,
                                           fill=255, stroke_width=stroke, stroke_fill=255)
            rgb = np.asarray(crop)[np.asarray(footprint) >= 128]
            if not rgb.size:
                continue
            luma = (_SRGB_LUMINANCE[rgb] * (0.2126, 0.7152, 0.0722)).sum(axis=-1)
            samples.extend(np.percentile(luma, (5, 20, 50, 80, 95)))
            continue
        rgb = np.asarray(crop)[::4, ::4]
        luma = (_SRGB_LUMINANCE[rgb] * (0.2126, 0.7152, 0.0722)).sum(axis=2)
        samples.extend(np.percentile(luma, (20, 50, 80)))
    return np.asarray(samples)


def _local_contrast(color, backgrounds):
    luma = _luminance(color)
    return (np.maximum(luma, backgrounds) + 0.05) / (np.minimum(luma, backgrounds) + 0.05)


def _is_invisible_measured_fill(
    image: Image.Image,
    glyph_boxes: list[tuple[int, int, int, int]],
    text_color: tuple[int, int, int],
) -> bool:
    """Return True only when an auto-sampled raw solid fill blends invisibly into its background."""
    backgrounds = _background_luminances(image, glyph_boxes)
    if not backgrounds.size or float(_local_contrast(text_color, backgrounds).min()) >= 1.35:
        return False
    rgb_samples = []
    for gx1, gy1, gx2, gy2 in glyph_boxes:
        bounds = (max(0, gx1), max(0, gy1), min(image.width, gx2), min(image.height, gy2))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            continue
        crop = np.asarray(image.crop(bounds).convert("RGB"))[::4, ::4].reshape(-1, 3)
        if crop.size:
            rgb_samples.append(crop)
    if not rgb_samples:
        return False
    bg_rgb = np.median(np.concatenate(rgb_samples, axis=0), axis=0)
    return max(abs(float(text_color[c]) - float(bg_rgb[c])) for c in range(3)) < 45.0


def _adapt_palette(palette, backgrounds, threshold, outline, *, prefer_black_or_white=False):
    if not backgrounds.size:
        return palette

    def contrast(color):
        return _local_contrast(color, backgrounds)

    outlines = contrast(outline) >= threshold if outline is not None else False
    result = []
    for color in palette:
        readable = contrast(color) >= threshold
        if outline is not None and _contrast(color, outline) >= 2.0:
            readable = readable | outlines
        if readable.all():
            result.append(color)
            continue
        target = max(((0, 0, 0), (255, 255, 255)), key=lambda rgb: contrast(rgb).min())
        if prefer_black_or_white or contrast(target).min() < threshold:
            result.append(target)
            continue
        lo, hi = 0.0, 1.0
        for _ in range(8):
            blend = (lo + hi) / 2
            candidate = tuple(round(value + blend * (end - value)) for value, end in zip(color, target))
            if contrast(candidate).min() >= threshold:
                hi = blend
            else:
                lo = blend
        result.append(tuple(round(value + hi * (end - value)) for value, end in zip(color, target)))
    return result


def _art_ink(palette, backgrounds, preferred_outline):
    neutral = ((0, 0, 0), (255, 255, 255))
    threshold = 4.5

    def contrast(colours, outline=None):
        body = np.min([_local_contrast(color, backgrounds) for color in colours], axis=0)
        if outline is not None and all(_contrast(color, outline) >= 4.5 for color in colours):
            body = np.maximum(body, _local_contrast(outline, backgrounds))
        return float(body.min())

    if not backgrounds.size or contrast(palette, preferred_outline) >= threshold:
        return palette, preferred_outline
    adjusted = _adapt_palette(palette, backgrounds, threshold, None)
    if contrast(adjusted) >= threshold:
        return adjusted, preferred_outline if preferred_outline is not None and all(
            _contrast(color, preferred_outline) >= threshold for color in adjusted) else None
    for outline in neutral:
        if contrast(palette, outline) >= threshold:
            return palette, outline
    fill = min(neutral, key=lambda color: abs(_luminance(color) - _luminance(palette[len(palette) // 2])))
    outline = neutral[1] if fill == neutral[0] else neutral[0]
    return [fill] * len(palette), outline


def _mask_frame_coherent(
    mask: dict | None,
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    verified_balloon: bool = False,
) -> tuple[int, int, int, int] | None:
    if mask is None or mask.get("kind") != "bubble":
        return None
    mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
    mx1, my1 = max(0, mx1), max(0, my1)
    mx2, my2 = min(image_size[0], mx2), min(image_size[1], my2)
    if mx2 - mx1 < 16 or my2 - my1 < 16:
        return None
    bx1, by1, bx2, by2 = box
    overlap = max(0, min(mx2, bx2) - max(mx1, bx1)) * max(0, min(my2, by2) - max(my1, by1))
    smaller = min((mx2 - mx1) * (my2 - my1), max(0, bx2 - bx1) * max(0, by2 - by1))
    if not smaller or overlap < .35 * smaller:
        return None
    return (mx1, my1, mx2, my2)

