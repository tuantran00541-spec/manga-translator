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
__all__ = [
    "_derived_mask",
    "_mask_centroid",
    "_trim_mask_to_letters",
    "font_draws_text",
    "list_available_fonts",
]

# Rendered capitals sit slightly above the measured source cap height on the sizing harness.
FRAME_MATCH_SLACK = 1.13
# Maximum cumulative displacement (px) reserved-box avoidance may push an anchored block.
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
        return render_text_in_box(image, text, box, **{**kwargs, "angle_deg": 0.0, "obb": None})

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
    render_text_in_box(patch, text, (0, 0, iw, ih), **inner_kwargs)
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
        render_text_in_box(patch, text, (0, 0, vw, vh), **inner_kwargs)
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


def render_text_in_box(
    image: Image.Image,
    text: str,
    box: tuple[int, int, int, int],
    font_path=None,
    padding: int = RENDER_DEFAULT_PADDING,
    fill=None,
    font_size: int | str = "auto",
    is_bold: bool = False,
    font_name: str = "default",
    stroke_width: int | str = "auto",
    stroke_color: str = "auto",
    bg_color: str = "transparent",
    corner_radius: int = 0,
    shape: str = "rectangle",
    horizontal_align: str = "center",
    vertical_align: str = "middle",
    source_cap_px: int | None = None,
    enlarge: bool = False,
    min_source_share: float = 0.0,
    container: str | None = None,
    source_letter_box: tuple[int, int, int, int] | None = None,
    letter_block: tuple[int, int, int, int] | None = None,
    stats: dict | None = None,
    size_band_hi_cap: int | None = None,
    bubble_mask: dict | None = None,
    letters=None,
    letters_box: tuple[int, int, int, int] | None = None,
    color_profile: dict | None = None,
    adapt_contrast: bool | None = None,
    keep_compounds: bool = False,
    compose_layout: bool = False,
    optical_size_hint: int | None = None,
    reserved_boxes: tuple = (),
    typography_role: str | None = None,
    verified_balloon: bool = False,
    lock_frame: bool = False,
    safe_surface=None,
    angle_deg: float = 0.0,
    obb: list | tuple | None = None,
    patterned_bg_halo: bool = False,
    compact_word_floor: bool = False,
    allow_below_readable_fallback: bool = False,
    anchor_center=None,
    wrap_width: int | None = None,
) -> Image.Image:
    x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    raw_w = x2 - x1
    raw_h = y2 - y1
    if raw_w <= 0 or raw_h <= 0 or not text or not str(text).strip():
        return image
    _input_box = (x1, y1, x2, y2)
    norm_deg = _normalize_render_angle(angle_deg)
    if norm_deg != 0.0:
        return _render_rotated_text_in_box(
            image,
            text,
            (x1, y1, x2, y2),
            norm_deg,
            obb,
            dict(
                font_path=font_path,
                padding=padding,
                fill=fill,
                font_size=font_size,
                is_bold=is_bold,
                font_name=font_name,
                stroke_width=stroke_width,
                stroke_color=stroke_color,
                bg_color=bg_color,
                corner_radius=corner_radius,
                shape=shape,
                horizontal_align=horizontal_align,
                vertical_align=vertical_align,
                source_cap_px=source_cap_px,
                enlarge=enlarge,
                min_source_share=min_source_share,
                container=container,
                source_letter_box=source_letter_box,
                stats=stats,
                size_band_hi_cap=size_band_hi_cap,
                bubble_mask=bubble_mask,
                letters=letters,
                letters_box=letters_box,
                color_profile=color_profile,
                adapt_contrast=adapt_contrast,
                keep_compounds=keep_compounds,
                compose_layout=compose_layout,
                optical_size_hint=optical_size_hint,
                reserved_boxes=reserved_boxes,
                typography_role=typography_role,
                verified_balloon=verified_balloon,
                lock_frame=lock_frame,
                safe_surface=safe_surface,
                anchor_center=anchor_center,
                wrap_width=wrap_width,
                allow_below_readable_fallback=allow_below_readable_fallback,
                compact_word_floor=compact_word_floor,
                patterned_bg_halo=patterned_bg_halo,
            ),
        )
    text = unicodedata.normalize("NFC", str(text).strip())

    pad = max(
        2,
        min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)),
    )
    box_w = raw_w - pad * 2
    box_h = raw_h - pad * 2

    h_align = str(horizontal_align or "").lower()
    if h_align not in ("left", "center", "right"):
        h_align = "center"
    v_align = str(vertical_align or "").lower()
    if v_align not in ("top", "middle", "bottom"):
        v_align = "middle"

    if font_path is None:
        font_path = get_font_path(font_name)
    elif not is_zero_font_spec(font_path):
        font_path = Path(font_path)
    font_path, text = drawable(font_path, text)

    (
        profile_fill,
        profile_grad_dir,
        profile_grad_stops,
        profile_stroke_rgb,
        profile_glow_rgb,
        profile_glow_radius,
    ) = _parse_color_profile(color_profile)
    from app.ocr.visual_metadata import has_manual_color_profile, has_raw_color_profile

    measured_palette = has_raw_color_profile(color_profile)
    saved_palette = (
        (measured_palette or has_manual_color_profile(color_profile))
        and (fill in (None, "auto", "") or parse_color(fill, default=None) == profile_fill)
    )

    if fill is None or fill == "auto" or fill == "":
        if profile_fill is not None:
            text_color = profile_fill
            explicit_fill = True
        else:
            bg_rgb = (
                parse_color(bg_color, default=None)
                if bg_color and str(bg_color).lower() not in ("transparent", "none", "")
                else None
            )
            if bg_rgb is not None:
                text_color = (255, 255, 255) if _luminance(bg_rgb) < 0.179 else (0, 0, 0)
            else:
                text_color = auto_detect_text_color(image, box)
            explicit_fill = False
    else:
        text_color = parse_color(fill, default=(0, 0, 0))
        explicit_fill = True

    if stroke_width is None or stroke_width == "auto" or stroke_width == "":
        stroke_w = RENDER_AUTO_STROKE_WIDTH if font_path else 1
        stroke_w_auto = True
    else:
        stroke_w_auto = False
        try:
            stroke_w = max(0, min(RENDER_STROKE_WIDTH_MAX, int(stroke_width)))
        except (ValueError, TypeError):
            stroke_w = RENDER_AUTO_STROKE_WIDTH
            stroke_w_auto = True

    if stroke_w_auto and saved_palette and stroke_color in (None, "auto", ""):
        stroke_w = max(stroke_w, 2) if profile_stroke_rgb is not None else 0
    elif stroke_w_auto:
        if bg_color and bg_color not in ("transparent", "none", ""):
            bg_ref = parse_color(bg_color, default=(255, 255, 255))
        else:
            bg_grey = _light_background_grey(image, (x1, y1, x2, y2))
            bg_ref = (bg_grey, bg_grey, bg_grey)
        if _contrast(text_color, bg_ref) < LOW_CONTRAST_RATIO:
            stroke_w = max(stroke_w, LOW_CONTRAST_STROKE_WIDTH)
        if profile_stroke_rgb is not None:
            stroke_w = max(stroke_w, 2)

    profile_stroke_applied = False
    if stroke_color is None or stroke_color == "auto" or stroke_color == "":
        stroke_auto = True
        if profile_stroke_rgb is not None:
            stroke_c = profile_stroke_rgb
            profile_stroke_applied = True
        else:
            luminance = (text_color[0] * 299 + text_color[1] * 587 + text_color[2] * 114) / 1000
            stroke_c = (0, 0, 0) if luminance > 128 else (255, 255, 255)
    else:
        stroke_auto = False
        stroke_c = parse_color(stroke_color, default=(0, 0, 0))

    patterned_halo = False
    has_closed_bubble = isinstance(bubble_mask, dict) and bubble_mask.get("kind") == "bubble"
    if (
        patterned_bg_halo
        and stroke_w_auto
        and (stroke_color in (None, "auto", ""))
        and str(bg_color or "").lower() in ("", "none", "transparent")
        and not verified_balloon
        and not has_closed_bubble
        and profile_stroke_rgb is None
        and min(raw_w, raw_h) >= 48
    ):
        crop_g = np.asarray(image.crop((x1, y1, x2, y2)).convert("L"))
        if crop_g.size >= 64:
            ch_g, cw_g = crop_g.shape
            my, mx = ch_g // 10, cw_g // 10
            inner_g = crop_g[my:max(my + 1, ch_g - my), mx:max(mx + 1, cw_g - mx)]
            text_lum = _luminance(text_color)
            if text_lum < 0.25 and float((inner_g < 110).mean()) >= 0.025:
                halo_w = 4 if image.width >= 1200 else 3
                stroke_w = max(stroke_w, halo_w)
                stroke_c = (255, 255, 255)
                patterned_halo = True
            elif text_lum > 0.65 and float((inner_g > 170).mean()) >= 0.025:
                halo_w = 4 if image.width >= 1200 else 3
                stroke_w = max(stroke_w, halo_w)
                stroke_c = (0, 0, 0)
                patterned_halo = True

    art_auto_ink = (not saved_palette and str(container or "").lower() == "free" and adapt_contrast is True
                    and stroke_w_auto and stroke_auto
                    and str(bg_color or "").lower() in ("", "none", "transparent"))
    if art_auto_ink:
        share = round(0.09 * min(raw_w, raw_h))
        stroke_w = max(stroke_w, min(share, 5, max(3, round(image.width * 0.004))))

    draw = ImageDraw.Draw(image)

    target_size = None
    if isinstance(font_size, (int, float)) and math.isfinite(font_size) and 0 < font_size <= MAX_RASTER_FONT_PX:
        target_size = int(font_size)
    elif isinstance(font_size, str) and len(font_size) <= 10 and font_size.isdigit():
        parsed = int(font_size)
        if 0 < parsed <= MAX_RASTER_FONT_PX:
            target_size = parsed

    font_path_str = str(font_path)

    if compose_layout and h_align == "center" and v_align == "middle" and source_letter_box is None:
        source_letter_box = (x1, y1, x2, y2)
    if letter_block is None:
        # Direct callers assert source_letter_box IS the letter box;
        # page_renderer always passes letter_block explicitly so its
        # placement anchor union can never leak in here.
        letter_block = source_letter_box
    _mask, _mask_source = _resolve_mask(None if lock_frame else image, (x1, y1, x2, y2), container,
                                        source_letter_box, bubble_mask,
                                        letters, letters_box, verified_balloon=verified_balloon)
    curved = str(container or "").lower() in _CURVED_CONTAINERS or str(shape or "").lower() == "ellipse" \
        or (_mask is not None and _mask.get("kind") == "bubble")
    centred = h_align == "center" and v_align == "middle"
    if compose_layout and centred:
        optical_size_hint = optical_size_hint or target_size
        target_size = None
    if keep_compounds and _mask is not None and _mask.get("kind") == "bubble":
        left, top, right, bottom = _mask["bbox"]
        padding = max(padding, min(36, round(0.06 * min(right - left, bottom - top))))

    _fixed_height_fallback = False
    fixed_spans = None
    block_top = None
    fixed_frame = None
    positioned = None
    frame_anchored = False
    if target_size is not None:
        _readable_fixed = int(RENDER_MIN_READABLE_FONT_SIZE
                              * max(1.0, image.size[0] / REFERENCE_PAGE_WIDTH))
        if target_size < _readable_fixed:
            target_size = _readable_fixed

    if target_size is not None and curved and centred:
        measured = _mask_frame_coherent(_mask, (x1, y1, x2, y2), image.size, verified_balloon=verified_balloon)
        if measured is not None:
            fixed_frame = measured
            x1, y1, x2, y2 = measured
            raw_w, raw_h = x2 - x1, y2 - y1
            pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
            box_w, box_h = raw_w - pad * 2, raw_h - pad * 2
        _fixed_font = get_font_object(font_path_str, target_size)
        _fixed_lines = _wrap_text(
            draw, text, _fixed_font, box_w, balance=True, keep_compounds=keep_compounds,
            stroke_w=stroke_w, bold_extra=int(is_bold),
        )
        if fixed_frame is not None:
            _bands = _mask_bands(_mask, (x1 + pad, y1 + pad, x2 - pad, y2 - pad))
            if _bands is not None:
                _widest = max((b - a for band in _bands for a, b in band), default=0)
                if _widest >= 0.4 * box_w:
                    _lh = _calc_line_height(draw, _fixed_font, stroke_w=stroke_w)
                    _anchor = _mask_layout_y(_mask, inner_body=keep_compounds) - (y1 + pad)
                    _top = _anchored_top(box_h, _lh * len(_fixed_lines), _anchor)
                    fixed_spans = _band_line_spans(box_w, box_h, len(_fixed_lines), _lh, _bands, top=_top)
                    if _lines_fit_spans(draw, _fixed_lines, _fixed_font, fixed_spans, stroke_w + int(is_bold)):
                        block_top = y1 + pad + _top
                    else:
                        target_size = None
                        _fixed_height_fallback = True
        elif not _lines_fit_ellipse(draw, _fixed_lines, _fixed_font, box_w, box_h, stroke_w + int(is_bold)):
            target_size = None
            _fixed_height_fallback = True

    if target_size is not None:
        _fixed_font = get_font_object(font_path_str, target_size)
        _fixed_lines = _wrap_text(
            draw, text, _fixed_font, box_w, balance=True, keep_compounds=keep_compounds,
            stroke_w=stroke_w, bold_extra=int(is_bold),
        )
        _bold_extra = 1 if is_bold else 0
        _whole_words = _preserves_wrapped_text(text, _fixed_lines, split_tokens=False)
        _fixed_lh = _calc_line_height(draw, _fixed_font, stroke_w=stroke_w)
        _max_line_w = max(
            (measure_line_ink(draw, line, _fixed_font, stroke_w=stroke_w, bold=is_bold)[4] for line in _fixed_lines),
            default=0,
        )
        _fixed_min_y = min(
            (i * _fixed_lh + measure_line_ink(draw, ln, _fixed_font, stroke_w=stroke_w, bold=is_bold)[1]
             for i, ln in enumerate(_fixed_lines)),
            default=0,
        )
        _fixed_max_y = max(
            (i * _fixed_lh + measure_line_ink(draw, ln, _fixed_font, stroke_w=stroke_w, bold=is_bold)[3]
             for i, ln in enumerate(_fixed_lines)),
            default=0,
        )
        _fixed_ink_h = max(_fixed_lh * len(_fixed_lines), _fixed_max_y - _fixed_min_y)
        if (
            not _fixed_lines
            or not _whole_words
            or _fixed_ink_h > box_h
            or _max_line_w > box_w
        ):
            target_size = None
            _fixed_height_fallback = True

    if target_size is not None:
        actual_size = target_size
        font = get_font_object(font_path_str, actual_size)
        lines = _wrap_text(
            draw, text, font, box_w, balance=True, keep_compounds=keep_compounds,
            stroke_w=stroke_w, bold_extra=int(is_bold),
        )
        line_centres = [(a + b) / 2 for a, b in fixed_spans] if fixed_spans else None
        lines_source = "fixed_size"
        draw_spans = fixed_spans
        fit_stats = {}
    else:
        opaque_caption = bool(bg_color and bg_color not in ("transparent", "none", ""))
        line_centres = []
        spans_holder: list = []
        fit_stats = {}
        actual_size, fitted_lines, fits_readably, (x1, y1, x2, y2) = auto_fit(
            draw, text, (x1, y1, x2, y2), image.size, font_path_str, padding=padding, stroke_w=stroke_w,
            source_cap_px=source_cap_px, enlarge=enlarge, opaque_caption=opaque_caption,
            curved=curved, image=image, centered=centred, container=container,
            source_letter_box=source_letter_box, letter_block=letter_block, centres_out=line_centres,
            stats_out=fit_stats, min_source_share=min_source_share,
            size_ceiling_px=size_band_hi_cap, bubble_mask=_mask, spans_out=spans_holder,
            letters=letters, letters_box=letters_box, keep_compounds=keep_compounds,
            compose_layout=compose_layout, optical_size_hint=optical_size_hint,
            bold=is_bold, glow=profile_glow_radius * 3, reserved_boxes=reserved_boxes,
            typography_role=typography_role, verified_balloon=verified_balloon, lock_frame=lock_frame,
            safe_surface=safe_surface, compact_word_floor=compact_word_floor,
            anchor_center=anchor_center, wrap_width=wrap_width)
        frame_anchored = bool(fit_stats.get("frame_anchored"))
        raw_w, raw_h = x2 - x1, y2 - y1
        pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
        box_w, box_h = raw_w - pad * 2, raw_h - pad * 2
        # No vertical-rotation fallback for bubble/spiky dialogue: a
        # tall manga letter column is not vertical lettering, and rotated
        # VI is unreadable where horizontal ant text + review is not
        # (2026-12-28 manga audit). Detector angle_deg still rotates
        # genuinely tilted SFX; free strips keep the fallback.
        if (
            str(container or "").lower() not in ("bubble", "spiky")
            and (_input_box[3] - _input_box[1]) >= VERTICAL_ASPECT_MIN * (_input_box[2] - _input_box[0])
            and not (bg_color and str(bg_color).lower() not in ("", "none", "transparent"))
        ):
            preview_font = get_font_object(font_path_str, actual_size)
            preview_lines = fitted_lines if fitted_lines else _wrap_text(
                draw, text, preview_font, box_w, balance=True, keep_compounds=keep_compounds,
                stroke_w=stroke_w, bold_extra=int(is_bold))
            h_fits = _horizontal_block_fits_frame(
                draw, preview_lines, preview_font, stroke_w=stroke_w, bold=is_bold,
                frame=(x1, y1, x2, y2), positioned=fit_stats.get("composition"),
                line_centres=line_centres, draw_spans=(spans_holder if spans_holder else None),
                h_align=h_align, centred=centred, curved=curved, pad=pad, box_w=box_w, box_h=box_h,
            )
            scale = max(1.0, image.size[0] / REFERENCE_PAGE_WIDTH)
            readable_floor = int(
                fit_stats.get("readable_floor_px")
                or int(RENDER_MIN_READABLE_FONT_SIZE * scale)
            )
            horizontal_ok = bool(fits_readably and h_fits)
            if not (horizontal_ok and actual_size >= readable_floor):
                sf = _vertical_safe_frame(_input_box, _mask)
                fw, fh = sf[2] - sf[0], sf[3] - sf[1]
                if fw >= 8 and fh >= 8:
                    vpad = max(2, min(padding, int(min(fw, fh) * RENDER_PADDING_RATIO_MAX)))
                    iw, ih = fw - 2 * vpad, fh - 2 * vpad
                    if iw >= 4 and ih >= 4:
                        if str(typography_role or "").lower() == "sfx":
                            # Display SFX is not dialogue: the dialogue
                            # MAX_FONT_SIZE ceiling made vertical SFX ant
                            # text (ch4 p49 ưaaa size48 in a 528px column)
                            # while horizontal SFX may reach the
                            # source-match ceiling.  Bound by the measured
                            # source cap when there is one.
                            vmax = min(MAX_RASTER_FONT_PX, SOURCE_MATCH_MAX_FONT_SIZE)
                            if source_cap_px:
                                vmax = min(vmax, int(float(source_cap_px) / 0.7) + 8)
                        else:
                            vmax = min(MAX_RASTER_FONT_PX, SOURCE_MATCH_MAX_FONT_SIZE, int(MAX_FONT_SIZE * scale))
                        probe_size, _probe_lines, probe_ok = _fit_text(
                            draw, text, ih, iw, font_path_str, stroke_w=stroke_w,
                            minimum_size=readable_floor, maximum_size=vmax, curved=False, bands=None,
                            keep_compounds=keep_compounds, bold_extra=int(is_bold),
                        )
                        need = (
                            max(int(actual_size) + 1, readable_floor)
                            if horizontal_ok
                            else readable_floor
                        )
                        if probe_ok and probe_size >= need and (not horizontal_ok or probe_size > actual_size):
                            vkwargs = dict(
                                font_path=font_path, padding=padding, fill=fill, font_size=font_size,
                                is_bold=is_bold, font_name=font_name, stroke_width=stroke_width,
                                stroke_color=stroke_color, bg_color=bg_color, corner_radius=corner_radius,
                                shape=shape, horizontal_align=horizontal_align, vertical_align=vertical_align,
                                source_cap_px=source_cap_px, enlarge=enlarge,
                                min_source_share=min_source_share, container=container,
                                source_letter_box=None, size_band_hi_cap=size_band_hi_cap,
                                bubble_mask=bubble_mask, letters=None, letters_box=None,
                                color_profile=color_profile, adapt_contrast=adapt_contrast,
                                keep_compounds=keep_compounds, compose_layout=False,
                                optical_size_hint=optical_size_hint, reserved_boxes=reserved_boxes,
                                typography_role=typography_role, verified_balloon=verified_balloon,
                                lock_frame=lock_frame, safe_surface=safe_surface, angle_deg=0.0,
                                obb=None, patterned_bg_halo=patterned_bg_halo,
                                compact_word_floor=compact_word_floor,
                                allow_below_readable_fallback=False,
                                anchor_center=None, wrap_width=None,
                            )
                            vertical = _render_vertical_rotated_text_in_box(
                                image, text, sf, -90.0, vkwargs,
                                target_box=_input_box, min_size=need,
                            )
                            if vertical is not None:
                                out, vstats = vertical
                                if isinstance(stats, dict):
                                    stats.update(vstats)
                                return out
        if not fits_readably and not allow_below_readable_fallback:
            raise MinimumReadableLayoutError(
                "Translation does not fit at the minimum readable font size; "
                "shorten the translation or enlarge the text region."
            )
        fit_stats["mask_source"] = _mask_source
        block_top = fit_stats.get("block_top")
        font = get_font_object(font_path_str, actual_size)
        positioned = fit_stats.get("composition")
        if fit_stats.get("omit_glow"):
            profile_glow_radius = 0
        lines = fitted_lines if fitted_lines else _wrap_text(
            draw, text, font, box_w, balance=True, keep_compounds=keep_compounds,
            stroke_w=stroke_w, bold_extra=int(is_bold))
        lines_source = "fitted" if lines is fitted_lines else "balanced"
        draw_spans = spans_holder if spans_holder else None
        _lh_check = _calc_line_height(draw, font, stroke_w=stroke_w)
        _bold_extra = 1 if is_bold else 0
        _ink_min_y = min(
            (i * _lh_check + measure_line_ink(draw, ln, font, stroke_w=stroke_w, bold=is_bold)[1]
             for i, ln in enumerate(lines)),
            default=0,
        )
        _ink_max_y = max(
            (i * _lh_check + measure_line_ink(draw, ln, font, stroke_w=stroke_w, bold=is_bold)[3]
             for i, ln in enumerate(lines)),
            default=0,
        )
        if fitted_lines and (
            _lh_check * len(lines) > box_h
            or (_ink_max_y - _ink_min_y) > box_h
            or max((measure_line_ink(draw, ln, font, stroke_w=stroke_w, bold=is_bold)[4] for ln in lines), default=0) > box_w
        ):
            lines = fitted_lines
            lines_source = "fitted"
        if positioned:
            lines_source = "composition"
        elif centred and curved:
            if draw_spans is not None:
                if len(lines) != len(draw_spans):
                    lines = fitted_lines
                    lines_source = "fitted"
                elif (not _lines_fit_spans(draw, lines, font, draw_spans, stroke_w + _bold_extra)
                        and len(fitted_lines) == len(draw_spans)
                        and _lines_fit_spans(draw, fitted_lines, font, draw_spans, stroke_w + _bold_extra)):
                    lines = fitted_lines
                    lines_source = "fitted"
            elif not _lines_fit_ellipse(draw, lines, font, box_w, box_h, stroke_w + _bold_extra):
                if _lines_fit_ellipse(draw, fitted_lines, font, box_w, box_h, stroke_w + _bold_extra):
                    lines = fitted_lines
                    lines_source = "fitted"
    if stats is not None:
        stats["lines"] = len(lines)
        stats["size"] = actual_size
        stats["fit_box"] = (x1, y1, x2, y2)
        stats["fixed_size_height_fallback"] = _fixed_height_fallback
        if h_align == "center":
            stats["line_centring"] = "optical" if positioned else ("per_line" if line_centres else "box_centre")
        if target_size is None:
            stats["frame"] = fit_stats.get("frame")
            stats["frame_source"] = fit_stats.get("frame_source")
            stats["lobe"] = fit_stats.get("lobe")
            stats["fallbacks"] = fit_stats.get("fallbacks", [])
            stats["stages_skipped"] = fit_stats.get("stages_skipped", [])
            stats["band_narrowing"] = fit_stats.get("band_narrowing", {})
            stats["cap_relaxed"] = fit_stats.get("cap_relaxed", False)
            stats["size_ceiling_px"] = fit_stats.get("size_ceiling_px")
            stats["mask_source"] = fit_stats.get("mask_source")
            stats["floor_px"] = fit_stats.get("floor_px")
            stats["frame_anchored"] = fit_stats.get("frame_anchored", False)
            stats["anchor_center"] = fit_stats.get("anchor_center")
            stats["anchor_shift_px"] = fit_stats.get("anchor_shift_px")
            stats["anchor_shift_capped"] = bool(fit_stats.get("anchor_shift_capped", False))
            stats["contained"] = fit_stats.get("contained", True)
            stats["lines_source"] = lines_source
            if positioned:
                for key in ("layout_score", "edge_clearance", "preferred_size"):
                    stats[key] = fit_stats[key]
        elif fixed_frame is not None:
            stats.update(frame=fixed_frame, frame_source="mask", mask_source=_mask_source)

    shape = str(shape or "").lower()
    if shape not in ("rectangle", "ellipse"):
        shape = "rectangle"
    bg_bbox = None
    background_layer = None
    output_image = image
    if bg_color and bg_color not in ("transparent", "none", ""):
        box_bg_c = parse_color(bg_color, default=(255, 255, 255))
        bg_bbox = (x1, y1, x2 - 1, y2 - 1)
        background = Image.new("RGBA", (raw_w, raw_h))
        background_draw = ImageDraw.Draw(background)
        local_box = (0, 0, raw_w-1, raw_h-1)
        if shape == "ellipse":
            background_draw.ellipse(local_box, fill=box_bg_c + (255,))
        else:
            r = max(0, min(int(corner_radius), int((min(raw_w, raw_h) - 1) // 2)))
            background_draw.rounded_rectangle(local_box, radius=r, fill=box_bg_c + (255,))
        background_layer = RasterLayer.from_image("background", (x1,y1), background)
        image = image.copy()
        background_layer.paint(image)
        draw = ImageDraw.Draw(image)

    line_height = _calc_line_height(draw, font, stroke_w=stroke_w)
    total_h = line_height * len(lines)
    ink_metrics = [
        measure_line_ink(draw, line, font, stroke_w=stroke_w, bold=is_bold)
        for line in lines
    ]
    if lines:
        block_min_y = min(i * line_height + m[1] for i, m in enumerate(ink_metrics))
        block_max_y = max(i * line_height + m[3] for i, m in enumerate(ink_metrics))
        actual_block_h = max(0, block_max_y - block_min_y)
    else:
        block_min_y = block_max_y = actual_block_h = 0

    if v_align == "top":
        start_y = (y1 + pad) - block_min_y
    elif v_align == "bottom":
        start_y = (y2 - pad) - block_max_y
    elif block_top is not None:
        start_y = int(block_top)
    else:
        start_y = round((y1 + pad) + (box_h - actual_block_h) / 2.0 - block_min_y)

    if lines and actual_block_h <= box_h:
        min_sy = (y1 + pad) - block_min_y
        max_sy = (y2 - pad) - block_max_y
        start_y = max(min_sy, min(start_y, max_sy))
    elif lines:
        min_sy = y1 - block_min_y
        max_sy = y2 - block_max_y
        if max_sy >= min_sy:
            start_y = max(min_sy, min(start_y, max_sy))

    offsets = [(0, 0), (1, 0), (0, 1), (1, 1)] if is_bold else [(0, 0)]

    ink_box = None
    glyph_boxes = []
    glyph_layouts = []
    line_layouts: list[tuple[int, int, str]] = []
    for i, line in enumerate(lines):
        if positioned:
            start_x, cur_y, _ = positioned[i]
            line_w = ink_metrics[i][4]
        else:
            start_x, line_w = _line_start_x(draw, line, font, x1=x1, pad=pad, box_w=box_w,
                                            h_align=h_align, centred=centred, curved=curved,
                                            line_centres=line_centres, draw_spans=draw_spans,
                                            i=i, line_count=len(lines), stroke_w=stroke_w,
                                            bold_extra=int(is_bold))
            cur_y = start_y + i * line_height
        line_layouts.append((start_x, cur_y, line))
        if line_w > 0:
            bold = 1 if is_bold else 0
            gx0, gy0, gx1, gy1 = draw.textbbox(
                (start_x, cur_y), line, font=font, stroke_width=stroke_w)
            gbox = (gx0, gy0, gx1 + bold, gy1 + bold)
            glyph_boxes.append(gbox)
            glyph_layouts.append((start_x, cur_y, line))
            ink_box = gbox if ink_box is None else (
                min(ink_box[0], gbox[0]), min(ink_box[1], gbox[1]),
                max(ink_box[2], gbox[2]), max(ink_box[3], gbox[3]))

    # Hard post-layout containment guard: keep every raster glyph pixel strictly inside the frame.
    if ink_box is not None and frame_anchored:
        # The anchored block may overflow its Kiuyha frame; only the page bounds are hard limits.
        ix1, iy1, ix2, iy2 = ink_box
        if reserved_boxes:
            def _blocked(box):
                return [rb for rb in reserved_boxes
                        if rb[0] < box[2] and box[0] < rb[2] and rb[1] < box[3] and box[1] < rb[3]]

            cum_dx, cum_dy = (stats.get("anchor_shift_px") or (0, 0)) if stats is not None else (0, 0)
            for _ in range(4):
                blockers = _blocked(ink_box)
                if not blockers:
                    break
                ix1, iy1, ix2, iy2 = ink_box
                choices = [
                    (max(rb[2] for rb in blockers) - ix1, 0),
                    (min(rb[0] for rb in blockers) - ix2, 0),
                    (0, max(rb[3] for rb in blockers) - iy1),
                    (0, min(rb[1] for rb in blockers) - iy2),
                ]
                choices = [c for c in choices
                           if (c[0] or c[1]) and ix1 + c[0] >= 0 and iy1 + c[1] >= 0
                           and ix2 + c[0] <= image.width and iy2 + c[1] <= image.height
                           and abs(cum_dx + c[0]) <= ANCHOR_SHIFT_CAP
                           and abs(cum_dy + c[1]) <= ANCHOR_SHIFT_CAP]
                if not choices:
                    if stats is not None:
                        stats["anchor_shift_capped"] = True
                    break
                sdx, sdy = min(choices, key=lambda c: abs(c[0]) + abs(c[1]))
                line_layouts = [(sx + sdx, sy + sdy, ln) for sx, sy, ln in line_layouts]
                glyph_layouts = [(sx + sdx, sy + sdy, ln) for sx, sy, ln in glyph_layouts]
                glyph_boxes = [(gx0 + sdx, gy0 + sdy, gx1 + sdx, gy1 + sdy)
                               for gx0, gy0, gx1, gy1 in glyph_boxes]
                ink_box = (ix1 + sdx, iy1 + sdy, ix2 + sdx, iy2 + sdy)
                cum_dx += sdx
                cum_dy += sdy
                if stats is not None:
                    stats["anchor_shift_px"] = (cum_dx, cum_dy)
            if stats is not None and _blocked(ink_box):
                stats["anchor_shift_capped"] = True
    elif ink_box is not None:
        ix1, iy1, ix2, iy2 = ink_box
        nudge_x = 0
        if ix2 - ix1 <= (x2 - x1):
            if ix1 < x1:
                nudge_x = x1 - ix1
            elif ix2 > x2:
                nudge_x = x2 - ix2
        else:
            raise MinimumReadableLayoutError("minimum readable layout: glyph block wider than frame")
        nudge_y = 0
        if iy2 - iy1 <= (y2 - y1):
            if iy1 < y1:
                nudge_y = y1 - iy1
            elif iy2 > y2:
                nudge_y = y2 - iy2
        elif not allow_below_readable_fallback:
            raise MinimumReadableLayoutError("minimum readable layout: glyph block taller than frame")
        if nudge_x or nudge_y:
            line_layouts = [(sx + nudge_x, sy + nudge_y, ln) for sx, sy, ln in line_layouts]
            glyph_layouts = [(sx + nudge_x, sy + nudge_y, ln) for sx, sy, ln in glyph_layouts]
            glyph_boxes = [(gx0 + nudge_x, gy0 + nudge_y, gx1 + nudge_x, gy1 + nudge_y)
                           for gx0, gy0, gx1, gy1 in glyph_boxes]
            ink_box = (ix1 + nudge_x, iy1 + nudge_y, ix2 + nudge_x, iy2 + nudge_y)

    if (
        saved_palette
        and measured_palette
        and not has_manual_color_profile(color_profile)
        and profile_grad_stops is None
        and stroke_w == 0
        and _is_invisible_measured_fill(image, glyph_boxes, text_color)
    ):
        saved_palette = False

    if not saved_palette and (adapt_contrast is True or (adapt_contrast is None and explicit_fill)):
        if art_auto_ink:
            backgrounds = _background_luminances(image, glyph_boxes, glyph_layouts, font, stroke_w)
        else:
            backgrounds = _background_luminances(image, glyph_boxes)
        framed = str(container or "").lower() in ("bubble", "spiky", "box", "screen")
        threshold = 4.5 if framed else LOW_CONTRAST_RATIO
        palette = profile_grad_stops or [text_color]
        outline = stroke_c if stroke_w >= 2 and (profile_stroke_applied or not stroke_auto) else None
        plain_neutral = framed and profile_grad_stops is None and max(text_color) - min(text_color) <= 10
        if art_auto_ink:
            adjusted, art_outline = _art_ink(palette, backgrounds, outline)
            if art_outline is not None:
                if art_outline != outline or adjusted != palette:
                    profile_stroke_applied = False
                    if stats is not None:
                        stats["fill_fallback"] = "art_outline_contrast"
                if profile_glow_rgb is not None and _contrast(art_outline, profile_glow_rgb) < 3:
                    profile_glow_radius = 0
                stroke_c = art_outline
                stroke_w = min(stroke_w, max(2, round(actual_size * .06)))
            else:
                stroke_w = 0
                profile_stroke_applied = False
                if adjusted != palette:
                    profile_glow_radius = 0
        else:
            adjusted = _adapt_palette(palette, backgrounds, threshold, outline, prefer_black_or_white=plain_neutral)
        if adjusted != palette:
            if profile_grad_stops is None:
                text_color = adjusted[0]
            else:
                profile_grad_stops = adjusted
            if stroke_auto and not profile_stroke_applied and not art_auto_ink:
                stroke_c = (0, 0, 0) if _luminance(adjusted[len(adjusted) // 2]) > 0.179 else (255, 255, 255)
            if stats is not None and "fill_fallback" not in stats:
                stats["fill_fallback"] = "local_contrast"
        if (framed and stroke_w_auto and stroke_auto and not profile_stroke_applied
                and not patterned_halo
                and backgrounds.size and np.ptp(backgrounds) <= 0.05
                and all((_local_contrast(rgb, backgrounds) >= threshold).all() for rgb in adjusted)):
            stroke_w = 0

    if stroke_w_auto and stroke_w and not profile_stroke_applied:
        # Fixed auto stroke=2 dilates zero-font glyphs into each other at
        # dialogue sizes (advance ~58% of a real font): scale the auto
        # stroke with the fitted size so glyphs stay separate. Explicit
        # user stroke and saved-palette profile stroke are untouched.
        from app.render.zero_font import ZeroFontFace

        if isinstance(font, ZeroFontFace):
            stroke_w = 0 if int(actual_size) < 28 else min(stroke_w, int(actual_size) // 18)

    # Validate the actual raster footprint, not just a colour difference.
    # The mask is local to the ink bounds, so this does not allocate a full-page layer.
    if ink_box is None:
        raise MinimumReadableLayoutError("minimum readable layout: no drawable glyphs")
    gx0, gy0, gx1, gy1 = ink_box
    extra = max(0, stroke_w) + (max(4, 3 * profile_glow_radius + stroke_w + 2) if profile_glow_radius else 0) + 2
    footprint_box = (gx0 - extra, gy0 - extra, gx1 + extra, gy1 + extra)
    fx0, fy0, fx1, fy1 = footprint_box
    alpha = Image.new("L", (fx1 - fx0, fy1 - fy0), 0)
    alpha_draw = ImageDraw.Draw(alpha)
    for sx, sy, line in line_layouts:
        for dx, dy in offsets:
            alpha_draw.text((sx - fx0 + dx, sy - fy0 + dy), line, font=font,
                            fill=255, stroke_width=stroke_w, stroke_fill=255)
    glyph = np.asarray(alpha) > 0
    if not glyph.any():
        raise MinimumReadableLayoutError("minimum readable layout: no drawable glyphs")
    if frame_anchored:
        # The anchored block may overflow its frame and, when larger than the page, the page itself.
        inside = np.ones(glyph.shape, dtype=bool)
    else:
        inside = np.zeros(glyph.shape, dtype=bool)
        left, top, right, bottom = max(x1, fx0), max(y1, fy0), min(x2, fx1), min(y2, fy1)
        if left < right and top < bottom:
            inside[top-fy0:bottom-fy0, left-fx0:right-fx0] = True
    if not frame_anchored and verified_balloon and _mask is not None and _mask.get("kind") == "bubble":
        inside &= _interior(footprint_box, _mask, False).astype(bool)
    if not frame_anchored and compose_layout and not positioned and _mask is not None and _mask.get("kind") == "bubble" and bg_bbox is None:
        # Reuse the composition artwork exclusion on the same frame. A fallback
        # can change the layout search, not the protected artwork.
        frame = (x1, y1, x2, y2)
        art_inside = _interior(frame, _mask, False)
        if np.count_nonzero(art_inside) >= .1 * art_inside.size:
            art_safe = art_inside.astype(bool)
            if _exclude_art(art_safe, art_inside, image, frame, 0):
                if left < right and top < bottom:
                    inside[top-fy0:bottom-fy0, left-fx0:right-fx0] &= art_safe[top-y1:bottom-y1, left-x1:right-x1]
    if not frame_anchored and safe_surface is not None:
        (sx0, sy0, sx1, sy1), surface = safe_surface
        clipped = np.zeros(glyph.shape, dtype=bool)
        ax0, ay0, ax1, ay1 = max(sx0, fx0), max(sy0, fy0), min(sx1, fx1), min(sy1, fy1)
        if ax0 < ax1 and ay0 < ay1:
            clipped[ay0-fy0:ay1-fy0, ax0-fx0:ax1-fx0] = surface[ay0-sy0:ay1-sy0, ax0-sx0:ax1-sx0]
        inside &= clipped
    if not frame_anchored:
        for bx1, by1, bx2, by2 in reserved_boxes:
            a, b = max(0, bx1-fx0), min(fx1-fx0, bx2-fx0)
            c, d = max(0, by1-fy0), min(fy1-fy0, by2-fy0)
            if a < b and c < d:
                inside[c:d, a:b] = False
    if not allow_below_readable_fallback and np.any(glyph & ~inside):
        raise MinimumReadableLayoutError("minimum readable layout: raster glyph outside safe frame")
    if profile_glow_radius:
        radius = max(2, min(12, int(profile_glow_radius)))
        effect = np.asarray(alpha.filter(ImageFilter.GaussianBlur(radius=radius))) > 0
        if np.any(effect & ~inside):
            profile_glow_radius = 0
            if stats is not None:
                stats["glow_omitted_for_containment"] = True
    # Use the same footprint to verify actual visible lettering after rasterisation.
    # Caption background alone must not count as successful lettering.
    visible_box = (max(0, fx0), max(0, fy0), min(image.width, fx1), min(image.height, fy1))
    vx0, vy0, vx1, vy1 = visible_box
    before_ink = np.asarray(image.crop(visible_box)).copy() if vx0 < vx1 and vy0 < vy1 else None
    layers = [background_layer] if background_layer is not None else []
    if profile_glow_rgb is not None and profile_glow_radius > 0:
        effect_canvas = Image.new("RGBA", alpha.size)
        local_lines = [(x-fx0,y-fy0,line) for x,y,line in line_layouts]
        _draw_outer_glow(effect_canvas, local_lines,
                         (gx0-fx0,gy0-fy0,gx1-fx0,gy1-fy0),
                         font, offsets, profile_glow_rgb, profile_glow_radius, stroke_w)
        layers.append(RasterLayer.from_image("effect", (fx0,fy0), effect_canvas))
    if stroke_w:
        layers.append(RasterLayer.from_alpha("stroke", (fx0,fy0), alpha, stroke_c))
    use_gradient = bool(profile_grad_dir and profile_grad_stops and len(profile_grad_stops) >= 2)
    fill_canvas = Image.new("RGBA", alpha.size)
    fill_draw = ImageDraw.Draw(fill_canvas)
    gradient_box = None
    if measured_palette and use_gradient and glyph_boxes:
        gradient_box = (min(g[0] for g in glyph_boxes) + stroke_w - fx0,
                        min(g[1] for g in glyph_boxes) + stroke_w - fy0,
                        max(g[2] for g in glyph_boxes) - stroke_w - fx0,
                        max(g[3] for g in glyph_boxes) - stroke_w - fy0)
    if use_gradient:
        for start_x,cur_y,line in line_layouts:
            _draw_gradient_line(fill_canvas, fill_draw, start_x-fx0, cur_y-fy0,
                                line, font, offsets, is_bold, profile_grad_dir, profile_grad_stops, gradient_box)
    else:
        fill_alpha = Image.new("L", alpha.size)
        fill_mask = ImageDraw.Draw(fill_alpha)
        for start_x,cur_y,line in line_layouts:
            for dx,dy in offsets:
                fill_mask.text((start_x-fx0+dx,cur_y-fy0+dy), line, font=font, fill=255)
        fill_canvas = Image.new("RGBA", alpha.size, text_color + (0,))
        fill_canvas.putalpha(fill_alpha)
    layers.append(RasterLayer.from_image("glyph", (fx0,fy0), fill_canvas))
    plan = LayoutPlan(font_path_str, actual_size, tuple(line_layouts), (x1,y1,x2,y2), tuple(layers))
    # Compare lettering against the caption background, not the original canvas.
    plan.paint(image, background=False)
    if background_layer is not None:
        plan.paint(output_image)
        image = output_image
    draw_box = footprint_box
    if stats is not None:
        stats["layout_plan"] = plan
        stats["raster_footprint"] = plan.footprint()
        if before_ink is not None:
            after_ink = np.asarray(image.crop(visible_box))
            visible = np.any(before_ink != after_ink, axis=2)
            stats["visible_glyph"] = bool(np.any(visible & glyph[vy0-fy0:vy1-fy0, vx0-fx0:vx1-fx0]))
        else:
            stats["visible_glyph"] = False
        if ink_box is not None:
            stats["ink_box"] = ink_box
        if bg_bbox is not None:
            background = (bg_bbox[0], bg_bbox[1], bg_bbox[2] + 1, bg_bbox[3] + 1)
            draw_box = background if draw_box is None else (
                min(draw_box[0], background[0]), min(draw_box[1], background[1]),
                max(draw_box[2], background[2]), max(draw_box[3], background[3]))
        if draw_box is not None:
            stats["draw_box"] = draw_box
        if use_gradient or profile_stroke_applied or (profile_glow_rgb is not None and profile_glow_radius > 0):
            stats["color_profile_applied"] = {
                "gradient": use_gradient,
                "stroke": profile_stroke_applied,
                "glow": bool(profile_glow_rgb is not None and profile_glow_radius > 0 and ink_box is not None),
            }

    return image


def auto_fit(draw, text: str, box, image_size, font_path_str: str, *, padding: int = RENDER_DEFAULT_PADDING,
             stroke_w: int = RENDER_AUTO_STROKE_WIDTH, source_cap_px: int | None = None, enlarge: bool = False,
             opaque_caption: bool = False, curved: bool = False, image=None, centered: bool = True,
             container: str | None = None, source_letter_box: tuple[int, int, int, int] | None = None,
             letter_block: tuple[int, int, int, int] | None = None,
             centres_out: list | None = None, stats_out: dict | None = None,
             min_source_share: float = 0.0, size_ceiling_px: int | None = None,
             bubble_mask: dict | None = None, spans_out: list | None = None,
             letters=None,
             letters_box: tuple[int, int, int, int] | None = None,
             keep_compounds: bool = False, compose_layout: bool = False,
             optical_size_hint: int | None = None, bold: bool = False, glow: int = 0,
             reserved_boxes: tuple = (), typography_role: str | None = None, verified_balloon: bool = False,
             lock_frame: bool = False, safe_surface=None, compact_word_floor: bool = False,
             anchor_center=None, wrap_width: int | None = None):
    x1, y1, x2, y2 = (int(v) for v in box)
    source_frame = (x1, y1, x2, y2)
    raw_w, raw_h = x2 - x1, y2 - y1
    pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
    box_w, box_h = raw_w - pad * 2, raw_h - pad * 2
    attempt_box = (x1, y1, x2, y2)

    scale = max(1.0, image_size[0] / REFERENCE_PAGE_WIDTH)
    readable = int(RENDER_MIN_READABLE_FONT_SIZE * scale)
    maximum_size = min(MAX_RASTER_FONT_PX, SOURCE_MATCH_MAX_FONT_SIZE, int(MAX_FONT_SIZE * scale))
    if str(typography_role or "").lower() == "sfx":
        # Display SFX is not dialogue: MAX_FONT_SIZE is the dialogue
        # ceiling.  The source-match ceiling below still bounds SFX by
        # the measured source cap; without this, generic/vertical SFX
        # was capped at 48 while compose-path SFX reached 200.
        maximum_size = min(MAX_RASTER_FONT_PX, SOURCE_MATCH_MAX_FONT_SIZE)
    enlarged_min = int(ENLARGED_MIN_FONT_SIZE * scale)

    source_match = None
    is_punct_only = bool(text.strip()) and not any(ch.isalnum() for ch in text)
    if isinstance(source_cap_px, (int, float)) and math.isfinite(source_cap_px) and source_cap_px > 0:
        from app.render.source_size import matching_font_px
        effective_match_cap = float(source_cap_px)
        if is_punct_only:
            # Size by the punctuation glyph's own height, not capital H:
            # H-based matching renders dots at ~1/4 of the source dot size.
            from app.render.source_size import punct_font_px, punct_glyph_ratio

            source_match = int(round(punct_font_px(font_path_str, int(round(effective_match_cap)), text) * FRAME_MATCH_SLACK))
            # Readable floor in dot terms: dots stay >= ~4px at the floor.
            readable = min(readable, max(8, min(source_match, int(math.ceil(4.0 / punct_glyph_ratio(font_path_str, text))))))
        else:
            # Never lower the readable floor below RENDER_MIN_READABLE_FONT_SIZE * scale
            # for ordinary text — noisy/tiny source_cap_px measurements caused random
            # ant-sized text across chapters.
            source_match = max(
                readable,
                int(round(matching_font_px(font_path_str, int(round(effective_match_cap))) * FRAME_MATCH_SLACK)),
            )
    if enlarge:
        floor = max(readable, enlarged_min)
    else:
        floor = readable

    mask, mask_source = _resolve_mask(None if lock_frame else image, (x1, y1, x2, y2), container,
                                      source_letter_box, bubble_mask,
                                      letters, letters_box, verified_balloon=verified_balloon)
    frame = (x1, y1, x2, y2)
    frame_source = "region_no_frame"
    fallbacks: list[str] = []
    use_mask = False
    if centered:
        measured = _mask_frame_coherent(mask, (x1, y1, x2, y2), image_size, verified_balloon=verified_balloon)
        if measured is not None:
            frame = measured
            frame_source = "mask"
            x1, y1, x2, y2 = frame
            use_mask = True
            raw_w, raw_h = x2 - x1, y2 - y1
            pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
            box_w, box_h = raw_w - pad * 2, raw_h - pad * 2

    if not lock_frame and not use_mask and str(container or "").lower() == "screen":
        inset = max(24, int(0.05 * min(raw_w, raw_h)))
        ix1, iy1, ix2, iy2 = x1 + inset, y1 + inset, x2 - inset, y2 - inset
        if image is not None:
            mfx1, mfx2, mfy1, mfy2, mx, my = _screen_frame(image, (x1, y1, x2, y2))
            if mx:
                ix1, ix2 = mfx1, mfx2
            if my:
                iy1, iy2 = mfy1, mfy2
            frame_source = ("screen_measured" if mx and my else
                            "screen_partial" if mx or my else "screen_inset")
        else:
            frame_source = "screen_inset"
        x1, y1, x2, y2 = ix1, iy1, ix2, iy2
        if x2 - x1 < 16 or y2 - y1 < 16:
            x1, y1, x2, y2 = (int(v) for v in box)
            frame_source = "screen_inset"
        else:
            frame = (x1, y1, x2, y2)
        raw_w, raw_h = x2 - x1, y2 - y1
        pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
        box_w, box_h = raw_w - pad * 2, raw_h - pad * 2

    if not use_mask and str(container or "").lower() == "box" and not curved and image is not None:
        measured = _box_frame(image, (x1, y1, x2, y2))
        if measured is not None:
            if lock_frame:
                mx1, my1, mx2, my2 = measured
                clamped = (max(x1, mx1), max(y1, my1), min(x2, mx2), min(y2, my2))
                measured = clamped if (clamped[2] - clamped[0] >= 16 and clamped[3] - clamped[1] >= 16) else None
        if measured is not None:
            frame = measured
            frame_source = "box_rules"
            x1, y1, x2, y2 = measured
            raw_w, raw_h = x2 - x1, y2 - y1
            pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
            box_w, box_h = raw_w - pad * 2, raw_h - pad * 2
        elif not lock_frame:
            fallbacks.append("frame_unmeasured")

    def clamp_growth(bx1, by1, bx2, by2):
        if frame_source != "region_no_frame":
            fx1, fy1, fx2, fy2 = frame
            return (max(bx1, fx1), max(by1, fy1), min(bx2, fx2), min(by2, fy2))
        if lock_frame or curved or str(container or "").lower() == "box":
            ax1, ay1, ax2, ay2 = attempt_box
            return (max(bx1, ax1), max(by1, ay1), min(bx2, ax2), min(by2, ay2))
        return (bx1, by1, bx2, by2)

    if enlarge:
        grow_x, grow_y = int(round(raw_w * ENLARGE_GROW_RATIO)), int(round(raw_h * ENLARGE_GROW_RATIO))
        image_w, image_h = image_size
        x1, y1 = max(0, x1 - grow_x), max(0, y1 - grow_y)
        x2, y2 = min(image_w, x2 + grow_x), min(image_h, y2 + grow_y)
        x1, y1, x2, y2 = clamp_growth(x1, y1, x2, y2)
        raw_w, raw_h = x2 - x1, y2 - y1
        pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
        box_w, box_h = raw_w - pad * 2, raw_h - pad * 2

    if compose_layout and centered and image is not None:
        size_hint = optical_size_hint if isinstance(optical_size_hint, (int, float)) and math.isfinite(optical_size_hint) else None
        frame_anchored = anchor_center is not None
        image_w, image_h = image_size
        if frame_anchored:
            # Use the detected text box (exact source_letter_box when coherent
            # with the Kiuyha box, else the Kiuyha box clamped to any measured
            # bubble frame) as both anchor and target size, inset by ~10px total.
            kx1 = max(0, min(image_w, int(source_frame[0])))
            ky1 = max(0, min(image_h, int(source_frame[1])))
            kx2 = max(kx1 + 1, min(image_w, int(source_frame[2])))
            ky2 = max(ky1 + 1, min(image_h, int(source_frame[3])))
            container_key = str(container or "").lower()
            is_spiky = container_key == "spiky"
            inset_ratio = 0.15 if is_spiky else 0.10
            max_inset = 14 if is_spiky else 10
            # Bubble/spiky dialogue composes in the bubble outline, not
            # the source letter column: manga regions are the EN letter
            # column (44-90px wide) inside a ~150px bubble, and framing
            # compose on the column shrank VI to the readable floor
            # (ant text, 2026-12-28 manga audit). The anchor centre is
            # unchanged, so a tail-inclusive mask bbox cannot drag the
            # block; the outline is adopted only when it actually widens
            # the fit around the anchor without collapsing fit height.
            if use_mask and container_key in ("bubble", "spiky"):
                ax, ay = float(anchor_center[0]), float(anchor_center[1])
                src_fit_w = 2.0 * min(ax - kx1, kx2 - ax)
                src_fit_h = 2.0 * min(ay - ky1, ky2 - ay)
                mask_fit_w = 2.0 * min(ax - x1, x2 - ax)
                mask_fit_h = 2.0 * min(ay - y1, y2 - ay)
                if mask_fit_w > src_fit_w and mask_fit_h >= 0.75 * src_fit_h:
                    kx1, ky1, kx2, ky2 = x1, y1, x2, y2
            kw, kh = max(1, kx2 - kx1), max(1, ky2 - ky1)
            ix = min(max_inset, max(2, int(kw * inset_ratio)), max(0, (kw - 8) // 2))
            iy = min(max_inset, max(2, int(kh * inset_ratio)), max(0, (kh - 8) // 2))
            inner_frame = (kx1 + ix, ky1 + iy, kx2 - ix, ky2 - iy)
            anchored_wrap = max(1, inner_frame[2] - inner_frame[0])
            _letter = letter_block
            if container_key not in ("bubble", "spiky") and isinstance(_letter, (tuple, list)) and len(_letter) == 4:
                _letter_w = int(_letter[2]) - int(_letter[0])
                if 16 <= _letter_w < anchored_wrap:
                    # Wrap in the source letter column when it is
                    # narrower than the Kiuyha frame: the frame can be
                    # wider than the actual narration box (murim ch4
                    # p60 region 576 vs letter column 460) and a
                    # frame-wide wrap spills across the box border.
                    anchored_wrap = max(_letter_w, int(anchored_wrap * 0.8))
            # Placement follows the Kiuyha frame / source letter anchor
            # passed by the caller. The bubble-mask bbox (which includes
            # the tail) must never re-anchor single-chamber dialogue:
            # Genius ch2 p20 mask bbox centre y=771.5 vs Kiuyha/letter
            # centre y=685/684 dragged the block 87px down.
            anchored_center = (float(anchor_center[0]), float(anchor_center[1]))
            preferred = min(
                SOURCE_MATCH_MAX_FONT_SIZE,
                MAX_RASTER_FONT_PX,
                max(floor, inner_frame[3] - inner_frame[1]),
            )
            if not enlarge and str(container or "").lower() in ("bubble", "spiky", "box", "screen", ""):
                # Size follows the source letter block, not the bubble
                # height and not a body/source_match cap. Probe the
                # block at the source-matched size; if it is smaller
                # than the letter block, scale preferred up toward the
                # letter block (growth capped so short text in a huge
                # letter box does not balloon). Compose still shrinks
                # to fit the Kiuyha frame, so long text cannot spill.
                cap_mult = 1.2 if is_spiky else 1.0
                # Punctuation-only source_match can explode (dots sized
                # by glyph height: cap 75 -> font 565, murim ch1 p78).
                # An uncapped base made the probe fail at floor=base and
                # left preferred=565, so compose returned an oversize
                # plan that validation rejected and the object fell to
                # the mask-band fallback at size 48 skipped_collision.
                # A measured source cap is the size evidence: do not let
                # the generic body default inflate a tiny-cap box/screen
                # (alert_1 cap=9 in a 320x200 region rendered 51px).
                # Default body only applies when no cap was measured.
                if source_match and container_key in ("box", "screen", "free"):
                    _base_seed = int(source_match)
                elif source_match:
                    _base_seed = max(round(DEFAULT_BODY_FONT_SIZE * scale),
                                     int(source_match))
                else:
                    _base_seed = round(DEFAULT_BODY_FONT_SIZE * scale)
                base = min(SOURCE_MATCH_MAX_FONT_SIZE, MAX_RASTER_FONT_PX,
                           max(floor, round(_base_seed * cap_mult)))
                preferred = min(base, max(floor, inner_frame[3] - inner_frame[1]))
                # letter_block is the true source letter_bounds;
                # source_letter_box may be the placement anchor union
                # (whole Kiuyha region), which must not size text.
                letter = letter_block
                if isinstance(letter, (tuple, list)) and len(letter) == 4:
                    lx1, ly1, lx2, ly2 = (int(v) for v in letter)
                    letter_w, letter_h = lx2 - lx1, ly2 - ly1
                    overlaps = (min(lx2, source_frame[2]) > max(lx1, source_frame[0])
                                and min(ly2, source_frame[3]) > max(ly1, source_frame[1]))
                    if letter_w >= 16 and letter_h >= 16 and overlaps:
                        probe = compose_text(
                            image, text, inner_frame, font_path_str,
                            preferred=base, floor=base, stroke=stroke_w,
                            bold=bold, glow=glow, frame_anchored=True,
                            anchor_center=anchored_center,
                            wrap_width=anchored_wrap,
                            mask=mask if use_mask else None,
                            ellipse=curved and not use_mask,
                            verified_balloon=verified_balloon and use_mask)
                        if probe is not None and probe.lines:
                            probe_font = get_font_object(font_path_str, probe.size)
                            boxes = []
                            for px, py, line in probe.lines:
                                ink = measure_line_ink(
                                    draw, line, probe_font,
                                    stroke_w=stroke_w, bold=bold)
                                boxes.append((px + ink[0], py + ink[1],
                                              px + ink[2], py + ink[3]))
                            block_w = max(b[2] for b in boxes) - min(b[0] for b in boxes)
                            block_h = max(b[3] for b in boxes) - min(b[1] for b in boxes)
                            if block_w > 0 and block_h > 0:
                                # Two-sided letter-block scale: grow a
                                # block smaller than the source letters,
                                # shrink one already larger (longer
                                # translation at source-matched size
                                # otherwise spills the narration box,
                                # murim ch4 p60 size 91 vs letter block
                                # 460x344). Clamped both ways so noisy
                                # letter boxes cannot balloon or ant-size.
                                # Area-ratio scale, not min-axis: a
                                # narrow manga letter column must not
                                # shrink dialogue back to ant size, but
                                # a block already far larger than the
                                # source letters (Mieruko ch2 p9: ink
                                # 113x195 vs letter 127x87) must shrink
                                # even in a tall bubble whose bbox frame
                                # alone never forces it down.
                                if container_key in ("bubble", "spiky"):
                                    growth = ((letter_w * letter_h)
                                              / (block_w * block_h)) ** 0.5
                                    growth = max(0.85, min(1.35, growth))
                                else:
                                    growth = min(letter_w / block_w,
                                                 letter_h / block_h)
                                    growth = max(0.75, min(1.35, growth))
                                preferred = min(
                                    SOURCE_MATCH_MAX_FONT_SIZE,
                                    MAX_RASTER_FONT_PX,
                                    max(floor, round(base * growth)),
                                    max(floor, inner_frame[3] - inner_frame[1]),
                                )
            if isinstance(size_ceiling_px, (int, float)) and size_ceiling_px > 0:
                preferred = min(preferred, max(floor, int(size_ceiling_px)))
            options = dict(preferred=preferred, floor=floor, stroke=stroke_w,
                           bold=bold, mask=mask if use_mask else None,
                           ellipse=curved and not use_mask,
                           anchor=source_letter_box, reserved_boxes=reserved_boxes,
                           preserve_paragraph_shape=False,
                           verified_balloon=verified_balloon and use_mask, safe_surface=safe_surface,
                           exclude_box_art=False,
                           frame_anchored=True, anchor_center=anchored_center,
                           wrap_width=anchored_wrap)
            if use_mask and isinstance(mask, dict):
                from app.render.balloon_layout import balloon_chambers

                if len(balloon_chambers(mask)) >= 2:
                    inner_frame = (max(0, x1), max(0, y1),
                                   min(image_w, x2), min(image_h, y2))
                    options.update(mask=mask, frame_anchored=False,
                                   anchor_center=None, wrap_width=None)
        else:
            preferred = max(readable, int(source_match or size_hint or (DEFAULT_BODY_FONT_SIZE * scale)))
            container_key = str(container or "").lower()
            role_key = str(typography_role or "").lower()
            if container_key == "box" and role_key == "title" and frame_source in ("mask", "box_rules"):
                preferred = max(preferred, min(round(32 * scale), round(0.12 * min(raw_w, raw_h))))
            elif (
                container_key in ("bubble", "spiky", "box", "screen", "free", "")
                and role_key != "whisper"
                and len(text.strip()) >= 2
                and (
                    (raw_w >= round(120 * scale) and raw_h >= round(75 * scale))
                    or (is_punct_only and raw_w >= round(48 * scale) and raw_h >= round(36 * scale))
                )
            ):
                ratio_cap = 0.24 if is_punct_only else 0.15
                min_box_preferred = min(
                    round(DEFAULT_BODY_FONT_SIZE * 0.78 * scale),
                    round(ratio_cap * min(raw_w, raw_h)),
                )
                if preferred < min_box_preferred:
                    preferred = max(preferred, min_box_preferred)
            if enlarge:
                preferred = round(preferred * 1.25)
            inner_frame = (max(0, x1), max(0, y1), min(image_w, x2), min(image_h, y2))
            options = dict(preferred=min(preferred, SOURCE_MATCH_MAX_FONT_SIZE, MAX_RASTER_FONT_PX), floor=floor, stroke=stroke_w,
                           bold=bold, mask=mask if use_mask else None, ellipse=curved and not use_mask,
                           anchor=source_letter_box, reserved_boxes=reserved_boxes,
                           preserve_paragraph_shape=verified_balloon and container == "box" and typography_role == "title",
                           verified_balloon=verified_balloon and use_mask, safe_surface=safe_surface,
                           exclude_box_art=(container_key == "box" and not use_mask),
                           frame_anchored=False, anchor_center=None,
                           wrap_width=None)
        plan = compose_text(image, text, inner_frame, font_path_str, glow=glow, **options)
        omit_glow = plan is None and glow > 0
        if omit_glow:
            plan = compose_text(image, text, inner_frame, font_path_str, **options)
        if compact_word_floor and plan is None and not enlarge and floor > RENDER_MIN_READABLE_FONT_SIZE:
            compact_options = {**options, "floor": RENDER_MIN_READABLE_FONT_SIZE}
            plan = compose_text(image, text, inner_frame, font_path_str, glow=0 if omit_glow else glow, **compact_options)
            if plan is not None:
                floor = RENDER_MIN_READABLE_FONT_SIZE
        if plan is not None:
            if stats_out is not None:
                stats_out.update(frame=inner_frame, frame_source=frame_source, floor_px=floor,
                                 composition=plan.lines, layout_score=plan.score,
                                 edge_clearance=plan.clearance, preferred_size=plan.target, omit_glow=omit_glow, contained=plan.contained,
                                 frame_anchored=frame_anchored, anchor_center=anchor_center)
            return plan.size, [line for _, _, line in plan.lines], True, inner_frame
        fallbacks.append("compose_text_fallback")

    def search(fx1, fy1, fx2, fy2):
        fw, fh = fx2 - fx1, fy2 - fy1
        fpad = max(2, min(padding, int(min(fw, fh) * RENDER_PADDING_RATIO_MAX)))
        fbw, fbh = fw - fpad * 2, fh - fpad * 2
        padded = (fx1 + fpad, fy1 + fpad, fx2 - fpad, fy2 - fpad)
        if fbw <= 0 or fbh <= 0:
            return floor, [], False, None, None, padded, floor, floor
        bands = None
        anchor_y = None
        if use_mask and mask is not None:
            bands = _mask_bands(mask, padded)
            anchor_y = _mask_layout_y(mask, inner_body=keep_compounds) - padded[1]
            if bands is not None:
                widest = max((b - a for band in bands for a, b in band), default=0)
                if widest < 0.4 * fbw:
                    bands = None
                    fallbacks.append("mask_degenerate_rectangle")
        bold_extra = int(bool(bold))
        probe = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                          minimum_size=readable, maximum_size=maximum_size,
                          curved=bool(bands is not None or curved), bands=bands, anchor_y=anchor_y,
                          keep_compounds=keep_compounds, bold_extra=bold_extra)[0]
        fit_floor = floor if enlarge else max(floor, int(SOURCE_FLOOR_RATIO * probe))
        effective_match = source_match
        if (
            effective_match
            and not enlarge
            and str(container or "").lower() in ("bubble", "spiky", "box", "screen", "free", "")
            and str(typography_role or "").lower() != "whisper"
            and len(text.strip()) >= 2
            and (
                (fw >= round(120 * scale) and fh >= round(75 * scale))
                or (is_punct_only and fw >= round(48 * scale) and fh >= round(36 * scale))
            )
        ):
            ratio_cap = 0.24 if is_punct_only else 0.15
            min_box_match = min(
                round(DEFAULT_BODY_FONT_SIZE * 0.78 * scale),
                round(ratio_cap * min(fw, fh)),
            )
            if effective_match < min_box_match:
                effective_match = min_box_match
        if enlarge:
            ceiling = maximum_size
        elif effective_match:
            ceiling = min(maximum_size, max(effective_match, int(SOURCE_FLOOR_RATIO * probe)))
        else:
            ceiling = maximum_size
        if isinstance(size_ceiling_px, (int, float)) and size_ceiling_px > 0:
            ceiling = min(ceiling, int(size_ceiling_px))
        ceiling = max(fit_floor, min(ceiling, SOURCE_MATCH_MAX_FONT_SIZE))
        if bands is not None:
            size, lines, fits = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                                          minimum_size=fit_floor, maximum_size=ceiling,
                                          curved=True, bands=bands, anchor_y=anchor_y,
                                          keep_compounds=keep_compounds, bold_extra=bold_extra,
                                          compact_word_floor=compact_word_floor)
            if not fits and fit_floor > readable:
                size, lines, fits = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                                              minimum_size=readable, maximum_size=fit_floor,
                                              curved=True, bands=bands, anchor_y=anchor_y,
                                              keep_compounds=keep_compounds, bold_extra=bold_extra,
                                              compact_word_floor=compact_word_floor)
        elif curved:
            size, lines, fits = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                                          minimum_size=fit_floor, maximum_size=ceiling,
                                          curved=True, bands=None, keep_compounds=keep_compounds,
                                          bold_extra=bold_extra, compact_word_floor=compact_word_floor)
            if not fits and fit_floor > readable:
                size, lines, fits = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                                              minimum_size=readable, maximum_size=fit_floor,
                                              curved=True, bands=None, keep_compounds=keep_compounds,
                                              bold_extra=bold_extra, compact_word_floor=compact_word_floor)
        else:
            size, lines, fits = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                                          minimum_size=fit_floor, maximum_size=ceiling,
                                          curved=False, bands=None, keep_compounds=keep_compounds,
                                          bold_extra=bold_extra, compact_word_floor=compact_word_floor)
            if not fits and fit_floor > readable:
                size, lines, fits = _fit_text(draw, text, fbw, fbh, font_path_str, stroke_w=stroke_w,
                                              minimum_size=readable, maximum_size=fit_floor,
                                              curved=False, bands=None, keep_compounds=keep_compounds,
                                              bold_extra=bold_extra, compact_word_floor=compact_word_floor)
        return size, lines, fits, bands, anchor_y, padded, ceiling, fit_floor

    size, lines, fits_readably, bands, anchor_y, padded, ceiling, floor = search(x1, y1, x2, y2)
    if not fits_readably and opaque_caption and RENDER_SAFE_CAPTION_EXPANSION:
        grow_x = int(round(raw_w * RENDER_SAFE_CAPTION_EXPANSION_RATIO))
        grow_y = int(round(raw_h * RENDER_SAFE_CAPTION_EXPANSION_RATIO))
        image_w, image_h = image_size
        gx1, gy1 = max(0, x1 - grow_x), max(0, y1 - grow_y)
        gx2, gy2 = min(image_w, x2 + grow_x), min(image_h, y2 + grow_y)
        gx1, gy1, gx2, gy2 = clamp_growth(gx1, gy1, gx2, gy2)
        gsize, glines, gfits, gbands, ganchor, gpadded, gceiling, gfloor = search(gx1, gy1, gx2, gy2)
        if gfits:
            size, lines, fits_readably, bands, anchor_y, padded, ceiling, floor = \
                gsize, glines, gfits, gbands, ganchor, gpadded, gceiling, gfloor
            x1, y1, x2, y2 = gx1, gy1, gx2, gy2
            raw_w, raw_h = x2 - x1, y2 - y1
            pad = max(2, min(padding, int(min(raw_w, raw_h) * RENDER_PADDING_RATIO_MAX)))
            box_w, box_h = raw_w - pad * 2, raw_h - pad * 2
    if not fits_readably:
        if use_mask and mask is not None:
            rx1, ry1, rx2, ry2 = mask_inscribed_rect(mask)
        else:
            rx1, ry1, rx2, ry2 = x1, y1, x2, y2
        rw, rh = rx2 - rx1, ry2 - ry1
        rpad = max(2, min(padding, int(min(rw, rh) * RENDER_PADDING_RATIO_MAX)))
        rbw, rbh = rw - rpad * 2, rh - rpad * 2
        if rbw > 0 and rbh > 0:
            bold_extra = int(bool(bold))
            ok, flines = _fits(draw, text, rbw, rbh, font_path_str, floor, stroke_w,
                               curved=False, bands=None, keep_compounds=keep_compounds, bold_extra=bold_extra)
            rsize = floor
            if not ok and floor > readable:
                rsize, flines, ok = _fit_text(
                    draw, text, rbw, rbh, font_path_str, stroke_w=stroke_w,
                    minimum_size=readable, maximum_size=floor, curved=False, bands=None,
                    keep_compounds=keep_compounds, bold_extra=bold_extra)
            if ok:
                size, lines = rsize, flines
                fits_readably = True
                x1, y1, x2, y2 = rx1, ry1, rx2, ry2
                bands, anchor_y = None, None
                padded = (rx1 + rpad, ry1 + rpad, rx2 - rpad, ry2 - rpad)
                raw_w, raw_h = x2 - x1, y2 - y1
                pad = rpad
                box_w, box_h = rbw, rbh
                fallbacks.append("outline_fit_failed_floor_rect")
    block_top = None
    if fits_readably and lines and bands is not None:
        font_c = get_font_object(font_path_str, size)
        line_height_c = _calc_line_height(draw, font_c, stroke_w=stroke_w)
        total_c = line_height_c * len(lines)
        if total_c <= box_h:
            top_c = _anchored_top(box_h, total_c, anchor_y)
            centres = _band_line_centres(box_w, box_h, len(lines), line_height_c, bands, top=top_c)
            spans = _band_line_spans(box_w, box_h, len(lines), line_height_c, bands, top=top_c)
            if centres is not None and spans is not None:
                if centres_out is not None:
                    centres_out.extend(centres)
                if spans_out is not None:
                    spans_out.extend(spans)
                block_top = y1 + pad + top_c
    if stats_out is not None:
        share_ok = True
        if source_match and not enlarge:
            share_ok = size >= int(SOURCE_FLOOR_RATIO * source_match)
        stats_out.update({
            "frame": frame,
            "frame_source": frame_source,
            "below_readable_floor": not fits_readably,
            "readable_floor_px": readable,
            "bands_used": bands is not None,
            "lobe": "mask" if use_mask and bands is not None else None,
            "fallbacks": list(fallbacks),
            "stages_skipped": [],
            "band_narrowing": {},
            "cap_ceiling": ceiling,
            "cap_relaxed": False,
            "size_ceiling_px": int(size_ceiling_px) if isinstance(size_ceiling_px, (int, float)) and size_ceiling_px > 0 else None,
            "share_ok": share_ok,
            "below_floor_ratio": False,
            "mask_source": mask_source,
            "floor_px": floor,
            "block_top": block_top,
        })
    return size, lines, fits_readably, (x1, y1, x2, y2)
