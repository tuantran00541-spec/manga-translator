"""Clean, deterministic Kiuyha-box text renderer.

Render has exactly two responsibilities:
1. Take the Kiuyha anchor box (``letter_bounds`` / ``region``) for each
   translated text object.
2. Fit and draw the translated dialogue cleanly inside that box (font size,
   balanced wrapping, centered alignment, readable contrast) — never dropping
   translated dialogue via fragile layout/contrast/collision guards.
"""
from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.logging_config import logger
from app.render.balloon_layout import balloon_chambers
from app.render.font_catalog import is_zero_font_spec
from app.render.font_metrics import (
    _calc_line_height,
    _contrast,
    _luminance,
    auto_detect_text_color,
    drawable,
    get_font_object,
    get_font_path,
    measure_line_ink,
    parse_color,
)
from app.render.placement import user_position
from app.render.source_size import matching_font_px
from app.schemas import RenderRequest
from app.translation.vision import PLACEHOLDER_TRANSLATIONS, collapse_repeated_lines

from app.render._page_renderer_helpers import (
    style_get,
    _is_auto_style,
    _valid_region,
    _ink_mask,
    _mask_bbox,
    _render_diff,
    _candidate_footprint,
    _render_region_for_text_object,
    _reflow_dialogue,
    _object_translation,
    _default_color,
    letter_box,
    cleanup_tmp,
    render_boxes_legacy,
)

# Names re-exported for routers/tests.
__all__ = [
    "RenderRequest",
    "render_text_objects",
    "balloon_chambers",
    "style_get",
    "_ink_mask",
    "_mask_bbox",
    "_render_diff",
    "_candidate_footprint",
    "letter_box",
    "cleanup_tmp",
    "render_boxes_legacy",
]


def _measure_w(draw, text: str, font, *, stroke_w: int = 0, bold_extra: int = 0) -> float:
    if not text:
        return 0.0
    cache = getattr(font, "_mw_cache", None)
    key = (text, stroke_w, bool(bold_extra))
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return hit
    _x0, _y0, _x1, _y1, w, _h = measure_line_ink(draw, text, font, stroke_w=stroke_w, bold=bool(bold_extra))
    val = float(w)
    try:
        if cache is None:
            cache = {}
            setattr(font, "_mw_cache", cache)
        if len(cache) < 2048:
            cache[key] = val
    except (AttributeError, TypeError):
        pass
    return val


def _balanced_wrap(draw, words: list[str], font, box_w: int, *, stroke_w: int = 0, bold_extra: int = 0) -> list[str]:
    n = len(words)
    if n <= 1:
        return list(words)
    # Prefix-sum word widths (O(n) measurements instead of O(n^2) getbbox calls).
    word_w = [_measure_w(draw, w, font, stroke_w=stroke_w, bold_extra=bold_extra) for w in words]
    space_w = max(
        1.0,
        _measure_w(draw, "a b", font, stroke_w=stroke_w, bold_extra=bold_extra)
        - _measure_w(draw, "a", font, stroke_w=stroke_w, bold_extra=bold_extra)
        - _measure_w(draw, "b", font, stroke_w=stroke_w, bold_extra=bold_extra),
    )
    prefix = [0.0] * (n + 1)
    for k, ww in enumerate(word_w):
        prefix[k + 1] = prefix[k] + ww
    # DP: minimize squared slack so multi-line dialogue balances visually inside bubbles.
    dp = [(float("inf"), 0)] * (n + 1)
    dp[n] = (0.0, n)
    for i in range(n - 1, -1, -1):
        for j in range(i, n):
            w = (prefix[j + 1] - prefix[i]) + (j - i) * space_w
            if w > box_w and j > i:
                break
            slack = 0.0 if j == n - 1 else (box_w - min(w, box_w)) ** 2
            cost = slack + dp[j + 1][0]
            if cost < dp[i][0]:
                dp[i] = (cost, j + 1)
    out: list[str] = []
    idx = 0
    while idx < n:
        nxt = dp[idx][1]
        out.append(" ".join(words[idx:nxt]))
        idx = nxt
    return out


def _wrap_text(
    draw, text: str, font, box_w: int, *, balance: bool = False, join_lines: bool = False,
    keep_compounds: bool = False, stroke_w: int = 0, bold_extra: int = 0,
) -> list[str]:
    if join_lines:
        text = " ".join(text.split())
    all_wrapped: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        words = raw_line.split()
        if balance and all(_measure_w(draw, w, font, stroke_w=stroke_w, bold_extra=bold_extra) <= box_w for w in words):
            all_wrapped.extend(_balanced_wrap(draw, words, font, box_w, stroke_w=stroke_w, bold_extra=bold_extra))
            continue
        current = ""
        for word in words:
            if _measure_w(draw, word, font, stroke_w=stroke_w, bold_extra=bold_extra) > box_w:
                if current:
                    all_wrapped.append(current)
                    current = ""
                clusters: list[str] = []
                for ch in word:
                    if clusters and (unicodedata.category(ch).startswith("M") or ch == "\u200d" or clusters[-1].endswith("\u200d")):
                        clusters[-1] += ch
                    else:
                        clusters.append(ch)
                for ch in clusters:
                    cand = f"{current}{ch}"
                    if _measure_w(draw, cand, font, stroke_w=stroke_w, bold_extra=bold_extra) <= box_w or not current:
                        current = cand
                    else:
                        all_wrapped.append(current)
                        current = ch
            else:
                cand = f"{current} {word}".strip()
                if _measure_w(draw, cand, font, stroke_w=stroke_w, bold_extra=bold_extra) <= box_w or not current:
                    current = cand
                else:
                    all_wrapped.append(current)
                    current = word
        if current:
            all_wrapped.append(current)
    return all_wrapped


def _resolve_target_box(
    obj: dict,
    all_objects: list[dict],
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    """Resolve the Kiuyha anchor box for an object, partitioning overlapping siblings."""
    raw_reg = _render_region_for_text_object(obj)
    if not _valid_region(raw_reg):
        return None
    rx1 = max(0, min(img_w, int(raw_reg["x1"])))
    ry1 = max(0, min(img_h, int(raw_reg["y1"])))
    rx2 = max(0, min(img_w, int(raw_reg["x2"])))
    ry2 = max(0, min(img_h, int(raw_reg["y2"])))
    if rx2 <= rx1 or ry2 <= ry1:
        return None

    # User-dragged box is honored verbatim.
    if user_position(obj):
        return (rx1, ry1, rx2, ry2)

    oid = str(obj.get("id") or "")
    rw, rh = rx2 - rx1, ry2 - ry1

    # Partition vertically overlapping sibling dialogue boxes (double-bubbles)
    # so upper lobe never bleeds into lower lobe and vice versa.
    for sib in all_objects:
        if not isinstance(sib, dict) or str(sib.get("id") or "") == oid:
            continue
        if not str(sib.get("translation") or "").strip():
            continue
        sr = _render_region_for_text_object(sib)
        if not _valid_region(sr):
            continue
        sx1, sy1, sx2, sy2 = int(sr["x1"]), int(sr["y1"]), int(sr["x2"]), int(sr["y2"])
        sw = max(1, sx2 - sx1)
        h_ov = min(rx2, sx2) - max(rx1, sx1)
        if h_ov < 0.30 * min(rw, sw):
            continue
        # Current box is upper lobe spilling downward into lower sibling
        if ry1 < sy1 < ry2 <= sy2 + 40 and (ry2 - sy1) >= 40 and (sy1 - ry1) >= 80:
            # Prefer midpoint of overlap if lower sibling's letter_bounds is well below
            sib_lb = sib.get("letter_bounds")
            limit_y = int(sib_lb["y1"]) - 16 if _valid_region(sib_lb) and int(sib_lb["y1"]) > sy1 else (sy1 + ry2) // 2
            limit_y = max(ry1 + 60, min(ry2, limit_y))
            ry2 = min(ry2, limit_y)
        # Current box is lower lobe spilling upward into upper sibling
        elif sy1 < ry1 < sy2 <= ry2 + 40 and (sy2 - ry1) >= 40 and (ry2 - sy2) >= 80:
            sib_lb = sib.get("letter_bounds")
            limit_y = int(sib_lb["y2"]) + 16 if _valid_region(sib_lb) and int(sib_lb["y2"]) < sy2 else (ry1 + sy2) // 2
            limit_y = min(ry2 - 60, max(ry1, limit_y))
            ry1 = max(ry1, limit_y)

    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 8 or rh < 8:
        return None

    # Use Kiuyha/CTD letter_bounds (actual source text position) when valid and
    # inside the partitioned region, expanded gently for Vietnamese line width
    # while staying safely inset from the bubble border.
    lb = obj.get("letter_bounds")
    container = str(obj.get("container") or "").lower()
    inset_x = max(8, min(32, int(rw * (0.14 if container in ("bubble", "spiky") else 0.08))))
    inset_y = max(8, min(28, int(rh * (0.12 if container in ("bubble", "spiky") else 0.08))))
    safe_x1 = rx1 + min(inset_x, max(0, (rw - 24) // 2))
    safe_y1 = ry1 + min(inset_y, max(0, (rh - 24) // 2))
    safe_x2 = rx2 - min(inset_x, max(0, (rw - 24) // 2))
    safe_y2 = ry2 - min(inset_y, max(0, (rh - 24) // 2))

    if _valid_region(lb):
        lx1 = max(safe_x1, min(safe_x2, int(lb["x1"])))
        ly1 = max(safe_y1, min(safe_y2, int(lb["y1"])))
        lx2 = max(safe_x1, min(safe_x2, int(lb["x2"])))
        ly2 = max(safe_y1, min(safe_y2, int(lb["y2"])))
        lw, lh = lx2 - lx1, ly2 - ly1
        if lw >= 24 and lh >= 16:
            # Give Vietnamese text modest breathing room around the original
            # English letter block while strictly staying inside safe_x/y.
            grow_x = min(20, max(6, int(lw * 0.08)))
            grow_y = min(20, max(6, int(lh * 0.10)))
            tx1 = max(safe_x1, lx1 - grow_x)
            ty1 = max(safe_y1, ly1 - grow_y)
            tx2 = min(safe_x2, lx2 + grow_x)
            ty2 = min(safe_y2, ly2 + grow_y)
            if tx2 - tx1 >= 24 and ty2 - ty1 >= 16:
                return (tx1, ty1, tx2, ty2)

    return (safe_x1, safe_y1, safe_x2, safe_y2)


def _resolve_colors_and_stroke(
    image: Image.Image,
    box: tuple[int, int, int, int],
    obj: dict,
    req_color,
    stored_color,
    req_stroke_w,
    req_stroke_c,
    bg_color: str,
) -> tuple[tuple[int, int, int], int, tuple[int, int, int]]:
    """Choose guaranteed-legible text color and stroke against the box background."""
    user_color_auto = _is_auto_style(req_color if req_color is not None else stored_color)
    raw_profile = obj.get("ocr_color_profile") if isinstance(obj.get("ocr_color_profile"), dict) else {}

    crop = image.crop(box).convert("RGB")
    arr = np.asarray(crop, dtype=np.float32)
    if arr.size:
        med_rgb = tuple(int(round(float(np.median(arr[:, :, c])))) for c in range(3))
        bg_gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        bg_std = float(np.std(bg_gray))
        bg_lum = float(np.median(bg_gray))
    else:
        med_rgb = (255, 255, 255)
        bg_std = 0.0
        bg_lum = 255.0

    if not user_color_auto:
        chosen = req_color if not _is_auto_style(req_color) else stored_color
        fill = parse_color(chosen, default=(12, 12, 12))
    else:
        default_hex = _default_color(obj, raw_profile)
        if default_hex:
            fill = parse_color(default_hex, default=(12, 12, 12))
        else:
            fill = auto_detect_text_color(image, box)
        # Guarantee readable contrast against actual background pixels.
        ref_bg = parse_color(bg_color, default=med_rgb) if bg_color and bg_color not in ("transparent", "none", "") else med_rgb
        if _contrast(fill, ref_bg) < 3.5:
            fill = (12, 12, 12) if bg_lum >= 128.0 else (250, 250, 250)

    # Stroke: clean 0px on uniform bubbles; crisp 3px contrasting outline on busy art.
    if not _is_auto_style(req_stroke_w):
        try:
            stroke_w = max(0, min(8, int(req_stroke_w)))
        except (TypeError, ValueError):
            stroke_w = 0
    else:
        stroke_w = 3 if bg_std >= 28.0 else 0

    if not _is_auto_style(req_stroke_c):
        stroke_c = parse_color(req_stroke_c, default=(255, 255, 255))
    else:
        fill_lum = _luminance(fill)
        stroke_c = (12, 12, 12) if fill_lum > 0.45 else (252, 252, 252)

    return fill, stroke_w, stroke_c


def _fit_text_in_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    box_w: int,
    box_h: int,
    font_path_str: str,
    *,
    requested_size,
    source_cap_px: float | None,
    img_w: int,
    stroke_w: int,
    is_bold: bool,
) -> tuple[int, list[str], int, bool]:
    """Binary-search the largest font size that fits text cleanly inside box_w x box_h.

    Returns ``(font_size, lines, line_height, overflowed)``.
    """
    explicit_size = None
    if isinstance(requested_size, (int, float)) and math.isfinite(requested_size) and requested_size > 0:
        explicit_size = int(round(requested_size))
    elif isinstance(requested_size, str) and requested_size.strip().isdigit():
        val = int(requested_size.strip())
        if val > 0:
            explicit_size = val

    def _measure(size: int) -> tuple[list[str], int, int, int]:
        font = get_font_object(font_path_str, size)
        lines = _wrap_text(
            draw, text, font, max(12, box_w),
            balance=True, stroke_w=stroke_w, bold_extra=int(is_bold),
        )
        if not lines:
            lines = [text]
        lh = _calc_line_height(draw, font, stroke_w=stroke_w)
        max_w = max(
            (measure_line_ink(draw, ln, font, stroke_w=stroke_w, bold=is_bold)[4] for ln in lines),
            default=0,
        )
        total_h = lh * len(lines)
        return lines, max_w, total_h, lh

    if explicit_size is not None:
        lines, max_w, total_h, lh = _measure(explicit_size)
        return explicit_size, lines, lh, bool(max_w > box_w or total_h > box_h)

    # Anchor maximum size to source_cap_px so font size stays consistent across
    # the chapter and never inflates short bubbles into black borders.
    if isinstance(source_cap_px, (int, float)) and math.isfinite(source_cap_px) and source_cap_px > 0:
        cap_font = matching_font_px(font_path_str, int(round(source_cap_px)))
        max_px = int(round(cap_font * 1.0))
    else:
        max_px = max(28, int(round(img_w * 0.055)))
    max_px = max(14, min(max_px, max(14, int(box_h * 0.85)), 96))
    min_px = min(12, max_px)

    lo, hi = min_px, max_px
    best_size = min_px
    best_lines, best_max_w, best_total_h, best_lh = _measure(min_px)

    while lo <= hi:
        mid = (lo + hi) // 2
        lines, max_w, total_h, lh = _measure(mid)
        if max_w <= box_w and total_h <= box_h:
            best_size, best_lines, best_max_w, best_total_h, best_lh = mid, lines, max_w, total_h, lh
            lo = mid + 1
        else:
            hi = mid - 1

    # If even min_px overflows a tiny box, shrink down to 8px so text still fits.
    if (best_max_w > box_w or best_total_h > box_h) and best_size > 8:
        for sz in range(best_size - 1, 7, -1):
            lines, max_w, total_h, lh = _measure(sz)
            best_size, best_lines, best_max_w, best_total_h, best_lh = sz, lines, max_w, total_h, lh
            if max_w <= box_w and total_h <= box_h:
                break

    overflowed = bool(best_max_w > box_w or best_total_h > box_h)
    return best_size, best_lines, best_lh, overflowed


def render_text_objects(
    image: Image.Image,
    req: RenderRequest,
    text_objects: list[dict],
    colors_dict: dict,
    fonts_dict: dict,
    font_sizes_dict: dict,
    bolds_dict: dict,
    stroke_w_dict: dict,
    stroke_c_dict: dict,
    bg_colors_dict: dict,
    radii_dict: dict,
    horizontal_aligns_dict: dict,
    vertical_aligns_dict: dict,
    core_y1: int | None = None,
    core_y2: int | None = None,
    verdicts: list | None = None,
    size_bands: dict | None = None,
    source_image_loader=None,
    protected_regions=(),
    source_boxes: dict | None = None,
    _priority: frozenset = frozenset(),
    patterned_bg_halo: bool = False,
    compact_word_floor: bool = False,
) -> int:
    """Render every translated text object directly inside its Kiuyha anchor box."""
    local_verdicts = verdicts if verdicts is not None else []
    rendered_count = 0
    img_w, img_h = image.size
    draw = ImageDraw.Draw(image)
    seen_keys: set[tuple] = set()

    def _order_key(obj: dict) -> tuple:
        r = _render_region_for_text_object(obj)
        try:
            return (int(r["y1"]), int(r["x1"]))
        except (KeyError, TypeError, ValueError):
            return (0, 0)

    objects = sorted(text_objects, key=_order_key)

    for obj in objects:
        if not isinstance(obj, dict):
            continue
        oid = str(obj.get("id") or "")
        translation = _object_translation(req, obj)
        if not translation or not translation.strip():
            continue
        if translation.strip().lower() in PLACEHOLDER_TRANSLATIONS:
            continue
        translation = collapse_repeated_lines(translation)

        target_box = _resolve_target_box(obj, objects, img_w, img_h)
        if target_box is None:
            local_verdicts.append({"id": oid, "guard": "invalid_geometry", "review": True})
            continue

        x1, y1, x2, y2 = target_box
        dup_key = (target_box, translation.strip())
        if dup_key in seen_keys:
            local_verdicts.append({"id": oid, "guard": "dedup_exact"})
            continue
        seen_keys.add(dup_key)

        box_w, box_h = max(1, x2 - x1), max(1, y2 - y1)
        obj_style = obj.get("style") or {}

        # Resolve font
        box_font = style_get(fonts_dict, oid, obj_style.get("font", "default")) or "default"
        font_path = get_font_path(str(box_font))
        if not is_zero_font_spec(font_path):
            font_path = Path(font_path)
        try:
            font_path, clean_text = drawable(font_path, translation.strip())
        except Exception as exc:
            logger.warning("Skipping undrawable text object {} ({!r}): {}", oid, translation[:40], exc)
            continue
        if not clean_text.strip():
            continue
        container = str(obj.get("container") or "").lower()
        if container in ("bubble", "spiky"):
            clean_text = _reflow_dialogue(clean_text)

        # Resolve style flags
        req_bold = style_get(bolds_dict, oid, obj_style.get("bold", False))
        is_bold = bool(req_bold)
        req_size = style_get(font_sizes_dict, oid, obj_style.get("fontSize", "auto"))
        req_color = style_get(colors_dict, oid)
        stored_color = obj_style.get("color", "auto")
        req_stroke_w = style_get(stroke_w_dict, oid, obj_style.get("strokeWidth", "auto"))
        req_stroke_c = style_get(stroke_c_dict, oid, obj_style.get("strokeColor", "auto"))
        bg_c = str(style_get(bg_colors_dict, oid, obj_style.get("bgColor", "transparent")) or "transparent")
        radius_raw = style_get(radii_dict, oid, obj_style.get("cornerRadius", 0))
        try:
            corner_radius = max(0, int(radius_raw or 0))
        except (TypeError, ValueError):
            corner_radius = 0
        h_align = str(style_get(horizontal_aligns_dict, oid, obj_style.get("horizontalAlign", "center")) or "center").lower()
        v_align = str(style_get(vertical_aligns_dict, oid, obj_style.get("verticalAlign", "middle")) or "middle").lower()

        fill, stroke_w, stroke_c = _resolve_colors_and_stroke(
            image, target_box, obj, req_color, stored_color, req_stroke_w, req_stroke_c, bg_c,
        )

        # Optional opaque background box
        if bg_c and bg_c.lower() not in ("transparent", "none", ""):
            bg_rgb = parse_color(bg_c, default=(255, 255, 255))
            if corner_radius > 0:
                draw.rounded_rectangle(target_box, radius=corner_radius, fill=bg_rgb)
            else:
                draw.rectangle(target_box, fill=bg_rgb)

        raw_cap = obj.get("source_cap_px")
        try:
            cap_px = float(raw_cap) if raw_cap is not None and math.isfinite(float(raw_cap)) and float(raw_cap) > 0 else None
        except (TypeError, ValueError):
            cap_px = None

        font_path_str = str(font_path)
        size, lines, lh, overflowed = _fit_text_in_box(
            draw,
            clean_text,
            box_w,
            box_h,
            font_path_str,
            requested_size=req_size,
            source_cap_px=cap_px,
            img_w=img_w,
            stroke_w=stroke_w,
            is_bold=is_bold,
        )
        explicit_req = (
            (isinstance(req_size, (int, float)) and math.isfinite(req_size) and req_size > 0)
            or (isinstance(req_size, str) and req_size.strip().isdigit() and int(req_size.strip()) > 0)
        )
        font = get_font_object(font_path_str, size)

        # Prevent ZeroFont thick stroke from clogging small glyphs
        from app.render.zero_font import ZeroFontFace
        if isinstance(font, ZeroFontFace) and stroke_w > 0:
            stroke_w = 0 if size < 28 else min(stroke_w, max(1, size // 18))

        try:
            rotation = float(obj.get("rotation") or 0.0)
        except (TypeError, ValueError):
            rotation = 0.0
        if not math.isfinite(rotation):
            rotation = 0.0

        total_h = lh * len(lines)
        offsets = ((0, 0), (1, 0)) if is_bold else ((0, 0),)

        if abs(rotation) >= 0.5:
            # Render onto a padded RGBA patch, rotate around box center, and composite.
            pad = max(16, int(max(box_w, box_h) * 0.35))
            pw, ph = box_w + 2 * pad, box_h + 2 * pad
            patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            pdraw = ImageDraw.Draw(patch)
            if v_align == "top":
                py0 = pad
            elif v_align == "bottom":
                py0 = pad + box_h - total_h
            else:
                py0 = pad + (box_h - total_h) // 2
            rgba_fill = (*fill, 255)
            rgba_stroke = (*stroke_c, 255) if stroke_w > 0 else None
            for idx, line in enumerate(lines):
                _bx0, _by0, _bx1, _by1, line_w, _line_h = measure_line_ink(
                    pdraw, line, font, stroke_w=stroke_w, bold=is_bold,
                )
                if h_align == "left":
                    px0 = pad
                elif h_align == "right":
                    px0 = pad + box_w - line_w
                else:
                    px0 = pad + (box_w - line_w) // 2
                cur_y = py0 + idx * lh
                for dx, dy in offsets:
                    pdraw.text(
                        (px0 + dx, cur_y + dy),
                        line,
                        font=font,
                        fill=rgba_fill,
                        stroke_width=stroke_w,
                        stroke_fill=rgba_stroke,
                    )
            rotated = patch.rotate(-rotation, resample=Image.Resampling.BICUBIC, expand=True)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            dest_x = cx - rotated.width // 2
            dest_y = cy - rotated.height // 2
            image.paste(rotated, (dest_x, dest_y), rotated)
        else:
            if v_align == "top":
                start_y = y1
            elif v_align == "bottom":
                start_y = y2 - total_h
            else:
                start_y = y1 + (box_h - total_h) // 2
            for idx, line in enumerate(lines):
                _bx0, _by0, _bx1, _by1, line_w, _line_h = measure_line_ink(
                    draw, line, font, stroke_w=stroke_w, bold=is_bold,
                )
                if h_align == "left":
                    start_x = x1
                elif h_align == "right":
                    start_x = x2 - line_w
                else:
                    start_x = x1 + (box_w - line_w) // 2
                cur_y = start_y + idx * lh
                for dx, dy in offsets:
                    draw.text(
                        (start_x + dx, cur_y + dy),
                        line,
                        font=font,
                        fill=fill,
                        stroke_width=stroke_w,
                        stroke_fill=stroke_c if stroke_w > 0 else None,
                    )

        rendered_count += 1
        if overflowed:
            verdict_guard = "balloon_overset"
            verdict_review = True
        elif size < 12 and not explicit_req:
            verdict_guard = "below_readable_floor"
            verdict_review = True
        else:
            verdict_guard = "clear"
            verdict_review = False
        verdict_entry: dict = {
            "id": oid,
            "guard": verdict_guard,
            "size": size,
            "lines": len(lines),
            "frame": target_box,
        }
        if verdict_review:
            verdict_entry["review"] = True
        local_verdicts.append(verdict_entry)

    return rendered_count
