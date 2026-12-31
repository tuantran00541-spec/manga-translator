"""Core text-in-box layout rasterizer (render_text_in_box)."""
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

from app.render.text_autofit import auto_fit
from app.render.text_effects import (
    ANCHOR_SHIFT_CAP,
    FRAME_MATCH_SLACK,
    _adapt_palette,
    _art_ink,
    _background_luminances,
    _composite_rgba,
    _draw_gradient_line,
    _draw_outer_glow,
    _gradient_rgb_array,
    _is_invisible_measured_fill,
    _local_contrast,
    _mask_frame_coherent,
    _parse_color_profile,
)
from app.render.text_rotate import (
    VERTICAL_ASPECT_MIN,
    _horizontal_block_fits_frame,
    _normalize_render_angle,
    _render_rotated_text_in_box,
    _render_vertical_rotated_text_in_box,
    _rotated_virtual_frame,
    _vertical_safe_frame,
)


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
        # Anchored text may slightly overhang a tight source rect, but MUST
        # still respect verified bubble interiors and reserved_boxes so it
        # never paints across spiky walls (p008/p024) or over neighbor text (p032).
        inside = np.ones(glyph.shape, dtype=bool)
        if verified_balloon and _mask is not None and _mask.get("kind") == "bubble":
            inside &= _interior(footprint_box, _mask, False).astype(bool)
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

