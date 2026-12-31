"""Font size and wrapping auto-fit solver for text boxes."""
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

from app.render.text_effects import (
    ANCHOR_SHIFT_CAP,
    FRAME_MATCH_SLACK,
    _adapt_palette,
    _art_ink,
    _mask_frame_coherent,
    _parse_color_profile,
)
from app.render.text_rotate import (
    _horizontal_block_fits_frame,
    _normalize_render_angle,
    _rotated_virtual_frame,
    _vertical_safe_frame,
)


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

