"""Text composition coordinator: multi-chamber & general bubble layout."""
from __future__ import annotations

import math
import unicodedata
from functools import lru_cache

import cv2
import numpy as np
from PIL import ImageDraw

from app.render.composition_anchored import _compose_anchored
from app.render.composition_geometry import (
    DRIFT_CAP_FRACTION,
    DRIFT_CAP_MAX_PX,
    DRIFT_CAP_MIN_PX,
    SEARCH_OFFSET_FRACTION,
    SEARCH_OFFSET_MAX_PX,
    Composition,
    _BREAK_BEFORE,
    _UNSPACED,
    _VI_FORWARD_WORDS,
    _break_costs,
    _drift_cap_px,
    _edge_distances,
    _exclude_art,
    _ink_rows,
    _interior,
    _line_spans,
    _place_ink_rows,
    _search_offset_px,
    _source_chamber,
    _track_tops,
    _word_spans,
)
from app.render.font_metrics import get_font_object
from app.render.text_fitting import DEFAULT_BODY_FONT_SIZE, REFERENCE_PAGE_WIDTH


def _chamber_segments(text, chambers):
    """Split dialogue across lobes, preferring authored paragraph breaks."""
    paragraphs = [" ".join(p.split()) for p in text.splitlines() if p.strip()]
    if not paragraphs:
        return []
    areas = []
    for chamber in chambers:
        bbox = tuple(int(v) for v in chamber["bbox"])
        areas.append(max(1, int(_interior(bbox, chamber, False).sum())))
    shares = [area / sum(areas) for area in areas]

    if len(paragraphs) >= 2:
        # Group contiguous paragraphs by cumulative character share so a
        # two-paragraph double bubble keeps one paragraph per lobe.
        total = sum(len(p) for p in paragraphs)
        segments, start, cumulative = [], 0, 0.0
        for index, share in enumerate(shares):
            cumulative += share
            if index == len(shares) - 1:
                end = len(paragraphs)
            else:
                end = start + 1
                while end < len(paragraphs) - (len(shares) - index - 1):
                    before = sum(len(p) for p in paragraphs[:end]) / total
                    after = sum(len(p) for p in paragraphs[:end + 1]) / total
                    if abs(after - cumulative) >= abs(before - cumulative):
                        break
                    end += 1
            segments.append("\n".join(paragraphs[start:end]))
            start = end
        return segments

    words = paragraphs[0].split()
    if len(words) < len(chambers):
        return []
    segments, start, cumulative = [], 0, 0.0
    for index, share in enumerate(shares):
        cumulative += share
        if index == len(shares) - 1:
            end = len(words)
        else:
            target = cumulative * len(words)
            candidates = range(start + 1, len(words) - (len(shares) - index - 1) + 1)
            end = min(candidates,
                      key=lambda i: (abs(i - target)
                                     - (0.75 if words[i - 1].endswith((".", "!", "?", "…", ",", ";", ":")) else 0)))
        segments.append(" ".join(words[start:end]))
        start = end
    return segments


def _compose_chambers(image, text, frame, font_path, *, preferred, floor, stroke, bold,
                      glow, mask, reserved_boxes, verified_balloon, safe_surface,
                      anchor=None):
    """Letter each lobe separately; never centre on the union/Kiuyha box.

    The previous mask-interior path used one weighted anchor for the whole
    union mask, so every line was pulled toward the waist/Kiuyha centre and
    authored paragraphs stuck together across the neck (Asura ch4 p60).

    Short dialogue (<8 words) used to fall through that same union path:
    two authored paragraphs glued into one lobe with the other empty, and
    a source box spanning both lobes dragged the block to the waist.
    Short text now either splits by authored paragraph or letters whole
    inside the single lobe the source anchor/seed points at. If a lobe
    cannot take its segment (reserved/collided ink, narrow lobe), the
    split is redistributed, then the whole dialogue falls back to one
    lobe -- never a failed plan that drops back to the union anchor.
    """
    try:
        from app.render.balloon_layout import balloon_chambers
        chambers = balloon_chambers(mask)
    except Exception:
        return None
    if len(chambers) < 2:
        return None
    # Guard against junk multi-chamber masks (SFX/credit/empty regions in
    # the Asura scan): only a substantial, balanced, offset double lobe
    # is lettered per chamber.
    areas = []
    for chamber in chambers:
        bbox = tuple(int(v) for v in chamber["bbox"])
        areas.append(max(1, int(_interior(bbox, chamber, False).sum())))
    if min(areas) / sum(areas) < 0.25:
        return None
    centres = [((c["bbox"][0] + c["bbox"][2]) / 2, (c["bbox"][1] + c["bbox"][3]) / 2)
               for c in chambers]
    if max(abs(a[0] - b[0]) + abs(a[1] - b[1])
           for a in centres for b in centres) < 80:
        return None

    top = max(int(floor), int(preferred))
    bottom = max(1, int(floor))

    def in_chamber(segment, chamber, size):
        bbox = tuple(int(v) for v in chamber["bbox"])
        plan = compose_text(
            image, segment, bbox, font_path, preferred=size, floor=size,
            stroke=stroke, bold=bold, glow=glow, mask=chamber, anchor=None,
            reserved_boxes=reserved_boxes, verified_balloon=verified_balloon,
            safe_surface=safe_surface, _split_chambers=False)
        return plan if plan is not None and plan.size >= size else None

    def try_split(segments):
        step = max(1, (top - bottom) // 16)
        for size in dict.fromkeys((*range(top, bottom - 1, -step), bottom)):
            plans = [in_chamber(segment, chamber, size)
                     for segment, chamber in zip(segments, chambers)]
            if all(plans):
                lines = tuple(line for plan in plans for line in plan.lines)
                return Composition(size, lines, sum(p.score for p in plans),
                                   min(p.clearance for p in plans), top)
        return None

    def lobe_order():
        """Chambers by source evidence: anchor overlap, seed, then area."""
        scored = []
        for index, chamber in enumerate(chambers):
            bbox = tuple(int(v) for v in chamber["bbox"])
            overlap = 0
            if anchor is not None:
                overlap = (max(0, min(bbox[2], anchor[2]) - max(bbox[0], anchor[0]))
                           * max(0, min(bbox[3], anchor[3]) - max(bbox[1], anchor[1])))
            seed_in = (bbox[0] <= mask.get("cx", -1) < bbox[2]
                       and bbox[1] <= mask.get("cy", -1) < bbox[3])
            scored.append((-overlap, not seed_in, -areas[index], index))
        return [chambers[item[3]] for item in sorted(scored)]

    def whole_in_one_lobe():
        for chamber in lobe_order():
            plan = compose_text(
                image, text, tuple(int(v) for v in chamber["bbox"]), font_path,
                preferred=top, floor=bottom, stroke=stroke, bold=bold,
                glow=glow, mask=chamber, anchor=None,
                reserved_boxes=reserved_boxes, verified_balloon=verified_balloon,
                safe_surface=safe_surface, _split_chambers=False)
            if plan is not None:
                return Composition(plan.size, plan.lines, plan.score,
                                   plan.clearance, top)
        return None

    paragraphs = [p for p in text.splitlines() if p.strip()]
    words = text.split()
    if len(words) < 8 and len(paragraphs) < 2:
        # Short single utterance: one lobe, chosen by source evidence,
        # not split across the neck and not centred on the union.
        return whole_in_one_lobe()

    segments = _chamber_segments(text, chambers)
    if len(segments) == len(chambers) and all(segments):
        plan = try_split(segments)
        if plan is not None:
            return plan
        # Per-lobe fallback: one lobe could not take its share at the
        # readable floor (collided/reserved ink, narrow lobe). Shift the
        # word boundary across both lobes before giving up the split.
        if len(chambers) == 2 and len(paragraphs) < 2 and len(words) >= 2:
            base = len(segments[0].split())
            for cut in sorted(range(1, len(words)), key=lambda i: abs(i - base)):
                if cut == base:
                    continue
                plan = try_split([" ".join(words[:cut]), " ".join(words[cut:])])
                if plan is not None:
                    return plan
    # Last per-lobe resort: every word in one lobe at >= floor, rather
    # than a failed plan falling back to the union/Kiuyha anchor.
    return whole_in_one_lobe()


def compose_text(image, text, frame, font_path, *, preferred, floor, stroke, bold,
                 glow=0, mask=None, ellipse=False, anchor=None, reserved_boxes=(),
                 verified_balloon=False, preserve_paragraph_shape=False, safe_surface=None,
                 exclude_box_art=False, frame_anchored=False, anchor_center=None,
                 wrap_width=None, _split_chambers=True) -> Composition | None:
    x1, y1, x2, y2 = frame
    w, h = x2 - x1, y2 - y1
    if min(w, h) < 8:
        return None
    text = unicodedata.normalize("NFC", str(text))
    if frame_anchored:
        return _compose_anchored(image, text, frame, font_path, preferred=preferred, floor=floor,
                                 stroke=stroke, bold=bold, glow=glow, anchor_center=anchor_center,
                                 wrap_width=wrap_width, verified_balloon=verified_balloon,
                                 mask=mask, ellipse=ellipse)
    if _split_chambers and mask is not None:
        chamber_plan = _compose_chambers(
            image, text, frame, font_path, preferred=preferred, floor=floor,
            stroke=stroke, bold=bold, glow=glow, mask=mask,
            reserved_boxes=reserved_boxes, verified_balloon=verified_balloon,
            safe_surface=safe_surface, anchor=anchor)
        if chamber_plan is not None:
            return chamber_plan
    text, words, ends = _word_spans(text)
    if not words or len(words) > 350:
        return None
    break_cost = _break_costs(text, words, ends, balloon=verified_balloon)
    inside = _interior(frame, mask, ellipse)
    distance = _edge_distances(inside)
    gap = max(2, round(0.065 * min(w, h)))
    safe = distance > gap
    if safe_surface is not None:
        (sx0, sy0, sx1, sy1), surface = safe_surface
        clipped = np.zeros(safe.shape, dtype=bool)
        ax0, ay0, ax1, ay1 = max(x1,sx0), max(y1,sy0), min(x2,sx1), min(y2,sy1)
        if ax0 < ax1 and ay0 < ay1:
            clipped[ay0-y1:ay1-y1, ax0-x1:ax1-x1] = surface[ay0-sy0:ay1-sy0, ax0-sx0:ax1-sx0]
        safe &= clipped
    if mask is not None:
        seed = (int(mask.get("cx", x1)), int(mask.get("cy", y1)))
        safe = _source_chamber(safe, frame, anchor, seed)
    rows, cols = np.nonzero(safe)
    if not rows.size:
        return None
    weight = (distance[rows, cols] - gap) ** 2
    anchor_x = float(np.average(cols, weights=weight))
    anchor_y = float(np.average(rows, weights=weight))
    if anchor is not None:
        ax1, ay1, ax2, ay2 = anchor
        anchor_area = max(1, (ax2 - ax1) * (ay2 - ay1))
        safe_area = int(rows.size)
        if safe_area > 1.8 * anchor_area:
            acx = max(0.0, min(float(w - 1), (ax1 + ax2) / 2.0 - x1))
            acy = max(0.0, min(float(h - 1), (ay1 + ay2) / 2.0 - y1))
            max_pull = 0.25 if (verified_balloon and mask is not None) else 0.75
            blend = min(max_pull, 1.0 - (1.8 * anchor_area / safe_area))
            cand_x = anchor_x * (1.0 - blend) + acx * blend
            cand_y = anchor_y * (1.0 - blend) + acy * blend
            best_idx = int(np.argmin((cols - cand_x) ** 2 + (rows - cand_y) ** 2))
            anchor_x = float(cols[best_idx])
            anchor_y = float(rows[best_idx])
    art_excluded = False
    if mask is not None or exclude_box_art:
        art_excluded = _exclude_art(safe, inside, image, frame, gap)
    has_reserved = False
    for ox1, oy1, ox2, oy2 in reserved_boxes:
        left, right = max(0, ox1 - x1), min(w, ox2 - x1)
        top, bottom = max(0, oy1 - y1), min(h, oy2 - y1)
        if left < right and top < bottom:
            safe[top:bottom, left:right] = False
            has_reserved = True
    rows, cols = np.nonzero(safe)
    if not rows.size:
        return None
    if art_excluded or has_reserved:
        ay_i = max(0, min(h - 1, int(round(anchor_y))))
        ax_i = max(0, min(w - 1, int(round(anchor_x))))
        if art_excluded or not safe[ay_i, ax_i]:
            weight = np.maximum(1.0, (distance[rows, cols] - gap) ** 2)
            anchor_x = float(np.average(cols, weights=weight))
            anchor_y = float(np.average(rows, weights=weight))
    row_widths = safe.sum(axis=1)
    runs = None
    if verified_balloon:
        breaks = np.where(safe, w, np.arange(w, dtype=np.int32))
        runs = np.minimum.accumulate(breaks[:, ::-1], axis=1)[:, ::-1]
    maximum_width = int(cols.max() - cols.min() + 1)
    min_y, max_y = int(rows.min()), int(rows.max()) + 1
    maximum_height = max_y - min_y
    paragraph_count = len(set(ends))
    compact = (mask is not None or ellipse) and len(words) >= 4 and paragraph_count == 1
    x_scale, y_scale = max(1, w), max(1, h)
    # Measure the stroke and glow inside the same clearance as the ink.
    edge = stroke + glow
    draw = ImageDraw.Draw(image)
    preferred = max(floor, preferred)
    ceiling = min(preferred, int(maximum_height * 1.45))
    sizes = {max(floor, round(ceiling * f)) for f in
             (1, .97, .94, .90, .85, .79, .72, .64, .56, .48, .40, .33, .26, .20, .14, 0)}
    one_line = False
    if verified_balloon and w >= h and paragraph_count == 1 and len(words) <= 5:
        body_size = DEFAULT_BODY_FONT_SIZE * max(1.0, image.width / REFERENCE_PAGE_WIDTH)
        probe_size = max(floor, round(min(0.76 * preferred, body_size)))
        font = get_font_object(font_path, probe_size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font, stroke_width=edge)
        line_height = max(1, bottom + int(bold) - top)
        centre = round(anchor_y - line_height / 2)
        span = _line_spans(safe, centre, 1, line_height, 1, anchor_x)
        width = right - left + int(bold)
        one_line = bool(span and any(b - a >= width for a, b in span[0]))
        if not one_line and 0 < width <= maximum_width:
            profile = _ink_rows(text, font, left, width, top, line_height, edge, bold)
            one_line = _place_ink_rows(runs, profile, centre, width, anchor_x) is not None
        if one_line:
            sizes.add(probe_size)
    best = None
    transitions = 0
    transition_limit = 180_000

    for size in sorted(sizes, reverse=True):
        size_cost = 1.15 * math.log(preferred / size) ** 2
        if best is not None and size_cost >= best.score:
            break
        font = get_font_object(font_path, size)
        _, asc, _, desc = draw.textbbox((0, 0), text.replace("\n", " "), font=font, stroke_width=edge)
        ink_height = max(1, desc - asc + int(bold))
        step = max(round(size * 1.02), ink_height + max(2, round(size * 0.12)))
        max_lines = min(len(words), 1 + (maximum_height - ink_height) // step)
        if paragraph_count > max_lines:
            continue
        window_widths = np.lib.stride_tricks.sliding_window_view(row_widths, ink_height).min(axis=1)

        @lru_cache(maxsize=None)
        def measure(start, end):
            line = text[words[start][0]:words[end - 1][1]]
            left, top, right, bottom = draw.textbbox((0, 0), line, font=font, stroke_width=edge)
            return line, left, right + int(bold) - left, top, bottom + int(bold) - top

        @lru_cache(maxsize=None)
        def ink_spans(y, height):
            spans = _line_spans(safe, y, 1, max(1, height), 1, anchor_x)
            return spans[0] if spans else ()

        @lru_cache(maxsize=256)
        def ink_profile(start, end):
            line, bearing, width, top, height = measure(start, end)
            return _ink_rows(line, font, bearing, width, top, height, edge, bold)

        @lru_cache(maxsize=1024)
        def place_profile(start, end, y, width):
            return _place_ink_rows(runs, ink_profile(start, end), y, width, anchor_x)

        paragraph_widths = dict(zip(dict.fromkeys(ends),
                                    (draw.textlength(line, font=font) for line in text.splitlines())))
        natural_width = sum(paragraph_widths.values())
        if preserve_paragraph_shape and paragraph_count > 1:
            paragraph_targets = {end: width / max(1, math.ceil(width / (.9 * maximum_width)))
                                 for end, width in paragraph_widths.items()}
        else:
            paragraph_targets = {}
        min_lines = max(paragraph_count, math.ceil(natural_width / (maximum_width + size * .5)))
        for n in range(min_lines, min(max_lines, min_lines + 7) + 1):
            if n > min_lines + 3 and best is not None:
                break
            mean_width = natural_width / n
            block_height = (n - 1) * step + ink_height
            reference = round(anchor_y - block_height / 2)
            shift = max(2, round(min(w, h) * .095))
            tops = _track_tops(reference, min_y, max_y - block_height, ink_height, step, n,
                               window_widths, shift, has_blockers=has_reserved or art_excluded)
            for top in tops:
                spans = [()] * n if verified_balloon else _line_spans(safe, top, n, ink_height, step, anchor_x)
                if not spans:
                    continue
                vertical_cost = 3 * ((top + block_height / 2 - anchor_y) / y_scale) ** 2
                base_score = size_cost + vertical_cost + .015 * (n - 1)
                if best is not None and base_score >= best.score:
                    continue
                # Retain the best partial layout for each word boundary.
                states = {0: (0., ())}
                for i, intervals in enumerate(spans):
                    next_states = {}
                    remaining = n - i - 1
                    limit = maximum_width if verified_balloon else max(b - a for a, b in intervals)
                    baseline = top + i * step - asc
                    target = mean_width * (1 + .12 * math.cos((i - (n - 1) / 2) * math.pi / max(1, n - 1)))
                    for start, (cost, placed) in states.items():
                        if start == len(words):
                            continue
                        stop = min(ends[start], len(words) - remaining)
                        for end in range(start + 1 if remaining else len(words), stop + 1):
                            transitions += 1
                            if transitions > transition_limit:
                                return best
                            line, bearing, width, ink_top, ink_h = measure(start, end)
                            if width > limit:
                                break
                            choices = ink_spans(baseline + ink_top, ink_h) if verified_balloon else intervals
                            span = min(((a, b) for a, b in choices if b - a >= width),
                                       key=lambda ab: max(ab[0] + width / 2 - anchor_x,
                                                          anchor_x - ab[1] + width / 2, 0), default=None)
                            left = None
                            if span is not None:
                                a, b = span
                                left = round(min(max(anchor_x - width / 2, a), b - width))
                            if (runs is not None and width > 0 and ink_h > 0
                                    and (left is None or abs(left + width / 2 - anchor_x) > gap)):
                                shaped = place_profile(start, end, baseline + ink_top, width)
                                if shaped is not None:
                                    left = shaped
                            if left is None:
                                continue
                            drift = (left + width / 2 - anchor_x) / x_scale
                            line_target = paragraph_targets.get(ends[start], target)
                            line_scale = paragraph_targets.get(ends[start], mean_width)
                            ragged = (width - line_target) / max(size, line_scale)
                            widow_limit = .8 if mask is not None and len(words) <= 6 else .58
                            widow = remaining == 0 and n > 1 and end == start + 1 and width < widow_limit * mean_width
                            wide = 2 * max(0, width / maximum_width - .76) ** 2 if compact else 0
                            value = cost + (.60 * ragged**2 + 7 * drift**2 + .24 * widow + wide
                                            + break_cost.get(end, 0)) / n
                            if end not in next_states or value < next_states[end][0]:
                                next_states[end] = (value, placed + ((x1 + left - bearing, y1 + baseline, line),))
                    states = next_states
                    if not states:
                        break
                if len(words) in states:
                    cost, lines = states[len(words)]
                    total = base_score + cost
                    if best is None or total < best.score:
                        best = Composition(size, lines, total, gap, preferred)
    return best

