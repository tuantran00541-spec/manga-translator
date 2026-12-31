"""Anchored text composition around a detector/source letter anchor."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from app.render.composition_geometry import (
    Composition,
    _break_costs,
    _drift_cap_px,
    _exclude_art,
    _ink_rows,
    _interior,
    _line_spans,
    _place_ink_rows,
    _search_offset_px,
    _word_spans,
)
from app.render.font_metrics import get_font_object
from app.render.text_fitting import DEFAULT_BODY_FONT_SIZE, REFERENCE_PAGE_WIDTH


def _compose_anchored(image, text, frame, font_path, *, preferred, floor, stroke, bold,
                      glow, anchor_center, wrap_width, verified_balloon,
                      mask=None, ellipse=False):
    """Shrink the frame-derived size to fit the Kiuyha frame, returning None when unletterable.

    When a bubble mask/ellipse is known the fit test is against the
    interior shape, not its bounding rectangle: a tall oval's bbox is
    wide at every height, so rectangle fitting lettered size-40 text
    across the narrow bottom of the Mieruko ch2 p9 bubble and spilled
    ink outside the outline while reporting guard=clear.
    """

    x1, y1, x2, y2 = frame
    floor_size = max(int(floor), 1)
    top_size = max(floor_size, int(preferred), 1)
    normalized, words, ends = _word_spans(text)
    if not words or len(words) > 350:
        return None
    draw = ImageDraw.Draw(image)
    edge = stroke + glow
    bold_extra = int(bold)
    target_w = max(1, int(wrap_width if wrap_width else (x2 - x1)))
    break_cost = _break_costs(normalized, words, ends, balloon=verified_balloon)
    page_w, page_h = image.size

    def layout(size):
        font = get_font_object(font_path, size)

        @lru_cache(maxsize=None)
        def metric(start, end):
            line = normalized[words[start][0]:words[end - 1][1]]
            left, top, right, bottom = draw.textbbox((0, 0), line, font=font, stroke_width=edge)
            return line, left, top, right + bold_extra, bottom + bold_extra

        line_pairs = []
        start = 0
        while start < len(words):
            para_end = ends[start]
            costs = {start: 0.0}
            previous = {}
            for i in range(start, para_end):
                if i not in costs:
                    continue
                base = costs[i]
                for j in range(i + 1, para_end + 1):
                    _line, left, _top, right, _bottom = metric(i, j)
                    width = right - left
                    if width > target_w and j > i + 1:
                        break
                    ragged = max(0, target_w - width) / max(1, size)
                    over = max(0, width - target_w) / max(1, size)
                    value = base + ragged ** 2 + 8.0 * over ** 2 + break_cost.get(j, 0.0)
                    if j not in costs or value < costs[j]:
                        costs[j] = value
                        previous[j] = i
                    if width > target_w:
                        break
            if para_end not in previous:
                return None
            seq = []
            j = para_end
            while j > start:
                i = previous[j]
                seq.append((i, j))
                j = i
            seq.reverse()
            line_pairs.extend(seq)
            start = para_end

        _, asc, _, desc = draw.textbbox((0, 0), normalized.replace("\n", " "), font=font,
                                        stroke_width=edge)
        ink_height = max(1, desc - asc + bold_extra)
        step = max(round(size * 1.02), ink_height + max(2, round(size * 0.12)))
        shadow = 1 if bold_extra else 0

        def raster_ink(line):
            left, top, right, bottom = draw.textbbox((0, 0), line, font=font, stroke_width=edge)
            pad = max(4, int(edge) + bold_extra + 4)
            tile = Image.new("L", (max(1, int(right - left) + 2 * pad),
                                    max(1, int(bottom - top) + 2 * pad)), 0)
            tile_draw = ImageDraw.Draw(tile)
            ox, oy = int(round(pad - left)), int(round(pad - top))
            for dy in range(1 + shadow):
                for dx in range(1 + shadow):
                    tile_draw.text((ox + dx, oy + dy), line, font=font, fill=255,
                                   stroke_width=edge)
            ink = np.asarray(tile) > 0
            ys, xs = np.nonzero(ink)
            if not xs.size:
                return left, top, right, bottom, None
            return (int(xs.min()) - ox, int(ys.min()) - oy,
                    int(xs.max()) + 1 - ox, int(ys.max()) + 1 - oy,
                    ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

        rows = []
        for index, (first, last) in enumerate(line_pairs):
            line, _left, _top, _right, _bottom = metric(first, last)
            left, top, right, bottom, ink = raster_ink(line)
            rel_x = -(left + right) / 2.0
            rel_y = index * step
            rows.append([line, rel_x, rel_y, rel_x + left, rel_y + top,
                         rel_x + right, rel_y + bottom, ink])
        return rows

    def block(rows):
        return (min(row[3] for row in rows), max(row[5] for row in rows),
                min(row[4] for row in rows), max(row[6] for row in rows))

    ax_lim, ay_lim = ((float(anchor_center[0]), float(anchor_center[1]))
                      if anchor_center is not None else ((x1 + x2) / 2.0, (y1 + y2) / 2.0))
    # Use the full interior frame width/height instead of collapsing to
    # 2 * min(anchor - nearest_edge), which discarded half the bubble whenever
    # the source ink cluster or +40px display pad was slightly off-center (p024).
    fit_w = max(1.0, float(x2 - x1))
    fit_h = max(1.0, float(y2 - y1))

    safe = None
    centroid = None
    if mask is not None or ellipse:
        inside = _interior((x1, y1, x2, y2), mask, ellipse)
        if inside.any() and not inside.all():
            # Fit against the outline itself: eroding it shrank webtoon
            # dialogue below readable size (ant 50 -> 104 on the gate)
            # for clearance the frame inset already provides.
            safe = inside
            ys, xs = np.nonzero(inside)
            centroid = (x1 + float(xs.mean()), y1 + float(ys.mean()))

    def fits(rows):
        """Return the (dx, dy) placement when the block fits, else None."""
        fx1, fx2, fy1, fy2 = block(rows)
        if not (fx2 - fx1 <= fit_w and fy2 - fy1 <= fit_h
                and fx2 - fx1 <= page_w and fy2 - fy1 <= page_h):
            return None
        centres = [(ax_lim, ay_lim), ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                   (ax_lim, (y1 + y2) / 2.0), ((x1 + x2) / 2.0, ay_lim)]
        if centroid is not None:
            centres += [centroid, (centroid[0], ay_lim), (ax_lim, centroid[1])]
            # Search around anchor/centroid before shrinking: 7 fixed centres
            # missed placements that fit offset in asymmetric bubbles and
            # binary search then ant-shrank dialogue (gate 693 cap<.75 36).
            _off_x = _search_offset_px(x2 - x1)
            _off_y = _search_offset_px(y2 - y1)
            for fx in (-_off_x, _off_x):
                for fy in (-_off_y, _off_y):
                    centres.append((centroid[0] + fx, centroid[1] + fy))
                    centres.append((ax_lim + fx, ay_lim + fy))
        # Worst-12 trace (murim1 p101): a leaked bubble mask made the frame
        # far larger than the bubble; fits() then accepted the frame centre
        # in the white gutter 193px from the source-letter anchor instead
        # of shrinking/wrapping near the anchor, contained=true. Cap how
        # far a placement centre may drift from the anchor; beyond the
        # budget the size search shrinks instead of relocating dialogue.
        # The cap has an absolute ceiling: scaling it with the frame
        # diagonal let the leak itself grow the budget (and a 0.08-diag
        # cap made the +-0.09-diag corner candidates unreachable).
        _drift_cap = _drift_cap_px(x2 - x1, y2 - y1)
        for cx, cy in dict.fromkeys(centres):
            if ((cx - ax_lim) ** 2 + (cy - ay_lim) ** 2) ** 0.5 > _drift_cap:
                continue
            dx = cx - (fx1 + fx2) / 2.0
            dy = cy - (fy1 + fy2) / 2.0
            if safe is None:
                return dx, dy
            ok = True
            for row in rows:
                ink = row[7]
                if ink is None:
                    continue
                oy = int(round(dy + row[4])) - y1
                ox = int(round(dx + row[3])) - x1
                if oy < 0 or ox < 0 or oy + ink.shape[0] > safe.shape[0] \
                        or ox + ink.shape[1] > safe.shape[1] \
                        or not safe[oy:oy + ink.shape[0], ox:ox + ink.shape[1]][ink].all():
                    ok = False
                    break
            if ok:
                return dx, dy
        return None

    rows = layout(top_size)
    if rows is None:
        return None
    placed = fits(rows)
    if placed is None:
        # Shrink before spilling past the frame or cutting at the page edge.
        floor_rows = layout(floor_size) if floor_size != top_size else rows
        if floor_rows is None:
            return None
        f_min_x, f_max_x, f_min_y, f_max_y = block(floor_rows)
        # Height is the letterability test: a block taller than the page at
        # the floor loses most lines to clipping (I-R3).
        if f_max_y - f_min_y > page_h:
            return None
        floor_placed = fits(floor_rows)
        if floor_placed is not None:
            lo, hi = floor_size, top_size - 1
            best_size, best_rows, placed = floor_size, floor_rows, floor_placed
            while lo <= hi:
                mid = (lo + hi) // 2
                mid_rows = layout(mid)
                mid_placed = fits(mid_rows) if mid_rows is not None else None
                if mid_placed is not None:
                    best_size, best_rows, placed = mid, mid_rows, mid_placed
                    lo = mid + 1
                else:
                    hi = mid - 1
            # Feasibility is not monotone in size (line breaks change):
            # scan upward from the binary-search result for a larger fit.
            for cand in range(top_size - 1, best_size, -1):
                cand_rows = layout(cand)
                cand_placed = fits(cand_rows) if cand_rows is not None else None
                if cand_placed is not None:
                    best_size, best_rows, placed = cand, cand_rows, cand_placed
                    break
            size, rows = best_size, best_rows
        else:
            # If a single unbreakable token overflows fit_w horizontally, OR if
            # a verified bubble/spiky mask rejects the floor layout (e.g. wide
            # single-line floor overflowing spiky walls like p008/p024), return
            # None so text_renderer falls back to interior-aware multi-line fitting.
            if f_max_x - f_min_x > fit_w or safe is not None:
                return None
            size, rows = floor_size, floor_rows
            placed = None
    else:
        size = top_size
    min_x, max_x, min_y, max_y = block(rows)
    if placed is not None:
        dx, dy = placed
    else:
        dx = ax_lim - (min_x + max_x) / 2.0
        dy = ay_lim - (min_y + max_y) / 2.0
    if min_x + dx < 0:
        dx = -min_x
    elif max_x + dx > page_w:
        dx = page_w - max_x
    if min_y + dy < 0:
        dy = -min_y
    elif max_y + dy > page_h:
        dy = page_h - max_y
    lines = tuple((int(round(row[1] + dx)), int(round(row[2] + dy)), row[0]) for row in rows)
    gap = max(2, round(0.065 * min(max(1, x2 - x1), max(1, y2 - y1))))
    return Composition(size, lines, 0.0, gap, max(int(floor), int(preferred)), contained=placed is not None)

