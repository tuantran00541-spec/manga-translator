from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.detector.bubble_mask import _mask_spans
from app.render.font_metrics import get_font_object
from app.render.text_fitting import DEFAULT_BODY_FONT_SIZE, REFERENCE_PAGE_WIDTH, _word_units


_UNSPACED = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af]")
_BREAK_BEFORE = frozenset("、。，；：！？）》」』】〕）…")
_VI_FORWARD_WORDS = frozenset({"bị", "bởi", "của", "đã", "đang", "để", "được", "ở", "sẽ", "từ", "về", "vì", "với"})

# Anchored placement search around the source-letter anchor: corner
# candidates offset by a frame fraction, but capped in pixels so a
# leaked (oversized) frame cannot move the search -- or the drift
# budget -- into the gutter. Invariant: an anchor corner candidate is
# always within the drift cap (corner magnitude <= SEARCH_OFFSET_FRACTION
# * diag <= DRIFT_CAP_FRACTION * diag, and <= sqrt(2)*64px < cap ceiling),
# so corner candidates are never dead on large bubbles.
SEARCH_OFFSET_FRACTION = 0.09
SEARCH_OFFSET_MAX_PX = 64.0
DRIFT_CAP_MIN_PX = 32.0
DRIFT_CAP_FRACTION = 0.10
DRIFT_CAP_MAX_PX = 96.0


def _search_offset_px(frame_length: float) -> float:
    return min(SEARCH_OFFSET_FRACTION * frame_length, SEARCH_OFFSET_MAX_PX)


def _drift_cap_px(frame_w: float, frame_h: float) -> float:
    diag = (frame_w ** 2 + frame_h ** 2) ** 0.5
    return max(DRIFT_CAP_MIN_PX, min(DRIFT_CAP_FRACTION * diag, DRIFT_CAP_MAX_PX))


@dataclass(frozen=True)
class Composition:
    size: int
    lines: tuple[tuple[int, int, str], ...]
    score: float
    clearance: int
    target: int
    contained: bool = True


def _word_spans(text: str) -> tuple[str, list[tuple[int, int]], list[int]]:
    spans, ends, paragraphs = [], [], []
    offset = 0
    for paragraph in text.splitlines():
        words = " ".join(paragraph.split())
        if not words:
            continue
        if _UNSPACED.search(words):
            starts = [match.start() for match in re.finditer(
                r"[\u2e80-\u9fff\uac00-\ud7af]|[^\s\u2e80-\u9fff\uac00-\ud7af]+", words
            ) if words[match.start()] not in _BREAK_BEFORE]
            if not starts or starts[0] != 0:
                starts.insert(0, 0)
            for first, last in zip(starts, starts[1:] + [len(words)]):
                spans.append((offset + first, offset + len(words[:last].rstrip())))
        else:
            spans.extend((offset + word.start(), offset + word.end())
                         for word in re.finditer(r"\S+", words))
        ends.extend([len(spans)] * (len(spans) - len(ends)))
        offset += len(words) + 1
        paragraphs.append(words)
    return "\n".join(paragraphs), spans, ends


def _break_costs(text, spans, ends, *, balloon=False):
    costs = {}
    start = 0
    while start < len(spans):
        end = ends[start]
        words = tuple(text[a:b] for a, b in spans[start:end])
        if not any(_UNSPACED.search(word) for word in words):
            offset = start
            for unit in _word_units(words):
                following = offset + len(unit.split())
                costs.update((i, .5) for i in range(offset + 1, following))
                offset = following
            for i, (left, right) in enumerate(zip(words, words[1:]), start + 1):
                right = right.rstrip(".,;:!?…")
                if left.istitle() and left.isalpha() and right.istitle() and right.isalpha():
                    costs[i] = .65
                if balloon and left.lstrip('"\'“‘(«—-').casefold() in _VI_FORWARD_WORDS:
                    costs[i] = .85
        start = end
    return costs


def _interior(frame, mask, ellipse):
    x1, y1, x2, y2 = frame
    w, h = x2 - x1, y2 - y1
    inside = np.ones((h, w), dtype=np.uint8)
    if mask is not None:
        inside.fill(0)
        if mask.get("kind") != "none" and isinstance(mask.get("rows"), list):
            for top, bottom, intervals in _mask_spans(mask, exact_rows=True):
                ya, yb = max(0, top-y1), min(h, bottom-y1)
                if ya >= yb:
                    continue
                for left, right in intervals:
                    a, b = max(0, left-x1), min(w, right-x1)
                    if a < b:
                        inside[ya:yb, a:b] = 1
    elif ellipse:
        inside.fill(0)
        cv2.ellipse(inside, (w // 2, h // 2), (max(1, w // 2 - 1), max(1, h // 2 - 1)),
                    0, 0, 360, 1, -1)
    return inside


def _edge_distances(inside):
    return cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]


def _exclude_art(safe, inside, image, frame, gap) -> bool:
    surface = image.crop(frame)
    gray = np.asarray(surface.convert("L"))
    occupied = inside != 0
    values = gray[occupied]
    if not values.size:
        return False
    if np.count_nonzero(values > 220) > 0.80 * values.size:
        foreign_ink = gray < 135
    elif np.count_nonzero(values < 42) > 0.80 * values.size:
        foreign_ink = gray > 122
    else:
        lab = cv2.cvtColor(np.asarray(surface.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
        deviation = np.linalg.norm(lab - np.median(lab[occupied], axis=0), axis=2)
        if np.mean(deviation[occupied] <= 16) < .8:
            return False
        foreign_ink = deviation > 32
    foreign_ink &= occupied
    if foreign_ink.any():
        count, flabels, fstats, _ = cv2.connectedComponentsWithStats(foreign_ink.astype(np.uint8), connectivity=8)
        min_art_area = max(16, int(0.002 * int(np.count_nonzero(occupied))))
        keep_ids = np.flatnonzero(fstats[1:, cv2.CC_STAT_AREA] >= min_art_area) + 1
        if keep_ids.size == 0:
            return False
        significant = np.isin(flabels, keep_ids)
        inside[significant] = 0
        safe &= _edge_distances(inside) > gap
        return True
    return False


def _line_spans(safe, top, n, height, step, anchor_x):
    if top < 0 or top + (n - 1) * step + height > safe.shape[0]:
        return ()
    spans = []
    for y in range(top, top + n * step, step):
        columns = safe[y:y + height].all(axis=0)
        edges = np.flatnonzero(np.diff(columns, prepend=False, append=False))
        if not edges.size:
            return ()
        spans.append(sorted(zip(edges[::2], edges[1::2]),
                            key=lambda ab: (max(ab[0] - anchor_x, anchor_x - ab[1], 0), ab[0] - ab[1])))
    return spans


def _ink_rows(line, font, bearing, width, top, height, edge, bold):
    """Measure the occupied span of each raster row, including the stroke and bold offsets."""
    bitmap = Image.new("L", (width, height))
    draw = ImageDraw.Draw(bitmap)
    for dy in range(1 + int(bold)):
        for dx in range(1 + int(bold)):
            draw.text((dx - bearing, dy - top), line, fill=255, font=font, stroke_width=edge)
    ink = np.asarray(bitmap) > 0
    rows = np.flatnonzero(ink.any(axis=1))
    active = ink[rows]
    return rows, active.argmax(axis=1), width - active[:, ::-1].argmax(axis=1)


def _place_ink_rows(runs, profile, top, width, anchor_x):
    """Intersect the allowed horizontal positions of all occupied rows at this baseline."""
    rows, lefts, rights = profile
    rows = rows + top
    if not rows.size or rows[0] < 0 or rows[-1] >= runs.shape[0]:
        return None
    origins = np.arange(runs.shape[1] - width + 1)
    ends = runs[rows[:, None], origins[None, :] + lefts[:, None]]
    fits = origins[(ends >= origins[None, :] + rights[:, None]).all(axis=0)]
    if fits.size:
        return int(fits[np.abs(fits + width / 2 - anchor_x).argmin()])
    return None


def _source_chamber(safe, frame, anchor, seed):
    x1, y1, x2, y2 = frame
    count, labels, stats, _ = cv2.connectedComponentsWithStats(safe.astype(np.uint8), connectivity=8)
    if count <= 2:
        return safe
    if anchor is not None:
        ax1, ay1, ax2, ay2 = anchor
        ink_area = labels[max(0, ay1 - y1):min(y2, ay2) - y1,
                          max(0, ax1 - x1):min(x2, ax2) - x1]
        if ink_area.size and ax2 > x1 and ay2 > y1 and ax1 < x2 and ay1 < y2:
            hits = np.bincount(ink_area.ravel(), minlength=count)[1:]
            total_hits = int(hits.sum())
            if total_hits > 0:
                significant = [i + 1 for i, h in enumerate(hits) if h >= 0.15 * total_hits]
                if len(significant) > 1:
                    return np.isin(labels, significant)
                return labels == int(hits.argmax()) + 1
    if seed is not None:
        sx, sy = seed
        if x1 <= sx < x2 and y1 <= sy < y2 and labels[sy - y1, sx - x1]:
            return labels == labels[sy - y1, sx - x1]
    return labels == int(stats[1:, cv2.CC_STAT_AREA].argmax()) + 1


def _track_tops(reference, minimum, maximum, height, step, lines, window_widths, shift, *, has_blockers):
    centred = [min(max(reference + offset, minimum), maximum)
               for offset in (0, -shift, shift, -2 * shift, 2 * shift)]
    yield from dict.fromkeys(centred)
    if not has_blockers:
        minimum, maximum = min(centred), max(centred)
    stride = max(2, height // 3, (maximum - minimum) // 48)
    starts = np.array([top for top in dict.fromkeys((*range(minimum, maximum + 1, stride), maximum))
                       if top not in centred], dtype=np.intp)
    if starts.size:
        widths = window_widths[starts[:, None] + step * np.arange(lines)].min(axis=1)
        best = np.lexsort((np.abs(starts - reference), -widths))
        yield from starts[best[:5]].tolist()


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
    fit_w = 2.0 * min(ax_lim - x1, x2 - ax_lim)
    fit_h = 2.0 * min(ay_lim - y1, y2 - ay_lim)
    fit_w = fit_w if fit_w > 0 else max(1, x2 - x1)
    fit_h = fit_h if fit_h > 0 else max(1, y2 - y1)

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
            # If a single unbreakable token (e.g. elongated scream "GÀOOOO...")
            # overflows fit_w horizontally even at floor_size, return None so
            # text_renderer falls back to upright character-level wrapping.
            if f_max_x - f_min_x > fit_w:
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
