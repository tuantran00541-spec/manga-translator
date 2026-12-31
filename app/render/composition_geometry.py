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

