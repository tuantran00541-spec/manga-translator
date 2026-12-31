"""Multi-lobe bubble waist detection and splitting helpers."""
from __future__ import annotations

import numpy as np

from app.detector.bubble_mask import (
    GAP_MAX_EXTENSION_RATIO,
    GAP_MIN_CONTAINMENT,
    GAP_MIN_OFFSET_RATIO,
    GAP_MIN_PIECE_SHARE,
    GAP_MIN_PX,
    GAP_MIN_RISE_RATIO,
    GAP_MIN_SIDE_SHARE,
    GAP_MIN_STEP_RATIO,
    LOBE_MIN_HEIGHT_SHARE,
    LOBE_MIN_WIDTH_SHARE,
    MASK_ROWS,
    SPLIT_MAX_GAP_RATIO,
    SPLIT_MIN_GAP_RATIO,
    SPLIT_MIN_INTERVAL_RATIO,
    SPLIT_MIN_ROWS_SHARE,
    WAIST_MAX_RATIO,
    WAIST_MIN_HEIGHT_PX,
    WAIST_MIN_HEIGHT_SHARE,
    _exact_spans,
    _mask_spans,
    _rows_from_spans,
)


def find_waist(mask: dict | None, letters=None, box=None) -> dict | None:
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
        rows = mask["rows"]
    except (KeyError, TypeError, ValueError):
        return None
    if y2 <= y1 or x2 <= x1 or len(rows) != MASK_ROWS:
        return None
    height = y2 - y1
    width = x2 - x1
    row_h = height / MASK_ROWS

    waist = _interval_waist(rows, height, width, row_h, x1, y1)
    if waist is not None:
        return waist

    if letters is not None and box is not None:
        waist = _letter_gap_waist(mask, letters, box)
        if waist is not None:
            return waist

    if letters is not None and box is not None:
        waist = _row_gap_waist(mask, letters, box)
        if waist is not None:
            return waist

    widths = []
    for row in rows:
        if not row:
            widths.append(0)
        else:
            widths.append(max(int(b) for _, b in row) - min(int(a) for a, _ in row))
    return _profile_waist(widths, height, width, row_h, y1)


def _profile_waist(widths: list[int], height: int, width: int,
                   row_h: float, y1: int) -> dict | None:
    min_waist_rows = max(1, int(WAIST_MIN_HEIGHT_SHARE * MASK_ROWS))
    min_lobe_rows = max(1, int(LOBE_MIN_HEIGHT_SHARE * MASK_ROWS))
    best = None
    for start in range(min_lobe_rows, MASK_ROWS - min_lobe_rows - min_waist_rows + 1):
        for end in range(start + min_waist_rows,
                         MASK_ROWS - min_lobe_rows + 1):
            above = widths[:start]
            below = widths[end:]
            waist_rows = widths[start:end]
            if len(above) < min_lobe_rows or len(below) < min_lobe_rows:
                continue
            lobe_w = min(max(above), max(below))
            waist_w = max(waist_rows)
            if lobe_w < LOBE_MIN_WIDTH_SHARE * width:
                continue
            if waist_w > WAIST_MAX_RATIO * lobe_w:
                continue
            if (end - start) * row_h < WAIST_MIN_HEIGHT_PX:
                continue
            if max(above[-1], below[0]) < 0.8 * lobe_w:
                continue
            score = (lobe_w - waist_w, end - start)
            if best is None or score > best[0]:
                best = (score, start, end, waist_w, lobe_w)
    if best is None:
        return None
    _, start, end, waist_w, lobe_w = best
    return {
        "orientation": "horizontal",
        "cut_y": int(y1 + (start + end) / 2 * row_h),
        "waist_rows": (start, end),
        "waist_width": int(waist_w),
        "lobe_widths": (int(max(widths[:start])), int(max(widths[end:]))),
    }


def _interval_waist(rows: list, height: int, width: int, row_h: float,
                    x1: int, y1: int) -> dict | None:
    split_rows = []
    for i, row in enumerate(rows):
        if len(row) < 2:
            continue
        ordered = sorted((int(a), int(b)) for a, b in row)
        widest = max(b - a for a, b in ordered)
        second = sorted((b - a for a, b in ordered), reverse=True)[1]
        if second < SPLIT_MIN_INTERVAL_RATIO * widest:
            continue
        split_rows.append(i)
    if len(split_rows) < SPLIT_MIN_ROWS_SHARE * MASK_ROWS:
        return None
    if min(split_rows) >= MASK_ROWS // 2 or max(split_rows) < MASK_ROWS // 2:
        return None
    gaps = []
    left_widths = []
    right_widths = []
    for i in split_rows:
        ordered = sorted((int(a), int(b)) for a, b in rows[i])
        by_width = sorted(ordered, key=lambda ab: ab[1] - ab[0], reverse=True)[:2]
        by_width.sort()
        gaps.append((by_width[0][1], by_width[1][0],
                     (by_width[0][1] + by_width[1][0]) // 2))
        left_widths.append(by_width[0][1] - by_width[0][0])
        right_widths.append(by_width[1][1] - by_width[1][0])
    mids = sorted(g[2] for g in gaps)
    median_mid = mids[len(mids) // 2]
    if max(mids) - min(mids) > 0.25 * width:
        return None
    gap_width = float(np.median([g[1] - g[0] for g in gaps]))
    lobe_min = min(float(np.median(left_widths)), float(np.median(right_widths)))
    if lobe_min <= 0:
        return None
    if gap_width < SPLIT_MIN_GAP_RATIO * lobe_min:
        return None
    if gap_width > SPLIT_MAX_GAP_RATIO * lobe_min:
        return None
    return {
        "orientation": "vertical",
        "cut_x": int(x1 + median_mid),
        "gap": (int(float(np.median([g[0] for g in gaps]))),
                int(float(np.median([g[1] for g in gaps])))),
        "lobe_widths": (int(float(np.median(left_widths))),
                        int(float(np.median(right_widths)))),
        "split_rows": (min(split_rows), max(split_rows)),
    }


def _letters_inside_mask(mask: dict, xs, ys) -> float:
    xs_arr = np.asarray(xs)
    ys_arr = np.asarray(ys)
    if xs_arr.size == 0:
        return 0.0
    x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
    rows = mask["rows"]
    if y2 <= y1 or x2 <= x1 or len(rows) != MASK_ROWS:
        return 0.0
    height = y2 - y1
    in_box = (xs_arr >= x1) & (xs_arr < x2) & (ys_arr >= y1) & (ys_arr < y2)
    if not in_box.any():
        return 0.0
    bx = xs_arr[in_box] - x1
    by = ys_arr[in_box]
    indices = np.minimum(MASK_ROWS - 1, ((by - y1) * MASK_ROWS) // height)
    # Match _band_index rounding boundary adjustment.
    next_edge = y1 + ((indices + 1) * height) // MASK_ROWS
    bump = (indices + 1 < MASK_ROWS) & (by >= next_edge)
    indices = np.where(bump, indices + 1, indices)
    inside = 0
    for band_idx in np.unique(indices):
        intervals = rows[int(band_idx)]
        if not intervals:
            continue
        band_xs = bx[indices == band_idx]
        hit = np.zeros(band_xs.shape, dtype=bool)
        for a, b in intervals:
            hit |= (band_xs >= int(a)) & (band_xs < int(b))
        inside += int(np.count_nonzero(hit))
    return inside / float(xs_arr.size)


def _mask_row_width_sum(mask: dict) -> int:
    return sum(int(b) - int(a) for row in mask["rows"] for a, b in row)


def _rows_split_in_both_caps(rows: list[list[list[int]]]) -> bool:
    def splits(band):
        if len(band) < 2:
            return False
        ordered = sorted((int(b) - int(a) for a, b in band), reverse=True)
        return ordered[1] >= SPLIT_MIN_INTERVAL_RATIO * ordered[0]

    return any(splits(row) for row in rows[: MASK_ROWS // 2]) \
        and any(splits(row) for row in rows[MASK_ROWS // 2:])


def _profile_corroborates(widths: list[int], rows: list[list[list[int]]] | None = None) -> bool:
    middle = widths[3:20]
    if len(middle) >= 3:
        for i in range(len(middle) - 2):
            if middle[i] > 0 and middle[i + 1] >= (1 + GAP_MIN_STEP_RATIO) * middle[i] \
                    and middle[i + 2] >= middle[i + 1]:
                return True
        for i in range(1, len(middle) - 1):
            if middle[i] < middle[i - 1] and middle[i] < middle[i + 1]:
                peak = max(middle[i + 1:])
                if peak >= (1 + GAP_MIN_RISE_RATIO) * middle[i]:
                    return True
    if rows is not None:
        return _rows_split_in_both_caps(rows)
    return False


def _letter_gap_waist(mask: dict, letters, box) -> dict | None:
    letters = np.asarray(letters)
    if letters.size == 0 or not letters.any():
        return None
    x1, y1, x2, y2 = (int(v) for v in box)
    if letters.shape != (y2 - y1, x2 - x1):
        return None
    ys, xs = np.nonzero(letters)
    xs = xs + x1
    ys = ys + y1
    total = len(xs)
    if total == 0:
        return None
    min_x, max_x = int(xs.min()), int(xs.max())
    present = np.zeros(max_x - min_x + 1, dtype=bool)
    present[xs - min_x] = True
    gaps: list[tuple[int, int]] = []
    in_gap = False
    start = min_x
    for idx, has_ink in enumerate(present):
        x = min_x + idx
        if not has_ink and not in_gap:
            start = x
            in_gap = True
        elif has_ink and in_gap:
            gaps.append((start, x - 1))
            in_gap = False
    mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
    union_area = _mask_row_width_sum(mask)
    if union_area <= 0:
        return None
    widths = []
    for row in mask["rows"]:
        if not row:
            widths.append(0)
        else:
            widths.append(max(int(b) for _, b in row) - min(int(a) for a, _ in row))
    if not _profile_corroborates(widths, mask["rows"]):
        return None
    best = None
    for gap_start, gap_end in gaps:
        if gap_end - gap_start + 1 < GAP_MIN_PX:
            continue
        cut_x = (gap_start + gap_end) // 2
        if not (mx1 < cut_x < mx2):
            continue
        left = xs < cut_x
        right = ~left
        left_share = float(left.sum()) / total
        right_share = float(right.sum()) / total
        if min(left_share, right_share) < GAP_MIN_SIDE_SHARE:
            continue
        pieces = split_bubble_mask(mask, {"orientation": "vertical", "cut_x": cut_x})
        if pieces is None:
            continue
        left_mask, right_mask = pieces
        if min(_mask_row_width_sum(left_mask), _mask_row_width_sum(right_mask)) < GAP_MIN_PIECE_SHARE * union_area:
            continue
        if _letters_inside_mask(left_mask, xs[left], ys[left]) < GAP_MIN_CONTAINMENT:
            continue
        if _letters_inside_mask(right_mask, xs[right], ys[right]) < GAP_MIN_CONTAINMENT:
            continue
        for piece, side_xs, side_ys in (
                (left_mask, xs[left], ys[left]),
                (right_mask, xs[right], ys[right])):
            letter_x1, letter_x2 = int(side_xs.min()), int(side_xs.max())
            letter_w = max(1, letter_x2 - letter_x1)
            ly1, ly2 = int(side_ys.min()), int(side_ys.max()) + 1
            span_x1, span_x2 = None, None
            for a, b, intervals in _mask_spans(piece):
                if b <= ly1 or a >= ly2:
                    continue
                for p, q in intervals:
                    span_x1 = p if span_x1 is None else min(span_x1, p)
                    span_x2 = q if span_x2 is None else max(span_x2, q)
            if span_x1 is None:
                break
            if (span_x1 < letter_x1 - GAP_MAX_EXTENSION_RATIO * letter_w
                    or span_x2 > letter_x2 + GAP_MAX_EXTENSION_RATIO * letter_w):
                break
        else:
            key = min(left_share, right_share)
            if best is None or key > best[0]:
                best = (key, cut_x, (gap_start, gap_end),
                        (left_share, right_share))
    if best is None:
        return None
    _, cut_x, gap, shares = best
    return {
        "orientation": "vertical",
        "cut_x": int(cut_x),
        "gap": (int(gap[0]), int(gap[1])),
        "lobe_widths": (int(cut_x - mx1), int(mx2 - cut_x)),
        "letter_shares": (round(float(shares[0]), 3), round(float(shares[1]), 3)),
    }


def _row_gap_waist(mask: dict, letters, box) -> dict | None:
    letters = np.asarray(letters)
    if letters.size == 0 or not letters.any():
        return None
    x1, y1, x2, y2 = (int(v) for v in box)
    if letters.shape != (y2 - y1, x2 - x1):
        return None
    ys, xs = np.nonzero(letters)
    xs = xs + x1
    ys = ys + y1
    total = len(xs)
    if total == 0:
        return None
    min_y, max_y = int(ys.min()), int(ys.max())
    present = np.zeros(max_y - min_y + 1, dtype=bool)
    present[ys - min_y] = True
    gaps: list[tuple[int, int]] = []
    in_gap = False
    start = min_y
    for idx, has_ink in enumerate(present):
        y = min_y + idx
        if not has_ink and not in_gap:
            start = y
            in_gap = True
        elif has_ink and in_gap:
            gaps.append((start, y - 1))
            in_gap = False
    mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
    union_area = _mask_row_width_sum(mask)
    if union_area <= 0:
        return None
    widths = []
    for row in mask["rows"]:
        if not row:
            widths.append(0)
        else:
            widths.append(max(int(b) for _, b in row) - min(int(a) for a, _ in row))
    if not _profile_corroborates(widths, mask["rows"]):
        return None
    mask_width = max(1, mx2 - mx1)
    best = None
    gap_lens = [g[1] - g[0] + 1 for g in gaps]
    for gap_start, gap_end in gaps:
        if gap_end - gap_start + 1 < GAP_MIN_PX:
            continue
        if sum(1 for length in gap_lens if length >= gap_end - gap_start + 1) > 1:
            continue
        cut_y = (gap_start + gap_end) // 2
        if not (my1 < cut_y < my2):
            continue
        above = ys < cut_y
        below = ~above
        above_share = float(above.sum()) / total
        below_share = float(below.sum()) / total
        if min(above_share, below_share) < GAP_MIN_SIDE_SHARE:
            continue
        pieces = split_bubble_mask(mask, {"orientation": "horizontal", "cut_y": cut_y})
        if pieces is None:
            continue
        upper_mask, lower_mask = pieces
        if min(_mask_row_width_sum(upper_mask), _mask_row_width_sum(lower_mask)) < GAP_MIN_PIECE_SHARE * union_area:
            continue
        if _letters_inside_mask(upper_mask, xs[above], ys[above]) < GAP_MIN_CONTAINMENT:
            continue
        if _letters_inside_mask(lower_mask, xs[below], ys[below]) < GAP_MIN_CONTAINMENT:
            continue
        above_cx = (int(xs[above].min()) + int(xs[above].max())) / 2
        below_cx = (int(xs[below].min()) + int(xs[below].max())) / 2
        if abs(above_cx - below_cx) < GAP_MIN_OFFSET_RATIO * mask_width:
            continue
        overlap = min(int(xs[above].max()), int(xs[below].max())) - max(int(xs[above].min()), int(xs[below].min()))
        if overlap < GAP_MIN_PX:
            continue
        key = min(above_share, below_share)
        if best is None or key > best[0]:
            best = (key, cut_y, (gap_start, gap_end),
                    (above_share, below_share))
    if best is None:
        return None
    _, cut_y, gap, shares = best
    return {
        "orientation": "horizontal",
        "cut_y": int(cut_y),
        "gap": (int(gap[0]), int(gap[1])),
        "lobe_heights": (int(cut_y - my1), int(my2 - cut_y)),
        "letter_shares": (round(float(shares[0]), 3), round(float(shares[1]), 3)),
    }


from app.detector.bubble_mask_ops import _mask_from_spans

def split_bubble_mask(mask: dict, waist: dict) -> tuple[dict, dict] | None:
    if not isinstance(mask, dict) or mask.get("kind") != "bubble" or not isinstance(waist, dict):
        return None
    try:
        spans = _mask_spans(mask)
        orientation = waist["orientation"]
        cut = int(waist["cut_y"]) if orientation == "horizontal" else int(waist["cut_x"])
    except (KeyError, TypeError, ValueError):
        return None
    if orientation == "horizontal":
        above = [(a, min(b, cut), xs) for a, b, xs in spans if a < cut and min(b, cut) > a]
        below = [(max(a, cut), b, xs) for a, b, xs in spans if b > cut and b > max(a, cut)]
        if not above or not below:
            return None
        return (_mask_from_spans(above, mask), _mask_from_spans(below, mask))
    left = [(a, b, [(p, min(q, cut)) for p, q in xs if p < cut])
            for a, b, xs in spans]
    right = [(a, b, [(max(p, cut), q) for p, q in xs if q > cut])
             for a, b, xs in spans]
    left = [(a, b, xs) for a, b, xs in left if any(q > p for p, q in xs)]
    right = [(a, b, xs) for a, b, xs in right if any(q > p for p, q in xs)]
    if not left or not right:
        return None
    return (_mask_from_spans(left, mask), _mask_from_spans(right, mask))

