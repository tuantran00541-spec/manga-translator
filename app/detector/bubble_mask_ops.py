"""Bubble mask geometric transforms: shift, clip, crop, merge, and span cache."""
from __future__ import annotations

import copy
from collections import OrderedDict
import threading

import numpy as np

from app.detector.bubble_mask import MASK_ROWS, _exact_spans, _mask_spans, _rows_from_spans


def _mask_from_spans(spans: list[tuple[int, int, list[tuple[int, int]]]],
                     source: dict) -> dict:
    xs = [v for _, _, intervals in spans for p, q in intervals for v in (p, q)]
    ys = [v for a, b, _ in spans for v in (a, b)]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    rows = _rows_from_spans(spans, bbox, inset=0)
    cx = (bbox[0] + bbox[2]) // 2
    cy = (bbox[1] + bbox[3]) // 2
    try:
        scx, scy = int(source["cx"]), int(source["cy"])
        if bbox[0] <= scx < bbox[2] and bbox[1] <= scy < bbox[3]:
            cx, cy = scx, scy
    except (KeyError, TypeError, ValueError):
        pass
    return {"bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
            "cx": cx, "cy": cy, "rows": rows, "kind": "bubble",
            "pixel_spans": _exact_spans(spans, bbox)}


def shift_bubble_mask(mask: dict | None, dx: int = 0, dy: int = 0) -> dict | None:
    if not isinstance(mask, dict):
        return None
    shifted = copy.deepcopy(mask)
    try:
        x1, y1, x2, y2 = (int(v) for v in shifted["bbox"])
        shifted["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        shifted["cx"] = int(shifted["cx"]) + dx
        shifted["cy"] = int(shifted["cy"]) + dy
    except (KeyError, TypeError, ValueError):
        return None
    return shifted


def clip_bubble_mask(mask: dict | None, box: tuple[int, int, int, int]) -> dict | None:
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return None
    try:
        bx1, by1, bx2, by2 = (int(v) for v in box)
    except (TypeError, ValueError):
        return None
    if bx2 <= bx1 or by2 <= by1:
        return None
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for a, b, intervals in _mask_spans(mask, exact_rows=True):
        top, bottom = max(a, by1), min(b, by2)
        if bottom <= top:
            continue
        clipped = [(max(p, bx1), min(q, bx2)) for p, q in intervals
                   if min(q, bx2) > max(p, bx1)]
        if clipped:
            spans.append((top, bottom, clipped))
    if not spans:
        return None
    clipped_mask = _mask_from_spans(spans, mask)
    width = clipped_mask["bbox"][2] - clipped_mask["bbox"][0]
    height = clipped_mask["bbox"][3] - clipped_mask["bbox"][1]
    if width < 16 or height < 16:
        return None
    return clipped_mask


def bubble_mask_crop(mask: dict | None, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Rasterize a verified bubble mask dict onto a uint8 (H, W) array aligned to `box`."""
    if (
        not isinstance(mask, dict)
        or mask.get("kind") != "bubble"
        or not _valid_mask_bbox(mask)
        or not (isinstance(mask.get("rows"), list) or isinstance(mask.get("pixel_spans"), list))
    ):
        return None
    try:
        bx1, by1, bx2, by2 = (int(v) for v in box)
    except (TypeError, ValueError):
        return None
    if bx2 <= bx1 or by2 <= by1:
        return None
    out = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    for a, b, intervals in _mask_spans(mask, exact_rows=True):
        top, bottom = max(a, by1), min(b, by2)
        if bottom <= top:
            continue
        for p, q in intervals:
            left, right = max(p, bx1), min(q, bx2)
            if right > left:
                out[top - by1:bottom - by1, left - bx1:right - bx1] = 255
    return out if out.any() else None


def _valid_mask_bbox(mask: dict) -> bool:
    bbox = mask.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = (int(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    return x2 > x1 and y2 > y1


# Exact-row spans per mask dict, cached across merge calls. Keyed by id()
# with a strong ref to the dict in the value (prevents id reuse); bounded.
# Cached span lists are only read by _rows_from_spans/_exact_spans.
_EXACT_SPANS_CACHE: OrderedDict = OrderedDict()
_EXACT_SPANS_CACHE_LOCK = threading.Lock()
_EXACT_SPANS_CACHE_MAX = 512


def _mask_spans_exact_cached(mask: dict) -> list[tuple[int, int, list[tuple[int, int]]]]:
    key = id(mask)
    with _EXACT_SPANS_CACHE_LOCK:
        hit = _EXACT_SPANS_CACHE.get(key)
        if hit is not None and hit[0] is mask:
            _EXACT_SPANS_CACHE.move_to_end(key)
            return hit[1]
    spans = _mask_spans(mask, exact_rows=True)
    with _EXACT_SPANS_CACHE_LOCK:
        _EXACT_SPANS_CACHE[key] = (mask, spans)
        if len(_EXACT_SPANS_CACHE) > _EXACT_SPANS_CACHE_MAX:
            _EXACT_SPANS_CACHE.popitem(last=False)
    return spans


def merge_bubble_masks(masks: list[dict | None]) -> dict | None:
    usable = [
        m for m in masks
        if isinstance(m, dict)
        and m.get("kind") in ("bubble", "rect")
        and isinstance(m.get("rows"), list)
        and len(m["rows"]) == MASK_ROWS
        and _valid_mask_bbox(m)
    ]
    if not usable:
        return None
    if len(usable) == 1:
        return copy.deepcopy(usable[0])
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for mask in usable:
        spans.extend(_mask_spans_exact_cached(mask))
    xs = [v for _, _, intervals in spans for p, q in intervals for v in (p, q)]
    ys = [v for a, b, _ in spans for v in (a, b)]
    if not xs or not ys:
        return None
    bbox = (min(xs), min(ys), max(xs), max(ys))
    rows = _rows_from_spans(spans, bbox, inset=0)
    kind = "bubble" if any(m.get("kind") == "bubble" for m in usable) else "rect"
    seeds: list[tuple[int, int]] = []
    for m in usable:
        if "cx" not in m or "cy" not in m:
            continue
        try:
            mx, my = int(m["cx"]), int(m["cy"])
        except (TypeError, ValueError):
            continue
        if bbox[0] <= mx < bbox[2] and bbox[1] <= my < bbox[3]:
            seeds.append((mx, my))
    cx, cy = seeds[0] if seeds else ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
    return {"bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
            "cx": cx, "cy": cy, "rows": rows, "kind": kind,
            "pixel_spans": _exact_spans(spans, bbox)}

