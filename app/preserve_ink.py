"""Preserve regions protect glyph ink, not their whole rectangle.

A preserve region used to be a bare rect: clean restore pasted the whole
rect back (reviving neighbouring dialogue the inpaint had just erased,
Grand Duke ch2 p15 EN "TEAR/MY"), inpaint masks were clipped by the whole
rect (so that dialogue was never erased inside it), and the renderer's
collision seed was a solid rect (false collision -> stacked strip ->
white text on white).  The region now carries ``ink_mask``: the preserved
object's letter pixels, local to the rect, encoded like other masks.
Every consumer (restore, mask subtraction, render seed) applies the ink
mask when present and falls back to the rect only for legacy/manual
regions that never got one.
"""
from __future__ import annotations

import cv2
import numpy as np


def region_rect(region) -> tuple[int, int, int, int] | None:
    if not isinstance(region, dict):
        return None
    try:
        x1, y1, x2, y2 = (int(region[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def preserve_ink_mask(region) -> np.ndarray | None:
    """Bool ink mask local to the region rect, or None for legacy rects."""
    rect = region_rect(region)
    if rect is None or not isinstance(region, dict):
        return None
    value = region.get("ink_mask")
    if not value:
        return None
    from app.mask_store import decode_mask_value

    mask = decode_mask_value(value)
    if mask is None or mask.shape != (rect[3] - rect[1], rect[2] - rect[0]):
        return None
    ink = mask > 0
    return ink if ink.any() else None


def _place(canvas: np.ndarray, canvas_rect, mask: np.ndarray, mask_rect) -> None:
    cx1, cy1 = canvas_rect[0], canvas_rect[1]
    mx1, my1, mx2, my2 = mask_rect
    ix1, iy1 = max(cx1, mx1), max(cy1, my1)
    ix2, iy2 = min(canvas_rect[2], mx2), min(canvas_rect[3], my2)
    if ix2 > ix1 and iy2 > iy1:
        canvas[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] |= (
            mask[iy1 - my1:iy2 - my1, ix1 - mx1:ix2 - mx1] > 0
        )


def ink_minus_claimed(ink: np.ndarray, ink_rect, claimed) -> np.ndarray:
    """Drop letter pixels already claimed by boxes that will be cleaned.

    ``claimed`` is an iterable of ``(rect, mask)`` for inpainted boxes.
    A component mostly claimed is another object's lettering that merely
    overlaps the preserve rect (dialogue inside the rect) and is dropped
    whole; a mostly-unclaimed component keeps its unclaimed pixels, so a
    preserved glyph stroke crossing a dialogue mask survives.
    """
    claimed_mask = np.zeros(ink.shape, dtype=bool)
    for rect, mask in claimed or ():
        if rect is not None and mask is not None:
            _place(claimed_mask, ink_rect, np.asarray(mask), rect)
    if not claimed_mask.any():
        return ink
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8
    )
    keep = np.zeros_like(ink)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area and int((claimed_mask & (labels == label)).sum()) < 0.5 * area:
            keep[labels == label] = True
    grown = cv2.dilate(
        claimed_mask.astype(np.uint8), np.ones((5, 5), np.uint8)
    ) > 0
    return keep & ~grown


def attach_preserve_ink(region, letters, letters_rect, claimed=()) -> bool:
    """Store the preserved object's letter ink on ``region`` as ink_mask."""
    rect = region_rect(region)
    if rect is None or letters is None or letters_rect is None:
        return False
    ink = np.zeros((rect[3] - rect[1], rect[2] - rect[0]), dtype=bool)
    _place(ink, rect, np.asarray(letters), letters_rect)
    if not ink.any():
        return False
    ink = ink_minus_claimed(ink, rect, claimed)
    if not ink.any():
        return False
    from app.image_io import encode_mask

    encoded = encode_mask((ink.astype(np.uint8)) * 255)
    if not encoded:
        return False
    region["ink_mask"] = encoded
    return True


def restore_preserve_region(clean: np.ndarray, original: np.ndarray, region) -> None:
    """Paste original pixels back over ink only (rect for legacy regions)."""
    rect = region_rect(region)
    if rect is None:
        return
    h, w = clean.shape[:2]
    x1, y1 = max(0, rect[0]), max(0, rect[1])
    x2, y2 = min(w, rect[2]), min(h, rect[3])
    if x2 <= x1 or y2 <= y1:
        return
    ink = preserve_ink_mask(region)
    if ink is None:
        clean[y1:y2, x1:x2] = original[y1:y2, x1:x2]
        return
    local = ink[y1 - rect[1]:y2 - rect[1], x1 - rect[0]:x2 - rect[0]]
    target = clean[y1:y2, x1:x2]
    target[local] = original[y1:y2, x1:x2][local]


def clear_preserve_from_mask(mask: np.ndarray, origin_x: int, origin_y: int, regions) -> np.ndarray:
    """Clear mask pixels covered by preserve ink (rect for legacy regions).

    ``mask`` is a page-space or crop-space array whose top-left corner is
    at ``(origin_x, origin_y)`` in page coordinates.
    """
    height, width = mask.shape[:2]
    for region in regions or ():
        rect = region_rect(region)
        if rect is None:
            continue
        ix1, iy1 = max(origin_x, rect[0]), max(origin_y, rect[1])
        ix2, iy2 = min(origin_x + width, rect[2]), min(origin_y + height, rect[3])
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        ink = preserve_ink_mask(region)
        if ink is None:
            mask[iy1 - origin_y:iy2 - origin_y, ix1 - origin_x:ix2 - origin_x] = 0
        else:
            local = ink[iy1 - rect[1]:iy2 - rect[1], ix1 - rect[0]:ix2 - rect[0]]
            sub = mask[iy1 - origin_y:iy2 - origin_y, ix1 - origin_x:ix2 - origin_x]
            sub[local] = 0
    return mask
