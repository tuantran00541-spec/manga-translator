"""Shared test helpers for invariant suites."""
from __future__ import annotations

import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.mask_builder import bubble_border_protect_mask


def mask_border_intersection(
    mask: np.ndarray,
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None,
) -> int:
    if crop_img is None or mask is None or not np.any(mask > 127):
        return 0
    protected = bubble_border_protect_mask(mask.shape[:2], boxes, crop_img)
    if protected is None or not np.any(protected):
        return 0
    return int(np.count_nonzero((mask > 127) & protected))
