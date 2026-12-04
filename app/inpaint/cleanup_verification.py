"""Conservative final-artifact checks. Never grant write authority here."""
from __future__ import annotations

import cv2
import numpy as np

from app.mask_store import decode_mask_value
from app.region_policy import geometry_in_preserve_regions


def verify_cleanup(page: dict, raw: np.ndarray, clean: np.ndarray, preserve_regions=()) -> set[tuple[int, int, int, int]]:
    """Find retained source strokes without attempting destructive recovery.

    Passing this check does not establish that reconstructed artwork is correct.
    """
    issues = []
    checked = set()
    if raw.shape != clean.shape:
        page.update(residue_checked=False, cleanup_verified=False, needs_review=True)
        return checked
    height, width = raw.shape[:2]
    for box in page.get("boxes") or []:
        if (box.get("removed") or box.get("overlap_context_only")
                or not box.get("safe_to_inpaint")
                or geometry_in_preserve_regions({"preserve_regions": preserve_regions}, box)):
            continue
        x1, y1, x2, y2 = (int(box[k]) for k in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            continue
        seed = decode_mask_value(box.get("letters_mask"))
        if seed is None:
            seed = decode_mask_value(box.get("mask"))
        if seed is None or seed.shape != (y2-y1, x2-x1):
            continue
        selected = seed > 0
        for region in preserve_regions or []:
            a, b = max(x1, int(region["x1"])), max(y1, int(region["y1"]))
            c, d = min(x2, int(region["x2"])), min(y2, int(region["y2"]))
            if c > a and d > b:
                selected[b-y1:d-y1, a-x1:c-x1] = False
        if np.count_nonzero(selected) < 8:
            continue
        before, after = raw[y1:y2, x1:x2], clean[y1:y2, x1:x2]
        # Uniform pixels need not change. Check contrast and retained source ink.
        if float(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).std()) < 8.0:
            continue
        checked.add((x1, y1, x2, y2))
        delta = np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2)
        retained = selected & (delta <= 8)
        if np.count_nonzero(retained) / np.count_nonzero(selected) >= .75:
            issues.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                           "box_id": box.get("id"), "reason": "retained_source_ink"})
    page["residue_regions"] = issues
    page["residue_checked"] = True
    page["cleanup_verified"] = not issues and not page.get("detection_issues")
    page["needs_review"] = bool(page.get("needs_review") or issues)
    return checked
