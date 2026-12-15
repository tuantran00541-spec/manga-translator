"""Conservative final-artifact checks. Never grant write authority here."""
from __future__ import annotations

import cv2
import numpy as np

from app.mask_store import decode_mask_value
from app.region_policy import geometry_in_preserve_regions


def retained_source_ink_stats(
    raw: np.ndarray,
    clean: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    preserve_regions=(),
    min_std: float = 12.0,
) -> tuple[tuple[int, int, int, int], np.ndarray, int, int, float] | None:
    """Inspect whether raw foreground letter ink inside `rect` remains uncleaned in `clean`.

    Returns `(clamped_rect, ink_mask, ink_count, retained_count, mean_abs_diff)` or `None`
    when dimensions mismatch or `raw` lacks foreground contrast.
    """
    if raw is None or clean is None or raw.shape != clean.shape or raw.ndim < 3:
        return None
    h, w = raw.shape[:2]
    x1 = max(0, min(w, int(rect[0])))
    y1 = max(0, min(h, int(rect[1])))
    x2 = max(0, min(w, int(rect[2])))
    y2 = max(0, min(h, int(rect[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    before = raw[y1:y2, x1:x2]
    after = clean[y1:y2, x1:x2]
    raw_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    if float(raw_gray.std()) < min_std:
        return None

    from app.render.source_size import _foreground_ink

    fg = _foreground_ink(raw_gray) > 0
    for region in preserve_regions or ():
        if not isinstance(region, dict):
            continue
        try:
            a, b = max(x1, int(region["x1"])), max(y1, int(region["y1"]))
            c, d = min(x2, int(region["x2"])), min(y2, int(region["y2"]))
        except (KeyError, TypeError, ValueError):
            continue
        if c > a and d > b:
            fg[b - y1:d - y1, a - x1:c - x1] = False

    ink_count = int(np.count_nonzero(fg))
    if ink_count <= 0:
        return None
    delta = np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2)
    retained_count = int(np.count_nonzero(fg & (delta <= 8)))
    mean_diff = float(np.mean(np.abs(before.astype(np.float32) - after.astype(np.float32))))
    return (x1, y1, x2, y2), fg, ink_count, retained_count, mean_diff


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
        raw_letters = box.get("_letters_array")
        seed = raw_letters if isinstance(raw_letters, np.ndarray) else decode_mask_value(box.get("letters_mask"))
        if seed is None:
            raw_mask = box.get("_mask_array")
            seed = raw_mask if isinstance(raw_mask, np.ndarray) else decode_mask_value(box.get("mask"))
        if seed is None or seed.shape != (y2-y1, x2-x1):
            continue
        before, after = raw[y1:y2, x1:x2], clean[y1:y2, x1:x2]
        selected = seed > 0
        raw_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        raw_std = float(raw_gray.std())
        if raw_std < 8.0:
            continue
        # Letters masks can miss large strokes (8-37% coverage in D4 audits); expand slightly onto nearby foreground ink.
        if raw_std >= 12.0:
            from app.render.source_size import _foreground_ink

            fg_ink = _foreground_ink(raw_gray) > 0
            halo = cv2.dilate(selected.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
            fg_near_seed = fg_ink & halo
            fg_count = int(np.count_nonzero(fg_near_seed))
            seed_count = int(np.count_nonzero(selected))
            if fg_count >= 16 and seed_count < 0.45 * fg_count:
                selected = selected | fg_near_seed
        for region in preserve_regions or []:
            a, b = max(x1, int(region["x1"])), max(y1, int(region["y1"]))
            c, d = min(x2, int(region["x2"])), min(y2, int(region["y2"]))
            if c > a and d > b:
                selected[b-y1:d-y1, a-x1:c-x1] = False
        sel_count = int(np.count_nonzero(selected))
        if sel_count < 8:
            continue
        checked.add((x1, y1, x2, y2))
        delta = np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2)
        retained = selected & (delta <= 8)
        retain_threshold = 0.55 if (raw_std >= 12.0 and sel_count >= 16) else 0.75
        if np.count_nonzero(retained) / sel_count >= retain_threshold:
            issues.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                           "box_id": box.get("id"), "reason": "retained_source_ink"})
    page["residue_regions"] = issues
    page["residue_checked"] = True
    page["cleanup_verified"] = not issues and not page.get("detection_issues")
    page["needs_review"] = bool(page.get("needs_review") or issues)
    return checked
