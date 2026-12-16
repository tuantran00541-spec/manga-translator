"""I-M1: mask ∩ bubble border = 0 before clean, on every destructive path."""
from __future__ import annotations

import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.kiuyha_detector import _attach_bubble_masks
from app.detector.mask_builder import (
    bubble_border_protect_mask,
    build_mask,
    clip_mask_to_bubble_borders,
    manual_mask_protect_mask,
)
from app.pipelines import MANGA_PROFILE, MANHWA_PROFILE


def mask_border_intersection(mask: np.ndarray, boxes: list[BubbleBox], crop_img: np.ndarray | None) -> int:
    if crop_img is None or mask is None or not np.any(mask > 127):
        return 0
    protected = bubble_border_protect_mask(mask.shape[:2], boxes, crop_img)
    if protected is None or not np.any(protected):
        return 0
    return int(np.count_nonzero((mask > 127) & protected))


def _bubble_page():
    img = np.full((420, 480, 3), 180, dtype=np.uint8)
    cv2.ellipse(img, (240, 190), (160, 130), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (240, 190), (160, 130), 0, 0, 360, (15, 15, 15), 5)
    rim_mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 60
    cv2.putText(img, "WAIT A", (120, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    cv2.putText(img, "SECOND!", (125, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    text_mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 60) & ~rim_mask
    bx1, by1, bx2, by2 = 75, 55, 405, 345
    ctd_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    ctd_mask[text_mask[by1:by2, bx1:bx2]] = 255
    ctd_mask = cv2.dilate(ctd_mask, np.ones((75, 75), np.uint8))
    letters = text_mask[by1:by2, bx1:bx2].astype(np.uint8) * 255
    box = BubbleBox(bx1, by1, bx2, by2, 0.95, ctd_mask, safe_to_inpaint=True, letters=letters)
    _attach_bubble_masks(img, [box])
    assert box.bubble_mask["kind"] == "bubble"
    return img, rim_mask, text_mask, box


def test_m1_auto_mask_never_touches_bubble_border(monkeypatch):
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, text_mask, box = _bubble_page()
    built = build_mask(img.shape[:2], [box], img, clamp_compact_bubbles=True)
    assert int(np.count_nonzero((built > 127) & rim_mask)) == 0
    assert mask_border_intersection(built, [box], img) == 0
    # Letter core stays fully paintable.
    core = float(np.count_nonzero((built > 127) & text_mask)) / float(np.count_nonzero(text_mask))
    assert core == 1.0


def test_m1_manga_and_manhwa_profiles_both_enable_rim_guard(monkeypatch):
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    assert MANGA_PROFILE.inpaint_kwargs()["clamp_compact_bubbles"] is True
    assert MANHWA_PROFILE.inpaint_kwargs()["clamp_compact_bubbles"] is True
    img, rim_mask, _text, box = _bubble_page()
    for profile in (MANGA_PROFILE, MANHWA_PROFILE):
        built = build_mask(
            img.shape[:2], [box], img,
            clamp_compact_bubbles=profile.inpaint_kwargs()["clamp_compact_bubbles"],
        )
        assert int(np.count_nonzero((built > 127) & rim_mask)) == 0, profile.key


def test_m1_manual_whole_bubble_mask_is_clipped_off_the_border(monkeypatch):
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, text_mask, box = _bubble_page()
    manual = np.zeros(img.shape[:2], dtype=np.uint8)
    manual[55:345, 75:405] = 255  # hand-drawn whole-bubble rectangle
    assert int(np.count_nonzero((manual > 127) & rim_mask)) > 0
    clipped, protect = clip_mask_to_bubble_borders(manual, [box], img)
    assert protect is not None and np.any(protect)
    assert int(np.count_nonzero((clipped > 127) & rim_mask)) == 0
    # The interior text area remains paintable.
    assert int(np.count_nonzero((clipped > 127) & text_mask)) > 0


def test_m1_manual_mask_without_box_geometry_still_protects_ring(monkeypatch):
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, _text, _box = _bubble_page()
    manual = np.zeros(img.shape[:2], dtype=np.uint8)
    manual[55:345, 75:405] = 255
    clipped, protect = clip_mask_to_bubble_borders(manual, [], img)
    assert protect is not None
    assert int(np.count_nonzero((clipped > 127) & rim_mask)) == 0
    assert manual_mask_protect_mask(manual, [], img) is not None


def test_m1_manual_rectangle_fallback_box_mask_is_clipped(monkeypatch):
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, _text, box = _bubble_page()
    manual_box = BubbleBox(box.x1, box.y1, box.x2, box.y2, 1.0, None,
                           safe_to_inpaint=True, letters=box.letters,
                           bubble_mask=box.bubble_mask)
    manual_box.allow_rectangle_fallback = True
    built = build_mask(img.shape[:2], [manual_box], img, clamp_compact_bubbles=True)
    assert int(np.count_nonzero((built > 127) & rim_mask)) == 0
