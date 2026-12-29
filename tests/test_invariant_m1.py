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
from tests.helpers import mask_border_intersection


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
    assert MANGA_PROFILE.inpaint_kwargs()["clamp_compact_bubbles"] is False
    assert MANHWA_PROFILE.inpaint_kwargs()["clamp_compact_bubbles"] is False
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


def test_m1_shout_spiky_bubble_on_dark_background_protects_spikes(monkeypatch):
    """B1 / I-M1: bright spiky shout bubble over dark artwork must still protect outer spikes."""
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img = np.full((360, 360, 3), 28, dtype=np.uint8)  # dark scene exterior (< 95)
    # Build star/spiky polygon contour around (180, 180)
    pts = []
    for i in range(16):
        angle = i * (np.pi / 8.0)
        radius = 145 if i % 2 == 0 else 85
        pts.append((int(round(180 + radius * np.cos(angle))), int(round(180 + radius * np.sin(angle)))))
    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [poly], (255, 255, 255))
    cv2.polylines(img, [poly], True, (10, 10, 10), 4)
    cv2.putText(img, "NO!", (130, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (10, 10, 10), 4)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rim_only = np.zeros(img.shape[:2], dtype=bool)
    cv2.polylines(rim_only.view(np.uint8), [poly], True, 1, 4)

    bx1, by1, bx2, by2 = 60, 60, 300, 300
    ctd_mask = np.full((by2 - by1, bx2 - bx1), 255, dtype=np.uint8)
    letters = np.zeros((by2 - by1, bx2 - bx1), dtype=bool)
    letters[95:145, 70:170] = gray[155:205, 130:230] < 60
    box = BubbleBox(
        bx1, by1, bx2, by2, 0.95, ctd_mask,
        safe_to_inpaint=True, letters=letters,
    )
    box.allow_rectangle_fallback = True
    _attach_bubble_masks(img, [box])
    built = build_mask(img.shape[:2], [box], img, clamp_compact_bubbles=True)
    protected = bubble_border_protect_mask(img.shape[:2], [box], img)
    assert protected is not None and np.any(protected)
    assert int(np.count_nonzero((built > 127) & rim_only)) == 0


def test_invariant_m1_spiky_shout_rays_within_16px_of_bubble_bbox_are_protected():
    """1.3: spiky shout rays outside bubble_mask interior (even <16px past bbox) stay protected."""
    img = np.full((260, 260, 3), 255, dtype=np.uint8)
    # Smooth bubble core at [80..180, 80..180], plus dark spiky ray extending to x=68 (12px past bbox)
    cv2.ellipse(img, (130, 130), (50, 50), 0, 0, 360, (15, 15, 15), 3)
    cv2.line(img, (82, 130), (68, 122), (15, 15, 15), 3)
    cv2.line(img, (68, 122), (84, 114), (15, 15, 15), 3)
    cv2.putText(img, "HEY", (105, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)

    bx1, by1, bx2, by2 = 64, 75, 190, 185
    ctd_mask = np.full((by2 - by1, bx2 - bx1), 255, dtype=np.uint8)
    box = BubbleBox(bx1, by1, bx2, by2, 0.95, ctd_mask, safe_to_inpaint=True)
    box.container = "spiky"
    box.bubble_mask = {
        "kind": "bubble",
        "bbox": [80, 80, 180, 180],
        "widths": [100] * 16,
    }
    built = build_mask(img.shape[:2], [box], img, clamp_compact_bubbles=True)
    # Outer spiky ray tip at (68..74, 118..126) must NOT be painted over
    ray_area = (built[118:126, 68:75] > 127)
    ray_ink = (img[118:126, 68:75, 0] < 80)
    assert np.any(ray_ink)
    assert not np.any(ray_area & ray_ink)




def test_m1_sibling_boxes_sharing_bubble_do_not_block_each_others_letters(monkeypatch):
    """Sibling boxes on one bubble: each box's border band must exempt the
    union of all boxes' letters, not only its own. Regression for the
    2026-12-28 bench where a sibling band blocked 87% of a box's letters
    and the source ink survived cleaning."""
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, text_mask, box = _bubble_page()
    bx1, by1, bx2, by2 = box.x1, box.y1, box.x2, box.y2
    mid = (by1 + by2) // 2
    siblings = []
    for y1, y2 in ((by1, mid), (mid, by2)):
        letters = text_mask[y1:y2, bx1:bx2].astype(np.uint8) * 255
        mask = cv2.dilate(letters, np.ones((9, 9), np.uint8))
        sib = BubbleBox(bx1, y1, bx2, y2, 0.95, mask,
                        safe_to_inpaint=True, letters=letters)
        sib.bubble_mask = box.bubble_mask
        siblings.append(sib)
    protect = bubble_border_protect_mask(img.shape[:2], siblings, img)
    assert protect is not None
    assert int(np.count_nonzero(protect & text_mask)) == 0
    built = build_mask(img.shape[:2], siblings, img, clamp_compact_bubbles=True)
    assert int(np.count_nonzero((built > 127) & rim_mask)) == 0
    core = float(np.count_nonzero((built > 127) & text_mask)) / float(np.count_nonzero(text_mask))
    assert core == 1.0


def test_m1_letters_containing_rim_arc_do_not_exempt_the_rim(monkeypatch):
    """CTD letters can contain bubble-outline arcs (Grand Duke ch.3 p.73:
    letters held 1,169 of 4,258 rim-dark px). A letters component that lies
    overwhelmingly inside the border band is outline ink, not text, so the
    letter exemption must not strip its protection."""
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, text_mask, box = _bubble_page()
    bx1, by1, bx2, by2 = box.x1, box.y1, box.x2, box.y2
    letters = box.letters.copy()
    rim_in_box = rim_mask[by1:by2, bx1:bx2]
    rim_in_box[:, (bx2 - bx1) // 2:] = False  # left rim arc, as CTD emits
    letters[rim_in_box] = 255
    mask = cv2.dilate(letters, np.ones((9, 9), np.uint8))
    arc_box = BubbleBox(bx1, by1, bx2, by2, 0.95, mask,
                        safe_to_inpaint=True, letters=letters)
    arc_box.bubble_mask = box.bubble_mask
    built = build_mask(img.shape[:2], [arc_box], img)
    assert int(np.count_nonzero((built > 127) & rim_mask)) == 0
    core = float(np.count_nonzero((built > 127) & text_mask)) / float(np.count_nonzero(text_mask))
    assert core == 1.0


def test_m1_rescue_letters_equal_to_mask_do_not_nullify_barrier(monkeypatch):
    """Residual re-clean boxes set letters=(mask>0) (cleanup_verification
    _emit); if the residual mask contains rim arcs, the letter exemption
    would exempt the whole mask and the barrier protects nothing."""
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    img, rim_mask, text_mask, box = _bubble_page()
    bx1, by1, bx2, by2 = box.x1, box.y1, box.x2, box.y2
    residual = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    residual[text_mask[by1:by2, bx1:bx2]] = 255
    rim_in_box = rim_mask[by1:by2, bx1:bx2].copy()
    rim_in_box[:, :(bx2 - bx1) // 2] = False  # right rim arc residual
    residual[rim_in_box] = 255
    rescue = BubbleBox(bx1, by1, bx2, by2, 0.95, residual,
                       safe_to_inpaint=True, letters=(residual > 0),
                       mask_source="residual_ink")
    rescue.bubble_mask = box.bubble_mask
    built = build_mask(img.shape[:2], [rescue], img)
    assert int(np.count_nonzero((built > 127) & rim_mask)) == 0
    core = float(np.count_nonzero((built > 127) & text_mask)) / float(np.count_nonzero(text_mask))
    assert core == 1.0


def test_m1_flat_letters_fill_respects_border_protect_mask(monkeypatch):
    """try_flat_interior_letters_fill paints from letters directly, bypassing
    build_mask's rim barrier (Grand Duke ch.3 p.73 auto clean erased 743
    rim-dark px this way). Given the border protect mask it must clip its
    fill off the rim while still covering the glyphs."""
    monkeypatch.delenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", raising=False)
    from app.inpaint.smart_fill import try_flat_interior_letters_fill

    img, rim_mask, text_mask, box = _bubble_page()
    bx1, by1, bx2, by2 = box.x1, box.y1, box.x2, box.y2
    letters = box.letters.copy()
    rim_in_box = rim_mask[by1:by2, bx1:bx2]
    rim_in_box[:, (bx2 - bx1) // 2:] = False
    letters[rim_in_box] = 255
    arc_box = BubbleBox(bx1, by1, bx2, by2, 0.95, box.mask,
                        safe_to_inpaint=True, letters=letters)
    arc_box.bubble_mask = box.bubble_mask
    protect = bubble_border_protect_mask(img.shape[:2], [arc_box], img)
    assert protect is not None
    res = try_flat_interior_letters_fill(
        img[by1:by2, bx1:bx2], letters,
        protect_mask=protect[by1:by2, bx1:bx2],
    )
    assert res is not None
    _color, fill_mask = res
    assert int(np.count_nonzero(fill_mask & rim_mask[by1:by2, bx1:bx2])) == 0
    text_in_box = text_mask[by1:by2, bx1:bx2]
    assert int(np.count_nonzero(fill_mask & text_in_box)) == int(np.count_nonzero(text_in_box))
