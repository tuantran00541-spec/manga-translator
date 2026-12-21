from __future__ import annotations

import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.ink_mask import CLOSED_FLAT_MASK
from app.inpaint.smart_fill import closed_flat_island_fill


def test_closed_flat_island_fill_white_black_and_colored() -> None:
    for bg, fg in (
        ((255, 255, 255), (0, 0, 0)),
        ((20, 20, 20), (245, 245, 245)),
        ((235, 210, 180), (30, 20, 10)),
    ):
        img = np.full((120, 180, 3), bg, dtype=np.uint8)
        cv2.putText(img, "HI", (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.8, fg, 4, cv2.LINE_AA)
        res = closed_flat_island_fill(img, (20, 20, 160, 100))
        assert res is not None
        fill_bgr, mask_u8, letters = res
        assert np.all(np.abs(fill_bgr.astype(int) - np.array(bg, dtype=int)) <= 1)
        assert mask_u8.shape == (80, 140)
        assert letters.shape == (80, 140)
        assert letters.any()
        assert np.all(mask_u8[letters] == 255)


def test_closed_flat_island_fill_bails_when_line_touches_border() -> None:
    img = np.full((120, 180, 3), 255, dtype=np.uint8)
    cv2.putText(img, "HI", (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 4, cv2.LINE_AA)
    # Draw an art stroke entering from the left border into the box crop.
    cv2.line(img, (0, 60), (80, 60), (0, 0, 0), 3)
    assert closed_flat_island_fill(img, (20, 20, 160, 100)) is None


def test_closed_flat_island_fill_ignores_empty_patch() -> None:
    img = np.full((100, 100, 3), 240, dtype=np.uint8)
    assert closed_flat_island_fill(img, (10, 10, 90, 90)) is None


def test_closed_flat_mask_in_lama_inpainter_skips_lama() -> None:
    from app.inpaint.lama_inpainter import Inpainter

    img = np.full((120, 180, 3), (235, 210, 180), dtype=np.uint8)
    cv2.putText(img, "HI", (45, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 4, cv2.LINE_AA)
    res = closed_flat_island_fill(img, (20, 20, 160, 100))
    assert res is not None
    _fill_bgr, mask_u8, letters = res
    box = BubbleBox(
        20, 20, 160, 100, 0.9, mask=mask_u8,
        mask_source=CLOSED_FLAT_MASK, safe_to_inpaint=True,
    )
    inpainter = Inpainter()
    out = inpainter.inpaint(img, [box])
    metrics = inpainter.last_metrics()
    assert metrics["lama_model_runs"] == 0
    assert metrics["smart_fill_regions"] == 1
    # All pixels inside the core should now match the flat background closely.
    diff = np.max(np.abs(out[20:100, 20:160].astype(np.int16) - np.array([235, 210, 180], dtype=np.int16)), axis=2)
    assert int((diff > 16).sum()) == 0


def test_flat_interior_letters_fill_bails_when_main_glyphs_uncovered() -> None:
    from app.inpaint.smart_fill import try_flat_interior_letters_fill

    # Top half flat white, bottom half blue sky, black panel line between:
    # big glyphs spanning the boundary have a non-flat surround (white + sky
    # + line), so they cannot be flat-filled; a tiny enclosed dot on the
    # white side can. The fill must bail to LaMa instead of painting only
    # the dot and leaving the glyphs (BB ch.2 p122 "DA-DUM" geometry).
    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    img[120:, :, 0] = 190
    img[120:, :, 1] = 170
    img[120:, :, 2] = 110
    cv2.line(img, (40, 120), (280, 120), (0, 0, 0), 3)
    cv2.putText(img, "DA", (110, 165), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.circle(img, (60, 60), 6, (0, 0, 0), -1)
    letters_mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 120).astype(np.uint8) * 255
    assert try_flat_interior_letters_fill(img, letters_mask) is None


def test_eligible_letter_component_predicate_boundaries() -> None:
    from app.inpaint.smart_fill import _is_eligible_letter_component

    # Specks below the area floor never count.
    assert not _is_eligible_letter_component(7, 3, 3, 320, 240)
    assert _is_eligible_letter_component(8, 3, 3, 320, 240)
    # Thin wide/tall arcs are rim ink; solid or small components count.
    assert not _is_eligible_letter_component(100, 200, 100, 320, 240)
    assert not _is_eligible_letter_component(100, 100, 200, 320, 240)
    assert _is_eligible_letter_component(100, 20, 20, 320, 240)
    # Boundaries are exclusive: ratio == 0.12 and width == 50% still count.
    assert _is_eligible_letter_component(120, 200, 5, 320, 240)
    assert _is_eligible_letter_component(100, 160, 100, 320, 240)


def test_flat_interior_letters_fill_ignores_specks_and_border_ink_in_coverage() -> None:
    from app.inpaint.smart_fill import try_flat_interior_letters_fill

    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.putText(img, "HI", (120, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 4, cv2.LINE_AA)
    # Border-touching bar (rim ink) plus many sub-8px specks: neither class
    # may count against the coverage guard, so the glyph fill must proceed.
    cv2.rectangle(img, (0, 0), (319, 10), (0, 0, 0), -1)
    for i in range(80):
        x, y = 10 + (i % 16) * 19, 180 + (i // 16) * 10
        cv2.rectangle(img, (x, y), (x + 1, y + 1), (0, 0, 0), -1)
    letters_mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 120).astype(np.uint8) * 255
    res = try_flat_interior_letters_fill(img, letters_mask)
    assert res is not None
    _fill_bgr, fill_mask = res
    assert not fill_mask[:2, :].any()


def test_flat_interior_letters_fill_erases_text_and_keeps_spiky_rim() -> None:
    from app.inpaint.smart_fill import try_flat_interior_letters_fill

    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    # Draw a dark bubble outline around the perimeter and dark text in the middle.
    cv2.ellipse(img, (160, 120), (145, 105), 0, 0, 360, (0, 0, 0), 4)
    cv2.putText(img, "STOP!", (85, 132), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 5, cv2.LINE_AA)
    letters_mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 120).astype(np.uint8) * 255
    res = try_flat_interior_letters_fill(img, letters_mask)
    assert res is not None
    fill_bgr, fill_mask = res
    assert np.all(fill_bgr >= 245)
    out = img.copy()
    out[fill_mask] = fill_bgr
    # Center text is erased to white, while the dark outer outline stays intact.
    assert int((cv2.cvtColor(out[95:145, 70:250], cv2.COLOR_BGR2GRAY) < 200).sum()) == 0
    assert int((cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) < 50).sum()) > 1000
