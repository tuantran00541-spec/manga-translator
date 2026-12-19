from __future__ import annotations

import cv2
import numpy as np

from app.inpaint.cleanup_verification import retained_source_ink_stats


def _bright_bubble_fixture():
    raw = np.full((200, 200, 3), 30, dtype=np.uint8)
    clean = raw.copy()
    cv2.rectangle(raw, (20, 20), (180, 180), (255, 255, 255), -1)
    cv2.rectangle(clean, (20, 20), (180, 180), (255, 255, 255), -1)
    for y in (55, 80, 105, 130, 155):
        cv2.line(raw, (40, y), (160, y), (0, 0, 0), 5)
    bm = {"kind": "bubble", "bbox": [20, 20, 180, 180],
          "pixel_spans": [[0, 160, [[0, 160]]]]}
    return raw, clean, bm


def test_bright_bubble_clean_is_not_retained_ink():
    raw, clean, bm = _bright_bubble_fixture()
    old = retained_source_ink_stats(raw, clean, (0, 0, 200, 200))
    assert old is not None and old[2] > 15000
    new = retained_source_ink_stats(raw, clean, (0, 0, 200, 200), bubble_mask=bm)
    assert new is not None
    assert new[2] < 5000
    assert new[3] / max(1, new[2]) < 0.05


def test_dark_bubble_white_text_is_detected():
    raw = np.full((200, 200, 3), 30, dtype=np.uint8)
    clean = raw.copy()
    cv2.rectangle(raw, (30, 30), (170, 170), (20, 20, 20), -1)
    cv2.rectangle(clean, (30, 30), (170, 170), (20, 20, 20), -1)
    for y in (60, 85, 110, 135):
        cv2.line(raw, (45, y), (155, y), (250, 250, 250), 5)
    bm = {"kind": "bubble", "bbox": [20, 20, 180, 180],
          "pixel_spans": [[0, 160, [[0, 160]]]]}
    st = retained_source_ink_stats(raw, clean, (0, 0, 200, 200), bubble_mask=bm)
    assert st is not None
    _, fg, ink, retained, _ = st
    assert ink > 1000
    assert retained == 0
    assert fg.any()
