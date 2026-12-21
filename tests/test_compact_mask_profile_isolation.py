"""Profile dilation parameters must apply to the compact-bubble mask path too."""
from __future__ import annotations

import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.mask_builder import build_mask


def _bubble_box(letters: np.ndarray, *, with_bubble: bool) -> BubbleBox:
    bm = {
        "bbox": [20, 20, 120, 100], "cx": 70, "cy": 60,
        "rows": [[[0, 100]] for _ in range(24)], "kind": "bubble",
    } if with_bubble else None
    return BubbleBox(
        50, 50, 90, 70, 0.9, letters.copy(),
        source_model="kiuyha-tuned-nextleg.onnx",
        mask_source="text_segmenter", source_role="text_segmenter",
        semantic_type="free_text", safe_to_inpaint=True,
        letters=letters > 0, bubble_mask=bm,
    )


def _mask(letters: np.ndarray) -> np.ndarray:
    return np.zeros((20, 40), dtype=np.uint8)


def _letters() -> np.ndarray:
    letters = _mask(None)
    letters[8:12, 18:22] = 255
    return letters


def _build(image: np.ndarray, *, with_bubble: bool):
    letters = _letters()
    box = _bubble_box(letters, with_bubble=with_bubble)
    return build_mask(
        image.shape[:2], [box], image,
        clamp_compact_bubbles=with_bubble,
        allow_dilation_escalation=False,
        base_kernel_size=5,
    )


def test_compact_bubble_dilation_honors_profile_kernel_and_escalation():
    smooth = np.full((120, 140, 3), 240, dtype=np.uint8)
    gradient = np.linspace(180, 255, 140, dtype=np.uint8)[None, :, None]
    gradient = np.repeat(np.broadcast_to(gradient, (120, 140, 1)), 3, axis=2)
    for image in (smooth, gradient):
        plain = _build(image, with_bubble=False)
        compact = _build(image, with_bubble=True)
        assert np.array_equal(compact, plain)
