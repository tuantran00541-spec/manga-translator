"""Merged border-protected display clusters split into unlike pieces.

Case: Grand Duke ch4 p49 merged a 502px SFX outline run and the 78/79px
PLEASE LET GO dialogue (gap 233px) into one border-protected box; the
paper-paint clean blobbed the art and erased the dialogue.
"""
from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from app.detector.boxes import BubbleBox
from app.detector.display_split import (
    enclosure_share,
    filled_silhouette,
    has_display_cluster_split,
    split_display_letters,
)
from app.manifest_utils import assign_stable_detector_box_ids
from app.page_processing import _is_merged_display_record, _segment_pieces


def _p49_like_letters() -> np.ndarray:
    letters = np.zeros((1200, 900), bool)
    letters[100:602, 100:600] = True          # 502px SFX run
    letters[835:913, 150:390] = True          # 78px dialogue line
    letters[915:994, 150:390] = True          # 79px dialogue line
    letters[:, ::4] = False                   # glyph-like stripes
    return letters


def _p37_like_letters() -> np.ndarray:
    letters = np.zeros((1100, 800), bool)
    y = 50
    for i in range(11):
        h = 37 + i % 10
        letters[y:y + h, 100:700] = True
        y += h + (125 if i == 5 else 12)      # wide gap, uniform lines
    letters[:, ::4] = False
    return letters


def test_synthetic_merged_display_splits_in_two():
    letters = _p49_like_letters()
    pieces = split_display_letters(letters, letters)
    assert pieces is not None and len(pieces) == 2
    big, small = pieces
    assert big["glyph_height"] == 502
    assert small["glyph_height"] == 79
    # Dialogue piece rect = letters bbox + one glyph height of reach.
    assert small["rect"] == (71, 756, 469, 1073)
    assert int(small["letters"].sum()) == int(letters[835:994].sum())
    assert int(big["letters"].sum()) == int(letters[:602].sum())


def test_uniform_lines_with_wide_gap_stay_whole():
    assert not has_display_cluster_split(_p37_like_letters())
    assert split_display_letters(_p37_like_letters()) is None


def test_enclosure_separates_bubble_from_art():
    image = np.full((600, 600, 3), 255, np.uint8)
    image[:, 300:] = (180, 120, 60)           # art half
    letters = np.zeros((600, 600), bool)
    letters[100:180, 80:220] = True
    letters[100:180, 380:520] = True
    letters[:, ::4] = False
    bubble = np.zeros((600, 600), bool)
    bubble[100:180, 80:220] = letters[100:180, 80:220]
    art = np.zeros((600, 600), bool)
    art[100:180, 380:520] = letters[100:180, 380:520]
    assert enclosure_share(image, bubble[80:200, 60:240], (60, 80)) >= 0.85
    assert enclosure_share(image, art[80:200, 360:540], (360, 80)) < 0.85


def test_filled_silhouette_closes_outline_glyph():
    letters = np.zeros((200, 200), bool)
    cv2.rectangle(letters.view(np.uint8), (40, 40), (160, 160), 1, 6)
    filled = filled_silhouette(letters)
    assert filled[100, 100]
    assert int(filled.sum()) > int(letters.sum()) * 3


def test_segment_pieces_normalizes_contracts():
    box = BubbleBox(0, 0, 10, 10, 0.9)
    assert _segment_pieces(None) == []
    assert _segment_pieces([]) == []
    assert _segment_pieces(box) == [box]
    assert _segment_pieces([box, None]) == [box]


def test_merged_display_record_invalidation():
    from app.image_io import encode_mask

    letters = _p49_like_letters()
    rec = {
        "mask_source": "border_protected_display",
        "letters_mask": encode_mask(letters.astype(np.uint8) * 255),
    }
    assert _is_merged_display_record(rec)
    uniform = {
        "mask_source": "border_protected_display",
        "letters_mask": encode_mask(_p37_like_letters().astype(np.uint8) * 255),
    }
    assert not _is_merged_display_record(uniform)
    assert not _is_merged_display_record({**rec, "mask_source": "text_segmenter"})


def test_split_primary_inherits_parent_identity():
    existing = [{
        "id": "box_parent", "x1": 0, "y1": 1331, "x2": 900, "y2": 2449,
        "origin": "detector",
    }]
    dialogue = {
        "x1": 73, "y1": 2071, "x2": 466, "y2": 2388,
        "_split_primary": True, "_split_parent": [0, 1331, 900, 2449],
    }
    sfx = {"x1": 0, "y1": 1335, "x2": 700, "y2": 1997}
    assign_stable_detector_box_ids([dialogue, sfx], copy.deepcopy(existing))
    assert dialogue["id"] == "box_parent"
    assert sfx["id"] != "box_parent"


class _FakeDetector:
    """segment_boxes returning a split expansion for one stored box."""

    def __init__(self, pieces):
        self._pieces = pieces

    def segment_boxes(self, image, boxes):
        return [self._pieces for _ in boxes]

    def last_metrics(self):
        return {}


def test_segment_expansion_primary_keeps_record_sibling_is_fresh(tmp_path):
    from PIL import Image

    from app.pipeline import ChapterPipeline

    image = np.full((2511, 900, 3), 255, np.uint8)
    img_path = tmp_path / "page.png"
    Image.fromarray(image).save(img_path)

    def piece(rect, mask_source, primary=False):
        x1, y1, x2, y2 = rect
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        mask[10:-10, 10:-10] = 255
        letters = np.zeros((y2 - y1, x2 - x1), bool)
        letters[20:-20:3, 20:-20] = True
        box = BubbleBox(
            x1, y1, x2, y2, 0.51, mask, source_model="kiuyha",
            class_name="text", semantic_type="free_text",
            mask_source=mask_source, safe_to_inpaint=True,
            ocr_eligible=True, source_role="text_segmenter",
            letters=letters, core=rect,
            bubble_mask={"kind": "bubble", "bbox": list(rect), "rows": []}
            if primary else None,
        )
        if primary:
            box.split_primary = True
        return box

    sfx = piece((0, 1335, 700, 1997), "text_segmenter")
    dialogue = piece((73, 2071, 466, 2388), "border_protected_display", primary=True)
    proposal = BubbleBox(
        660, 1975, 740, 2070, 0.51, None, source_model="kiuyha",
        class_name="text", semantic_type="text",
        mask_source="display_cluster_residual", safe_to_inpaint=False,
        ocr_eligible=True, needs_review=True, source_role="text_proposal",
        deferred_reason="uncovered_display_region", core=(660, 1975, 740, 2070),
    )
    pipe = ChapterPipeline.__new__(ChapterPipeline)
    from types import SimpleNamespace

    pipe._inpainter = SimpleNamespace(
        lama_model_path=None, session_loaded=False, dynamic_lama=False,
        serialized_inference=False, _prefer_dynamic=False,
        last_metrics=lambda: {},
        inpaint=lambda img, boxes, **kw: img.copy(),
    )
    fake = _FakeDetector([sfx, dialogue, proposal])
    pipe._write_page_cleanup = lambda res, *a, **kw: res.__setitem__(
        "balloons", [])

    from app.image_io import encode_mask

    letters = _p49_like_letters()
    stored = {
        "id": "box_6e2273a970604729", "x1": 0, "y1": 1331, "x2": 900,
        "y2": 2449, "confidence": 0.514, "mask": encode_mask(
            np.ones((1118, 900), np.uint8) * 255),
        "letters_mask": encode_mask(
            np.pad(letters, ((0, 0), (0, 0)))[:1118].astype(np.uint8) * 255),
        "mask_source": "border_protected_display", "safe_to_inpaint": True,
        "ocr_eligible": True, "source_model": "kiuyha",
        "class_name": "text", "semantic_type": "free_text",
        "source_role": "text_segmenter", "origin": "detector",
    }
    result = pipe._process_page(
        img_path, tmp_path, existing_boxes=[stored], pre_detected=True,
        detector=fake,
    )
    boxes = result["boxes"]
    assert len(boxes) == 3
    by_id = {b["id"]: b for b in boxes}
    kept = by_id["box_6e2273a970604729"]
    assert (kept["x1"], kept["y1"], kept["x2"], kept["y2"]) == (73, 2071, 466, 2388)
    assert kept["mask_source"] == "border_protected_display"
    siblings = [b for b in boxes if b["id"] != "box_6e2273a970604729"]
    assert {(b["x1"], b["y1"]) for b in siblings} == {(0, 1335), (660, 1975)}
    residual = next(b for b in siblings if b["x1"] == 660)
    assert residual["needs_review"] and not residual["safe_to_inpaint"]
    assert residual["deferred_reason"] == "uncovered_display_region"
