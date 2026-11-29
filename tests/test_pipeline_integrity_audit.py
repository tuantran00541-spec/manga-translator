from __future__ import annotations

import numpy as np

from app.detector.boxes import BubbleBox, _merge_mask_evidence
from app.inpaint.cleanup_verification import verify_cleanup
from app.image_io import encode_mask
from app.routers.translation import _duplicate_reason
from app.translation.cost import usage_cost_usd
from app.text_objects import ensure_page_text_objects


def test_unverified_mask_cannot_inherit_destructive_authority():
    a = np.zeros((20, 20), np.uint8)
    b = a.copy()
    a[2:5, 2:5] = 255
    b[10:18, 10:18] = 255
    merged = _merge_mask_evidence([
        BubbleBox(0, 0, 20, 20, .9, a, safe_to_inpaint=True),
        BubbleBox(0, 0, 20, 20, .8, b, safe_to_inpaint=False),
    ])
    assert merged.safe_to_inpaint
    assert np.array_equal(merged.mask, a)


def test_final_cleanup_detects_retained_source_ink():
    raw = np.full((30, 30, 3), 255, np.uint8)
    raw[5:20, 5:8] = 0
    seed = np.zeros((30, 30), np.uint8)
    seed[5:20, 5:8] = 255
    page = {"boxes": [{"id": "a", "x1": 0, "y1": 0, "x2": 30, "y2": 30,
                       "safe_to_inpaint": True, "letters_mask": encode_mask(seed)}]}
    verify_cleanup(page, raw, raw.copy())
    assert not page["cleanup_verified"]
    assert page["residue_regions"][0]["box_id"] == "a"
    verify_cleanup(page, raw, np.full_like(raw, 255))
    assert page["cleanup_verified"] and not page["residue_regions"]


def test_disjoint_repeated_dialogue_is_not_duplicate():
    assert _duplicate_reason("Đi!", "Go!", [0, 0, 20, 20], "Đi!", "Go!", [40, 0, 60, 20]) is None
    assert _duplicate_reason("Đi!", "Go!", [0, 0, 20, 20], "Đi!", "Go!", [0, 0, 20, 20]) == "overlap"


def test_missing_usage_is_not_free():
    assert usage_cost_usd({}) is None
    assert usage_cost_usd({"prompt_tokens": 0}) is None
    assert usage_cost_usd({"prompt_tokens": 0, "completion_tokens": 0}) == 0


def test_partial_source_loss_preserves_translation_and_marks_review():
    region = {"x1": 0, "y1": 0, "x2": 20, "y2": 20}
    obj = {"id": "o", "auto_generated": True, "source_boxes": ["a", "b"],
           "region": region, "translation": "Both fragments"}
    page = {"boxes": [{"id": "a", **region, "ocr_eligible": True}], "text_objects": [obj]}
    ensure_page_text_objects(page)
    assert obj["partially_missing"] == ["b"]
    assert not obj.get("source_missing")
    assert obj["translation"] == "Both fragments"
