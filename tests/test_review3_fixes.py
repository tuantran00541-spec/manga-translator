"""Review 3 (2026-12-23): parallel-clean preserve parity, ledger pre-plan cap,
deferred-CTD residual net + missing-glyph resume flag."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.ai_mode.chapter_flow import _collect_pass1_skip_and_preserve
from app.detector.boxes import BubbleBox
from app.pipeline import ChapterPipeline
from app.translation.request_ledger import (
    PREPLAN_REQUEST_LIMIT,
    PREPLAN_STAGES,
    RequestLedger,
    RequestLimitReached,
)


def _item(**kw):
    base = dict(page_index=0, obj_id="o1", kind="skip", raw_text="", l1_done=True)
    base.update(kw)
    return SimpleNamespace(**base)


def _obj(**kw):
    base = {
        "id": "o1",
        "source_boxes": ["b1"],
        "region": {"x1": 1, "y1": 2, "x2": 30, "y2": 40},
    }
    base.update(kw)
    return base


def _collect(items, objs):
    return _collect_pass1_skip_and_preserve(items, {0: objs}, {0})


def test_pass1_collect_preserves_strict_credit_instead_of_cleaning():
    # Academy ch5 p000/p086: erasing credit half-worked and smeared;
    # strict credit judged skip/sfx/title is preserved from the start,
    # even with detector bubble evidence or real ink.
    for raw in (
        "asurascans.com",
        "TL | SHOUNEN",
        "Read at",
        "for the fastest releases",
        "CONTINUE READING THE NOVEL AT ASURASCANS.COM/NOVELS",
        "Join Our Discord\nAsura.gg/discord",
    ):
        skip, preserve = _collect(
            [_item(kind="skip", raw_text=raw)],
            {"o1": _obj(verified_balloon=True, container="bubble")},
        )
        assert skip == {0: {"b1"}}, raw
        assert len(preserve[0]) == 1, raw


def test_pass1_collect_credit_text_as_dialogue_still_cleans():
    # Kind gate: a dialogue verdict mentioning a scans domain is story
    # text — no skip-clean, no preserve (it must translate + clean).
    for kind in ("speech", "narration", "system", "ui"):
        skip, preserve = _collect(
            [_item(kind=kind, raw_text="Check asurascans.com")], {"o1": _obj()}
        )
        assert skip == {} and preserve == {}, kind


def test_pass1_collect_loose_watermark_word_still_cleans():
    # Loose watermark regex matches story words; without the strict
    # whole-read credit shape a skip verdict on ink still cleans.
    skip, preserve = _collect(
        [_item(kind="skip", raw_text="the void thunder zero night")],
        {"o1": _obj()},
    )
    assert skip == {} and preserve == {}


def test_pass1_collect_skips_not_l1_done():
    skip, preserve = _collect([_item(l1_done=False)], {"o1": _obj()})
    assert skip == {} and preserve == {}


def test_pass1_collect_skips_i_t3_skipped_ink_and_bubble():
    skip, preserve = _collect(
        [_item()], {"o1": _obj(i_t3_skipped_ink=True)}
    )
    assert skip == {} and preserve == {}
    skip, preserve = _collect(
        [_item(kind="sfx", raw_text="BOOM")],
        {"o1": _obj(verified_balloon=True)},
    )
    assert skip == {} and preserve == {}


def test_pass1_collect_skip_with_ink_not_preserved():
    # Post-Pass-2: skip + real ink + non-dialogue kind -> i_t3_skipped_ink,
    # never a preserve region.
    skip, preserve = _collect(
        [_item()], {"o1": _obj(source_stroke_cov=0.5)}
    )
    assert skip == {} and preserve == {}


def test_pass1_collect_art_sfx_translated_plain_skip_preserved():
    # Academy ch5 flip: SFX is reader content, never skip-clean/preserve.
    skip, preserve = _collect(
        [_item(kind="sfx", raw_text="BOOM")], {"o1": _obj()}
    )
    assert skip == {} and preserve == {}
    skip, preserve = _collect([_item()], {"o1": _obj()})
    assert skip == {0: {"b1"}} and len(preserve[0]) == 1


def test_pass1_collect_readable_title_preserve_only_and_sfx_speech_nothing():
    skip, preserve = _collect(
        [_item(kind="title", raw_text="Episode 1 The Return")], {"o1": _obj()}
    )
    assert skip == {} and len(preserve[0]) == 1
    skip, preserve = _collect(
        [_item(kind="sfx", raw_text="what are you doing here")], {"o1": _obj()}
    )
    assert skip == {} and preserve == {}


def test_pass1_collect_speech_empty_not_preserved():
    skip, preserve = _collect(
        [_item(kind="speech", raw_text="")], {"o1": _obj()}
    )
    assert skip == {} and preserve == {}


def test_ledger_preplan_cap():
    assert "format_classifier" in PREPLAN_STAGES
    ledger = RequestLedger()
    ledger.seal_until_plan()
    for _ in range(PREPLAN_REQUEST_LIMIT):
        with ledger.admission("ai_mode:format_classifier"):
            pass
    with pytest.raises(RequestLimitReached):
        with ledger.admission("ai_mode:format_classifier"):
            pass
    # configure_chapter still accepts pre-plan records only.
    ledger2 = RequestLedger()
    ledger2.seal_until_plan()
    with ledger2.admission("ai_mode:format_classifier"):
        pass
    ledger2.record(
        caller="ai_mode:format_classifier", provider_id="x", model="y",
        attempt=1, elapsed_ms=1,
    )
    ledger2.configure_chapter(
        budget_usd=1.0, tracks_cost=False, cancel_check=lambda: False
    )


class _DeferredDetector:
    def __init__(self, seg_result, page_leftover=None):
        self._seg = seg_result
        self._page_leftover = page_leftover
        self.page_leftover_calls = 0

    @staticmethod
    def last_metrics():
        return {}

    def segment_boxes(self, image, boxes):
        return [self._seg for _ in boxes]

    def leftover_boxes(self, image, targets):
        return []

    def page_leftover_boxes(self, image):
        self.page_leftover_calls += 1
        return [self._page_leftover] if self._page_leftover is not None else []


class _Inpainter:
    lama_model_path = None
    session_loaded = False
    _prefer_dynamic = False
    serialized_inference = False

    @staticmethod
    def inpaint(image, boxes, **_kwargs):
        out = image.copy()
        for box in boxes:
            if box.mask is None:
                continue
            region = out[box.y1:box.y2, box.x1:box.x2]
            region[box.mask > 127] = 200
        return out

    @staticmethod
    def inpaint_mask(image, _mask, **_kwargs):
        return image.copy()

    @staticmethod
    def last_metrics():
        return {}


def _deferred_pipeline(tmp_path, detector):
    image = np.full((60, 80, 3), 200, np.uint8)
    image[15:25, 14:26] = 10
    image_path = tmp_path / "page.png"
    assert cv2.imwrite(str(image_path), image)
    pipeline = ChapterPipeline.__new__(ChapterPipeline)
    pipeline._detector = detector
    pipeline._inpainter = _Inpainter()
    existing = [{
        "id": "b1", "x1": 10, "y1": 10, "x2": 40, "y2": 30,
        "confidence": 0.9, "mask_source": "kiuyha_fast",
        "safe_to_inpaint": False, "ocr_eligible": True,
        "source_model": "kiuyha", "class_id": 0, "class_name": "text",
        "semantic_type": "free_text", "source_role": "text_proposal",
    }]
    return pipeline, image_path, existing


def test_deferred_seg_none_clears_detect_fast_done(tmp_path):
    detector = _DeferredDetector(None)
    pipeline, image_path, existing = _deferred_pipeline(tmp_path, detector)
    result = pipeline._process_page(
        image_path, tmp_path, existing_boxes=existing, pre_detected=True
    )
    (box,) = result["boxes"]
    assert box["deferred_reason"] == "missing_glyph_mask"
    assert box["safe_to_inpaint"] is False
    assert box["needs_review"] is True
    assert result["detect_fast_done"] is False


def test_deferred_residual_page_leftover_no_longer_runs(tmp_path):
    mask = np.zeros((20, 30), np.uint8)
    mask[5:15, 4:16] = 255
    seg = BubbleBox(
        10, 10, 40, 30, 0.9, mask, source_role="text_segmenter",
        mask_source="ctd", safe_to_inpaint=True, letters=mask,
    )
    detector = _DeferredDetector(seg)
    pipeline, image_path, existing = _deferred_pipeline(tmp_path, detector)
    pipeline._process_page(
        image_path, tmp_path, existing_boxes=existing, pre_detected=True
    )
    assert detector.page_leftover_calls == 0
