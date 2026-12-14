"""Regression tests for the silent-failure audit fixes.

These cover the system-intersection failures where a module reports success
while content or state was silently lost, altered or overspent.
"""
from __future__ import annotations

import asyncio
import json

import cv2
import numpy as np
import pytest
from PIL import Image

import app.ai_mode.job as ai_job
from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS
from app.translation.vision import VisionPageTranslator, VisionTranslationResult

CHAPTER = "a1b2c3d5"


def test_a_small_preserve_region_cannot_swallow_a_mostly_outside_object():
    from app.region_policy import text_object_in_preserve_region

    # A long two-line object whose centre lands inside a small preserve region
    # used to be skipped entirely even though 80% of its lettering was outside.
    page = {"preserve_regions": [{"x1": 90, "y1": 90, "x2": 110, "y2": 110}]}
    obj = {"region": {"x1": 0, "y1": 0, "x2": 200, "y2": 100}}
    assert text_object_in_preserve_region(page, obj) is False

    # The same region holding the majority of the object does protect it.
    page = {"preserve_regions": [{"x1": 0, "y1": 0, "x2": 150, "y2": 110}]}
    assert text_object_in_preserve_region(page, obj) is True

    # A preserve region only touching the edge is not enough, even for the centre.
    page = {"preserve_regions": [{"x1": 190, "y1": 0, "x2": 200, "y2": 100}]}
    assert text_object_in_preserve_region(page, obj) is False


def test_batch_translation_attributes_unboxed_boxes_to_their_slice(tmp_path, monkeypatch):
    original, clean = tmp_path / "o.png", tmp_path / "c.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "white").save(clean)
    prompts = []

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "translations": [{"id": "1", "translated_text": "Chào", "source": "hi"},
                                  {"id": "2", "translated_text": "Tạm biệt", "source": "bye"}],
                "unboxed": [{"x1": 100, "y1": 500, "x2": 900, "y2": 600, "slice": 1},
                             {"x1": 100, "y1": 500, "x2": 900, "y2": 600, "slice": 2},
                             {"x1": 100, "y1": 500, "x2": 900, "y2": 600, "slice": 9}]})}}],
                "usage": {}}

    def fake_post(url, **kwargs):
        prompts.append(kwargs["json"]["messages"][-1]["content"])
        return Response()

    monkeypatch.setattr("app.translation.vision.requests.post", fake_post)
    out = VisionPageTranslator(PROVIDERS["openai"], "vision-test").translate_pages_batch(
        [
            {"page_index": 0, "original_path": original, "cleaned_path": clean,
             "items": [{"id": "text_1", "text": "hi", "region": [20, 20, 200, 120]}]},
            {"page_index": 1, "original_path": original, "cleaned_path": clean,
             "items": [{"id": "text_2", "text": "bye", "region": [20, 20, 200, 120]}]},
        ],
        api_key="k", source_lang="en", target_lang="vi", slice_total=2)

    text = next(part["text"] for part in prompts[0] if part["type"] == "text" and "unboxed" in part["text"])
    assert 'Every unboxed entry must carry "slice"' in text, "the batch prompt must demand slice attribution"
    assert out[0].unboxed == ((40, 300, 361, 361),), "slice 1's box lands on page 0"
    assert out[1].unboxed == ((40, 300, 361, 361),), "slice 2's box lands on page 1"


def test_deferred_memory_only_applies_updates_after_the_commit_accepts_them():
    from app.translation.context import ChapterMemory, DeferredChapterMemory

    memory = ChapterMemory("", {})
    deferred = DeferredChapterMemory(memory)
    deferred.update(1, {"speakers": {"a": "Ta"}}, {"a": "Xin chào"}, ["a"])
    assert memory.snapshot(settled=False)["recent_lines"] == [], "buffered, not applied yet"
    assert deferred.snapshot(settled=False)["recent_lines"] == [], "prompts also see committed state only"
    deferred.commit()
    assert memory.snapshot(settled=False)["recent_lines"][0]["text"] == "Xin chào"

    rolled = DeferredChapterMemory(memory)
    rolled.update(2, {}, {"b": "Tạm biệt"}, ["b"])
    rolled.rollback()
    assert len(memory.snapshot(settled=False)["recent_lines"]) == 1, "rejected answers never enter memory"


def test_auto_restore_requires_review_even_if_object_is_preserved():
    from app.editorial_gate import editorial_preflight
    region = {"x1": 0, "y1": 0, "x2": 100, "y2": 100}
    obj = {"id": "a", "region": region, "translation": "Hello"}
    page = {"text_objects": [obj], "preserve_regions": [region],
            "auto_restore_reviews": [{"region": region, "object_ids": ["a"], "reason": "render_failure"}]}
    assert "auto_restore_unreviewed" in {b["kind"] for b in editorial_preflight({"pages": [page]})["blockers"]}
    obj.update(human_reviewed=True, editorial_disposition="preserve")
    assert editorial_preflight({"pages": [page]})["ok"]


def test_overlap_gate_requires_text_and_geometry_not_just_geometry():
    from app.editorial_gate import editorial_preflight
    rect = {"x1": 0, "y1": 0, "x2": 100, "y2": 100}
    dropped = {"id": "a", "region": rect, "overlap_dropped": True,
               "overlap_dropped_translation": "Không được đi", "overlap_keeper_id": "b"}
    unrelated = {"id": "b", "region": rect, "translation": "Đi ngay"}
    assert "overlap_drop_unaccounted" in {b["kind"] for b in editorial_preflight(
        {"pages": [{"text_objects": [dropped, unrelated]}]})["blockers"]}


def test_partial_deferred_commit_does_not_teach_rejected_lines_or_characters():
    from app.translation.context import ChapterMemory, DeferredChapterMemory
    memory = ChapterMemory()
    deferred = DeferredChapterMemory(memory)
    deferred.update(3, {"characters": [{"name": "wrong", "note": "guess"}]},
                    {"same": "Wrong"}, ["same"])
    deferred.update(2, {"characters": [{"name": "guess", "note": "not accepted"}]},
                    {"same": "Accepted", "rejected": "Bad"}, ["same", "rejected"])
    deferred.commit({2: {"same"}})
    result = memory.snapshot(settled=False)
    assert [line["text"] for line in result["recent_lines"]] == ["Accepted"]
    assert result["characters"] == []


def test_chapter_memory_orders_by_slice_not_completion():
    from app.translation.context import ChapterMemory
    memory = ChapterMemory()
    memory.update(4, {}, {"a": "Later"}, ["a"])
    memory.update(1, {}, {"b": "Earlier"}, ["b"])
    assert [line["slice"] for line in memory.snapshot()["recent_lines"]] == [1, 4]


def test_replacing_font_at_same_path_invalidates_loaded_font(tmp_path):
    import shutil
    from app.render.font_catalog import load_font_catalog
    from app.render.font_metrics import get_font_object
    fonts = [r.path for r in load_font_catalog().records if r.path.is_file()]
    assert len(fonts) >= 2
    path = tmp_path / "test.ttf"
    shutil.copyfile(fonts[0], path)
    first = get_font_object(str(path), 28)
    shutil.copyfile(fonts[-1], path)
    second = get_font_object(str(path), 28)
    assert first is not second


def test_ocr_identity_observes_weight_changes_without_restart(tmp_path, monkeypatch):
    from app.ocr.identity import engine_identity
    monkeypatch.setenv("PADDLE_PDX_CACHE_HOME", str(tmp_path))
    directory = tmp_path / "official_models" / "PP-OCRv6_small_rec"
    directory.mkdir(parents=True)
    weights = directory / "inference.pdiparams"
    weights.write_bytes(b"original")
    before = engine_identity("ja", tier="small")
    weights.write_bytes(b"replacement weights")
    assert before != engine_identity("ja", tier="small")


def test_deepseek_default_chapter_ledger_works_without_env_bound(monkeypatch):
    from app.translation.request_ledger import RequestLedger

    monkeypatch.delenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", raising=False)
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.30, tracks_cost=True, cancel_check=lambda: False,
        provider_id="deepseek", model="deepseek-chat",
    )
    assert ledger.can_send()

    class _Resp:
        status_code = 200
        headers = {}
        def json(self):
            return {"usage": {"prompt_tokens": 1000, "completion_tokens": 200}}

    with ledger.admission("translation", provider_id="deepseek", model="deepseek-chat"):
        ledger.record(
            caller="translation", provider_id="deepseek", model="deepseek-chat",
            attempt=1, elapsed_ms=10, response=_Resp(),
        )
    # Authoritative DeepSeek pricing should not permanently lock the full attempt bound.
    assert ledger.budget_spent() < 0.01
    assert ledger.can_send()


def test_join_stacked_lines_merges_ocr_text_for_editorial_gate():
    from app.ai_mode.seams import join_stacked_lines
    from app.editorial_gate import apply_review_disposition, apply_script_review, editorial_preflight

    manifest = {
        "pages": [{
            "boxes": [
                {"id": "b1", "x1": 10, "y1": 10, "x2": 110, "y2": 40, "safe_to_inpaint": True, "ocr_eligible": True},
                {"id": "b2", "x1": 10, "y1": 44, "x2": 110, "y2": 74, "safe_to_inpaint": True, "ocr_eligible": True},
            ],
            "text_objects": [
                {"id": "t1", "source_boxes": ["b1"], "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 40},
                 "ocr_text": "FIRST LINE", "translation": ""},
                {"id": "t2", "source_boxes": ["b2"], "region": {"x1": 10, "y1": 44, "x2": 110, "y2": 74},
                 "ocr_text": "SECOND LINE", "translation": ""},
            ],
        }]
    }
    assert join_stacked_lines(manifest, [0]) == 1
    top = manifest["pages"][0]["text_objects"][0]
    assert "FIRST LINE" in top["ocr_text"] and "SECOND LINE" in top["ocr_text"]
    top["translation"] = "Dòng một và dòng hai"
    preflight = editorial_preflight(manifest)
    assert "join_content_unaccounted" not in {b["kind"] for b in preflight["blockers"]}

    # Dropped objects and script-reviewed objects must clear translation_language_unreviewed / partial_source_missing.
    dropped_manifest = {
        "pages": [{
            "boxes": [{"id": "b1", "x1": 10, "y1": 10, "x2": 110, "y2": 40, "safe_to_inpaint": True, "ocr_eligible": True}],
            "text_objects": [{
                "id": "t1", "source_boxes": ["b1"], "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 40},
                "ocr_text": "こんにちは", "translation": "こんにちは",
                "translation_language_issue": True, "partially_missing": True,
            }],
        }]
    }
    apply_review_disposition(dropped_manifest["pages"][0], "b1", editorial_disposition="noise")
    dropped_kinds = {b["kind"] for b in editorial_preflight(dropped_manifest)["blockers"]}
    assert "translation_language_unreviewed" not in dropped_kinds
    assert "partial_source_missing" not in dropped_kinds

    reviewed_manifest = {
        "pages": [{
            "boxes": [{"id": "b1", "x1": 10, "y1": 10, "x2": 110, "y2": 40, "safe_to_inpaint": True, "ocr_eligible": True}],
            "text_objects": [{
                "id": "t1", "source_boxes": ["b1"], "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 40},
                "ocr_text": "こんにちは", "translation": "こんにちは",
                "translation_language_issue": True, "partially_missing": True,
            }],
        }]
    }
    apply_script_review(reviewed_manifest["pages"][0], "t1", reviewed=True)
    reviewed_kinds = {b["kind"] for b in editorial_preflight(reviewed_manifest)["blockers"]}
    assert "translation_language_unreviewed" not in reviewed_kinds
    assert "partial_source_missing" not in reviewed_kinds


def test_matching_font_px_handles_cascade_spec_without_missing_grapheme_crash():
    import json
    from app.config import DEFAULT_FONT
    from app.render.font_metrics import _CASCADE_PREFIX
    from app.render.source_size import matching_font_px

    spec = _CASCADE_PREFIX + json.dumps([str(DEFAULT_FONT)])
    assert matching_font_px(spec, 24) >= 12


def test_checkpoint_dir_rejects_parent_traversal():
    import pytest
    from scripts.ai_mode_run import _checkpoint_dir

    with pytest.raises(ValueError):
        _checkpoint_dir("../escape", None)
