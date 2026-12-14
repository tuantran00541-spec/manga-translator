from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# #1 — Passive ensure_text_objects must not wipe rendered PNGs on no-op/meta
# ---------------------------------------------------------------------------


def test_ensure_text_objects_keeps_rendered_png_when_only_metadata_changes(monkeypatch, tmp_path):
    import app.routers.automation as automation
    import app.config as config
    import app.dependencies as deps

    chapter_id = "abcdef12"
    out_dir = tmp_path / "output" / chapter_id
    out_dir.mkdir(parents=True)
    rendered_png = out_dir / "page_000.png"
    rendered_png.write_bytes(b"png-ok")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")

    manifest = {
        "chapter_id": chapter_id,
        "pages": [
            {
                "skipped": False,
                "rendered": True,
                "render_revision": 2,
                "boxes": [{"id": "b1", "x1": 10, "y1": 10, "x2": 110, "y2": 60, "ocr_text": "hello"}],
                "text_objects": [
                    {
                        "id": "text_1",
                        "auto_generated": True,
                        "source_boxes": ["b1"],
                        "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 60},
                        "translation": "Xin chào",
                        "auto_translation": "Xin chào",
                        "translation_source": "minirouter",
                        "source_read": "hello!",
                    }
                ],
            }
        ],
    }
    saved = []
    synced = []
    monkeypatch.setattr(automation, "get_manifest_lock", lambda *_: nullcontext())
    monkeypatch.setattr(automation, "load_manifest_raw", lambda *_: manifest)
    monkeypatch.setattr(automation, "save_manifest_raw", lambda cid, data: saved.append((cid, data)))
    monkeypatch.setattr(deps.pipeline, "_sync_output_dir", lambda cid, data, idxs=None: synced.append((cid, list(idxs or []))))

    # Simulate ensure modifying only metadata (needs_review/source_read_conflict/ocr_confidence),
    # without altering any translated object's rendered text or geometry.
    def _meta_only(page):
        page["text_objects"][0]["needs_review"] = True
        page["text_objects"][0]["source_read_conflict"] = "hello"
        return 0, True

    monkeypatch.setattr(automation, "ensure_page_text_objects", _meta_only)

    res = automation.ensure_text_objects(
        automation.EnsureTextObjectsRequest(chapter_id=chapter_id, page_indices=[0])
    )
    assert res["auto_text_objects"]["changed_pages"] == []
    assert manifest["pages"][0]["rendered"] is True
    assert synced == []
    assert len(saved) == 1
    assert rendered_png.exists()


def test_ensure_page_text_objects_returns_false_on_idempotent_conflict():
    from app.text_objects import ensure_page_text_objects

    page = {
        "boxes": [{"id": "b1", "x1": 10, "y1": 10, "x2": 100, "y2": 60, "ocr_text": "diff ocr"}],
        "text_objects": [
            {
                "id": "text_b1",
                "auto_generated": True,
                "source_boxes": ["b1"],
                "region": {"x1": 10, "y1": 10, "x2": 100, "y2": 60},
                "auto_geometry": {"x1": 10, "y1": 10, "x2": 100, "y2": 60},
                "translation": "Bản dịch ổn",
                "auto_translation": "Bản dịch ổn",
                "translation_source": "minirouter",
                "source_read": "gốc vision",
                "ocr_text": "diff ocr",
                "auto_ocr_text": "old ocr",
                "needs_review": True,
                "source_read_conflict": "diff ocr",
            }
        ],
    }
    created1, changed1 = ensure_page_text_objects(page)
    created2, changed2 = ensure_page_text_objects(page)
    assert (created1, changed1) == (0, False)
    assert (created2, changed2) == (0, False)
    assert page["text_objects"][0]["translation"] == "Bản dịch ổn"


# ---------------------------------------------------------------------------
# #3 — _keep_art records review_reason="kept_art" without blocking preflight
# ---------------------------------------------------------------------------


def test_keep_art_passes_kept_art_reason_and_preflight_allows_it(monkeypatch):
    from app.dependencies import pipeline
    from app.editorial_gate import editorial_preflight
    from tests.test_ai_mode import _runner

    sfx_region = {"x1": 10, "y1": 10, "x2": 60, "y2": 40}
    manifest = {
        "pages": [
            {
                "preserve_regions": [sfx_region],
                "auto_restore_reviews": [{"region": sfx_region, "object_ids": ["sfx"], "reason": "kept_art"}],
                "text_objects": [{"id": "sfx", "region": sfx_region}],
            }
        ]
    }
    captured = []
    monkeypatch.setattr(
        pipeline,
        "preserve_and_reinpaint",
        lambda cid, idx, regs, **kwargs: captured.append((idx, list(regs), dict(kwargs))),
        raising=False,
    )
    runner = _runner(monkeypatch, "translate", {"pages": [{"text_objects": [{"id": "sfx", "region": sfx_region}]}]})
    asyncio.run(runner._keep_art(0, {"art_regions": [sfx_region], "blank_ids": []}))
    assert captured and captured[0][2].get("review_reason") == "kept_art"

    gate = editorial_preflight(manifest)
    assert "auto_restore_unreviewed" not in {b["kind"] for b in gate["blockers"]}


# ---------------------------------------------------------------------------
# #10 & #16 — Legacy guards, glossary.names wiring, consistency truncation split
# ---------------------------------------------------------------------------


def test_legacy_guard_blocks_watermark_and_empty_ocr_hallucination(monkeypatch, tmp_path):
    from app.routers.translation import _guard_and_evaluate_vision_candidate
    import app.config as config

    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    chap_dir = tmp_path / "abc12345"
    chap_dir.mkdir(parents=True)
    blank_img = np.full((240, 320, 3), 255, dtype=np.uint8)
    raw_file = chap_dir / "001.png"
    cv2.imwrite(str(raw_file), blank_img)

    page = {
        "original": str(raw_file),
        "boxes": [
            {"id": "bw", "x1": 10, "y1": 10, "x2": 150, "y2": 40, "confidence": 0.6},
            {"id": "bh", "x1": 10, "y1": 80, "x2": 220, "y2": 140, "confidence": 0.4},
        ],
        "text_objects": [
            {"id": "ow", "source_boxes": ["bw"], "region": {"x1": 10, "y1": 10, "x2": 150, "y2": 40}},
            {"id": "oh", "source_boxes": ["bh"], "region": {"x1": 10, "y1": 80, "x2": 220, "y2": 140}},
        ],
    }

    class _Trans:
        translations = {"ow": "thunderscans.com", "oh": "Câu thoại hoàn toàn bịa ra đây"}
        sources = {"ow": "thunderscans.com", "oh": "오늘 날씨가 정말 좋네요"}
        roles = {"ow": "dialogue", "oh": "dialogue"}

    raw_cache = {}
    val_w, _, _, _, hr_w = _guard_and_evaluate_vision_candidate(
        "abc12345",
        0,
        page,
        page["text_objects"][0],
        {"id": "ow", "text": "", "region": [10, 10, 150, 40]},
        _Trans(),
        {},
        raw_cache,
    )
    assert val_w == "" and hr_w == "watermark"
    assert page["text_objects"][0]["hallucination_blocked"] == "watermark"

    val_h, _, _, _, hr_h = _guard_and_evaluate_vision_candidate(
        "abc12345",
        0,
        page,
        page["text_objects"][1],
        {"id": "oh", "text": "", "region": [10, 80, 220, 140]},
        _Trans(),
        {},
        raw_cache,
    )
    assert val_h == "" and hr_h == "no_glyph_hallucination"
    assert page["text_objects"][1]["hallucination_blocked"] == "no_glyph_hallucination"


def test_consistency_pass_recovers_from_truncated_response_by_splitting(monkeypatch):
    from app.ai_providers import PROVIDERS
    from app.translation.contact_sheet import ContactSheetTranslator

    translator = ContactSheetTranslator(PROVIDERS["openai"], "deepseek/test")
    calls = []

    def _fake_openai(self, *, api_key, messages, max_tokens=33000, task_name="translation", allow_reasoning=True):
        assert max_tokens == 33000
        payload = json.loads(messages[1]["content"])
        lines = payload["lines"]
        calls.append(len(lines))
        if len(lines) > 12:
            raise ValueError("Structured response was truncated")
        return (
            {
                "setting": "murim",
                "person_names_verbatim": ["Cheon Ma"] if lines[0]["id"].endswith(":0") else ["Jin Mu"],
                "glossary": [{"source": "Heavenly Demon", "target": "Thiên Ma"}],
                "fixes": [{"id": lines[0]["id"], "vi": lines[0]["vi"] + "!"}],
                "pronoun_map": [{"character": "Main", "role": "protagonist", "self": "ta"}],
            },
            {"prompt_tokens": 100, "completion_tokens": 50},
            0.002,
        )

    monkeypatch.setattr(ContactSheetTranslator, "_post_openai_json", _fake_openai)
    entries = [
        {"id": f"0:{i}", "page": 1, "kind": "dialogue", "src": f"src {i}", "vi": f"thoại {i}"}
        for i in range(24)
    ]
    res = translator.polish_chapter_consistency(entries, api_key="sk-test")
    assert calls == [24, 12, 12]
    assert res.setting == "murim"
    assert res.person_names_verbatim == ("Cheon Ma", "Jin Mu")
    assert len(res.glossary) == 1
    assert res.fixes == {"0:0": "thoại 0!", "0:12": "thoại 12!"}
    assert res.usage == {"prompt_tokens": 200, "completion_tokens": 100}
    assert abs(float(res.cost_usd or 0.0) - 0.004) < 1e-9


# ---------------------------------------------------------------------------
# #11 — Periodic texture screens (window_grid / fabric_weave / speed_lines)
# ---------------------------------------------------------------------------


def test_detector_rejects_periodic_grid_weave_and_speed_lines_across_scores(monkeypatch):
    import app.detector.kiuyha_detector as kd

    monkeypatch.setattr(kd, "KIUYHA_F2_GL_PERIODIC", True)  # F2 default off; test the gate itself
    monkeypatch.setattr(kd, "KIUYHA_F2_AJ2", True)

    # 1. Window grid 300x200 (conf 0.5930 — higher than old 0.45 cap)
    grid = np.zeros((200, 300), dtype=np.uint8)
    for y in (10, 70, 130, 190):
        grid[y - 2:y + 3, 5:295] = 255
    for x in (10, 100, 200, 290):
        grid[5:195, x - 2:x + 3] = 255
    assert kd._is_periodic_pattern_texture(grid)
    assert not kd._passes_glyph_plausibility((800, 600), (64, 100, 364, 300), grid, grid, 0.593)
    assert not kd._passes_anti_junk(kd.BubbleBox(64, 100, 364, 300, 0.593, mask=grid, letters=grid))

    # 2. Fabric weave 160x160 (conf 0.71)
    weave = np.zeros((160, 160), dtype=np.uint8)
    for y in range(0, 160, 12):
        weave[y:y + 3, :] = 255
    for x in range(0, 160, 12):
        weave[:, x:x + 3] = 255
    assert kd._is_periodic_pattern_texture(weave)
    assert not kd._passes_glyph_plausibility((800, 600), (100, 100, 260, 260), weave, weave, 0.71)

    # 3. Diagonal speed lines 180x180 (conf 0.65)
    diag = np.zeros((180, 180), dtype=np.uint8)
    for offset in range(-180, 360, 16):
        cv2.line(diag, (offset, 0), (offset + 180, 180), 255, 3)
    assert kd._is_periodic_pattern_texture(diag)
    assert not kd._passes_glyph_plausibility((800, 600), (50, 50, 230, 230), diag, diag, 0.65)

    # 4. Real multi-line dialogue glyphs must NOT be rejected
    text_mask = np.zeros((160, 240), dtype=np.uint8)
    cv2.putText(text_mask, "Hello world!", (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    cv2.putText(text_mask, "Wait a minute.", (18, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    cv2.putText(text_mask, "Who are you?!", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    assert not kd._is_periodic_pattern_texture(text_mask)
    assert kd._passes_glyph_plausibility((800, 600), (20, 20, 260, 180), text_mask, text_mask, 0.60)


# ---------------------------------------------------------------------------
# #12 — auto_restore_reviews & review_list record specific guard
# ---------------------------------------------------------------------------


def test_render_one_records_specific_guard_on_auto_restore_and_review_list(monkeypatch, tmp_path):
    from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
    import app.config as config
    import app.dependencies as deps
    import app.manifest_utils as manifests
    import app.pipeline_editing as editing
    import app.routers.export as export_router
    import app.routers.render_commit as render_commit
    from app.ai_providers import PROVIDERS

    chapter_id = "c1d2e3f4"
    raw_dir = tmp_path / "raw" / chapter_id
    proc_dir = tmp_path / "proc" / chapter_id
    out_dir = tmp_path / "out" / chapter_id
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    raw_file = raw_dir / "000.png"
    clean_file = proc_dir / "000.png"
    cv2.imwrite(str(raw_file), np.full((120, 120, 3), 240, dtype=np.uint8))
    cv2.imwrite(str(clean_file), np.full((120, 120, 3), 240, dtype=np.uint8))

    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "proc")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(manifests, "PROCESSED_DIR", tmp_path / "proc")
    monkeypatch.setattr(editing, "PROCESSED_DIR", tmp_path / "proc")
    monkeypatch.setattr(editing._app_config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(deps.pipeline, "_do_reinpaint", lambda *a, **k: clean_file.as_posix())

    region = {"x1": 10, "y1": 10, "x2": 50, "y2": 40}
    manifest = {
        "chapter_id": chapter_id,
        "pages": [
            {
                "original": raw_file.as_posix(),
                "clean": clean_file.as_posix(),
                "skipped": False,
                "process_required": False,
                "clean_revision": 1,
                "source_revision": 1,
                "boxes": [{"id": "b1", **region}],
                "text_objects": [
                    {
                        "id": "text_b1",
                        "auto_generated": True,
                        "source_boxes": ["b1"],
                        "region": dict(region),
                        "translation": "Trưởng nhóm",
                        "auto_translation": "Trưởng nhóm",
                    }
                ],
            }
        ],
    }
    manifests.save_manifest_raw(chapter_id, manifest)

    calls = 0

    def _fake_render(_req):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"skipped_objects": ["text_b1"], "layout_issue_types": {"text_b1": "placement_overset"}}
        return {"skipped_objects": []}

    monkeypatch.setattr(render_commit, "render_page", _fake_render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda cid, idx, page: (idx, page))

    job = AIModeJob(
        job_id="job_guard",
        settings=AIModeSettings(url="https://example.com", provider="openai", model="m"),
        chapter_id=chapter_id,
        stage="render",
        stages={"render": {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_ensure_objects", lambda idx: None)
    monkeypatch.setattr(runner, "_recover_uncleaned_translated_regions", lambda idx: None)

    asyncio.run(runner._render_one(0))
    latest = manifests.load_manifest_raw(chapter_id)
    reviews = latest["pages"][0].get("auto_restore_reviews") or []
    assert reviews and reviews[0]["reason"] == "render_failure"
    assert reviews[0]["guards"] == {"text_b1": "placement_overset"}
    assert runner.report["review_list"][0]["guard"] == "placement_overset"


def test_legacy_chapter_translate_populates_glossary_names_from_cast_and_consistency(monkeypatch):
    from app.ai_mode.chapter_flow import glossary_names_from_cast
    from app.translation.context import ChapterMemory

    mem = ChapterMemory()
    mem.characters["Kim Dokja"] = "nhân vật chính"
    snap = mem.snapshot(settled=False)
    names = glossary_names_from_cast(
        list(snap["characters"]) + [{"name": "Yoo Joonghyuk", "note": ""}],
        [{"source": "Kim Dokja", "target": "Kim Độc Giả"}],
    )
    assert names == [
        {"source": "Kim Dokja", "target": "Kim Độc Giả", "note": "nhân vật chính"},
        {"source": "Yoo Joonghyuk", "target": "Yoo Joonghyuk", "note": ""},
    ]

