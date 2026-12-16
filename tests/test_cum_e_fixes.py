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
    import app.routers.editor as automation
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


def test_kept_art_reason_allows_editorial_preflight():
    from app.editorial_gate import editorial_preflight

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
    gate = editorial_preflight(manifest)
    assert "auto_restore_unreviewed" not in {b["kind"] for b in gate["blockers"]}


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
    # I-R3: a placement failure is a recorded blocker + review entry;
    # source pixels are never auto-restored over the clean image.
    blockers = latest["pages"][0].get("render_blockers") or []
    assert blockers and blockers[0]["object_id"] == "text_b1"
    assert blockers[0]["reason"] == "placement_overset"
    assert not (latest["pages"][0].get("auto_restore_reviews") or [])
    assert runner.report["restored_regions"] == 0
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

