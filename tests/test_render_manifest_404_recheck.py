"""Reproduction probes for review items 2a/2b (3d804d057 P1/P2 re-check).

2b: manifest disappears AFTER page rendering but BEFORE postprocess
repair loads it (or between flagged computation and the active-total
progress line). The repair entry points call _manifest()/_active_pages()
unguarded; a 404 there escapes _run_postprocess_repair and fails the
render stage instead of degrading to the manifest_missing skip report.
"""

import asyncio

import pytest
from fastapi import HTTPException

import app.ai_mode.job as ai_job
import app.ai_mode.postprocess_tools as postprocess_tools
import app.routers.export as export_router
import app.routers.image as image_router
import app.routers.render_commit as render_commit
from app.ai_mode.job import AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS

CHAPTER = "a1b2c3d5"
SETTINGS = AIModeSettings(url="https://example.com/c/1", provider="openai", model="vision-test")


def _manifest():
    return {"pages": [
        {"text_objects": [
            {"id": "t1", "translation_input_text": "hello", "translation": "xin chào",
             "needs_review": True},
        ], "rendered": True, "clean_revision": 1, "render_revision": 1},
        {"text_objects": [], "rendered": True, "clean_revision": 1, "render_revision": 1},
    ]}


def _make_runner(monkeypatch, manifest_fn):
    monkeypatch.setattr(render_commit, "render_page", lambda req: {})
    monkeypatch.setattr(export_router, "_render_request_from_page",
                        lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path",
                        lambda chapter_id, index, manifest: None)
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", manifest_fn)
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_invalidate_renders", lambda indices: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)
    return runner


def test_manifest_gone_before_repair_entry(monkeypatch):
    """Manifest loads fine during page rendering, then 404s when repair starts."""
    state = {"repair_started": False}

    def manifest_fn():
        if state["repair_started"]:
            raise HTTPException(404, "manifest not found")
        return _manifest()

    runner = _make_runner(monkeypatch, manifest_fn)
    orig_repair = runner._run_postprocess_repair

    async def repair_entry():
        state["repair_started"] = True
        await orig_repair()

    monkeypatch.setattr(runner, "_run_postprocess_repair", repair_entry)
    monkeypatch.setattr(postprocess_tools, "run_postprocess_repair_for_pages",
                        lambda *_a, **_k: {"status": "ok"})

    asyncio.run(runner.render())  # must not raise

    stage = runner.job.stages["render"]
    assert stage["done"] == stage["total"] == 2
    assert runner.report["postprocess_tools"]["stop_reason"] == "manifest_missing"


def test_manifest_gone_between_flagged_and_active_total(monkeypatch):
    """Manifest loads for flagged computation, then 404s on the active-total line."""
    state = {"repair_started": False, "repair_loads": 0}

    def manifest_fn():
        if state["repair_started"]:
            state["repair_loads"] += 1
            if state["repair_loads"] > 1:
                raise HTTPException(404, "manifest not found")
        return _manifest()

    runner = _make_runner(monkeypatch, manifest_fn)
    orig_repair = runner._run_postprocess_repair

    async def repair_entry():
        state["repair_started"] = True
        await orig_repair()

    monkeypatch.setattr(runner, "_run_postprocess_repair", repair_entry)
    monkeypatch.setattr(postprocess_tools, "run_postprocess_repair_for_pages",
                        lambda *_a, **_k: {"status": "ok"})

    asyncio.run(runner.render())  # must not raise

    stage = runner.job.stages["render"]
    assert stage["done"] == stage["total"]
    assert runner.report["postprocess_tools"]["stop_reason"] == "manifest_missing"


def _disk_runner(monkeypatch, tmp_path, pages):
    import app.config as config
    import app.manifest_utils as manifests

    raw, processed, output = tmp_path / "raw", tmp_path / "processed", tmp_path / "output"
    for root in (raw, processed, output):
        (root / CHAPTER).mkdir(parents=True)
    for module, names in (
        (config, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (ai_job, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (render_commit, ("OUTPUT_DIR",)),
        (export_router, ("OUTPUT_DIR",)),
        (manifests, ("PROCESSED_DIR", "OUTPUT_DIR")),
    ):
        for name in names:
            monkeypatch.setattr(module, name,
                                {"RAW_DIR": raw, "PROCESSED_DIR": processed,
                                 "OUTPUT_DIR": output}[name])
    manifests.save_manifest_raw(CHAPTER, {"chapter_id": CHAPTER, "pages": pages})
    monkeypatch.setattr(render_commit, "render_page", lambda req: {})
    monkeypatch.setattr(export_router, "_render_request_from_page",
                        lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path",
                        lambda chapter_id, index, manifest: None)
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_invalidate_renders", lambda indices: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)
    return runner, manifests


def _page(objects=None):
    return {"text_objects": objects or [], "skipped": False, "process_required": False,
            "source_revision": 1, "clean_revision": 1, "render_revision": 1, "rendered": True}


def test_repair_page_removal_no_stale_stage_count_blocker(monkeypatch, tmp_path):
    """2a: repair removes a page; render total must track so finish()
    raises no false stage_count_mismatch blocker."""
    pages = [_page([{"id": "t1", "translation_input_text": "hello",
                      "translation": "xin chào", "needs_review": True}]), _page()]
    runner, manifests = _disk_runner(monkeypatch, tmp_path, pages)

    def _repair_removes_page(*_a, **_k):
        m = manifests.load_manifest_raw(CHAPTER)
        m["pages"].pop()
        manifests.save_manifest_raw(CHAPTER, m)
        return {"status": "ok"}

    monkeypatch.setattr(postprocess_tools, "run_postprocess_repair_for_pages",
                        _repair_removes_page)

    asyncio.run(runner.render())
    stage = runner.job.stages["render"]
    assert stage["total"] == 1 and stage["done"] == 1

    asyncio.run(runner.finish())
    kinds = [b.get("kind") for b in runner.report.get("finish_blockers") or []]
    assert "stage_count_mismatch" not in kinds


def test_repair_page_growth_no_stale_stage_count_blocker(monkeypatch, tmp_path):
    """2a symmetric: repair restores an extra page; total must grow."""
    pages = [_page([{"id": "t1", "translation_input_text": "hello",
                      "translation": "xin chào", "needs_review": True}])]
    runner, manifests = _disk_runner(monkeypatch, tmp_path, pages)

    def _repair_adds_page(*_a, **_k):
        m = manifests.load_manifest_raw(CHAPTER)
        m["pages"].append(_page())
        manifests.save_manifest_raw(CHAPTER, m)
        return {"status": "ok"}

    monkeypatch.setattr(postprocess_tools, "run_postprocess_repair_for_pages",
                        _repair_adds_page)

    asyncio.run(runner.render())
    stage = runner.job.stages["render"]
    assert stage["total"] == 2 and stage["done"] == 2

    asyncio.run(runner.finish())
    kinds = [b.get("kind") for b in runner.report.get("finish_blockers") or []]
    assert "stage_count_mismatch" not in kinds
