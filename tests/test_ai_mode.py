from __future__ import annotations

import asyncio
from dataclasses import replace

import cv2
import numpy as np
import pytest

import app.ai_mode.job as ai_job
import app.config as config
import app.manifest_utils as manifests
import app.routers.export as export_router
import app.routers.image as image_router
import app.routers.render_commit as render_commit
from app.ai_mode.job import AIModeJobManager, AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS

CHAPTER = "a1b2c3d5"
SETTINGS = AIModeSettings(url="https://example.com/c/1", provider="openai", model="vision-test")


def _runner(monkeypatch, stage: str, manifest: dict, provider=None) -> AIModeRunner:
    job = ai_job.AIModeJob(
        job_id="j",
        settings=SETTINGS,
        chapter_id=CHAPTER,
        stage=stage,
        stages={stage: {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, provider or PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    return runner


class RecordingRunner:
    calls: list[str] = []
    fail_at: str | None = None

    def __init__(self, job, provider, api_key):
        self.job = job

    def __getattr__(self, name):
        async def stage():
            RecordingRunner.calls.append(name)
            if name == RecordingRunner.fail_at:
                raise RuntimeError("boom")
            if name == "download":
                self.job.chapter_id = CHAPTER
        return stage


def _run_manager(fail_at=None, cancel=False):
    RecordingRunner.calls, RecordingRunner.fail_at = [], fail_at
    manager = AIModeJobManager(runner_factory=RecordingRunner)

    async def scenario():
        snapshot = manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="key")
        if cancel:
            manager.cancel(snapshot["job_id"])
        await manager._jobs[snapshot["job_id"]].task
        return manager.snapshot(snapshot["job_id"])

    return asyncio.run(scenario())


def test_manager_runs_every_stage_in_order():
    snapshot = _run_manager()
    assert RecordingRunner.calls == ["download", "detect", "translate", "clean", "review", "render", "finish"]
    assert snapshot["status"] == "completed"
    assert snapshot["execution_mode"] == "reader_first"
    assert all(stage["status"] == "done" for stage in snapshot["stages"])
    assert snapshot["chapter_id"] == CHAPTER
    assert snapshot["cost_usd"] is None, "OpenAI cost is unknown, not zero"


def test_manager_stops_at_the_failing_stage():
    snapshot = _run_manager(fail_at="review")
    assert RecordingRunner.calls == ["download", "detect", "translate", "clean", "review"]
    assert snapshot["status"] == "failed" and snapshot["error"] == "boom"
    states = {stage["key"]: stage["status"] for stage in snapshot["stages"]}
    assert states["review"] == "failed" and states["render"] == "pending"


def test_manager_cancel_before_first_stage():
    snapshot = _run_manager(cancel=True)
    assert RecordingRunner.calls == []
    assert snapshot["status"] == "cancelled"


def test_manager_marks_a_run_with_blockers_as_completed_with_blockers():
    class BlockingRunner(RecordingRunner):
        def __init__(self, job, provider, api_key):
            super().__init__(job, provider, api_key)
            self.report = {"editorial_blockers": 1}

    RecordingRunner.calls, RecordingRunner.fail_at = [], None
    manager = AIModeJobManager(runner_factory=BlockingRunner)

    async def scenario():
        snapshot = manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="test-key")
        await manager._jobs[snapshot["job_id"]].task
        return manager.snapshot(snapshot["job_id"])

    snapshot = asyncio.run(scenario())
    assert snapshot["status"] == "completed_with_blockers"


def test_review_entries_are_capped_per_page_not_per_chapter(monkeypatch):
    runner = _runner(monkeypatch, "render", {"pages": []})
    items = runner.report["review_list"]
    for page in (1, 2):
        for i in range(60):
            runner._append_page_capped(items, {"page": page, "id": f"p{page}-{i}"})
    assert len(items) == 100
    assert sum(1 for item in items if item["page"] == 1) == 50
    assert sum(1 for item in items if item["page"] == 2) == 50


def test_manager_allows_one_active_job():
    manager = AIModeJobManager(runner_factory=RecordingRunner)

    async def scenario():
        manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="key")
        with pytest.raises(RuntimeError):
            manager.start(SETTINGS, provider=PROVIDERS["openai"], api_key="key")
        await asyncio.gather(*(job.task for job in manager._jobs.values()))

    asyncio.run(scenario())


@pytest.fixture
def cleaned_chapter(tmp_path, monkeypatch):
    raw, processed, output = tmp_path / "raw", tmp_path / "processed", tmp_path / "output"
    for root in (raw, processed, output):
        (root / CHAPTER).mkdir(parents=True)
    image = np.full((150, 220, 3), 245, dtype=np.uint8)
    pages = []
    for index in range(2):
        original, clean = raw / CHAPTER / f"p{index}.png", processed / CHAPTER / f"c{index}.png"
        cv2.putText(image, "HELLO", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        assert cv2.imwrite(str(original), image)
        assert cv2.imwrite(str(clean), np.full_like(image, 245))
        pages.append({
            "original": original.as_posix(), "clean": clean.as_posix(), "boxes": [],
            "text_objects": [{
                "id": f"obj_{index}", "shape": "rectangle", "region": {"x1": 20, "y1": 23, "x2": 180, "y2": 100},
                "style": {"font": "default"}, "ocr_text": "Hello", "translation": "",
                "semantic_type": "speech_bubble",
            }] if index == 0 else [],
            "skipped": False, "process_required": False, "source_revision": 1, "clean_revision": 1,
            "render_revision": 0, "rendered": False,
        })
    for module, names in (
        (config, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (image_router, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (ai_job, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (render_commit, ("OUTPUT_DIR",)),
        (export_router, ("OUTPUT_DIR",)),
        (manifests, ("PROCESSED_DIR", "OUTPUT_DIR")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, {"RAW_DIR": raw, "PROCESSED_DIR": processed, "OUTPUT_DIR": output}[name])
    manifests.save_manifest_raw(CHAPTER, {
        "chapter_id": CHAPTER, "pages": pages, "script_review_required": True,
        "workflow": {"stage": "review", "page_index": 0},
    })
    return output


def test_a_repaint_the_letter_model_still_reads_gets_one_more_pass_then_goes_to_the_reviewer(monkeypatch, cleaned_chapter):
    manifest = manifests.load_manifest_raw(CHAPTER)
    runner = _runner(monkeypatch, "review", manifest)
    fixes, reads = [], {}
    monkeypatch.setattr(ai_job, "pipeline_fix", lambda chapter, index, rects: fixes.append((index, list(rects))))

    def still_reading(page_index, rects):
        reads[page_index] = reads.get(page_index, 0) + 1
        stubborn = (0, 0, 50, 50)
        if reads[page_index] == 1:
            return list(rects)
        return [rect for rect in rects if rect == stubborn]

    monkeypatch.setattr(runner, "_still_reading", still_reading)
    asyncio.run(runner._verify_repaint(0, [(0, 0, 50, 50), (60, 60, 90, 90)]))
    assert fixes == [(0, [(0, 0, 50, 50), (60, 60, 90, 90)])], "the second pass erases what still reads"
    assert runner.report["repaint_retried"] == 2
    assert runner.report["residue_left"] == [{"page": 1, "rect": [0, 0, 50, 50]}]


def test_render_stage_records_blocker_for_an_unletterable_object(monkeypatch):
    from app.dependencies import pipeline

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [{"id": "text_ok", "region": region}, {"id": "text_long", "region": region}]}]}
    calls, preserved = [], []

    def render(req):
        calls.append(req)
        if len(calls) == 1:
            raise export_router.HTTPException(
                500,
                "Chèn chữ thất bại (vùng text_long)",
                headers={"X-Failed-Object-Id": "text_long"},
            )

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest, **_kw: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)

    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)

    asyncio.run(runner.render())

    # I-R3: a render HTTP failure becomes a blocker, never a source restore.
    assert len(calls) == 1
    assert preserved == []
    assert runner.report["restored_regions"] == 0
    assert runner.report["render_fit_blockers"] == 1
    assert runner.report["review_list"][0]["id"] == "text_long"
    assert manifest["pages"][0]["render_blockers"][0]["reason"] == "render_http_error"


def test_render_stage_records_blocker_for_a_floor_skipped_object(monkeypatch):
    from app.dependencies import pipeline

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [{"id": "text_ok", "region": region}, {"id": "text_long", "region": region}]}]}
    calls, preserved = [], []

    def render(req):
        calls.append(req)
        if len(calls) == 1:
            return {"skipped_objects": ["text_long"]}
        return {}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest, **_kw: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)

    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)

    asyncio.run(runner.render())

    # I-R3: the floor skip is recorded once; no restore, no re-render loop.
    assert len(calls) == 1
    assert preserved == []
    assert runner.report["restored_regions"] == 0
    assert runner.report["render_fit_blockers"] == 1
    assert runner.report["review_list"][0]["id"] == "text_long"
    assert manifest["pages"][0]["render_blockers"][0]["object_id"] == "text_long"


def test_render_stage_records_one_blocker_when_the_page_keeps_skipping(monkeypatch):
    from app.dependencies import pipeline

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [{"id": "text_ok", "region": region}, {"id": "text_long", "region": region}]}]}
    calls, preserved = [], []

    def render(req):
        calls.append(req)
        if len(calls) < 3:
            return {"skipped_objects": ["text_long"]}
        return {}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest, **_kw: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)), raising=False)

    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)

    asyncio.run(runner.render())

    # I-R3: one render pass, one blocker; the gate (I-J1) owns any retry.
    assert len(calls) == 1
    assert preserved == []
    assert runner.report["restored_regions"] == 0
    assert runner.report["render_fit_blockers"] == 1
    assert [item["id"] for item in runner.report["review_list"]] == ["text_long"]
    assert len(manifest["pages"][0]["render_blockers"]) == 1


def test_unchecked_chapter_cannot_be_exported_after_finish(cleaned_chapter, monkeypatch):
    from fastapi import HTTPException
    from app.schemas import RenderRequest

    manifest = manifests.load_manifest_raw(CHAPTER)
    for page in manifest["pages"]:
        page["text_objects"] = []
    manifests.save_manifest_raw(CHAPTER, manifest)
    for index in range(len(manifest["pages"])):
        render_commit.render_page(RenderRequest(chapter_id=CHAPTER, page_index=index, translations={}))

    settings = replace(SETTINGS, url="")
    job = ai_job.AIModeJob("j", settings, chapter_id=CHAPTER)
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_progress", lambda *args: None)
    runner.report.update(chapter_unchecked_slices=[1], chapter_unresolved_discovery={"1": [[10, 10, 90, 90]]})
    asyncio.run(runner.finish())

    assert runner.report["editorial_blockers"] == 2
    with pytest.raises(HTTPException) as blocked:
        export_router.write_chapter_archive(CHAPTER)
    assert blocked.value.status_code == 409
    assert blocked.value.detail["blocker_count"] == 2


def test_global_render_publishes_active_slice_with_a_skipped_sibling(cleaned_chapter):
    from app.schemas import RenderRequest

    manifest = manifests.load_manifest_raw(CHAPTER)
    first, second = manifest["pages"]
    for index, page in enumerate(manifest["pages"]):
        offset, start, end = (0, 0, 100) if index == 0 else (80, 100, 230)
        page.update(source_page=0, slice_index=index, skipped=bool(index),
                    stitch_core={"source_y1": offset, "source_y2": offset + 150, "source_height": 230,
                                 "core_source_y1": start, "core_source_y2": end,
                                 "core_y1": start - offset, "core_y2": end - offset})
        assert cv2.imwrite(page["original"], np.full((150, 220, 3), 255 if index == 0 else 190, np.uint8))
    first["text_objects"][0].update(region={"x1": 20, "y1": 52, "x2": 180, "y2": 110}, translation="Chào.")
    second.pop("clean")
    second.pop("text_objects")
    manifests.save_manifest_raw(CHAPTER, manifest)

    render_commit.render_page(RenderRequest(chapter_id=CHAPTER, page_index=0, translations={}))
    latest = manifests.load_manifest_raw(CHAPTER)
    assert latest["pages"][0]["rendered"]
    assert not latest["pages"][1]["rendered"]
    assert not (cleaned_chapter / CHAPTER / "page_001.png").exists()
    rendered = cv2.imread(str(cleaned_chapter / CHAPTER / "page_000.png"))
    assert np.all(rendered[100:] == 190)


def test_clean_smoke_runs_fingerprint_check_without_nameerror(monkeypatch, tmp_path):
    """HF #1 smoke: real AIModeRunner.clean() exercises get_pipeline() + fingerprint computation."""
    from types import SimpleNamespace
    import app.dependencies as deps
    import app.page_processing as pp
    import app.routers.chapters as ch_router

    proc_dir = tmp_path / "processed"
    chap_dir = proc_dir / CHAPTER
    chap_dir.mkdir(parents=True)
    clean_p = chap_dir / "clean_000.png"
    assert cv2.imwrite(str(clean_p), np.full((60, 60, 3), 255, dtype=np.uint8))

    monkeypatch.setattr(ai_job, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(deps, "get_pipeline", lambda: SimpleNamespace(
        detector="det", inpainter="inp", detector_for_profile=lambda profile=None: "det",
    ))
    monkeypatch.setattr(pp, "compute_clean_pipeline_fingerprint", lambda d, i: "fp-v1")

    manifest = {
        "chapter_id": CHAPTER,
        "pages": [{"original": "raw_000.png", "clean": "clean_000.png", "process_required": False, "clean_pipeline_fingerprint": "fp-v1"}],
    }
    runner = _runner(monkeypatch, "clean", manifest)

    started: list = []

    class _Jobs:
        def start(self, *args, **kwargs):
            started.append((args, kwargs))
            return {"job_id": "j1", "status": "completed", "completed": 0}

    monkeypatch.setattr(ch_router, "chapter_processing_jobs", _Jobs())
    asyncio.run(runner.clean())
    assert started == []  # fingerprint matches -> already-clean page kept with zero NameError


def test_render_one_caps_repeated_attempts_and_records_ir4_blocker(monkeypatch):
    """I-R4: exceeding MAX_PAGE_RENDER_ATTEMPTS stops rendering and records render_attempt_cap blocker."""
    from app.ai_mode import job_rendering
    from app.routers import export as export_router, render_commit as rc_router

    region = {"x1": 10, "y1": 10, "x2": 100, "y2": 60}
    manifest = {
        "chapter_id": CHAPTER,
        "pages": [{"original": "r0.png", "clean": "c0.png", "text_objects": [{"id": "t1", "region": region, "translation": "Hi"}]}],
    }
    runner = _runner(monkeypatch, "render", manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda idx: None)
    monkeypatch.setattr(runner, "_recover_uncleaned_translated_regions", lambda idx: None)
    render_calls = 0

    def _fake_render(_req):
        nonlocal render_calls
        render_calls += 1
        return {"skipped_objects": [], "layout_issue_types": {}}

    monkeypatch.setattr(rc_router, "render_page", _fake_render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda cid, idx, pg: (idx, pg))
    monkeypatch.setattr(job_rendering, "load_manifest_raw", lambda _c: manifest)
    monkeypatch.setattr(job_rendering, "save_manifest_raw", lambda _c, _m: None)

    for _ in range(job_rendering.MAX_PAGE_RENDER_ATTEMPTS):
        asyncio.run(runner._render_one(0))
    assert render_calls == job_rendering.MAX_PAGE_RENDER_ATTEMPTS

    # Attempt past cap: must NOT call render_page again and must persist I-R4 blocker
    asyncio.run(runner._render_one(0))
    assert render_calls == job_rendering.MAX_PAGE_RENDER_ATTEMPTS
    blockers = manifest["pages"][0].get("render_blockers") or []
    assert any(b.get("reason") == "render_attempt_cap" for b in blockers)


def test_ui_text_ghost_proposal_inpaint_builds_real_ink_mask(tmp_path, monkeypatch):
    """B12: proposal regions (UI collage text) must build a real pixel mask and clean strokes."""
    import cv2
    from app.ai_mode import chapter_flow
    from app.config import PROCESSED_DIR as _UNUSED

    cid = "ui_b12_test"
    raw_dir = tmp_path / "raw" / cid
    proc_dir = tmp_path / "processed" / cid
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    img = np.full((120, 200, 3), 245, dtype=np.uint8)
    cv2.putText(img, "avoid fatty", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
    cv2.imwrite(str(raw_dir / "p0.png"), img)
    cv2.imwrite(str(proc_dir / "c0.png"), img)

    manifest = {
        "chapter_id": cid,
        "pages": [{
            "original": str(raw_dir / "p0.png"),
            "clean": str(proc_dir / "c0.png"),
            "boxes": [{"id": "ui1", "x1": 15, "y1": 40, "x2": 180, "y2": 90, "safe_to_inpaint": False}],
            "text_objects": [],
        }],
    }

    captured_boxes = []

    class _FakeInpainter:
        def inpaint(self, image, boxes, **_kwargs):
            captured_boxes.extend(boxes)
            return np.full_like(image, 245)

    class _FakePipeline:
        inpainter = _FakeInpainter()

    import app.config as cfg
    monkeypatch.setattr(cfg, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(cfg, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(manifests, "get_manifest_lock", manifests.get_manifest_lock)
    monkeypatch.setattr(manifests, "load_manifest_raw", lambda _c: manifest)
    monkeypatch.setattr(manifests, "save_manifest_raw", lambda _c, _m: None)

    chapter_flow._inpaint_proposal_regions(
        cid, 0, [{"id": "ui1", "x1": 15, "y1": 40, "x2": 180, "y2": 90}], _FakePipeline()
    )
    assert len(captured_boxes) == 1
    assert captured_boxes[0].mask is not None
    assert int(np.count_nonzero(captured_boxes[0].mask)) > 0
    assert manifest["pages"][0]["boxes"][0]["safe_to_inpaint"] is True


def test_render_does_not_run_postprocess_repair(monkeypatch):
    import app.ai_mode.postprocess_tools as postprocess_tools

    manifest = {"pages": [{"text_objects": [{"id": "t1", "translation_input_text": "hello", "translation": "xin chào", "needs_review": True}]}]}
    monkeypatch.setattr(render_commit, "render_page", lambda req: {})
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: index)
    monkeypatch.setattr(image_router, "_current_rendered_path", lambda chapter_id, index, manifest, **_kw: None)
    job = ai_job.AIModeJob(job_id="j", settings=SETTINGS, chapter_id=CHAPTER, stage="render",
                           stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)
    monkeypatch.setattr(runner, "_settle_blanks", lambda: 0)
    asyncio.run(runner.render())
    assert not hasattr(postprocess_tools, "run_postprocess_repair_for_pages")
    assert not hasattr(runner, "_run_postprocess_repair")
