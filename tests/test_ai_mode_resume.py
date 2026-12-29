"""Tests for crash-safe A.I mode job persistence and shutdown/resume behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path

from PIL import Image

import app.config as config
import app.manifest_utils as manifests
from app.ai_mode.checkpoint import (
    clear_job_checkpoint,
    list_resumable_jobs,
    load_job_checkpoint,
    mark_interrupted_jobs,
    save_job_checkpoint,
)
from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS


def _seed_chapter(tmp_path: Path, monkeypatch, chapter_id: str = "deadbeef") -> Path:
    processed = tmp_path / "processed"
    output = tmp_path / "output"
    raw = tmp_path / "raw"
    for d in (processed, output, raw):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    monkeypatch.setattr(config, "OUTPUT_DIR", output)
    monkeypatch.setattr(config, "RAW_DIR", raw)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", processed)
    monkeypatch.setattr("app.ai_mode.job.PROCESSED_DIR", processed)
    monkeypatch.setattr("app.ai_mode.job.OUTPUT_DIR", output)
    monkeypatch.setattr("app.ai_mode.job.RAW_DIR", raw)

    ch_dir = processed / chapter_id
    ch_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = raw / chapter_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Page 0: already cleaned & translated; Page 1: not cleaned yet
    Image.new("RGB", (200, 200), "white").save(ch_dir / "clean_0.png")
    Image.new("RGB", (200, 200), "white").save(raw_dir / "raw_0.png")
    Image.new("RGB", (200, 200), "white").save(raw_dir / "raw_1.png")

    manifest = {
        "chapter_id": chapter_id,
        "series_title": "Test Manga Ch1",
        "source_url": "https://example.com/ch1",
        "pages": [
            {
                "original": "raw_0.png",
                "clean": "clean_0.png",
                "process_required": False,
                "cleanup_verified": True,
                "text_objects": [
                    {"id": "t0", "translation": "Xin chào", "region": {"x1": 10, "y1": 10, "x2": 100, "y2": 50}}
                ],
            },
            {
                "original": "raw_1.png",
                "clean": None,
                "process_required": True,
                "cleanup_verified": False,
                "text_objects": [
                    {"id": "t1", "translation": "", "region": {"x1": 10, "y1": 10, "x2": 100, "y2": 50}}
                ],
            },
        ],
    }
    manifests.save_manifest_raw(chapter_id, manifest)
    return ch_dir


def test_checkpoint_persists_marks_interrupted_and_lists_resumable(tmp_path, monkeypatch):
    chapter_id = "ab12cd34"
    _seed_chapter(tmp_path, monkeypatch, chapter_id)

    settings = AIModeSettings(
        url="https://example.com/ch1",
        provider="openai",
        model="deepseek/deepseek-v4.1-flash-1017-free",
        target_lang="vi",
        execution_mode="waterfall",
        chapter_id=chapter_id,
    )
    job = AIModeJob(
        job_id="job_123",
        settings=settings,
        status="running",
        stage="translate",
        stages={"clean": {"status": "done"}, "translate": {"status": "running"}},
        chapter_id=chapter_id,
    )
    saved_path = save_job_checkpoint(job)
    assert saved_path is not None and saved_path.is_file()

    # API key must never be written to checkpoint
    raw_text = saved_path.read_text(encoding="utf-8")
    assert "api_key" not in raw_text

    # Simulate abrupt shutdown + server restart
    marked = mark_interrupted_jobs()
    assert marked == 1
    loaded = load_job_checkpoint(chapter_id)
    assert loaded["status"] == "interrupted"
    assert loaded["stages"]["translate"]["status"] == "interrupted"

    resumable = list_resumable_jobs()
    assert len(resumable) == 1
    item = resumable[0]
    assert item["chapter_id"] == chapter_id
    assert item["progress"]["total_slices"] == 2
    assert item["progress"]["cleaned_slices"] == 1
    assert item["progress"]["translated_slices"] == 1

    # Active chapter is excluded from resumable list
    assert list_resumable_jobs(active_chapter_ids={chapter_id}) == []

    # Dismissing removes checkpoint cleanly
    assert clear_job_checkpoint(chapter_id) is True
    assert list_resumable_jobs() == []


def test_clean_and_review_skip_already_completed_slices_on_resume(tmp_path, monkeypatch):
    chapter_id = "cd34ef56"
    _seed_chapter(tmp_path, monkeypatch, chapter_id)

    settings = AIModeSettings(
        url="https://example.com/ch1",
        provider="openai",
        model="deepseek/deepseek-v4.1-flash-1017-free",
        target_lang="vi",
        execution_mode="waterfall",
        chapter_id=chapter_id,
    )
    job = AIModeJob(job_id="job_resume", settings=settings, status="running", stage="clean", chapter_id=chapter_id)
    job.stages = {"clean": {"done": 0, "total": 0, "detail": ""}, "review": {"done": 0, "total": 0, "detail": ""}}
    runner = AIModeRunner(job, PROVIDERS["openai"], "test-key")

    started_indices: list[list[int]] = []

    class FakeProcJobs:
        def start(self, cid, *, page_indices, workers, **kwargs):
            started_indices.append(list(page_indices))
            return {"job_id": "p1", "status": "completed", "completed": len(page_indices), "total": len(page_indices), "done_indices": list(page_indices)}

        def snapshot(self, jid):
            return {"job_id": jid, "status": "completed", "completed": 1, "total": 1, "done_indices": [1]}

    import app.routers.chapters as chapters_router
    monkeypatch.setattr(chapters_router, "chapter_processing_jobs", FakeProcJobs())

    asyncio.run(runner.clean())
    # Page 0 already had clean_0.png on disk and process_required=False -> only page 1 should be sent!
    assert started_indices == [[1]]

    # Review should also skip page 0 because cleanup_verified=True
    verified_pages: list[int] = []

    async def fake_verify(index, boxes):
        verified_pages.append(index)

    monkeypatch.setattr(runner, "_verify_repaint", fake_verify)
    monkeypatch.setattr(runner, "_page_boxes", lambda idx, for_repaint=False: [{"x1": 10, "y1": 10, "x2": 50, "y2": 50}])
    monkeypatch.setattr(runner, "_in_core", lambda idx, boxes: boxes)
    job.stage = "review"
    asyncio.run(runner.chapter_local_review())
    assert verified_pages == [1]


def test_waterfall_checkpoint_expires_only_on_terminal_job_completion(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace
    import app.config as config
    import app.ai_mode.checkpoint as ckpt
    import app.ai_mode.job as ai_job

    cid = "ckpt9988"
    proc_dir = tmp_path / "processed"
    (proc_dir / cid).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(ai_job, "save_job_checkpoint", lambda _job: None)

    def _seed_states():
        ckpt.save_waterfall_state(cid, {"version": 2, "fingerprint": "fp", "l4": {"o1": "Xong"}})

    mgr = ai_job.AIModeJobManager()
    provider = SimpleNamespace(tracks_cost=False)

    # 1. Job fails mid-way (e.g. render/repair interruption) -> checkpoints MUST stay on disk!
    _seed_states()
    failing_job = ai_job.AIModeJob(
        job_id="j_fail",
        settings=ai_job.AIModeSettings(url="https://example.com", provider="openai", model="m"),
        chapter_id=cid,
        stages={k: {"label": lbl, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None} for k, lbl in ai_job.STAGES},
    )

    class _FailRunner:
        def __init__(self):
            self.report = {}

        async def download(self): pass
        async def detect(self): pass
        async def clean(self): pass
        async def review(self): pass
        async def translate(self): pass
        async def render(self):
            raise RuntimeError("VM restarted mid-render")
        async def finish(self): pass

    asyncio.run(mgr._run(failing_job, _FailRunner()))
    assert failing_job.status == "failed"
    assert ckpt.load_waterfall_state(cid) is not None

    # 2. Job completes cleanly -> BOTH waterfall & repair checkpoints expire
    ok_job = ai_job.AIModeJob(
        job_id="j_ok",
        settings=ai_job.AIModeSettings(url="https://example.com", provider="openai", model="m"),
        chapter_id=cid,
        stages={k: {"label": lbl, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None} for k, lbl in ai_job.STAGES},
    )

    class _OkRunner:
        def __init__(self):
            self.report = {}

        async def download(self): pass
        async def detect(self): pass
        async def clean(self): pass
        async def review(self): pass
        async def translate(self): pass
        async def render(self): pass
        async def finish(self): pass

    asyncio.run(mgr._run(ok_job, _OkRunner()))
    assert ok_job.status == "completed"
    assert ckpt.load_waterfall_state(cid) is None

    # 3. completed_with_blockers preserves checkpoints so user can resume without re-translating (REPORT 6 #4)
    _seed_states()
    blocked_job = ai_job.AIModeJob(
        job_id="j_blocked",
        settings=ai_job.AIModeSettings(url="https://example.com", provider="openai", model="m"),
        chapter_id=cid,
        stages={k: {"label": lbl, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None} for k, lbl in ai_job.STAGES},
    )

    class _BlockedRunner(_OkRunner):
        def __init__(self):
            self.report = {"editorial_blockers": 1}

    asyncio.run(mgr._run(blocked_job, _BlockedRunner()))
    assert blocked_job.status == "completed_with_blockers"
    assert ckpt.load_waterfall_state(cid) is not None



def test_parallel_clean_can_be_disabled_for_low_ram(monkeypatch):
    """MANGA_PARALLEL_CLEAN=0: no overlap job started (clean runs in its
    normal stage); default keeps the overlap (live thrash 2026-12-27)."""
    import asyncio as _asyncio

    from app.ai_mode import job as ai_job

    runner = object.__new__(ai_job.AIModeRunner)
    runner.job = ai_job.AIModeJob(
        job_id="j_pc",
        settings=ai_job.AIModeSettings(url="https://example.com", provider="fpt", model="m"),
        chapter_id="cid_pc",
        stages={},
    )
    monkeypatch.setenv("MANGA_PARALLEL_CLEAN", "0")
    assert _asyncio.run(runner._start_parallel_clean([0, 1, 2])) is None
