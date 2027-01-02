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
