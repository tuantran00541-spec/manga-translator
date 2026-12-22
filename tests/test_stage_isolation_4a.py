"""Night dig 4A proving tests: clean/download fault isolation + bounded auto-resume.

Each test pins one containment property from stage-isolation.md Q2/Q3:
a per-page OSError must not lose committed pages, a partial download must
survive for resume, and only interrupted jobs auto-resume (bounded).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import app.config as config
import app.manifest_utils as manifests

CID = "c0ffee01"


def _patch_dirs(monkeypatch, tmp_path: Path) -> dict[str, Path]:
    roots = {
        "RAW_DIR": tmp_path / "raw",
        "PROCESSED_DIR": tmp_path / "processed",
        "OUTPUT_DIR": tmp_path / "output",
    }
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    for name, root in roots.items():
        monkeypatch.setattr(config, name, root)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", roots["PROCESSED_DIR"])
    monkeypatch.setattr(manifests, "OUTPUT_DIR", roots["OUTPUT_DIR"])
    return roots


def _write_png(path: Path, size=(800, 1000)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path)
    return path


# ---------------------------------------------------------------- clean ----

def _seed_process_chapter(tmp_path, monkeypatch, pages: int = 3):
    roots = _patch_dirs(monkeypatch, tmp_path)
    import app.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "RAW_DIR", roots["RAW_DIR"])
    monkeypatch.setattr(pipeline_module, "PROCESSED_DIR", roots["PROCESSED_DIR"])
    monkeypatch.setattr(
        "app.inpaint.api_inpaint.load_inpaint_settings", lambda: {"enabled": False}
    )
    (roots["RAW_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    (roots["PROCESSED_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    manifest_pages = []
    for i in range(pages):
        original = _write_png(roots["RAW_DIR"] / CID / f"p{i}.png", size=(120, 160))
        manifest_pages.append({
            "original": original.as_posix(),
            "clean": None,
            "boxes": [],
            "skipped": False,
            "process_required": True,
            "clean_revision": 0,
            "process_revision": 0,
        })
    manifests.save_manifest_raw(CID, {
        "chapter_id": CID,
        "comic_format": "manga",
        "pages": manifest_pages,
        "workflow": {"stage": "preview", "page_index": 0},
    })

    pipe = pipeline_module.ChapterPipeline.__new__(pipeline_module.ChapterPipeline)
    pipe._detector = SimpleNamespace()
    pipe._detectors = {}
    pipe._inpainter = SimpleNamespace(
        session_loaded=False, _prefer_dynamic=False,
        serialized_inference=True, lama_model_path="",
    )
    monkeypatch.setattr(pipe, "detector_for_profile", lambda profile=None: pipe._detector)
    monkeypatch.setattr(pipe, "_sync_output_dir", lambda *args: None)

    def make_fake(fail_indices: set[int]):
        def fake_process_page(img_path, processed_dir, **kwargs):
            idx = int(Path(img_path).stem[1:])
            if idx in fail_indices:
                raise OSError(122, "Disk quota exceeded")
            tmp = Path(processed_dir) / f".tmp_clean_{idx}.png"
            _write_png(tmp, size=(120, 160))
            return {
                "boxes": [],
                "balloons": [],
                "tmp_clean": str(tmp),
                "clean_pipeline_fingerprint": "fp-test",
                "detection_state": "verified",
                "processing_metrics": {},
            }
        return fake_process_page

    return pipe, roots, make_fake


def test_clean_partial_failure_commits_other_pages(tmp_path, monkeypatch):
    pipe, _roots, make_fake = _seed_process_chapter(tmp_path, monkeypatch)
    monkeypatch.setattr(pipe, "_process_page", make_fake({1}))
    progress: list[int] = []

    manifest = pipe.process_pages(CID, [0, 1, 2], workers=1, progress_callback=progress.append)

    pages = manifest["pages"]
    for idx in (0, 2):
        assert pages[idx]["clean"], f"page {idx} must be committed"
        assert pages[idx]["process_required"] is False
        assert pages[idx]["clean_pipeline_fingerprint"] == "fp-test"
    assert pages[1]["process_required"] is True
    run = manifest["last_processing_run"]
    assert run["committed_page_indices"] == [0, 2]
    assert run["failed_page_indices"] == [1]
    assert run["failed_pages"][0]["page_index"] == 1
    assert run["failed_pages"][0]["error_type"] == "OSError"
    assert "Disk quota" in run["failed_pages"][0]["message"]
    assert run["outcome"] == "partial_failed"
    assert sorted(progress) == [0, 2], "failed page must not count as progress"


def test_clean_all_pages_fail_still_raises(tmp_path, monkeypatch):
    pipe, _roots, make_fake = _seed_process_chapter(tmp_path, monkeypatch)
    monkeypatch.setattr(pipe, "_process_page", make_fake({0, 1, 2}))

    with pytest.raises(RuntimeError):
        pipe.process_pages(CID, [0, 1, 2], workers=1)

    run = manifests.load_manifest_raw(CID)["last_processing_run"]
    assert run["outcome"] == "failed"
    assert run["committed_page_indices"] == []
    assert len(run["failed_pages"]) == 3


def test_clean_final_manifest_save_failure_keeps_committed_pages(tmp_path, monkeypatch):
    pipe, _roots, make_fake = _seed_process_chapter(tmp_path, monkeypatch)
    monkeypatch.setattr(pipe, "_process_page", make_fake(set()))
    import app.pipeline as pipeline_module

    real_save = pipeline_module.save_manifest_raw

    def flaky_save(chapter_id, manifest, dirty_page_indices=None, **kwargs):
        if dirty_page_indices is None:
            raise OSError(122, "Disk quota exceeded")
        return real_save(chapter_id, manifest, dirty_page_indices=dirty_page_indices, **kwargs)

    monkeypatch.setattr(pipeline_module, "save_manifest_raw", flaky_save)

    manifest = pipe.process_pages(CID, [0, 1, 2], workers=1)

    run = manifest["last_processing_run"]
    assert run["committed_page_indices"] == [0, 1, 2]
    assert run["final_save_error"]["error_type"] == "OSError"
    # Per-page commits were already durable before the final save failed.
    on_disk = manifests.load_manifest_raw(CID)
    assert all(page["clean"] for page in on_disk["pages"])


# ------------------------------------------------------- processing jobs ----

def _wait_snapshot(manager, job_id, statuses, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        snapshot = manager.snapshot(job_id)
        if snapshot["status"] in statuses:
            return snapshot
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {statuses}: {manager.snapshot(job_id)}")


def test_processing_job_partial_outcome_is_distinct(tmp_path, monkeypatch):
    import app.page_processing_jobs as jobs_module
    from app.page_processing_jobs import ChapterProcessingJobManager

    monkeypatch.setattr(jobs_module, "PROCESSED_DIR", tmp_path)
    (tmp_path / CID).mkdir()

    def process_plan(chapter, pages, workers, progress_callback):
        for idx in (0, 2):
            progress_callback(idx)
        return {"last_processing_run": {
            "outcome": "partial_failed",
            "requested_page_indices": [0, 1, 2],
            "committed_page_indices": [0, 2],
            "failed_page_indices": [1],
            "failed_pages": [{"page_index": 1, "error_type": "OSError", "message": "quota"}],
        }}

    async def scenario():
        manager = ChapterProcessingJobManager(process_plan)
        started = manager.start(CID, page_indices=[0, 1, 2], workers=1)
        return await asyncio.to_thread(
            _wait_snapshot, manager, started["job_id"],
            {"completed", "completed_with_errors", "failed"},
        )

    snapshot = asyncio.run(scenario())
    assert snapshot["status"] == "completed_with_errors"
    assert sorted(snapshot["done_indices"]) == [0, 2]
    assert snapshot["failed_indices"] == [1]
    assert snapshot["completed"] == 2
    assert snapshot["remaining"] == 1
    assert snapshot["errors"][0]["error_type"] == "OSError"
    assert snapshot["errors"][0]["page_index"] == 1


def test_processing_job_lock_oserror_fails_instead_of_wedging(tmp_path, monkeypatch):
    import app.page_processing_jobs as jobs_module
    from app.page_processing_jobs import ChapterProcessingJobManager

    monkeypatch.setattr(jobs_module, "PROCESSED_DIR", tmp_path)
    (tmp_path / CID).mkdir()

    class BrokenLock:
        def __init__(self, *args, **kwargs):
            pass

        def acquire(self, timeout=0):
            raise OSError(122, "Disk quota exceeded")

        def release(self):
            pass

    monkeypatch.setattr(jobs_module, "FileLock", BrokenLock)

    async def scenario():
        manager = ChapterProcessingJobManager(lambda *a, **k: {})
        started = manager.start(CID, page_indices=[0], workers=1)
        return await asyncio.to_thread(
            _wait_snapshot, manager, started["job_id"], {"failed", "completed"},
        )

    snapshot = asyncio.run(scenario())
    assert snapshot["status"] == "failed"
    assert snapshot["errors"][0]["error_type"] == "OSError"


# ------------------------------------------------------------ AI runner ----

def _seed_runner_chapter(tmp_path, monkeypatch):
    roots = _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.ai_mode.job.PROCESSED_DIR", roots["PROCESSED_DIR"])
    monkeypatch.setattr("app.ai_mode.job.RAW_DIR", roots["RAW_DIR"])
    monkeypatch.setattr("app.ai_mode.job.OUTPUT_DIR", roots["OUTPUT_DIR"])
    (roots["PROCESSED_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    (roots["RAW_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    pages = []
    for i in range(3):
        original = _write_png(roots["RAW_DIR"] / CID / f"p{i}.png", size=(120, 160))
        pages.append({
            "original": original.as_posix(), "clean": None, "boxes": [],
            "skipped": False, "process_required": True,
        })
    manifests.save_manifest_raw(CID, {
        "chapter_id": CID, "comic_format": "manga", "pages": pages,
        "workflow": {"stage": "preview", "page_index": 0},
    })
    return roots


def _make_runner(monkeypatch, snapshot: dict):
    import app.ai_mode.job as ai_job
    from app.ai_mode.job import AIModeRunner, AIModeSettings
    from app.ai_providers import PROVIDERS

    job = ai_job.AIModeJob(
        job_id="j",
        settings=AIModeSettings(
            url="https://example.com/c/1", provider="openai", model="vision-test",
            chapter_id=CID,
        ),
        chapter_id=CID,
        stage="clean",
        stages={"clean": {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(
        "app.dependencies.get_pipeline",
        lambda: SimpleNamespace(
            detector=SimpleNamespace(), inpainter=SimpleNamespace(),
            detector_for_profile=lambda profile=None: SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(
        "app.page_processing.compute_clean_pipeline_fingerprint", lambda d, i: "fp"
    )
    fake_manager = SimpleNamespace(
        start=lambda *a, **k: {"job_id": "pj1", "status": "running", "completed": 0},
        snapshot=lambda job_id: snapshot,
    )
    monkeypatch.setattr("app.routers.chapters.chapter_processing_jobs", fake_manager)
    return runner


def test_runner_clean_partial_records_clean_errors_and_completes(tmp_path, monkeypatch):
    _seed_runner_chapter(tmp_path, monkeypatch)
    runner = _make_runner(monkeypatch, {
        "job_id": "pj1", "status": "completed_with_errors", "completed": 2,
        "done_indices": [0, 2], "failed_indices": [1],
        "errors": [{"page_index": 1, "error_type": "OSError", "message": "Disk quota exceeded"}],
    })

    asyncio.run(asyncio.wait_for(runner.clean(), timeout=15))

    assert len(runner.report["clean_errors"]) == 1
    assert "Lát 2" in runner.report["clean_errors"][0]
    assert "OSError" in runner.report["clean_errors"][0]


def test_runner_clean_full_failure_still_fails_stage(tmp_path, monkeypatch):
    _seed_runner_chapter(tmp_path, monkeypatch)
    from app.ai_mode.job import AIModeFailed

    runner = _make_runner(monkeypatch, {
        "job_id": "pj1", "status": "failed", "completed": 0,
        "done_indices": [], "failed_indices": [0, 1, 2],
        "errors": [{"error_type": "RuntimeError", "message": "All requested pages failed"}],
    })

    with pytest.raises(AIModeFailed):
        asyncio.run(asyncio.wait_for(runner.clean(), timeout=15))


def test_clean_errors_end_job_as_completed_with_blockers():
    from app.ai_mode.job import AIModeJobManager, AIModeSettings
    from app.ai_providers import PROVIDERS

    class CleanErrorRunner:
        def __init__(self, job, provider, api_key):
            self.job = job
            self.report = {"clean_errors": ["Lát 2: OSError: Disk quota exceeded"]}

        async def download(self):
            self.job.chapter_id = CID

        async def clean(self):
            pass

        async def review(self):
            pass

        async def translate(self):
            pass

        async def render(self):
            pass

        async def finish(self):
            pass

    manager = AIModeJobManager(runner_factory=CleanErrorRunner)

    async def scenario():
        snapshot = manager.start(
            AIModeSettings(url="https://example.com/c/1", provider="openai", model="vision-test"),
            provider=PROVIDERS["openai"], api_key="key",
        )
        await manager._jobs[snapshot["job_id"]].task
        return manager.snapshot(snapshot["job_id"])

    snapshot = asyncio.run(scenario())
    assert snapshot["status"] == "completed_with_blockers"


def test_checkpoint_carries_clean_errors_and_auto_resume_attempts(tmp_path, monkeypatch):
    _seed_runner_chapter(tmp_path, monkeypatch)
    from app.ai_mode.checkpoint import load_job_checkpoint, save_job_checkpoint
    from app.ai_mode.job import AIModeJob, AIModeSettings

    job = AIModeJob(
        job_id="j1",
        settings=AIModeSettings(
            url="https://example.com/c/1", provider="openai", model="m", chapter_id=CID,
        ),
        status="failed", chapter_id=CID,
        report={"clean_errors": ["Lát 2: OSError: quota"]},
        auto_resume_attempts=2,
    )
    assert save_job_checkpoint(job) is not None
    loaded = load_job_checkpoint(CID)
    assert loaded["report_errors"]["clean_errors"] == ["Lát 2: OSError: quota"]
    assert loaded["auto_resume_attempts"] == 2


# -------------------------------------------------------------- download ----

def _adapter():
    from app.downloader.base import BaseAdapter

    class Adapter(BaseAdapter):
        def can_handle(self, url):
            return True

        def extract_image_urls(self, chapter_url):
            return []

    return Adapter()


URLS = [f"https://cdn.example.test/{i}.png" for i in range(3)]


@pytest.mark.parametrize("worker_limit", [1, 3])
def test_download_urls_isolates_per_url_failure(tmp_path, monkeypatch, worker_limit):
    import app.downloader.base as base_module

    attempted: list[str] = []

    def fake_download(url, out_path, *, headers=None):
        attempted.append(url)
        if url == URLS[1]:
            raise OSError(122, "Disk quota exceeded")
        _write_png(Path(out_path))

    monkeypatch.setattr(base_module, "safe_download_file", fake_download)
    monkeypatch.setattr(base_module, "DOWNLOAD_WORKER_LIMIT", worker_limit)

    paths, failures = _adapter().download_urls(URLS, tmp_path / "raw", referer="https://example.test/c")

    assert [p.name for p in paths] == ["000.png", "002.png"]
    assert len(failures) == 1
    assert failures[0]["index"] == 1
    assert failures[0]["error_type"] == "OSError"
    assert sorted(attempted) == sorted(URLS), "every URL must be attempted"


def test_download_urls_skips_valid_existing_and_replaces_corrupt(tmp_path, monkeypatch):
    import app.downloader.base as base_module

    out = tmp_path / "raw"
    _write_png(out / "000.png")
    (out / "001.png").write_bytes(b"not an image")
    calls: list[str] = []

    def fake_download(url, out_path, *, headers=None):
        calls.append(url)
        _write_png(Path(out_path))

    monkeypatch.setattr(base_module, "safe_download_file", fake_download)
    monkeypatch.setattr(base_module, "DOWNLOAD_WORKER_LIMIT", 1)

    paths, failures = _adapter().download_urls(URLS, out, referer="https://example.test/c")

    assert failures == []
    assert [p.name for p in paths] == ["000.png", "001.png", "002.png"]
    assert calls == [URLS[1], URLS[2]], "valid existing file must be skipped, corrupt replaced"


def test_registry_partial_download_persists_state(tmp_path, monkeypatch):
    import app.downloader.base as base_module
    import app.downloader.registry as registry

    monkeypatch.setattr("app.security.validate_url", lambda url: url)
    monkeypatch.setattr(registry, "is_asura_chapter_page", lambda url: False)

    def fake_download(url, out_path, *, headers=None):
        if url == URLS[1]:
            raise OSError(122, "Disk quota exceeded")
        _write_png(Path(out_path))

    monkeypatch.setattr(base_module, "safe_download_file", fake_download)

    class StaticAdapter(registry.GenericStaticAdapter):
        def extract_image_urls(self, chapter_url):
            return list(URLS)

    class JsAdapter(registry.GenericStaticAdapter):
        def extract_image_urls(self, chapter_url):
            return []

    monkeypatch.setattr(registry, "STATIC_ADAPTER", StaticAdapter())
    monkeypatch.setattr(registry, "JS_ADAPTER", JsAdapter())

    out = tmp_path / "raw" / CID
    with pytest.raises(registry.ChapterDownloadIncomplete) as excinfo:
        registry.download_chapter("https://example.test/c", out)

    assert excinfo.value.failures[0]["index"] == 1
    state = json.loads((out / "download_state.json").read_text(encoding="utf-8"))
    assert state["source_url"] == "https://example.test/c"
    assert state["image_urls"] == URLS
    assert [item["index"] for item in state["failed"]] == [1]
    assert sorted(item["index"] for item in state["completed"]) == [0, 2]
    assert (out / "000.png").is_file() and (out / "002.png").is_file()


def test_create_chapter_preserves_partial_download(tmp_path, monkeypatch):
    roots = _patch_dirs(monkeypatch, tmp_path)
    import app.routers.chapters as chapters_router
    from app.downloader.registry import ChapterDownloadIncomplete
    from fastapi import HTTPException

    for name, root in roots.items():
        monkeypatch.setattr(chapters_router, name, root)
    monkeypatch.setattr(chapters_router, "validate_url", lambda url: url)

    def fake_download_chapter(url, chapter_id, workers=1, comic_format=None):
        raw_dir = roots["RAW_DIR"] / chapter_id
        _write_png(raw_dir / "000.png")
        (raw_dir / "download_state.json").write_text(
            json.dumps({"source_url": url, "image_urls": URLS, "completed": [], "failed": []}),
            encoding="utf-8",
        )
        raise ChapterDownloadIncomplete(
            failures=[{"index": 1, "url": URLS[1], "error_type": "OSError", "message": "quota"}],
            completed_paths=[raw_dir / "000.png"],
            state_path=raw_dir / "download_state.json",
        )

    monkeypatch.setattr(
        chapters_router, "pipeline",
        SimpleNamespace(download_chapter=fake_download_chapter),
    )

    from app.schemas import ChapterRequest

    with pytest.raises(HTTPException) as excinfo:
        chapters_router.create_chapter(
            ChapterRequest(url="https://example.test/c"), chapter_id=CID
        )

    assert excinfo.value.status_code == 502
    raw_dir = roots["RAW_DIR"] / CID
    assert (raw_dir / "000.png").is_file(), "partial download must not be rmtree'd"
    assert (raw_dir / "download_state.json").is_file()


def test_resume_download_fetches_only_missing(tmp_path, monkeypatch):
    roots = _patch_dirs(monkeypatch, tmp_path)
    import app.downloader.base as base_module
    import app.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "RAW_DIR", roots["RAW_DIR"])
    monkeypatch.setattr(pipeline_module, "PROCESSED_DIR", roots["PROCESSED_DIR"])

    raw_dir = roots["RAW_DIR"] / CID
    _write_png(raw_dir / "000.png")
    _write_png(raw_dir / "002.png")
    (raw_dir / "download_state.json").write_text(json.dumps({
        "source_url": "https://example.test/c",
        "comic_format": "manga",
        "image_urls": URLS,
        "completed": [{"index": 0, "file": "000.png"}, {"index": 2, "file": "002.png"}],
        "failed": [{"index": 1, "url": URLS[1], "error_type": "OSError", "message": "quota"}],
    }), encoding="utf-8")

    calls: list[str] = []

    def fake_download(url, out_path, *, headers=None):
        calls.append(url)
        _write_png(Path(out_path))

    monkeypatch.setattr(base_module, "safe_download_file", fake_download)

    built: dict = {}

    def fake_build(chapter_id, raw_paths, source_url=None, workers=1, comic_format=None):
        built["raw_paths"] = [Path(p).name for p in raw_paths]
        built["source_url"] = source_url
        manifest = {
            "chapter_id": chapter_id, "source_url": source_url,
            "comic_format": comic_format or "manga",
            "pages": [{"original": name} for name in built["raw_paths"]],
        }
        manifests.save_manifest_raw(chapter_id, manifest)
        return manifest

    pipe = pipeline_module.ChapterPipeline.__new__(pipeline_module.ChapterPipeline)
    monkeypatch.setattr(pipe, "_build_chapter_from_raw_paths", fake_build)

    manifest = pipe.resume_download_chapter(CID)

    assert calls == [URLS[1]], "resume must fetch only the missing URL"
    assert built["raw_paths"] == ["000.png", "001.png", "002.png"]
    assert len(manifest["pages"]) == 3
    assert not (raw_dir / "download_state.json").exists(), "state cleared after manifest"


# ----------------------------------------------------------- auto-resume ----

def _seed_checkpoint(tmp_path, monkeypatch, *, status="interrupted", attempts=0,
                     provider="openai", blocked=None):
    roots = _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.ai_mode.job.PROCESSED_DIR", roots["PROCESSED_DIR"])
    monkeypatch.setattr("app.ai_mode.job.RAW_DIR", roots["RAW_DIR"])
    monkeypatch.setattr("app.ai_mode.job.OUTPUT_DIR", roots["OUTPUT_DIR"])
    (roots["PROCESSED_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    (roots["RAW_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    original = _write_png(roots["RAW_DIR"] / CID / "p0.png", size=(120, 160))
    manifests.save_manifest_raw(CID, {
        "chapter_id": CID, "comic_format": "manga",
        "pages": [{"original": original.as_posix(), "clean": None, "boxes": [],
                   "skipped": False, "process_required": True}],
        "workflow": {"stage": "preview", "page_index": 0},
    })
    from app.ai_mode.checkpoint import _atomic_write_json, checkpoint_path

    payload = {
        "version": 1, "job_id": "old-job", "chapter_id": CID,
        "status": status, "stage": "clean", "stages": {}, "error": None,
        "cost_usd": None, "created_at": time.time(), "updated_at": time.time(),
        "settings": {
            "url": "https://example.test/c", "provider": provider, "model": "m",
            "target_lang": "vi", "budget_usd": 0.3, "workers": 2,
            "story_notes": "", "polish": False, "images_per_request": 2,
            "execution_mode": "waterfall", "comic_format": "manga",
            "chapter_id": CID, "translate_provider": None, "translate_model": None,
        },
        "request_ledger": None, "routes": None, "report_errors": {},
        "auto_resume_attempts": attempts, "auto_resume_blocked": blocked,
    }
    _atomic_write_json(checkpoint_path(CID), payload)
    return roots


def _auto_resume_env(monkeypatch, *, start_error=None, missing_models=None, api_key="key"):
    import app.routers.ai_mode as ai_router
    from app.ai_mode.job import AIModeJobManager
    from app.ai_mode.queue import AIModeQueueManager
    from app.ai_mode.checkpoint import _atomic_write_json, checkpoint_path, load_job_checkpoint

    jobs = AIModeJobManager()
    monkeypatch.setattr(ai_router, "ai_mode_jobs", jobs)
    monkeypatch.setattr(ai_router, "ai_mode_queues", AIModeQueueManager(jobs))
    monkeypatch.setattr("app.config.check_models", lambda fmt=None: list(missing_models or []))
    monkeypatch.setattr(ai_router, "_free_inodes", lambda: -1)
    monkeypatch.setattr(
        ai_router, "resolve_vision_provider",
        lambda provider_id: SimpleNamespace(id=provider_id, label="Test", default_qc_model="m"),
    )
    monkeypatch.setattr(ai_router, "get_provider_api_key", lambda *a, **k: api_key)

    starts: list[dict] = []

    async def fake_start(req, **kwargs):
        starts.append({"chapter_id": req.chapter_id, **kwargs})
        if start_error is not None:
            raise start_error
        # Mimic the real start path: the new job's checkpoint leaves the
        # resumable pool (status running) so the boot loop moves on.
        data = load_job_checkpoint(req.chapter_id)
        data["status"] = "running"
        _atomic_write_json(checkpoint_path(req.chapter_id), data)
        return {"job_id": "new-job"}

    monkeypatch.setattr(ai_router, "_start_ai_mode", fake_start)
    return ai_router, starts


def test_auto_resume_starts_interrupted_once_and_counts_attempt(tmp_path, monkeypatch):
    _seed_checkpoint(tmp_path, monkeypatch)
    ai_router, starts = _auto_resume_env(monkeypatch)
    from app.ai_mode.checkpoint import load_job_checkpoint

    asyncio.run(ai_router._auto_resume_interrupted())

    assert len(starts) == 1
    assert starts[0]["chapter_id"] == CID
    assert starts[0]["auto_resume_attempts"] == 1
    assert load_job_checkpoint(CID)["auto_resume_attempts"] == 1


@pytest.mark.parametrize("status", ["failed", "cancelled", "completed_with_blockers", "completed"])
def test_auto_resume_never_starts_non_interrupted(tmp_path, monkeypatch, status):
    _seed_checkpoint(tmp_path, monkeypatch, status=status)
    ai_router, starts = _auto_resume_env(monkeypatch)

    asyncio.run(ai_router._auto_resume_interrupted())

    assert starts == []


def test_auto_resume_respects_attempt_cap(tmp_path, monkeypatch):
    from app.ai_mode.checkpoint import MAX_AUTO_RESUME_ATTEMPTS

    _seed_checkpoint(tmp_path, monkeypatch, attempts=MAX_AUTO_RESUME_ATTEMPTS)
    ai_router, starts = _auto_resume_env(monkeypatch)

    asyncio.run(ai_router._auto_resume_interrupted())

    assert starts == []


def test_auto_resume_skips_cloud(tmp_path, monkeypatch):
    from app import cloud

    _seed_checkpoint(tmp_path, monkeypatch, provider=cloud.CLOUD_PROVIDER_ID)
    ai_router, starts = _auto_resume_env(monkeypatch)

    asyncio.run(ai_router._auto_resume_interrupted())

    assert starts == []


def test_auto_resume_preflight_failure_consumes_no_attempt(tmp_path, monkeypatch):
    _seed_checkpoint(tmp_path, monkeypatch)
    ai_router, starts = _auto_resume_env(monkeypatch, missing_models=["kiuyha.onnx"])
    from app.ai_mode.checkpoint import load_job_checkpoint

    asyncio.run(ai_router._auto_resume_interrupted())

    assert starts == []
    assert load_job_checkpoint(CID)["auto_resume_attempts"] == 0


def test_auto_resume_validation_failure_blocks_future_boots(tmp_path, monkeypatch):
    _seed_checkpoint(tmp_path, monkeypatch)
    from fastapi import HTTPException

    ai_router, starts = _auto_resume_env(monkeypatch, start_error=HTTPException(400, "bad settings"))
    from app.ai_mode.checkpoint import load_job_checkpoint

    asyncio.run(ai_router._auto_resume_interrupted())
    assert len(starts) == 1
    assert load_job_checkpoint(CID)["auto_resume_blocked"] == "validation"

    asyncio.run(ai_router._auto_resume_interrupted())
    assert len(starts) == 1, "blocked checkpoint must never auto-resume again"


def test_auto_resume_second_crash_stops_at_cap_but_manual_works(tmp_path, monkeypatch):
    from app.ai_mode.checkpoint import (
        MAX_AUTO_RESUME_ATTEMPTS, _atomic_write_json, checkpoint_path, load_job_checkpoint,
    )

    _seed_checkpoint(tmp_path, monkeypatch, attempts=MAX_AUTO_RESUME_ATTEMPTS - 1)
    ai_router, starts = _auto_resume_env(monkeypatch)

    asyncio.run(ai_router._auto_resume_interrupted())
    assert len(starts) == 1
    assert load_job_checkpoint(CID)["auto_resume_attempts"] == MAX_AUTO_RESUME_ATTEMPTS

    # Simulate a second crash during the auto-resumed run.
    data = load_job_checkpoint(CID)
    data["status"] = "interrupted"
    _atomic_write_json(checkpoint_path(CID), data)

    asyncio.run(ai_router._auto_resume_interrupted())
    assert len(starts) == 1, "cap reached: no more automatic restarts"

    # Manual resume is never blocked by the auto-resume cap.
    asyncio.run(ai_router._resume_chapter_job(CID))
    assert len(starts) == 2


# ------------------------------------------- DS1214 review regressions ----

def test_runner_clean_manga_fingerprint_uses_profile_detector(tmp_path, monkeypatch):
    """Committed manga pages must not look stale on resume (review major 1)."""
    roots = _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.ai_mode.job.PROCESSED_DIR", roots["PROCESSED_DIR"])
    monkeypatch.setattr("app.ai_mode.job.RAW_DIR", roots["RAW_DIR"])
    monkeypatch.setattr("app.ai_mode.job.OUTPUT_DIR", roots["OUTPUT_DIR"])
    (roots["PROCESSED_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    (roots["RAW_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    original = _write_png(roots["RAW_DIR"] / CID / "p0.png", size=(120, 160))
    clean = _write_png(roots["PROCESSED_DIR"] / CID / "clean_p0.png", size=(120, 160))

    class MangaTextDetector:
        pass

    class KiuyhaTextDetector:
        pass

    inpainter = SimpleNamespace(lama_model_path="")
    from app.page_processing import compute_clean_pipeline_fingerprint

    recorded_fp = compute_clean_pipeline_fingerprint(MangaTextDetector(), inpainter)
    manifests.save_manifest_raw(CID, {
        "chapter_id": CID, "comic_format": "manga",
        "pages": [{
            "original": original.as_posix(), "clean": clean.name, "boxes": [],
            "skipped": False, "process_required": False,
            "clean_pipeline_fingerprint": recorded_fp,
        }],
        "workflow": {"stage": "review", "page_index": 0},
    })

    import app.ai_mode.job as ai_job
    from app.ai_mode.job import AIModeRunner, AIModeSettings
    from app.ai_providers import PROVIDERS

    job = ai_job.AIModeJob(
        job_id="j",
        settings=AIModeSettings(
            url="https://example.com/c/1", provider="openai", model="vision-test",
            chapter_id=CID, comic_format="manga",
        ),
        chapter_id=CID, stage="clean",
        stages={"clean": {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    fake_pipeline = SimpleNamespace(
        detector=KiuyhaTextDetector(),
        inpainter=inpainter,
        detector_for_profile=lambda profile=None: MangaTextDetector(),
    )
    monkeypatch.setattr("app.dependencies.get_pipeline", lambda: fake_pipeline)
    started = []
    fake_manager = SimpleNamespace(
        start=lambda *a, **k: started.append((a, k)) or {"job_id": "x", "status": "running", "completed": 0},
        snapshot=lambda job_id: {"job_id": job_id, "status": "completed", "completed": 1, "errors": []},
    )
    monkeypatch.setattr("app.routers.chapters.chapter_processing_jobs", fake_manager)

    asyncio.run(asyncio.wait_for(runner.clean(), timeout=15))

    assert started == [], "committed manga page must not be re-cleaned on resume"


def test_crash_before_download_state_is_resumable(tmp_path, monkeypatch):
    """Kill during URL extraction leaves a resumable job (review major 2)."""
    roots = _patch_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.ai_mode.job.PROCESSED_DIR", roots["PROCESSED_DIR"])
    monkeypatch.setattr("app.ai_mode.job.RAW_DIR", roots["RAW_DIR"])
    monkeypatch.setattr("app.ai_mode.job.OUTPUT_DIR", roots["OUTPUT_DIR"])
    (roots["PROCESSED_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    (roots["RAW_DIR"] / CID).mkdir(parents=True, exist_ok=True)
    from app.ai_mode.checkpoint import (
        _atomic_write_json, checkpoint_path, list_resumable_jobs,
    )

    _atomic_write_json(checkpoint_path(CID), {
        "version": 1, "job_id": "old", "chapter_id": CID, "status": "interrupted",
        "stage": "download", "stages": {}, "error": None, "cost_usd": None,
        "created_at": time.time(), "updated_at": time.time(),
        "settings": {
            "url": "https://example.test/c", "provider": "openai", "model": "m",
            "target_lang": "vi", "budget_usd": 0.3, "workers": 2, "story_notes": "",
            "polish": False, "images_per_request": 2, "execution_mode": "waterfall",
            "comic_format": "manga", "chapter_id": CID,
            "translate_provider": None, "translate_model": None,
        },
        "request_ledger": None, "routes": None, "report_errors": {},
        "auto_resume_attempts": 0, "auto_resume_blocked": None,
    })

    items = list_resumable_jobs()
    assert [item["chapter_id"] for item in items] == [CID]

    # Runner download restarts the fetch into the same chapter id.
    import app.ai_mode.job as ai_job
    from app.ai_mode.job import AIModeRunner, AIModeSettings
    from app.ai_providers import PROVIDERS

    job = ai_job.AIModeJob(
        job_id="j",
        settings=AIModeSettings(
            url="https://example.test/c", provider="openai", model="m",
            chapter_id=CID, comic_format="manga",
        ),
        chapter_id=CID, stage="download",
        stages={"download": {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    calls = []

    def fake_create_chapter(req, *, chapter_id=None):
        calls.append((req.url, chapter_id))
        return {"chapter_id": chapter_id, "pages": [{}, {}]}

    monkeypatch.setattr("app.routers.chapters.create_chapter", fake_create_chapter)
    asyncio.run(asyncio.wait_for(runner.download(), timeout=15))
    assert calls == [("https://example.test/c", CID)]


def test_manual_partial_download_has_resume_endpoint(tmp_path, monkeypatch):
    """Non-AI partial downloads are resumable, not orphaned (review major 3)."""
    roots = _patch_dirs(monkeypatch, tmp_path)
    import app.routers.chapters as chapters_router
    from fastapi import HTTPException

    for name, root in roots.items():
        monkeypatch.setattr(chapters_router, name, root)
    raw_dir = roots["RAW_DIR"] / CID
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "download_state.json").write_text(
        json.dumps({"source_url": "https://example.test/c", "image_urls": URLS}),
        encoding="utf-8",
    )
    manifest = {"chapter_id": CID, "pages": [{"original": "000.png", "boxes": []}]}
    monkeypatch.setattr(
        chapters_router, "pipeline",
        SimpleNamespace(resume_download_chapter=lambda cid, **k: manifest),
    )

    result = chapters_router.resume_chapter_download(CID)
    assert result["chapter_id"] == CID

    with pytest.raises(HTTPException) as excinfo:
        chapters_router.resume_chapter_download("deadbeef")
    assert excinfo.value.status_code == 404


def test_auto_resume_409_refunds_attempt(tmp_path, monkeypatch):
    _seed_checkpoint(tmp_path, monkeypatch)
    from fastapi import HTTPException

    ai_router, starts = _auto_resume_env(
        monkeypatch, start_error=HTTPException(409, "busy")
    )
    from app.ai_mode.checkpoint import load_job_checkpoint

    asyncio.run(ai_router._auto_resume_interrupted())

    assert len(starts) == 1
    loaded = load_job_checkpoint(CID)
    assert loaded["auto_resume_attempts"] == 0, "a lost start race must not burn the cap"
    assert not loaded.get("auto_resume_blocked")


def test_auto_resume_preflight_http_error_blocks(tmp_path, monkeypatch):
    _seed_checkpoint(tmp_path, monkeypatch)
    ai_router, starts = _auto_resume_env(monkeypatch)
    from fastapi import HTTPException

    def bad_provider(provider_id):
        raise HTTPException(400, "invalid chat_url")

    monkeypatch.setattr(ai_router, "resolve_vision_provider", bad_provider)
    from app.ai_mode.checkpoint import load_job_checkpoint

    asyncio.run(ai_router._auto_resume_interrupted())

    assert starts == []
    assert load_job_checkpoint(CID)["auto_resume_blocked"] == "validation"


def test_processing_job_ignores_stale_last_processing_run(tmp_path, monkeypatch):
    import app.page_processing_jobs as jobs_module
    from app.page_processing_jobs import ChapterProcessingJobManager

    monkeypatch.setattr(jobs_module, "PROCESSED_DIR", tmp_path)
    (tmp_path / CID).mkdir()

    def process_plan(chapter, pages, workers, progress_callback):
        for idx in pages:
            progress_callback(idx)
        # Early-returned manifest carrying a PRIOR run's failures.
        return {"last_processing_run": {
            "outcome": "partial_failed",
            "requested_page_indices": [5, 6],
            "committed_page_indices": [6],
            "failed_page_indices": [5],
            "failed_pages": [{"page_index": 5, "error_type": "OSError", "message": "old"}],
        }}

    async def scenario():
        manager = ChapterProcessingJobManager(process_plan)
        started = manager.start(CID, page_indices=[0, 1], workers=1)
        return await asyncio.to_thread(
            _wait_snapshot, manager, started["job_id"],
            {"completed", "completed_with_errors", "failed"},
        )

    snapshot = asyncio.run(scenario())
    assert snapshot["status"] == "completed"
    assert snapshot["failed_indices"] == []
    assert snapshot["errors"] == []


def test_registry_records_comic_format_in_state(tmp_path, monkeypatch):
    import app.downloader.base as base_module
    import app.downloader.registry as registry

    monkeypatch.setattr("app.security.validate_url", lambda url: url)
    monkeypatch.setattr(registry, "is_asura_chapter_page", lambda url: False)
    monkeypatch.setattr(
        base_module, "safe_download_file",
        lambda url, out_path, *, headers=None: _write_png(Path(out_path)),
    )

    class StaticAdapter(registry.GenericStaticAdapter):
        def extract_image_urls(self, chapter_url):
            return list(URLS)

    class JsAdapter(registry.GenericStaticAdapter):
        def extract_image_urls(self, chapter_url):
            return []

    monkeypatch.setattr(registry, "STATIC_ADAPTER", StaticAdapter())
    monkeypatch.setattr(registry, "JS_ADAPTER", JsAdapter())

    out = tmp_path / "raw" / CID
    registry.download_chapter("https://example.test/c", out, comic_format="manga")
    state = json.loads((out / "download_state.json").read_text(encoding="utf-8"))
    assert state["comic_format"] == "manga"

    registry.resume_download_chapter(out)
    state = json.loads((out / "download_state.json").read_text(encoding="utf-8"))
    assert state["comic_format"] == "manga", "resume must preserve the recorded format"
