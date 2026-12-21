from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from fastapi import HTTPException
from loguru import logger
from PIL import Image

import app.ai_mode.job as ai_job
import app.ai_mode.job_rendering as job_rendering
import app.config as config
import app.manifest_utils as manifests
import app.routers.export as export_router
import app.routers.image as image_router
import app.routers.render_commit as render_commit
from app.ai_mode import checkpoint as ckpt
from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS
from app.render.identity import render_input_signature, stamp_render_artifact

CHAPTER = "f1a2b3c4"
PAGE_COUNT = 4
SETTINGS = AIModeSettings(
    url="https://example.com/c/1",
    provider="openai",
    model="vision-test",
    workers=1,
)


class SimulatedCrash(RuntimeError):
    pass


def _patch_dirs(monkeypatch, raw, processed, output):
    mapping = {"RAW_DIR": raw, "PROCESSED_DIR": processed, "OUTPUT_DIR": output}
    for module, names in (
        (config, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (image_router, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (ai_job, ("RAW_DIR", "PROCESSED_DIR", "OUTPUT_DIR")),
        (render_commit, ("OUTPUT_DIR",)),
        (export_router, ("OUTPUT_DIR",)),
        (manifests, ("PROCESSED_DIR", "OUTPUT_DIR")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, mapping[name])
    if hasattr(job_rendering, "OUTPUT_DIR"):
        monkeypatch.setattr(job_rendering, "OUTPUT_DIR", output)


def _build_chapter(root, monkeypatch):
    raw = root / "raw"
    processed = root / "processed"
    output = root / "output"
    for directory in (raw, processed, output):
        (directory / CHAPTER).mkdir(parents=True)
    _patch_dirs(monkeypatch, raw, processed, output)
    pages = []
    for index in range(PAGE_COUNT):
        clean = processed / CHAPTER / f"clean_{index:03d}.png"
        original = raw / CHAPTER / f"raw_{index:03d}.png"
        image = Image.new("RGB", (16, 16), (255, 255, 255))
        image.save(clean)
        image.save(original)
        pages.append({
            "original": original.as_posix(),
            "clean": clean.as_posix(),
            "boxes": [],
            "text_objects": [{
                "id": f"obj_{index}",
                "shape": "rectangle",
                "region": {"x1": 2, "y1": 2, "x2": 14, "y2": 14},
                "style": {"font": "default"},
                "translation": f"Trang {index}",
            }],
            "skipped": False,
            "process_required": False,
            "source_revision": 1,
            "clean_revision": 1,
            "render_revision": 0,
            "rendered": False,
        })
    manifests.save_manifest_raw(CHAPTER, {
        "chapter_id": CHAPTER,
        "pages": pages,
        "script_review_required": True,
        "workflow": {"stage": "review", "page_index": 0},
    })
    return processed / CHAPTER, output / CHAPTER


class FakeRender:
    """Mimics render_page's temp-file-free commit path."""

    def __init__(self, output_dir, calls, crash_at=None):
        self.output_dir = output_dir
        self.calls = calls
        self.crash_at = crash_at
        self.crashed = False

    def __call__(self, req):
        self.calls.append(req.page_index)
        out = self.output_dir / f"page_{req.page_index:03d}.png"
        if self.crashed or (self.crash_at is not None and req.page_index == self.crash_at):
            self.crashed = True
            out.write_bytes(b"PARTIAL-RENDER")
            raise SimulatedCrash(f"crash at page {req.page_index}")
        out.write_bytes(f"RENDERED-PAGE-{req.page_index}".encode())
        with manifests.get_manifest_lock(req.chapter_id):
            manifest = manifests.load_manifest_raw(req.chapter_id)
            page = manifest["pages"][req.page_index]
            manifests.stamp_render_revision(page)
            manifests.save_manifest_raw(req.chapter_id, manifest)
            reloaded = manifests.load_manifest_raw(req.chapter_id)
            signature = render_input_signature(reloaded, req.page_index)
            stamp_render_artifact(
                reloaded["pages"][req.page_index],
                input_signature=signature,
                output_path=out,
            )
            manifests.save_manifest_raw(req.chapter_id, reloaded)


def _new_runner(monkeypatch, fake):
    monkeypatch.setattr(render_commit, "render_page", fake)
    job = AIModeJob(
        job_id="j",
        settings=replace(SETTINGS, workers=1),
        chapter_id=CHAPTER,
        stage="render",
        stages={"render": {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    runner._ensure_objects = lambda index: None
    runner._recover_uncleaned_translated_regions = lambda index: None

    async def _skip_postprocess():
        runner.report["postprocess_tools"] = {"status": "skipped", "stop_reason": "stubbed"}

    runner._run_postprocess_repair = _skip_postprocess
    return runner


def test_render_checkpoint_survives_crash_replay_and_partial_page(tmp_path, monkeypatch):
    base_processed, base_output = _build_chapter(tmp_path / "baseline", monkeypatch)
    base_calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(base_output, base_calls)).render())
    assert base_calls == [0, 1, 2, 3]
    baseline = {
        index: (base_output / f"page_{index:03d}.png").read_bytes()
        for index in range(PAGE_COUNT)
    }

    processed, output = _build_chapter(tmp_path / "kill", monkeypatch)
    calls = []
    runner = _new_runner(monkeypatch, FakeRender(output, calls, crash_at=2))
    with pytest.raises(SimulatedCrash):
        asyncio.run(runner.render())

    state = ckpt.load_render_state(CHAPTER)
    assert state is not None
    assert set(state["pages"]) == {"0", "1"}
    # b. partial page 2 has no checkpoint entry and must re-render.
    assert "2" not in state["pages"]
    assert (output / "page_002.png").read_bytes() == b"PARTIAL-RENDER"

    manifest = manifests.load_manifest_raw(CHAPTER)
    for index in (0, 1):
        manifest["pages"][index]["rendered"] = False
    manifests.save_manifest_raw(CHAPTER, manifest)
    before_bytes = {
        index: (output / f"page_{index:03d}.png").read_bytes()
        for index in (0, 1)
    }
    before_mtime = {
        index: (output / f"page_{index:03d}.png").stat().st_mtime_ns
        for index in (0, 1)
    }

    resume_calls = []
    resume_runner = _new_runner(monkeypatch, FakeRender(output, resume_calls))
    asyncio.run(resume_runner.render())

    assert resume_calls == [2, 3]
    for index in (0, 1):
        path = output / f"page_{index:03d}.png"
        assert path.read_bytes() == before_bytes[index]
        assert path.stat().st_mtime_ns == before_mtime[index]
    for index in range(PAGE_COUNT):
        assert (output / f"page_{index:03d}.png").read_bytes() == baseline[index]
    assert set(ckpt.load_render_state(CHAPTER)["pages"]) == {"0", "1", "2", "3"}
    metrics = resume_runner.report["render_checkpoint"]
    assert metrics == {"hits": 2, "adopted": 0, "misses": 2, "saved": 2}


def test_render_checkpoint_rerenders_page_whose_input_changed(tmp_path, monkeypatch):
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    runner = _new_runner(monkeypatch, FakeRender(output, calls, crash_at=2))
    with pytest.raises(SimulatedCrash):
        asyncio.run(runner.render())
    state = ckpt.load_render_state(CHAPTER)
    assert set(state["pages"]) == {"0", "1"}
    old_signature = state["pages"]["0"]["input_signature"]

    manifest = manifests.load_manifest_raw(CHAPTER)
    manifest["pages"][0]["text_objects"][0]["translation"] = "Bản dịch đã đổi"
    for index in (0, 1):
        manifest["pages"][index]["rendered"] = False
    manifests.save_manifest_raw(CHAPTER, manifest)

    resume_calls = []
    resume_runner = _new_runner(monkeypatch, FakeRender(output, resume_calls))
    asyncio.run(resume_runner.render())
    assert resume_calls == [0, 2, 3]

    updated = ckpt.load_render_state(CHAPTER)
    assert updated["pages"]["0"]["input_signature"] != old_signature
    assert updated["pages"]["0"]["input_signature"] == render_input_signature(
        manifests.load_manifest_raw(CHAPTER), 0
    )


def test_render_checkpoint_rerenders_invalidated_page_only(tmp_path, monkeypatch):
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, calls)).render())
    assert calls == [0, 1, 2, 3]
    old_entry = ckpt.load_render_state(CHAPTER)["pages"]["1"]

    clean = processed / "clean_001.png"
    clean.write_bytes(clean.read_bytes() + b"changed")
    manifest = manifests.load_manifest_raw(CHAPTER)
    manifests.invalidate_page_render(manifest, 1)
    manifests.save_manifest_raw(CHAPTER, manifest)

    resume_calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, resume_calls)).render())
    assert resume_calls == [1]
    assert ckpt.load_render_state(CHAPTER)["pages"]["1"]["input_signature"] != old_entry["input_signature"]


def test_orphan_current_artifacts_are_adopted_without_rendering(tmp_path, monkeypatch):
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, calls)).render())
    assert calls == [0, 1, 2, 3]
    (processed / "render_state.json").unlink()
    assert ckpt.load_render_state(CHAPTER) is None

    resume_calls = []
    resume_runner = _new_runner(monkeypatch, FakeRender(output, resume_calls))
    asyncio.run(resume_runner.render())
    assert resume_calls == []
    assert set(ckpt.load_render_state(CHAPTER)["pages"]) == {"0", "1", "2", "3"}
    metrics = resume_runner.report["render_checkpoint"]
    assert metrics == {"hits": 0, "adopted": 4, "misses": 0, "saved": 4}


def test_render_state_helpers_roundtrip_corrupt_expire_and_clear_job(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    (processed / "ch1").mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    state = {
        "version": 1,
        "chapter_id": "ch1",
        "pages": {
            "0": {
                "input_signature": "sig",
                "output_digest": "digest",
                "output_revision": [1, 2, 3],
                "render_revision": 1,
                "rendered_clean_revision": 1,
                "completed_at": 1.0,
            }
        },
    }
    saved = ckpt.save_render_state("ch1", state)
    assert saved is not None and saved == ckpt.render_state_path("ch1")
    assert saved.name == "render_state.json"
    loaded = ckpt.load_render_state("ch1")
    assert loaded["version"] == 1
    assert loaded["chapter_id"] == "ch1"
    assert loaded["pages"]["0"]["input_signature"] == "sig"

    saved.write_text("{corrupt", encoding="utf-8")
    assert ckpt.load_render_state("ch1") is None

    ckpt.save_render_state("ch1", state)
    assert ckpt.clear_render_state("ch1") is True
    assert not saved.exists()
    assert ckpt.load_render_state("ch1") is None

    ckpt.save_render_state("ch1", state)
    ckpt.save_waterfall_state("ch1", {"version": 2, "fingerprint": "fp"})
    ckpt.clear_job_checkpoint("ch1")
    assert ckpt.load_render_state("ch1") is None

    ckpt.save_render_state("ch1", state)
    assert ckpt.expire_render_state("ch1") is True
    assert not saved.exists()


def test_render_state_expires_only_on_clean_job_completion(tmp_path, monkeypatch):
    chapter_id = "rnd12345"
    processed = tmp_path / "processed"
    (processed / chapter_id).mkdir(parents=True)
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    monkeypatch.setattr(ai_job, "save_job_checkpoint", lambda _job: None)

    def seed():
        ckpt.save_render_state(chapter_id, {"version": 1, "chapter_id": chapter_id, "pages": {}})

    def make_job(job_id):
        return AIModeJob(
            job_id=job_id,
            settings=ai_job.AIModeSettings(url="https://example.com", provider="openai", model="m"),
            chapter_id=chapter_id,
            stages={
                key: {"label": label, "status": "pending", "done": 0, "total": 0, "detail": "", "elapsed_s": None}
                for key, label in ai_job.STAGES
            },
        )

    manager = ai_job.AIModeJobManager()

    class RunnableRunner:
        report: dict = {}

        def __init__(self):
            self.report = {}

        async def download(self): pass
        async def clean(self): pass
        async def review(self): pass
        async def translate(self): pass
        async def render(self): pass
        async def finish(self): pass

    class FailingRunner(RunnableRunner):
        async def render(self):
            raise RuntimeError("VM restarted")

    class BlockedRunner(RunnableRunner):
        def __init__(self):
            self.report = {"editorial_blockers": 1}

    seed()
    failed = make_job("j_fail")
    asyncio.run(manager._run(failed, FailingRunner()))
    assert failed.status == "failed"
    assert ckpt.load_render_state(chapter_id) is not None

    ok = make_job("j_ok")
    asyncio.run(manager._run(ok, RunnableRunner()))
    assert ok.status == "completed"
    assert ckpt.load_render_state(chapter_id) is None

    seed()
    blocked = make_job("j_blocked")
    asyncio.run(manager._run(blocked, BlockedRunner()))
    assert blocked.status == "completed_with_blockers"
    assert ckpt.load_render_state(chapter_id) is not None


def test_invalidate_renders_drops_checkpoint_entries(tmp_path, monkeypatch):
    from app.dependencies import pipeline

    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    runner = _new_runner(monkeypatch, FakeRender(output, calls))
    asyncio.run(runner.render())
    assert calls == [0, 1, 2, 3]
    monkeypatch.setattr(pipeline, "_sync_output_dir", lambda *args, **kwargs: None)
    runner._invalidate_renders([1])

    state = ckpt.load_render_state(CHAPTER)
    assert "1" not in state["pages"]
    assert set(state["pages"]) == {"0", "2", "3"}
    assert manifests.load_manifest_raw(CHAPTER)["pages"][1]["rendered"] is False

    resume_calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, resume_calls)).render())
    assert resume_calls == [1]


def test_postprocess_refresh_drops_stale_and_restores_missing_entries(tmp_path, monkeypatch):
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, calls)).render())

    state = ckpt.load_render_state(CHAPTER)
    state["pages"].pop("0")
    ckpt.save_render_state(CHAPTER, state)
    clean = processed / "clean_002.png"
    clean.write_bytes(clean.read_bytes() + b"stale")
    manifest = manifests.load_manifest_raw(CHAPTER)
    manifests.invalidate_page_render(manifest, 2)
    manifests.save_manifest_raw(CHAPTER, manifest)

    runner = _new_runner(monkeypatch, FakeRender(output, []))
    runner._refresh_render_checkpoint()
    refreshed = ckpt.load_render_state(CHAPTER)
    assert set(refreshed["pages"]) == {"0", "1", "3"}
    assert refreshed["pages"]["0"]["input_signature"] == render_input_signature(
        manifests.load_manifest_raw(CHAPTER), 0
    )


def test_postprocess_refresh_drops_entries_for_skipped_pages(tmp_path, monkeypatch):
    # P3-12 (review 2026-12-21): a page skipped after its render checkpoint
    # entry was stored must lose the stale entry on refresh.
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, calls)).render())
    assert set(ckpt.load_render_state(CHAPTER)["pages"]) == {"0", "1", "2", "3"}

    manifest = manifests.load_manifest_raw(CHAPTER)
    manifest["pages"][1]["skipped"] = True
    manifests.save_manifest_raw(CHAPTER, manifest)

    runner = _new_runner(monkeypatch, FakeRender(output, []))
    runner._refresh_render_checkpoint()
    refreshed = ckpt.load_render_state(CHAPTER)
    assert set(refreshed["pages"]) == {"0", "2", "3"}


def _capture_warnings():
    messages: list[str] = []
    sink_id = logger.add(
        lambda text: messages.append(str(text)),
        format="{level} {message}",
        level="WARNING",
    )
    return messages, sink_id


def test_restore_stamp_does_not_count_hit_when_manifest_missing(tmp_path, monkeypatch):
    # Finding 5: a manifest 404 during stamp restore must not count the
    # page as a checkpoint hit -- it was never stamped.
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    runner = _new_runner(monkeypatch, FakeRender(output, calls))
    asyncio.run(runner.render())
    assert calls == [0, 1, 2, 3]
    entry = ckpt.load_render_state(CHAPTER)["pages"]["0"]
    snapshot = manifests.load_manifest_raw(CHAPTER)

    def _missing(_chapter_id):
        raise HTTPException(status_code=404, detail="manifest missing")

    monkeypatch.setattr(ai_job, "load_manifest_raw", _missing)

    messages, sink_id = _capture_warnings()
    try:
        stamped = runner._restore_render_checkpoint_stamp(
            0, entry, output / "page_000.png"
        )
    finally:
        logger.remove(sink_id)
    assert stamped is False
    assert any("render checkpoint" in message.lower() for message in messages)

    fresh = _new_runner(monkeypatch, FakeRender(output, []))
    fresh.report["render_checkpoint"] = {"hits": 0, "adopted": 0, "misses": 0, "saved": 0}
    fresh._prepare_render_checkpoint([0], snapshot)
    assert fresh.report["render_checkpoint"]["hits"] == 0


def test_checkpoint_write_failure_logs_warning_and_degrades(tmp_path, monkeypatch):
    # Finding 11: a checkpoint write failure (disk full, permissions) must
    # degrade gracefully but observably -- warning logged, no crash, and
    # the in-memory entry rolled back so no phantom hit is recorded.
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    runner = _new_runner(monkeypatch, FakeRender(output, []))
    manifest = manifests.load_manifest_raw(CHAPTER)
    out_path = output / "page_000.png"
    out_path.write_bytes(b"RENDERED-PAGE-0")
    entry = runner._render_checkpoint_entry(manifest, 0, out_path)
    assert entry is not None

    def _disk_full(_chapter_id, _state):
        raise OSError("No space left on device")

    monkeypatch.setattr(ckpt, "save_render_state", _disk_full)

    messages, sink_id = _capture_warnings()
    try:
        stored = runner._store_render_checkpoint_entry(0, entry)
    finally:
        logger.remove(sink_id)
    assert stored is False
    assert any("No space left on device" in message for message in messages)
    assert "0" not in runner._load_render_checkpoint()["pages"]


def test_checkpoint_read_failure_logs_warning_and_degrades(tmp_path, monkeypatch):
    # Finding 11 (read side): a checkpoint load failure must log a warning
    # instead of silently disabling resume.
    _build_chapter(tmp_path / "chapter", monkeypatch)
    runner = _new_runner(monkeypatch, FakeRender(tmp_path, []))
    runner._render_checkpoint_state = None

    def _boom(_chapter_id):
        raise RuntimeError("corrupt checkpoint store")

    monkeypatch.setattr(ckpt, "load_render_state", _boom)

    messages, sink_id = _capture_warnings()
    try:
        state = runner._load_render_checkpoint()
    finally:
        logger.remove(sink_id)
    assert state["pages"] == {}
    assert any("corrupt checkpoint store" in message for message in messages)


def test_clean_content_edit_without_revision_bump_invalidates_checkpoint(
    tmp_path, monkeypatch
):
    # Finding 12 probe: editing clean-image bytes without touching any
    # revision number must change the input signature and re-render the
    # page -- a revision-only signature would false-hit here.
    processed, output = _build_chapter(tmp_path / "chapter", monkeypatch)
    calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, calls)).render())
    assert calls == [0, 1, 2, 3]

    manifest_before = manifests.load_manifest_raw(CHAPTER)
    signature_before = render_input_signature(manifest_before, 1)
    clean_revision_before = manifest_before["pages"][1]["clean_revision"]

    Image.new("RGB", (16, 16), (10, 20, 30)).save(processed / "clean_001.png")

    manifest_after = manifests.load_manifest_raw(CHAPTER)
    assert manifest_after["pages"][1]["clean_revision"] == clean_revision_before
    assert render_input_signature(manifest_after, 1) != signature_before

    resume_calls = []
    asyncio.run(_new_runner(monkeypatch, FakeRender(output, resume_calls)).render())
    assert resume_calls == [1]
