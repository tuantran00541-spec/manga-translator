"""Crash-safe disk checkpointing for A.I mode jobs across restarts."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from loguru import logger

import app.config as config
import app.manifest_utils as manifests

CHECKPOINT_FILENAME = "ai_mode_job.json"
WATERFALL_STATE_FILENAME = "waterfall_state.json"
REPAIR_STATE_FILENAME = "postprocess_repair_state.json"
RENDER_STATE_FILENAME = "render_state.json"
REVIEW_STATE_FILENAME = "review_state.json"
RESUMABLE_STATUSES = frozenset({"interrupted", "failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"pending", "running"})
# Bounded auto-resume (4A): an interrupted job restarts itself at most
# this many times across server restarts; manual resume is unbounded.
MAX_AUTO_RESUME_ATTEMPTS = 3


def checkpoint_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / CHECKPOINT_FILENAME


def waterfall_state_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / WATERFALL_STATE_FILENAME


def repair_state_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / REPAIR_STATE_FILENAME


def render_state_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / RENDER_STATE_FILENAME


def review_state_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / REVIEW_STATE_FILENAME


def state_fingerprint(payload: Any) -> str:
    """Stable content hash for checkpoint/cache invalidation.

    Callers build ``payload`` from everything that must invalidate cached
    work when it changes (chapter content, provider/model, prompt text or
    prompt version, story notes, glossary/characters, target language).
    Any difference produces a different fingerprint, so stale state is
    discarded instead of replayed.
    """
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_state_fresh(state: Any, expected_fingerprint: str | None) -> bool:
    """True only if ``state`` was written for exactly this fingerprint.

    Legacy state without a fingerprint, state marked completed, and state
    from different content/model/prompt/notes are all stale.
    """
    if not isinstance(state, dict) or not expected_fingerprint:
        return False
    if state.get("completed"):
        return False
    return str(state.get("fingerprint") or "") == str(expected_fingerprint)


def _save_stage_state(chapter_id: str, path: Path, state: dict[str, Any], label: str) -> Path | None:
    if not chapter_id or not isinstance(state, dict):
        return None
    chapter_dir = config.PROCESSED_DIR / str(chapter_id)
    if not chapter_dir.is_dir():
        return None
    try:
        _atomic_write_json(path, {**state, "saved_at": time.time()})
        return path
    except OSError as exc:
        logger.warning("Failed to persist {} state for {}: {}", label, chapter_id, exc)
        return None


def _load_stage_state(
    chapter_id: str,
    path: Path,
    *,
    expected_fingerprint: str | None = None,
    label: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Failed to load {} state for {} from {}: {}; treating as no checkpoint",
            label, chapter_id, path, exc,
        )
        return None
    if not isinstance(data, dict):
        return None
    if expected_fingerprint is not None and not is_state_fresh(data, expected_fingerprint):
        logger.warning("Expiring stale {} state for {} (fingerprint mismatch)", label, chapter_id)
        _clear_stage_state(path)
        return None
    return data


def _clear_stage_state(path: Path) -> bool:
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError as exc:
        logger.warning("Failed to clear checkpoint state {}: {}", path, exc)
    return False


def save_waterfall_state(chapter_id: str, state: dict[str, Any]) -> Path | None:
    return _save_stage_state(chapter_id, waterfall_state_path(str(chapter_id)), state, "waterfall")


def load_waterfall_state(
    chapter_id: str, *, expected_fingerprint: str | None = None,
) -> dict[str, Any] | None:
    """Load waterfall checkpoint state.

    When ``expected_fingerprint`` is given, state written for different
    content/model/prompt/notes (or legacy state with no fingerprint, or
    completed state) is expired: the file is removed and None returned,
    so a rerun can never replay stale stage results.
    """
    return _load_stage_state(
        chapter_id, waterfall_state_path(chapter_id), expected_fingerprint=expected_fingerprint, label="waterfall"
    )


def clear_waterfall_state(chapter_id: str) -> bool:
    return _clear_stage_state(waterfall_state_path(chapter_id))


def expire_waterfall_state(chapter_id: str) -> bool:
    """Drop the waterfall checkpoint after a job completes successfully.

    Callers should invoke this once results are committed (job done), so
    the next run starts clean instead of replaying the finished chapter.
    Kept separate from clear_waterfall_state so the intent is explicit at
    the call site; state is only ever kept for crash/failure resume.
    """
    return clear_waterfall_state(chapter_id)


def save_repair_state(chapter_id: str, state: dict[str, Any]) -> Path | None:
    return _save_stage_state(chapter_id, repair_state_path(str(chapter_id)), state, "repair")


def load_repair_state(
    chapter_id: str, *, expected_fingerprint: str | None = None,
) -> dict[str, Any] | None:
    state = _load_stage_state(
        chapter_id, repair_state_path(chapter_id), expected_fingerprint=expected_fingerprint, label="repair"
    )
    if state is None:
        return None
    # Wrong-shape JSON must degrade to fresh state, not crash the render
    # stage (night dig 2B R5).
    completed = state.get("completed_pages")
    active = state.get("active_page")
    if (completed is not None and not isinstance(completed, dict)) or (
            active is not None and not isinstance(active, dict)):
        logger.warning(
            "Repair state for {} has invalid shape; treating as no checkpoint", chapter_id)
        return None
    if isinstance(completed, dict):
        state["completed_pages"] = {
            str(k): v for k, v in completed.items() if isinstance(v, dict)
        }
    return state


def clear_repair_state(chapter_id: str) -> bool:
    return _clear_stage_state(repair_state_path(chapter_id))


def expire_repair_state(chapter_id: str) -> bool:
    """Drop postprocess repair checkpoint once the chapter job finishes cleanly."""
    return clear_repair_state(chapter_id)


def save_render_state(chapter_id: str, state: dict[str, Any]) -> Path | None:
    return _save_stage_state(chapter_id, render_state_path(str(chapter_id)), state, "render")


def load_render_state(
    chapter_id: str, *, expected_fingerprint: str | None = None,
) -> dict[str, Any] | None:
    return _load_stage_state(
        chapter_id, render_state_path(chapter_id), expected_fingerprint=expected_fingerprint, label="render"
    )


def clear_render_state(chapter_id: str) -> bool:
    return _clear_stage_state(render_state_path(chapter_id))


def expire_render_state(chapter_id: str) -> bool:
    """Drop render checkpoint once the chapter job finishes cleanly."""
    return clear_render_state(chapter_id)


def save_review_state(chapter_id: str, state: dict[str, Any]) -> Path | None:
    return _save_stage_state(chapter_id, review_state_path(str(chapter_id)), state, "review")


def load_review_state(chapter_id: str) -> dict[str, Any] | None:
    state = _load_stage_state(
        chapter_id, review_state_path(chapter_id), label="review")
    if state is None:
        return None
    pages = state.get("pages")
    if pages is not None and not isinstance(pages, dict):
        logger.warning(
            "Review state for {} has invalid shape; treating as no checkpoint", chapter_id)
        return None
    if isinstance(pages, dict):
        state["pages"] = {str(k): v for k, v in pages.items() if isinstance(v, dict)}
    return state


def clear_review_state(chapter_id: str) -> bool:
    return _clear_stage_state(review_state_path(chapter_id))


def expire_review_state(chapter_id: str) -> bool:
    """Drop review checkpoint once the chapter job finishes cleanly."""
    return clear_review_state(chapter_id)


def cleanup_chapter_lock_files(chapter_id: str) -> int:
    """Remove per-page lock files for a finished chapter.

    Page locks are one file per page and were never unlinked, so a
    180-page chapter permanently costs ~180 inodes. Called only at
    terminal job states, when no AI-mode work holds page locks; a
    later manual page operation recreates the lock file it needs.
    """
    chapter_dir = config.PROCESSED_DIR / str(chapter_id)
    removed = 0
    try:
        for lock_path in chapter_dir.glob("page_*.lock"):
            try:
                lock_path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    except OSError:
        pass
    return removed


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON so a hard kill can never leave a torn checkpoint behind.

    Each writer uses its own temp file (concurrent saves previously shared
    one ``.json.tmp`` and could interleave), the temp file is flushed and
    fsynced before the atomic replace, and the directory is fsynced after
    so the rename itself survives a VM death.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per call even when two threads hit the coarse Windows clock in
    # the same tick (time_ns() alone can collide there, sharing one tmp and
    # making a concurrent os.replace fail with FileNotFoundError).
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        # On Windows os.replace can raise PermissionError (WinError 32)
        # while another reader/writer has the destination open; retry a
        # few times with a short backoff instead of failing the save
        # (mirrors manifest_utils.atomic_replace).
        last_error: PermissionError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                last_error = None
                break
            except PermissionError as exc:
                last_error = exc
                if attempt < 7:
                    time.sleep(0.05)
        if last_error is not None:
            raise last_error
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _chapter_progress_summary(chapter_id: str) -> dict[str, Any]:
    """Compute real on-disk slice progress from manifest.json."""
    try:
        manifest = manifests.load_manifest_raw(chapter_id)
    except Exception:
        return {}
    pages = manifest.get("pages") or []
    active = [p for p in pages if not p.get("skipped")]
    cleaned = sum(
        1 for p in active
        if p.get("clean") and not p.get("process_required")
        and (config.PROCESSED_DIR / chapter_id / str(p["clean"])).is_file()
    )
    translated = 0
    for p in active:
        objs = [
            o for o in (p.get("text_objects") or [])
            if not o.get("removed") and o.get("ocr_eligible") is not False
        ]
        if not objs:
            if p.get("clean"):
                translated += 1
            continue
        if any(str(o.get("translation") or "").strip() for o in objs):
            translated += 1
    rendered = sum(
        1 for p in active
        if p.get("rendered") and (config.OUTPUT_DIR / chapter_id / str(p["rendered"])).is_file()
    )
    title = (
        str(manifest.get("series_title") or manifest.get("title") or manifest.get("source_url") or "").strip()
        or chapter_id
    )
    return {
        "title": title,
        "total_slices": len(active),
        "cleaned_slices": cleaned,
        "translated_slices": translated,
        "rendered_slices": rendered,
    }


def save_job_checkpoint(job: Any) -> Path | None:
    """Persist a safe JSON checkpoint (without API keys) under data/processed/<chapter_id>/."""
    chapter_id = getattr(job, "chapter_id", None) or getattr(getattr(job, "settings", None), "chapter_id", None)
    if not chapter_id:
        return None
    chapter_dir = config.PROCESSED_DIR / str(chapter_id)
    if not chapter_dir.is_dir():
        return None
    settings_dict = asdict(job.settings)
    settings_dict["chapter_id"] = str(chapter_id)
    ledger = getattr(job, "request_ledger", None)
    ledger_snapshot = None
    if ledger is not None and hasattr(ledger, "snapshot"):
        try:
            ledger_snapshot = ledger.snapshot()
        except Exception:
            ledger_snapshot = None
    cost_usd = job.cost_usd
    if ledger_snapshot and ledger_snapshot.get("requests"):
        cost_usd = ledger_snapshot.get("total_cost_usd")
        if cost_usd is None:
            cost_usd = ledger_snapshot.get("known_cost_usd")
    runner = getattr(job, "runner", None)
    routes = None
    if runner is not None and hasattr(runner, "routes_snapshot"):
        try:
            routes = runner.routes_snapshot()
        except Exception:
            routes = None
        if not isinstance(routes, dict):
            routes = None
    payload = {
        "version": 1,
        "job_id": str(job.job_id),
        "chapter_id": str(chapter_id),
        "status": str(job.status),
        "stage": job.stage,
        "stages": {k: dict(v) for k, v in (job.stages or {}).items()},
        "error": job.error,
        "cost_usd": cost_usd,
        "created_at": float(job.created_at),
        "updated_at": float(job.updated_at or time.time()),
        "settings": settings_dict,
        # Ledger + routes ride along so a resumed job keeps its cost
        # accounting and lane fallbacks instead of restarting at $0.
        "request_ledger": ledger_snapshot,
        "routes": routes,
        # Accumulated per-stage error lists live only in job.report;
        # journal them so a crash/resume does not silently lose QC,
        # translate, or render failures recorded before the crash.
        "report_errors": {
            key: list((getattr(job, "report", None) or {}).get(key) or [])
            for key in ("qc_errors", "chapter_local_qc_pending", "translate_errors", "render_errors", "clean_errors")
        },
        "auto_resume_attempts": int(getattr(job, "auto_resume_attempts", 0) or 0),
        "auto_resume_blocked": getattr(job, "auto_resume_blocked", None),
        "cancel_requested": bool(getattr(job, "cancel_requested", False)),
    }
    path = checkpoint_path(str(chapter_id))
    try:
        _atomic_write_json(path, payload)
        return path
    except OSError as exc:
        logger.warning("Failed to persist A.I mode checkpoint for {}: {}", chapter_id, exc)
        return None


def load_job_checkpoint(chapter_id: str) -> dict[str, Any] | None:
    path = checkpoint_path(chapter_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def clear_job_checkpoint(chapter_id: str) -> bool:
    cleared = clear_waterfall_state(chapter_id)
    cleared = clear_render_state(chapter_id) or cleared
    cleared = clear_repair_state(chapter_id) or cleared
    cleared = clear_review_state(chapter_id) or cleared
    path = checkpoint_path(chapter_id)
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        pass
    return cleared


def mark_interrupted_jobs() -> int:
    """Called on server startup: mark any pending/running checkpoints as interrupted."""
    if not config.PROCESSED_DIR.exists():
        return 0
    marked = 0
    now = time.time()
    for chapter_dir in config.PROCESSED_DIR.iterdir():
        if not chapter_dir.is_dir():
            continue
        path = chapter_dir / CHECKPOINT_FILENAME
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("status") in ACTIVE_STATUSES:
            cancelled = bool(data.get("cancel_requested")) or data.get("status") == "cancelled"
            data["status"] = "cancelled" if cancelled else "interrupted"
            data["updated_at"] = now
            stage = data.get("stage")
            stages = data.get("stages")
            if isinstance(stages, dict) and stage in stages and isinstance(stages[stage], dict):
                if stages[stage].get("status") == "running":
                    stages[stage]["status"] = "cancelled" if cancelled else "interrupted"
            try:
                _atomic_write_json(path, data)
                if not cancelled:
                    marked += 1
            except OSError:
                pass
    return marked


def bump_auto_resume_attempts(chapter_id: str) -> int | None:
    """Consume one auto-resume attempt before starting, returning the new count."""
    data = load_job_checkpoint(chapter_id)
    if data is None or data.get("status") != "interrupted":
        return None
    attempts = int(data.get("auto_resume_attempts") or 0) + 1
    data["auto_resume_attempts"] = attempts
    data["updated_at"] = time.time()
    try:
        _atomic_write_json(checkpoint_path(chapter_id), data)
    except OSError as exc:
        logger.warning("Failed to bump auto-resume attempts for {}: {}", chapter_id, exc)
        return None
    return attempts


def refund_auto_resume_attempt(chapter_id: str) -> bool:
    """Give back an attempt consumed by a start that never ran (409/503 race)."""
    data = load_job_checkpoint(chapter_id)
    if data is None or data.get("status") != "interrupted":
        return False
    data["auto_resume_attempts"] = max(0, int(data.get("auto_resume_attempts") or 0) - 1)
    data["updated_at"] = time.time()
    try:
        _atomic_write_json(checkpoint_path(chapter_id), data)
        return True
    except OSError as exc:
        logger.warning("Failed to refund auto-resume attempt for {}: {}", chapter_id, exc)
        return False


def mark_auto_resume_blocked(chapter_id: str, reason: str) -> bool:
    """Persist that auto-resume must never retry this checkpoint (4A)."""
    data = load_job_checkpoint(chapter_id)
    if data is None or data.get("status") != "interrupted":
        return False
    data["auto_resume_blocked"] = str(reason)
    data["updated_at"] = time.time()
    try:
        _atomic_write_json(checkpoint_path(chapter_id), data)
        return True
    except OSError as exc:
        logger.warning("Failed to mark auto-resume blocked for {}: {}", chapter_id, exc)
        return False


def _partial_download_progress(
    chapter_id: str, checkpoint: dict[str, Any]
) -> dict[str, Any] | None:
    """Progress for a chapter whose download never produced a manifest (4A)."""
    state_path = config.RAW_DIR / chapter_id / "download_state.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = None
        if isinstance(state, dict):
            urls = state.get("image_urls") or []
            return {
                "title": str(state.get("source_url") or chapter_id),
                "total_slices": len(urls) if isinstance(urls, list) else 0,
                "cleaned_slices": 0,
                "translated_slices": 0,
                "rendered_slices": 0,
                "download_incomplete": True,
            }
    # Killed before download_state.json existed: the saved source URL
    # still makes the job resumable from scratch (4A review).
    settings = checkpoint.get("settings") or {}
    source_url = str(settings.get("url") or "") if isinstance(settings, dict) else ""
    if source_url:
        return {
            "title": source_url,
            "total_slices": 0,
            "cleaned_slices": 0,
            "translated_slices": 0,
            "rendered_slices": 0,
            "download_incomplete": True,
        }
    return None


def list_resumable_jobs(*, active_chapter_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Return interrupted/failed/cancelled A.I mode jobs that can be resumed from disk."""
    if not config.PROCESSED_DIR.exists():
        return []
    active_ids = active_chapter_ids or set()
    items: list[dict[str, Any]] = []
    for chapter_dir in config.PROCESSED_DIR.iterdir():
        if not chapter_dir.is_dir():
            continue
        chapter_id = chapter_dir.name
        if chapter_id in active_ids:
            continue
        data = load_job_checkpoint(chapter_id)
        if not data or data.get("status") not in RESUMABLE_STATUSES:
            continue
        if (chapter_dir / "manifest.json").is_file():
            progress = _chapter_progress_summary(chapter_id)
            if not progress:
                continue
        else:
            # No manifest yet: resumable only when a partial download
            # left state (or a saved source URL) behind (4A).
            progress = _partial_download_progress(chapter_id, data)
            if not progress:
                continue
        items.append({**data, "progress": progress})
    items.sort(key=lambda item: float(item.get("updated_at") or 0.0), reverse=True)
    return items
