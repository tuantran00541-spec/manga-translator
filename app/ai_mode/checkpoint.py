"""Crash-safe disk checkpointing for A.I mode jobs across restarts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from loguru import logger

import app.config as config
import app.manifest_utils as manifests

CHECKPOINT_FILENAME = "ai_mode_job.json"
WATERFALL_STATE_FILENAME = "waterfall_state.json"
RESUMABLE_STATUSES = frozenset({"interrupted", "failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"pending", "running"})


def checkpoint_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / CHECKPOINT_FILENAME


def waterfall_state_path(chapter_id: str) -> Path:
    return config.PROCESSED_DIR / chapter_id / WATERFALL_STATE_FILENAME


def save_waterfall_state(chapter_id: str, state: dict[str, Any]) -> Path | None:
    if not chapter_id or not isinstance(state, dict):
        return None
    chapter_dir = config.PROCESSED_DIR / str(chapter_id)
    if not chapter_dir.is_dir():
        return None
    path = waterfall_state_path(str(chapter_id))
    try:
        _atomic_write_json(path, state)
        return path
    except OSError as exc:
        logger.warning("Failed to persist waterfall state for {}: {}", chapter_id, exc)
        return None


def load_waterfall_state(chapter_id: str) -> dict[str, Any] | None:
    path = waterfall_state_path(chapter_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def clear_waterfall_state(chapter_id: str) -> bool:
    path = waterfall_state_path(chapter_id)
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        pass
    return False


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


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
    payload = {
        "version": 1,
        "job_id": str(job.job_id),
        "chapter_id": str(chapter_id),
        "status": str(job.status),
        "stage": job.stage,
        "stages": {k: dict(v) for k, v in (job.stages or {}).items()},
        "error": job.error,
        "cost_usd": job.cost_usd,
        "created_at": float(job.created_at),
        "updated_at": float(job.updated_at or time.time()),
        "settings": settings_dict,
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
    clear_waterfall_state(chapter_id)
    path = checkpoint_path(chapter_id)
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        pass
    return False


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
            data["status"] = "interrupted"
            data["updated_at"] = now
            stage = data.get("stage")
            stages = data.get("stages")
            if isinstance(stages, dict) and stage in stages and isinstance(stages[stage], dict):
                if stages[stage].get("status") == "running":
                    stages[stage]["status"] = "interrupted"
            try:
                _atomic_write_json(path, data)
                marked += 1
            except OSError:
                pass
    return marked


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
        if not (chapter_dir / "manifest.json").is_file():
            continue
        data = load_job_checkpoint(chapter_id)
        if not data or data.get("status") not in RESUMABLE_STATUSES:
            continue
        progress = _chapter_progress_summary(chapter_id)
        if not progress:
            continue
        items.append({**data, "progress": progress})
    items.sort(key=lambda item: float(item.get("updated_at") or 0.0), reverse=True)
    return items
