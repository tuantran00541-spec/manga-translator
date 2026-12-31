from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import BASE_DIR

# Test/feature model for project mode. The API key itself is never stored
# here; it stays in the app secret store under the provider id.
DEFAULT_PROVIDER = "fpt"
DEFAULT_MODEL = "Qwen4-35B-A3B"
DEFAULT_TARGET_LANG = "vi"
COMIC_FORMATS = ("auto", "manhwa", "manga")
TASK_STATES = ("todo", "running", "done", "error")

_LOCK = threading.Lock()


def _store_path() -> Path:
    override = os.getenv("MANGA_PROJECT_MODE_STORE", "").strip()
    if override:
        return Path(override)
    return BASE_DIR / "data" / "project_mode" / "projects.json"


def _quarantine_corrupt(path: Path) -> Path:
    """Move a corrupt store aside instead of letting the next save erase it."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    target = path.with_name(f"{path.name}.corrupt-{stamp}-{uuid.uuid4().hex[:8]}")
    path.replace(target)  # raises if it cannot: caller must not overwrite
    return target


def _load() -> dict:
    path = _store_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"projects": []}
    except UnicodeDecodeError:
        # Corrupt encoding is corruption like bad JSON: quarantine the
        # original bytes and start empty instead of letting every route
        # 500 on a file no save can ever repair.
        _quarantine_corrupt(path)
        return {"projects": []}
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("projects"), list):
        # Corrupt / wrong shape: quarantine the original bytes for manual
        # recovery, then start empty. Never return empty while the corrupt
        # file is still in place -- the next _save would overwrite every
        # project it held (L5).
        _quarantine_corrupt(path)
        return {"projects": []}
    return data


def _save(data: dict) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _now() -> float:
    return time.time()


def _clean_text(value: object, limit: int) -> str:
    return str(value or "").strip()[:limit]


def list_projects() -> list[dict]:
    with _LOCK:
        return list(_load()["projects"])


def get_project(project_id: str) -> dict | None:
    for project in list_projects():
        if project.get("id") == project_id:
            return project
    return None


def create_project(payload: dict) -> dict:
    name = _clean_text(payload.get("name"), 200)
    if not name:
        raise ValueError("name is required")
    comic_format = _clean_text(payload.get("comic_format"), 16).lower() or "manhwa"
    if comic_format not in COMIC_FORMATS:
        raise ValueError(f"comic_format must be one of {COMIC_FORMATS}")
    project = {
        "id": uuid.uuid4().hex[:12],
        "name": name,
        "provider": _clean_text(payload.get("provider"), 64) or DEFAULT_PROVIDER,
        "model": _clean_text(payload.get("model"), 128) or DEFAULT_MODEL,
        "translate_provider": _clean_text(payload.get("translate_provider"), 64),
        "translate_model": _clean_text(payload.get("translate_model"), 128),
        "target_lang": _clean_text(payload.get("target_lang"), 8) or DEFAULT_TARGET_LANG,
        "comic_format": comic_format,
        "genre": _clean_text(payload.get("genre"), 40).lower(),
        "story_notes": _clean_text(payload.get("story_notes"), 1500),
        "series_memory": _clean_text(payload.get("series_memory"), 20000),
        "chapters": [],
        "created_at": _now(),
        "updated_at": _now(),
    }
    with _LOCK:
        data = _load()
        data["projects"].append(project)
        _save(data)
    return project


def update_project(project_id: str, payload: dict) -> dict | None:
    with _LOCK:
        data = _load()
        for project in data["projects"]:
            if project.get("id") != project_id:
                continue
            for key, limit in (("series_memory", 20000), ("story_notes", 1500), ("genre", 40)):
                if key in payload:
                    val = _clean_text(payload.get(key), limit)
                    project[key] = val.lower() if key == "genre" else val
            project["updated_at"] = _now()
            _save(data)
            return project
    return None


def delete_project(project_id: str) -> bool:
    with _LOCK:
        data = _load()
        before = len(data["projects"])
        data["projects"] = [p for p in data["projects"] if p.get("id") != project_id]
        if len(data["projects"]) == before:
            return False
        _save(data)
        return True


def add_chapter(project_id: str, payload: dict) -> dict | None:
    url = _clean_text(payload.get("url"), 2048)
    title = _clean_text(payload.get("title"), 300)
    if not url and not title:
        raise ValueError("url or title is required")
    chapter = {
        "id": uuid.uuid4().hex[:12],
        "url": url,
        "source_chapter_id": _clean_text(payload.get("source_chapter_id"), 128),
        "title": title or url,
        "state": "todo",
        "job_id": "",
        "chapter_id": "",
        "error": "",
        "warning": "",
        "created_at": _now(),
        "updated_at": _now(),
    }
    with _LOCK:
        data = _load()
        for project in data["projects"]:
            if project.get("id") == project_id:
                project.setdefault("chapters", []).append(chapter)
                project["updated_at"] = _now()
                _save(data)
                return chapter
    return None


def update_chapter(project_id: str, chapter_id: str, payload: dict) -> dict | None:
    state = _clean_text(payload.get("state"), 16).lower()
    if state and state not in TASK_STATES:
        raise ValueError(f"state must be one of {TASK_STATES}")
    with _LOCK:
        data = _load()
        for project in data["projects"]:
            if project.get("id") != project_id:
                continue
            for chapter in project.get("chapters", []):
                if chapter.get("id") != chapter_id:
                    continue
                if state:
                    chapter["state"] = state
                for key, limit in (("job_id", 128), ("chapter_id", 128), ("error", 500), ("warning", 500)):
                    if key in payload:
                        chapter[key] = _clean_text(payload.get(key), limit)
                chapter["updated_at"] = _now()
                project["updated_at"] = _now()
                _save(data)
                return chapter
    return None
