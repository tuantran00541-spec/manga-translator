from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import series_memory
from app.project_mode import memory_chapter, store

router = APIRouter(prefix="/api/project_mode", tags=["project-mode"])


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    provider: str = store.DEFAULT_PROVIDER
    model: str = store.DEFAULT_MODEL
    target_lang: str = store.DEFAULT_TARGET_LANG
    comic_format: str = "manhwa"
    story_notes: str = Field(default="", max_length=1500)
    series_memory: str = Field(default="", max_length=20000)


class ChapterCreate(BaseModel):
    url: str = Field(default="", max_length=2048)
    title: str = Field(default="", max_length=300)
    source_chapter_id: str = Field(default="", max_length=128)


class SeriesMemoryUpdate(BaseModel):
    text: str = Field(default="", max_length=20000)
    notes: str = Field(default="", max_length=1500)


class ChapterUpdate(BaseModel):
    state: str = ""
    job_id: str | None = None
    chapter_id: str | None = None
    error: str | None = None


@router.get("/config")
async def project_mode_config() -> dict:
    """Defaults for the separate project tab. No secrets are returned."""
    return {
        "provider": store.DEFAULT_PROVIDER,
        "model": store.DEFAULT_MODEL,
        "target_lang": store.DEFAULT_TARGET_LANG,
        "comic_formats": list(store.COMIC_FORMATS),
        "task_states": list(store.TASK_STATES),
        "separate_from_ai_mode": True,
        "series_memory_scope": "project",
    }


@router.get("/projects")
async def list_projects() -> dict:
    return {"projects": store.list_projects()}


@router.post("/projects", status_code=201)
async def create_project(req: ProjectCreate) -> dict:
    try:
        project = store.create_project(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    key = series_memory.project_key(project["id"])
    if key and (req.series_memory.strip() or req.story_notes.strip()):
        series_memory.seed_manual_text(key, req.series_memory, req.story_notes)
    return {"project": project}


@router.get("/projects/{project_id}")
async def get_project(project_id: str) -> dict:
    project = store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    return {"project": project}


def _memory_key(project_id: str) -> str:
    if store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    key = series_memory.project_key(project_id)
    if key is None:
        raise HTTPException(status_code=422, detail="invalid project id")
    return key


@router.get("/projects/{project_id}/series-memory")
async def get_project_series_memory(project_id: str) -> dict:
    """Series memory scoped to this project (names/terms/address)."""
    key = _memory_key(project_id)
    data = series_memory.load(key)
    return {
        "key": key,
        "scope": "project",
        "text": series_memory.to_text(data),
        "notes": data["notes"],
        "counts": {kind: len(data[kind]) for kind in ("names", "terms", "address", "characters")},
        "chapters": len(data["chapters"]),
    }


@router.put("/projects/{project_id}/series-memory")
async def put_project_series_memory(project_id: str, req: SeriesMemoryUpdate) -> dict:
    key = _memory_key(project_id)
    data = series_memory.seed_manual_text(key, req.text, req.notes)
    return {
        "key": key,
        "scope": "project",
        "text": series_memory.to_text(data),
        "notes": data["notes"],
        "counts": {kind: len(data[kind]) for kind in ("names", "terms", "address", "characters")},
    }


@router.get("/projects/{project_id}/memory-chapter")
async def get_memory_chapter(project_id: str) -> dict:
    project = store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    return {"filename": "memory_chapter.md",
            "markdown": memory_chapter.read(project_id, project.get("name") or "")}


class MemoryChapterUpdate(BaseModel):
    chapter_id: str = Field(min_length=1, max_length=128)


@router.post("/projects/{project_id}/memory-chapter/update")
async def update_memory_chapter(project_id: str, req: MemoryChapterUpdate) -> dict:
    """(Re)write memory_chapter.md from an already-translated chapter."""
    project = store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    chapter = next(
        (c for c in project.get("chapters") or []
         if c.get("chapter_id") == req.chapter_id or c.get("source_chapter_id") == req.chapter_id),
        {"id": "", "title": req.chapter_id},
    )
    try:
        result = await _update_memory_chapter(project, chapter, req.chapter_id)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"memory update failed: {exc}") from exc
    return {"filename": "memory_chapter.md", **result}


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str) -> dict:
    if not store.delete_project(project_id):
        raise HTTPException(status_code=404, detail="project not found")
    return {"deleted": project_id}


@router.post("/projects/{project_id}/chapters", status_code=201)
async def add_chapter(project_id: str, req: ChapterCreate) -> dict:
    try:
        chapter = store.add_chapter(project_id, req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if chapter is None:
        raise HTTPException(status_code=404, detail="project not found")
    return {"chapter": chapter}


_RUN_TASKS: dict[str, object] = {}


def _chapter_label(project: dict, chapter: dict) -> str:
    chapters = project.get("chapters") or []
    for index, item in enumerate(chapters, start=1):
        if item.get("id") == chapter.get("id"):
            return f"Chapter {index}"
    return str(chapter.get("title") or chapter.get("id") or "Chapter")


async def _update_memory_chapter(project: dict, chapter: dict, chapter_id: str) -> dict:
    """After a chapter finishes, the model writes memory_chapter.md.

    Counts and rules merge deterministically; the latest-chapter section
    is written by the project model. Failures never fail the chapter.
    """
    from app.manifest_utils import load_manifest_raw

    label = _chapter_label(project, chapter)
    manifest = await asyncio.to_thread(load_manifest_raw, chapter_id)
    texts, characters, cast = memory_chapter.chapter_texts_and_cast(manifest)
    key = series_memory.project_key(project["id"])
    series = series_memory.load(key) if key else series_memory.empty()
    if not characters:
        characters = [e.get("name") for e in series.get("characters") or [] if e.get("name")]
    counts = memory_chapter.count_appearances(characters, texts)
    rules = memory_chapter.rules_from_memory(series, cast)
    summary, model_written = await asyncio.to_thread(
        memory_chapter.summarize_with_model,
        project.get("provider") or store.DEFAULT_PROVIDER,
        project.get("model") or store.DEFAULT_MODEL,
        project.get("target_lang") or store.DEFAULT_TARGET_LANG,
        label,
        texts,
        characters,
    )
    text = memory_chapter.update_after_chapter(
        project["id"], project.get("name") or "", label, counts, rules, summary)
    return {"label": label, "model_written": model_written,
            "characters": counts, "markdown": text}


async def _run_project_sequential(project_id: str) -> None:
    """Run pending chapters one at a time through the native AI-mode job."""
    from app.routers.ai_mode import AIModeStartRequest, _start_ai_mode, ai_mode_jobs

    project = store.get_project(project_id)
    if project is None:
        return
    # Series memory is scoped to the project: every chapter in this
    # project reads and teaches the same names/terms/address memory,
    # whatever URL (or local chapter_id) it came from.
    memory_key = series_memory.project_key(project_id) or ""
    if memory_key:
        series_memory.seed_manual_text(
            memory_key,
            project.get("series_memory") or "",
            project.get("story_notes") or "",
        )
    for chapter in list(project.get("chapters", [])):
        if chapter.get("state") == "done":
            continue
        if not chapter.get("url") and not chapter.get("source_chapter_id"):
            continue
        store.update_chapter(project_id, chapter["id"], {"state": "running", "error": ""})
        try:
            req = AIModeStartRequest(
                url=chapter.get("url") or None,
                chapter_id=chapter.get("source_chapter_id") or None,
                provider=project.get("provider") or store.DEFAULT_PROVIDER,
                model=project.get("model") or store.DEFAULT_MODEL,
                target_lang=project.get("target_lang") or store.DEFAULT_TARGET_LANG,
                comic_format=project.get("comic_format") or "manhwa",
                story_notes=project.get("story_notes") or "",
                series_key=memory_key,
            )
            started = await _start_ai_mode(req)
            job_id = started.get("job_id") or ""
            store.update_chapter(project_id, chapter["id"], {"job_id": job_id})
            timeout = float(os.getenv("MANGA_PROJECT_JOB_TIMEOUT_S", "1800") or 1800)
            # Poll snapshot with a deadline: wait_for() cannot interrupt a
            # job stuck in a worker thread (finish gate), so it would hang
            # the whole project queue (verified live 2026-12-26).
            wait_task = asyncio.create_task(ai_mode_jobs.wait_for_job(job_id))
            try:
                final = await asyncio.wait_for(asyncio.shield(wait_task), timeout=timeout)
            except TimeoutError:
                wait_task.cancel()
                raise TimeoutError(f"job {job_id} exceeded {timeout:.0f}s") from None
            ok = final.get("status") in {"done", "completed", "success"}
            done_chapter_id = final.get("chapter_id") or chapter.get("source_chapter_id") or ""
            store.update_chapter(
                project_id,
                chapter["id"],
                {
                    "state": "done" if ok else "error",
                    "chapter_id": done_chapter_id,
                    "error": "" if ok else str(final.get("error") or final.get("status") or "job failed"),
                },
            )
            if ok and done_chapter_id:
                # Model writes memory_chapter.md after translation.
                try:
                    await _update_memory_chapter(project, chapter, done_chapter_id)
                except Exception:
                    pass  # memory update must never fail a finished chapter
        except Exception as exc:  # continue-on-error: next chapter still runs
            detail = getattr(exc, "detail", None) or str(exc)
            store.update_chapter(project_id, chapter["id"], {"state": "error", "error": str(detail)[:500]})


@router.post("/projects/{project_id}/run")
async def run_project(project_id: str) -> dict:
    project = store.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="project not found")
    pending = [
        c for c in project.get("chapters", [])
        if c.get("state") != "done" and (c.get("url") or c.get("source_chapter_id"))
    ]
    if not pending:
        raise HTTPException(status_code=422, detail="project has no pending chapters")
    task = _RUN_TASKS.get(project_id)
    if task is not None and not task.done():
        raise HTTPException(status_code=409, detail="project is already running")
    _RUN_TASKS[project_id] = asyncio.create_task(_run_project_sequential(project_id))
    return {"project_id": project_id, "chapters_queued": len(pending), "mode": "sequential"}


@router.patch("/projects/{project_id}/chapters/{chapter_id}")
async def update_chapter(project_id: str, chapter_id: str, req: ChapterUpdate) -> dict:
    payload = {k: v for k, v in req.model_dump().items() if v is not None}
    try:
        chapter = store.update_chapter(project_id, chapter_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if chapter is None:
        raise HTTPException(status_code=404, detail="project or chapter not found")
    return {"chapter": chapter}
