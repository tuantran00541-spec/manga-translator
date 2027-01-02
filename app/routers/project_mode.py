from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app import series_memory
from app.project_mode import memory_chapter, store

router = APIRouter(prefix="/api/project_mode", tags=["project-mode"])


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    provider: str = store.DEFAULT_PROVIDER
    model: str = store.DEFAULT_MODEL
    translate_provider: str = Field(default="", max_length=64)
    translate_model: str = Field(default="", max_length=128)
    target_lang: str = store.DEFAULT_TARGET_LANG
    comic_format: str = "manhwa"
    genre: str = Field(default="", max_length=40)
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
    data = series_memory.replace_manual_text(key, req.text, req.notes)
    # Keep projects.json in sync so deleted entries cannot be resurrected on run.
    store.update_project(project_id, {
        "series_memory": series_memory.to_text(data),
        "story_notes": data["notes"],
    })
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
    # Stop a live run first (L5): deleting under a running sequential task
    # left it translating the remaining chapters from its stale snapshot.
    _request_stop(project_id)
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


# Live project runs: project_id -> {"task", "job_id", "stop_requested"}.
# Entries are removed by a done-callback when the run ends for any reason
# (finished, error, or user stop), so no ghost state leaks.
_RUN_STATE: dict[str, dict] = {}

_DONE_STATUSES = {"done", "completed", "success", "completed_with_blockers"}


def _blockers_text(final: dict) -> str:
    report = final.get("report") or {}
    # Ledger counts are deduplicated across gates; the raw counters
    # below overlap (fit inside finish/layout, residue counted by two
    # gates) and must not be summed or printed as a total.
    if isinstance(report.get("unique_blocker_count"), int):
        parts = [f"unique_blockers={report['unique_blocker_count']}"]
        by_root = report.get("blockers_by_root_kind") or {}
        if by_root:
            parts.append("by_kind=" + ",".join(
                f"{kind}:{count}" for kind, count in sorted(by_root.items())))
        if report.get("policy_pending_count"):
            parts.append(f"policy_pending={report['policy_pending_count']}")
        if report.get("qc_queue_count"):
            parts.append(f"qc_queue={report['qc_queue_count']}")
        return ", ".join(parts)
    parts = []
    for key in (
        "editorial_blockers", "finish_blockers", "render_fit_blockers",
        "render_layout_blockers", "translate_errors", "clean_errors",
        "qc_errors", "render_errors", "waterfall_blockers",
        "chapter_unchecked_slices", "chapter_recovery_pending",
        "chapter_local_qc_pending",
    ):
        value = report.get(key)
        if value:
            count = len(value) if isinstance(value, (list, tuple)) else int(value)
            parts.append(f"{key}={count}")
    return ", ".join(parts)


def _chapter_label(project: dict, chapter: dict) -> str:
    chapters = project.get("chapters") or []
    for index, item in enumerate(chapters, start=1):
        if item.get("id") == chapter.get("id"):
            return f"Chapter {index}"
    return str(chapter.get("title") or chapter.get("id") or "Chapter")


async def _update_memory_chapter(project: dict, chapter: dict, chapter_id: str) -> dict:
    """After a chapter finishes, the model writes memory_chapter.md.

    Counts and rules merge deterministically; the latest-chapter section
    is written by the project model. When ``chapter`` carries
    ``_withhold_cast_rules=True`` (e.g. finished with QC blockers), unverified
    chapter cast/address rules are withheld so tainted chapters cannot poison
    chapter N+1.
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
    learn_cast_rules = not bool(chapter.get("_withhold_cast_rules"))
    rules = memory_chapter.rules_from_memory(series, cast if learn_cast_rules else None)
    run_state = _RUN_STATE.get(project["id"]) or {}
    summary, model_written, summary_meta = await asyncio.to_thread(
        memory_chapter.summarize_with_model,
        project.get("provider") or store.DEFAULT_PROVIDER,
        project.get("model") or store.DEFAULT_MODEL,
        project.get("target_lang") or store.DEFAULT_TARGET_LANG,
        label,
        texts,
        characters,
        cancel_check=lambda: bool(run_state.get("stop_requested")),
    )
    text = memory_chapter.update_after_chapter(
        project["id"], project.get("name") or "", label, counts, rules, summary)
    warning = ""
    if not model_written:
        reason = str((summary_meta or {}).get("fallback_reason") or "model summary unavailable")
        warning = f"Bộ nhớ chương dùng bản trích xuất dự phòng: {reason}"[:500]
    return {"label": label, "model_written": model_written, "warning": warning,
            "characters": counts, "markdown": text, "summary_meta": summary_meta}


async def _run_project_sequential(project_id: str) -> None:
    """Run pending chapters one at a time through the native AI-mode job.

    No timeout of any kind: a chapter runs until it finishes, fails for
    real, or the user stops the project. A translated chapter with QC
    blockers (completed_with_blockers) counts as done with a warning and
    still updates memory_chapter.md; it is never re-run from scratch.
    """
    from app.routers.ai_mode import AIModeStartRequest, _start_ai_mode, ai_mode_jobs

    state = _RUN_STATE.setdefault(project_id, {"stop_requested": False, "job_id": ""})
    project = store.get_project(project_id)
    if project is None:
        return
    # Series memory is scoped to the project: every chapter in this
    # project reads and teaches the same names/terms/address memory,
    # whatever URL (or local chapter_id) it came from. Seed only once if the
    # canonical series_memory file does not exist yet so edits/deletions made
    # via PUT /series-memory are never resurrected from projects.json.
    memory_key = series_memory.project_key(project_id) or ""
    if memory_key and not series_memory.exists(memory_key):
        seed_mem = project.get("series_memory") or ""
        seed_notes = project.get("story_notes") or ""
        if seed_mem.strip() or seed_notes.strip():
            series_memory.seed_manual_text(memory_key, seed_mem, seed_notes)
    for chapter in list(project.get("chapters", [])):
        if state.get("stop_requested"):
            break
        if store.get_project(project_id) is None:
            break  # deleted mid-run (L5): never translate from stale snapshot
        if chapter.get("state") == "done":
            continue
        if not chapter.get("url") and not chapter.get("source_chapter_id"):
            continue
        store.update_chapter(project_id, chapter["id"],
                             {"state": "running", "error": "", "warning": ""})
        try:
            # A chapter may carry both its source URL (provenance) and a
            # locally imported chapter_id (images already downloaded, e.g.
            # via the runner artifact when the site blocks this host).
            # AIModeStartRequest takes exactly one; the local chapter wins
            # so the run never re-downloads from the URL.
            req = AIModeStartRequest(
                url=None if chapter.get("source_chapter_id") else (chapter.get("url") or None),
                chapter_id=chapter.get("source_chapter_id") or None,
                provider=project.get("provider") or store.DEFAULT_PROVIDER,
                model=project.get("model") or store.DEFAULT_MODEL,
                translate_provider=project.get("translate_provider") or None,
                translate_model=project.get("translate_model") or None,
                target_lang=project.get("target_lang") or store.DEFAULT_TARGET_LANG,
                comic_format=project.get("comic_format") or "manhwa",
                story_notes=memory_chapter.story_notes_context(
                    project_id, project.get("story_notes") or ""),  # S4 wiring
                series_key=memory_key,
            )
            # A resumed job from a previous server life may hold the
            # single AI-mode slot; wait for it instead of failing every
            # chapter. No timeout: user stop breaks the wait.
            while True:
                try:
                    started = await _start_ai_mode(req)
                    break
                except Exception as exc:
                    if getattr(exc, "status_code", None) != 409 or state.get("stop_requested"):
                        raise
                    await asyncio.sleep(10)
            job_id = started.get("job_id") or ""
            state["job_id"] = job_id
            if state.get("stop_requested") and job_id:
                # Stop landed while _start_ai_mode was in flight and saw no
                # job_id to cancel (L4): cancel the just-started job now.
                try:
                    ai_mode_jobs.cancel(job_id)
                except Exception:
                    pass
            store.update_chapter(project_id, chapter["id"], {"job_id": job_id})
            # No timeout: wait until the job itself finishes, fails, or
            # the user stops the project (stop cancels this job).
            final = await ai_mode_jobs.wait_for_job(job_id)
            status = str(final.get("status") or "")
            done_chapter_id = final.get("chapter_id") or chapter.get("source_chapter_id") or ""
            missing_output_err = ""
            if status in _DONE_STATUSES and done_chapter_id:
                from app.ai_mode.job_finish import missing_rendered_output_pages
                expected_out, missing_out = await asyncio.to_thread(
                    missing_rendered_output_pages, done_chapter_id
                )
                if expected_out > 0 and missing_out:
                    preview = ", ".join(str(p) for p in missing_out[:10])
                    if len(missing_out) > 10:
                        preview += f" (+{len(missing_out) - 10} lát)"
                    missing_output_err = (
                        f"Thiếu {len(missing_out)}/{expected_out} trang ảnh output "
                        f"(lát: {preview}) — từ chối đánh dấu hoàn tất."
                    )
            if status in _DONE_STATUSES and not missing_output_err:
                warning = ""
                if status == "completed_with_blockers":
                    blockers = _blockers_text(final)
                    warning = "Hoàn tất với cảnh báo QC" + (f": {blockers}" if blockers else "")
                if done_chapter_id:
                    # Model writes memory_chapter.md BEFORE the chapter is
                    # marked done: pollers that see "done" fetch memory and
                    # may stop the server, which used to kill the memory
                    # call mid-flight and leave an empty memory file
                    # (live 2026-12-27, chapter 1).
                    try:
                        mem_chapter = (
                            {**chapter, "_withhold_cast_rules": True}
                            if status == "completed_with_blockers"
                            else chapter
                        )
                        memory_result = await _update_memory_chapter(
                            project,
                            mem_chapter,
                            done_chapter_id,
                        )
                        if memory_result.get("warning"):
                            warning = "; ".join(
                                part for part in (warning, memory_result["warning"]) if part)
                    except Exception as exc:
                        # Never fail a finished chapter, but never silent (S4).
                        memory_warning = f"Cập nhật bộ nhớ chương thất bại: {exc}"[:500]
                        warning = "; ".join(
                            part for part in (warning, memory_warning) if part)
                store.update_chapter(
                    project_id, chapter["id"],
                    {"state": "done", "chapter_id": done_chapter_id,
                     "error": "", "warning": warning},
                )
            elif status == "cancelled" or state.get("stop_requested"):
                store.update_chapter(
                    project_id, chapter["id"],
                    {"state": "todo", "chapter_id": done_chapter_id,
                     "error": "", "warning": "Đã dừng bởi người dùng"},
                )
                break
            else:
                store.update_chapter(
                    project_id, chapter["id"],
                    {"state": "error", "chapter_id": done_chapter_id,
                     "error": str(missing_output_err or final.get("error") or status or "job failed")[:500]},
                )
        except asyncio.CancelledError:
            store.update_chapter(
                project_id, chapter["id"],
                {"state": "todo", "error": "", "warning": "Đã dừng bởi người dùng"},
            )
            raise
        except Exception as exc:  # continue-on-error: next chapter still runs
            detail = getattr(exc, "detail", None) or str(exc)
            store.update_chapter(project_id, chapter["id"],
                                 {"state": "error", "error": str(detail)[:500]})
        finally:
            state["job_id"] = ""
    if "task" not in state:
        _RUN_STATE.pop(project_id, None)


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
    existing = _RUN_STATE.get(project_id)
    if existing is not None and not existing["task"].done():
        raise HTTPException(status_code=409, detail="project is already running")
    task = asyncio.create_task(_run_project_sequential(project_id))
    _RUN_STATE[project_id] = {"task": task, "job_id": "", "stop_requested": False}

    def _cleanup(_task, pid=project_id):
        entry = _RUN_STATE.get(pid)
        if entry is not None and entry.get("task") is _task:
            _RUN_STATE.pop(pid, None)

    task.add_done_callback(_cleanup)
    return {"project_id": project_id, "chapters_queued": len(pending), "mode": "sequential"}


def _request_stop(project_id: str) -> dict:
    entry = _RUN_STATE.get(project_id)
    if entry is None or entry["task"].done():
        return {"project_id": project_id, "stopped": False, "reason": "not running"}
    entry["stop_requested"] = True
    job_id = entry.get("job_id") or ""
    if job_id:
        from app.routers.ai_mode import ai_mode_jobs

        try:
            ai_mode_jobs.cancel(job_id)
        except Exception:
            pass
    return {"project_id": project_id, "stopped": True, "job_id": job_id}


@router.post("/projects/{project_id}/stop")
async def stop_project(project_id: str) -> dict:
    """Stop a running project: cancel the current job, run no more chapters.

    Limitation: cancelling marks the job cancelled and takes effect at
    the next stage boundary; a worker thread already inside a stage may
    hold resources until it returns (zombie worker), but the project
    queue itself stops immediately and never starts the next chapter.
    """
    if store.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return _request_stop(project_id)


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
