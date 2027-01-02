from __future__ import annotations

import json
from pathlib import Path

from fastapi import HTTPException

from app import series_memory
from app.agent.tools import ToolError
from app.config import BASE_DIR
from app.security import contains_secret_token, validate_chapter_id, validate_url


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False)


def _rel(path_str: str | None) -> str:
    if not path_str:
        return ""
    try:
        path = Path(path_str).resolve(strict=False)
        return path.relative_to(BASE_DIR.resolve(strict=False)).as_posix()
    except (OSError, ValueError):
        return str(path_str)


def _http_err(exc: HTTPException) -> ToolError:
    detail = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail, ensure_ascii=False)
    return ToolError(f"HTTP {exc.status_code}: {detail}")


def _chapters(_session, _args: dict) -> str:
    from app.routers.chapters import list_chapters

    rows = list_chapters()
    return _json([
        {
            "chapter_id": row.get("chapter_id"),
            "chapter_name": row.get("chapter_name") or "",
            "source_url": row.get("source_url") or "",
            "total_pages": int(row.get("total_pages") or 0),
            "workflow": row.get("workflow") or {},
            "updated_at": row.get("updated_at"),
        }
        for row in rows
    ])


def _page(_session, args: dict) -> str:
    from app.manifest_utils import load_manifest_raw
    from app.text_objects import ensure_page_text_objects

    chapter_id = str(args.get("chapter_id") or "").strip()
    try:
        validate_chapter_id(chapter_id)
        manifest = load_manifest_raw(chapter_id)
    except HTTPException as exc:
        raise _http_err(exc) from exc

    pages = manifest.get("pages") or []
    raw_idx = args.get("page_index")
    if raw_idx is None:
        summary = []
        for idx, page in enumerate(pages):
            if not isinstance(page, dict):
                continue
            objs = [o for o in (page.get("text_objects") or []) if isinstance(o, dict)]
            translated = sum(1 for o in objs if str(o.get("translation") or "").strip())
            summary.append({
                "page_index": idx,
                "skipped": bool(page.get("skipped")),
                "objects": len(objs),
                "translated": translated,
                "rendered": bool(page.get("rendered")),
                "render_skipped_objects": list(page.get("render_skipped_objects") or []),
            })
        return _json({
            "chapter_id": chapter_id,
            "chapter_name": manifest.get("chapter_name") or "",
            "source_url": manifest.get("source_url") or "",
            "workflow": manifest.get("workflow") or {},
            "total_pages": len(pages),
            "pages": summary,
        })

    try:
        page_index = int(raw_idx)
    except (TypeError, ValueError) as exc:
        raise ToolError("page_index must be an integer") from exc
    if not 0 <= page_index < len(pages):
        raise ToolError(f"page_index {page_index} out of range (0..{len(pages) - 1})")

    page = dict(pages[page_index])
    ensure_page_text_objects(page)
    objects = []
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict):
            continue
        objects.append({
            "id": str(obj.get("id") or ""),
            "ocr_text": str(obj.get("ocr_text") or ""),
            "source_read": str(obj.get("source_read") or ""),
            "translation": str(obj.get("translation") or ""),
            "role": str(obj.get("typography_role") or ""),
            "speaker": str(obj.get("speaker") or ""),
            "region": obj.get("region"),
            "editorial_disposition": obj.get("editorial_disposition"),
            "editorial_reviewed": bool(obj.get("editorial_reviewed")),
            "source_missing": bool(obj.get("source_missing")),
        })
    boxes_out = []
    for b_idx, box in enumerate(page.get("boxes") or []):
        if not isinstance(box, dict):
            continue
        boxes_out.append({
            "index": b_idx,
            "id": str(box.get("id") or ""),
            "x1": box.get("x1"),
            "y1": box.get("y1"),
            "x2": box.get("x2"),
            "y2": box.get("y2"),
            "confidence": round(float(box.get("confidence") or 0.0), 3),
            "manual": bool(box.get("manual")),
            "removed": bool(box.get("removed")),
            "overlap_context_only": bool(box.get("overlap_context_only")),
        })
    from app.config import OUTPUT_DIR
    rend_val = page.get("rendered")
    if isinstance(rend_val, str) and rend_val.strip():
        rend_rel = _rel(rend_val)
    else:
        rend_file = OUTPUT_DIR / chapter_id / f"page_{page_index:03d}.png"
        rend_rel = _rel(str(rend_file)) if rend_file.is_file() else ""
    return _json({
        "chapter_id": chapter_id,
        "page_index": page_index,
        "width": page.get("width"),
        "height": page.get("height"),
        "skipped": bool(page.get("skipped")),
        "original_path": _rel(page.get("original") if isinstance(page.get("original"), str) else ""),
        "cleaned_path": _rel((page.get("clean") or page.get("cleaned")) if isinstance(page.get("clean") or page.get("cleaned"), str) else ""),
        "rendered_path": rend_rel,
        "render_skipped_objects": list(page.get("render_skipped_objects") or []),
        "preserve_regions": list(page.get("preserve_regions") or []),
        "residue_regions": list(page.get("residue_regions") or []),
        "boxes": boxes_out,
        "text_objects": objects,
    })


def _preflight(_session, args: dict) -> str:
    from app.manifest_utils import load_manifest_raw
    from app.routers.export import _preflight_copy

    chapter_id = str(args.get("chapter_id") or "").strip()
    require_final = bool(args.get("require_final_approval", False))
    try:
        validate_chapter_id(chapter_id)
        manifest = load_manifest_raw(chapter_id)
    except HTTPException as exc:
        raise _http_err(exc) from exc
    result = _preflight_copy(manifest, require_final_approval=require_final)
    return _json({
        "chapter_id": chapter_id,
        "ready": bool(result.get("ready")),
        "blocker_count": int(result.get("blocker_count") or 0),
        "counts": result.get("counts") or {},
        "blockers": (result.get("blockers") or [])[:50],
    })


def _update_text(_session, args: dict) -> str:
    from app.dependencies import pipeline
    from app.manifest_utils import get_manifest_lock, invalidate_page_render, load_manifest_raw, save_manifest_raw
    from app.text_objects import ensure_page_text_objects

    chapter_id = str(args.get("chapter_id") or "").strip()
    updates = args.get("updates")
    if not isinstance(updates, list) or not updates:
        raise ToolError("updates must be a non-empty list of {page_index, id, translation?, ocr_text?, editorial_disposition?, editorial_reviewed?}")
    if len(updates) > 200:
        raise ToolError("at most 200 text object updates per call")

    try:
        validate_chapter_id(chapter_id)
    except HTTPException as exc:
        raise _http_err(exc) from exc

    for item in updates:
        if not isinstance(item, dict):
            raise ToolError("each update must be an object")
        for field in ("translation", "ocr_text"):
            val = item.get(field)
            if val is not None and contains_secret_token(str(val)):
                raise ToolError(f"{field} must not contain API keys or credentials")

    updated_count = 0
    touched_pages: set[int] = set()
    try:
        for item in updates:
            page_index = int(item["page_index"])
            obj_id = str(item["id"]).strip()
            if not obj_id:
                raise ToolError("each update needs a non-empty id")
            changes: dict = {}
            if "translation" in item and item["translation"] is not None:
                changes["translation"] = str(item["translation"])
            if "ocr_text" in item and item["ocr_text"] is not None:
                changes["ocr_text"] = str(item["ocr_text"])
            if changes:
                pipeline.update_text_object(chapter_id, page_index, obj_id, changes)
                updated_count += 1
                touched_pages.add(page_index)
            if "editorial_disposition" in item or "editorial_reviewed" in item:
                with get_manifest_lock(chapter_id):
                    manifest = load_manifest_raw(chapter_id)
                    pages = manifest.get("pages") or []
                    if not 0 <= page_index < len(pages):
                        raise ToolError(f"page_index {page_index} out of range")
                    ensure_page_text_objects(pages[page_index])
                    obj = next(
                        (o for o in (pages[page_index].get("text_objects") or [])
                         if isinstance(o, dict) and str(o.get("id")) == obj_id),
                        None,
                    )
                    if obj is None:
                        raise ToolError(f"text object {obj_id!r} not found on page {page_index}")
                    if "editorial_disposition" in item:
                        from app.editorial_gate import EDITORIAL_DISPOSITIONS
                        from app.region_policy import is_active_speech_object
                        disposition = str(item["editorial_disposition"] or "").strip().lower()
                        if disposition not in EDITORIAL_DISPOSITIONS:
                            raise ToolError(
                                f"invalid editorial_disposition: {item['editorial_disposition']!r}")
                        if disposition == "preserve" and is_active_speech_object(obj):
                            raise ToolError(
                                "preserve disposition conflicts with active speech object "
                                f"{obj_id!r}; translate or review it instead")
                        obj["editorial_disposition"] = disposition
                    if "editorial_reviewed" in item:
                        obj["editorial_reviewed"] = bool(item["editorial_reviewed"])
                    invalidate_page_render(manifest, page_index)
                    save_manifest_raw(chapter_id, manifest)
                    if not changes:
                        updated_count += 1
                    touched_pages.add(page_index)
    except HTTPException as exc:
        raise _http_err(exc) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc

    return _json({"chapter_id": chapter_id, "updated": updated_count, "pages": sorted(touched_pages)})


def _ensure_text_objects(_session, args: dict) -> str:
    from app.routers.editor import EnsureTextObjectsRequest, ensure_text_objects

    chapter_id = str(args.get("chapter_id") or "").strip()
    raw_indices = args.get("page_indices")
    page_indices = None
    if raw_indices is not None:
        if not isinstance(raw_indices, list):
            raise ToolError("page_indices must be a list of integers")
        try:
            page_indices = [int(i) for i in raw_indices]
        except (TypeError, ValueError) as exc:
            raise ToolError("page_indices must contain integers") from exc
    try:
        validate_chapter_id(chapter_id)
        payload = ensure_text_objects(
            EnsureTextObjectsRequest(chapter_id=chapter_id, page_indices=page_indices)
        )
    except HTTPException as exc:
        raise _http_err(exc) from exc
    except (TypeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    return _json({
        "chapter_id": chapter_id,
        "auto_text_objects": payload.get("auto_text_objects") or {},
    })


def _render_page(_session, args: dict) -> str:
    from app.manifest_utils import load_manifest_raw
    from app.routers.export import _render_request_from_page
    from app.routers.render_commit import render_page

    chapter_id = str(args.get("chapter_id") or "").strip()
    raw_indices = args.get("page_indices")
    if raw_indices is None and args.get("page_index") is not None:
        raw_indices = [args["page_index"]]
    if not isinstance(raw_indices, list) or not raw_indices:
        raise ToolError("provide page_index or a non-empty page_indices list")
    if len(raw_indices) > 50:
        raise ToolError("at most 50 pages per render call")

    try:
        validate_chapter_id(chapter_id)
        manifest = load_manifest_raw(chapter_id)
    except HTTPException as exc:
        raise _http_err(exc) from exc

    pages = manifest.get("pages") or []
    results = []
    for raw_idx in raw_indices:
        try:
            page_index = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise ToolError("page indices must be integers") from exc
        if not 0 <= page_index < len(pages):
            raise ToolError(f"page_index {page_index} out of range (0..{len(pages) - 1})")
        page = pages[page_index]
        if page.get("skipped"):
            results.append({"page_index": page_index, "skipped": True})
            continue
        try:
            res = render_page(_render_request_from_page(chapter_id, page_index, page))
        except HTTPException as exc:
            raise _http_err(exc) from exc
        from app.config import OUTPUT_DIR
        results.append({
            "page_index": page_index,
            "skipped_objects": list(res.get("skipped_objects") or []) if isinstance(res, dict) else [],
            # render_page returns an /api/image URL in "output", not a path;
            # the model needs the file path for view_image.
            "rendered_path": _rel(str(OUTPUT_DIR / chapter_id / f"page_{page_index:03d}.png")),
        })
    return _json({"chapter_id": chapter_id, "results": results})


def _skip_pages(_session, args: dict) -> str:
    from app.ai_mode.postprocess_tools import execute_postprocess_tool

    chapter_id = str(args.get("chapter_id") or "").strip()
    if "skipped" not in args:
        raise ToolError("skipped (boolean) is required; there is no default")
    # Delegate to the shared postprocess tool: strict bool/index parsing,
    # soft-skip (boxes/clean preserved + backed up), and an echo that only
    # claims indices actually applied (out-of-range ones are reported apart).
    res = execute_postprocess_tool(chapter_id, "skip_pages", {
        "page_indices": args.get("page_indices"),
        "skipped": args.get("skipped"),
    })
    if not res.get("ok"):
        raise ToolError(str(res.get("message") or res.get("error") or "skip_pages failed"))
    return _json({"chapter_id": chapter_id, **res})


def _series(_session, args: dict) -> str:
    url = str(args.get("url") or "").strip()
    key = str(args.get("key") or "").strip()
    if not url and not key:
        return _json(series_memory.list_series())
    resolved = key or (series_memory.series_key(url) or "")
    if not resolved:
        raise ToolError("URL does not identify a series; pass a series URL or key")
    try:
        data = series_memory.load(resolved)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return _json({
        "key": resolved,
        "text": series_memory.to_text(data),
        "notes": data.get("notes") or "",
        "chapters": len(data.get("chapters") or []),
    })


def _series_save(_session, args: dict) -> str:
    url = str(args.get("url") or "").strip()
    key = str(args.get("key") or "").strip()
    resolved = key or (series_memory.series_key(url) or "")
    if not resolved:
        raise ToolError("provide url or key for the series")
    text = args.get("text")
    notes = args.get("notes")
    if text is not None and contains_secret_token(str(text)):
        raise ToolError("series memory text must not contain API keys or credentials")
    if notes is not None and contains_secret_token(str(notes)):
        raise ToolError("series memory notes must not contain API keys or credentials")

    def edit(current: dict) -> dict:
        data = series_memory.from_text(str(text) if text is not None else series_memory.to_text(current), current)
        if notes is not None:
            data["notes"] = str(notes)[:series_memory.MAX_NOTES]
        return data

    try:
        saved = series_memory.update(resolved, edit)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return _json({
        "key": resolved,
        "text": series_memory.to_text(saved),
        "notes": saved.get("notes") or "",
        "chapters": len(saved.get("chapters") or []),
    })


def _providers(_session, _args: dict) -> str:
    from app.ai_providers import PROVIDERS
    from app.secret_store import SecretStoreUnavailable, list_provider_configs, provider_key_status

    rows = []
    seen: set[str] = set()
    for p in PROVIDERS.values():
        seen.add(p.id)
        try:
            st = provider_key_status(p.id, provider_label=p.label)
        except SecretStoreUnavailable:
            st = {"configured": False}
        rows.append({
            "id": p.id,
            "label": p.label,
            "configured": bool(st.get("configured")),
            "default_translation_model": p.default_translation_model,
            "default_qc_model": p.default_qc_model,
        })
    try:
        for cfg in list_provider_configs():
            pid = str(cfg.get("id") or "")
            if not pid or pid in seen:
                continue
            label = str(cfg.get("label") or pid)
            st = provider_key_status(pid, provider_label=label)
            rows.append({
                "id": pid,
                "label": label,
                "configured": bool(st.get("configured")),
                "default_translation_model": cfg.get("default_translation_model") or "",
                "default_qc_model": cfg.get("default_qc_model") or "",
            })
    except SecretStoreUnavailable:
        pass
    return _json(rows)


def _ai_mode_status(_session, args: dict) -> str:
    from app.routers.ai_mode import ai_mode_jobs, ai_mode_queues

    job_id = str(args.get("job_id") or "").strip()
    queue_id = str(args.get("queue_id") or "").strip()
    try:
        if job_id:
            return _json(ai_mode_jobs.snapshot(job_id))
        if queue_id:
            return _json(ai_mode_queues.snapshot(queue_id))
    except KeyError as exc:
        raise ToolError(f"AI Mode job/queue not found: {exc}") from exc
    job = ai_mode_jobs.active_job()
    queue = ai_mode_queues.active_queue()
    return _json({
        "job": ai_mode_jobs.snapshot(job.job_id) if job else None,
        "queue": ai_mode_queues.snapshot(queue.queue_id) if queue else None,
    })


def _ai_mode_start(_session, args: dict) -> str:
    from app.ai_mode.job import AIModeSettings
    from app.ai_providers import validate_model_name
    from app.manifest_utils import load_manifest_raw
    from app.routers.ai_mode import ai_mode_jobs, ai_mode_queues
    from app.routers.visual_qc import _resolve_configured_provider
    from app.secret_store import SecretStoreUnavailable, get_provider_api_key

    chapter_id = str(args.get("chapter_id") or "").strip() or None
    url = str(args.get("url") or "").strip()
    if bool(chapter_id) == bool(url):
        raise ToolError("provide exactly one of chapter_id or url")
    story_notes = str(args.get("story_notes") or "")[:1500]
    if contains_secret_token(story_notes):
        raise ToolError("story_notes must not contain API keys or credentials")

    provider_id = str(args.get("provider") or "gemini").strip()

    try:
        if chapter_id:
            validate_chapter_id(chapter_id)
            load_manifest_raw(chapter_id)
        else:
            validate_url(url)
        if ai_mode_jobs.active_job() is not None or ai_mode_queues.active_queue() is not None:
            raise ToolError("an AI Mode job or queue is already running")
        provider = _resolve_configured_provider(provider_id)
        model = validate_model_name(str(args.get("model") or ""), default=str(provider.default_qc_model or ""))
        api_key = get_provider_api_key(provider.id, provider_label=provider.label)
    except HTTPException as exc:
        raise _http_err(exc) from exc
    except (ValueError, SecretStoreUnavailable) as exc:
        raise ToolError(str(exc)) from exc
    if not api_key:
        raise ToolError(f"API key is not configured for provider {provider.label}")

    try:
        budget_value = float(args.get("budget_usd") or 2.0)
        workers_value = int(args.get("workers") or 2)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"invalid budget_usd/workers: {exc}") from exc
    if budget_value != budget_value or budget_value in (float("inf"), float("-inf")):
        budget_value = 2.0
    # Free-bytes preflight parity with the router start path (bug11).
    from app.routers.ai_mode import MIN_FREE_BYTES, _free_bytes

    free_bytes = _free_bytes()
    if 0 <= free_bytes < MIN_FREE_BYTES:
        raise ToolError(
            f"low disk space ({free_bytes // (1024 * 1024)} MB free); clean old chapters first")
    comic_format = str(args.get("comic_format") or "manhwa").strip().lower()
    if comic_format not in ("auto", "manhwa", "manga"):
        comic_format = "manhwa"
    settings = AIModeSettings(
        url=url,
        chapter_id=chapter_id,
        provider=provider.id,
        model=model,
        target_lang=str(args.get("target_lang") or "vi").strip()[:16],
        budget_usd=max(0.01, min(2.0, budget_value)),  # same cap as router (bug10c)
        workers=max(1, min(8, workers_value)),
        story_notes=story_notes,
        execution_mode="reader_first",
        comic_format=comic_format,
    )
    snap = ai_mode_jobs.start(settings, provider=provider, api_key=api_key)
    return _json(snap)


def _ai_mode_cancel(_session, args: dict) -> str:
    from app.routers.ai_mode import ai_mode_jobs, ai_mode_queues

    job_id = str(args.get("job_id") or "").strip()
    queue_id = str(args.get("queue_id") or "").strip()
    try:
        if job_id:
            return _json(ai_mode_jobs.cancel(job_id))
        if queue_id:
            return _json(ai_mode_queues.cancel(queue_id))
        active = ai_mode_jobs.active_job()
        if active is not None:
            return _json(ai_mode_jobs.cancel(active.job_id))
        q = ai_mode_queues.active_queue()
        if q is not None:
            return _json(ai_mode_queues.cancel(q.queue_id))
    except KeyError as exc:
        raise ToolError(f"AI Mode job/queue not found: {exc}") from exc
    return _json({"cancelled": False, "message": "No active AI Mode job or queue."})


def _run_shared_postprocess_tool(args: dict, tool_name: str, mapped_args: dict) -> str:
    from app.ai_mode.postprocess_tools import execute_postprocess_tool

    chapter_id = str(args.get("chapter_id") or "").strip()
    res = execute_postprocess_tool(chapter_id, tool_name, mapped_args)
    res.pop("_crop_abs_path", None)
    res.pop("_crop_abs_paths", None)
    res.pop("_panel_ws", None)
    if not res.get("ok"):
        # Return structured Hybrid Clean disable/quota notice so the model can switch modes cleanly.
        if res.get("reason") in {"hybrid_clean_disabled", "hybrid_clean_quota_reached"}:
            return _json(res)
        raise ToolError(str(res.get("message") or res.get("error") or "post-processing tool failed"))
    return _json(res)


def _repaint_region(_session, args: dict) -> str:
    mapped = {
        "page_index": args.get("page_index"),
        "mode": str(args.get("mode") or "standard").strip().lower(),
        "regions": args.get("regions"),
        "region": args.get("region"),
        "provider_id": args.get("provider_id"),
        "model": args.get("model"),
        "quality": args.get("quality"),
    }
    return _run_shared_postprocess_tool(args, "clean_region", mapped)


def _restore_region(_session, args: dict) -> str:
    if args.get("action"):
        action = str(args["action"]).strip().lower()
    elif "preserve" in args:
        from app.ai_mode.postprocess_tools import parse_strict_bool

        try:
            preserve = parse_strict_bool(args["preserve"], "preserve")
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        action = "add" if preserve else "restore_only"
    else:
        action = "add"
    mapped = {
        "page_index": args.get("page_index"),
        "action": action,
        "regions": args.get("regions"),
        "region": args.get("region"),
    }
    return _run_shared_postprocess_tool(args, "preserve_region", mapped)


def _reset_manual_clean(_session, args: dict) -> str:
    return _run_shared_postprocess_tool(args, "clean_region", {"page_index": args.get("page_index"), "mode": "reset"})


def _edit_boxes(_session, args: dict) -> str:
    action = str(args.get("action") or "").strip().lower()
    if action == "update":
        action = "resize"
    mapped = {
        "page_index": args.get("page_index"),
        "action": action,
        "box_index": args.get("box_index"),
        "region": args.get("region"),
        "regions": args.get("regions"),
    }
    return _run_shared_postprocess_tool(args, "edit_box", mapped)


def _edit_text_object(_session, args: dict) -> str:
    mapped = {
        "page_index": args.get("page_index"),
        "action": args.get("action"),
        "obj_id": args.get("id") or args.get("obj_id"),
        "shape": args.get("shape"),
        "region": args.get("region"),
        "translation": args.get("translation"),
        "style": args.get("style"),
        "font_selection_mode": args.get("font_selection_mode"),
        "rerender": args.get("rerender", False),
    }
    return _run_shared_postprocess_tool(args, "edit_text_layout", mapped)


def _crop_inspect(_session, args: dict) -> str:
    mapped = {
        "page_index": args.get("page_index"),
        "region": args.get("region"),
        "obj_id": args.get("obj_id"),
        "box_index": args.get("box_index"),
        "pad": args.get("pad"),
    }
    return _run_shared_postprocess_tool(args, "inspect_page_comparison", mapped)


def register(reg) -> None:
    """Register built-in Manga Translator app management tools under group 'app'."""
    from app.ai_mode.postprocess_tools import POSTPROCESS_TOOL_DOCS, close_object_schemas

    tools = [
        (
            {
                "name": "app_chapters",
                "description": "List all chapters in the Manga Translator app (chapter_id, chapter_name, source_url, total_pages, workflow).",
                "parameters": {"type": "object", "properties": {}},
            },
            _chapters, "read", False,
        ),
        (
            {
                "name": "app_page",
                "description": "Inspect a chapter summary (omit page_index) or one page's text_objects, translations, flags, and image paths (usable with tools.view_image).",
                "parameters": {
                    "type": "object", "required": ["chapter_id"],
                    "properties": {"chapter_id": {"type": "string"}, "page_index": {"type": "integer"}},
                },
            },
            _page, "read", False,
        ),
        (
            {
                "name": "app_preflight",
                "description": "Run editorial preflight on a chapter to list all export blockers (untranslated objects, unreviewed flags, render skips).",
                "parameters": {
                    "type": "object", "required": ["chapter_id"],
                    "properties": {"chapter_id": {"type": "string"}, "require_final_approval": {"type": "boolean"}},
                },
            },
            _preflight, "read", False,
        ),
        (
            {
                "name": "app_ensure_text_objects",
                "description": "Materialize and persist synthesized text_objects on disk for all or specified pages (runs balloon grouping).",
                "parameters": {
                    "type": "object", "required": ["chapter_id"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_indices": {"type": "array", "items": {"type": "integer"}},
                    },
                },
            },
            _ensure_text_objects, "edit", False,
        ),
        (
            {
                "name": "app_update_text",
                "description": "Update translations, ocr_text, or editorial review flags for one or more text objects in a chapter.",
                "parameters": {
                    "type": "object", "required": ["chapter_id", "updates"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "updates": {
                            "type": "array",
                            "items": {
                                "type": "object", "required": ["page_index", "id"],
                                "properties": {
                                    "page_index": {"type": "integer"}, "id": {"type": "string"},
                                    "translation": {"type": "string"}, "ocr_text": {"type": "string"},
                                    "editorial_disposition": {"type": "string"}, "editorial_reviewed": {"type": "boolean"},
                                },
                            },
                        },
                    },
                },
            },
            _update_text, "edit", False,
        ),
        (
            {
                "name": "app_render_page",
                "description": "Render one or more pages of a chapter and return rendered image paths and any skipped_objects.",
                "parameters": {
                    "type": "object", "required": ["chapter_id"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                        "page_indices": {"type": "array", "items": {"type": "integer"}},
                    },
                },
            },
            _render_page, "edit", False,
        ),
        (
            {
                "name": "app_skip_pages",
                "description": "Mark or unmark pages of a chapter as skipped (skipped boolean required; reversible, boxes/clean preserved and backed up).",
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_indices", "skipped"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_indices": {"type": "array", "items": {"type": "integer"}},
                        "skipped": {"type": "boolean"},
                    },
                },
            },
            _skip_pages, "edit", False,
        ),
        (
            {
                "name": "app_series",
                "description": "List all series memories (no args) or read one series's glossary/notes by url or key.",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}, "key": {"type": "string"}},
                },
            },
            _series, "read", False,
        ),
        (
            {
                "name": "app_series_save",
                "description": "Update a series's memory text (names, terms, address, characters) and/or story notes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"}, "key": {"type": "string"},
                        "text": {"type": "string"}, "notes": {"type": "string"},
                    },
                },
            },
            _series_save, "edit", False,
        ),
        (
            {
                "name": "app_providers",
                "description": "List AI providers and whether each has an API key configured (never returns secret keys).",
                "parameters": {"type": "object", "properties": {}},
            },
            _providers, "read", False,
        ),
        (
            {
                "name": "app_ai_mode_status",
                "description": "Inspect the active AI Mode job/queue or a specific job_id/queue_id status and report.",
                "parameters": {
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}, "queue_id": {"type": "string"}},
                },
            },
            _ai_mode_status, "read", False,
        ),
        (
            {
                "name": "app_ai_mode_start",
                "description": "Start an AI Mode translation job for an existing chapter_id or remote chapter url (always asks user approval).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chapter_id": {"type": "string"}, "url": {"type": "string"},
                        "provider": {"type": "string"}, "model": {"type": "string"},
                        "target_lang": {"type": "string"}, "budget_usd": {"type": "number"},
                        "workers": {"type": "integer"}, "story_notes": {"type": "string"},
                        "comic_format": {"type": "string", "enum": ["auto", "manhwa", "manga"]},
                    },
                },
            },
            _ai_mode_start, "exec", True,
        ),
        (
            {
                "name": "app_ai_mode_cancel",
                "description": "Cancel a running AI Mode job or queue.",
                "parameters": {
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}, "queue_id": {"type": "string"}},
                },
            },
            _ai_mode_cancel, "exec", False,
        ),
        (
            {
                "name": "app_crop_inspect",
                "description": POSTPROCESS_TOOL_DOCS["inspect_page_comparison"] + " Returns crop_paths for tools.view_image — view every part.",
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_index"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                        "obj_id": {"type": "string"},
                        "box_index": {"type": "integer"},
                        "region": {
                            "type": "object", "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                        "pad": {"type": "integer"},
                    },
                },
            },
            _crop_inspect, "read", False,
        ),
        (
            {
                "name": "app_repaint_region",
                "description": POSTPROCESS_TOOL_DOCS["clean_region"],
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_index"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                        "region": {
                            "type": "object", "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                        "regions": {
                            "type": "array",
                            "items": {
                                "type": "object", "required": ["x1", "y1", "x2", "y2"],
                                "properties": {
                                    "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                    "x2": {"type": "integer"}, "y2": {"type": "integer"},
                                },
                            },
                        },
                        "mode": {"type": "string", "enum": ["standard", "lama", "ai", "reset"]},
                        "provider_id": {"type": "string"},
                        "model": {"type": "string"},
                        "quality": {"type": "string"},
                    },
                },
            },
            _repaint_region, "edit", False,
        ),
        (
            {
                "name": "app_restore_region",
                "description": POSTPROCESS_TOOL_DOCS["preserve_region"] + " (Shortcut: preserve=true/false maps to action='add'/'restore_only'.)",
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_index"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                        "action": {"type": "string", "enum": ["add", "remove", "clear", "restore_only"]},
                        "region": {
                            "type": "object", "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                        "regions": {
                            "type": "array",
                            "items": {
                                "type": "object", "required": ["x1", "y1", "x2", "y2"],
                                "properties": {
                                    "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                    "x2": {"type": "integer"}, "y2": {"type": "integer"},
                                },
                            },
                        },
                        "preserve": {"type": "boolean"},
                    },
                },
            },
            _restore_region, "edit", False,
        ),
        (
            {
                "name": "app_reset_manual_clean",
                "description": "Reset all manual repaint/restore brush edits on a page back to the automatic clean result.",
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_index"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                    },
                },
            },
            _reset_manual_clean, "edit", False,
        ),
        (
            {
                "name": "app_edit_boxes",
                "description": POSTPROCESS_TOOL_DOCS["edit_box"],
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_index", "action"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                        "action": {"type": "string", "enum": ["add", "update", "resize", "remove"]},
                        "box_index": {"type": "integer"},
                        "region": {
                            "type": "object", "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                        "regions": {
                            "type": "array",
                            "items": {
                                "type": "object", "required": ["x1", "y1", "x2", "y2"],
                                "properties": {
                                    "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                    "x2": {"type": "integer"}, "y2": {"type": "integer"},
                                },
                            },
                        },
                    },
                },
            },
            _edit_boxes, "edit", False,
        ),
        (
            {
                "name": "app_edit_text_object",
                "description": POSTPROCESS_TOOL_DOCS["edit_text_layout"],
                "parameters": {
                    "type": "object", "required": ["chapter_id", "page_index", "action"],
                    "properties": {
                        "chapter_id": {"type": "string"},
                        "page_index": {"type": "integer"},
                        "action": {"type": "string", "enum": ["create", "update", "delete"]},
                        "id": {"type": "string"},
                        "obj_id": {"type": "string"},
                        "shape": {"type": "string", "enum": ["rectangle", "ellipse"]},
                        "region": {
                            "type": "object", "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                        "translation": {"type": "string"},
                        "style": {"type": "object"},
                        "font_selection_mode": {"type": "string"},
                        "rerender": {"type": "boolean"},
                    },
                },
            },
            _edit_text_object, "edit", False,
        ),
    ]
    for spec, handler, kind, always_ask in tools:
        if spec["name"] not in reg.tools and spec["name"] not in reg.reserved:
            close_object_schemas(spec["parameters"])
            reg.tool(spec, handler, kind=kind, group="app", always_ask=always_ask)
            if not hasattr(reg, "app_tools"):
                reg.app_tools = set()
            reg.app_tools.add(spec["name"])
