from __future__ import annotations

import copy

from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel, field_validator

from app.manifest_utils import (
    get_manifest_lock,
    invalidate_page_render,
    load_manifest_raw,
    save_manifest_raw,
    urlify_manifest,
)
from app.security import validate_chapter_id
from app.text_objects import ensure_page_text_objects


def _render_visual_signature(page: dict) -> list[tuple]:
    """Snapshot only object fields that actually affect rendered output pixels."""
    sig: list[tuple] = []
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict):
            continue
        text = str(obj.get("translation") or "").strip()
        if not text or obj.get("source_missing") or obj.get("overlap_dropped") or obj.get("joined_into"):
            continue
        reg = obj.get("region") if isinstance(obj.get("region"), dict) else {}
        sig.append((
            str(obj.get("id") or ""),
            text,
            tuple(reg.get(k) for k in ("x1", "y1", "x2", "y2")),
            obj.get("container"),
            obj.get("typography_role"),
            obj.get("font_ai_id"),
            obj.get("raw_font_style"),
            obj.get("lettering_color"),
            bool(obj.get("enlarge")),
            repr(obj.get("style")),
        ))
    return sig


router = APIRouter(prefix="/api", tags=["automation"])


class EnsureTextObjectsRequest(BaseModel):
    chapter_id: str
    page_indices: list[int] | None = None

    @field_validator("page_indices")
    @classmethod
    def _validate_indices(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return value
        if len(value) > 300:
            raise ValueError("Too many page indices")
        if any(index < 0 for index in value):
            raise ValueError("page indices must be non-negative")
        return value


@router.post("/text_objects/ensure")
def ensure_text_objects(req: EnsureTextObjectsRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    with get_manifest_lock(req.chapter_id):
        manifest = load_manifest_raw(req.chapter_id)
        pages = manifest.get("pages", [])
        if req.page_indices is None:
            indices = list(range(len(pages)))
        else:
            indices = sorted(set(req.page_indices))
            invalid = [index for index in indices if index >= len(pages)]
            if invalid:
                raise HTTPException(400, f"Invalid page_index: {invalid[0]}")

        created = 0
        changed_pages: list[int] = []
        metadata_pages: list[int] = []
        for page_index in indices:
            page = pages[page_index]
            if page.get("skipped"):
                continue
            was_rendered = bool(page.get("rendered"))
            before_page = copy.deepcopy(page)
            page_created, changed = ensure_page_text_objects(page)
            created += page_created
            if not changed:
                continue
            if was_rendered and _render_visual_signature(before_page) == _render_visual_signature(page):
                if page != before_page:
                    metadata_pages.append(page_index)
                continue
            invalidate_page_render(manifest, page_index)
            changed_pages.append(page_index)

        if changed_pages or metadata_pages:
            save_manifest_raw(req.chapter_id, manifest)

    logger.info(
        "ensure_text_objects chapter={} pages={} created={} invalidated={} metadata_only={}",
        req.chapter_id,
        len(indices),
        created,
        len(changed_pages),
        len(metadata_pages),
    )

    if changed_pages:
        from app.dependencies import pipeline
        pipeline._sync_output_dir(req.chapter_id, manifest, changed_pages)

    result = urlify_manifest(manifest)
    result["auto_text_objects"] = {
        "created": created,
        "changed_pages": changed_pages,
    }
    return result
