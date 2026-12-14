"""Shared translation provider resolution, language validation, and balloon prep helpers."""
from __future__ import annotations

from app.ai_providers import (
    PROVIDERS,
    cloud_job_provider,
    normalize_provider_id,
    resolve_provider,
)
from app.config import PROCESSED_DIR, RAW_DIR
from app.manifest_utils import (
    get_manifest_lock,
    invalidate_page_render,
    load_manifest_raw,
    save_manifest_raw,
)
from app.pipelines import resolve_pipeline_profile
from app.secret_store import get_provider_config
from app.security import validate_managed_path, validate_url
from app.text_objects import ensure_page_text_objects


def validate_lang_code(value: str) -> str:
    value = (value or "").strip().lower()
    if not value or len(value) > 20 or not all(c.isalnum() or c in "-_" for c in value):
        raise ValueError("Invalid language code")
    return value


def resolve_text_provider(provider_id: str):
    normalized = normalize_provider_id(provider_id)
    cloud = cloud_job_provider(normalized)
    if cloud is not None:
        provider = cloud
    elif normalized in PROVIDERS:
        provider = PROVIDERS[normalized]
    else:
        stored = get_provider_config(normalized)
        if not isinstance(stored, dict):
            raise ValueError(f"Custom AI provider is not configured: {normalized}")
        provider = resolve_provider(
            normalized,
            label=stored.get("label"),
            protocol=stored.get("protocol"),
            api_base=stored.get("api_base"),
        )
        validate_url(str(provider.chat_url))
    return provider


def resolve_vision_provider(provider_id: str):
    provider = resolve_text_provider(provider_id)
    if not provider.supports_visual_qc:
        raise ValueError(f"{provider.label} does not support image inputs")
    return provider


_resolve_text_provider = resolve_text_provider
_resolve_vision_provider = resolve_vision_provider


def prepare_page_balloons(chapter_id: str, page_index: int) -> int:
    from app.image_io import read_image
    from app.region_policy import page_preserve_regions
    from app.render.balloon_layout import plan_balloon_regions

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        pages = manifest.get("pages", [])
        if not 0 <= page_index < len(pages):
            return 0
        page = pages[page_index]
        if (
            "balloons" in page
            or page.get("process_required")
            or page.get("skipped")
            or not page.get("original")
            or not page.get("clean")
        ):
            return 0
        original_path = validate_managed_path(page["original"], RAW_DIR / chapter_id)
        clean_path = validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id)
        checks = (
            "original",
            "clean",
            "source_revision",
            "clean_revision",
            "process_revision",
            "process_required",
            "skipped",
            "preserve_regions",
            "stitch_core",
            "boxes",
        )
        snapshot = {key: page.get(key) for key in checks}
        allow_merge = resolve_pipeline_profile(manifest).allow_multi_box_balloon_merge

    if not original_path.is_file() or not clean_path.is_file():
        return 0
    boxes = snapshot["boxes"] or []
    if boxes:
        try:
            original, clean = read_image(original_path), read_image(clean_path)
        except (OSError, ValueError):
            return 0
        if original.shape[:2] != clean.shape[:2]:
            return 0
        stitch = snapshot["stitch_core"] if isinstance(snapshot["stitch_core"], dict) else {}
        y0 = int(stitch.get("source_y1") or 0)
        cy1 = stitch.get("core_source_y1")
        cy2 = stitch.get("core_source_y2")
        core = (
            (int(cy1) if cy1 is not None else y0) - y0,
            (int(cy2) if cy2 is not None else y0 + original.shape[0]) - y0,
        )
        plans = plan_balloon_regions(
            original,
            clean,
            boxes,
            core=core,
            preserve_regions=page_preserve_regions(page),
            allow_multi_box_merge=allow_merge,
        )
    else:
        plans = []

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        pages = manifest.get("pages", [])
        if page_index >= len(pages) or any(pages[page_index].get(key) != val for key, val in snapshot.items()):
            return 0
        page = pages[page_index]
        if "balloons" in page:
            return 0
        count_before = len(page.get("text_objects") or [])
        page["balloons"] = plans
        created, changed = ensure_page_text_objects(page)
        if changed:
            invalidate_page_render(manifest, page_index)
        save_manifest_raw(chapter_id, manifest)
        if changed:
            from app.dependencies import pipeline

            pipeline._sync_output_dir(chapter_id, manifest, [page_index])
        return max(0, count_before + created - len(page.get("text_objects") or []))
