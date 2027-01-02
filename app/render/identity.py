from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from app.pipelines import resolve_pipeline_profile
from app.region_policy import page_preserve_regions
from app.render.size_bands import chapter_size_bands, uses_dialogue_size
from app.render.global_seam import (
    content_digest,
    group_indices,
    group_key,
    normalized_style_dict,
)
from app.text_objects import source_box_ids


RENDER_IDENTITY_VERSION = "phase45-v15-font-generation"


def file_revision(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))


def _font_files_revision() -> tuple:
    from app.render.font_catalog import font_library_revision
    return font_library_revision()


def _normalized_box(box: dict) -> dict:
    return {
        "id": str(box.get("id") or ""),
        "x1": int(box.get("x1", 0)),
        "y1": int(box.get("y1", 0)),
        "x2": int(box.get("x2", 0)),
        "y2": int(box.get("y2", 0)),
        "removed": bool(box.get("removed", False)),
        "origin": box.get("origin"),
        "manual": bool(box.get("manual")),
        "geometry_overridden": bool(box.get("geometry_overridden")),
        "ocr_eligible": box.get("ocr_eligible"),
        "source_role": box.get("source_role"),
        "ocr_text_color": box.get("ocr_text_color"),
        "ocr_color_profile": copy.deepcopy(box.get("ocr_color_profile")),
        "ocr_text_region": _normalized_optional_region(box.get("ocr_text_region")),
        "mask": copy.deepcopy(box.get("mask")),
        "letters_mask": copy.deepcopy(box.get("letters_mask")),
        "bubble_mask": copy.deepcopy(box.get("bubble_mask"))
        if isinstance(box.get("bubble_mask"), dict) else None,
    }


def _normalized_optional_region(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    try:
        return {k: int(value.get(k, 0)) for k in ("x1", "y1", "x2", "y2")}
    except (TypeError, ValueError):
        return None


def _normalized_text_object(obj: dict) -> dict:
    region = obj.get("region") or {}
    cap = obj.get("source_cap_px")
    fsm = str(obj.get("font_selection_mode") or "").lower() or "default"
    return {
        "id": str(obj.get("id") or ""),
        "shape": str(obj.get("shape") or "rectangle"),
        "region": {
            "x1": int(region.get("x1", 0)),
            "y1": int(region.get("y1", 0)),
            "x2": int(region.get("x2", 0)),
            "y2": int(region.get("y2", 0)),
        },
        "translation": str(obj.get("translation") or ""),
        "auto_translation": obj.get("auto_translation"),
        "auto_generated": bool(obj.get("auto_generated")),
        "verified_balloon": bool(obj.get("verified_balloon")),
        "origin": obj.get("origin"),
        "manual": bool(obj.get("manual")),
        "geometry_overridden": bool(obj.get("geometry_overridden")),
        "auto_geometry": _normalized_optional_region(obj.get("auto_geometry")),
        "source_boxes": sorted(source_box_ids(obj)),
        "seam_owner": obj.get("seam_owner"),
        "style": normalized_style_dict(obj.get("style"), font_selection_mode=fsm),
        "source_missing": bool(obj.get("source_missing", False)),
        "font_selection_mode": fsm,
        "font_ai_id": str(obj.get("font_ai_id")) if obj.get("font_ai_id") else None,
        "letter_bounds": _normalized_optional_region(obj.get("letter_bounds")),
        "bubble_mask": copy.deepcopy(obj.get("bubble_mask"))
        if isinstance(obj.get("bubble_mask"), dict) else None,
        "letters_mask": copy.deepcopy(obj.get("letters_mask")),
        "source_cap_px": float(cap) if isinstance(cap, (int, float)) else None,
        "typography_role": str(obj.get("typography_role") or ""),
        "translation_target_lang": obj.get("translation_target_lang"),
        "source_read": obj.get("source_read"),
        "role": str(obj.get("role") or ""),
        "container": str(obj.get("container") or ""),
        "speaker": obj.get("speaker"),
        "enlarge": bool(obj.get("enlarge")),
        "lettering_color": obj.get("lettering_color"),
        **({"ocr_text": str(obj["ocr_text"])} if obj.get("ocr_text") else {}),
        "ocr_font_size": obj.get("ocr_font_size"),
        "ocr_orientation": obj.get("ocr_orientation"),
        "ocr_text_color": obj.get("ocr_text_color"),
        "ocr_color_profile": obj.get("ocr_color_profile"),
        "ocr_text_region": _normalized_optional_region(obj.get("ocr_text_region")),
    }


def _page_drafts(manifest: dict, page_index: int) -> dict:
    prefix = f"{page_index}_"
    drafts = manifest.get("drafts") or {}
    return {
        str(key): value
        for key, value in drafts.items()
        if str(key).startswith(prefix)
    }


def render_input_signature(
    manifest: dict,
    page_index: int,
    *,
    size_bands=None,
    precomputed_group_key: str | None = None,
    precomputed_fonts_rev: list | None = None,
) -> str:
    pages = manifest.get("pages", [])
    if page_index < 0 or page_index >= len(pages):
        raise IndexError(page_index)
    page = pages[page_index]
    base_value = page.get("clean") or page.get("original")
    if not base_value:
        raise FileNotFoundError("Page has no render base image")
    base_path = Path(str(base_value))
    if not base_path.is_file():
        raise FileNotFoundError(base_path)

    text_objects = [obj for obj in (page.get("text_objects") or []) if isinstance(obj, dict)]
    if text_objects:
        roles = {str(obj.get("typography_role") or "").lower() for obj in text_objects
                 if obj.get("source_cap_px") is None}
        if any(uses_dialogue_size(obj) for obj in text_objects):
            roles.add("dialogue")
        roles.discard("")
        if roles and size_bands is None:
            size_bands = chapter_size_bands(pages)
        referenced_sources = set().union(*(source_box_ids(obj) for obj in text_objects))
        render_content = {
            "mode": "text_objects",
            "objects": [_normalized_text_object(obj) for obj in text_objects],
            "sources": [_normalized_box(box) for box in (page.get("boxes") or [])
                        if isinstance(box, dict) and str(box.get("id")) in referenced_sources],
            "size_bands": {role: band for role, band in (size_bands or {}).items() if role in roles},
        }
        sfx_sources = {str(obj.get("id")): str(obj.get("source_read") or obj.get("ocr_text") or "")
                       for obj in text_objects if obj.get("container") == "free"
                       and obj.get("typography_role") == "sfx" and obj.get("letters_mask")}
        if sfx_sources:
            render_content["source_sfx"] = {"version": 2, "reading": sfx_sources}
    else:
        render_content = {
            "mode": "legacy_boxes",
            "boxes": [
                _normalized_box(box)
                for box in (page.get("boxes") or [])
                if isinstance(box, dict)
            ],
            "drafts": _page_drafts(manifest, page_index),
        }

    source_revision = None
    if page.get("original") and page["original"] != base_value:
        try:
            source_revision = content_digest(Path(str(page["original"])))
        except OSError:
            pass
    core = page.get("stitch_core")
    payload = {
        "version": RENDER_IDENTITY_VERSION,
        "original": page.get("original"),
        "clean": page.get("clean"),
        "base_revision": content_digest(base_path),
        "original_revision": source_revision,
        "source_revision": int(page.get("source_revision") or 0),
        "process_revision": int(page.get("process_revision") or 0),
        "clean_revision": int(page.get("clean_revision") or 0),
        "skipped": bool(page.get("skipped", False)),
        "process_required": bool(page.get("process_required", False)),
        "stitch_core": {key: core.get(key) for key in ("source_y1", "source_y2", "core_y1", "core_y2", "core_source_y1", "core_source_y2", "source_height")}
        if isinstance(core, dict) else None,
        "preserve_regions": [
            {
                **{k: int(region.get(k, 0)) for k in ("x1", "y1", "x2", "y2")},
                # Ink mask changes what render may paint over; attaching
                # one must invalidate a cached render.
                "ink": hashlib.sha256(
                    str(region.get("ink_mask") or "").encode()
                ).hexdigest()[:16] if region.get("ink_mask") else None,
            }
            for region in page_preserve_regions(page) if isinstance(region, dict)
        ],
        "fonts_revision": precomputed_fonts_rev if precomputed_fonts_rev is not None else _font_files_revision(),
        "typography_prior": page.get("typography_prior") or {},
        "content": render_content,
    }
    if precomputed_group_key is not None:
        if precomputed_group_key:
            payload["global_seam_dependency"] = precomputed_group_key
    elif resolve_pipeline_profile(manifest).use_global_seam:
        group = group_indices(pages,page_index)
        if group:
            payload["global_seam_dependency"] = group_key([(i,pages[i]) for i in group],
                                                          size_bands if size_bands is not None else chapter_size_bands(pages))
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stamp_render_artifact(page: dict, *, input_signature: str, output_path: Path) -> None:
    page["rendered"] = True
    page["render_identity_version"] = RENDER_IDENTITY_VERSION
    page["render_input_signature"] = input_signature
    page["render_output_revision"] = list(file_revision(output_path))


def render_artifact_is_current(
    manifest: dict,
    page_index: int,
    output_path: Path,
    *,
    size_bands=None,
    precomputed_fonts_rev=None,
    precomputed_group_key: str | None = None,
) -> bool:
    pages = manifest.get("pages", [])
    if page_index < 0 or page_index >= len(pages):
        return False
    page = pages[page_index]
    if not page.get("rendered"):
        return False
    if page.get("render_identity_version") != RENDER_IDENTITY_VERSION:
        return False
    expected_signature = page.get("render_input_signature")
    expected_output_revision = page.get("render_output_revision")
    if not expected_signature or not isinstance(expected_output_revision, (list, tuple)):
        return False
    try:
        # Check cheap stat revision before computing the expensive input signature.
        current_output_revision = file_revision(output_path)
        stored_output_revision = tuple(int(value) for value in expected_output_revision)
        if current_output_revision != stored_output_revision:
            return False
        # Completed chapters whose intermediate sliced/clean files were pruned
        # keep their verified rendered output intact as long as the output file matches.
        if manifest.get("intermediates_pruned"):
            return True
        current_signature = render_input_signature(
            manifest, page_index,
            size_bands=size_bands,
            precomputed_fonts_rev=precomputed_fonts_rev,
            precomputed_group_key=precomputed_group_key,
        )
    except (IndexError, OSError, TypeError, ValueError):
        return False
    return current_signature == expected_signature


def precompute_group_keys(manifest: dict, size_bands=None) -> dict[int, str]:
    """Compute global-seam group_key once per distinct group across a chapter."""
    pages = manifest.get("pages") or []
    if not pages:
        return {}
    if not resolve_pipeline_profile(manifest).use_global_seam:
        return {i: "" for i in range(len(pages))}
    bands = size_bands if size_bands is not None else chapter_size_bands(pages)
    keys: dict[int, str] = {}
    for i in range(len(pages)):
        if i in keys:
            continue
        grp = group_indices(pages, i)
        if not grp:
            keys[i] = ""
            continue
        gkey = group_key([(idx, pages[idx]) for idx in grp], bands)
        for idx in grp:
            keys[idx] = gkey
    return keys


def _signature_context(manifest: dict):
    """Chapter-wide render-signature inputs, computed once per pass.

    Bare per-page signature probes recompute chapter size bands (O(P*Q))
    and the font-library revision for every page, making checkpoint /
    finish / export loops quadratic. Compute both once and thread them.
    Returns (size_bands, fonts_rev); either may be None on failure, in
    which case the signature code falls back to computing it per page.
    """
    bands = None
    frev = None
    try:
        from app.render.size_bands import chapter_size_bands
        bands = chapter_size_bands(manifest.get("pages") or [])
    except Exception:
        bands = None
    try:
        from app.render.font_catalog import font_library_revision
        frev = font_library_revision()
    except Exception:
        frev = None
    return bands, frev


def _signature_context_full(manifest: dict):
    """Return (size_bands, fonts_rev, group_keys_by_page) computed once per pass."""
    bands, frev = _signature_context(manifest)
    try:
        gkeys = precompute_group_keys(manifest, size_bands=bands)
    except Exception:
        gkeys = {}
    return bands, frev, gkeys

