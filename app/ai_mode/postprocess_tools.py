"""Unified image post-processing tools shared by AI Mode (Legacy, Contact Sheet, Waterfall)
and the interactive Agent bridge.

Provides 6 focused, strictly validated tools:
  1. inspect_page_comparison — one-look Original|Clean|Rendered comparison of flagged
     regions (highest priority first, omissions reported) at readable scale, with
     translations + defect flags attached
  2. clean_region     — repaint brush (standard | lama | ai [Hybrid Clean gated] | reset)
  3. preserve_region  — add/remove/clear preserve_regions or raw-restore brush
  4. edit_box         — add / resize / remove detection boxes with auto re-inpaint
  5. edit_text_layout — create / update / delete text objects (auto re-render supported)
  6. skip_pages       — mark / unmark credit/ad/cover pages as skipped
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException

from app.config import BASE_DIR, RAW_DIR
from app.logging_config import logger
from app.security import contains_secret_token, validate_chapter_id, validate_managed_path
from app.translation.cache_epoch import CacheEpochTracker
from app.translation.lane_routing import cancel_aware_sleep, failure_status

from app.ai_mode.postprocess_compare import (  # noqa: E402,F401  (re-exported)
    COMPARE_JPEG_QUALITY,
    COMPARE_MAX_DIM,
    COMPARE_MAX_REGIONS,
    COMPARE_MIN_PANEL_W,
    _MAX_IMAGES_PER_TURN,
    _batch_comparison_images,
    _build_page_comparison,
    _comparison_image_parts,
    _comparison_regions,
    _decision_required_text,
    _prune_old_verify_images,
    _file_to_data_url,
    _flagged_repair_pages,
    _load_page_image_safe,
    _normalize_regions,
    _page_flag_item,
    _partial_image_notice,
    _rect_iou,
    _region_context,
    _resolve_target_region,
    _union_regions,
    prune_agent_crops,
)

DEFAULT_POSTPROCESS_MAX_TOKENS = 8192
# Decision turns: model turns where a repair (mutating) call actually lands
# (ok, and changed where the tool reports it) or a final verdict is given.
# Non-mutating turns (inspect/unknown/text-only/failed repairs) are free of
# the repair budget but capped absolutely per page at
# DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS: exhausting them forces a decision
# turn (inspect calls rejected in-handler) regardless of prior edits or defect type
# (measured 2026-12-21: with a flat 2-turn cap, 45.7% of visited pages
# burned both turns inspecting and never decided; review 2026-12-21 P2-7
# showed the old conditional force let post-edit/visual_audit pages inspect
# until the hard cap).
DEFAULT_POSTPROCESS_MAX_TURNS = 3
DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS = 2
# A forced decision turn that lands no successful repair is re-forced this
# many times (the model sees the failure and can correct its call); after
# that the page ends undecided instead of looping.
_MAX_FORCED_DECISION_RETRIES = 1
DEFAULT_POSTPROCESS_MAX_PAGES = 6
DEFAULT_POSTPROCESS_READ_TIMEOUT_S = 600
# The multi-part image batch cap (_MAX_IMAGES_PER_TURN) and batching policy
# live in postprocess_compare with the comparison builder.
_MAX_KEEP_VERIFY_IMAGE_TURNS = 2
_MAX_INSPECT_CALLS_PER_TURN = 2
# Serialized-message ceiling before rebuilding a fresh session (cold start).
_POSTPROCESS_CONTEXT_CHAR_BUDGET = 1_200_000

# Comparison-composite encoding. The old path downscaled the whole 3-panel
# union crop to 1280px total (~420px/panel at best, far less for union
# crops), which made glyphs unreadable and forced repeated zoom inspects.
# Panels are upscaled to a readable minimum width and the composite is
# encoded at moderate JPEG quality; fidelity probe 2026-12-21
# (~/workspace/inspect-redesign-20261221/) measured defect-judgment
# accuracy per encoding level before these values were chosen.

POSTPROCESS_TOOL_NAMES = (
    "inspect_page_comparison",
    "clean_region",
    "preserve_region",
    "edit_box",
    "edit_text_layout",
    "skip_pages",
)
MUTATING_TOOL_NAMES = frozenset({
    "clean_region", "preserve_region", "edit_box", "edit_text_layout", "skip_pages",
})


def _mutating_call_succeeded(fn_name: str, result: dict) -> bool:
    """True only when a mutating call actually landed: ok, and changed
    where the tool reports it (skip_pages reports changed_pages). Failed
    calls (bad args, ok:false, no-change) never count as a decision."""
    if not isinstance(result, dict) or not result.get("ok"):
        return False
    if "changed" in result:
        return bool(result.get("changed"))
    if fn_name == "skip_pages":
        return bool(result.get("changed_pages"))
    return True



_STYLE_ALIAS_MAP = {
    "font_size": "fontSize",
    "stroke_width": "strokeWidth",
    "stroke_color": "strokeColor",
    "bg_color": "bgColor",
    "corner_radius": "cornerRadius",
    "horizontal_align": "horizontalAlign",
    "vertical_align": "verticalAlign",
}

# Single source of truth for tool descriptions shared between AI Mode loop and app_bridge.
POSTPROCESS_TOOL_DOCS: dict[str, str] = {
    "inspect_page_comparison": (
        "ONE look that suffices to decide: returns an Original|Clean|Rendered comparison of the "
        "page's flagged regions at readable scale (highest priority first — render-skipped and "
        f"render-failure regions before residue — up to {COMPARE_MAX_REGIONS} regions; the result reports total_regions "
        "and omitted_regions and lists any omitted regions, which a focused region/obj_id/box_index "
        "call inspects uncapped), together with each shown region's translation, detection boxes, "
        "and defect flags. "
        "Tall stacks and long slices arrive as several comparison parts (crop_paths) so panels "
        "stay readable — view every part sent before deciding; if image_parts_partial is true, "
        "the unsent parts are named in unsent_crop_paths. "
        "After this call, either call the matching repair tool or reply NO_DEFECTS_VERIFIED — "
        "do not inspect repeatedly."
    ),
    "clean_region": (
        "Clean/inpaint leftover text residue, incomplete erasure, or missed ink in rectangular regions, "
        "or revert manual clean edits. Modes: 'standard' (smart-fill/screentone/lama), 'lama' (force LaMa), "
        "'ai' (Hybrid Clean API when enabled by user with remaining chapter quota), or 'reset' (revert manual clean)."
    ),
    "preserve_region": (
        "Manage preserve_regions or restore raw pixels (e.g. over-cleaned SFX/artwork or mistakenly locked bubbles). "
        "action='add': lock preserve_regions, restore raw pixels, and re-inpaint adjacent boxes; "
        "action='remove': remove matching preserve_regions and re-inpaint freed clean boxes; "
        "action='clear': clear all preserve_regions and re-inpaint; "
        "action='restore_only': restore raw pixels without locking preserve_regions."
    ),
    "edit_box": (
        "Add missed detection boxes (action='add' with region/regions), resize a box (action='resize' with box_index + region), "
        "or remove a false-positive box (action='remove' with box_index); automatically re-inpaints and syncs text objects."
    ),
    "edit_text_layout": (
        "Create, update (region, shape, translation, style, font_selection_mode), or delete a text object "
        "to fix tiny/overset text, off-center placement, alignment, duplicates, or missing bubbles. Set rerender=true to re-render immediately."
    ),
    "skip_pages": (
        "Mark or unmark credit/ad/cover/textless slices (page_indices + skipped boolean, both required) so non-story pages are skipped. "
        "Reversible: boxes/clean are preserved and backed up, so skipped=false restores the page as it was."
    ),
}


def _region_schema() -> dict[str, Any]:
    """One region object. All four corners required: live runs showed models
    omitting x2 when the schema left corners optional, then looping on the
    handler error. Fresh dict per call so schemas never share mutable state."""
    return {
        "type": "object",
        "required": ["x1", "y1", "x2", "y2"],
        "additionalProperties": False,
        "properties": {
            "x1": {"type": "integer"}, "y1": {"type": "integer"},
            "x2": {"type": "integer"}, "y2": {"type": "integer"},
        },
    }


def close_object_schemas(node: Any) -> Any:
    """Set additionalProperties=False on every object schema that declares
    properties, recursively. Property-less objects (free-form `style`) stay
    open. Shared with the agent bridge so both tool surfaces close the same way."""
    if isinstance(node, dict):
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            node.setdefault("additionalProperties", False)
        for value in node.values():
            close_object_schemas(value)
    elif isinstance(node, list):
        for value in node:
            close_object_schemas(value)
    return node


POSTPROCESS_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_page_comparison",
            "description": POSTPROCESS_TOOL_DOCS["inspect_page_comparison"],
            "parameters": {
                "type": "object",
                "required": ["page_index"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "obj_id": {"type": "string"},
                    "box_index": {"type": "integer"},
                    "region": _region_schema(),
                    "pad": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clean_region",
            "description": POSTPROCESS_TOOL_DOCS["clean_region"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "mode"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["standard", "lama", "ai", "reset"]},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                    "provider_id": {"type": "string"},
                    "model": {"type": "string"},
                    "quality": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "preserve_region",
            "description": POSTPROCESS_TOOL_DOCS["preserve_region"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["add", "remove", "clear", "restore_only"]},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_box",
            "description": POSTPROCESS_TOOL_DOCS["edit_box"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["add", "resize", "remove"]},
                    "box_index": {"type": "integer"},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_text_layout",
            "description": POSTPROCESS_TOOL_DOCS["edit_text_layout"],
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["create", "update", "delete"]},
                    "obj_id": {"type": "string"},
                    "shape": {"type": "string", "enum": ["rectangle", "ellipse"]},
                    "region": _region_schema(),
                    "regions": {
                        "type": "array",
                        "items": _region_schema(),
                    },
                    "translation": {"type": "string"},
                    "style": {"type": "object"},
                    "font_selection_mode": {"type": "string"},
                    "rerender": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skip_pages",
            "description": POSTPROCESS_TOOL_DOCS["skip_pages"],
            "parameters": {
                "type": "object",
                "required": ["page_indices", "skipped"],
                "properties": {
                    "page_indices": {"type": "array", "items": {"type": "integer"}},
                    "skipped": {"type": "boolean"},
                },
            },
        },
    },
]
close_object_schemas(POSTPROCESS_TOOL_SCHEMAS)


def _rel_path(path_str: str | None) -> str:
    if not path_str:
        return ""
    try:
        p = Path(path_str).resolve(strict=False)
        return p.relative_to(BASE_DIR.resolve(strict=False)).as_posix()
    except (OSError, ValueError):
        return str(path_str)


def check_hybrid_clean_available(ai_calls_used: int = 0) -> dict[str, Any]:
    """Verify whether the user has enabled Hybrid Clean (API inpaint) and still has chapter quota."""
    from app.inpaint.api_inpaint import load_inpaint_settings

    settings = load_inpaint_settings()
    enabled = bool(settings.get("enabled"))
    hybrid_auto = bool(settings.get("hybrid_auto"))
    max_calls = int(settings.get("max_api_calls_per_chapter") or 0)

    if not (enabled and hybrid_auto):
        return {
            "ok": False,
            "reason": "hybrid_clean_disabled",
            "enabled": enabled,
            "hybrid_auto": hybrid_auto,
            "message": (
                "Người dùng đang tắt Hybrid Clean (enabled/hybrid_auto=False). "
                "Không thể dùng clean_region(mode='ai'); hãy chuyển sang mode='lama' hoặc mode='standard'."
            ),
        }
    if max_calls > 0 and ai_calls_used >= max_calls:
        return {
            "ok": False,
            "reason": "hybrid_clean_quota_reached",
            "used": ai_calls_used,
            "limit": max_calls,
            "message": (
                f"Đã dùng hết trần Hybrid Clean API của chapter ({ai_calls_used}/{max_calls}). "
                "Hãy dùng mode='lama' hoặc mode='standard' thay thế."
            ),
        }
    return {
        "ok": True,
        "settings": settings,
        "remaining": max(0, max_calls - ai_calls_used) if max_calls > 0 else None,
    }




def parse_strict_bool(value: Any, field: str) -> bool:
    """Parse a tool boolean without bool()'s traps: bool("false") is True, so a
    model asking to un-skip a page used to skip it. Only real booleans and the
    strings "true"/"false" are accepted; anything else is an error the model
    can correct, never a guess."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"{field} must be a boolean (true/false), got {value!r}")


def parse_page_indices(raw: Any) -> list[int]:
    """Strict page index list: ints only (no bool, no float truncation, no
    numeric strings), de-duplicated in request order."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("page_indices must be a non-empty list of integers")
    parsed: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"page_indices must be integers, got {item!r}")
        if item not in parsed:
            parsed.append(item)
    return parsed


_SKIP_BACKUP_KEY = "skip_backup"
_SKIP_BACKUP_FIELDS = ("clean", "boxes", "balloons", "process_required")


def soft_skip_pages(chapter_id: str, page_indices: list[int], skipped: bool) -> dict[str, Any]:
    """Mark/unmark pages skipped without destroying boxes/clean.

    pipeline.mark_skipped (shared with the UI route and AI-mode credit
    skipping) sets clean=None, boxes=[] and drops balloons with no backup, so
    a wrong skip was unrecoverable. This wrapper keeps that call (locks,
    render invalidation, output-dir sync) but brackets it: back the fields up
    into page["skip_backup"] first, then restore them in place. The page ends
    skipped with its boxes/clean intact plus a backup; un-skipping restores
    from the backup if the fields were destroyed anyway (e.g. by an older
    destructive skip) and clears the backup.
    """
    from app.dependencies import pipeline
    from app.manifest_utils import get_manifest_lock, load_manifest_raw, save_manifest_raw

    manifest = load_manifest_raw(chapter_id)
    total = len(manifest.get("pages") or [])
    valid = [i for i in page_indices if 0 <= i < total]
    out_of_range = [i for i in page_indices if not 0 <= i < total]
    result: dict[str, Any] = {
        "ok": True,
        "tool": "skip_pages",
        "page_indices": valid,
        "requested_indices": list(page_indices),
        "valid_indices": valid,
        "out_of_range_indices": out_of_range,
        "changed_pages": [],
        "changed": False,
        "skipped": skipped,
        "backup_pages": [],
        "restored_pages": [],
    }
    if not valid:
        result["reason"] = "all_indices_out_of_range"
        result["message"] = f"All page_indices {list(page_indices)} are out of range (0..{total - 1}); nothing changed."
        return result

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        before = {i: bool((manifest["pages"][i]).get("skipped", False)) for i in valid}
        to_change = [i for i in valid if before[i] != skipped]
        if not to_change:
            result["changed"] = False
            result["reason"] = "already_in_requested_state"
            result["message"] = f"Valid pages {valid} already had skipped={skipped}; nothing changed."
            return result
        if skipped:
            # Persist a backup before the destructive core runs. Never overwrite
            # an existing backup with emptier state (re-skip after data loss).
            for i in to_change:
                page = manifest["pages"][i]
                has_data = bool(page.get("clean") or page.get("boxes") or page.get("balloons"))
                existing = page.get(_SKIP_BACKUP_KEY)
                existing_has_data = isinstance(existing, dict) and bool(
                    existing.get("clean") or existing.get("boxes") or existing.get("balloons"))
                if has_data or not existing_has_data:
                    page[_SKIP_BACKUP_KEY] = {
                        k: copy.deepcopy(page.get(k)) for k in _SKIP_BACKUP_FIELDS
                    }
                    result["backup_pages"].append(i)
            save_manifest_raw(chapter_id, manifest)

    pipeline.mark_skipped(chapter_id, to_change, skipped=skipped)

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        for i in to_change:
            page = manifest["pages"][i]
            backup = page.get(_SKIP_BACKUP_KEY)
            page["skipped"] = skipped
            if skipped:
                page["process_required"] = False
                if isinstance(backup, dict):
                    # Undo the destructive part: keep boxes/clean in place.
                    for k in ("clean", "boxes", "balloons"):
                        if backup.get(k) is not None:
                            page[k] = copy.deepcopy(backup[k])
            else:
                if before[i]:  # only a real un-skip touches process state
                    restored = False
                    if isinstance(backup, dict):
                        for k in ("clean", "boxes", "balloons"):
                            if not page.get(k) and backup.get(k):
                                page[k] = copy.deepcopy(backup[k])
                                restored = True
                        if restored:
                            result["restored_pages"].append(i)
                        # Back to the pre-skip process state when we have the
                        # data; otherwise the page genuinely needs reprocessing.
                        page["process_required"] = (
                            bool(backup.get("process_required"))
                            if (page.get("clean") or page.get("boxes"))
                            else True
                        )
                    else:
                        page["process_required"] = not bool(page.get("clean"))
                    page.pop(_SKIP_BACKUP_KEY, None)
            result["changed_pages"].append(i)
        save_manifest_raw(chapter_id, manifest)

    result["changed"] = bool(result["changed_pages"])
    return result


def _regions_to_mask(shape: tuple[int, ...], regions: list[dict[str, int]]) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    for r in regions:
        x1 = max(0, min(w, int(r["x1"])))
        y1 = max(0, min(h, int(r["y1"])))
        x2 = max(0, min(w, int(r["x2"])))
        y2 = max(0, min(h, int(r["y2"])))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    if not mask.any():
        raise ValueError("regions fall completely outside page bounds")
    return mask


def _normalize_style_dict(style: dict[str, Any]) -> dict[str, Any]:
    return {_STYLE_ALIAS_MAP.get(k, k): v for k, v in style.items()}






def _image_diff_pixel_count(img_a: np.ndarray | None, img_b: np.ndarray | None) -> int:
    if img_a is None and img_b is None:
        return 0
    if img_a is None or img_b is None:
        return -1
    if img_a.shape != img_b.shape:
        return int(max(img_b.shape[0] * img_b.shape[1], 1))
    if img_a.ndim == 2:
        return int(np.count_nonzero(img_a != img_b))
    return int(np.count_nonzero(np.any(img_a != img_b, axis=2)))




def _rerender_single_page(chapter_id: str, page_index: int) -> dict[str, Any]:
    from app.manifest_utils import load_manifest_raw
    from app.routers.export import _render_request_from_page
    from app.routers.render_commit import render_page

    manifest = load_manifest_raw(chapter_id)
    page = (manifest.get("pages") or [])[page_index]
    if page.get("skipped"):
        return {"skipped": True, "ok": True}
    res = render_page(_render_request_from_page(chapter_id, page_index, page))
    return {
        "ok": True,
        "rendered_path": _rel_path(res.get("rendered") if isinstance(res, dict) else None),
        "skipped_objects": list(res.get("skipped_objects") or []) if isinstance(res, dict) else [],
        "layout_issue_types": dict(res.get("layout_issue_types") or {}) if isinstance(res, dict) else {},
    }




def _refresh_resolved_page_flags(
    chapter_id: str,
    page_index: int,
    initial_clean: np.ndarray | None,
) -> int:
    """Clear residue_regions that are now preserved or visibly altered in clean PNG; returns count cleared."""
    from app.manifest_utils import get_manifest_lock, load_manifest_raw, save_manifest_raw

    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        pages = manifest.get("pages") or []
        if not 0 <= page_index < len(pages):
            return 0
        page = pages[page_index]
        residue = list(page.get("residue_regions") or [])
        if not residue:
            return 0
        preserves = [p for p in (page.get("preserve_regions") or []) if isinstance(p, dict)]
        final_clean = _load_page_image_safe(chapter_id, page_index, page, "clean")

        kept: list[dict] = []
        cleared = 0
        for reg in residue:
            if not isinstance(reg, dict):
                cleared += 1
                continue
            if any(_rect_iou(reg, p) >= 0.25 for p in preserves):
                cleared += 1
                continue
            resolved_by_clean = False
            if (
                initial_clean is not None
                and final_clean is not None
                and initial_clean.shape == final_clean.shape
            ):
                h, w = final_clean.shape[:2]
                try:
                    rx1 = max(0, min(w, int(reg["x1"])))
                    ry1 = max(0, min(h, int(reg["y1"])))
                    rx2 = max(0, min(w, int(reg["x2"])))
                    ry2 = max(0, min(h, int(reg["y2"])))
                except (KeyError, TypeError, ValueError):
                    rx1 = ry1 = rx2 = ry2 = 0
                if rx2 > rx1 and ry2 > ry1:
                    sub_a = initial_clean[ry1:ry2, rx1:rx2]
                    sub_b = final_clean[ry1:ry2, rx1:rx2]
                    area = max(1, (rx2 - rx1) * (ry2 - ry1))
                    changed_px = int(np.count_nonzero(np.max(np.abs(sub_a.astype(np.int16) - sub_b.astype(np.int16)), axis=2) > 8))
                    if changed_px >= max(12, int(area * 0.03)):
                        resolved_by_clean = True
            if resolved_by_clean:
                cleared += 1
            else:
                kept.append(reg)

        if cleared > 0:
            page["residue_regions"] = kept
            page["cleanup_verified"] = (not kept) and not page.get("detection_issues")
            page["needs_review"] = bool(kept or page.get("detection_issues") or page.get("render_skipped_objects"))
            save_manifest_raw(chapter_id, manifest)
        return cleared












def execute_postprocess_tool(
    chapter_id: str,
    name: str,
    args: dict[str, Any],
    *,
    ai_calls_state: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Execute one of the 6 unified post-processing tools safely and return a structured JSON dict."""
    from app.dependencies import pipeline
    from app.image_io import read_image
    from app.manifest_utils import (
        get_manifest_lock,
        invalidate_page_render,
        load_manifest_raw,
        save_manifest_raw,
    )

    if not isinstance(args, dict):
        return {"ok": False, "error": "invalid_args", "message": "Tool arguments must be a JSON object."}
    if name not in POSTPROCESS_TOOL_NAMES:
        return {
            "ok": False,
            "error": "unknown_tool",
            "message": (
                f"Unknown tool {name!r}. Valid tools: {', '.join(POSTPROCESS_TOOL_NAMES)}. "
                "Call one of these, or reply NO_DEFECTS_VERIFIED if the comparison shows no defect."
            ),
        }
    try:
        validate_chapter_id(chapter_id)
    except HTTPException as exc:
        return {"ok": False, "error": f"http_{exc.status_code}", "message": str(exc.detail)}

    if name == "skip_pages":
        if "skipped" not in args:
            return {"ok": False, "error": "missing_skipped", "message": "skipped (boolean) is required; there is no default."}
        try:
            parsed = parse_page_indices(args.get("page_indices"))
            skipped = parse_strict_bool(args["skipped"], "skipped")
        except ValueError as exc:
            return {"ok": False, "error": "invalid_args", "message": str(exc)}
        try:
            return soft_skip_pages(chapter_id, parsed, skipped)
        except (HTTPException, ValueError, TypeError, RuntimeError, OSError) as exc:
            return {"ok": False, "error": "skip_failed", "message": str(getattr(exc, "detail", exc))}

    if "page_index" not in args or args["page_index"] is None:
        return {"ok": False, "error": "missing_page_index", "message": "page_index (integer) is required."}
    try:
        page_index = int(args["page_index"])
        manifest = load_manifest_raw(chapter_id)
    except (HTTPException, ValueError, TypeError) as exc:
        return {"ok": False, "error": "invalid_page", "message": str(getattr(exc, "detail", exc))}
    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages):
        return {"ok": False, "error": "page_out_of_range", "message": f"page_index {page_index} out of range (0..{len(pages) - 1})."}
    page = pages[page_index]

    try:
        if name == "inspect_page_comparison":
            pad = max(0, min(200, int(args.get("pad") if args.get("pad") is not None else 32)))
            item = _page_flag_item(page)
            regions, total_regions, omitted_list = _comparison_regions(page, item, args)
            composites, crop_box = _build_page_comparison(
                chapter_id, page_index, page, regions, pad=pad,
            )
            first = composites[0]
            reasons = [str(r) for r in (item.get("reasons") or [])]
            concrete = any(r != "visual_audit" for r in reasons)
            if omitted_list:
                instruction = (
                    f"This comparison shows {len(regions)} of {total_regions} flagged regions "
                    "(highest priority first: render-skipped/render-failure before residue). "
                    f"Omitted regions: {json.dumps(omitted_list, ensure_ascii=False)}. "
                    "Inspect each omitted region with inspect_page_comparison using a focused "
                    "region (focused calls are not capped), or repair it directly from its flags. "
                    "Reply NO_DEFECTS_VERIFIED only after every region — shown and omitted — "
                    "is verified clean."
                )
            else:
                instruction = (
                    "This comparison shows every flagged region with its translation. "
                    "Now call the matching repair tool for each real defect, "
                    "or reply NO_DEFECTS_VERIFIED only if every region is truly clean."
                )
            return {
                "ok": True,
                "tool": name,
                "chapter_id": chapter_id,
                "page_index": page_index,
                "kind": "compare",
                "crop_box": crop_box,
                "size": first["size"],
                "crop_path": _rel_path(str(first["path"])),
                "crop_paths": [_rel_path(str(c["path"])) for c in composites],
                "composites": [
                    {
                        "crop_path": _rel_path(str(c["path"])),
                        "size": c["size"],
                        "panel_w": c["panel_w"],
                        "crop_box": c["crop_box"],
                        "regions": c["regions"],
                    }
                    for c in composites
                ],
                "_crop_abs_path": str(first["path"]),
                "_crop_abs_paths": [str(c["path"]) for c in composites],
                "_panel_ws": [c["panel_w"] for c in composites],
                "page_flags": reasons,
                "regions": [_region_context(page, item, r) for r in regions],
                "total_regions": total_regions,
                "omitted_regions": len(omitted_list),
                "omitted_region_list": omitted_list,
                "image_parts_total": len(composites),
                "decision": {
                    "required": concrete,
                    "instruction": instruction,
                },
            }

        if name == "clean_region":
            mode = str(args.get("mode") or "").strip().lower()
            if mode not in {"standard", "lama", "ai", "reset"}:
                raise ValueError("mode must be 'standard', 'lama', 'ai', or 'reset'")
            before_clean = _load_page_image_safe(chapter_id, page_index, page, "clean")
            if mode == "reset":
                had_manual_state = any(
                    bool(page.get(k))
                    for k in ("manual_mask", "manual_lama_mask", "manual_ai_applied", "restore_mask")
                )
                updated = pipeline.reset_manual_mask(chapter_id, page_index)
                out_page = (updated.get("pages") or [])[page_index]
                after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
                changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
                changed = bool(changed_px > 0 or had_manual_state)
                res = {
                    "ok": True, "tool": name, "page_index": page_index, "mode": "reset",
                    "changed": changed, "changed_pixels": changed_px,
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                }
                if not changed:
                    res["reason"] = "no_manual_state"
                    res["message"] = "No manual clean edits existed on this page; nothing reset."
                return res
            if page.get("skipped") or page.get("process_required"):
                raise ValueError("page must be active and processed before clean_region")
            regions = _normalize_regions(args.get("regions"), args.get("region"))
            if mode == "ai":
                used = int((ai_calls_state or {}).get("used", 0))
                gate = check_hybrid_clean_available(used)
                if not gate.get("ok"):
                    return {"ok": False, "tool": name, "page_index": page_index, "changed": False, **gate}
            img_path = validate_managed_path(page["original"], RAW_DIR / chapter_id)
            image = read_image(img_path)
            mask = _regions_to_mask(image.shape, regions)
            if mode == "ai":
                updated = pipeline.repaint_mask_ai(
                    chapter_id, page_index, mask,
                    provider_id=str(args.get("provider_id") or "").strip() or None,
                    model=str(args.get("model") or "").strip() or None,
                    quality=str(args.get("quality") or "").strip() or None,
                )
                if ai_calls_state is not None:
                    ai_calls_state["used"] = int(ai_calls_state.get("used", 0)) + 1
            else:
                updated = pipeline.repaint_mask(chapter_id, page_index, mask, force_lama=(mode == "lama"))
            out_page = (updated.get("pages") or [])[page_index]
            after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
            changed_px = _image_diff_pixel_count(before_clean, after_clean)
            if changed_px < 0 and after_clean is not None:
                changed = True
                changed_px = 0
            else:
                changed_px = max(0, changed_px)
                changed = changed_px > 0
            res = {
                "ok": True, "tool": name, "page_index": page_index, "mode": mode,
                "regions_count": len(regions),
                "changed": changed,
                "changed_pixels": changed_px,
                "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                "_focus_region": _union_regions(regions),
            }
            if not changed:
                res["reason"] = "no_pixel_change"
                res["message"] = (
                    f"clean_region(mode='{mode}') produced 0 changed pixels. "
                    "Try tighter region, mode='lama', mode='ai' (if Hybrid Clean enabled), or verify preserve_regions."
                )
            return res

        if name == "preserve_region":
            action = str(args.get("action") or "").strip().lower()
            if action not in {"add", "remove", "clear", "restore_only"}:
                raise ValueError("action must be 'add', 'remove', 'clear', or 'restore_only'")
            if page.get("skipped") or page.get("process_required"):
                raise ValueError("page must be active and processed before preserve_region")
            before_clean = _load_page_image_safe(chapter_id, page_index, page, "clean")
            if action == "add":
                regions = _normalize_regions(args.get("regions"), args.get("region"))
                before_preserves = copy.deepcopy(page.get("preserve_regions") or [])
                updated = pipeline.preserve_and_reinpaint(chapter_id, page_index, regions)
                out_page = (updated.get("pages") or [])[page_index]
                after_preserves = out_page.get("preserve_regions") or []
                after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
                changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
                manifest_changed = after_preserves != before_preserves
                changed = bool(changed_px > 0 or manifest_changed)
                res = {
                    "ok": True, "tool": name, "page_index": page_index, "action": "add",
                    "regions_count": len(regions),
                    "changed": changed, "changed_pixels": changed_px, "manifest_changed": manifest_changed,
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                    "_focus_region": _union_regions(regions),
                }
                if not changed:
                    res["reason"] = "no_regions_added"
                    res["message"] = "preserve_region(add) clipped outside bounds or made no changes."
                return res
            if action == "restore_only":
                regions = _normalize_regions(args.get("regions"), args.get("region"))
                img_path = validate_managed_path(page["original"], RAW_DIR / chapter_id)
                image = read_image(img_path)
                mask = _regions_to_mask(image.shape, regions)
                updated = pipeline.restore_mask(chapter_id, page_index, mask)
                out_page = (updated.get("pages") or [])[page_index]
                after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
                changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
                changed = changed_px > 0
                res = {
                    "ok": True, "tool": name, "page_index": page_index, "action": "restore_only",
                    "regions_count": len(regions),
                    "changed": changed, "changed_pixels": changed_px,
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                    "_focus_region": _union_regions(regions),
                }
                if not changed:
                    res["reason"] = "no_pixel_change"
                    res["message"] = "Clean pixels already matched original inside target region."
                return res

            # action == "remove" or "clear"
            targets = _normalize_regions(args.get("regions"), args.get("region")) if action == "remove" else []
            removed_count = 0
            removed_rects: list[dict[str, Any]] = []
            with get_manifest_lock(chapter_id):
                cur = load_manifest_raw(chapter_id)
                pg = cur["pages"][page_index]
                existing = list(pg.get("preserve_regions") or [])
                if action == "clear":
                    removed_count = len(existing)
                    removed_rects = [r for r in existing if isinstance(r, dict)]
                    pg["preserve_regions"] = []
                else:
                    kept = []
                    for reg in existing:
                        if isinstance(reg, dict) and any(_rect_iou(reg, t) >= 0.35 for t in targets):
                            removed_count += 1
                            removed_rects.append(reg)
                        else:
                            kept.append(reg)
                    pg["preserve_regions"] = kept
                if removed_count > 0:
                    invalidate_page_render(cur, page_index)
                    save_manifest_raw(chapter_id, cur)

            if removed_count == 0:
                return {
                    "ok": True, "tool": name, "page_index": page_index, "action": action,
                    "removed_count": 0, "changed": False, "changed_pixels": 0,
                    "reason": "no_matching_preserve_regions",
                    "message": "No matching preserve_regions found; nothing changed.",
                }

            sync_fn = getattr(pipeline, "reinpaint_page_clean", None)
            if callable(sync_fn):
                updated = sync_fn(chapter_id, page_index)
                out_page = (updated.get("pages") or [])[page_index]
            else:
                out_page = load_manifest_raw(chapter_id)["pages"][page_index]
            after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
            changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
            return {
                "ok": True, "tool": name, "page_index": page_index, "action": action,
                "removed_count": removed_count,
                "changed": True,
                "changed_pixels": changed_px,
                "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                "_focus_region": _union_regions(removed_rects) or _union_regions(targets),
            }

        if name == "edit_box":
            action = str(args.get("action") or "").strip().lower()
            if action == "update":
                action = "resize"
            if action not in {"add", "resize", "remove"}:
                raise ValueError("action must be 'add', 'resize', or 'remove'")
            before_clean = _load_page_image_safe(chapter_id, page_index, page, "clean")
            before_boxes = copy.deepcopy(page.get("boxes") or [])
            focus_r: dict[str, int] | None = None

            if action == "add":
                regions = _normalize_regions(args.get("regions"), args.get("region"))
                rects = [(r["x1"], r["y1"], r["x2"], r["y2"]) for r in regions]
                updated = pipeline.add_manual_boxes(chapter_id, page_index, rects)
                out_page = (updated.get("pages") or [])[page_index]
                after_boxes = out_page.get("boxes") or []
                added_count = max(0, len(after_boxes) - len(before_boxes))
                after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
                changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
                if added_count == 0 and changed_px == 0:
                    return {
                        "ok": True, "tool": name, "page_index": page_index, "action": action,
                        "boxes_total": len(after_boxes), "added_count": 0,
                        "changed": False, "changed_pixels": 0,
                        "reason": "regions_clipped_outside_bounds",
                        "message": "All regions clipped outside page bounds or were empty; no box added.",
                    }
                focus_r = _union_regions(regions)
            elif action == "resize":
                if args.get("box_index") is None:
                    raise ValueError("box_index is required for action='resize'")
                bi = int(args["box_index"])
                r = _normalize_regions(args.get("regions"), args.get("region"), max_regions=1)[0]
                old_r = before_boxes[bi] if 0 <= bi < len(before_boxes) and isinstance(before_boxes[bi], dict) else {}
                updated = pipeline.update_box(chapter_id, page_index, bi, r["x1"], r["y1"], r["x2"], r["y2"])
                out_page = (updated.get("pages") or [])[page_index]
                after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
                changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
                after_b = (out_page.get("boxes") or [])[bi] if 0 <= bi < len(out_page.get("boxes") or []) else {}
                coords_changed = any(old_r.get(k) != after_b.get(k) for k in ("x1", "y1", "x2", "y2"))
                if not coords_changed and changed_px == 0:
                    return {
                        "ok": True, "tool": name, "page_index": page_index, "action": action,
                        "boxes_total": len(out_page.get("boxes") or []),
                        "changed": False, "changed_pixels": 0,
                        "reason": "no_geometry_change",
                        "message": "Box coordinates and clean pixels did not change.",
                    }
                focus_r = _union_regions([old_r, r]) or r
            else:
                if args.get("box_index") is None:
                    raise ValueError("box_index is required for action='remove'")
                bi = int(args["box_index"])
                if not 0 <= bi < len(before_boxes) or not isinstance(before_boxes[bi], dict):
                    raise ValueError(f"box_index {bi} out of range")
                target_box = before_boxes[bi]
                if target_box.get("removed"):
                    return {
                        "ok": True, "tool": name, "page_index": page_index, "action": action,
                        "boxes_total": len(before_boxes),
                        "changed": False, "changed_pixels": 0,
                        "reason": "already_removed",
                        "message": f"Box {bi} is already removed; clean image unchanged.",
                    }
                updated = pipeline.remove_box(chapter_id, page_index, bi)
                out_page = (updated.get("pages") or [])[page_index]
                after_clean = _load_page_image_safe(chapter_id, page_index, out_page, "clean")
                changed_px = max(0, _image_diff_pixel_count(before_clean, after_clean))
                focus_r = _union_regions([target_box])
                res = {
                    "ok": True, "tool": name, "page_index": page_index, "action": action,
                    "boxes_total": len(out_page.get("boxes") or []),
                    "changed": True,
                    "manifest_changed": True,
                    "changed_pixels": changed_px,
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                    "_focus_region": focus_r,
                }
                if changed_px == 0:
                    res["note"] = (
                        "Box marked removed in manifest, but clean image pixels did not change "
                        "(deferred or previously cleaned box). Call clean_region if visible ink residue remains."
                    )
                return res

            return {
                "ok": True, "tool": name, "page_index": page_index, "action": action,
                "boxes_total": len(out_page.get("boxes") or []),
                "changed": True,
                "changed_pixels": changed_px,
                "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                "_focus_region": focus_r,
            }

        if name == "edit_text_layout":
            action = str(args.get("action") or "").strip().lower()
            if action not in {"create", "update", "delete"}:
                raise ValueError("action must be 'create', 'update', or 'delete'")
            translation = args.get("translation")
            if translation is not None and contains_secret_token(str(translation)):
                raise ValueError("translation must not contain API keys or credentials")
            rerender = parse_strict_bool(args["rerender"], "rerender") if "rerender" in args else False

            def _do_rerender_with_diff(before_rend_im: np.ndarray | None) -> dict[str, Any]:
                try:
                    rr = _rerender_single_page(chapter_id, page_index)
                    after_pg = (load_manifest_raw(chapter_id).get("pages") or [])[page_index]
                    after_rend_im = _load_page_image_safe(chapter_id, page_index, after_pg, "rendered")
                    diff_px = _image_diff_pixel_count(before_rend_im, after_rend_im)
                    if diff_px < 0 and after_rend_im is not None:
                        diff_px = int(after_rend_im.shape[0] * after_rend_im.shape[1])
                    rr["render_changed_pixels"] = max(0, diff_px)
                    return rr
                except Exception as exc:
                    return {"ok": False, "error": str(exc), "render_changed_pixels": 0}

            before_rend = _load_page_image_safe(chapter_id, page_index, page, "rendered") if rerender else None

            if action == "create":
                r = _normalize_regions(args.get("regions"), args.get("region"), max_regions=1)[0]
                shape = str(args.get("shape") or "rectangle").strip().lower()
                if shape not in {"rectangle", "ellipse"}:
                    raise ValueError("shape must be 'rectangle' or 'ellipse'")
                updated = pipeline.create_text_object(chapter_id, page_index, shape, r)
                objs = (updated.get("pages") or [])[page_index].get("text_objects") or []
                obj_id = str(objs[-1].get("id") or "") if objs else ""
                changes: dict[str, Any] = {}
                if translation is not None:
                    changes["translation"] = str(translation)
                if isinstance(args.get("style"), dict):
                    changes["style"] = _normalize_style_dict(args["style"])
                if args.get("font_selection_mode") is not None:
                    changes["font_selection_mode"] = str(args["font_selection_mode"]).strip().lower()
                if changes and obj_id:
                    pipeline.update_text_object(chapter_id, page_index, obj_id, changes)
                res: dict[str, Any] = {
                    "ok": True, "tool": name, "page_index": page_index, "action": "create",
                    "id": obj_id, "changed": bool(obj_id), "_focus_region": r,
                }
                if rerender:
                    res["render"] = _do_rerender_with_diff(before_rend)
                return res

            obj_id = str(args.get("obj_id") or args.get("id") or "").strip()
            if not obj_id:
                raise ValueError("obj_id is required for action='update' or 'delete'")
            old_obj = next(
                (copy.deepcopy(o) for o in (page.get("text_objects") or []) if isinstance(o, dict) and str(o.get("id") or "") == obj_id),
                None,
            )
            if action == "delete":
                pipeline.delete_text_object(chapter_id, page_index, obj_id)
                res = {
                    "ok": True, "tool": name, "page_index": page_index, "action": "delete",
                    "id": obj_id, "changed": True,
                    "_focus_region": _union_regions([old_obj.get("region")]) if old_obj else None,
                }
                if rerender:
                    res["render"] = _do_rerender_with_diff(before_rend)
                return res

            changes = {}
            if args.get("regions") is not None or isinstance(args.get("region"), dict):
                changes["region"] = _normalize_regions(args.get("regions"), args.get("region"), max_regions=1)[0]
                old_bm = old_obj.get("bubble_mask") if isinstance(old_obj, dict) else None
                if isinstance(old_bm, dict) and old_bm.get("kind") == "bubble":
                    changes["_preserve_bubble_containment"] = True
            if args.get("shape") is not None:
                changes["shape"] = str(args["shape"]).strip().lower()
            if translation is not None:
                changes["translation"] = str(translation)
            if isinstance(args.get("style"), dict):
                changes["style"] = _normalize_style_dict(args["style"])
            if args.get("font_selection_mode") is not None:
                changes["font_selection_mode"] = str(args["font_selection_mode"]).strip().lower()
            if not changes:
                raise ValueError("provide at least one of region, shape, translation, style, or font_selection_mode")
            updated = pipeline.update_text_object(chapter_id, page_index, obj_id, changes)
            new_page = (updated.get("pages") or [])[page_index]
            new_obj = next(
                (o for o in (new_page.get("text_objects") or []) if isinstance(o, dict) and str(o.get("id") or "") == obj_id),
                None,
            )
            manifest_changed = (old_obj != new_obj) if (old_obj is not None and new_obj is not None) else True
            focus_r = _union_regions([r for r in (old_obj.get("region") if old_obj else None, new_obj.get("region") if new_obj else None) if r])
            res = {
                "ok": True, "tool": name, "page_index": page_index, "action": "update",
                "id": obj_id, "changed": manifest_changed, "_focus_region": focus_r,
            }
            if rerender:
                res["render"] = _do_rerender_with_diff(before_rend)
                if res["render"].get("ok") and res["render"].get("render_changed_pixels") == 0 and manifest_changed:
                    res["note"] = (
                        "Object updated in manifest, but rendered pixels did not change "
                        "(e.g. fontSize may be constrained by box size or source_cap_px; try enlarging region if text looks too small)."
                    )
            return res

        return {"ok": False, "error": "unknown_tool", "message": f"Unknown tool {name!r}. Valid tools: {', '.join(POSTPROCESS_TOOL_NAMES)}."}
    except HTTPException as exc:
        return {"ok": False, "error": f"http_{exc.status_code}", "message": str(exc.detail)}
    except Exception as exc:
        return {"ok": False, "error": "tool_error", "message": str(exc)}







def _post_with_retry(
    proxy_post_fn,
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider,
    api_key: str,
    cancel_check=None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    last_exc: Exception | None = None
    last_resp = None
    for attempt in range(2):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("cancelled")
        try:
            resp, final_payload, meta = proxy_post_fn(
                url=url,
                headers=headers,
                payload=payload,
                provider=provider,
                api_key=api_key,
                caller="ai_mode:postprocess",
                timeout=(15, DEFAULT_POSTPROCESS_READ_TIMEOUT_S),
                allow_tool_strip=False,
            )
            code = getattr(resp, "status_code", 0) if resp is not None else 0
            if code in {429, 502, 503, 504} and attempt == 0:
                last_resp = resp
                # Cancel-aware backoff: a cancelled job must not sit out
                # the full 0.8s; the loop-top check raises on abort.
                cancel_aware_sleep(0.8, cancel_check)
                continue
            return resp, final_payload, meta
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and not (cancel_check is not None and cancel_check()):
                if cancel_aware_sleep(0.8, cancel_check):
                    raise RuntimeError("cancelled") from exc
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return last_resp, payload, {}


def _route_circuit_open(lane_router, role: str, route) -> bool:
    checker = getattr(lane_router, "is_circuit_open", None)
    if callable(checker):
        try:
            return bool(checker(role, route))
        except Exception:
            pass
    try:
        return bool((((lane_router.snapshot() or {}).get("roles") or {}).get(role) or {}).get("circuit_open"))
    except Exception:
        return False


def _resolve_audit_key(lease, fallback_key: str, sticky: dict[str, Any] | None, *, force_rotate: bool) -> str:
    route = lease.route
    provider = route.provider
    route_key = str(route.api_key or fallback_key or "")
    if str(getattr(provider, "id", "")) not in ("", "manga-cloud") and route_key:
        try:
            from app.secret_store import get_provider_api_keys

            pool = get_provider_api_keys(provider.id, provider_label=getattr(provider, "label", None))
            if pool:
                prev_key = str((sticky or {}).get("key") or "").strip()
                if force_rotate:
                    base = prev_key if prev_key in pool else (route_key if route_key in pool else pool[0])
                    if len(pool) > 1 and base in pool:
                        base = pool[(pool.index(base) + 1) % len(pool)]
                    chosen = base
                elif prev_key and prev_key in pool:
                    chosen = prev_key
                else:
                    chosen = route_key if route_key in pool else pool[0]
                return str(chosen).strip()
        except Exception:
            pass
    return route_key


def _audit_turn_route(
    lane_router, provider, model: str, api_key: str, *,
    cancel_check=None, probe_fn=None, sticky: dict[str, Any] | None = None,
):
    """Resolve the route for one postprocess audit turn.

    With a LaneRouter and a per-page ``sticky`` dict the vision lease/key is
    reused across turns and reacquired only on generation change, an open
    breaker, or a 429/quota/auth failure.  Without ``sticky`` each call
    acquires a fresh lease (legacy behavior).
    """
    if lane_router is None:
        return provider, model, api_key, None
    from app.translation.lane_routing import VISION, acquire_with_wait, circuit_wait_budget_s, default_lane_probe

    probe = probe_fn or (lambda route: default_lane_probe(route, route.api_key or api_key))
    lease = None
    rotate_key = False
    if sticky is not None:
        prev_lease = sticky.get("lease")
        force = bool(sticky.get("force_reacquire"))
        rotate_key = bool(sticky.get("rotate_key"))
        reusable = (
            prev_lease is not None
            and not force
            and prev_lease.generation == lane_router.generation(VISION)
            and not _route_circuit_open(lane_router, VISION, prev_lease.route)
        )
        if reusable:
            lease = prev_lease
    if lease is None:
        lease, _waited = acquire_with_wait(
            lane_router,
            VISION,
            budget_s=circuit_wait_budget_s(),
            cancel_check=cancel_check,
            probe_fn=probe,
        )
        if sticky is not None:
            sticky["lease"] = lease
            sticky["force_reacquire"] = False
            sticky["rotate_key"] = False
    if sticky is not None:
        key = _resolve_audit_key(lease, api_key, sticky, force_rotate=rotate_key)
        sticky["key"] = key
    else:
        key = lease.api_key or api_key
    return lease.provider, lease.model, key, lease


def run_postprocess_repair_for_pages(
    chapter_id: str,
    provider,
    model: str,
    api_key: str,
    flagged_pages: list[dict[str, Any]],
    *,
    ledger=None,
    max_pages: int = DEFAULT_POSTPROCESS_MAX_PAGES,
    max_turns_per_page: int = DEFAULT_POSTPROCESS_MAX_TURNS,
    max_tokens: int = DEFAULT_POSTPROCESS_MAX_TOKENS,
    cancel_check=None,
    progress_cb=None,
    lane_router=None,
    lane_probe_fn=None,
) -> dict[str, Any]:
    """Run the shared AI Mode post-processing tool loop."""
    from app.ai_mode.checkpoint import load_repair_state, save_repair_state
    from app.ai_providers import api_base_candidates, auth_headers
    from app.api_proxy import proxy_post
    from app.manifest_utils import load_manifest_raw
    from app.translation.request_ledger import request_lane

    stats: dict[str, Any] = {
        "status": "no_flagged_pages" if not flagged_pages else "completed",
        "stop_reason": None,
        "flagged_pages": len(flagged_pages),
        "visited_pages": [],
        "repaired_pages": [],
        "noop_pages": [],
        "turn_capped_pages": [],
        "undecided_pages": [],
        "skipped_pages_updated": [],
        "tool_calls": 0,
        "tool_breakdown": {},
        "hybrid_clean_blocked": 0,
        "clean_changed_pixels": 0,
        "render_changed_pixels": 0,
        "resolved_flags": 0,
        "errors": [],
        "audit_calls_by_model": {},
        "cache_cold_starts": 0,
        "cache_epochs": 0,
        "cache_epoch_divergences": [],
    }
    if not flagged_pages:
        return stats

    ai_calls_state = {"used": 0}
    cache_epoch_tracker = CacheEpochTracker()
    sys_prompt = (
        "You are the AI Mode Manga Post-Processing Agent. "
        "Turn 1 always attaches the Original | Clean | Rendered comparison image; after each effective edit tool call, the system automatically re-renders and attaches a new comparison image for immediate verification.\n"
        "MANDATORY VISUAL AUDIT RULES (when you spot a defect, you MUST call the matching tool — never reply with text alone):\n"
        "1. Chapter title, drawn SFX on art, or official author/artist/studio credit erased/blurred on Clean/Rendered -> IMMEDIATELY call `preserve_region` to restore original pixels from Original.\n"
        "2. Leftover source ink, smudges, or ghost strokes on Clean/Rendered -> call `clean_region` (`mode='lama'` or `'ai'`; switch to `'lama'` or `'standard'` if quota/disabled).\n"
        "3. Unboxed/missed speech bubble on Original missing from `boxes_brief` -> call `edit_box(action='add')`.\n"
        "4. Skipped/untranslated/source-echoed text, tiny text, off-center/clipped text, or overlapping text -> call `edit_text_layout`.\n"
        "5. Entire slice is a non-story page (unofficial scanlator/uploader credit, ad/promo/recruitment/donation/Discord notice, translator/uploader afterword/chit-chat, magazine promo/news/ads page, event announcement, release notice, or unrelated illustration \u2014 especially at chapter start/end) -> call `skip_pages` so the original page is kept untouched. On the first or last slice, when in doubt between story and non-story, default to `skip_pages`.\n"
        "6. The Turn 1 comparison shows the highest-priority flagged regions at readable scale with translations; "
        "if the Turn 1 notice or an inspect result reports omitted regions (omitted_regions > 0), those regions are NOT shown — "
        "call `inspect_page_comparison` with a focused region for each omitted region before deciding. "
        "Call `inspect_page_comparison` ONLY for a region the Turn 1 comparison does not cover; one look must suffice — "
        "after looking, call the matching repair tool or reply NO_DEFECTS_VERIFIED. Inspect turns are limited and do not extend your repair budget.\n"
        "Check `changed` and `changed_pixels` in tool results: if `changed=false` or `changed_pixels=0`, switch parameters/strategy (e.g. `mode='lama'`, expand box before increasing `fontSize`, or remove a misapplied `preserve_region`). "
        "Stop (without calling a tool) ONLY when Original | Clean | Rendered is clean, no dialogue is missing, no title/SFX/official credit was erased, and all rendered text is legible."
    )

    must_visit = [item for item in flagged_pages if item.get("render_skipped_objects")]
    must_indices = {int(item["page_index"]) for item in must_visit}
    rest_slots = max(0, max(1, int(max_pages)) - len(must_visit))
    rest = [item for item in flagged_pages if int(item["page_index"]) not in must_indices][:rest_slots]
    selected = must_visit + rest
    if len(flagged_pages) > len(selected):
        stats["stop_reason"] = "max_pages_cap"

    loaded_repair = load_repair_state(chapter_id)
    if isinstance(loaded_repair, dict) and str(loaded_repair.get("model") or "") == str(model or ""):
        repair_state = {
            "version": 1,
            "model": str(model or ""),
            "completed_pages": dict(loaded_repair.get("completed_pages") or {}),
            "active_page": loaded_repair.get("active_page"),
        }
    else:
        repair_state = {
            "version": 1,
            "model": str(model or ""),
            "completed_pages": {},
            "active_page": None,
        }

    for item_idx, item in enumerate(selected, start=1):
        if cancel_check is not None and cancel_check():
            stats["status"] = "partial_stopped"
            stats["stop_reason"] = "cancelled"
            break
        pi = int(item["page_index"])
        if ledger is not None and not ledger.can_send("recovery"):
            stats["status"] = "partial_stopped"
            stats["stop_reason"] = "ledger_denied"
            break

        manifest = load_manifest_raw(chapter_id)
        page = (manifest.get("pages") or [])[pi]
        cur_clean_rev = int(page.get("clean_revision") or 0)
        done_rec = (repair_state.get("completed_pages") or {}).get(str(pi))
        if isinstance(done_rec, dict) and int(done_rec.get("clean_revision") or 0) == cur_clean_rev:
            stats["visited_pages"].append(pi + 1)
            outcome = str(done_rec.get("outcome") or "")
            if outcome == "repaired":
                stats["repaired_pages"].append(pi + 1)
            elif outcome == "noop":
                stats["noop_pages"].append(pi + 1)
            if done_rec.get("turn_capped"):
                stats["turn_capped_pages"].append(pi + 1)
            if done_rec.get("undecided"):
                stats["undecided_pages"].append(pi + 1)
            stats["clean_changed_pixels"] += int(done_rec.get("clean_changed_pixels") or 0)
            stats["render_changed_pixels"] += int(done_rec.get("render_changed_pixels") or 0)
            stats["resolved_flags"] += int(done_rec.get("resolved_flags") or 0)
            stats["tool_calls"] += int(done_rec.get("tool_calls") or 0)
            for fn_k, fn_cnt in (done_rec.get("tool_breakdown") or {}).items():
                stats["tool_breakdown"][fn_k] = stats["tool_breakdown"].get(fn_k, 0) + int(fn_cnt or 0)
            for sp_p in done_rec.get("skipped_pages_updated") or []:
                if sp_p not in stats["skipped_pages_updated"]:
                    stats["skipped_pages_updated"].append(sp_p)
            if progress_cb is not None:
                progress_cb(item_idx, len(selected), f"Khôi phục rà soát lát {pi + 1} ({item_idx}/{len(selected)})")
            continue

        stats["visited_pages"].append(pi + 1)
        init_clean = _load_page_image_safe(chapter_id, pi, page, "clean")
        init_rend = _load_page_image_safe(chapter_id, pi, page, "rendered")
        init_skipped = bool(page.get("skipped"))
        page_tool_calls = 0
        page_tool_breakdown: dict[str, int] = {}
        page_skipped_updates: list[int] = []

        active_rec = repair_state.get("active_page")
        if (
            isinstance(active_rec, dict)
            and int(active_rec.get("page_index", -1)) == pi
            and int(active_rec.get("clean_revision") or 0) <= cur_clean_rev
        ):
            # Legacy checkpoints stored only turns_done (total model turns);
            # treat it as decision turns spent — conservative, never grants
            # extra budget on resume.
            decision_turns = min(max_turns_per_page, max(0, int(
                active_rec.get("decision_turns_done", active_rec.get("turns_done") or 0))))
            free_turns = max(0, int(active_rec.get("free_turns_done") or 0))
            forced_used = bool(active_rec.get("forced_used"))
            forced_next = bool(active_rec.get("forced_next"))
            forced_failures = max(0, int(active_rec.get("forced_failures") or 0))
            any_edit_attempted = bool(active_rec.get("any_edit_attempted"))
            pending_rerender = bool(active_rec.get("pending_rerender"))
            pi_skipped_changed = bool(active_rec.get("pi_skipped_changed"))
            # Re-derive the forced state: a checkpoint saved after a force
            # was issued (or by a build that never stored forced_next) must
            # resume forced, never silently re-offer free inspect turns.
            if not forced_next and decision_turns < max_turns_per_page and (
                (forced_used and not any_edit_attempted)
                or free_turns >= DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS
            ):
                forced_next = True
            if forced_next:
                forced_used = True
        else:
            decision_turns = 0
            free_turns = 0
            forced_used = False
            forced_next = False
            forced_failures = 0
            any_edit_attempted = False
            pending_rerender = False
            pi_skipped_changed = False
        total_turns = decision_turns + free_turns
        start_turn = total_turns

        skipped_set = set(str(x) for x in (item.get("render_skipped_objects") or []))
        boxes_brief = [
            {
                "index": i,
                "x1": b.get("x1"), "y1": b.get("y1"), "x2": b.get("x2"), "y2": b.get("y2"),
                "confidence": round(float(b.get("confidence")), 3) if b.get("confidence") is not None else None,
                "safe_to_inpaint": bool(b.get("safe_to_inpaint")),
                "deferred_reason": b.get("deferred_reason"),
                "semantic_type": b.get("semantic_type"),
            }
            for i, b in enumerate(page.get("boxes") or [])
            if isinstance(b, dict) and not b.get("removed") and not b.get("overlap_context_only")
        ][:25]
        objs_brief = [
            {
                "id": str(o.get("id") or ""),
                "region": o.get("region"),
                "ocr_text": str(o.get("ocr_text") or "")[:40],
                "translation": str(o.get("translation") or "")[:60],
                "source_cap_px": o.get("source_cap_px"),
                "container": o.get("container"),
                "typography_role": o.get("typography_role"),
                "render_skipped": str(o.get("id") or "") in skipped_set,
            }
            for o in (page.get("text_objects") or [])
            if isinstance(o, dict) and not o.get("joined_into") and not o.get("overlap_dropped")
        ][:25]

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Post-process audit for page_index={pi} ({page.get('width')}x{page.get('height')}).\n"
                    f"Flags: {', '.join(item.get('reasons') or [])}\n"
                    f"residue_regions: {json.dumps(item.get('residue_regions') or [], ensure_ascii=False)}\n"
                    f"render_skipped_objects: {json.dumps(item.get('render_skipped_objects') or [], ensure_ascii=False)}\n"
                    f"render_failure_regions: {json.dumps(item.get('render_failure_regions') or [], ensure_ascii=False)}\n"
                    f"detection_issues: {json.dumps(item.get('detection_issues') or [], ensure_ascii=False)}\n"
                    f"unverified_regions: {json.dumps(item.get('unverified_regions') or [], ensure_ascii=False)}\n"
                    f"deferred_regions: {json.dumps(item.get('deferred_regions') or [], ensure_ascii=False)}\n"
                    f"boxes: {json.dumps(boxes_brief, ensure_ascii=False)}\n"
                    f"text_objects: {json.dumps(objs_brief, ensure_ascii=False)}"
                ),
            }
        ]
        # Always attach an initial 3-panel compare crop on Turn 1 when page images exist.
        focus = item.get("focus_region")
        if focus is None:
            pw, ph = int(page.get("width") or 0), int(page.get("height") or 0)
            if pw > 0 and ph > 0:
                focus = {"x1": 0, "y1": 0, "x2": pw, "y2": ph}
            elif init_clean is not None:
                focus = {"x1": 0, "y1": 0, "x2": int(init_clean.shape[1]), "y2": int(init_clean.shape[0])}
        if focus is not None:
            init_crop = execute_postprocess_tool(
                chapter_id,
                "inspect_page_comparison",
                {"page_index": pi, "pad": 32},
                ai_calls_state=ai_calls_state,
            )
            if init_crop.get("ok"):
                turn1_pending = [
                    (label_txt, durl, init_crop, part_idx)
                    for label_txt, durl, part_idx in _comparison_image_parts(
                        init_crop, f"[Ảnh compare lượt 1: page={pi} crop_box={init_crop.get('crop_box')}]",
                    )
                ]
                shown_turn1, unsent_turn1 = _batch_comparison_images(turn1_pending)
                for label_txt, durl in shown_turn1:
                    user_content.append({"type": "text", "text": label_txt})
                    user_content.append({"type": "image_url", "image_url": {"url": durl}})
                if unsent_turn1:
                    user_content.append({
                        "type": "text",
                        "text": _partial_image_notice(
                            len(shown_turn1), len(turn1_pending), unsent_turn1),
                    })
                if int(init_crop.get("omitted_regions") or 0) > 0:
                    user_content.append({
                        "type": "text",
                        "text": (
                            f"[Turn 1 comparison shows {len(init_crop.get('regions') or [])} of "
                            f"{init_crop.get('total_regions')} flagged regions; omitted regions "
                            f"(inspect each with a focused inspect_page_comparison region call "
                            f"before NO_DEFECTS_VERIFIED): "
                            f"{json.dumps(init_crop.get('omitted_region_list') or [], ensure_ascii=False)}]"
                        ),
                    })

        initial_user_content = user_content
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": initial_user_content},
        ]
        finished_naturally = False
        undecided = False
        has_concrete_defects = any(r != "visual_audit" for r in (item.get("reasons") or []))
        # Repair-or-clear enforcement, one state machine: non-mutating turns
        # (inspect/unknown/text-only/failed repairs) draw on an absolute
        # per-page free budget; exhausting it forces decision turns (inspect
        # tool removed) until a repair lands, a verdict is given, the
        # decision budget ends, or forced retries run out (undecided).
        page_inspect_calls = 0
        hard_turn_cap = max_turns_per_page + DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS + 3
        if forced_next:
            messages.append({
                "role": "user",
                "content": _decision_required_text(
                    pi, item, "and a decision was already required before the interruption."),
            })
        if start_turn > 0:
            messages.append({
                "role": "user",
                "content": (
                    f"[Khôi phục sau gián đoạn: đã chạy {start_turn}/{max_turns_per_page} "
                    "lượt trước đó; chỉ sửa những lỗi vẫn còn trên ảnh compare hiện tại.]"
                ),
            })
        repairs_landed: list[str] = []
        cold_floor = 0
        page_session_id = f"postprocess:p{pi}"
        sticky_route: dict[str, Any] = {
            "lease": None,
            "key": None,
            "force_reacquire": False,
            "rotate_key": False,
        }

        def _save_active_state(clean_revision: int) -> None:
            repair_state["active_page"] = {
                "page_index": pi,
                "turns_done": total_turns,
                "decision_turns_done": decision_turns,
                "free_turns_done": free_turns,
                "forced_used": forced_used,
                "forced_next": forced_next,
                "forced_failures": forced_failures,
                "clean_revision": int(clean_revision or 0),
                "any_edit_attempted": any_edit_attempted,
                "pending_rerender": pending_rerender,
                "pi_skipped_changed": pi_skipped_changed,
            }
            save_repair_state(chapter_id, repair_state)

        while total_turns < hard_turn_cap:
            if decision_turns >= max_turns_per_page and not forced_next:
                break
            _turn = total_turns
            if cancel_check is not None and cancel_check():
                stats["status"] = "partial_stopped"
                stats["stop_reason"] = "cancelled"
                break
            if ledger is not None and not ledger.can_send("recovery"):
                stats["status"] = "partial_stopped"
                stats["stop_reason"] = "ledger_denied"
                break
            if progress_cb is not None:
                progress_cb(
                    item_idx - 1,
                    len(selected),
                    f"Rà soát hậu xử lý lát {pi + 1} ({item_idx}/{len(selected)}) · lượt {_turn + 1}/{max_turns_per_page}",
                )
            from app.ai_providers import reasoning_payload_fields

            bulk_chars = len(json.dumps(messages, ensure_ascii=False))
            if total_turns > 0 and len(messages) > 2 and bulk_chars > max(
                _POSTPROCESS_CONTEXT_CHAR_BUDGET, cold_floor
            ):
                verdict_state = "decision required" if forced_next else "inspect permitted"
                repairs_txt = ", ".join(dict.fromkeys(repairs_landed)) or "none"
                summary_txt = (
                    f"[Session restarted after context limit: page={pi}; "
                    f"Flags: {', '.join(item.get('reasons') or [])}; "
                    f"Repairs landed: {repairs_txt}; "
                    f"turns used={total_turns}, decision turns={decision_turns}/{max_turns_per_page}, "
                    f"free turns={free_turns}; verdict state: {verdict_state}. "
                    "Continue from the initial comparison above.]"
                )
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": copy.deepcopy(initial_user_content)},
                    {"role": "user", "content": summary_txt},
                ]
                stats["cache_cold_starts"] = int(stats.get("cache_cold_starts") or 0) + 1
                cold_floor = int(
                    len(json.dumps(messages, ensure_ascii=False)) * 1.1
                )

            resp = None
            turn_failed = False
            for _attempt in range(2):
                if cancel_check is not None and cancel_check():
                    stats["status"] = "partial_stopped"
                    stats["stop_reason"] = "cancelled"
                    turn_failed = True
                    break
                try:
                    turn_provider, turn_model, turn_key, lease = _audit_turn_route(
                        lane_router, provider, model, api_key,
                        cancel_check=cancel_check, probe_fn=lane_probe_fn,
                        sticky=sticky_route,
                    )
                except Exception as exc:
                    # Lane circuit open (permanent, or transient budget
                    # exhausted): record it and stop this page's audit —
                    # explicit degradation, never a silent hammer loop.
                    stats["errors"].append(f"p{pi + 1}: lane unavailable: {str(exc)[:120]}")
                    turn_failed = True
                    break
                turn_tools = POSTPROCESS_TOOL_SCHEMAS
                payload = {
                    "model": turn_model,
                    "messages": messages,
                    "tools": turn_tools,
                    "tool_choice": "auto",
                    "max_tokens": max_tokens,
                    "temperature": 0.1,
                    **reasoning_payload_fields(turn_model, stage="review", reasoning_effort="minimal", reasoning_max_tokens=128),
                }
                try:
                    raw_base = str(getattr(turn_provider, "api_base", "") or "")
                    bases = api_base_candidates(raw_base) if raw_base else []
                    base_url = (bases[0] if bases else raw_base).rstrip("/")
                    if not base_url:
                        raise RuntimeError("Provider has no api_base configured")
                    url = f"{base_url}/chat/completions"
                    headers = auth_headers(turn_provider, turn_key) if turn_provider is not None else {"Authorization": f"Bearer {turn_key}"}
                    with request_lane("recovery"):
                        if lease is None:
                            resp, _final_payload, _meta = _post_with_retry(
                                proxy_post,
                                url=url,
                                headers=headers,
                                payload=payload,
                                provider=turn_provider,
                                api_key=turn_key,
                                cancel_check=cancel_check,
                            )
                        else:
                            # Direct proxy_post is deliberate here (not
                            # _post_with_retry): each _attempt re-acquires
                            # a fresh lease above, so a retry follows
                            # swaps/fallback and feeds the breaker between
                            # attempts.  _post_with_retry would retry the
                            # stale route in place and double-count
                            # attempts.  Both branches call proxy_post
                            # with identical arguments (payload handling
                            # and rescues live inside proxy_post); the
                            # shared cancel-aware backoff below keeps
                            # their cancel latency equal.
                            # Ledger provenance: record the role (vision) and
                            # route generation of the lease this audit turn used.
                            from app.translation.request_ledger import route_context
                            from app.translation.lane_routing import VISION

                            with route_context(VISION, lease.generation):
                                resp, _final_payload, _meta = proxy_post(
                                    url=url,
                                    headers=headers,
                                    payload=payload,
                                    provider=turn_provider,
                                    api_key=turn_key,
                                    caller="ai_mode:postprocess",
                                    timeout=(15, DEFAULT_POSTPROCESS_READ_TIMEOUT_S),
                                    allow_tool_strip=False,
                                )
                            stats["audit_calls_by_model"][turn_model] = (
                                int(stats["audit_calls_by_model"].get(turn_model) or 0) + 1
                            )
                except Exception as exc:
                    kind = lane_router.record_failure(lease, exc) if lease is not None else "other"
                    status = failure_status(exc)
                    if lane_router is not None and (
                        kind in ("quota", "auth") or status == 429 or "429" in str(exc)
                    ):
                        sticky_route["force_reacquire"] = True
                        sticky_route["rotate_key"] = True
                    if lease is not None and kind in ("transient", "quota") and _attempt == 0:
                        if cancel_aware_sleep(0.8, cancel_check):
                            stats["status"] = "partial_stopped"
                            stats["stop_reason"] = "cancelled"
                            turn_failed = True
                            break
                        continue
                    stats["errors"].append(f"p{pi + 1}: {str(exc)[:140]}")
                    turn_failed = True
                    break
                if resp is not None and getattr(resp, "status_code", 0) == 200:
                    if lease is not None:
                        lane_router.record_success(lease)
                    break
                code = getattr(resp, "status_code", 0) if resp is not None else 0
                kind = (
                    lane_router.record_failure(lease, RuntimeError(f"HTTP {code}"))
                    if lease is not None else "other"
                )
                if lane_router is not None and (kind in ("quota", "auth") or code == 429):
                    sticky_route["force_reacquire"] = True
                    sticky_route["rotate_key"] = True
                if lease is not None and kind in ("transient", "quota") and _attempt == 0:
                    if cancel_aware_sleep(0.8, cancel_check):
                        stats["status"] = "partial_stopped"
                        stats["stop_reason"] = "cancelled"
                        turn_failed = True
                        break
                    continue
                err_txt = str(getattr(resp, "text", "") or "")[:180].replace("\n", " ")
                stats["errors"].append(f"p{pi + 1}: HTTP {code} {err_txt}".strip())
                turn_failed = True
                break
            if turn_failed:
                break
            try:
                data = resp.json()
                msg = (data.get("choices") or [{}])[0].get("message") or {}
            except Exception as exc:
                stats["errors"].append(f"p{pi + 1}: invalid JSON ({exc})")
                break
            usage = data.get("usage") if isinstance(data, dict) else {}
            usage = usage if isinstance(usage, dict) else {}
            prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            cached_tokens = int(
                usage.get("cached_tokens")
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or (usage.get("input_tokens_details") or {}).get("cached_tokens")
                or usage.get("prompt_cache_hit_tokens")
                or usage.get("cache_read_input_tokens")
                or usage.get("cached_content_token_count")
                or 0
            )
            epoch_event = cache_epoch_tracker.record(
                page_session_id,
                stage="postprocess",
                model=turn_model,
                lane=str(getattr(lease, "role", "vision") if lease is not None else "vision"),
                key=turn_key,
                reasoning_effort="minimal",
                tools=turn_tools,
                messages=payload.get("messages") or messages,
                cached_tokens=cached_tokens,
                prompt_tokens=prompt_tokens,
            )
            stats["cache_epochs"] = int(stats.get("cache_epochs") or 0) + 1
            divergence = epoch_event.get("divergence")
            if isinstance(divergence, dict) and divergence.get("components"):
                divs = stats.setdefault("cache_epoch_divergences", [])
                divs.append({
                    "page": pi + 1,
                    "epoch": epoch_event.get("epoch"),
                    **divergence,
                })
                if len(divs) > 50:
                    del divs[:-50]

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                content_txt = str(msg.get("content") or "")
                total_turns += 1
                if "NO_DEFECTS_VERIFIED" in content_txt or not has_concrete_defects or any_edit_attempted:
                    finished_naturally = True
                    break
                # Text-only evasion on a concrete-defect page: a non-mutating
                # turn, so it draws on the free budget like an inspect turn.
                free_turns += 1
                if forced_next or forced_used:
                    # Forced decision turn produced neither a repair nor a
                    # clear verdict: record undecided instead of looping.
                    undecided = True
                    break
                forced_used = True
                forced_next = True
                messages.append({
                    "role": "assistant",
                    "content": msg.get("content") if msg.get("content") is not None else "",
                })
                messages.append({
                    "role": "user",
                    "content": _decision_required_text(
                        pi, item, "and no repair has been attempted."),
                })
                _save_active_state(cur_clean_rev)
                continue
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") if msg.get("content") is not None else "",
                "tool_calls": tool_calls,
            }
            messages.append(assistant_msg)
            pending_labeled_images: list[tuple[str, str, dict[str, Any] | None, int]] = []
            turn_tool_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
            turn_edited_regions: list[dict[str, int]] = []
            turn_edited_names: list[str] = []
            turn_needs_rerender = False
            turn_inspect_executed = 0
            turn_decision_calls = 0
            was_forced_turn = forced_next
            forced_next = False

            for tc in tool_calls:
                fn_name = str((tc.get("function") or {}).get("name") or "")
                raw_args = (tc.get("function") or {}).get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception as exc:
                    parsed_args = None
                    result = {"ok": False, "error": "invalid_json_arguments", "message": f"Invalid JSON arguments: {exc}"}
                if fn_name == "inspect_page_comparison":
                    page_inspect_calls += 1
                    if was_forced_turn:
                        parsed_args = None
                        result = {
                            "ok": False,
                            "error": "inspect_unavailable_decision_turn",
                            "message": (
                                "This is a decision turn: inspecting is not available. "
                                "Call the matching repair tool now, or reply NO_DEFECTS_VERIFIED."
                            ),
                        }
                    elif turn_inspect_executed >= _MAX_INSPECT_CALLS_PER_TURN:
                        parsed_args = None
                        result = {
                            "ok": False,
                            "error": "inspect_budget_per_turn",
                            "message": (
                                f"At most {_MAX_INSPECT_CALLS_PER_TURN} inspect_page_comparison calls per turn. "
                                "The comparison already returned shows the flagged regions it covers with their translations "
                                "(omitted regions, if any, are listed in its result) — "
                                "call the matching repair tool now, or reply NO_DEFECTS_VERIFIED."
                            ),
                        }
                    else:
                        turn_inspect_executed += 1
                if parsed_args is not None:
                    result = execute_postprocess_tool(
                        chapter_id, fn_name, parsed_args, ai_calls_state=ai_calls_state,
                    )
                if fn_name in MUTATING_TOOL_NAMES and _mutating_call_succeeded(fn_name, result):
                    turn_decision_calls += 1
                stats["tool_calls"] += 1
                stats["tool_breakdown"][fn_name] = stats["tool_breakdown"].get(fn_name, 0) + 1
                page_tool_calls += 1
                page_tool_breakdown[fn_name] = page_tool_breakdown.get(fn_name, 0) + 1
                if result.get("reason") in {"hybrid_clean_disabled", "hybrid_clean_quota_reached"}:
                    stats["hybrid_clean_blocked"] += 1

                focus_edit = result.pop("_focus_region", None)
                crop_parts = _comparison_image_parts(
                    result, f"[inspect_page_comparison p{pi} crop_box={result.get('crop_box')}]",
                )
                result.pop("_crop_abs_path", None)
                result.pop("_crop_abs_paths", None)
                result.pop("_panel_ws", None)
                pending_labeled_images.extend(
                    (label_txt, durl, result, part_idx)
                    for label_txt, durl, part_idx in crop_parts
                )

                if fn_name == "skip_pages":
                    changed_pages = [int(x) for x in (result.get("changed_pages") or [])]
                    for cp in changed_pages:
                        if (cp + 1) not in stats["skipped_pages_updated"]:
                            stats["skipped_pages_updated"].append(cp + 1)
                        if (cp + 1) not in page_skipped_updates:
                            page_skipped_updates.append(cp + 1)
                    if pi in changed_pages:
                        any_edit_attempted = True
                        pi_skipped_changed = True
                elif fn_name in MUTATING_TOOL_NAMES and result.get("ok"):
                    any_edit_attempted = True
                    if result.get("changed", True):
                        if fn_name in {"clean_region", "preserve_region", "edit_box"}:
                            pending_rerender = True
                            turn_needs_rerender = True
                        elif fn_name == "edit_text_layout":
                            rr = result.get("render")
                            if isinstance(rr, dict) and rr.get("ok"):
                                pending_rerender = False
                                turn_needs_rerender = False
                            else:
                                pending_rerender = True
                                turn_needs_rerender = True
                        if isinstance(focus_edit, dict):
                            turn_edited_regions.append(focus_edit)
                        turn_edited_names.append(fn_name)
                        repairs_landed.append(fn_name)

                # Tool messages are appended after image batching below so
                # inspect results carry their image_parts_sent/partial
                # annotation into the JSON the model reads.
                turn_tool_results.append((tc, result))

            # Auto-rerender and attach fresh visual compare crop after mutating edits so the model sees pixel results immediately.
            cur_after_turn = (load_manifest_raw(chapter_id).get("pages") or [])[pi]
            if turn_edited_names and not cur_after_turn.get("skipped"):
                if turn_needs_rerender:
                    try:
                        _rerender_single_page(chapter_id, pi)
                        pending_rerender = False
                    except Exception as exc:
                        stats["errors"].append(f"p{pi + 1}: mid-loop rerender failed ({str(exc)[:100]})")
                verify_r = _union_regions(turn_edited_regions) or focus
                if verify_r is not None:
                    after_crop = execute_postprocess_tool(
                        chapter_id,
                        "inspect_page_comparison",
                        {"page_index": pi, "region": verify_r, "pad": 32},
                        ai_calls_state=ai_calls_state,
                    )
                    if after_crop.get("ok"):
                        pending_labeled_images.extend(
                            (label_txt, durl, after_crop, part_idx)
                            for label_txt, durl, part_idx in _comparison_image_parts(
                                after_crop,
                                f"[Sau khi chạy {', '.join(dict.fromkeys(turn_edited_names))} tại page={pi} crop_box={after_crop.get('crop_box')}]",
                            )
                        )

            shown_images, unsent_labels = _batch_comparison_images(pending_labeled_images)
            for tc_done, result_done in turn_tool_results:
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc_done.get("id") or ""),
                    "content": json.dumps(result_done, ensure_ascii=False),
                })
            if shown_images:
                img_parts: list[dict[str, Any]] = []
                for label_txt, durl in shown_images:
                    img_parts.append({"type": "text", "text": label_txt})
                    img_parts.append({"type": "image_url", "image_url": {"url": durl}})
                if unsent_labels:
                    img_parts.append({
                        "type": "text",
                        "text": _partial_image_notice(
                            len(shown_images), len(pending_labeled_images), unsent_labels),
                    })
                messages.append({"role": "user", "content": img_parts})

            # Turn accounting (one state machine): a turn where a repair
            # actually landed consumes the decision budget; every other turn
            # (inspect/unknown/failed repairs) draws on the absolute free
            # budget. Once the free budget is spent, turns stay forced until
            # a verdict, the decision budget ends, or forced retries run
            # out — a forced turn with no landed repair is re-forced once,
            # then the page ends undecided.
            total_turns += 1
            if turn_decision_calls > 0:
                decision_turns += 1
                forced_failures = 0
                if (
                    free_turns >= DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS
                    and decision_turns < max_turns_per_page
                ):
                    forced_used = True
                    forced_next = True
                    messages.append({
                        "role": "user",
                        "content": _decision_required_text(
                            pi, item, "and the inspect budget is exhausted."),
                    })
            else:
                free_turns += 1
                if was_forced_turn:
                    forced_failures += 1
                    if (
                        forced_failures <= _MAX_FORCED_DECISION_RETRIES
                        and decision_turns < max_turns_per_page
                    ):
                        forced_used = True
                        forced_next = True
                        messages.append({
                            "role": "user",
                            "content": _decision_required_text(
                                pi, item,
                                "and the previous decision turn landed no successful repair."),
                        })
                    else:
                        undecided = True
                elif free_turns >= DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS:
                    if decision_turns < max_turns_per_page:
                        forced_used = True
                        forced_next = True
                        messages.append({
                            "role": "user",
                            "content": _decision_required_text(
                                pi, item, "and the inspect budget is exhausted."),
                        })
                    else:
                        undecided = True

            _save_active_state(int(cur_after_turn.get("clean_revision") or 0))
            if undecided:
                break

        stopped_mid_page = stats["stop_reason"] in {"cancelled", "ledger_denied"}
        turn_capped = False
        if undecided and not stopped_mid_page:
            if (pi + 1) not in stats["undecided_pages"]:
                stats["undecided_pages"].append(pi + 1)
        if not finished_naturally and not undecided and not stopped_mid_page:
            # Budgets exhausted without a natural finish or a verdict.
            turn_capped = True
            if (pi + 1) not in stats["turn_capped_pages"]:
                stats["turn_capped_pages"].append(pi + 1)

        rerender_ok = True
        cur_end_page = (load_manifest_raw(chapter_id).get("pages") or [])[pi]
        if pending_rerender and not cur_end_page.get("skipped"):
            try:
                _rerender_single_page(chapter_id, pi)
            except Exception as exc:
                rerender_ok = False
                logger.warning("Post-process final rerender failed on p{}: {}", pi + 1, exc)
                stats["errors"].append(f"p{pi + 1}: final rerender failed ({str(exc)[:100]})")

        cleared_flags = _refresh_resolved_page_flags(chapter_id, pi, init_clean)
        stats["resolved_flags"] += cleared_flags

        final_page = (load_manifest_raw(chapter_id).get("pages") or [])[pi]
        final_clean = _load_page_image_safe(chapter_id, pi, final_page, "clean")
        final_rend = _load_page_image_safe(chapter_id, pi, final_page, "rendered")
        clean_diff = _image_diff_pixel_count(init_clean, final_clean)
        rend_diff = _image_diff_pixel_count(init_rend, final_rend)
        stats["clean_changed_pixels"] += max(0, clean_diff)
        stats["render_changed_pixels"] += max(0, rend_diff)

        visually_changed = (
            clean_diff > 0
            or (init_clean is None and final_clean is not None)
            or rend_diff > 0
            or (init_rend is None and final_rend is not None)
            or (bool(final_page.get("skipped")) != init_skipped)
            or pi_skipped_changed
            or cleared_flags > 0
        )
        if any_edit_attempted and rerender_ok and visually_changed:
            stats["repaired_pages"].append(pi + 1)
            outcome = "repaired"
        elif any_edit_attempted:
            stats["noop_pages"].append(pi + 1)
            outcome = "noop"
        else:
            outcome = "untouched"

        if not stopped_mid_page:
            repair_state.setdefault("completed_pages", {})[str(pi)] = {
                "outcome": outcome,
                "turn_capped": turn_capped,
                "undecided": undecided,
                "inspect_calls": page_inspect_calls,
                "decision_turns": decision_turns,
                "free_turns": free_turns,
                "clean_revision": int(final_page.get("clean_revision") or 0),
                "clean_changed_pixels": max(0, clean_diff),
                "render_changed_pixels": max(0, rend_diff),
                "resolved_flags": cleared_flags,
                "tool_calls": page_tool_calls,
                "tool_breakdown": page_tool_breakdown,
                "skipped_pages_updated": page_skipped_updates,
            }
            repair_state["active_page"] = None
            save_repair_state(chapter_id, repair_state)
            if progress_cb is not None:
                progress_cb(item_idx, len(selected), f"Xong hậu xử lý lát {pi + 1} ({item_idx}/{len(selected)})")

    if lane_router is not None:
        try:
            stats["lane"] = lane_router.snapshot()["roles"].get("vision", {})
        except Exception:
            pass
    return stats
