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
from app.security import contains_secret_token, validate_chapter_id, validate_managed_path

from app.ai_mode.postprocess_schemas import (  # noqa: E402,F401  (re-exported)
    POSTPROCESS_TOOL_DOCS,
    POSTPROCESS_TOOL_SCHEMAS,
    _region_schema,
    close_object_schemas,
)
from app.ai_mode.postprocess_audit_routing import (  # noqa: E402,F401  (re-exported)
    _audit_turn_route,
    _post_with_retry,
)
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
# A forced decision turn that lands no successful repair is re-forced this
# many times (the model sees the failure and can correct its call); after
# that the page ends undecided instead of looping.
_MAX_FORCED_DECISION_RETRIES = 1
# The multi-part image batch cap (_MAX_IMAGES_PER_TURN) and batching policy
# live in postprocess_compare with the comparison builder.
_MAX_KEEP_VERIFY_IMAGE_TURNS = 2
_MAX_INSPECT_CALLS_PER_TURN = 2
# Night6 #8: the turn budget counts turns, not looks â€” 2 free turns x 2
# calls + the uncounted Turn-1 composite = 5 looks before a forced
# decision, and mixed inspect+repair turns never drew on the free budget
# at all (census 2026-12-21: visual_audit-only pages 3.67 looks/page vs
# 2.33 concrete). Non-concrete (visual_audit-only) pages cap EXECUTED
# model inspects per page at this many; reaching it forces a decision
# turn next. Concrete-defect pages keep the turn budget unchanged. The
# Turn-1 composite is not a model inspect and does not count.
_MAX_EXECUTED_INSPECT_CALLS_NONCONCRETE_PAGE = 2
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


_STYLE_ALIAS_MAP = {
    "font_size": "fontSize",
    "stroke_width": "strokeWidth",
    "stroke_color": "strokeColor",
    "bg_color": "bgColor",
    "corner_radius": "cornerRadius",
    "horizontal_align": "horizontalAlign",
    "vertical_align": "verticalAlign",
}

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
                "NgÆ°á»i dÃ¹ng Ä‘ang táº¯t Hybrid Clean (enabled/hybrid_auto=False). "
                "KhÃ´ng thá»ƒ dÃ¹ng clean_region(mode='ai'); hÃ£y chuyá»ƒn sang mode='lama' hoáº·c mode='standard'."
            ),
        }
    if max_calls > 0 and ai_calls_used >= max_calls:
        return {
            "ok": False,
            "reason": "hybrid_clean_quota_reached",
            "used": ai_calls_used,
            "limit": max_calls,
            "message": (
                f"ÄÃ£ dÃ¹ng háº¿t tráº§n Hybrid Clean API cá»§a chapter ({ai_calls_used}/{max_calls}). "
                "HÃ£y dÃ¹ng mode='lama' hoáº·c mode='standard' thay tháº¿."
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
                    "Reply NO_DEFECTS_VERIFIED only after every region â€” shown and omitted â€” "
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

            # "clear" touches preserve_regions only; boxes are removed
            # solely under action == "remove".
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

