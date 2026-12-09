"""Unified image post-processing tools shared by AI Mode (Legacy, Contact Sheet, Waterfall)
and the interactive Agent bridge.

Provides 6 focused, strictly validated tools:
  1. inspect_region   — 1:1 crop (original | clean | rendered | 3-panel compare)
  2. clean_region     — repaint brush (standard | lama | ai [Hybrid Clean gated] | reset)
  3. preserve_region  — add/remove/clear preserve_regions or raw-restore brush
  4. edit_box         — add / resize / remove detection boxes with auto re-inpaint
  5. edit_text_layout — create / update / delete text objects (optional auto re-render)
  6. skip_pages       — mark / unmark credit/ad/cover pages as skipped
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import HTTPException

from app.config import BASE_DIR, OUTPUT_DIR, PROCESSED_DIR, RAW_DIR
from app.logging_config import logger
from app.security import contains_secret_token, validate_chapter_id, validate_managed_path

DEFAULT_POSTPROCESS_MAX_TOKENS = 33000
DEFAULT_POSTPROCESS_MAX_TURNS = 3
DEFAULT_POSTPROCESS_MAX_PAGES = 12

POSTPROCESS_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_region",
            "description": (
                "Crop a crisp 1:1 image around a target (obj_id, box_index, or {x1,y1,x2,y2}) "
                "from original, clean, rendered, or a 3-panel side-by-side 'compare' view."
            ),
            "parameters": {
                "type": "object",
                "required": ["page_index"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "obj_id": {"type": "string"},
                    "box_index": {"type": "integer"},
                    "region": {
                        "type": "object",
                        "properties": {
                            "x1": {"type": "integer"}, "y1": {"type": "integer"},
                            "x2": {"type": "integer"}, "y2": {"type": "integer"},
                        },
                    },
                    "kind": {"type": "string", "enum": ["compare", "original", "clean", "rendered"]},
                    "pad": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clean_region",
            "description": (
                "Clean/inpaint leftover text residue in rectangular regions, or revert manual clean. "
                "Modes: 'standard' (smart-fill/screentone/lama), 'lama' (force LaMa), "
                "'ai' (external Clean API — ONLY allowed when user enabled Hybrid Clean), "
                "or 'reset' (revert manual clean edits on the page)."
            ),
            "parameters": {
                "type": "object",
                "required": ["page_index", "mode"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["standard", "lama", "ai", "reset"]},
                    "regions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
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
            "description": (
                "Manage preserve_regions or restore raw pixels. "
                "action='add': lock preserve_regions, restore raw SFX/artwork, and re-inpaint adjacent boxes; "
                "action='remove': remove matching preserve_regions (e.g. a mistakenly preserved speech bubble); "
                "action='clear': clear all preserve_regions on the page; "
                "action='restore_only': restore raw pixels without locking preserve_regions."
            ),
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["add", "remove", "clear", "restore_only"]},
                    "regions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_box",
            "description": (
                "Add missed detection boxes (action='add' with region/regions), "
                "resize a box (action='resize' with box_index + region), "
                "or remove a false-positive box (action='remove' with box_index); automatically re-inpaints."
            ),
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["add", "resize", "remove"]},
                    "box_index": {"type": "integer"},
                    "region": {
                        "type": "object",
                        "properties": {
                            "x1": {"type": "integer"}, "y1": {"type": "integer"},
                            "x2": {"type": "integer"}, "y2": {"type": "integer"},
                        },
                    },
                    "regions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["x1", "y1", "x2", "y2"],
                            "properties": {
                                "x1": {"type": "integer"}, "y1": {"type": "integer"},
                                "x2": {"type": "integer"}, "y2": {"type": "integer"},
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_text_layout",
            "description": (
                "Create, update (region, shape, translation, style, font_selection_mode), or delete a text object "
                "to fix off-center text, font size, alignment, or missing bubbles. Set rerender=true to re-render immediately."
            ),
            "parameters": {
                "type": "object",
                "required": ["page_index", "action"],
                "properties": {
                    "page_index": {"type": "integer"},
                    "action": {"type": "string", "enum": ["create", "update", "delete"]},
                    "obj_id": {"type": "string"},
                    "shape": {"type": "string", "enum": ["rectangle", "ellipse"]},
                    "region": {
                        "type": "object",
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
    },
    {
        "type": "function",
        "function": {
            "name": "skip_pages",
            "description": "Mark or unmark credit/ad/cover slices as skipped.",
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


def _normalize_regions(raw_regions, single_region=None, *, max_regions: int = 40) -> list[dict[str, int]]:
    items = raw_regions
    if items is None and isinstance(single_region, dict):
        items = [single_region]
    if not isinstance(items, list) or not items:
        raise ValueError("regions must be a non-empty list of {x1, y1, x2, y2}")
    if len(items) > max_regions:
        raise ValueError(f"at most {max_regions} regions per call")
    out: list[dict[str, int]] = []
    for r in items:
        if not isinstance(r, dict):
            raise ValueError("each region must be an object {x1, y1, x2, y2}")
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"invalid empty region ({x1},{y1},{x2},{y2})")
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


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


def _resolve_target_region(page: dict, args: dict) -> dict[str, int]:
    if isinstance(args.get("region"), dict):
        return _normalize_regions(None, args["region"], max_regions=1)[0]
    obj_id = str(args.get("obj_id") or "").strip()
    if obj_id:
        for obj in page.get("text_objects") or []:
            if isinstance(obj, dict) and str(obj.get("id") or "") == obj_id and isinstance(obj.get("region"), dict):
                return _normalize_regions(None, obj["region"], max_regions=1)[0]
        raise ValueError(f"text object {obj_id!r} not found")
    if args.get("box_index") is not None:
        bi = int(args["box_index"])
        boxes = page.get("boxes") or []
        if not 0 <= bi < len(boxes) or not isinstance(boxes[bi], dict):
            raise ValueError(f"box_index {bi} out of range")
        b = boxes[bi]
        return _normalize_regions(None, {"x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"]}, max_regions=1)[0]
    raise ValueError("provide region {x1,y1,x2,y2}, obj_id, or box_index")


def _rerender_single_page(chapter_id: str, page_index: int) -> dict[str, Any]:
    from app.manifest_utils import load_manifest_raw
    from app.routers.export import _render_request_from_page
    from app.routers.render_commit import render_page

    manifest = load_manifest_raw(chapter_id)
    page = (manifest.get("pages") or [])[page_index]
    if page.get("skipped"):
        return {"skipped": True}
    res = render_page(_render_request_from_page(chapter_id, page_index, page))
    return {
        "rendered_path": _rel_path(res.get("rendered") if isinstance(res, dict) else None),
        "skipped_objects": list(res.get("skipped_objects") or []) if isinstance(res, dict) else [],
    }


def _rect_iou(a: dict, b: dict) -> float:
    try:
        ax1, ay1, ax2, ay2 = int(a["x1"]), int(a["y1"]), int(a["x2"]), int(a["y2"])
        bx1, by1, bx2, by2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
    except (KeyError, TypeError, ValueError):
        return 0.0
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = max(1, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def execute_postprocess_tool(
    chapter_id: str,
    name: str,
    args: dict[str, Any],
    *,
    ai_calls_state: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Execute one of the 6 unified post-processing tools safely and return a structured JSON dict."""
    from app.dependencies import pipeline
    from app.image_io import read_image, write_image
    from app.manifest_utils import (
        get_manifest_lock,
        invalidate_page_render,
        load_manifest_raw,
        save_manifest_raw,
    )

    if not isinstance(args, dict):
        return {"ok": False, "error": "invalid_args", "message": "Tool arguments must be a JSON object."}
    try:
        validate_chapter_id(chapter_id)
    except HTTPException as exc:
        return {"ok": False, "error": f"http_{exc.status_code}", "message": str(exc.detail)}

    if name == "skip_pages":
        raw_indices = args.get("page_indices")
        if not isinstance(raw_indices, list) or not raw_indices:
            return {"ok": False, "error": "missing_page_indices", "message": "page_indices must be a non-empty list of integers."}
        if "skipped" not in args:
            return {"ok": False, "error": "missing_skipped", "message": "skipped (boolean) is required."}
        try:
            parsed = [int(i) for i in raw_indices]
            skipped = bool(args["skipped"])
            pipeline.mark_skipped(chapter_id, parsed, skipped=skipped)
            return {"ok": True, "tool": name, "page_indices": parsed, "skipped": skipped}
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
        if name == "inspect_region":
            kind = str(args.get("kind") or "compare").strip().lower()
            if kind not in {"original", "clean", "rendered", "compare"}:
                raise ValueError("kind must be 'original', 'clean', 'rendered', or 'compare'")
            pad = max(0, min(200, int(args.get("pad") if args.get("pad") is not None else 40)))
            r = _resolve_target_region(page, args)

            def _load_im(key: str, root_dir: Path):
                p = page.get(key)
                if not isinstance(p, str) or not p.strip():
                    return None
                try:
                    mp = validate_managed_path(p, root_dir / chapter_id)
                    return read_image(mp) if mp.is_file() else None
                except HTTPException:
                    return None

            def _load_rendered():
                im = _load_im("rendered", PROCESSED_DIR)
                if im is not None:
                    return im
                cand = OUTPUT_DIR / chapter_id / f"page_{page_index:03d}.png"
                if cand.is_file():
                    return read_image(cand)
                return None

            orig = _load_im("original", RAW_DIR)
            clean = _load_im("clean", PROCESSED_DIR)
            if clean is None:
                clean = _load_im("cleaned", PROCESSED_DIR)
            rend = _load_rendered()
            ref = orig if orig is not None else (clean if clean is not None else rend)
            if ref is None:
                raise ValueError("no page images found on disk")
            h, w = ref.shape[:2]
            cx1, cy1 = max(0, r["x1"] - pad), max(0, r["y1"] - pad)
            cx2, cy2 = min(w, r["x2"] + pad), min(h, r["y2"] + pad)
            if cx2 <= cx1 or cy2 <= cy1:
                raise ValueError("crop region falls outside page bounds")

            def _crop_of(im):
                if im is None:
                    return None
                if im.shape[:2] != (h, w):
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
                return im[cy1:cy2, cx1:cx2].copy()

            if kind == "compare":
                panels = []
                for label, im in (("Original", orig), ("Clean", clean), ("Rendered", rend)):
                    c = _crop_of(im)
                    if c is None:
                        continue
                    hdr = np.full((24, c.shape[1], 3), (32, 36, 44), dtype=np.uint8)
                    cv2.putText(hdr, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
                    panels.append(np.vstack([hdr, c]))
                if not panels:
                    raise ValueError("no available images to compare")
                sep = np.full((panels[0].shape[0], 4, 3), (120, 120, 120), dtype=np.uint8)
                out_img = panels[0]
                for p_img in panels[1:]:
                    out_img = np.hstack([out_img, sep, p_img])
            else:
                src_map = {"original": orig, "clean": clean, "rendered": rend}
                out_img = _crop_of(src_map[kind])
                if out_img is None:
                    raise ValueError(f"{kind} image is not available for page {page_index}")

            crops_dir = PROCESSED_DIR / chapter_id / "_agent_crops"
            crops_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha1(f"{page_index}:{kind}:{cx1},{cy1},{cx2},{cy2}".encode()).hexdigest()[:10]
            out_path = crops_dir / f"p{page_index:03d}_{kind}_{digest}.png"
            write_image(out_path, out_img)
            return {
                "ok": True,
                "tool": name,
                "chapter_id": chapter_id,
                "page_index": page_index,
                "kind": kind,
                "crop_box": [cx1, cy1, cx2, cy2],
                "size": [int(out_img.shape[1]), int(out_img.shape[0])],
                "crop_path": _rel_path(str(out_path)),
                "_crop_abs_path": str(out_path),
            }

        if name == "clean_region":
            mode = str(args.get("mode") or "").strip().lower()
            if mode not in {"standard", "lama", "ai", "reset"}:
                raise ValueError("mode must be 'standard', 'lama', 'ai', or 'reset'")
            if mode == "reset":
                updated = pipeline.reset_manual_mask(chapter_id, page_index)
                out_page = (updated.get("pages") or [])[page_index]
                return {
                    "ok": True, "tool": name, "page_index": page_index, "mode": "reset",
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                }
            if page.get("skipped") or page.get("process_required"):
                raise ValueError("page must be active and processed before clean_region")
            regions = _normalize_regions(args.get("regions"), args.get("region"))
            if mode == "ai":
                used = int((ai_calls_state or {}).get("used", 0))
                gate = check_hybrid_clean_available(used)
                if not gate.get("ok"):
                    return {"ok": False, "tool": name, "page_index": page_index, **gate}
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
            return {
                "ok": True, "tool": name, "page_index": page_index, "mode": mode,
                "regions_count": len(regions),
                "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
            }

        if name == "preserve_region":
            action = str(args.get("action") or "").strip().lower()
            if action not in {"add", "remove", "clear", "restore_only"}:
                raise ValueError("action must be 'add', 'remove', 'clear', or 'restore_only'")
            if page.get("skipped") or page.get("process_required"):
                raise ValueError("page must be active and processed before preserve_region")
            if action == "add":
                regions = _normalize_regions(args.get("regions"), args.get("region"))
                updated = pipeline.preserve_and_reinpaint(chapter_id, page_index, regions)
                out_page = (updated.get("pages") or [])[page_index]
                return {
                    "ok": True, "tool": name, "page_index": page_index, "action": "add",
                    "regions_count": len(regions),
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                }
            if action == "restore_only":
                regions = _normalize_regions(args.get("regions"), args.get("region"))
                img_path = validate_managed_path(page["original"], RAW_DIR / chapter_id)
                image = read_image(img_path)
                mask = _regions_to_mask(image.shape, regions)
                updated = pipeline.restore_mask(chapter_id, page_index, mask)
                out_page = (updated.get("pages") or [])[page_index]
                return {
                    "ok": True, "tool": name, "page_index": page_index, "action": "restore_only",
                    "regions_count": len(regions),
                    "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
                }
            # action == "remove" or "clear"
            targets = _normalize_regions(args.get("regions"), args.get("region")) if action == "remove" else []
            removed_count = 0
            with get_manifest_lock(chapter_id):
                cur = load_manifest_raw(chapter_id)
                pg = cur["pages"][page_index]
                existing = list(pg.get("preserve_regions") or [])
                if action == "clear":
                    removed_count = len(existing)
                    pg["preserve_regions"] = []
                else:
                    kept = []
                    for reg in existing:
                        if isinstance(reg, dict) and any(_rect_iou(reg, t) >= 0.35 for t in targets):
                            removed_count += 1
                        else:
                            kept.append(reg)
                    pg["preserve_regions"] = kept
                invalidate_page_render(cur, page_index)
                save_manifest_raw(chapter_id, cur)
            return {
                "ok": True, "tool": name, "page_index": page_index, "action": action,
                "removed_count": removed_count,
            }

        if name == "edit_box":
            action = str(args.get("action") or "").strip().lower()
            if action == "update":
                action = "resize"
            if action not in {"add", "resize", "remove"}:
                raise ValueError("action must be 'add', 'resize', or 'remove'")
            if action == "add":
                regions = _normalize_regions(args.get("regions"), args.get("region"))
                rects = [(r["x1"], r["y1"], r["x2"], r["y2"]) for r in regions]
                updated = pipeline.add_manual_boxes(chapter_id, page_index, rects)
            elif action == "resize":
                if args.get("box_index") is None:
                    raise ValueError("box_index is required for action='resize'")
                r = _normalize_regions(args.get("regions"), args.get("region"), max_regions=1)[0]
                updated = pipeline.update_box(chapter_id, page_index, int(args["box_index"]), r["x1"], r["y1"], r["x2"], r["y2"])
            else:
                if args.get("box_index") is None:
                    raise ValueError("box_index is required for action='remove'")
                updated = pipeline.remove_box(chapter_id, page_index, int(args["box_index"]))
            out_page = (updated.get("pages") or [])[page_index]
            return {
                "ok": True, "tool": name, "page_index": page_index, "action": action,
                "boxes_total": len(out_page.get("boxes") or []),
                "cleaned_path": _rel_path(out_page.get("clean") or out_page.get("cleaned")),
            }

        if name == "edit_text_layout":
            action = str(args.get("action") or "").strip().lower()
            if action not in {"create", "update", "delete"}:
                raise ValueError("action must be 'create', 'update', or 'delete'")
            translation = args.get("translation")
            if translation is not None and contains_secret_token(str(translation)):
                raise ValueError("translation must not contain API keys or credentials")
            rerender = bool(args.get("rerender", False))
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
                    changes["style"] = args["style"]
                if changes and obj_id:
                    pipeline.update_text_object(chapter_id, page_index, obj_id, changes)
                res: dict[str, Any] = {"ok": True, "tool": name, "page_index": page_index, "action": "create", "id": obj_id}
                if rerender:
                    res["render"] = _rerender_single_page(chapter_id, page_index)
                return res
            obj_id = str(args.get("obj_id") or args.get("id") or "").strip()
            if not obj_id:
                raise ValueError("obj_id is required for action='update' or 'delete'")
            if action == "delete":
                pipeline.delete_text_object(chapter_id, page_index, obj_id)
                res = {"ok": True, "tool": name, "page_index": page_index, "action": "delete", "id": obj_id}
                if rerender:
                    res["render"] = _rerender_single_page(chapter_id, page_index)
                return res
            changes = {}
            if isinstance(args.get("region"), dict):
                changes["region"] = _normalize_regions(None, args["region"], max_regions=1)[0]
            if args.get("shape") is not None:
                changes["shape"] = str(args["shape"]).strip().lower()
            if translation is not None:
                changes["translation"] = str(translation)
            if isinstance(args.get("style"), dict):
                changes["style"] = args["style"]
            if args.get("font_selection_mode") is not None:
                changes["font_selection_mode"] = str(args["font_selection_mode"]).strip().lower()
            if not changes:
                raise ValueError("provide at least one of region, shape, translation, style, or font_selection_mode")
            pipeline.update_text_object(chapter_id, page_index, obj_id, changes)
            res = {"ok": True, "tool": name, "page_index": page_index, "action": "update", "id": obj_id}
            if rerender:
                res["render"] = _rerender_single_page(chapter_id, page_index)
            return res

        return {"ok": False, "error": "unknown_tool", "message": f"Unknown post-processing tool: {name!r}"}
    except HTTPException as exc:
        return {"ok": False, "error": f"http_{exc.status_code}", "message": str(exc.detail)}
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return {"ok": False, "error": "tool_error", "message": str(exc)}


def _file_to_data_url(path: Path, max_dim: int = 960) -> str | None:
    if not path.is_file():
        return None
    im = cv2.imread(str(path))
    if im is None:
        return None
    h, w = im.shape[:2]
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _flagged_repair_pages(manifest: dict) -> list[dict[str, Any]]:
    """Collect active pages with concrete, non-preserved mechanical defect signals (0 AI tokens)."""
    flagged: list[dict[str, Any]] = []
    for idx, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict) or page.get("skipped") or page.get("process_required"):
            continue
        preserves = [p for p in (page.get("preserve_regions") or []) if isinstance(p, dict)]
        reasons: list[str] = []
        residue = [
            r for r in (page.get("residue_regions") or [])
            if isinstance(r, dict) and not any(_rect_iou(r, p) >= 0.25 for p in preserves)
        ]
        skipped_objs = list(page.get("render_skipped_objects") or [])
        if residue:
            reasons.append(f"residue_regions={len(residue)}")
        if skipped_objs:
            reasons.append(f"render_skipped_objects={len(skipped_objs)}")
        if page.get("detection_issues"):
            reasons.append(f"detection_issues={len(page.get('detection_issues') or [])}")
        if not reasons:
            continue
        focus_region = None
        if residue:
            xs1 = [int(r["x1"]) for r in residue if "x1" in r]
            ys1 = [int(r["y1"]) for r in residue if "y1" in r]
            xs2 = [int(r["x2"]) for r in residue if "x2" in r]
            ys2 = [int(r["y2"]) for r in residue if "y2" in r]
            if xs1 and ys1 and xs2 and ys2:
                focus_region = {"x1": min(xs1), "y1": min(ys1), "x2": max(xs2), "y2": max(ys2)}
        elif skipped_objs:
            for obj in page.get("text_objects") or []:
                if isinstance(obj, dict) and str(obj.get("id")) in skipped_objs and isinstance(obj.get("region"), dict):
                    focus_region = dict(obj["region"])
                    break
        flagged.append({
            "page_index": idx,
            "reasons": reasons,
            "residue_regions": residue[:10],
            "render_skipped_objects": skipped_objs[:10],
            "focus_region": focus_region,
        })
    return flagged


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
) -> dict[str, Any]:
    """Run the shared AI Mode post-processing tool loop across Legacy, Contact Sheet, and Waterfall."""
    from app.ai_providers import api_base_candidates, auth_headers
    from app.api_proxy import proxy_post
    from app.manifest_utils import load_manifest_raw
    from app.translation.request_ledger import request_lane

    stats: dict[str, Any] = {
        "flagged_pages": len(flagged_pages),
        "repaired_pages": [],
        "tool_calls": 0,
        "hybrid_clean_blocked": 0,
        "errors": [],
    }
    if not flagged_pages:
        return stats

    ai_calls_state = {"used": 0}
    sys_prompt = (
        "Bạn là Manga Post-Processing Agent của AI Mode. "
        "Chỉ dùng các tool được cung cấp để sửa đúng các lỗi cặn clean, SFX xóa lố, sót box, hoặc lệch bố cục chữ. "
        "Ảnh so sánh Original | Clean | Rendered đã được đính kèm sẵn ở lượt đầu nếu có; chỉ gọi inspect_region khi cần soi vùng khác hoặc kiểm chứng sau sửa. "
        "Nếu gọi clean_region(mode='ai') bị báo hybrid_clean_disabled hoặc hybrid_clean_quota_reached, hãy chuyển ngay sang mode='lama' hoặc 'standard'. "
        "Khi sửa xong, đặt rerender=true ở edit_text_layout (nếu chỉnh chữ) và dừng gọn."
    )

    for item in flagged_pages[:max_pages]:
        if cancel_check is not None and cancel_check():
            break
        pi = int(item["page_index"])
        if ledger is not None and not ledger.can_send("recovery"):
            break

        manifest = load_manifest_raw(chapter_id)
        page = (manifest.get("pages") or [])[pi]
        boxes_brief = [
            {"index": i, "x1": b.get("x1"), "y1": b.get("y1"), "x2": b.get("x2"), "y2": b.get("y2")}
            for i, b in enumerate(page.get("boxes") or [])
            if isinstance(b, dict) and not b.get("removed") and not b.get("overlap_context_only")
        ][:25]
        objs_brief = [
            {"id": str(o.get("id") or ""), "region": o.get("region"), "translation": str(o.get("translation") or "")[:60]}
            for o in (page.get("text_objects") or [])
            if isinstance(o, dict) and not o.get("joined_into") and not o.get("overlap_dropped")
        ][:25]

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Sửa hậu xử lý cho page_index={pi} ({page.get('width')}x{page.get('height')}).\n"
                    f"Lý do cắm cờ: {', '.join(item.get('reasons') or [])}\n"
                    f"residue_regions: {json.dumps(item.get('residue_regions') or [], ensure_ascii=False)}\n"
                    f"render_skipped_objects: {json.dumps(item.get('render_skipped_objects') or [], ensure_ascii=False)}\n"
                    f"boxes: {json.dumps(boxes_brief, ensure_ascii=False)}\n"
                    f"text_objects: {json.dumps(objs_brief, ensure_ascii=False)}"
                ),
            }
        ]
        # Attach initial 3-panel compare crop on Turn 1 so the model sees the issue immediately.
        if item.get("focus_region"):
            init_crop = execute_postprocess_tool(
                chapter_id,
                "inspect_region",
                {"page_index": pi, "region": item["focus_region"], "kind": "compare", "pad": 48},
                ai_calls_state=ai_calls_state,
            )
            if init_crop.get("ok") and init_crop.get("_crop_abs_path"):
                durl = _file_to_data_url(Path(init_crop["_crop_abs_path"]))
                if durl:
                    user_content.append({"type": "image_url", "image_url": {"url": durl}})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        page_touched = False

        for _turn in range(max_turns_per_page):
            if cancel_check is not None and cancel_check():
                break
            if ledger is not None and not ledger.can_send("recovery"):
                break
            payload = {
                "model": model,
                "messages": messages,
                "tools": POSTPROCESS_TOOL_SCHEMAS,
                "tool_choice": "auto",
                "max_tokens": max_tokens,
                "temperature": 0.1,
            }
            try:
                raw_base = str(getattr(provider, "api_base", "") or "")
                bases = api_base_candidates(raw_base) if raw_base else []
                base_url = (bases[0] if bases else raw_base).rstrip("/")
                if not base_url:
                    raise RuntimeError("Provider has no api_base configured")
                url = f"{base_url}/chat/completions"
                headers = auth_headers(provider, api_key) if provider is not None else {"Authorization": f"Bearer {api_key}"}
                with request_lane("recovery"):
                    resp, _final_payload, _meta = proxy_post(
                        url=url,
                        headers=headers,
                        payload=payload,
                        provider=provider,
                        api_key=api_key,
                        caller="ai_mode:postprocess",
                        timeout=(15, 180),
                        allow_tool_strip=False,
                    )
            except Exception as exc:
                stats["errors"].append(f"p{pi + 1}: {str(exc)[:140]}")
                break
            if resp is None or getattr(resp, "status_code", 0) != 200:
                code = getattr(resp, "status_code", 0) if resp is not None else 0
                stats["errors"].append(f"p{pi + 1}: HTTP {code}")
                break
            try:
                data = resp.json()
                msg = (data.get("choices") or [{}])[0].get("message") or {}
            except Exception as exc:
                stats["errors"].append(f"p{pi + 1}: invalid JSON ({exc})")
                break

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break
            messages.append(msg)
            pending_images: list[str] = []

            for tc in tool_calls:
                fn_name = str((tc.get("function") or {}).get("name") or "")
                raw_args = (tc.get("function") or {}).get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception as exc:
                    parsed_args = None
                    result = {"ok": False, "error": "invalid_json_arguments", "message": f"Invalid JSON arguments: {exc}"}
                if parsed_args is not None:
                    result = execute_postprocess_tool(
                        chapter_id, fn_name, parsed_args, ai_calls_state=ai_calls_state,
                    )
                stats["tool_calls"] += 1
                if result.get("reason") in {"hybrid_clean_disabled", "hybrid_clean_quota_reached"}:
                    stats["hybrid_clean_blocked"] += 1
                if result.get("ok") and fn_name != "inspect_region":
                    page_touched = True
                abs_crop = result.pop("_crop_abs_path", None)
                if abs_crop:
                    durl = _file_to_data_url(Path(abs_crop))
                    if durl:
                        pending_images.append(durl)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or ""),
                    "content": json.dumps(result, ensure_ascii=False),
                })

            if pending_images:
                img_parts: list[dict[str, Any]] = [{"type": "text", "text": "Ảnh crop từ inspect_region:"}]
                for durl in pending_images[:3]:
                    img_parts.append({"type": "image_url", "image_url": {"url": durl}})
                messages.append({"role": "user", "content": img_parts})

        if page_touched:
            try:
                _rerender_single_page(chapter_id, pi)
            except Exception as exc:
                logger.warning("Post-process final rerender failed on p{}: {}", pi + 1, exc)
            stats["repaired_pages"].append(pi + 1)

    return stats
