"""Manifest schema normalization and stable detector box ID assignment."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from pathlib import Path
from PIL import Image

from app.config import PROCESSED_DIR
from app.inpaint.mask_geometry import reconcile_detector_geometry_override
from app.ocr.identity import (
    OCR_CACHE_FIELDS,
    clear_ocr_cache,
    geometry_signature,
    ocr_crop_signature,
)
from app.parameters import DETECTOR_STABLE_ID_IOU_MIN

MANIFEST_SCHEMA_VERSION = 4


def new_box_id() -> str:
    return f"box_{uuid.uuid4().hex[:16]}"


def _legacy_box_id(chapter_id: str, page_index: int, box_index: int, box: dict) -> str:
    fingerprint = {
        "chapter_id": chapter_id,
        "page_index": page_index,
        "box_index": box_index,
        "x1": box.get("x1"), "y1": box.get("y1"),
        "x2": box.get("x2"), "y2": box.get("y2"),
        "manual": bool(box.get("manual", False)),
    }
    raw = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"box_{hashlib.sha256(raw).hexdigest()[:16]}"


def _try_image_dimensions(path_value: str | None) -> tuple[int, int] | None:
    if not path_value:
        return None
    try:
        with Image.open(Path(path_value)) as image:
            w, h = image.size
        if w > 0 and h > 0:
            return int(w), int(h)
    except (OSError, ValueError):
        return None
    return None


def _try_file_revision(path_value: str | None) -> tuple[int, int, int] | None:
    if not path_value:
        return None
    try:
        st = Path(path_value).stat()
        return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))
    except OSError:
        return None


def _normalize_box_ocr_cache(
    box: dict,
    *,
    source_revision: int,
    original_revision: tuple[int, int, int] | None,
) -> bool:
    if not any(key in box for key in OCR_CACHE_FIELDS):
        return False
    if box.get("ocr_source") == "manual":
        return False
    valid = box.get("ocr_source") == "machine" and original_revision is not None
    if valid:
        try:
            cached_source = int(box.get("ocr_source_revision"))
            cached_file = tuple(int(value) for value in box.get("ocr_file_revision", ()))
            cached_geometry = tuple(int(value) for value in box.get("ocr_geometry", ()))
        except (TypeError, ValueError):
            valid = False
        else:
            valid = (
                bool(box.get("ocr_engine"))
                and cached_source == int(source_revision)
                and cached_file == original_revision
                and cached_geometry == geometry_signature(box)
                and box.get("ocr_crop_signature") == ocr_crop_signature(box)
            )
    if valid:
        return False
    clear_ocr_cache(box)
    return True


def normalize_manifest_schema(manifest: dict) -> bool:
    changed = False
    if int(manifest.get("schema_version") or 0) < MANIFEST_SCHEMA_VERSION:
        manifest["schema_version"] = MANIFEST_SCHEMA_VERSION
        changed = True

    chapter_id = str(manifest.get("chapter_id") or "")
    for page_index, page in enumerate(manifest.get("pages", [])):
        if not isinstance(page, dict):
            continue

        legacy_regions = page.pop("excluded_regions", None)
        preserve_regions = page.get("preserve_regions")
        if not isinstance(preserve_regions, list):
            page["preserve_regions"] = (
                copy.deepcopy(legacy_regions) if isinstance(legacy_regions, list) else []
            )
            changed = True
        elif isinstance(legacy_regions, list) and legacy_regions and not preserve_regions:
            page["preserve_regions"] = copy.deepcopy(legacy_regions)
            changed = True
        elif legacy_regions is not None:
            changed = True
        if page.get("process_required") is None:
            page["process_required"] = bool(not page.get("skipped") and not page.get("clean"))
            changed = True

        if page.get("width") is None or page.get("height") is None:
            dims = _try_image_dimensions(page.get("original"))
            if dims is not None:
                page["width"], page["height"] = dims
                changed = True

        if page.get("skipped") and page.get("clean") == page.get("original"):
            page["clean"] = None
            changed = True

        revision_defaults = {
            "source_revision": 1,
            "process_revision": 1 if (page.get("clean") or page.get("boxes")) else 0,
            "clean_revision": 1 if page.get("clean") else 0,
            "render_revision": 1 if page.get("rendered") else 0,
        }
        for key, default in revision_defaults.items():
            if page.get(key) is None:
                page[key] = default
                changed = True
        if page.get("artifact_generation") is None:
            page["artifact_generation"] = 0
            changed = True

        source_revision = int(page.get("source_revision") or 0)
        boxes = page.get("boxes") or []
        has_ocr_cache = any(
            isinstance(box, dict) and any(key in box for key in OCR_CACHE_FIELDS)
            for box in boxes
        )
        original_revision = (
            _try_file_revision(page.get("original")) if has_ocr_cache else None
        )
        for box_index, box in enumerate(boxes):
            if not isinstance(box, dict):
                continue
            if not box.get("id"):
                box["id"] = _legacy_box_id(chapter_id, page_index, box_index, box)
                changed = True
            expected_origin = "manual" if box.get("manual") else "detector"
            if box.get("origin") not in ("manual", "detector"):
                box["origin"] = expected_origin
                changed = True
            if _normalize_box_ocr_cache(
                box,
                source_revision=source_revision,
                original_revision=original_revision,
            ):
                changed = True

        box_ids = [b.get("id") if isinstance(b, dict) else None for b in boxes]
        for obj in page.get("text_objects") or []:
            if not isinstance(obj, dict):
                continue
            refs = obj.get("source_boxes")
            if not isinstance(refs, list):
                continue
            migrated: list[str] = []
            for ref in refs:
                if isinstance(ref, int):
                    if 0 <= ref < len(box_ids) and box_ids[ref]:
                        migrated.append(str(box_ids[ref]))
                elif isinstance(ref, str) and ref:
                    migrated.append(ref)
            if refs != migrated:
                obj["source_boxes"] = migrated
                changed = True
    return changed


def bump_page_revision(page: dict, field: str) -> int:
    if field not in {"source_revision", "process_revision", "clean_revision", "render_revision"}:
        raise ValueError(f"Unsupported page revision field: {field}")
    try:
        current = int(page.get(field) or 0)
    except (TypeError, ValueError):
        current = 0
    page[field] = current + 1
    return page[field]


def _box_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = (float(a.get(k, 0)) for k in ("x1", "y1", "x2", "y2"))
    bx1, by1, bx2, by2 = (float(b.get(k, 0)) for k in ("x1", "y1", "x2", "y2"))
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def assign_stable_detector_box_ids(
    new_boxes: list[dict],
    existing_boxes: list[dict],
    min_iou: float = DETECTOR_STABLE_ID_IOU_MIN,
) -> list[dict]:
    candidates = [
        b for b in existing_boxes
        if isinstance(b, dict) and b.get("origin", "manual" if b.get("manual") else "detector") == "detector" and b.get("id")
    ]
    used: set[str] = set()
    for box in new_boxes:
        box["origin"] = "detector"
        if box.get("id"):
            used.add(str(box["id"]))
            continue
        # A split display cluster's enclosed dialogue piece inherits the
        # merged parent's identity (its own rect barely overlaps the parent).
        split_parent = box.get("_split_parent") if box.get("_split_primary") else None
        match_box = box
        if isinstance(split_parent, (list, tuple)) and len(split_parent) == 4:
            match_box = dict(zip(("x1", "y1", "x2", "y2"), split_parent))
        best = None
        best_iou = min_iou
        for old in candidates:
            old_id = str(old.get("id"))
            if old_id in used:
                continue
            match_geometry = old.get("detector_anchor") if isinstance(old.get("detector_anchor"), dict) else old
            score = _box_iou(match_box, match_geometry)
            if old.get("removed") and (old.get("screened_art") or score < 0.90):
                continue
            if score >= best_iou:
                best_iou = score
                best = old
        if best is not None:
            box["id"] = str(best["id"])
            reconcile_detector_geometry_override(box, best)
            used.add(str(best["id"]))
        else:
            box["id"] = new_box_id()
            used.add(str(box["id"]))
    return new_boxes

