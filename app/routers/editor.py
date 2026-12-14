import copy
import json
import threading
import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, field_validator
import app.config as _app_config
from app.config import BASE_DIR
from app.dependencies import pipeline
from app.inpaint.api_inpaint import (
    list_configured_image_providers,
    load_inpaint_settings,
    save_inpaint_settings,
)
from app.logging_config import logger
from app.manifest_utils import atomic_replace, get_manifest_lock, get_page_lock, invalidate_page_render, load_manifest_raw, save_manifest_raw, urlify_manifest
from app.image_io import read_image
from app.schemas import (
    AddBoxRequest,
    BulkUpdateTextObjectsRequest,
    CreateTextObjectRequest,
    DeleteTextObjectRequest,
    FinalReviewPageRequest,
    RemoveBoxRequest,
    RepaintRegionsRequest,
    ResetManualMaskRequest,
    ReviewDispositionRequest,
    ScriptReviewRequest,
    SaveDraftRequest,
    StylePresetsRequest,
    UpdateBoxRequest,
    UpdateTextObjectRequest,
)
from app.security import MAX_IMAGE_PIXELS, MAX_REQUEST_BYTES, validate_chapter_id, validate_managed_path
from app.upload_utils import read_upload_limited
from app.text_objects import ensure_page_text_objects, invalidate_stale_machine_translation
from app.editorial_gate import (
    apply_final_review,
    apply_review_disposition,
    apply_script_review,
)

router = APIRouter(prefix="/api", tags=["editor"])

STYLE_PRESETS_PATH = BASE_DIR / "data" / "style_presets.json"
_style_presets_lock = threading.Lock()


def _decode_repaint_mask_payload(mask_bytes: bytes) -> np.ndarray:
    if not mask_bytes:
        raise ValueError("Empty mask payload")
    encoded = np.frombuffer(mask_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("Invalid repaint mask image: failed to decode")
    if decoded.dtype != np.uint8:
        raise ValueError("Repaint mask must be an 8-bit image")
    height, width = decoded.shape[:2]
    if height <= 0 or width <= 0 or height * width > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Repaint mask dimensions {width}x{height} exceed the decoded pixel limit"
        )
    if decoded.ndim == 2:
        mask_array = decoded
    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        mask_array = decoded[:, :, 3]
    elif decoded.ndim == 3 and decoded.shape[2] == 3:
        mask_array = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Repaint mask must be 8-bit grayscale, BGR, or BGRA")
    if not np.any(mask_array > 0):
        raise ValueError("Repaint mask is empty")
    return np.ascontiguousarray(mask_array)


def _regions_to_repaint_mask(image_shape: tuple[int, ...], regions) -> np.ndarray:
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        item = region.model_dump() if hasattr(region, "model_dump") else dict(region)
        x1, y1, x2, y2 = (int(item[k]) for k in ("x1", "y1", "x2", "y2"))
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
            raise ValueError(f"Repaint region ({x1},{y1})-({x2},{y2}) exceeds page dimensions ({width}x{height})")
        mask[y1:y2, x1:x2] = 255
    if not np.any(mask):
        raise ValueError("Repaint regions produced an empty mask")
    return mask


def _reconcile_translation_after_ocr_edit(
    req: UpdateTextObjectRequest,
    *,
    chapter_id: str | None = None,
) -> dict:
    cid = chapter_id or req.chapter_id
    expected_source = str(req.ocr_text or "")
    with get_manifest_lock(cid):
        manifest = load_manifest_raw(cid)
        pages = manifest.get("pages", [])
        if req.page_index < 0 or req.page_index >= len(pages):
            return manifest
        page = pages[req.page_index]
        obj = next(
            (
                item
                for item in (page.get("text_objects") or [])
                if isinstance(item, dict) and str(item.get("id")) == str(req.id)
            ),
            None,
        )
        if obj is None or str(obj.get("ocr_text") or "") != expected_source:
            return manifest
        if invalidate_stale_machine_translation(obj, expected_source):
            invalidate_page_render(manifest, req.page_index)
            save_manifest_raw(cid, manifest)
            pipeline._sync_output_dir(cid, manifest, [req.page_index])
        return manifest


@router.post("/add_box")
def add_box(req: AddBoxRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    manifest_raw = load_manifest_raw(req.chapter_id)
    pages = manifest_raw.get("pages", [])
    if req.page_index < 0 or req.page_index >= len(pages):
        raise HTTPException(400, f"Invalid page_index: {req.page_index}")
    if req.x2 <= req.x1 or req.y2 <= req.y1:
        raise HTTPException(400, "Invalid box coordinates: x1 must be < x2 and y1 must be < y2")
    if req.x2 - req.x1 < 10 or req.y2 - req.y1 < 10:
        raise HTTPException(400, "Invalid box dimensions: width and height must be at least 10px")

    img_path = validate_managed_path(pages[req.page_index]["original"], _app_config.RAW_DIR / req.chapter_id)
    if not img_path.is_file():
        raise HTTPException(404, f"Original page image not found: page_{req.page_index:03d}")
    try:
        image = read_image(img_path)
        h, w = image.shape[:2]
        if req.x1 < 0 or req.y1 < 0 or req.x2 > w or req.y2 > h:
            raise HTTPException(400, f"Box coordinates ({req.x1},{req.y1})-({req.x2},{req.y2}) exceed image dimensions ({w}x{h})")
    except HTTPException:
        raise
    except Exception as exc:
        logger.opt(exception=True).error("Chapter {} page {} operation 'add_box' cannot read image: {}", req.chapter_id, req.page_index, exc)
        raise HTTPException(500, f"Cannot read page image: {exc}") from exc

    try:
        manifest = pipeline.add_manual_box(req.chapter_id, req.page_index, req.x1, req.y1, req.x2, req.y2)
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.error("Chapter {} page {} operation 'add_box' invalid value: {}", req.chapter_id, req.page_index, exc)
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.opt(exception=True).error("Chapter {} page {} operation 'add_box' failed: {}", req.chapter_id, req.page_index, exc)
        raise HTTPException(500, f"Add box failed: {exc}") from exc


@router.post("/update_box")
def update_box(req: UpdateBoxRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    manifest_raw = load_manifest_raw(req.chapter_id)
    pages = manifest_raw.get("pages", [])
    if req.page_index < 0 or req.page_index >= len(pages):
        raise HTTPException(400, f"Invalid page_index: {req.page_index}")
    boxes = pages[req.page_index].get("boxes", [])
    if req.box_index < 0 or req.box_index >= len(boxes):
        raise HTTPException(400, f"Invalid box_index: {req.box_index}")
    if req.x2 <= req.x1 or req.y2 <= req.y1:
        raise HTTPException(400, "Invalid box coordinates: x1 must be < x2 and y1 must be < y2")
    if req.x2 - req.x1 < 10 or req.y2 - req.y1 < 10:
        raise HTTPException(400, "Invalid box dimensions: width and height must be at least 10px")

    img_path = validate_managed_path(pages[req.page_index]["original"], _app_config.RAW_DIR / req.chapter_id)
    if not img_path.is_file():
        raise HTTPException(404, f"Original page image not found: page_{req.page_index:03d}")
    try:
        image = read_image(img_path)
        h, w = image.shape[:2]
        if req.x1 < 0 or req.y1 < 0 or req.x2 > w or req.y2 > h:
            raise HTTPException(400, f"Box coordinates ({req.x1},{req.y1})-({req.x2},{req.y2}) exceed image dimensions ({w}x{h})")
    except HTTPException:
        raise
    except Exception as exc:
        logger.opt(exception=True).error("Chapter {} page {} box {} operation 'update_box' cannot read image: {}", req.chapter_id, req.page_index, req.box_index, exc)
        raise HTTPException(500, f"Cannot read page image: {exc}") from exc

    try:
        manifest = pipeline.update_box(
            req.chapter_id, req.page_index, req.box_index, req.x1, req.y1, req.x2, req.y2
        )
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.error("Chapter {} page {} box {} operation 'update_box' invalid value: {}", req.chapter_id, req.page_index, req.box_index, exc)
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.opt(exception=True).error("Chapter {} page {} box {} operation 'update_box' failed: {}", req.chapter_id, req.page_index, req.box_index, exc)
        raise HTTPException(500, f"Update box failed: {exc}") from exc


@router.post("/remove_box")
def remove_box(req: RemoveBoxRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    manifest_raw = load_manifest_raw(req.chapter_id)
    pages = manifest_raw.get("pages", [])
    if req.page_index < 0 or req.page_index >= len(pages):
        raise HTTPException(400, f"Invalid page_index: {req.page_index}")
    boxes = pages[req.page_index].get("boxes", [])
    if req.box_index < 0 or req.box_index >= len(boxes):
        raise HTTPException(400, f"Invalid box_index: {req.box_index}")

    try:
        manifest = pipeline.remove_box(req.chapter_id, req.page_index, req.box_index)
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.error("Chapter {} page {} box {} operation 'remove_box' invalid value: {}", req.chapter_id, req.page_index, req.box_index, exc)
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.opt(exception=True).error("Chapter {} page {} box {} operation 'remove_box' failed: {}", req.chapter_id, req.page_index, req.box_index, exc)
        raise HTTPException(500, f"Remove box failed: {exc}") from exc


@router.post("/review/script")
def set_script_review(req: ScriptReviewRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        with get_page_lock(req.chapter_id, req.page_index), get_manifest_lock(req.chapter_id):
            manifest = load_manifest_raw(req.chapter_id)
            pages = manifest.get("pages", [])
            if req.page_index < 0 or req.page_index >= len(pages):
                raise HTTPException(400, f"Invalid page_index: {req.page_index}")
            changed = apply_script_review(
                pages[req.page_index],
                req.object_id,
                reviewed=req.reviewed,
            )
            if manifest.get("script_review_required") is not True:
                manifest["script_review_required"] = True
                changed = True
            if changed:
                save_manifest_raw(req.chapter_id, manifest)
                pipeline._sync_output_dir(req.chapter_id, manifest, [req.page_index])
        return urlify_manifest(manifest)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/review/final")
def set_final_review(req: FinalReviewPageRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        with get_page_lock(req.chapter_id, req.page_index), get_manifest_lock(req.chapter_id):
            manifest = load_manifest_raw(req.chapter_id)
            pages = manifest.get("pages", [])
            if req.page_index < 0 or req.page_index >= len(pages):
                raise HTTPException(400, f"Invalid page_index: {req.page_index}")
            changed = apply_final_review(
                pages[req.page_index],
                approved=req.approved,
            )
            if manifest.get("final_review_required") is not True:
                manifest["final_review_required"] = True
                changed = True
            if changed:
                save_manifest_raw(req.chapter_id, manifest)
                pipeline._sync_output_dir(req.chapter_id, manifest, [req.page_index])
        return urlify_manifest(manifest)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/review/disposition")
def set_review_disposition(req: ReviewDispositionRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    if req.editorial_disposition is None and req.cleanup_disposition is None:
        raise HTTPException(400, "At least one disposition is required")
    try:
        with get_page_lock(req.chapter_id, req.page_index), get_manifest_lock(req.chapter_id):
            manifest = load_manifest_raw(req.chapter_id)
            pages = manifest.get("pages", [])
            if req.page_index < 0 or req.page_index >= len(pages):
                raise HTTPException(400, f"Invalid page_index: {req.page_index}")
            changed = apply_review_disposition(
                pages[req.page_index],
                req.box_id,
                editorial_disposition=req.editorial_disposition,
                cleanup_disposition=req.cleanup_disposition,
            )
            if changed:
                invalidate_page_render(manifest, req.page_index)
                save_manifest_raw(req.chapter_id, manifest)
                pipeline._sync_output_dir(req.chapter_id, manifest, [req.page_index])
        return urlify_manifest(manifest)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/repaint_regions")
async def repaint_regions(req: RepaintRegionsRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    manifest = load_manifest_raw(req.chapter_id)
    pages = manifest.get("pages", [])
    if req.page_index < 0 or req.page_index >= len(pages):
        raise HTTPException(400, f"Invalid page_index: {req.page_index}")
    page = pages[req.page_index]
    if page.get("skipped") or page.get("process_required"):
        raise HTTPException(409, "Page must be active and processed before repaint")
    img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / req.chapter_id)
    if not img_path.is_file():
        raise HTTPException(404, f"Original page image not found: page_{req.page_index:03d}")
    try:
        image = await run_in_threadpool(read_image, img_path)
        mask_array = _regions_to_repaint_mask(image.shape, req.regions)
        result = await run_in_threadpool(
            pipeline.repaint_mask, req.chapter_id, req.page_index, mask_array,
            force_lama=req.mode == "lama",
        )
        return urlify_manifest(result)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/repaint_mask")
async def repaint_mask(
    chapter_id: str = Form(...),
    page_index: int = Form(...),
    mode: str = Form("standard"),
    provider_id: str = Form(""),
    model: str = Form(""),
    quality: str = Form(""),
    mask: UploadFile = File(...),
) -> dict:
    validate_chapter_id(chapter_id)
    mode = str(mode).strip().lower()
    if mode not in {"standard", "lama", "ai", "restore"}:
        raise HTTPException(400, "Invalid repaint mode")
    manifest_raw = load_manifest_raw(chapter_id)
    pages = manifest_raw.get("pages", [])
    if page_index < 0 or page_index >= len(pages):
        raise HTTPException(400, f"Invalid page_index: {page_index}")
    if pages[page_index].get("skipped") or pages[page_index].get("process_required"):
        raise HTTPException(409, "Page must be active and processed before repaint")

    img_path = validate_managed_path(pages[page_index]["original"], _app_config.RAW_DIR / chapter_id)
    if not img_path.is_file():
        raise HTTPException(404, f"Original page image not found: page_{page_index:03d}")

    try:
        mask_bytes = await read_upload_limited(mask, MAX_REQUEST_BYTES)
    except HTTPException:
        raise
    if not mask_bytes:
        raise HTTPException(400, "Empty mask payload")
    logger.info(
        "Chapter {} page {}: repaint mask ({} bytes, mode={})",
        chapter_id,
        page_index,
        len(mask_bytes),
        mode,
    )

    try:
        mask_array = await run_in_threadpool(_decode_repaint_mask_payload, mask_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    try:
        if mode == "restore":
            manifest = await run_in_threadpool(pipeline.restore_mask, chapter_id, page_index, mask_array)
        elif mode == "ai":
            manifest = await run_in_threadpool(
                pipeline.repaint_mask_ai,
                chapter_id,
                page_index,
                mask_array,
                provider_id=provider_id.strip() or None,
                model=model.strip() or None,
                quality=quality.strip() or None,
            )
        else:
            manifest = await run_in_threadpool(
                pipeline.repaint_mask,
                chapter_id,
                page_index,
                mask_array,
                force_lama=mode == "lama",
            )
        return urlify_manifest(manifest)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} operation 'repaint_mask' failed: {}",
            chapter_id,
            page_index,
            exc,
        )
        raise HTTPException(500, f"Repaint mask failed: {exc}") from exc


@router.post("/reset_manual_mask")
def reset_manual_mask(req: ResetManualMaskRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    manifest_raw = load_manifest_raw(req.chapter_id)
    pages = manifest_raw.get("pages", [])
    if req.page_index < 0 or req.page_index >= len(pages):
        raise HTTPException(400, f"Invalid page_index: {req.page_index}")

    try:
        manifest = pipeline.reset_manual_mask(req.chapter_id, req.page_index)
        return urlify_manifest(manifest)
    except Exception as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} operation 'reset_manual_mask' failed: {}",
            req.chapter_id, req.page_index, exc,
        )
        raise HTTPException(500, f"Reset manual mask failed: {exc}") from exc


@router.post("/text_object/create")
def create_text_object(req: CreateTextObjectRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        manifest = pipeline.create_text_object(
            req.chapter_id, req.page_index, req.shape, req.region.model_dump()
        )
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} operation 'create_text_object' invalid value: {}",
            req.chapter_id, req.page_index, exc,
        )
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.error(
            "Chapter {} page {} operation 'create_text_object' failed: {}",
            req.chapter_id, req.page_index, exc,
        )
        raise HTTPException(500, f"Create text object failed: {exc}") from exc


@router.post("/text_object/update")
def update_text_object(req: UpdateTextObjectRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    changes: dict = {}
    if req.shape is not None:
        changes["shape"] = req.shape
    if req.region is not None:
        changes["region"] = req.region.model_dump()
    if req.ocr_text is not None:
        changes["ocr_text"] = req.ocr_text
    if req.translation is not None:
        changes["translation"] = req.translation
    if req.style is not None:
        changes["style"] = req.style.model_dump()
    if "font_selection_mode" in req.model_fields_set:
        changes["font_selection_mode"] = req.font_selection_mode
    if "font_match" in req.model_fields_set:
        changes["font_match"] = req.font_match
    if "font_ai_id" in req.model_fields_set:
        changes["font_ai_id"] = req.font_ai_id
    if "ocr_color_profile" in req.model_fields_set:
        changes["ocr_color_profile"] = req.ocr_color_profile
    try:
        manifest = pipeline.update_text_object(
            req.chapter_id, req.page_index, req.id, changes
        )
        if req.ocr_text is not None and req.translation is None:
            manifest = _reconcile_translation_after_ocr_edit(req)
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} object {} operation 'update_text_object' invalid value: {}",
            req.chapter_id, req.page_index, req.id, exc,
        )
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.error(
            "Chapter {} page {} object {} operation 'update_text_object' failed: {}",
            req.chapter_id, req.page_index, req.id, exc,
        )
        raise HTTPException(500, f"Update text object failed: {exc}") from exc


@router.post("/text_object/update_bulk")
def update_text_objects_bulk(req: BulkUpdateTextObjectsRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        manifest = None
        for item in req.updates:
            changes: dict = {}
            if item.shape is not None:
                changes["shape"] = item.shape
            if item.region is not None:
                changes["region"] = item.region.model_dump()
            if item.ocr_text is not None:
                changes["ocr_text"] = item.ocr_text
            if item.translation is not None:
                changes["translation"] = item.translation
            if item.style is not None:
                changes["style"] = item.style.model_dump()
            if "font_selection_mode" in item.model_fields_set:
                changes["font_selection_mode"] = item.font_selection_mode
            if "font_match" in item.model_fields_set:
                changes["font_match"] = item.font_match
            if "font_ai_id" in item.model_fields_set:
                changes["font_ai_id"] = item.font_ai_id
            if "ocr_color_profile" in item.model_fields_set:
                changes["ocr_color_profile"] = item.ocr_color_profile
            manifest = pipeline.update_text_object(req.chapter_id, item.page_index, item.id, changes)
            if item.ocr_text is not None and item.translation is None:
                manifest = _reconcile_translation_after_ocr_edit(item, chapter_id=req.chapter_id)
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.opt(exception=True).error(
            "Chapter {} operation 'update_text_objects_bulk' invalid value: {}",
            req.chapter_id, exc,
        )
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.error(
            "Chapter {} operation 'update_text_objects_bulk' failed: {}",
            req.chapter_id, exc,
        )
        raise HTTPException(500, f"Bulk update text objects failed: {exc}") from exc


@router.post("/text_object/delete")
def delete_text_object(req: DeleteTextObjectRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        manifest = pipeline.delete_text_object(
            req.chapter_id, req.page_index, req.id
        )
        return urlify_manifest(manifest)
    except ValueError as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} object {} operation 'delete_text_object' invalid value: {}",
            req.chapter_id, req.page_index, req.id, exc,
        )
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.error(
            "Chapter {} page {} object {} operation 'delete_text_object' failed: {}",
            req.chapter_id, req.page_index, req.id, exc,
        )
        raise HTTPException(500, f"Delete text object failed: {exc}") from exc


@router.post("/save_draft")
def save_draft(req: SaveDraftRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    try:
        with get_manifest_lock(req.chapter_id):
            manifest = load_manifest_raw(req.chapter_id)
            manifest.setdefault("drafts", {}).update(req.drafts)
            affected_pages = set()
            for key in req.drafts.keys():
                parts = str(key).split("_")
                if parts and parts[0].isdigit():
                    page_idx = int(parts[0])
                    if 0 <= page_idx < len(manifest.get("pages", [])):
                        invalidate_page_render(manifest, page_idx)
                        affected_pages.add(page_idx)
            save_manifest_raw(req.chapter_id, manifest)
            if affected_pages:
                pipeline._sync_output_dir(req.chapter_id, manifest, list(affected_pages))
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as exc:
        logger.opt(exception=True).error("Chapter {} operation 'save_draft' failed: {}", req.chapter_id, exc)
        raise HTTPException(500, f"Save draft failed: {exc}") from exc


@router.get("/style_presets")
def get_style_presets() -> dict:
    try:
        data = json.loads(STYLE_PRESETS_PATH.read_text(encoding="utf-8"))
        presets = StylePresetsRequest.model_validate(data).presets
    except FileNotFoundError:
        presets = []
    except (ValueError, OSError) as exc:
        logger.warning("Style presets unreadable, starting empty: {}", exc)
        presets = []
    return {"presets": [p.model_dump() for p in presets]}


@router.put("/style_presets")
def put_style_presets(req: StylePresetsRequest) -> dict:
    names = [p.name.strip() for p in req.presets]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise HTTPException(400, "Preset names must be unique and not blank")
    payload = {"presets": [{"name": n, "style": p.style.model_dump()} for n, p in zip(names, req.presets)]}
    with _style_presets_lock:
        STYLE_PRESETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STYLE_PRESETS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        atomic_replace(tmp, STYLE_PRESETS_PATH)
    return payload


class InpaintSettingsUpdateRequest(BaseModel):
    enabled: bool | None = None
    provider_id: str | None = None
    model: str | None = None
    quality: str | None = None
    hybrid_auto: bool | None = None
    rescue_only: bool | None = None
    max_api_calls_per_chapter: int | None = None
    pack_atlas: bool | None = None


@router.get("/inpaint/settings")
def get_inpaint_settings() -> dict:
    return {
        **load_inpaint_settings(),
        "providers": list_configured_image_providers(),
    }


@router.put("/inpaint/settings")
def put_inpaint_settings(req: InpaintSettingsUpdateRequest) -> dict:
    updates = req.model_dump(exclude_none=True)
    saved = save_inpaint_settings(updates)
    return {
        **saved,
        "providers": list_configured_image_providers(),
    }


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
            if changed_pages:
                pipeline._sync_output_dir(req.chapter_id, manifest, changed_pages)

    logger.info(
        "ensure_text_objects chapter={} pages={} created={} invalidated={} metadata_only={}",
        req.chapter_id,
        len(indices),
        created,
        len(changed_pages),
        len(metadata_pages),
    )
    payload = urlify_manifest(manifest)
    payload["auto_text_objects"] = {
        "created": created,
        "changed_pages": changed_pages,
        "metadata_pages": metadata_pages,
    }
    return payload
