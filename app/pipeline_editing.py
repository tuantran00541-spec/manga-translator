from __future__ import annotations

import copy
import uuid
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

import app.config as _app_config
from app.config import PROCESSED_DIR
from app.text_objects import DEFAULT_TEXT_OBJECT_STYLE, clear_resolved_untranslated, ensure_page_text_objects
from app.image_io import read_image, write_image
from app.manifest_utils import (
    atomic_replace,
    bump_page_revision,
    get_manifest_lock,
    get_page_lock,
    invalidate_page_render,
    load_manifest_raw,
    new_box_id,
    save_manifest_raw,
)
from app.pipeline_masks import PipelineMasksMixin
from app.region_policy import geometry_in_preserve_regions, overlap_share, seam_preserve_plan, subtract_regions_from_mask
from app.security import validate_managed_path

STROKE_BOX_MAX_SHARE = 0.4

_TEXT_OBJECT_STYLE_KEYS = frozenset(DEFAULT_TEXT_OBJECT_STYLE)


def _normalize_region(region: dict, w: int, h: int) -> tuple[int, int, int, int]:
    try:
        x1, y1, x2, y2 = (
            int(region["x1"]), int(region["y1"]),
            int(region["x2"]), int(region["y2"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid region payload") from exc
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


_RESIDUE_GHOST_MARGIN = 60
_RESIDUE_FILL_SIGMA = 8.0
_RESIDUE_INK_DROP = 15
_RESIDUE_MIN_COMPONENT_PX = 8


def _paint_residue(
    mask: np.ndarray,
    clean: np.ndarray | None,
    rect: tuple[int, int, int, int],
    original: np.ndarray | None = None,
) -> None:
    from app.detector.kiuyha_detector import letter_mask

    if clean is not None and clean.shape[:2] == mask.shape:
        painted = False
        (x1, y1, x2, y2), strokes = letter_mask(clean, rect)
        if strokes.any():
            view = mask[y1:y2, x1:x2]
            view[strokes] = 255
            painted = True
            # Fall through: union with ghost recovery below — a faint
            # clean-image speckle must not suppress full ghost repaint.
        if original is not None and original.shape[:2] == mask.shape:
            (gx1, gy1, gx2, gy2), _grown, seed = letter_mask(original, rect, with_letters=True)
            if seed.any():
                orig_gray = (
                    cv2.cvtColor(original[gy1:gy2, gx1:gx2], cv2.COLOR_BGR2GRAY)
                    if original.ndim == 3
                    else original[gy1:gy2, gx1:gx2]
                )
                clean_gray = (
                    cv2.cvtColor(clean[gy1:gy2, gx1:gx2], cv2.COLOR_BGR2GRAY)
                    if clean.ndim == 3
                    else clean[gy1:gy2, gx1:gx2]
                )
                orig_fill = cv2.GaussianBlur(orig_gray, (0, 0), _RESIDUE_FILL_SIGMA)
                orig_i = orig_gray.astype(np.int32)
                fill_i = orig_fill.astype(np.int32)
                clean_i = clean_gray.astype(np.int32)
                was_dark_ink = orig_i < fill_i - _RESIDUE_INK_DROP
                was_light_ink = orig_i > fill_i + _RESIDUE_INK_DROP
                dark_ghost = was_dark_ink & (clean_i <= orig_i + _RESIDUE_GHOST_MARGIN)
                light_ghost = was_light_ink & (clean_i >= orig_i - _RESIDUE_GHOST_MARGIN)
                ghost = seed & (dark_ghost | light_ghost)
                if ghost.any():
                    count, labels, stats, _ = cv2.connectedComponentsWithStats(
                        ghost.astype(np.uint8), connectivity=8
                    )
                    keep = np.zeros(count, bool)
                    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= _RESIDUE_MIN_COMPONENT_PX
                    ghost = keep[labels]
                if ghost.any():
                    view = mask[gy1:gy2, gx1:gx2]
                    view[ghost] = 255
                    painted = True
        if painted or (original is not None and original.shape[:2] == mask.shape):
            # With an original to compare against, an empty ghost verdict is
            # authoritative (letters already gone); without one, painting
            # nothing means "nothing stands out" and the rect is repainted.
            return
    mask[rect[1]:rect[3], rect[0]:rect[2]] = 255


def _stroke_box(image: np.ndarray, rect: tuple[int, int, int, int]) -> dict:
    from app.detector.kiuyha_detector import letter_mask
    from app.image_io import encode_mask
    from app.ocr.visual_metadata import sample_source_text_color_profile

    grown, mask = letter_mask(image, rect)
    too_big = (grown[2] - grown[0]) * (grown[3] - grown[1]) > STROKE_BOX_MAX_SHARE * image.shape[0] * image.shape[1]
    if too_big or not mask.any():
        grown, mask = rect, None
    box = {"id": new_box_id(), "origin": "manual", "x1": int(grown[0]), "y1": int(grown[1]),
           "x2": int(grown[2]), "y2": int(grown[3]), "confidence": 1.0, "manual": True,
           "mask": encode_mask(mask.astype(np.uint8) * 255) if mask is not None else None}
    probe = dict(box)
    if mask is not None:
        probe["_letters_array"] = mask.astype(np.uint8) * 255
    profile = sample_source_text_color_profile(image, probe, None)
    if profile:
        box["ocr_text_color"] = profile["fill"]
        box["ocr_color_profile"] = profile
    return box

class PipelineEditingMixin(PipelineMasksMixin):
    """Box, text-object, and manual mask editing operations for ChapterPipeline."""

    def add_manual_box(self, chapter_id: str, page_index: int, x1: int, y1: int, x2: int, y2: int) -> dict:
        return self.add_manual_boxes(chapter_id, page_index, [(x1, y1, x2, y2)])

    def add_manual_boxes(self, chapter_id: str, page_index: int, rects: list[tuple[int, int, int, int]]) -> dict:
        processed_dir = PROCESSED_DIR / chapter_id

        with get_page_lock(chapter_id, page_index):
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError(f"Chapter {chapter_id}: Invalid page_index {page_index}")
                page = manifest["pages"][page_index]
                img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / chapter_id)

            image = read_image(img_path)
            h, w = image.shape[:2]

            new_boxes = []
            for x1, y1, x2, y2 in rects:
                nx1, nx2 = sorted((max(0, min(int(x1), w)), max(0, min(int(x2), w))))
                ny1, ny2 = sorted((max(0, min(int(y1), h)), max(0, min(int(y2), h))))
                if nx2 <= nx1 or ny2 <= ny1:
                    continue
                new_boxes.append({
                    "id": new_box_id(), "origin": "manual",
                    "x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2,
                    "confidence": 1.0, "mask": None, "manual": True,
                })
            if not new_boxes:
                return manifest
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError(f"Chapter {chapter_id}: Invalid page_index {page_index}")
                target_page = manifest["pages"][page_index]
                preserve_regions = copy.deepcopy(target_page.get("preserve_regions", []))
                boxes_snapshot = copy.deepcopy(target_page.get("boxes", []))
                boxes_snapshot.extend(copy.deepcopy(new_boxes))
                manual_mask_posix = target_page.get("manual_mask")
                manual_lama_mask_posix = target_page.get("manual_lama_mask")
                target_clean_revision = int(
                    target_page.get("clean_revision") or 0
                ) + 1

            with self._page_artifact_transaction(
                processed_dir, img_path, page_index, target_clean_revision
            ) as artifact_tx:
                clean_path_posix = self._do_reinpaint(
                    processed_dir,
                    img_path,
                    image,
                    boxes_snapshot,
                    manual_mask_posix=manual_mask_posix,
                    manual_lama_mask_posix=manual_lama_mask_posix,
                    preserve_regions=preserve_regions,
                )

                with get_manifest_lock(chapter_id):
                    manifest = load_manifest_raw(chapter_id)
                    if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                        raise ValueError(f"Chapter {chapter_id}: Invalid page_index {page_index}")
                    target_page = manifest["pages"][page_index]
                    target_page.setdefault("boxes", []).extend(new_boxes)
                    target_page["clean"] = clean_path_posix
                    clean_revision = bump_page_revision(
                        target_page, "clean_revision"
                    )
                    if clean_revision != target_clean_revision:
                        raise RuntimeError("Page clean revision changed during repaint")
                    invalidate_page_render(manifest, page_index)
                    artifact_tx.mark_manifest_commit(target_page)
                    save_manifest_raw(chapter_id, manifest)
                    artifact_tx.commit()
                    self._sync_output_dir(chapter_id, manifest, [page_index])
            return manifest

    def update_box(
        self,
        chapter_id: str,
        page_index: int,
        box_index: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> dict:
        processed_dir = PROCESSED_DIR / chapter_id

        with get_page_lock(chapter_id, page_index):
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError(f"Chapter {chapter_id}: Invalid page_index {page_index}")
                page = manifest["pages"][page_index]
                boxes = page.get("boxes", [])
                if box_index < 0 or box_index >= len(boxes):
                    raise ValueError(
                        f"Chapter {chapter_id} page {page_index}: Invalid box_index {box_index}"
                    )
                img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / chapter_id)
                expected_box_id = boxes[box_index].get("id")

            image = read_image(img_path)
            height, width = image.shape[:2]
            nx1, nx2 = sorted((int(x1), int(x2)))
            ny1, ny2 = sorted((int(y1), int(y2)))
            if (
                nx1 < 0
                or ny1 < 0
                or nx2 > width
                or ny2 > height
                or (nx2 - nx1) < 10
                or (ny2 - ny1) < 10
            ):
                raise ValueError(
                    f"Chapter {chapter_id} page {page_index}: Box coordinates out of bounds or smaller than 10px"
                )

            new_geometry = {"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2}
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError(f"Chapter {chapter_id}: Invalid page_index {page_index}")
                target_page = manifest["pages"][page_index]
                target_boxes = target_page.get("boxes", [])
                if box_index < 0 or box_index >= len(target_boxes):
                    raise ValueError(
                        f"Chapter {chapter_id} page {page_index}: Invalid box_index {box_index}"
                    )
                if expected_box_id and target_boxes[box_index].get("id") != expected_box_id:
                    raise RuntimeError(
                        f"Chapter {chapter_id} page {page_index}: Box changed while geometry edit was pending"
                    )

                boxes_snapshot = copy.deepcopy(target_boxes)
                self._apply_box_geometry(boxes_snapshot[box_index], new_geometry)
                preserve_regions = copy.deepcopy(target_page.get("preserve_regions", []))
                manual_mask_posix = target_page.get("manual_mask")
                manual_lama_mask_posix = target_page.get("manual_lama_mask")
                target_clean_revision = int(
                    target_page.get("clean_revision") or 0
                ) + 1

            with self._page_artifact_transaction(
                processed_dir, img_path, page_index, target_clean_revision
            ) as artifact_tx:
                clean_path_posix = self._do_reinpaint(
                    processed_dir,
                    img_path,
                    image,
                    boxes_snapshot,
                    manual_mask_posix=manual_mask_posix,
                    manual_lama_mask_posix=manual_lama_mask_posix,
                    preserve_regions=preserve_regions,
                )

                with get_manifest_lock(chapter_id):
                    manifest = load_manifest_raw(chapter_id)
                    if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                        raise ValueError(f"Chapter {chapter_id}: Invalid page_index {page_index}")
                    target_page = manifest["pages"][page_index]
                    target_boxes = target_page.get("boxes", [])
                    if box_index < 0 or box_index >= len(target_boxes):
                        raise ValueError(
                            f"Chapter {chapter_id} page {page_index}: Invalid box_index {box_index}"
                        )
                    if expected_box_id and target_boxes[box_index].get("id") != expected_box_id:
                        raise RuntimeError(
                            f"Chapter {chapter_id} page {page_index}: Box changed during geometry repaint"
                        )

                    self._apply_box_geometry(target_boxes[box_index], new_geometry)
                    target_page["clean"] = clean_path_posix
                    clean_revision = bump_page_revision(
                        target_page, "clean_revision"
                    )
                    if clean_revision != target_clean_revision:
                        raise RuntimeError("Page clean revision changed during repaint")
                    invalidate_page_render(manifest, page_index)
                    artifact_tx.mark_manifest_commit(target_page)
                    save_manifest_raw(chapter_id, manifest)
                    artifact_tx.commit()
                    self._sync_output_dir(chapter_id, manifest, [page_index])
            return manifest

    def preserve_and_reinpaint(
        self,
        chapter_id: str,
        page_index: int,
        regions: list[dict],
        *,
        review_reason: str | None = None,
        review_guards: dict[str, str] | None = None,
    ) -> dict:
        added = [
            {key: int(region[key]) for key in ("x1", "y1", "x2", "y2")}
            for region in regions
            if int(region["x2"]) > int(region["x1"]) and int(region["y2"]) > int(region["y1"])
        ]
        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                raise ValueError("Invalid page index")
            page = manifest["pages"][page_index]
            if page.get("skipped") or page.get("process_required") or not page.get("clean"):
                raise ValueError("Page must be active and processed before preserving regions")
            # Preserve regions lock artwork; they must never swallow an
            # active speech object (night dig 2A P5/P7).
            from app.region_policy import preserve_region_speech_conflicts
            conflicts = sorted({
                oid for region in added
                for oid in preserve_region_speech_conflicts(page, region)
            })
            if conflicts:
                raise ValueError(
                    "preserve_region overlaps active speech object(s): "
                    + ", ".join(conflicts)
                    + "; use clean_region/edit_text_layout instead"
                )
            plan = seam_preserve_plan(manifest, page_index, added)
        if not plan:
            return manifest
        logger.info(
            "preserve_and_reinpaint chapter={} page={} regions={} plan_pages={} reason={}",
            chapter_id,
            page_index,
            len(added),
            sorted(plan.keys()),
            review_reason or "none",
        )
        for idx, regs in plan.items():
            kwargs: dict = {}
            if review_reason:
                kwargs["review_reason"] = review_reason
            if review_guards:
                kwargs["review_guards"] = review_guards
            manifest = self._preserve_one_page(chapter_id, idx, regs, **kwargs)
        return manifest

    def _preserve_one_page(
        self,
        chapter_id: str,
        page_index: int,
        regions: list[dict],
        *,
        review_reason: str | None = None,
        review_guards: dict[str, str] | None = None,
    ) -> dict:
        processed_dir = PROCESSED_DIR / chapter_id
        added = [
            {key: int(region[key]) for key in ("x1", "y1", "x2", "y2")}
            for region in regions
            if int(region["x2"]) > int(region["x1"]) and int(region["y2"]) > int(region["y1"])
        ]
        with get_page_lock(chapter_id, page_index):
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError("Invalid page index")
                page = manifest["pages"][page_index]
                if page.get("skipped") or page.get("process_required") or not page.get("clean"):
                    raise ValueError("Page must be active and processed before preserving regions")
                img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / chapter_id)
                preserve_regions = copy.deepcopy(page.get("preserve_regions", [])) + added
                boxes_snapshot = copy.deepcopy(page.get("boxes", []))
                manual_mask_posix = page.get("manual_mask")
                manual_lama_mask_posix = page.get("manual_lama_mask")
                target_clean_revision = int(page.get("clean_revision") or 0) + 1
            if not added:
                return manifest

            image = read_image(img_path)
            with self._page_artifact_transaction(
                processed_dir, img_path, page_index, target_clean_revision
            ) as artifact_tx:
                clean_path_posix = self._do_reinpaint(
                    processed_dir,
                    img_path,
                    image,
                    boxes_snapshot,
                    manual_mask_posix=manual_mask_posix,
                    manual_lama_mask_posix=manual_lama_mask_posix,
                    preserve_regions=preserve_regions,
                )
                with get_manifest_lock(chapter_id):
                    manifest = load_manifest_raw(chapter_id)
                    target_page = manifest["pages"][page_index]
                    target_page["preserve_regions"] = preserve_regions
                    target_page["clean"] = clean_path_posix
                    if review_reason:
                        reviews = target_page.setdefault("auto_restore_reviews", [])
                        for region in added:
                            ids = sorted(str(obj["id"]) for obj in target_page.get("text_objects") or []
                                         if isinstance(obj, dict) and obj.get("id")
                                         and geometry_in_preserve_regions({"preserve_regions": [region]}, obj.get("region")))
                            record = {"region": region, "object_ids": ids, "reason": review_reason}
                            if review_guards:
                                guards = {oid: str(review_guards[oid]) for oid in ids if review_guards.get(oid)}
                                if guards:
                                    record["guards"] = guards
                            if record not in reviews:
                                reviews.append(record)
                    ensure_page_text_objects(target_page)
                    if bump_page_revision(target_page, "clean_revision") != target_clean_revision:
                        raise RuntimeError("Page clean revision changed while preserving regions")
                    invalidate_page_render(manifest, page_index)
                    artifact_tx.mark_manifest_commit(target_page)
                    save_manifest_raw(chapter_id, manifest)
                    artifact_tx.commit()
                    self._sync_output_dir(chapter_id, manifest, [page_index])
            return manifest

    def apply_review_fixes(
        self,
        chapter_id: str,
        page_index: int,
        *,
        preserve: list[tuple[int, int, int, int]] = (),
        boxes: list[tuple[int, int, int, int]] = (),
        repaint: list[tuple[int, int, int, int]] = (),
        skip_covered: bool = False,
        ai_recovery: bool = False,
    ) -> dict:
        processed_dir = PROCESSED_DIR / chapter_id
        with get_page_lock(chapter_id, page_index):
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError("Invalid page index")
                page = manifest["pages"][page_index]
                if page.get("skipped") or page.get("process_required") or not page.get("clean"):
                    raise ValueError("Page must be active and processed before review fixes")
                img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / chapter_id)
                clean_now = validate_managed_path(page["clean"], processed_dir)
                old_preserve = copy.deepcopy(page.get("preserve_regions", []))
                boxes_snapshot = copy.deepcopy(page.get("boxes", []))
                manual_mask_posix = page.get("manual_mask")
                manual_lama_mask_posix = page.get("manual_lama_mask")
                target_clean_revision = int(page.get("clean_revision") or 0) + 1

            image = read_image(img_path)
            h, w = image.shape[:2]

            def clip(rect):
                x1, x2 = sorted((max(0, min(int(rect[0]), w)), max(0, min(int(rect[2]), w))))
                y1, y2 = sorted((max(0, min(int(rect[1]), h)), max(0, min(int(rect[3]), h))))
                return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

            added_preserve = [dict(zip(("x1", "y1", "x2", "y2"), r)) for r in map(clip, preserve) if r]
            new_boxes = [_stroke_box(image, r) for r in map(clip, boxes) if r]
            promoted = {}
            if ai_recovery:
                for box in new_boxes:
                    from app.detector.ink_mask import fills_rectangle
                    from app.mask_store import decode_mask_value
                    mask = decode_mask_value(box.get("mask"))
                    verified = bool(mask is not None and np.any(mask) and not fills_rectangle(mask))
                    box.update(origin="detector", manual=False, ai_recovered=True,
                               source_role="recovery", semantic_type="text", class_name="text",
                               confidence=0.99, safe_to_inpaint=verified, ocr_eligible=True,
                               needs_review=not verified, deferred_reason=None if verified else "missing_glyph_mask")
                # A deferred box is not a completed region. Upgrade in place
                # only when it is the same physical proposal, retaining its ID.
                for box in new_boxes[:]:
                    match = next((old for old in boxes_snapshot if not old.get("removed")
                                  and old.get("deferred_reason") and overlap_share(box, old) >= .8
                                  and all(abs(int(box[k])-int(old[k])) <= 12 for k in ("x1","y1","x2","y2"))), None)
                    if match is not None:
                        if box.get("safe_to_inpaint"):
                            box["id"] = match["id"]
                            promoted[str(match["id"])] = copy.deepcopy(box)
                            match.update(box)
                        new_boxes.remove(box)
            if skip_covered:
                active = [b for b in boxes_snapshot if not b.get("removed") and not b.get("deferred_reason")
                          and b.get("ocr_eligible") is not False]
                new_boxes = [b for b in new_boxes if not any(overlap_share(b, other) >= .8 for other in active)]
            preserve_regions = old_preserve + added_preserve
            boxes_snapshot.extend(copy.deepcopy(new_boxes))

            final_mask_path = self._manual_mask_path(processed_dir, img_path)
            mask = None
            repaint_rects = [r for r in map(clip, repaint) if r]
            clean = read_image(clean_now) if repaint_rects else None
            for rect in repaint_rects:
                if mask is None:
                    mask = np.zeros((h, w), dtype=np.uint8)
                _paint_residue(mask, clean, rect, original=image)
            if mask is not None:
                existing = self._read_manual_mask(
                    Path(manual_mask_posix) if manual_mask_posix else final_mask_path, (h, w))
                if existing is not None:
                    mask = np.maximum(existing, mask)
                mask = subtract_regions_from_mask(mask, preserve_regions)
                if mask is not None and not np.any(mask):
                    mask = None
            if not added_preserve and not new_boxes and not promoted and mask is None:
                return manifest

            tmp_mask_path = processed_dir / f"manual_mask_{img_path.name}.{uuid.uuid4().hex}.tmp.png"
            try:
                if mask is not None:
                    write_image(tmp_mask_path, mask)
                with self._page_artifact_transaction(
                    processed_dir, img_path, page_index, target_clean_revision, [final_mask_path]
                ) as artifact_tx:
                    clean_path_posix = self._do_reinpaint(
                        processed_dir,
                        img_path,
                        image,
                        boxes_snapshot,
                        manual_mask_posix=tmp_mask_path.as_posix() if mask is not None else manual_mask_posix,
                        manual_lama_mask_posix=manual_lama_mask_posix,
                        reuse_auto_clean=not added_preserve and not new_boxes and not promoted,
                        preserve_regions=preserve_regions,
                    )
                    if mask is not None:
                        atomic_replace(tmp_mask_path, final_mask_path)
                    with get_manifest_lock(chapter_id):
                        manifest = load_manifest_raw(chapter_id)
                        target_page = manifest["pages"][page_index]
                        for old in target_page.get("boxes") or []:
                            if str(old.get("id")) in promoted:
                                old.update(promoted[str(old["id"])])
                        target_page.setdefault("boxes", []).extend(new_boxes)
                        target_page["preserve_regions"] = preserve_regions
                        if mask is not None:
                            target_page["manual_mask"] = final_mask_path.as_posix()
                        target_page["clean"] = clean_path_posix
                        updated_clean = read_image(Path(clean_path_posix))
                        if updated_clean is not None and updated_clean.shape == image.shape:
                            from app.inpaint.cleanup_verification import verify_cleanup

                            verify_cleanup(target_page, image, updated_clean, preserve_regions)
                        else:
                            target_page["cleanup_verified"] = False
                            target_page["residue_checked"] = False
                        ensure_page_text_objects(target_page)
                        if bump_page_revision(target_page, "clean_revision") != target_clean_revision:
                            raise RuntimeError("Page clean revision changed during review fixes")
                        invalidate_page_render(manifest, page_index)
                        artifact_tx.mark_manifest_commit(target_page)
                        save_manifest_raw(chapter_id, manifest)
                        artifact_tx.commit()
                        self._sync_output_dir(chapter_id, manifest, [page_index])
            finally:
                tmp_mask_path.unlink(missing_ok=True)
            return manifest

    def remove_box(self, chapter_id: str, page_index: int, box_index: int) -> dict:
        processed_dir = PROCESSED_DIR / chapter_id

        with get_page_lock(chapter_id, page_index):
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError("Invalid page index")
                page = manifest["pages"][page_index]
                boxes = page.get("boxes", [])
                if box_index < 0 or box_index >= len(boxes):
                    raise ValueError("Invalid box index")

                img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / chapter_id)
                preserve_regions = copy.deepcopy(page.get("preserve_regions", []))
                manual_mask_posix = page.get("manual_mask")
                manual_lama_mask_posix = page.get("manual_lama_mask")
                boxes_snapshot = copy.deepcopy(boxes)
                boxes_snapshot[box_index]["removed"] = True
                target_clean_revision = int(page.get("clean_revision") or 0) + 1

            image = read_image(img_path)
            with self._page_artifact_transaction(
                processed_dir, img_path, page_index, target_clean_revision
            ) as artifact_tx:
                clean_path_posix = self._do_reinpaint(
                    processed_dir,
                    img_path,
                    image,
                    boxes_snapshot,
                    manual_mask_posix=manual_mask_posix,
                    manual_lama_mask_posix=manual_lama_mask_posix,
                    preserve_regions=preserve_regions,
                )

                with get_manifest_lock(chapter_id):
                    manifest = load_manifest_raw(chapter_id)
                    if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                        raise ValueError("Invalid page index")
                    target_page = manifest["pages"][page_index]
                    target_boxes = target_page.get("boxes", [])
                    if box_index < 0 or box_index >= len(target_boxes):
                        raise ValueError("Invalid box index")

                    target_boxes[box_index]["removed"] = True
                    ensure_page_text_objects(target_page)
                    target_page["clean"] = clean_path_posix
                    clean_revision = bump_page_revision(
                        target_page, "clean_revision"
                    )
                    if clean_revision != target_clean_revision:
                        raise RuntimeError("Page clean revision changed during repaint")
                    invalidate_page_render(manifest, page_index)
                    artifact_tx.mark_manifest_commit(target_page)
                    save_manifest_raw(chapter_id, manifest)
                    artifact_tx.commit()
                    self._sync_output_dir(chapter_id, manifest, [page_index])
            return manifest

    def reinpaint_page_clean(self, chapter_id: str, page_index: int) -> dict:
        """Re-run automatic clean inpaint using current boxes and preserve_regions."""
        processed_dir = PROCESSED_DIR / chapter_id
        with get_page_lock(chapter_id, page_index):
            with get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                if page_index < 0 or page_index >= len(manifest.get("pages", [])):
                    raise ValueError("Invalid page index")
                page = manifest["pages"][page_index]
                if page.get("skipped") or page.get("process_required") or not page.get("clean"):
                    return manifest
                img_path = validate_managed_path(page["original"], _app_config.RAW_DIR / chapter_id)
                preserve_regions = copy.deepcopy(page.get("preserve_regions", []))
                boxes_snapshot = copy.deepcopy(page.get("boxes", []))
                manual_mask_posix = page.get("manual_mask")
                manual_lama_mask_posix = page.get("manual_lama_mask")
                target_clean_revision = int(page.get("clean_revision") or 0) + 1
            image = read_image(img_path)
            with self._page_artifact_transaction(
                processed_dir, img_path, page_index, target_clean_revision
            ) as artifact_tx:
                clean_path_posix = self._do_reinpaint(
                    processed_dir,
                    img_path,
                    image,
                    boxes_snapshot,
                    manual_mask_posix=manual_mask_posix,
                    manual_lama_mask_posix=manual_lama_mask_posix,
                    preserve_regions=preserve_regions,
                )
                with get_manifest_lock(chapter_id):
                    manifest = load_manifest_raw(chapter_id)
                    target_page = manifest["pages"][page_index]
                    target_page["clean"] = clean_path_posix
                    ensure_page_text_objects(target_page)
                    if bump_page_revision(target_page, "clean_revision") != target_clean_revision:
                        raise RuntimeError("Page clean revision changed during clean sync")
                    invalidate_page_render(manifest, page_index)
                    artifact_tx.mark_manifest_commit(target_page)
                    save_manifest_raw(chapter_id, manifest)
                    artifact_tx.commit()
                    self._sync_output_dir(chapter_id, manifest, [page_index])
            return manifest

    def create_text_object(
        self, chapter_id: str, page_index: int, shape: str, region: dict
    ) -> dict:
        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            pages = manifest.get("pages", [])
            if page_index < 0 or page_index >= len(pages):
                raise ValueError(f"Chapter {chapter_id}: Invalid page index {page_index}")
            img_path = validate_managed_path(pages[page_index]["original"], _app_config.RAW_DIR / chapter_id)

        image = read_image(img_path)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = _normalize_region(region, w, h)
        if x2 - x1 < 10 or y2 - y1 < 10:
            raise ValueError(f"Chapter {chapter_id}: Region too small (min 10px)")

        from app.ocr.visual_metadata import sample_source_text_color_profile

        region_dict = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
        obj = {
            "id": uuid.uuid4().hex,
            "shape": shape,
            "region": region_dict,
            "source_boxes": [],
            "origin": "manual",
            "manual": True,
            "ocr_text": "",
            "translation": "",
            "style": dict(DEFAULT_TEXT_OBJECT_STYLE),
        }
        profile = sample_source_text_color_profile(image, region_dict, region_dict)
        if profile:
            obj["ocr_text_color"] = profile["fill"]
            obj["ocr_color_profile"] = profile

        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            pages = manifest.get("pages", [])
            if page_index < 0 or page_index >= len(pages):
                raise ValueError(f"Chapter {chapter_id}: Invalid page index {page_index}")
            target = pages[page_index]
            target.setdefault("text_objects", []).append(obj)
            target.setdefault("width", w)
            target.setdefault("height", h)
            invalidate_page_render(manifest, page_index)
            save_manifest_raw(chapter_id, manifest)
        return manifest

    def update_text_object(
        self, chapter_id: str, page_index: int, text_object_id: str, changes: dict
    ) -> dict:
        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            pages = manifest.get("pages", [])
            if page_index < 0 or page_index >= len(pages):
                raise ValueError(f"Chapter {chapter_id}: Invalid page index {page_index}")
            target = pages[page_index]
            ensure_page_text_objects(target)
            objs = target.setdefault("text_objects", [])
            obj = next((o for o in objs if o.get("id") == text_object_id), None)
            if obj is None:
                raise ValueError(f"Chapter {chapter_id}: Text object not found {text_object_id!r}")

            if "shape" in changes and changes["shape"] is not None:
                if changes["shape"] not in ("rectangle", "ellipse"):
                    raise ValueError("Invalid shape")
                obj["shape"] = changes["shape"]

            if "region" in changes and changes["region"] is not None:
                region = changes["region"]
                try:
                    x1, y1, x2, y2 = (
                        int(region["x1"]), int(region["y1"]),
                        int(region["x2"]), int(region["y2"]),
                    )
                except (KeyError, TypeError, ValueError):
                    raise ValueError("Invalid region payload")
                if x1 < 0 or y1 < 0:
                    raise ValueError("Region coordinates must be non-negative")
                if x1 >= x2 or y1 >= y2:
                    raise ValueError("Region must have x1 < x2 and y1 < y2")
                if target.get("width") is not None and target.get("height") is not None:
                    pw, ph = int(target["width"]), int(target["height"])
                    x1 = max(0, min(x1, pw))
                    x2 = max(0, min(x2, pw))
                    y1 = max(0, min(y1, ph))
                    y2 = max(0, min(y2, ph))
                if x2 - x1 < 10 or y2 - y1 < 10:
                    raise ValueError("Region too small (min 10px)")
                new_region = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
                if obj.get("region") != new_region:
                    preserve_bubble = False
                    if changes.get("_preserve_bubble_containment"):
                        bm = obj.get("bubble_mask")
                        bbox = bm.get("bbox") if isinstance(bm, dict) and bm.get("kind") == "bubble" else None
                        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                            bx1, by1, bx2, by2 = (int(v) for v in bbox)
                            rcx = (x1 + x2) * 0.5
                            rcy = (y1 + y2) * 0.5
                            center_in = (bx1 - 12 <= rcx <= bx2 + 12) and (by1 - 12 <= rcy <= by2 + 12)
                            ix1, iy1 = max(x1, bx1), max(y1, by1)
                            ix2, iy2 = min(x2, bx2), min(y2, by2)
                            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            r_area = max(1, (x2 - x1) * (y2 - y1))
                            preserve_bubble = center_in or (inter / float(r_area) >= 0.40)
                    obj["region"] = new_region
                    obj["geometry_overridden"] = True
                    if preserve_bubble:
                        obj["agent_bubble_contained"] = True
                        for stale_key in (
                            "letter_bounds",
                            "letters_mask",
                            "ocr_text_region",
                            "seam_owner",
                        ):
                            obj.pop(stale_key, None)
                    else:
                        obj.pop("agent_bubble_contained", None)
                        for stale_key in (
                            "bubble_mask",
                            "letter_bounds",
                            "letters_mask",
                            "verified_balloon",
                            "ocr_text_region",
                            "seam_owner",
                        ):
                            obj.pop(stale_key, None)

            if "ocr_text" in changes:
                obj["ocr_text"] = changes["ocr_text"] or ""
            if "translation" in changes:
                obj["translation"] = changes["translation"] or ""
                clear_resolved_untranslated(obj)
            if "style" in changes and changes["style"] is not None:
                style = changes["style"]
                if not isinstance(style, dict):
                    raise ValueError("Invalid style payload")
                cleaned: dict = {}
                for k, v in style.items():
                    if k not in _TEXT_OBJECT_STYLE_KEYS:
                        raise ValueError(f"Invalid style key {k!r}")
                    if k == "bold":
                        cleaned[k] = bool(v)
                    elif k == "horizontalAlign":
                        if v not in ("left", "center", "right"):
                            raise ValueError("Invalid horizontalAlign value")
                        cleaned[k] = v
                    elif k == "verticalAlign":
                        if v not in ("top", "middle", "bottom"):
                            raise ValueError("Invalid verticalAlign value")
                        cleaned[k] = v
                    else:
                        cleaned[k] = v
                existing_style = obj.get("style") if isinstance(obj.get("style"), dict) else {}
                merged = dict(DEFAULT_TEXT_OBJECT_STYLE)
                merged.update({k: v for k, v in existing_style.items() if k in _TEXT_OBJECT_STYLE_KEYS})
                merged.update(cleaned)
                obj["style"] = merged

            for key in ("font_selection_mode", "font_match", "font_ai_id"):
                if key in changes:
                    obj[key] = changes[key]

            if "ocr_color_profile" in changes:
                from app.ocr.visual_metadata import has_raw_color_profile, normalize_color_profile, set_source_color

                norm_profile = normalize_color_profile(changes["ocr_color_profile"])
                if norm_profile and norm_profile != normalize_color_profile(obj.get("ocr_color_profile")):
                    if not has_raw_color_profile(norm_profile):
                        norm_profile["source"] = "manual"
                    set_source_color(obj, norm_profile)
                elif norm_profile is None:
                    obj.pop("ocr_color_profile", None)
                    obj.pop("ocr_text_color", None)

            invalidate_page_render(manifest, page_index)
            save_manifest_raw(chapter_id, manifest)
        return manifest

    def delete_text_object(
        self, chapter_id: str, page_index: int, text_object_id: str
    ) -> dict:
        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            pages = manifest.get("pages", [])
            if page_index < 0 or page_index >= len(pages):
                raise ValueError(f"Chapter {chapter_id}: Invalid page index {page_index}")
            target = pages[page_index]
            ensure_page_text_objects(target)
            objs = target.get("text_objects") or []
            idx = next((i for i, o in enumerate(objs) if o.get("id") == text_object_id), None)
            if idx is None:
                raise ValueError(f"Chapter {chapter_id}: Text object not found {text_object_id!r}")
            del objs[idx]
            invalidate_page_render(manifest, page_index)
            save_manifest_raw(chapter_id, manifest)
        return manifest
