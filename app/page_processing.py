from __future__ import annotations

import copy
import hashlib
import time
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from app.detector.boxes import BubbleBox, _merge_mask_evidence, apply_final_nms, bubble_masks_are_separate_lobes
from app.detector.ink_mask import CONTRAST_ARTWORK_MASK, PANEL_INK_MASK, fills_rectangle
from app.image_io import encode_mask, read_image, write_image
from app.inpaint.clustering import compute_crop_region
from app.inpaint.panel_fill import fit_panel_grid
from app.logging_config import logger
from app.manifest_utils import assign_stable_detector_box_ids
from app.region_policy import geometry_in_preserve_regions, subtract_regions_from_mask
from app.inpaint.mask_geometry import remap_local_mask_page_space
from app.mask_store import decode_mask_value
from app.parameters import (
    DETECTION_CONTENT_STD_MIN,
    DETECTOR_FINAL_NMS_IOU,
)


def _file_stat_token(path_str: str) -> str:
    # Not cached: the token IS the stat, so a path-keyed cache would
    # freeze it at first sight and a swapped model file at the same
    # path would keep the old fingerprint in a long-lived process.
    p = Path(path_str)
    try:
        st = p.stat()
        return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return f"{p.name}:missing"


_APP_ROOT = Path(__file__).resolve().parent.parent

# Every module that can change clean image pixels along the clean path.
_CLEAN_PIPELINE_SOURCE_FILES = (
    "app/page_processing.py",
    "app/parameters.py",
    "app/knobs.py",
    "app/config.py",
    "app/image_io.py",
    "app/mask_store.py",
    "app/model_contracts.py",
    "app/ort_utils.py",
    "app/region_policy.py",
    "app/runtime_responsiveness.py",
    "app/pipelines/__init__.py",
    "app/pipelines/spec.py",
    "app/pipelines/manga.py",
    "app/pipelines/manhwa.py",
    "app/detector/ctd_mask.py",
    "app/detector/ctd_native.py",
    "app/detector/kiuyha_detector.py",
    "app/detector/display_split.py",
    "app/detector/boxes.py",
    "app/detector/bubble_mask.py",
    "app/detector/ink_mask.py",
    "app/detector/mask_builder.py",
    "app/inpaint/lama_inpainter.py",
    "app/inpaint/lama_session.py",
    "app/inpaint/api_inpaint.py",
    "app/inpaint/clustering.py",
    "app/inpaint/mask_geometry.py",
    "app/inpaint/panel_fill.py",
    "app/inpaint/smart_fill.py",
    "app/inpaint/screentone.py",
    "app/inpaint/cleanup_verification.py",
    "app/render/balloon_layout.py",
    "app/render/composition.py",
    "app/render/source_size.py",
    "app/render/text_fitting.py",
    "app/ocr/reading_order.py",
    "app/ocr/color_profile.py",
    "app/ocr/crop_geometry.py",
    "app/ocr/visual_metadata.py",
)


@lru_cache(maxsize=128)
def _file_digest_token(path_str: str, mtime_ns: int, size: int) -> str:
    # Keyed by (path, mtime_ns, size), never path alone: an edited
    # source at the same path must produce a new digest without a
    # manual cache_clear() in a long-lived process.
    p = Path(path_str)
    try:
        digest = hashlib.sha1(p.read_bytes()).hexdigest()
    except OSError:
        return f"{p.name}:missing"
    return f"{p.name}:{digest}"


def _source_digest_token(path: Path) -> str:
    try:
        st = path.stat()
    except OSError:
        return f"{path.name}:missing"
    return _file_digest_token(str(path), st.st_mtime_ns, st.st_size)


def compute_detect_pipeline_fingerprint(detector) -> str:
    """Hash detector weights and fast-detect source files for detect_fast_done freshness."""
    from app.config import KIUYHA_TEXT_MODEL, MANGA_TEXT_MODEL

    parts = [
        _file_stat_token(str(KIUYHA_TEXT_MODEL)),
        _file_stat_token(str(MANGA_TEXT_MODEL)),
        f"det={type(detector).__name__}",
    ]
    for rel in (
        "app/detector/kiuyha_detector.py",
        "app/detector/boxes.py",
        "app/detector/bubble_mask.py",
        "app/pipelines/manga.py",
        "app/page_processing.py",
    ):
        parts.append(_source_digest_token(_APP_ROOT / rel))
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def compute_clean_pipeline_fingerprint(detector, inpainter) -> str:
    """Hash model weights and all clean-path source files."""
    from app.config import CTD_MODEL, KIUYHA_TEXT_MODEL, MANGA_TEXT_MODEL
    from app.detector import ctd_mask

    parts = [
        _file_stat_token(str(KIUYHA_TEXT_MODEL)),
        _file_stat_token(str(MANGA_TEXT_MODEL)),
        _file_stat_token(str(CTD_MODEL)),
        _file_stat_token(str(getattr(inpainter, "lama_model_path", "") or "")),
        f"thr={ctd_mask.THRESHOLD}:v6={ctd_mask.V6_CLEAR_CORE_SHARE}",
        f"det={type(detector).__name__}",
    ]
    parts.extend(_source_digest_token(_APP_ROOT / rel) for rel in _CLEAN_PIPELINE_SOURCE_FILES)
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _letters_u8(letters) -> np.ndarray | None:
    if letters is None:
        return None
    array = np.asarray(letters)
    if array.dtype == bool:
        return array.astype(np.uint8) * 255
    return array.astype(np.uint8)


def _is_merged_display_record(rec: dict) -> bool:
    """Stored border-protected box whose letters merge unlike clusters.

    Such a mask must not be reused on re-clean: force re-segmentation so
    the detector splits it (ch4 p49 merged SFX + dialogue bubble).
    """
    if rec.get("mask_source") != "border_protected_display":
        return False
    letters = decode_mask_value(rec.get("letters_mask"))
    if letters is None:
        return False
    from app.detector.display_split import has_display_cluster_split

    return has_display_cluster_split(letters > 0)


def _segment_pieces(entry) -> list:
    """Normalize segment_boxes entries: list, single box, or None."""
    if entry is None:
        return []
    if isinstance(entry, (list, tuple)):
        return [box for box in entry if box is not None]
    return [entry]


def _apply_segment_piece(rec: dict, seg) -> None:
    rec.update({
        "x1": int(seg.x1), "y1": int(seg.y1), "x2": int(seg.x2), "y2": int(seg.y2),
        "_mask_array": seg.mask,
        "_letters_array": _letters_u8(getattr(seg, "letters", None)),
        "bubble_mask": copy.deepcopy(getattr(seg, "bubble_mask", None)),
        "_core": seg.core,
        "mask_source": seg.mask_source,
        "safe_to_inpaint": bool(seg.safe_to_inpaint),
        "source_role": seg.source_role,
        "deferred_reason": seg.deferred_reason,
        "needs_review": bool(seg.needs_review),
        "ocr_eligible": bool(seg.ocr_eligible),
        "semantic_type": seg.semantic_type,
        "class_name": seg.class_name,
    })
    if abs(float(getattr(seg, "angle_deg", 0.0) or 0.0)) > 1.0:
        rec["angle_deg"] = round(float(seg.angle_deg), 2)
        if getattr(seg, "obb", None) and len(seg.obb) == 4:
            rec["obb"] = [[int(pt[0]), int(pt[1])] for pt in seg.obb]
    else:
        rec.pop("angle_deg", None)
        rec.pop("obb", None)


def _prepare_panel_fill(image: np.ndarray, box: BubbleBox, letters: np.ndarray | None) -> bool:
    if box.semantic_type != "free_text" or box.mask_source not in {"text_segmenter", CONTRAST_ARTWORK_MASK}:
        return False
    if letters is None or box.mask is None or letters.shape != box.mask.shape or not box.verified_mask:
        return False
    cx1, cy1, cx2, cy2 = compute_crop_region(box.x1, box.y1, box.x2, box.y2, image.shape[1], image.shape[0])
    if not (cx1 <= box.x1 < box.x2 <= cx2 and cy1 <= box.y1 < box.y2 <= cy2):
        return False
    crop = image[cy1:cy2, cx1:cx2]
    bounds = np.s_[box.y1 - cy1:box.y2 - cy1, box.x1 - cx1:box.x2 - cx1]
    seeds = np.zeros(crop.shape[:2], np.uint8)
    seeds[bounds] = letters
    pair = fit_panel_grid(crop, seeds)
    if pair is None:
        return False
    mask, colors = pair
    box.mask = mask[bounds].copy()
    box.panel_fill = colors[bounds].copy()
    box.mask_source = PANEL_INK_MASK
    return True


LEFTOVER_OUTLINE_RATIO = 1.5


def _fold_leftover(records: list[dict], box: BubbleBox) -> None:
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    for record in records:
        mask = record.get("_mask_array")
        x1, y1, x2, y2 = (int(record[k]) for k in ("x1", "y1", "x2", "y2"))
        if not (x1 <= cx <= x2 and y1 <= cy <= y2) or mask is None or mask.shape != (y2 - y1, x2 - x1):
            continue
        if (
            box.x1 <= x1 and box.y1 <= y1 and box.x2 >= x2 and box.y2 >= y2
            and (box.x2 - box.x1) * (box.y2 - box.y1)
            >= LEFTOVER_OUTLINE_RATIO * max(1, (x2 - x1) * (y2 - y1))
        ):
            if box.mask is not None and box.mask.shape == (box.y2 - box.y1, box.x2 - box.x1):
                mask |= box.mask[y1 - box.y1:y2 - box.y1, x1 - box.x1:x2 - box.x1]
            return
        ux1, uy1, ux2, uy2 = min(x1, box.x1), min(y1, box.y1), max(x2, box.x2), max(y2, box.y2)
        if box.mask is None or box.mask.shape != (box.y2 - box.y1, box.x2 - box.x1):
            logger.warning("Leftover box at ({}, {}) has no usable mask; leaving its record unfolded",
                           box.x1, box.y1)
            return
        grown = np.zeros((uy2 - uy1, ux2 - ux1), np.uint8)
        grown[y1 - uy1:y2 - uy1, x1 - ux1:x2 - ux1] = mask
        grown[box.y1 - uy1:box.y2 - uy1, box.x1 - ux1:box.x2 - ux1] |= box.mask
        target = dict(x1=ux1, y1=uy1, x2=ux2, y2=uy2)
        letters = remap_local_mask_page_space(record.get("_letters_array"), record, target)
        record.update(**target, _mask_array=grown, _letters_array=letters)
        for key in ("ocr_color_profile", "ocr_text_color", "ocr_text_region", "ocr_font_size"):
            record.pop(key, None)
        return
    logger.warning("Leftover box at ({}, {}) matches no first-pass record; its mask stays as stored",
                   box.x1, box.y1)


# Residual re-clean removed 2026-12-28: paired ablation 292 manga +
# 137 webtoon boxes, reclean retained -1712/-179px for damage
# +21062/+4230px. Verify still flags residue; no destructive second pass.
LEFTOVER_PASSES = 0
SEAM_CONTAINED = 0.5


def _contained(box: BubbleBox, seam: BubbleBox) -> bool:
    ix = max(0, min(box.x2, seam.x2) - max(box.x1, seam.x1))
    iy = max(0, min(box.y2, seam.y2) - max(box.y1, seam.y1))
    return ix * iy >= SEAM_CONTAINED * max(1, (box.x2 - box.x1) * (box.y2 - box.y1))


def _merge_supplemental_seam_detections(
    detected: list[BubbleBox],
    supplemental_detections: list[BubbleBox] | None,
    *,
    use_core_detector: bool,
    core_bounds: tuple[int, int] | None,
    image_height: int,
) -> list[BubbleBox]:
    if not supplemental_detections:
        return detected
    supp_list = list(supplemental_detections)
    if use_core_detector and core_bounds is not None:
        cy1, cy2 = core_bounds
        seam_boxes = [
            sb for sb in supp_list
            if (sb.y1 < cy1 < sb.y2) or (sb.y1 < cy2 < sb.y2)
        ]
        if seam_boxes:
            def _truncated_by_seam(b) -> bool:
                touches_cut = (b.y1 <= cy1 + 16 and cy1 > 0) or (b.y2 >= cy2 - 16 and cy2 < image_height)
                if not touches_cut:
                    return False
                for sb in seam_boxes:
                    ix = min(b.x2, sb.x2) - max(b.x1, sb.x1)
                    iy = min(b.y2, sb.y2) - max(b.y1, sb.y1)
                    if ix > 0 and iy > 0:
                        b_area = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
                        if (ix * iy) / float(b_area) >= 0.35:
                            return True
                return False

            detected = [b for b in detected if not _truncated_by_seam(b)]
    return _fold_nested(apply_final_nms(
        detected + supp_list,
        iou_threshold=DETECTOR_FINAL_NMS_IOU,
    ))


def _fold_nested(boxes: list[BubbleBox]) -> list[BubbleBox]:
    from app.detector.kiuyha_detector import _letter_geometry, _letters_coherent

    def _coherent(box: BubbleBox, head: BubbleBox) -> bool:
        a = _letter_geometry(box, getattr(box, "core", None))
        b = _letter_geometry(head, getattr(head, "core", None))
        if _letters_coherent(a, b):
            return True
        if a is None or b is None:
            return True
        _, (ax1, _, ax2, _) = a
        _, (bx1, _, bx2, _) = b
        overlap = min(ax2, bx2) - max(ax1, bx1)
        narrower = min(ax2 - ax1, bx2 - bx1)
        return overlap >= max(20, 0.2 * narrower)

    groups: list[list[BubbleBox]] = []
    for box in sorted(boxes, key=lambda b: (b.x2 - b.x1) * (b.y2 - b.y1), reverse=True):
        home = next((group for group in groups
                     if _contained(box, group[0]) and _coherent(box, group[0])
                     and box.safe_to_inpaint == group[0].safe_to_inpaint
                     and (getattr(box, "semantic_type", None) or "") == (getattr(group[0], "semantic_type", None) or "")
                     and not bubble_masks_are_separate_lobes(box.bubble_mask, group[0].bubble_mask)), None)
        if home is None:
            groups.append([box])
        else:
            home.append(box)
    return [group[0] if len(group) == 1 else _merge_mask_evidence(group) for group in groups]


class PageProcessingMixin:
    @staticmethod
    def _restore_preserve_pixels(
        clean_image: np.ndarray,
        original_image: np.ndarray,
        preserve_regions: list[dict] | None,
    ) -> None:
        from app.preserve_ink import restore_preserve_region

        for region in preserve_regions or []:
            restore_preserve_region(clean_image, original_image, region)

    @staticmethod
    def _discard_page_temporaries(page_data: dict) -> None:
        for field in ("tmp_clean", "tmp_auto_clean"):
            if path := page_data.get(field):
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass

    def _write_page_cleanup(
        self,
        page_data: dict,
        image: np.ndarray | None,
        clean_image: np.ndarray,
        img_path: Path,
        processed_dir: Path,
        preserve_regions: list[dict] | None,
    ) -> None:
        started = time.perf_counter()
        has_restore = self._restore_mask_path(processed_dir, img_path).exists()
        if image is None:
            image = read_image(img_path)
        if image is not None:
            self._restore_preserve_pixels(clean_image, image, preserve_regions)
        auto_path = self._auto_clean_path(processed_dir, img_path)
        manual_passes = (
            ("manual_mask", self._manual_mask_path(processed_dir, img_path), False),
            ("manual_lama_mask", self._manual_mask_path(processed_dir, img_path, force_lama=True), True),
        )
        if auto_path.exists() or has_restore or any(path.exists() for _, path, _ in manual_passes):
            tmp_auto_path = processed_dir / f"auto_clean_{img_path.name}.{uuid.uuid4().hex[:12]}.tmp.png"
            page_data["tmp_auto_clean"] = tmp_auto_path.as_posix()
            write_image(tmp_auto_path, clean_image)

        self._apply_ai_repaint(clean_image, processed_dir, img_path)
        metrics = page_data["processing_metrics"]
        timings = metrics["timing_ms"]
        manual_ms = 0.0
        for field, path, force_lama in manual_passes:
            mask = self._read_manual_mask(path, clean_image.shape[:2])
            mask = subtract_regions_from_mask(mask, preserve_regions)
            if mask is None or not cv2.countNonZero(mask):
                continue
            # Manual masks are often drawn as whole-bubble rectangles/ellipses;
            # never let them paint over verified bubble outline ink. The
            # protect mask is passed through inpaint_mask so its component
            # dilation cannot re-cover the clipped outline band.
            from app.detector.mask_builder import bubble_rim_guard_enabled

            protect_mask = None
            if bubble_rim_guard_enabled(True) and image is not None:
                from app.detector.mask_builder import clip_mask_to_bubble_borders

                rim_boxes = []
                for rec in page_data.get("boxes") or []:
                    if not isinstance(rec, dict) or not isinstance(rec.get("bubble_mask"), dict):
                        continue
                    try:
                        rim_boxes.append(
                            BubbleBox(
                                int(rec["x1"]), int(rec["y1"]), int(rec["x2"]), int(rec["y2"]),
                                1.0, None,
                                letters=rec.get("_letters_array") or decode_mask_value(rec.get("letters_mask")),
                                bubble_mask=rec.get("bubble_mask"),
                                obb=rec.get("obb"),
                                angle_deg=float(rec.get("angle_deg") or 0.0),
                            )
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                # I-M1: manual masks pass the same border barrier as auto
                # masks, including ring-like outlines of bubbles that have
                # no box geometry inside the manual mask itself.
                mask, protect_mask = clip_mask_to_bubble_borders(mask, rim_boxes, image)
                if not cv2.countNonZero(mask):
                    continue
            manual_started = time.perf_counter()
            clean_image = self.inpainter.inpaint_mask(
                clean_image.copy(), mask, force_lama=force_lama,
                protect_mask=(protect_mask.astype(np.uint8) * 255 if protect_mask is not None else None),
            )
            manual_ms += (time.perf_counter() - manual_started) * 1000.0
            for name, value in self.inpainter.last_metrics().items():
                metrics["manual_inpaint"][name] = metrics["manual_inpaint"].get(name, 0) + int(value)
            page_data[field] = path.as_posix()

        if image is not None:
            self._restore_preserve_pixels(clean_image, image, preserve_regions)
            self._apply_restore_mask(clean_image, image, processed_dir, img_path)
        # Verify final pixels after deferred AI and manual layers, not the preliminary artifact.
        from app.inpaint.cleanup_verification import verify_cleanup
        verify_cleanup(page_data, image, clean_image, preserve_regions)
        from app.render.balloon_layout import plan_balloon_regions
        allow_merge = bool(page_data.pop("_allow_multi_box_balloon_merge", True))
        page_data["balloons"] = plan_balloon_regions(
            image, clean_image, page_data.get("boxes") or [],
            core=page_data.pop("_core_bounds", None), preserve_regions=preserve_regions or (),
            allow_multi_box_merge=allow_merge,
        )
        write_started = time.perf_counter()
        write_image(Path(page_data["tmp_clean"]), clean_image)
        timings["write"] += round((time.perf_counter() - write_started) * 1000.0, 3)
        timings["manual_inpaint"] = round(manual_ms, 3)
        timings["total"] += round((time.perf_counter() - started) * 1000.0, 3)

    def _detect_page_fast(
        self,
        img_path: Path,
        *,
        existing_boxes: list[dict] | None = None,
        stitch_core: dict | None = None,
        supplemental_detections: list[BubbleBox] | None = None,
        seam_context_unavailable: bool = False,
        detector=None,
    ) -> dict:
        """Fast Kiuyha-only detection (0 CTD calls, 0 inpaint) before Pass 1."""
        from app.ocr.visual_metadata import sample_source_text_color_profile, set_source_color

        active_detector = detector if detector is not None else self.detector
        image = read_image(img_path)

        core_bounds: tuple[int, int] | None = None
        if isinstance(stitch_core, dict):
            try:
                core_y1 = max(0, min(int(stitch_core.get("core_y1", 0)), image.shape[0]))
                core_y2 = max(core_y1, min(int(stitch_core.get("core_y2", image.shape[0])), image.shape[0]))
            except (TypeError, ValueError):
                core_y1, core_y2 = 0, image.shape[0]
            if core_y2 > core_y1:
                core_bounds = (core_y1, core_y2)

        detect_fn = getattr(active_detector, "detect_fast_boxes", None)
        if not callable(detect_fn):
            detect_fn = active_detector.detect

        use_core_detector = (
            core_bounds is not None
            and core_bounds != (0, image.shape[0])
            and not seam_context_unavailable
        )
        if use_core_detector:
            core_y1, core_y2 = core_bounds
            core_image = image[core_y1:core_y2, :]
            detected = [self._shift_detection_y(box, core_y1) for box in detect_fn(core_image)]
        else:
            detected = detect_fn(image)

        detected = _merge_supplemental_seam_detections(
            detected,
            supplemental_detections,
            use_core_detector=use_core_detector,
            core_bounds=core_bounds,
            image_height=image.shape[0],
        )

        existing_boxes = copy.deepcopy(existing_boxes or [])
        detector_records: list[dict] = []
        for b in detected:
            rec = {
                "x1": int(b.x1), "y1": int(b.y1), "x2": int(b.x2), "y2": int(b.y2),
                "confidence": float(b.confidence),
                "mask": encode_mask(b.mask) if b.mask is not None else None,
                "letters_mask": encode_mask(_letters_u8(getattr(b, "letters", None))),
                "bubble_mask": copy.deepcopy(getattr(b, "bubble_mask", None)),
                "source_model": b.source_model,
                "class_id": int(b.class_id),
                "class_name": b.class_name,
                "semantic_type": b.semantic_type,
                "mask_source": b.mask_source,
                "safe_to_inpaint": bool(b.safe_to_inpaint),
                "ocr_eligible": bool(b.ocr_eligible),
                "needs_review": bool(b.needs_review),
                "source_role": b.source_role,
                "deferred_reason": b.deferred_reason,
            }
            if getattr(b, "split_primary", False) and getattr(b, "split_parent", None):
                rec["_split_primary"] = True
                rec["_split_parent"] = [int(v) for v in b.split_parent]
            if core_bounds is not None:
                cy1, cy2 = core_bounds
                if rec["y2"] <= cy1 or rec["y1"] >= cy2:
                    rec["overlap_context_only"] = True
                    rec["ocr_eligible"] = False
            if rec.get("ocr_eligible"):
                profile = sample_source_text_color_profile(image, rec, None)
                if profile:
                    set_source_color(rec, profile)
            detector_records.append(rec)

        assign_stable_detector_box_ids(detector_records, existing_boxes)
        for rec in detector_records:
            rec.pop("_split_primary", None)
            rec.pop("_split_parent", None)
        manual_boxes = [b for b in existing_boxes if isinstance(b, dict) and b.get("manual")]
        return {
            "boxes": detector_records + manual_boxes,
            "detect_fast_done": True,
            "detect_pipeline_fingerprint": compute_detect_pipeline_fingerprint(active_detector),
        }

    def _process_page(
        self,
        img_path: Path,
        processed_dir: Path,
        preserve_regions: list[dict] | None = None,
        existing_boxes: list[dict] | None = None,
        stitch_core: dict | None = None,
        supplemental_detections: list[BubbleBox] | None = None,
        seam_context_unavailable: bool = False,
        screen=None,
        defer_chapter_ai: bool = False,
        detector=None,
        pipeline_profile=None,
        pre_detected: bool = False,
        pass15_save_filter=None,
    ) -> dict:
        started_at = time.perf_counter()
        if pipeline_profile is None:
            # Legacy callers omit the profile for manhwa; default explicitly
            # so profile inpaint kwargs (bubble rim guard) still apply.
            from app.pipelines import MANHWA_PROFILE

            pipeline_profile = MANHWA_PROFILE
        active_detector = detector if detector is not None else self.detector
        read_started_at = started_at
        image = read_image(img_path)
        read_ms = (time.perf_counter() - read_started_at) * 1000.0

        core_bounds: tuple[int, int] | None = None
        if isinstance(stitch_core, dict):
            try:
                core_y1 = max(0, min(int(stitch_core.get("core_y1", 0)), image.shape[0]))
                core_y2 = max(core_y1, min(int(stitch_core.get("core_y2", image.shape[0])), image.shape[0]))
            except (TypeError, ValueError):
                core_y1, core_y2 = 0, image.shape[0]
            if core_y2 > core_y1:
                core_bounds = (core_y1, core_y2)

        use_core_detector = (
            core_bounds is not None
            and core_bounds != (0, image.shape[0])
            and not seam_context_unavailable
        )
        detect_started_at = time.perf_counter()
        use_deferred_ctd = bool(pre_detected)
        if use_deferred_ctd:
            # Boxes already exist from the detect stage (Kiuyha-fast or Manga
            # pre-detect) and Pass 1 has populated preserve_regions /
            # pass1_skip_clean. Run deferred CTD ONLY on surviving kiuyha_fast
            # boxes, and skip all preserved/skipped boxes before inpainting.
            existing_boxes_copy = copy.deepcopy(existing_boxes or [])
            preserve_holder = {"preserve_regions": preserve_regions or []}
            non_manual = [
                b for b in existing_boxes_copy
                if isinstance(b, dict) and not b.get("manual")
            ]
            # Optional Pass 1.5 save filter (off by default): a vision
            # model numbers the Kiuyha boxes and returns {"save": [...]};
            # non-saved boxes get pass1_skip_clean so no CTD mask is built
            # and LaMa never cleans them. Fail-open on any error.
            from app.translation import pass15_save as _p15
            _p15_filter = pass15_save_filter if callable(pass15_save_filter) else getattr(self, "pass15_save_filter", None)
            if _p15.enabled() and non_manual and not callable(_p15_filter):
                # Enabled but unwired must not look like a working filter.
                logger.error(
                    "MANGA_PASS15_SAVE is on but no pass15_save_filter is "
                    "wired on the pipeline; Pass 1.5 is inert for this page"
                )
            if _p15.enabled() and callable(_p15_filter) and non_manual:
                try:
                    _save = _p15_filter(image, non_manual)
                    if _save is not None:
                        _p15.apply_save(non_manual, list(_save))
                except Exception:
                    logger.exception(
                        "Pass 1.5 save filter failed; keeping all boxes (fail-open)"
                    )
            to_seg_indices: list[int] = []
            to_seg_boxes: list[BubbleBox] = []
            ink_only_indices: set[int] = set()
            can_segment = hasattr(active_detector, "segment_boxes")
            for idx_b, rec in enumerate(non_manual):
                if rec.get("removed") or rec.get("overlap_context_only"):
                    continue
                if geometry_in_preserve_regions(preserve_holder, rec):
                    # Preserved boxes are never inpainted, but they still
                    # need CTD letters: the preserve region protects that
                    # ink, not its whole rect (ch2 p15 rect restore
                    # revived dialogue inside the rect).
                    if can_segment and decode_mask_value(rec.get("letters_mask")) is None:
                        ink_only_indices.add(idx_b)
                    else:
                        continue
                elif rec.get("pass1_skip_clean"):
                    continue
                elif not can_segment or (
                    rec.get("mask_source") != "kiuyha_fast"
                    and rec.get("safe_to_inpaint")
                    and rec.get("mask")
                    and not _is_merged_display_record(rec)
                ):
                    continue
                to_seg_indices.append(idx_b)
                to_seg_boxes.append(
                    BubbleBox(
                        int(rec["x1"]), int(rec["y1"]), int(rec["x2"]), int(rec["y2"]),
                        float(rec.get("confidence", 1.0)),
                        None,
                        source_model=str(rec.get("source_model") or "kiuyha"),
                        class_id=int(rec.get("class_id") or 0),
                        class_name=str(rec.get("class_name") or "text"),
                        semantic_type=str(rec.get("semantic_type") or "free_text"),
                        mask_source=str(rec.get("mask_source") or "kiuyha_fast"),
                        safe_to_inpaint=False,
                        ocr_eligible=bool(rec.get("ocr_eligible", True)),
                        source_role=str(rec.get("source_role") or "text_proposal"),
                        bubble_mask=rec.get("bubble_mask"),
                    )
                )
            all_non_manual_cores = [
                (int(rec["x1"]), int(rec["y1"]), int(rec["x2"]), int(rec["y2"]))
                for rec in non_manual
                if all(k in rec for k in ("x1", "y1", "x2", "y2"))
            ]
            if to_seg_boxes and can_segment:
                import inspect
                seg_params = inspect.signature(active_detector.segment_boxes).parameters
                if "all_page_cores" in seg_params:
                    segmented = active_detector.segment_boxes(
                        image, to_seg_boxes, all_page_cores=all_non_manual_cores
                    )
                else:
                    segmented = active_detector.segment_boxes(image, to_seg_boxes)
            else:
                segmented = []
            detector_metrics = active_detector.last_metrics() if to_seg_boxes else {}
            detect_ms = (time.perf_counter() - detect_started_at) * 1000.0
            # No screen() on the deferred path (review 3 P2.5 trade-off):
            # Pass 1 already classified SFX/title/skip and those boxes are
            # excluded above; screening kept boxes again risks removing
            # dialogue. The residual page-leftover net below stays ON.
            screen_ms = 0.0
            art: set[int] = set()
            existing_boxes = existing_boxes_copy
            detector_records = []
            seg_by_idx = dict(zip(to_seg_indices, segmented))
            for idx_b, rec in enumerate(non_manual):
                is_skipped = bool(
                    rec.get("removed")
                    or rec.get("overlap_context_only")
                    or rec.get("pass1_skip_clean")
                    or geometry_in_preserve_regions(preserve_holder, rec)
                )
                extra_records: list[dict] = []
                if idx_b in seg_by_idx:
                    pieces = _segment_pieces(seg_by_idx[idx_b])
                    if idx_b in ink_only_indices:
                        seg = next(
                            (piece for piece in pieces
                             if getattr(piece, "letters", None) is not None),
                            None,
                        )
                        if seg is not None:
                            rec["_preserve_letters"] = _letters_u8(seg.letters)
                            rec["_preserve_letters_rect"] = (
                                int(seg.x1), int(seg.y1), int(seg.x2), int(seg.y2)
                            )
                        rec["_mask_array"] = None
                        rec["_letters_array"] = None
                        rec["safe_to_inpaint"] = False
                    elif pieces:
                        # The enclosed dialogue piece inherits the stored
                        # record (and its translation link); sibling pieces
                        # become fresh records with no inherited identity.
                        primary = next(
                            (piece for piece in pieces
                             if getattr(piece, "split_primary", False)),
                            None,
                        )
                        if primary is None:
                            primary = next(
                                (piece for piece in pieces
                                 if isinstance(getattr(piece, "bubble_mask", None), dict)
                                 and piece.bubble_mask.get("kind") == "bubble"),
                                pieces[0],
                            )
                        _apply_segment_piece(rec, primary)
                        for piece in pieces:
                            if piece is primary:
                                continue
                            extra = {
                                key: copy.deepcopy(value)
                                for key, value in rec.items()
                                if key not in (
                                    "id", "mask", "letters_mask", "bubble_mask",
                                    "_mask_array", "_letters_array", "_core",
                                    "angle_deg", "obb", "ocr_text",
                                    "ocr_color_profile", "ocr_text_color",
                                    "geometry_overridden", "detector_anchor",
                                )
                            }
                            _apply_segment_piece(extra, piece)
                            extra_records.append(extra)
                    else:
                        rec["_mask_array"] = None
                        rec["_letters_array"] = None
                        rec["safe_to_inpaint"] = False
                        rec["needs_review"] = True
                        rec["deferred_reason"] = "missing_glyph_mask"
                else:
                    rec["_mask_array"] = None if is_skipped else decode_mask_value(rec.get("mask"))
                    rec["_letters_array"] = None if is_skipped else decode_mask_value(rec.get("letters_mask"))
                    if is_skipped:
                        rec["safe_to_inpaint"] = False
                detector_records.append(rec)
                detector_records.extend(extra_records)
            detected = []
        else:
            if use_core_detector:
                core_y1, core_y2 = core_bounds
                core_image = image[core_y1:core_y2, :]
                detected = [
                    self._shift_detection_y(box, core_y1)
                    for box in active_detector.detect(core_image)
                ]
            else:
                detected = active_detector.detect(image)
            detector_metrics = active_detector.last_metrics()

            detected = _merge_supplemental_seam_detections(
                detected,
                supplemental_detections,
                use_core_detector=use_core_detector,
                core_bounds=core_bounds,
                image_height=image.shape[0],
            )
            detect_ms = (time.perf_counter() - detect_started_at) * 1000.0
            screen_started_at = time.perf_counter()
            art = screen(image, detected) if screen is not None and detected else set()
            screen_ms = (time.perf_counter() - screen_started_at) * 1000.0

            existing_boxes = copy.deepcopy(existing_boxes or [])
            detector_records = [
                {
                    "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2,
                    "confidence": b.confidence, "_mask_array": b.mask,
                    "_letters_array": _letters_u8(getattr(b, "letters", None)),
                    "bubble_mask": copy.deepcopy(getattr(b, "bubble_mask", None)),
                    "_core": b.core,
                    "source_model": b.source_model, "class_id": b.class_id,
                    "class_name": b.class_name, "semantic_type": b.semantic_type,
                    "mask_source": b.mask_source, "safe_to_inpaint": bool(b.safe_to_inpaint),
                    "ocr_eligible": bool(b.ocr_eligible), "needs_review": bool(b.needs_review),
                    "source_role": b.source_role, "deferred_reason": b.deferred_reason,
                    **(
                        {
                            "angle_deg": round(float(b.angle_deg), 2),
                            **(
                                {"obb": [[int(p[0]), int(p[1])] for p in b.obb]}
                                if getattr(b, "obb", None) and len(b.obb) == 4
                                else {}
                            ),
                        }
                        if abs(float(getattr(b, "angle_deg", 0.0) or 0.0)) > 1.0
                        else {}
                    ),
                }
                for b in detected
            ]
            for rec, b in zip(detector_records, detected):
                if getattr(b, "split_primary", False) and getattr(b, "split_parent", None):
                    rec["_split_primary"] = True
                    rec["_split_parent"] = [int(v) for v in b.split_parent]
            for index in art:
                detector_records[index]["removed"] = True
                detector_records[index]["screened_art"] = True

        from app.ocr.visual_metadata import sample_source_text_color_profile, set_source_color

        assign_stable_detector_box_ids(detector_records, existing_boxes)
        for rec in detector_records:
            rec.pop("_split_primary", None)
            rec.pop("_split_parent", None)
        old_by_id = {str(b.get("id")): b for b in existing_boxes if isinstance(b, dict) and b.get("id")}
        recovered = {}
        for box_id, old in old_by_id.items():
            if not old.get("ai_recovered") or old.get("manual"):
                continue
            mask = decode_mask_value(old.get("mask"))
            size = (int(old["y2"]) - int(old["y1"]), int(old["x2"]) - int(old["x1"]))
            verified = bool(old.get("safe_to_inpaint") and mask is not None
                            and mask.shape == size and np.any(mask) and not fills_rectangle(mask))
            record = {**old, "_mask_array": mask if verified else None,
                      "_letters_array": decode_mask_value(old.get("letters_mask")),
                      "safe_to_inpaint": verified}
            if not verified and not old.get("removed"):
                record.update(needs_review=True, deferred_reason="missing_glyph_mask")
            recovered[box_id] = record
        detector_records = [recovered.pop(str(record["id"]), record) for record in detector_records]
        detector_records.extend(recovered.values())

        effective_boxes: list[BubbleBox] = []
        inpainted_records: list[dict] = []
        for record in detector_records:
            old = old_by_id.get(str(record.get("id")))
            if old is not None:
                if old.get("removed") and not old.get("screened_art"):
                    record["removed"] = True
                if old.get("geometry_overridden"):
                    record["geometry_overridden"] = True
                    if isinstance(old.get("detector_anchor"), dict):
                        record["detector_anchor"] = copy.deepcopy(old["detector_anchor"])
                    for key in ("x1", "y1", "x2", "y2"):
                        record[key] = int(old[key])
                    record["safe_to_inpaint"] = bool(record.get("safe_to_inpaint")
                        and record.get("_mask_array") is not None and np.any(record["_mask_array"]))
                    record["ocr_eligible"] = True
                    record["needs_review"] = True
                    record.pop("deferred_reason", None)

            if core_bounds is not None:
                core_y1, core_y2 = core_bounds
                record_y1 = int(record["y1"])
                record_y2 = int(record["y2"])
                overlap_only = record_y2 <= core_y1 or record_y1 >= core_y2
                if overlap_only:
                    record["overlap_context_only"] = True
                    record["ocr_eligible"] = False
                else:
                    record.pop("overlap_context_only", None)

            skip_auto_overlap_inpaint = bool(
                record.get("overlap_context_only")
                and not record.get("geometry_overridden")
            )
            if not record.get("removed") and record.get("ocr_eligible"):
                profile = sample_source_text_color_profile(image, record, None)
                if profile:
                    set_source_color(record, profile)
            if (
                not record.get("removed")
                and not skip_auto_overlap_inpaint
                and not record.get("deferred_reason")
                and record.get("safe_to_inpaint")
            ):
                _effective = BubbleBox(
                    int(record["x1"]), int(record["y1"]), int(record["x2"]), int(record["y2"]),
                    float(record.get("confidence", 1.0)), record.get("_mask_array"),
                    source_model=str(record.get("source_model") or "unknown"),
                    class_id=int(record.get("class_id") or 0),
                    class_name=str(record.get("class_name") or "unknown"),
                    semantic_type=str(record.get("semantic_type") or "unknown"),
                    mask_source=str(record.get("mask_source") or "none"),
                    safe_to_inpaint=True, ocr_eligible=bool(record.get("ocr_eligible")),
                    needs_review=bool(record.get("needs_review")),
                    source_role=str(record.get("source_role") or "unknown"),
                    deferred_reason=record.get("deferred_reason"),
                    letters=record.get("_letters_array"), bubble_mask=record.get("bubble_mask"),
                    core=None if record.get("geometry_overridden") else record.get("_core"),
                    obb=record.get("obb"),
                    angle_deg=float(record.get("angle_deg") or 0.0),
                )
                if record.get("geometry_overridden") or record.get("ai_recovered"):
                    _effective.allow_rectangle_fallback = False
                elif _prepare_panel_fill(image, _effective, record.get("_letters_array")):
                    record["_mask_array"] = _effective.mask
                    record["mask_source"] = PANEL_INK_MASK
                effective_boxes.append(_effective)
                inpainted_records.append(record)

        for old in existing_boxes:
            if not isinstance(old, dict) or not old.get("manual") or old.get("removed"):
                continue
            box_h = int(old.get("y2", 0)) - int(old.get("y1", 0))
            box_w = int(old.get("x2", 0)) - int(old.get("x1", 0))
            if box_h <= 0 or box_w <= 0:
                continue
            mask_arr = decode_mask_value(old.get("mask"))
            if mask_arr is not None and mask_arr.shape != (box_h, box_w):
                try:
                    mask_arr = cv2.resize(mask_arr, (box_w, box_h), interpolation=cv2.INTER_NEAREST)
                except Exception:
                    mask_arr = None
            manual_box = BubbleBox(
                int(old["x1"]), int(old["y1"]), int(old["x2"]), int(old["y2"]),
                float(old.get("confidence", 1.0)), mask_arr,
            )
            manual_box.allow_rectangle_fallback = not old.get("ai_recovered")
            effective_boxes.append(manual_box)

        if preserve_regions:
            from app.preserve_ink import attach_preserve_ink, preserve_ink_mask

            claimed = [
                ((int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])),
                 r.get("_mask_array"))
                for r in inpainted_records
                if r.get("_mask_array") is not None
            ]
            for region in preserve_regions:
                if not isinstance(region, dict) or preserve_ink_mask(region) is not None:
                    continue
                for rec in detector_records:
                    letters = rec.get("_preserve_letters")
                    letters_rect = rec.get("_preserve_letters_rect")
                    if letters is None:
                        letters = rec.get("_letters_array")
                        if letters is None:
                            letters = decode_mask_value(rec.get("letters_mask"))
                        letters_rect = (
                            int(rec["x1"]), int(rec["y1"]),
                            int(rec["x2"]), int(rec["y2"]),
                        ) if letters is not None else None
                    if letters is None or letters_rect is None:
                        continue
                    if not geometry_in_preserve_regions(
                        {"preserve_regions": [region]},
                        {"x1": letters_rect[0], "y1": letters_rect[1],
                         "x2": letters_rect[2], "y2": letters_rect[3]},
                    ) and not geometry_in_preserve_regions(
                        {"preserve_regions": [region]}, rec
                    ):
                        continue
                    if attach_preserve_ink(region, letters, letters_rect, claimed):
                        break

        auto_inpaint_started_at = time.perf_counter()
        deferred_ai_items: list[dict] | None = [] if defer_chapter_ai else None
        # I-M1: always pass the profile inpaint kwargs (both manga and
        # manhwa enable the bubble rim guard); an any() gate here silently
        # dropped clamp_compact_bubbles for all-False profiles.
        inpaint_opts = (
            pipeline_profile.inpaint_kwargs() if pipeline_profile is not None else {}
        )
        if not effective_boxes and use_deferred_ctd:
            # 0 kept boxes after Pass 1 (empty slice or pure SFX/skip): copy original in ~2ms!
            clean_image = image.copy()
            auto_inpaint_metrics = {}
        elif deferred_ai_items is not None:
            clean_image = self.inpainter.inpaint(
                image,
                effective_boxes,
                protected_regions=preserve_regions,
                deferred_ai_items=deferred_ai_items,
                **inpaint_opts,
            )
            auto_inpaint_metrics = self.inpainter.last_metrics()
        else:
            clean_image = self.inpainter.inpaint(
                image,
                effective_boxes,
                protected_regions=preserve_regions,
                **inpaint_opts,
            )
            auto_inpaint_metrics = self.inpainter.last_metrics()
        deferred_regions_for_skip = [
            {"x1": c[0], "y1": c[1], "x2": c[2], "y2": c[3]}
            for item in (deferred_ai_items or [])
            for c in (item["crop_box"],)
        ]
        second_pass_boxes = 0
        residual_rounds = 0
        residual_pixels = 0
        seen: set[tuple[int, int, int, int]] = set()
        leftover_targets = effective_boxes
        def _run_leftover_pass(pass_boxes: list[BubbleBox]) -> None:
            nonlocal clean_image, residual_rounds, residual_pixels, second_pass_boxes
            residual_rounds += 1
            residual_pixels += sum(
                int(np.count_nonzero(box.mask > 127))
                for box in pass_boxes if box.mask is not None
            )
            seen.update((box.x1, box.y1, box.x2, box.y2) for box in pass_boxes)
            second_pass_boxes += len(pass_boxes)
            if deferred_ai_items is None:
                clean_image = self.inpainter.inpaint(
                    clean_image, pass_boxes, protected_regions=preserve_regions, **inpaint_opts
                )
            else:
                before = len(deferred_ai_items)
                clean_image = self.inpainter.inpaint(
                    clean_image, pass_boxes, protected_regions=preserve_regions,
                    deferred_ai_items=deferred_ai_items, **inpaint_opts,
                )
                deferred_regions_for_skip.extend(
                    {"x1": c[0], "y1": c[1], "x2": c[2], "y2": c[3]}
                    for item in deferred_ai_items[before:]
                    for c in (item["crop_box"],)
                )
            for box in pass_boxes:
                _fold_leftover(inpainted_records, box)

        for _ in range(LEFTOVER_PASSES if effective_boxes else 0):
            candidates = [box for box in active_detector.leftover_boxes(clean_image, leftover_targets)
                         if not geometry_in_preserve_regions({"preserve_regions": preserve_regions},
                             {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2})
                         and not geometry_in_preserve_regions({"preserve_regions": deferred_regions_for_skip},
                             {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2})
                         and (box.x1, box.y1, box.x2, box.y2) not in seen]
            from app.inpaint.cleanup_verification import residual_gated_reclean_boxes

            leftovers = residual_gated_reclean_boxes(
                image, clean_image, candidates, leftover_targets,
                preserve_regions=preserve_regions or (),
            )
            leftovers = [
                box for box in leftovers
                if (box.x1, box.y1, box.x2, box.y2) not in seen
                and not geometry_in_preserve_regions(
                    {"preserve_regions": deferred_regions_for_skip},
                    {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2},
                )
            ]
            if not leftovers:
                break
            seen.update((box.x1, box.y1, box.x2, box.y2) for box in candidates)
            _run_leftover_pass(leftovers)
            leftover_targets = leftovers

        if LEFTOVER_PASSES and residual_rounds < 2 and hasattr(active_detector, "page_leftover_boxes"):
            from app.inpaint.cleanup_verification import residual_gated_reclean_boxes

            page_cands = [
                box for box in active_detector.page_leftover_boxes(clean_image)
                if not geometry_in_preserve_regions({"preserve_regions": preserve_regions},
                    {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2})
                and not geometry_in_preserve_regions({"preserve_regions": deferred_regions_for_skip},
                    {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2})
                and (box.x1, box.y1, box.x2, box.y2) not in seen
            ]
            if page_cands:
                # Pass effective_boxes as targets so bubble_mask metadata can be inherited,
                # skipping non-candidate targets so only page_cands rectangles run.
                page_leftovers = [
                    box for box in residual_gated_reclean_boxes(
                        image, clean_image, page_cands, effective_boxes,
                        preserve_regions=preserve_regions or (),
                    )
                    if box.source_model == "page_post_clean_rescue"
                    or any(
                        box.x1 == c.x1 and box.y1 == c.y1 and box.x2 == c.x2 and box.y2 == c.y2
                        for c in page_cands
                    )
                ]
                page_leftovers = [
                    box for box in page_leftovers
                    if (box.x1, box.y1, box.x2, box.y2) not in seen
                    and not geometry_in_preserve_regions(
                        {"preserve_regions": deferred_regions_for_skip},
                        {"x1": box.x1, "y1": box.y1, "x2": box.x2, "y2": box.y2},
                    )
                ]
                if page_leftovers:
                    _run_leftover_pass(page_leftovers)
        auto_inpaint_ms = (time.perf_counter() - auto_inpaint_started_at) * 1000.0

        tmp_clean_path = processed_dir / f"clean_{img_path.name}.{uuid.uuid4().hex[:12]}.tmp.png"

        decision_fields = (
            "x1", "y1", "x2", "y2", "confidence", "source_model",
            "source_role", "class_name", "semantic_type", "deferred_reason",
        )
        unverified_regions = [
            {k: record.get(k) for k in decision_fields}
            for record in detector_records
            if (record.get("needs_review") or not record.get("safe_to_inpaint"))
            and not geometry_in_preserve_regions({"preserve_regions": preserve_regions}, record)
        ]
        deferred_regions = [
            {k: record.get(k) for k in decision_fields}
            for record in detector_records
            if record.get("deferred_reason")
            and not geometry_in_preserve_regions({"preserve_regions": preserve_regions}, record)
        ]
        detection_issues = []
        if seam_context_unavailable:
            detection_issues.append("seam_context_unavailable")
        if unverified_regions:
            detection_issues.append("unverified_regions")
        if deferred_regions:
            detection_issues.append("deferred_regions")
        if not detector_records:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) > DETECTION_CONTENT_STD_MIN:
                detection_issues.append("content_heavy_zero_box")
        detection_state = "needs_review" if detection_issues else "verified"
        inpainter = self.inpainter
        inpaint_model_path = getattr(inpainter, "lama_model_path", None)
        inpaint_session_loaded = bool(getattr(inpainter, "session_loaded", False))
        inpaint_dynamic = bool(
            getattr(inpainter, "dynamic_lama", False)
            if inpaint_session_loaded
            else getattr(inpainter, "_prefer_dynamic", False)
        )
        serialized_inference = bool(
            getattr(inpainter, "serialized_inference", not inpaint_dynamic)
        )
        processing_metrics = {
            "timing_ms": {
                "read": round(read_ms, 3),
                "detect": round(detect_ms, 3),
                "screen": round(screen_ms, 3),
                "auto_inpaint": round(auto_inpaint_ms, 3),
                "manual_inpaint": 0.0,
                "write": 0.0,
                "total": round((time.perf_counter() - started_at) * 1000.0, 3),
            },
            "detector": {
                **detector_metrics,
                "records": len(detector_records),
                "authorized": len(effective_boxes),
                "review_only": len(unverified_regions),
                "deferred": len(deferred_regions),
                "second_pass_boxes": second_pass_boxes,
                "residual_reclean_rounds": residual_rounds,
                "residual_pixels": residual_pixels,
                "screened_art": len(art),
            },
            "auto_inpaint": auto_inpaint_metrics,
            "manual_inpaint": {},
            "model": {
                "active": Path(inpaint_model_path).name if inpaint_model_path else None,
                "dynamic": inpaint_dynamic,
                "serialized_inference": serialized_inference,
                "serialization_scope": (
                    "global" if serialized_inference else None
                ),
                "session_loaded": inpaint_session_loaded,
            },
        }

        res = {
            "tmp_clean": tmp_clean_path.as_posix(),
            "boxes": [
                {
                    **{k: v for k, v in record.items() if k not in ("_mask_array", "_letters_array", "_core",
                                              "_preserve_letters", "_preserve_letters_rect")},
                    "mask": encode_mask(record.get("_mask_array")),
                    "letters_mask": encode_mask(record.get("_letters_array")),
                }
                for record in detector_records
            ],
            "balloons": [],
            "preserve_regions": copy.deepcopy(preserve_regions) if preserve_regions is not None else None,
            "_core_bounds": core_bounds,
            "_allow_multi_box_balloon_merge": bool(
                getattr(pipeline_profile, "allow_multi_box_balloon_merge", True)
            ),
            "detection_state": detection_state,
            "detection_issues": detection_issues,
            "unverified_regions": unverified_regions,
            "deferred_regions": deferred_regions,
            "residue_regions": [],
            "residue_checked": False,
            "cleanup_verified": False,
            "detect_fast_done": not use_deferred_ctd or not any(
                record.get("deferred_reason") == "missing_glyph_mask"
                and not record.get("removed")
                and not record.get("pass1_skip_clean")
                for record in detector_records
            ),
            "needs_review": bool(detection_issues),
            "clean_pipeline_fingerprint": compute_clean_pipeline_fingerprint(active_detector, self.inpainter),
            "processing_metrics": processing_metrics,
        }
        try:
            if deferred_ai_items:
                write_started = time.perf_counter()
                write_image(tmp_clean_path, clean_image)
                write_ms = round((time.perf_counter() - write_started) * 1000.0, 3)
                processing_metrics["timing_ms"]["write"] = write_ms
                processing_metrics["timing_ms"]["total"] += write_ms
                res["_deferred_ai"] = deferred_ai_items
                res["_img_path"] = img_path.as_posix()
                res["_preserve_regions"] = preserve_regions or []
            else:
                self._write_page_cleanup(res, image, clean_image, img_path, processed_dir, preserve_regions)
        except Exception:
            self._discard_page_temporaries(res)
            raise
        return res
