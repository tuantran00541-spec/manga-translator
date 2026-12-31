"""Isolated Manhwa/Webtoon pipeline profile, ingest slicing, and seam helpers.

All existing Manhwa/Webtoon behavior is encapsulated here so downstream format
additions (e.g. Manga RTL pages) cannot disturb Manhwa defaults, detector
settings, webtoon slicing, shared-seam context, or global-seam rendering.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.detector.boxes import BubbleBox, apply_final_nms
from app.detector.bubble_mask import shift_bubble_mask
from app.downloader.slicer import slice_image, slice_webtoon_sequence
from app.image_io import read_image
from app.logging_config import logger
from app.parameters import DETECTOR_FINAL_NMS_IOU, SLICE_OVERLAP_CONTEXT
from app.pipelines.spec import COMIC_FORMAT_MANHWA, DetectorProfile, PipelineProfile


MANHWA_DETECTOR_PROFILE = DetectorProfile(
    key=COMIC_FORMAT_MANHWA,
    model_path=None,  # Resolves live app.config.KIUYHA_TEXT_MODEL
    conf_threshold=None,
    max_detect_width=None,
    allow_end2end_contract=False,
    use_global_s4_env=True,
)

MANHWA_PROFILE = PipelineProfile(
    key=COMIC_FORMAT_MANHWA,
    slice_mode="webtoon",
    use_shared_seam=True,
    use_global_seam=True,
    allow_multi_box_balloon_merge=False,
    clamp_compact_bubble_masks=False,
    fill_flat_bubble_interiors=False,
    reconstruct_broken_bubble_rims=False,
    mask_l1_sibling_regions=False,
    patterned_bg_halo=False,
    compact_word_floor=False,
    reading_order="ltr_ttb",
    inpaint_mode="webtoon_lama_x3",
    detector=MANHWA_DETECTOR_PROFILE,
)


def ingest_webtoon_pages(
    raw_paths: list[Path],
    sliced_dir: Path,
    *,
    text_detector: "KiuyhaTextDetector | None" = None,
) -> list[dict]:
    """Slice raw Manhwa strips into seam-aware vertical slices with stitch_core metadata."""
    if len(raw_paths) == 1:
        sequenced = [
            (
                0,
                slice_image(
                    raw_paths[0],
                    sliced_dir,
                    "000",
                    return_metadata=True,
                    text_detector=text_detector,
                ),
            )
        ]
    elif raw_paths:
        sequenced = slice_webtoon_sequence(
            raw_paths, sliced_dir, text_detector=text_detector
        )
    else:
        sequenced = []

    pages: list[dict] = []
    slice_counters: dict[int, int] = {}
    for source_index, slice_items in sequenced:
        for slice_item in slice_items:
            slice_index = slice_counters.get(source_index, 0)
            slice_counters[source_index] = slice_index + 1
            if isinstance(slice_item, dict):
                slice_path = Path(slice_item["path"])
                stitch_core = {
                    k: slice_item.get(k)
                    for k in (
                        "source_y1",
                        "source_y2",
                        "core_y1",
                        "core_y2",
                        "core_source_y1",
                        "core_source_y2",
                        "unsafe_before",
                        "unsafe_after",
                        "source_height",
                    )
                }
            else:
                slice_path = Path(slice_item)
                stitch_core = None
            page: dict = {
                "original": slice_path.as_posix(),
                "clean": None,
                "boxes": [],
                "skipped": False,
                "process_required": True,
                "preserve_regions": [],
                "source_page": source_index,
                "slice_index": slice_index,
            }
            if isinstance(slice_item, dict):
                try:
                    width = int(slice_item.get("width") or 0)
                    height = int(slice_item.get("height") or 0)
                except (TypeError, ValueError):
                    width = height = 0
                if width > 0:
                    page["width"] = width
                if height > 0:
                    page["height"] = height
            if stitch_core is not None:
                page["stitch_core"] = stitch_core
            pages.append(page)
    return pages


def map_seam_detection_to_page(
    box: BubbleBox,
    *,
    seam_source_y1: int,
    page_source_y1: int,
    page_height: int,
) -> BubbleBox | None:
    """Project a detection from a shared seam strip into an adjacent slice's coordinates."""
    source_y1 = int(seam_source_y1) + int(box.y1)
    source_y2 = int(seam_source_y1) + int(box.y2)
    page_source_y2 = int(page_source_y1) + int(page_height)
    clipped_source_y1 = max(source_y1, int(page_source_y1))
    clipped_source_y2 = min(source_y2, page_source_y2)
    if clipped_source_y2 <= clipped_source_y1:
        return None

    clip_top = clipped_source_y1 - source_y1
    clip_bottom = source_y2 - clipped_source_y2
    clipped_mask = box.mask
    if clipped_mask is not None:
        mask_h = clipped_mask.shape[0]
        row_start = max(0, clipped_source_y1 - source_y1)
        row_end = min(mask_h, clipped_source_y2 - source_y1)
        if row_end <= row_start:
            return None
        clipped_mask = clipped_mask[row_start:row_end, :].copy()
        clip_top, clip_bottom = row_start, mask_h - row_end
        clipped_source_y1 = source_y1 + row_start
        clipped_source_y2 = source_y1 + row_end

    clipped_letters = getattr(box, "letters", None)
    if clipped_letters is not None:
        if box.mask is not None and clipped_letters.shape == box.mask.shape:
            mask_end = (
                clipped_letters.shape[0] - clip_bottom
                if clip_bottom
                else clipped_letters.shape[0]
            )
            clipped_letters = clipped_letters[clip_top:mask_end, :].copy()
        elif box.mask is None and clipped_letters.shape[0] == (int(box.y2) - int(box.y1)):
            mask_end = (
                clipped_letters.shape[0] - clip_bottom
                if clip_bottom
                else clipped_letters.shape[0]
            )
            clipped_letters = clipped_letters[clip_top:mask_end, :].copy()
        else:
            clipped_letters = None

    clipped_core = getattr(box, "core", None)
    if clipped_core is not None:
        cx1, cy1, cx2, cy2 = (int(v) for v in clipped_core)
        cy1 = max(int(page_source_y1), int(seam_source_y1) + cy1)
        cy2 = min(page_source_y2, int(seam_source_y1) + cy2)
        clipped_core = (
            cx1,
            cy1 - int(page_source_y1),
            cx2,
            cy2 - int(page_source_y1),
        )
        if clipped_core[3] <= clipped_core[1] or clipped_core[2] <= clipped_core[0]:
            clipped_core = None

    if box.safe_to_inpaint and (clipped_mask is None or not np.any(clipped_mask > 0)):
        return None

    dy = int(seam_source_y1) - int(page_source_y1)
    obb = getattr(box, "obb", None)
    shifted_obb = (
        [[int(pt[0]), int(pt[1]) + dy] for pt in obb]
        if isinstance(obb, (list, tuple)) and len(obb) == 4
        else obb
    )

    return replace(
        box,
        y1=clipped_source_y1 - int(page_source_y1),
        y2=clipped_source_y2 - int(page_source_y1),
        mask=clipped_mask,
        letters=clipped_letters,
        core=clipped_core,
        obb=shifted_obb,
        bubble_mask=shift_bubble_mask(
            box.bubble_mask, 0, dy
        ),
    )


def collect_shared_seam_detections(
    detector: "KiuyhaTextDetector",
    chapter_id: str,
    work_items: list[tuple],
    *,
    max_workers: int = 1,
) -> tuple[dict[int, list[BubbleBox]], set[int], dict[str, float | int]]:
    """Run shared-seam boundary detection across sliced Manhwa strips."""
    consumers: dict[tuple[int, int], list[tuple[int, Path, dict]]] = {}
    unavailable_pages: set[int] = set()
    shared_metrics: dict[str, float | int] = {
        "attempts": 0,
        "failures": 0,
        "wall_ms": 0.0,
        "text_model_ms": 0.0,
    }

    for item in work_items:
        (
            idx,
            img_path,
            _excluded,
            _existing_boxes,
            stitch_core,
            _snapshot,
        ) = item
        if not isinstance(stitch_core, dict):
            continue
        try:
            source_page = int(stitch_core.get("source_page", -1))
        except (TypeError, ValueError):
            source_page = -1
        if source_page < 0:
            try:
                source_page = int(stitch_core["_source_page"])
            except (KeyError, TypeError, ValueError):
                source_page = -1
        try:
            core_source_y1 = int(stitch_core["core_source_y1"])
            core_source_y2 = int(stitch_core["core_source_y2"])
            source_height = int(stitch_core["source_height"])
            source_y1 = int(stitch_core["source_y1"])
            source_y2 = int(stitch_core["source_y2"])
            core_y1 = int(stitch_core["core_y1"])
            core_y2 = int(stitch_core["core_y2"])
        except (KeyError, TypeError, ValueError):
            if stitch_core.get("unsafe_before") or stitch_core.get("unsafe_after"):
                unavailable_pages.add(idx)
            continue
        if source_page < 0 or source_y2 <= source_y1 or core_y2 <= core_y1:
            if stitch_core.get("unsafe_before") or stitch_core.get("unsafe_after"):
                unavailable_pages.add(idx)
            continue

        if bool(stitch_core.get("unsafe_before")) and core_source_y1 > 0:
            consumers.setdefault((source_page, core_source_y1), []).append(
                (idx, img_path, stitch_core)
            )
        if bool(stitch_core.get("unsafe_after")) and core_source_y2 < source_height:
            consumers.setdefault((source_page, core_source_y2), []).append(
                (idx, img_path, stitch_core)
            )

    if not consumers:
        return {}, unavailable_pages, shared_metrics

    by_page: dict[int, list[BubbleBox]] = {}
    seam_jobs = sorted(consumers.items())

    def _detect_one_seam(entry):
        (source_page, cut_y), seam_consumers = entry
        _provider_idx, provider_path, provider_core = seam_consumers[0]
        seam_started_at = time.perf_counter()
        detector_metrics: dict[str, float | int] = {}
        try:
            provider_image = read_image(provider_path)
            provider_source_y1 = int(provider_core["source_y1"])
            provider_h = provider_image.shape[0]
            seam_center = int(cut_y) - provider_source_y1
            seam_local_y1 = max(0, seam_center - SLICE_OVERLAP_CONTEXT)
            seam_local_y2 = min(provider_h, seam_center + SLICE_OVERLAP_CONTEXT)
            if seam_local_y2 <= seam_local_y1:
                raise ValueError("empty seam detector strip")
            seam_image = provider_image[seam_local_y1:seam_local_y2, :]
            seam_source_y1 = provider_source_y1 + seam_local_y1
            seam_boxes = detector.detect(seam_image)
            detector_metrics = detector.last_metrics()
            return (
                source_page,
                cut_y,
                seam_consumers,
                seam_source_y1,
                seam_boxes,
                None,
                (time.perf_counter() - seam_started_at) * 1000.0,
                float(detector_metrics.get("text_model_ms") or 0.0),
            )
        except Exception as exc:
            return (
                source_page,
                cut_y,
                seam_consumers,
                0,
                [],
                exc,
                (time.perf_counter() - seam_started_at) * 1000.0,
                float(detector_metrics.get("text_model_ms") or 0.0),
            )

    seam_workers = max(1, min(int(max_workers or 1), len(seam_jobs)))
    if seam_workers > 1:
        with ThreadPoolExecutor(max_workers=seam_workers, thread_name_prefix="seam-detect") as pool:
            seam_results = list(pool.map(_detect_one_seam, seam_jobs))
    else:
        seam_results = [_detect_one_seam(entry) for entry in seam_jobs]

    for (
        source_page,
        cut_y,
        seam_consumers,
        seam_source_y1,
        seam_boxes,
        exc,
        wall_ms,
        text_ms,
    ) in seam_results:
        shared_metrics["attempts"] = int(shared_metrics["attempts"]) + 1
        shared_metrics["wall_ms"] = float(shared_metrics["wall_ms"]) + wall_ms
        shared_metrics["text_model_ms"] = float(shared_metrics["text_model_ms"]) + text_ms
        if exc is not None:
            shared_metrics["failures"] = int(shared_metrics["failures"]) + 1
            logger.warning(
                "Chapter {} source page {} seam {}: shared context detection failed: {}",
                chapter_id,
                source_page,
                cut_y,
                exc,
            )
            unavailable_pages.update(idx for idx, _path, _core in seam_consumers)
            continue

        for idx, _target_path, target_core in seam_consumers:
            try:
                target_source_y1 = int(target_core["source_y1"])
                target_height = int(target_core["source_y2"]) - target_source_y1
            except (KeyError, TypeError, ValueError):
                unavailable_pages.add(idx)
                continue
            if target_height <= 0:
                unavailable_pages.add(idx)
                continue
            target = by_page.setdefault(idx, [])
            for box in seam_boxes:
                mapped = map_seam_detection_to_page(
                    box,
                    seam_source_y1=seam_source_y1,
                    page_source_y1=target_source_y1,
                    page_height=target_height,
                )
                if mapped is not None:
                    target.append(mapped)

    for idx, boxes in list(by_page.items()):
        by_page[idx] = apply_final_nms(boxes, iou_threshold=DETECTOR_FINAL_NMS_IOU)
    return by_page, unavailable_pages, shared_metrics
