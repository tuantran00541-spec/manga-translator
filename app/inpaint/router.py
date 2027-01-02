"""Shared inpainting execution helpers: manual mask iteration & unified Hybrid API batch apply."""
from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np

from app.inpaint.api_inpaint import composite_api_region, is_unedited_ai_echo
from app.inpaint.clustering import compute_manual_crop_region
from app.logging_config import logger
from app.parameters import (
    MANUAL_DILATION_SCALE,
    MANUAL_MAX_DILATION,
    MANUAL_MIN_DILATION,
)


def iter_manual_mask_components(
    image_shape: tuple[int, int],
    mask: np.ndarray,
    *,
    protect_mask: np.ndarray | None = None,
) -> tuple[int, Iterator[tuple[tuple[int, int, int, int], np.ndarray]]]:
    """Yield ``(crop_box, local_mask)`` for each dilated connected component of a manual mask.

    Shared by ``Inpainter.inpaint_mask`` and ``Inpainter.inpaint_mask_via_api``
    so component dilation, bubble-rim clipping, and crop expansion stay identical.
    """
    h, w = image_shape
    binary_mask = (mask > 127).astype(np.uint8) * 255
    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    component_count = max(0, int(num_labels) - 1)

    def _gen() -> Iterator[tuple[tuple[int, int, int, int], np.ndarray]]:
        for label in range(1, num_labels):
            x, y, bbox_w, bbox_h, area = (int(v) for v in stats[label])
            if area <= 0 or bbox_w <= 0 or bbox_h <= 0:
                continue

            scale = max(1, min(bbox_w, bbox_h))
            kernel_size = int(
                np.clip(
                    round(scale * MANUAL_DILATION_SCALE) * 2 + 1,
                    MANUAL_MIN_DILATION,
                    MANUAL_MAX_DILATION,
                )
            )
            if kernel_size % 2 == 0:
                kernel_size += 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

            radius = kernel_size // 2
            rx1 = max(0, x - radius)
            ry1 = max(0, y - radius)
            rx2 = min(w, x + bbox_w + radius)
            ry2 = min(h, y + bbox_h + radius)
            component_roi = (labels[ry1:ry2, rx1:rx2] == label).astype(np.uint8) * 255
            if not np.any(component_roi > 127):
                continue
            dilated_roi = cv2.dilate(component_roi, kernel, iterations=1)
            if protect_mask is not None:
                protect_roi = protect_mask[ry1:ry2, rx1:rx2] > 0
                if np.any(protect_roi):
                    dilated_roi = dilated_roi.copy()
                    dilated_roi[protect_roi] = 0
                    if not np.any(dilated_roi > 127):
                        continue

            dys, dxs = np.where(dilated_roi > 127)
            if len(dys) == 0:
                continue
            gx1 = rx1 + int(dxs.min())
            gy1 = ry1 + int(dys.min())
            gx2 = rx1 + int(dxs.max())
            gy2 = ry1 + int(dys.max())
            crop_box = compute_manual_crop_region(gx1, gy1, gx2, gy2, w, h)
            cx1, cy1, cx2, cy2 = crop_box

            local_mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
            ix1, iy1 = max(cx1, rx1), max(cy1, ry1)
            ix2, iy2 = min(cx2, rx2), min(cy2, ry2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            local_mask[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] = (
                dilated_roi[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1]
            )
            yield crop_box, local_mask

    return component_count, _gen()


def apply_api_batch(
    inpainter,
    image: np.ndarray,
    candidates: list[dict],
    api_outputs: list[np.ndarray | None] | None,
    *,
    log_prefix: str = "Hybrid AI inpaint",
    record_metric: bool = True,
) -> tuple[np.ndarray, int]:
    """Composite verified AI crops onto ``image``, falling back locally on echo/failure.

    Shared by single-page ``Inpainter.inpaint`` and chapter-level
    ``ChapterPipeline._finalize_chapter_ai_batch`` so both paths enforce
    identical echo rejection, compositing, and fallback kwargs.
    """
    result = image
    applied_count = 0
    for idx, item in enumerate(candidates):
        ai_crop = api_outputs[idx] if api_outputs is not None and idx < len(api_outputs) else None
        if ai_crop is not None and is_unedited_ai_echo(item.get("crop"), ai_crop, item["local_mask"]):
            logger.warning(
                "{}: rejecting AI inpaint crop at {}: near-identical unedited source inside mask",
                log_prefix,
                item["crop_box"],
            )
            ai_crop = None
        if ai_crop is not None:
            x1, y1, x2, y2 = item["crop_box"]
            previous = result[y1:y2, x1:x2].copy()
            result = composite_api_region(
                result,
                ai_crop,
                item["local_mask"],
                item["crop_box"],
                feather=True,
            )
            if not np.array_equal(result[y1:y2, x1:x2], previous):
                if record_metric and hasattr(inpainter, "_metric_add"):
                    inpainter._metric_add("api_inpaint_regions")
                applied_count += 1
                continue
        if not item.get("already_local"):
            fb_kw = dict(item.get("fallback_kwargs") or {})
            result = inpainter.paint_region(
                result,
                item["local_mask"],
                item["crop_box"],
                hole=item.get("hole"),
                **fb_kw,
            )
    return result, applied_count
