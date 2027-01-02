"""Clean LaMa + smart-fill inpainter orchestrator."""
from __future__ import annotations

import threading

import cv2
import numpy as np

from app.config import LAMA_DYNAMIC_FALLBACK_MODEL, LAMA_DYNAMIC_MODEL
from app.detector.boxes import BubbleBox
from app.detector.ink_mask import CLOSED_FLAT_MASK, PANEL_INK_MASK
from app.detector.mask_builder import (
    bubble_border_protect_mask,
    bubble_rim_guard_enabled,
    build_cluster_mask,
    build_mask,
)
from app.inpaint.api_inpaint import (
    AI_RESCUE_THRESHOLD,
    composite_api_region,
    inpaint_regions_via_api,
    is_complex_for_ai,
    load_inpaint_settings,
    needs_ai_rescue,
    region_complexity_score,
)
from app.inpaint.clustering import (
    cluster_boxes,
    compute_crop_region,
    split_oversized_cluster_area,
)
from app.inpaint.lama_runtime import (
    LamaRuntimeMixin,
    _dm10g_enabled,
    _lama_model_candidates,
    _local_box,
)
from app.inpaint.lama_session import LamaSessionRecoveryMixin
from app.inpaint.router import apply_api_batch, iter_manual_mask_components
from app.inpaint.screentone import try_screentone_fill_with_mask
from app.inpaint.smart_fill import (
    blend_painted,
    restore_inpaint_sharpness,
    ring_fill_color,
    smart_fill_color,
    smart_fill_gradient_surface,
    smart_fill_surface,
)
from app.logging_config import logger
from app.model_contracts import validate_lama_session  # noqa: F401
from app.ort_utils import make_session  # noqa: F401
from app.parameters import (
    DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM,
    DYNAMIC_LAMA_MAX_SINGLE_CROP_PIXELS,
    FIXED_LAMA_CONCURRENT_INFERENCE,
    FIXED_LAMA_TILE_ASPECT,
    INPAINT_NATIVE_TILE_EDGE_DENSITY_MIN,
    INPAINT_NATIVE_TILE_ENABLED,
    INPAINT_NATIVE_TILE_MASK_AREA_MIN,
    INPAINT_PRELOAD_WARM_SHAPES,  # noqa: F401
    INPAINT_PRELOAD_WARMUP_ENABLED,  # noqa: F401
    INPAINT_SIZE,
    LAMA_MASK_DILATE_MAX,
    SMART_FILL_CANNY_HIGH,
    SMART_FILL_CANNY_LOW,
    USE_DYNAMIC_LAMA,
    preload_warm_shape_count,  # noqa: F401
)
from app.runtime_responsiveness import detect_hardware_profile  # noqa: F401


class Inpainter(LamaSessionRecoveryMixin, LamaRuntimeMixin):
    def __init__(self):
        self._prefer_dynamic = USE_DYNAMIC_LAMA and (
            LAMA_DYNAMIC_MODEL.is_file() or LAMA_DYNAMIC_FALLBACK_MODEL.is_file()
        )
        self._session_lock = threading.RLock()
        self._session_state_lock = threading.Lock()
        self._metrics_local = threading.local()
        self._session_run_count = 0
        self._session_load_state = "idle"
        self._session_load_ms = None
        self._session_load_error = None
        self._preload_done = threading.Event()
        self._preload_done.set()
        self._preload_requested = False
        self._preload_warmed = False
        self._preload_serial_lock = threading.Lock()
        self.session = None
        self.image_input = None
        self.mask_input = None
        self.dynamic_lama = False
        self.lama_contract = None
        self.output_name = None
        self._serialize_fixed_inference = not FIXED_LAMA_CONCURRENT_INFERENCE
        self.lama_model_path = _lama_model_candidates(self._prefer_dynamic)[0]
        self._recycle_fixed_session = False
        self._cpu_session_fallback = False
        self._cpu_session_obj = None
        self._cpu_fallback_until = 0.0

    @staticmethod
    def _subtract_protected_regions(
        local_mask: np.ndarray,
        crop_box: tuple[int, int, int, int],
        protected_regions: list[dict] | None,
    ) -> np.ndarray:
        if not protected_regions or local_mask is None or not local_mask.size:
            return local_mask
        cx1, cy1, cx2, cy2 = crop_box
        updated = local_mask.copy()
        for region in protected_regions:
            rx1 = max(cx1, int(region["x1"])) - cx1
            ry1 = max(cy1, int(region["y1"])) - cy1
            rx2 = min(cx2, int(region["x2"])) - cx1
            ry2 = min(cy2, int(region["y2"])) - cy1
            if rx2 > rx1 and ry2 > ry1:
                updated[ry1:ry2, rx1:rx2] = 0
        return updated

    @staticmethod
    def _restore_protected_regions(
        result: np.ndarray,
        original: np.ndarray,
        protected_regions: list[dict] | None,
    ) -> np.ndarray:
        if not protected_regions:
            return result
        h, w = result.shape[:2]
        for region in protected_regions:
            rx1 = max(0, min(w, int(region["x1"])))
            ry1 = max(0, min(h, int(region["y1"])))
            rx2 = max(0, min(w, int(region["x2"])))
            ry2 = max(0, min(h, int(region["y2"])))
            if rx2 > rx1 and ry2 > ry1:
                result[ry1:ry2, rx1:rx2] = original[ry1:ry2, rx1:rx2]
        return result

    def inpaint(
        self,
        image: np.ndarray,
        boxes: list[BubbleBox],
        *,
        protected_regions: list[dict] | None = None,
        deferred_ai_items: list[dict] | None = None,
        allow_mask_dilation_escalation: bool = True,
        prioritize_screentone: bool = False,
        mask_dilate_kernel_size: int | None = None,
        dm10g_dilation: bool | None = None,
    ) -> np.ndarray:
        self._begin_metrics(boxes=len(boxes))
        if not boxes:
            return image.copy()

        result = image.copy()
        h, w = image.shape[:2]
        local_sources = {PANEL_INK_MASK, CLOSED_FLAT_MASK}
        raw_clusters = cluster_boxes([b for b in boxes if b.mask_source not in local_sources])
        raw_clusters.extend([b] for b in boxes if b.mask_source in local_sources)
        clusters: list[list[BubbleBox]] = []
        for cluster in raw_clusters:
            parts = split_oversized_cluster_area(cluster, w, h)
            if len(parts) > 1:
                self._metric_add("split_clusters", len(parts) - 1)
            clusters.extend(parts)
        self._metrics_local.value["clusters"] = len(clusters)

        api_cfg = load_inpaint_settings()
        use_hybrid_api = bool(api_cfg.get("enabled") and api_cfg.get("hybrid_auto"))
        rescue_only = bool(api_cfg.get("rescue_only", False))
        ai_candidates: list[dict] = []

        pending = {id(b) for cluster in clusters for b in cluster}
        for cluster in clusters:
            cluster_ids = {id(b) for b in cluster}
            pending.difference_update(cluster_ids)
            x1 = min(b.x1 for b in cluster)
            y1 = min(b.y1 for b in cluster)
            x2 = max(b.x2 for b in cluster)
            y2 = max(b.y2 for b in cluster)
            crop_box = compute_crop_region(x1, y1, x2, y2, w, h)

            cx1, cy1, cx2, cy2 = crop_box
            crop_img = image[cy1:cy2, cx1:cx2]
            local_mask, cluster_protect_mask = build_cluster_mask(
                (cy2 - cy1, cx2 - cx1),
                [_local_box(b, cx1, cy1) for b in cluster],
                crop_img,
                allow_dilation_escalation=allow_mask_dilation_escalation,
                base_kernel_size=mask_dilate_kernel_size,
            )
            local_mask = self._subtract_protected_regions(local_mask, crop_box, protected_regions)
            if len(cluster) == 1 and cluster[0].panel_fill is not None:
                box = cluster[0]
                ink = local_mask[box.y1 - cy1:box.y2 - cy1, box.x1 - cx1:box.x2 - cx1] > 127
                if ink.any():
                    result[box.y1:box.y2, box.x1:box.x2][ink] = box.panel_fill[ink]
                    self._metric_add("smart_fill_regions")
                continue
            if len(cluster) == 1 and cluster[0].mask_source == CLOSED_FLAT_MASK:
                box = cluster[0]
                ink = local_mask[box.y1 - cy1:box.y2 - cy1, box.x1 - cx1:box.x2 - cx1] > 127
                if ink.any():
                    fill_bgr = getattr(box, "fill_bgr", None)
                    if fill_bgr is not None:
                        result[box.y1:box.y2, box.x1:box.x2][ink] = np.asarray(fill_bgr, dtype=np.uint8)
                        self._metric_add("smart_fill_regions")
                        continue
                    bx1, by1 = max(0, box.x1 - 4), max(0, box.y1 - 4)
                    bx2, by2 = min(w, box.x2 + 4), min(h, box.y2 + 4)
                    pad_crop = image[by1:by2, bx1:bx2]
                    pch, pcw = pad_crop.shape[:2]
                    if pch >= 4 and pcw >= 4:
                        ring = np.zeros((pch, pcw), dtype=bool)
                        ring[:2, :] = ring[-2:, :] = ring[:, :2] = ring[:, -2:] = True
                        sampled_bgr = np.median(pad_crop[ring], axis=0).astype(np.uint8)
                        result[box.y1:box.y2, box.x1:box.x2][ink] = sampled_bgr
                        self._metric_add("smart_fill_regions")
                        continue

            others = [
                _local_box(b, cx1, cy1)
                for cl in clusters
                for b in cl
                if id(b) in pending and b.x1 < cx2 and b.x2 > cx1 and b.y1 < cy2 and b.y2 > cy1
            ]
            hole = None
            if others:
                hole = build_mask((cy2 - cy1, cx2 - cx1), others, crop_img, repair_ink=False)
                hole = np.maximum(self._subtract_protected_regions(hole, crop_box, protected_regions), local_mask)

            if cluster and all(getattr(b, "mask_source", "") == "border_protected_display" for b in cluster):
                orig_before = result[cy1:cy2, cx1:cx2].copy() if use_hybrid_api else None
                result = self._paint_border_protected_display(result, local_mask, crop_box, hole=hole)
                if use_hybrid_api and orig_before is not None and np.any(local_mask > 127):
                    rescue_score = needs_ai_rescue(orig_before, result[cy1:cy2, cx1:cx2], local_mask)
                    if rescue_score >= AI_RESCUE_THRESHOLD:
                        ai_candidates.append({
                            "score": rescue_score,
                            "crop_box": crop_box,
                            "local_mask": local_mask,
                            "hole": hole,
                            "crop": orig_before,
                            "already_local": True,
                        })
                continue

            is_closed_bubble_cluster = bool(cluster) and all(
                isinstance(getattr(b, "bubble_mask", None), dict)
                and b.bubble_mask.get("kind") == "bubble"
                for b in cluster
            )

            if use_hybrid_api and not rescue_only and not is_closed_bubble_cluster and np.any(local_mask > 127):
                cur_crop = result[cy1:cy2, cx1:cx2]
                score = region_complexity_score(cur_crop, local_mask)
                if is_complex_for_ai(cur_crop, local_mask):
                    fb_kw: dict = {"cluster": cluster}
                    if prioritize_screentone:
                        fb_kw["prioritize_screentone"] = True
                    if dm10g_dilation is not None:
                        fb_kw["dm10g_dilation"] = dm10g_dilation
                    ai_candidates.append({
                        "score": score,
                        "crop_box": crop_box,
                        "local_mask": local_mask,
                        "hole": hole,
                        "crop": cur_crop.copy(),
                        "already_local": False,
                        "fallback_kwargs": fb_kw,
                    })
                    # Keep deferred uncleaned cluster in `pending` so adjacent clusters
                    # include it in `hole` and never clone its raw text into their fill.
                    pending.update(cluster_ids)
                    continue

            orig_before = (
                result[cy1:cy2, cx1:cx2].copy()
                if (use_hybrid_api and rescue_only and not is_closed_bubble_cluster)
                else None
            )
            smart_before = int(self.last_metrics().get("smart_fill_regions", 0))
            result = self._smart_paint_region(
                result,
                local_mask,
                crop_box,
                hole=hole,
                cluster=cluster,
                prioritize_screentone=prioritize_screentone,
                dm10g_dilation=dm10g_dilation,
                protect_mask=cluster_protect_mask,
            )
            smart_handled = int(self.last_metrics().get("smart_fill_regions", 0)) > smart_before
            if use_hybrid_api and rescue_only and orig_before is not None and not smart_handled and np.any(local_mask > 127):
                core_eval = cv2.erode(
                    (local_mask > 127).astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                )
                eval_mask = core_eval if int(np.count_nonzero(core_eval > 127)) >= 600 else local_mask
                rescue_score = max(
                    needs_ai_rescue(orig_before, result[cy1:cy2, cx1:cx2], local_mask),
                    needs_ai_rescue(orig_before, result[cy1:cy2, cx1:cx2], eval_mask),
                )
                if rescue_score >= AI_RESCUE_THRESHOLD:
                    ai_candidates.append({
                        "score": rescue_score,
                        "crop_box": crop_box,
                        "local_mask": local_mask,
                        "hole": hole,
                        "crop": orig_before,
                        "already_local": True,
                    })

        if ai_candidates:
            if deferred_ai_items is not None:
                deferred_ai_items.extend(ai_candidates)
                return self._restore_protected_regions(result, image, protected_regions)

            ai_candidates.sort(key=lambda item: item["score"], reverse=True)
            pack_atlas = bool(api_cfg.get("pack_atlas", True))
            max_calls = max(1, int(api_cfg.get("max_api_calls_per_chapter", 3)))
            try:
                api_outputs = inpaint_regions_via_api(
                    [{"crop": item["crop"], "mask": item["local_mask"]} for item in ai_candidates],
                    provider_id=api_cfg.get("provider_id") or None,
                    model=api_cfg.get("model") or None,
                    quality=api_cfg.get("quality") or None,
                    pack_atlas=pack_atlas,
                    max_calls=max_calls,
                )
            except Exception as exc:
                logger.warning("Hybrid API inpaint failed; falling back to local LaMa: {}", exc)
                api_outputs = None

            result, applied_count = apply_api_batch(
                self,
                result,
                ai_candidates,
                api_outputs,
                log_prefix="Hybrid AI inpaint (page)",
                record_metric=True,
            )
            logger.info(
                "Hybrid AI inpaint (page): {} candidates -> {} applied, {} fallback (rescue_only={}, max_calls={})",
                len(ai_candidates),
                applied_count,
                len(ai_candidates) - applied_count,
                rescue_only,
                max_calls,
            )

        return self._restore_protected_regions(result, image, protected_regions)

    def inpaint_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        *,
        force_lama: bool = False,
        protect_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        self._begin_metrics()
        if mask is None or not np.any(mask > 127):
            return image.copy()

        result = image.copy()
        count, components = iter_manual_mask_components(image.shape[:2], mask, protect_mask=protect_mask)
        self._metrics_local.value["mask_components"] = count
        for crop_box, local_mask in components:
            result = self._smart_paint_region(
                result, local_mask, crop_box, feather=True, force_lama=force_lama,
            )
        return result

    def inpaint_mask_via_api(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        *,
        provider_id: str | None = None,
        model: str | None = None,
        quality: str | None = None,
        pack_atlas: bool = True,
        max_calls: int | None = None,
    ) -> np.ndarray:
        """Redraw user-brushed mask components via the configured AI image-edit API."""
        self._begin_metrics()
        if mask is None or not np.any(mask > 127):
            return image.copy()

        result = image.copy()
        count, components = iter_manual_mask_components(image.shape[:2], mask)
        self._metrics_local.value["mask_components"] = count
        entries = [
            {
                "crop": result[cy1:cy2, cx1:cx2].copy(),
                "mask": local_mask,
                "crop_box": (cx1, cy1, cx2, cy2),
            }
            for (cx1, cy1, cx2, cy2), local_mask in components
        ]
        if not entries:
            return result

        api_outputs = inpaint_regions_via_api(
            entries,
            provider_id=provider_id,
            model=model,
            quality=quality,
            pack_atlas=pack_atlas,
            max_calls=max_calls,
        )
        for entry, ai_crop in zip(entries, api_outputs):
            if ai_crop is None:
                result = self._smart_paint_region(result, entry["mask"], entry["crop_box"], feather=True)
                continue
            x1, y1, x2, y2 = entry["crop_box"]
            before = result[y1:y2, x1:x2].copy()
            result = composite_api_region(result, ai_crop, entry["mask"], entry["crop_box"], feather=False)
            if np.array_equal(before, result[y1:y2, x1:x2]):
                result = self._smart_paint_region(result, entry["mask"], entry["crop_box"], feather=False)
            else:
                self._metric_add("api_inpaint_regions")
        return result

    @staticmethod
    def _smart_fill_color(crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray | None:
        return smart_fill_color(crop, local_mask)

    @staticmethod
    def _ring_fill_color(crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray | None:
        return ring_fill_color(crop, local_mask)

    @classmethod
    def _smart_fill_surface(
        cls, crop: np.ndarray, local_mask: np.ndarray, fill_color: np.ndarray
    ) -> np.ndarray | None:
        return smart_fill_surface(crop, local_mask, fill_color)

    def _paint_border_protected_display(
        self,
        image: np.ndarray,
        local_mask: np.ndarray,
        crop_box: tuple[int, int, int, int],
        hole: np.ndarray | None = None,
    ) -> np.ndarray:
        cx1, cy1, cx2, cy2 = crop_box
        crop = image[cy1:cy2, cx1:cx2]
        if crop.shape[0] < 4 or crop.shape[1] < 4:
            return image
        mask_bool = local_mask > 127
        if not np.any(mask_bool):
            return image

        hidden = local_mask if hole is None else cv2.bitwise_or(local_mask, hole)
        clean_context = hidden <= 127
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        paper_px = crop[clean_context & (gray >= 235)]
        paper_color = (
            np.median(paper_px, axis=0).astype(np.float32)
            if len(paper_px)
            else np.array([254.0, 254.0, 254.0], dtype=np.float32)
        )
        filled = crop.copy()
        surface = None if hole is not None else self._smart_fill_surface(
            crop, local_mask, np.clip(np.rint(paper_color), 0, 255).astype(np.uint8),
        )
        if surface is not None:
            self._metric_add("smart_fill_gradient_regions")
            filled[mask_bool] = surface
        else:
            filled[mask_bool] = np.clip(np.rint(paper_color), 0, 255).astype(np.uint8)

        if crop.ndim == 3 and crop.shape[2] == 3:
            art = clean_context & (gray < 218)
            near_art = cv2.dilate(
                art.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)),
            ) > 0
            art_overlap = mask_bool & near_art
            did_lama = False
            if int(np.count_nonzero(art_overlap)) >= 80:
                grouped = cv2.dilate(
                    art_overlap.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                )
                n_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
                for cid in range(1, n_comp):
                    comp_mask = art_overlap & (comp_labels == cid)
                    if int(np.count_nonzero(comp_mask)) < 80:
                        continue
                    full_comp = mask_bool & (comp_labels == cid)
                    if int(np.count_nonzero(comp_mask)) >= 0.12 * max(1, int(np.count_nonzero(full_comp))):
                        comp_mask = full_comp
                    bx, by, bw, bh, _ = (int(v) for v in comp_stats[cid])
                    ay1, ay2 = max(0, by - 48), min(crop.shape[0], by + bh + 48)
                    ax1, ax2 = max(0, bx - 48), min(crop.shape[1], bx + bw + 48)
                    region = np.s_[ay1:ay2, ax1:ax2]
                    source = crop[region]
                    sub_mask = comp_mask[region].astype(np.uint8) * 255
                    sub_hole = hidden[region]
                    painted_sub = self._lama_fill_single(source, sub_hole)
                    painted_sub = restore_inpaint_sharpness(source, painted_sub, sub_mask, hole=sub_hole)
                    sub_img = filled.copy()
                    self._blend_painted(sub_img, painted_sub, sub_mask, (ax1, ay1, ax2, ay2), feather=False, hole=sub_hole)
                    filled[region][sub_mask > 127] = sub_img[region][sub_mask > 127]
                    did_lama = True
            self._metric_add("lama_regions" if did_lama else "smart_fill_regions")
        else:
            self._metric_add("smart_fill_regions")

        return self._blend_painted(image.copy(), filled, local_mask, crop_box, feather=False, hole=hole)

    def _smart_paint_region(
        self,
        image: np.ndarray,
        local_mask: np.ndarray,
        crop_box: tuple,
        feather: bool = False,
        force_lama: bool = False,
        hole: np.ndarray | None = None,
        cluster: list[BubbleBox] | None = None,
        prioritize_screentone: bool = False,
        dm10g_dilation: bool | None = None,
        protect_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Three predictable paint paths: screentone -> flat/gradient smart-fill -> LaMa."""
        cx1, cy1, cx2, cy2 = crop_box
        crop = image[cy1:cy2, cx1:cx2]
        if crop.shape[0] < 4 or crop.shape[1] < 4:
            return image

        mask_bool = local_mask > 127
        if not np.any(mask_bool):
            return image

        # Path 1: Screentone (when manga screentone mode is active)
        if not force_lama and prioritize_screentone:
            screentone_res = try_screentone_fill_with_mask(crop, local_mask, hole=hole)
            if screentone_res is not None:
                screentone_filled, screentone_mask = screentone_res
                self._metric_add("screentone_fill_regions")
                return self._blend_painted(image, screentone_filled, screentone_mask, crop_box, feather, hole=hole)

        # Path 2: Uniform / gradient bubble fill
        has_neighbor_hole = bool(hole is not None and np.any((hole > 127) & ~mask_bool))
        if not force_lama and not has_neighbor_hole:
            fill_color = self._smart_fill_color(crop, local_mask)
            if fill_color is None:
                fill_color = self._ring_fill_color(crop, local_mask)
            if fill_color is not None:
                self._metric_add("smart_fill_regions")
                filled = crop.copy()
                surface = self._smart_fill_surface(crop, local_mask, fill_color)
                if surface is not None:
                    self._metric_add("smart_fill_gradient_regions")
                    filled[mask_bool] = surface
                else:
                    filled[mask_bool] = fill_color
                return self._blend_painted(image, filled, local_mask, crop_box, feather, hole=hole)

        if not force_lama:
            gradient_surface = smart_fill_gradient_surface(crop, local_mask, hole=hole)
            if gradient_surface is not None:
                self._metric_add("smart_fill_regions")
                self._metric_add("smart_fill_gradient_regions")
                filled = crop.copy()
                filled[mask_bool] = gradient_surface
                return self._blend_painted(image, filled, local_mask, crop_box, feather, hole=hole)

        # Path 3: LaMa ONNX
        self._metric_add("lama_regions")
        dm10g_protect = protect_mask
        if dm10g_protect is None and cluster and bubble_rim_guard_enabled(True):
            dm10g_protect = bubble_border_protect_mask(
                crop.shape[:2], [_local_box(b, cx1, cy1) for b in cluster], crop
            )
        return self._lama_fill(
            image, crop, local_mask, crop_box, feather=feather, hole=hole,
            dm10g_dilation=dm10g_dilation, protect_mask=dm10g_protect,
        )

    paint_region = _smart_paint_region

    def _lama_fill(
        self,
        image: np.ndarray,
        crop: np.ndarray,
        local_mask: np.ndarray,
        crop_box: tuple,
        feather: bool = False,
        hole: np.ndarray | None = None,
        dm10g_dilation: bool | None = None,
        protect_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        write_mask = local_mask
        model_mask = local_mask
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        crop_edges = cv2.Canny(crop_gray, SMART_FILL_CANNY_LOW, SMART_FILL_CANNY_HIGH)
        ctx_mask = write_mask <= 127
        ctx_edge_density = float(np.mean(crop_edges[ctx_mask] > 0)) if np.any(ctx_mask) else 0.0
        textured_art = ctx_edge_density >= 0.035

        ys, xs = np.where(local_mask > 127)
        if len(ys) and not feather:
            side = min(int(ys.max()) - int(ys.min()) + 1, int(xs.max()) - int(xs.min()) + 1)
            if _dm10g_enabled(dm10g_dilation):
                radius = 10
                hole_bin = local_mask > 127
                collar = (
                    cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1) > 127
                ) & ~hole_bin
                far = (
                    cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)), iterations=1) > 127
                ) & ~(
                    cv2.dilate(local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)), iterations=1) > 127
                )
                if hole is not None:
                    collar &= hole <= 127
                    far &= hole <= 127
                collar_vals = crop_gray[collar] if int(np.count_nonzero(collar)) >= 24 else None
                collar_med = float(np.median(collar_vals)) if collar_vals is not None else -1.0
                collar_p75 = (
                    float(np.percentile(np.abs(collar_vals.astype(np.float32) - collar_med), 75))
                    if collar_vals is not None
                    else 999.0
                )
                far_med = float(np.median(crop_gray[far])) if int(np.count_nonzero(far)) >= 24 else -1.0
                # Shrink DM10G for genuinely flat bright bubble interiors (>=75% of the 9px
                # collar within 14 levels of median), immune to 15-20% outer-edge sky/art
                # pixels while still rejecting thin white outlines/glows on dark panels.
                if collar_med >= 180.0 and collar_p75 <= 14.0 and far_med >= 0.0 and (collar_med - far_med) > 80.0:
                    radius = 2
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
                model_mask = cv2.dilate(local_mask, kernel, iterations=1)
                if protect_mask is not None and protect_mask.shape == model_mask.shape:
                    model_mask = np.where((protect_mask > 0) & (write_mask <= 127), np.uint8(0), model_mask)
                    # 4px halo write expansion strictly inside ~protect_mask clears dark-bubble
                    # glyph glow halos (p112/p014) without ever crossing protected bubble rims.
                    halo_write = cv2.dilate(
                        local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1
                    )
                    write_mask = np.where((protect_mask > 0) & (local_mask <= 127), local_mask, halo_write)
            else:
                max_ctx_radius = min(LAMA_MASK_DILATE_MAX, 2 if textured_art else 4)
                radius = int(np.clip(round(side * 0.015), 1, max_ctx_radius))
                candidate = cv2.dilate(
                    local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)), iterations=1
                )
                if protect_mask is not None and protect_mask.shape == candidate.shape:
                    model_mask = np.where((protect_mask > 0) & (local_mask <= 127), np.uint8(0), candidate)
                    halo_write = cv2.dilate(
                        local_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1
                    )
                    write_mask = np.minimum(
                        np.where((protect_mask > 0) & (local_mask <= 127), local_mask, halo_write),
                        model_mask,
                    )
                else:
                    probe_r = max(3, radius)
                    collar = (
                        cv2.dilate(
                            local_mask,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (probe_r * 2 + 1, probe_r * 2 + 1)),
                            iterations=1,
                        ) > 127
                    ) & (local_mask <= 127)
                    if hole is not None:
                        collar &= hole <= 127
                    if not (int(np.count_nonzero(collar)) >= 24 and float(crop_gray[collar].std()) >= 55.0):
                        model_mask = candidate

        self._ensure_session()
        cx1, cy1, cx2, cy2 = crop_box
        crop_h, crop_w = crop.shape[:2]
        fill_mask = model_mask if hole is None else cv2.bitwise_or(model_mask, hole)

        tx1, ty1, tx2, ty2 = 0, 0, crop_w, crop_h
        my, mx = np.where(model_mask > 127)
        if len(my) and feather:
            mh = int(my.max()) - int(my.min()) + 1
            mw = int(mx.max()) - int(mx.min()) + 1
            pad = min(84, max(40, int(round(0.50 * max(mh, mw))))) if textured_art else min(48, max(24, int(round(0.35 * max(mh, mw)))))
            cand_x1 = max(0, int(mx.min()) - pad)
            cand_y1 = max(0, int(my.min()) - pad)
            cand_x2 = min(crop_w, int(mx.max()) + 1 + pad)
            cand_y2 = min(crop_h, int(my.max()) + 1 + pad)
            if (
                cand_x2 - cand_x1 >= 16
                and cand_y2 - cand_y1 >= 16
                and (cand_x2 - cand_x1) * (cand_y2 - cand_y1) <= 0.80 * crop_h * crop_w
            ):
                tx1, ty1, tx2, ty2 = cand_x1, cand_y1, cand_x2, cand_y2

        work_crop = crop[ty1:ty2, tx1:tx2]
        work_write = write_mask[ty1:ty2, tx1:tx2]
        work_fill = fill_mask[ty1:ty2, tx1:tx2]
        work_h, work_w = work_crop.shape[:2]

        max_dim = max(work_h, work_w)
        aspect = max_dim / max(1, min(work_h, work_w))
        long_crop = not self.dynamic_lama and max_dim > INPAINT_SIZE and aspect >= FIXED_LAMA_TILE_ASPECT
        texture_tiling = False
        if (
            INPAINT_NATIVE_TILE_ENABLED
            and max_dim > DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM
            and int(np.count_nonzero(work_write > 127)) >= INPAINT_NATIVE_TILE_MASK_AREA_MIN
        ):
            work_edges = crop_edges[ty1:ty2, tx1:tx2]
            context = work_write <= 127
            if np.any(context) and float(np.mean(work_edges[context] > 0)) >= INPAINT_NATIVE_TILE_EDGE_DENSITY_MIN:
                texture_tiling = True

        dynamic_native_ok = bool(
            self.dynamic_lama
            and not feather
            and max_dim <= DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM
            and int(work_h * work_w) <= DYNAMIC_LAMA_MAX_SINGLE_CROP_PIXELS
        )
        if dynamic_native_ok:
            self._metric_add("lama_native_single_regions")
            work_painted = self._lama_fill_single(work_crop, work_fill)
        elif long_crop or texture_tiling or (feather and max_dim > INPAINT_SIZE):
            self._metric_add("lama_tiled_regions")
            work_painted = self._lama_fill_tiled(work_crop, work_fill, own=work_write)
        else:
            work_painted = self._lama_fill_single(work_crop, work_fill)

        work_hole = hole[ty1:ty2, tx1:tx2] if hole is not None else None
        work_box = (cx1 + tx1, cy1 + ty1, cx1 + tx2, cy1 + ty2)
        painted = restore_inpaint_sharpness(work_crop, work_painted, work_write, hole=work_hole)
        return self._blend_painted(image, painted, work_write, work_box, feather, hole=work_hole)

    @staticmethod
    def _blend_painted(
        image: np.ndarray,
        painted: np.ndarray,
        local_mask: np.ndarray,
        crop_box: tuple,
        feather: bool,
        hole: np.ndarray | None = None,
    ) -> np.ndarray:
        return blend_painted(image, painted, local_mask, crop_box, feather, hole=hole)
