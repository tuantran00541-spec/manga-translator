import gc
import os
import threading
import time

import numpy as np
import cv2
from app.config import (
    LAMA_DYNAMIC_FALLBACK_MODEL,
    LAMA_DYNAMIC_MODEL,
    LAMA_MODEL,
)
from app.detector.boxes import BubbleBox
from app.detector.bubble_mask import mask_row_spans, shift_bubble_mask
from app.detector.ink_mask import CLOSED_FLAT_MASK, PANEL_INK_MASK, PAPER_INK_MASK
from app.inpaint.api_inpaint import (
    AI_RESCUE_THRESHOLD,
    composite_api_region,
    inpaint_regions_via_api,
    is_complex_for_ai,
    load_inpaint_settings,
    needs_ai_rescue,
    region_complexity_score,
)
from app.inpaint.clustering import cluster_boxes, compute_crop_region, compute_manual_crop_region, split_oversized_cluster_area
from app.inpaint.screentone import try_screentone_fill_with_mask
from app.inpaint.smart_fill import (
    blend_painted,
    restore_inpaint_sharpness,
    ring_fill_color,
    smart_fill_color,
    smart_fill_gradient_surface,
    smart_fill_surface,
    try_flat_interior_letters_fill,
)
from app.detector.mask_builder import build_mask
from app.logging_config import logger
from app.model_contracts import decode_lama_output, validate_lama_session
from app.ort_utils import ORT_RUN_FAILURES, is_permanent_ort_run_failure, make_session
from app.parameters import (
    DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM,
    DYNAMIC_LAMA_MAX_SINGLE_CROP_PIXELS,
    DYNAMIC_LAMA_TILE,
    DYNAMIC_LAMA_TILE_OVERLAP,
    FIXED_LAMA_RECYCLE_MEMORY_LIMIT_BYTES,
    FIXED_LAMA_CONCURRENT_INFERENCE,
    FIXED_LAMA_SESSION_MAX_RUNS,
    FIXED_LAMA_TILE_ASPECT,
    INPAINT_NATIVE_TILE_EDGE_DENSITY_MIN,
    INPAINT_NATIVE_TILE_ENABLED,
    INPAINT_NATIVE_TILE_MASK_AREA_MIN,
    INPAINT_SIZE,
    LAMA_MASK_DILATE_MAX,
    MANUAL_DILATION_SCALE,
    MANUAL_MAX_DILATION,
    MANUAL_MIN_DILATION,
    MANUAL_TILE_OVERLAP,
    SMART_FILL_CANNY_HIGH,
    SMART_FILL_CANNY_LOW,
    USE_DYNAMIC_LAMA,
)

_FIXED_LAMA_RECYCLE_ENV = "MANGA_FIXED_LAMA_SESSION_RECYCLE"

# How long a transient LaMa run failure (e.g. allocation pressure) keeps
# sessions on CPU before the preferred provider is retried.
_TRANSIENT_CPU_COOLDOWN_SECONDS = 120.0


def _optional_env_flag(name: str) -> bool | None:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


_DM10G_ENV = "MANGA_LAMA_DM10G"


def _dm10g_enabled(profile_flag: bool | None = None) -> bool:
    """DM10G model-side dilation (radius 10 + brightness guard); env overrides profile."""
    flag = _optional_env_flag(_DM10G_ENV)
    if flag is not None:
        return flag
    if profile_flag is not None:
        return bool(profile_flag)
    return True


def _tight_cgroup_memory_limit() -> bool:
    if os.name != "posix":
        return False

    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            raw = open(path, "r", encoding="utf-8").read().strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            limit = int(raw)
        except ValueError:
            continue
        if 0 < limit <= FIXED_LAMA_RECYCLE_MEMORY_LIMIT_BYTES:
            return True
    return False


def _should_recycle_fixed_session() -> bool:
    override = _optional_env_flag(_FIXED_LAMA_RECYCLE_ENV)
    if override is not None:
        return override
    return _tight_cgroup_memory_limit()


def _local_box(b: BubbleBox, cx1: int, cy1: int) -> BubbleBox:
    local = BubbleBox(
        b.x1 - cx1, b.y1 - cy1, b.x2 - cx1, b.y2 - cy1, b.confidence, b.mask,
        source_model=b.source_model, class_id=b.class_id, class_name=b.class_name,
        semantic_type=b.semantic_type, mask_source=b.mask_source,
        safe_to_inpaint=bool(b.safe_to_inpaint), ocr_eligible=bool(b.ocr_eligible),
        needs_review=bool(b.needs_review), source_role=b.source_role, deferred_reason=b.deferred_reason,
        letters=b.letters,
        bubble_mask=shift_bubble_mask(b.bubble_mask, -cx1, -cy1),
        panel_fill=b.panel_fill,
        core=None if b.core is None else (b.core[0]-cx1, b.core[1]-cy1, b.core[2]-cx1, b.core[3]-cy1),
    )
    if hasattr(b, "allow_rectangle_fallback"):
        local.allow_rectangle_fallback = b.allow_rectangle_fallback
    return local


def _lama_model_candidates(prefer_dynamic: bool) -> list:
    """Ordered LaMa model candidates: winner dynamic -> fallback dynamic -> fixed.

    The winner export already carries alpha 1.25 + B-combo in its weights, so
    no blending is applied on top. With dynamic disabled only the fixed model
    is tried, preserving the previous behaviour.
    """
    if not prefer_dynamic:
        return [LAMA_MODEL]
    candidates = []
    for path in (LAMA_DYNAMIC_MODEL, LAMA_DYNAMIC_FALLBACK_MODEL):
        if path.is_file() and path not in candidates:
            candidates.append(path)
    candidates.append(LAMA_MODEL)
    return candidates


class Inpainter:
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
        self.session = None
        self.image_input = None
        self.mask_input = None
        self.dynamic_lama = False
        self.lama_contract = None
        self.output_name = None
        self._serialize_fixed_inference = not FIXED_LAMA_CONCURRENT_INFERENCE
        self.lama_model_path = _lama_model_candidates(self._prefer_dynamic)[0]
        self._recycle_fixed_session = False
        # Set when a session run fails permanently (e.g. OV EP rejecting a
        # pre-F1 graph at run time); from then on sessions are rebuilt on
        # CPU only for the rest of the process.
        self._cpu_session_fallback = False
        # Monotonic deadline of a transient-failure CPU cooldown: sessions
        # rebuild on CPU until it passes, then the preferred provider is
        # retried instead of being lost to a one-off failure (e.g. OOM).
        self._cpu_fallback_until = 0.0

    def _begin_metrics(self, *, boxes: int = 0) -> None:
        self._metrics_local.value = {
            "boxes": max(0, int(boxes)),
            "clusters": 0,
            "skipped_clusters": 0,
            "split_clusters": 0,
            "smart_fill_regions": 0,
            "telea_fast_regions": 0,
            "api_inpaint_regions": 0,
            "lama_regions": 0,
            "lama_model_runs": 0,
            "lama_model_ms": 0,
            "lama_native_single_regions": 0,
            "lama_tiled_regions": 0,
            "session_lock_wait_ms": 0,
            "ort_global_lock_wait_ms": 0,
            "mask_components": 0,
        }

    def _metric_add(self, name: str, amount: int = 1) -> None:
        metrics = getattr(self._metrics_local, "value", None)
        if metrics is None:
            self._begin_metrics()
            metrics = self._metrics_local.value
        metrics[name] = int(metrics.get(name, 0)) + int(amount)

    def last_metrics(self) -> dict[str, int]:
        metrics = getattr(self._metrics_local, "value", {})
        return {str(name): int(value) for name, value in metrics.items()}

    @property
    def session_loaded(self) -> bool:
        return self.session is not None

    @property
    def serialized_inference(self) -> bool:
        if not self.session_loaded:
            return bool(
                not self._prefer_dynamic and self._serialize_fixed_inference
            )
        return bool(not self.dynamic_lama and self._serialize_fixed_inference)

    def session_load_status(self) -> dict:
        with self._session_state_lock:
            return {
                "state": self._session_load_state,
                "load_ms": self._session_load_ms,
                "failed": self._session_load_error is not None,
            }

    def preload(self) -> None:
        self._ensure_session()

    def _configure_loaded_session(
        self,
        session,
        model_path,
        *,
        expected_dynamic: bool,
    ) -> None:
        contract = validate_lama_session(
            session,
            dynamic=bool(expected_dynamic),
            fixed_size=INPAINT_SIZE,
        )
        self.lama_contract = contract
        self.image_input = contract.image_input_name
        self.mask_input = contract.mask_input_name
        self.output_name = contract.output_name
        self.dynamic_lama = contract.dynamic
        self._serialize_fixed_inference = bool(
            not contract.dynamic and type(session).__name__ == "_SerializedSession"
        )
        self.lama_model_path = model_path
        self._session_run_count = 0
        self._recycle_fixed_session = (
            self._serialize_fixed_inference and _should_recycle_fixed_session()
        )
        self.session = session

    def _ensure_session(self) -> None:
        if self.session is not None:
            return
        with self._session_lock:
            if self.session is not None:
                return

            prefer_dynamic = self._prefer_dynamic
            candidates = _lama_model_candidates(prefer_dynamic)
            dynamic_paths = (LAMA_DYNAMIC_MODEL, LAMA_DYNAMIC_FALLBACK_MODEL)
            load_started_at = time.perf_counter()
            with self._session_state_lock:
                self._session_load_state = "loading"
                self._session_load_ms = None
                self._session_load_error = None
            try:
                last_error = None
                for index, model_path in enumerate(candidates):
                    is_dynamic = model_path in dynamic_paths
                    logger.info("Preparing inpaint model {}", model_path)
                    try:
                        session = make_session(
                            model_path,
                            serialize_inference=(
                                not is_dynamic
                                and not FIXED_LAMA_CONCURRENT_INFERENCE
                            ),
                            enable_cpu_mem_arena=True if is_dynamic else None,
                            enable_mem_pattern=True if is_dynamic else None,
                            providers_override=(
                                ["CPUExecutionProvider"]
                                if self._cpu_fallback_active()
                                else None
                            ),
                        )
                        self._configure_loaded_session(
                            session,
                            model_path,
                            expected_dynamic=is_dynamic,
                        )
                        break
                    except Exception as exc:
                        last_error = exc
                        if index + 1 >= len(candidates):
                            raise
                        logger.exception(
                            "Failed to load LaMa model {}; falling back to {}",
                            model_path,
                            candidates[index + 1],
                        )
                else:  # pragma: no cover - candidates is never empty
                    raise last_error
            except Exception as exc:
                load_ms = round(
                    (time.perf_counter() - load_started_at) * 1000.0,
                    1,
                )
                with self._session_state_lock:
                    self._session_load_state = "failed"
                    self._session_load_ms = load_ms
                    self._session_load_error = type(exc).__name__
                raise

            load_ms = round(
                (time.perf_counter() - load_started_at) * 1000.0,
                1,
            )
            with self._session_state_lock:
                self._session_load_state = "ready"
                self._session_load_ms = load_ms
                self._session_load_error = None
            logger.info(
                "Inpaint model {} ready in {:.1f} ms (dynamic={})",
                self.lama_model_path,
                load_ms,
                self.dynamic_lama,
            )

    def _recycle_fixed_session_if_needed(self) -> None:
        if (
            self.session is None
            or self.dynamic_lama
            or not self._recycle_fixed_session
            or self._session_run_count < FIXED_LAMA_SESSION_MAX_RUNS
        ):
            return

        old_session = self.session
        self.session = None
        del old_session
        gc.collect()
        try:
            import ctypes
            libc = ctypes.CDLL(None)
            trim = getattr(libc, "malloc_trim", None)
            if trim is not None:
                trim(0)
        except Exception:
            pass

        session = make_session(
            self.lama_model_path,
            serialize_inference=True,
            providers_override=(
                ["CPUExecutionProvider"] if self._cpu_fallback_active() else None
            ),
        )
        self._configure_loaded_session(
            session, self.lama_model_path, expected_dynamic=False
        )

    @staticmethod
    def _is_banded_non_modal(
        safe_inter: np.ndarray,
        modal_mask_1d: np.ndarray,
        hidden: np.ndarray,
    ) -> bool:
        """Reject transparent/textured bubbles with striped/banded art crossing the interior."""
        sample = safe_inter & ~hidden
        non_modal_map = np.zeros(safe_inter.shape, dtype=bool)
        non_modal_map[safe_inter] = ~modal_mask_1d
        if int(np.count_nonzero(sample)) >= 24:
            if float(np.mean(non_modal_map[sample])) > 0.25:
                return True
        h_closed = cv2.morphologyEx(
            non_modal_map.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), dtype=np.uint8)
        ) > 0
        row_safe = np.count_nonzero(safe_inter, axis=1)
        row_nm = np.count_nonzero(h_closed & safe_inter, axis=1)
        wide_rows = (row_safe >= 24) & (row_nm > 0.75 * row_safe)
        if int(np.count_nonzero(wide_rows)) >= 2:
            return True
        v_closed = cv2.morphologyEx(
            non_modal_map.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 1), dtype=np.uint8)
        ) > 0
        col_safe = np.count_nonzero(safe_inter, axis=0)
        col_nm = np.count_nonzero(v_closed & safe_inter, axis=0)
        wide_cols = (col_safe >= 24) & (col_nm > 0.75 * col_safe)
        if int(np.count_nonzero(wide_cols)) >= 2:
            return True
        return False

    @classmethod
    def _flat_bubble_fill_color(
        cls,
        crop_img: np.ndarray,
        safe_inter: np.ndarray,
        hidden: np.ndarray,
    ) -> np.ndarray | None:
        """Determine solid interior fill color via strict unmasked sample or #7 modal fallback."""
        sample = safe_inter & ~hidden
        if int(np.count_nonzero(sample)) >= 48:
            sample_px = crop_img[sample].astype(np.float32)
            med = np.median(sample_px, axis=0)
            if sample_px.ndim == 2:
                max_dist = np.max(np.abs(sample_px - med), axis=1)
                max_std = float(np.max(np.std(sample_px, axis=0)))
            else:
                max_dist = np.abs(sample_px - med)
                max_std = float(np.std(sample_px))
            if float(np.mean(max_dist <= 12.0)) >= 0.90 and max_std <= 9.0:
                return np.clip(np.rint(med), 0, 255).astype(np.uint8)

        # HF #7 modal fallback on original safe_inter (handles 99.9-100% masked bubbles & tiny-sample outliers).
        inter_px = crop_img[safe_inter]
        if len(inter_px) < 64:
            return None
        if inter_px.ndim == 2:
            q = (inter_px // 8).astype(np.int64)
            keys = (q[:, 0] << 16) | (q[:, 1] << 8) | q[:, 2]
        else:
            keys = (inter_px // 8).astype(np.int64)
        uniq, counts = np.unique(keys, return_counts=True)
        top_key = uniq[int(np.argmax(counts))]
        inter_f = inter_px.astype(np.float32)
        seed_med = np.median(inter_f[keys == top_key], axis=0)
        dists_seed = (
            np.max(np.abs(inter_f - seed_med), axis=1)
            if inter_f.ndim == 2
            else np.abs(inter_f - seed_med)
        )
        broad_seed = dists_seed <= 18.0
        if int(np.count_nonzero(broad_seed)) < 48:
            return None
        med = np.median(inter_f[broad_seed], axis=0)
        dists = (
            np.max(np.abs(inter_f - med), axis=1)
            if inter_f.ndim == 2
            else np.abs(inter_f - med)
        )
        modal_mask = dists <= 12.0
        if float(np.mean(modal_mask)) < 0.55:
            return None
        broad = dists <= 24.0
        if not np.any(broad) or float(np.mean(dists[broad] <= 12.0)) < 0.90:
            return None
        modal_px = inter_f[modal_mask]
        max_std = float(np.max(np.std(modal_px, axis=0))) if modal_px.ndim == 2 else float(np.std(modal_px))
        if max_std > 9.0:
            return None
        if cls._is_banded_non_modal(safe_inter, modal_mask, hidden):
            return None
        return np.clip(np.rint(med), 0, 255).astype(np.uint8)

    @classmethod
    def _fill_flat_bubble_interiors(
        cls,
        result: np.ndarray,
        crop_img: np.ndarray,
        local_mask: np.ndarray,
        hole: np.ndarray | None,
        cluster: list[BubbleBox],
        crop_box: tuple[int, int, int, int],
    ) -> bool:
        """Directly fill masked pixels inside verified uniform-color closed speech bubbles.

        When an adjacent outside SFX/artwork box is clustered with a flat white (or solid)
        speech bubble, combined cluster smart-fill fails and LaMa can hallucinate external
        beds, hair, or panel borders inside the bubble. Filling genuinely uniform closed
        bubble interiors first keeps them spotless while leaving real transparent/textured
        bubbles and outside SFX untouched for LaMa.
        """
        cx1, cy1, cx2, cy2 = crop_box
        ch, cw = cy2 - cy1, cx2 - cx1
        if ch <= 0 or cw <= 0 or not np.any(local_mask > 127):
            return False

        seen_bboxes: set[tuple[int, int, int, int]] = set()
        k3 = np.ones((3, 3), dtype=np.uint8)
        hidden = local_mask > 127
        if hole is not None and hole.shape == local_mask.shape:
            hidden = hidden | (hole > 127)
        filled_any = False

        for b in cluster:
            bm = getattr(b, "bubble_mask", None)
            if not isinstance(bm, dict) or bm.get("kind") != "bubble":
                continue
            bbox = bm.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            key = tuple(int(v) for v in bbox)
            if key in seen_bboxes:
                continue
            seen_bboxes.add(key)

            shifted = shift_bubble_mask(bm, -cx1, -cy1)
            sb = shifted.get("bbox")
            if not sb:
                continue
            bx1, by1, bx2, by2 = (int(v) for v in sb)
            ry1, ry2 = max(0, by1), min(ch, by2)
            rx1, rx2 = max(0, bx1), min(cw, bx2)
            if rx2 <= rx1 or ry2 <= ry1:
                continue

            inter = np.zeros((ch, cw), dtype=np.uint8)
            for y in range(ry1, ry2):
                for a, b_span in mask_row_spans(shifted, y):
                    sa = max(0, int(a))
                    sb_x = min(cw, int(b_span))
                    if sb_x > sa:
                        inter[y, sa:sb_x] = 255
            safe_inter = cv2.erode(inter, k3) > 0
            fill_px = (local_mask > 127) & safe_inter
            if not np.any(fill_px):
                continue

            fill_val = cls._flat_bubble_fill_color(crop_img, safe_inter, hidden)
            if fill_val is None:
                continue

            # Expand fill to the 1px rim strip inside inter whose original pixel closely
            # matches fill_val (dist <= 60), leaving contrasting border ink untouched.
            rim_cand = (inter > 0) & (~safe_inter) & (local_mask > 127)
            if np.any(rim_cand):
                rim_px = crop_img[rim_cand].astype(np.float32)
                fill_f = fill_val.astype(np.float32)
                rim_dist = (
                    np.max(np.abs(rim_px - fill_f), axis=1)
                    if rim_px.ndim == 2
                    else np.abs(rim_px - fill_f)
                )
                rim_keep = np.zeros(safe_inter.shape, dtype=bool)
                rim_keep[rim_cand] = rim_dist <= 60.0
                fill_px = fill_px | rim_keep

            result[cy1:cy2, cx1:cx2][fill_px] = fill_val
            local_mask[fill_px] = 0
            hidden = hidden | fill_px
            filled_any = True

        return filled_any

    @staticmethod
    def _reconstruct_broken_bubble_rims(
        orig_crop: np.ndarray,
        painted_crop: np.ndarray,
        orig_mask: np.ndarray,
        cluster: list[BubbleBox],
        crop_box: tuple[int, int, int, int],
    ) -> None:
        """Close broken curved outlines on flat speech bubbles where text straddled the border."""
        cx1, cy1, cx2, cy2 = crop_box
        ch, cw = cy2 - cy1, cx2 - cx1
        if ch < 32 or cw < 32 or orig_crop.ndim != 3:
            return
        mask_bool = orig_mask > 127
        if not np.any(mask_bool):
            return

        gray_orig = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2GRAY)
        gap_mask = cv2.dilate(mask_bool.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        seen_bboxes: set[tuple[int, int, int, int]] = set()

        for b in cluster:
            bm = getattr(b, "bubble_mask", None)
            if not isinstance(bm, dict) or bm.get("kind") != "bubble":
                continue
            bbox = bm.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            key = tuple(int(v) for v in bbox)
            if key in seen_bboxes:
                continue
            seen_bboxes.add(key)

            shifted = shift_bubble_mask(bm, -cx1, -cy1)
            sb = shifted.get("bbox")
            if not sb:
                continue
            bx1, by1, bx2, by2 = (int(v) for v in sb)
            ry1, ry2 = max(0, by1), min(ch, by2)
            rx1, rx2 = max(0, bx1), min(cw, bx2)
            if rx2 - rx1 < 48 or ry2 - ry1 < 48:
                continue

            inter = np.zeros((ch, cw), dtype=np.uint8)
            for y in range(ry1, ry2):
                for a, b_span in mask_row_spans(shifted, y):
                    sa = max(0, int(a))
                    sb_x = min(cw, int(b_span))
                    if sb_x > sa:
                        inter[y, sa:sb_x] = 255
            contours, _ = cv2.findContours(inter, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)[:, 0, :]
            n = len(cnt)
            if n < 80:
                continue

            in_gap = gap_mask[cnt[:, 1], cnt[:, 0]]
            if not np.any(in_gap) or np.all(in_gap):
                continue

            eroded = cv2.erode(inter, np.ones((7, 7), dtype=np.uint8)) > 0
            in_sample = eroded & ~gap_mask
            if int(np.count_nonzero(in_sample)) < 64:
                continue
            in_px = orig_crop[in_sample].astype(np.float32)
            in_med = np.median(in_px, axis=0)
            if float(np.max(np.std(in_px, axis=0))) > 12.0:
                continue

            start_idx = int(np.argmax(~in_gap))
            cnt = np.roll(cnt, -start_idx, axis=0)
            in_gap = np.roll(in_gap, -start_idx)

            in_lum = float(np.mean(in_med))
            step = max(3, min(10, n // 40))
            intact_idx = np.where(~in_gap)[0]
            if len(intact_idx) < 24:
                continue
            cx_m, cy_m = float(cnt[:, 0].mean()), float(cnt[:, 1].mean())
            border_bgrs = []
            thicknesses = []
            sampled = 0
            for idx in intact_idx[::max(1, len(intact_idx) // 80)]:
                sampled += 1
                p = cnt[idx].astype(np.float32)
                p_prev = cnt[(idx - step) % n].astype(np.float32)
                p_next = cnt[(idx + step) % n].astype(np.float32)
                t = p_next - p_prev
                tl = float(np.hypot(t[0], t[1]))
                if tl < 1e-3:
                    continue
                nx, ny = -t[1] / tl, t[0] / tl
                if (p[0] - cx_m) * nx + (p[1] - cy_m) * ny < 0:
                    nx, ny = -nx, -ny
                ts = np.arange(-4, 13, dtype=np.float32)
                xs = np.clip(np.rint(p[0] + ts * nx).astype(int), 0, cw - 1)
                ys = np.clip(np.rint(p[1] + ts * ny).astype(int), 0, ch - 1)
                prof = gray_orig[ys, xs]
                min_i = int(np.argmin(prof))
                min_v = float(prof[min_i])
                if min_v < in_lum - 30.0:
                    border_bgrs.append(orig_crop[ys[min_i], xs[min_i]])
                    thresh = (min_v + in_lum) * 0.5
                    lo = min_i
                    while lo > 0 and prof[lo - 1] < thresh:
                        lo -= 1
                    hi = min_i
                    while hi + 1 < len(prof) and prof[hi + 1] < thresh:
                        hi += 1
                    thicknesses.append(hi - lo + 1)

            if len(border_bgrs) < 16 or len(border_bgrs) < 0.60 * max(1, sampled):
                continue
            border_arr = np.array(border_bgrs, dtype=np.float32)
            if float(np.max(np.std(border_arr, axis=0))) > 24.0:
                continue
            stroke_bgr = np.clip(np.rint(np.median(border_arr, axis=0)), 0, 255).astype(np.uint8)
            stroke_w = max(2, min(10, int(round(float(np.median(thicknesses))))))

            def _snap(idx: int) -> np.ndarray:
                p = cnt[idx % n].astype(np.float32)
                p_prev = cnt[(idx - step) % n].astype(np.float32)
                p_next = cnt[(idx + step) % n].astype(np.float32)
                t = p_next - p_prev
                tl = float(np.hypot(t[0], t[1]))
                if tl < 1e-3:
                    return p
                nx, ny = -t[1] / tl, t[0] / tl
                if (p[0] - cx_m) * nx + (p[1] - cy_m) * ny < 0:
                    nx, ny = -nx, -ny
                ts = np.arange(-4, 13, dtype=np.float32)
                xs = np.clip(np.rint(p[0] + ts * nx).astype(int), 0, cw - 1)
                ys = np.clip(np.rint(p[1] + ts * ny).astype(int), 0, ch - 1)
                min_i = int(np.argmin(gray_orig[ys, xs]))
                return np.array([xs[min_i], ys[min_i]], dtype=np.float32)

            edges = np.diff(np.concatenate(([0], in_gap.astype(np.int8), [0])))
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            new_poly = []
            splines = []
            cur = 0
            for s, e in zip(starts, ends):
                gap_len = int(e - s)
                if gap_len < 18 or gap_len > 0.45 * n:
                    continue
                new_poly.append(cnt[cur:s])
                p0 = _snap(s - 2)
                p1 = _snap(e + 1)
                p0_back = _snap(s - 2 - min(30, s))
                p1_fwd = _snap(e + 1 + min(30, n - e - 2))
                chord = float(np.hypot(*(p1 - p0)))
                t0 = p0 - p0_back
                t0 = t0 / max(1e-3, float(np.hypot(*t0))) * (chord * 0.75)
                t1 = p1_fwd - p1
                t1 = t1 / max(1e-3, float(np.hypot(*t1))) * (chord * 0.75)
                u = np.linspace(0.0, 1.0, max(20, int(chord)))[:, None]
                h00 = 2 * u**3 - 3 * u**2 + 1
                h10 = u**3 - 2 * u**2 + u
                h01 = -2 * u**3 + 3 * u**2
                h11 = u**3 - u**2
                curve = np.rint(h00 * p0 + h10 * t0 + h01 * p1 + h11 * t1).astype(np.int32)
                splines.append(curve)
                new_poly.append(curve)
                cur = e
            if not splines:
                continue
            new_poly.append(cnt[cur:])
            closed_poly = np.vstack(new_poly).reshape(-1, 1, 2)

            rebuilt_inter = np.zeros((ch, cw), dtype=np.uint8)
            cv2.fillPoly(rebuilt_inter, [closed_poly], 255)
            in_fill = gap_mask & (rebuilt_inter > 0)
            painted_crop[in_fill] = np.clip(np.rint(in_med), 0, 255).astype(np.uint8)

            ext_ring = (
                (cv2.dilate(gap_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0)
                & ~gap_mask
                & (rebuilt_inter == 0)
            )
            ext_px = orig_crop[ext_ring]
            if len(ext_px) >= 64:
                ext_g = gray_orig[ext_ring]
                bright_ext = ext_px[ext_g > float(np.mean(stroke_bgr)) + 30.0]
                if len(bright_ext) >= 48 and float(np.max(np.std(bright_ext.astype(np.float32), axis=0))) <= 9.0:
                    ext_med = np.clip(np.rint(np.median(bright_ext.astype(np.float32), axis=0)), 0, 255).astype(np.uint8)
                    painted_crop[gap_mask & (rebuilt_inter == 0)] = ext_med

            for curve in splines:
                cv2.polylines(
                    painted_crop,
                    [curve.reshape(-1, 1, 2)],
                    False,
                    tuple(int(c) for c in stroke_bgr),
                    thickness=stroke_w,
                    lineType=cv2.LINE_AA,
                )

    @staticmethod
    def _subtract_protected_regions(
        local_mask: np.ndarray,
        crop_box: tuple[int, int, int, int],
        protected_regions: list[dict] | None,
    ) -> np.ndarray:
        if local_mask is None or not protected_regions:
            return local_mask
        cx1, cy1, cx2, cy2 = (int(value) for value in crop_box)
        clipped = local_mask.copy()
        for region in protected_regions:
            if not isinstance(region, dict):
                continue
            try:
                rx1, rx2 = sorted((int(region.get("x1", 0)), int(region.get("x2", 0))))
                ry1, ry2 = sorted((int(region.get("y1", 0)), int(region.get("y2", 0))))
            except (TypeError, ValueError):
                continue
            ix1, iy1 = max(cx1, rx1), max(cy1, ry1)
            ix2, iy2 = min(cx2, rx2), min(cy2, ry2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            clipped[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] = 0
        return clipped

    @staticmethod
    def _restore_protected_regions(
        result: np.ndarray,
        source: np.ndarray,
        protected_regions: list[dict] | None,
    ) -> np.ndarray:
        """Restore exact source pixels for protected regions after any feathered/AI composite."""
        if not protected_regions:
            return result
        h, w = source.shape[:2]
        for region in protected_regions:
            if not isinstance(region, dict):
                continue
            try:
                rx1, rx2 = sorted((int(region.get("x1", 0)), int(region.get("x2", 0))))
                ry1, ry2 = sorted((int(region.get("y1", 0)), int(region.get("y2", 0))))
            except (TypeError, ValueError):
                continue
            ix1, iy1 = max(0, rx1), max(0, ry1)
            ix2, iy2 = min(w, rx2), min(h, ry2)
            if ix2 > ix1 and iy2 > iy1:
                result[iy1:iy2, ix1:ix2] = source[iy1:iy2, ix1:ix2]
        return result

    def inpaint(
        self,
        image: np.ndarray,
        boxes: list[BubbleBox],
        *,
        protected_regions: list[dict] | None = None,
        deferred_ai_items: list[dict] | None = None,
        clamp_compact_bubbles: bool = False,
        fill_flat_bubbles: bool = False,
        reconstruct_broken_rims: bool = False,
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
        local_sources = {PANEL_INK_MASK, PAPER_INK_MASK, CLOSED_FLAT_MASK}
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
            pending.difference_update(id(b) for b in cluster)
            x1 = min(b.x1 for b in cluster)
            y1 = min(b.y1 for b in cluster)
            x2 = max(b.x2 for b in cluster)
            y2 = max(b.y2 for b in cluster)

            crop_box = compute_crop_region(x1, y1, x2, y2, w, h)

            cx1, cy1, cx2, cy2 = crop_box
            crop_img = image[cy1:cy2, cx1:cx2]
            local_mask = build_mask(
                (cy2 - cy1, cx2 - cx1),
                [_local_box(b, cx1, cy1) for b in cluster],
                crop_img,
                clamp_compact_bubbles=clamp_compact_bubbles,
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
                    bx1, by1 = max(0, box.x1 - 4), max(0, box.y1 - 4)
                    bx2, by2 = min(w, box.x2 + 4), min(h, box.y2 + 4)
                    pad_crop = image[by1:by2, bx1:bx2]
                    pch, pcw = pad_crop.shape[:2]
                    if pch >= 4 and pcw >= 4:
                        ring = np.zeros((pch, pcw), dtype=bool)
                        ring[:2, :] = True
                        ring[-2:, :] = True
                        ring[:, :2] = True
                        ring[:, -2:] = True
                        fill_bgr = np.median(pad_crop[ring], axis=0).astype(np.uint8)
                        result[box.y1:box.y2, box.x1:box.x2][ink] = fill_bgr
                        self._metric_add("smart_fill_regions")
                        continue
            if len(cluster) == 1 and cluster[0].mask_source == PAPER_INK_MASK:
                ink = local_mask > 127
                if ink.any():
                    near = cv2.dilate(ink.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
                    paper = near & ~ink & (np.min(crop_img, axis=2) >= 235)
                    if paper.any():
                        result[cy1:cy2, cx1:cx2][ink] = np.rint(np.median(crop_img[paper], axis=0)).astype(np.uint8)
                        self._metric_add("smart_fill_regions")
                continue
            others = [_local_box(b, cx1, cy1) for cl in clusters for b in cl if id(b) in pending
                      and b.x1 < cx2 and b.x2 > cx1 and b.y1 < cy2 and b.y2 > cy1]
            hole = None
            if others:
                hole = build_mask(
                    (cy2 - cy1, cx2 - cx1), others, crop_img, repair_ink=False,
                    clamp_compact_bubbles=clamp_compact_bubbles,
                )
                hole = np.maximum(self._subtract_protected_regions(hole, crop_box, protected_regions), local_mask)

            if cluster and all(getattr(b, "mask_source", "") == "border_protected_display" for b in cluster):
                orig_before = result[cy1:cy2, cx1:cx2].copy() if use_hybrid_api else None
                if hole is None:
                    result = self._paint_border_protected_display(result, local_mask, crop_box)
                else:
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
                    ai_candidates.append({
                        "score": score,
                        "crop_box": crop_box,
                        "local_mask": local_mask,
                        "hole": hole,
                        "crop": cur_crop.copy(),
                        "already_local": False,
                    })
                    continue

            orig_before = result[cy1:cy2, cx1:cx2].copy() if (use_hybrid_api and rescue_only and not is_closed_bubble_cluster) else None
            smart_before = int(self.last_metrics().get("smart_fill_regions", 0))
            if fill_flat_bubbles or reconstruct_broken_rims or prioritize_screentone or dm10g_dilation is not None:
                result = self._smart_paint_region(
                    result,
                    local_mask,
                    crop_box,
                    hole=hole,
                    cluster=cluster,
                    fill_flat_bubbles=fill_flat_bubbles,
                    reconstruct_broken_rims=reconstruct_broken_rims,
                    prioritize_screentone=prioritize_screentone,
                    dm10g_dilation=dm10g_dilation,
                )
            else:
                result = self._smart_paint_region(result, local_mask, crop_box, hole=hole, cluster=cluster)
            smart_handled = int(self.last_metrics().get("smart_fill_regions", 0)) > smart_before
            if use_hybrid_api and rescue_only and orig_before is not None and not smart_handled and np.any(local_mask > 127):
                # Measure rescue artifacts on the tighter inner mask (undoing adaptive dilation padding)
                # so white margins outside letters don't dilute blur/seam detection.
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
                return result

            ai_candidates.sort(key=lambda item: item["score"], reverse=True)
            pack_atlas = bool(api_cfg.get("pack_atlas", True))
            max_calls = max(1, int(api_cfg.get("max_api_calls_per_chapter", 3)))

            api_outputs: list[np.ndarray | None] | None = None
            try:
                regions_payload = [
                    {
                        "crop": item["crop"],
                        "mask": item["local_mask"],
                    }
                    for item in ai_candidates
                ]
                api_outputs = inpaint_regions_via_api(
                    regions_payload,
                    provider_id=api_cfg.get("provider_id") or None,
                    model=api_cfg.get("model") or None,
                    quality=api_cfg.get("quality") or None,
                    pack_atlas=pack_atlas,
                    max_calls=max_calls,
                )
            except Exception as exc:
                logger.warning("Hybrid API inpaint failed; falling back to local LaMa: {}", exc)
                api_outputs = None

            from app.inpaint.api_inpaint import is_unedited_ai_echo

            applied_count = 0
            for idx, item in enumerate(ai_candidates):
                ai_crop = api_outputs[idx] if api_outputs is not None and idx < len(api_outputs) else None
                if ai_crop is not None:
                    if is_unedited_ai_echo(item.get("crop"), ai_crop, item["local_mask"]):
                        logger.warning(
                            "Rejecting AI inpaint crop at {}: returned near-identical unedited source inside mask",
                            item["crop_box"],
                        )
                        ai_crop = None
                if ai_crop is not None:
                    x1,y1,x2,y2 = item["crop_box"]
                    previous = result[y1:y2,x1:x2].copy()
                    result = composite_api_region(
                        result,
                        ai_crop,
                        item["local_mask"],
                        item["crop_box"],
                        feather=True,
                    )
                    if not np.array_equal(result[y1:y2,x1:x2], previous):
                        self._metric_add("api_inpaint_regions")
                        applied_count += 1
                        continue
                if not item.get("already_local"):
                    result = self._smart_paint_region(
                        result,
                        item["local_mask"],
                        item["crop_box"],
                        hole=item["hole"],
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

        binary_mask = (mask > 127).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        self._metrics_local.value["mask_components"] = max(0, int(num_labels) - 1)

        result = image.copy()
        h, w = image.shape[:2]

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
                # Dilation must not re-cover protected pixels (bubble outline
                # ink clipped by the caller); feather bleed is covered by the
                # caller's band dilation.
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
            ix1 = max(cx1, rx1)
            iy1 = max(cy1, ry1)
            ix2 = min(cx2, rx2)
            iy2 = min(cy2, ry2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            local_mask[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] = (
                dilated_roi[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1]
            )

            result = self._smart_paint_region(
                result,
                local_mask,
                crop_box,
                feather=True,
                force_lama=force_lama,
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

        binary_mask = (mask > 127).astype(np.uint8) * 255
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        self._metrics_local.value["mask_components"] = max(0, int(num_labels) - 1)

        result = image.copy()
        h, w = image.shape[:2]
        entries: list[dict] = []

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
            ix1 = max(cx1, rx1)
            iy1 = max(cy1, ry1)
            ix2 = min(cx2, rx2)
            iy2 = min(cy2, ry2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            local_mask[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] = (
                dilated_roi[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1]
            )
            entries.append({
                "crop": result[cy1:cy2, cx1:cx2].copy(),
                "mask": local_mask,
                "crop_box": crop_box,
            })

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
            x1,y1,x2,y2 = entry["crop_box"]
            before = result[y1:y2,x1:x2].copy()
            result = composite_api_region(
                result,
                ai_crop,
                entry["mask"],
                entry["crop_box"],
                feather=False,
            )
            if np.array_equal(before, result[y1:y2,x1:x2]):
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
        cls,
        crop: np.ndarray,
        local_mask: np.ndarray,
        fill_color: np.ndarray,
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
            crop,
            local_mask,
            np.clip(np.rint(paper_color), 0, 255).astype(np.uint8),
        )
        if surface is not None:
            self._metric_add("smart_fill_gradient_regions")
            filled[mask_bool] = surface
        else:
            filled[mask_bool] = np.clip(np.rint(paper_color), 0, 255).astype(np.uint8)

        # Repair only tiny notches where giant display letters protruded into panel art or midtones.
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
                n_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(
                    grouped, connectivity=8
                )
                for cid in range(1, n_comp):
                    comp_mask = art_overlap & (comp_labels == cid)
                    if int(np.count_nonzero(comp_mask)) < 80:
                        continue
                    bx, by, bw, bh, _ = (int(v) for v in comp_stats[cid])
                    ay1 = max(0, by - 48)
                    ay2 = min(crop.shape[0], by + bh + 48)
                    ax1 = max(0, bx - 48)
                    ax2 = min(crop.shape[1], bx + bw + 48)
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
            if did_lama:
                self._metric_add("lama_regions")
            else:
                self._metric_add("smart_fill_regions")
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
        fill_flat_bubbles: bool = False,
        reconstruct_broken_rims: bool = False,
        prioritize_screentone: bool = False,
        dm10g_dilation: bool | None = None,
    ) -> np.ndarray:
        cx1, cy1, cx2, cy2 = crop_box
        crop = image[cy1:cy2, cx1:cx2]
        crop_h, crop_w = crop.shape[:2]
        if crop_h < 4 or crop_w < 4:
            return image

        mask_bool = local_mask > 127
        if not np.any(mask_bool):
            return image

        if not force_lama and prioritize_screentone:
            screentone_res = try_screentone_fill_with_mask(crop, local_mask, hole=hole)
            if screentone_res is not None:
                screentone_filled, screentone_mask = screentone_res
                self._metric_add("screentone_fill_regions")
                return self._blend_painted(image, screentone_filled, screentone_mask, crop_box, feather, hole=hole)

        has_neighbor_hole = bool(hole is not None and np.any((hole > 127) & ~mask_bool))
        fill_color = None if force_lama or has_neighbor_hole else self._smart_fill_color(crop, local_mask)
        if fill_color is None and not force_lama and not has_neighbor_hole:
            fill_color = self._ring_fill_color(crop, local_mask)
        if fill_color is None and not force_lama:
            # Tight unmasked white-paper ring fallback: prevents LaMa from pulling outside hair/speedlines
            # into flat white speech bubbles when a nearby box sets has_neighbor_hole=True or 3x context crosses the border.
            hidden_bool = mask_bool if hole is None else (mask_bool | (hole > 127))
            ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            tight_ring = (cv2.dilate(mask_bool.astype(np.uint8), ring_k) > 0) & ~hidden_bool
            if int(np.count_nonzero(tight_ring)) >= 40:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                outer_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
                inner_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                outer_band = (
                    (cv2.dilate(mask_bool.astype(np.uint8), outer_k) > 0)
                    & ~(cv2.dilate(mask_bool.astype(np.uint8), inner_k) > 0)
                    & ~hidden_bool
                )
                is_white_halo_on_art = (
                    int(np.count_nonzero(outer_band)) >= 40
                    and float(np.mean(crop_gray[outer_band] >= 235)) < 0.75
                )
                ring_gray = crop_gray[tight_ring]
                if not is_white_halo_on_art and float(np.mean(ring_gray >= 235)) >= 0.92 and float(np.std(ring_gray)) <= 12.0:
                    fill_color = np.clip(np.rint(np.median(crop[tight_ring], axis=0)), 0, 255).astype(np.uint8)
                elif not is_white_halo_on_art and crop.ndim == 3:
                    ring_px = crop[tight_ring].astype(np.float32)
                    med = np.median(ring_px, axis=0)
                    max_dist = np.max(np.abs(ring_px - med), axis=1)
                    if float(np.mean(max_dist <= 10.0)) >= 0.94 and float(np.max(np.std(ring_px, axis=0))) <= 7.0:
                        fill_color = np.clip(np.rint(med), 0, 255).astype(np.uint8)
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

        flat_filled = False
        orig_crop_for_rim = None
        orig_mask_for_rim = None
        if not force_lama and cluster and fill_flat_bubbles:
            work_mask = local_mask.copy()
            orig_crop_snap = crop.copy()
            if self._fill_flat_bubble_interiors(image, crop, work_mask, hole, cluster, crop_box):
                self._metric_add("smart_fill_regions")
                flat_filled = True
                orig_crop_for_rim = orig_crop_snap
                orig_mask_for_rim = local_mask.copy()
                local_mask = work_mask
                mask_bool = local_mask > 127
                if not np.any(mask_bool):
                    return image
                crop = image[cy1:cy2, cx1:cx2]

        if not force_lama:
            gradient_surface = smart_fill_gradient_surface(crop, local_mask, hole=hole)
            if gradient_surface is not None:
                self._metric_add("smart_fill_regions")
                self._metric_add("smart_fill_gradient_regions")
                filled = crop.copy()
                filled[mask_bool] = gradient_surface
                return self._blend_painted(image, filled, local_mask, crop_box, feather, hole=hole)

        # Fast CPU bypass: tiny isolated specks (<= 180px) on low-edge backgrounds don't need
        # a full 512x512 LaMa ONNX forward pass; OpenCV Telea finishes in <0.5ms cleanly.
        if not force_lama and hole is None:
            mask_area = int(np.count_nonzero(mask_bool))
            if 0 < mask_area <= 180:
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                ctx_mask = ~mask_bool
                if np.any(ctx_mask):
                    crop_edges = cv2.Canny(crop_gray, SMART_FILL_CANNY_LOW, SMART_FILL_CANNY_HIGH)
                    ctx_edge_density = float(np.mean(crop_edges[ctx_mask] > 0))
                    if ctx_edge_density < 0.08:
                        self._metric_add("telea_fast_regions")
                        telea_mask = mask_bool.astype(np.uint8) * 255
                        painted = cv2.inpaint(crop, telea_mask, 3, cv2.INPAINT_TELEA)
                        return self._blend_painted(image, painted, local_mask, crop_box, feather)

        if not force_lama and hole is None and cluster and len(cluster) == 1:
            box0 = cluster[0]
            lmk = getattr(box0, "letters", None)
            if lmk is None:
                lmk = getattr(box0, "letters_mask", None)
            if lmk is not None:
                bx1, by1, bx2, by2 = box0.x1, box0.y1, box0.x2, box0.y2
                b_crop = image[by1:by2, bx1:bx2]
                flat_letters = try_flat_interior_letters_fill(b_crop, lmk)
                if flat_letters is not None:
                    fill_bgr, fill_mask = flat_letters
                    out_img = image.copy()
                    out_img[by1:by2, bx1:bx2][fill_mask] = fill_bgr
                    self._metric_add("smart_fill_regions")
                    return out_img

        self._metric_add("lama_regions")
        out = self._lama_fill(
            image, crop, local_mask, crop_box, feather=feather, hole=hole, dm10g_dilation=dm10g_dilation
        )
        if reconstruct_broken_rims and flat_filled and cluster and orig_crop_for_rim is not None and orig_mask_for_rim is not None:
            self._reconstruct_broken_bubble_rims(
                orig_crop_for_rim,
                out[cy1:cy2, cx1:cx2],
                orig_mask_for_rim,
                cluster,
                crop_box,
            )
        return out

    def _lama_fill(self, image: np.ndarray, crop: np.ndarray, local_mask: np.ndarray, crop_box: tuple,
                   feather: bool = False, hole: np.ndarray | None = None,
                   dm10g_dilation: bool | None = None) -> np.ndarray:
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
                # DM10G (deploy 2026-12-15): model-side dilation radius 10 covers the glow
                # halo the CTD mask leaves outside, so LaMa may repaint it (ghost-glow cure;
                # gate: B/W ghost -0.905, screentone outside-MAE delta 0). Brightness guard
                # caps the radius when a bright collar (leftover white strokes) faces a dark
                # far field, where extra bright context makes LaMa rebuild the glyph (001_64).
                radius = 10
                hole_bin = local_mask > 127
                collar_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
                collar = (cv2.dilate(local_mask, collar_k, iterations=1) > 127) & ~hole_bin
                far_outer_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))
                far_inner_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
                far = (cv2.dilate(local_mask, far_outer_k, iterations=1) > 127) & ~(
                    cv2.dilate(local_mask, far_inner_k, iterations=1) > 127
                )
                if hole is not None:
                    collar &= hole <= 127
                    far &= hole <= 127
                collar_med = float(np.median(crop_gray[collar])) if int(np.count_nonzero(collar)) >= 24 else -1.0
                far_med = float(np.median(crop_gray[far])) if int(np.count_nonzero(far)) >= 24 else -1.0
                if collar_med >= 180.0 and far_med >= 0.0 and (collar_med - far_med) > 80.0:
                    radius = 2
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
                model_mask = cv2.dilate(local_mask, kernel, iterations=1)
            else:
                # Legacy tight dilation (rollback path): build_mask already applies 7x7-9x9
                # dilation; keep extra model_mask dilation tight (1-2px on textured art,
                # 1-4px on smoother regions) so real boundary strokes anchor LaMa.
                max_ctx_radius = min(LAMA_MASK_DILATE_MAX, 2 if textured_art else 4)
                radius = int(np.clip(round(side * 0.015), 1, max_ctx_radius))
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
                candidate = cv2.dilate(local_mask, kernel, iterations=1)
                probe_r = max(3, radius)
                probe_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (probe_r * 2 + 1, probe_r * 2 + 1))
                collar = (cv2.dilate(local_mask, probe_kernel, iterations=1) > 127) & (local_mask <= 127)
                if hole is not None:
                    collar &= hole <= 127
                # Skip extra dilation when the outer collar already crosses a sharp high-contrast wall
                # (e.g. a white oval/bubble rim bordering black background) so LaMa won't bleed across it.
                high_contrast_rim = (
                    int(np.count_nonzero(collar)) >= 24
                    and float(crop_gray[collar].std()) >= 55.0
                )
                if not high_contrast_rim:
                    model_mask = candidate
        self._ensure_session()
        cx1, cy1, cx2, cy2 = crop_box
        crop_h, crop_w = crop.shape[:2]
        fill_mask = model_mask if hole is None else cv2.bitwise_or(model_mask, hole)

        # Trim dead margin outside the actual mask extent when it meaningfully shrinks LaMa pixels,
        # preserving wider structural context around detailed artwork for FFC line continuation.
        tx1, ty1, tx2, ty2 = 0, 0, crop_w, crop_h
        my, mx = np.where(model_mask > 127)
        mh = mw = 0
        if len(my):
            mh = int(my.max()) - int(my.min()) + 1
            mw = int(mx.max()) - int(mx.min()) + 1
            # Manual feather path uses wider crops that still shrink cleanly.
            if feather:
                if textured_art:
                    pad = min(84, max(40, int(round(0.50 * max(mh, mw)))))
                else:
                    pad = min(48, max(24, int(round(0.35 * max(mh, mw)))))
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
        min_dim = max(1, min(work_h, work_w))
        aspect = max_dim / min_dim
        long_crop = (
            not self.dynamic_lama
            and max_dim > INPAINT_SIZE
            and aspect >= FIXED_LAMA_TILE_ASPECT
        )
        texture_tiling = False
        if (
            INPAINT_NATIVE_TILE_ENABLED
            and max_dim > DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM
            and int(np.count_nonzero(work_write > 127)) >= INPAINT_NATIVE_TILE_MASK_AREA_MIN
        ):
            work_edges = crop_edges[ty1:ty2, tx1:tx2]
            context = work_write <= 127
            edge_density = float(np.mean(work_edges[context] > 0)) if np.any(context) else 0.0
            texture_tiling = edge_density >= INPAINT_NATIVE_TILE_EDGE_DENSITY_MIN

        crop_pixels = int(work_h * work_w)
        dynamic_native_ok = bool(
            self.dynamic_lama
            and not feather
            and max_dim <= DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM
            and crop_pixels <= DYNAMIC_LAMA_MAX_SINGLE_CROP_PIXELS
        )
        if dynamic_native_ok:
            self._metric_add("lama_native_single_regions")
            work_painted = self._lama_fill_single(work_crop, work_fill)
        elif long_crop or texture_tiling or (feather and max_dim > INPAINT_SIZE):
            self._metric_add("lama_tiled_regions")
            work_painted = self._lama_fill_tiled(work_crop, work_fill, own=work_write)
        else:
            work_painted = self._lama_fill_single(work_crop, work_fill)

        # Selective 2-pass coarse-to-fine rescue when large textured holes collapse into blurry gray soup.
        if (
            not feather
            and hole is None
            and len(my)
            and mh >= 96
            and mw >= 96
            and textured_art
            and float((work_write > 127).mean()) >= 0.22
        ):
            write_bin = work_write > 127
            inner = cv2.erode(write_bin.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
            work_ctx = ~write_bin
            if int(np.count_nonzero(inner)) >= 256 and int(np.count_nonzero(work_ctx)) >= 256:
                src_g = cv2.cvtColor(work_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
                pnt_g = cv2.cvtColor(work_painted, cv2.COLOR_BGR2GRAY).astype(np.float32)
                lap_s = np.abs(cv2.Laplacian(src_g, cv2.CV_32F, ksize=3))
                lap_p = np.abs(cv2.Laplacian(pnt_g, cv2.CV_32F, ksize=3))
                ctx_e = float(np.percentile(lap_s[work_ctx], 90))
                inner_e = float(np.percentile(lap_p[inner], 90))
                ctx_std = max(1.0, float(np.std(src_g[work_ctx])))
                inner_std = float(np.std(pnt_g[inner]))
                if ctx_e >= 25.0 and inner_e < 0.40 * ctx_e and inner_std < 0.55 * ctx_std:
                    self._metric_add("lama_refine_passes")
                    work_crop_2 = np.where(write_bin[:, :, None], work_painted, work_crop)
                    inner_mask_2 = cv2.dilate(inner.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) * 255
                    refined_2 = self._lama_fill_single(work_crop_2, inner_mask_2)
                    work_painted = np.where(inner[:, :, None], refined_2, work_painted)

        # Base finishing on real context outside the write mask and any still-unpainted text.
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

    @staticmethod
    def _resize_mask_preserve_support(
        mask: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        width, height = max(1, int(width)), max(1, int(height))
        source = (mask > 127).astype(np.uint8) * 255
        src_h, src_w = source.shape[:2]
        if (src_w, src_h) == (width, height):
            return source
        if width < src_w or height < src_h:
            coverage = cv2.resize(
                source.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_AREA,
            )
            return (coverage >= 64.0).astype(np.uint8) * 255
        return cv2.resize(source, (width, height), interpolation=cv2.INTER_NEAREST)

    _FFT_SMOOTH_DIMS = (64, 80, 96, 112, 128, 144, 160, 192, 224, 240, 256, 288, 320, 384, 432, 480, 512, 576, 640)

    @classmethod
    def _snap_fft_dim(cls, size: int) -> int:
        n = max(16, int(size))
        for bucket in cls._FFT_SMOOTH_DIMS:
            if n <= bucket:
                return bucket
        return ((n + 15) // 16) * 16

    def _lama_fill_single(self, crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray:
        if self.dynamic_lama:
            return self._lama_fill_single_dynamic(crop, local_mask)
        return self._lama_fill_single_fixed(crop, local_mask)

    @staticmethod
    def _dynamic_lama_max_dim(crop: np.ndarray, local_mask: np.ndarray) -> int:
        max_dim = DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM
        if max(crop.shape[:2]) <= 384 or max_dim <= 384:
            return max_dim
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        edges = cv2.Canny(gray, SMART_FILL_CANNY_LOW, SMART_FILL_CANNY_HIGH)
        context = local_mask <= 127
        if np.any(context):
            edge_density = float(np.mean(edges[context] > 0))
            if edge_density < 0.008:
                gray_f = gray.astype(np.float32)
                hp = gray_f - cv2.GaussianBlur(gray_f, (5, 5), 1.0)
                ctx_hp = hp[context]
                hp_mad = 1.4826 * float(np.median(np.abs(ctx_hp - float(np.median(ctx_hp)))))
                if hp_mad >= 1.5:
                    return max_dim
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
                safe = cv2.erode(context.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                collar = (cv2.dilate(local_mask, kernel) > 127) & safe
                # A single stroke passing the hole can matter more than a smooth crop average.
                if np.count_nonzero(edges[collar]) < max(10, .008 * np.count_nonzero(collar)):
                    return min(max_dim, 384)
        return max_dim

    def _lama_fill_single_dynamic(self, crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray:
        crop_h, crop_w = crop.shape[:2]
        max_side = self._dynamic_lama_max_dim(crop, local_mask)

        scale = min(
            1.0,
            max_side / max(crop_h, crop_w),
        )
        new_h = max(1, int(round(crop_h * scale)))
        new_w = max(1, int(round(crop_w * scale)))

        if new_h != crop_h or new_w != crop_w:
            crop_resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            mask_resized = self._resize_mask_preserve_support(local_mask, new_w, new_h)
        else:
            crop_resized = crop
            mask_resized = local_mask

        canvas_h = self._snap_fft_dim(new_h)
        canvas_w = self._snap_fft_dim(new_w)
        pad_y = (canvas_h - new_h) // 2
        pad_x = (canvas_w - new_w) // 2
        pad_bottom = canvas_h - new_h - pad_y
        pad_right = canvas_w - new_w - pad_x

        border_mode = (
            cv2.BORDER_REFLECT_101
            if min(new_h, new_w) > max(pad_y, pad_bottom, pad_x, pad_right) + 1
            else cv2.BORDER_REPLICATE
        )
        canvas = cv2.copyMakeBorder(
            crop_resized, pad_y, pad_bottom, pad_x, pad_right, border_mode
        )
        mask_canvas = cv2.copyMakeBorder(
            mask_resized, pad_y, pad_bottom, pad_x, pad_right, border_mode
        )

        painted_full = self._run_lama(canvas, mask_canvas)
        painted_crop = painted_full[pad_y:pad_y + new_h, pad_x:pad_x + new_w]

        if new_h == crop_h and new_w == crop_w:
            return painted_crop
        return cv2.resize(painted_crop, (crop_w, crop_h), interpolation=cv2.INTER_LANCZOS4)

    def _lama_fill_single_fixed(self, crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray:
        crop_h, crop_w = crop.shape[:2]
        scale = INPAINT_SIZE / max(crop_h, crop_w)
        new_h = max(1, int(round(crop_h * scale)))
        new_w = max(1, int(round(crop_w * scale)))
        pad_y = (INPAINT_SIZE - new_h) // 2
        pad_x = (INPAINT_SIZE - new_w) // 2

        crop_resized = cv2.resize(
            crop,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4,
        )
        pad_bottom = INPAINT_SIZE - new_h - pad_y
        pad_right = INPAINT_SIZE - new_w - pad_x
        border_mode = (
            cv2.BORDER_REFLECT_101
            if min(new_h, new_w) > max(pad_y, pad_bottom, pad_x, pad_right) + 1
            else cv2.BORDER_REPLICATE
        )
        canvas = cv2.copyMakeBorder(
            crop_resized, pad_y, pad_bottom, pad_x, pad_right, border_mode
        )

        mask_resized = self._resize_mask_preserve_support(local_mask, new_w, new_h)
        mask_canvas = cv2.copyMakeBorder(
            mask_resized, pad_y, pad_bottom, pad_x, pad_right, border_mode
        )

        painted_full = self._run_lama(canvas, mask_canvas)
        painted_crop = painted_full[pad_y:pad_y + new_h, pad_x:pad_x + new_w]

        interpolation = cv2.INTER_AREA if scale > 1.0 else cv2.INTER_LANCZOS4
        return cv2.resize(painted_crop, (crop_w, crop_h), interpolation=interpolation)

    def _cpu_fallback_active(self) -> bool:
        """True while sessions must rebuild on CPU (pinned or cooling down)."""
        return self._cpu_session_fallback or time.monotonic() < self._cpu_fallback_until

    def _rebuild_cpu_session_locked(self):
        """Swap in a CPU-only session; caller must hold _session_lock."""
        is_dynamic = bool(self.dynamic_lama)
        self.session = make_session(
            self.lama_model_path,
            serialize_inference=(
                not is_dynamic and not FIXED_LAMA_CONCURRENT_INFERENCE
            ),
            enable_cpu_mem_arena=True if is_dynamic else None,
            enable_mem_pattern=True if is_dynamic else None,
            providers_override=["CPUExecutionProvider"],
        )
        self._session_run_count = 0
        return self.session

    def _maybe_restore_preferred_session(self) -> None:
        """Retry the preferred provider once a transient cooldown expires."""
        if self._cpu_session_fallback or not self._cpu_fallback_until:
            return
        if time.monotonic() < self._cpu_fallback_until:
            return
        with self._session_lock:
            # Re-check inside the lock: another thread may have restored
            # the session or pinned the CPU fallback meanwhile.
            if self._cpu_session_fallback or not self._cpu_fallback_until:
                return
            if time.monotonic() < self._cpu_fallback_until:
                return
            is_dynamic = bool(self.dynamic_lama)
            try:
                session = make_session(
                    self.lama_model_path,
                    serialize_inference=(
                        not is_dynamic and not FIXED_LAMA_CONCURRENT_INFERENCE
                    ),
                    enable_cpu_mem_arena=True if is_dynamic else None,
                    enable_mem_pattern=True if is_dynamic else None,
                )
            except Exception:
                logger.exception(
                    "LaMa preferred-provider restore failed for {}; "
                    "staying on CPU for another cooldown",
                    self.lama_model_path,
                )
                self._cpu_fallback_until = (
                    time.monotonic() + _TRANSIENT_CPU_COOLDOWN_SECONDS
                )
                return
            self.session = session
            self._session_run_count = 0
            self._cpu_fallback_until = 0.0
            logger.info(
                "LaMa transient CPU cooldown expired; preferred provider "
                "restored for {}",
                self.lama_model_path,
            )

    def _run_session(self, feed: dict) -> np.ndarray:
        """Run the LaMa session, rebuilding once on CPU if the run fails.

        Session creation can succeed while the first run() fails (ORT 1.24.1
        OV-EP constant-output name bug on pre-F1 slash-named graphs). The CPU
        rebuild keeps clean working on any graph/provider combination; the
        model and contract are unchanged, so only the session object swaps.

        A permanent failure (EP/graph rejection) pins CPU for the process;
        a transient one (e.g. allocation pressure) only starts a bounded
        CPU cooldown, after which the preferred provider is retried.
        """
        self._maybe_restore_preferred_session()
        session = self.session
        try:
            return session.run([self.output_name], feed)[0]
        except ORT_RUN_FAILURES as exc:
            return self._recover_from_run_failure(session, exc, feed, depth=0)

    def _recover_from_run_failure(
        self, failed_session, exc: BaseException, feed: dict, *, depth: int
    ) -> np.ndarray:
        with self._session_lock:
            if self.session is not failed_session:
                # Another thread already rebuilt the session after failing
                # on the same one (double-checked locking): retry on the
                # current session instead of rebuilding a second time.
                session = self.session
                rebuilt_here = False
            elif self._cpu_session_fallback:
                # The pinned CPU session itself failed; nothing to fall
                # back to.
                raise
            else:
                if is_permanent_ort_run_failure(exc):
                    self._cpu_session_fallback = True
                    self._cpu_fallback_until = 0.0
                else:
                    self._cpu_fallback_until = (
                        time.monotonic() + _TRANSIENT_CPU_COOLDOWN_SECONDS
                    )
                logger.exception(
                    "LaMa session run failed for {}; rebuilding on "
                    "CPUExecutionProvider",
                    self.lama_model_path,
                )
                session = self._rebuild_cpu_session_locked()
                rebuilt_here = True
        if rebuilt_here or depth >= 1:
            return session.run([self.output_name], feed)[0]
        try:
            return session.run([self.output_name], feed)[0]
        except ORT_RUN_FAILURES as retry_exc:
            # The session another thread swapped in failed as well; recover
            # against it once (bounded by depth).
            return self._recover_from_run_failure(
                session, retry_exc, feed, depth=depth + 1
            )

    def _run_lama(self, canvas: np.ndarray, mask_canvas: np.ndarray) -> np.ndarray:
        self._ensure_session()
        self._metric_add("lama_model_runs")
        crop_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        img_blob = np.ascontiguousarray(
            (crop_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        )
        mask_blob = np.ascontiguousarray(
            (mask_canvas > 127).astype(np.float32)[None, None]
        )
        # Dynamic LaMa ignores masked input pixels (X3 ablation B5); keep zeroing only on fixed 512.
        if not self.dynamic_lama:
            img_blob = np.ascontiguousarray(img_blob * (1.0 - mask_blob))
        feed = {self.image_input: img_blob, self.mask_input: mask_blob}

        if self.dynamic_lama or not self._serialize_fixed_inference:
            model_started_at = time.perf_counter()
            output = self._run_session(feed)
            self._metric_add(
                "lama_model_ms",
                round((time.perf_counter() - model_started_at) * 1000.0),
            )
            if not self.dynamic_lama:
                self._session_run_count += 1
        else:
            lock_started_at = time.perf_counter()
            with self._session_lock:
                self._metric_add(
                    "session_lock_wait_ms",
                    round((time.perf_counter() - lock_started_at) * 1000.0),
                )
                self._recycle_fixed_session_if_needed()
                model_started_at = time.perf_counter()
                output = self._run_session(feed)
                measured_model_ms = (
                    time.perf_counter() - model_started_at
                ) * 1000.0
                timing_provider = getattr(self.session, "last_run_timing", None)
                run_timing = (
                    timing_provider()
                    if callable(timing_provider)
                    else {
                        "global_lock_wait_ms": 0.0,
                        "model_run_ms": measured_model_ms,
                    }
                )
                self._metric_add(
                    "ort_global_lock_wait_ms",
                    round(run_timing["global_lock_wait_ms"]),
                )
                self._metric_add(
                    "lama_model_ms",
                    round(run_timing["model_run_ms"]),
                )
                self._session_run_count += 1

        painted_rgb = decode_lama_output(output, self.lama_contract)
        return cv2.cvtColor(painted_rgb, cv2.COLOR_RGB2BGR)

    def _lama_fill_tiled(self, crop: np.ndarray, local_mask: np.ndarray, own: np.ndarray | None = None) -> np.ndarray:
        h, w = crop.shape[:2]
        tile = DYNAMIC_LAMA_TILE if self.dynamic_lama else INPAINT_SIZE
        overlap = min(DYNAMIC_LAMA_TILE_OVERLAP if self.dynamic_lama else MANUAL_TILE_OVERLAP, tile // 4)
        step = tile - overlap

        work_img = crop.copy()
        work_mask = local_mask.copy()
        remaining_own = (local_mask if own is None else own).copy()

        output = np.zeros((h, w, 3), dtype=np.float32)
        weights = np.zeros((h, w), dtype=np.float32)

        y_starts = self._tile_starts(h, tile, step)
        x_starts = self._tile_starts(w, tile, step)
        for y0 in y_starts:
            y1 = min(h, y0 + tile)
            for x0 in x_starts:
                x1 = min(w, x0 + tile)
                tile_img = work_img[y0:y1, x0:x1]
                tile_mask = work_mask[y0:y1, x0:x1]
                tile_h, tile_w = tile_img.shape[:2]
                wy = self._tile_weight(tile_h, overlap, y0 > 0, y1 < h)
                wx = self._tile_weight(tile_w, overlap, x0 > 0, x1 < w)
                weight = wy[:, None] * wx[None, :]

                if not np.any(remaining_own[y0:y1, x0:x1] > 127):
                    output[y0:y1, x0:x1] += tile_img.astype(np.float32) * weight[:, :, None]
                    weights[y0:y1, x0:x1] += weight
                    continue

                tile_painted = self._lama_fill_single(tile_img, tile_mask)
                output[y0:y1, x0:x1] += tile_painted.astype(np.float32) * weight[:, :, None]
                weights[y0:y1, x0:x1] += weight

                # Propagate confident interior pixels so adjacent tiles align cleanly without double lines.
                core = (weight >= 0.5) & (tile_mask > 127)
                if np.any(core):
                    work_img[y0:y1, x0:x1][core] = tile_painted[core]
                    work_mask[y0:y1, x0:x1][core] = 0
                    remaining_own[y0:y1, x0:x1][core] = 0

        weights = np.maximum(weights, 1e-6)
        return np.clip(np.rint(output / weights[:, :, None]), 0, 255).astype(np.uint8)

    @staticmethod
    def _tile_starts(length: int, tile: int, step: int) -> list[int]:
        if length <= tile:
            return [0]
        starts = list(range(0, max(1, length - tile + 1), step))
        last = length - tile
        if starts[-1] != last:
            starts.append(last)
        return starts

    @staticmethod
    def _tile_weight(length: int, overlap: int, has_before: bool, has_after: bool) -> np.ndarray:
        weight = np.ones(length, dtype=np.float32)
        if overlap <= 0:
            return weight
        ov = min(overlap, length)
        # Keep a narrow 24px cosine seam centered in the overlap band so adjacent tiles
        # don't average two different predictions across 64-128px (which causes double-line ghosting).
        band = min(24, max(4, ov // 2))
        mid = ov // 2
        start = max(0, mid - band // 2)
        end = min(ov, start + band)
        ramp = np.zeros(ov, dtype=np.float32)
        ramp[end:] = 1.0
        if end > start:
            ramp[start:end] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, end - start, dtype=np.float32))
        if has_before:
            weight[:ov] = np.minimum(weight[:ov], ramp)
        if has_after:
            weight[-ov:] = np.minimum(weight[-ov:], ramp[::-1])
        return weight
