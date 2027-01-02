"""LaMa ONNX session lifecycle, warmup, and dynamic/fixed/tiled inference mixin."""
from __future__ import annotations

import gc
import os
import sys as _sys
import time

import cv2
import numpy as np

from app.config import (
    LAMA_DYNAMIC_FALLBACK_MODEL,
    LAMA_DYNAMIC_MODEL,
    LAMA_MODEL,
)
from app.detector.boxes import BubbleBox
from app.logging_config import logger
from app.model_contracts import validate_lama_session
from app.ort_utils import make_session
from app.parameters import (
    DYNAMIC_LAMA_MAX_SINGLE_CROP_DIM,
    DYNAMIC_LAMA_TILE,
    DYNAMIC_LAMA_TILE_OVERLAP,
    FIXED_LAMA_CONCURRENT_INFERENCE,
    FIXED_LAMA_RECYCLE_MEMORY_LIMIT_BYTES,
    FIXED_LAMA_SESSION_MAX_RUNS,
    INPAINT_PRELOAD_WARM_SHAPES,
    INPAINT_PRELOAD_WARMUP_ENABLED,
    INPAINT_SIZE,
    MANUAL_TILE_OVERLAP,
    SMART_FILL_CANNY_HIGH,
    SMART_FILL_CANNY_LOW,
    preload_warm_shape_count,
)
from app.runtime_responsiveness import detect_hardware_profile

_FIXED_LAMA_RECYCLE_ENV = "MANGA_FIXED_LAMA_SESSION_RECYCLE"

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
    return b.shifted(-cx1, -cy1)


def _mod(name: str, default):
    mod = _sys.modules.get("app.inpaint.lama_inpainter")
    return getattr(mod, name, default) if mod is not None else default


def _lama_model_candidates(prefer_dynamic: bool) -> list:
    """Ordered LaMa model candidates: winner dynamic -> fallback dynamic -> fixed."""
    fixed_model = _mod("LAMA_MODEL", LAMA_MODEL)
    if not prefer_dynamic:
        return [fixed_model]
    candidates = []
    for path in (_mod("LAMA_DYNAMIC_MODEL", LAMA_DYNAMIC_MODEL), _mod("LAMA_DYNAMIC_FALLBACK_MODEL", LAMA_DYNAMIC_FALLBACK_MODEL)):
        if path.is_file() and path not in candidates:
            candidates.append(path)
    candidates.append(fixed_model)
    return candidates


class LamaRuntimeMixin:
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

    def begin_preload(self) -> None:
        """Mark startup preload pending before the background thread starts."""
        self._preload_requested = True
        self._preload_done.clear()

    def preload(self) -> None:
        with self._preload_serial_lock:
            if self._preload_warmed:
                return
            if not self._preload_requested:
                self._preload_requested = True
                self._preload_done.clear()
            started = time.perf_counter()
            try:
                self._ensure_session(wait_for_preload=False)
                self._warmup_preloaded_shapes()
            finally:
                self._preload_done.set()
                self._preload_warmed = self.session is not None
            if self._preload_warmed:
                logger.info(
                    "Inpaint preload complete in {:.1f} ms",
                    (time.perf_counter() - started) * 1000.0,
                )

    def _warmup_preloaded_shapes(self) -> None:
        if not _mod("INPAINT_PRELOAD_WARMUP_ENABLED", INPAINT_PRELOAD_WARMUP_ENABLED):
            return
        session = self.session
        if session is None or not self.dynamic_lama:
            return
        if not (self.image_input and self.mask_input and self.output_name):
            return
        try:
            providers = list(session.get_providers())
        except Exception:
            return
        if providers == ["CPUExecutionProvider"]:
            return
        warm_shapes = _mod("INPAINT_PRELOAD_WARM_SHAPES", INPAINT_PRELOAD_WARM_SHAPES)
        try:
            profile = _mod("detect_hardware_profile", detect_hardware_profile)()
            if profile.get("low_memory"):
                return
            warm_count = _mod("preload_warm_shape_count", preload_warm_shape_count)(profile.get("memory_gb"))
        except Exception:
            warm_count = len(warm_shapes)
        for height, width in warm_shapes[:warm_count]:
            feed = {
                self.image_input: np.full(
                    (1, 3, height, width), 0.5, dtype=np.float32
                ),
                self.mask_input: np.zeros(
                    (1, 1, height, width), dtype=np.float32
                ),
            }
            try:
                session.run([self.output_name], feed)
            except Exception as exc:
                logger.warning(
                    "Inpaint preload warmup failed for {}x{}: {}",
                    height,
                    width,
                    type(exc).__name__,
                )

    def _configure_loaded_session(
        self,
        session,
        model_path,
        *,
        expected_dynamic: bool,
    ) -> None:
        contract = _mod("validate_lama_session", validate_lama_session)(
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

    def _ensure_session(self, *, wait_for_preload: bool = True) -> None:
        if self.session is not None:
            if wait_for_preload:
                self._preload_done.wait()
            return
        with self._session_lock:
            if self.session is not None:
                if wait_for_preload:
                    self._preload_done.wait()
                return

            prefer_dynamic = self._prefer_dynamic
            candidates = _lama_model_candidates(prefer_dynamic)
            dynamic_paths = (
                _mod("LAMA_DYNAMIC_MODEL", LAMA_DYNAMIC_MODEL),
                _mod("LAMA_DYNAMIC_FALLBACK_MODEL", LAMA_DYNAMIC_FALLBACK_MODEL),
            )
            make_sess = _mod("make_session", make_session)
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
                        session = make_sess(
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
        if wait_for_preload:
            self._preload_done.wait()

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
            return (coverage >= 32.0).astype(np.uint8) * 255
        return cv2.resize(source, (width, height), interpolation=cv2.INTER_NEAREST)

    _FFT_SMOOTH_DIMS = (64, 80, 96, 112, 128, 144, 160, 192, 224, 240, 256, 288, 320, 384, 432, 480, 512, 576, 640)
    # DirectML compiles D3D12 metacommands per unique (H, W) dynamic shape;
    # snapping to 4 coarse buckets (<=16 total shapes vs 361) eliminates
    # repeated GPU pipeline recompiles across slices.
    _DML_BUCKET_DIMS = (256, 384, 512, 640)

    def _uses_directml(self) -> bool:
        session = self.session
        if session is None:
            return False
        try:
            return "DmlExecutionProvider" in (session.get_providers() or ())
        except Exception:
            return False

    @classmethod
    def _snap_fft_dim(cls, size: int, *, directml: bool = False) -> int:
        n = max(16, int(size))
        buckets = cls._DML_BUCKET_DIMS if directml else cls._FFT_SMOOTH_DIMS
        for bucket in buckets:
            if n <= bucket:
                return bucket
        step = 64 if directml else 16
        return ((n + step - 1) // step) * step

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

    @staticmethod
    def _pad_crop_and_mask(
        crop_resized: np.ndarray,
        mask_resized: np.ndarray,
        pad_y: int,
        pad_bottom: int,
        pad_x: int,
        pad_right: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        new_h, new_w = crop_resized.shape[:2]
        if min(new_h, new_w) > max(pad_y, pad_bottom, pad_x, pad_right) + 1:
            canvas = cv2.copyMakeBorder(
                crop_resized, pad_y, pad_bottom, pad_x, pad_right, cv2.BORDER_REFLECT_101
            )
            mask_canvas = cv2.copyMakeBorder(
                mask_resized, pad_y, pad_bottom, pad_x, pad_right, cv2.BORDER_REFLECT_101
            )
            return canvas, mask_canvas
        # Narrow/elongated fallback: never replicate mask=255 across the entire padding
        # band (destroys context -> gray wash), and never replicate masked edge text as
        # known background. Replace masked 1px border pixels on a scratch copy with
        # unmasked median color before BORDER_REPLICATE, and zero-pad mask_canvas.
        edge_safe = crop_resized
        border_m = np.zeros((new_h, new_w), dtype=bool)
        border_m[0, :] = border_m[-1, :] = border_m[:, 0] = border_m[:, -1] = True
        masked_border = border_m & (mask_resized > 127)
        if np.any(masked_border):
            edge_safe = crop_resized.copy()
            unmasked = mask_resized <= 127
            fill_val = (
                np.median(crop_resized[unmasked], axis=0).astype(np.uint8)
                if np.any(unmasked)
                else np.median(crop_resized.reshape(-1, crop_resized.shape[-1]), axis=0).astype(np.uint8)
            )
            edge_safe[masked_border] = fill_val
        canvas = cv2.copyMakeBorder(
            edge_safe, pad_y, pad_bottom, pad_x, pad_right, cv2.BORDER_REPLICATE
        )
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = crop_resized
        mask_canvas = cv2.copyMakeBorder(
            mask_resized, pad_y, pad_bottom, pad_x, pad_right, cv2.BORDER_CONSTANT, value=0
        )
        return canvas, mask_canvas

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

        use_dml = self._uses_directml()
        canvas_h = self._snap_fft_dim(new_h, directml=use_dml)
        canvas_w = self._snap_fft_dim(new_w, directml=use_dml)
        pad_y = (canvas_h - new_h) // 2
        pad_x = (canvas_w - new_w) // 2
        pad_bottom = canvas_h - new_h - pad_y
        pad_right = canvas_w - new_w - pad_x

        canvas, mask_canvas = self._pad_crop_and_mask(
            crop_resized, mask_resized, pad_y, pad_bottom, pad_x, pad_right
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
        mask_resized = self._resize_mask_preserve_support(local_mask, new_w, new_h)
        canvas, mask_canvas = self._pad_crop_and_mask(
            crop_resized, mask_resized, pad_y, pad_bottom, pad_x, pad_right
        )

        painted_full = self._run_lama(canvas, mask_canvas)
        painted_crop = painted_full[pad_y:pad_y + new_h, pad_x:pad_x + new_w]

        interpolation = cv2.INTER_AREA if scale > 1.0 else cv2.INTER_LANCZOS4
        return cv2.resize(painted_crop, (crop_w, crop_h), interpolation=interpolation)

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
        for yi, y0 in enumerate(y_starts):
            y1 = min(h, y0 + tile)
            ov_top = (min(h, y_starts[yi - 1] + tile) - y0) if yi > 0 else 0
            ov_bot = (y1 - y_starts[yi + 1]) if yi + 1 < len(y_starts) else 0
            for xi, x0 in enumerate(x_starts):
                x1 = min(w, x0 + tile)
                ov_left = (min(w, x_starts[xi - 1] + tile) - x0) if xi > 0 else 0
                ov_right = (x1 - x_starts[xi + 1]) if xi + 1 < len(x_starts) else 0
                tile_img = work_img[y0:y1, x0:x1]
                tile_mask = work_mask[y0:y1, x0:x1]
                tile_h, tile_w = tile_img.shape[:2]
                wy = self._tile_weight(tile_h, ov_top, ov_bot)
                wx = self._tile_weight(tile_w, ov_left, ov_right)
                weight = wy[:, None] * wx[None, :]

                if not np.any(remaining_own[y0:y1, x0:x1] > 127):
                    # Never blend uncleaned work_mask pixels from a skipped tile into
                    # a neighboring tile's cleaned overlap seam.
                    safe_weight = np.where(tile_mask > 127, 0.0, weight)
                    output[y0:y1, x0:x1] += tile_img.astype(np.float32) * safe_weight[:, :, None]
                    weights[y0:y1, x0:x1] += safe_weight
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

        valid = weights > 1e-6
        res = crop.copy()
        res[valid] = np.clip(np.rint(output[valid] / weights[valid, None]), 0, 255).astype(np.uint8)
        return res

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
    def _tile_weight(length: int, ov_before: int, ov_after: int) -> np.ndarray:
        weight = np.ones(length, dtype=np.float32)

        def _ramp(ov: int) -> np.ndarray:
            ov = min(max(0, int(ov)), length)
            if ov <= 0:
                return np.empty(0, dtype=np.float32)
            # Narrow 24px cosine seam centered in the ACTUAL overlap with the neighbor
            # tile so both tiles cross 0.5 at the exact same pixel (no double-line blur).
            band = min(24, max(4, ov // 2))
            mid = ov // 2
            start = max(0, mid - band // 2)
            end = min(ov, start + band)
            ramp = np.zeros(ov, dtype=np.float32)
            ramp[end:] = 1.0
            if end > start:
                ramp[start:end] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, end - start, dtype=np.float32))
            return ramp

        if ov_before > 0:
            r_pre = _ramp(ov_before)
            weight[:len(r_pre)] = np.minimum(weight[:len(r_pre)], r_pre)
        if ov_after > 0:
            r_post = _ramp(ov_after)[::-1]
            weight[length - len(r_post):] = np.minimum(weight[length - len(r_post):], r_post)
        return weight
