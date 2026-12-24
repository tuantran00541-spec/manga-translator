"""LaMa session run/recovery mixin.

Split out of lama_inpainter.py to keep that module under the deslop
long-file ceiling; behavior is unchanged (same methods, same state).
"""

import time

import cv2
import numpy as np

from app.detector import ctd_native as _cn
from app.logging_config import logger
from app.model_contracts import decode_lama_output
from app.ort_utils import ORT_RUN_FAILURES, is_permanent_ort_run_failure, make_session
from app.parameters import FIXED_LAMA_CONCURRENT_INFERENCE

# How long a transient LaMa run failure (e.g. allocation pressure) keeps
# sessions on CPU before the preferred provider is retried.
_TRANSIENT_CPU_COOLDOWN_SECONDS = 120.0


class LamaSessionRecoveryMixin:
    def _session_is_cpu(self, session) -> bool:
        if session is getattr(self, "_cpu_session_obj", None):
            return True
        get_providers = getattr(session, "get_providers", None)
        if callable(get_providers):
            try:
                return list(get_providers()) == ["CPUExecutionProvider"]
            except Exception:
                return False
        return False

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
        self._cpu_session_obj = self.session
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
            elif self._cpu_session_fallback and self._session_is_cpu(
                failed_session
            ):
                # The pinned CPU session itself failed; nothing to fall
                # back to. (Pinned but the live session is not the CPU
                # session: fall through and rebuild again.)
                raise
            else:
                permanent = is_permanent_ort_run_failure(exc)
                logger.exception(
                    "LaMa session run failed for {}; rebuilding on "
                    "CPUExecutionProvider",
                    self.lama_model_path,
                )
                # Rebuild first, pin second: if make_session throws,
                # the pin/cooldown state stays untouched so the next
                # run retries the rebuild instead of wedging on the
                # failed session forever.
                session = self._rebuild_cpu_session_locked()
                if permanent:
                    self._cpu_session_fallback = True
                    self._cpu_fallback_until = 0.0
                else:
                    self._cpu_fallback_until = (
                        time.monotonic() + _TRANSIENT_CPU_COOLDOWN_SECONDS
                    )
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
        img_blob = _cn.blob_pack(canvas)
        if img_blob is None:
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
        painted_rgb = _clamp_grayscale_hole_chroma(canvas, mask_canvas, painted_rgb)
        return cv2.cvtColor(painted_rgb, cv2.COLOR_RGB2BGR)


def _clamp_grayscale_hole_chroma(
    canvas_bgr: np.ndarray, mask_canvas: np.ndarray, painted_rgb: np.ndarray
) -> np.ndarray:
    """Eliminate faint RGB chroma leaks inside filled holes on pure B/W manga.

    LaMa's final 7x7 RGB layer has weakly coupled R/G/B filters (cosine ~0.43),
    which can emit up to ~7/255 color tint inside neutral grayscale holes.
    Subsamples first so color webtoon crops exit in ~0.03 ms untouched.
    """
    if canvas_bgr.ndim != 3 or canvas_bgr.shape[2] != 3:
        return painted_rgb
    sub = canvas_bgr[::4, ::4]
    sub_mask = mask_canvas[::4, ::4] <= 127
    if not sub_mask.any():
        return painted_rgb
    sub_px = sub[sub_mask]
    if int((sub_px.max(axis=1) - sub_px.min(axis=1)).max()) > 1:
        return painted_rgb
    unmasked = mask_canvas <= 127
    if not unmasked.any():
        return painted_rgb
    ctx = canvas_bgr[unmasked]
    if int((ctx.max(axis=1) - ctx.min(axis=1)).max()) > 1:
        return painted_rgb
    hole = mask_canvas > 127
    if not hole.any():
        return painted_rgb
    out = painted_rgb.copy()
    gray = ((out[hole].astype(np.uint16).sum(axis=1) + 1) // 3).astype(np.uint8)
    out[hole] = gray[:, None]
    return out

