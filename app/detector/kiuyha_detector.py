"""Kiuyha YOLO text detector: ONNX inference + clean confidence-sorted fast NMS."""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.detector import ctd_native as _cn
from app.detector.boxes import BubbleBox
from app.detector.geometry_nms import (  # noqa: F401
    _attach_bubble_masks,
    _attach_solo_obbs,
    _letter_geometry,
    _letters_coherent,
    _rows,
    _split_blocks,
    _split_shared_union_masks,
    _split_sideways,
    _text_box,
    _trim_bubble_mask,
    _welded_words,
)
from app.detector.ink_mask import flat_background_ink  # noqa: F401
from app.detector.kiuyha_constants import (
    COLUMN_GAP,
    HALVES_MIN_OVERLAP,
    LETTERBOX_VALUE,
    RESCUE_MIN_SCORE,
    STRIDE,
)
from app.detector.kiuyha_legacy import KiuyhaLegacyMixin
from app.detector.kiuyha_segment import KiuyhaSegmentMixin
from app.detector.segmenter import (  # noqa: F401
    AUX_MODEL_NAME,
    _clamp_to_core,
    _enhanced_letter_mask,
    _has_letter_piece,
    _is_fragment_letters_mask,
    _is_severe_sfx_fragment,
    _opponent_letter_mask,
    _resolve_aux_model_path,
    _restore_outline_glyphs,
    _white_bubble_display_mask,
)
from app.knobs import knob
from app.model_contracts import validate_kiuyha_session
from app.ort_utils import SessionCpuFallback, make_session


def _fast_confidence_nms(
    groups: list[list],
    *,
    iou_thresh: float = 0.45,
    contain_thresh: float = 0.70,
) -> list[list]:
    """Deterministic confidence-sorted NMS without coordinate union-merging.

    Higher-confidence detections always keep their exact geometry. Lower-
    confidence candidates that heavily overlap (IoU >= iou_thresh) or are
    contained by / wrap around an already-kept box (containment >= contain_thresh)
    are dropped cleanly — preventing nested duplicates, low-confidence bridge
    boxes welding double-bubbles, and transitive merge chains.
    """
    ordered = sorted(groups, key=lambda g: -g[4])
    kept: list[list] = []
    for cand in ordered:
        ca = max(1, (cand[2] - cand[0]) * (cand[3] - cand[1]))
        suppressed = False
        wrapped_kept: list[tuple[list, int]] = []
        for k in kept:
            ix = max(0, min(cand[2], k[2]) - max(cand[0], k[0]))
            iy = max(0, min(cand[3], k[3]) - max(cand[1], k[1]))
            inter = ix * iy
            if inter <= 0:
                continue
            ka = max(1, (k[2] - k[0]) * (k[3] - k[1]))
            iou = inter / float(max(1, ca + ka - inter))
            if iou >= iou_thresh or (inter / float(ca)) >= contain_thresh:
                suppressed = True
                break
            if (inter / float(ka)) >= contain_thresh:
                wrapped_kept.append((k, ka))
        if not suppressed and wrapped_kept:
            # Always suppress bridge boxes wrapping 2+ distinct kept boxes, or
            # low-confidence / same-scale wrappers. Only spare a high-confidence
            # full-bubble box wrapping a single much smaller sub-detection (e.g.
            # 1-line aux hit inside a 4-line bubble) so the other lines aren't dropped.
            if len(wrapped_kept) >= 2:
                suppressed = True
            else:
                k0, ka0 = wrapped_kept[0]
                is_full_bubble_wrapping_subline = (
                    cand[4] >= 0.55
                    and cand[4] >= 0.85 * k0[4]
                    and ca >= 2.0 * ka0
                )
                if not is_full_bubble_wrapping_subline:
                    suppressed = True
        if not suppressed:
            kept.append(cand)
    return kept


class KiuyhaTextDetector(KiuyhaLegacyMixin, KiuyhaSegmentMixin):
    def __init__(
        self,
        model_path,
        conf_threshold: float = knob("detect.confidence"),
        session=None,
        aux_session=None,
        profile=None,
    ):
        self.profile = profile
        if session is not None:
            self.session = session
        else:
            self.session = make_session(model_path)
            if not getattr(profile, "allow_end2end_contract", False):
                validate_kiuyha_session(self.session)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        height, width = inp.shape[2], inp.shape[3]
        self.fixed = (int(height), int(width)) if isinstance(height, int) and isinstance(width, int) else None
        self.conf_threshold = float(conf_threshold)
        self._metrics = threading.local()
        self._low_cache = threading.local()
        self._medium_aux_cache = threading.local()
        self.source_model = Path(str(model_path)).name
        self._aux_lock = threading.Lock()
        self._aux_session_obj = None
        self._aux_session_loaded = False
        self._aux_path = None
        self._aux_input_name = None
        self._aux_fixed = None
        if aux_session is not None:
            self._attach_aux_session(aux_session)
            self._aux_session_loaded = True
        elif session is None:
            self._aux_path = _resolve_aux_model_path(model_path)
        else:
            self._aux_session_loaded = True
        aux_fallback_path = self._aux_path if self._aux_path is not None else model_path
        self._primary_fallback = SessionCpuFallback(
            model_path,
            "Kiuyha",
            rebuild_cpu=lambda: make_session(model_path, providers_override=["CPUExecutionProvider"]),
            rebuild_preferred=lambda: make_session(model_path),
            set_session=self._set_primary_session,
        )
        self._aux_fallback = SessionCpuFallback(
            aux_fallback_path,
            "Kiuyha aux",
            rebuild_cpu=lambda: make_session(aux_fallback_path, providers_override=["CPUExecutionProvider"]),
            rebuild_preferred=lambda: make_session(aux_fallback_path),
            set_session=self._set_aux_session,
        )

    def _set_primary_session(self, session) -> None:
        self.session = session

    def _set_aux_session(self, session) -> None:
        self._aux_session_obj = session
        self._aux_session_loaded = True

    @property
    def _aux_session(self):
        if not self._aux_session_loaded:
            with self._aux_lock:
                if not self._aux_session_loaded:
                    if self._aux_path is not None:
                        try:
                            loaded_aux = make_session(self._aux_path)
                            validate_kiuyha_session(loaded_aux)
                            self._attach_aux_session(loaded_aux)
                        except Exception:
                            self._aux_session_obj = None
                    self._aux_session_loaded = True
        return self._aux_session_obj

    @_aux_session.setter
    def _aux_session(self, value) -> None:
        self._aux_session_obj = value
        self._aux_session_loaded = True

    def _attach_aux_session(self, aux_session) -> None:
        aux_inp = aux_session.get_inputs()[0]
        ah, aw = aux_inp.shape[2], aux_inp.shape[3]
        if isinstance(ah, int) and isinstance(aw, int):
            self._aux_session_obj = aux_session
            self._aux_input_name = aux_inp.name
            self._aux_fixed = (int(ah), int(aw))

    def _run_raw_boxes(
        self,
        session,
        input_name: str,
        fixed: tuple[int, int] | None,
        image: np.ndarray,
        conf_threshold: float,
        *,
        fallback: SessionCpuFallback | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        in_h, in_w = fixed if fixed is not None else (
            int(math.ceil(h / STRIDE) * STRIDE),
            int(math.ceil(w / STRIDE) * STRIDE),
        )
        scale = min(in_w / w, in_h / h)
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        pad_x, pad_y = (in_w - rw) // 2, (in_h - rh) // 2
        canvas = np.full((in_h, in_w, 3), LETTERBOX_VALUE, np.uint8)
        resized = (
            image
            if (rw, rh) == (w, h)
            else cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        )
        canvas[pad_y:pad_y + rh, pad_x:pad_x + rw] = resized
        blob = _cn.blob_pack(canvas)
        if blob is None:
            blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        if fallback is None:
            output = session.run(None, {input_name: blob})[0]
        else:
            output = fallback.run(session, lambda active: active.run(None, {input_name: blob})[0])
        rows = _rows(output, conf_threshold)
        boxes = []
        for x1, y1, x2, y2, score in rows:
            bx1 = int(max(0.0, (x1 - pad_x) / scale))
            by1 = int(max(0.0, (y1 - pad_y) / scale))
            bx2 = int(min(float(w), math.ceil((x2 - pad_x) / scale)))
            by2 = int(min(float(h), math.ceil((y2 - pad_y) / scale)))
            if bx2 > bx1 and by2 > by1:
                boxes.append((bx1, by1, bx2, by2, float(score)))
        return boxes

    def raw_boxes(self, image: np.ndarray, conf_threshold: float | None = None) -> list[tuple[int, int, int, int, float]]:
        return self._run_raw_boxes(
            self.session,
            self.input_name,
            self.fixed,
            image,
            self.conf_threshold if conf_threshold is None else conf_threshold,
            fallback=self._primary_fallback,
        )

    def _call_raw_boxes(
        self,
        image: np.ndarray,
        conf_threshold: float | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        if conf_threshold is None or "raw_boxes" in self.__dict__:
            return self.raw_boxes(image)
        return self.raw_boxes(image, conf_threshold)

    def halves_plan(self, height: int, width: int) -> tuple[float, list[tuple[int, int]]] | None:
        if self.fixed is None or self.fixed[0] != self.fixed[1]:
            return None
        size = self.fixed[0]
        scale = min(1.0, (size - COLUMN_GAP) / (2.0 * width))
        overlap = int(2 * size / scale) - height
        if overlap < HALVES_MIN_OVERLAP:
            overlap = min(height, HALVES_MIN_OVERLAP)
            scale = min(scale, 2.0 * size / (height + overlap))
        if scale < 1.2 * min(size / width, size / height):
            return None
        half = (height + min(overlap, height) + 1) // 2
        return scale, [(0, half), (height - half, height)]

    def _raw_slice_boxes(self, image: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        import os

        low: list[tuple[int, int, int, int, float]] = []
        medium_aux: set[tuple[int, int, int, int]] = set()
        found = self._coarse_boxes(image, low_out=low)
        h, w = image.shape[:2]
        # Item 23: coarse pass already resolves short slices cleanly; only run
        # multi-window page_boxes on tall slices (>2600px) or when explicitly forced.
        pw_env = os.environ.get("MANGA_DETECT_PAGE_WINDOWS", "auto").strip().lower()
        run_page_windows = (
            self.fixed is not None
            and (
                pw_env in ("1", "true", "yes", "always")
                or (
                    pw_env not in ("0", "false", "no", "off")
                    and (h > 2600 or self._aux_session is None)
                )
            )
        )
        if run_page_windows:
            found = found + self.page_boxes(image, low_out=low)
        found = found + self._overview_boxes(image, found, medium_out=medium_aux)
        found = found + self._native_aux_boxes(image, found, medium_out=medium_aux)
        found = found + self._packed_rotated_aux_boxes(image, found, medium_out=medium_aux)
        # Item 22: rotated fallback penalized empty art slices (0 boxes in 20/20 runs
        # on horizontal manhwa); keep opt-in via env for vertical-text series.
        if not found and os.environ.get("MANGA_DETECT_ROTATED_FALLBACK", "0").strip().lower() in ("1", "true", "yes"):
            found = self._rotated_boxes(image)
        self._low_cache.value = low
        self._medium_aux_cache.value = medium_aux
        return found

    def detect_seam_strip(self, image: np.ndarray) -> list[BubbleBox]:
        """Item 32: lean single-pass raw + rescue detection for narrow supplemental seam strips."""
        started = time.perf_counter()
        low: list[tuple[int, int, int, int, float]] = []
        raw = self._coarse_boxes(image, low_out=low)
        groups = [
            [int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4])]
            for b in raw
            if float(b[4]) >= self.conf_threshold
        ]
        added = 0
        for bx1, by1, bx2, by2, score in sorted(low, key=lambda b: -b[4]):
            if added >= 4 or not (RESCUE_MIN_SCORE <= score < self.conf_threshold):
                continue
            if bx2 - bx1 < 15 or by2 - by1 < 10:
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, g[2]) - max(bx1, g[0]))
                * max(0, min(by2, g[3]) - max(by1, g[1]))
                >= 0.5 * min(area, max(1, (g[2] - g[0]) * (g[3] - g[1])))
                for g in groups
            ):
                continue
            groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
            added += 1
        kept = _fast_confidence_nms(groups) if groups else []
        boxes = [
            BubbleBox(
                x1, y1, x2, y2, score, None,
                source_model=self.source_model,
                class_name="text",
                semantic_type="free_text",
                mask_source="kiuyha_seam",
                safe_to_inpaint=False,
                ocr_eligible=True,
                source_role="text_proposal",
                core=(x1, y1, x2, y2),
            )
            for x1, y1, x2, y2, score in kept
            if x2 > x1 and y2 > y1
        ]
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(boxes),
        }
        return boxes

    def detect_fast_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        """Fast Kiuyha-only detection with clean confidence-sorted NMS (0 CTD calls)."""
        started = time.perf_counter()
        raw = self._raw_slice_boxes(image)
        groups = [
            [int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4])]
            for b in raw
            if float(b[4]) >= self.conf_threshold
        ]
        low = getattr(self._low_cache, "value", None) or []
        added = 0
        for bx1, by1, bx2, by2, score in sorted(low, key=lambda b: -b[4]):
            if added >= 4 or not (RESCUE_MIN_SCORE <= score < self.conf_threshold):
                continue
            if bx2 - bx1 < 15 or by2 - by1 < 10:
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, g[2]) - max(bx1, g[0]))
                * max(0, min(by2, g[3]) - max(by1, g[1]))
                >= 0.5 * min(area, max(1, (g[2] - g[0]) * (g[3] - g[1])))
                for g in groups
            ):
                continue
            groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
            added += 1
        if image is not None and image.ndim == 3:
            try:
                braille_raw, _ = self._braille_ui_boxes(
                    image,
                    [(g[0], g[1], g[2], g[3], g[4]) for g in groups],
                )
                for bx1, by1, bx2, by2, score in braille_raw:
                    if bx2 > bx1 and by2 > by1:
                        groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
            except Exception:
                pass
        if not groups:
            self._metrics.value = {
                "text_model_ms": (time.perf_counter() - started) * 1000.0,
                "result_boxes": 0,
            }
            return []

        kept = _fast_confidence_nms(groups)
        boxes = [
            BubbleBox(
                x1, y1, x2, y2, score, None,
                source_model=self.source_model,
                class_name="text",
                semantic_type="free_text",
                mask_source="kiuyha_fast",
                safe_to_inpaint=False,
                ocr_eligible=True,
                source_role="text_proposal",
                core=(x1, y1, x2, y2),
            )
            for x1, y1, x2, y2, score in kept
            if x2 > x1 and y2 > y1
        ]
        # Item 24: defer _attach_bubble_masks until segment_boxes so preserved
        # SFX/credit boxes skipped by Pass 1 never pay bubble-mask extraction.
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(boxes),
        }
        return boxes

    def detect(self, image: np.ndarray) -> list[BubbleBox]:
        started = time.perf_counter()
        boxes = self.text_boxes(image)
        self._metrics.value = {"text_model_ms": (time.perf_counter() - started) * 1000.0, "result_boxes": len(boxes)}
        return boxes

    def last_metrics(self) -> dict[str, float | int]:
        return dict(getattr(self._metrics, "value", {}) or {})
