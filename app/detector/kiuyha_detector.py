"""Kiuyha YOLO text detector composing geometry_nms and segmenter modules."""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.detector import ctd_native as _cn
from app.detector.boxes import BubbleBox, _merge_mask_evidence, apply_final_nms
from app.detector.bubble_mask import (
    GAP_MIN_CONTAINMENT,
    GAP_MIN_SIDE_SHARE,
    PageEdges,
    _letters_inside_mask,
    derive_bubble_mask,
    find_waist,
    split_bubble_mask,
)
from app.detector.ctd_mask import letter_mask, probability, still_reads
from app.detector.display_split import (
    DISPLAY_ENCLOSURE_MIN,
    enclosure_share,
    filled_silhouette,
    split_display_letters,
)
from app.detector.geometry_nms import (
    BLOCK_GAP,
    BLOCK_LINE_SPREAD,
    BLOCK_MIN_WIDTH,
    BLOCK_OFFSET,
    BLOCK_SPACING,
    JOIN_STACK_CENTRE,
    JOIN_STACK_GAP,
    OBB_AREA_GAIN_MAX_RATIO,
    SAME_DETECTION_IOU,
    SAME_LINE,
    SAME_LINE_X,
    UNION_SHARE,
    _attach_bubble_masks,
    _attach_solo_obb,
    _attach_solo_obbs,
    _box_foreground_bool,
    _box_iou,
    _clip_core,
    _clip_letters_to_cut,
    _contact_pivoted_obb,
    _core_letters,
    _cross_group_nms,
    _dominant_text_angle,
    _downgrade_ui_container_masks,
    _has_border_wall,
    _letter_geometry,
    _letters_coherent,
    _line_runs,
    _overlap_is_separate_bubble,
    _overlaps,
    _rows,
    _same_detection,
    _separate,
    _split_blocks,
    _split_shared_union_masks,
    _split_sideways,
    _text_box,
    _tight_letter_rect_and_pts,
    _trim_bubble_mask,
    _waist_letter_shares,
    _welded_words,
)
from app.detector.ink_mask import (
    CLOSED_FLAT_MASK,
    LOCAL_INK_MASK,
    PRECISE_INK_MASK_SOURCES,
    expand_local_ink,
    fills_rectangle,
    flat_background_ink,
)
from app.detector.segmenter import (
    AUX_MODEL_ENV,
    AUX_MODEL_NAME,
    BRAILLE_UI_CONF,
    BRAILLE_UI_MIN_CHROMA,
    BRAILLE_UI_MIN_REGION_AREA,
    BRAILLE_UI_MIN_SHARE,
    BRAILLE_UI_MIN_VALUE,
    MASKLESS_DARK_DROP,
    MASKLESS_MAX_LETTER_FILL,
    MASKLESS_MIN_COVERAGE,
    MASKLESS_MIN_PIECES,
    MASKLESS_MIN_SCORE,
    MASKLESS_PIECE_PX,
    MASKLESS_PIECE_SHARE,
    MASKLESS_SMALL_BOX_AREA,
    OVERVIEW_WHITE_BUBBLE_BRIGHT_L,
    OVERVIEW_WHITE_BUBBLE_DARK_L,
    OVERVIEW_WHITE_BUBBLE_DARK_SHARE,
    OVERVIEW_WHITE_BUBBLE_MIN_SHARE,
    OVERVIEW_WHITE_BUBBLE_MIN_WIDTH_SHARE,
    _bright_pieces,
    _build_ui_braille_canvas,
    _chromatic_contrast_probe,
    _clamp_to_core,
    _core_letter_span,
    _dark_pieces,
    _enhanced_letter_mask,
    _has_letter_piece,
    _has_strong_aux_letter_evidence,
    _is_fragment_letters_mask,
    _is_severe_sfx_fragment,
    _is_white_bubble_display,
    _mask_coverage,
    _opponent_braille_crop,
    _opponent_letter_mask,
    _passes_anti_junk,
    _passes_glyph_plausibility,
    _resolve_aux_model_path,
    _restore_outline_glyphs,
    _rotated_letter_mask,
    _stretch,
    _white_bubble_display_mask,
    _word_blobs,
)
from app.knobs import knob
from app.model_contracts import validate_kiuyha_session
from app.ort_utils import SessionCpuFallback, make_session
from app.parameters import (
    DETECTOR_MAX_BOX_AREA_RATIO,
    KIUYHA_F2_ALLNMS_IOU,
    KIUYHA_F2_ALLNMS_OVERLAP_SHARE,
)

LETTERBOX_VALUE = 114
STRIDE = 32
NMS_IOU = knob("detect.nms_iou")
BOX_PAD = knob("detect.box_pad")
COLUMN_GAP = 16
HALVES_MIN_OVERLAP = 256
PAGE_WIDTH = 400
PAGE_OVERLAP = 0.15
PAGE_CONFIDENCE = 0.45
OVERVIEW_WIDTHS = (440, 315, 225)
OVERVIEW_GAP = 24
OVERVIEW_PAD_Y = 64
OVERVIEW_CONFIDENCE = 0.55
OVERVIEW_MEDIUM_CONFIDENCE = 0.65
OVERVIEW_WHITE_BUBBLE_CONFIDENCE = 0.30
OVERVIEW_MIN_LONG = 350
OVERVIEW_MIN_SHORT = 160
OVERVIEW_MEDIUM_MIN_LONG = 64
OVERVIEW_MEDIUM_MIN_SHORT = 20
OVERVIEW_EXISTING_OVERLAP = 0.35
OVERVIEW_SELF_OVERLAP = 0.40
ROTATED_MIN_SCORE = PAGE_CONFIDENCE
ROTATED_AUX_MIN_SCORE = 0.45
NATIVE_AUX_CONFIDENCE = 0.25
NATIVE_AUX_STRICT_CONF = 0.32
ENHANCED_CTD_MIN_SCORE = 0.25
ENHANCED_CTD_AUX_MIN_SCORE = 0.45
RESCUE_MIN_SCORE = 0.10
RESCUE_WORD_MAX_W = 80
RESCUE_WORD_MAX_H = 35
RESCUE_WORD_MIN_AREA = 100
RESCUE_WORD_MIN_FILL = 0.35
RESCUE_WORD_MIN_ASPECT = 2.0
RESCUE_MIN_CONTRAST = 40.0
RESCUE_UNSTRETCHED_CTD_MIN = 0.35
RESCUE_WORD_PAD = 8


class KiuyhaTextDetector:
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
        aux_fallback_path = (
            self._aux_path if self._aux_path is not None else model_path
        )
        self._primary_fallback = SessionCpuFallback(
            model_path,
            "Kiuyha",
            rebuild_cpu=lambda: make_session(
                model_path, providers_override=["CPUExecutionProvider"]
            ),
            rebuild_preferred=lambda: make_session(model_path),
            set_session=self._set_primary_session,
        )
        self._aux_fallback = SessionCpuFallback(
            aux_fallback_path,
            "Kiuyha aux",
            rebuild_cpu=lambda: make_session(
                aux_fallback_path, providers_override=["CPUExecutionProvider"]
            ),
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
            output = fallback.run(
                session, lambda active: active.run(None, {input_name: blob})[0]
            )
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

    def _overview_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
        medium_out: set[tuple[int, int, int, int]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        if self._aux_session is None or self._aux_fixed is None:
            return []
        h, w = image.shape[:2]
        if max(h, w) < OVERVIEW_MEDIUM_MIN_LONG or min(h, w) < OVERVIEW_MEDIUM_MIN_SHORT:
            return []
        size_h, size_w = self._aux_fixed
        canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
        scaled = []
        max_h = max(32, size_h - OVERVIEW_PAD_Y)
        for target_w in OVERVIEW_WIDTHS:
            scale = min(1.0, target_w / w, max_h / h)
            sw = max(1, int(round(w * scale)))
            sh = max(1, int(round(h * scale)))
            scaled.append((sw, sh, scale))
        total_w = sum(d[0] for d in scaled) + OVERVIEW_GAP * max(0, len(scaled) - 1)
        x = max(OVERVIEW_GAP, (size_w - total_w) // 2)
        columns = []
        for sw, sh, scale in scaled:
            if x + sw > size_w:
                break
            oy = (size_h - sh) // 2
            canvas[oy:oy + sh, x:x + sw] = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
            columns.append((x, oy, sw, sh, scale))
            x += sw + OVERVIEW_GAP
        if not columns:
            return []
        raw = self._run_raw_boxes(
            self._aux_session,
            self._aux_input_name,
            self._aux_fixed,
            canvas,
            OVERVIEW_WHITE_BUBBLE_CONFIDENCE,
            fallback=self._aux_fallback,
        )
        candidates: list[tuple[int, int, int, int, float, bool]] = []
        for cx1, cy1, cx2, cy2, score in raw:
            centre = (cx1 + cx2) / 2
            col = next((c for c in columns if c[0] <= centre < c[0] + c[2]), None)
            if col is None:
                continue
            ox, oy, sw, sh, scale = col
            bx1 = int(max(0, cx1 - ox) / scale)
            bx2 = int(min(w, math.ceil(min(sw, cx2 - ox) / scale)))
            by1 = int(max(0, cy1 - oy) / scale)
            by2 = int(min(h, math.ceil(min(sh, cy2 - oy) / scale)))
            bw, bh = bx2 - bx1, by2 - by1
            if bw <= 0 or bh <= 0:
                continue
            rect = (bx1, by1, bx2, by2)
            is_large = max(bw, bh) >= OVERVIEW_MIN_LONG and min(bw, bh) >= OVERVIEW_MIN_SHORT
            if is_large:
                if score < OVERVIEW_CONFIDENCE and not _is_white_bubble_display(image, rect):
                    continue
                candidates.append((bx1, by1, bx2, by2, float(score), False))
            elif (
                score >= OVERVIEW_MEDIUM_CONFIDENCE
                and max(bw, bh) >= OVERVIEW_MEDIUM_MIN_LONG
                and min(bw, bh) >= OVERVIEW_MEDIUM_MIN_SHORT
                and (
                    _dark_pieces(image, rect) >= MASKLESS_MIN_PIECES
                    or _bright_pieces(image, rect) >= MASKLESS_MIN_PIECES
                )
            ):
                candidates.append((bx1, by1, bx2, by2, float(score), True))
        candidates.sort(key=lambda b: b[4], reverse=True)
        kept: list[tuple[int, int, int, int, float]] = []
        for bx1, by1, bx2, by2, score, is_medium in candidates:
            box = (bx1, by1, bx2, by2, score)
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            area = max(1, bw * bh)
            if any(
                max(0, min(bx2, k[2]) - max(bx1, k[0])) * max(0, min(by2, k[3]) - max(by1, k[1]))
                >= OVERVIEW_SELF_OVERLAP * min(area, max(1, (k[2] - k[0]) * (k[3] - k[1])))
                for k in kept
            ):
                continue
            overlapping = [
                ex for ex in existing
                if min(bx2, ex[2]) > max(bx1, ex[0]) and min(by2, ex[3]) > max(by1, ex[1])
            ]
            if any(
                max(0, min(bx2, ex[2]) - max(bx1, ex[0])) * max(0, min(by2, ex[3]) - max(by1, ex[1]))
                >= OVERVIEW_EXISTING_OVERLAP * area
                for ex in overlapping
            ):
                can_supersede = (
                    not is_medium
                    and score >= max(OVERVIEW_CONFIDENCE, max(ex[4] for ex in overlapping) + 0.10)
                    and area >= 1.25 * max(max(1, (ex[2] - ex[0]) * (ex[3] - ex[1])) for ex in overlapping)
                    and (
                        len(overlapping) == 1
                        or all(
                            _box_iou(overlapping[i], overlapping[j]) >= 0.15
                            for i in range(len(overlapping))
                            for j in range(i + 1, len(overlapping))
                        )
                    )
                )
                if can_supersede:
                    gw, gh = min(bw, 128), min(bh, 128)
                    sx, sy = gw / bw, gh / bh
                    cov_grid = np.zeros((gh, gw), dtype=bool)
                    for ex in overlapping:
                        cx1 = max(0, int(math.floor((max(bx1, ex[0]) - bx1) * sx)))
                        cy1 = max(0, int(math.floor((max(by1, ex[1]) - by1) * sy)))
                        cx2 = min(gw, int(math.ceil((min(bx2, ex[2]) - bx1) * sx)))
                        cy2 = min(gh, int(math.ceil((min(by2, ex[3]) - by1) * sy)))
                        if cx2 > cx1 and cy2 > cy1:
                            cov_grid[cy1:cy2, cx1:cx2] = True
                    can_supersede = float(cov_grid.mean()) < 0.78
                if not can_supersede:
                    continue
            kept.append(box)
            if is_medium and medium_out is not None:
                medium_out.add((bx1, by1, bx2, by2))
        return kept

    def _native_aux_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
        medium_out: set[tuple[int, int, int, int]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        """Tile the slice at native 1.0x resolution with the aux detector to catch small/stylized text."""
        if self._aux_session is None or self._aux_fixed is None:
            return []
        h, w = image.shape[:2]
        if min(h, w) < 32:
            return []
        size_h, size_w = self._aux_fixed
        tile_w = min(w, size_w)
        tile_h = min(h, size_h)

        def _even_starts(length: int, tile: int) -> list[int]:
            if length <= tile:
                return [0]
            min_ov = int(tile * 0.12)
            max_step = max(1, tile - min_ov)
            count = max(2, math.ceil((length - tile) / max_step) + 1)
            return [int(round(i * (length - tile) / (count - 1))) for i in range(count)]

        xs = _even_starts(w, tile_w)
        ys = _even_starts(h, tile_h)
        # Skip blank solid-color webtoon gutter tiles before paying for a 1280x1280 ONNX pass.
        tiles = [
            (x0, y0, tile_w, tile_h)
            for y0 in ys
            for x0 in xs
            if float(image[y0:y0 + tile_h:8, x0:x0 + tile_w:8].std()) >= 3.0
        ]

        raw_found: list[tuple[int, int, int, int, float]] = []
        # Pack multiple narrow tiles side-by-side when 2+ tiles fit inside one canvas width.
        per_canvas = max(1, (size_w + COLUMN_GAP) // (tile_w + COLUMN_GAP)) if tile_w * 2 + COLUMN_GAP <= size_w else 1
        for first in range(0, len(tiles), per_canvas):
            batch = tiles[first:first + per_canvas]
            if len(batch) == 1:
                x0, y0, tw, th = batch[0]
                crop = image[y0:y0 + th, x0:x0 + tw]
                for bx1, by1, bx2, by2, score in self._run_raw_boxes(
                    self._aux_session,
                    self._aux_input_name,
                    self._aux_fixed,
                    crop,
                    NATIVE_AUX_CONFIDENCE,
                    fallback=self._aux_fallback,
                ):
                    if bx2 - bx1 > 4 and by2 - by1 > 4:
                        raw_found.append((x0 + bx1, y0 + by1, x0 + bx2, y0 + by2, score))
            else:
                canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
                slots = []
                cx = 0
                for x0, y0, tw, th in batch:
                    canvas[:th, cx:cx + tw] = image[y0:y0 + th, x0:x0 + tw]
                    slots.append((cx, x0, y0, tw, th))
                    cx += tw + COLUMN_GAP
                for rx1, ry1, rx2, ry2, score in self._run_raw_boxes(
                    self._aux_session,
                    self._aux_input_name,
                    self._aux_fixed,
                    canvas,
                    NATIVE_AUX_CONFIDENCE,
                    fallback=self._aux_fallback,
                ):
                    mid_x = (rx1 + rx2) / 2.0
                    slot = next((s for s in slots if s[0] <= mid_x < s[0] + s[3]), None)
                    if slot is None:
                        continue
                    sx, x0, y0, tw, th = slot
                    bx1 = x0 + max(0, rx1 - sx)
                    bx2 = x0 + min(tw, rx2 - sx)
                    by1 = y0 + max(0, ry1)
                    by2 = y0 + min(th, ry2)
                    if bx2 - bx1 > 4 and by2 - by1 > 4:
                        raw_found.append((bx1, by1, bx2, by2, score))

        kept: list[tuple[int, int, int, int, float]] = []
        for bx1, by1, bx2, by2, score in raw_found:
            if any(_box_iou((bx1, by1, bx2, by2), ex) >= 0.60 for ex in existing):
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, ex[2]) - max(bx1, ex[0])) * max(0, min(by2, ex[3]) - max(by1, ex[1]))
                >= 0.72 * area
                for ex in existing
            ):
                continue
            kept.append((bx1, by1, bx2, by2, score))
            if medium_out is not None:
                medium_out.add((bx1, by1, bx2, by2))
        return kept

    def _packed_rotated_aux_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
        medium_out: set[tuple[int, int, int, int]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        """Check 90-degree CW & CCW orientations in a single packed aux canvas even when upright boxes exist."""
        if self._aux_session is None or self._aux_fixed is None:
            return []
        h, w = image.shape[:2]
        if min(h, w) < 64 or max(h, w) > 5000:
            return []
        size_h, size_w = self._aux_fixed
        slot_h = (size_h - COLUMN_GAP) // 2
        rot_w, rot_h = h, w
        scale = min(1.0, size_w / rot_w, slot_h / rot_h)
        rw, rh = max(1, int(round(rot_w * scale))), max(1, int(round(rot_h * scale)))
        if min(rw, rh) < 32:
            return []
        canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
        ox = (size_w - rw) // 2
        slots = []
        for idx, (code, clockwise) in enumerate(((cv2.ROTATE_90_CLOCKWISE, True), (cv2.ROTATE_90_COUNTERCLOCKWISE, False))):
            turned = cv2.rotate(image, code)
            oy = idx * (rh + COLUMN_GAP)
            canvas[oy:oy + rh, ox:ox + rw] = cv2.resize(turned, (rw, rh), interpolation=cv2.INTER_AREA)
            slots.append((ox, oy, rw, rh, scale, clockwise))

        raw = self._run_raw_boxes(
            self._aux_session,
            self._aux_input_name,
            self._aux_fixed,
            canvas,
            ROTATED_AUX_MIN_SCORE,
            fallback=self._aux_fallback,
        )
        kept: list[tuple[int, int, int, int, float]] = []
        for cx1, cy1, cx2, cy2, score in raw:
            mid_y = (cy1 + cy2) / 2.0
            slot = next((s for s in slots if s[1] <= mid_y < s[1] + s[3]), None)
            if slot is None:
                continue
            sx, sy, sw, sh, sc, clockwise = slot
            tx1 = int(max(0, cx1 - sx) / sc)
            tx2 = int(min(rot_w, math.ceil(min(sw, cx2 - sx) / sc)))
            ty1 = int(max(0, cy1 - sy) / sc)
            ty2 = int(min(rot_h, math.ceil(min(sh, cy2 - sy) / sc)))
            if tx2 <= tx1 or ty2 <= ty1:
                continue
            if clockwise:
                bx1, by1, bx2, by2 = ty1, h - tx2, ty2, h - tx1
            else:
                bx1, by1, bx2, by2 = w - ty2, tx1, w - ty1, tx2
            bx1, by1, bx2, by2 = max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)
            if bx2 - bx1 <= 8 or by2 - by1 <= 8:
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, ex[2]) - max(bx1, ex[0])) * max(0, min(by2, ex[3]) - max(by1, ex[1]))
                >= 0.35 * area
                for ex in existing
            ):
                continue
            kept.append((bx1, by1, bx2, by2, score))
            if medium_out is not None:
                medium_out.add((bx1, by1, bx2, by2))
        return kept

    def _raw_slice_boxes(self, image: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        low: list[tuple[int, int, int, int, float]] = []
        medium_aux: set[tuple[int, int, int, int]] = set()
        found = self._coarse_boxes(image, low_out=low)
        h, w = image.shape[:2]
        # When aux overview (440/315/225px) is active and the slice fits inside a single 400px page window,
        # page_boxes() duplicates _coarse_boxes + _overview_boxes with ~69% dead padding.
        single_page_window = (
            self.fixed is not None
            and self._aux_session is not None
            and h <= int(self.fixed[0] / min(1.0, PAGE_WIDTH / max(1, w)))
        )
        if self.fixed is not None and not single_page_window:
            found = found + self.page_boxes(image, low_out=low)
        found = found + self._overview_boxes(image, found, medium_out=medium_aux)
        found = found + self._native_aux_boxes(image, found, medium_out=medium_aux)
        found = found + self._packed_rotated_aux_boxes(image, found, medium_out=medium_aux)
        if not found:
            found = self._rotated_boxes(image)
        self._low_cache.value = low
        self._medium_aux_cache.value = medium_aux
        return found

    def _rotated_boxes(self, image: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        found = []
        for code, clockwise in ((cv2.ROTATE_90_CLOCKWISE, True), (cv2.ROTATE_90_COUNTERCLOCKWISE, False)):
            turned = cv2.rotate(image, code)
            for x1, y1, x2, y2, score in self.raw_boxes(turned):
                if score < ROTATED_MIN_SCORE:
                    continue
                if clockwise:
                    box = (y1, h - x2, y2, h - x1)
                else:
                    box = (w - y2, x1, w - y1, x2)
                bx1, by1, bx2, by2 = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
                if bx2 > bx1 and by2 > by1:
                    found.append((bx1, by1, bx2, by2, score))
        return found

    def _coarse_boxes(
        self,
        image: np.ndarray,
        low_out: list[tuple[int, int, int, int, float]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        if self.fixed is not None and self.fixed[0] == self.fixed[1]:
            size = self.fixed[0]
            base_scale = min(1.0, (size - COLUMN_GAP) / max(1.0, 2.0 * w))
            max_chunk_h = max(size * 2, int(2.0 * size / max(base_scale, 0.25)) - HALVES_MIN_OVERLAP)
            if h > max_chunk_h:
                step = max(1, max_chunk_h - HALVES_MIN_OVERLAP)
                starts = list(range(0, h - max_chunk_h, step)) + [h - max_chunk_h]
                found: list[tuple[int, int, int, int, float]] = []
                for y_off in starts:
                    chunk_low: list[tuple[int, int, int, int, float]] | None = [] if low_out is not None else None
                    for bx1, by1, bx2, by2, score in self._coarse_boxes(
                        image[y_off:y_off + max_chunk_h], low_out=chunk_low
                    ):
                        found.append((bx1, by1 + y_off, bx2, by2 + y_off, score))
                    if low_out is not None and chunk_low:
                        low_out.extend(
                            (bx1, by1 + y_off, bx2, by2 + y_off, score)
                            for bx1, by1, bx2, by2, score in chunk_low
                        )
                return found
        plan = self.halves_plan(h, w)
        if (
            plan is None
            and self.fixed is not None
            and self.fixed[0] == self.fixed[1]
            and w > int(1.3 * h)
            and w > self.fixed[0]
        ):
            size = self.fixed[0]
            half_w = min(w, max(size, (w + HALVES_MIN_OVERLAP + 1) // 2))
            spread_found: list[tuple[int, int, int, int, float]] = []
            for x_off in (0, w - half_w):
                chunk_low: list[tuple[int, int, int, int, float]] | None = [] if low_out is not None else None
                for bx1, by1, bx2, by2, score in self._coarse_boxes(
                    image[:, x_off:x_off + half_w], low_out=chunk_low
                ):
                    spread_found.append((bx1 + x_off, by1, bx2 + x_off, by2, score))
                if low_out is not None and chunk_low:
                    low_out.extend(
                        (bx1 + x_off, by1, bx2 + x_off, by2, score)
                        for bx1, by1, bx2, by2, score in chunk_low
                    )
            return spread_found
        min_conf = min(self.conf_threshold, RESCUE_MIN_SCORE) if low_out is not None else None
        if plan is None:
            raw = self._call_raw_boxes(image, min_conf)
            if low_out is None:
                return raw
            found = []
            for box in raw:
                if box[4] >= self.conf_threshold:
                    found.append(box)
                elif box[4] >= RESCUE_MIN_SCORE:
                    low_out.append(box)
            return found
        scale, halves = plan
        size = self.fixed[0]
        canvas = np.full((size, size, 3), LETTERBOX_VALUE, np.uint8)
        columns, x = [], 0
        for y0, y1 in halves:
            rw, rh = min(size - x, int(w * scale)), min(size, int((y1 - y0) * scale))
            canvas[:rh, x:x + rw] = cv2.resize(
                image[y0:y1], (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            )
            columns.append((x, rw, rh, y0, y1))
            x += rw + COLUMN_GAP
        found = []
        for cx1, cy1, cx2, cy2, score in self._call_raw_boxes(canvas, min_conf):
            px, rw, rh, y0, y1 = columns[0] if (cx1 + cx2) / 2 < columns[1][0] else columns[1]
            sx, sy = rw / w, rh / (y1 - y0)
            bx1, bx2 = int((max(cx1, px) - px) / sx), int(math.ceil((min(cx2, px + rw) - px) / sx))
            by1, by2 = int(min(cy1, rh) / sy) + y0, int(math.ceil(min(cy2, rh) / sy)) + y0
            if bx2 - bx1 > 4 and by2 - by1 > 4:
                if score >= self.conf_threshold:
                    found.append((bx1, by1, bx2, by2, score))
                elif low_out is not None and score >= RESCUE_MIN_SCORE:
                    low_out.append((bx1, by1, bx2, by2, score))
        return found

    def page_boxes(
        self,
        image: np.ndarray,
        low_out: list[tuple[int, int, int, int, float]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        min_conf = min(self.conf_threshold, RESCUE_MIN_SCORE) if low_out is not None else None
        if self.fixed is None:
            raw = self._call_raw_boxes(image, min_conf)
            if low_out is None:
                return raw
            found = []
            for box in raw:
                if box[4] >= self.conf_threshold:
                    found.append(box)
                elif box[4] >= RESCUE_MIN_SCORE:
                    low_out.append(box)
            return found
        size_h, size_w = self.fixed
        scale = min(1.0, PAGE_WIDTH / w)
        sw = max(1, int(round(w * scale)))
        window = int(size_h / scale)
        step = int(window * (1 - PAGE_OVERLAP))
        starts = [0] if window >= h else list(range(0, h - window, step)) + [h - window]
        per_canvas = max(1, (size_w + COLUMN_GAP) // (sw + COLUMN_GAP))
        found = []
        for first in range(0, len(starts), per_canvas):
            canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
            batch = starts[first:first + per_canvas]
            columns = []
            for k, y0 in enumerate(batch):
                part = image[y0:y0 + window]
                rh = min(size_h, int(round(part.shape[0] * scale)))
                x = k * (sw + COLUMN_GAP)
                canvas[:rh, x:x + sw] = cv2.resize(part, (sw, rh), interpolation=cv2.INTER_AREA)
                columns.append((x, rh, y0, part.shape[0]))
            overview_col = None
            if (
                first + per_canvas >= len(starts)
                and self._aux_session is None
                and h > size_h
                and max(h, w) >= OVERVIEW_MIN_LONG
                and min(h, w) >= OVERVIEW_MIN_SHORT
            ):
                used_w = len(batch) * sw + max(0, len(batch) - 1) * COLUMN_GAP
                ov_scale = min(1.0, 225 / w, max(32, size_h - OVERVIEW_PAD_Y) / h)
                ov_sw = max(1, int(round(w * ov_scale)))
                ov_sh = max(1, int(round(h * ov_scale)))
                if used_w + COLUMN_GAP + ov_sw <= size_w:
                    ov_x = used_w + COLUMN_GAP
                    ov_y = (size_h - ov_sh) // 2
                    canvas[ov_y:ov_y + ov_sh, ov_x:ov_x + ov_sw] = cv2.resize(
                        image, (ov_sw, ov_sh), interpolation=cv2.INTER_AREA
                    )
                    overview_col = (ov_x, ov_y, ov_sw, ov_sh, ov_scale)
            for cx1, cy1, cx2, cy2, score in self._call_raw_boxes(canvas, min_conf):
                centre = (cx1 + cx2) / 2
                column = next((c for c in columns if c[0] <= centre < c[0] + sw), None)
                if column is not None:
                    x, rh, y0, part_h = column
                    bx1, bx2 = int(max(0, cx1 - x) / scale), int(math.ceil(min(sw, cx2 - x) / scale))
                    by1, by2 = int(max(0, cy1) / scale), int(math.ceil(min(rh, cy2) / scale))
                    if bx2 - bx1 > 4 and by2 - by1 > 4:
                        mapped = (min(w, bx1), by1 + y0, min(w, bx2), min(h, by2 + y0), score)
                        if score >= PAGE_CONFIDENCE:
                            found.append(mapped)
                        elif low_out is not None and score >= RESCUE_MIN_SCORE:
                            low_out.append(mapped)
                elif overview_col is not None:
                    ov_x, ov_y, ov_sw, ov_sh, ov_scale = overview_col
                    if ov_x <= centre < ov_x + ov_sw:
                        bx1 = int(max(0, cx1 - ov_x) / ov_scale)
                        bx2 = int(min(w, math.ceil(min(ov_sw, cx2 - ov_x) / ov_scale)))
                        by1 = int(max(0, cy1 - ov_y) / ov_scale)
                        by2 = int(min(h, math.ceil(min(ov_sh, cy2 - ov_y) / ov_scale)))
                        bw, bh = bx2 - bx1, by2 - by1
                        if (
                            max(bw, bh) >= OVERVIEW_MIN_LONG
                            and min(bw, bh) >= OVERVIEW_MIN_SHORT
                            and (
                                score >= PAGE_CONFIDENCE
                                or (
                                    score >= OVERVIEW_WHITE_BUBBLE_CONFIDENCE
                                    and _is_white_bubble_display(image, (bx1, by1, bx2, by2))
                                )
                            )
                        ):
                            found.append((bx1, by1, bx2, by2, float(score)))
        return found

    def _rescue_boxes(self, image: np.ndarray, kept: list[BubbleBox]) -> list[BubbleBox]:
        h, w = image.shape[:2]
        cov = _mask_coverage(image.shape[:2], kept)
        dilated = cv2.dilate(cov.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        cached_low = getattr(self._low_cache, "value", None)
        self._low_cache.value = None
        if cached_low is not None:
            low = list(cached_low)
        else:
            low = [box for box in self.raw_boxes(image, RESCUE_MIN_SCORE) if box[4] < self.conf_threshold]
        found: list[tuple[BubbleBox, bool]] = []

        kept_rects = [(b.x1, b.y1, b.x2, b.y2) for b in kept]

        def consider(rect, pixels, score, emit=None, welded=False):
            x1, y1, x2, y2 = rect
            rw, rh = x2 - x1, y2 - y1
            if rw < 15 or rh < 10 or not pixels.any():
                return
            rect_area = max(1, rw * rh)
            if any(
                max(0, min(x2, kx2) - max(x1, kx1)) * max(0, min(y2, ky2) - max(y1, ky1)) >= 0.60 * rect_area
                for kx1, ky1, kx2, ky2 in kept_rects
            ):
                return
            if np.count_nonzero(pixels & dilated[y1:y2, x1:x2]) >= 0.5 * np.count_nonzero(pixels):
                return
            cx1, cy1 = max(0, x1 - 8), max(0, y1 - 8)
            cx2, cy2 = min(w, x2 + 8), min(h, y2 + 8)
            raw_crop = image[cy1:cy2, cx1:cx2]
            raw_gray = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2GRAY) if raw_crop.ndim == 3 else raw_crop
            if raw_gray.size and float(np.percentile(raw_gray, 95) - np.percentile(raw_gray, 5)) < RESCUE_MIN_CONTRAST:
                return
            if not welded:
                _, _, pstats, _ = cv2.connectedComponentsWithStats(pixels.astype(np.uint8), connectivity=8)
                n_parts = int(np.count_nonzero(pstats[1:, cv2.CC_STAT_AREA] >= 6))
                if n_parts < 2 and not (rw >= RESCUE_WORD_MIN_ASPECT * rh and score >= self.conf_threshold):
                    return
                if score < self.conf_threshold:
                    ux1, uy1 = max(0, x1 - 8), max(0, y1 - 8)
                    ux2, uy2 = min(w, x2 + 8), min(h, y2 + 8)
                    unstretched_peak = float(probability(image[uy1:uy2, ux1:ux2]).max())
                    if unstretched_peak < RESCUE_UNSTRETCHED_CTD_MIN:
                        if not (unstretched_peak >= 0.18 and n_parts >= 2 and np.count_nonzero(pixels) >= 36):
                            return
            ex1, ey1, ex2, ey2 = emit or rect
            letters = np.zeros((ey2 - ey1, ex2 - ex1), bool)
            letters[y1 - ey1:y2 - ey1, x1 - ex1:x2 - ex1] = pixels
            mask = expand_local_ink(letters)
            if not fills_rectangle(mask):
                box = _text_box(
                    ex1, ey1, ex2, ey2, score, mask, self.source_model, letters, mask_source=LOCAL_INK_MASK,
                )
                found.append((box, welded))

        for x1, y1, x2, y2, score in sorted(low, key=lambda b: (b[1], b[0])):
            if float(dilated[y1:y2, x1:x2].mean()) >= 0.85:
                continue
            dark_evidence = _dark_pieces(image, (x1, y1, x2, y2)) >= MASKLESS_MIN_PIECES
            bright_evidence = False
            if not dark_evidence and score >= 0.18:
                crop_gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image[y1:y2, x1:x2]
                if crop_gray.size and float(np.median(crop_gray)) < 110.0:
                    bright_evidence = _bright_pieces(image, (x1, y1, x2, y2)) >= MASKLESS_MIN_PIECES
            piece_evidence = dark_evidence or bright_evidence
            if score < self.conf_threshold and not piece_evidence:
                continue
            pad = max(64, int(0.5 * max(x2 - x1, y2 - y1)))
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
            raw_patch = image[py1:py2, px1:px2]
            probe_crops = [_stretch(raw_patch)]
            if bright_evidence and raw_patch.ndim == 3:
                probe_crops.append(255 - raw_patch)
            best_letters = None
            best_coords = (0, 0, 0, 0)
            for probe in probe_crops:
                (lsx1, lsy1, lsx2, lsy2), _, cand_letters = letter_mask(
                    probe,
                    (x1 - px1, y1 - py1, x2 - px1, y2 - py1),
                    with_letters=True,
                )
                if cand_letters is not None and cand_letters.any():
                    best_letters = cand_letters
                    best_coords = (px1 + lsx1, py1 + lsy1, px1 + lsx2, py1 + lsy2)
                    break
            sx1, sy1, sx2, sy2 = best_coords
            letters = best_letters
            if letters is not None and letters.any():
                uncov = letters & ~cov[sy1:sy2, sx1:sx2]
                max_h = 120 if score >= self.conf_threshold else 64
                max_w = 480 if score >= self.conf_threshold else 280
                for (wx1, wy1, wx2, wy2), pixels in _word_blobs(uncov, max_h=max_h, max_w=max_w):
                    consider((sx1 + wx1, sy1 + wy1, sx1 + wx2, sy1 + wy2), pixels, score)
            if not dark_evidence:
                continue
            for (wx1, wy1, wx2, wy2), pixels in _welded_words(image, (x1, y1, x2, y2)):
                consider((wx1, wy1, wx2, wy2), pixels, score,
                         emit=(max(0, wx1 - RESCUE_WORD_PAD), max(0, wy1 - RESCUE_WORD_PAD),
                               min(w, wx2 + RESCUE_WORD_PAD), min(h, wy2 + RESCUE_WORD_PAD)),
                         welded=True)
        merged: list[tuple[BubbleBox, bool]] = []
        for box, welded in sorted(found, key=lambda item: (item[0].y1, item[0].x1)):
            for i, (other, other_welded) in enumerate(merged):
                ix = max(0, min(box.x2, other.x2) - max(box.x1, other.x1))
                iy = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
                if ix * iy >= 0.5 * min(box.mask.size, other.mask.size):
                    merged[i] = (_merge_mask_evidence([other, box]), welded or other_welded)
                    break
                oy = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
                gap = max(other.x1 - box.x2, box.x1 - other.x2)
                min_h = min(box.y2 - box.y1, other.y2 - other.y1)
                if oy >= 0.6 * min_h and 0 <= gap <= 0.5 * min_h:
                    merged[i] = (_merge_mask_evidence([other, box]), welded or other_welded)
                    break
            else:
                merged.append((box, welded))
        return [
            box for box, welded in merged
            if not fills_rectangle(box.mask)
            and _has_letter_piece(
                image,
                (max(0, box.x1 - 8), max(0, box.y1 - 8), min(w, box.x2 + 8), min(h, box.y2 + 8)),
                allow_wide=welded,
            )
        ]

    def _braille_ui_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
    ) -> tuple[list[tuple[int, int, int, int, float]], np.ndarray | None]:
        """Run fast 1:1 per-component blindfolded Opponent-Channel Braille pass on uncovered colored UI panels."""
        built = _build_ui_braille_canvas(image)
        if built is None:
            return [], None
        canvas, ui_mask = built
        h, w = image.shape[:2]

        # Build mask of areas already covered by Pass-1 raw detections (padded by 24px)
        covered = np.zeros((h, w), dtype=np.uint8)
        for ex1, ey1, ex2, ey2, _ in existing:
            covered[max(0, int(ey1) - 24):min(h, int(ey2) + 24), max(0, int(ex1) - 24):min(w, int(ex2) + 24)] = 1

        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ui_mask.astype(np.uint8), connectivity=8)
        comp_list: list[tuple[int, int, int, int, int]] = []
        for k in range(1, n_cc):
            x, y, cw, ch, area = (int(v) for v in stats[k])
            if area < BRAILLE_UI_MIN_REGION_AREA:
                continue
            # Skip colored panels that are already well-covered by Pass-1 boxes
            comp_mask = labels[y:y + ch, x:x + cw] == k
            uncovered_px = int(np.count_nonzero(comp_mask & (covered[y:y + ch, x:x + cw] == 0)))
            if uncovered_px < max(8_000, int(0.30 * area)):
                continue
            comp_list.append((uncovered_px, x, y, cw, ch))

        if not comp_list:
            return [], canvas

        # Process up to 4 largest uncovered high-chroma UI regions at crisp 1:1 resolution
        comp_list.sort(key=lambda t: t[0], reverse=True)
        cands: list[tuple[int, int, int, int, float]] = []
        pad = 48
        for _, x, y, cw, ch in comp_list[:4]:
            rx1, ry1 = max(0, x - pad), max(0, y - pad)
            rx2, ry2 = min(w, x + cw + pad), min(h, y + ch + pad)
            crop = canvas[ry1:ry2, rx1:rx2]
            ch_c, cw_c = crop.shape[:2]
            if min(ch_c, cw_c) < 32:
                continue
            # 1. Upright 1:1 scan on blindfolded UI crop
            for bx1, by1, bx2, by2, score in self._call_raw_boxes(crop, BRAILLE_UI_CONF):
                cands.append((rx1 + int(bx1), ry1 + int(by1), rx1 + int(bx2), ry1 + int(by2), float(score)))
            # 2. 90-deg CCW scan on blindfolded UI crop (unlocks 60°-90° tilted 3D hologram cards!)
            rot = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            for bx1, by1, bx2, by2, score in self._call_raw_boxes(rot, BRAILLE_UI_CONF):
                # Map CCW-rotated coords (rx, ry) back to crop coords:
                # rot[r_y, r_x] = crop[r_x, cw_c - 1 - r_y] -> crop_x = cw_c - 1 - r_y, crop_y = r_x
                ox1 = rx1 + max(0, cw_c - int(by2))
                ox2 = rx1 + min(cw_c, cw_c - int(by1))
                oy1 = ry1 + max(0, int(bx1))
                oy2 = ry1 + min(ch_c, int(bx2))
                if ox2 > ox1 + 4 and oy2 > oy1 + 4:
                    cands.append((ox1, oy1, ox2, oy2, float(score)))

        recovered: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2, score in cands:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
            bw, bh = ix2 - ix1, iy2 - iy1
            if bw < 16 or bh < 14:
                continue
            if float(ui_mask[iy1:iy2, ix1:ix2].mean()) < 0.55:
                continue
            c_area = max(1, bw * bh)
            already = False
            for ex1, ey1, ex2, ey2, _ in existing:
                ox = max(0, min(ix2, ex2) - max(ix1, ex1))
                oy = max(0, min(iy2, ey2) - max(iy1, ey1))
                if ox * oy >= 0.35 * min(c_area, max(1, (ex2 - ex1) * (ey2 - ey1))):
                    already = True
                    break
            if not already:
                recovered.append((ix1, iy1, ix2, iy2, float(score)))
        return recovered, canvas

    def _split_display_clusters(
        self,
        image: np.ndarray,
        box: BubbleBox,
        core: tuple[int, int, int, int],
        score: float,
    ) -> tuple[list[BubbleBox], list[BubbleBox]] | None:
        """Split a merged border-protected display box into unlike clusters.

        Returns (pieces, proposals) or None when the box is one cluster.
        Enclosed pieces (white ring around the letters) keep the
        border-protected mask; art pieces are re-segmented with CTD and
        never paper-painted.  CTD letter evidence inside the core that no
        piece covers becomes a needs-review proposal instead of vanishing.
        """
        letters = getattr(box, "letters", None)
        if letters is None or box.mask is None:
            return None
        parts = split_display_letters(np.asarray(letters) > 0, np.asarray(box.mask) > 0)
        if parts is None:
            return None
        pieces: list[BubbleBox] = []
        proposals: list[BubbleBox] = []
        enclosed: list[BubbleBox] = []
        for part in parts:
            rx1, ry1, rx2, ry2 = part["rect"]
            rect = (box.x1 + rx1, box.y1 + ry1, box.x1 + rx2, box.y1 + ry2)
            piece_letters = part["letters"]
            share = enclosure_share(image, piece_letters, (rect[0], rect[1]))
            if share >= DISPLAY_ENCLOSURE_MIN and part["mask"] is not None:
                piece = _text_box(
                    *rect, score, part["mask"].astype(np.uint8) * 255,
                    self.source_model, piece_letters,
                    core=rect, mask_source="border_protected_display",
                )
                enclosed.append(piece)
                pieces.append(piece)
                continue
            (cx1, cy1, cx2, cy2), cmask, cletters = self._ctd_segment_core(
                image, rect, score, gate_confidence=False,
            )
            if cmask is None or not cmask.size or cletters is None or not np.any(cletters):
                proposals.append(BubbleBox(
                    *rect, score, None, source_model=self.source_model,
                    class_name="text", semantic_type="text",
                    mask_source="display_cluster_unsegmented",
                    safe_to_inpaint=False, ocr_eligible=True, needs_review=True,
                    source_role="text_proposal",
                    deferred_reason="display_cluster_unsegmented",
                    letters=piece_letters, core=rect,
                ))
                continue
            mask = np.zeros((rect[3] - rect[1], rect[2] - rect[0]), bool)
            ix1, iy1 = max(rect[0], cx1), max(rect[1], cy1)
            ix2, iy2 = min(rect[2], cx2), min(rect[3], cy2)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1 - rect[1]:iy2 - rect[1], ix1 - rect[0]:ix2 - rect[0]] = (
                    np.asarray(cmask)[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] > 0
                )
            # White outline SFX: the glyph fill enclosed by the outline is
            # part of the glyph, not art to keep.
            silhouette = filled_silhouette(piece_letters)
            mask |= cv2.dilate(
                silhouette.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            ) > 0
            pieces.append(_text_box(
                *rect, score, mask.astype(np.uint8) * 255,
                self.source_model, piece_letters,
                core=rect, mask_source="text_segmenter",
            ))
        if not pieces:
            return None
        for piece in pieces + proposals:
            piece.split_parent = core
        if enclosed:
            primary = max(enclosed, key=lambda p: int(np.count_nonzero(p.letters)))
            primary.split_primary = True
        proposals.extend(self._display_residual_proposals(image, box, core, score, pieces))
        return pieces, proposals

    def _display_residual_proposals(
        self,
        image: np.ndarray,
        box: BubbleBox,
        core: tuple[int, int, int, int],
        score: float,
        pieces: list[BubbleBox],
    ) -> list[BubbleBox]:
        """Needs-review proposals for CTD evidence no split piece covers."""
        cx1, cy1 = max(0, core[0]), max(0, core[1])
        cx2 = min(image.shape[1], core[2])
        cy2 = min(image.shape[0], core[3])
        if cx2 - cx1 < 64 or cy2 - cy1 < 64:
            return []
        try:
            prob = probability(image[cy1:cy2, cx1:cx2])
        except Exception:
            return []
        if prob.shape != (cy2 - cy1, cx2 - cx1):
            return []
        covered = np.zeros(prob.shape, bool)
        letters = np.asarray(box.letters) > 0
        lx1, ly1 = box.x1 - cx1, box.y1 - cy1
        ix1, iy1 = max(0, lx1), max(0, ly1)
        ix2 = min(prob.shape[1], lx1 + letters.shape[1])
        iy2 = min(prob.shape[0], ly1 + letters.shape[0])
        if ix2 > ix1 and iy2 > iy1:
            covered[iy1:iy2, ix1:ix2] = letters[iy1 - ly1:iy2 - ly1, ix1 - lx1:ix2 - lx1]
        covered = cv2.dilate(
            covered.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        ) > 0
        residual = (prob >= 0.30) & ~covered
        if int(np.count_nonzero(residual)) < 800:
            return []
        grouped = cv2.dilate(
            residual.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81)),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        proposals = []
        for cid in range(1, count):
            group = residual & (labels == cid)
            px = int(np.count_nonzero(group))
            if px < 800:
                continue
            ys, xs = np.nonzero(group)
            rect = (cx1 + int(xs.min()), cy1 + int(ys.min()),
                    cx1 + int(xs.max()) + 1, cy1 + int(ys.max()) + 1)
            if rect[2] - rect[0] < 50 or rect[3] - rect[1] < 50:
                continue
            centre = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)
            if any(p.x1 <= centre[0] <= p.x2 and p.y1 <= centre[1] <= p.y2
                   for p in pieces):
                continue
            proposals.append((px, BubbleBox(
                *rect, score, None, source_model=self.source_model,
                class_name="text", semantic_type="text",
                mask_source="display_cluster_residual",
                safe_to_inpaint=False, ocr_eligible=True, needs_review=True,
                source_role="text_proposal",
                deferred_reason="uncovered_display_region",
                core=rect,
            )))
        proposals.sort(key=lambda item: -item[0])
        return [proposal for _, proposal in proposals[:4]]

    def text_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        self._low_cache.value = None
        self._medium_aux_cache.value = set()
        raw_boxes = self._raw_slice_boxes(image)
        braille_recovered, _braille_canvas = self._braille_ui_boxes(image, raw_boxes)
        braille_cores: set[tuple[int, int, int, int]] = set()
        if braille_recovered:
            for rb in braille_recovered:
                braille_cores.add((rb[0], rb[1], rb[2], rb[3]))
            raw_boxes = list(raw_boxes) + braille_recovered
        medium_aux = getattr(self._medium_aux_cache, "value", None) or set()
        self._medium_aux_cache.value = set()
        boxes = []
        proposals = []

        def add_box(box: BubbleBox) -> None:
            if box.mask_source == "text_segmenter" and box.core is not None:
                box = _clamp_to_core(box, box.core)
            boxes.append(box)

        def defer_box(core, score, reason):
            proposals.append(BubbleBox(
                *core, score, source_model=self.source_model, class_name="text",
                source_role="text_proposal", semantic_type="text", ocr_eligible=True,
                needs_review=True, deferred_reason=reason,
            ))

        def add_segmented(rect, score, mask, letters, core):
            if letters is None or not letters.any():
                defer_box(core, score, "missing_glyph_mask")
                return
            mask, letters = mask > 0, letters > 0
            add_box(_text_box(
                *rect, score, mask.astype(np.uint8) * 255, self.source_model, letters,
                core=core, mask_source="text_segmenter",
            ))

        for x1, y1, x2, y2, score in raw_boxes:
            core = (x1, y1, x2, y2)
            is_medium_aux = core in medium_aux
            bw, bh = x2 - x1, y2 - y1
            if (
                max(bw, bh) >= OVERVIEW_MIN_LONG
                and min(bw, bh) >= OVERVIEW_MIN_SHORT
                and _is_white_bubble_display(image, core)
            ):
                protected = _white_bubble_display_mask(image, core)
                if protected is not None:
                    (px1, py1, px2, py2), pmask, pletters = protected
                    display_box = _text_box(
                        px1, py1, px2, py2, score, pmask, self.source_model, pletters,
                        core=core, mask_source="border_protected_display",
                    )
                    split = self._split_display_clusters(image, display_box, core, score)
                    if split is None:
                        add_box(display_box)
                    else:
                        pieces, split_proposals = split
                        for piece in pieces:
                            add_box(piece)
                        proposals.extend(split_proposals)
                    continue
            from app.inpaint.smart_fill import closed_flat_island_fill

            # Medium-aux (overview) cores require CTD confirmation; the flat
            # fast-path must not bypass it. Flat acceptance mirrors the CTD
            # path's false-positive gates: score floor, glyph fill bound, and
            # piece evidence on non-small cores; otherwise fall through to CTD.
            flat_hit = None if is_medium_aux else closed_flat_island_fill(image, core)
            if flat_hit is not None:
                _fill_bgr, flat_mask, flat_letters = flat_hit
                flat_ok = (
                    score >= MASKLESS_MIN_SCORE
                    and np.count_nonzero(flat_letters) <= MASKLESS_MAX_LETTER_FILL * flat_letters.size
                    and _passes_glyph_plausibility(
                        image.shape[:2], core, flat_mask, flat_letters, score, is_aux=is_medium_aux,
                    )
                )
                if flat_ok and flat_letters.size > MASKLESS_SMALL_BOX_AREA:
                    flat_ok = (
                        _dark_pieces(image, core) >= MASKLESS_MIN_PIECES
                        or _bright_pieces(image, core) >= MASKLESS_MIN_PIECES
                    )
                if flat_ok:
                    add_box(_text_box(
                        core[0], core[1], core[2], core[3], score, flat_mask, self.source_model, flat_letters,
                        core=core, mask_source=CLOSED_FLAT_MASK,
                    ))
                    continue
            (x1, y1, x2, y2), mask, letters = self._ctd_segment_core(
                image,
                core,
                score,
                is_medium_aux=is_medium_aux,
                is_braille_core=(core in braille_cores),
                gate_confidence=True,
            )
            if not mask.size:
                if not is_medium_aux and score >= MASKLESS_MIN_SCORE:
                    defer_box(core, score, "empty_segmentation")
                continue
            coverage = np.count_nonzero(mask) / mask.size
            dense = fills_rectangle(mask)
            if coverage >= MASKLESS_MIN_COVERAGE and not dense:
                if is_medium_aux and score < NATIVE_AUX_STRICT_CONF and not _has_strong_aux_letter_evidence(letters, mask.size):
                    continue
                if not _passes_glyph_plausibility(image.shape[:2], (x1, y1, x2, y2), mask, letters, score, is_aux=is_medium_aux):
                    continue
                add_segmented((x1, y1, x2, y2), score, mask, letters, core)
                continue
            if (
                (not is_medium_aux and score >= ENHANCED_CTD_MIN_SCORE)
                or (is_medium_aux and score >= ENHANCED_CTD_AUX_MIN_SCORE)
            ):
                enhanced = _enhanced_letter_mask(image, core)
                if enhanced is not None:
                    rect, enhanced_mask, enhanced_letters = enhanced
                    if _passes_glyph_plausibility(image.shape[:2], rect, enhanced_mask, enhanced_letters, score, is_aux=is_medium_aux):
                        add_segmented(rect, score, enhanced_mask, enhanced_letters, core)
                    continue
            if is_medium_aux or score < MASKLESS_MIN_SCORE:
                continue

            crop = image[y1:y2, x1:x2]
            if not dense or letters is None or not 8 <= np.count_nonzero(letters) <= 0.45 * mask.size:
                letters = flat_background_ink(crop)
            local_mask = expand_local_ink(letters) if letters is not None else None
            if local_mask is not None and not fills_rectangle(local_mask):
                if not _passes_glyph_plausibility(
                    image.shape[:2], (x1, y1, x2, y2), local_mask, letters, score, is_aux=is_medium_aux,
                ):
                    continue
                add_box(_text_box(
                    x1, y1, x2, y2, score, local_mask, self.source_model, letters, core=core, mask_source=LOCAL_INK_MASK,
                ))
                continue

            rect = (x1, y1, x2, y2)
            small = mask.size <= MASKLESS_SMALL_BOX_AREA
            if not small:
                dark = _dark_pieces(image, rect)
                bright = _bright_pieces(image, rect)
                if dark < MASKLESS_MIN_PIECES and bright < MASKLESS_MIN_PIECES:
                    if dark == 0 and bright == 0:
                        defer_box(core, score, "insufficient_glyph_components")
                    continue
            defer_box(core, score, "missing_glyph_mask")
        clean_boxes = [b for b in boxes if _passes_anti_junk(b, image=image)]
        kept = [
            part
            for box in clean_boxes
            for piece in _split_blocks(box, image=image)
            for part in _split_sideways(piece, image=image)
        ]

        def _box_overlap_share(a: BubbleBox, b: BubbleBox) -> float:
            ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
            ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = (ix2 - ix1) * (iy2 - iy1)
            min_area = min(max(1, (a.x2 - a.x1) * (a.y2 - a.y1)), max(1, (b.x2 - b.x1) * (b.y2 - b.y1)))
            return inter / min_area

        rescued = [
            rb for rb in self._rescue_boxes(image, kept)
            if _passes_anti_junk(rb, image=image)
        ]
        final = kept + rescued
        _attach_bubble_masks(image, final)
        _attach_solo_obbs(final)
        filtered_proposals = [
            prop for prop in apply_final_nms(proposals)
            if not any(_box_overlap_share(prop, fb) >= 0.5 for fb in final)
        ]
        return _cross_group_nms(final + filtered_proposals)

    def detect_fast_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        """Fast Kiuyha-only detection with geometric NMS and 0 CTD calls.

        Used before Reader-First Pass 1 so Pass 1 can discard SFX/skip/title
        boxes before CTD segmentation and LaMa/Hybrid AI inpainting ever run.
        """
        started = time.perf_counter()
        raw = self._raw_slice_boxes(image)
        # Fast boxes are Pass-1 proposals; vision is the filter. A hard
        # 0.30 floor above conf_threshold silently dropped real SFX
        # (Academy ch5 p009 0.289, p062 0.277, p063 core 0.276,
        # p065 core 0.282, p069 0.297).
        groups = [
            [int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4])]
            for b in raw
            if float(b[4]) >= self.conf_threshold
        ]
        # page_boxes() routes [RESCUE_MIN_SCORE, PAGE_CONFIDENCE=0.45) to
        # _low_cache. Keep the [conf_threshold, PAGE_CONFIDENCE) band in full
        # (never drop it into a black hole), then cap < conf_threshold rescue
        # proposals at 4/slice.
        low = getattr(self._low_cache, "value", None) or []
        for bx1, by1, bx2, by2, score in sorted(low, key=lambda b: -b[4]):
            if score >= self.conf_threshold:
                if bx2 - bx1 < 15 or by2 - by1 < 10:
                    continue
                groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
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
        # Colored UI panel Braille pass: fast mode must not miss colored UI
        # panels that raw Kiuyha skips.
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

        def _min_area_overlap(a: list, b: list) -> float:
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            if inter <= 0:
                return 0.0
            aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
            ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            return inter / float(min(aa, ba))

        def _separated_by_wall(a: list, b: list) -> bool:
            if image is None:
                return False
            acx, acy = (a[0] + a[2]) // 2, (a[1] + a[3]) // 2
            bcx, bcy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
            if abs(acx - bcx) >= abs(acy - bcy):
                wx1, wx2 = min(acx, bcx), max(acx, bcx)
                wy1, wy2 = max(a[1], b[1]), min(a[3], b[3])
                if wx2 - wx1 >= 8 and wy2 - wy1 >= 12:
                    mid = (wx1 + wx2) // 2
                    return _has_border_wall(image, wy1, wy2, mid - 6, mid + 6, vertical=True)
            else:
                wy1, wy2 = min(acy, bcy), max(acy, bcy)
                wx1, wx2 = max(a[0], b[0]), min(a[2], b[2])
                if wy2 - wy1 >= 8 and wx2 - wx1 >= 12:
                    mid = (wy1 + wy2) // 2
                    return _has_border_wall(image, mid - 6, mid + 6, wx1, wx2, vertical=False)
            return False

        # Drop low-confidence "bridge" boxes that span 2+ distinct, non-overlapping
        # higher-confidence lobes (e.g. a conf=0.25 container box covering both
        # lobes of a double-bubble): otherwise the merge loop below uses the
        # bridge box to transitively weld both lobes into one giant box.
        def _covered_share(outer: list, inner: list) -> float:
            ix = max(0, min(outer[2], inner[2]) - max(outer[0], inner[0]))
            iy = max(0, min(outer[3], inner[3]) - max(outer[1], inner[1]))
            i_area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
            return (ix * iy) / float(i_area)

        def _iou_pair(a: list, b: list) -> float:
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            if inter <= 0:
                return 0.0
            ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / float(max(1, ua))

        bridge_indices: set[int] = set()
        for i, cand in enumerate(groups):
            c_area = (cand[2] - cand[0]) * (cand[3] - cand[1])
            children = [
                groups[j]
                for j in range(len(groups))
                if j != i
                and groups[j][4] >= cand[4] + 0.05
                and (groups[j][2] - groups[j][0]) * (groups[j][3] - groups[j][1]) < 0.85 * c_area
                and _covered_share(cand, groups[j]) >= 0.60
            ]
            # Check if at least two covered higher-conf children are distinct lobes
            found_pair = False
            for a_idx in range(len(children)):
                for b_idx in range(a_idx + 1, len(children)):
                    if _iou_pair(children[a_idx], children[b_idx]) < 0.20:
                        found_pair = True
                        break
                if found_pair:
                    break
            if found_pair:
                bridge_indices.add(i)
        if bridge_indices:
            groups = [g for idx, g in enumerate(groups) if idx not in bridge_indices]

        changed = True
        while changed:
            changed = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    a, b = groups[i], groups[j]
                    if _overlaps(a, b) and (
                        _same_detection(a, b) or _min_area_overlap(a, b) >= 0.55
                    ) and not _separated_by_wall(a, b):
                        groups[i] = [
                            min(a[0], b[0]),
                            min(a[1], b[1]),
                            max(a[2], b[2]),
                            max(a[3], b[3]),
                            max(a[4], b[4]),
                        ]
                        del groups[j]
                        changed = True
                        break
                if changed:
                    break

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
            for x1, y1, x2, y2, score in groups
            if x2 > x1 and y2 > y1
        ]
        if boxes:
            _attach_bubble_masks(image, boxes)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(boxes),
        }
        return boxes

    def _ctd_segment_core(
        self,
        image: np.ndarray,
        core: tuple[int, int, int, int],
        score: float,
        *,
        is_medium_aux: bool = False,
        is_braille_core: bool = False,
        gate_confidence: bool = True,
    ) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray | None]:
        """Shared CTD segmentation chain (upright -> rotated -> opponent -> dark-enhanced)."""
        bw, bh = core[2] - core[0], core[3] - core[1]
        (x1, y1, x2, y2), mask, letters = letter_mask(image, core, with_letters=True)
        normal_lpx = int(np.count_nonzero(letters)) if letters is not None and letters.size else 0
        sparse_ctd = not mask.size or normal_lpx < int(0.16 * bw * bh)
        blind_diagonal = (
            (not mask.size or normal_lpx < 40)
            and min(bw, bh) >= 36
            and 0.55 <= bh / max(1.0, float(bw)) <= 1.85
        )
        rot_allowed = (
            not gate_confidence
            or (not is_medium_aux and score >= self.conf_threshold)
            or (is_medium_aux and score >= 0.50)
            or is_braille_core
        )
        if rot_allowed and ((bh > bw * 1.15 and sparse_ctd) or blind_diagonal):
            rotated = _rotated_letter_mask(image, core)
            if rotated is not None:
                rrect, rmask, rletters = rotated
                rot_lpx = int(np.count_nonzero(rletters))
                if rot_lpx >= max(120, int(normal_lpx * 1.5)):
                    if mask.size and rrect == (x1, y1, x2, y2):
                        mask = np.where((mask > 0) | (rmask > 0), np.uint8(255), np.uint8(0))
                        letters = np.where(
                            ((letters > 0) if letters is not None else False) | (rletters > 0),
                            np.uint8(255), np.uint8(0),
                        )
                    else:
                        (x1, y1, x2, y2), mask, letters = rrect, rmask, rletters
                    normal_lpx = int(np.count_nonzero(letters))
        opp_allowed = not gate_confidence or is_braille_core or score >= self.conf_threshold
        if opp_allowed and (not mask.size or normal_lpx < int(0.16 * bw * bh)):
            opp = _opponent_letter_mask(image, core, try_rotated=is_braille_core or (bh > bw * 1.05))
            if opp is not None:
                orect, omask, oletters = opp
                if int(np.count_nonzero(oletters)) >= max(100, int(normal_lpx * 1.35)):
                    (x1, y1, x2, y2), mask, letters = orect, omask, oletters
        if mask.size:
            coverage = np.count_nonzero(mask) / mask.size
            dense = fills_rectangle(mask)
            enh_allowed = (
                not gate_confidence
                or (not is_medium_aux and score >= ENHANCED_CTD_MIN_SCORE)
                or (is_medium_aux and score >= ENHANCED_CTD_AUX_MIN_SCORE)
            )
            if MASKLESS_MIN_COVERAGE <= coverage < 0.06 and not dense and enh_allowed:
                core_crop = image[core[1]:core[3], core[0]:core[2]]
                if core_crop.size and float(np.median(cv2.cvtColor(core_crop, cv2.COLOR_BGR2GRAY))) < 105.0:
                    enhanced = _enhanced_letter_mask(image, core)
                    if enhanced is not None:
                        erect, emask, eletters = enhanced
                        base_lpx = int(np.count_nonzero(letters)) if letters is not None else 0
                        if int(np.count_nonzero(eletters)) >= max(80, int(base_lpx * 1.4)):
                            (x1, y1, x2, y2), mask, letters = erect, emask, eletters
        return (x1, y1, x2, y2), mask, letters

    def segment_boxes(self, image: np.ndarray, boxes: list[BubbleBox]) -> list[list[BubbleBox]]:
        """Run flat-island fast-path or CTD segmentation ONLY on boxes kept after Pass 1.

        Returns one list per input box (empty where segmentation found no
        mask); a merged display box expands to several pieces.
        """
        from app.inpaint.smart_fill import closed_flat_island_fill

        started = time.perf_counter()
        results: list[list[BubbleBox]] = []
        valid_out: list[BubbleBox] = []
        for src in boxes:
            core = (int(src.x1), int(src.y1), int(src.x2), int(src.y2))
            score = float(getattr(src, "confidence", 1.0) or 1.0)
            bw, bh = core[2] - core[0], core[3] - core[1]
            if bw <= 0 or bh <= 0:
                results.append([])
                continue

            if (
                max(bw, bh) >= OVERVIEW_MIN_LONG
                and min(bw, bh) >= OVERVIEW_MIN_SHORT
                and _is_white_bubble_display(image, core)
            ):
                protected = _white_bubble_display_mask(image, core)
                if protected is not None:
                    (px1, py1, px2, py2), pmask, pletters = protected
                    seg = _text_box(
                        px1, py1, px2, py2, score, pmask, self.source_model, pletters,
                        core=core, mask_source="border_protected_display",
                    )
                    split = self._split_display_clusters(image, seg, core, score)
                    if split is None:
                        results.append([seg])
                        valid_out.append(seg)
                    else:
                        pieces, split_proposals = split
                        results.append(pieces + split_proposals)
                        valid_out.extend(pieces)
                    continue

            flat_hit = closed_flat_island_fill(image, core)
            if flat_hit is not None:
                _fill_bgr, flat_mask, flat_letters = flat_hit
                if (
                    flat_letters.size > 0
                    and np.count_nonzero(flat_letters) <= MASKLESS_MAX_LETTER_FILL * flat_letters.size
                ):
                    seg = _text_box(
                        core[0], core[1], core[2], core[3], score, flat_mask,
                        self.source_model, flat_letters,
                        core=core, mask_source=CLOSED_FLAT_MASK,
                    )
                    results.append([seg])
                    valid_out.append(seg)
                    continue

            (x1, y1, x2, y2), mask, letters = self._ctd_segment_core(
                image, core, score, gate_confidence=False,
            )
            chosen_mask_source = "text_segmenter"
            coverage = (
                float(np.count_nonzero(mask)) / mask.size
                if mask is not None and mask.size else 0.0
            )
            fragment_mask = _is_fragment_letters_mask(letters, (x1, y1, x2, y2), core)
            if coverage < 0.02 or fragment_mask or (mask is not None and mask.size and fills_rectangle(mask)):
                # Fragment/empty/rect-fill CTD mask (common on styled/outlined SFX
                # over art): try enhanced + opponent masks (merging when on the same
                # rect so multi-stroke SFX recovers full coverage), then fall
                # through to flat_background_ink if still weak.
                for cand in (
                    _enhanced_letter_mask(image, core),
                    _opponent_letter_mask(image, core, try_rotated=True) if fragment_mask else None,
                ):
                    if (
                        cand is None
                        or cand[1] is None or not cand[1].size
                        or cand[2] is None or not np.any(cand[2])
                        or fills_rectangle(cand[1])
                    ):
                        continue
                    crect, cmask, cletters = cand
                    cand_cov = float(np.count_nonzero(cmask)) / max(1, cmask.size)
                    if (
                        mask is not None and mask.size
                        and not fills_rectangle(mask)
                        and crect == (x1, y1, x2, y2)
                    ):
                        union_mask = ((mask > 0) | (cmask > 0)).astype(np.uint8) * 255
                        union_letters = (
                            ((letters > 0) if letters is not None else False) | (cletters > 0)
                        )
                        if not fills_rectangle(union_mask):
                            mask, letters = union_mask, union_letters
                            coverage = float(np.count_nonzero(mask)) / max(1, mask.size)
                            chosen_mask_source = "text_segmenter"
                            continue
                    if cand_cov > coverage or (mask is not None and mask.size and fills_rectangle(mask)):
                        (x1, y1, x2, y2), mask, letters = crect, cmask, cletters
                        coverage = cand_cov
                        chosen_mask_source = "text_segmenter"
                fragment_mask = _is_fragment_letters_mask(letters, (x1, y1, x2, y2), core)
                if coverage < 0.02 or fragment_mask or (mask is not None and mask.size and fills_rectangle(mask)):
                    crop = image[core[1]:core[3], core[0]:core[2]]
                    ink = flat_background_ink(crop)
                    local = expand_local_ink(ink) if ink is not None else None
                    if (
                        local is not None and not fills_rectangle(local)
                        and ink is not None and np.any(ink)
                        and (
                            float(np.count_nonzero(local)) / max(1, local.size) > coverage
                            or (mask is not None and mask.size and fills_rectangle(mask))
                        )
                    ):
                        (x1, y1, x2, y2), mask, letters = core, local, ink
                        coverage = float(np.count_nonzero(mask)) / max(1, mask.size)
                        chosen_mask_source = LOCAL_INK_MASK
            if (
                mask is not None and mask.size
                and letters is not None and letters.any()
                and fills_rectangle(mask)
                and not fills_rectangle(letters)
            ):
                cand = expand_local_ink(letters)
                mask = cand if not fills_rectangle(cand) else (letters.astype(np.uint8) * 255)
                chosen_mask_source = LOCAL_INK_MASK
            severe_fragment = (
                mask is not None and mask.size
                and letters is not None and letters.any()
                and not fills_rectangle(mask)
                and _is_severe_sfx_fragment(image, core, (x1, y1, x2, y2), mask, letters)
            )
            if (
                mask is not None and mask.size
                and letters is not None and letters.any()
                and not fills_rectangle(mask)
                and not severe_fragment
            ):
                seg = _text_box(
                    x1, y1, x2, y2, score,
                    (mask > 0).astype(np.uint8) * 255,
                    self.source_model,
                    (letters > 0),
                    core=core,
                    mask_source=chosen_mask_source,
                )
                seg = _clamp_to_core(seg, core)
                results.append([seg])
                valid_out.append(seg)
            else:
                # Explicit deferred proposal, not silence: keep the
                # piece so the blocker carries geometry + reason
                # (page_processing flags missing_glyph_mask / fragment_glyph_mask
                # BEFORE LaMa smears a tiny corner of an uncleaned SFX).
                results.append([BubbleBox(
                    core[0], core[1], core[2], core[3], score, None,
                    source_model=self.source_model,
                    class_name="text", semantic_type="free_text",
                    mask_source="kiuyha_fast", safe_to_inpaint=False,
                    ocr_eligible=True, needs_review=True,
                    source_role="text_proposal",
                    deferred_reason="fragment_glyph_mask" if severe_fragment else "missing_glyph_mask",
                    core=core,
                )])

        if valid_out:
            _attach_bubble_masks(image, valid_out)
            _attach_solo_obbs(valid_out)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(valid_out),
        }
        return results

    def detect(self, image: np.ndarray) -> list[BubbleBox]:
        started = time.perf_counter()
        boxes = self.text_boxes(image)
        self._metrics.value = {"text_model_ms": (time.perf_counter() - started) * 1000.0, "result_boxes": len(boxes)}
        return boxes

    def last_metrics(self) -> dict[str, float | int]:
        return dict(getattr(self._metrics, "value", {}) or {})

