"""CTD / flat-island / display-cluster segmentation mixin for KiuyhaTextDetector."""
from __future__ import annotations

import time

import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.ctd_mask import letter_mask, probability
from app.detector.display_split import (
    DISPLAY_ENCLOSURE_MIN,
    enclosure_share,
    filled_silhouette,
    split_display_letters,
)
from app.detector.geometry_nms import _attach_bubble_masks, _attach_solo_obbs, _text_box
from app.detector.ink_mask import (
    CLOSED_FLAT_MASK,
    LOCAL_INK_MASK,
    expand_local_ink,
    fills_rectangle,
    flat_background_ink,
)
from app.detector.segmenter import (
    MASKLESS_MAX_LETTER_FILL,
    MASKLESS_MIN_COVERAGE,
    _clamp_to_core,
    _enhanced_letter_mask,
    _is_fragment_letters_mask,
    _is_severe_sfx_fragment,
    _is_white_bubble_display,
    _opponent_letter_mask,
    _rotated_letter_mask,
    _white_bubble_display_mask,
)
from app.detector.kiuyha_constants import *


class KiuyhaSegmentMixin:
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
        # Item 26: restrict rotated CTD probe to clearly tall/narrow vertical text boxes
        # where upright CTD is genuinely blind (drop blind_diagonal for near-square boxes).
        sparse_rot = not mask.size or normal_lpx < max(40, int(0.08 * bw * bh))
        rot_allowed = (
            not gate_confidence
            or (not is_medium_aux and score >= self.conf_threshold)
            or (is_medium_aux and score >= 0.50)
            or is_braille_core
        )
        if rot_allowed and bh > bw * 1.45 and sparse_rot:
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
        # Item 25: gate opponent & dark-enhanced CTD probes to genuinely blind masks (<3% ink).
        opp_allowed = not gate_confidence or is_braille_core or score >= self.conf_threshold
        if opp_allowed and (not mask.size or normal_lpx < max(30, int(0.03 * bw * bh))):
            opp = _opponent_letter_mask(image, core, try_rotated=is_braille_core or (bh > bw * 1.45))
            if opp is not None:
                orect, omask, oletters = opp
                if int(np.count_nonzero(oletters)) >= max(100, int(normal_lpx * 1.35)):
                    (x1, y1, x2, y2), mask, letters = orect, omask, oletters
                    normal_lpx = int(np.count_nonzero(letters))
        if mask.size:
            coverage = np.count_nonzero(mask) / mask.size
            dense = fills_rectangle(mask)
            enh_allowed = (
                not gate_confidence
                or (not is_medium_aux and score >= ENHANCED_CTD_MIN_SCORE)
                or (is_medium_aux and score >= ENHANCED_CTD_AUX_MIN_SCORE)
            )
            if MASKLESS_MIN_COVERAGE <= coverage < 0.03 and not dense and enh_allowed:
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
            # Item 25: _ctd_segment_core already ran opponent/enhanced on sparse masks;
            # only invoke enhanced once here if rect-filled (which _ctd_segment_core skipped).
            if mask is not None and mask.size and fills_rectangle(mask):
                import sys as _sys
                _kd = _sys.modules.get("app.detector.kiuyha_detector")
                _enh_fn = getattr(_kd, "_enhanced_letter_mask", _enhanced_letter_mask)
                for cand in (_enh_fn(image, core),):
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
                    _flat_ink_fn = getattr(_kd, "flat_background_ink", flat_background_ink)
                    ink = _flat_ink_fn(crop)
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

        # Item 28: reuse existing bubble_mask from source box when geometry matches;
        # only derive bubble masks for boxes that lack one or changed geometry.
        src_masks = {
            (int(b.x1), int(b.y1), int(b.x2), int(b.y2)): b.bubble_mask
            for b in boxes
            if isinstance(getattr(b, "bubble_mask", None), dict)
        }
        need_bmask: list[BubbleBox] = []
        for out_box in valid_out:
            if isinstance(getattr(out_box, "bubble_mask", None), dict):
                continue
            key = (int(out_box.x1), int(out_box.y1), int(out_box.x2), int(out_box.y2))
            reused = src_masks.get(key)
            if reused is None and getattr(out_box, "core", None) in src_masks:
                cx1, cy1, cx2, cy2 = out_box.core
                if abs(out_box.x1 - cx1) <= 4 and abs(out_box.y1 - cy1) <= 4 and abs(out_box.x2 - cx2) <= 4 and abs(out_box.y2 - cy2) <= 4:
                    reused = src_masks[out_box.core]
            if reused is not None:
                out_box.bubble_mask = reused
            else:
                need_bmask.append(out_box)
        if need_bmask:
            _attach_bubble_masks(image, need_bmask)
        if valid_out:
            _attach_solo_obbs(valid_out)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(valid_out),
        }
        return results
