"""Conservative final-artifact checks. Never grant write authority here."""
from __future__ import annotations

import cv2
import numpy as np

from app.inpaint import inpaint_native as _inpaint_rs
from app.mask_store import decode_mask_value
from app.region_policy import geometry_in_preserve_regions

# Retained-ink deviation thresholds (gray levels from the local fill tone).
RAW_INK_DEV_MIN = 40
RETAINED_INK_DEV_MIN = 24
SEED_RETAINED_SHARE_MIN = 0.25
SEED_INK_MIN_PIXELS = 16
# Annulus (ink just outside a truncated box) evidence thresholds.
ANNULUS_SEED_EDGE_BAND_PX = 24  # letters may stop short of the cut (murim3: 15px)
ANNULUS_SEED_MIN_PIXELS = 8
ANNULUS_STRIP_MIN_PX = 24
ANNULUS_STRIP_MAX_PX = 160
ANNULUS_EDGE_BAND_PX = 8
ANNULUS_RETAINED_MIN_PIXELS = 150
ANNULUS_EDGE_MIN_PIXELS = 24
ANNULUS_MIN_COMPONENT_PX = 48  # glyph strokes, not screentone dots
ANNULUS_INK_TONE_TOL = 40  # annulus ink tone must match the seed ink tone
ANNULUS_BG_PERCENTILE = 90.0  # fill-side percentile of the annulus itself


def _clear_preserve_regions(mask: np.ndarray, origin_x: int, origin_y: int,
                            preserve_regions) -> np.ndarray:
    """Clear ``mask`` pixels covered by preserve ink (page coords)."""
    from app.preserve_ink import clear_preserve_from_mask

    return clear_preserve_from_mask(mask, origin_x, origin_y, preserve_regions)


def _retained_deviation_mask(raw_dev: np.ndarray, clean_dev: np.ndarray) -> np.ndarray:
    """Raw ink (far from fill) still ink on the same side in clean.

    Deviations are signed gray-level distances from each image's own
    local fill tone, so a legit fill-tone change is not retained ink.
    """
    return (
        (np.abs(raw_dev) >= RAW_INK_DEV_MIN)
        & (np.abs(clean_dev) >= RETAINED_INK_DEV_MIN)
        & (np.sign(clean_dev) == np.sign(raw_dev))
    )


def retained_source_ink_stats(
    raw: np.ndarray,
    clean: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    preserve_regions=(),
    min_std: float = 12.0,
    bubble_mask: dict | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray, int, int, float] | None:
    """Inspect whether raw foreground letter ink inside `rect` remains uncleaned in `clean`.

    Returns `(clamped_rect, ink_mask, ink_count, retained_count, mean_abs_diff)` or `None`
    when dimensions mismatch or `raw` lacks foreground contrast.
    """
    if raw is None or clean is None or raw.shape != clean.shape or raw.ndim < 3:
        return None
    h, w = raw.shape[:2]
    x1 = max(0, min(w, int(rect[0])))
    y1 = max(0, min(h, int(rect[1])))
    x2 = max(0, min(w, int(rect[2])))
    y2 = max(0, min(h, int(rect[3])))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    before = raw[y1:y2, x1:x2]
    after = clean[y1:y2, x1:x2]
    raw_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    if float(raw_gray.std()) < min_std:
        return None

    from app.render.source_size import _foreground_ink

    interior_crop: np.ndarray | None = None
    if isinstance(bubble_mask, dict) and bubble_mask.get("kind") == "bubble":
        from app.detector.mask_builder import _bubble_interior_masks

        pair = _bubble_interior_masks((h, w), bubble_mask)
        if pair is not None:
            safe_sub = pair[0][y1:y2, x1:x2]
            if int(np.count_nonzero(safe_sub)) >= 64:
                interior_crop = safe_sub
    if interior_crop is not None:
        # Judge ink against the bubble's own fill tone, not inverted outer Otsu.
        raw_bg = float(np.median(raw_gray[interior_crop]))
        fg = interior_crop & (np.abs(raw_gray.astype(np.int16) - raw_bg) >= 24)
    else:
        fg = _foreground_ink(raw_gray) > 0
    if preserve_regions:
        from app.preserve_ink import clear_preserve_from_mask

        clear_preserve_from_mask(fg, x1, y1, preserve_regions)

    rs_stats = _inpaint_rs.cleanup_retained_stats_rs(before, after, fg)
    if rs_stats is not None:
        ink_count, retained_count, mean_diff = rs_stats
        if ink_count <= 0:
            return None
        return (x1, y1, x2, y2), fg, ink_count, retained_count, mean_diff
    ink_count = int(np.count_nonzero(fg))
    if ink_count <= 0:
        return None
    delta = np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2)
    retained_count = int(np.count_nonzero(fg & (delta <= 8)))
    mean_diff = float(np.mean(np.abs(before.astype(np.float32) - after.astype(np.float32))))
    return (x1, y1, x2, y2), fg, ink_count, retained_count, mean_diff


def seed_retained_share(
    raw: np.ndarray,
    clean: np.ndarray,
    rect: tuple[int, int, int, int],
    seed: np.ndarray | None,
) -> float | None:
    """Share of seed ink still deviant in clean with small pixel delta.

    Ink = seed pixels far from the outside-seed fill tone; retained =
    still far on the same side in clean AND barely changed (delta<=48,
    so a repainted panel texture does not count). Academy ch5:
    cleanly erased credits scored <=0.06, half-erased logo smears
    0.16/0.43, uncleaned SFX 0.68-0.95.
    """
    if seed is None or raw is None or clean is None or raw.shape != clean.shape:
        return None
    x1, y1, x2, y2 = (int(v) for v in rect)
    if seed.shape != (y2 - y1, x2 - x1) or x2 <= x1 or y2 <= y1:
        return None
    before, after = raw[y1:y2, x1:x2], clean[y1:y2, x1:x2]
    if before.shape[:2] != seed.shape:
        return None
    raw_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    clean_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    seed_only = seed > 0
    bg_mask = ~seed_only
    if int(np.count_nonzero(bg_mask)) < 16:
        return None
    raw_bg = float(np.median(raw_gray[bg_mask]))
    clean_bg = float(np.median(clean_gray[bg_mask]))
    raw_dev = raw_gray.astype(np.int16) - int(raw_bg)
    clean_dev = clean_gray.astype(np.int16) - int(clean_bg)
    raw_ink = seed_only & (np.abs(raw_dev) >= RAW_INK_DEV_MIN)
    ink_n = int(np.count_nonzero(raw_ink))
    if ink_n < SEED_INK_MIN_PIXELS:
        return None
    delta = np.max(
        np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2)
    retained = (
        raw_ink
        & _retained_deviation_mask(raw_dev, clean_dev)
        & (delta <= 48)
    )
    return float(np.count_nonzero(retained)) / ink_n


def verify_cleanup(page: dict, raw: np.ndarray, clean: np.ndarray, preserve_regions=()) -> set[tuple[int, int, int, int]]:
    """Find retained source strokes without attempting destructive recovery.

    Passing this check does not establish that reconstructed artwork is correct.
    """
    issues = []
    checked = set()
    if raw.shape != clean.shape:
        page.update(residue_checked=False, cleanup_verified=False, needs_review=True)
        return checked
    height, width = raw.shape[:2]
    for box in page.get("boxes") or []:
        # No safe_to_inpaint gate: leftover source text in a deferred /
        # unsafe box was invisible to every net and shipped as leftover EN
        # (2026-12-28 manga audit). Removed, overlap-context and preserved
        # boxes stay excluded; reclean downstream only acts on residue
        # overlapping translated objects, so preserved SFX/art is flagged
        # at most, never repainted by this check.
        if (box.get("removed") or box.get("overlap_context_only")
                or geometry_in_preserve_regions({"preserve_regions": preserve_regions}, box)):
            continue
        x1, y1, x2, y2 = (int(box[k]) for k in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            continue
        raw_letters = box.get("_letters_array")
        seed = raw_letters if isinstance(raw_letters, np.ndarray) else decode_mask_value(box.get("letters_mask"))
        if seed is None:
            raw_mask = box.get("_mask_array")
            seed = raw_mask if isinstance(raw_mask, np.ndarray) else decode_mask_value(box.get("mask"))
        if seed is None or seed.shape != (y2-y1, x2-x1):
            continue
        before, after = raw[y1:y2, x1:x2], clean[y1:y2, x1:x2]
        raw_gray_box = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        raw_std = float(raw_gray_box.std())
        if raw_std < 8.0:
            continue
        seed_only = _clear_preserve_regions(seed > 0, x1, y1, preserve_regions)
        if int(np.count_nonzero(seed_only)) < 8:
            continue
        checked.add((x1, y1, x2, y2))
        delta = np.max(np.abs(before.astype(np.int16) - after.astype(np.int16)), axis=2)
        clean_gray_box = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
        # Background tone from OUTSIDE the seed (bug13): the whole-crop
        # median is polluted by the letter ink itself when the seed covers
        # much of the box, shifting raw_bg toward ink and hiding retained
        # strokes. Clean gets its own outside-seed tone so a legit fill
        # tone change is not read as retained ink.
        bg_mask = _clear_preserve_regions(~seed_only, x1, y1, preserve_regions)
        if int(np.count_nonzero(bg_mask)) >= 16:
            raw_bg = float(np.median(raw_gray_box[bg_mask]))
            clean_bg = float(np.median(clean_gray_box[bg_mask]))
        else:
            raw_bg = clean_bg = float(np.median(raw_gray_box))
        # Polarity-agnostic: ink is seed pixels far from the fill tone;
        # retained ink stays far from it on the same side in clean.
        raw_dev = raw_gray_box.astype(np.int16) - int(raw_bg)
        clean_dev = clean_gray_box.astype(np.int16) - int(clean_bg)
        raw_ink = seed_only & (np.abs(raw_dev) >= RAW_INK_DEV_MIN)
        ink_n = int(np.count_nonzero(raw_ink))
        seed_retained = (
            float(np.count_nonzero(raw_ink & _retained_deviation_mask(raw_dev, clean_dev))) / ink_n
            if ink_n >= SEED_INK_MIN_PIXELS else 0.0
        )
        seed_ink_tone = (
            float(np.median(raw_gray_box[raw_ink])) if ink_n >= SEED_INK_MIN_PIXELS else None
        )
        # Delta branch must also be ink-restricted: the grown letters
        # seed includes bubble-interior background that clean rightly
        # leaves unchanged, so unchanged/seed scored ~0.61 on clean
        # white bubbles and flagged 51/174 Academy ch5 boxes whose
        # ink-restricted retained share was ~0 (2026-12-30 forensic).
        ink_delta_retained = (
            float(np.count_nonzero(raw_ink & (delta <= 8))) / ink_n
            if ink_n >= SEED_INK_MIN_PIXELS else 0.0
        )
        if seed_retained >= SEED_RETAINED_SHARE_MIN or ink_delta_retained >= 0.55:
            issues.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                           "box_id": box.get("id"), "reason": "retained_source_ink",
                           "confidence": box.get("confidence"),
                           "semantic_type": box.get("semantic_type")})
        # Worst-12 trace (murim3 p29, manga p5): the detector box cut
        # through glyphs; ink outside the box was structurally invisible
        # to this verify, which only crops the box rect, so
        # cleanup_verified stayed True over thousands of retained glyph
        # pixels. When the letters seed nears a box edge (not the page
        # edge), measure retained ink in the annulus just outside that
        # edge, aligned with the seed rows/cols. Flag only -- no
        # repaint (residual reclean ablation 2026-12-28 stands).
        # Evidence must come from the letters seed near the cut edge, not
        # the inpaint mask alone: the mask is dilated toward the bubble
        # rim and touches box edges routinely, which flagged clean pages.
        # "Near" (not touching) because murim3 letters stop 15px short of
        # the cut while glyphs continue outside.
        if seed_ink_tone is None:
            continue
        _band_px = ANNULUS_SEED_EDGE_BAND_PX
        # Trigger on seed INK near the edge, not the letters mask itself
        # (Academy ch5: 11/31 outside_box entries had zero seed-ink lines
        # within 8px of the edge; the mask carries background/halo px and
        # a tight box is not evidence a glyph was cut). The 24px band
        # stays: murim3 letters stop 15px short of the cut.
        _near = {
            "right": raw_ink[:, -_band_px:],
            "left": raw_ink[:, :_band_px],
            "bottom": raw_ink[-_band_px:, :],
            "top": raw_ink[:_band_px, :],
        }
        _has_outside = {
            "right": x2 < width, "left": x1 > 0,
            "bottom": y2 < height, "top": y1 > 0,
        }
        for _side, _near_seed in _near.items():
            if int(np.count_nonzero(_near_seed)) < ANNULUS_SEED_MIN_PIXELS \
                    or not _has_outside[_side]:
                continue
            _perp = (y2 - y1) if _side in ("right", "left") else (x2 - x1)
            _strip = int(min(ANNULUS_STRIP_MAX_PX,
                             max(ANNULUS_STRIP_MIN_PX, _perp // 2)))
            if _side == "right":
                _ax1, _ay1, _ax2, _ay2 = x2, y1, min(width, x2 + _strip), y2
                _rows = np.nonzero(_near_seed.any(axis=1))[0]
                _sl = (slice(y1 + int(_rows.min()), y1 + int(_rows.max()) + 1),
                       slice(_ax1, _ax2))
            elif _side == "left":
                _ax1, _ay1, _ax2, _ay2 = max(0, x1 - _strip), y1, x1, y2
                _rows = np.nonzero(_near_seed.any(axis=1))[0]
                _sl = (slice(y1 + int(_rows.min()), y1 + int(_rows.max()) + 1),
                       slice(_ax1, _ax2))
            elif _side == "bottom":
                _ax1, _ay1, _ax2, _ay2 = x1, y2, x2, min(height, y2 + _strip)
                _cols = np.nonzero(_near_seed.any(axis=0))[0]
                _sl = (slice(_ay1, _ay2),
                       slice(x1 + int(_cols.min()), x1 + int(_cols.max()) + 1))
            else:
                _ax1, _ay1, _ax2, _ay2 = x1, max(0, y1 - _strip), x2, y1
                _cols = np.nonzero(_near_seed.any(axis=0))[0]
                _sl = (slice(_ay1, _ay2),
                       slice(x1 + int(_cols.min()), x1 + int(_cols.max()) + 1))
            if _ax2 <= _ax1 or _ay2 <= _ay1:
                continue
            _raw_gray_out = cv2.cvtColor(raw[_sl], cv2.COLOR_BGR2GRAY)
            _clean_gray_out = cv2.cvtColor(clean[_sl], cv2.COLOR_BGR2GRAY)
            # Compare raw vs clean WITHIN the annulus, against the
            # annulus's own fill tone -- not the inside-box fill. A white
            # bubble on gray/screentone art otherwise reads the whole
            # outside background as retained ink (deviation from white)
            # and blocks export on a clean page. The fill-side percentile
            # of the full strip (not just the glyph band) estimates that
            # tone even when the crossing glyph fills the band.
            _full = (slice(_ay1, _ay2), slice(_ax1, _ax2))
            _pct = (ANNULUS_BG_PERCENTILE if seed_ink_tone < raw_bg
                    else 100.0 - ANNULUS_BG_PERCENTILE)
            _ann_raw_bg = float(np.percentile(
                cv2.cvtColor(raw[_full], cv2.COLOR_BGR2GRAY), _pct))
            _ann_clean_bg = float(np.percentile(
                cv2.cvtColor(clean[_full], cv2.COLOR_BGR2GRAY), _pct))
            _raw_dev = _raw_gray_out.astype(np.int16) - int(round(_ann_raw_bg))
            _clean_dev = _clean_gray_out.astype(np.int16) - int(round(_ann_clean_bg))
            # Continuation glyphs share the seed ink tone; screentone
            # dots / gray art at a different tone are background texture
            # that raw-vs-clean identity alone cannot tell from ink.
            _tone_match = (
                np.abs(_raw_gray_out.astype(np.int16)
                       - int(round(seed_ink_tone))) <= ANNULUS_INK_TONE_TOL
            )
            _retained_mask = _retained_deviation_mask(_raw_dev, _clean_dev) & _tone_match
            _clear_preserve_regions(
                _retained_mask, _sl[1].start, _sl[0].start, preserve_regions)
            # Continuation ink forms stroke-sized components touching the
            # cut edge; a wide annulus otherwise flags neighbouring
            # columns/art (manga p5 left strip) and screentone lattices
            # whose dots are small disconnected components.
            _edge = np.zeros_like(_retained_mask)
            if _side == "right":
                _edge[:, :ANNULUS_EDGE_BAND_PX] = True
            elif _side == "left":
                _edge[:, -ANNULUS_EDGE_BAND_PX:] = True
            elif _side == "bottom":
                _edge[:ANNULUS_EDGE_BAND_PX, :] = True
            else:
                _edge[-ANNULUS_EDGE_BAND_PX:, :] = True
            _n, _labels, _stats, _ = cv2.connectedComponentsWithStats(
                _retained_mask.astype(np.uint8), connectivity=8)
            _keep = np.zeros_like(_retained_mask)
            for _cid in range(1, _n):
                if int(_stats[_cid, cv2.CC_STAT_AREA]) < ANNULUS_MIN_COMPONENT_PX:
                    continue
                _comp = _labels == _cid
                if np.any(_comp & _edge):
                    _keep |= _comp
            _retained_out = int(np.count_nonzero(_keep))
            _edge_px = int(np.count_nonzero(_keep & _edge))
            # Academy ch5 triage (31 entries, 0 real cut glyphs): the
            # annulus measured art/rim/neighbour text outside the box.
            # (1) Verified bubble: a cut glyph still inside the bubble
            #     keeps its continuation inside the interior; all 19
            #     bubble-kind ch5 entries had interior share 0.000.
            _bm = box.get("bubble_mask")
            if isinstance(_bm, dict) and _bm.get("kind") == "bubble":
                from app.detector.mask_builder import _bubble_interior_masks

                _pair = _bubble_interior_masks((height, width), _bm)
                if _pair is not None:
                    _keep &= _pair[1][_sl]
            # (2) Ink inside another box's rect is that box's business,
            #     not this box's continuation (ch5 p072: keep inside the
            #     neighbour box above).
            for _other in page.get("boxes") or []:
                if (
                    _other is box
                    or _other.get("id") == box.get("id")
                    or _other.get("removed")
                ):
                    continue
                _ix1 = max(_sl[1].start, int(_other.get("x1", 0)))
                _iy1 = max(_sl[0].start, int(_other.get("y1", 0)))
                _ix2 = min(_sl[1].stop, int(_other.get("x2", 0)))
                _iy2 = min(_sl[0].stop, int(_other.get("y2", 0)))
                if _ix2 > _ix1 and _iy2 > _iy1:
                    _keep[_iy1 - _sl[0].start:_iy2 - _sl[0].start,
                          _ix1 - _sl[1].start:_ix2 - _sl[1].start] = False
            _retained_out = int(np.count_nonzero(_keep))
            _edge_px = int(np.count_nonzero(_keep & _edge))
            # (3) Continuity across the cut: most edge lines of the
            #     outside ink must line up with seed-ink lines inside the
            #     same _band_px (24px) strip that triggered the annulus
            #     (murim3 letters stop 15px short of the cut).
            if _side in ("right", "left"):
                _seed_edge = raw_ink[:, -_band_px:] if _side == "right" else raw_ink[:, :_band_px]
                _seed_lines = set(np.nonzero(_seed_edge.any(axis=1))[0].tolist())
                _keep_lines = set(
                    (np.nonzero((_keep & _edge).any(axis=1))[0]
                     + _sl[0].start - y1).tolist())
            else:
                _seed_edge = raw_ink[-_band_px:, :] if _side == "bottom" else raw_ink[:_band_px, :]
                _seed_lines = set(np.nonzero(_seed_edge.any(axis=0))[0].tolist())
                _keep_lines = set(
                    (np.nonzero((_keep & _edge).any(axis=0))[0]
                     + _sl[1].start - x1).tolist())
            if not _keep_lines or (
                    len(_seed_lines & _keep_lines) < 0.5 * len(_keep_lines)):
                continue
            if (_retained_out >= ANNULUS_RETAINED_MIN_PIXELS
                    and _edge_px >= ANNULUS_EDGE_MIN_PIXELS):
                issues.append({
                    "x1": _ax1, "y1": _ay1, "x2": _ax2, "y2": _ay2,
                    "box_id": box.get("id"),
                    "reason": "retained_source_ink_outside_box",
                    "retained_pixels": _retained_out,
                    "edge": _side,
                    "confidence": box.get("confidence"),
                    "semantic_type": box.get("semantic_type"),
                })
    page["residue_regions"] = issues
    page["residue_checked"] = True
    page["cleanup_verified"] = not issues and not page.get("detection_issues")
    page["needs_review"] = bool(page.get("needs_review") or issues)
    return checked
