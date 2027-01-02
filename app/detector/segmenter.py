"""Glyph segmentation, contrast/opponent/rotated rescues, anti-junk, and SFX fragment guards."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.ctd_mask import letter_mask, probability
from app.detector.geometry_nms import _clip_core
from app.detector.ink_mask import LOCAL_INK_MASK, fills_rectangle
from app.parameters import DETECTOR_MAX_BOX_AREA_RATIO

AUX_MODEL_NAME = "kiuyha-tuned-new5.onnx"
AUX_MODEL_ENV = "MANGA_KIUYHA_AUX_MODEL"
MASKLESS_MIN_SCORE = 0.5
MASKLESS_MIN_PIECES = 3
MASKLESS_PIECE_PX = 20
MASKLESS_PIECE_SHARE = 0.25
MASKLESS_DARK_DROP = 25
MASKLESS_SMALL_BOX_AREA = 15000
MASKLESS_MIN_COVERAGE = 0.02
MASKLESS_MAX_LETTER_FILL = 0.45
OVERVIEW_WHITE_BUBBLE_BRIGHT_L = 215
OVERVIEW_WHITE_BUBBLE_MIN_SHARE = 0.35
OVERVIEW_WHITE_BUBBLE_DARK_L = 50
OVERVIEW_WHITE_BUBBLE_DARK_SHARE = 0.15
OVERVIEW_WHITE_BUBBLE_MIN_WIDTH_SHARE = 0.60
BRAILLE_UI_MIN_CHROMA = 95.0
BRAILLE_UI_MIN_VALUE = 85.0
BRAILLE_UI_MIN_REGION_AREA = 10_000
BRAILLE_UI_MIN_SHARE = 0.025
BRAILLE_UI_CONF = 0.36

def _dark_pieces(image: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < max(20, int(np.median(gray)) - MASKLESS_DARK_DROP)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    cap = MASKLESS_PIECE_SHARE * (x2 - x1) * (y2 - y1)
    return int(((areas >= MASKLESS_PIECE_PX) & (areas <= cap)).sum())



def _bright_pieces(image: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray > min(235, int(np.median(gray)) + MASKLESS_DARK_DROP)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    cap = MASKLESS_PIECE_SHARE * (x2 - x1) * (y2 - y1)
    return int(((areas >= MASKLESS_PIECE_PX) & (areas <= cap)).sum())



def _is_white_bubble_display(image: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 < OVERVIEW_WHITE_BUBBLE_MIN_WIDTH_SHARE * w:
        return False
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bright = float((gray >= OVERVIEW_WHITE_BUBBLE_BRIGHT_L).mean())
    dark = float((gray <= OVERVIEW_WHITE_BUBBLE_DARK_L).mean())
    return bright >= OVERVIEW_WHITE_BUBBLE_MIN_SHARE and dark >= OVERVIEW_WHITE_BUBBLE_DARK_SHARE



def _restore_outline_glyphs(gray, letters, protected, labels, stats, candidates, core):
    """Accept small outlined glyphs when CTD, a text row and surrounding white paper agree."""
    if not np.any(letters):
        return
    heights = stats[np.unique(labels[letters]), cv2.CC_STAT_HEIGHT]
    if heights.size == 0:
        return
    cap = float(np.median(heights))
    if not np.isfinite(cap) or cap < 8:
        return
    left, top, right, bottom = core
    pad = round(cap)
    collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    margin = max(8, round(.26 * cap))
    for cid in candidates:
        x, y, w, h, _ = (int(v) for v in stats[cid])
        if not (.48 * cap <= h <= 1.25 * cap and 3 <= w <= .9 * cap
                and left + 6 <= x and x + w <= right - 6 and top + 6 <= y and y + h <= bottom - 6):
            continue
        row = letters[y:y + h, max(0, x - pad):min(gray.shape[1], x + w + pad)]
        if np.mean(row.any(axis=1)) < .55:
            continue
        bounds = np.s_[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
        comp = labels[bounds] == cid
        values = gray[bounds]
        _, faint = cv2.connectedComponents(((values < 228) & ~letters[bounds]).astype(np.uint8))
        faint_ids = np.unique(faint[comp])
        faint_ids = faint_ids[faint_ids > 0]
        if faint_ids.size == 0:
            continue
        outline = np.isin(faint, faint_ids)
        if outline[0].any() or outline[-1].any() or outline[:, 0].any() or outline[:, -1].any():
            continue
        paper = (cv2.dilate(outline.astype(np.uint8), collar) > 0) & ~outline & ~letters[bounds]
        if np.count_nonzero(paper) < 20 or np.mean(values[paper] >= 228) < .85:
            continue
        letters[bounds] |= comp
        protected[bounds] &= ~comp



def _white_bubble_display_mask(
    image: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Build a border-protected glyph mask for oversized bold brush text inside white spiky bubbles.

    Separates interior bold letter components from thin spiky bubble borders and adjacent panel art
    so jagged speech-bubble outlines and neighboring panel artwork stay intact.
    """
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = box
    pad = 40
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
    crop = image[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    if ch < 32 or cw < 32 or crop.ndim != 3:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Require a predominantly bright outer page margin so large bubbles inside dark/flaming
    # panels fall back to CTD letter_mask instead of losing edge words to dark panel bleed.
    border_px = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float((border_px >= 195).mean()) < 0.65:
        return None
    prob = probability(crop)

    dark = (gray < 140).astype(np.uint8)
    # Morphologically close narrow white letter-outline gaps so outer page margin never leaks inside.
    wall = cv2.morphologyEx(
        (gray < 185).astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    free = (wall == 0).astype(np.uint8)
    _, flabels = cv2.connectedComponents(free, connectivity=4)
    edge_ids = set(
        np.unique(
            np.concatenate([flabels[0, :], flabels[-1, :], flabels[:, 0], flabels[:, -1]])
        ).tolist()
    )
    edge_ids.discard(0)
    outer_margin = np.zeros((ch, cw), bool)
    for eid in edge_ids:
        region = flabels == eid
        if region.sum() >= 0.015 * ch * cw:
            outer_margin |= region
    if not outer_margin.any():
        return None
    near_outer = cv2.dilate(
        outer_margin.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
    ) > 0

    n_c, clabels, cstats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    letter_mask_local = np.zeros((ch, cw), bool)
    protect_local = np.zeros((ch, cw), bool)
    unassigned: list[tuple[int, int]] = []
    outline_candidates = []

    for cid in range(1, n_c):
        cx, cy, bw, bh, area = (int(v) for v in cstats[cid])
        if area < 6:
            continue
        roi = np.s_[cy:cy + bh, cx:cx + bw]
        comp_roi = clabels[roi] == cid
        touches_edge = (cx <= 1) or (cy <= 1) or (cx + bw >= cw - 1) or (cy + bh >= ch - 1)
        ctd_mean = float(prob[roi][comp_roi].mean())
        ctd_high = float((prob[roi][comp_roi] >= 0.45).mean())
        outer_touch = float((comp_roi & near_outer[roi]).sum()) / max(1, area)
        fill = area / max(1.0, bw * bh)

        if touches_edge and area > 2000:
            protect_local[roi] |= comp_roi
            continue
        if (
            fill < 0.28
            and (area >= 400 or max(bw, bh) >= 60 or (ctd_high < 0.10 and ctd_mean < 0.14))
            and (outer_touch >= 0.40 or (outer_touch >= 0.22 and ctd_high < 0.70))
        ):
            protect_local[roi] |= comp_roi
            if ctd_high >= .70:
                outline_candidates.append(cid)
            continue
        in_core = (
            cx + bw > (x1 - cx1) + 4
            and cx < (x2 - cx1) - 4
            and cy + bh > (y1 - cy1) + 4
            and cy < (y2 - cy1) - 4
        )
        if not in_core:
            protect_local[roi] |= comp_roi
            continue
        if ctd_high >= 0.10 or (ctd_mean >= 0.14 and area >= 40):
            letter_mask_local[roi] |= comp_roi
        elif outer_touch >= 0.25 and fill < 0.28:
            protect_local[roi] |= comp_roi
        else:
            unassigned.append((cid, area))

    if not letter_mask_local.any() or not protect_local.any():
        return None

    near_core_letters = cv2.dilate(
        letter_mask_local.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)),
    ) > 0
    for cid, area in unassigned:
        cx, cy, bw, bh, _ = (int(v) for v in cstats[cid])
        roi = np.s_[cy:cy + bh, cx:cx + bw]
        comp_roi = clabels[roi] == cid
        if area < 4000 and (comp_roi & near_core_letters[roi]).any():
            letter_mask_local[roi] |= comp_roi
    if outline_candidates:
        _restore_outline_glyphs(gray, letter_mask_local, protect_local, clabels, cstats,
                                outline_candidates, (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1))

    protect_wall = cv2.dilate(
        protect_local.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    ) > 0
    # Keep the erase authority close to the glyphs.  A wide halo here used to
    # absorb the faint texture and parts of the outline of a large white
    # speech bubble, which then made the whole interior look airbrushed.
    near_letters = cv2.dilate(
        letter_mask_local.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
    ) > 0
    chroma = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    letter_halo = near_letters & ((gray < 248) | (chroma > 5)) & ~protect_wall
    final_local = (
        cv2.dilate(
            (letter_mask_local | letter_halo).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        > 0
    ) & ~protect_wall
    if not final_local.any():
        return None
    return (cx1, cy1, cx2, cy2), final_local.astype(np.uint8) * 255, letter_mask_local



def _resolve_aux_model_path(model_path) -> Path | None:
    """Resolve optional Kiuyha aux model (off by default for ~2x faster single-model detect).

    Set MANGA_KIUYHA_AUX_MODEL=1 (or a specific .onnx filename/path) to opt in.
    """
    override = os.getenv(AUX_MODEL_ENV, "").strip()
    if not override or override.lower() in {"0", "false", "no", "off", "none"}:
        return None
    base = Path(str(model_path))
    if override.lower() in {"1", "true", "yes", "on", "auto"}:
        if base.name == AUX_MODEL_NAME:
            return None
        sibling = base.parent / AUX_MODEL_NAME
        return sibling if sibling.is_file() else None
    candidate = Path(override) if Path(override).is_absolute() else base.parent / override
    return candidate if candidate.is_file() else None



def _has_letter_piece(image: np.ndarray, box: tuple[int, int, int, int], *, allow_wide: bool = False) -> bool:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(ink) > ink.size / 2:
        ink = 255 - ink
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    img_h, img_w = image.shape[:2]
    height, width = ink.shape[:2]
    at_left, at_top = x1 <= 0, y1 <= 0
    at_right, at_bottom = x2 >= img_w, y2 >= img_h
    for x, y, w, h, area in stats[1:]:
        if (
            area >= 12
            and h >= 5
            and (allow_wide or w <= 3 * h)
            and (at_left or x > 0)
            and (at_top or y > 0)
            and (at_right or x + w < width)
            and (at_bottom or y + h < height)
        ):
            return True
    return False



def _stretch(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)



def _mask_coverage(shape: tuple[int, int], boxes: list[BubbleBox]) -> np.ndarray:
    cov = np.zeros(shape, bool)
    for box in boxes:
        if box.mask is not None:
            cov[box.y1:box.y2, box.x1:box.x2] |= box.mask > 0
        elif getattr(box, "letters", None) is not None:
            cov[box.y1:box.y2, box.x1:box.x2] |= box.letters
    return cov



def _word_blobs(
    binary: np.ndarray,
    *,
    max_h: int = 64,
    max_w: int = 280,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    dil = cv2.dilate(binary.astype(np.uint8), np.ones((5, 17), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dil, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if 10 <= h <= max_h and 15 <= w <= max_w and area >= 60:
            out.append(((x, y, x + w, y + h), binary[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == i)))
    return out



def _has_strong_aux_letter_evidence(letters: np.ndarray | None, mask_size: int) -> bool:
    """Require genuine multi-glyph or dense CTD letter seeds on low-confidence aux detections."""
    if letters is None or not np.any(letters) or mask_size <= 0:
        return False
    letter_px = int(np.count_nonzero(letters))
    if letter_px < 48 or letter_px / float(mask_size) < 0.08:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(letters.astype(np.uint8), connectivity=8)
    valid = [row for row in stats[1:] if int(row[cv2.CC_STAT_AREA]) >= 6]
    if len(valid) >= 3 and letter_px >= 120:
        return True
    if len(valid) >= 2 and letter_px >= 64 and letter_px / float(mask_size) >= 0.12:
        return True
    if letter_px >= 2500:
        return True
    return False



def _passes_anti_junk(box: BubbleBox, image: np.ndarray | None = None) -> bool:
    """Reject artwork FPs (tiny specks, solid blobs, low-conf rescued noise, door-stud strips)."""
    score = float(box.confidence)
    letters = getattr(box, "letters", None)
    if letters is None or not np.any(letters):
        return True
    arr = np.asarray(letters, dtype=bool)
    ys, xs = np.nonzero(arr)
    lpx = int(xs.size)
    if lpx == 0:
        return False

    lbw = int(xs.max() - xs.min()) + 1
    lbh = int(ys.max() - ys.min()) + 1
    l_area = max(1, lbw * lbh)
    fill_tight = lpx / float(l_area)

    n, _, stats, _ = cv2.connectedComponentsWithStats(arr.astype(np.uint8), connectivity=8)
    valid_stats = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= 6]
    ncc = len(valid_stats)

    # 3. Tiny single-component speckle inside empty space (keep real single-glyph bubbles on any uniform paper: white, dark, or colored).
    if max(lbw, lbh) <= 44 and min(lbw, lbh) <= 34 and ncc <= 1 and lpx < 460 and score < 0.62:
        uniform_bubble_glyph = False
        if score >= 0.28 and fill_tight < 0.85 and max(lbw, lbh) >= 14 and lpx >= 24 and image is not None:
            crop = image[max(0, box.y1):max(1, box.y2), max(0, box.x1):max(1, box.x2)]
            if crop.size and crop.shape[:2] == arr.shape:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                bg_px = gray[~arr]
                fg_px = gray[arr]
                if (
                    bg_px.size >= 16
                    and fg_px.size >= 8
                    and float(np.std(bg_px)) <= 14.0
                    and abs(float(np.median(fg_px)) - float(np.median(bg_px))) >= 40.0
                ):
                    uniform_bubble_glyph = True
        if not uniform_bubble_glyph:
            return False

    # 4. Large solid filled artwork blob (non-hollow shape like a fist/face misread at low score).
    if score < 0.45 and fill_tight > 0.56 and ncc >= 1 and min(lbw, lbh) >= 64 and max(lbw, lbh) <= 2.2 * min(lbw, lbh):
        ws = valid_stats[:, cv2.CC_STAT_WIDTH]
        hs = valid_stats[:, cv2.CC_STAT_HEIGHT]
        areas = valid_stats[:, cv2.CC_STAT_AREA]
        if float(np.median(areas / np.maximum(1.0, ws * hs))) >= 0.80:
            return False

    # 5. Ultra-low-confidence rescued noise (e.g. stray finger/shading lines at conf < 0.13).
    if getattr(box, "mask_source", "") == LOCAL_INK_MASK and score < 0.13 and lpx < 1000:
        return False

    # 6. Low-confidence horizontal strip of repeating solid round/square ornaments (door studs).
    if score < 0.52 and lbw > 3.2 * lbh and lbh <= 75 and ncc >= 6:
        ws = valid_stats[:, cv2.CC_STAT_WIDTH]
        hs = valid_stats[:, cv2.CC_STAT_HEIGHT]
        areas = valid_stats[:, cv2.CC_STAT_AREA]
        med_aspect = float(np.median(np.maximum(ws, hs) / np.maximum(1.0, np.minimum(ws, hs))))
        med_cfill = float(np.median(areas / np.maximum(1.0, ws * hs)))
        if med_aspect <= 1.35 and med_cfill >= 0.65 and fill_tight < 0.28:
            # Uniform-bubble ellipsis guard (white, dark, or colored; handles high-res dots)
            is_uniform_ellipsis = False
            if image is not None and float(np.median(hs)) <= 22.0:
                crop = image[max(0, box.y1):max(1, box.y2), max(0, box.x1):max(1, box.x2)]
                if crop.size and crop.shape[:2] == arr.shape:
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    bg_px = gray[~arr]
                    fg_px = gray[arr]
                    if (
                        bg_px.size >= 16
                        and fg_px.size >= 8
                        and float(np.std(bg_px)) <= 14.0
                        and abs(float(np.median(fg_px)) - float(np.median(bg_px))) >= 40.0
                    ):
                        is_uniform_ellipsis = True
            if not is_uniform_ellipsis:
                return False

    return True



def _passes_glyph_plausibility(
    image_shape: tuple[int, int],
    rect: tuple[int, int, int, int],
    mask: np.ndarray,
    letters: np.ndarray | None,
    score: float,
    *,
    is_aux: bool = False,
) -> bool:
    """Reject full-panel artwork FPs and boxes with no glyph evidence."""
    del mask, is_aux
    img_h, img_w = image_shape[:2]
    img_area = max(1, img_h * img_w)
    rw = max(1, rect[2] - rect[0])
    rh = max(1, rect[3] - rect[1])
    box_area = rw * rh
    if box_area > DETECTOR_MAX_BOX_AREA_RATIO * img_area and score < 0.75:
        return False
    if letters is None or not np.any(letters):
        return False
    return True



def _chromatic_contrast_probe(crop: np.ndarray) -> np.ndarray | None:
    """Convert isoluminant colored text into dark-on-white BGR using border-relative Lab chroma."""
    if crop.ndim != 3 or crop.shape[2] < 3 or min(crop.shape[:2]) < 12:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[..., 1:3]
    chroma = np.hypot(ab[..., 0] - 128.0, ab[..., 1] - 128.0)
    if float(chroma.mean()) <= 18.0:
        return None
    h, w = crop.shape[:2]
    band = max(2, min(8, min(h, w) // 8))
    border_ab = np.concatenate([
        ab[:band].reshape(-1, 2),
        ab[-band:].reshape(-1, 2),
        ab[:, :band].reshape(-1, 2),
        ab[:, -band:].reshape(-1, 2),
    ])
    bg_ab = np.median(border_ab, axis=0)
    dist = np.linalg.norm(ab - bg_ab, axis=-1)
    if float(np.percentile(dist, 96)) < 16.0:
        return None
    inv_gray = np.clip(255.0 - dist * 4.5, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(inv_gray, cv2.COLOR_GRAY2BGR)



def _enhanced_letter_mask(
    image: np.ndarray,
    core: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Retry CTD letter segmentation on locally contrast-enhanced, inverted, or chroma crops."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = core
    pad = max(64, int(0.45 * max(x2 - x1, y2 - y1)))
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    if crop.size == 0 or min(crop.shape[:2]) < 8 or crop.ndim != 3:
        return None
    local_core = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)
    variants = [_stretch(crop)]
    gray = cv2.cvtColor(crop[local_core[1]:local_core[3], local_core[0]:local_core[2]], cv2.COLOR_BGR2GRAY)
    if gray.size and float(np.median(gray)) < 155.0:
        variants.append(255 - crop)
    chroma_probe = _chromatic_contrast_probe(crop)
    if chroma_probe is not None:
        variants.append(chroma_probe)
    for variant in variants:
        (lx1, ly1, lx2, ly2), mask, letters = letter_mask(variant, local_core, with_letters=True)
        if not mask.size or fills_rectangle(mask):
            continue
        if np.count_nonzero(mask) / mask.size < MASKLESS_MIN_COVERAGE:
            continue
        if letters is None or np.count_nonzero(letters) < 16:
            continue
        rect = (px1 + lx1, py1 + ly1, px1 + lx2, py1 + ly2)
        if _has_letter_piece(image, rect) or np.count_nonzero(letters) >= 48:
            return rect, mask, letters
    return None



def _clamp_to_core(box: BubbleBox, core: tuple[int, int, int, int]) -> BubbleBox:
    """Clamp runaway CTD mask bloat to YOLO core while preserving connected letters crossing core edges."""
    from dataclasses import replace

    cx1, cy1, cx2, cy2 = core
    cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
    h, w = box.y2 - box.y1, box.x2 - box.x1
    if h <= 0 or w <= 0:
        return box

    max_relief = min(64, max(12, int(0.32 * min(cw, ch))))
    halo = 6
    tx1, ty1, tx2, ty2 = cx1 - halo, cy1 - halo, cx2 + halo, cy2 + halo

    letters = getattr(box, "letters", None)
    if letters is not None:
        arr = np.asarray(letters, dtype=bool)
        if arr.shape == (h, w) and arr.any():
            c_r0, c_r1 = max(0, cy1 - box.y1), min(h, cy2 - box.y1)
            c_c0, c_c1 = max(0, cx1 - box.x1), min(w, cx2 - box.x1)
            if c_r1 > c_r0 and c_c1 > c_c0:
                _, labels = cv2.connectedComponents(arr.astype(np.uint8), connectivity=8)
                inside_ids = np.unique(labels[c_r0:c_r1, c_c0:c_c1])
                inside_ids = inside_ids[inside_ids > 0]
                if len(inside_ids):
                    core_connected = np.isin(labels, inside_ids)
                    ys, xs = np.nonzero(core_connected)
                    lx1 = box.x1 + int(xs.min()) - halo
                    ly1 = box.y1 + int(ys.min()) - halo
                    lx2 = box.x1 + int(xs.max()) + 1 + halo
                    ly2 = box.y1 + int(ys.max()) + 1 + halo
                    tx1 = min(tx1, max(cx1 - max_relief, lx1))
                    ty1 = min(ty1, max(cy1 - max_relief, ly1))
                    tx2 = max(tx2, min(cx2 + max_relief, lx2))
                    ty2 = max(ty2, min(cy2 + max_relief, ly2))

    x1, y1 = max(box.x1, tx1), max(box.y1, ty1)
    x2, y2 = min(box.x2, tx2), min(box.y2, ty2)
    if x2 <= x1 or y2 <= y1:
        return box
    if (x1, y1, x2, y2) == (box.x1, box.y1, box.x2, box.y2):
        return box
    ox1, oy1 = x1 - box.x1, y1 - box.y1
    ox2, oy2 = x2 - box.x1, y2 - box.y1
    sliced_mask = (
        np.ascontiguousarray(box.mask[oy1:oy2, ox1:ox2])
        if box.mask is not None and box.mask.shape == (h, w)
        else box.mask
    )
    sliced_letters = (
        np.ascontiguousarray(np.asarray(box.letters)[oy1:oy2, ox1:ox2])
        if box.letters is not None and np.asarray(box.letters).shape == (h, w)
        else box.letters
    )
    return replace(
        box,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        mask=sliced_mask,
        letters=sliced_letters,
        core=_clip_core(box.core, (x1, y1, x2, y2)),
    )



def _opponent_braille_crop(crop: np.ndarray) -> tuple[np.ndarray, float]:
    """Project colored/glowing text onto the inverted locally-weakest BGR channel (black ink on white).
    Returns (braille_bgr, median_bg_chroma).
    """
    h, w = crop.shape[:2]
    dw, dh = max(8, w // 8), max(8, h // 8)
    small = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg_small = cv2.GaussianBlur(small, (11, 11), 0)
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg_chroma = bg_full.max(axis=2) - bg_full.min(axis=2)
    med_chroma = float(np.median(bg_chroma))
    min_idx = np.argmin(bg_full, axis=2)
    weakest = np.where(
        min_idx == 0, crop[:, :, 0],
        np.where(min_idx == 1, crop[:, :, 1], crop[:, :, 2]),
    )
    inv = (255 - weakest).astype(np.uint8)
    return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR), med_chroma



def _build_ui_braille_canvas(image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a blindfolded Braille canvas: pure black (0,0,0) outside smooth high-chroma UI panels,
    and Opponent-Channel inverted ink (255 - weakest_bg_ch) inside those panels.
    Returns (canvas_bgr, ui_mask_bool) or None if no substantial colored UI panels exist.
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    if min(h, w) < 64:
        return None

    dw, dh = max(16, w // 8), max(16, h // 8)
    small = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg_small = cv2.GaussianBlur(small, (11, 11), 0)
    bg_max_s = bg_small.max(axis=2)
    bg_min_s = bg_small.min(axis=2)
    bg_chroma_s = bg_max_s - bg_min_s
    # Fast early exit on B&W / neutral / low-chroma pages (< 1ms!)
    raw_small = (bg_chroma_s >= BRAILLE_UI_MIN_CHROMA) & (bg_max_s >= BRAILLE_UI_MIN_VALUE)
    if float(raw_small.mean()) < 0.015:
        return None

    # Keep only coherent large colored panels (rejects tiny chaotic fire sparks or scattered highlights)
    raw_u8 = cv2.dilate(raw_small.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    scale_area = max(1.0, (w / float(dw)) * (h / float(dh)))
    min_small_area = max(40, int(BRAILLE_UI_MIN_REGION_AREA / scale_area))
    keep_small = np.zeros_like(raw_u8)
    for k in range(1, n_cc):
        if int(stats[k, cv2.CC_STAT_AREA]) >= min_small_area:
            keep_small[labels == k] = 1
    if float(keep_small.mean()) < BRAILLE_UI_MIN_SHARE:
        return None

    ui_mask = cv2.resize(keep_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    min_idx = np.argmin(bg_full, axis=2)
    weakest = np.where(
        min_idx == 0, image[:, :, 0],
        np.where(min_idx == 1, image[:, :, 1], image[:, :, 2]),
    )
    inv = (255 - weakest).astype(np.uint8)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[ui_mask, 0] = inv[ui_mask]
    canvas[ui_mask, 1] = inv[ui_mask]
    canvas[ui_mask, 2] = inv[ui_mask]
    return canvas, ui_mask



def _opponent_letter_mask(
    image: np.ndarray,
    core: tuple[int, int, int, int],
    *,
    try_rotated: bool = False,
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Run CTD letter_mask (and optional +/-90 deg probe) on an Opponent-Channel Braille crop."""
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = core
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    pad = max(64, int(0.5 * max(bw, bh)))
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    if crop.size == 0 or min(crop.shape[:2]) < 16:
        return None
    local_core = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)
    core_crop = crop[local_core[1]:local_core[3], local_core[0]:local_core[2]]
    if core_crop.size == 0:
        return None
    _, core_chroma = _opponent_braille_crop(core_crop)
    if core_chroma < 65.0:
        return None
    braille_crop, _ = _opponent_braille_crop(crop)
    best_px = 0
    best_res: tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None = None

    (lx1, ly1, lx2, ly2), mask, letters = letter_mask(braille_crop, local_core, with_letters=True)
    if mask.size and letters is not None and not fills_rectangle(mask):
        lpx = int(np.count_nonzero(letters))
        if lpx > best_px:
            best_px = lpx
            best_res = ((px1 + lx1, py1 + ly1, px1 + lx2, py1 + ly2), mask, letters)

    if try_rotated or bh > bw * 1.05:
        rot = _rotated_letter_mask(braille_crop, local_core)
        if rot is not None:
            (rx1, ry1, rx2, ry2), rmask, rletters = rot
            if rmask.size and not fills_rectangle(rmask):
                rpx = int(np.count_nonzero(rletters))
                if rpx > best_px:
                    best_px = rpx
                    best_res = ((px1 + rx1, py1 + ry1, px1 + rx2, py1 + ry2), rmask, rletters)

    if best_res is None or best_px < 100:
        return None
    return best_res



def _rotated_letter_mask(
    image: np.ndarray,
    core: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Probe CTD letter_mask at +/-90 deg for tall/rotated text boxes where upright CTD is blind."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = core
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    pad = max(64, int(0.5 * max(bw, bh)))
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    ch, cw = crop.shape[:2]
    if ch < 16 or cw < 16:
        return None
    lx1, ly1, lx2, ly2 = x1 - px1, y1 - py1, x2 - px1, y2 - py1

    best_px = 0
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    rotations = (
        (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE, (ly1, cw - lx2, ly2, cw - lx1)),
        (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, (ch - ly2, lx1, ch - ly1, lx2)),
    )
    for fwd, inv, rcore in rotations:
        if rcore[2] <= rcore[0] or rcore[3] <= rcore[1]:
            continue
        rot_img = cv2.rotate(crop, fwd)
        rrect, rmask, rletters = letter_mask(rot_img, rcore, with_letters=True)
        if not rmask.size or rletters is None or not rletters.any():
            continue
        rh, rw = rot_img.shape[:2]
        full_m = np.zeros((rh, rw), dtype=np.uint8)
        full_l = np.zeros((rh, rw), dtype=np.uint8)
        rx1, ry1, rx2, ry2 = rrect
        full_m[ry1:ry2, rx1:rx2] = (rmask > 0).astype(np.uint8) * 255
        full_l[ry1:ry2, rx1:rx2] = (rletters > 0).astype(np.uint8) * 255
        back_m = cv2.rotate(full_m, inv)
        back_l = cv2.rotate(full_l, inv)
        core_px = int(np.count_nonzero(back_l[ly1:ly2, lx1:lx2]))
        if core_px > best_px:
            best_px = core_px
            best_pair = (back_m, back_l)
            if best_px >= max(160, int(0.18 * bw * bh)):
                break

    # Diagonal (+/-45 deg) fallback for slanted SFX/text when +/-90 deg still misses.
    if (best_pair is None or best_px < 120) and 0.55 <= bh / max(1.0, float(bw)) <= 1.85 and min(bw, bh) >= 36:
        cx_c, cy_c = cw * 0.5, ch * 0.5
        for deg in (-45.0, 45.0):
            mat = cv2.getRotationMatrix2D((cx_c, cy_c), deg, 1.0)
            inv_mat = cv2.getRotationMatrix2D((cx_c, cy_c), -deg, 1.0)
            rot_img = cv2.warpAffine(crop, mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            corners = np.array([[lx1, ly1, 1.0], [lx2, ly1, 1.0], [lx2, ly2, 1.0], [lx1, ly2, 1.0]], dtype=np.float32)
            rc = (mat @ corners.T).T
            rcx1 = max(0, int(np.floor(rc[:, 0].min())))
            rcy1 = max(0, int(np.floor(rc[:, 1].min())))
            rcx2 = min(cw, int(np.ceil(rc[:, 0].max())))
            rcy2 = min(ch, int(np.ceil(rc[:, 1].max())))
            if rcx2 - rcx1 < 12 or rcy2 - rcy1 < 12:
                continue
            rrect, rmask, rletters = letter_mask(rot_img, (rcx1, rcy1, rcx2, rcy2), with_letters=True)
            if not rmask.size or rletters is None or not rletters.any():
                continue
            full_m = np.zeros((ch, cw), dtype=np.uint8)
            full_l = np.zeros((ch, cw), dtype=np.uint8)
            rx1, ry1, rx2, ry2 = rrect
            full_m[ry1:ry2, rx1:rx2] = (rmask > 0).astype(np.uint8) * 255
            full_l[ry1:ry2, rx1:rx2] = (rletters > 0).astype(np.uint8) * 255
            back_m = cv2.warpAffine(full_m, inv_mat, (cw, ch), flags=cv2.INTER_NEAREST)
            back_l = cv2.warpAffine(full_l, inv_mat, (cw, ch), flags=cv2.INTER_NEAREST)
            core_px = int(np.count_nonzero(back_l[ly1:ly2, lx1:lx2]))
            if core_px > best_px:
                best_px = core_px
                best_pair = (back_m, back_l)
                if best_px >= max(160, int(0.18 * bw * bh)):
                    break

    if best_pair is None or best_px < 120:
        return None
    out_m, out_l = best_pair
    # Clip cleanly to core padded by 48px (matching standard letter_mask context).
    mpad = 48
    mx1, my1 = max(0, lx1 - mpad), max(0, ly1 - mpad)
    mx2, my2 = min(cw, lx2 + mpad), min(ch, ly2 + mpad)
    return (px1 + mx1, py1 + my1, px1 + mx2, py1 + my2), out_m[my1:my2, mx1:mx2], out_l[my1:my2, mx1:mx2]



def _core_letter_span(
    letters: np.ndarray | None,
    rect: tuple[int, int, int, int],
    core: tuple[int, int, int, int],
) -> tuple[float, float, float]:
    """Return (core_cov, span_w_ratio, span_h_ratio) of ``letters`` inside ``core``."""
    cx1, cy1, cx2, cy2 = core
    bw, bh = max(1, cx2 - cx1), max(1, cy2 - cy1)
    if letters is None or not getattr(letters, "size", 0):
        return 0.0, 0.0, 0.0
    rx1, ry1, rx2, ry2 = rect
    lh, lw = letters.shape[:2]
    if lw <= 0 or lh <= 0:
        return 0.0, 0.0, 0.0
    ix1, iy1 = max(rx1, cx1), max(ry1, cy1)
    ix2, iy2 = min(rx2, cx2, rx1 + lw), min(ry2, cy2, ry1 + lh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0, 0.0
    sub = letters[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1] > 0
    ys, xs = np.nonzero(sub)
    if not len(xs):
        return 0.0, 0.0, 0.0
    core_cov = float(len(xs)) / float(bw * bh)
    span_w = float(int(xs.max()) - int(xs.min()) + 1) / float(bw)
    span_h = float(int(ys.max()) - int(ys.min()) + 1) / float(bh)
    return core_cov, span_w, span_h



def _is_fragment_letters_mask(
    letters: np.ndarray | None,
    rect: tuple[int, int, int, int],
    core: tuple[int, int, int, int],
) -> bool:
    """True when CTD only caught a small corner fragment of a mid/large box."""
    bw, bh = core[2] - core[0], core[3] - core[1]
    if min(bw, bh) < 40:
        return False
    core_cov, span_w, span_h = _core_letter_span(letters, rect, core)
    if core_cov <= 0.0:
        return True
    return core_cov < 0.05 and (span_w < 0.45 or span_h < 0.45)



def _is_severe_sfx_fragment(
    image: np.ndarray,
    core: tuple[int, int, int, int],
    rect: tuple[int, int, int, int],
    mask: np.ndarray,
    letters: np.ndarray | None,
) -> bool:
    """True when after all mask rescues a large box still has only a tiny corner
    fragment while strong unmasked glyph strokes remain across the core box.

    Deferring here stops LaMa from smearing one corner of a drawn SFX on art
    and leaving source glyphs behind for render-time symptom guards.
    """
    cx1, cy1, cx2, cy2 = core
    bw, bh = cx2 - cx1, cy2 - cy1
    if bw < 80 or bh < 80:
        return False
    core_cov, span_w, span_h = _core_letter_span(letters, rect, core)
    if core_cov >= 0.03 or not (span_w < 0.35 and span_h < 0.35):
        return False
    h_im, w_im = image.shape[:2]
    kx1, ky1 = max(0, cx1), max(0, cy1)
    kx2, ky2 = min(w_im, cx2), min(h_im, cy2)
    if kx2 - kx1 < 40 or ky2 - ky1 < 40:
        return False
    crop = image[ky1:ky2, kx1:kx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    edges = cv2.Canny(gray, 70, 170) > 0
    # Subtract the already-masked region from edge evidence.
    rx1, ry1, rx2, ry2 = rect
    mh, mw = mask.shape[:2]
    covered = np.zeros(gray.shape, dtype=bool)
    ix1, iy1 = max(kx1, rx1), max(ky1, ry1)
    ix2, iy2 = min(kx2, rx2, rx1 + mw), min(ky2, ry2, ry1 + mh)
    if ix2 > ix1 and iy2 > iy1:
        covered[iy1 - ky1:iy2 - ky1, ix1 - kx1:ix2 - kx1] = (
            mask[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1] > 0
        )
    unmasked_edges = edges & ~covered
    edge_ratio = float(np.count_nonzero(unmasked_edges)) / float(max(1, gray.size))
    if edge_ratio < 0.04:
        return False
    # Require unmasked edges to span across the box (drawn lettering, not one thin border).
    ey, ex = np.nonzero(unmasked_edges)
    if not len(ex):
        return False
    e_span_w = float(int(ex.max()) - int(ex.min()) + 1) / float(max(1, gray.shape[1]))
    e_span_h = float(int(ey.max()) - int(ey.min()) + 1) / float(max(1, gray.shape[0]))
    return e_span_w >= 0.50 and e_span_h >= 0.50

