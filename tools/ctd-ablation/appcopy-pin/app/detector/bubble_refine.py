"""Local CV geometry refinements for Kiuyha detector boxes (0 AI tokens).

Fixes two concrete detector failure modes observed on real webtoon chapters:
  1. Bubble-merged-with-outside-SFX (`trim_bubble_merged_with_outside_sfx`):
     When `text_segmenter` merges black dialogue text inside a white speech bubble
     with large colored Korean/Japanese SFX artwork in an adjacent panel (e.g. red
     SFX on character hair or blue SFX beside a small spiky bubble), shrinking the
     box back to the white-bubble text cluster keeps the SFX art untouched and
     centers rendered text squarely inside the white bubble.
  2. Chibi/art-interrupted white bubble (`expand_truncated_white_bubble`):
     When a character head/hand cuts across the top outline of a white speech bubble,
     balloon verification skips it and `text_segmenter` can catch only the middle
     lines of dialogue, leaving outer English lines un-erased. Flood-filling the
     bounded white interior around the box recovers every enclosed black text line
     before LaMa inpainting runs.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from app.detector.boxes import BubbleBox


def _is_white_interior(bgr: np.ndarray, *, min_luma: int = 218, max_sat: int = 28) -> np.ndarray:
    c_min = bgr.min(axis=2)
    c_max = bgr.max(axis=2)
    return (c_min >= min_luma) & ((c_max - c_min) <= max_sat)


def _is_dark_ink(bgr: np.ndarray, *, max_luma: int = 105, max_sat: int = 45) -> np.ndarray:
    c_min = bgr.min(axis=2)
    c_max = bgr.max(axis=2)
    return (c_max <= max_luma) & ((c_max - c_min) <= max_sat)


def _is_display_ink(bgr: np.ndarray) -> np.ndarray:
    """Letter ink inside a light bubble: dark neutral strokes OR saturated display strokes.

    Wudang ch1 001_70: red-gradient display letters (black cap, red body, white halo)
    on a white bubble. The dark-only ink test sees just the black caps, so the letter
    cluster collapses to a 48px strip and the bubble's other line survives as ghost.
    Saturated pixels (chroma >= 55) that are not near-white count as ink here; the
    white halo outline stays excluded. Callers always intersect with the eroded
    bubble interior, so saturated artwork outside the bubble cannot leak in.
    """
    c_min = bgr.min(axis=2).astype(np.int16)
    c_max = bgr.max(axis=2).astype(np.int16)
    chroma = c_max - c_min
    dark = (c_max <= 115) & (chroma <= 50)
    saturated = (chroma >= 55) & (c_min <= 215)
    return dark | saturated


def _fill_external_contours(binary_u8: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary_u8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled


def _enclosed_letter_boxes(
    dark_u8: np.ndarray,
    eroded_interior: np.ndarray,
    *,
    min_area: int = 10,
    max_area: int = 3500,
    min_h: int = 7,
    max_h: int = 85,
) -> list[tuple[int, int, int, int]]:
    """Return bboxes (x, y, w, h) of dark-ink letter components fully inside eroded_interior."""
    inside = (dark_u8 > 0) & (eroded_interior > 0)
    if not np.any(inside):
        return []
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8), connectivity=8)
    # Also exclude any component touching the outside of eroded_interior (bubble outline leaks).
    outline_touch = (dark_u8 > 0) & (eroded_interior == 0)
    if np.any(outline_touch):
        dil_outline = cv2.dilate(outline_touch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        bad_labels = set(np.unique(labels[dil_outline]).tolist()) - {0}
    else:
        bad_labels = set()

    letters: list[tuple[int, int, int, int]] = []
    for lid in range(1, n_labels):
        if lid in bad_labels:
            continue
        x, y, w, h, area = (int(stats[lid, i]) for i in range(5))
        if area < min_area or area > max_area:
            continue
        if h < min_h or h > max_h or w > 120:
            continue
        letters.append((x, y, w, h))
    return letters


def trim_bubble_merged_with_outside_sfx(image: np.ndarray, box: BubbleBox) -> BubbleBox:
    """Trim an oversized box that merged white-bubble text with colored/dark outside SFX."""
    if getattr(box, "bubble_mask", None) is not None:
        return box
    h_im, w_im = image.shape[:2]
    x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
    x2, y2 = min(w_im, int(box.x2)), min(h_im, int(box.y2))
    bw, bh = x2 - x1, y2 - y1
    if max(bw, bh) < 320 or (bw * bh) < 95_000:
        return box

    crop = image[y1:y2, x1:x2]
    white = _is_white_interior(crop, min_luma=224, max_sat=25)
    white_share = float(white.mean())
    # Must be mixed: contains a white bubble AND substantial non-white panel/SFX art.
    if white_share < 0.06 or white_share > 0.62:
        return box

    dark = _is_display_ink(crop)
    # Fuse white fragments split by letter halos before component analysis:
    # display letters with white outlines shatter the bubble interior into
    # small white islands, and per-island letter clusters then cover only one
    # text line (Wudang 001_70 trim kept line 2, dropped line 1).
    white = cv2.morphologyEx(
        white.astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    ) > 0
    n_w, w_labels, w_stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=4)

    candidate_letters: list[tuple[int, int, int, int]] = []
    candidate_white_area = 0
    for wid in range(1, n_w):
        area = int(w_stats[wid, cv2.CC_STAT_AREA])
        if area < 2_500:
            continue
        comp = (w_labels == wid).astype(np.uint8)
        filled = _fill_external_contours(comp)
        eroded = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        letters = _enclosed_letter_boxes(dark.astype(np.uint8), eroded)
        if len(letters) >= 3:
            candidate_letters.extend(letters)
            candidate_white_area += int(filled.sum())

    if len(candidate_letters) < 3:
        return box
    # Coverage guard: the candidate cluster must account for most letter ink
    # enclosed in white regions of the crop. A one-line cluster inside a
    # multi-line narration box is a partial view, not a bubble+SFX merge;
    # trimming to it would amputate the other lines (Wudang 001_09/001_10).
    union_filled = np.zeros_like(white, dtype=np.uint8)
    for wid in range(1, n_w):
        if int(w_stats[wid, cv2.CC_STAT_AREA]) >= 400:
            union_filled = np.maximum(
                union_filled, _fill_external_contours((w_labels == wid).astype(np.uint8)))
    eroded_union = cv2.erode(union_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    ink_in_white = dark & (eroded_union > 0)
    total_ink = int(np.count_nonzero(ink_in_white))
    if total_ink >= 200:
        cand_mask = np.zeros_like(white, dtype=np.uint8)
        for lx, ly, lw, lh in candidate_letters:
            cand_mask[ly:ly + lh, lx:lx + lw] = 1
        cand_mask = cv2.dilate(cand_mask, np.ones((5, 5), np.uint8)) > 0
        covered = int(np.count_nonzero(ink_in_white & cand_mask))
        if covered < 0.55 * total_ink:
            return box
    # Only trim when the white-bubble portion is clearly smaller than the bloated merged box.
    if candidate_white_area > 0.58 * (bw * bh):
        return box

    lx1 = min(l[0] for l in candidate_letters)
    ly1 = min(l[1] for l in candidate_letters)
    lx2 = max(l[0] + l[2] for l in candidate_letters)
    ly2 = max(l[1] + l[3] for l in candidate_letters)
    pad = 10
    nx1 = max(x1, x1 + lx1 - pad)
    ny1 = max(y1, y1 + ly1 - pad)
    nx2 = min(x2, x1 + lx2 + pad)
    ny2 = min(y2, y1 + ly2 + pad)
    new_area = (nx2 - nx1) * (ny2 - ny1)
    if new_area <= 0 or new_area >= 0.55 * (bw * bh):
        return box

    sub_dark = _is_display_ink(image[ny1:ny2, nx1:nx2]).astype(np.uint8)
    new_mask = cv2.dilate(sub_dark * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if not np.any(new_mask):
        return box

    return replace(
        box,
        x1=nx1,
        y1=ny1,
        x2=nx2,
        y2=ny2,
        mask=new_mask,
        letters=(sub_dark > 0),
        core=None,
        bubble_mask=None,
        mask_source="bubble_trim_sfx",
    )


def expand_truncated_white_bubble(
    image: np.ndarray,
    box: BubbleBox,
    *,
    other_boxes: list[BubbleBox] | None = None,
) -> BubbleBox:
    """Expand a truncated black-on-white box to include all letters in its enclosed white bubble."""
    if getattr(box, "bubble_mask", None) is not None:
        return box
    h_im, w_im = image.shape[:2]
    x1, y1 = max(0, int(box.x1)), max(0, int(box.y1))
    x2, y2 = min(w_im, int(box.x2)), min(h_im, int(box.y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 24 or bh < 20 or bw > 460 or bh > 360:
        return box

    box_crop = image[y1:y2, x1:x2]
    if float(_is_white_interior(box_crop).mean()) < 0.28:
        return box

    pad = 260
    wx1, wy1 = max(0, x1 - pad), max(0, y1 - pad)
    wx2, wy2 = min(w_im, x2 + pad), min(h_im, y2 + pad)
    win = image[wy1:wy2, wx1:wx2]
    wh, ww = win.shape[:2]
    white = _is_white_interior(win, min_luma=218, max_sat=28).astype(np.uint8)
    white = cv2.morphologyEx(
        white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    n_w, w_labels, w_stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)

    # Find the dominant white component overlapping the original box.
    bx1, by1, bx2, by2 = x1 - wx1, y1 - wy1, x2 - wx1, y2 - wy1
    sub_labels = w_labels[by1:by2, bx1:bx2]
    vals, counts = np.unique(sub_labels[sub_labels > 0], return_counts=True)
    if vals.size == 0:
        return box
    best_wid = int(vals[int(np.argmax(counts))])
    cx, cy, cw, ch, carea = (int(w_stats[best_wid, i]) for i in range(5))

    # Guard against leaking into open page background margins.
    touches_edges = int(cx <= 1) + int(cy <= 1) + int(cx + cw >= ww - 1) + int(cy + ch >= wh - 1)
    if touches_edges >= 2 or cw > 620 or ch > 620 or carea > 240_000:
        return box

    comp = (w_labels == best_wid).astype(np.uint8)
    filled = _fill_external_contours(comp)
    eroded = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    dark = _is_display_ink(win).astype(np.uint8)
    letters = _enclosed_letter_boxes(dark, eroded)
    # Never steal letters that already belong to another detected box (e.g. second lobe of a double bubble).
    if other_boxes and letters:
        filtered_letters = []
        for lx, ly, lw, lh in letters:
            cx_g = wx1 + lx + lw * 0.5
            cy_g = wy1 + ly + lh * 0.5
            if any(
                (ob.x1 - 4) <= cx_g <= (ob.x2 + 4) and (ob.y1 - 4) <= cy_g <= (ob.y2 + 4)
                for ob in other_boxes
            ):
                continue
            filtered_letters.append((lx, ly, lw, lh))
        letters = filtered_letters
    if len(letters) < 4:
        return box
    # Height consistency: letters recovered outside the original box must match
    # the in-box letter height; SFX strokes swept in by the white flood are
    # far taller and must not drag the box over artwork (Wudang 001_52).
    in_box_heights = [lh for lx, ly, lw, lh in letters
                      if bx1 - 4 <= lx + lw / 2 <= bx2 + 4 and by1 - 4 <= ly + lh / 2 <= by2 + 4]
    if in_box_heights:
        med_h = float(np.median(in_box_heights))
        letters = [l for l in letters if 0.45 * med_h <= l[3] <= 1.9 * med_h]
        if len(letters) < 4:
            return box

    lx1 = min(l[0] for l in letters)
    ly1 = min(l[1] for l in letters)
    lx2 = max(l[0] + l[2] for l in letters)
    ly2 = max(l[1] + l[3] for l in letters)
    # Must enclose/overlap the original box and actually expand it meaningfully.
    if lx2 <= bx1 or lx1 >= bx2 or ly2 <= by1 or ly1 >= by2:
        return box
    ex1 = min(x1, wx1 + lx1 - 8)
    ey1 = min(y1, wy1 + ly1 - 8)
    ex2 = max(x2, wx1 + lx2 + 8)
    ey2 = max(y2, wy1 + ly2 + 8)
    ex1, ey1 = max(0, ex1), max(0, ey1)
    ex2, ey2 = min(w_im, ex2), min(h_im, ey2)
    # Keep the expanded box inside the analysis window so mask slices stay valid
    # (letters near the window edge otherwise push ey1 below wy1 -> empty slice).
    ex1, ey1 = max(wx1, ex1), max(wy1, ey1)
    ex2, ey2 = min(wx2, ex2), min(wy2, ey2)
    if ex2 <= ex1 or ey2 <= ey1:
        return box

    if other_boxes:
        for ob in other_boxes:
            ix1, iy1 = max(ex1, int(ob.x1)), max(ey1, int(ob.y1))
            ix2, iy2 = min(ex2, int(ob.x2)), min(ey2, int(ob.y2))
            if ix2 > ix1 and iy2 > iy1:
                ob_area = max(1, (int(ob.x2) - int(ob.x1)) * (int(ob.y2) - int(ob.y1)))
                if ((ix2 - ix1) * (iy2 - iy1)) / ob_area >= 0.20:
                    return box

    if (ex2 - ex1) * (ey2 - ey1) > 3.5 * bw * bh:
        return box
    if (ex2 - ex1) <= bw + 12 and (ey2 - ey1) <= bh + 12:
        return box
    if (ex2 - ex1) > 580 or (ey2 - ey1) > 520:
        return box

    # Build clean mask covering all enclosed dark ink letters inside the expanded white bubble!
    sub_eroded = eroded[ey1 - wy1 : ey2 - wy1, ex1 - wx1 : ex2 - wx1]
    sub_dark = dark[ey1 - wy1 : ey2 - wy1, ex1 - wx1 : ex2 - wx1]
    ink_in_bubble = ((sub_dark > 0) & (sub_eroded > 0)).astype(np.uint8) * 255
    new_mask = cv2.dilate(ink_in_bubble, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if not np.any(new_mask):
        return box

    return replace(
        box,
        x1=ex1,
        y1=ey1,
        x2=ex2,
        y2=ey2,
        mask=new_mask,
        letters=(ink_in_bubble > 0),
        core=None,
        bubble_mask=None,
        mask_source="bubble_expand_ink",
    )


def _strip_is_bubble_interior(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    """True when the gap strip between two boxes is bubble interior (no border crossing)."""
    if x2 <= x1 or y2 <= y1:
        return True
    strip = image[y1:y2, x1:x2]
    if strip.size == 0:
        return True
    white = _is_white_interior(strip, min_luma=205, max_sat=40)
    return float(white.mean()) >= 0.82


def _merge_two_boxes(a: BubbleBox, b: BubbleBox) -> BubbleBox:
    x1, y1 = min(a.x1, b.x1), min(a.y1, b.y1)
    x2, y2 = max(a.x2, b.x2), max(a.y2, b.y2)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    letters = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for src in (a, b):
        if src.mask is not None and src.mask.shape == (src.y2 - src.y1, src.x2 - src.x1):
            sub = mask[src.y1 - y1:src.y2 - y1, src.x1 - x1:src.x2 - x1]
            np.maximum(sub, src.mask, out=sub)
        if src.letters is not None and src.letters.shape == (src.y2 - src.y1, src.x2 - src.x1):
            letters[src.y1 - y1:src.y2 - y1, src.x1 - x1:src.x2 - x1] |= src.letters > 0
    source = a.mask_source
    if "border_protected_display" in (a.mask_source, b.mask_source):
        source = "border_protected_display"
    return replace(
        a,
        x1=x1, y1=y1, x2=x2, y2=y2,
        confidence=max(a.confidence, b.confidence),
        mask=mask if np.any(mask) else a.mask,
        letters=letters if np.any(letters) else a.letters,
        core=None,
        bubble_mask=None,
        mask_source=source,
    )


def _letter_height(box: BubbleBox) -> float | None:
    ink = None
    if box.letters is not None and np.any(box.letters):
        ink = box.letters > 0
    elif box.mask is not None and np.any(box.mask):
        ink = box.mask > 0
    if ink is None:
        return None
    comps = _punctuation_components(ink)
    if not comps:
        return None
    heights = [c[3] for c in comps if c[4] >= 20]
    return float(np.median(heights)) if heights else None


def merge_same_bubble_boxes(image: np.ndarray, boxes: list[BubbleBox]) -> list[BubbleBox]:
    """Merge boxes split inside one bubble (Wudang 001_11: RIGHT | NOW?! at a shared edge).

    A split at a word gap leaves two boxes with near-identical y-span and a white
    interior strip between them; OCR then reads each half separately and the
    translation breaks. Merge when the boxes align on one axis, the gap is small
    relative to line height, and the gap strip is bubble interior (a bubble border
    or artwork in the strip blocks the merge, so sibling lobes stay separate).
    """
    if len(boxes) < 2:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            if changed:
                break
            for j in range(i + 1, len(merged)):
                a, b = merged[i], merged[j]
                if getattr(a, "bubble_mask", None) is not None or getattr(b, "bubble_mask", None) is not None:
                    continue
                ah, bh = a.y2 - a.y1, b.y2 - b.y1
                aw, bw = a.x2 - a.x1, b.x2 - b.x1
                if min(ah, bh) < 18 or min(aw, bw) < 18:
                    continue
                ha, hb = _letter_height(a), _letter_height(b)
                if ha and hb and not (0.55 <= ha / hb <= 1.8):
                    continue
                y_ov = min(a.y2, b.y2) - max(a.y1, b.y1)
                x_ov = min(a.x2, b.x2) - max(a.x1, b.x1)
                pair = None
                if y_ov >= 0.65 * min(ah, bh):
                    gap = max(b.x1 - a.x2, a.x1 - b.x2)
                    if gap <= max(30, int(0.6 * min(ah, bh))):
                        gx1, gx2 = (a.x2, b.x1) if a.x2 <= b.x1 else (b.x2, a.x1)
                        gy1, gy2 = max(a.y1, b.y1), min(a.y2, b.y2)
                        if _strip_is_bubble_interior(image, gx1, gy1, gx2, gy2):
                            pair = (i, j)
                if pair is None and x_ov >= 0.5 * min(aw, bw):
                    gap = max(b.y1 - a.y2, a.y1 - b.y2)
                    if gap <= max(24, int(0.55 * min(ah, bh))):
                        gy1, gy2 = (a.y2, b.y1) if a.y2 <= b.y1 else (b.y2, a.y1)
                        gx1, gx2 = max(a.x1, b.x1), min(a.x2, b.x2)
                        if _strip_is_bubble_interior(image, gx1, gy1, gx2, gy2):
                            pair = (i, j)
                if pair is not None:
                    keep = _merge_two_boxes(merged[pair[0]], merged[pair[1]])
                    merged = [m for k, m in enumerate(merged) if k not in pair] + [keep]
                    changed = True
                    break
    return merged


def _punctuation_components(ink: np.ndarray) -> list[tuple[int, int, int, int, int]] | None:
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    comps = []
    for lid in range(1, n):
        x, y, w, h, area = (int(stats[lid, k]) for k in range(5))
        if area >= 5:
            comps.append((x, y, w, h, area))
    return comps or None


def _bang_pinch(ink: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """Bang profile: wide bar, narrower bridge, dot block at the bottom.

    The letters mask often bridges bar and dot, so the bridge is a waist in
    the row-width profile rather than an empty row. A plain "I" keeps a
    near-constant profile and fails the waist test.
    """
    sub = ink[y:y + h, x:x + w]
    if sub.size == 0 or h < 24:
        return False
    widths = sub.sum(axis=1).astype(float)
    top = float(widths[:int(0.4 * h)].max())
    bridge = float(widths[int(0.55 * h):int(0.9 * h)].min())
    dot = float(widths[int(0.88 * h):].max())
    if top < 0.45 * w or dot < 0.35 * w:
        return False
    return bridge <= 0.8 * min(top, dot)


def _dots_on_baseline(dots: list[tuple[int, int, int, int, int]]) -> bool:
    if len(dots) <= 1:
        return True
    bases = np.array([d[1] + d[3] for d in dots], dtype=float)
    med = float(np.median(bases))
    on = [d for d, b in zip(dots, bases) if abs(b - med) <= 14]
    if len(on) < max(2, int(np.ceil(0.7 * len(dots)))):
        return False
    med_area = float(np.median([d[4] for d in on]))
    return all(d[4] <= 1.8 * med_area for d in dots if d not in on)


def is_punctuation_only_ink(ink: np.ndarray, box_w: int, box_h: int) -> bool:
    """True when every ink component is punctuation geometry (dots / ! / ? / …).

    Conservative by construction: a bang bar must pair with its dot (a lone "I"
    or "l" never qualifies), dots must share a baseline, and any component too
    wide for punctuation rejects the box. Punctuation-only bubbles keep their
    original art: no clean, no translation (user rule for punctuation singles).
    """
    if ink is None or not np.any(ink):
        return False
    comps = _punctuation_components(ink)
    if not comps or len(comps) > 14:
        return False
    ink_area = sum(c[4] for c in comps)
    if ink_area > 0.45 * max(1, box_w * box_h):
        return False
    dots: list[tuple[int, int, int, int, int]] = []
    bars: list[tuple[int, int, int, int, int]] = []
    hooks: list[tuple[int, int, int, int, int]] = []
    bangs: list[tuple[int, int, int, int, int]] = []
    for x, y, w, h, area in comps:
        fill = area / max(1, w * h)
        if h > 170:
            return False
        if w <= 30 and h <= 30 and 0.45 <= w / max(1, h) <= 2.2 and fill >= 0.40:
            dots.append((x, y, w, h, area))
        elif h >= 2.0 * w and w <= 22 and fill >= 0.45:
            bars.append((x, y, w, h, area))
        elif h >= 2.2 * w and w <= 62 and fill <= 0.62 and _bang_pinch(ink, x, y, w, h):
            # Bar+dot merged into one component by the letters mask (Wudang
            # 001_86 "!!"): tall, tapered, with a pinched row above the dot.
            bangs.append((x, y, w, h, area))
        elif h >= 2.2 * w and w <= 62 and fill <= 0.62:
            # Solid display bang (no pinch): accepted only as a twin below.
            bangs.append((x, y, w, h, area))
        elif h >= 1.25 * w and w <= 36 and fill <= 0.55:
            hooks.append((x, y, w, h, area))
        else:
            return False
    # Every bar/hook needs a dot below it at the same x-center (the "!" / "?" dot).
    used_dots: set[int] = set()
    for x, y, w, h, _a in bars + hooks:
        cx = x + w / 2.0
        match = None
        for di, (dx, dy, dw, dh, _da) in enumerate(dots):
            if di in used_dots:
                continue
            if abs((dx + dw / 2.0) - cx) <= max(8.0, 0.6 * w) and y + h - 4 <= dy <= y + h + 26:
                match = di
                break
        if match is None:
            return False
        used_dots.add(match)
    free_dots = [d for di, d in enumerate(dots) if di not in used_dots]
    if bangs and not bars and not hooks:
        # Solid bangs need twin evidence: at least two, near-identical height,
        # unless a single one carries the pinch signature.
        pinched = [b for b in bangs if _bang_pinch(ink, b[0], b[1], b[2], b[3])]
        if len(bangs) == 1 and not pinched:
            return False
        if len(bangs) >= 2:
            hs = [b[3] for b in bangs]
            if max(hs) > 1.25 * min(hs):
                return False
    if bars or hooks or bangs:
        return _dots_on_baseline(free_dots) if free_dots else True
    # Dots only: ellipsis / silence bubbles share one baseline; their ink is
    # sparse, unlike display bangs which fill their box.
    if ink_area > 0.14 * max(1, box_w * box_h):
        return False
    return _dots_on_baseline(free_dots)


def mark_punctuation_only_boxes(image: np.ndarray, boxes: list[BubbleBox]) -> list[BubbleBox]:
    """Defer punctuation-only boxes so clean/OCR/render all skip them, art untouched."""
    out: list[BubbleBox] = []
    for box in boxes:
        bw, bh = box.x2 - box.x1, box.y2 - box.y1
        ink = None
        if box.letters is not None and box.letters.shape == (bh, bw) and np.any(box.letters):
            ink = box.letters > 0
        elif box.mask is not None and box.mask.shape == (bh, bw):
            crop = image[max(0, box.y1):box.y2, max(0, box.x1):box.x2]
            if crop.shape[:2] == (bh, bw):
                ink = _is_display_ink(crop) & (box.mask > 0)
        if ink is not None and is_punctuation_only_ink(ink, bw, bh):
            out.append(replace(
                box,
                safe_to_inpaint=False,
                ocr_eligible=False,
                deferred_reason="punctuation_only",
            ))
        else:
            out.append(box)
    return out


def refine_bubble_boxes(image: np.ndarray, boxes: list[BubbleBox]) -> list[BubbleBox]:
    """Apply local CV bubble refinements safely across a page's detected boxes."""
    if image is None or image.size == 0 or not boxes:
        return boxes
    # Pass 1: Trim oversized bubble+outside-SFX boxes first so sibling lobes have tight bounds.
    trimmed = [trim_bubble_merged_with_outside_sfx(image, box) for box in boxes]
    # Pass 2: Expand truncated boxes to every letter line inside their bubble.
    refined: list[BubbleBox] = []
    for i, box in enumerate(trimmed):
        others = [trimmed[j] for j in range(len(trimmed)) if j != i]
        refined.append(expand_truncated_white_bubble(image, box, other_boxes=others))
    # Pass 3: Re-join boxes split inside one bubble (word-gap splits).
    refined = merge_same_bubble_boxes(image, refined)
    # Pass 4: Punctuation-only bubbles keep their art (no clean, no render).
    refined = mark_punctuation_only_boxes(image, refined)
    return refined
