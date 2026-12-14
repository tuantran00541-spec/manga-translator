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
from app.parameters import KIUYHA_F2_REFINE


def _is_white_interior(bgr: np.ndarray, *, min_luma: int = 218, max_sat: int = 28) -> np.ndarray:
    c_min = bgr.min(axis=2)
    c_max = bgr.max(axis=2)
    return (c_min >= min_luma) & ((c_max - c_min) <= max_sat)


def _is_dark_ink(bgr: np.ndarray, *, max_luma: int = 105, max_sat: int = 45) -> np.ndarray:
    c_min = bgr.min(axis=2)
    c_max = bgr.max(axis=2)
    return (c_max <= max_luma) & ((c_max - c_min) <= max_sat)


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

    dark = _is_dark_ink(crop, max_luma=100, max_sat=45)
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

    sub_dark = _is_dark_ink(image[ny1:ny2, nx1:nx2], max_luma=115, max_sat=50).astype(np.uint8)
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
    dark = _is_dark_ink(win, max_luma=110, max_sat=45).astype(np.uint8)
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

    if other_boxes:
        for ob in other_boxes:
            ix1, iy1 = max(ex1, int(ob.x1)), max(ey1, int(ob.y1))
            ix2, iy2 = min(ex2, int(ob.x2)), min(ey2, int(ob.y2))
            if ix2 > ix1 and iy2 > iy1:
                ob_area = max(1, (int(ob.x2) - int(ob.x1)) * (int(ob.y2) - int(ob.y1)))
                if ((ix2 - ix1) * (iy2 - iy1)) / ob_area >= 0.20:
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


def refine_bubble_boxes(image: np.ndarray, boxes: list[BubbleBox]) -> list[BubbleBox]:
    """Apply both local CV bubble refinements safely across a page's detected boxes."""
    if not KIUYHA_F2_REFINE:
        # F2 (refine off): trim targets exactly the body-dialogue profile and
        # expand can crash on an empty dilate source; body frames pass through.
        return list(boxes)
    if image is None or image.size == 0 or not boxes:
        return boxes
    # Pass 1: Trim oversized bubble+outside-SFX boxes first so sibling lobes have tight bounds.
    trimmed = [trim_bubble_merged_with_outside_sfx(image, box) for box in boxes]
    # Pass 2: Expand truncated black-on-white boxes without invading sibling boxes.
    refined: list[BubbleBox] = []
    for i, box in enumerate(trimmed):
        others = [trimmed[j] for j in range(len(trimmed)) if j != i]
        refined.append(expand_truncated_white_bubble(image, box, other_boxes=others))
    return refined
