"""Split a border-protected display box that merged unlike letter clusters.

A white-bubble display detection can swallow a giant art SFX and a small
dialogue bubble into one box (Grand Duke ch4 p49: SFX outline run 502px,
gap 233px, PLEASE LET GO runs 78/79px).  The merged mask then paper-paints
the art and erases the dialogue.  A split is only allowed across a wide
empty band whose two sides disagree in glyph scale, so uniform multi-line
bubbles (gap 125px, lines 37-46px) stay whole.
"""
from __future__ import annotations

import cv2
import numpy as np

DISPLAY_SPLIT_MIN_GAP = 96
DISPLAY_SPLIT_MIN_PX = 2000
DISPLAY_SPLIT_RUN_RATIO = 2.5
DISPLAY_SPLIT_COMP_RATIO = 10.0
DISPLAY_SPLIT_REACH_CAP = 80
DISPLAY_ENCLOSURE_MIN = 0.85


def _runs(profile: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], profile.astype(np.int8), [0]))))
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]


def _cut_ratios(a: np.ndarray, b: np.ndarray, axis: int) -> tuple[float, float] | None:
    """Scale-disagreement ratios for a candidate cut, or None if too small."""
    if (int(np.count_nonzero(a)) < DISPLAY_SPLIT_MIN_PX
            or int(np.count_nonzero(b)) < DISPLAY_SPLIT_MIN_PX):
        return None

    def run_extents(side: np.ndarray) -> tuple[int, int]:
        runs = sorted(end - start for start, end in _runs(side.any(axis=1 - axis)))
        return (runs[-1], runs[len(runs) // 2]) if runs else (0, 0)

    def comp_extents(side: np.ndarray) -> tuple[int, int]:
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            side.astype(np.uint8), connectivity=8)
        areas = sorted(int(row[cv2.CC_STAT_AREA]) for row in stats[1:]
                       if int(row[cv2.CC_STAT_AREA]) >= 50)
        return (areas[-1], areas[len(areas) // 2]) if areas else (0, 0)

    max_a, med_a = run_extents(a)
    max_b, med_b = run_extents(b)
    run_ratio = max(max_a / max(1.0, float(med_b)), max_b / max(1.0, float(med_a)))
    cmax_a, cmed_a = comp_extents(a)
    cmax_b, cmed_b = comp_extents(b)
    comp_ratio = max(cmax_a / max(1.0, float(cmed_b)), cmax_b / max(1.0, float(cmed_a)))
    return run_ratio, comp_ratio


def _best_cut(letters: np.ndarray) -> tuple[int, int] | None:
    """Widest empty band (axis, cut) whose sides disagree in glyph scale."""
    best: tuple[int, int, int] | None = None  # gap, axis, cut
    for axis in (0, 1):
        runs = _runs(letters.any(axis=1 - axis))
        for (_, end), (start, _) in zip(runs, runs[1:]):
            gap = start - end
            if gap < DISPLAY_SPLIT_MIN_GAP:
                continue
            cut = (end + start) // 2
            a = letters[:cut] if axis == 0 else letters[:, :cut]
            b = letters[cut:] if axis == 0 else letters[:, cut:]
            ratios = _cut_ratios(a, b, axis)
            if ratios is None:
                continue
            run_ratio, comp_ratio = ratios
            if run_ratio < DISPLAY_SPLIT_RUN_RATIO and comp_ratio < DISPLAY_SPLIT_COMP_RATIO:
                continue
            if best is None or gap > best[0]:
                best = (gap, axis, cut)
    return (best[1], best[2]) if best is not None else None


def split_display_letters(
    letters: np.ndarray,
    mask: np.ndarray | None = None,
) -> list[dict] | None:
    """Split merged display letters into unlike clusters, or None if whole.

    Each piece carries letters/mask cropped to the piece rect in the input
    frame: ``{rect, letters, mask, glyph_height}`` where rect is the letters
    bbox plus one glyph height of reach (capped), clipped to its band.
    """
    letters = np.asarray(letters) > 0
    if letters.ndim != 2 or not letters.any():
        return None
    if mask is not None and np.asarray(mask).shape != letters.shape:
        mask = None

    def recurse(sub_letters, sub_mask, ox, oy, band):
        cut = _best_cut(sub_letters)
        if cut is None:
            return [(sub_letters, sub_mask, ox, oy, band)]
        axis, at = cut
        if axis == 0:
            left = (sub_letters[:at], None if sub_mask is None else sub_mask[:at],
                    ox, oy, (band[0], band[1], band[2], oy + at))
            right = (sub_letters[at:], None if sub_mask is None else sub_mask[at:],
                     ox, oy + at, (band[0], oy + at, band[2], band[3]))
        else:
            left = (sub_letters[:, :at], None if sub_mask is None else sub_mask[:, :at],
                    ox, oy, (band[0], band[1], ox + at, band[3]))
            right = (sub_letters[:, at:], None if sub_mask is None else sub_mask[:, at:],
                     ox + at, oy, (ox + at, band[1], band[2], band[3]))
        return recurse(*left) + recurse(*right)

    height, width = letters.shape
    parts = recurse(letters, None if mask is None else np.asarray(mask) > 0,
                    0, 0, (0, 0, width, height))
    if len(parts) < 2:
        return None
    pieces = []
    for sub_letters, sub_mask, ox, oy, band in parts:
        ys, xs = np.nonzero(sub_letters)
        if not len(xs):
            continue
        row_runs = sorted(end - start for start, end in _runs(sub_letters.any(axis=1)))
        glyph_height = float(row_runs[len(row_runs) // 2]) if row_runs else 0.0
        reach = int(min(round(glyph_height), DISPLAY_SPLIT_REACH_CAP))
        x1 = max(band[0], ox + int(xs.min()) - reach)
        y1 = max(band[1], oy + int(ys.min()) - reach)
        x2 = min(band[2], ox + int(xs.max()) + 1 + reach)
        y2 = min(band[3], oy + int(ys.max()) + 1 + reach)
        pieces.append({
            "rect": (x1, y1, x2, y2),
            "letters": np.ascontiguousarray(
                sub_letters[y1 - oy:y2 - oy, x1 - ox:x2 - ox]),
            "mask": None if sub_mask is None else np.ascontiguousarray(
                sub_mask[y1 - oy:y2 - oy, x1 - ox:x2 - ox]),
            "glyph_height": glyph_height,
        })
    return pieces if len(pieces) >= 2 else None


def has_display_cluster_split(letters: np.ndarray | None) -> bool:
    if letters is None:
        return False
    return split_display_letters(np.asarray(letters)) is not None


def enclosure_share(image: np.ndarray, letters: np.ndarray,
                    origin: tuple[int, int]) -> float:
    """Share of near-white pixels in the ring around the letters.

    Dialogue inside a white bubble measures ~1.0; art SFX ~0.36-0.52 over
    the 39 stored border-protected boxes, so 0.85 separates them cleanly.
    """
    letters = np.asarray(letters) > 0
    if not letters.any() or image is None or image.size == 0:
        return 0.0
    ox, oy = origin
    pad = 16
    x1, y1 = max(0, ox - pad), max(0, oy - pad)
    x2 = min(image.shape[1], ox + letters.shape[1] + pad)
    y2 = min(image.shape[0], oy + letters.shape[0] + pad)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    local = np.zeros(gray.shape, bool)
    ly1, lx1 = oy - y1, ox - x1
    ly2 = min(gray.shape[0], ly1 + letters.shape[0])
    lx2 = min(gray.shape[1], lx1 + letters.shape[1])
    local[ly1:ly2, lx1:lx2] = letters[:ly2 - ly1, :lx2 - lx1]
    outer = cv2.dilate(local.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    inner = cv2.dilate(local.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    ring = outer & ~inner
    if not ring.any():
        return 0.0
    return float((gray[ring] >= 235).mean())


def filled_silhouette(letters: np.ndarray, min_comp_px: int = 400) -> np.ndarray:
    """Letters plus the enclosed fill of large outline glyphs (white SFX)."""
    letters = np.asarray(letters) > 0
    if not letters.any():
        return letters
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        letters.astype(np.uint8), connectivity=8)
    big = np.zeros_like(letters)
    for cid in range(1, len(stats)):
        if int(stats[cid, cv2.CC_STAT_AREA]) >= min_comp_px:
            big |= labels == cid
    if not big.any():
        return letters
    inverse = (1 - big.astype(np.uint8))
    # Pad by 1px exterior border so floodFill from (0, 0) can never start inside
    # a glyph touching the top-left corner and invert the whole background into a mask.
    padded = np.pad(inverse, 1, mode="constant", constant_values=1)
    flood = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(padded, flood, (0, 0), 2)
    holes = padded[1:-1, 1:-1] == 1
    return letters | holes
