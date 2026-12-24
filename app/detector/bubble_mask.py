from __future__ import annotations

import copy
import os
from collections import OrderedDict

import cv2
import numpy as np

try:
    import ctd_rs as _ctd_rs  # type: ignore[import-not-found]
    _HAVE_BUBBLE_RS = hasattr(_ctd_rs, "derive_bubble_from_edges")
except Exception:  # pragma: no cover - optional native accelerator
    _ctd_rs = None
    _HAVE_BUBBLE_RS = False

_BUBBLE_RS_ENV = "MANGA_BUBBLE_RS"


def _use_bubble_rs() -> bool:
    if not _HAVE_BUBBLE_RS:
        return False
    return os.environ.get(_BUBBLE_RS_ENV, "1").strip().lower() not in {"0", "false", "no", "off"}

MASK_ROWS = 24
MASK_INSET_PX = 4

_CANNY_LOW = 70
_CANNY_HIGH = 140
_CROP_MARGIN_SHARE = 1.0
_CROP_MIN_MARGIN = 12
_FLOOD_MIN_BOX_SHARE = 0.15
_FLOOD_MAX_BOX_SHARE = 9.0
_FLOOD_MAX_BOX_SHARE_SHORT = 24.0
_SHORT_TEXT_MAX_BOX_AREA = 12_000
_SHORT_TEXT_MAX_PAGE_SHARE = 0.18
_SHORT_TEXT_MIN_FILL_RATIO = 0.45
_SHORT_TEXT_MAX_ASPECT = 3.5
_MIN_NONEMPTY_ROWS = 20
_MIN_FILL_RATIO = 0.25

WAIST_MAX_RATIO = 0.85
WAIST_MIN_HEIGHT_SHARE = 0.06
WAIST_MIN_HEIGHT_PX = 6
LOBE_MIN_HEIGHT_SHARE = 0.25
LOBE_MIN_WIDTH_SHARE = 0.40
SPLIT_MIN_ROWS_SHARE = 0.30
SPLIT_MIN_INTERVAL_RATIO = 0.35
SPLIT_MIN_GAP_RATIO = 0.15
SPLIT_MAX_GAP_RATIO = 0.8
GAP_MIN_PX = 8
GAP_MIN_SIDE_SHARE = 0.10
GAP_MIN_PIECE_SHARE = 0.15
GAP_MIN_CONTAINMENT = 0.70
GAP_MAX_EXTENSION_RATIO = 0.5
GAP_MIN_STEP_RATIO = 0.15
GAP_MIN_RISE_RATIO = 0.05
GAP_MIN_OFFSET_RATIO = 0.15


def _empty_rows() -> list[list[list[int]]]:
    return [[] for _ in range(MASK_ROWS)]


def _none_mask(box: tuple[int, int, int, int]) -> dict:
    x1, y1, x2, y2 = (int(v) for v in box)
    return {
        "bbox": [x1, y1, x2, y2],
        "cx": (x1 + x2) // 2,
        "cy": (y1 + y2) // 2,
        "rows": _empty_rows(),
        "kind": "none",
    }


def _rect_mask(box: tuple[int, int, int, int]) -> dict:
    x1, y1, x2, y2 = (int(v) for v in box)
    w = max(0, x2 - x1)
    a = min(MASK_INSET_PX, w // 2)
    b = max(a, w - MASK_INSET_PX)
    return {
        "bbox": [x1, y1, x2, y2],
        "cx": (x1 + x2) // 2,
        "cy": (y1 + y2) // 2,
        "rows": [[[a, b]] for _ in range(MASK_ROWS)] if w > 0 else _empty_rows(),
        "kind": "rect",
    }


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[int]] = []
    for a, b in ordered:
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _intersect_interval_lists(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _rows_from_spans(spans: list[tuple[int, int, list[tuple[int, int]]]],
                     bbox: tuple[int, int, int, int],
                     *,
                     inset: int = MASK_INSET_PX) -> list[list[list[int]]]:
    bx1, by1, bx2, by2 = bbox
    height = max(1, by2 - by1)
    rows: list[list[list[int]]] = []
    # Band sweep: sort span indices by sy1 once and roll the active set
    # across bands instead of rescanning every span per band. The active
    # multiset per band is unchanged; slice merging is order-insensitive.
    order = sorted(range(len(spans)), key=lambda k: spans[k][0])
    ptr = 0
    active_idx: list[int] = []
    for i in range(MASK_ROWS):
        band_y1 = by1 + (i * height) // MASK_ROWS
        band_y2 = by1 + ((i + 1) * height) // MASK_ROWS
        while ptr < len(order) and spans[order[ptr]][0] < band_y2:
            active_idx.append(order[ptr])
            ptr += 1
        active_idx = [k for k in active_idx if spans[k][1] > band_y1]
        active = [spans[k] for k in active_idx]
        if not active:
            rows.append([])
            continue
        pts = sorted({band_y1, band_y2}
                     | {max(band_y1, sy1) for sy1, _, _ in active}
                     | {min(band_y2, sy2) for _, sy2, _ in active})
        common: list[tuple[int, int]] | None = None
        for ya, yb in zip(pts, pts[1:]):
            if yb <= ya:
                continue
            slice_xs: list[tuple[int, int]] = []
            for sy1, sy2, xs in active:
                if sy1 <= ya and sy2 >= yb:
                    slice_xs.extend(xs)
            merged_slice = _merge_intervals(slice_xs)
            if not merged_slice:
                continue
            common = merged_slice if common is None else _intersect_interval_lists(common, merged_slice)
            if not common:
                break
        if common is None:
            common = []
        elif not common and len(pts) > 2:
            # Split-lobe or narrow cap transition: take the middle non-empty slice rather than unioning.
            mid_y = (band_y1 + band_y2) // 2
            slice_xs = [pair for sy1, sy2, xs in active if sy1 <= mid_y < sy2 for pair in xs]
            if not slice_xs:
                for ya, yb in zip(pts, pts[1:]):
                    slice_xs = [pair for sy1, sy2, xs in active if sy1 <= ya and sy2 >= yb for pair in xs]
                    if slice_xs:
                        break
            common = _merge_intervals(slice_xs)
        kept = []
        for a, b in common:
            a2 = a + inset if inset > 0 else a
            b2 = b - inset if inset > 0 else b
            if b2 - a2 <= 0:
                a2, b2 = a, b
            if b2 > a2:
                kept.append([a2 - bx1, b2 - bx1])
        rows.append(kept)
    return rows


def _exact_spans(spans, bbox, *, inset=0):
    """Compact, bbox-local run-length rows preserving actual contour detail."""
    x1, y1, x2, y2 = bbox
    rows = []
    for top, bottom, intervals in spans:
        a, b = max(y1, top)-y1, min(y2, bottom)-y1
        runs = [[max(0, left-x1+inset), min(x2-x1, right-x1-inset)]
                for left, right in intervals if right-left > 2*inset]
        if a >= b or not runs:
            continue
        if rows and rows[-1][1] == a and rows[-1][2] == runs:
            rows[-1][1] = b
        else:
            rows.append([a, b, runs])
    return rows


def _mask_spans(mask: dict, *, exact_rows: bool = False) -> list[tuple[int, int, list[tuple[int, int]]]]:
    x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
    height = max(1, y2 - y1)
    exact = mask.get("pixel_spans")
    if exact_rows and isinstance(exact, list):
        return [(y1 + max(0, int(a)), y1 + min(height, int(b)),
                 [(x1 + max(0, int(p)), x1 + min(x2-x1, int(q))) for p, q in intervals])
                for a, b, intervals in exact if 0 <= int(a) < int(b) <= height]
    spans = []
    for i, intervals in enumerate(mask["rows"]):
        if not intervals:
            continue
        band_y1 = y1 + (i * height) // MASK_ROWS
        band_y2 = y1 + ((i + 1) * height) // MASK_ROWS
        spans.append((band_y1, band_y2,
                      [(x1 + int(a), x1 + int(b)) for a, b in intervals]))
    return spans


def _seed_for(box: tuple[int, int, int, int], seed, letters) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    if seed is not None:
        return int(seed[0]), int(seed[1])
    if letters is not None:
        letters = np.asarray(letters)
        if letters.size and letters.any():
            ys, xs = np.nonzero(letters)
            return int(x1 + xs.mean()), int(y1 + ys.mean())
    return (x1 + x2) // 2, (y1 + y2) // 2


_FLOOD_RING_OK = np.zeros(13, dtype=bool)
_FLOOD_RING_OK[[1, 2, 3, 5, 8, 12]] = True


def _flood_seed(mask: np.ndarray, seed: tuple[int, int]) -> tuple[int, int] | None:
    """First zero pixel in expanding square rings around the seed.

    The original scan checks the center, then rings of Chebyshev radius
    1, 2, 3, 5, 8, 12 in row-major order within each ring, returning the
    first zero. Equivalent: among zero pixels whose Chebyshev distance
    from the seed is in {1, 2, 3, 5, 8, 12}, pick the minimum by
    (distance, dy, dx). One argwhere over the 25x25 window replaces up
    to six per-ring gathers.
    """
    h, w = mask.shape[:2]
    x0, y0 = seed
    if 0 <= x0 < w and 0 <= y0 < h and mask[y0, x0] == 0:
        return (x0, y0)
    wx1, wy1 = max(0, x0 - 12), max(0, y0 - 12)
    wx2, wy2 = min(w, x0 + 13), min(h, y0 + 13)
    if wx2 <= wx1 or wy2 <= wy1:
        return None
    zeros = np.argwhere(mask[wy1:wy2, wx1:wx2] == 0)
    if zeros.size == 0:
        return None
    dy = zeros[:, 0] + (wy1 - y0)
    dx = zeros[:, 1] + (wx1 - x0)
    cheb = np.abs(dy)
    np.maximum(cheb, np.abs(dx), out=cheb)
    on_ring = _FLOOD_RING_OK[cheb]
    if not on_ring.any():
        return None
    dy, dx, cheb = dy[on_ring], dx[on_ring], cheb[on_ring]
    # Composite key: (cheb, dy, dx) lexicographic in one argmin.
    key = cheb * 1024 + (dy + 12) * 32 + (dx + 12)
    idx = int(np.argmin(key))
    return (x0 + int(dx[idx]), y0 + int(dy[idx]))


class PageEdges:
    """Full-page grayscale, computed once per page.

    derive_bubble_mask slices gray per crop (pointwise, exact) instead
    of running cvtColor per box and margin share. Blur and Canny stay
    crop-local (GaussianBlur reflects at the crop border and Canny
    hysteresis propagates along edge chains, so full-page edges are NOT
    identical to crop-local edges near a crop border) — except for the
    full-page fallback crop, where the crop-local computation IS the
    full-page computation and full_edges() caches it per page.
    """

    def __init__(self, image: np.ndarray):
        if image.ndim == 3 and image.shape[2] >= 3:
            self.gray = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 1:
            self.gray = image[..., 0]
        else:
            self.gray = image
        self._full_edges: np.ndarray | None = None

    def gray_slice(self, crop: tuple[int, int, int, int]) -> np.ndarray:
        ox1, oy1, ox2, oy2 = crop
        return self.gray[oy1:oy2, ox1:ox2]

    def full_edges(self) -> np.ndarray:
        # Edges for the full-page fallback crop. Identical to the
        # crop-local computation when the crop is the whole page, but
        # computed once per page instead of once per fallback box.
        if self._full_edges is None:
            blurred = cv2.GaussianBlur(self.gray, (3, 3), 0)
            edges = cv2.Canny(blurred, _CANNY_LOW, _CANNY_HIGH, L2gradient=True)
            self._full_edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        return self._full_edges


def derive_bubble_mask(image, box, *, seed=None, letters=None, page_edges: PageEdges | None = None) -> dict:
    if image is None or getattr(image, "ndim", 0) < 2:
        return _none_mask(tuple(box))
    x1, y1, x2, y2 = (int(v) for v in box)
    height, width = image.shape[:2]
    if x2 <= x1 or y2 <= y1 or x1 >= width or y1 >= height or x2 <= 0 or y2 <= 0:
        return _none_mask((x1, y1, x2, y2))
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(width, x2), min(height, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return _none_mask((x1, y1, x2, y2))

    sx, sy = _seed_for((x1, y1, x2, y2), seed, letters)
    state: dict[str, bool] = {"crop_edge_leak": False}
    box_max_side = max(x2 - x1, y2 - y1)
    shares = (0.5, 1.0, 2.0) if box_max_side <= 140 else (0.5, 1.0)
    for share in shares:
        state["crop_edge_leak"] = False
        mask = _derive_from_crop(image, (x1, y1, x2, y2), (sx, sy), letters,
                                 margin_share=share, _state=state, _page_edges=page_edges)
        if mask is not None:
            return mask
    if max(width, height) > 2000 and state["crop_edge_leak"]:
        return _rect_mask((cx1, cy1, cx2, cy2))
    full = _derive_from_crop(image, (x1, y1, x2, y2), (sx, sy), letters,
                             crop=(0, 0, width, height), _page_edges=page_edges)
    if full is not None:
        return full
    return _rect_mask((cx1, cy1, cx2, cy2))


def _seed_candidates(box: tuple[int, int, int, int],
                     seed: tuple[int, int]) -> list[tuple[int, int]]:
    x1, y1, x2, y2 = box
    base = [seed, ((x1 + x2) // 2, (y1 + y2) // 2)]
    for fy in (0.25, 0.5, 0.75):
        for fx in (0.25, 0.5, 0.75):
            base.append((int(x1 + fx * (x2 - x1)), int(y1 + fy * (y2 - y1))))
    seen: list[tuple[int, int]] = []
    for point in base:
        for offset in ((0, 0), (12, 0), (-12, 0), (0, 12), (0, -12)):
            candidate = (point[0] + offset[0], point[1] + offset[1])
            if candidate not in seen:
                seen.append(candidate)
    return seen


def _derive_from_crop(image, box, seed, letters, crop=None, margin_share=None,
                      _state: dict[str, bool] | None = None,
                      _page_edges: PageEdges | None = None) -> dict | None:
    x1, y1, x2, y2 = box
    height, width = image.shape[:2]
    if crop is None:
        share = _CROP_MARGIN_SHARE if margin_share is None else margin_share
        margin = max(_CROP_MIN_MARGIN, int(share * max(x2 - x1, y2 - y1)))
        crop = (max(0, x1 - margin), max(0, y1 - margin),
                min(width, x2 + margin), min(height, y2 + margin))
    ox1, oy1, ox2, oy2 = crop
    ch, cw = oy2 - oy1, ox2 - ox1
    if ch <= 0 or cw <= 0:
        return None
    box_area = max(1, (x2 - x1) * (y2 - y1))

    if _page_edges is not None:
        gray = _page_edges.gray_slice(crop)
    else:
        crop_img = image[oy1:oy2, ox1:ox2]
        if crop_img.size == 0:
            return None
        if crop_img.ndim == 3 and crop_img.shape[2] >= 3:
            gray = cv2.cvtColor(crop_img[..., :3], cv2.COLOR_BGR2GRAY)
        elif crop_img.ndim == 3 and crop_img.shape[2] == 1:
            gray = crop_img[..., 0]
        else:
            gray = crop_img
    if _page_edges is not None and crop == (0, 0, width, height):
        edges = _page_edges.full_edges()
    else:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, _CANNY_LOW, _CANNY_HIGH, L2gradient=True)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    if _use_bubble_rs():
        rs_out = None
        try:
            if (
                _page_edges is not None
                and _page_edges.gray.dtype == np.uint8
                and _page_edges.gray.shape == (height, width)
                and _page_edges.gray.flags.c_contiguous
            ):
                gray_c = _page_edges.gray
                gray_full = True
            else:
                gray_c = np.ascontiguousarray(gray, dtype=np.uint8)
                gray_full = False
            edges_c = edges if edges.flags.c_contiguous and edges.dtype == np.uint8 else np.ascontiguousarray(edges, dtype=np.uint8)
            letters_c = None
            if letters is not None:
                l_arr = np.asarray(letters)
                if l_arr.size and l_arr.shape == (y2 - y1, x2 - x1):
                    letters_c = np.ascontiguousarray((l_arr != 0).astype(np.uint8))
            rs_out = _ctd_rs.derive_bubble_from_edges(
                gray_c, gray_full, edges_c,
                int(ox1), int(oy1), int(ox2), int(oy2),
                int(width), int(height),
                int(x1), int(y1), int(x2), int(y2),
                int(seed[0]), int(seed[1]),
                letters_c,
            )
        except Exception:
            rs_out = None
        if rs_out is not None:
            leak, res = rs_out
            if leak and _state is not None:
                _state["crop_edge_leak"] = True
            if res is None:
                return None
            bbox_rs, rows_rs, pspans_rs = res
            return {
                "bbox": list(bbox_rs),
                "cx": seed[0],
                "cy": seed[1],
                "rows": rows_rs,
                "pixel_spans": [[a, b, runs] for a, b, runs in pspans_rs],
                "kind": "bubble",
            }

    letter_points = None
    letter_mask_crop = None
    if letters is not None:
        letters = np.asarray(letters)
        if letters.size and letters.any() and letters.shape == (y2 - y1, x2 - x1):
            ys, xs = np.nonzero(letters)
            lx_all = xs + x1 - ox1
            ly_all = ys + y1 - oy1
            letter_points = (lx_all, ly_all)
            letter_mask_crop = np.zeros((ch, cw), dtype=bool)
            valid = (lx_all >= 0) & (lx_all < cw) & (ly_all >= 0) & (ly_all < ch)
            letter_mask_crop[ly_all[valid], lx_all[valid]] = True

    # Per-seed floodFill (kept from the original: it visits only the
    # flooded region, cheaper than a full-crop connectedComponents pass
    # when the first seeds already succeed). The wins here are the
    # vectorized _flood_seed, page-cached gray, vectorized row spans and
    # the swept _rows_from_spans.
    best = None
    visited = np.zeros(edges.shape, dtype=bool)
    box_diag = max(1.0, float(max(x2 - x1, y2 - y1)))
    for sx, sy in _seed_candidates(box, seed):
        start = _flood_seed(edges, (sx - ox1, sy - oy1))
        if start is None or visited[start[1], start[0]]:
            continue
        flooded = edges.copy()
        retval, _, _, rect = cv2.floodFill(
            flooded, None, start, 127, loDiff=0, upDiff=0, flags=4)
        flooded_mask = flooded == 127
        visited |= flooded_mask
        if retval < _FLOOD_MIN_BOX_SHARE * box_area:
            continue
        is_short_bubble_candidate = False
        if retval > _FLOOD_MAX_BOX_SHARE * box_area:
            if (box_area <= _SHORT_TEXT_MAX_BOX_AREA
                    and retval <= _FLOOD_MAX_BOX_SHARE_SHORT * box_area
                    and retval <= _SHORT_TEXT_MAX_PAGE_SHARE * (width * height)):
                is_short_bubble_candidate = True
            else:
                if _state is not None:
                    _state["crop_edge_leak"] = True
                continue
        fx, fy, fw, fh = rect
        if is_short_bubble_candidate:
            # Strict closed-bubble guard for short/small text so white panel backgrounds never flood-leak.
            if (fx <= 0 or fy <= 0 or fx + fw >= cw or fy + fh >= ch):
                if _state is not None:
                    _state["crop_edge_leak"] = True
                continue
            if max(fw, fh) > _SHORT_TEXT_MAX_ASPECT * max(1, min(fw, fh)):
                continue
            fcx = ox1 + fx + fw / 2.0
            fcy = oy1 + fy + fh / 2.0
            bcx = (x1 + x2) / 2.0
            bcy = (y1 + y2) / 2.0
            if abs(bcx - fcx) > 0.38 * fw or abs(bcy - fcy) > 0.38 * fh:
                continue
        elif retval > 2.8 * box_area:
            fcx = ox1 + fx + fw / 2.0
            fcy = oy1 + fy + fh / 2.0
            if max(abs(fcx - seed[0]), abs(fcy - seed[1])) > 0.95 * box_diag:
                continue
        interior = flooded_mask
        if float((gray[interior] < 100).mean()) >= 0.5:
            sample = interior & ~letter_mask_crop if letter_mask_crop is not None else interior
            vals = gray[sample] if sample.any() else gray[interior]
            if float(np.median(vals)) >= 70.0 or float(vals.std()) >= 22.0:
                continue
        filled = np.zeros(interior.shape, np.uint8)
        contours, _ = cv2.findContours(
            interior.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, contours, -1, 255, -1)
        # Bridge thin (<=5px) horizontal text slits touching the outline without expanding outer curved walls.
        filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
        interior = filled > 0
        if letter_mask_crop is not None:
            # Glyph ink touching the rim notches the flooded contour:
            # the filled interior then excludes those glyph pixels,
            # coverage drops, and the mask undershoots (night dig 3B).
            # Union letter ink near the filled interior and refill so
            # spans/coverage describe a hole-free interior that
            # contains the glyph cores.
            near = cv2.dilate(filled, np.ones((13, 13), np.uint8)) > 0
            joined = interior | (near & letter_mask_crop)
            if not np.array_equal(joined, interior):
                refilled = np.zeros(interior.shape, np.uint8)
                contours, _ = cv2.findContours(
                    joined.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(refilled, contours, -1, 255, -1)
                refilled = cv2.morphologyEx(refilled, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))
                interior = refilled > 0
        filled_area = int(np.count_nonzero(interior))
        max_share = _FLOOD_MAX_BOX_SHARE_SHORT if is_short_bubble_candidate else _FLOOD_MAX_BOX_SHARE
        if filled_area > max_share * box_area:
            if _state is not None:
                _state["crop_edge_leak"] = True
            continue
        if is_short_bubble_candidate:
            if filled_area > _SHORT_TEXT_MAX_PAGE_SHARE * (width * height):
                continue
            if float(filled_area) / float(max(1, fw * fh)) < _SHORT_TEXT_MIN_FILL_RATIO:
                continue
            sample = flooded_mask & ~letter_mask_crop if letter_mask_crop is not None else flooded_mask
            vals = gray[sample] if sample.any() else gray[flooded_mask]
            if float(vals.std()) > 28.0:
                continue
            med_interior = float(np.median(vals))
            ring = (
                (cv2.dilate(filled, np.ones((9, 9), np.uint8)) > 0)
                & ~(cv2.dilate(filled, np.ones((3, 3), np.uint8)) > 0)
            )
            if not ring.any():
                continue
            rim_contrast = float((np.abs(gray[ring].astype(np.float32) - med_interior) >= 25.0).mean())
            if rim_contrast < 0.45:
                continue
        # Reject hollow UI frames / borders that flood around embedded artwork/thumbnails:
        # a single giant contiguous hole outside the text box is artwork, not letters in a second lobe.
        holes_outside = interior & ~flooded_mask
        bx0 = max(0, x1 - ox1 - 12)
        by0 = max(0, y1 - oy1 - 12)
        bx1_c = min(cw, x2 - ox1 + 12)
        by1_c = min(ch, y2 - oy1 + 12)
        holes_outside[by0:by1_c, bx0:bx1_c] = False
        if int(np.count_nonzero(holes_outside)) > max(0.20 * filled_area, 0.30 * box_area):
            num_h, _, h_stats, _ = cv2.connectedComponentsWithStats(holes_outside.astype(np.uint8), connectivity=8)
            max_hole = int(h_stats[1:, cv2.CC_STAT_AREA].max()) if num_h > 1 else 0
            if max_hole > max(0.18 * filled_area, 0.28 * box_area):
                continue
        coverage = 1.0
        if letter_points is not None:
            lx, ly = letter_points
            valid = (lx >= 0) & (lx < cw) & (ly >= 0) & (ly < ch)
            covered = int(np.count_nonzero(interior[ly[valid], lx[valid]])) if valid.any() else 0
            coverage = float(covered) / len(lx)
            if coverage < 0.7:
                continue
        if (ox1 > 0 and fx <= 0) or (oy1 > 0 and fy <= 0):
            if _state is not None:
                _state["crop_edge_leak"] = True
            continue
        if (ox2 < width and fx + fw >= cw) or (oy2 < height and fy + fh >= ch):
            if _state is not None:
                _state["crop_edge_leak"] = True
            continue
        image_borders = (1 if ox1 == 0 and fx <= 0 else 0) \
            + (1 if oy1 == 0 and fy <= 0 else 0) \
            + (1 if ox2 == width and fx + fw >= cw else 0) \
            + (1 if oy2 == height and fy + fh >= ch else 0)
        if image_borders >= 3:
            continue
        key = (coverage, -retval)
        if best is None or key > best[0]:
            best = (key, interior, retval)
            if coverage >= 0.9:
                break
    if best is None:
        return None
    _, interior, _ = best

    ys, xs = np.nonzero(interior)
    if len(xs) == 0:
        return None
    bx1, by1 = int(xs.min()) + ox1, int(ys.min()) + oy1
    bx2, by2 = int(xs.max()) + 1 + ox1, int(ys.max()) + 1 + oy1
    if (bx2 - bx1) * (by2 - by1) <= 0 or (
            interior[by1 - oy1:by2 - oy1, bx1 - ox1:bx2 - ox1].sum()
            < _MIN_FILL_RATIO * (bx2 - bx1) * (by2 - by1)):
        return None
    spans = _interior_row_spans(interior, bx1, by1, bx2, by2, ox1, oy1)
    rows = _rows_from_spans(spans, (bx1, by1, bx2, by2))
    if sum(1 for row in rows if row) < _MIN_NONEMPTY_ROWS:
        return None
    return {
        "bbox": [bx1, by1, bx2, by2],
        "cx": seed[0],
        "cy": seed[1],
        "rows": rows,
        "pixel_spans": _exact_spans(spans, (bx1, by1, bx2, by2), inset=MASK_INSET_PX),
        "kind": "bubble",
    }


def _interior_row_spans(interior: np.ndarray, bx1: int, by1: int, bx2: int, by2: int,
                        ox1: int, oy1: int) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """Per-row runs of `interior` within its bbox, vectorized.

    Identical output to scanning each row with flatnonzero/diff: runs are
    (start, end) absolute-x pairs in row-major order, empty rows skipped.
    """
    sub = interior[by1 - oy1:by2 - oy1, bx1 - ox1:bx2 - ox1]
    h, w = sub.shape
    if h == 0 or w == 0:
        return []
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = sub
    d = np.diff(padded, axis=1)
    sy, sx = np.nonzero(d == 1)
    _ey, ex = np.nonzero(d == -1)
    if len(sy) == 0:
        return []
    row_starts = np.flatnonzero(np.r_[True, sy[1:] != sy[:-1]])
    row_ends = np.r_[row_starts[1:], len(sy)]
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for rs, re_ in zip(row_starts, row_ends):
        y = int(sy[rs])
        runs = [(int(sx[k]) + bx1, int(ex[k]) + bx1) for k in range(rs, re_)]
        spans.append((y + by1, y + by1 + 1, runs))
    return spans


def _band_index(y1: int, height: int, y: int) -> int:
    index = min(MASK_ROWS - 1, (int(y) - y1) * MASK_ROWS // height)
    while index + 1 < MASK_ROWS and int(y) >= y1 + ((index + 1) * height) // MASK_ROWS:
        index += 1
    return index


def mask_row_spans(mask: dict | None, y: int) -> list[list[int]]:
    if not isinstance(mask, dict) or mask.get("kind") == "none":
        return []
    try:
        x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
        rows = mask["rows"]
    except (KeyError, TypeError, ValueError):
        return []
    if y2 <= y1 or not (y1 <= int(y) < y2) or len(rows) != MASK_ROWS:
        return []
    height = y2 - y1
    index = _band_index(y1, height, y)
    return [[x1 + int(a), x1 + int(b)] for a, b in rows[index]]


def mask_inscribed_rect(mask: dict | None) -> tuple[int, int, int, int]:
    """Largest supported rectangle across every interval, not only the widest per band."""
    if not isinstance(mask, dict):
        return (0, 0, 0, 0)
    try:
        x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
        rows = mask["rows"]
    except (KeyError, TypeError, ValueError):
        return (0, 0, 0, 0)
    if x2 <= x1 or y2 <= y1 or len(rows) != MASK_ROWS:
        return (x1, y1, x1, y1)
    height, width = y2 - y1, x2 - x1
    clean = []
    for row in rows:
        intervals = sorted((max(0, int(a)), min(width, int(b))) for a, b in row if int(a) < int(b))
        merged = []
        for left, right in intervals:
            if left >= right:
                continue
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        clean.append(merged)
    best = None
    for top in range(MASK_ROWS):
        common = clean[top]
        for bottom in range(top, MASK_ROWS):
            if bottom != top:
                common = [(max(l, a), min(r, b)) for l, r in common for a, b in clean[bottom]
                          if max(l, a) < min(r, b)]
            if not common:
                break
            ytop, ybottom = top * height // MASK_ROWS, (bottom + 1) * height // MASK_ROWS
            for left, right in common:
                key = ((right-left)*(ybottom-ytop), ybottom-ytop, right-left)
                if best is None or key > best[0]:
                    best = (key, (x1+left, y1+ytop, x1+right, y1+ybottom))
    return best[1] if best is not None else (x1, y1, x1, y1)


def find_waist(mask: dict | None, letters=None, box=None) -> dict | None:
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
        rows = mask["rows"]
    except (KeyError, TypeError, ValueError):
        return None
    if y2 <= y1 or x2 <= x1 or len(rows) != MASK_ROWS:
        return None
    height = y2 - y1
    width = x2 - x1
    row_h = height / MASK_ROWS

    waist = _interval_waist(rows, height, width, row_h, x1, y1)
    if waist is not None:
        return waist

    if letters is not None and box is not None:
        waist = _letter_gap_waist(mask, letters, box)
        if waist is not None:
            return waist

    if letters is not None and box is not None:
        waist = _row_gap_waist(mask, letters, box)
        if waist is not None:
            return waist

    widths = []
    for row in rows:
        if not row:
            widths.append(0)
        else:
            widths.append(max(int(b) for _, b in row) - min(int(a) for a, _ in row))
    return _profile_waist(widths, height, width, row_h, y1)


def _profile_waist(widths: list[int], height: int, width: int,
                   row_h: float, y1: int) -> dict | None:
    min_waist_rows = max(1, int(WAIST_MIN_HEIGHT_SHARE * MASK_ROWS))
    min_lobe_rows = max(1, int(LOBE_MIN_HEIGHT_SHARE * MASK_ROWS))
    best = None
    for start in range(min_lobe_rows, MASK_ROWS - min_lobe_rows - min_waist_rows + 1):
        for end in range(start + min_waist_rows,
                         MASK_ROWS - min_lobe_rows + 1):
            above = widths[:start]
            below = widths[end:]
            waist_rows = widths[start:end]
            if len(above) < min_lobe_rows or len(below) < min_lobe_rows:
                continue
            lobe_w = min(max(above), max(below))
            waist_w = max(waist_rows)
            if lobe_w < LOBE_MIN_WIDTH_SHARE * width:
                continue
            if waist_w > WAIST_MAX_RATIO * lobe_w:
                continue
            if (end - start) * row_h < WAIST_MIN_HEIGHT_PX:
                continue
            if max(above[-1], below[0]) < 0.8 * lobe_w:
                continue
            score = (lobe_w - waist_w, end - start)
            if best is None or score > best[0]:
                best = (score, start, end, waist_w, lobe_w)
    if best is None:
        return None
    _, start, end, waist_w, lobe_w = best
    return {
        "orientation": "horizontal",
        "cut_y": int(y1 + (start + end) / 2 * row_h),
        "waist_rows": (start, end),
        "waist_width": int(waist_w),
        "lobe_widths": (int(max(widths[:start])), int(max(widths[end:]))),
    }


def _interval_waist(rows: list, height: int, width: int, row_h: float,
                    x1: int, y1: int) -> dict | None:
    split_rows = []
    for i, row in enumerate(rows):
        if len(row) < 2:
            continue
        ordered = sorted((int(a), int(b)) for a, b in row)
        widest = max(b - a for a, b in ordered)
        second = sorted((b - a for a, b in ordered), reverse=True)[1]
        if second < SPLIT_MIN_INTERVAL_RATIO * widest:
            continue
        split_rows.append(i)
    if len(split_rows) < SPLIT_MIN_ROWS_SHARE * MASK_ROWS:
        return None
    if min(split_rows) >= MASK_ROWS // 2 or max(split_rows) < MASK_ROWS // 2:
        return None
    gaps = []
    left_widths = []
    right_widths = []
    for i in split_rows:
        ordered = sorted((int(a), int(b)) for a, b in rows[i])
        by_width = sorted(ordered, key=lambda ab: ab[1] - ab[0], reverse=True)[:2]
        by_width.sort()
        gaps.append((by_width[0][1], by_width[1][0],
                     (by_width[0][1] + by_width[1][0]) // 2))
        left_widths.append(by_width[0][1] - by_width[0][0])
        right_widths.append(by_width[1][1] - by_width[1][0])
    mids = sorted(g[2] for g in gaps)
    median_mid = mids[len(mids) // 2]
    if max(mids) - min(mids) > 0.25 * width:
        return None
    gap_width = float(np.median([g[1] - g[0] for g in gaps]))
    lobe_min = min(float(np.median(left_widths)), float(np.median(right_widths)))
    if lobe_min <= 0:
        return None
    if gap_width < SPLIT_MIN_GAP_RATIO * lobe_min:
        return None
    if gap_width > SPLIT_MAX_GAP_RATIO * lobe_min:
        return None
    return {
        "orientation": "vertical",
        "cut_x": int(x1 + median_mid),
        "gap": (int(float(np.median([g[0] for g in gaps]))),
                int(float(np.median([g[1] for g in gaps])))),
        "lobe_widths": (int(float(np.median(left_widths))),
                        int(float(np.median(right_widths)))),
        "split_rows": (min(split_rows), max(split_rows)),
    }


def _letters_inside_mask(mask: dict, xs, ys) -> float:
    xs_arr = np.asarray(xs)
    ys_arr = np.asarray(ys)
    if xs_arr.size == 0:
        return 0.0
    x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
    rows = mask["rows"]
    if y2 <= y1 or x2 <= x1 or len(rows) != MASK_ROWS:
        return 0.0
    height = y2 - y1
    in_box = (xs_arr >= x1) & (xs_arr < x2) & (ys_arr >= y1) & (ys_arr < y2)
    if not in_box.any():
        return 0.0
    bx = xs_arr[in_box] - x1
    by = ys_arr[in_box]
    indices = np.minimum(MASK_ROWS - 1, ((by - y1) * MASK_ROWS) // height)
    # Match _band_index rounding boundary adjustment.
    next_edge = y1 + ((indices + 1) * height) // MASK_ROWS
    bump = (indices + 1 < MASK_ROWS) & (by >= next_edge)
    indices = np.where(bump, indices + 1, indices)
    inside = 0
    for band_idx in np.unique(indices):
        intervals = rows[int(band_idx)]
        if not intervals:
            continue
        band_xs = bx[indices == band_idx]
        hit = np.zeros(band_xs.shape, dtype=bool)
        for a, b in intervals:
            hit |= (band_xs >= int(a)) & (band_xs < int(b))
        inside += int(np.count_nonzero(hit))
    return inside / float(xs_arr.size)


def _mask_row_width_sum(mask: dict) -> int:
    return sum(int(b) - int(a) for row in mask["rows"] for a, b in row)


def _rows_split_in_both_caps(rows: list[list[list[int]]]) -> bool:
    def splits(band):
        if len(band) < 2:
            return False
        ordered = sorted((int(b) - int(a) for a, b in band), reverse=True)
        return ordered[1] >= SPLIT_MIN_INTERVAL_RATIO * ordered[0]

    return any(splits(row) for row in rows[: MASK_ROWS // 2]) \
        and any(splits(row) for row in rows[MASK_ROWS // 2:])


def _profile_corroborates(widths: list[int], rows: list[list[list[int]]] | None = None) -> bool:
    middle = widths[3:20]
    if len(middle) >= 3:
        for i in range(len(middle) - 2):
            if middle[i] > 0 and middle[i + 1] >= (1 + GAP_MIN_STEP_RATIO) * middle[i] \
                    and middle[i + 2] >= middle[i + 1]:
                return True
        for i in range(1, len(middle) - 1):
            if middle[i] < middle[i - 1] and middle[i] < middle[i + 1]:
                peak = max(middle[i + 1:])
                if peak >= (1 + GAP_MIN_RISE_RATIO) * middle[i]:
                    return True
    if rows is not None:
        return _rows_split_in_both_caps(rows)
    return False


def _letter_gap_waist(mask: dict, letters, box) -> dict | None:
    letters = np.asarray(letters)
    if letters.size == 0 or not letters.any():
        return None
    x1, y1, x2, y2 = (int(v) for v in box)
    if letters.shape != (y2 - y1, x2 - x1):
        return None
    ys, xs = np.nonzero(letters)
    xs = xs + x1
    ys = ys + y1
    total = len(xs)
    if total == 0:
        return None
    min_x, max_x = int(xs.min()), int(xs.max())
    present = np.zeros(max_x - min_x + 1, dtype=bool)
    present[xs - min_x] = True
    gaps: list[tuple[int, int]] = []
    in_gap = False
    start = min_x
    for idx, has_ink in enumerate(present):
        x = min_x + idx
        if not has_ink and not in_gap:
            start = x
            in_gap = True
        elif has_ink and in_gap:
            gaps.append((start, x - 1))
            in_gap = False
    mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
    union_area = _mask_row_width_sum(mask)
    if union_area <= 0:
        return None
    widths = []
    for row in mask["rows"]:
        if not row:
            widths.append(0)
        else:
            widths.append(max(int(b) for _, b in row) - min(int(a) for a, _ in row))
    if not _profile_corroborates(widths, mask["rows"]):
        return None
    best = None
    for gap_start, gap_end in gaps:
        if gap_end - gap_start + 1 < GAP_MIN_PX:
            continue
        cut_x = (gap_start + gap_end) // 2
        if not (mx1 < cut_x < mx2):
            continue
        left = xs < cut_x
        right = ~left
        left_share = float(left.sum()) / total
        right_share = float(right.sum()) / total
        if min(left_share, right_share) < GAP_MIN_SIDE_SHARE:
            continue
        pieces = split_bubble_mask(mask, {"orientation": "vertical", "cut_x": cut_x})
        if pieces is None:
            continue
        left_mask, right_mask = pieces
        if min(_mask_row_width_sum(left_mask), _mask_row_width_sum(right_mask)) < GAP_MIN_PIECE_SHARE * union_area:
            continue
        if _letters_inside_mask(left_mask, xs[left], ys[left]) < GAP_MIN_CONTAINMENT:
            continue
        if _letters_inside_mask(right_mask, xs[right], ys[right]) < GAP_MIN_CONTAINMENT:
            continue
        for piece, side_xs, side_ys in (
                (left_mask, xs[left], ys[left]),
                (right_mask, xs[right], ys[right])):
            letter_x1, letter_x2 = int(side_xs.min()), int(side_xs.max())
            letter_w = max(1, letter_x2 - letter_x1)
            ly1, ly2 = int(side_ys.min()), int(side_ys.max()) + 1
            span_x1, span_x2 = None, None
            for a, b, intervals in _mask_spans(piece):
                if b <= ly1 or a >= ly2:
                    continue
                for p, q in intervals:
                    span_x1 = p if span_x1 is None else min(span_x1, p)
                    span_x2 = q if span_x2 is None else max(span_x2, q)
            if span_x1 is None:
                break
            if (span_x1 < letter_x1 - GAP_MAX_EXTENSION_RATIO * letter_w
                    or span_x2 > letter_x2 + GAP_MAX_EXTENSION_RATIO * letter_w):
                break
        else:
            key = min(left_share, right_share)
            if best is None or key > best[0]:
                best = (key, cut_x, (gap_start, gap_end),
                        (left_share, right_share))
    if best is None:
        return None
    _, cut_x, gap, shares = best
    return {
        "orientation": "vertical",
        "cut_x": int(cut_x),
        "gap": (int(gap[0]), int(gap[1])),
        "lobe_widths": (int(cut_x - mx1), int(mx2 - cut_x)),
        "letter_shares": (round(float(shares[0]), 3), round(float(shares[1]), 3)),
    }


def _row_gap_waist(mask: dict, letters, box) -> dict | None:
    letters = np.asarray(letters)
    if letters.size == 0 or not letters.any():
        return None
    x1, y1, x2, y2 = (int(v) for v in box)
    if letters.shape != (y2 - y1, x2 - x1):
        return None
    ys, xs = np.nonzero(letters)
    xs = xs + x1
    ys = ys + y1
    total = len(xs)
    if total == 0:
        return None
    min_y, max_y = int(ys.min()), int(ys.max())
    present = np.zeros(max_y - min_y + 1, dtype=bool)
    present[ys - min_y] = True
    gaps: list[tuple[int, int]] = []
    in_gap = False
    start = min_y
    for idx, has_ink in enumerate(present):
        y = min_y + idx
        if not has_ink and not in_gap:
            start = y
            in_gap = True
        elif has_ink and in_gap:
            gaps.append((start, y - 1))
            in_gap = False
    mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
    union_area = _mask_row_width_sum(mask)
    if union_area <= 0:
        return None
    widths = []
    for row in mask["rows"]:
        if not row:
            widths.append(0)
        else:
            widths.append(max(int(b) for _, b in row) - min(int(a) for a, _ in row))
    if not _profile_corroborates(widths, mask["rows"]):
        return None
    mask_width = max(1, mx2 - mx1)
    best = None
    gap_lens = [g[1] - g[0] + 1 for g in gaps]
    for gap_start, gap_end in gaps:
        if gap_end - gap_start + 1 < GAP_MIN_PX:
            continue
        if sum(1 for length in gap_lens if length >= gap_end - gap_start + 1) > 1:
            continue
        cut_y = (gap_start + gap_end) // 2
        if not (my1 < cut_y < my2):
            continue
        above = ys < cut_y
        below = ~above
        above_share = float(above.sum()) / total
        below_share = float(below.sum()) / total
        if min(above_share, below_share) < GAP_MIN_SIDE_SHARE:
            continue
        pieces = split_bubble_mask(mask, {"orientation": "horizontal", "cut_y": cut_y})
        if pieces is None:
            continue
        upper_mask, lower_mask = pieces
        if min(_mask_row_width_sum(upper_mask), _mask_row_width_sum(lower_mask)) < GAP_MIN_PIECE_SHARE * union_area:
            continue
        if _letters_inside_mask(upper_mask, xs[above], ys[above]) < GAP_MIN_CONTAINMENT:
            continue
        if _letters_inside_mask(lower_mask, xs[below], ys[below]) < GAP_MIN_CONTAINMENT:
            continue
        above_cx = (int(xs[above].min()) + int(xs[above].max())) / 2
        below_cx = (int(xs[below].min()) + int(xs[below].max())) / 2
        if abs(above_cx - below_cx) < GAP_MIN_OFFSET_RATIO * mask_width:
            continue
        overlap = min(int(xs[above].max()), int(xs[below].max())) - max(int(xs[above].min()), int(xs[below].min()))
        if overlap < GAP_MIN_PX:
            continue
        key = min(above_share, below_share)
        if best is None or key > best[0]:
            best = (key, cut_y, (gap_start, gap_end),
                    (above_share, below_share))
    if best is None:
        return None
    _, cut_y, gap, shares = best
    return {
        "orientation": "horizontal",
        "cut_y": int(cut_y),
        "gap": (int(gap[0]), int(gap[1])),
        "lobe_heights": (int(cut_y - my1), int(my2 - cut_y)),
        "letter_shares": (round(float(shares[0]), 3), round(float(shares[1]), 3)),
    }


def split_bubble_mask(mask: dict, waist: dict) -> tuple[dict, dict] | None:
    if not isinstance(mask, dict) or mask.get("kind") != "bubble" or not isinstance(waist, dict):
        return None
    try:
        spans = _mask_spans(mask)
        orientation = waist["orientation"]
        cut = int(waist["cut_y"]) if orientation == "horizontal" else int(waist["cut_x"])
    except (KeyError, TypeError, ValueError):
        return None
    if orientation == "horizontal":
        above = [(a, min(b, cut), xs) for a, b, xs in spans if a < cut and min(b, cut) > a]
        below = [(max(a, cut), b, xs) for a, b, xs in spans if b > cut and b > max(a, cut)]
        if not above or not below:
            return None
        return (_mask_from_spans(above, mask), _mask_from_spans(below, mask))
    left = [(a, b, [(p, min(q, cut)) for p, q in xs if p < cut])
            for a, b, xs in spans]
    right = [(a, b, [(max(p, cut), q) for p, q in xs if q > cut])
             for a, b, xs in spans]
    left = [(a, b, xs) for a, b, xs in left if any(q > p for p, q in xs)]
    right = [(a, b, xs) for a, b, xs in right if any(q > p for p, q in xs)]
    if not left or not right:
        return None
    return (_mask_from_spans(left, mask), _mask_from_spans(right, mask))


def _mask_from_spans(spans: list[tuple[int, int, list[tuple[int, int]]]],
                     source: dict) -> dict:
    xs = [v for _, _, intervals in spans for p, q in intervals for v in (p, q)]
    ys = [v for a, b, _ in spans for v in (a, b)]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    rows = _rows_from_spans(spans, bbox, inset=0)
    cx = (bbox[0] + bbox[2]) // 2
    cy = (bbox[1] + bbox[3]) // 2
    try:
        scx, scy = int(source["cx"]), int(source["cy"])
        if bbox[0] <= scx < bbox[2] and bbox[1] <= scy < bbox[3]:
            cx, cy = scx, scy
    except (KeyError, TypeError, ValueError):
        pass
    return {"bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
            "cx": cx, "cy": cy, "rows": rows, "kind": "bubble",
            "pixel_spans": _exact_spans(spans, bbox)}


def shift_bubble_mask(mask: dict | None, dx: int = 0, dy: int = 0) -> dict | None:
    if not isinstance(mask, dict):
        return None
    shifted = copy.deepcopy(mask)
    try:
        x1, y1, x2, y2 = (int(v) for v in shifted["bbox"])
        shifted["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        shifted["cx"] = int(shifted["cx"]) + dx
        shifted["cy"] = int(shifted["cy"]) + dy
    except (KeyError, TypeError, ValueError):
        return None
    return shifted


def clip_bubble_mask(mask: dict | None, box: tuple[int, int, int, int]) -> dict | None:
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return None
    try:
        bx1, by1, bx2, by2 = (int(v) for v in box)
    except (TypeError, ValueError):
        return None
    if bx2 <= bx1 or by2 <= by1:
        return None
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for a, b, intervals in _mask_spans(mask, exact_rows=True):
        top, bottom = max(a, by1), min(b, by2)
        if bottom <= top:
            continue
        clipped = [(max(p, bx1), min(q, bx2)) for p, q in intervals
                   if min(q, bx2) > max(p, bx1)]
        if clipped:
            spans.append((top, bottom, clipped))
    if not spans:
        return None
    clipped_mask = _mask_from_spans(spans, mask)
    width = clipped_mask["bbox"][2] - clipped_mask["bbox"][0]
    height = clipped_mask["bbox"][3] - clipped_mask["bbox"][1]
    if width < 16 or height < 16:
        return None
    return clipped_mask


def bubble_mask_crop(mask: dict | None, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """Rasterize a verified bubble mask dict onto a uint8 (H, W) array aligned to `box`."""
    if (
        not isinstance(mask, dict)
        or mask.get("kind") != "bubble"
        or not _valid_mask_bbox(mask)
        or not (isinstance(mask.get("rows"), list) or isinstance(mask.get("pixel_spans"), list))
    ):
        return None
    try:
        bx1, by1, bx2, by2 = (int(v) for v in box)
    except (TypeError, ValueError):
        return None
    if bx2 <= bx1 or by2 <= by1:
        return None
    out = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    for a, b, intervals in _mask_spans(mask, exact_rows=True):
        top, bottom = max(a, by1), min(b, by2)
        if bottom <= top:
            continue
        for p, q in intervals:
            left, right = max(p, bx1), min(q, bx2)
            if right > left:
                out[top - by1:bottom - by1, left - bx1:right - bx1] = 255
    return out if out.any() else None


def _valid_mask_bbox(mask: dict) -> bool:
    bbox = mask.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    try:
        x1, y1, x2, y2 = (int(v) for v in bbox)
    except (TypeError, ValueError):
        return False
    return x2 > x1 and y2 > y1


# Exact-row spans per mask dict, cached across merge calls. Keyed by id()
# with a strong ref to the dict in the value (prevents id reuse); bounded.
# Cached span lists are only read by _rows_from_spans/_exact_spans.
_EXACT_SPANS_CACHE: OrderedDict = OrderedDict()
_EXACT_SPANS_CACHE_MAX = 512


def _mask_spans_exact_cached(mask: dict) -> list[tuple[int, int, list[tuple[int, int]]]]:
    key = id(mask)
    hit = _EXACT_SPANS_CACHE.get(key)
    if hit is not None and hit[0] is mask:
        _EXACT_SPANS_CACHE.move_to_end(key)
        return hit[1]
    spans = _mask_spans(mask, exact_rows=True)
    _EXACT_SPANS_CACHE[key] = (mask, spans)
    if len(_EXACT_SPANS_CACHE) > _EXACT_SPANS_CACHE_MAX:
        _EXACT_SPANS_CACHE.popitem(last=False)
    return spans


def merge_bubble_masks(masks: list[dict | None]) -> dict | None:
    usable = [
        m for m in masks
        if isinstance(m, dict)
        and m.get("kind") in ("bubble", "rect")
        and isinstance(m.get("rows"), list)
        and len(m["rows"]) == MASK_ROWS
        and _valid_mask_bbox(m)
    ]
    if not usable:
        return None
    if len(usable) == 1:
        return copy.deepcopy(usable[0])
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for mask in usable:
        spans.extend(_mask_spans_exact_cached(mask))
    xs = [v for _, _, intervals in spans for p, q in intervals for v in (p, q)]
    ys = [v for a, b, _ in spans for v in (a, b)]
    if not xs or not ys:
        return None
    bbox = (min(xs), min(ys), max(xs), max(ys))
    rows = _rows_from_spans(spans, bbox, inset=0)
    kind = "bubble" if any(m.get("kind") == "bubble" for m in usable) else "rect"
    seeds: list[tuple[int, int]] = []
    for m in usable:
        if "cx" not in m or "cy" not in m:
            continue
        try:
            mx, my = int(m["cx"]), int(m["cy"])
        except (TypeError, ValueError):
            continue
        if bbox[0] <= mx < bbox[2] and bbox[1] <= my < bbox[3]:
            seeds.append((mx, my))
    cx, cy = seeds[0] if seeds else ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
    return {"bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
            "cx": cx, "cy": cy, "rows": rows, "kind": kind,
            "pixel_spans": _exact_spans(spans, bbox)}
