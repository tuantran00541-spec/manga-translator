import os

import numpy as np
import cv2

from app.detector.boxes import BubbleBox
from app.detector.bubble_mask import mask_row_spans
from app.detector.ink_mask import PRECISE_INK_MASK_SOURCES, expand_local_ink, fills_rectangle, flat_background_ink
from app.parameters import DETECTOR_CONFIDENCE_MAX
from app.logging_config import logger
from app.parameters import (
    MANUAL_CONFIDENCE_SENTINEL,
    MASK_ADAPTIVE_BORDER_STD_THRESHOLD,
    MASK_ADAPTIVE_DILATE_KERNEL_SIZE,
    MASK_DILATE_KERNEL_SIZE,
    MASK_EXPAND,
)

AUTO_DESTRUCTIVE_MASK_SOURCES = frozenset(
    {"text_segmenter", "bubble_flat_contrast", "border_protected_display"}
)

# Harness ablation switch for closed-bubble rim barrier (GOAT removal path:
# disable via MANGA_HARNESS_BUBBLE_RIM_GUARD=0 to measure paired ON vs OFF).
HARNESS_BUBBLE_RIM_GUARD_ENV = "MANGA_HARNESS_BUBBLE_RIM_GUARD"


def bubble_rim_guard_enabled(profile_flag: bool) -> bool:
    """Resolve the closed-bubble rim barrier state with an explicit env ablation override."""
    raw = os.environ.get(HARNESS_BUBBLE_RIM_GUARD_ENV, "").strip().lower()
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return bool(profile_flag)


def adaptive_dilate_mask(
    mask: np.ndarray,
    crop_img: np.ndarray | None = None,
    *,
    force_max_dilation: bool = False,
) -> np.ndarray:
    if not np.any(mask > 127):
        return mask

    initial_k = (
        MASK_ADAPTIVE_DILATE_KERNEL_SIZE
        if force_max_dilation
        else MASK_DILATE_KERNEL_SIZE
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (initial_k, initial_k))
    dilated = cv2.dilate(mask, kernel, iterations=1)

    if force_max_dilation:
        return dilated

    if crop_img is not None and crop_img.ndim >= 2:
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) if crop_img.ndim == 3 else crop_img
        dilated_u8 = (dilated > 127).astype(np.uint8)
        border_bool = (cv2.dilate(dilated_u8, np.ones((3, 3), np.uint8)) > 0) & (dilated_u8 == 0)
        if np.any(border_bool):
            border_vals = gray[border_bool].astype(np.float32)
            border_std = float(border_vals.std())
            border_med = float(np.median(border_vals))
            border_mad = 1.4826 * float(np.median(np.abs(border_vals - border_med)))
            # Only escalate dilation when pervasive fringe/texture surrounds the mask rather than
            # a small section grazing a speech-bubble border while >80% of the rim is clean flat paper.
            if border_std > MASK_ADAPTIVE_BORDER_STD_THRESHOLD and (
                border_mad > 8.0 or float(np.mean(np.abs(border_vals - border_med) > 18.0)) >= 0.20
            ):
                expanded_kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (
                        MASK_ADAPTIVE_DILATE_KERNEL_SIZE,
                        MASK_ADAPTIVE_DILATE_KERNEL_SIZE,
                    ),
                )
                dilated = cv2.dilate(mask, expanded_kernel, iterations=1)

    return dilated


def _repair_mask_from_ink(
    mask: np.ndarray,
    crop_img: np.ndarray | None,
    box_rects: list[tuple[int, int, int, int]],
) -> np.ndarray:
    if crop_img is None:
        logger.warning("Skipping mask repair from ink: no crop image")
        return mask
    if not box_rects or not np.any(mask > 127):
        return mask
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) if crop_img.ndim == 3 else crop_img
    if gray.shape[:2] != mask.shape[:2]:
        return mask
    height, width = gray.shape
    ink = np.zeros_like(gray)
    for rx1, ry1, rx2, ry2 in box_rects:
        lx1, ly1 = max(0, rx1 - 6), max(0, ry1 - 6)
        lx2, ly2 = min(width, rx2 + 6), min(height, ry2 + 6)
        if lx2 <= lx1 or ly2 <= ly1:
            continue
        sub = gray[ly1:ly2, lx1:lx2]
        thresh, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        pad_x = max(32, int(0.25 * (rx2 - rx1)))
        pad_y = max(32, int(0.25 * (ry2 - ry1)))
        wx1, wy1 = max(0, rx1 - pad_x), max(0, ry1 - pad_y)
        wx2, wy2 = min(width, rx2 + pad_x), min(height, ry2 + pad_y)
        wide_sub = gray[wy1:wy2, wx1:wx2]
        wide_pos = wide_sub > thresh
        invert = np.count_nonzero(wide_pos) > wide_pos.size / 2
        wide_ink = (~wide_pos) if invert else wide_pos
        ink[wy1:wy2, wx1:wx2] = np.maximum(ink[wy1:wy2, wx1:wx2], wide_ink.astype(np.uint8) * 255)
    if not np.any(ink):
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    near_mask = cv2.dilate((mask > 127).astype(np.uint8), kernel) > 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    repair = np.zeros_like(mask)
    collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    fringe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for label, (x, y, w, h, area) in enumerate(
            (tuple(int(v) for v in row) for row in stats[1:]), start=1):
        if area < 12:
            continue
        if not any(_component_in_box(x, y, w, h, rect) for rect in box_rects):
            continue
        if any(_is_frame_component(w, h, area, rect) for rect in box_rects):
            continue
        footprint = np.s_[y:y + h, x:x + w]
        component = labels[footprint] == label
        nearby = np.count_nonzero(component & near_mask[footprint])
        if not nearby:
            continue
        anchored = np.count_nonzero(component & (mask[footprint] > 127))
        if anchored == area:
            continue
        if anchored >= .20 * area and nearby >= .90 * area:
            repair[footprint][component] = 255
            continue

        # An unconfirmed component needs a locally observed flat background.
        ys = slice(max(0, y - 6), min(height, y + h + 6))
        xs = slice(max(0, x - 6), min(width, x + w + 6))
        part = (labels[ys, xs] == label).astype(np.uint8)
        rim = ((cv2.dilate(part, collar) > 0) & (cv2.dilate(part, fringe) == 0) & (mask[ys, xs] <= 127))
        paper = rim & (ink[ys, xs] == 0)
        if np.count_nonzero(paper) < max(24, .72 * np.count_nonzero(rim)):
            continue
        local = crop_img[ys, xs].astype(np.int16)
        values = local[paper]
        background = np.median(values, axis=0)
        difference = np.abs(values - background)
        if difference.ndim == 2:
            difference = difference.max(axis=1)
        if np.mean(difference <= 11) < .90:
            continue
        repair[ys, xs][part != 0] = 255
    if np.any(repair > 127):
        mask = np.maximum(mask, cv2.dilate(repair, fringe, iterations=1))
    return mask


def _component_in_box(x: int, y: int, w: int, h: int,
                      rect: tuple[int, int, int, int]) -> bool:
    bx1, by1, bx2, by2 = rect
    margin = 0.03 * min(bx2 - bx1, by2 - by1)
    return (w <= (bx2 - bx1) + 2 * margin and h <= (by2 - by1) + 2 * margin
            and x >= bx1 - margin and y >= by1 - margin
            and x + w <= bx2 + margin and y + h <= by2 + margin)


def _is_frame_component(w: int, h: int, area: int,
                        rect: tuple[int, int, int, int]) -> bool:
    rw = max(1, rect[2] - rect[0])
    rh = max(1, rect[3] - rect[1])
    long_side = max(w, h)
    if long_side >= 0.85 * max(rw, rh) and area < 0.30 * w * h:
        return True
    if rw < 240 and rh < 200:
        return False
    if long_side > 300:
        return True
    return long_side > 180 and area < 0.35 * w * h


def _rectangle_fallback_allowed(box: BubbleBox) -> bool:
    explicit = getattr(box, "allow_rectangle_fallback", None)
    if explicit is not None:
        return bool(explicit)
    return (
        DETECTOR_CONFIDENCE_MAX < MANUAL_CONFIDENCE_SENTINEL
        and float(box.confidence) >= MANUAL_CONFIDENCE_SENTINEL
    )


def is_destructive_box_authorized(box: BubbleBox) -> bool:
    return bool(
        getattr(box, "safe_to_inpaint", False)
        or _rectangle_fallback_allowed(box)
    )


def _bubble_interior_masks(
    image_shape: tuple[int, int], bmask: dict
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (eroded_safe, raw_interior) boolean masks for any verified closed bubble_mask."""
    bbox = bmask.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    bx1, by1, bx2, by2 = (int(v) for v in bbox)
    bw, bh = bx2 - bx1, by2 - by1
    if bw <= 0 or bh <= 0:
        return None
    h, w = image_shape
    rx1, ry1 = max(0, bx1), max(0, by1)
    rx2, ry2 = min(w, bx2), min(h, by2)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    local = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
    exact = bmask.get("pixel_spans")
    if isinstance(exact, list) and exact:
        for span in exact:
            try:
                ya, yb, runs = int(span[0]), int(span[1]), span[2]
            except (TypeError, ValueError, IndexError):
                continue
            y_lo = max(ry1, by1 + ya)
            y_hi = min(ry2, by1 + yb)
            if y_hi <= y_lo:
                continue
            for p, q in runs:
                sa = max(rx1, bx1 + int(p))
                sb = min(rx2, bx1 + int(q))
                if sb > sa:
                    local[y_lo - ry1:y_hi - ry1, sa - rx1:sb - rx1] = 255
    else:
        for y in range(ry1, ry2):
            for a, b in mask_row_spans(bmask, y):
                sa = max(rx1, int(a))
                sb = min(rx2, int(b))
                if sb > sa:
                    local[y - ry1, sa - rx1:sb - rx1] = 255
    raw_local = local > 0
    if not np.any(raw_local):
        return None
    eroded = cv2.erode(local, np.ones((3, 3), dtype=np.uint8)) > 0
    if not np.any(eroded):
        return None
    full_safe = np.zeros((h, w), dtype=bool)
    full_safe[ry1:ry2, rx1:rx2] = eroded
    full_raw = np.zeros((h, w), dtype=bool)
    full_raw[ry1:ry2, rx1:rx2] = raw_local
    return full_safe, full_raw


def _ring_only_ink(comp: np.ndarray) -> np.ndarray:
    """Keep only component ink near the boundary of its filled shape.

    A bubble outline merged with letter strokes forms one component; the
    outline ink hugs the filled shape's boundary while letters sit deeper
    inside. Restricting protection to a boundary band keeps stray letter
    ink (e.g. a line the letters mask missed) paintable.
    """
    # Pad so the flood seed is guaranteed background even when the
    # component touches its bbox edge (spike tips do).
    padded = np.pad(comp.astype(np.uint8), 3)
    ff = padded.copy()
    ff_mask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 2)
    filled = (ff != 2)[3:-3, 3:-3]
    # Outline ink straddles the filled boundary (~2px inside); a thin
    # inner band keeps it while letter strokes sitting deeper inside
    # (ghost line bottoms merged into the outline component) stay
    # paintable.
    outer = cv2.dilate(filled.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    inner = cv2.erode(filled.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return comp & outer & ~inner


def bubble_border_band(
    image_shape: tuple[int, int], bmask: dict, gray: np.ndarray | None
) -> np.ndarray | None:
    """Return the bubble outline ink band that destructive masks must not paint.

    The band is the contour ring of the verified bubble interior (dilated minus
    eroded by 4px), filtered to pixels that contrast with the interior fill
    (dark ink on a bright bubble, light ink on a dark bubble), dilated by 1px
    to cover anti-aliased fringe. Returns None when the interior is invalid or
    no grayscale evidence is available.
    """
    if gray is None or gray.shape[:2] != tuple(image_shape):
        return None
    pair = _bubble_interior_masks(image_shape, bmask)
    if pair is None:
        return None
    _safe, raw = pair
    raw_u8 = raw.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ring = (cv2.dilate(raw_u8, kernel) > 0) & (cv2.erode(raw_u8, kernel) == 0)
    if not np.any(ring):
        return None
    interior_vals = gray[raw]
    if interior_vals.size < 64:
        return None
    interior_med = float(np.median(interior_vals))
    if interior_med >= 110.0:
        ink = ring & (gray < interior_med - 60.0)
    else:
        ink = ring & (gray > interior_med + 60.0)
    if int(np.count_nonzero(ink)) < 24:
        return None
    # Spiky/shout bubbles: the verified interior stops short of the spike
    # tips, so the ring misses outline ink out on the spikes. The outline
    # is one connected ink component touching the ring; extend protection
    # to the whole component (bounded to a dilated neighbourhood of the
    # interior so unrelated art ink stays paintable).
    near = cv2.dilate(raw_u8, np.ones((41, 41), dtype=np.uint8)) > 0
    if interior_med >= 110.0:
        near_ink = near & (gray < interior_med - 60.0)
    else:
        near_ink = near & (gray > interior_med + 60.0)
    n_comp, labels = cv2.connectedComponents(near_ink.astype(np.uint8), connectivity=8)
    if n_comp > 1:
        touching = np.unique(labels[ink])
        touching = touching[touching > 0]
        for lab in touching:
            ink = ink | _ring_only_ink(labels == lab)
    # 4px dilation covers anti-aliased fringe plus composite feather bleed
    # (manual-mask feather radius is 3px).
    band = cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0
    return band


def _border_ink_components(gray: np.ndarray, region: np.ndarray, letters: np.ndarray | None) -> np.ndarray:
    """Protect ring-like ink components (bubble outlines) inside ``region``.

    Used when no verified bubble interior exists (rect-kind boxes, manual
    masks). A bubble outline is one large component spanning its bbox on at
    least three sides with low fill; letters and SFX strokes are small or
    compact components and stay paintable.
    """
    protected = np.zeros(gray.shape[:2], dtype=bool)
    if not np.any(region):
        return protected
    region_vals = gray[region]
    if region_vals.size < 64:
        return protected
    med = float(np.median(region_vals))
    ink = region & (gray < med - 60.0) if med >= 110.0 else region & (gray > med + 60.0)
    if int(np.count_nonzero(ink)) < 80:
        return protected
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 80 or w < 40 or h < 40:
            continue
        if area / float(w * h) > 0.4:
            continue
        comp = labels[y:y + h, x:x + w] == i
        sides = 0
        if np.any(comp[:3, :]):
            sides += 1
        if np.any(comp[-3:, :]):
            sides += 1
        if np.any(comp[:, :3]):
            sides += 1
        if np.any(comp[:, -3:]):
            sides += 1
        if sides < 3:
            continue
        if letters is not None:
            overlap = int(np.count_nonzero(comp & letters[y:y + h, x:x + w]))
            if overlap > 0.25 * area:
                continue
        protected[y:y + h, x:x + w] |= _ring_only_ink(comp)
    if np.any(protected):
        protected = cv2.dilate(protected.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0
        if letters is not None:
            letter_core = cv2.dilate(letters.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
            protected &= ~letter_core
    return protected


def bubble_border_protect_mask(
    image_shape: tuple[int, int],
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None,
) -> np.ndarray | None:
    """Boolean mask of bubble outline ink that destructive painting must skip.

    Covers verified bubble interiors (contour ink band) and ring-like outline
    components near rect-kind boxes. Letter-core pixels stay paintable.
    Returns None when no grayscale evidence is available.
    """
    if crop_img is None:
        return None
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) if crop_img.ndim == 3 else crop_img
    if gray.shape[:2] != tuple(image_shape):
        return None
    mask_shape = tuple(image_shape)
    protected = np.zeros(mask_shape, dtype=bool)
    letters_union = np.zeros(mask_shape, dtype=bool)
    rect_region = np.zeros(mask_shape, dtype=bool)
    def _place_letters(target: np.ndarray, box) -> None:
        letters = getattr(box, "letters", None)
        if letters is None:
            return
        arr = np.asarray(letters)
        if arr.shape != (box.y2 - box.y1, box.x2 - box.x1):
            return
        # Boxes may extend past the crop (neighbour-hole masks); clip both
        # the target window and the matching letters sub-window.
        ty1, ty2 = max(0, box.y1), min(mask_shape[0], box.y2)
        tx1, tx2 = max(0, box.x1), min(mask_shape[1], box.x2)
        if ty2 <= ty1 or tx2 <= tx1:
            return
        sy1, sx1 = ty1 - box.y1, tx1 - box.x1
        target[ty1:ty2, tx1:tx2] |= arr[sy1:sy1 + (ty2 - ty1), sx1:sx1 + (tx2 - tx1)] > 0

    for box in boxes:
        _place_letters(letters_union, box)
        bmask = getattr(box, "bubble_mask", None)
        if not isinstance(bmask, dict) or bmask.get("kind") != "bubble":
            # Rect-kind / unverified boxes: guard ring-like outline ink near
            # the box so a spilling mask cannot eat an unverified rim.
            x1 = max(0, box.x1 - 12)
            y1 = max(0, box.y1 - 12)
            x2 = min(mask_shape[1], box.x2 + 12)
            y2 = min(mask_shape[0], box.y2 + 12)
            rect_region[y1:y2, x1:x2] = True
            continue
        band = bubble_border_band(mask_shape, bmask, gray)
        if band is None:
            continue
        pair = _bubble_interior_masks(mask_shape, bmask)
        if pair is not None:
            _safe, raw = pair
            core = np.zeros(mask_shape, dtype=bool)
            _place_letters(core, box)
            if np.any(core):
                band = band & ~(core & raw)
        protected |= band
    if np.any(rect_region):
        protected |= _border_ink_components(gray, rect_region, letters_union)
    return protected


def protect_bubble_borders(
    mask: np.ndarray,
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None,
    *,
    enabled: bool,
) -> np.ndarray:
    """Zero mask pixels that would paint over verified bubble outline ink."""
    if not enabled or crop_img is None or not np.any(mask > 127):
        return mask
    protected = bubble_border_protect_mask(mask.shape[:2], boxes, crop_img)
    if protected is not None and np.any(protected):
        mask = mask.copy()
        mask[protected] = 0
    return mask


def build_mask(
    image_shape: tuple[int, int],
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None = None,
    *,
    force_max_dilation: bool = False,
    repair_ink: bool = True,
    clamp_compact_bubbles: bool = False,
) -> np.ndarray:
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    compact_mask = None
    compact_safe = None
    precise_mask = None
    box_rects: list[tuple[int, int, int, int]] = []

    for box in boxes:
        box_w = box.x2 - box.x1
        box_h = box.y2 - box.y1
        if box_w <= 0 or box_h <= 0:
            continue

        if not is_destructive_box_authorized(box):
            logger.warning(
                "Skipping non-authorized destructive mask for box ({}, {}, {}, {}){}",
                box.x1,
                box.y1,
                box.x2,
                box.y2,
                " — its segmentation mask is dropped with it" if box.mask is not None else "",
            )
            continue

        if box.mask is not None:
            if box.mask.shape != (box_h, box_w):
                logger.warning(
                    "Rejecting mismatched box mask from {} to ({}, {}) at ({}, {}, {}, {})",
                    box.mask.shape,
                    box_h,
                    box_w,
                    box.x1,
                    box.y1,
                    box.x2,
                    box.y2,
                )
                # An unknown coordinate transform must never stretch destructive evidence.
                continue

        if box.mask is not None:
            x1 = max(0, box.x1)
            y1 = max(0, box.y1)
            x2 = min(w, box.x2)
            y2 = min(h, box.y2)
            if x2 <= x1 or y2 <= y1:
                continue
            src = box.mask[y1 - box.y1:y2 - box.y1, x1 - box.x1:x2 - box.x1]
            precise = box.mask_source in PRECISE_INK_MASK_SOURCES or box.mask_source == "border_protected_display"
            if (box.source_role == box.mask_source == "text_segmenter"
                    and not _rectangle_fallback_allowed(box) and fills_rectangle(box.mask)):
                letters = getattr(box, "letters", None)
                if letters is not None and np.asarray(letters).shape == box.mask.shape:
                    lsrc = np.asarray(letters, dtype=bool)[y1 - box.y1:y2 - box.y1, x1 - box.x1:x2 - box.x1]
                    if np.any(lsrc) and not fills_rectangle(lsrc):
                        cand = expand_local_ink(lsrc)
                        src = cand if not fills_rectangle(cand) else (lsrc.astype(np.uint8) * 255)
                        precise = True
                if not precise:
                    ink = flat_background_ink(crop_img[y1:y2, x1:x2]) if crop_img is not None else None
                    if ink is None:
                        continue
                    src = expand_local_ink(ink)
                    if fills_rectangle(src):
                        continue
                    precise = True
            if precise:
                if precise_mask is None:
                    precise_mask = np.zeros_like(mask)
                dest = precise_mask[y1:y2, x1:x2]
                np.maximum(dest, src, out=dest)
                continue
            bmask = getattr(box, "bubble_mask", None)
            placed_compact = False
            if (
                bubble_rim_guard_enabled(clamp_compact_bubbles)
                and isinstance(bmask, dict)
                and bmask.get("kind") == "bubble"
            ):
                pair = _bubble_interior_masks((h, w), bmask)
                src_bool = src > 127
                if pair is not None and np.any(src_bool):
                    safe, raw_inter = pair
                    safe_crop = safe[y1:y2, x1:x2]
                    raw_crop = raw_inter[y1:y2, x1:x2]
                    inside_share = float(np.count_nonzero(src_bool & safe_crop)) / float(np.count_nonzero(src_bool))
                    # The interior is trustworthy when the letter core mostly sits
                    # inside it. Do NOT gate on inside_share: the cases where the
                    # raw mask spills furthest outside the interior (text hard
                    # against the rim) are exactly the ones that need clamping —
                    # gating on inside_share >= 0.72 disabled protection there
                    # and the rim was painted away (Star ch.27 slices 24/68).
                    core_ok = True
                    lsrc = None
                    letters = getattr(box, "letters", None)
                    if letters is not None and np.asarray(letters).shape == box.mask.shape:
                        lsrc = np.asarray(letters, dtype=bool)[y1 - box.y1:y2 - box.y1, x1 - box.x1:x2 - box.x1]
                        if np.any(lsrc):
                            core_share = float(np.count_nonzero(lsrc & raw_crop)) / float(np.count_nonzero(lsrc))
                            core_ok = core_share >= 0.5
                    else:
                        core_ok = inside_share >= 0.5
                    if core_ok:
                        if compact_mask is None:
                            compact_mask = np.zeros((h, w), dtype=np.uint8)
                            compact_safe = np.zeros((h, w), dtype=bool)
                        clamped_src = np.where(safe_crop, src, 0)
                        if lsrc is not None and np.any(lsrc):
                            protected_core = lsrc & raw_crop
                            clamped_src = np.where(protected_core, 255, clamped_src)
                            compact_safe[y1:y2, x1:x2] |= protected_core
                        cdest = compact_mask[y1:y2, x1:x2]
                        compact_mask[y1:y2, x1:x2] = np.maximum(cdest, clamped_src)
                        compact_safe |= safe
                        placed_compact = True
            if not placed_compact:
                dest = mask[y1:y2, x1:x2]
                mask[y1:y2, x1:x2] = np.maximum(dest, src)
                box_rects.append((max(0, box.x1), max(0, box.y1), min(w, box.x2), min(h, box.y2)))
        else:
            if not _rectangle_fallback_allowed(box):
                logger.warning(
                    "Skipping unsafe rectangle fallback for detector box ({}, {}, {}, {}): segmentation mask is missing",
                    box.x1,
                    box.y1,
                    box.x2,
                    box.y2,
                )
                continue
            logger.warning(
                "Using explicit rectangle fallback mask for manual box ({}, {}, {}, {})",
                box.x1,
                box.y1,
                box.x2,
                box.y2,
            )
            x1 = max(0, box.x1 - MASK_EXPAND)
            y1 = max(0, box.y1 - MASK_EXPAND)
            x2 = min(w, box.x2 + MASK_EXPAND)
            y2 = min(h, box.y2 + MASK_EXPAND)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            box_rects.append((x1, y1, x2, y2))

    if repair_ink:
        mask = _repair_mask_from_ink(mask, crop_img, box_rects)

    mask = adaptive_dilate_mask(
        mask,
        crop_img,
        force_max_dilation=force_max_dilation,
    )
    if compact_mask is not None and compact_safe is not None:
        compact_dilated = adaptive_dilate_mask(
            compact_mask,
            crop_img,
            force_max_dilation=force_max_dilation,
        )
        compact_dilated[~compact_safe] = 0
        np.maximum(mask, compact_dilated, out=mask)
    if precise_mask is not None:
        np.maximum(mask, precise_mask, out=mask)
    # Final rim barrier: no destructive path (clamped, repaired, precise, or
    # rect-kind neighbours) may paint over verified bubble outline ink.
    mask = protect_bubble_borders(
        mask, boxes, crop_img, enabled=bubble_rim_guard_enabled(clamp_compact_bubbles)
    )
    return mask
