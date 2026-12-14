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


def _rasterize_bubble_interior(shape: tuple[int, int], bmask: dict) -> np.ndarray:
    h, w = shape
    out = np.zeros((h, w), dtype=np.uint8)
    try:
        _, y1, _, y2 = (int(v) for v in bmask["bbox"])
    except (KeyError, TypeError, ValueError):
        return out
    for y in range(max(0, y1), min(h, y2)):
        for a, b in mask_row_spans(bmask, y):
            aa, bb = max(0, int(a)), min(w, int(b))
            if bb > aa:
                out[y, aa:bb] = 1
    return out


def _expand_bubble_blur_halo(
    mask: np.ndarray,
    crop_img: np.ndarray | None,
    bubble_masks: list[dict],
) -> np.ndarray:
    """Capture faint motion-blur / drop-shadow ghosting strictly inside flat bubble interiors."""
    if crop_img is None or not bubble_masks or not np.any(mask > 127):
        return mask
    h, w = mask.shape[:2]
    if crop_img.shape[:2] != (h, w):
        return mask

    seen_bboxes: set[tuple[int, int, int, int]] = set()
    erode_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    erode_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    dilate_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilate_7 = np.ones((7, 7), np.uint8)
    dilate_5 = np.ones((5, 5), np.uint8)

    for bmask in bubble_masks:
        if not isinstance(bmask, dict) or bmask.get("kind") != "bubble":
            continue
        try:
            key = tuple(int(v) for v in bmask["bbox"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(key) != 4 or key in seen_bboxes:
            continue
        seen_bboxes.add(key)

        interior = _rasterize_bubble_interior((h, w), bmask)
        if int(interior.sum()) < 200:
            continue
        safe_interior = cv2.erode(interior, erode_11, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if int(safe_interior.sum()) < 120:
            continue

        seed = (mask > 127) & safe_interior
        if not seed.any():
            continue

        inner_core = cv2.erode(safe_interior.astype(np.uint8), erode_17, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        rim = safe_interior & ~inner_core & ~(cv2.dilate(seed.astype(np.uint8), dilate_7) > 0)
        if int(rim.sum()) < 40:
            continue

        if crop_img.ndim == 3:
            rim_px = crop_img[rim].astype(np.int16)
            bg = np.rint(np.median(rim_px, axis=0)).astype(np.int16)
            rim_diff = np.max(np.abs(rim_px - bg), axis=1)
            diff_map = np.max(np.abs(crop_img.astype(np.int16) - bg), axis=2)
        else:
            rim_px = crop_img[rim].astype(np.int16)
            bg = int(round(float(np.median(rim_px))))
            rim_diff = np.abs(rim_px - bg)
            diff_map = np.abs(crop_img.astype(np.int16) - bg)

        non_seed = safe_interior & ~seed
        if int(non_seed.sum()) < 40:
            continue
        if float(np.mean(rim_diff <= 14)) < 0.78 or float(np.mean(diff_map[non_seed] <= 14)) < 0.40:
            continue

        # Protect any border/artwork pixels connected to outside safe_interior.
        strong = (diff_map >= 65) | ~safe_interior
        _, lbl_s = cv2.connectedComponents(strong.astype(np.uint8), connectivity=8)
        outside_labels = np.unique(lbl_s[~safe_interior])
        outside_labels = outside_labels[outside_labels > 0]
        if outside_labels.size:
            border_art = np.isin(lbl_s, outside_labels)
            protected = cv2.dilate(border_art.astype(np.uint8), dilate_9) > 0
        else:
            protected = ~safe_interior

        writable = safe_interior & ~protected
        if not writable.any():
            continue

        ys, xs = np.nonzero(seed)
        seed_h = max(24, int(ys.max()) - int(ys.min()) + 1)
        pad_y = max(72, min(160, int(round(seed_h * 2.2))))
        pad_x = max(48, min(120, int(round(seed_h * 1.2))))
        corridor = np.zeros((h, w), dtype=bool)
        corridor[
            max(0, int(ys.min()) - pad_y):min(h, int(ys.max()) + pad_y + 1),
            max(0, int(xs.min()) - pad_x):min(w, int(xs.max()) + pad_x + 1),
        ] = True

        faint = (diff_map >= 8) & writable & corridor
        if not faint.any():
            continue

        near_seed = cv2.dilate(seed.astype(np.uint8), dilate_5) > 0
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(faint.astype(np.uint8), connectivity=8)
        halo = np.zeros((h, w), dtype=np.uint8)
        for lid in range(1, n_cc):
            if int(st[lid, cv2.CC_STAT_AREA]) < 8:
                continue
            comp = lbl == lid
            # Accept faint motion-blur/glow blobs (median diff < 110) or fringes attached to confirmed text;
            # leave unrelated dark standalone ink/SFX untouched.
            if float(np.median(diff_map[comp])) < 110.0 or np.any(comp & near_seed):
                halo[comp] = 255
        if not halo.any():
            continue

        halo = cv2.dilate(halo, dilate_9)
        halo[~writable] = 0
        mask = np.maximum(mask, halo)

    return mask


def _bubble_interior_safe_mask(image_shape: tuple[int, int], bmask: dict) -> np.ndarray | None:
    """Return an eroded interior boolean mask for a compact closed bubble_mask."""
    bbox = bmask.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    bx1, by1, bx2, by2 = (int(v) for v in bbox)
    bw, bh = bx2 - bx1, by2 - by1
    if bw <= 0 or bh <= 0 or min(bw, bh) > 220:
        return None
    h, w = image_shape
    rx1, ry1 = max(0, bx1), max(0, by1)
    rx2, ry2 = min(w, bx2), min(h, by2)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    local = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
    for y in range(ry1, ry2):
        for a, b in mask_row_spans(bmask, y):
            sa = max(rx1, int(a))
            sb = min(rx2, int(b))
            if sb > sa:
                local[y - ry1, sa - rx1:sb - rx1] = 255
    eroded = cv2.erode(local, np.ones((3, 3), dtype=np.uint8)) > 0
    if not np.any(eroded):
        return None
    full = np.zeros((h, w), dtype=bool)
    full[ry1:ry2, rx1:rx2] = eroded
    return full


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
    bubble_masks: list[dict] = []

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
            if isinstance(bmask, dict) and bmask.get("kind") == "bubble":
                if clamp_compact_bubbles:
                    safe = _bubble_interior_safe_mask((h, w), bmask)
                    src_bool = src > 127
                    if safe is not None and np.any(src_bool):
                        inside_share = float(np.count_nonzero(src_bool & safe[y1:y2, x1:x2])) / float(np.count_nonzero(src_bool))
                        if inside_share >= 0.72:
                            if compact_mask is None:
                                compact_mask = np.zeros((h, w), dtype=np.uint8)
                                compact_safe = np.zeros((h, w), dtype=bool)
                            cdest = compact_mask[y1:y2, x1:x2]
                            compact_mask[y1:y2, x1:x2] = np.maximum(cdest, np.where(safe[y1:y2, x1:x2], src, 0))
                            compact_safe |= safe
                            placed_compact = True
                bubble_masks.append(bmask)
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
    if repair_ink and bubble_masks:
        mask = _expand_bubble_blur_halo(mask, crop_img, bubble_masks)
    if precise_mask is not None:
        np.maximum(mask, precise_mask, out=mask)
    return mask
