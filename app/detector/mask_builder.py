
import numpy as np
import cv2

from app.detector.boxes import BubbleBox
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


from app.detector.rim_protect import (  # noqa: F401
    HARNESS_BUBBLE_RIM_GUARD_ENV,
    _border_ink_components,
    _bubble_interior_masks,
    bubble_border_protect_mask,
    bubble_interior_masks,
    bubble_rim_guard_enabled,
    clip_mask_to_bubble_borders,
    manual_mask_protect_mask,
)


def adaptive_dilate_mask(
    mask: np.ndarray,
    crop_img: np.ndarray | None = None,
    *,
    force_max_dilation: bool = False,
    allow_escalation: bool = True,
    base_kernel_size: int | None = None,
) -> np.ndarray:
    if not np.any(mask > 127):
        return mask

    base_k = int(base_kernel_size) if base_kernel_size is not None else MASK_DILATE_KERNEL_SIZE
    initial_k = (
        MASK_ADAPTIVE_DILATE_KERNEL_SIZE
        if force_max_dilation
        else base_k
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
            is_textured = border_std > MASK_ADAPTIVE_BORDER_STD_THRESHOLD and (
                border_mad > 8.0 or float(np.mean(np.abs(border_vals - border_med) > 18.0)) >= 0.20
            )
            if is_textured:
                if allow_escalation:
                    expanded_kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (
                            MASK_ADAPTIVE_DILATE_KERNEL_SIZE,
                            MASK_ADAPTIVE_DILATE_KERNEL_SIZE,
                        ),
                    )
                    dilated = cv2.dilate(mask, expanded_kernel, iterations=1)
                elif initial_k > 3:
                    # Non-compact art/screentone region: shrink to a 3x3 (1px) fringe
                    # instead of expanding 7x7/9x9 into halftone dots or line-ink.
                    tight_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    dilated = cv2.dilate(mask, tight_k, iterations=1)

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
        # Decide ink polarity using the confirmed mask inside sub so neither dark
        # panel art outside a white bubble (wide_sub) nor a dense black box on
        # white paper can flip invert backwards.
        sub_pos = sub > thresh
        mask_in_sub = mask[ly1:ly2, lx1:lx2] > 127
        if np.any(mask_in_sub) and np.any(~mask_in_sub):
            invert = float(np.mean(sub_pos[mask_in_sub])) < float(np.mean(sub_pos[~mask_in_sub]))
        else:
            invert = np.count_nonzero(sub_pos) > sub_pos.size / 2
        pad_x = max(32, int(0.25 * (rx2 - rx1)))
        pad_y = max(32, int(0.25 * (ry2 - ry1)))
        wx1, wy1 = max(0, rx1 - pad_x), max(0, ry1 - pad_y)
        wx2, wy2 = min(width, rx2 + pad_x), min(height, ry2 + pad_y)
        wide_sub = gray[wy1:wy2, wx1:wx2]
        wide_pos = wide_sub > thresh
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




def build_cluster_mask(
    image_shape: tuple[int, int],
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None = None,
    *,
    force_max_dilation: bool = False,
    repair_ink: bool = True,
    allow_dilation_escalation: bool = True,
    base_kernel_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    precise_mask = None
    precise_exact_mask = None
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
                if box.mask_source in ("panel_ink", "border_protected_display"):
                    if precise_exact_mask is None:
                        precise_exact_mask = np.zeros_like(mask)
                    dest = precise_exact_mask[y1:y2, x1:x2]
                    np.maximum(dest, src, out=dest)
                else:
                    if precise_mask is None:
                        precise_mask = np.zeros_like(mask)
                    dest = precise_mask[y1:y2, x1:x2]
                    np.maximum(dest, src, out=dest)
                continue
            if abs(float(getattr(box, "angle_deg", 0.0) or 0.0)) > 1.5 and crop_img is not None:
                # Slanted text: the CTD letters mask samples the strokes
                # sparsely, so the stored mask misses stroke cores and
                # LaMa reconstructs the glyphs from what remains. Union
                # foreground ink near the letters seed (same expansion
                # the cleanup verifier uses) so coverage is complete.
                from app.render.source_size import _foreground_ink

                window = crop_img[y1:y2, x1:x2]
                if window.size:
                    gray_w = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY) if window.ndim == 3 else window
                    fg = _foreground_ink(gray_w) > 0
                    letters = getattr(box, "letters", None)
                    if letters is not None and np.asarray(letters).shape == box.mask.shape:
                        seed = np.asarray(letters, dtype=bool)[y1 - box.y1:y2 - box.y1, x1 - box.x1:x2 - box.x1]
                    else:
                        seed = src > 127
                    if np.any(seed) and np.any(fg):
                        # Component-level inclusion: take glyph components touched
                        # by the seed halo, but cap component size and edge contact
                        # so touching a bubble rim/panel border/hair line doesn't
                        # swallow the entire connected art stroke.
                        halo = cv2.dilate(seed.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                        _n, labels, cstats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
                        touched = np.unique(labels[halo & fg])
                        seed_area = max(1, int(np.count_nonzero(seed)))
                        win_h, win_w = fg.shape
                        max_cc_area = max(400, 4 * seed_area)
                        extra = np.zeros_like(fg)
                        for cid in touched:
                            if cid <= 0:
                                continue
                            cx, cy, cw, ch, carea = (int(v) for v in cstats[int(cid)])
                            edge_hits = (
                                int(cx <= 0) + int(cy <= 0)
                                + int(cx + cw >= win_w) + int(cy + ch >= win_h)
                            )
                            comp_m = labels == cid
                            if carea <= max_cc_area and edge_hits < 2:
                                extra |= comp_m
                            else:
                                extra |= comp_m & halo
                        if np.any(extra):
                            src = np.maximum(src, (extra.astype(np.uint8) * 255))
            if box.letters is not None:
                l_arr = np.asarray(box.letters)
                if l_arr.shape == (box_h, box_w):
                    l_src = np.where(
                        l_arr[y1 - box.y1:y2 - box.y1, x1 - box.x1:x2 - box.x1] > 0,
                        np.uint8(255),
                        np.uint8(0),
                    )
                    src = np.maximum(src, l_src)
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
        allow_escalation=True if force_max_dilation else allow_dilation_escalation,
        base_kernel_size=base_kernel_size,
    )
    if precise_mask is not None:
        # Precise ink sources start from tight ~1px Otsu masks (expand_local_ink);
        # give them a surgical 5x5 (~2px) halo dilation so screentone/gradient anti-aliasing is covered.
        precise_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        precise_dilated = cv2.dilate(precise_mask, precise_kernel, iterations=1)
        np.maximum(mask, precise_dilated, out=mask)
    if precise_exact_mask is not None:
        np.maximum(mask, precise_exact_mask, out=mask)
    # Final rim barrier: compute protect_mask ONCE, clip destructive mask, and
    # return both so downstream LaMa/flat-interior fillers never recompute it.
    protect_mask = None
    if bubble_rim_guard_enabled(True) and crop_img is not None and np.any(mask > 127):
        protect_mask = bubble_border_protect_mask(mask.shape[:2], boxes, crop_img)
        if protect_mask is not None and np.any(protect_mask):
            mask = mask.copy()
            mask[protect_mask] = 0
    return mask, protect_mask


_bubble_interior_masks = bubble_interior_masks


def build_mask(
    image_shape: tuple[int, int],
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None = None,
    *,
    force_max_dilation: bool = False,
    repair_ink: bool = True,
    allow_dilation_escalation: bool = True,
    base_kernel_size: int | None = None,
) -> np.ndarray:
    mask, _protect = build_cluster_mask(
        image_shape,
        boxes,
        crop_img,
        force_max_dilation=force_max_dilation,
        repair_ink=repair_ink,
        allow_dilation_escalation=allow_dilation_escalation,
        base_kernel_size=base_kernel_size,
    )
    return mask
