import os
from dataclasses import dataclass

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


@dataclass(frozen=True)
class _BandGeometry:
    """Centralized pixel radii & kernel sizes for bubble-border band protection."""

    ring_outer_k: int = 15
    ring_inner_k: int = 19
    roi_margin: int = 64
    seed_ring_k: int = 9
    exterior_outer_k: int = 41
    exterior_inner_k: int = 15
    near_raw_k: int = 81
    max_rim_attach_dist: int = 14
    thin_stroke_dist: int = 5
    protect_dilate_k: int = 13


_BAND = _BandGeometry()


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
    # All band evidence lives within dilate(raw, 61) plus the exterior
    # annulus (dilate 41); computing on a cropped window keeps the result
    # identical while avoiding full-page morphology per bubble.
    ys, xs = np.nonzero(raw)
    if ys.size == 0:
        return None
    margin = _BAND.roi_margin
    cy1 = max(0, int(ys.min()) - margin)
    cy2 = min(image_shape[0], int(ys.max()) + margin + 1)
    cx1 = max(0, int(xs.min()) - margin)
    cx2 = min(image_shape[1], int(xs.max()) + margin + 1)
    raw_c = raw[cy1:cy2, cx1:cx2]
    gray_c = gray[cy1:cy2, cx1:cx2]
    band_c = _bubble_border_band_cropped(raw_c, gray_c)
    if band_c is None:
        return None
    band = np.zeros(image_shape, dtype=bool)
    band[cy1:cy2, cx1:cx2] = band_c
    return band


def _bubble_border_band_cropped(raw: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
    raw_u8 = raw.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_BAND.seed_ring_k, _BAND.seed_ring_k))
    ring = (cv2.dilate(raw_u8, kernel) > 0) & (cv2.erode(raw_u8, kernel) == 0)
    if not np.any(ring):
        return None
    interior_vals = gray[raw]
    if interior_vals.size < 64:
        return None
    interior_med = float(np.median(interior_vals))
    # Outline ink must contrast with BOTH sides of the rim: interior-only
    # contrast also matches gray artwork outside the bubble, which merges
    # the exterior background into the outline component and defeats
    # component-based band extraction.
    # Sample the exterior from an annulus beyond the stroke itself; the
    # band immediately outside the interior is mostly rim ink.
    exterior = (
        (cv2.dilate(raw_u8, np.ones((_BAND.exterior_outer_k, _BAND.exterior_outer_k), dtype=np.uint8)) > 0)
        & ~(cv2.dilate(raw_u8, np.ones((_BAND.exterior_inner_k, _BAND.exterior_inner_k), dtype=np.uint8)) > 0)
    )
    exterior_med = float(np.median(gray[exterior])) if np.any(exterior) else interior_med
    dark_exterior_bright_bubble = interior_med >= 110.0 and exterior_med < 95.0
    light_exterior_dark_bubble = interior_med < 110.0 and exterior_med > 160.0
    if dark_exterior_bright_bubble:
        # White/bright bubble on dark artwork: ring outline contrasts against the bright interior
        # even when dark exterior art prevents (gray < exterior_med - 30).
        contrast = gray < min(105.0, interior_med - 75.0)
    elif interior_med >= 110.0:
        contrast = (gray < interior_med - 60.0) & (gray < exterior_med - 30.0)
    elif light_exterior_dark_bubble:
        contrast = gray > max(150.0, interior_med + 75.0)
    else:
        contrast = (gray > interior_med + 60.0) & (gray > exterior_med + 30.0)
    ink = ring & contrast
    if int(np.count_nonzero(ink)) < 24:
        return None
    # The outline straddles the interior boundary, but the verified
    # interior is a coarse row-band shape whose boundary can sit ~10px
    # away from the stroke core. Extend along the ink component touching
    # the ring, keeping pixels near the boundary plus thin-stroke pixels
    # (spike outlines run beyond the interior), grown geodesically from
    # the ring ink so unrelated art ink stays paintable.
    dist_in = cv2.distanceTransform(raw_u8, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform((~raw).astype(np.uint8), cv2.DIST_L2, 3)
    boundary_dist = np.where(raw, dist_in, dist_out)
    rim_attach_dist = 8 if (dark_exterior_bright_bubble or light_exterior_dark_bubble) else _BAND.max_rim_attach_dist
    near = cv2.dilate(raw_u8, np.ones((_BAND.near_raw_k, _BAND.near_raw_k), dtype=np.uint8)) > 0
    near_ink = near & contrast
    n_comp, labels = cv2.connectedComponents(near_ink.astype(np.uint8), connectivity=8)
    if n_comp > 1:
        touching = np.unique(labels[ink])
        touching = touching[touching > 0]
        for lab in touching:
            comp = labels == lab
            # Exterior outline ink (spikes/rays beyond the interior) is
            # protected without the boundary cap via ~raw: thick or
            # disconnected shout outlines live outside raw, and capping
            # them left up to 44.7% of border pixels paintable (dig 3B).
            # No thin-stroke exemption inside raw: glyph strokes are thin,
            # so it let the band swallow dense interior text that touches
            # the ring (newspaper block: band 24-37k px, 87% of a sibling
            # box's letters blocked, ink retained; bench 2026-12-28).
            # Interior outline arcs sit within rim_attach_dist of the
            # boundary and stay protected through that term.
            allowed = comp & ((boundary_dist <= rim_attach_dist) | ~raw)
            # Geodesic growth from the ring-ink seeds through allowed
            # pixels: keep the allowed components that touch a seed.
            _n, allowed_labels = cv2.connectedComponents(
                allowed.astype(np.uint8), connectivity=8
            )
            seed_labels = np.unique(allowed_labels[ink & comp])
            seed_labels = seed_labels[seed_labels > 0]
            if seed_labels.size:
                ink = ink | np.isin(allowed_labels, seed_labels)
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
    margin = 16
    # Process each connected component of rect_region independently so
    # disjoint boxes (e.g. a white dialogue bubble and a dark SFX box on
    # the same page) each compute their own local background median/polarity.
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        region.astype(np.uint8), connectivity=8
    )
    h_img, w_img = gray.shape[:2]
    for cid in range(1, n_cc):
        bx, by, bw, bh, area = (int(v) for v in cc_stats[cid])
        if area < 64:
            continue
        cy1 = max(0, by - margin)
        cy2 = min(h_img, by + bh + margin)
        cx1 = max(0, bx - margin)
        cx2 = min(w_img, bx + bw + margin)
        sub_region = cc_labels[cy1:cy2, cx1:cx2] == cid
        sub_letters = letters[cy1:cy2, cx1:cx2] if letters is not None else None
        protected_c = _border_ink_components_cropped(
            gray[cy1:cy2, cx1:cx2], sub_region, sub_letters
        )
        protected[cy1:cy2, cx1:cx2] |= protected_c
    return protected


def _border_ink_components_cropped(gray: np.ndarray, region: np.ndarray, letters: np.ndarray | None) -> np.ndarray:
    protected = np.zeros(gray.shape[:2], dtype=bool)
    region_vals = gray[region]
    if region_vals.size < 64:
        return protected
    med = float(np.median(region_vals))
    # Outline ink must contrast with the region fill AND with the region's
    # outer band: fill-only contrast also matches gray artwork outside the
    # bubble, merging it into the outline component so the ring-shape test
    # rejects the whole component.
    border_band = region & ~(cv2.erode(region.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0)
    border_med = float(np.median(gray[border_band])) if np.any(border_band) else med
    if med >= 110.0:
        ink = region & (gray < med - 60.0) & (gray < border_med - 40.0)
    else:
        ink = region & (gray > med + 60.0) & (gray > border_med + 40.0)
    if int(np.count_nonzero(ink)) < 80:
        return protected
    # Geometry-complete protection (night dig 3B): the old ring
    # topology test (w/h >= 40, >= 3 sides, fill <= 0.4) missed tight
    # arcs, disconnected rays and thick borders entirely (0 protected
    # border px on shout fixtures). Protect contrast ink that touches
    # the region's outer band, subtracting the letter core instead of
    # skipping letter-overlapping components wholesale.
    letter_core = None
    if letters is not None:
        letter_core = cv2.dilate(letters.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    # Glyph-halo exemption (Academy ch5 p060): outlined SFX on dark art
    # (dark core + thick white halo, rect-kind box) makes the halo itself
    # a ring-like "ink" component, so it was protected as a bubble rim
    # and clean never painted it (final mask covered 162/792 and
    # 677/2037 bright retained px; repair+dilate alone covered
    # 788/792 and 1727/2037). A halo hugs the letters: >=50% of the
    # component lies within dilate(letters, 13) (p060 halo 0.68-1.00,
    # art components 0.00-0.09). A real bubble rim is a large ring
    # mostly far from letters and normally touches the region's outer
    # band, so band-touching components keep full protection.
    letter_halo = None
    if letters is not None:
        letter_halo = cv2.dilate(
            letters.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 16:
            continue
        comp = labels[y:y + h, x:x + w] == i
        touches_band = bool(np.any(comp & border_band[y:y + h, x:x + w]))
        ring_like = (
            w >= 16 and h >= 16 and area / float(w * h) <= 0.4
            and sum((bool(np.any(comp[:3, :])), bool(np.any(comp[-3:, :])),
                     bool(np.any(comp[:, :3])), bool(np.any(comp[:, -3:])))) >= 3
        )
        if not (touches_band or ring_like):
            continue
        if letter_halo is not None and int(
                np.count_nonzero(comp & letter_halo[y:y + h, x:x + w])
        ) >= 0.5 * area and (
            not touches_band
            or int(np.count_nonzero(comp & border_band[y:y + h, x:x + w]))
            <= 0.05 * area
        ):
            # Glyph outline/halo, not a bubble rim: stay paintable.
            # The band-touch arm covers p060 box2, whose halo merged
            # with a stroke clipped at the box top edge (band contact
            # 82/4842 px = 1.7%, halo share 0.733); a real rim runs
            # along the band, so its band contact share is far larger.
            continue
        keep = comp
        if letter_core is not None:
            keep = comp & ~letter_core[y:y + h, x:x + w]
        if int(np.count_nonzero(keep)) < 16:
            continue
        protected[y:y + h, x:x + w] |= keep
    if np.any(protected):
        protected = cv2.dilate(
            protected.astype(np.uint8),
            np.ones((_BAND.protect_dilate_k, _BAND.protect_dilate_k), dtype=np.uint8),
        ) > 0
        if letters is not None:
            letter_core = cv2.dilate(letters.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
            protected &= ~letter_core
    return protected


def _exempt_letter_mask(letters_union: np.ndarray, band_union: np.ndarray) -> np.ndarray:
    """Letters pixels that may override border protection, component-wise.

    Letters are text evidence, so a glyph component that merely touches or
    crosses the border band stays fully paintable (dense text against the
    rim; sibling boxes sharing one bubble). But CTD letters also contain
    bubble-outline arcs, and residual re-clean boxes set letters to their
    own mask: a component lying mostly inside the band is outline ink, not
    text, and exempting it strips the rim's protection exactly where the
    mask paints (Grand Duke ch.3 p.73: letters held 1,169 of 4,258 rim-dark
    px; the rescue pass then repainted the unprotected arcs).
    """
    if not np.any(letters_union) or not np.any(band_union):
        return letters_union
    ys, xs = np.nonzero(letters_union)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    letters_c = letters_union[y1:y2, x1:x2]
    band_c = band_union[y1:y2, x1:x2]
    n, labels = cv2.connectedComponents(letters_c.astype(np.uint8), connectivity=8)
    if n <= 1:
        return letters_union
    area = np.bincount(labels.ravel(), minlength=n)
    in_band = np.bincount(labels[band_c].ravel(), minlength=n)
    outline = np.zeros(n, dtype=bool)
    outline[1:] = in_band[1:] >= 0.5 * np.maximum(area[1:], 1)
    if not np.any(outline):
        return letters_union
    exempt = letters_union.copy()
    exempt[y1:y2, x1:x2] = letters_c & ~outline[labels]
    return exempt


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
    band_union = np.zeros(mask_shape, dtype=bool)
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

    # Letter-core exemption must see every box's letters up front: sibling
    # boxes sharing one bubble each contribute a border band, and a band
    # that only exempts its own box's letters protects (blocks) the
    # sibling's letter ink inside the shared interior, leaving it uncleaned
    # (measured 2026-12-28: 6/292 manga boxes >20% letters blocked,
    # 30,601 letter px, worst box 87% blocked / 91% ink retained).
    for box in boxes:
        _place_letters(letters_union, box)

    for box in boxes:
        bmask = getattr(box, "bubble_mask", None)
        if not isinstance(bmask, dict) or bmask.get("kind") != "bubble":
            # Rotated boxes: the ring-like ink in the rect region is the
            # slanted glyph strokes themselves (the CTD letters mask is
            # sparse/misaligned on slanted text, so the overlap exemption
            # misses them). Protecting them clips the destructive mask and
            # clean keeps the source text. Verified bubbles keep the band
            # protection below.
            if abs(float(getattr(box, "angle_deg", 0.0) or 0.0)) > 1.5:
                continue
            # Rect-kind / unverified boxes: guard ring-like outline ink near
            # the box so a spilling mask cannot eat an unverified rim.
            x1 = max(0, box.x1 - 12)
            y1 = max(0, box.y1 - 12)
            x2 = min(mask_shape[1], box.x2 + 12)
            y2 = min(mask_shape[0], box.y2 + 12)
            rect_region[y1:y2, x1:x2] = True
            continue
        band = bubble_border_band(mask_shape, bmask, gray)
        pair = _bubble_interior_masks(mask_shape, bmask)
        if band is not None:
            # Letter exemption is applied once, component-wise, after every
            # band is known (_exempt_letter_mask): glyph components stay
            # paintable even against the rim, outline-arc components that
            # CTD/rescue masks smuggle into letters do not exempt the rim.
            band_union |= band
        # No container/semantic shout tag exists in production
        # (BubbleBox has no container field; stress-4 semantic_type is
        # never "shout"), so spiky handling keys on geometry only
        # (dig 3B): the box extends past the bubble bbox, or the
        # interior is strongly non-rectangular (spiky/star fill).
        bm_bbox = bmask.get("bbox")
        extends_past_bm = False
        if isinstance(bm_bbox, (list, tuple)) and len(bm_bbox) == 4:
            try:
                bx1, by1, bx2, by2 = (int(v) for v in bm_bbox)
                extends_past_bm = (
                    box.x1 < bx1 - 16
                    or box.y1 < by1 - 16
                    or box.x2 > bx2 + 16
                    or box.y2 > by2 + 16
                )
                if not extends_past_bm and pair is None:
                    # No usable interior geometry: any box overhang
                    # past the bubble bbox gets the rect-region guard.
                    extends_past_bm = (
                        box.x1 < bx1 or box.y1 < by1 or box.x2 > bx2 or box.y2 > by2)
                if not extends_past_bm and pair is not None:
                    raw = pair[1]
                    ys, xs = np.nonzero(raw)
                    if ys.size:
                        bbox_area = max(1, (int(xs.max()) - int(xs.min()) + 1)
                                        * (int(ys.max()) - int(ys.min()) + 1))
                        fill_ratio = float(ys.size) / float(bbox_area)
                        extends_past_bm = fill_ratio < 0.82 and (
                            box.x1 < bx1 or box.y1 < by1 or box.x2 > bx2 or box.y2 > by2)
            except (TypeError, ValueError):
                extends_past_bm = False
        if extends_past_bm:
            rx1 = max(0, box.x1 - 14)
            ry1 = max(0, box.y1 - 14)
            rx2 = min(mask_shape[1], box.x2 + 14)
            ry2 = min(mask_shape[0], box.y2 + 14)
            if pair is not None:
                rect_region[ry1:ry2, rx1:rx2] |= ~pair[1][ry1:ry2, rx1:rx2]
            else:
                rect_region[ry1:ry2, rx1:rx2] = True
    exempt_letters = _exempt_letter_mask(letters_union, band_union)
    protected = band_union & ~exempt_letters
    if np.any(rect_region):
        protected |= _border_ink_components(gray, rect_region, exempt_letters)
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


def manual_mask_protect_mask(
    mask: np.ndarray,
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None,
) -> np.ndarray | None:
    """I-M1 protect mask for manual (hand-drawn) masks.

    Manual masks are often drawn as whole-bubble rectangles/ellipses and can
    cover bubbles with no box geometry at all, so protection combines the
    verified bubble outline bands for ``boxes`` with ring-like outline ink
    found anywhere inside the (dilated) manual mask itself. Letter-core
    pixels stay paintable. Returns None without grayscale evidence.
    """
    if crop_img is None or mask is None or not np.any(mask > 127):
        return None
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY) if crop_img.ndim == 3 else crop_img
    if gray.shape[:2] != mask.shape[:2]:
        return None
    protected = bubble_border_protect_mask(mask.shape[:2], boxes, crop_img)
    letters_union = np.zeros(mask.shape[:2], dtype=bool)
    for box in boxes:
        letters = getattr(box, "letters", None)
        if letters is None:
            continue
        arr = np.asarray(letters)
        if arr.shape != (box.y2 - box.y1, box.x2 - box.x1):
            continue
        ty1, ty2 = max(0, box.y1), min(mask.shape[0], box.y2)
        tx1, tx2 = max(0, box.x1), min(mask.shape[1], box.x2)
        if ty2 <= ty1 or tx2 <= tx1:
            continue
        sy1, sx1 = ty1 - box.y1, tx1 - box.x1
        letters_union[ty1:ty2, tx1:tx2] |= arr[sy1:sy1 + (ty2 - ty1), sx1:sx1 + (tx2 - tx1)] > 0
    region = cv2.dilate((mask > 127).astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0
    # Same component-wise exemption as the band barrier: outline arcs inside
    # letters must not subtract themselves from the ring protection. The
    # already-computed protected mask stands in for the band union (glyph
    # components were exempted out of it, outline components remain in it).
    if protected is not None and np.any(protected):
        letters_union = _exempt_letter_mask(letters_union, protected)
    outline = _border_ink_components(gray, region, letters_union)
    if protected is None:
        return outline
    if np.any(outline):
        protected = protected | outline
    return protected


def clip_mask_to_bubble_borders(
    mask: np.ndarray,
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None,
    *,
    enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """I-M1: clip a destructive mask so mask ∩ bubble border = 0.

    Returns ``(clipped_mask, protect_mask)``; the protect mask must be passed
    through inpainting dilation so clipped outline bands cannot be re-covered.
    """
    if not enabled or crop_img is None or mask is None or not np.any(mask > 127):
        return mask, None
    protected = manual_mask_protect_mask(mask, boxes, crop_img)
    if protected is not None and np.any(protected):
        clipped = mask.copy()
        clipped[protected] = 0
        return clipped, protected
    return mask, protected


def build_mask(
    image_shape: tuple[int, int],
    boxes: list[BubbleBox],
    crop_img: np.ndarray | None = None,
    *,
    force_max_dilation: bool = False,
    repair_ink: bool = True,
    clamp_compact_bubbles: bool = False,
    allow_dilation_escalation: bool = True,
    base_kernel_size: int | None = None,
) -> np.ndarray:
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    compact_mask = None
    compact_safe = None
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
            bmask = getattr(box, "bubble_mask", None)
            placed_compact = False
            if (
                clamp_compact_bubbles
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
                            # Component-level inclusion: a glyph component
                            # touched by the seed halo is taken whole (pixel
                            # halos miss stroke parts between sparse samples).
                            halo = cv2.dilate(seed.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                            _n, labels = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
                            touched = np.unique(labels[halo & fg])
                            extra = np.isin(labels, touched[touched > 0])
                            if np.any(extra):
                                src = np.maximum(src, (extra.astype(np.uint8) * 255))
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
    if compact_mask is not None and compact_safe is not None:
        compact_dilated = adaptive_dilate_mask(
            compact_mask,
            crop_img,
            force_max_dilation=force_max_dilation,
            allow_escalation=True if force_max_dilation else allow_dilation_escalation,
            base_kernel_size=base_kernel_size,
        )
        compact_dilated[~compact_safe] = 0
        np.maximum(mask, compact_dilated, out=mask)
    if precise_mask is not None:
        # Precise ink sources start from tight ~1px Otsu masks (expand_local_ink);
        # give them a surgical 5x5 (~2px) halo dilation so screentone/gradient anti-aliasing is covered.
        precise_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        precise_dilated = cv2.dilate(precise_mask, precise_kernel, iterations=1)
        np.maximum(mask, precise_dilated, out=mask)
    if precise_exact_mask is not None:
        np.maximum(mask, precise_exact_mask, out=mask)
    # Final rim barrier: no destructive path (clamped, repaired, precise, or
    # rect-kind neighbours) may paint over verified bubble outline ink.
    mask = protect_bubble_borders(
        mask, boxes, crop_img, enabled=bubble_rim_guard_enabled(True)
    )
    return mask
