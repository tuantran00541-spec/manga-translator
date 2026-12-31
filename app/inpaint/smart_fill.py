from __future__ import annotations

import cv2
import numpy as np

from app.inpaint import inpaint_native as _inpaint_rs
from app.inpaint.screentone import has_periodic_screentone
from app.parameters import (
    MANUAL_FEATHER_RADIUS,
    SMART_FILL_BLACK_EDGE_DENSITY_MAX,
    SMART_FILL_BLACK_LEVEL,
    SMART_FILL_BLACK_RATIO_MIN,
    SMART_FILL_BLACK_STD_MAX,
    SMART_FILL_CANNY_HIGH,
    SMART_FILL_CANNY_LOW,
    SMART_FILL_CHROMA_STD_MAX,
    SMART_FILL_CLEAN_RING_MARGIN,
    SMART_FILL_CONTEXT_MARGIN_FACTOR,
    SMART_FILL_EDGE_DENSITY_MAX,
    SMART_FILL_FULL_STD_MAX,
    SMART_FILL_MIDTONE_MAX,
    SMART_FILL_MIDTONE_MIN,
    SMART_FILL_MIDTONE_STD_MAX,
    SMART_FILL_RING_AGREE,
    SMART_FILL_RING_NEAR_PX,
    SMART_FILL_RING_PIXELS_MIN,
    SMART_FILL_RING_TOLERANCE,
    SMART_FILL_SURFACE_MIN_RANGE,
    SMART_FILL_SURFACE_RESIDUAL_MAX,
    SMART_FILL_SURFACE_SEED_TOL,
    SMART_FILL_WHITE_LEVEL,
    SMART_FILL_WHITE_RATIO_MIN,
    SMART_FILL_WHITE_STD_MAX,
)

_TONE_MATCH_MAX_SHIFT = 18.0


def closed_flat_island_fill(
    image: np.ndarray,
    core: tuple[int, int, int, int],
    *,
    pad: int = 4,
    tol: int = 16,
    border_agree: float = 0.96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast-path for text strictly enclosed inside any uniform-color flat region.

    Returns ``(fill_bgr, mask_u8, letters_bool)`` sliced to ``core`` when the
    outer 2px ring of the padded crop is uniform and no foreground component
    touches that ring (guaranteeing no art line or bubble outline crosses into
    the box). Returns ``None`` otherwise so the caller falls back to CTD/LaMa.
    """
    if image.ndim != 3:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (max(0, min(w, int(core[0]))), max(0, min(h, int(core[1]))),
                      max(0, min(w, int(core[2]))), max(0, min(h, int(core[3]))))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    ch, cw = crop.shape[:2]
    if ch < 12 or cw < 12:
        return None
    ring = np.zeros((ch, cw), dtype=bool)
    ring[:2, :] = True
    ring[-2:, :] = True
    ring[:, :2] = True
    ring[:, -2:] = True
    med = np.median(crop[ring], axis=0).astype(np.int16)
    # cv2.absdiff computes the same per-channel |a-b| (med is 0..255)
    # without materializing an int16 copy of the whole crop.
    diff_all = np.max(cv2.absdiff(crop, tuple(float(v) for v in med)), axis=2)
    is_bg = diff_all <= tol
    if float(is_bg[ring].mean()) < border_agree:
        return None
    fg = (~is_bg).astype(np.uint8)
    if not fg.any():
        return None
    _, labels, _, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    border_labels = set(np.unique(labels[ring]))
    border_labels.discard(0)
    if border_labels:
        return None
    dilated = cv2.dilate(fg, np.ones((3, 3), np.uint8), iterations=1) > 0
    dilated[ring] = False
    sy1, sy2 = y1 - py1, y2 - py1
    sx1, sx2 = x1 - px1, x2 - px1
    letters = fg[sy1:sy2, sx1:sx2] > 0
    if not letters.any():
        return None
    mask_u8 = (dilated[sy1:sy2, sx1:sx2]).astype(np.uint8) * 255
    return med.astype(np.uint8), mask_u8, letters


def _is_eligible_letter_component(area: int, w: int, h: int, cw: int, ch: int) -> bool:
    """Candidate-eligible letter component: not a speck, not a thin rim arc.

    Single source for the letters-fill candidate filter and the coverage
    guard's eligible-pixel denominator, so the two cannot drift apart.
    Border-touching components are excluded separately by the caller.
    """
    if area < 8:
        return False
    if float(area) / max(1, w * h) < 0.12 and (w > 0.50 * cw or h > 0.50 * ch):
        return False
    return True


def try_flat_interior_letters_fill(
    crop: np.ndarray,
    letters_mask: np.ndarray,
    protect_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fill enclosed glyph components sitting inside a uniform bubble interior.

    Guards against bloated bubble masks touching spiky/sunburst rims by using
    the tighter ``letters_mask``, dropping border-touching components and thin
    outline arcs, and verifying both per-component and global surround flatness.
    ``protect_mask`` (bubble outline ink, same shape as ``crop``) is clipped
    out of the fill: this path paints from letters directly and must not
    bypass the rim barrier build_mask applies (I-M1).
    Returns ``(fill_bgr_u8, fill_mask_bool)`` or ``None``.
    """
    if crop.ndim != 3 or letters_mask is None or letters_mask.shape[:2] != crop.shape[:2]:
        return None
    ch, cw = crop.shape[:2]
    if ch < 16 or cw < 16:
        return None
    fg = (letters_mask > 127).astype(np.uint8) if letters_mask.dtype != bool else letters_mask.astype(np.uint8)
    if not fg.any():
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    ring = np.zeros((ch, cw), dtype=bool)
    ring[:2, :] = True
    ring[-2:, :] = True
    ring[:, :2] = True
    ring[:, -2:] = True
    bad = set(np.unique(labels[ring]))
    bad.discard(0)

    candidates: list[tuple[int, np.ndarray, int]] = []
    eligible_px = 0
    for lbl in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[lbl])
        if not _is_eligible_letter_component(area, w, h, cw, ch):
            continue
        # Count eligible edge-touching glyph components in eligible_px so the
        # 90% coverage guard bails to LaMa instead of leaving edge-touching
        # letters completely unerased.
        eligible_px += area
        if lbl in bad:
            continue
        px1, py1 = max(0, x - 6), max(0, y - 6)
        px2, py2 = min(cw, x + w + 6), min(ch, y + h + 6)
        sub_fg = (labels[py1:py2, px1:px2] == lbl).astype(np.uint8)
        sub_all = (fg[py1:py2, px1:px2] > 0).astype(np.uint8)
        sub_near = (cv2.dilate(sub_fg, np.ones((13, 13), np.uint8)) > 0) & ~(
            cv2.dilate(sub_all, np.ones((5, 5), np.uint8)) > 0
        )
        if not sub_near.any():
            continue
        px = crop[py1:py2, px1:px2][sub_near]
        c_med = np.median(px, axis=0).astype(np.int16)
        agree = float((np.max(np.abs(px.astype(np.int16) - c_med), axis=1) <= 18).mean())
        if agree >= 0.90:
            candidates.append((lbl, c_med, area))
    if not candidates:
        return None

    # Anchor global fill color to the largest valid glyph cluster so specks on dark art outside
    # the bubble rim are never painted with the bubble's white interior color.
    dominant_med = max(candidates, key=lambda c: c[2])[1]
    keep_ids = [lbl for lbl, c_med, _area in candidates
                if int(np.max(np.abs(c_med - dominant_med))) <= 25]
    keep = np.isin(labels, np.asarray(keep_ids)).astype(np.uint8) if keep_ids else np.zeros_like(fg)
    if not keep.any():
        return None

    # Coverage guard: the caller treats any non-None result as "handled" and
    # skips LaMa, so a fill covering only specks would leave the main glyphs
    # unerased (BB ch.2 p122 "DA-DUM": 166px fill vs 46,522px glyphs). Bail
    # to LaMa unless the kept components cover >=90% of candidate-eligible
    # letter pixels (eligible_px, accumulated with the candidate filter
    # above). Border-touching and thin-arc components are rim ink by
    # design (dropped above), so they do not count against coverage.
    if eligible_px > 0 and int(keep.sum()) < 0.90 * eligible_px:
        return None

    dil = cv2.dilate(keep * 255, np.ones((5, 5), np.uint8)) > 127
    dil[ring] = False
    if protect_mask is not None and np.shape(protect_mask) == dil.shape:
        dil &= ~(np.asarray(protect_mask) > 0)
        if not dil.any():
            return None
    near = (cv2.dilate(keep, np.ones((15, 15), np.uint8)) > 0) & ~dil & (fg == 0)
    if not near.any():
        return None
    px = crop[near]
    med = np.median(px, axis=0).astype(np.int16)
    agree = float((np.max(np.abs(px.astype(np.int16) - med), axis=1) <= 18).mean())
    if agree < 0.85:
        return None
    return med.astype(np.uint8), dil
_TONE_MATCH_VALID_DRIFT_MAX = 24.0
_TONE_MATCH_MIN_SHIFT = 0.5
_SHARPNESS_MIN_CONTEXT_ACUTANCE = 3.0
_SHARPNESS_MIN_RATIO = 0.88
_SHARPNESS_MAX_AMOUNT = 1.05
_GRAIN_MIN_AMBIENT_STD = 0.75
_GRAIN_MAX_STD = 10.0


def smart_fill_color(crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray | None:
    """Return a uniform BGR background fill color if the mask surround is flat."""
    mask_bool = local_mask > 127
    if not np.any(mask_bool):
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    non_mask = ~mask_bool
    if not np.any(non_mask):
        return None

    margin = max(1, int(SMART_FILL_CLEAN_RING_MARGIN))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
    ring = (cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0) & non_mask
    if int(np.count_nonzero(ring)) < SMART_FILL_RING_PIXELS_MIN:
        return None

    ring_gray = gray[ring]
    ring_pixels = crop[ring]
    white_ratio = float((ring_gray > SMART_FILL_WHITE_LEVEL).mean())
    black_ratio = float((ring_gray < SMART_FILL_BLACK_LEVEL).mean())
    ring_std = float(ring_gray.std())
    median_gray = float(np.median(ring_gray))

    # Early exit: every acceptance branch below needs one of these ring
    # preconditions; when none can pass, skip the context dilation, LAB
    # conversion and Canny pass entirely. Same return value (None).
    white_possible = white_ratio >= SMART_FILL_WHITE_RATIO_MIN and ring_std <= SMART_FILL_WHITE_STD_MAX
    black_possible = black_ratio >= SMART_FILL_BLACK_RATIO_MIN and ring_std <= SMART_FILL_BLACK_STD_MAX
    mid_possible = (SMART_FILL_MIDTONE_MIN <= median_gray <= SMART_FILL_MIDTONE_MAX
                    and ring_std <= SMART_FILL_MIDTONE_STD_MAX)
    if not (white_possible or black_possible or mid_possible):
        return None

    context_margin = margin * SMART_FILL_CONTEXT_MARGIN_FACTOR
    context_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (context_margin * 2 + 1, context_margin * 2 + 1),
    )
    context = (cv2.dilate(mask_bool.astype(np.uint8), context_kernel) > 0) & non_mask
    context_gray = gray[context]
    context_std = float(context_gray.std())

    chroma_safe = True
    if crop.ndim == 3 and crop.shape[2] == 3:
        # BGR2LAB is per-pixel: convert only ring+context pixels.
        both = ring | context
        lab_sub = cv2.cvtColor(crop[both].reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        ring_ab = lab_sub[ring[both], 1:3].astype(np.float32, copy=False)
        context_ab = lab_sub[context[both], 1:3].astype(np.float32, copy=False)
        ring_chroma_std = float(np.max(ring_ab.std(axis=0))) if ring_ab.size else 0.0
        context_chroma_std = float(np.max(context_ab.std(axis=0))) if context_ab.size else 0.0
        chroma_safe = bool(
            ring_chroma_std <= SMART_FILL_CHROMA_STD_MAX
            and context_chroma_std <= SMART_FILL_CHROMA_STD_MAX
        )
    if not chroma_safe:
        return None

    edges = cv2.Canny(
        gray,
        SMART_FILL_CANNY_LOW,
        SMART_FILL_CANNY_HIGH,
        L2gradient=True,
    ) > 0
    context_edge_density = float(edges[context].mean())

    if (
        white_possible
        and context_std <= SMART_FILL_FULL_STD_MAX
        and context_edge_density <= SMART_FILL_EDGE_DENSITY_MAX
    ):
        white_pixels = ring_pixels[ring_gray > SMART_FILL_WHITE_LEVEL]
        if len(white_pixels):
            return np.median(white_pixels, axis=0).astype(np.uint8)

    if (
        black_possible
        and context_std <= SMART_FILL_BLACK_STD_MAX
        and context_edge_density <= SMART_FILL_BLACK_EDGE_DENSITY_MAX
    ):
        black_pixels = ring_pixels[ring_gray < SMART_FILL_BLACK_LEVEL]
        if len(black_pixels):
            return np.median(black_pixels, axis=0).astype(np.uint8)

    if (
        mid_possible
        and context_std <= SMART_FILL_MIDTONE_STD_MAX
        and context_edge_density <= SMART_FILL_BLACK_EDGE_DENSITY_MAX
    ):
        return np.median(ring_pixels, axis=0).astype(np.uint8)

    return None


def ring_fill_color(crop: np.ndarray, local_mask: np.ndarray) -> np.ndarray | None:
    """Return a clean ring median color when strokes do not cross the immediate boundary."""
    hole = local_mask > 127
    if crop.ndim != 3 or not hole.any():
        return None
    hole_u8 = hole.astype(np.uint8)

    def band(px: int) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        return cv2.dilate(hole_u8, kernel) > 0

    grown = band(SMART_FILL_CLEAN_RING_MARGIN)
    ring = grown & ~hole
    if int(np.count_nonzero(ring)) < SMART_FILL_RING_PIXELS_MIN:
        return None
    # LAB distance is per-pixel: compute it on ring pixels only instead
    # of materializing a full-crop float32 LAB image + einsum.
    ring_lab = cv2.cvtColor(crop[ring].reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    diff = ring_lab - np.median(ring_lab, axis=0)
    off = np.zeros(ring.shape, dtype=bool)
    off[ring] = np.einsum("...k,...k->...", diff, diff) > SMART_FILL_RING_TOLERANCE ** 2
    near = band(SMART_FILL_RING_NEAR_PX) & ~hole
    if np.count_nonzero(near & off) > (1.0 - SMART_FILL_RING_AGREE) * np.count_nonzero(near):
        return None
    touching = cv2.dilate(hole_u8, np.ones((3, 3), np.uint8)) > 0
    outer = grown & ~(cv2.erode(grown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    count, parts = cv2.connectedComponents(off.astype(np.uint8))
    # A part blocks the fill iff it touches both bands; two uniques
    # replace the per-label full-crop scans with the same predicate.
    touch_ids = np.unique(parts[touching])
    outer_ids = np.unique(parts[outer])
    touch_ids = touch_ids[touch_ids > 0]
    outer_ids = outer_ids[outer_ids > 0]
    if touch_ids.size and outer_ids.size and np.intersect1d(touch_ids, outer_ids, assume_unique=True).size:
        return None
    return np.median(crop[ring & ~off], axis=0).astype(np.uint8)


def quadratic_design(
    xs: np.ndarray,
    ys: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Build normalized quadratic polynomial design matrix over crop coordinates."""
    x = (xs.astype(np.float32) + 0.5) / max(1.0, float(width))
    y = (ys.astype(np.float32) + 0.5) / max(1.0, float(height))
    x = x * 2.0 - 1.0
    y = y * 2.0 - 1.0
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=1)


def _lstsq_small(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Least-squares coefficients for the 6-column quadratic design.

    Normal equations in float64 plus one iterative-refinement step: the
    design columns ([1, x, y, x^2, xy, y^2] on [-1, 1]) are well
    conditioned, so squaring the condition number stays far inside
    float64 precision, and the 6x6 solve replaces an SVD over every ring
    pixel. Systems the float32 SVD solver would treat as rank-deficient
    fall back to np.linalg.lstsq, preserving its minimum-norm solution
    exactly where normal equations would amplify a null direction.
    """
    a = design.astype(np.float64, copy=False)
    b = values.astype(np.float64, copy=False)
    ata = a.T @ a
    atb = a.T @ b
    try:
        eig = np.linalg.eigvalsh(ata)
        # Eigenvalues are squared singular values. Mirror the float32
        # gelsd rank cutoff (sigma ratio <= eps32 * max(M, N)) with a 4x
        # margin so near-singular ring geometry keeps oracle semantics.
        cutoff = 4.0 * float(np.finfo(np.float32).eps) * max(design.shape)
        if eig[-1] <= 0.0 or eig[0] <= eig[-1] * cutoff * cutoff:
            raise np.linalg.LinAlgError("rank-deficient Gram matrix")
        coef = np.linalg.solve(ata, atb)
        coef = coef + np.linalg.solve(ata, atb - ata @ coef)
        if not np.all(np.isfinite(coef)):
            raise np.linalg.LinAlgError("non-finite coefficients")
    except np.linalg.LinAlgError:
        coef, *_ = np.linalg.lstsq(design, values, rcond=None)
        return coef
    return coef.astype(design.dtype, copy=False)


def smart_fill_surface(
    crop: np.ndarray,
    local_mask: np.ndarray,
    fill_color: np.ndarray,
) -> np.ndarray | None:
    """Fit a smooth quadratic BGR surface over the mask when ring shading varies smoothly."""
    mask_bool = local_mask > 127
    margin = max(1, int(SMART_FILL_CLEAN_RING_MARGIN))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
    ring = (cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0) & ~mask_bool
    if crop.ndim != 3:
        return None
    status, rs_surface = _inpaint_rs.smart_fill_surface_native(
        crop,
        local_mask,
        ring,
        fill_color,
        float(SMART_FILL_SURFACE_SEED_TOL),
        float(SMART_FILL_SURFACE_RESIDUAL_MAX),
        float(SMART_FILL_SURFACE_MIN_RANGE),
        int(SMART_FILL_RING_PIXELS_MIN),
    )
    if status == 0:
        return rs_surface
    if status == 1:
        return None
    ys, xs = np.nonzero(ring)
    if xs.size < max(SMART_FILL_RING_PIXELS_MIN, 24):
        return None
    values = crop[ring].astype(np.float32)
    height, width = crop.shape[:2]
    design = quadratic_design(xs, ys, width, height)
    inliers = np.max(np.abs(values - fill_color.astype(np.float32)), axis=1) <= SMART_FILL_SURFACE_SEED_TOL
    coef = None
    for _ in range(3):
        if int(np.count_nonzero(inliers)) < max(24, design.shape[1] * 4):
            return None
        coef = _lstsq_small(design[inliers], values[inliers])
        residual = np.max(np.abs(design @ coef - values), axis=1)
        refined = residual <= SMART_FILL_SURFACE_RESIDUAL_MAX * 2.0
        if np.array_equal(refined, inliers):
            break
        inliers = refined
    fit = design[inliers] @ coef
    rms = float(np.sqrt(np.mean((fit - values[inliers]) ** 2)))
    if rms > SMART_FILL_SURFACE_RESIDUAL_MAX:
        return None
    my, mx = np.nonzero(mask_bool)
    surface = quadratic_design(mx, my, width, height) @ coef
    low = values[inliers].min(axis=0) - 1.0
    high = values[inliers].max(axis=0) + 1.0
    surface = np.clip(surface, low, high)
    if float(np.max(np.ptp(surface, axis=0))) < SMART_FILL_SURFACE_MIN_RANGE:
        return None
    return np.clip(np.rint(surface), 0, 255).astype(np.uint8)


def smart_fill_gradient_surface(
    crop: np.ndarray,
    local_mask: np.ndarray,
    hole: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fit an IRLS 2D quadratic gradient directly on clean ring pixels without a flat-color seed."""
    mask_bool = local_mask > 127
    if not np.any(mask_bool) or crop.ndim != 3 or crop.shape[2] != 3:
        return None
    hidden = mask_bool if hole is None else (mask_bool | (hole > 127))
    margin = max(2, int(SMART_FILL_CLEAN_RING_MARGIN))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1))
    ring = (cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0) & ~hidden
    ys, xs = np.nonzero(ring)
    if xs.size < max(SMART_FILL_RING_PIXELS_MIN, 48):
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, SMART_FILL_CANNY_LOW, SMART_FILL_CANNY_HIGH, L2gradient=True) > 0
    if float(edges[ring].mean()) >= 0.015:
        return None
    hp = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.0)
    hp_vals = hp[ring]
    hp_mad = 1.4826 * float(np.median(np.abs(hp_vals - float(np.median(hp_vals)))))
    if hp_mad >= 4.2:
        return None

    status, rs_surface = _inpaint_rs.smart_fill_gradient_native(
        crop,
        local_mask,
        ring,
        float(SMART_FILL_SURFACE_RESIDUAL_MAX),
        float(SMART_FILL_SURFACE_MIN_RANGE),
    )
    if status == 0:
        return rs_surface
    if status == 1:
        return None

    height, width = crop.shape[:2]
    values = crop[ring].astype(np.float32)
    design = quadratic_design(xs, ys, width, height)
    weights = np.ones(len(values), dtype=np.float32)
    coef = None
    for _ in range(4):
        w_sqrt = np.sqrt(weights)[:, None]
        coef = _lstsq_small(design * w_sqrt, values * w_sqrt)
        res = np.linalg.norm(design @ coef - values, axis=1)
        scale = max(1.5, 1.4826 * float(np.median(res)))
        # Huber-style downweighting of stray outline/ink pixels on the ring
        weights = np.where(res <= 2.5 * scale, 1.0, (2.5 * scale) / np.maximum(res, 1e-3))

    fit = design @ coef
    per_px_res = np.max(np.abs(fit - values), axis=1)
    inliers = per_px_res <= 8.0
    if float(inliers.mean()) < 0.85 or int(np.count_nonzero(inliers)) < 32:
        return None
    # Require inliers to surround the hole across all 4 quadrants to prevent extrapolation overshoot.
    my, mx = np.nonzero(mask_bool)
    cy, cx = float(my.mean()), float(mx.mean())
    iy, ix = ys[inliers], xs[inliers]
    quads = (
        np.any((iy < cy) & (ix < cx)),
        np.any((iy < cy) & (ix >= cx)),
        np.any((iy >= cy) & (ix < cx)),
        np.any((iy >= cy) & (ix >= cx)),
    )
    if not all(quads):
        return None

    rms = float(np.sqrt(np.mean((fit[inliers] - values[inliers]) ** 2)))
    if rms > SMART_FILL_SURFACE_RESIDUAL_MAX:
        return None
    surface = quadratic_design(mx, my, width, height) @ coef
    low = values[inliers].min(axis=0) - 2.0
    high = values[inliers].max(axis=0) + 2.0
    surface = np.clip(surface, low, high)
    if float(np.max(np.ptp(surface, axis=0))) < SMART_FILL_SURFACE_MIN_RANGE:
        return None
    return np.clip(np.rint(surface), 0, 255).astype(np.uint8)


def _clean_context_mask(
    crop: np.ndarray,
    mask_bool: np.ndarray,
    radius_px: int,
    hole: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (outer_ring, low_gradient_ring) excluding mask, pending holes, and strong strokes."""
    exclude = mask_bool if hole is None else (mask_bool | (hole > 127))
    k = radius_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # A context sample must also have clean neighbors for the gradient and high-pass filters.
    near_hole = cv2.dilate(exclude.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ring = (cv2.dilate(mask_bool.astype(np.uint8), kernel) > 0) & ~near_hole
    if int(np.count_nonzero(ring)) < 16 and hole is not None:
        # When `hole` expands beyond `mask_bool`, step outside `exclude` so context is still sampled.
        ring = (cv2.dilate(exclude.astype(np.uint8), kernel) > 0) & ~near_hole
    if int(np.count_nonzero(ring)) < 16:
        return ring, ring

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy) / 4.0
    cap = min(20.0, float(np.percentile(grad[ring], 60)) + 1e-3)
    smooth = ring & (grad <= cap)
    if int(np.count_nonzero(smooth)) >= 24:
        return ring, smooth
    return ring, ring


def match_boundary_tone(
    original_crop: np.ndarray,
    painted: np.ndarray,
    local_mask: np.ndarray,
    hole: np.ndarray | None = None,
) -> np.ndarray:
    """Align spatially-varying tone and contrast drift of neural inpaint to the clean surround.

    Uses robust per-pixel residuals on low-gradient boundary anchors plus seam-crossing anchor pairs
    interpolated via edge-aware diffusion so gradients, B&W tones, and split-lit panels blend seamlessly.
    """
    mask_bool = local_mask > 127
    if (
        not np.any(mask_bool)
        or original_crop.shape != painted.shape
        or original_crop.ndim != 3
        or original_crop.shape[2] != 3
    ):
        return painted

    ring, smooth = _clean_context_mask(original_crop, mask_bool, radius_px=5, hole=hole)
    if int(np.count_nonzero(smooth)) < 16:
        return painted

    orig_f = original_crop.astype(np.float32)
    paint_f = painted.astype(np.float32)
    residuals = orig_f[smooth] - paint_f[smooth]
    delta = np.median(residuals, axis=0)

    # When LaMa saw unmasked context, orig-paint on smooth ring stays ~0 even if an actual seam
    # jump exists right across the mask boundary; sample clean outer-vs-inner rim pairs as backup.
    mask_u8 = mask_bool.astype(np.uint8)
    outer_rim = (cv2.dilate(mask_u8, np.ones((3, 3), np.uint8)) > 0) & smooth
    inner_rim = mask_bool & ~(cv2.erode(mask_u8, np.ones((3, 3), np.uint8)) > 0)
    seam_delta = np.zeros(3, dtype=np.float32)
    if float(np.max(np.abs(delta))) < 1.5 and int(np.count_nonzero(outer_rim)) >= 12 and int(np.count_nonzero(inner_rim)) >= 12:
        seam_delta = np.median(orig_f[outer_rim], axis=0) - np.median(paint_f[inner_rim], axis=0)
        if 1.0 <= float(np.max(np.abs(seam_delta))) <= _TONE_MATCH_VALID_DRIFT_MAX:
            delta = seam_delta

    peak = float(np.max(np.abs(delta)))
    if peak > _TONE_MATCH_VALID_DRIFT_MAX:
        return painted

    # Reject outlier boundary pixels before edge-aware spatial interpolation.
    inlier_dev = np.max(np.abs(residuals - np.median(residuals, axis=0)), axis=1)
    inlier_cap = max(8.0, float(np.percentile(inlier_dev, 80)) + 2.0)
    local_res = np.zeros_like(orig_f)
    weights = np.zeros(original_crop.shape[:2], dtype=np.float32)

    smooth_ys, smooth_xs = np.nonzero(smooth)
    keep = inlier_dev <= min(inlier_cap, _TONE_MATCH_VALID_DRIFT_MAX)
    if int(np.count_nonzero(keep)) < 16:
        keep = np.ones(len(smooth_ys), dtype=bool)
    kept_res = residuals[keep]
    if float(np.max(np.abs(seam_delta))) >= 1.0 and float(np.max(np.abs(np.median(kept_res, axis=0)))) < 1.5:
        kept_res = kept_res + seam_delta[None, :]
    kept_res = np.clip(kept_res, -_TONE_MATCH_MAX_SHIFT, _TONE_MATCH_MAX_SHIFT)
    max_local_shift = float(np.max(np.abs(kept_res)))

    # Bounded contrast/dynamic-range restoration when LaMa washed out context contrast.
    gain = np.ones(3, dtype=np.float32)
    ctx_spread = np.percentile(orig_f[ring], 85, axis=0) - np.percentile(orig_f[ring], 15, axis=0)
    paint_spread = np.percentile(paint_f[mask_bool], 85, axis=0) - np.percentile(paint_f[mask_bool], 15, axis=0)
    has_spread = (ctx_spread >= 20.0) & (paint_spread >= 10.0)
    if np.any(has_spread):
        ratio = np.where(has_spread, ctx_spread / np.maximum(paint_spread, 1.0), 1.0)
        gain = np.clip(ratio, 0.92, 1.15)
    apply_gain = float(np.max(np.abs(gain - 1.0))) >= 0.025

    if max(peak, max_local_shift) < _TONE_MATCH_MIN_SHIFT and not apply_gain:
        return painted

    local_res[smooth_ys[keep], smooth_xs[keep]] = kept_res
    weights[smooth_ys[keep], smooth_xs[keep]] = 1.0

    # Downweight spatial diffusion across strong artwork edges so tone shifts don't bleed.
    p_gray = cv2.cvtColor(painted, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gmag = cv2.magnitude(cv2.Sobel(p_gray, cv2.CV_32F, 1, 0), cv2.Sobel(p_gray, cv2.CV_32F, 0, 1)) / 4.0
    edge_shield = 1.0 / (1.0 + (gmag / 22.0) ** 2)
    weights_guided = weights * edge_shield

    my, mx = np.nonzero(mask_bool)
    span = max(1, min(int(my.max()) - int(my.min()) + 1, int(mx.max()) - int(mx.min()) + 1))
    sigma = float(np.clip(span * 0.25, 6.0, 28.0))
    num = cv2.GaussianBlur(local_res * edge_shield[:, :, None], (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(weights_guided, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)

    fallback = np.clip(delta, -_TONE_MATCH_MAX_SHIFT, _TONE_MATCH_MAX_SHIFT)
    valid = den > 1e-4
    field = np.empty_like(orig_f)
    field[:] = fallback
    field[valid] = num[valid] / den[valid, None]
    smooth_den = den[smooth]
    den_ref = float(np.percentile(smooth_den, 25)) if smooth_den.size else 0.0
    conf = np.clip(den / max(den_ref * 0.5, 1e-4), 0.0, 1.0)
    field = field * conf[:, :, None] + fallback[None, None, :] * (1.0 - conf[:, :, None])
    field = np.clip(field, -_TONE_MATCH_MAX_SHIFT, _TONE_MATCH_MAX_SHIFT)

    aligned = painted.copy()
    vals = paint_f[mask_bool]
    if apply_gain:
        pivot = np.median(paint_f[inner_rim] if int(np.count_nonzero(inner_rim)) >= 8 else vals, axis=0)
        vals = pivot[None, :] + (vals - pivot[None, :]) * gain[None, :]
    shifted = vals + field[mask_bool]
    aligned[mask_bool] = np.clip(np.rint(shifted), 0, 255).astype(np.uint8)
    return aligned


def restore_inpaint_sharpness(
    original_crop: np.ndarray,
    painted: np.ndarray,
    local_mask: np.ndarray,
    hole: np.ndarray | None = None,
) -> np.ndarray:
    """Recover luminance detail when surrounding ink is crisper than the model output."""
    mask_bool = local_mask > 127
    if (
        not np.any(mask_bool)
        or original_crop.shape != painted.shape
        or original_crop.ndim != 3
        or original_crop.shape[2] != 3
    ):
        return painted

    ring, _ = _clean_context_mask(original_crop, mask_bool, radius_px=12, hole=hole)
    if int(np.count_nonzero(ring)) < 48:
        return painted

    orig_l = cv2.cvtColor(original_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Work against the original known pixels so an edge of the output mask cannot supply detail.
    composite = original_crop.copy()
    composite[mask_bool] = painted[mask_bool]
    if hole is not None:
        pending = (hole > 127) & ~mask_bool
        composite[pending] = painted[pending]
    paint_l = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY).astype(np.float32)

    orig_blur = cv2.GaussianBlur(orig_l, (0, 0), sigmaX=1.2, sigmaY=1.2)
    paint_blur = cv2.GaussianBlur(paint_l, (0, 0), sigmaX=1.2, sigmaY=1.2)
    paint_blur2 = cv2.GaussianBlur(paint_l, (0, 0), sigmaX=2.4, sigmaY=2.4)
    orig_detail = orig_l - orig_blur
    paint_detail = (paint_l - paint_blur) + 0.30 * (paint_blur - paint_blur2)

    gx = cv2.Sobel(orig_l, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(orig_l, cv2.CV_32F, 0, 1, ksize=3)
    orig_edges = ring & ((cv2.magnitude(gx, gy) / 4.0) >= 10.0)
    if int(np.count_nonzero(orig_edges)) < 24:
        return painted

    ctx_acutance = float(np.percentile(np.abs(orig_detail[orig_edges]), 85))
    if ctx_acutance < _SHARPNESS_MIN_CONTEXT_ACUTANCE:
        return painted

    pgx = cv2.Sobel(paint_l, cv2.CV_32F, 1, 0, ksize=3)
    pgy = cv2.Sobel(paint_l, cv2.CV_32F, 0, 1, ksize=3)
    paint_edges = mask_bool & ((cv2.magnitude(pgx, pgy) / 4.0) >= 6.0)
    if int(np.count_nonzero(paint_edges)) < 12:
        return painted

    paint_acutance = float(np.percentile(np.abs(paint_detail[paint_edges]), 85))
    if paint_acutance >= _SHARPNESS_MIN_RATIO * ctx_acutance:
        return painted

    amount = float(
        np.clip(
            (ctx_acutance / max(paint_acutance, 1.0) - 1.0) * 0.55,
            0.15,
            _SHARPNESS_MAX_AMOUNT,
        )
    )

    # Limit the correction independently of the existing luminance and keep the BGR hue intact.
    abs_d = np.abs(paint_detail)
    gate = np.clip((abs_d - 2.0) / 4.0, 0.0, 1.0)
    l_min = float(np.percentile(orig_l[ring], 1)) - 4.0
    l_max = float(np.percentile(orig_l[ring], 99)) + 4.0
    luma = paint_l[mask_bool]
    pixels = painted[mask_bool].astype(np.float32)
    correction = amount * gate[mask_bool] * paint_detail[mask_bool]
    lower = np.maximum(np.minimum(0, l_min - luma), -pixels.min(axis=1))
    upper = np.minimum(np.maximum(0, l_max - luma), 255 - pixels.max(axis=1))
    correction = np.clip(correction, lower, upper)
    out = painted.copy()
    out[mask_bool] = np.rint(pixels + correction[:, None]).astype(np.uint8)
    return out


def restore_ambient_grain(
    original_crop: np.ndarray,
    painted: np.ndarray,
    local_mask: np.ndarray,
    crop_box: tuple[int, int, int, int],
    hole: np.ndarray | None = None,
) -> np.ndarray:
    """Restore natural high-frequency paper/scan micro-grain inside smooth filled regions."""
    mask_bool = local_mask > 127
    if (
        not np.any(mask_bool)
        or original_crop.shape != painted.shape
        or original_crop.ndim != 3
        or original_crop.shape[2] != 3
    ):
        return painted

    _, smooth = _clean_context_mask(original_crop, mask_bool, radius_px=12, hole=hole)
    if int(np.count_nonzero(smooth)) < 48:
        return painted
    ctx_full = (~mask_bool) if hole is None else ~(mask_bool | (hole > 127))
    if has_periodic_screentone(original_crop, ctx_full):
        return painted

    orig_f = original_crop.astype(np.float32)
    hp_orig = orig_f - cv2.GaussianBlur(orig_f, (5, 5), 1.0)
    ctx_hp = hp_orig[smooth]
    med = np.median(ctx_hp, axis=0)
    ambient_std = 1.4826 * np.median(np.abs(ctx_hp - med), axis=0)
    if float(np.max(ambient_std)) < _GRAIN_MIN_AMBIENT_STD:
        return painted

    paint_f = painted.astype(np.float32)
    hp_paint = paint_f - cv2.GaussianBlur(paint_f, (5, 5), 1.0)
    eroded = cv2.erode(mask_bool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    interior = eroded if int(np.count_nonzero(eroded)) >= 16 else mask_bool
    p_hp = hp_paint[interior]
    paint_med = np.median(p_hp, axis=0)
    paint_std = 1.4826 * np.median(np.abs(p_hp - paint_med), axis=0)

    target_std = np.minimum(ambient_std * 0.9, _GRAIN_MAX_STD)
    deficit = np.sqrt(np.maximum(0.0, target_std ** 2 - paint_std ** 2))
    if float(np.max(deficit)) < 0.6:
        return painted

    # Separate luminance grain vs chroma grain so B&W scans don't receive color speckle.
    luma_hp = ctx_hp.mean(axis=1)
    luma_mad = 1.4826 * float(np.median(np.abs(luma_hp - np.median(luma_hp))))
    chroma_hp = ctx_hp - luma_hp[:, None]
    chroma_mad = 1.4826 * np.median(np.abs(chroma_hp - np.median(chroma_hp, axis=0)), axis=0)

    total_sq = np.maximum(luma_mad ** 2 + chroma_mad ** 2, 1e-6)
    luma_share = np.clip((luma_mad ** 2) / total_sq, 0.0, 1.0)
    luma_sigma = float(np.median(deficit * np.sqrt(luma_share)))
    chroma_sigma = deficit * np.sqrt(np.maximum(0.0, 1.0 - luma_share))

    seed = (hash((tuple(int(v) for v in crop_box), int(np.count_nonzero(mask_bool)))) & 0xFFFFFFFF)
    rng = np.random.default_rng(seed)
    h, w = painted.shape[:2]

    raw_luma = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    corr_luma = 0.72 * raw_luma + 0.28 * cv2.GaussianBlur(raw_luma, (3, 3), 0.7)
    corr_luma /= max(float(corr_luma.std()), 1e-6)

    noise = corr_luma[:, :, None] * luma_sigma
    if float(np.max(chroma_sigma)) >= 0.35:
        raw_chroma = rng.normal(0.0, 1.0, (h, w, 3)).astype(np.float32)
        corr_chroma = 0.7 * raw_chroma + 0.3 * cv2.GaussianBlur(raw_chroma, (3, 3), 0.7)
        corr_chroma -= corr_chroma.mean(axis=2, keepdims=True)
        for ch in range(3):
            c_std = float(corr_chroma[:, :, ch].std())
            if c_std > 1e-6:
                corr_chroma[:, :, ch] /= c_std
        noise = noise + corr_chroma * chroma_sigma[None, None, :]

    ctx_vals = orig_f[smooth]
    low = np.percentile(ctx_vals, 1, axis=0) - 4.0
    high = np.percentile(ctx_vals, 99, axis=0) + 4.0

    pixels = paint_f[mask_bool]
    detail = np.max(np.abs(hp_paint[mask_bool]), axis=1, keepdims=True)
    amplitude = max(4.0, float(target_std.max()) * 3.0)
    flatness = np.clip(2 - detail / amplitude, 0.0, 1.0)
    lower = np.minimum(0, low - pixels)
    upper = np.maximum(0, high - pixels)
    out = painted.copy()
    noisy_vals = pixels + np.clip(noise[mask_bool] * flatness, lower, upper)
    out[mask_bool] = np.clip(np.rint(noisy_vals), 0, 255).astype(np.uint8)
    return out


def blend_painted(
    image: np.ndarray,
    painted: np.ndarray,
    local_mask: np.ndarray,
    crop_box: tuple[int, int, int, int],
    feather: bool,
    hole: np.ndarray | None = None,
) -> np.ndarray:
    """Composite inpainted crop back into image with seam-safe boundary blending."""
    cx1, cy1, cx2, cy2 = crop_box
    original_crop = image[cy1:cy2, cx1:cx2]
    if feather:
        core = local_mask > 127
        alpha = core.astype(np.float32)
        if MANUAL_FEATHER_RADIUS > 0:
            k = MANUAL_FEATHER_RADIUS * 2 + 1
            feathered = cv2.GaussianBlur(alpha, (k, k), 0)
            alpha = np.where(core, 1.0, feathered)
        alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
        blended = painted.astype(np.float32) * alpha + original_crop.astype(np.float32) * (1.0 - alpha)
        image[cy1:cy2, cx1:cx2] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return image

    mask_bool = local_mask > 127
    if not np.any(mask_bool):
        return image

    dist = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 3)
    if float(dist.max()) >= 3.0 and original_crop.ndim == 3 and original_crop.shape == painted.shape:
        # 2-Band Low-Frequency Harmonic Seam Diffusion inside mask_bool before perimeter feathering.
        painted_work = painted
        _, smooth = _clean_context_mask(original_crop, mask_bool, radius_px=6, hole=hole)
        if int(np.count_nonzero(smooth)) >= 16:
            orig_f = original_crop.astype(np.float32)
            paint_f = painted.astype(np.float32)
            known = ~mask_bool if hole is None else ~(mask_bool | (hole > 127))
            outer_anchor = (cv2.dilate(mask_bool.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & smooth & known
            inner_anchor = mask_bool & (dist <= 2.5)
            if int(np.count_nonzero(outer_anchor)) >= 12 and int(np.count_nonzero(inner_anchor)) >= 12:
                comp_f = orig_f.copy()
                comp_f[mask_bool] = paint_f[mask_bool]
                low_orig = cv2.GaussianBlur(orig_f, (0, 0), sigmaX=4.0, borderType=cv2.BORDER_REPLICATE)
                low_paint = cv2.GaussianBlur(comp_f, (0, 0), sigmaX=4.0, borderType=cv2.BORDER_REPLICATE)
                seam_field = np.zeros_like(orig_f)
                seam_wt = np.zeros(original_crop.shape[:2], dtype=np.float32)
                ring_delta = np.clip(low_orig[outer_anchor] - low_paint[outer_anchor], -14.0, 14.0)
                seam_field[outer_anchor] = ring_delta
                seam_wt[outer_anchor] = 1.0
                s_num = cv2.GaussianBlur(seam_field, (0, 0), sigmaX=6.0, borderType=cv2.BORDER_REPLICATE)
                s_den = cv2.GaussianBlur(seam_wt, (0, 0), sigmaX=6.0, borderType=cv2.BORDER_REPLICATE)
                valid_d = s_den > 1e-4
                diff_offset = np.zeros_like(orig_f)
                diff_offset[valid_d] = (s_num[valid_d] / s_den[valid_d, None]) * np.exp(-dist[valid_d, None] / 10.0)
                diff_offset = np.clip(diff_offset, -14.0, 14.0)
                painted_work = painted.copy()
                painted_work[mask_bool] = np.clip(np.rint(paint_f[mask_bool] + diff_offset[mask_bool]), 0, 255).astype(np.uint8)

        # Soften only the outermost 2.5px rim where original pixel is already background-like,
        # preserving full alpha=1.0 over any stroke/fringe at the perimeter while never altering ~mask.
        alpha = mask_bool.astype(np.float32)
        rim = mask_bool & (dist <= 2.5)
        if hole is not None:
            other_holes = (hole > 127) & ~mask_bool
            if np.any(other_holes):
                near_other = cv2.dilate(other_holes.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                rim &= ~near_other
        if np.any(rim) and int(np.count_nonzero(smooth)) >= 16:
            orig_f = original_crop.astype(np.float32)
            paint_f = painted_work.astype(np.float32)
            ctx_vals = orig_f[smooth]
            ctx_mad = float(np.max(1.4826 * np.median(np.abs(ctx_vals - np.median(ctx_vals, axis=0)), axis=0)))
            rim_tol = max(18.0, min(42.0, ctx_mad * 4.5 + 12.0))
            diff = np.max(np.abs(orig_f - paint_f), axis=2)
            ys, xs = np.nonzero(rim & (diff <= rim_tol))
            if ys.size:
                # A faint text halo can match LaMa's color without matching the nearby paper.
                known = ~mask_bool if hole is None else ~(mask_bool | (hole > 127))
                support = cv2.boxFilter(known.astype(np.float32), -1, (7, 7), normalize=False)[ys, xs]
                totals = cv2.boxFilter(orig_f * known[..., None], -1, (7, 7), normalize=False)[ys, xs]
                reference = totals / np.maximum(support[:, None], 1)
                local_diff = np.max(np.abs(orig_f[ys, xs] - reference), axis=1)
                match = (support >= 6) & (local_diff <= np.clip(4 + ctx_mad * 3, 5, 12))
                ys, xs = ys[match], xs[match]
                t = np.clip((dist[ys, xs] - 1.0) / 1.5, 0.0, 1.0)
                alpha[ys, xs] = 0.35 + 0.65 * (0.5 - 0.5 * np.cos(np.pi * t))
        alpha_3d = alpha[:, :, None]
        blended = painted_work.astype(np.float32) * alpha_3d + original_crop.astype(np.float32) * (1.0 - alpha_3d)
        image[cy1:cy2, cx1:cx2] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    else:
        mask_3d = mask_bool[:, :, None]
        image[cy1:cy2, cx1:cx2] = np.where(mask_3d, painted, original_crop)
    return image
