"""Render gate: never draw translated text over readable source ghost.

Wudang ch1 001_70: a truncated box cleaned only a strip of a two-line bubble,
and the renderer drew Vietnamese straight over the surviving English. Nothing
checked the clean before rendering. This gate closes that hole with cheap
pixel evidence (no model call):

  ink(raw)  = pixels far from the region's dominant background color
  ink(clean)= same test on the cleaned image
  ghost     = ink(clean) overlapping dilated ink(raw), letter-sized components

The check region is the render box expanded to its bubble interior when a
white bubble contains it (ghost lines sit above/below a truncated strip box),
otherwise the box expanded modestly. On failure the caller re-cleans once
with the ghost mask grown into the hole; a second failure blocks the render
and records a blocker instead of painting over the ghost.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GHOST_MIN_PX = 120
GHOST_MIN_RATIO = 0.03
INK_DISTANCE = 50.0


@dataclass
class GateResult:
    ok: bool
    ghost_px: int
    ink_px: int
    ghost_ratio: float
    region: tuple[int, int, int, int]
    ghost_mask: np.ndarray | None  # uint8 255=ghost, region-local
    has_interior: bool = False  # ghost sits in a white bubble interior
    real_interior: bool = False  # box mostly inside the interior (not a fake flood)


def _bubble_region(raw: np.ndarray, rect: tuple[int, int, int, int]):
    """Expand rect to its enclosing white bubble interior when one exists.

    Returns (region, interior_mask) where interior_mask is region-local bool
    of the eroded bubble interior, or None when no white bubble encloses the
    rect (dark bubbles / free text fall back to a modest rect expansion).
    Ink outside the interior (panel art in the region corners) must never
    count as ghost.
    """
    from app.detector.bubble_refine import _fill_external_contours, _is_white_interior

    h, w = raw.shape[:2]
    x1, y1, x2, y2 = rect
    bw, bh = x2 - x1, y2 - y1
    pad_x = max(60, int(0.35 * bw))
    pad_y = max(80, int(1.3 * bh))
    wx1, wy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    wx2, wy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    win = raw[wy1:wy2, wx1:wx2]
    if win.size == 0:
        return rect, None
    white = _is_white_interior(win, min_luma=205, max_sat=45).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    sub = labels[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1]
    vals, counts = np.unique(sub[sub > 0], return_counts=True)
    if vals.size == 0:
        return rect, None
    best = int(vals[int(np.argmax(counts))])
    cx, cy, cw, ch, area = (int(stats[best, i]) for i in range(5))
    if area < 0.35 * bw * bh or cw > 900 or ch > 900:
        return rect, None
    comp = (labels == best).astype(np.uint8)
    filled = _fill_external_contours(comp)
    eroded = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    ys, xs = np.nonzero(eroded)
    if len(ys) == 0:
        return rect, None
    rx1 = max(0, wx1 + int(xs.min()))
    ry1 = max(0, wy1 + int(ys.min()))
    rx2 = min(w, wx1 + int(xs.max()) + 1)
    ry2 = min(h, wy1 + int(ys.max()) + 1)
    rx1, ry1 = min(rx1, x1), min(ry1, y1)
    rx2, ry2 = max(rx2, x2), max(ry2, y2)
    interior = np.zeros((ry2 - ry1, rx2 - rx1), dtype=bool)
    iy1, iy2 = wy1 - ry1, wy1 - ry1 + eroded.shape[0]
    ix1, ix2 = wx1 - rx1, wx1 - rx1 + eroded.shape[1]
    sy1, sy2 = max(0, -iy1), eroded.shape[0] - max(0, iy2 - interior.shape[0])
    sx1, sx2 = max(0, -ix1), eroded.shape[1] - max(0, ix2 - interior.shape[1])
    interior[max(0, iy1):max(0, iy1) + (sy2 - sy1), max(0, ix1):max(0, ix1) + (sx2 - sx1)] = eroded[sy1:sy2, sx1:sx2]
    return (rx1, ry1, rx2, ry2), interior


def _ink_mask(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    dist = np.max(np.abs(img.astype(np.int16) - bg.astype(np.int16)), axis=2)
    return dist >= INK_DISTANCE


RESID_INK_DISTANCE = 38.0


def _resid_ink(img: np.ndarray) -> np.ndarray:
    """Ink = deviation from the LOCAL background field (median 31px).

    A single ring-median background misreads the repainted hole itself as
    ink on red/dark bubbles: the hole fill differs from the ring color, so
    the whole hole became "ghost" (Wudang 001_54/84/17 false blocks). The
    local field follows bubble gradients and hole fill, so only stroke-scale
    residue (real ghost letters, texture spikes) deviates from it.
    """
    field = cv2.medianBlur(img, 31)
    dist = np.max(np.abs(img.astype(np.int16) - field.astype(np.int16)), axis=2)
    return dist >= RESID_INK_DISTANCE


def ghost_check(raw: np.ndarray, clean: np.ndarray, rect: tuple[int, int, int, int],
                mask: np.ndarray | None = None) -> GateResult:
    """Check the clean inside rect's bubble region for readable source ghost.

    `mask` (full-image uint8, 255 = cleaned hole) restricts the search zone
    to the hole's neighborhood: narration text on artwork otherwise drowns
    the check in unchanged panel art. The bubble interior, when found, is
    always searched in full so ghost lines outside a truncated strip mask
    are still caught.
    """
    x1, y1, x2, y2 = (int(v) for v in rect)
    region, interior = _bubble_region(raw, (x1, y1, x2, y2))
    if interior is None:
        # No white bubble: check the rect grown modestly (ghost lines of a
        # truncated strip sit just outside it), letter-size caps below keep
        # panel art from counting as ghost.
        hh, ww = raw.shape[:2]
        gx = max(80, int(0.5 * (x2 - x1)))
        gy = max(48, int(0.7 * (y2 - y1)))
        region = (max(0, x1 - gx), max(0, y1 - gy), min(ww, x2 + gx), min(hh, y2 + gy))
    rx1, ry1, rx2, ry2 = region
    raw_crop = raw[ry1:ry2, rx1:rx2]
    clean_crop = clean[ry1:ry2, rx1:rx2]
    if raw_crop.size == 0 or raw_crop.shape != clean_crop.shape:
        return GateResult(True, 0, 0, 0.0, region, None)

    ink_raw = _resid_ink(raw_crop)
    ink_clean = _resid_ink(clean_crop)
    zone = None
    m_local = None
    hole_core = None
    band = None
    if interior is not None and interior.shape == ink_raw.shape:
        zone = interior.copy()
    if mask is not None and mask.shape[:2] == raw.shape[:2]:
        m_local = mask[ry1:ry2, rx1:rx2] > 127
        m_zone = cv2.dilate(m_local.astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
        zone = m_zone if zone is None else (zone | m_zone)
        hole_core = cv2.dilate(m_local.astype(np.uint8),
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        _dil = cv2.dilate(m_local.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        _ero = cv2.erode(m_local.astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        band = _dil & ~_ero
    # Interior ghost lines sit near the box/mask (a truncated strip's other
    # line); art strokes leaking into a flooded interior tail sit far away.
    near_zone = np.zeros(ink_raw.shape[:2], dtype=bool)
    near_zone[max(0, y1 - ry1):max(0, y2 - ry1), max(0, x1 - rx1):max(0, x2 - rx1)] = True
    if m_local is not None:
        near_zone |= m_local
    near_zone = cv2.dilate(near_zone.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 201))) > 0
    # Spiky shout borders leak into the eroded interior as a thin ring;
    # ghost letters sit well inside. Band = interior within 12px of its edge.
    interior_band = None
    _interior_dist = None
    # A junk box on SFX art can fake an interior (white glyph outlines
    # flood a small component). A real bubble interior contains the box:
    # measured box-in-interior >=0.88 real vs 0.28 fake (Wudang 001_83#b12).
    real_interior = False
    if interior is not None and interior.shape == ink_raw.shape:
        _sub = interior[max(0, y1 - ry1):max(0, y2 - ry1), max(0, x1 - rx1):max(0, x2 - rx1)]
        real_interior = bool(_sub.size and np.count_nonzero(_sub) >= 0.6 * _sub.size)
    if real_interior:
        _interior_dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 5)
        interior_band = interior & (_interior_dist < 12)
    if zone is not None:
        ink_raw = ink_raw & zone
        ink_clean = ink_clean & zone
    ink_px = int(np.count_nonzero(ink_raw))
    if ink_px < 40:
        return GateResult(True, 0, ink_px, 0.0, region, None)

    near_raw = cv2.dilate(ink_raw.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ghost = ink_clean & near_raw
    # Erode once so glow bridges between letters break into letter cores, then
    # keep letter-sized cores; panel-art masses (huge, region-filling) pass.
    cores = cv2.erode(ghost.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rh, rw = ghost.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(ghost)
    # Without a bubble interior to exclude panel art, cap component mass
    # harder: artwork regions form masses far larger than letter cores.
    max_area_share = 0.35 if interior is not None else 0.15
    max_h = 0.85 * rh if interior is not None else max(150.0, 1.8 * (y2 - y1))
    # Letter scale from the raw ink itself: a ghost core cannot be many times
    # larger than the source letters (a bright nebula blob is not a letter).
    max_comp_area = max_area_share * rh * rw
    _n0, _l0, _s0, _ = cv2.connectedComponentsWithStats(ink_raw.astype(np.uint8), connectivity=8)
    _areas = [int(_s0[i, 4]) for i in range(1, _n0) if int(_s0[i, 4]) >= 20]
    if _areas:
        max_comp_area = min(max_comp_area, max(1500.0, 6.0 * float(np.median(_areas))))
    for lid in range(1, n):
        _x, _y, w, h, area = (int(stats[lid, i]) for i in range(5))
        if not (area >= 12 and 5 <= h <= max_h and 3 <= w <= 0.92 * rw and area <= max_comp_area):
            continue
        if area / max(1, w * h) > 0.74:
            continue  # solid mass, not a letter core
        if w * h > 20000 and area / max(1, w * h) < 0.06:
            continue  # long thin curve (bubble outline arc), not letters
        # A real ghost letter still sits on its own raw ink; repaint smudge
        # edges only neighbour raw ink through the dilation halo.
        comp0 = labels == lid
        if int(np.count_nonzero(comp0 & ink_raw)) < 0.30 * area:
            continue
        if band is not None and int(np.count_nonzero(comp0 & band)) > 0.6 * area:
            continue  # repaint edge step on the hole boundary, not a letter
        if interior is None and hole_core is not None:
            # Art case: the clean only claims the hole. A ghost remnant lies
            # inside it; unchanged art edges merely touch it.
            if int(np.count_nonzero(comp0 & hole_core)) < 0.5 * area:
                continue
        if interior is not None and int(np.count_nonzero(comp0 & near_zone)) < 0.25 * area:
            continue
        if interior_band is not None and int(np.count_nonzero(comp0 & interior_band)) > 0.6 * area:
            continue  # bubble border spikes, not ghost letters
        if _interior_dist is not None and float(_interior_dist[comp0].mean()) < 25:
            continue  # shallow border ring (spikes/outline), letters sit deeper
        keep[labels == lid] = True
    keep = keep & ghost
    # Expand kept cores back to their full ghost components so the re-clean
    # hole covers whole letters, not just their eroded cores (letter feet
    # otherwise survive the repaint). Thin stems whose cores erode away are
    # kept on their own letter-like geometry + raw-ink overlap.
    _ng, _lg, _sg, _ = cv2.connectedComponentsWithStats(ghost.astype(np.uint8), connectivity=8)
    hit = set(np.unique(_lg[keep]).tolist()) - {0} if np.any(keep) else set()
    for lid in range(1, _ng):
        if lid in hit:
            continue
        _x, _y, w, h, area = (int(_sg[lid, i]) for i in range(5))
        if area >= 25 and 8 <= h <= max_h and w <= 60:
            comp = _lg == lid
            if band is not None and int(np.count_nonzero(comp & band)) > 0.6 * area:
                continue
            if interior is None and hole_core is not None and int(np.count_nonzero(comp & hole_core)) < 0.5 * area:
                continue
            if interior is not None and int(np.count_nonzero(comp & near_zone)) < 0.25 * area:
                continue
            if interior_band is not None and int(np.count_nonzero(comp & interior_band)) > 0.6 * area:
                continue
            if int(np.count_nonzero(comp & ink_raw)) >= 0.5 * area:
                hit.add(lid)
    if hit:
        keep = np.isin(_lg, list(hit))
    ghost_px = int(np.count_nonzero(keep))
    ratio = ghost_px / max(1, ink_px)
    ok = not (ghost_px >= GHOST_MIN_PX and ratio >= GHOST_MIN_RATIO)
    ghost_mask = (keep.astype(np.uint8) * 255) if ghost_px else None
    return GateResult(ok, ghost_px, ink_px, ratio, region, ghost_mask, interior is not None, real_interior)


def reclean_ghost(clean: np.ndarray, gate: GateResult, inpainter, *, grow_px: int = 9) -> np.ndarray:
    """Re-clean the ghost once: hole = ghost ink grown, painted by the inpainter."""
    if gate.ghost_mask is None or not np.any(gate.ghost_mask):
        return clean
    from app.detector.boxes import BubbleBox

    rx1, ry1, rx2, ry2 = gate.region
    grown = cv2.dilate(
        gate.ghost_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow_px * 2 + 1, grow_px * 2 + 1)),
    )
    ys, xs = np.nonzero(grown)
    gx1, gy1 = int(xs.min()), int(ys.min())
    gx2, gy2 = int(xs.max()) + 1, int(ys.max()) + 1
    if gate.has_interior:
        # White-bubble ghost: paint the hole directly with the bubble's paper
        # surface. Routing through the inpainter rebuilds the mask and can
        # shrink thin letter stems out of the hole, leaving red feet behind.
        # Guard: a junk box on SFX art can fake an interior (white glyph
        # outlines flood); paper-painting there eats the art. Only paint
        # when the ghost neighborhood is mostly paper already.
        from app.inpaint.smart_fill import smart_fill_surface

        region_crop = clean[ry1:ry2, rx1:rx2]
        _nb = cv2.dilate(grown, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) > 0
        _paper_share = float(np.count_nonzero(_nb & (np.min(region_crop, axis=2) >= 220))) / max(1, int(np.count_nonzero(_nb)))
        paper_px = region_crop[(grown <= 127) & (np.min(region_crop, axis=2) >= 220)] if _paper_share >= 0.35 else []
        if len(paper_px):
            paper = np.clip(np.rint(np.median(paper_px, axis=0)), 0, 255).astype(np.uint8)
            out = clean.copy()
            surface = smart_fill_surface(region_crop, grown, paper)
            painted = region_crop.copy()
            painted[grown > 127] = surface if surface is not None else paper
            out[ry1:ry2, rx1:rx2] = painted
            return out
    box = BubbleBox(
        rx1 + gx1, ry1 + gy1, rx1 + gx2, ry1 + gy2, 1.0,
        mask=grown[gy1:gy2, gx1:gx2],
        source_model="render_gate", class_name="text",
        mask_source="text_segmenter",
        safe_to_inpaint=True,
        letters=(gate.ghost_mask[gy1:gy2, gx1:gx2] > 0),
    )
    return inpainter.inpaint(clean, [box])


def sweep_shadow_residue(raw: np.ndarray, clean: np.ndarray, rect: tuple[int, int, int, int],
                         mask: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Paint letter-shadow residue inside a white bubble interior.

    Shout/display letters carry a soft shadow halo wider than the letter
    mask; the clean smears it into a grey/pink streak behind the rendered
    line (Wudang 001_17, 001_41). The streak is too soft for the ghost
    check's stroke test but deviates from the bubble paper. Sweep: interior
    pixels far from paper near the cleaned letters -> paint paper. Smooth
    bubble shading also deviates from flat paper but follows the local
    field, so residue must deviate from BOTH paper and the local field.
    Never blocks; returns (clean, swept_px).
    """
    x1, y1, x2, y2 = (int(v) for v in rect)
    region, interior = _bubble_region(raw, (x1, y1, x2, y2))
    if interior is None:
        return clean, 0
    rx1, ry1, rx2, ry2 = region
    _sub = interior[max(0, y1 - ry1):max(0, y2 - ry1), max(0, x1 - rx1):max(0, x2 - rx1)]
    if not (_sub.size and np.count_nonzero(_sub) >= 0.6 * _sub.size):
        return clean, 0  # fake interior flood on art; nothing to sweep
    crop = clean[ry1:ry2, rx1:rx2]
    if crop.size == 0 or interior.shape != crop.shape[:2]:
        return clean, 0
    paper_px = crop[interior & (np.min(crop, axis=2) >= 220)]
    if len(paper_px) < 200:
        return clean, 0
    paper = np.median(paper_px, axis=0)
    paper_u8 = np.clip(np.rint(paper), 0, 255).astype(np.uint8)
    near = np.zeros(crop.shape[:2], dtype=bool)
    near[max(0, y1 - ry1):max(0, y2 - ry1), max(0, x1 - rx1):max(0, x2 - rx1)] = True
    if mask is not None and mask.shape[:2] == raw.shape[:2]:
        near |= mask[ry1:ry2, rx1:rx2] > 127
    near = cv2.dilate(near.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    ink_raw = _resid_ink(raw[ry1:ry2, rx1:rx2]) & interior
    ink_near = cv2.dilate(ink_raw.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    from app.inpaint.smart_fill import smart_fill_surface

    work = crop.copy()
    swept_total = 0
    flat_paper = int(np.min(paper_u8)) >= 250
    for dev_min, min_area, dl_min in ((28, 60, 12), (18, 15, 8), (12, 15, 3)):
        if flat_paper:
            dl_min = 0  # flat white bubble has no shading to protect
        dev = np.max(np.abs(work.astype(np.int16) - paper.astype(np.int16)), axis=2)
        field = cv2.medianBlur(work, 51)
        dev_local = np.max(np.abs(work.astype(np.int16) - field.astype(np.int16)), axis=2)
        residue = interior & near & (dev >= dev_min) & (dev_local >= dl_min)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(residue.astype(np.uint8), connectivity=8)
        keep = np.zeros_like(residue)
        for lid in range(1, n):
            area = int(stats[lid, 4])
            if area < min_area:
                continue
            comp = labels == lid
            # Soft residue only: hard art strokes (mean dev >120) are not
            # shadow smear and must stay for the ghost check to judge.
            if float(dev[comp].mean()) > 120:
                continue
            if int(np.count_nonzero(comp & ink_near)) >= 0.3 * area:
                keep[comp] = True
        swept = int(np.count_nonzero(keep))
        if swept < (300 if dev_min == 28 else 120):
            continue
        hole = cv2.dilate(keep.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        if int(np.min(paper_u8)) >= 250:
            work[hole > 0] = paper_u8  # flat white bubble: surface fit only reproduces the wisp
        else:
            surface = smart_fill_surface(work, hole, paper_u8)
            work[hole > 0] = surface if surface is not None else paper_u8
        swept_total += swept
    if swept_total == 0:
        return clean, 0
    out = clean.copy()
    out[ry1:ry2, rx1:rx2] = work
    return out, swept_total


def gate_and_reclean(raw: np.ndarray, clean: np.ndarray, rect: tuple[int, int, int, int],
                     inpainter, mask: np.ndarray | None = None) -> tuple[np.ndarray, GateResult, bool]:
    """Gate one box; on failure re-clean once and re-gate.

    Returns (clean, final_gate, recleaned). When final_gate.ok is False the
    caller MUST skip rendering this box and record a blocker.
    """
    clean, _swept = sweep_shadow_residue(raw, clean, rect, mask=mask)
    gate = ghost_check(raw, clean, rect, mask=mask)
    if gate.ok:
        return clean, gate, False
    if gate.has_interior and not gate.real_interior:
        # Fake interior flood on art (junk box on SFX): re-cleaning paints
        # over art and then renders junk text on the smear. Block as-is.
        return clean, gate, False
    clean2 = reclean_ghost(clean, gate, inpainter)
    gate2 = ghost_check(raw, clean2, rect, mask=mask)
    if not gate2.ok:
        # One more round: the first hole can miss letter tops whose cores
        # eroded out of the first ghost mask (Wudang 001_70 old b0).
        clean2 = reclean_ghost(clean2, gate2, inpainter)
        gate2 = ghost_check(raw, clean2, rect, mask=mask)
    return clean2, gate2, True
