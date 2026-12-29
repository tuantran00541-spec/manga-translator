from __future__ import annotations

import cv2
import numpy as np

from app.mask_store import decode_mask_value
from app.render.balloon_layout import box_bounds
from app.text_objects import source_box_ids


def user_position(record: dict) -> bool:
    saved = box_bounds(record.get("auto_geometry"))
    return bool(record.get("manual") or record.get("geometry_overridden") or record.get("origin") == "manual"
                or (saved and not record.get("seam_owner") and box_bounds(record.get("region")) != saved))


def detector_position(obj: dict, source_boxes: dict) -> bool:
    refs = source_box_ids(obj)
    manual_source = bool(refs) and all(ref in source_boxes and user_position(source_boxes[ref]) for ref in refs)
    return bool((refs or obj.get("auto_generated") or obj.get("origin") == "detector" or obj.get("seam_owner"))
                and not (user_position(obj) or manual_source))


def ink_cluster_bounds(mask, origin=(0, 0)):
    """Bounds of the dominant letter cluster in a glyph mask.

    A detector box routinely contains ink that is not this text: SFX
    strokes below the bubble, bubble outline arcs, the neighbouring
    balloon's letters (Grand Duke ch2 p87 / ch1 p102 / ch1 p114). A bbox
    over every mask pixel lets those strays drag the anchor centre and
    inflate the letter block, so the render starts outside the bubble
    and the outline check rejects the bubble as containment. Letters of
    one text block sit within a fraction of a glyph height of each
    other; neighbour ink is separated by a larger empty gap. Cluster
    components by that gap and bound the cluster holding the most ink.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    total = int(binary.sum())
    if total < 4:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for x, y, w, h, area in stats[1:]:
        if area >= 4:
            comps.append((int(x), int(y), int(x + w), int(y + h), int(area)))
    if not comps:
        return None
    significant = [c for c in comps if c[4] >= max(12, 0.005 * total)] or comps
    typical_h = float(np.median([c[3] - c[1] for c in significant]))
    gap = min(64.0, max(10.0, 0.45 * typical_h))
    comps.sort(key=lambda c: c[0])
    parent = list(range(len(comps)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(comps):
        for j in range(i + 1, len(comps)):
            b = comps[j]
            if b[0] - a[2] > gap:
                break
            dx = max(a[0] - b[2], b[0] - a[2], 0)
            dy = max(a[1] - b[3], b[1] - a[3], 0)
            if dx <= gap and dy <= gap:
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[pi] = pj
    clusters: dict[int, list] = {}
    for i, comp in enumerate(comps):
        clusters.setdefault(find(i), []).append(comp)
    best = max(clusters.values(), key=lambda group: sum(c[4] for c in group))
    ox, oy = origin
    return (ox + min(c[0] for c in best), oy + min(c[1] for c in best),
            ox + max(c[2] for c in best), oy + max(c[3] for c in best))


def _visible_ink(original, anchor):
    x1, y1, x2, y2 = anchor
    left, top = max(0, x1 - 2), max(0, y1 - 2)
    right, bottom = min(original.width, x2 + 2), min(original.height, y2 + 2)
    if left >= right or top >= bottom:
        return False
    crop = np.asarray(original.crop((left, top, right, bottom)).convert("RGB"))
    if crop.size == 0:
        return False
    return bool(np.ptp(crop.reshape(-1, 3), axis=0).max() >= 12)


def source_ink_bounds(record, original, clean):
    """Locate source ink using a glyph mask or bounded strokes that disappeared during cleaning."""
    bounds = box_bounds(record)
    if bounds is None:
        return None
    x1, y1, x2, y2 = bounds
    left, top = max(0, x1), max(0, y1)
    right, bottom = min(clean.width, x2), min(clean.height, y2)
    if left >= right or top >= bottom:
        return None
    visible = (left, top, right, bottom)

    seed = decode_mask_value(record.get("letters_mask"))
    if seed is not None and seed.shape == (y2 - y1, x2 - x1):
        visible_seed = seed[top - y1:bottom - y1, left - x1:right - x1]
        anchor = ink_cluster_bounds(visible_seed, (left, top))
        if anchor is not None:
            return anchor if original is None or _visible_ink(original, anchor) else None
    if original is None or min(right - left, bottom - top) < 8:
        if (right - left >= 4 and bottom - top >= 4
                and (record.get("source_role") in ("text_segmenter", "text_proposal")
                     or bool(record.get("source_model")))
                and (original is None or _visible_ink(original, visible))):
            return visible
        return None

    raw = np.asarray(original.crop(visible).convert("RGB"))
    delta = cv2.absdiff(raw, np.asarray(clean.crop(visible).convert("RGB"))).max(axis=2)
    changed = delta >= 20
    if np.count_nonzero(changed) <= .55 * changed.size:
        _, labels, pieces, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
        keep = (pieces[:, cv2.CC_STAT_AREA] >= 12) & (pieces[:, cv2.CC_STAT_HEIGHT] >= 5)
        keep[0] = False
        anchor = ink_cluster_bounds(keep[labels], (left, top))
        if anchor is not None and _visible_ink(original, anchor):
            return anchor

    # Rule 1: trust verified detector boxes directly (e.g. blurred text_proposal or small boxes
    # where inpainting covers >55% of the box) whenever original image has visible contrast there.
    if (right - left >= 4 and bottom - top >= 4
            and (record.get("source_role") in ("text_segmenter", "text_proposal")
                 or bool(record.get("source_model")))
            and _visible_ink(original, visible)):
        return visible
    return None


def detector_anchors(obj, source_boxes, original, clean):
    """Require an independent ink anchor for each source joined into an automatic text object."""
    refs = source_box_ids(obj)
    records = [source_boxes.get(ref) for ref in sorted(refs)] if refs else [
        {**(obj.get("region") or {}), "letters_mask": obj.get("letters_mask")}
    ]
    if any(record is None or record.get("removed") or
           (record.get("ocr_eligible") is False and not obj.get("seam_owner")) for record in records):
        return ()
    anchors = []
    for record in records:
        anchor = source_ink_bounds(record, original, clean)
        if anchor is None:
            # Retry bounded OCR geometry with independent source evidence;
            # never silently discard a fragment belonging to a joined object.
            bounds = box_bounds(record)
            hint = box_bounds(record.get("ocr_text_region"))
            if bounds is not None and hint is not None and (
                bounds[0] <= hint[0] < hint[2] <= bounds[2] and bounds[1] <= hint[1] < hint[3] <= bounds[3]
            ):
                anchor = source_ink_bounds(dict(zip(("x1","y1","x2","y2"), hint)), original, clean)
        if anchor is None:
            return ()
        anchors.append(anchor)
    return tuple(anchors)


def anchor_union(anchors):
    return tuple((min if i < 2 else max)(anchor[i] for anchor in anchors) for i in range(4))


def covers_source_ink(region, anchor):
    left, top, right, bottom = region
    x1, y1, x2, y2 = anchor
    width = max(0, min(x2, right) - max(x1, left))
    height = max(0, min(y2, bottom) - max(y1, top))
    return width * height >= .72 * (x2 - x1) * (y2 - y1)


def ink_window(anchor, region):
    """Allow typographic breathing room inside the actual detection around measured ink."""
    x1, y1, x2, y2 = anchor
    gap = max(8, round(.15 * min(x2 - x1, y2 - y1)))
    return (max(region[0], x1 - gap), max(region[1], y1 - gap),
            min(region[2], x2 + gap), min(region[3], y2 + gap))


def free_text_surface(clean, region, anchor):
    """Allow expansion inside a detection only over a connected quiet colour surface.
    Original lettering footprint is retained even on complex artwork.
    """
    x1, y1, x2, y2 = region
    if not (0 <= x1 < x2 <= clean.width and 0 <= y1 < y2 <= clean.height):
        return None
    a, b, c, d = ink_window(anchor, region)
    if a >= c or b >= d:
        return None
    pixels = np.asarray(clean.crop(region).convert("RGB"))
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB).astype(np.float32)
    seed = lab[b-y1:d-y1, a-x1:c-x1]
    median = np.median(seed.reshape(-1, 3), axis=0)
    distance = np.linalg.norm(lab - median, axis=2)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    edge = cv2.dilate(cv2.Canny(gray, 60, 140), np.ones((3, 3), np.uint8)) > 0
    quiet = (distance <= 20) & ~edge
    safe = np.zeros(gray.shape, dtype=bool)
    safe[b-y1:d-y1, a-x1:c-x1] = True
    if np.mean(quiet[b-y1:d-y1, a-x1:c-x1]) >= .82:
        _, labels = cv2.connectedComponents(quiet.astype(np.uint8), connectivity=8)
        touching = np.unique(labels[safe & quiet])
        safe |= np.isin(labels, touching[touching != 0])
    safe.setflags(write=False)
    return (region, safe)


def bubble_mask_is_clean(bmask: dict | None, kbox: tuple[int, int, int, int], source_image=None) -> bool:
    """Rule 2: accept a flood-filled bubble_mask only when it is clean and non-leaked around kbox.

    When rejected (e.g. flood-fill leaked onto panel art, characters, or dense starburst rays),
    render falls back directly to the saved Kiuyha detector box.
    """
    if not isinstance(bmask, dict) or bmask.get("kind") != "bubble":
        return False
    bbox = bmask.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return False
    try:
        bx1, by1, bx2, by2 = (int(v) for v in bbox)
        kx1, ky1, kx2, ky2 = (int(v) for v in kbox)
    except (TypeError, ValueError):
        return False
    bw, bh = bx2 - bx1, by2 - by1
    kw, kh = kx2 - kx1, ky2 - ky1
    if bw <= 0 or bh <= 0 or kw <= 0 or kh <= 0:
        return False

    # 1. Extreme horizontal expansion (panel leak) — exempt tiny 1-2 glyph boxes (kw <= 80) like "!?".
    if kw > 80 and bw > 2.4 * kw:
        return False

    # 1b. Gutter leak (worst-12 murim1 p101): flood fill escaped through
    # the bubble tail notch into the white gutter, so the mask spans the
    # full page width while the letter anchor is less than half as wide.
    # Signature is rare in the 693-slice gate set (3/2043 objects).
    if kw > 80 and bw > 2.0 * kw and source_image is not None:
        _iw = getattr(source_image, "width", None)
        if _iw is None and hasattr(source_image, "shape"):
            _iw = source_image.shape[1]
        if _iw and bx1 <= 2 and bx2 >= int(_iw) - 2:
            return False

    # 2. Strong 1-sided shift pulling bubble center far away from the detected text box.
    bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    kcx, kcy = (kx1 + kx2) / 2.0, (ky1 + ky2) / 2.0
    b_diag = max(1.0, (bw * bw + bh * bh) ** 0.5)
    shift = ((bcx - kcx) ** 2 + (bcy - kcy) ** 2) ** 0.5
    if shift > 0.24 * b_diag and shift > 45.0:
        return False

    # 3. Hollow/L-shaped mask wrapping around characters (only when polygon/span geometry exists).
    inter = None
    if bmask.get("pixel_spans") or bmask.get("rows"):
        from app.render.composition import _interior
        try:
            inter = _interior((bx1, by1, bx2, by2), bmask, False)
            if inter is not None and inter.size > 0:
                if float(np.count_nonzero(inter)) / float(inter.size) < 0.42:
                    return False
        except (TypeError, ValueError):
            inter = None

    # 4. Artwork edge density inside the extra bubble interior outside kbox (clean bubble interiors are blank).
    if source_image is not None:
        # Crop to the bubble first: source_image may be the whole global
        # canvas (tens of thousands of px tall); converting it per object
        # made render crawl for tens of minutes on long chapters.
        if hasattr(source_image, "crop"):
            iw, ih = source_image.size
            crop_box = (max(0, bx1), max(0, by1), min(iw, bx2), min(ih, by2))
            arr = np.asarray(source_image.crop(crop_box).convert("RGB"))
            ox, oy = crop_box[0], crop_box[1]
        else:
            arr = np.asarray(source_image)
            ox = oy = 0
        if arr.ndim == 3 and arr.shape[0] > 0 and arr.shape[1] > 0:
            h, w = arr.shape[:2]
            cx1, cy1, cx2, cy2 = max(0, bx1 - ox), max(0, by1 - oy), min(w, bx2 - ox), min(h, by2 - oy)
            if cx2 - cx1 > 12 and cy2 - cy1 > 12:
                patch = cv2.cvtColor(arr[cy1:cy2, cx1:cx2], cv2.COLOR_RGB2GRAY)
                m = np.ones(patch.shape, dtype=bool)
                if inter is not None and inter.shape == (bh, bw):
                    sub_inter = (inter[cy1 + oy - by1:cy2 + oy - by1, cx1 + ox - bx1:cx2 + ox - bx1] > 0).astype(np.uint8)
                    eroded = cv2.erode(sub_inter, np.ones((7, 7), np.uint8)) > 0
                    if int(np.count_nonzero(eroded)) >= 250:
                        m &= eroded
                lx1, ly1 = max(0, kx1 - ox - cx1), max(0, ky1 - oy - cy1)
                lx2, ly2 = min(cx2 - cx1, kx2 - ox - cx1), min(cy2 - cy1, ky2 - oy - cy1)
                if lx2 > lx1 and ly2 > ly1:
                    m[ly1:ly2, lx1:lx2] = False
                m[:5, :] = False
                m[-5:, :] = False
                m[:, :5] = False
                m[:, -5:] = False
                if int(np.count_nonzero(m)) >= 250:
                    edges = cv2.Canny(patch, 80, 180) > 0
                    if float(edges[m].mean()) > 0.08:
                        return False

    return True
