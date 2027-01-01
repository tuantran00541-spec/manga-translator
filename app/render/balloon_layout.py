import copy
import hashlib
import json
import math
import threading
from collections import OrderedDict
from statistics import median

import cv2
import numpy as np
from PIL import Image

from app.detector.bubble_mask import MASK_ROWS, PageEdges, derive_bubble_mask, find_waist, mask_row_spans, split_bubble_mask
from app.mask_store import decode_mask_value
from app.ocr.reading_order import reconstruct_reading_order
from app.render.source_size import source_cap_px
from app.region_policy import geometry_center_in_regions, overlap_share


REGION_KEYS = ("x1", "y1", "x2", "y2")
_DERIVED_MASK_CACHE: OrderedDict = OrderedDict()
_DERIVED_MASK_CACHE_LOCK = threading.Lock()
_DERIVED_MASK_CACHE_MAX = 256


def _interior(frame, mask, ellipse):
    x1, y1, x2, y2 = frame
    w, h = x2 - x1, y2 - y1
    inside = np.ones((h, w), dtype=np.uint8)
    if mask is not None:
        inside.fill(0)
        if mask.get("kind") != "none" and isinstance(mask.get("rows"), list):
            bbox = mask.get("bbox")
            rows = mask.get("rows") or []
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and rows:
                mx1, my1, mx2, my2 = (int(v) for v in bbox)
                mh = max(1, my2 - my1)
                n_rows = len(rows)
                for idx, spans in enumerate(rows):
                    top = my1 + int(idx * mh / n_rows)
                    bottom = my1 + int((idx + 1) * mh / n_rows)
                    ya, yb = max(0, top - y1), min(h, bottom - y1)
                    if ya >= yb or not isinstance(spans, (list, tuple)):
                        continue
                    for span in spans:
                        if isinstance(span, (list, tuple)) and len(span) >= 2:
                            a, b = max(0, int(span[0]) - x1), min(w, int(span[1]) - x1)
                            if a < b:
                                inside[ya:yb, a:b] = 1
    elif ellipse:
        inside.fill(0)
        cv2.ellipse(
            inside, (w // 2, h // 2), (max(1, w // 2 - 1), max(1, h // 2 - 1)),
            0, 0, 360, 1, -1,
        )
    return inside


def _edge_distances(inside):
    return cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]


def _mask_has_narrow_waist(mask) -> bool:
    waist = find_waist(mask)
    if waist is None:
        return False
    if waist["orientation"] == "vertical":
        return True
    lobe_widths = waist.get("lobe_widths")
    if not lobe_widths:
        return False
    narrowest = max((b - a for a, b in mask_row_spans(mask, waist["cut_y"])), default=0)
    return 2 * narrowest < min(lobe_widths)


def _shift_derived_mask(mask: dict, dx: int, dy: int) -> dict:
    if not dx and not dy:
        return mask
    x1, y1, x2, y2 = mask["bbox"]
    shifted = dict(mask)
    shifted["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    if "cx" in shifted:
        shifted["cx"] = shifted["cx"] + dx
    if "cy" in shifted:
        shifted["cy"] = shifted["cy"] + dy
    return shifted


def _to_bgr(arr: np.ndarray) -> np.ndarray:
    return arr[:, :, :3][:, :, ::-1].copy() if arr.ndim == 3 else arr


def _derived_mask(image, box, letter_box):
    box_t = tuple(int(v) for v in box)
    letter_t = tuple(int(v) for v in letter_box) if letter_box is not None else None
    is_pil = isinstance(image, Image.Image)
    if is_pil:
        width, height = image.size
        mode_sig = image.mode
        arr_full = None
    else:
        arr_full = np.asarray(image)
        height, width = arr_full.shape[:2]
        mode_sig = (arr_full.shape[2:] if arr_full.ndim > 2 else (), str(arr_full.dtype))

    x1, y1, x2, y2 = box_t
    margin = max(120, max(x2 - x1, y2 - y1))
    cx1, cy1 = max(0, x1 - margin), max(0, y1 - margin)
    cx2, cy2 = min(width, x2 + margin), min(height, y2 + margin)
    has_crop = cx2 > cx1 and cy2 > cy1
    crop_arr = None
    if has_crop:
        if is_pil:
            crop_pil = image.crop((cx1, cy1, cx2, cy2))
            try:
                crop_arr = np.ascontiguousarray(crop_pil)
            finally:
                crop_pil.close()
        else:
            crop_arr = np.ascontiguousarray(arr_full[cy1:cy2, cx1:cx2])
        digest = hashlib.md5(memoryview(crop_arr)).hexdigest()
    else:
        digest = ""

    key = (box_t, letter_t, (width, height), mode_sig, digest)
    with _DERIVED_MASK_CACHE_LOCK:
        hit = _DERIVED_MASK_CACHE.get(key)
        if hit is not None:
            _DERIVED_MASK_CACHE.move_to_end(key)
            return copy.deepcopy(hit)

    seed = ((letter_t[0] + letter_t[2]) // 2, (letter_t[1] + letter_t[3]) // 2) if letter_t is not None else None
    mask = None
    full_crop = (cx1 == 0 and cy1 == 0 and cx2 == width and cy2 == height)
    if has_crop and crop_arr is not None:
        local_box = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
        local_seed = (seed[0] - cx1, seed[1] - cy1) if seed is not None else None
        local_mask = derive_bubble_mask(_to_bgr(crop_arr), local_box, seed=local_seed)
        mask = _shift_derived_mask(local_mask, cx1, cy1)
    if mask is None:
        arr = np.asarray(image) if is_pil else arr_full
        mask = derive_bubble_mask(_to_bgr(arr), box_t, seed=seed)

    with _DERIVED_MASK_CACHE_LOCK:
        _DERIVED_MASK_CACHE[key] = copy.deepcopy(mask)
        _DERIVED_MASK_CACHE.move_to_end(key)
        while len(_DERIVED_MASK_CACHE) > _DERIVED_MASK_CACHE_MAX:
            _DERIVED_MASK_CACHE.popitem(last=False)
    return mask


def box_bounds(box):
    try:
        x1, y1, x2, y2 = (int(box[key]) for key in REGION_KEYS)
    except (KeyError, TypeError, ValueError):
        return None
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def _union(bounds):
    return (min(b[0] for b in bounds), min(b[1] for b in bounds),
            max(b[2] for b in bounds), max(b[3] for b in bounds))


def anchor_coverage(mask, box):
    x1, y1, x2, y2 = box
    mx1, my1, mx2, my2 = map(int, mask["bbox"])
    if x2 <= x1 or y2 <= y1 or x2 <= mx1 or x1 >= mx2 or y2 <= my1 or y1 >= my2:
        return 0.0
    stride = max(1, (y2 - y1) // 16)
    widths = [sum(max(0, min(x2, right) - max(x1, left))
                  for left, right in mask_row_spans(mask, y))
              for y in range(y1 + stride // 2, y2, stride)]
    return sum(widths) / ((x2 - x1) * len(widths)) if widths else 0.0


def _contains_outline(mask, outline):
    x1, y1, x2, y2 = map(int, mask["bbox"])
    a, b, c, d = map(int, outline["bbox"])
    area = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
    return area >= 0.88 * (c - a) * (d - b)


def verified_outline(image, anchors, outlines, load_source=None, *, min_coverage=0.50, search_region=None,
                     clean_edges: PageEdges | None = None, source_edges: PageEdges | None = None):
    union = _union(anchors)
    region = search_region or union

    def trace(canvas, pe=None):
        if isinstance(canvas, np.ndarray):
            seed = ((union[0] + union[2]) // 2, (union[1] + union[3]) // 2)
            return derive_bubble_mask(canvas, region, seed=seed, page_edges=pe)
        return _derived_mask(canvas, region, union)

    def agrees(mask):
        return (mask is not None and mask["kind"] == "bubble"
                and all(anchor_coverage(mask, a) >= min_coverage for a in anchors)
                and all(outline is None or _contains_outline(mask, outline) for outline in outlines))

    existing = [outline for outline in outlines if outline is not None]
    if len(existing) >= 2 and all(outline["bbox"] == existing[0]["bbox"]
                                  and outline.get("rows") == existing[0].get("rows") for outline in existing):
        if agrees(existing[0]):
            return existing[0]
    mask = trace(image, clean_edges)
    if agrees(mask):
        return mask
    original = load_source() if load_source is not None else None
    if original is not None:
        mask = trace(original, source_edges)
        if agrees(mask):
            return mask
    return None


def _chamber_mask(interior, frame):
    ys, xs = np.nonzero(interior)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if min(x2 - x1, y2 - y1) < MASK_ROWS:
        return None
    ox, oy = frame[:2]
    rows = []
    height = y2 - y1
    for i in range(MASK_ROWS):
        top = y1 + i * height // MASK_ROWS
        bottom = y1 + (i + 1) * height // MASK_ROWS
        edges = np.flatnonzero(np.diff(interior[top:bottom, x1:x2].all(axis=0), prepend=False, append=False))
        rows.append([[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])])
    return {"kind": "bubble", "bbox": [ox + x1, oy + y1, ox + x2, oy + y2],
            "cx": ox + round(float(xs.mean())), "cy": oy + round(float(ys.mean())), "rows": rows}


def _pinch_chord_chambers(interior, distance, frame, peak, area):
    """Split a wide-neck figure-8 outline along the chord joining two opposite concavity pinches."""
    k_rad = max(3, int(round(peak * 0.16)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rad + 1, 2 * k_rad + 1))
    core = cv2.morphologyEx(interior, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ()
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 4:
        return ()
    core_area = float(cv2.contourArea(cnt))
    if core_area < 0.40 * area:
        return ()
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 3:
        return ()
    try:
        defects = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        return ()
    if defects is None or len(defects) < 2:
        return ()

    min_depth = max(12.0, 0.22 * peak)
    pinches = []
    for row in defects.reshape(-1, 4):
        depth = float(row[3]) / 256.0
        if depth >= min_depth:
            pt = cnt[int(row[2])].ravel()
            pinches.append((depth, int(pt[0]), int(pt[1])))
    if len(pinches) < 2:
        return ()
    pinches.sort(reverse=True)
    pinches = pinches[:6]

    core_mask = np.zeros_like(interior)
    cv2.drawContours(core_mask, [cnt], -1, 1, thickness=-1)
    h, w = interior.shape
    ext = max(6, k_rad // 2 + 2)
    best = None

    for i in range(len(pinches)):
        d1, x1, y1 = pinches[i]
        for j in range(i + 1, len(pinches)):
            d2, x2, y2 = pinches[j]
            chord_len = math.hypot(x2 - x1, y2 - y1)
            if chord_len < max(16.0, 0.35 * peak):
                continue
            dx, dy = (x2 - x1) / chord_len, (y2 - y1) / chord_len
            steps = max(12, int(chord_len // 4))
            xs = np.clip(np.round(np.linspace(x1, x2, steps)).astype(int), 0, w - 1)
            ys = np.clip(np.round(np.linspace(y1, y2, steps)).astype(int), 0, h - 1)
            if float(np.count_nonzero(core_mask[ys, xs])) / steps < 0.78:
                continue

            cut_img = core_mask.copy()
            cv2.line(
                cut_img,
                (int(round(x1 - dx * ext)), int(round(y1 - dy * ext))),
                (int(round(x2 + dx * ext)), int(round(y2 + dy * ext))),
                0,
                thickness=3,
            )
            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(cut_img, connectivity=4)
            if n_cc < 3:
                continue
            order = sorted(range(1, n_cc), key=lambda k: cc_stats[k, cv2.CC_STAT_AREA], reverse=True)
            la, lb = order[0], order[1]
            area_a, area_b = int(cc_stats[la, cv2.CC_STAT_AREA]), int(cc_stats[lb, cv2.CC_STAT_AREA])
            if min(area_a, area_b) < 0.16 * core_area or (area_a + area_b) < 0.88 * core_area:
                continue

            pa_mask, pb_mask = (cc_lbl == la), (cc_lbl == lb)
            ya, xa = np.nonzero(pa_mask)
            yb, xb = np.nonzero(pb_mask)
            w_a = float((xa * dx + ya * dy).max() - (xa * dx + ya * dy).min())
            w_b = float((xb * dx + yb * dy).max() - (xb * dx + yb * dy).min())
            lobe_w = min(w_a, w_b)
            if lobe_w <= 0 or chord_len > 0.78 * lobe_w:
                continue

            n_a = (xa - x1) * (-dy) + (ya - y1) * dx
            n_b = (xb - x1) * (-dy) + (yb - y1) * dx
            if float(np.median(n_a)) * float(np.median(n_b)) >= 0:
                continue
            if min(float(np.percentile(np.abs(n_a), 98)), float(np.percentile(np.abs(n_b), 98))) < 0.65 * peak:
                continue

            da, db = distance * pa_mask, distance * pb_mask
            pya, pxa = np.unravel_index(np.argmax(da), da.shape)
            pyb, pxb = np.unravel_index(np.argmax(db), db.shape)
            peak_a, peak_b = float(da[pya, pxa]), float(db[pyb, pxb])
            if min(peak_a, peak_b) < 0.45 * peak:
                continue
            if float(distance[ys, xs].max()) > 0.94 * min(peak_a, peak_b):
                continue
            if math.hypot(pxa - pxb, pya - pyb) < 0.42 * (peak_a + peak_b):
                continue

            score = (1.0 - chord_len / lobe_w, min(d1, d2))
            if best is None or score > best[0]:
                dists = [
                    cv2.distanceTransform((cc_lbl != lid).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                    for lid in (la, lb)
                ]
                owners = np.argmin(dists, axis=0)
                best = (score, (owners == 0) & (interior != 0), (owners == 1) & (interior != 0))

    if best is None:
        return ()
    _, mask_a, mask_b = best
    chambers = (_chamber_mask(mask_a, frame), _chamber_mask(mask_b, frame))
    if not all(chambers):
        return ()
    return tuple(sorted(chambers, key=lambda c: (c["bbox"][1], c["bbox"][0])))


def _stepped_rect_split_axis(binary, *, _depth: int = 0):
    """Find a horizontal cut splitting a stepped union of 2+ overlapping rectangles."""
    h, w = binary.shape
    if h < 40 or w < 40:
        return None
    total = int(np.count_nonzero(binary))
    if total / (h * w) >= 0.91:
        return None
    rows_on = np.any(binary != 0, axis=1)
    if not np.all(rows_on[2:-2]):
        return None
    lefts = np.argmax(binary != 0, axis=1)
    rights = w - 1 - np.argmax(binary[:, ::-1] != 0, axis=1)
    min_h = max(16, int(round(0.10 * h)))
    min_step = max(12, int(round(0.10 * w)))

    candidates = set()
    for y in range(min_h, h - min_h + 1):
        y0 = max(0, y - 2)
        y1 = min(h - 1, y + 1)
        if max(abs(int(lefts[y1]) - int(lefts[y0])), abs(int(rights[y1]) - int(rights[y0]))) >= min_step:
            for dy in (-1, 0, 1):
                cy = y + dy
                if min_h <= cy <= h - min_h:
                    candidates.add(cy)
    if not candidates:
        return None

    best = None
    for cut in sorted(candidates):
        top = binary[:cut, :]
        bot = binary[cut:, :]
        ty, tx = np.nonzero(top)
        by, bx = np.nonzero(bot)
        if not len(tx) or not len(bx):
            continue
        tx1, tx2 = int(tx.min()), int(tx.max()) + 1
        ty1, ty2 = int(ty.min()), int(ty.max()) + 1
        bx1, bx2 = int(bx.min()), int(bx.max()) + 1
        by1, by2 = int(by.min()), int(by.max()) + 1
        tw, th = tx2 - tx1, ty2 - ty1
        bw, bh = bx2 - bx1, by2 - by1
        if min(tw, bw) < 20 or min(th, bh) < 16:
            continue
        if max(abs(tx1 - bx1), abs(tx2 - bx2)) < min_step:
            continue
        fill_top = len(tx) / (tw * th)
        fill_bot = len(bx) / (bw * bh)
        if fill_top >= 0.90 and fill_bot >= 0.90:
            score = (1, min(fill_top, fill_bot), fill_top + fill_bot)
        elif _depth < 2 and fill_top >= 0.90 and _stepped_rect_split_axis(bot[by1:by2, bx1:bx2], _depth=_depth + 1) is not None:
            score = (0, fill_top, fill_top + fill_bot)
        elif _depth < 2 and fill_bot >= 0.90 and _stepped_rect_split_axis(top[ty1:ty2, tx1:tx2], _depth=_depth + 1) is not None:
            score = (0, fill_bot, fill_top + fill_bot)
        else:
            continue
        if best is None or score > best[0]:
            best = (score, cut)
    return best


def _stepped_rect_chambers(interior, frame):
    """Split a stepped / L-shaped union of two overlapping rectangular narration boxes."""
    binary = (interior != 0).astype(np.uint8)
    best_h = _stepped_rect_split_axis(binary)
    best_v = _stepped_rect_split_axis(binary.T)
    if best_h is None and best_v is None:
        return ()
    if best_v is None or (best_h is not None and best_h[0] >= best_v[0]):
        cut = best_h[1]
        mask_a = np.zeros_like(binary)
        mask_b = np.zeros_like(binary)
        mask_a[:cut, :] = binary[:cut, :]
        mask_b[cut:, :] = binary[cut:, :]
    else:
        cut = best_v[1]
        mask_a = np.zeros_like(binary)
        mask_b = np.zeros_like(binary)
        mask_a[:, :cut] = binary[:, :cut]
        mask_b[:, cut:] = binary[:, cut:]
    chambers = (_chamber_mask(mask_a, frame), _chamber_mask(mask_b, frame))
    if not all(chambers):
        return ()
    return tuple(sorted(chambers, key=lambda c: (c["bbox"][1], c["bbox"][0])))


_CHAMBERS_CACHE: OrderedDict = OrderedDict()
_CHAMBERS_CACHE_MAX = 512


def balloon_chambers(mask, *, _depth: int = 0):
    """Split a connected outline when it has two or more distinct interior cores.

    Cached by outline geometry: the same bubble outline is queried per
    text object, and the pinch-chord search is expensive on large
    global-seam outlines (repeated calls stalled chapter render).
    """
    try:
        key = (_depth, hashlib.md5(json.dumps(
            [mask.get("bbox"), mask.get("rows"), mask.get("pixel_spans")],
            separators=(",", ":")).encode()).hexdigest())
    except (TypeError, ValueError, AttributeError):
        key = None
    if key is not None and key in _CHAMBERS_CACHE:
        _CHAMBERS_CACHE.move_to_end(key)
        return _CHAMBERS_CACHE[key]
    result = _balloon_chambers_uncached(mask, _depth=_depth)
    if key is not None:
        _CHAMBERS_CACHE[key] = result
        while len(_CHAMBERS_CACHE) > _CHAMBERS_CACHE_MAX:
            _CHAMBERS_CACHE.popitem(last=False)
    return result


def _balloon_chambers_uncached(mask, *, _depth: int = 0):
    frame = tuple(map(int, mask["bbox"]))
    if min(frame[2] - frame[0], frame[3] - frame[1]) < 48:
        return ()
    interior = _interior(frame, mask, False)
    distance = _edge_distances(interior)
    peak = float(distance.max())
    if peak < 12:
        return ()
    area = np.count_nonzero(interior)
    for ratio in (0.35, 0.42, 0.48, 0.54, 0.60, 0.66, 0.72, 0.78, 0.22, 0.28, 0.16):
        level = peak * ratio
        count, labels, stats, centres = cv2.connectedComponentsWithStats(
            (distance > level).astype(np.uint8), connectivity=8)
        if count <= 2:
            continue
        cores = []
        for label in range(1, count):
            min_area_share = 0.008 if ratio < .20 else (0.012 if ratio < .35 else 0.022)
            if stats[label, cv2.CC_STAT_AREA] < min_area_share * area:
                continue
            radius = float(distance[labels == label].max())
            if ratio < .20:
                min_radius = max(12, .25 * peak, level + .08 * peak)
            elif ratio < .35:
                min_radius = max(12, .34 * peak, level + .10 * peak)
            else:
                min_radius = max(.53 * peak, level + .12 * peak)
            if radius >= min_radius:
                cores.append((label, radius))
        if len(cores) < 2 or len(cores) > 4 or (ratio >= .35 and len(cores) != count - 1):
            continue
        min_sep = 0.80 if ratio < .20 else 0.73
        if any(math.dist(centres[a], centres[b]) < min_sep * (ra + rb)
               for i, (a, ra) in enumerate(cores) for b, rb in cores[i + 1:]):
            continue
        # Assign every part of the outline to its nearest interior core.
        distances = [cv2.distanceTransform((labels != label).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                     for label, _ in cores]
        owners = np.argmin(distances, axis=0)
        chambers = tuple(_chamber_mask((owners == i) & (interior != 0), frame) for i in range(len(cores)))
        if all(chambers):
            break
    else:
        if _mask_has_narrow_waist(mask):
            chambers = split_bubble_mask(mask, find_waist(mask)) or ()
        else:
            chambers = _pinch_chord_chambers(interior, distance, frame, peak, area) or _stepped_rect_chambers(interior, frame)
    if chambers and _depth < 2:
        expanded = []
        for chamber in chambers:
            sub = balloon_chambers(chamber, _depth=_depth + 1)
            if sub and len(expanded) + len(sub) <= 4:
                expanded.extend(sub)
            else:
                expanded.append(chamber)
        if len(expanded) > len(chambers):
            return tuple(sorted(expanded, key=lambda c: (c["bbox"][1], c["bbox"][0])))
    return chambers


def owning_chamber(chambers, anchor):
    shares = sorted(((anchor_coverage(mask, anchor), i) for i, mask in enumerate(chambers)), reverse=True)
    if not shares:
        return None
    if len(shares) == 1 and shares[0][0] >= 0.50:
        return shares[0][1]
    if shares[0][0] >= 0.64 and shares[0][0] - shares[1][0] >= .15:
        return shares[0][1]
    return None


def _anchor(box, bounds):
    x1, y1, x2, y2 = bounds
    letters = box.get("_letters_array")
    if letters is None:
        letters = decode_mask_value(box.get("letters_mask"))
    if letters is not None and letters.shape == (y2 - y1, x2 - x1) and letters.any():
        ys, xs = np.nonzero(letters)
        return x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1
    return bounds


def _outline(box, width, core):
    if not isinstance(box, dict) or box.get("kind") != "bubble":
        return None
    frame = box.get("bbox")
    if not isinstance(frame, (tuple, list)) or len(frame) != 4 or len(box.get("rows") or ()) != MASK_ROWS:
        return None
    x1, y1, x2, y2 = frame
    if 0 <= x1 < x2 <= width and core[0] < y1 < y2 < core[1]:
        return box
    return None


def _nearby(a, b, first, second):
    if first and (overlap_share(first["bbox"], b) or second and overlap_share(first["bbox"], second["bbox"])):
        return True
    if second and overlap_share(second["bbox"], a):
        return True
    ah, bh = a[3] - a[1], b[3] - b[1]
    return (max(a[0], b[0]) - min(a[2], b[2]) <= min(ah, bh)
            and max(a[1], b[1]) - min(a[3], b[3]) <= max(ah, bh))


def _has_lettering_background(clean, mask):
    _, top, _, bottom = mask["bbox"]
    samples = [clean[y, a:b:4] for y in range(top, bottom, 4) for a, b in mask_row_spans(mask, y)]
    if not samples:
        return False
    pixels = np.concatenate(samples)
    centre = np.median(pixels, axis=0)
    distance = np.max(np.abs(pixels - centre), axis=1)
    return np.count_nonzero(distance <= 32) >= 0.70 * len(distance)


def _plain_outline(mask):
    inside = _interior(mask["bbox"], mask, False)
    contours, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    hull = cv2.convexHull(np.concatenate(contours))
    return sum(cv2.contourArea(edge) for edge in contours) >= 0.925 * cv2.contourArea(hull)


def _partition_mask_by_anchors(mask, anchors):
    """Partition a connected multi-lobe white mask into one disjoint chamber per anchor."""
    frame = tuple(int(v) for v in mask["bbox"])
    interior = _interior(frame, mask, False)
    if interior.size == 0 or not interior.any() or len(anchors) < 2:
        return ()
    ox, oy = frame[0], frame[1]
    h, w = interior.shape
    raw_seeds = []
    for ax1, ay1, ax2, ay2 in anchors:
        seed = np.zeros((h, w), dtype=np.uint8)
        lx1, ly1 = max(0, int(ax1) - ox), max(0, int(ay1) - oy)
        lx2, ly2 = min(w, int(ax2) - ox), min(h, int(ay2) - oy)
        if lx2 > lx1 and ly2 > ly1:
            seed[ly1:ly2, lx1:lx2] = interior[ly1:ly2, lx1:lx2]
        raw_seeds.append(seed)
    # Exclude overlap pixels claimed by 2+ anchors so overlapping diagonal bboxes
    # split symmetrically along the midline instead of letting idx=0 steal the overlap.
    claim_count = np.sum(raw_seeds, axis=0)
    distances = []
    for idx, (ax1, ay1, ax2, ay2) in enumerate(anchors):
        seed = np.where((raw_seeds[idx] > 0) & (claim_count == 1), 1, 0).astype(np.uint8)
        if not np.any(seed):
            cx = max(0, min(w - 1, int(round((ax1 + ax2) * 0.5)) - ox))
            cy = max(0, min(h - 1, int(round((ay1 + ay2) * 0.5)) - oy))
            seed[cy, cx] = 1
        distances.append(cv2.distanceTransform((seed == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE))
    owners = np.argmin(distances, axis=0)
    out = []
    for idx in range(len(anchors)):
        sub = (owners == idx) & (interior != 0)
        chamber = _chamber_mask(sub, frame) if np.any(sub) else None
        out.append(chamber)
    return tuple(out)


def plan_balloon_regions(
    original,
    clean,
    boxes,
    *,
    core=None,
    preserve_regions=(),
):
    """Assign detector evidence to verified balloon interiors before translation."""
    height, width = original.shape[:2]
    core = core or (0, height)
    items = []
    for box in boxes:
        if (not box.get("id") or box.get("removed") or box.get("manual") or box.get("geometry_overridden")
                or box.get("ocr_eligible") is False or box.get("deferred_reason")
                or geometry_center_in_regions(box, preserve_regions)):
            continue
        bounds = box_bounds(box)
        if bounds and 0 <= bounds[0] < bounds[2] <= width and core[0] <= bounds[1] < bounds[3] <= core[1]:
            items.append((str(box["id"]), bounds, _anchor(box, bounds), _outline(box.get("bubble_mask"), width, core)))
    items.sort(key=lambda item: (item[2][1], item[2][0], item[0]))

    shapes = {}
    clean_edges = PageEdges(clean) if items and isinstance(clean, np.ndarray) else None
    orig_edges = (
        clean_edges
        if (items and original is clean)
        else (PageEdges(original) if items and isinstance(original, np.ndarray) else None)
    )
    for i, (_, bounds, anchor, stored) in enumerate(items):
        if stored:
            shapes.setdefault(tuple(stored["bbox"]), stored)
            if anchor_coverage(stored, bounds) < 0.82:
                expanded = _outline(
                    verified_outline(clean, (bounds,), (stored,), lambda: original,
                                     clean_edges=clean_edges, source_edges=orig_edges),
                    width, core,
                )
                if expanded:
                    shapes[tuple(expanded["bbox"])] = expanded
        for _, _, other, other_mask in items[i + 1:]:
            if not (stored or other_mask) or not _nearby(anchor, other, stored, other_mask):
                continue
            common = verified_outline(clean, (anchor, other), (stored, other_mask), lambda: original,
                                      clean_edges=clean_edges, source_edges=orig_edges)
            common = _outline(common, width, core)
            if common:
                shapes[tuple(common["bbox"])] = common

    proposals = []
    for frame, mask in shapes.items():
        contained = [i for i, item in enumerate(items) if anchor_coverage(mask, item[2]) >= 0.50]
        if not contained:
            continue
        chamber_groups = {}
        chambers = balloon_chambers(mask) if len(contained) > 1 else ()
        for i in contained:
            chamber = owning_chamber(chambers, items[i][2]) if chambers else 0
            if chamber is not None:
                chamber_groups.setdefault(chamber, []).append(i)
        area = (frame[2] - frame[0]) * (frame[3] - frame[1])
        intruders = [
            i for i, item in enumerate(items)
            if i not in contained and anchor_coverage(mask, item[2]) >= 0.15
        ]
        occupants = contained + intruders
        if len(occupants) > 1:
            # Single-chamber semantics: no chamber split means ONE
            # balloon interior, so every contained fragment is the same
            # dialogue and merges into one plan. Partitioning it per
            # anchor (the old behaviour) split one speech into rival
            # half-bubbles. Only a proven multi-chamber outline splits,
            # and fragments sharing one chamber still merge together.
            if not chambers and not intruders:
                proposals.append((len(contained), area, mask, list(contained)))
                continue
            clean_disjoint = (
                not intruders
                and bool(chambers)
                and sum(len(v) for v in chamber_groups.values()) == len(contained)
            )
            if not clean_disjoint:
                split_masks = _partition_mask_by_anchors(mask, [items[k][2] for k in occupants])
                for k, sub_mask in zip(occupants, split_masks):
                    if sub_mask is not None and anchor_coverage(sub_mask, items[k][2]) >= 0.45:
                        sub_frame = sub_mask["bbox"]
                        sub_area = (sub_frame[2] - sub_frame[0]) * (sub_frame[3] - sub_frame[1])
                        proposals.append((len(occupants), sub_area, sub_mask, [k]))
                continue
        for chamber, indices in chamber_groups.items():
            outline = chambers[chamber] if chambers else mask
            proposals.append((len(contained), area, outline, indices))

    plans = []
    assigned = set()
    for _, _, mask, indices in sorted(proposals, key=lambda proposal: proposal[:2], reverse=True):
        if assigned.intersection(indices):
            continue
        x1, y1, x2, y2 = mask["bbox"]
        if (any(overlap_share(mask["bbox"], region) for region in preserve_regions)
                or not _has_lettering_background(clean, mask)):
            continue
        fill = sum(b - a for row in mask["rows"] for a, b in row) / (MASK_ROWS * (x2 - x1))
        rectangular = fill >= 0.91
        polygons = [[items[i][2][:2], items[i][2][2:]] for i in indices]
        order = reconstruct_reading_order(["x"] * len(indices), [], polygons, lang="")
        fragments = [items[indices[i]] for i in order["ordered_indices"]]
        lb_union = _union([anchor for _, _, anchor, _ in fragments])
        if len(fragments) == 1:
            cx1, cy1 = max(lb_union[0], x1), max(lb_union[1], y1)
            cx2, cy2 = min(lb_union[2], x2), min(lb_union[3], y2)
            if cx2 > cx1 and cy2 > cy1:
                lb_union = (cx1, cy1, cx2, cy2)
        cap_boxes = [lb_union] if len(fragments) == 1 else [bounds for _, bounds, _, _ in fragments]
        caps = [
            cap for box in cap_boxes
            if (cap := (source_cap_px(original, box) or source_cap_px(original, box, min_pieces=1))) is not None
        ]
        plans.append({
            "sources": {oid: list(bounds) for oid, bounds, _, _ in fragments},
            "source_order": [oid for oid, _, _, _ in fragments],
            "letter_bounds": dict(zip(REGION_KEYS, lb_union)),
            "bubble_mask": mask,
            "container": "box" if rectangular else "bubble",
            "plain_outline": not rectangular and _plain_outline(mask),
            "source_cap_px": round(median(caps)) if caps else None,
        })
        assigned.update(indices)
    return sorted(plans, key=lambda plan: (plan["letter_bounds"]["y1"], plan["letter_bounds"]["x1"]))
