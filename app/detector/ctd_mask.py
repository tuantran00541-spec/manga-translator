from __future__ import annotations

import threading

import cv2
import numpy as np

from app.config import CTD_MODEL
from app.knobs import knob
from app.ort_utils import _configured_intra_op_threads
from app.parameters import KIUYHA_F2_LINEART

THRESHOLD = knob("mask.ink_threshold")
EDGE_FRAGMENT = 40.0
FAINT = 0.12
LINE_GAP = 0.15
CORE = 0.8
V6_CLEAR_CORE_SHARE = 0.015
STRIDE = 64
PAD_SHARE = knob("mask.pad_share")
REACH = knob("mask.reach")
OUTLINE = knob("mask.outline")
EDGE = knob("mask.edge")
RING = knob("mask.ring")
LEFT_SHARE = knob("mask.left_share")
REACH_ROUNDS = knob("mask.reach_rounds")
CHAIN = knob("mask.chain")
KMEANS_SEED = 1234
FRINGE = knob("mask.fringe")
FRINGE_NEAR = 0.25
FRINGE_FADE = 0.2
FRINGE_TOLERANCE = knob("mask.fringe_tolerance")
FRINGE_FLAT_SHARE = knob("mask.fringe_flat_share")
FRINGE_INK_SHARE = knob("mask.fringe_ink_share")

_session = None
_lock = threading.Lock()


def _get_session():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_cpu_mem_arena = True
            opts.enable_mem_pattern = True
            opts.intra_op_num_threads = _configured_intra_op_threads()
            opts.inter_op_num_threads = 1
            _session = ort.InferenceSession(str(CTD_MODEL), opts, providers=["CPUExecutionProvider"])
    return _session


def _prob(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    if scale != 1:
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)
    else:
        im = img
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % STRIDE, 0, (-iw) % STRIDE, cv2.BORDER_REPLICATE)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    p = _get_session().run(None, {"images": x})[0][0, 0][:ih, :iw]
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) if scale != 1 else p


def _merge_coarse_prob(sharp: np.ndarray, coarse: np.ndarray, *, min_coarse: float = 0.32) -> np.ndarray:
    """Keep high-res stroke edges crisp while never dropping letters or faded SFX strokes seen by coarse scale."""
    fill = (sharp < THRESHOLD) & (
        (coarse >= min_coarse)
        | ((coarse >= THRESHOLD) & (sharp >= 0.08))
    )
    return np.where(fill, coarse, sharp)


def probability(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    # Short strips (including wide single-line small text): skip blurry 0.5x and upscale 1.5x if needed.
    if min(h, w) < 96:
        prob = _prob(img, 1.0)
        if float((prob > CORE).mean()) < 0.02 and max(h, w) <= 1024:
            prob = np.maximum(prob, _prob(img, 1.5))
        return prob
    # Huge SFX / display crops: 1.0x sees only solid ink interiors and is slow; fuse 0.5x + 0.25x.
    if min(h, w) >= 480 and h * w >= 350_000:
        p05 = _prob(img, 0.5)
        p25 = _prob(img, 0.25)
        return _merge_coarse_prob(p05, p25, min_coarse=0.45)
    p1 = _prob(img, 1.0)
    # V6-fixed (deploy combo): scale-adaptive. Clear at 1.0x -> 1 forward for
    # normal bubbles, while mid-large display/SFX crops still fuse 0.5x + 0.25x
    # so thick interiors / faded strokes are not skipped when 1.0x only sees rims.
    mid_large = min(h, w) >= 360 and max(h, w) >= 560
    if not mid_large and float((p1 > CORE).mean()) >= V6_CLEAR_CORE_SHARE:
        return p1
    p05 = _prob(img, 0.5)
    prob = _merge_coarse_prob(p1, p05, min_coarse=0.35)
    if mid_large:
        p25 = _prob(img, 0.25)
        prob = _merge_coarse_prob(prob, p25, min_coarse=0.45)
    elif min(h, w) < 120 and max(h, w) < 320 and float((prob > CORE).mean()) < V6_CLEAR_CORE_SHARE:
        prob = np.maximum(prob, _prob(img, 1.5))
    return prob


def _complete_bright_strokes(crop: np.ndarray, strokes: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if np.mean(gray[strokes] >= 200) < 0.35:
        return strokes

    height, width = strokes.shape
    completed = strokes.copy()
    for cutoff in (225, 185):
        count, labels, stats, centers = cv2.connectedComponentsWithStats((gray >= cutoff).astype(np.uint8))
        x, y, w, h, area = stats.T
        overlap = np.bincount(labels[completed], minlength=count)
        eligible = (
            (x > 0) & (y > 0) & (x + w < width) & (y + h < height)
            & (w >= 4) & (h >= 5) & (area >= max(24, 0.0004 * strokes.size))
            & (area <= 0.13 * strokes.size) & (area <= 0.66 * w * h)
        )
        eligible[0] = False
        anchored = eligible & (overlap >= np.maximum(12, 0.12 * area))
        completed |= anchored[labels]
        if np.count_nonzero(anchored) < 2:
            continue

        reference = centers[anchored]
        center = reference.mean(axis=0)
        _, _, axes = np.linalg.svd(reference - center, full_matrices=False)
        along, across = ((centers - center) @ axes.T).T
        scale = np.median(h[anchored])
        start, stop = along[anchored].min(), along[anchored].max()
        if stop - start < 0.65 * scale:
            continue
        peers = (along >= start) & (along <= stop) & (np.abs(across) <= 0.42 * scale)
        peers &= (h >= 0.15 * scale) & (h <= 1.7 * scale)
        radius = int(np.clip(round(0.12 * scale), 4, 14))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        nearby = cv2.dilate(completed.astype(np.uint8), kernel) > 0
        adjacent = np.bincount(labels[nearby], minlength=count) >= 0.4 * area

        def color(index: int) -> np.ndarray:
            roi = np.s_[y[index]:y[index] + h[index], x[index]:x[index] + w[index]]
            return np.median(crop[roi][labels[roi] == index], axis=0)

        palette = np.array([color(index) for index in np.flatnonzero(anchored)])
        recover = np.zeros(count, dtype=bool)
        for index in np.flatnonzero(eligible & ~anchored & (peers | adjacent)):
            recover[index] = bool(np.any(np.max(np.abs(palette - color(index)), axis=1) <= 38))
        completed |= recover[labels]

    return completed if float(completed.mean()) <= 0.30 else strokes


def chromatic_stroke_mask(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Recover display glyphs from CTD evidence on local saturation contrast."""
    height, width = crop.shape[:2]
    if min(height, width) < 96:
        return None
    sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
    contrast = cv2.subtract(sat, cv2.medianBlur(sat, 51))
    ridges = contrast > 20
    if np.count_nonzero(ridges) < 0.015 * ridges.size:
        return None
    normalized = cv2.cvtColor(255 - cv2.convertScaleAbs(contrast, alpha=3), cv2.COLOR_GRAY2BGR)
    scores = np.maximum(_prob(normalized, 0.5), _prob(normalized, 0.75))
    strong = scores >= 0.55
    if np.count_nonzero(strong) < 0.03 * strong.size:
        return None

    count, labels, stats, _ = cv2.connectedComponentsWithStats((scores >= 0.25).astype(np.uint8))
    _, _, w, h, area = stats.T
    peaks = np.bincount(labels[strong], minlength=count)
    visible = np.bincount(labels[ridges], minlength=count)
    keep = (
        (area >= 30) & (area <= 0.30 * strong.size) & (w >= 4) & (h >= 4)
        & (area <= 0.64 * w * h)
        & (peaks >= np.maximum(10, 0.2 * area)) & (visible >= 0.1 * area)
    )
    keep[0] = False
    if np.count_nonzero(keep) < 2:
        return None
    strokes = keep[labels]
    if not 0.035 <= float(strokes.mean()) <= 0.30:
        return None

    strokes = _complete_bright_strokes(crop, strokes)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.dilate(strokes.astype(np.uint8) * 255, kernel)
    return mask, strokes


def text_size(part: np.ndarray, prob: np.ndarray | None = None) -> int:
    if prob is not None and prob.shape == part.shape:
        ink = (prob > CORE).sum(axis=1)
        rows = ink > LINE_GAP * ink.max()
        edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
        lines = [end - start for start, end in zip(edges[::2], edges[1::2]) if end - start >= 6]
        if lines:
            return int(np.median(lines))
    _, _, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8))
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    heights = heights[heights >= 6]
    return int(np.median(heights)) if len(heights) else 0


def _centres(bg: np.ndarray, count: int = 4) -> np.ndarray:
    cv2.setRNGSeed(KMEANS_SEED)
    _, _, centers = cv2.kmeans(bg.astype(np.float32), min(count, len(bg)), None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    return centers


def _distance(a: np.ndarray, centers: np.ndarray) -> np.ndarray:
    nearest = None
    for centre in centers:
        diff = a - centre
        square = np.einsum("...k,...k->...", diff, diff)
        nearest = square if nearest is None else np.minimum(nearest, square)
    return np.sqrt(nearest)


def _plate(img: np.ndarray, seed: np.ndarray, grown: np.ndarray, bg: np.ndarray, size: int,
           inner: tuple[bool, bool, bool, bool]):
    if len(bg) < 20 or not seed.any() or size < 4:
        return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    centers = _centres(bg)
    unlike = _distance(lab, centers) > np.percentile(_distance(bg.astype(np.float32), centers), 95) + PLATE_MARGIN
    unlike = cv2.morphologyEx(unlike.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
    thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, size // 2) | 1,) * 2)
    raw = (unlike | grown.astype(np.uint8)) > 0
    body = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, thin) > 0
    _, labels = cv2.connectedComponents(body.astype(np.uint8))
    ids = np.unique(labels[seed & body])
    part = np.isin(labels, ids[ids > 0])
    if not part.any():
        return None
    left, top, right, bottom = inner
    if (top and part[0].any()) or (bottom and part[-1].any()) or (left and part[:, 0].any()) or (right and part[:, -1].any()):
        return None
    under = part & ~grown
    if under.any() and np.median(lab[..., 0][under]) > PLATE_LIGHT:
        return None
    ys, xs = np.nonzero(part)
    sx = np.nonzero(seed)[1]
    height, width = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    if height > PLATE_TALL * size or width > PLATE_WIDE * (sx.max() - sx.min() + 1):
        return None
    if part.sum() < PLATE_SOLID * height * width:
        return None
    part |= (cv2.dilate(part.astype(np.uint8), thin) > 0) & raw
    outline, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros(part.shape, np.uint8), outline, -1, 1, -1) > 0


def grow(img: np.ndarray, seed: np.ndarray, bg: np.ndarray, reach: int) -> np.ndarray:
    reach = min(int(reach), 48)
    if reach < 1 or not seed.any() or len(bg) < 20:
        return seed
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = bg.astype(np.float32)
    r = max(2, int(reach * OUTLINE))
    start = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
    far = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3) > reach
    extra = lab[far][::7]
    if len(extra) >= 20:
        bg = np.concatenate([bg, extra])
    centers = _centres(bg, 6 if len(extra) >= 20 else 4)

    def dist(a):
        return _distance(a, centers)

    smooth = np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)) < EDGE
    open_ = ((dist(lab.reshape(-1, 3)).reshape(lab.shape[:2]) > np.percentile(dist(bg), 90) + 6) & smooth) | seed
    k3 = np.ones((3, 3), np.uint8)

    def spread(region, steps):
        for _ in range(steps):
            nxt = (cv2.dilate(region.astype(np.uint8), k3) > 0) & (open_ | region)
            if (nxt == region).all():
                break
            region = nxt
        return region

    region = spread(start, reach)
    further = spread(region, reach) & ~region
    far = cv2.distanceTransform((~start).astype(np.uint8), cv2.DIST_L2, 3) > max(2, reach * 0.4)
    n, parts, pstats, _ = cv2.connectedComponentsWithStats((region & ~start & far).astype(np.uint8))
    if n > 1:
        for i in range(1, n):
            px, py, pw, ph, _ = (int(v) for v in pstats[i])
            roi = np.s_[py:py + ph, px:px + pw]
            part = parts[roi] == i
            edge = (
                (py < 2 and part[:min(2 - py, ph)].any())
                or (py + ph > region.shape[0] - 2 and part[max(0, region.shape[0] - 2 - py):].any())
                or (px < 2 and part[:, :min(2 - px, pw)].any())
                or (px + pw > region.shape[1] - 2 and part[:, max(0, region.shape[1] - 2 - px):].any())
            )
            near = cv2.dilate(part.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if edge or (further[roi] & near).sum() > 0.3 * part.sum():
                region[roi] &= ~part
    return _fringe(lab, seed, region, reach)


def _fringe(lab: np.ndarray, seed: np.ndarray, region: np.ndarray, reach: int) -> np.ndarray:
    width = max(3, int(reach * FRINGE_NEAR))
    far = max(width, int(reach * FRINGE))

    def around(px):
        return cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)) > 0

    band = around(far + 2 * width) & ~around(far)
    if band.sum() < 50 or not seed.any():
        return region
    bins, counts = np.unique(np.round(lab[band] / 4).astype(np.int32), axis=0, return_counts=True)
    back = bins[counts.argmax()].astype(np.float32) * 4
    to_back = np.linalg.norm(lab - back, axis=-1)
    tolerance = FRINGE_TOLERANCE
    if (to_back[band] <= FRINGE_TOLERANCE).mean() < FRINGE_FLAT_SHARE:
        back = np.median(lab[band], axis=0)
        to_back = np.linalg.norm(lab - back, axis=-1)
        tolerance = max(FRINGE_TOLERANCE, float(np.percentile(to_back[band], 75)))
        width = 0
    ink = float(np.median(to_back[seed]))
    shade = (to_back > tolerance) & (to_back < FRINGE_INK_SHARE * ink)
    gap = cv2.distanceTransform((~region).astype(np.uint8), cv2.DIST_L2, 3)
    smooth = cv2.GaussianBlur(to_back, (0, 0), 1.0 if width else 2.0)
    grown, k3 = region, np.ones((3, 3), np.uint8)
    for _ in range(far):
        inner = cv2.dilate(np.where(grown, smooth, 0).astype(np.float32), k3)
        fading = (gap <= width) | (smooth <= inner - FRINGE_FADE)
        nxt = grown | ((cv2.dilate(grown.astype(np.uint8), k3) > 0) & shade & (gap <= far) & fading)
        if (nxt == grown).all():
            break
        grown = nxt
    return grown


PLATE_MARGIN = 8
PLATE_LIGHT = 200
PLATE_TALL = 4.0
PLATE_WIDE = 1.6
PLATE_SOLID = 0.6

SPECK = knob("mask.speck")
SPECK_HOPS = knob("mask.speck_hops")
DOT = knob("mask.dot")


def _parts(seed: np.ndarray, *, with_stats: bool = False):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8))
    size = text_size(seed)
    big = np.zeros(n, bool)
    big[1:] = stats[1:, cv2.CC_STAT_HEIGHT] >= max(4, SPECK * size)
    if with_stats:
        return labels, big, size, stats
    return labels, big, size


def _chained(seed: np.ndarray, inside: np.ndarray) -> np.ndarray:
    labels, big, size, stats = _parts(seed, with_stats=True)
    if len(big) <= 1:
        return seed
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(4, int(CHAIN * size)) + 1,) * 2)
    keep = np.zeros(len(big), bool)
    keep[np.unique(labels[inside & seed])] = True
    keep[0] = False
    while True:
        near = cv2.dilate(np.isin(labels, np.nonzero(keep & big)[0]).astype(np.uint8), kernel) > 0
        grown = keep.copy()
        grown[np.unique(labels[near & seed])] = True
        grown[0] = False
        if (grown & big == keep & big).all():
            break
        keep = grown
    width, height, area = (stats[:, column] for column in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
    short = np.minimum(width, height)
    dot = (short >= max(3, DOT * size)) & (np.maximum(width, height) <= 2 * short) & (area >= 0.5 * width * height)
    for _ in range(SPECK_HOPS):
        near = cv2.dilate(np.isin(labels, np.nonzero(grown & ~big)[0]).astype(np.uint8), kernel) > 0
        found = np.unique(labels[near & seed])
        found = found[~big[found] & ~grown[found] & (found > 0) & dot[found]]
        if not len(found):
            break
        grown[found] = True
    return np.isin(labels, np.nonzero(grown)[0])


def _cut(seed: np.ndarray) -> tuple[bool, bool, bool, bool]:
    labels, big, size = _parts(seed)
    edge_px = min(16, max(4, int(round(0.08 * size))))
    edge = {side: np.unique(part) for side, part in
            (("l", labels[:, :edge_px]), ("t", labels[:edge_px]),
             ("r", labels[:, -edge_px:]), ("b", labels[-edge_px:]))}
    return tuple(bool(big[edge[side]].any()) for side in "ltrb")


def _reach_cut_letters(image: np.ndarray, first: tuple[int, int, int, int], step: int | tuple[int, int]):
    h, w = image.shape[:2]
    step_x, step_y = step if isinstance(step, tuple) else (step, step)
    bx1, by1, bx2, by2 = first
    prob = probability(image[by1:by2, bx1:bx2])
    seed = prob > THRESHOLD
    for _ in range(REACH_ROUNDS):
        left, top, right, bottom = _cut(seed)
        cut = (left and bx1 > 0, top and by1 > 0, right and bx2 < w, bottom and by2 < h)
        if not any(cut):
            break
        cur_size = text_size(seed, prob)
        grow_x = max(step_x, min(140, int(0.85 * cur_size)))
        grow_y = max(step_y, min(140, int(0.85 * cur_size)))
        bx1, by1 = max(0, bx1 - grow_x * cut[0]), max(0, by1 - grow_y * cut[1])
        bx2, by2 = min(w, bx2 + grow_x * cut[2]), min(h, by2 + grow_y * cut[3])
        prob = probability(image[by1:by2, bx1:bx2])
        seed = prob > THRESHOLD
    if (bx1, by1, bx2, by2) == first:
        return first, seed, prob
    inside = np.zeros(seed.shape, bool)
    inside[first[1] - by1:first[3] - by1, first[0] - bx1:first[2] - bx1] = True
    seed = _chained(seed, inside)
    ys, xs = np.nonzero(seed)
    inner = (slice(first[1] - by1, first[3] - by1), slice(first[0] - bx1, first[2] - bx1))
    if not len(xs):
        return first, seed[inner], prob[inner]
    margin = max(8, text_size(seed, prob) // 2)
    nx1, ny1 = min(first[0], max(bx1, bx1 + int(xs.min()) - margin)), min(first[1], max(by1, by1 + int(ys.min()) - margin))
    nx2 = max(first[2], min(bx2, bx1 + int(xs.max()) + 1 + margin))
    ny2 = max(first[3], min(by2, by1 + int(ys.max()) + 1 + margin))
    keep = (slice(ny1 - by1, ny2 - by1), slice(nx1 - bx1, nx2 - bx1))
    return (nx1, ny1, nx2, ny2), seed[keep], prob[keep]


def _faint_letters(seed: np.ndarray, prob: np.ndarray) -> np.ndarray:
    if not seed.any():
        return seed
    size = text_size(seed, prob)
    faint = (prob > FAINT) & ~seed
    if not faint.any() or size < 4:
        return seed
    near = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(3, int(CHAIN * size)) + 1,) * 2)) > 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(faint.astype(np.uint8))
    keep = np.unique(labels[faint & near])
    keep = keep[(keep > 0) & (stats[keep, cv2.CC_STAT_HEIGHT] <= 2 * size) & (stats[keep, cv2.CC_STAT_WIDTH] <= 2 * size)]
    return seed | np.isin(labels, keep)


LINE_INK = 110
LINE_WIDE = 0.9
LINE_TALL = 0.6
LINE_ON = 0.6
LINE_PAPER = 0.6
LINE_DARK = 0.4


def _line_art(
    around: np.ndarray,
    seed: np.ndarray,
    at: tuple[int, int],
    prob: np.ndarray | None = None,
) -> np.ndarray:
    if not KIUYHA_F2_LINEART:
        # F2 (lineart off): on a body crop the bubble outline is inside the
        # crop, so seed parts near the border were deleted as line art.
        return seed
    if not seed.any():
        return seed
    gray = cv2.cvtColor(around, cv2.COLOR_BGR2GRAY) if around.ndim == 3 else around
    _, ink, stats, _ = cv2.connectedComponentsWithStats((gray < LINE_INK).astype(np.uint8), connectivity=8)
    gw, gh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    garea = stats[:, cv2.CC_STAT_AREA]
    lines = np.flatnonzero(
        (garea <= 0.35 * gray.size)
        & (
            ((gw >= LINE_WIDE * gray.shape[1]) & (gh >= LINE_TALL * gray.shape[0]))
            | ((gw >= 0.85 * gray.shape[1]) & (gh <= 0.18 * gray.shape[0]))
            | ((gh >= 0.85 * gray.shape[0]) & (gw <= 0.18 * gray.shape[1]))
        )
    )
    lines = lines[lines > 0]
    if not len(lines):
        return seed
    oy, ox = at
    view = (slice(oy, oy + seed.shape[0]), slice(ox, ox + seed.shape[1]))
    gview = gray[view]
    on_line = np.isin(ink[view], lines)
    dark = gview < LINE_INK
    count, parts, pstats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
    dark_px = np.bincount(parts[seed & dark], minlength=count)
    hits = np.bincount(parts[seed & on_line], minlength=count)
    sizes = np.maximum(np.bincount(parts[seed], minlength=count), 1)
    drop = (dark_px >= LINE_DARK * sizes) & (hits >= LINE_ON * np.maximum(dark_px, 1))
    drop[0] = False
    sh, sw = seed.shape[:2]
    for k in np.flatnonzero(drop):
        px, py, pw, ph, parea = (int(v) for v in pstats[k])
        rx0, ry0 = max(0, px - 3), max(0, py - 3)
        rx1, ry1 = min(sw, px + pw + 3), min(sh, py + ph + 3)
        roi = np.s_[ry0:ry1, rx0:rx1]
        pm = parts[roi] == k
        # Protect white-filled dark-outlined lettering and large high-confidence CTD text blocks.
        if min(pw, ph) >= 20:
            if float((gview[roi][pm] >= 175).mean()) >= 0.30:
                drop[k] = False
                continue
            if prob is not None and min(pw, ph) >= 24 and parea >= 600 and float(prob[roi][pm].mean()) >= 0.72:
                drop[k] = False
                continue
        piece = pm.astype(np.uint8)
        rim = (cv2.dilate(piece, np.ones((7, 7), np.uint8)) > 0) & (piece == 0) & ~seed[roi]
        if rim.any() and (~dark[roi][rim]).mean() < LINE_PAPER:
            drop[k] = False
    return seed & ~drop[parts]


def _edge_fragments(img: np.ndarray, seed: np.ndarray, grown: np.ndarray, size: int,
                    at_edge: tuple[bool, bool]) -> np.ndarray:
    if size < 4 or not seed.any() or not any(at_edge):
        return grown
    depth = max(3, size // 2)
    cols = np.flatnonzero(seed.any(axis=0))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    around = ~grown & (cv2.dilate(grown.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if not around.any():
        return grown
    bins, counts = np.unique(np.round(lab[around] / 4).astype(np.int32), axis=0, return_counts=True)
    paper = bins[counts.argmax()].astype(np.float32) * 4
    unlike = np.linalg.norm(lab - paper, axis=-1) > EDGE_FRAGMENT
    area = np.zeros(seed.shape, bool)
    left, right = max(0, cols[0] - size), cols[-1] + 1 + size
    rows = np.flatnonzero(seed.any(axis=1))
    if at_edge[0] and rows[0] < depth:
        area[:depth, left:right] = True
    if at_edge[1] and rows[-1] >= seed.shape[0] - depth:
        area[-depth:, left:right] = True
    _, labels = cv2.connectedComponents((unlike & area).astype(np.uint8))
    touching = np.unique(np.concatenate([labels[0][area[0]], labels[-1][area[-1]]]))
    touching = touching[touching > 0]
    if not len(touching):
        return grown
    pad = cv2.dilate(np.isin(labels, touching).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return grown | (pad & area)


def letter_mask(image: np.ndarray, box: tuple[int, int, int, int], *, with_letters: bool = False):
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    pad = min(48, max(8, int((y2 - y1) * PAD_SHARE)))
    step_x = min(64, max(pad, int((x2 - x1) * 0.15)))
    first = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
    if min(first[2] - first[0], first[3] - first[1]) < 8:
        empty = np.zeros((max(0, first[3] - first[1]), max(0, first[2] - first[0])), bool)
        return (first, empty, empty) if with_letters else (first, empty)
    (bx1, by1, bx2, by2), seed, prob = _reach_cut_letters(image, first, (step_x, pad))
    seed = _faint_letters(seed, prob)
    crop = image[by1:by2, bx1:bx2]
    ex1, ey1, ex2, ey2 = max(0, bx1 - RING), max(0, by1 - RING), min(w, bx2 + RING), min(h, by2 + RING)
    seed = _line_art(image[ey1:ey2, ex1:ex2], seed, (by1 - ey1, bx1 - ex1), prob=prob)
    ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
    ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
    bg = cv2.cvtColor(image[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
    size = text_size(seed, prob)
    grown = grow(crop, seed, bg, int(size * REACH))
    grown = _edge_fragments(crop, seed, grown, size, (by1 == 0, by2 == h))
    plate = _plate(crop, seed, grown, bg, size, (bx1 > 0, by1 > 0, bx2 < w, by2 < h))
    if plate is not None:
        grown = grown | plate
    return ((bx1, by1, bx2, by2), grown, seed) if with_letters else ((bx1, by1, bx2, by2), grown)


def still_reads(clean: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = box
    crop = clean[max(0, y1):y2, max(0, x1):x2]
    if min(crop.shape[:2]) < 8:
        return False
    seen = _prob(crop, 1.0) > THRESHOLD
    return int(seen.sum()) > max(40, LEFT_SHARE * seen.size)
