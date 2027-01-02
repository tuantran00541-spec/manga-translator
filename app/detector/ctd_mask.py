from __future__ import annotations

import threading

import cv2
import numpy as np

from app.config import CTD_MODEL
from app.detector import ctd_native as _cn
from app.knobs import knob
from app.ort_utils import SessionCpuFallback, make_session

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
CHAIN = knob("mask.chain")
KMEANS_SEED = 1234
FRINGE = knob("mask.fringe")
FRINGE_NEAR = 0.25
FRINGE_FADE = 0.2
FRINGE_TOLERANCE = knob("mask.fringe_tolerance")
FRINGE_FLAT_SHARE = knob("mask.fringe_flat_share")
FRINGE_INK_SHARE = knob("mask.fringe_ink_share")
GROW_MODE = knob("mask.grow_mode")

_session = None
_lock = threading.Lock()


def _set_session(session) -> None:
    global _session
    with _lock:
        _session = session


_run_fallback = SessionCpuFallback(
    CTD_MODEL,
    "CTD",
    rebuild_cpu=lambda: make_session(
        CTD_MODEL, providers_override=["CPUExecutionProvider"]
    ),
    rebuild_preferred=lambda: make_session(CTD_MODEL),
    set_session=_set_session,
)


def _get_session():
    global _session
    with _lock:
        if _session is None:
            # Session config comes from make_session. Its CPU path keeps
            # the values CTD's old raw session pinned explicitly
            # (ORT_ENABLE_ALL, sequential, inter_op=1 via
            # ORT_INTER_OP_THREADS, intra=configured threads, arena +
            # mem-pattern on) — pinned by
            # test_ctd_cpu_session_config_matches_the_pre_make_session_values.
            # The one deliberate divergence: on low-memory machines the
            # hardware profile turns arena + mem-pattern off (OOM
            # protection shared by every model), where the old CTD code
            # hardcoded them on.
            _session = make_session(CTD_MODEL)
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
    x = _cn.blob_pack(im)
    if x is None:
        x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    p = _run_fallback.run(
        _get_session(), lambda session: session.run(None, {"images": x})[0]
    )[0, 0][:ih, :iw]
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) if scale != 1 else p


def _merge_coarse_prob(sharp: np.ndarray, coarse: np.ndarray, *, min_coarse: float = 0.32) -> np.ndarray:
    """Keep high-res stroke edges crisp while never dropping letters or faded SFX strokes seen by coarse scale."""
    merged = _cn.merge_coarse(sharp, coarse, THRESHOLD, min_coarse)
    if merged is not None:
        return merged
    fill = (sharp < THRESHOLD) & (
        (coarse >= min_coarse)
        | ((coarse >= THRESHOLD) & (sharp >= 0.08))
    )
    return np.where(fill, coarse, sharp)


def _core_is_fragment(core_mask: np.ndarray) -> bool:
    """True when 1.0x CTD only catches a small corner fragment of a mid/large SFX crop."""
    h, w = core_mask.shape[:2]
    if min(h, w) < 140 or max(h, w) < 200:
        return False
    ys, xs = np.nonzero(core_mask)
    if not len(xs):
        return True
    area_share = float(len(xs)) / float(max(1, h * w))
    if area_share >= 0.05:
        return False
    span_w = (int(xs.max()) - int(xs.min()) + 1) / float(w)
    span_h = (int(ys.max()) - int(ys.min()) + 1) / float(h)
    return span_w < 0.35 or span_h < 0.35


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
    # normal bubbles, while mid-large display/SFX crops OR fragment 1.0x hits
    # still fuse 0.5x (+ 0.25x for mid_large) so thick SFX interiors / faded
    # strokes are not missed when 1.0x only catches a small corner fragment.
    mid_large = min(h, w) >= 360 and max(h, w) >= 560
    p1_core = p1 > CORE
    if (
        not mid_large
        and float(p1_core.mean()) >= V6_CLEAR_CORE_SHARE
        and not _core_is_fragment(p1_core)
    ):
        return p1
    p05 = _prob(img, 0.5)
    prob = _merge_coarse_prob(p1, p05, min_coarse=0.35)
    if mid_large:
        p25 = _prob(img, 0.25)
        prob = _merge_coarse_prob(prob, p25, min_coarse=0.45)
    elif min(h, w) < 120 and max(h, w) < 320 and float((prob > CORE).mean()) < V6_CLEAR_CORE_SHARE:
        prob = np.maximum(prob, _prob(img, 1.5))
    return prob


def text_size(part: np.ndarray, prob: np.ndarray | None = None) -> int:
    _, _, stats, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8))
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    heights = heights[heights >= 6]
    cc_size = int(np.median(heights)) if len(heights) else 0
    if prob is not None and prob.shape == part.shape:
        ink = (prob > CORE).sum(axis=1)
        rows = ink > LINE_GAP * ink.max()
        edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
        lines = [end - start for start, end in zip(edges[::2], edges[1::2]) if end - start >= 6]
        if lines:
            proj_size = int(np.median(lines))
            # On vertical CJK columns, horizontal projection merges an entire
            # column into one giant band (e.g. 200px). Cap against CC height.
            if cc_size > 0 and proj_size > int(2.5 * cc_size):
                return cc_size
            return proj_size
    return cc_size


def _centres(bg: np.ndarray, count: int = 4) -> np.ndarray:
    cv2.setRNGSeed(KMEANS_SEED)
    _, _, centers = cv2.kmeans(bg.astype(np.float32), min(count, len(bg)), None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    return centers


def _distance(a: np.ndarray, centers: np.ndarray) -> np.ndarray:
    dist = _cn.distance(a, centers)
    if dist is not None:
        return dist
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


_DIL1_KERNEL = np.ones((3, 3), np.uint8)


def letter_mask(image: np.ndarray, box: tuple[int, int, int, int], *, with_letters: bool = False):
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    pad = min(48, max(8, int((y2 - y1) * PAD_SHARE)))
    first = (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))
    if min(first[2] - first[0], first[3] - first[1]) < 8:
        empty = np.zeros((max(0, first[3] - first[1]), max(0, first[2] - first[0])), bool)
        return (first, empty, empty) if with_letters else (first, empty)
    bx1, by1, bx2, by2 = first
    crop = image[by1:by2, bx1:bx2]
    prob = probability(crop)
    if int(knob("mask.grow_mode")) == 0:
        seed = _faint_letters(prob > THRESHOLD, prob)
        grown = cv2.dilate(seed.astype(np.uint8), _DIL1_KERNEL) > 0
        return ((bx1, by1, bx2, by2), grown, seed) if with_letters else ((bx1, by1, bx2, by2), grown)
    native = _cn.post(
        image, first, prob,
        threshold=THRESHOLD, ring=RING, reach_k=REACH, outline=OUTLINE,
        edge=EDGE, chain=CHAIN, fringe_k=FRINGE, fringe_near=FRINGE_NEAR,
        fringe_fade=FRINGE_FADE, fringe_tol=FRINGE_TOLERANCE,
        fringe_flat_share=FRINGE_FLAT_SHARE, fringe_ink_share=FRINGE_INK_SHARE)
    if native is not None:
        grown, seed, _size = native
        return ((bx1, by1, bx2, by2), grown, seed) if with_letters else ((bx1, by1, bx2, by2), grown)
    seed = _faint_letters(prob > THRESHOLD, prob)
    ex1, ey1, ex2, ey2 = max(0, bx1 - RING), max(0, by1 - RING), min(w, bx2 + RING), min(h, by2 + RING)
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
    seen = probability(crop) > THRESHOLD
    return int(seen.sum()) > max(24, int(min(float(LEFT_SHARE), 0.0025) * seen.size))
