"""Dedicated Manga (single/spread RTL page) pipeline, ingest, and detector.

Kept strictly isolated from ``app/pipelines/manhwa.py`` so Manga-specific model
weights (e.g. ``kiuyha-manga-yolo26s.onnx``), page normalization, surgical
anti-junk filtering, and RTL reading order cannot disturb Manhwa/Webtoon runs.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.config import MANGA_TEXT_MODEL
from app.detector import ctd_native as _cn
from app.detector.boxes import BubbleBox, apply_final_nms
from app.detector.ctd_mask import letter_mask, still_reads
from app.detector.ink_mask import (
    CLOSED_FLAT_MASK,
    LOCAL_INK_MASK,
    expand_local_ink,
    fills_rectangle,
    flat_background_ink,
)
from app.detector.kiuyha_detector import (
    LETTERBOX_VALUE,
    STRIDE,
    _attach_bubble_masks,
    _clamp_to_core,
    _enhanced_letter_mask,
    _rows,
    _text_box,
)
from app.image_io import read_image, write_image
from app.logging_config import logger
from app.ort_utils import make_session
from app.parameters import MANGA_DETECTOR_CONFIDENCE, MANGA_MAX_PAGE_WIDTH
from app.pipelines.spec import (
    COMIC_FORMAT_MANGA,
    COMIC_FORMAT_MANHWA,
    DetectorProfile,
    PipelineProfile,
)

PAGE_RESCUE_MIN_SCORE = 0.30


def _cap_mask_ratio(box: BubbleBox, max_ratio: float = 2.5) -> BubbleBox:
    """Keep CTD mask growth within a bounded halo of its glyph seeds."""
    mask = getattr(box, "mask", None)
    letters = getattr(box, "letters", None)
    if mask is None or letters is None:
        return box
    m = np.asarray(mask) > 127
    l = np.asarray(letters, dtype=bool)
    if m.shape != l.shape or not l.any():
        return box
    mpx, lpx = int(m.sum()), int(l.sum())
    if mpx <= max_ratio * lpx:
        return box
    budget = max(1, int(math.floor(max_ratio * lpx)))
    dist = cv2.distanceTransform((~l).astype(np.uint8), cv2.DIST_L2, 3)
    vals = dist[m]
    cut = float(np.partition(vals, min(len(vals), budget) - 1)[min(len(vals), budget) - 1])
    capped = m & (dist <= cut)
    if not capped.any():
        return box
    box = replace(box, mask=capped.astype(np.uint8) * 255)
    return box


MANGA_DETECTOR_PROFILE = DetectorProfile(
    key=COMIC_FORMAT_MANGA,
    model_path=None,  # resolve_manga_model_path: missing manga model is a hard error (no webtoon fallback)
    conf_threshold=MANGA_DETECTOR_CONFIDENCE,
    max_detect_width=MANGA_MAX_PAGE_WIDTH,
    allow_end2end_contract=True,
    use_global_s4_env=False,
)

MANGA_PROFILE = PipelineProfile(
    key=COMIC_FORMAT_MANGA,
    slice_mode="page",
    use_shared_seam=False,
    use_global_seam=False,
    allow_multi_box_balloon_merge=False,
    clamp_compact_bubble_masks=True,
    fill_flat_bubble_interiors=True,
    reconstruct_broken_bubble_rims=True,
    allow_mask_dilation_escalation=False,
    prioritize_screentone=True,
    # 3 (1px fringe) over 5: paired bench 2026-12-28, 292 manga boxes
    # retained ink +42px (+0.2% rel) for damage -262px / border -290px;
    # Mieruko-chan 275 boxes ghost -145px, damage -641px. The 2px fringe
    # was eating art without buying ghost removal (DM10G model-side
    # dilation already covers the glow halo).
    mask_dilate_kernel_size=3,
    dm10g_dilation=True,
    mask_l1_sibling_regions=True,
    patterned_bg_halo=True,
    compact_word_floor=True,
    reading_order="rtl_ttb",
    inpaint_mode="manga_hybrid",
    detector=MANGA_DETECTOR_PROFILE,
)


def resolve_manga_model_path(override: Path | None = None) -> Path:
    """Resolve the dedicated Manga YOLO26s model, failing loudly when it is missing."""
    if override is not None:
        if Path(override).is_file():
            return Path(override)
        raise FileNotFoundError(f"Manga text detector model not found: {override}")
    if MANGA_TEXT_MODEL.is_file():
        return MANGA_TEXT_MODEL
    from app.config import MANGA_TEXT_MODEL_URL

    message = (
        f"Manga text detector model missing: {MANGA_TEXT_MODEL} "
        f"(download {MANGA_TEXT_MODEL_URL} or set MANGA_MANGA_MODEL); "
        "refusing to fall back to the webtoon model."
    )
    logger.error(message)
    raise FileNotFoundError(message)


def detect_comic_format_from_images(raw_paths: list[Path]) -> str:
    """Heuristically classify raw chapter images as ``manhwa`` (webtoon) or ``manga`` (pages)."""
    dims: list[tuple[int, int]] = []
    for path in raw_paths[:24]:
        try:
            with Image.open(path) as im:
                w, h = im.size
            if w > 0 and h > 0:
                dims.append((int(w), int(h)))
        except Exception:
            continue
    if not dims:
        return COMIC_FORMAT_MANHWA

    ratios = [h / float(w) for w, h in dims]
    med_ratio = float(np.median(ratios))
    has_tall_strip = any((h / float(w)) >= 2.5 and h >= 2000 for w, h in dims)
    if has_tall_strip or med_ratio >= 2.1:
        return COMIC_FORMAT_MANHWA
    if len(dims) >= 2 and med_ratio <= 1.85:
        return COMIC_FORMAT_MANGA
    return COMIC_FORMAT_MANHWA


def ingest_manga_pages(
    raw_paths: list[Path],
    pages_dir: Path,
    *,
    max_page_width: int = MANGA_MAX_PAGE_WIDTH,
) -> list[dict]:
    """Prepare intact Manga pages (no webtoon vertical slicing, no stitch_core).

    Ultra-high-resolution scans (e.g. 4535x6307) are normalized to ``max_page_width``
    using ``cv2.INTER_AREA`` so detection, CTD masking, screentone lattice fitting,
    and LaMa inpainting operate at fast, crisp book resolution without changing the
    untouched raw files in ``data/raw/<chapter_id>/``.
    """
    pages_dir.mkdir(parents=True, exist_ok=True)
    pages: list[dict] = []
    max_w = max(800, int(max_page_width or MANGA_MAX_PAGE_WIDTH))

    for idx, raw_path in enumerate(raw_paths):
        image = read_image(raw_path)
        if image is None or image.size == 0:
            logger.warning("Manga ingest skipped unreadable page: {}", raw_path)
            continue
        raw_h, raw_w = image.shape[:2]
        if raw_w > max_w:
            scale = max_w / float(raw_w)
            target_h = max(1, int(round(raw_h * scale)))
            working = cv2.resize(image, (max_w, target_h), interpolation=cv2.INTER_AREA)
        else:
            working = image

        out_path = pages_dir / f"{idx:03d}_page.png"
        write_image(out_path, working)
        work_h, work_w = working.shape[:2]
        pages.append(
            {
                "original": out_path.as_posix(),
                "clean": None,
                "boxes": [],
                "skipped": False,
                "process_required": True,
                "preserve_regions": [],
                "source_page": idx,
                "slice_index": 0,
                "width": int(work_w),
                "height": int(work_h),
                "raw_width": int(raw_w),
                "raw_height": int(raw_h),
            }
        )
    return pages


def _dedupe_manga_raw_boxes(
    boxes: list[tuple[int, int, int, int, float]],
    *,
    iou_thresh: float = 0.50,
    contain_thresh: float = 0.80,
) -> list[tuple[int, int, int, int, float]]:
    """Collapse duplicate detections from full-page and spread tiles without merging separate bubbles."""
    ordered = sorted(boxes, key=lambda b: float(b[4]), reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []
    for cand in ordered:
        cx1, cy1, cx2, cy2, _score = cand
        c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
        duplicate = False
        for k in kept:
            ix = max(0, min(cx2, k[2]) - max(cx1, k[0]))
            iy = max(0, min(cy2, k[3]) - max(cy1, k[1]))
            inter = ix * iy
            if inter <= 0:
                continue
            k_area = max(1, (k[2] - k[0]) * (k[3] - k[1]))
            iou = inter / float(max(1, c_area + k_area - inter))
            share = inter / float(min(c_area, k_area))
            if iou >= iou_thresh or share >= contain_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _clip_sibling_bleed(
    box: BubbleBox,
    core: tuple[int, int, int, int],
    sibling_cores: list[tuple[int, int, int, int]],
) -> BubbleBox:
    """Trim CTD mask/letters pixels that leaked into an adjacent sibling bubble's YOLO core."""
    if not sibling_cores or box.mask is None:
        return box
    h = box.y2 - box.y1
    w = box.x2 - box.x1
    if h <= 0 or w <= 0 or box.mask.shape != (h, w):
        return box

    cx_a = (core[0] + core[2]) * 0.5
    cy_a = (core[1] + core[3]) * 0.5
    area_a = max(1, (core[2] - core[0]) * (core[3] - core[1]))

    cut_mask = np.zeros((h, w), dtype=bool)
    for sib in sibling_cores:
        sx1, sy1, sx2, sy2 = sib
        # Overlap between our expanded box and sibling core
        ox1 = max(box.x1, sx1)
        oy1 = max(box.y1, sy1)
        ox2 = min(box.x2, sx2)
        oy2 = min(box.y2, sy2)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        # Skip only true duplicate detections of the same bubble (high IoU), NOT
        # a small side-lobe tucked inside the corner of a large bubble's YOLO rect.
        ix = max(0, min(core[2], sx2) - max(core[0], sx1))
        iy = max(0, min(core[3], sy2) - max(core[1], sy1))
        inter = ix * iy
        area_s = max(1, (sx2 - sx1) * (sy2 - sy1))
        union = max(1, area_a + area_s - inter)
        if (inter / union) >= 0.60:
            continue

        cx_s = (sx1 + sx2) * 0.5
        cy_s = (sy1 + sy2) * 0.5

        ly1, ly2 = oy1 - box.y1, oy2 - box.y1
        lx1, lx2 = ox1 - box.x1, ox2 - box.x1
        ys = np.arange(oy1, oy2, dtype=np.float32)[:, None]
        xs = np.arange(ox1, ox2, dtype=np.float32)[None, :]
        # Use unnormalized Euclidean distance so a huge parent bubble does not
        # swallow a compact neighboring side-lobe tucked next to its boundary.
        dist_a = (xs - cx_a) ** 2 + (ys - cy_a) ** 2
        dist_s = (xs - cx_s) ** 2 + (ys - cy_s) ** 2
        cut_mask[ly1:ly2, lx1:lx2] |= dist_s < dist_a

    if not np.any(cut_mask):
        return box
    new_mask = box.mask.copy()
    new_mask[cut_mask] = 0
    if not np.any(new_mask > 0):
        return box
    new_letters = box.letters
    if new_letters is not None and np.asarray(new_letters).shape == (h, w):
        arr = np.asarray(new_letters, dtype=bool).copy()
        arr[cut_mask] = False
        if not np.any(arr):
            return box
        new_letters = arr
    return replace(box, mask=new_mask, letters=new_letters)


def _tighten_manga_box(box: BubbleBox, *, pad: int = 3) -> BubbleBox:
    """Always trim empty padding tightly around segmented glyphs for Manga boxes."""
    h = box.y2 - box.y1
    w = box.x2 - box.x1
    if h <= 0 or w <= 0:
        return box
    support = None
    if box.mask is not None and box.mask.shape == (h, w) and np.any(box.mask > 0):
        support = box.mask > 0
    elif box.letters is not None and np.asarray(box.letters).shape == (h, w) and np.any(box.letters):
        support = np.asarray(box.letters, dtype=bool)
    if support is None:
        return box
    ys, xs = np.nonzero(support)
    r0 = max(0, int(ys.min()) - pad)
    r1 = min(h, int(ys.max()) + 1 + pad)
    c0 = max(0, int(xs.min()) - pad)
    c1 = min(w, int(xs.max()) + 1 + pad)
    if r0 == 0 and r1 == h and c0 == 0 and c1 == w:
        return box
    rect = (box.x1 + c0, box.y1 + r0, box.x1 + c1, box.y1 + r1)
    sliced_mask = (
        np.ascontiguousarray(box.mask[r0:r1, c0:c1])
        if box.mask is not None and box.mask.shape == (h, w)
        else box.mask
    )
    sliced_letters = (
        np.ascontiguousarray(np.asarray(box.letters)[r0:r1, c0:c1])
        if box.letters is not None and np.asarray(box.letters).shape == (h, w)
        else box.letters
    )
    core = box.core
    if core is not None:
        cx1, cy1 = max(core[0], rect[0]), max(core[1], rect[1])
        cx2, cy2 = min(core[2], rect[2]), min(core[3], rect[3])
        core = (cx1, cy1, cx2, cy2) if cx2 > cx1 and cy2 > cy1 else None
    return replace(
        box,
        x1=rect[0],
        y1=rect[1],
        x2=rect[2],
        y2=rect[3],
        mask=sliced_mask,
        letters=sliced_letters,
        core=core,
    )


def _trim_compact_bubble_masks(boxes: list[BubbleBox]) -> None:
    """Keep closed bubble masks inside their interior so inpaint preserves the black rim."""
    from app.detector.mask_builder import bubble_rim_guard_enabled
    from app.render.composition import _interior

    if not bubble_rim_guard_enabled(True):
        return
    k3 = np.ones((3, 3), dtype=np.uint8)
    for idx, box in enumerate(boxes):
        bm = getattr(box, "bubble_mask", None)
        if not isinstance(bm, dict) or bm.get("kind") != "bubble" or box.mask is None:
            continue
        frame = tuple(int(v) for v in bm["bbox"])
        bw, bh = frame[2] - frame[0], frame[3] - frame[1]
        if bw <= 0 or bh <= 0:
            continue
        h, w = box.y2 - box.y1, box.x2 - box.x1
        if h <= 0 or w <= 0 or box.mask.shape != (h, w):
            continue
        m_bool = box.mask > 0
        total = int(np.count_nonzero(m_bool))
        if total < 16:
            continue
        inter = _interior(frame, bm, False) > 0
        ox1, oy1 = max(box.x1, frame[0]), max(box.y1, frame[1])
        ox2, oy2 = min(box.x2, frame[2]), min(box.y2, frame[3])
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        local_inter = np.zeros((h, w), dtype=bool)
        local_inter[oy1 - box.y1:oy2 - box.y1, ox1 - box.x1:ox2 - box.x1] = (
            inter[oy1 - frame[1]:oy2 - frame[1], ox1 - frame[0]:ox2 - frame[0]]
        )
        inside_share = float(np.count_nonzero(m_bool & local_inter)) / float(total)
        if inside_share < 0.72:
            continue
        letters = getattr(box, "letters", None)
        lsrc = None
        if letters is not None and np.asarray(letters).shape == (h, w):
            lsrc = np.asarray(letters, dtype=bool)
            if np.any(lsrc):
                core_share = float(np.count_nonzero(lsrc & local_inter)) / float(np.count_nonzero(lsrc))
                if core_share < 0.85:
                    continue
        eroded = cv2.erode(local_inter.astype(np.uint8), k3) > 0
        trimmed = m_bool & eroded
        if lsrc is not None and np.any(lsrc):
            trimmed |= (lsrc & local_inter)
        if int(np.count_nonzero(trimmed)) >= 16:
            boxes[idx] = replace(box, mask=trimmed.astype(np.uint8) * 255)


def _has_flat_white_bg(image: np.ndarray | None, rect: tuple[int, int, int, int], letters: np.ndarray) -> bool:
    if image is None or image.size == 0:
        return False
    x1, y1, x2, y2 = rect
    crop = image[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if crop.size == 0 or crop.shape[:2] != letters.shape:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Inspect the central 60% interior so black bubble borders and panel screentone
    # in the four rectangular corners of an oval speech bubble don't spoof non-white bg.
    ch, cw = gray.shape
    my, mx = ch // 5, cw // 5
    inner_gray = gray[my:max(my + 1, ch - my), mx:max(mx + 1, cw - mx)]
    inner_letters = letters[my:max(my + 1, ch - my), mx:max(mx + 1, cw - mx)]
    bg_px = inner_gray[~inner_letters]
    if bg_px.size < 16:
        bg_px = gray[~letters]
    return bool(bg_px.size >= 16 and float(np.median(bg_px)) >= 225.0 and float(np.percentile(bg_px, 25)) >= 200.0)


def _passes_manga_anti_junk(box: BubbleBox, image: np.ndarray | None = None) -> bool:
    """Surgical FP guard for Manga: blocks artwork icons/specks without dropping comic lettering."""
    score = float(box.confidence)
    letters = getattr(box, "letters", None)
    if letters is None or not np.any(letters):
        return False
    arr = np.asarray(letters, dtype=bool)
    ys, xs = np.nonzero(arr)
    lpx = int(xs.size)
    if lpx == 0:
        return False
    if image is not None and image.size:
        img_area = max(1, image.shape[0] * image.shape[1])
        box_area = max(1, (box.x2 - box.x1) * (box.y2 - box.y1))
        if box_area > 0.45 * img_area and score < 0.75:
            return False

    lbw = int(xs.max() - xs.min()) + 1
    lbh = int(ys.max() - ys.min()) + 1
    l_area = max(1, lbw * lbh)
    fill_tight = lpx / float(l_area)

    if score < 0.65 and lpx < 10:
        return False

    n, _, stats, _ = cv2.connectedComponentsWithStats(arr.astype(np.uint8), connectivity=8)
    valid = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= 6]
    ncc = len(valid)

    # 1. Tiny single/pair-component speckle or motion squiggle at low confidence.
    on_flat_white = _has_flat_white_bg(image, (box.x1, box.y1, box.x2, box.y2), arr)
    if max(lbw, lbh) <= 36 and min(lbw, lbh) <= 28 and ncc <= 1 and lpx < 280 and score < 0.55:
        if not (on_flat_white and fill_tight < 0.75 and max(lbw, lbh) >= 14 and lpx >= 20):
            return False
    if score < 0.38 and ncc <= 2 and lpx < 900 and max(lbw, lbh) <= 130:
        if not (on_flat_white and fill_tight < 0.75 and min(lbw, lbh) >= 8 and lpx >= 20):
            return False

    # 2. Isolated single-stroke/line-art icon (e.g. drawn syringe/pill/prop on gray background).
    if score < 0.55 and ncc <= 2 and max(lbw, lbh) >= 36 and fill_tight < 0.36:
        if not _has_flat_white_bg(image, (box.x1, box.y1, box.x2, box.y2), arr):
            return False

    return True


class MangaTextDetector:
    """Fast, single-pass Manga bubble/text detector backed by YOLO26s + CTD glyph masks."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        conf_threshold: float = MANGA_DETECTOR_CONFIDENCE,
        session=None,
    ):
        if session is not None:
            resolved = (
                resolve_manga_model_path(Path(model_path))
                if model_path is not None
                else MANGA_TEXT_MODEL
            )
        else:
            resolved = resolve_manga_model_path(Path(model_path) if model_path is not None else None)
        self.model_path = resolved
        self.source_model = resolved.name
        self.conf_threshold = float(conf_threshold)
        self._metrics = threading.local()
        if session is not None:
            self.session = session
        else:
            self.session = make_session(resolved)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        height, width = inp.shape[2], inp.shape[3]
        self.fixed = (
            (int(height), int(width))
            if isinstance(height, int) and isinstance(width, int)
            else (1280, 1280)
        )

    def _run_session(self, image: np.ndarray, conf_threshold: float) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        if h <= 0 or w <= 0:
            return []
        in_h, in_w = self.fixed if self.fixed is not None else (
            int(math.ceil(h / STRIDE) * STRIDE),
            int(math.ceil(w / STRIDE) * STRIDE),
        )
        scale = min(in_w / float(w), in_h / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(
            image,
            (nw, nh),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        canvas = np.full((in_h, in_w, 3), LETTERBOX_VALUE, np.uint8)
        canvas[:nh, :nw] = resized
        blob = _cn.blob_pack(canvas)
        if blob is None:
            blob = np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            )
        raw_out = self.session.run(None, {self.input_name: blob})[0]
        rows = _rows(raw_out, conf_threshold)
        out: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2, score in rows:
            bx1 = max(0, min(w, int(math.floor(float(x1) / scale))))
            by1 = max(0, min(h, int(math.floor(float(y1) / scale))))
            bx2 = max(0, min(w, int(math.ceil(float(x2) / scale))))
            by2 = max(0, min(h, int(math.ceil(float(y2) / scale))))
            if bx2 - bx1 > 4 and by2 - by1 > 4:
                out.append((bx1, by1, bx2, by2, float(score)))
        return out

    def raw_boxes(
        self, image: np.ndarray, conf_threshold: float | None = None
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        thresh = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        boxes = self._run_session(image, thresh)
        # Double-page spreads (landscape w >= 1.35 * h): run overlapping left/right halves too.
        if w >= int(1.35 * h) and w > 1400:
            half_w = int(round(w * 0.55))
            for x0 in (0, max(0, w - half_w)):
                tile = image[:, x0:min(w, x0 + half_w)]
                for bx1, by1, bx2, by2, score in self._run_session(tile, thresh):
                    boxes.append((x0 + bx1, by1, x0 + bx2, by2, score))
        return _dedupe_manga_raw_boxes(boxes)

    def _segment_single_core(
        self,
        image: np.ndarray,
        core: tuple[int, int, int, int],
        score: float,
        sibling_cores: list[tuple[int, int, int, int]],
        *,
        apply_anti_junk: bool = True,
    ) -> BubbleBox | None:
        """Shared per-box Manga segmentation (flat-island -> CTD -> enhanced -> local ink)."""
        from app.inpaint.smart_fill import closed_flat_island_fill

        x1, y1, x2, y2 = core
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            return None

        source = "text_segmenter"
        flat_hit = closed_flat_island_fill(image, core)
        if flat_hit is not None:
            _fill_bgr, mask, letters = flat_hit
            (mx1, my1, mx2, my2) = core
            source = CLOSED_FLAT_MASK
        else:
            (mx1, my1, mx2, my2), mask, letters = letter_mask(image, core, with_letters=True)

        # Recover clipped top/bottom headline rows on large display titles (e.g. cover titles)
        # when segmented ink runs straight into the top/bottom edge of the YOLO box.
        if (
            source != CLOSED_FLAT_MASK
            and bw >= 260
            and bh >= 120
            and mask.size
            and letters is not None
            and np.any(letters)
            and (np.any(letters[:6, :]) or np.any(letters[-6:, :]))
            and not _has_flat_white_bg(image, (mx1, my1, mx2, my2), np.asarray(letters, dtype=bool))
        ):
            pad_y = max(72, int(round(bh * 0.32)))
            ex1 = max(0, x1 - 16)
            ey1 = max(0, y1 - (pad_y if np.any(letters[:6, :]) else 16))
            ex2 = min(image.shape[1], x2 + 16)
            ey2 = min(image.shape[0], y2 + (pad_y if np.any(letters[-6:, :]) else 16))
            if (ex1, ey1, ex2, ey2) != core:
                exp_rect, exp_mask, exp_letters = letter_mask(image, (ex1, ey1, ex2, ey2), with_letters=True)
                if (
                    exp_mask.size
                    and exp_letters is not None
                    and int(np.count_nonzero(exp_letters)) > int(np.count_nonzero(letters))
                    and not fills_rectangle(exp_mask)
                ):
                    (mx1, my1, mx2, my2), mask, letters = exp_rect, exp_mask, exp_letters
                    core = (ex1, ey1, ex2, ey2)

        # Fallback for white-on-dark, low-contrast, or screentone-embedded text.
        cov = (np.count_nonzero(mask) / float(mask.size)) if mask.size else 0.0
        if source != CLOSED_FLAT_MASK and (not mask.size or cov < 0.015 or fills_rectangle(mask)) and score >= 0.30:
            enhanced = _enhanced_letter_mask(image, core)
            if enhanced is not None:
                erect, emask, eletters = enhanced
                if emask.size and not fills_rectangle(emask) and np.any(eletters):
                    (mx1, my1, mx2, my2), mask, letters = erect, emask, eletters
                    cov = np.count_nonzero(mask) / float(mask.size)

        if source != CLOSED_FLAT_MASK and (not mask.size or cov < 0.012 or fills_rectangle(mask) or letters is None or not np.any(letters)):
            crop = image[y1:y2, x1:x2]
            local_letters = flat_background_ink(crop)
            local_mask = expand_local_ink(local_letters) if local_letters is not None else None
            if local_mask is not None and not fills_rectangle(local_mask) and np.any(local_letters):
                mx1, my1, mx2, my2 = core
                mask = local_mask
                letters = local_letters
                source = LOCAL_INK_MASK
            else:
                return None

        mask_u8 = (mask > 0).astype(np.uint8) * 255
        letters_bool = np.asarray(letters, dtype=bool)
        box = _text_box(
            mx1,
            my1,
            mx2,
            my2,
            score,
            mask_u8,
            self.source_model,
            letters_bool,
            core=core,
            mask_source=source,
        )
        # Keep CTD growth anchored to the YOLO bubble except when recovering clipped display headlines.
        is_large_display = bw >= 220 and bh >= 100 and not _has_flat_white_bg(image, (mx1, my1, mx2, my2), letters_bool)
        if source == "text_segmenter" and not is_large_display:
            box = _clamp_to_core(box, core)
        box = _clip_sibling_bleed(box, core, sibling_cores)
        box = _tighten_manga_box(box)
        if apply_anti_junk and not _passes_manga_anti_junk(box, image=image):
            return None
        return box

    def detect_fast_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        """Fast Manga YOLO26s-only detection with 0 CTD calls (prior to Reader-First Pass 1)."""
        started = time.perf_counter()
        raw = self.raw_boxes(image)
        boxes = [
            BubbleBox(
                int(x1), int(y1), int(x2), int(y2), float(score), None,
                source_model=self.source_model,
                class_name="text",
                semantic_type="free_text",
                mask_source="kiuyha_fast",
                safe_to_inpaint=False,
                ocr_eligible=True,
                source_role="text_proposal",
                core=(int(x1), int(y1), int(x2), int(y2)),
            )
            for x1, y1, x2, y2, score in raw
            if x2 > x1 and y2 > y1
        ]
        if boxes:
            _attach_bubble_masks(image, boxes)
            _trim_compact_bubble_masks(boxes)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(boxes),
            "pipeline_profile": COMIC_FORMAT_MANGA,
            "model": self.source_model,
        }
        return boxes

    def segment_boxes(self, image: np.ndarray, boxes: list[BubbleBox]) -> list[BubbleBox | None]:
        """Run flat-island or CTD segmentation ONLY on Manga boxes kept after Pass 1."""
        started = time.perf_counter()
        all_cores = [(int(b.x1), int(b.y1), int(b.x2), int(b.y2)) for b in boxes]
        results: list[BubbleBox | None] = []
        valid_out: list[BubbleBox] = []
        for idx, src in enumerate(boxes):
            core = all_cores[idx]
            score = float(getattr(src, "confidence", 1.0) or 1.0)
            sibling_cores = [c for j, c in enumerate(all_cores) if j != idx]
            # apply_anti_junk=False (review 3 P2.5 trade-off): these cores
            # already survived Pass 1 classification; anti-junk here could
            # drop kept dialogue. Residual reclean is the safety net.
            seg = self._segment_single_core(image, core, score, sibling_cores, apply_anti_junk=False)
            results.append(seg)
            if seg is not None:
                valid_out.append(seg)
        if valid_out:
            _attach_bubble_masks(image, valid_out)
            _trim_compact_bubble_masks(valid_out)
            for i, seg in enumerate(results):
                if seg is not None:
                    results[i] = _cap_mask_ratio(seg)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(valid_out),
            "pipeline_profile": COMIC_FORMAT_MANGA,
            "model": self.source_model,
        }
        return results

    def text_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        raw = self.raw_boxes(image)
        all_cores = [(b[0], b[1], b[2], b[3]) for b in raw]
        accepted: list[BubbleBox] = []
        proposals: list[BubbleBox] = []

        for raw_idx, (x1, y1, x2, y2, score) in enumerate(raw):
            core = (x1, y1, x2, y2)
            sibling_cores = [c for j, c in enumerate(all_cores) if j != raw_idx]
            box = self._segment_single_core(image, core, score, sibling_cores, apply_anti_junk=True)
            if box is None:
                if score >= 0.40:
                    proposals.append(
                        BubbleBox(
                            *core,
                            score,
                            source_model=self.source_model,
                            class_name="text",
                            source_role="text_proposal",
                            semantic_type="text",
                            ocr_eligible=True,
                            needs_review=True,
                            deferred_reason="missing_glyph_mask",
                        )
                    )
                continue
            accepted.append(box)

        _attach_bubble_masks(image, accepted)
        final = apply_final_nms(accepted, iou_threshold=0.45)
        _trim_compact_bubble_masks(final)
        final = [_cap_mask_ratio(box) for box in final]
        if proposals:
            kept_proposals = []
            for prop in apply_final_nms(proposals, iou_threshold=0.45):
                p_area = max(1, (prop.x2 - prop.x1) * (prop.y2 - prop.y1))
                overlaps_final = any(
                    (
                        max(0, min(prop.x2, fb.x2) - max(prop.x1, fb.x1))
                        * max(0, min(prop.y2, fb.y2) - max(prop.y1, fb.y1))
                    )
                    / float(min(p_area, max(1, (fb.x2 - fb.x1) * (fb.y2 - fb.y1))))
                    >= 0.5
                    for fb in final
                )
                if not overlaps_final:
                    kept_proposals.append(prop)
            final = final + kept_proposals
        return final

    def leftover_boxes(self, clean: np.ndarray, targets) -> list[BubbleBox]:
        """Conservative second-pass ink cleanup strictly bounded inside first-pass masks."""
        boxes: list[BubbleBox] = []
        img_h, img_w = clean.shape[:2]
        for t in targets:
            if not still_reads(clean, (t.x1, t.y1, t.x2, t.y2)):
                # Non-bubble text blocks (e.g. short top line split by a panel/wood line
                # like "If" above "I stay in this pose,") can have their top line clipped
                # outside t.y1; probe a tight strip immediately above t.y1 with CTD.
                bmask = getattr(t, "bubble_mask", None)
                is_open_bg = not (isinstance(bmask, dict) and bmask.get("kind") == "bubble")
                if is_open_bg and (t.y2 - t.y1) >= 24:
                    pad_y = min(96, max(48, (t.y2 - t.y1) // 2))
                    sx1 = max(0, int(t.x1) - 16)
                    sy1 = max(0, int(t.y1) - pad_y)
                    sx2 = min(img_w, int(t.x2) + 16)
                    sy2 = min(img_h, int(t.y1) + 12)
                    if sx2 - sx1 >= 16 and sy2 - sy1 >= 16 and still_reads(clean, (sx1, sy1, sx2, sy2)):
                        (lx1, ly1, lx2, ly2), lmask = letter_mask(clean, (sx1, sy1, sx2, sy2))
                        ix1, iy1 = max(lx1, sx1), max(ly1, sy1)
                        ix2, iy2 = min(lx2, sx2), min(ly2, sy2)
                        if ix2 > ix1 and iy2 > iy1:
                            clipped = lmask[iy1 - ly1:iy2 - ly1, ix1 - lx1:ix2 - lx1]
                            if clipped.any():
                                rows, cols = np.nonzero(clipped)
                                mx1, my1 = int(cols.min()), int(rows.min())
                                mx2, my2 = int(cols.max()) + 1, int(rows.max()) + 1
                                boxes.append(
                                    _text_box(
                                        ix1 + mx1,
                                        iy1 + my1,
                                        ix1 + mx2,
                                        iy1 + my2,
                                        t.confidence,
                                        clipped[my1:my2, mx1:mx2].astype(np.uint8) * 255,
                                        self.source_model,
                                    )
                                )
                continue
            (x1, y1, x2, y2), mask = letter_mask(clean, (t.x1, t.y1, t.x2, t.y2))
            if not mask.any():
                continue
            target_mask = getattr(t, "mask", None)
            th, tw = t.y2 - t.y1, t.x2 - t.x1
            if target_mask is not None and target_mask.shape == (th, tw) and np.any(target_mask > 0):
                support = cv2.dilate(
                    (target_mask > 0).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                ) > 0
                limited = np.zeros_like(mask, dtype=bool)
                ix1, iy1 = max(x1, t.x1), max(y1, t.y1)
                ix2, iy2 = min(x2, t.x2), min(y2, t.y2)
                if ix2 > ix1 and iy2 > iy1:
                    limited[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1] = (
                        mask[iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
                        & support[iy1 - t.y1:iy2 - t.y1, ix1 - t.x1:ix2 - t.x1]
                    )
                mask = limited
            if mask.any():
                rows, cols = np.nonzero(mask)
                mx1, my1 = int(cols.min()), int(rows.min())
                mx2, my2 = int(cols.max()) + 1, int(rows.max()) + 1
                boxes.append(
                    _text_box(
                        x1 + mx1,
                        y1 + my1,
                        x1 + mx2,
                        y1 + my2,
                        t.confidence,
                        mask[my1:my2, mx1:mx2].astype(np.uint8) * 255,
                        self.source_model,
                    )
                )
        return boxes

    def detect(self, image: np.ndarray) -> list[BubbleBox]:
        started = time.perf_counter()
        boxes = self.text_boxes(image)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(boxes),
            "pipeline_profile": COMIC_FORMAT_MANGA,
            "model": self.source_model,
        }
        return boxes

    def page_leftover_boxes(self, clean: np.ndarray) -> list[BubbleBox]:
        """Page-level post-clean rescue for Manga: re-scan cleaned page at a stricter score."""
        if clean is None or clean.size == 0:
            return []
        try:
            raw = self.raw_boxes(clean, conf_threshold=PAGE_RESCUE_MIN_SCORE)
        except Exception:
            return []
        boxes: list[BubbleBox] = []
        for item in raw or ():
            if len(item) < 5:
                continue
            bx1, by1, bx2, by2, score = int(item[0]), int(item[1]), int(item[2]), int(item[3]), float(item[4])
            if bx2 - bx1 < 8 or by2 - by1 < 8:
                continue
            if not still_reads(clean, (bx1, by1, bx2, by2)):
                continue
            (lx1, ly1, lx2, ly2), mask = letter_mask(clean, (bx1, by1, bx2, by2))
            if not mask.any():
                continue
            rows, cols = np.nonzero(mask)
            mx1, my1 = int(cols.min()), int(rows.min())
            mx2, my2 = int(cols.max()) + 1, int(rows.max()) + 1
            boxes.append(
                _text_box(
                    lx1 + mx1,
                    ly1 + my1,
                    lx1 + mx2,
                    ly1 + my2,
                    score,
                    mask[my1:my2, mx1:mx2].astype(np.uint8) * 255,
                    "page_post_clean_rescue",
                )
            )
        return boxes

    def last_metrics(self) -> dict[str, float | int | str]:
        return dict(getattr(self._metrics, "value", {}) or {})
