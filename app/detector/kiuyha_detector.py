from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.detector import ctd_native as _cn
from app.detector.boxes import BubbleBox, _merge_mask_evidence, apply_final_nms
from app.detector.bubble_mask import (
    GAP_MIN_CONTAINMENT,
    GAP_MIN_SIDE_SHARE,
    PageEdges,
    _letters_inside_mask,
    derive_bubble_mask,
    find_waist,
    split_bubble_mask,
)
from app.detector.ctd_mask import letter_mask, probability, still_reads
from app.detector.display_split import (
    DISPLAY_ENCLOSURE_MIN,
    enclosure_share,
    filled_silhouette,
    split_display_letters,
)
from app.detector.ink_mask import (
    CLOSED_FLAT_MASK,
    LOCAL_INK_MASK,
    PRECISE_INK_MASK_SOURCES,
    expand_local_ink,
    fills_rectangle,
    flat_background_ink,
)
from app.knobs import knob
from app.model_contracts import validate_kiuyha_session
from app.ort_utils import SessionCpuFallback, make_session
from app.parameters import (
    DETECTOR_MAX_BOX_AREA_RATIO,
    KIUYHA_F2_ALLNMS_IOU,
    KIUYHA_F2_ALLNMS_OVERLAP_SHARE,
)

LETTERBOX_VALUE = 114
STRIDE = 32
NMS_IOU = knob("detect.nms_iou")
BOX_PAD = knob("detect.box_pad")
COLUMN_GAP = 16
HALVES_MIN_OVERLAP = 256
PAGE_WIDTH = 400
PAGE_OVERLAP = 0.15
PAGE_CONFIDENCE = 0.45
OVERVIEW_WIDTHS = (440, 315, 225)
OVERVIEW_GAP = 24
OVERVIEW_PAD_Y = 64
OVERVIEW_CONFIDENCE = 0.55
OVERVIEW_MEDIUM_CONFIDENCE = 0.65
OVERVIEW_WHITE_BUBBLE_CONFIDENCE = 0.30
OVERVIEW_MIN_LONG = 350
OVERVIEW_MIN_SHORT = 160
OVERVIEW_MEDIUM_MIN_LONG = 64
OVERVIEW_MEDIUM_MIN_SHORT = 20
OVERVIEW_WHITE_BUBBLE_MIN_WIDTH_SHARE = 0.60
OVERVIEW_WHITE_BUBBLE_BRIGHT_L = 215
OVERVIEW_WHITE_BUBBLE_MIN_SHARE = 0.35
OVERVIEW_WHITE_BUBBLE_DARK_L = 50
OVERVIEW_WHITE_BUBBLE_DARK_SHARE = 0.15
OVERVIEW_EXISTING_OVERLAP = 0.35
OVERVIEW_SELF_OVERLAP = 0.40
AUX_MODEL_NAME = "kiuyha-tuned-new5.onnx"
AUX_MODEL_ENV = "MANGA_KIUYHA_AUX_MODEL"
MASKLESS_MIN_SCORE = 0.5
MASKLESS_MIN_PIECES = 3
MASKLESS_PIECE_PX = 20
MASKLESS_PIECE_SHARE = 0.25
MASKLESS_DARK_DROP = 25
MASKLESS_SMALL_BOX_AREA = 15000
MASKLESS_MIN_COVERAGE = 0.02
# Flat fast-path glyph fill bound: letter pixels may cover at most this
# share of the flat island, mirroring the CTD path's fill gate so a
# mostly-ink island (art block, not text) falls through to CTD.
MASKLESS_MAX_LETTER_FILL = 0.45
ROTATED_MIN_SCORE = PAGE_CONFIDENCE
ROTATED_AUX_MIN_SCORE = 0.45
NATIVE_AUX_CONFIDENCE = 0.25
NATIVE_AUX_STRICT_CONF = 0.32
ENHANCED_CTD_MIN_SCORE = 0.25
ENHANCED_CTD_AUX_MIN_SCORE = 0.45
RESCUE_MIN_SCORE = 0.10
RESCUE_WORD_MAX_W = 80
RESCUE_WORD_MAX_H = 35
RESCUE_WORD_MIN_AREA = 100
RESCUE_WORD_MIN_FILL = 0.35
RESCUE_WORD_MIN_ASPECT = 2.0
RESCUE_MIN_CONTRAST = 40.0
RESCUE_UNSTRETCHED_CTD_MIN = 0.35
RESCUE_WORD_PAD = 8
UNION_SHARE = knob("detect.union_share")
SAME_LINE = knob("detect.same_line")
SAME_LINE_X = knob("detect.same_line_x")


def _waist_letter_shares(box: BubbleBox, waist: dict, letters=None) -> tuple[float, float]:
    if letters is None:
        letters = getattr(box, "letters", None)
    if letters is None:
        return (0.0, 0.0)
    letters = np.asarray(letters)
    if letters.size == 0 or not letters.any():
        return (0.0, 0.0)
    ys, xs = np.nonzero(letters)
    if waist["orientation"] == "horizontal":
        first = ys + box.y1 < int(waist["cut_y"])
    else:
        first = xs + box.x1 < int(waist["cut_x"])
    total = len(xs)
    return (float(first.sum()) / total, float((~first).sum()) / total)


def _core_letters(box: BubbleBox):
    letters = getattr(box, "letters", None)
    if letters is None:
        return None
    letters = np.asarray(letters)
    core = getattr(box, "core", None)
    if core is None:
        return letters
    r0 = max(0, core[1] - box.y1)
    r1 = min(letters.shape[0], core[3] - box.y1)
    c0 = max(0, core[0] - box.x1)
    c1 = min(letters.shape[1], core[2] - box.x1)
    if r1 <= r0 or c1 <= c0:
        return letters
    clipped = np.zeros_like(letters)
    clipped[r0:r1, c0:c1] = letters[r0:r1, c0:c1]
    return clipped


def _clip_letters_to_cut(letters, box: BubbleBox, waist: dict, keep_first: bool):
    clipped = np.array(letters, copy=True)
    if waist["orientation"] == "horizontal":
        cut_local = min(max(int(waist["cut_y"]) - box.y1, 0), clipped.shape[0])
        if keep_first:
            clipped[cut_local:] = 0
        else:
            clipped[:cut_local] = 0
    else:
        cut_local = min(max(int(waist["cut_x"]) - box.x1, 0), clipped.shape[1])
        if keep_first:
            clipped[:, cut_local:] = 0
        else:
            clipped[:, :cut_local] = 0
    return clipped


def _trim_bubble_mask(box: BubbleBox) -> None:
    mask = getattr(box, "bubble_mask", None)
    letters = getattr(box, "letters", None)
    if (not isinstance(mask, dict) or mask.get("kind") != "bubble"
            or letters is None or not np.asarray(letters).any()):
        return
    waist = find_waist(mask, letters=letters, box=(box.x1, box.y1, box.x2, box.y2))
    if waist is None:
        return
    own = _core_letters(box)
    first_share, second_share = _waist_letter_shares(box, waist, own)
    if min(first_share, second_share) >= GAP_MIN_SIDE_SHARE:
        return
    pieces = split_bubble_mask(mask, waist)
    if pieces is None:
        return
    keep_first = first_share >= second_share
    keep = pieces[0] if keep_first else pieces[1]
    if own is None:
        return
    ys, xs = np.nonzero(np.asarray(own))
    if _letters_inside_mask(keep, xs + box.x1, ys + box.y1) < GAP_MIN_CONTAINMENT:
        return
    box.bubble_mask = keep
    box.letters = _clip_letters_to_cut(letters, box, waist, keep_first)


def _split_shared_union_masks(boxes: list[BubbleBox]) -> None:
    groups: dict[tuple, list[BubbleBox]] = {}
    for box in boxes:
        mask = getattr(box, "bubble_mask", None)
        if not isinstance(mask, dict) or mask.get("kind") != "bubble":
            continue
        groups.setdefault(tuple(int(v) for v in mask["bbox"]), []).append(box)
    for members in groups.values():
        if len(members) < 2:
            continue
        mask = members[0].bubble_mask
        mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
        pooled = np.zeros((my2 - my1, mx2 - mx1), dtype=np.uint8)
        for box in members:
            own = _core_letters(box)
            if own is None:
                continue
            own = np.asarray(own)
            r0, r1 = max(0, box.y1 - my1), min(my2 - my1, box.y2 - my1)
            c0, c1 = max(0, box.x1 - mx1), min(mx2 - mx1, box.x2 - mx1)
            ar0, ac0 = r0 - (box.y1 - my1), c0 - (box.x1 - mx1)
            pooled[r0:r1, c0:c1] |= own[ar0:ar0 + (r1 - r0), ac0:ac0 + (c1 - c0)].astype(np.uint8)
        if not pooled.any():
            continue
        waist = find_waist(mask, letters=pooled, box=(mx1, my1, mx2, my2))
        if waist is None:
            continue
        pieces = split_bubble_mask(mask, waist)
        if pieces is None:
            continue
        for box in members:
            own = _core_letters(box)
            if own is None:
                continue
            letters = getattr(box, "letters", None)
            if letters is None or not np.asarray(letters).any():
                continue
            first_share, second_share = _waist_letter_shares(box, waist, own)
            if min(first_share, second_share) >= GAP_MIN_SIDE_SHARE:
                continue
            keep_first = first_share >= second_share
            keep = pieces[0] if keep_first else pieces[1]
            ys, xs = np.nonzero(np.asarray(own))
            if _letters_inside_mask(keep, xs + box.x1, ys + box.y1) < GAP_MIN_CONTAINMENT:
                continue
            box.bubble_mask = keep
            box.letters = _clip_letters_to_cut(letters, box, waist, keep_first)


def _downgrade_ui_container_masks(boxes: list[BubbleBox]) -> None:
    """Downgrade bubble_mask to rect when it swallows >=2 other distinct boxes (e.g. chat window)."""
    from app.detector.bubble_mask import _rect_mask

    for idx, box in enumerate(boxes):
        mask = getattr(box, "bubble_mask", None)
        if not isinstance(mask, dict) or mask.get("kind") != "bubble":
            continue
        bbox = mask.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        mx1, my1, mx2, my2 = (int(v) for v in bbox)
        mask_area = max(1, (mx2 - mx1) * (my2 - my1))
        box_area = max(1, (box.x2 - box.x1) * (box.y2 - box.y1))
        if box_area >= 0.28 * mask_area:
            continue
        others_inside = 0
        for j, other in enumerate(boxes):
            if j == idx:
                continue
            ix = max(0, min(box.x2, other.x2) - max(box.x1, other.x1))
            iy = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
            o_area = max(1, (other.x2 - other.x1) * (other.y2 - other.y1))
            if ix * iy >= 0.15 * min(box_area, o_area):
                continue
            ocx = (other.x1 + other.x2) * 0.5
            ocy = (other.y1 + other.y2) * 0.5
            if mx1 <= ocx <= mx2 and my1 <= ocy <= my2:
                others_inside += 1
                if others_inside >= 2:
                    box.bubble_mask = _rect_mask((box.x1, box.y1, box.x2, box.y2))
                    break


def _attach_bubble_masks(image: np.ndarray, boxes: list[BubbleBox]) -> None:
    page_edges = PageEdges(image) if boxes else None
    for box in boxes:
        box.bubble_mask = derive_bubble_mask(
            image, (box.x1, box.y1, box.x2, box.y2),
            letters=getattr(box, "letters", None), page_edges=page_edges)
        _trim_bubble_mask(box)
        # An art piece split from a merged display box must not inherit a
        # page-sized fake bubble outline derived from the panel art.
        if getattr(box, "split_parent", None) and not getattr(box, "split_primary", False):
            mask = box.bubble_mask
            if isinstance(mask, dict) and mask.get("kind") == "bubble":
                mx1, my1, mx2, my2 = (int(v) for v in mask["bbox"])
                if (mx2 - mx1) * (my2 - my1) > 1.6 * max(
                    1, (box.x2 - box.x1) * (box.y2 - box.y1)
                ):
                    from app.detector.bubble_mask import _rect_mask

                    box.bubble_mask = _rect_mask((box.x1, box.y1, box.x2, box.y2))
    _split_shared_union_masks(boxes)
    _downgrade_ui_container_masks(boxes)


def _text_box(
    x1,
    y1,
    x2,
    y2,
    score,
    mask,
    source_model,
    letters=None,
    core=None,
    mask_source: str = "text_segmenter",
) -> BubbleBox:
    box = BubbleBox(
        x1, y1, x2, y2, score, mask,
        source_model=source_model, class_name="text", semantic_type="free_text",
        mask_source=mask_source, safe_to_inpaint=True, ocr_eligible=True,
        source_role="text_segmenter",
        letters=letters,
        core=core,
    )
    return box


def _overlaps(a: list, b: list) -> bool:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    same_line = (iy >= SAME_LINE * min(a[3] - a[1], b[3] - b[1])
                 and ix >= SAME_LINE_X * min(a[2] - a[0], b[2] - b[0]))
    return ix > 0 and iy > 0 and (same_line or ix * iy >= UNION_SHARE * max(1, smaller))


SAME_DETECTION_IOU = 0.85


def _box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter) / float(max(1, union))


def _same_detection(a, b) -> bool:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter >= SAME_DETECTION_IOU * max(1, union)


def _unlettered_duplicate(a, b) -> bool:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy >= 0.9 * max(1, smaller)


JOIN_STACK_GAP = 0.2
JOIN_STACK_CENTRE = 0.15


def _letter_geometry(box: BubbleBox, core: tuple[int, int, int, int] | None = None):
    letters = getattr(box, "letters", None)
    if letters is None or not letters.any():
        return None
    y0, x0 = box.y1, box.x1
    if core is not None:
        r0, r1 = max(0, core[1] - box.y1), min(letters.shape[0], core[3] - box.y1)
        c0, c1 = max(0, core[0] - box.x1), min(letters.shape[1], core[2] - box.x1)
        if r1 <= r0 or c1 <= c0:
            return None
        letters = letters[r0:r1, c0:c1]
        if not letters.any():
            return None
        y0, x0 = box.y1 + r0, box.x1 + c0
    rows = np.flatnonzero(letters.any(axis=1)) + y0
    cols = np.flatnonzero(letters.any(axis=0)) + x0
    return (set(int(r) for r in rows),
            (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def _merge_geometry(a, b):
    if a is None:
        return b
    if b is None:
        return a
    rows_a, box_a = a
    rows_b, box_b = b
    return (rows_a | rows_b,
            (min(box_a[0], box_b[0]), min(box_a[1], box_b[1]),
             max(box_a[2], box_b[2]), max(box_a[3], box_b[3])))


def _has_border_wall(
    image: np.ndarray | None,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    *,
    vertical: bool,
) -> bool:
    if image is None or x2 <= x1 or y2 <= y1:
        return False
    h, w = image.shape[:2]
    ry1, ry2 = max(0, int(y1)), min(h, int(y2))
    rx1, rx2 = max(0, int(x1)), min(w, int(x2))
    if ry2 - ry1 < 4 or rx2 - rx1 < 4:
        return False
    patch = image[ry1:ry2, rx1:rx2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    dark = gray < 95
    coverage = dark.any(axis=1) if vertical else dark.any(axis=0)
    return float(coverage.mean()) >= 0.65


def _letters_coherent(a, b, image: np.ndarray | None = None) -> bool:
    if a is None or b is None:
        return False
    rows_a, box_a = a
    rows_b, box_b = b
    if rows_a & rows_b:
        horiz_gap = max(box_b[0] - box_a[2], box_a[0] - box_b[2])
        min_line_h = min(box_a[3] - box_a[1], box_b[3] - box_b[1])
        if horiz_gap > max(14, int(1.2 * max(8, min_line_h))):
            return False
        if horiz_gap >= 2:
            oy1 = max(box_a[1], box_b[1])
            oy2 = min(box_a[3], box_b[3])
            gx1 = min(box_a[2], box_b[2])
            gx2 = max(box_a[0], box_b[0])
            if _has_border_wall(image, oy1, oy2, gx1, gx2, vertical=True):
                return False
        return True
    (ux1, uy1, ux2, uy2), (lx1, ly1, lx2, ly2) = sorted((box_a, box_b), key=lambda box: box[1])
    gap = ly1 - uy2
    shorter = min(uy2 - uy1, ly2 - ly1)
    wider = max(ux2 - ux1, lx2 - lx1)
    offset = abs((ux1 + ux2) - (lx1 + lx2)) / 2
    if image is not None and gap >= 2:
        ox1, ox2 = max(ux1, lx1), min(ux2, lx2)
        if _has_border_wall(image, uy2, ly1, ox1 if ox2 > ox1 else min(ux1, lx1), ox2 if ox2 > ox1 else max(ux2, lx2), vertical=False):
            return False
        return gap <= 0.55 * shorter and offset <= 0.25 * wider
    return gap <= JOIN_STACK_GAP * shorter and offset <= JOIN_STACK_CENTRE * wider


OBB_AREA_GAIN_MAX_RATIO = 0.88


def _tight_letter_rect_and_pts(
    box: BubbleBox,
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Return tight world bbox + (x, y) coords of actual CTD letter pixels, or None if unlettered."""
    letters = getattr(box, "letters", None)
    if letters is None:
        return None
    arr = np.asarray(letters, dtype=bool)
    if arr.size == 0 or not arr.any():
        return None
    ys, xs = np.nonzero(arr)
    if xs.size < 4:
        return None
    lx1 = int(box.x1 + xs.min())
    ly1 = int(box.y1 + ys.min())
    lx2 = int(box.x1 + xs.max()) + 1
    ly2 = int(box.y1 + ys.max()) + 1
    pts = np.column_stack([(xs + box.x1).astype(np.float32), (ys + box.y1).astype(np.float32)])
    return (lx1, ly1, lx2, ly2), pts


def _dominant_text_angle(
    rect: tuple[int, int, int, int],
    pts: np.ndarray,
) -> tuple[float, bool]:
    """Estimate dominant reading-axis angle in radians from letter pixel PCA."""
    bw = max(1.0, float(rect[2] - rect[0]))
    bh = max(1.0, float(rect[3] - rect[1]))
    if len(pts) < 20:
        return (0.0 if bw >= bh else math.pi / 2.0), (max(bw, bh) >= 1.8 * min(bw, bh))
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    if cov.ndim != 2:
        return (0.0 if bw >= bh else math.pi / 2.0), False
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] < max(1e-3, eigvals[0] * 1.55):
        return (0.0 if bw >= bh * 0.75 else math.pi / 2.0), False
    vx, vy = eigvecs[:, 1]
    theta = math.atan2(float(vy), float(vx))
    if theta <= -math.pi / 2.0:
        theta += math.pi
    elif theta > math.pi / 2.0:
        theta -= math.pi
    deg = math.degrees(theta)
    if abs(deg) <= 8.0:
        return 0.0, True
    if abs(abs(deg) - 90.0) <= 7.0:
        return math.pi / 2.0, True
    return theta, True


def _contact_pivoted_obb(
    cluster_pts: list[np.ndarray],
    contact_pt: tuple[float, float],
    angle_deg: float,
    pad: float = 6.0,
) -> tuple[list[tuple[int, int]] | None, float]:
    """Compute a tilted OBB around contact_pt if it saves >=12% empty corner area vs AABB."""
    pts = np.vstack(cluster_pts)
    if len(pts) < 8:
        return None, 0.0
    ax1, ay1 = float(pts[:, 0].min()) - pad, float(pts[:, 1].min()) - pad
    ax2, ay2 = float(pts[:, 0].max()) + pad, float(pts[:, 1].max()) + pad
    aabb_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))

    norm_deg = ((angle_deg + 90.0) % 180.0) - 90.0
    if abs(norm_deg) <= 8.0 or abs(abs(norm_deg) - 90.0) <= 7.0:
        return None, 0.0

    theta = math.radians(norm_deg)
    ct, st = math.cos(theta), math.sin(theta)
    px, py = contact_pt
    dx = pts[:, 0] - px
    dy = pts[:, 1] - py
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    u_min, u_max = float(np.percentile(u, 0.2)) - pad, float(np.percentile(u, 99.8)) + pad
    v_min, v_max = float(np.percentile(v, 0.2)) - pad, float(np.percentile(v, 99.8)) + pad
    obb_area = max(1.0, (u_max - u_min) * (v_max - v_min))
    if obb_area > OBB_AREA_GAIN_MAX_RATIO * aabb_area:
        return None, 0.0

    local = np.array(
        [[u_min, v_min], [u_max, v_min], [u_max, v_max], [u_min, v_max]],
        dtype=np.float32,
    )
    world_x = px + local[:, 0] * ct - local[:, 1] * st
    world_y = py + local[:, 0] * st + local[:, 1] * ct
    corners = [(int(round(float(x))), int(round(float(y)))) for x, y in zip(world_x, world_y)]
    return corners, float(norm_deg)


def _attach_solo_obb(box: BubbleBox) -> BubbleBox:
    """Attach a tilted OBB and angle_deg to a single slanted box when elongated and saving >=20% area."""
    if box.obb is not None:
        return box
    bmask = getattr(box, "bubble_mask", None)
    if isinstance(bmask, dict) and bmask.get("kind") == "bubble" and bmask.get("rows"):
        return box
    lp = _tight_letter_rect_and_pts(box)
    if lp is None:
        return box
    lrect, pts = lp
    theta, is_dir = _dominant_text_angle(lrect, pts)
    if not is_dir:
        return box
    cx = (lrect[0] + lrect[2]) * 0.5
    cy = (lrect[1] + lrect[3]) * 0.5
    obb_corners, obb_angle = _contact_pivoted_obb([pts], (cx, cy), math.degrees(theta))
    if obb_corners is None:
        return box
    obb_w = math.hypot(obb_corners[1][0] - obb_corners[0][0], obb_corners[1][1] - obb_corners[0][1])
    obb_h = math.hypot(obb_corners[3][0] - obb_corners[0][0], obb_corners[3][1] - obb_corners[0][1])
    if max(obb_w, obb_h) < 2.2 * max(1.0, min(obb_w, obb_h)):
        return box
    ax1, ay1 = float(pts[:, 0].min()) - 6.0, float(pts[:, 1].min()) - 6.0
    ax2, ay2 = float(pts[:, 0].max()) + 6.0, float(pts[:, 1].max()) + 6.0
    aabb_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    if (obb_w * obb_h) > 0.80 * aabb_area:
        return box
    box.obb = obb_corners
    box.angle_deg = obb_angle
    return box


def _attach_solo_obbs(boxes: list[BubbleBox]) -> list[BubbleBox]:
    return [_attach_solo_obb(box) for box in boxes]


BLOCK_GAP = knob("detect.block_gap")
BLOCK_OFFSET = knob("detect.block_offset")
BLOCK_SPACING = knob("detect.block_spacing")
BLOCK_MIN_WIDTH = knob("detect.block_min_width")
BLOCK_LINE_SPREAD = knob("detect.block_line_spread")


def _separate(mask: np.ndarray, upper: list, lower: list,
              image: np.ndarray | None = None, origin: tuple[int, int] = (0, 0),
              height: float = 0.0) -> bool:
    def extent(group):
        cols = np.flatnonzero(mask[group[0][0]:group[-1][1]].any(axis=0))
        return float(cols[0]), float(cols[-1] + 1)

    gap = lower[0][0] - upper[-1][1]
    if len(upper) < 2 or len(lower) < 2:
        if image is not None and height > 0 and gap >= 1.25 * height:
            (a1, a2), (b1, b2) = extent(upper), extent(lower)
            if min(a2 - a1, b2 - b1) >= BLOCK_MIN_WIDTH * max(a2 - a1, b2 - b1):
                ox, oy = origin
                gx1, gx2 = int(min(a1, b1)) + ox, int(max(a2, b2)) + ox
                if _has_border_wall(image, oy + upper[-1][1], oy + lower[0][0], gx1, gx2, vertical=False):
                    return True
        return False
    (a1, a2), (b1, b2) = extent(upper), extent(lower)
    if min(a2 - a1, b2 - b1) < BLOCK_MIN_WIDTH * max(a2 - a1, b2 - b1):
        return False
    if abs((a1 + a2) - (b1 + b2)) / 2 > BLOCK_OFFSET * max(a2 - a1, b2 - b1):
        return True
    inner = [nxt[0] - line[1] for group in (upper, lower) for line, nxt in zip(group, group[1:])]
    return gap >= BLOCK_SPACING * max(inner)


def _clip_core(core: tuple[int, int, int, int] | None, rect: tuple[int, int, int, int]):
    if core is None:
        return None
    x1, y1 = max(core[0], rect[0]), max(core[1], rect[1])
    x2, y2 = min(core[2], rect[2]), min(core[3], rect[3])
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _split_blocks(box: BubbleBox, image: np.ndarray | None = None) -> list[BubbleBox]:
    letters = getattr(box, "letters", None)
    if letters is None or box.mask is None or not letters.any():
        return [box]
    rows = letters.any(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
    lines = [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]
    if len(lines) < 2:
        return [box]
    height = float(np.median([end - start for start, end in lines]))
    lines = [(start, end) for start, end in lines if end - start <= BLOCK_LINE_SPREAD * height]
    if len(lines) < 2:
        return [box]
    groups = [[lines[0]]]
    for line in lines[1:]:
        if line[0] - groups[-1][-1][1] >= BLOCK_GAP * height:
            groups.append([line])
        else:
            groups[-1].append(line)
    merged = [groups[0]]
    for group in groups[1:]:
        if _separate(letters, merged[-1], group, image=image, origin=(box.x1, box.y1), height=height):
            merged.append(group)
        else:
            merged[-1] = merged[-1] + group
    if len(merged) < 2:
        return [box]
    blocks = [(group[0][0], group[-1][1]) for group in merged]
    cuts = [0] + [(upper[1] + lower[0]) // 2 for upper, lower in zip(blocks, blocks[1:])] + [letters.shape[0]]
    if rows[cuts[1:-1]].any():
        return [box]
    reach = int(height)
    pieces = []
    for (top, bottom), band_top, band_bottom in zip(blocks, cuts, cuts[1:]):
        cols = np.flatnonzero(letters[top:bottom].any(axis=0))
        y1, y2 = max(int(band_top), int(top) - reach), min(int(band_bottom), int(bottom) + reach)
        x1, x2 = max(0, int(cols[0]) - reach), min(letters.shape[1], int(cols[-1]) + 1 + reach)
        rect = (box.x1 + x1, box.y1 + y1, box.x1 + x2, box.y1 + y2)
        pieces.append(_text_box(*rect, box.confidence,
                                np.ascontiguousarray(box.mask[y1:y2, x1:x2]), box.source_model, letters[y1:y2, x1:x2],
                                core=_clip_core(box.core, rect), mask_source=box.mask_source))
    return pieces


def _line_runs(profile: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], profile.astype(np.int8), [0]))))
    return [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]


def _split_sideways(box: BubbleBox, image: np.ndarray | None = None) -> list[BubbleBox]:
    letters = getattr(box, "letters", None)
    if letters is None or box.mask is None or not letters.any():
        return [box]
    lines = _line_runs(letters.any(axis=1))
    if len(lines) < 2:
        return [box]
    height = float(np.median([end - start for start, end in lines]))
    lines = [(start, end) for start, end in lines if end - start <= BLOCK_LINE_SPREAD * height]
    if len(lines) < 2:
        return [box]
    runs = _line_runs(letters.any(axis=0))
    if len(runs) < 2:
        return [box]
    width, left_end, right_start = max((nxt[0] - run[1], run[1], nxt[0]) for run, nxt in zip(runs, runs[1:]))
    if width < BLOCK_GAP * height:
        return [box]
    cut = (left_end + right_start) // 2
    sides = []
    for offset, part in ((0, letters[:, :cut]), (cut, letters[:, cut:])):
        part_lines = [(s, e) for s, e in _line_runs(part.any(axis=1)) if e - s <= BLOCK_LINE_SPREAD * height]
        part_cols = np.flatnonzero(part.any(axis=0))
        if not part_lines or not len(part_cols):
            return [box]
        sides.append((part_lines, offset + int(part_cols[0]), offset + int(part_cols[-1]) + 1))
    (left_lines, lx1, lx2), (right_lines, rx1, rx2) = sides
    if len(left_lines) < 2 or len(right_lines) < 2:
        if (
            image is None
            or not left_lines
            or not right_lines
            or width < 1.25 * height
            or not _has_border_wall(
                image,
                box.y1 + min(left_lines[0][0], right_lines[0][0]),
                box.y1 + max(left_lines[-1][1], right_lines[-1][1]),
                box.x1 + left_end,
                box.x1 + right_start,
                vertical=True,
            )
        ):
            return [box]
    if min(lx2 - lx1, rx2 - rx1) < BLOCK_MIN_WIDTH * max(lx2 - lx1, rx2 - rx1):
        return [box]
    reach = int(height)
    pieces = []
    for part_lines, sx1, sx2, band_left, band_right in (
        (left_lines, lx1, lx2, 0, cut), (right_lines, rx1, rx2, cut, letters.shape[1]),
    ):
        top, bottom = part_lines[0][0], part_lines[-1][1]
        x1, x2 = max(int(band_left), int(sx1) - reach), min(int(band_right), int(sx2) + reach)
        y1, y2 = max(0, int(top) - reach), min(letters.shape[0], int(bottom) + reach)
        rect = (box.x1 + x1, box.y1 + y1, box.x1 + x2, box.y1 + y2)
        pieces.append(_text_box(*rect, box.confidence,
                                np.ascontiguousarray(box.mask[y1:y2, x1:x2]), box.source_model, letters[y1:y2, x1:x2],
                                core=_clip_core(box.core, rect), mask_source=box.mask_source))
    return [part for piece in pieces for part in _split_sideways(piece, image=image)]


def _rows(output: np.ndarray, conf_threshold: float) -> np.ndarray:
    output = np.asarray(output)
    if output.ndim == 3 and output.shape[-1] == 6:
        rows = output.reshape(-1, 6)
        return rows[rows[:, 4] >= conf_threshold][:, :5]
    preds = output.reshape(output.shape[-2], output.shape[-1]).T
    scores = preds[:, 4:].max(axis=1)
    keep = scores >= conf_threshold
    preds, scores = preds[keep], scores[keep]
    if not len(preds):
        return np.zeros((0, 5), np.float32)
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    picked = cv2.dnn.NMSBoxes(np.stack([boxes[:, 0], boxes[:, 1], w, h], axis=1).tolist(),
                              scores.tolist(), conf_threshold, NMS_IOU)
    picked = np.asarray(picked, dtype=int).reshape(-1)
    return np.concatenate([boxes[picked], scores[picked, None]], axis=1)


def _dark_pieces(image: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray < max(20, int(np.median(gray)) - MASKLESS_DARK_DROP)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    cap = MASKLESS_PIECE_SHARE * (x2 - x1) * (y2 - y1)
    return int(((areas >= MASKLESS_PIECE_PX) & (areas <= cap)).sum())


def _bright_pieces(image: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    ink = (gray > min(235, int(np.median(gray)) + MASKLESS_DARK_DROP)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    cap = MASKLESS_PIECE_SHARE * (x2 - x1) * (y2 - y1)
    return int(((areas >= MASKLESS_PIECE_PX) & (areas <= cap)).sum())


def _is_white_bubble_display(image: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 < OVERVIEW_WHITE_BUBBLE_MIN_WIDTH_SHARE * w:
        return False
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bright = float((gray >= OVERVIEW_WHITE_BUBBLE_BRIGHT_L).mean())
    dark = float((gray <= OVERVIEW_WHITE_BUBBLE_DARK_L).mean())
    return bright >= OVERVIEW_WHITE_BUBBLE_MIN_SHARE and dark >= OVERVIEW_WHITE_BUBBLE_DARK_SHARE


def _restore_outline_glyphs(gray, letters, protected, labels, stats, candidates, core):
    """Accept small outlined glyphs when CTD, a text row and surrounding white paper agree."""
    if not np.any(letters):
        return
    heights = stats[np.unique(labels[letters]), cv2.CC_STAT_HEIGHT]
    if heights.size == 0:
        return
    cap = float(np.median(heights))
    if not np.isfinite(cap) or cap < 8:
        return
    left, top, right, bottom = core
    pad = round(cap)
    collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    margin = max(8, round(.26 * cap))
    for cid in candidates:
        x, y, w, h, _ = (int(v) for v in stats[cid])
        if not (.48 * cap <= h <= 1.25 * cap and 3 <= w <= .9 * cap
                and left + 6 <= x and x + w <= right - 6 and top + 6 <= y and y + h <= bottom - 6):
            continue
        row = letters[y:y + h, max(0, x - pad):min(gray.shape[1], x + w + pad)]
        if np.mean(row.any(axis=1)) < .55:
            continue
        bounds = np.s_[max(0, y - margin):y + h + margin, max(0, x - margin):x + w + margin]
        comp = labels[bounds] == cid
        values = gray[bounds]
        _, faint = cv2.connectedComponents(((values < 228) & ~letters[bounds]).astype(np.uint8))
        faint_ids = np.unique(faint[comp])
        faint_ids = faint_ids[faint_ids > 0]
        if faint_ids.size == 0:
            continue
        outline = np.isin(faint, faint_ids)
        if outline[0].any() or outline[-1].any() or outline[:, 0].any() or outline[:, -1].any():
            continue
        paper = (cv2.dilate(outline.astype(np.uint8), collar) > 0) & ~outline & ~letters[bounds]
        if np.count_nonzero(paper) < 20 or np.mean(values[paper] >= 228) < .85:
            continue
        letters[bounds] |= comp
        protected[bounds] &= ~comp


def _white_bubble_display_mask(
    image: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Build a border-protected glyph mask for oversized bold brush text inside white spiky bubbles.

    Separates interior bold letter components from thin spiky bubble borders and adjacent panel art
    so jagged speech-bubble outlines and neighboring panel artwork stay intact.
    """
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = box
    pad = 40
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
    crop = image[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    if ch < 32 or cw < 32 or crop.ndim != 3:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Require a predominantly bright outer page margin so large bubbles inside dark/flaming
    # panels fall back to CTD letter_mask instead of losing edge words to dark panel bleed.
    border_px = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float((border_px >= 195).mean()) < 0.65:
        return None
    prob = probability(crop)

    dark = (gray < 140).astype(np.uint8)
    # Morphologically close narrow white letter-outline gaps so outer page margin never leaks inside.
    wall = cv2.morphologyEx(
        (gray < 185).astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    free = (wall == 0).astype(np.uint8)
    _, flabels = cv2.connectedComponents(free, connectivity=4)
    edge_ids = set(
        np.unique(
            np.concatenate([flabels[0, :], flabels[-1, :], flabels[:, 0], flabels[:, -1]])
        ).tolist()
    )
    edge_ids.discard(0)
    outer_margin = np.zeros((ch, cw), bool)
    for eid in edge_ids:
        region = flabels == eid
        if region.sum() >= 0.015 * ch * cw:
            outer_margin |= region
    if not outer_margin.any():
        return None
    near_outer = cv2.dilate(
        outer_margin.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
    ) > 0

    n_c, clabels, cstats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    letter_mask_local = np.zeros((ch, cw), bool)
    protect_local = np.zeros((ch, cw), bool)
    unassigned: list[tuple[int, int]] = []
    outline_candidates = []

    for cid in range(1, n_c):
        cx, cy, bw, bh, area = (int(v) for v in cstats[cid])
        if area < 6:
            continue
        roi = np.s_[cy:cy + bh, cx:cx + bw]
        comp_roi = clabels[roi] == cid
        touches_edge = (cx <= 1) or (cy <= 1) or (cx + bw >= cw - 1) or (cy + bh >= ch - 1)
        ctd_mean = float(prob[roi][comp_roi].mean())
        ctd_high = float((prob[roi][comp_roi] >= 0.45).mean())
        outer_touch = float((comp_roi & near_outer[roi]).sum()) / max(1, area)
        fill = area / max(1.0, bw * bh)

        if touches_edge and area > 2000:
            protect_local[roi] |= comp_roi
            continue
        if (
            fill < 0.28
            and (area >= 400 or max(bw, bh) >= 60 or (ctd_high < 0.10 and ctd_mean < 0.14))
            and (outer_touch >= 0.40 or (outer_touch >= 0.22 and ctd_high < 0.70))
        ):
            protect_local[roi] |= comp_roi
            if ctd_high >= .70:
                outline_candidates.append(cid)
            continue
        in_core = (
            cx + bw > (x1 - cx1) + 4
            and cx < (x2 - cx1) - 4
            and cy + bh > (y1 - cy1) + 4
            and cy < (y2 - cy1) - 4
        )
        if not in_core:
            protect_local[roi] |= comp_roi
            continue
        if ctd_high >= 0.10 or (ctd_mean >= 0.14 and area >= 40):
            letter_mask_local[roi] |= comp_roi
        elif outer_touch >= 0.25 and fill < 0.28:
            protect_local[roi] |= comp_roi
        else:
            unassigned.append((cid, area))

    if not letter_mask_local.any() or not protect_local.any():
        return None

    near_core_letters = cv2.dilate(
        letter_mask_local.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)),
    ) > 0
    for cid, area in unassigned:
        cx, cy, bw, bh, _ = (int(v) for v in cstats[cid])
        roi = np.s_[cy:cy + bh, cx:cx + bw]
        comp_roi = clabels[roi] == cid
        if area < 4000 and (comp_roi & near_core_letters[roi]).any():
            letter_mask_local[roi] |= comp_roi
    if outline_candidates:
        _restore_outline_glyphs(gray, letter_mask_local, protect_local, clabels, cstats,
                                outline_candidates, (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1))

    protect_wall = cv2.dilate(
        protect_local.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    ) > 0
    # Keep the erase authority close to the glyphs.  A wide halo here used to
    # absorb the faint texture and parts of the outline of a large white
    # speech bubble, which then made the whole interior look airbrushed.
    near_letters = cv2.dilate(
        letter_mask_local.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
    ) > 0
    chroma = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    letter_halo = near_letters & ((gray < 248) | (chroma > 5)) & ~protect_wall
    final_local = (
        cv2.dilate(
            (letter_mask_local | letter_halo).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        > 0
    ) & ~protect_wall
    if not final_local.any():
        return None
    return (cx1, cy1, cx2, cy2), final_local.astype(np.uint8) * 255, letter_mask_local


def _resolve_aux_model_path(model_path) -> Path | None:
    override = os.getenv(AUX_MODEL_ENV, "").strip()
    if override.lower() in {"0", "false", "no", "off", "none"}:
        return None
    base = Path(str(model_path))
    if override:
        candidate = Path(override) if Path(override).is_absolute() else base.parent / override
        return candidate if candidate.is_file() else None
    if base.name == AUX_MODEL_NAME:
        return None
    sibling = base.parent / AUX_MODEL_NAME
    return sibling if sibling.is_file() else None


def _has_letter_piece(image: np.ndarray, box: tuple[int, int, int, int], *, allow_wide: bool = False) -> bool:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(ink) > ink.size / 2:
        ink = 255 - ink
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    img_h, img_w = image.shape[:2]
    height, width = ink.shape[:2]
    at_left, at_top = x1 <= 0, y1 <= 0
    at_right, at_bottom = x2 >= img_w, y2 >= img_h
    for x, y, w, h, area in stats[1:]:
        if (
            area >= 12
            and h >= 5
            and (allow_wide or w <= 3 * h)
            and (at_left or x > 0)
            and (at_top or y > 0)
            and (at_right or x + w < width)
            and (at_bottom or y + h < height)
        ):
            return True
    return False


def _stretch(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)


def _mask_coverage(shape: tuple[int, int], boxes: list[BubbleBox]) -> np.ndarray:
    cov = np.zeros(shape, bool)
    for box in boxes:
        if box.mask is not None:
            cov[box.y1:box.y2, box.x1:box.x2] |= box.mask > 0
        elif getattr(box, "letters", None) is not None:
            cov[box.y1:box.y2, box.x1:box.x2] |= box.letters
    return cov


def _word_blobs(
    binary: np.ndarray,
    *,
    max_h: int = 64,
    max_w: int = 280,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    dil = cv2.dilate(binary.astype(np.uint8), np.ones((5, 17), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dil, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if 10 <= h <= max_h and 15 <= w <= max_w and area >= 60:
            out.append(((x, y, x + w, y + h), binary[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == i)))
    return out


def _has_strong_aux_letter_evidence(letters: np.ndarray | None, mask_size: int) -> bool:
    """Require genuine multi-glyph or dense CTD letter seeds on low-confidence aux detections."""
    if letters is None or not np.any(letters) or mask_size <= 0:
        return False
    letter_px = int(np.count_nonzero(letters))
    if letter_px < 48 or letter_px / float(mask_size) < 0.08:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(letters.astype(np.uint8), connectivity=8)
    valid = [row for row in stats[1:] if int(row[cv2.CC_STAT_AREA]) >= 6]
    if len(valid) >= 3 and letter_px >= 120:
        return True
    if len(valid) >= 2 and letter_px >= 64 and letter_px / float(mask_size) >= 0.12:
        return True
    if letter_px >= 2500:
        return True
    return False


def _passes_anti_junk(box: BubbleBox, image: np.ndarray | None = None) -> bool:
    """Reject artwork FPs (tiny specks, solid blobs, low-conf rescued noise, door-stud strips)."""
    score = float(box.confidence)
    letters = getattr(box, "letters", None)
    if letters is None or not np.any(letters):
        return True
    arr = np.asarray(letters, dtype=bool)
    ys, xs = np.nonzero(arr)
    lpx = int(xs.size)
    if lpx == 0:
        return False

    lbw = int(xs.max() - xs.min()) + 1
    lbh = int(ys.max() - ys.min()) + 1
    l_area = max(1, lbw * lbh)
    fill_tight = lpx / float(l_area)

    n, _, stats, _ = cv2.connectedComponentsWithStats(arr.astype(np.uint8), connectivity=8)
    valid_stats = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= 6]
    ncc = len(valid_stats)

    # 3. Tiny single-component speckle inside empty space (keep non-solid single-glyph bubbles on flat white paper).
    if max(lbw, lbh) <= 44 and min(lbw, lbh) <= 34 and ncc <= 1 and lpx < 460 and score < 0.62:
        white_bubble_glyph = False
        if score >= 0.28 and fill_tight < 0.72 and max(lbw, lbh) >= 14 and lpx >= 24 and image is not None:
            crop = image[max(0, box.y1):max(1, box.y2), max(0, box.x1):max(1, box.x2)]
            if crop.size and crop.shape[:2] == arr.shape:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                bg_px = gray[~arr]
                if bg_px.size >= 16 and float(np.median(bg_px)) >= 225.0 and float(np.std(bg_px)) <= 12.0:
                    white_bubble_glyph = True
        if not white_bubble_glyph:
            return False

    # 4. Large solid filled artwork blob (non-hollow shape like a fist/face misread at low score).
    if score < 0.45 and fill_tight > 0.56 and ncc >= 1 and min(lbw, lbh) >= 64 and max(lbw, lbh) <= 2.2 * min(lbw, lbh):
        ws = valid_stats[:, cv2.CC_STAT_WIDTH]
        hs = valid_stats[:, cv2.CC_STAT_HEIGHT]
        areas = valid_stats[:, cv2.CC_STAT_AREA]
        if float(np.median(areas / np.maximum(1.0, ws * hs))) >= 0.80:
            return False

    # 5. Ultra-low-confidence rescued noise (e.g. stray finger/shading lines at conf < 0.13).
    if getattr(box, "mask_source", "") == LOCAL_INK_MASK and score < 0.13 and lpx < 1000:
        return False

    # 6. Low-confidence horizontal strip of repeating solid round/square ornaments (door studs).
    if score < 0.52 and lbw > 3.2 * lbh and lbh <= 75 and ncc >= 6:
        ws = valid_stats[:, cv2.CC_STAT_WIDTH]
        hs = valid_stats[:, cv2.CC_STAT_HEIGHT]
        areas = valid_stats[:, cv2.CC_STAT_AREA]
        med_aspect = float(np.median(np.maximum(ws, hs) / np.maximum(1.0, np.minimum(ws, hs))))
        med_cfill = float(np.median(areas / np.maximum(1.0, ws * hs)))
        if med_aspect <= 1.35 and med_cfill >= 0.65 and fill_tight < 0.28:
            # Same white-paper ellipsis guard
            is_white_ellipsis = False
            if image is not None and float(np.median(hs)) <= 14.0:
                crop = image[max(0, box.y1):max(1, box.y2), max(0, box.x1):max(1, box.x2)]
                if crop.size and crop.shape[:2] == arr.shape:
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    bg_px = gray[~arr]
                    if bg_px.size >= 16 and float(np.median(bg_px)) >= 225.0 and float(np.std(bg_px)) <= 12.0:
                        is_white_ellipsis = True
            if not is_white_ellipsis:
                return False

    return True


def _passes_glyph_plausibility(
    image_shape: tuple[int, int],
    rect: tuple[int, int, int, int],
    mask: np.ndarray,
    letters: np.ndarray | None,
    score: float,
    *,
    is_aux: bool = False,
) -> bool:
    """Reject full-panel artwork FPs and boxes with no glyph evidence."""
    del mask, is_aux
    img_h, img_w = image_shape[:2]
    img_area = max(1, img_h * img_w)
    rw = max(1, rect[2] - rect[0])
    rh = max(1, rect[3] - rect[1])
    box_area = rw * rh
    if box_area > DETECTOR_MAX_BOX_AREA_RATIO * img_area and score < 0.75:
        return False
    if letters is None or not np.any(letters):
        return False
    return True


def _chromatic_contrast_probe(crop: np.ndarray) -> np.ndarray | None:
    """Convert isoluminant colored text into dark-on-white BGR using border-relative Lab chroma."""
    if crop.ndim != 3 or crop.shape[2] < 3 or min(crop.shape[:2]) < 12:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[..., 1:3]
    chroma = np.hypot(ab[..., 0] - 128.0, ab[..., 1] - 128.0)
    if float(chroma.mean()) <= 18.0:
        return None
    h, w = crop.shape[:2]
    band = max(2, min(8, min(h, w) // 8))
    border_ab = np.concatenate([
        ab[:band].reshape(-1, 2),
        ab[-band:].reshape(-1, 2),
        ab[:, :band].reshape(-1, 2),
        ab[:, -band:].reshape(-1, 2),
    ])
    bg_ab = np.median(border_ab, axis=0)
    dist = np.linalg.norm(ab - bg_ab, axis=-1)
    if float(np.percentile(dist, 96)) < 16.0:
        return None
    inv_gray = np.clip(255.0 - dist * 4.5, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(inv_gray, cv2.COLOR_GRAY2BGR)


def _enhanced_letter_mask(
    image: np.ndarray,
    core: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Retry CTD letter segmentation on locally contrast-enhanced, inverted, or chroma crops."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = core
    pad = max(64, int(0.45 * max(x2 - x1, y2 - y1)))
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    if crop.size == 0 or min(crop.shape[:2]) < 8 or crop.ndim != 3:
        return None
    local_core = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)
    variants = [_stretch(crop)]
    gray = cv2.cvtColor(crop[local_core[1]:local_core[3], local_core[0]:local_core[2]], cv2.COLOR_BGR2GRAY)
    if gray.size and float(np.median(gray)) < 155.0:
        variants.append(255 - crop)
    chroma_probe = _chromatic_contrast_probe(crop)
    if chroma_probe is not None:
        variants.append(chroma_probe)
    for variant in variants:
        (lx1, ly1, lx2, ly2), mask, letters = letter_mask(variant, local_core, with_letters=True)
        if not mask.size or fills_rectangle(mask):
            continue
        if np.count_nonzero(mask) / mask.size < MASKLESS_MIN_COVERAGE:
            continue
        if letters is None or np.count_nonzero(letters) < 16:
            continue
        rect = (px1 + lx1, py1 + ly1, px1 + lx2, py1 + ly2)
        if _has_letter_piece(image, rect) or np.count_nonzero(letters) >= 48:
            return rect, mask, letters
    return None


def _clamp_to_core(box: BubbleBox, core: tuple[int, int, int, int]) -> BubbleBox:
    """Clamp runaway CTD mask bloat to YOLO core while preserving connected letters crossing core edges."""
    from dataclasses import replace

    cx1, cy1, cx2, cy2 = core
    cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
    h, w = box.y2 - box.y1, box.x2 - box.x1
    if h <= 0 or w <= 0:
        return box

    max_relief = min(64, max(12, int(0.32 * min(cw, ch))))
    halo = 6
    tx1, ty1, tx2, ty2 = cx1 - halo, cy1 - halo, cx2 + halo, cy2 + halo

    letters = getattr(box, "letters", None)
    if letters is not None:
        arr = np.asarray(letters, dtype=bool)
        if arr.shape == (h, w) and arr.any():
            c_r0, c_r1 = max(0, cy1 - box.y1), min(h, cy2 - box.y1)
            c_c0, c_c1 = max(0, cx1 - box.x1), min(w, cx2 - box.x1)
            if c_r1 > c_r0 and c_c1 > c_c0:
                _, labels = cv2.connectedComponents(arr.astype(np.uint8), connectivity=8)
                inside_ids = np.unique(labels[c_r0:c_r1, c_c0:c_c1])
                inside_ids = inside_ids[inside_ids > 0]
                if len(inside_ids):
                    core_connected = np.isin(labels, inside_ids)
                    ys, xs = np.nonzero(core_connected)
                    lx1 = box.x1 + int(xs.min()) - halo
                    ly1 = box.y1 + int(ys.min()) - halo
                    lx2 = box.x1 + int(xs.max()) + 1 + halo
                    ly2 = box.y1 + int(ys.max()) + 1 + halo
                    tx1 = min(tx1, max(cx1 - max_relief, lx1))
                    ty1 = min(ty1, max(cy1 - max_relief, ly1))
                    tx2 = max(tx2, min(cx2 + max_relief, lx2))
                    ty2 = max(ty2, min(cy2 + max_relief, ly2))

    x1, y1 = max(box.x1, tx1), max(box.y1, ty1)
    x2, y2 = min(box.x2, tx2), min(box.y2, ty2)
    if x2 <= x1 or y2 <= y1:
        return box
    if (x1, y1, x2, y2) == (box.x1, box.y1, box.x2, box.y2):
        return box
    ox1, oy1 = x1 - box.x1, y1 - box.y1
    ox2, oy2 = x2 - box.x1, y2 - box.y1
    sliced_mask = (
        np.ascontiguousarray(box.mask[oy1:oy2, ox1:ox2])
        if box.mask is not None and box.mask.shape == (h, w)
        else box.mask
    )
    sliced_letters = (
        np.ascontiguousarray(np.asarray(box.letters)[oy1:oy2, ox1:ox2])
        if box.letters is not None and np.asarray(box.letters).shape == (h, w)
        else box.letters
    )
    return replace(
        box,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        mask=sliced_mask,
        letters=sliced_letters,
        core=_clip_core(box.core, (x1, y1, x2, y2)),
    )


BRAILLE_UI_MIN_CHROMA = 95.0
BRAILLE_UI_MIN_VALUE = 85.0
BRAILLE_UI_MIN_REGION_AREA = 10_000
BRAILLE_UI_MIN_SHARE = 0.025
BRAILLE_UI_CONF = 0.36


def _opponent_braille_crop(crop: np.ndarray) -> tuple[np.ndarray, float]:
    """Project colored/glowing text onto the inverted locally-weakest BGR channel (black ink on white).
    Returns (braille_bgr, median_bg_chroma).
    """
    h, w = crop.shape[:2]
    dw, dh = max(8, w // 8), max(8, h // 8)
    small = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg_small = cv2.GaussianBlur(small, (11, 11), 0)
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg_chroma = bg_full.max(axis=2) - bg_full.min(axis=2)
    med_chroma = float(np.median(bg_chroma))
    min_idx = np.argmin(bg_full, axis=2)
    weakest = np.where(
        min_idx == 0, crop[:, :, 0],
        np.where(min_idx == 1, crop[:, :, 1], crop[:, :, 2]),
    )
    inv = (255 - weakest).astype(np.uint8)
    return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR), med_chroma


def _build_ui_braille_canvas(image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a blindfolded Braille canvas: pure black (0,0,0) outside smooth high-chroma UI panels,
    and Opponent-Channel inverted ink (255 - weakest_bg_ch) inside those panels.
    Returns (canvas_bgr, ui_mask_bool) or None if no substantial colored UI panels exist.
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    if min(h, w) < 64:
        return None

    dw, dh = max(16, w // 8), max(16, h // 8)
    small = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg_small = cv2.GaussianBlur(small, (11, 11), 0)
    bg_max_s = bg_small.max(axis=2)
    bg_min_s = bg_small.min(axis=2)
    bg_chroma_s = bg_max_s - bg_min_s
    # Fast early exit on B&W / neutral / low-chroma pages (< 1ms!)
    raw_small = (bg_chroma_s >= BRAILLE_UI_MIN_CHROMA) & (bg_max_s >= BRAILLE_UI_MIN_VALUE)
    if float(raw_small.mean()) < 0.015:
        return None

    # Keep only coherent large colored panels (rejects tiny chaotic fire sparks or scattered highlights)
    raw_u8 = cv2.dilate(raw_small.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    scale_area = max(1.0, (w / float(dw)) * (h / float(dh)))
    min_small_area = max(40, int(BRAILLE_UI_MIN_REGION_AREA / scale_area))
    keep_small = np.zeros_like(raw_u8)
    for k in range(1, n_cc):
        if int(stats[k, cv2.CC_STAT_AREA]) >= min_small_area:
            keep_small[labels == k] = 1
    if float(keep_small.mean()) < BRAILLE_UI_MIN_SHARE:
        return None

    ui_mask = cv2.resize(keep_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    min_idx = np.argmin(bg_full, axis=2)
    weakest = np.where(
        min_idx == 0, image[:, :, 0],
        np.where(min_idx == 1, image[:, :, 1], image[:, :, 2]),
    )
    inv = (255 - weakest).astype(np.uint8)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[ui_mask, 0] = inv[ui_mask]
    canvas[ui_mask, 1] = inv[ui_mask]
    canvas[ui_mask, 2] = inv[ui_mask]
    return canvas, ui_mask


def _opponent_letter_mask(
    image: np.ndarray,
    core: tuple[int, int, int, int],
    *,
    try_rotated: bool = False,
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Run CTD letter_mask (and optional +/-90 deg probe) on an Opponent-Channel Braille crop."""
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = core
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    pad = max(64, int(0.5 * max(bw, bh)))
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    if crop.size == 0 or min(crop.shape[:2]) < 16:
        return None
    local_core = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)
    core_crop = crop[local_core[1]:local_core[3], local_core[0]:local_core[2]]
    if core_crop.size == 0:
        return None
    _, core_chroma = _opponent_braille_crop(core_crop)
    if core_chroma < 65.0:
        return None
    braille_crop, _ = _opponent_braille_crop(crop)
    best_px = 0
    best_res: tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None = None

    (lx1, ly1, lx2, ly2), mask, letters = letter_mask(braille_crop, local_core, with_letters=True)
    if mask.size and letters is not None and not fills_rectangle(mask):
        lpx = int(np.count_nonzero(letters))
        if lpx > best_px:
            best_px = lpx
            best_res = ((px1 + lx1, py1 + ly1, px1 + lx2, py1 + ly2), mask, letters)

    if try_rotated or bh > bw * 1.05:
        rot = _rotated_letter_mask(braille_crop, local_core)
        if rot is not None:
            (rx1, ry1, rx2, ry2), rmask, rletters = rot
            if rmask.size and not fills_rectangle(rmask):
                rpx = int(np.count_nonzero(rletters))
                if rpx > best_px:
                    best_px = rpx
                    best_res = ((px1 + rx1, py1 + ry1, px1 + rx2, py1 + ry2), rmask, rletters)

    if best_res is None or best_px < 100:
        return None
    return best_res


def _rotated_letter_mask(
    image: np.ndarray,
    core: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Probe CTD letter_mask at +/-90 deg for tall/rotated text boxes where upright CTD is blind."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = core
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    pad = max(64, int(0.5 * max(bw, bh)))
    px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
    px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = image[py1:py2, px1:px2]
    ch, cw = crop.shape[:2]
    if ch < 16 or cw < 16:
        return None
    lx1, ly1, lx2, ly2 = x1 - px1, y1 - py1, x2 - px1, y2 - py1

    best_px = 0
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    rotations = (
        (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE, (ly1, cw - lx2, ly2, cw - lx1)),
        (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, (ch - ly2, lx1, ch - ly1, lx2)),
    )
    for fwd, inv, rcore in rotations:
        if rcore[2] <= rcore[0] or rcore[3] <= rcore[1]:
            continue
        rot_img = cv2.rotate(crop, fwd)
        rrect, rmask, rletters = letter_mask(rot_img, rcore, with_letters=True)
        if not rmask.size or rletters is None or not rletters.any():
            continue
        rh, rw = rot_img.shape[:2]
        full_m = np.zeros((rh, rw), dtype=np.uint8)
        full_l = np.zeros((rh, rw), dtype=np.uint8)
        rx1, ry1, rx2, ry2 = rrect
        full_m[ry1:ry2, rx1:rx2] = (rmask > 0).astype(np.uint8) * 255
        full_l[ry1:ry2, rx1:rx2] = (rletters > 0).astype(np.uint8) * 255
        back_m = cv2.rotate(full_m, inv)
        back_l = cv2.rotate(full_l, inv)
        core_px = int(np.count_nonzero(back_l[ly1:ly2, lx1:lx2]))
        if core_px > best_px:
            best_px = core_px
            best_pair = (back_m, back_l)
            if best_px >= max(160, int(0.18 * bw * bh)):
                break

    # Diagonal (+/-45 deg) fallback for slanted SFX/text when +/-90 deg still misses.
    if (best_pair is None or best_px < 120) and 0.55 <= bh / max(1.0, float(bw)) <= 1.85 and min(bw, bh) >= 36:
        cx_c, cy_c = cw * 0.5, ch * 0.5
        for deg in (-45.0, 45.0):
            mat = cv2.getRotationMatrix2D((cx_c, cy_c), deg, 1.0)
            inv_mat = cv2.getRotationMatrix2D((cx_c, cy_c), -deg, 1.0)
            rot_img = cv2.warpAffine(crop, mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            corners = np.array([[lx1, ly1, 1.0], [lx2, ly1, 1.0], [lx2, ly2, 1.0], [lx1, ly2, 1.0]], dtype=np.float32)
            rc = (mat @ corners.T).T
            rcx1 = max(0, int(np.floor(rc[:, 0].min())))
            rcy1 = max(0, int(np.floor(rc[:, 1].min())))
            rcx2 = min(cw, int(np.ceil(rc[:, 0].max())))
            rcy2 = min(ch, int(np.ceil(rc[:, 1].max())))
            if rcx2 - rcx1 < 12 or rcy2 - rcy1 < 12:
                continue
            rrect, rmask, rletters = letter_mask(rot_img, (rcx1, rcy1, rcx2, rcy2), with_letters=True)
            if not rmask.size or rletters is None or not rletters.any():
                continue
            full_m = np.zeros((ch, cw), dtype=np.uint8)
            full_l = np.zeros((ch, cw), dtype=np.uint8)
            rx1, ry1, rx2, ry2 = rrect
            full_m[ry1:ry2, rx1:rx2] = (rmask > 0).astype(np.uint8) * 255
            full_l[ry1:ry2, rx1:rx2] = (rletters > 0).astype(np.uint8) * 255
            back_m = cv2.warpAffine(full_m, inv_mat, (cw, ch), flags=cv2.INTER_NEAREST)
            back_l = cv2.warpAffine(full_l, inv_mat, (cw, ch), flags=cv2.INTER_NEAREST)
            core_px = int(np.count_nonzero(back_l[ly1:ly2, lx1:lx2]))
            if core_px > best_px:
                best_px = core_px
                best_pair = (back_m, back_l)
                if best_px >= max(160, int(0.18 * bw * bh)):
                    break

    if best_pair is None or best_px < 120:
        return None
    out_m, out_l = best_pair
    # Clip cleanly to core padded by 48px (matching standard letter_mask context).
    mpad = 48
    mx1, my1 = max(0, lx1 - mpad), max(0, ly1 - mpad)
    mx2, my2 = min(cw, lx2 + mpad), min(ch, ly2 + mpad)
    return (px1 + mx1, py1 + my1, px1 + mx2, py1 + my2), out_m[my1:my2, mx1:mx2], out_l[my1:my2, mx1:mx2]


def _welded_words(image: np.ndarray, box: tuple[int, int, int, int]) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bg = cv2.medianBlur(gray, 51)
    ink = ((bg.astype(int) - gray.astype(int)) > MASKLESS_DARK_DROP).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    out = []
    for i in range(1, len(stats)):
        x, y, w, h, area = (int(v) for v in stats[i])
        fill = area / max(1, w * h)
        if (
            RESCUE_WORD_MAX_W >= w >= 20
            and RESCUE_WORD_MAX_H >= h >= 12
            and w >= RESCUE_WORD_MIN_ASPECT * h
            and area >= RESCUE_WORD_MIN_AREA
            and fill >= RESCUE_WORD_MIN_FILL
        ):
            out.append(((x1 + x, y1 + y, x1 + x + w, y1 + y + h), labels[y:y + h, x:x + w] == i))
    return out


def _union_coherent(image: np.ndarray, boxes: list[tuple[int, int, int, int, float]]) -> list[tuple[int, int, int, int, float]]:
    groups = []
    for x1, y1, x2, y2, score in boxes:
        rect = (x1, y1, x2, y2)
        (gx1, gy1, gx2, gy2), _grown, letters = letter_mask(image, rect, with_letters=True)
        probe = _text_box(gx1, gy1, gx2, gy2, score, None, "kiuyha", letters, core=rect)
        groups.append([[x1, y1, x2, y2, score], _letter_geometry(probe, rect)])
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if _overlaps(groups[i][0], groups[j][0]) and (
                        _letters_coherent(groups[i][1], groups[j][1], image=image)
                        or _same_detection(groups[i][0], groups[j][0])
                        or (groups[i][1] is None and groups[j][1] is None
                            and _unlettered_duplicate(groups[i][0], groups[j][0]))):
                    a, b = groups[i], groups[j]
                    a[0] = [min(a[0][0], b[0][0]), min(a[0][1], b[0][1]),
                            max(a[0][2], b[0][2]), max(a[0][3], b[0][3]), max(a[0][4], b[0][4])]
                    a[1] = _merge_geometry(a[1], b[1])
                    del groups[j]
                    changed = True
                    break
            if changed:
                break
    return [(int(a), int(b), int(c), int(d), float(e)) for a, b, c, d, e in (g[0] for g in groups)]


def _box_foreground_bool(box: BubbleBox) -> np.ndarray | None:
    shape = (max(0, box.y2 - box.y1), max(0, box.x2 - box.x1))
    if shape[0] <= 0 or shape[1] <= 0:
        return None
    letters = getattr(box, "letters", None)
    if letters is not None and np.asarray(letters).shape == shape:
        return np.asarray(letters, dtype=bool)
    mask = getattr(box, "mask", None)
    if mask is not None and np.asarray(mask).shape == shape:
        return np.asarray(mask) > 127
    return None


def _overlap_is_separate_bubble(kept_box: BubbleBox, cand_box: BubbleBox, *, iou: float, ix1: int, iy1: int, ix2: int, iy2: int) -> bool:
    from app.detector.boxes import bubble_masks_are_separate_lobes

    kept_bmask = getattr(kept_box, "bubble_mask", None)
    cand_bmask = getattr(cand_box, "bubble_mask", None)
    if bubble_masks_are_separate_lobes(kept_bmask, cand_bmask):
        return True
    if iou >= KIUYHA_F2_ALLNMS_IOU:
        return False
    # Low-IoU overlap_share triggers when a small neighbor sits inside the empty corner
    # of a much larger box's axis-aligned bbox; keep it when foreground ink is disjoint.
    kept_is_bubble = isinstance(kept_bmask, dict) and kept_bmask.get("kind") == "bubble"
    cand_is_bubble = isinstance(cand_bmask, dict) and cand_bmask.get("kind") == "bubble"
    if kept_is_bubble and not cand_is_bubble:
        return False
    kept_fg = _box_foreground_bool(kept_box)
    cand_fg = _box_foreground_bool(cand_box)
    if kept_fg is None or cand_fg is None:
        return False
    cand_total = int(np.count_nonzero(cand_fg))
    if cand_total < 12 or int(np.count_nonzero(kept_fg)) < 12:
        return False
    ks = kept_fg[iy1 - kept_box.y1:iy2 - kept_box.y1, ix1 - kept_box.x1:ix2 - kept_box.x1]
    cs = cand_fg[iy1 - cand_box.y1:iy2 - cand_box.y1, ix1 - cand_box.x1:ix2 - cand_box.x1]
    if ks.size == 0 or cs.size == 0 or ks.shape != cs.shape:
        return False
    ks_dilated = cv2.dilate(ks.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    fg_overlap = float(np.count_nonzero(cs & ks_dilated)) / float(cand_total)
    return fg_overlap < 0.15


def _cross_group_nms(boxes: list[BubbleBox]) -> list[BubbleBox]:
    """F2 cross-group NMS over every S4 box (allnms35xov).

    One suppression layer replaces the dedupe/join/final-NMS trio for
    body-native output: boxes are visited by descending confidence and a box
    dies when it overlaps an already-kept box at IoU >= KIUYHA_F2_ALLNMS_IOU
    or shares >= KIUYHA_F2_ALLNMS_OVERLAP_SHARE of the smaller box's area,
    unless separate bubble lobes or disjoint low-IoU ink confirm distinct boxes.
    """
    kept: list[BubbleBox] = []
    for box in sorted(boxes, key=lambda b: -float(b.confidence)):
        box_area = max(1, (box.x2 - box.x1) * (box.y2 - box.y1))
        kill = False
        for other in kept:
            ix1 = max(box.x1, other.x1)
            iy1 = max(box.y1, other.y1)
            ix2 = min(box.x2, other.x2)
            iy2 = min(box.y2, other.y2)
            inter_w = max(0, ix2 - ix1)
            inter_h = max(0, iy2 - iy1)
            inter = inter_w * inter_h
            if inter <= 0:
                continue
            other_area = max(1, (other.x2 - other.x1) * (other.y2 - other.y1))
            iou = inter / max(1, box_area + other_area - inter)
            overlap_hit = (
                iou >= KIUYHA_F2_ALLNMS_IOU
                or inter >= KIUYHA_F2_ALLNMS_OVERLAP_SHARE * min(box_area, other_area)
            )
            if overlap_hit and not _overlap_is_separate_bubble(
                other, box, iou=iou, ix1=ix1, iy1=iy1, ix2=ix2, iy2=iy2
            ):
                kill = True
                break
        if not kill:
            kept.append(box)
    return kept


def _core_letter_span(
    letters: np.ndarray | None,
    rect: tuple[int, int, int, int],
    core: tuple[int, int, int, int],
) -> tuple[float, float, float]:
    """Return (core_cov, span_w_ratio, span_h_ratio) of ``letters`` inside ``core``."""
    cx1, cy1, cx2, cy2 = core
    bw, bh = max(1, cx2 - cx1), max(1, cy2 - cy1)
    if letters is None or not getattr(letters, "size", 0):
        return 0.0, 0.0, 0.0
    rx1, ry1, rx2, ry2 = rect
    lh, lw = letters.shape[:2]
    if lw <= 0 or lh <= 0:
        return 0.0, 0.0, 0.0
    ix1, iy1 = max(rx1, cx1), max(ry1, cy1)
    ix2, iy2 = min(rx2, cx2, rx1 + lw), min(ry2, cy2, ry1 + lh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0, 0.0
    sub = letters[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1] > 0
    ys, xs = np.nonzero(sub)
    if not len(xs):
        return 0.0, 0.0, 0.0
    core_cov = float(len(xs)) / float(bw * bh)
    span_w = float(int(xs.max()) - int(xs.min()) + 1) / float(bw)
    span_h = float(int(ys.max()) - int(ys.min()) + 1) / float(bh)
    return core_cov, span_w, span_h


def _is_fragment_letters_mask(
    letters: np.ndarray | None,
    rect: tuple[int, int, int, int],
    core: tuple[int, int, int, int],
) -> bool:
    """True when CTD only caught a small corner fragment of a mid/large box."""
    bw, bh = core[2] - core[0], core[3] - core[1]
    if min(bw, bh) < 40:
        return False
    core_cov, span_w, span_h = _core_letter_span(letters, rect, core)
    if core_cov <= 0.0:
        return True
    return core_cov < 0.05 and (span_w < 0.45 or span_h < 0.45)


def _is_severe_sfx_fragment(
    image: np.ndarray,
    core: tuple[int, int, int, int],
    rect: tuple[int, int, int, int],
    mask: np.ndarray,
    letters: np.ndarray | None,
) -> bool:
    """True when after all mask rescues a large box still has only a tiny corner
    fragment while strong unmasked glyph strokes remain across the core box.

    Deferring here stops LaMa from smearing one corner of a drawn SFX on art
    and leaving source glyphs behind for render-time symptom guards.
    """
    cx1, cy1, cx2, cy2 = core
    bw, bh = cx2 - cx1, cy2 - cy1
    if bw < 80 or bh < 80:
        return False
    core_cov, span_w, span_h = _core_letter_span(letters, rect, core)
    if core_cov >= 0.03 or not (span_w < 0.35 and span_h < 0.35):
        return False
    h_im, w_im = image.shape[:2]
    kx1, ky1 = max(0, cx1), max(0, cy1)
    kx2, ky2 = min(w_im, cx2), min(h_im, cy2)
    if kx2 - kx1 < 40 or ky2 - ky1 < 40:
        return False
    crop = image[ky1:ky2, kx1:kx2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    edges = cv2.Canny(gray, 70, 170) > 0
    # Subtract the already-masked region from edge evidence.
    rx1, ry1, rx2, ry2 = rect
    mh, mw = mask.shape[:2]
    covered = np.zeros(gray.shape, dtype=bool)
    ix1, iy1 = max(kx1, rx1), max(ky1, ry1)
    ix2, iy2 = min(kx2, rx2, rx1 + mw), min(ky2, ry2, ry1 + mh)
    if ix2 > ix1 and iy2 > iy1:
        covered[iy1 - ky1:iy2 - ky1, ix1 - kx1:ix2 - kx1] = (
            mask[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1] > 0
        )
    unmasked_edges = edges & ~covered
    edge_ratio = float(np.count_nonzero(unmasked_edges)) / float(max(1, gray.size))
    if edge_ratio < 0.04:
        return False
    # Require unmasked edges to span across the box (drawn lettering, not one thin border).
    ey, ex = np.nonzero(unmasked_edges)
    if not len(ex):
        return False
    e_span_w = float(int(ex.max()) - int(ex.min()) + 1) / float(max(1, gray.shape[1]))
    e_span_h = float(int(ey.max()) - int(ey.min()) + 1) / float(max(1, gray.shape[0]))
    return e_span_w >= 0.50 and e_span_h >= 0.50


class KiuyhaTextDetector:
    def __init__(
        self,
        model_path,
        conf_threshold: float = knob("detect.confidence"),
        session=None,
        aux_session=None,
        profile=None,
    ):
        self.profile = profile
        if session is not None:
            self.session = session
        else:
            self.session = make_session(model_path)
            if not getattr(profile, "allow_end2end_contract", False):
                validate_kiuyha_session(self.session)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        height, width = inp.shape[2], inp.shape[3]
        self.fixed = (int(height), int(width)) if isinstance(height, int) and isinstance(width, int) else None
        self.conf_threshold = float(conf_threshold)
        self._metrics = threading.local()
        self._low_cache = threading.local()
        self._medium_aux_cache = threading.local()
        self.source_model = Path(str(model_path)).name
        self._aux_lock = threading.Lock()
        self._aux_session_obj = None
        self._aux_session_loaded = False
        self._aux_path = None
        self._aux_input_name = None
        self._aux_fixed = None
        if aux_session is not None:
            self._attach_aux_session(aux_session)
            self._aux_session_loaded = True
        elif session is None:
            self._aux_path = _resolve_aux_model_path(model_path)
        else:
            self._aux_session_loaded = True
        aux_fallback_path = (
            self._aux_path if self._aux_path is not None else model_path
        )
        self._primary_fallback = SessionCpuFallback(
            model_path,
            "Kiuyha",
            rebuild_cpu=lambda: make_session(
                model_path, providers_override=["CPUExecutionProvider"]
            ),
            rebuild_preferred=lambda: make_session(model_path),
            set_session=self._set_primary_session,
        )
        self._aux_fallback = SessionCpuFallback(
            aux_fallback_path,
            "Kiuyha aux",
            rebuild_cpu=lambda: make_session(
                aux_fallback_path, providers_override=["CPUExecutionProvider"]
            ),
            rebuild_preferred=lambda: make_session(aux_fallback_path),
            set_session=self._set_aux_session,
        )

    def _set_primary_session(self, session) -> None:
        self.session = session

    def _set_aux_session(self, session) -> None:
        self._aux_session_obj = session
        self._aux_session_loaded = True

    @property
    def _aux_session(self):
        if not self._aux_session_loaded:
            with self._aux_lock:
                if not self._aux_session_loaded:
                    if self._aux_path is not None:
                        try:
                            loaded_aux = make_session(self._aux_path)
                            validate_kiuyha_session(loaded_aux)
                            self._attach_aux_session(loaded_aux)
                        except Exception:
                            self._aux_session_obj = None
                    self._aux_session_loaded = True
        return self._aux_session_obj

    @_aux_session.setter
    def _aux_session(self, value) -> None:
        self._aux_session_obj = value
        self._aux_session_loaded = True

    def _attach_aux_session(self, aux_session) -> None:
        aux_inp = aux_session.get_inputs()[0]
        ah, aw = aux_inp.shape[2], aux_inp.shape[3]
        if isinstance(ah, int) and isinstance(aw, int):
            self._aux_session_obj = aux_session
            self._aux_input_name = aux_inp.name
            self._aux_fixed = (int(ah), int(aw))

    def _run_raw_boxes(
        self,
        session,
        input_name: str,
        fixed: tuple[int, int] | None,
        image: np.ndarray,
        conf_threshold: float,
        *,
        fallback: SessionCpuFallback | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        in_h, in_w = fixed if fixed is not None else (
            int(math.ceil(h / STRIDE) * STRIDE),
            int(math.ceil(w / STRIDE) * STRIDE),
        )
        scale = min(in_w / w, in_h / h)
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        pad_x, pad_y = (in_w - rw) // 2, (in_h - rh) // 2
        canvas = np.full((in_h, in_w, 3), LETTERBOX_VALUE, np.uint8)
        resized = (
            image
            if (rw, rh) == (w, h)
            else cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        )
        canvas[pad_y:pad_y + rh, pad_x:pad_x + rw] = resized
        blob = _cn.blob_pack(canvas)
        if blob is None:
            blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        if fallback is None:
            output = session.run(None, {input_name: blob})[0]
        else:
            output = fallback.run(
                session, lambda active: active.run(None, {input_name: blob})[0]
            )
        rows = _rows(output, conf_threshold)
        boxes = []
        for x1, y1, x2, y2, score in rows:
            bx1 = int(max(0.0, (x1 - pad_x) / scale))
            by1 = int(max(0.0, (y1 - pad_y) / scale))
            bx2 = int(min(float(w), math.ceil((x2 - pad_x) / scale)))
            by2 = int(min(float(h), math.ceil((y2 - pad_y) / scale)))
            if bx2 > bx1 and by2 > by1:
                boxes.append((bx1, by1, bx2, by2, float(score)))
        return boxes

    def raw_boxes(self, image: np.ndarray, conf_threshold: float | None = None) -> list[tuple[int, int, int, int, float]]:
        return self._run_raw_boxes(
            self.session,
            self.input_name,
            self.fixed,
            image,
            self.conf_threshold if conf_threshold is None else conf_threshold,
            fallback=self._primary_fallback,
        )

    def _call_raw_boxes(
        self,
        image: np.ndarray,
        conf_threshold: float | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        if conf_threshold is None or "raw_boxes" in self.__dict__:
            return self.raw_boxes(image)
        return self.raw_boxes(image, conf_threshold)

    def halves_plan(self, height: int, width: int) -> tuple[float, list[tuple[int, int]]] | None:
        if self.fixed is None or self.fixed[0] != self.fixed[1]:
            return None
        size = self.fixed[0]
        scale = min(1.0, (size - COLUMN_GAP) / (2.0 * width))
        overlap = int(2 * size / scale) - height
        if overlap < HALVES_MIN_OVERLAP:
            overlap = min(height, HALVES_MIN_OVERLAP)
            scale = min(scale, 2.0 * size / (height + overlap))
        if scale < 1.2 * min(size / width, size / height):
            return None
        half = (height + min(overlap, height) + 1) // 2
        return scale, [(0, half), (height - half, height)]

    def _overview_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
        medium_out: set[tuple[int, int, int, int]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        if self._aux_session is None or self._aux_fixed is None:
            return []
        h, w = image.shape[:2]
        if max(h, w) < OVERVIEW_MEDIUM_MIN_LONG or min(h, w) < OVERVIEW_MEDIUM_MIN_SHORT:
            return []
        size_h, size_w = self._aux_fixed
        canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
        scaled = []
        max_h = max(32, size_h - OVERVIEW_PAD_Y)
        for target_w in OVERVIEW_WIDTHS:
            scale = min(1.0, target_w / w, max_h / h)
            sw = max(1, int(round(w * scale)))
            sh = max(1, int(round(h * scale)))
            scaled.append((sw, sh, scale))
        total_w = sum(d[0] for d in scaled) + OVERVIEW_GAP * max(0, len(scaled) - 1)
        x = max(OVERVIEW_GAP, (size_w - total_w) // 2)
        columns = []
        for sw, sh, scale in scaled:
            if x + sw > size_w:
                break
            oy = (size_h - sh) // 2
            canvas[oy:oy + sh, x:x + sw] = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
            columns.append((x, oy, sw, sh, scale))
            x += sw + OVERVIEW_GAP
        if not columns:
            return []
        raw = self._run_raw_boxes(
            self._aux_session,
            self._aux_input_name,
            self._aux_fixed,
            canvas,
            OVERVIEW_WHITE_BUBBLE_CONFIDENCE,
            fallback=self._aux_fallback,
        )
        candidates: list[tuple[int, int, int, int, float, bool]] = []
        for cx1, cy1, cx2, cy2, score in raw:
            centre = (cx1 + cx2) / 2
            col = next((c for c in columns if c[0] <= centre < c[0] + c[2]), None)
            if col is None:
                continue
            ox, oy, sw, sh, scale = col
            bx1 = int(max(0, cx1 - ox) / scale)
            bx2 = int(min(w, math.ceil(min(sw, cx2 - ox) / scale)))
            by1 = int(max(0, cy1 - oy) / scale)
            by2 = int(min(h, math.ceil(min(sh, cy2 - oy) / scale)))
            bw, bh = bx2 - bx1, by2 - by1
            if bw <= 0 or bh <= 0:
                continue
            rect = (bx1, by1, bx2, by2)
            is_large = max(bw, bh) >= OVERVIEW_MIN_LONG and min(bw, bh) >= OVERVIEW_MIN_SHORT
            if is_large:
                if score < OVERVIEW_CONFIDENCE and not _is_white_bubble_display(image, rect):
                    continue
                candidates.append((bx1, by1, bx2, by2, float(score), False))
            elif (
                score >= OVERVIEW_MEDIUM_CONFIDENCE
                and max(bw, bh) >= OVERVIEW_MEDIUM_MIN_LONG
                and min(bw, bh) >= OVERVIEW_MEDIUM_MIN_SHORT
                and (
                    _dark_pieces(image, rect) >= MASKLESS_MIN_PIECES
                    or _bright_pieces(image, rect) >= MASKLESS_MIN_PIECES
                )
            ):
                candidates.append((bx1, by1, bx2, by2, float(score), True))
        candidates.sort(key=lambda b: b[4], reverse=True)
        kept: list[tuple[int, int, int, int, float]] = []
        for bx1, by1, bx2, by2, score, is_medium in candidates:
            box = (bx1, by1, bx2, by2, score)
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            area = max(1, bw * bh)
            if any(
                max(0, min(bx2, k[2]) - max(bx1, k[0])) * max(0, min(by2, k[3]) - max(by1, k[1]))
                >= OVERVIEW_SELF_OVERLAP * min(area, max(1, (k[2] - k[0]) * (k[3] - k[1])))
                for k in kept
            ):
                continue
            overlapping = [
                ex for ex in existing
                if min(bx2, ex[2]) > max(bx1, ex[0]) and min(by2, ex[3]) > max(by1, ex[1])
            ]
            if any(
                max(0, min(bx2, ex[2]) - max(bx1, ex[0])) * max(0, min(by2, ex[3]) - max(by1, ex[1]))
                >= OVERVIEW_EXISTING_OVERLAP * area
                for ex in overlapping
            ):
                can_supersede = (
                    not is_medium
                    and score >= max(OVERVIEW_CONFIDENCE, max(ex[4] for ex in overlapping) + 0.10)
                    and area >= 1.25 * max(max(1, (ex[2] - ex[0]) * (ex[3] - ex[1])) for ex in overlapping)
                    and (
                        len(overlapping) == 1
                        or all(
                            _box_iou(overlapping[i], overlapping[j]) >= 0.15
                            for i in range(len(overlapping))
                            for j in range(i + 1, len(overlapping))
                        )
                    )
                )
                if can_supersede:
                    gw, gh = min(bw, 128), min(bh, 128)
                    sx, sy = gw / bw, gh / bh
                    cov_grid = np.zeros((gh, gw), dtype=bool)
                    for ex in overlapping:
                        cx1 = max(0, int(math.floor((max(bx1, ex[0]) - bx1) * sx)))
                        cy1 = max(0, int(math.floor((max(by1, ex[1]) - by1) * sy)))
                        cx2 = min(gw, int(math.ceil((min(bx2, ex[2]) - bx1) * sx)))
                        cy2 = min(gh, int(math.ceil((min(by2, ex[3]) - by1) * sy)))
                        if cx2 > cx1 and cy2 > cy1:
                            cov_grid[cy1:cy2, cx1:cx2] = True
                    can_supersede = float(cov_grid.mean()) < 0.78
                if not can_supersede:
                    continue
            kept.append(box)
            if is_medium and medium_out is not None:
                medium_out.add((bx1, by1, bx2, by2))
        return kept

    def _native_aux_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
        medium_out: set[tuple[int, int, int, int]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        """Tile the slice at native 1.0x resolution with the aux detector to catch small/stylized text."""
        if self._aux_session is None or self._aux_fixed is None:
            return []
        h, w = image.shape[:2]
        if min(h, w) < 32:
            return []
        size_h, size_w = self._aux_fixed
        tile_w = min(w, size_w)
        tile_h = min(h, size_h)

        def _even_starts(length: int, tile: int) -> list[int]:
            if length <= tile:
                return [0]
            min_ov = int(tile * 0.12)
            max_step = max(1, tile - min_ov)
            count = max(2, math.ceil((length - tile) / max_step) + 1)
            return [int(round(i * (length - tile) / (count - 1))) for i in range(count)]

        xs = _even_starts(w, tile_w)
        ys = _even_starts(h, tile_h)
        # Skip blank solid-color webtoon gutter tiles before paying for a 1280x1280 ONNX pass.
        tiles = [
            (x0, y0, tile_w, tile_h)
            for y0 in ys
            for x0 in xs
            if float(image[y0:y0 + tile_h:8, x0:x0 + tile_w:8].std()) >= 3.0
        ]

        raw_found: list[tuple[int, int, int, int, float]] = []
        # Pack multiple narrow tiles side-by-side when 2+ tiles fit inside one canvas width.
        per_canvas = max(1, (size_w + COLUMN_GAP) // (tile_w + COLUMN_GAP)) if tile_w * 2 + COLUMN_GAP <= size_w else 1
        for first in range(0, len(tiles), per_canvas):
            batch = tiles[first:first + per_canvas]
            if len(batch) == 1:
                x0, y0, tw, th = batch[0]
                crop = image[y0:y0 + th, x0:x0 + tw]
                for bx1, by1, bx2, by2, score in self._run_raw_boxes(
                    self._aux_session,
                    self._aux_input_name,
                    self._aux_fixed,
                    crop,
                    NATIVE_AUX_CONFIDENCE,
                    fallback=self._aux_fallback,
                ):
                    if bx2 - bx1 > 4 and by2 - by1 > 4:
                        raw_found.append((x0 + bx1, y0 + by1, x0 + bx2, y0 + by2, score))
            else:
                canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
                slots = []
                cx = 0
                for x0, y0, tw, th in batch:
                    canvas[:th, cx:cx + tw] = image[y0:y0 + th, x0:x0 + tw]
                    slots.append((cx, x0, y0, tw, th))
                    cx += tw + COLUMN_GAP
                for rx1, ry1, rx2, ry2, score in self._run_raw_boxes(
                    self._aux_session,
                    self._aux_input_name,
                    self._aux_fixed,
                    canvas,
                    NATIVE_AUX_CONFIDENCE,
                    fallback=self._aux_fallback,
                ):
                    mid_x = (rx1 + rx2) / 2.0
                    slot = next((s for s in slots if s[0] <= mid_x < s[0] + s[3]), None)
                    if slot is None:
                        continue
                    sx, x0, y0, tw, th = slot
                    bx1 = x0 + max(0, rx1 - sx)
                    bx2 = x0 + min(tw, rx2 - sx)
                    by1 = y0 + max(0, ry1)
                    by2 = y0 + min(th, ry2)
                    if bx2 - bx1 > 4 and by2 - by1 > 4:
                        raw_found.append((bx1, by1, bx2, by2, score))

        kept: list[tuple[int, int, int, int, float]] = []
        for bx1, by1, bx2, by2, score in raw_found:
            if any(_box_iou((bx1, by1, bx2, by2), ex) >= 0.60 for ex in existing):
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, ex[2]) - max(bx1, ex[0])) * max(0, min(by2, ex[3]) - max(by1, ex[1]))
                >= 0.72 * area
                for ex in existing
            ):
                continue
            kept.append((bx1, by1, bx2, by2, score))
            if medium_out is not None:
                medium_out.add((bx1, by1, bx2, by2))
        return kept

    def _packed_rotated_aux_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
        medium_out: set[tuple[int, int, int, int]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        """Check 90-degree CW & CCW orientations in a single packed aux canvas even when upright boxes exist."""
        if self._aux_session is None or self._aux_fixed is None:
            return []
        h, w = image.shape[:2]
        if min(h, w) < 64 or max(h, w) > 5000:
            return []
        size_h, size_w = self._aux_fixed
        slot_h = (size_h - COLUMN_GAP) // 2
        rot_w, rot_h = h, w
        scale = min(1.0, size_w / rot_w, slot_h / rot_h)
        rw, rh = max(1, int(round(rot_w * scale))), max(1, int(round(rot_h * scale)))
        if min(rw, rh) < 32:
            return []
        canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
        ox = (size_w - rw) // 2
        slots = []
        for idx, (code, clockwise) in enumerate(((cv2.ROTATE_90_CLOCKWISE, True), (cv2.ROTATE_90_COUNTERCLOCKWISE, False))):
            turned = cv2.rotate(image, code)
            oy = idx * (rh + COLUMN_GAP)
            canvas[oy:oy + rh, ox:ox + rw] = cv2.resize(turned, (rw, rh), interpolation=cv2.INTER_AREA)
            slots.append((ox, oy, rw, rh, scale, clockwise))

        raw = self._run_raw_boxes(
            self._aux_session,
            self._aux_input_name,
            self._aux_fixed,
            canvas,
            ROTATED_AUX_MIN_SCORE,
            fallback=self._aux_fallback,
        )
        kept: list[tuple[int, int, int, int, float]] = []
        for cx1, cy1, cx2, cy2, score in raw:
            mid_y = (cy1 + cy2) / 2.0
            slot = next((s for s in slots if s[1] <= mid_y < s[1] + s[3]), None)
            if slot is None:
                continue
            sx, sy, sw, sh, sc, clockwise = slot
            tx1 = int(max(0, cx1 - sx) / sc)
            tx2 = int(min(rot_w, math.ceil(min(sw, cx2 - sx) / sc)))
            ty1 = int(max(0, cy1 - sy) / sc)
            ty2 = int(min(rot_h, math.ceil(min(sh, cy2 - sy) / sc)))
            if tx2 <= tx1 or ty2 <= ty1:
                continue
            if clockwise:
                bx1, by1, bx2, by2 = ty1, h - tx2, ty2, h - tx1
            else:
                bx1, by1, bx2, by2 = w - ty2, tx1, w - ty1, tx2
            bx1, by1, bx2, by2 = max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)
            if bx2 - bx1 <= 8 or by2 - by1 <= 8:
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, ex[2]) - max(bx1, ex[0])) * max(0, min(by2, ex[3]) - max(by1, ex[1]))
                >= 0.35 * area
                for ex in existing
            ):
                continue
            kept.append((bx1, by1, bx2, by2, score))
            if medium_out is not None:
                medium_out.add((bx1, by1, bx2, by2))
        return kept

    def _raw_slice_boxes(self, image: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        low: list[tuple[int, int, int, int, float]] = []
        medium_aux: set[tuple[int, int, int, int]] = set()
        found = self._coarse_boxes(image, low_out=low)
        h, w = image.shape[:2]
        # When aux overview (440/315/225px) is active and the slice fits inside a single 400px page window,
        # page_boxes() duplicates _coarse_boxes + _overview_boxes with ~69% dead padding.
        single_page_window = (
            self.fixed is not None
            and self._aux_session is not None
            and h <= int(self.fixed[0] / min(1.0, PAGE_WIDTH / max(1, w)))
        )
        if self.fixed is not None and not single_page_window:
            found = found + self.page_boxes(image, low_out=low)
        found = found + self._overview_boxes(image, found, medium_out=medium_aux)
        found = found + self._native_aux_boxes(image, found, medium_out=medium_aux)
        found = found + self._packed_rotated_aux_boxes(image, found, medium_out=medium_aux)
        if not found:
            found = self._rotated_boxes(image)
        self._low_cache.value = low
        self._medium_aux_cache.value = medium_aux
        return found

    def detect_slice(self, image: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        found = _union_coherent(image, self._raw_slice_boxes(image))
        return [(max(0, x1 - BOX_PAD), max(0, y1 - BOX_PAD), min(w, x2 + BOX_PAD), min(h, y2 + BOX_PAD), score)
                for x1, y1, x2, y2, score in found]

    def _rotated_boxes(self, image: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        found = []
        for code, clockwise in ((cv2.ROTATE_90_CLOCKWISE, True), (cv2.ROTATE_90_COUNTERCLOCKWISE, False)):
            turned = cv2.rotate(image, code)
            for x1, y1, x2, y2, score in self.raw_boxes(turned):
                if score < ROTATED_MIN_SCORE:
                    continue
                if clockwise:
                    box = (y1, h - x2, y2, h - x1)
                else:
                    box = (w - y2, x1, w - y1, x2)
                bx1, by1, bx2, by2 = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
                if bx2 > bx1 and by2 > by1:
                    found.append((bx1, by1, bx2, by2, score))
        return found

    def _coarse_boxes(
        self,
        image: np.ndarray,
        low_out: list[tuple[int, int, int, int, float]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        if self.fixed is not None and self.fixed[0] == self.fixed[1]:
            size = self.fixed[0]
            base_scale = min(1.0, (size - COLUMN_GAP) / max(1.0, 2.0 * w))
            max_chunk_h = max(size * 2, int(2.0 * size / max(base_scale, 0.25)) - HALVES_MIN_OVERLAP)
            if h > max_chunk_h:
                step = max(1, max_chunk_h - HALVES_MIN_OVERLAP)
                starts = list(range(0, h - max_chunk_h, step)) + [h - max_chunk_h]
                found: list[tuple[int, int, int, int, float]] = []
                for y_off in starts:
                    chunk_low: list[tuple[int, int, int, int, float]] | None = [] if low_out is not None else None
                    for bx1, by1, bx2, by2, score in self._coarse_boxes(
                        image[y_off:y_off + max_chunk_h], low_out=chunk_low
                    ):
                        found.append((bx1, by1 + y_off, bx2, by2 + y_off, score))
                    if low_out is not None and chunk_low:
                        low_out.extend(
                            (bx1, by1 + y_off, bx2, by2 + y_off, score)
                            for bx1, by1, bx2, by2, score in chunk_low
                        )
                return found
        plan = self.halves_plan(h, w)
        if (
            plan is None
            and self.fixed is not None
            and self.fixed[0] == self.fixed[1]
            and w > int(1.3 * h)
            and w > self.fixed[0]
        ):
            size = self.fixed[0]
            half_w = min(w, max(size, (w + HALVES_MIN_OVERLAP + 1) // 2))
            spread_found: list[tuple[int, int, int, int, float]] = []
            for x_off in (0, w - half_w):
                chunk_low: list[tuple[int, int, int, int, float]] | None = [] if low_out is not None else None
                for bx1, by1, bx2, by2, score in self._coarse_boxes(
                    image[:, x_off:x_off + half_w], low_out=chunk_low
                ):
                    spread_found.append((bx1 + x_off, by1, bx2 + x_off, by2, score))
                if low_out is not None and chunk_low:
                    low_out.extend(
                        (bx1 + x_off, by1, bx2 + x_off, by2, score)
                        for bx1, by1, bx2, by2, score in chunk_low
                    )
            return spread_found
        min_conf = min(self.conf_threshold, RESCUE_MIN_SCORE) if low_out is not None else None
        if plan is None:
            raw = self._call_raw_boxes(image, min_conf)
            if low_out is None:
                return raw
            found = []
            for box in raw:
                if box[4] >= self.conf_threshold:
                    found.append(box)
                elif box[4] >= RESCUE_MIN_SCORE:
                    low_out.append(box)
            return found
        scale, halves = plan
        size = self.fixed[0]
        canvas = np.full((size, size, 3), LETTERBOX_VALUE, np.uint8)
        columns, x = [], 0
        for y0, y1 in halves:
            rw, rh = min(size - x, int(w * scale)), min(size, int((y1 - y0) * scale))
            canvas[:rh, x:x + rw] = cv2.resize(
                image[y0:y1], (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            )
            columns.append((x, rw, rh, y0, y1))
            x += rw + COLUMN_GAP
        found = []
        for cx1, cy1, cx2, cy2, score in self._call_raw_boxes(canvas, min_conf):
            px, rw, rh, y0, y1 = columns[0] if (cx1 + cx2) / 2 < columns[1][0] else columns[1]
            sx, sy = rw / w, rh / (y1 - y0)
            bx1, bx2 = int((max(cx1, px) - px) / sx), int(math.ceil((min(cx2, px + rw) - px) / sx))
            by1, by2 = int(min(cy1, rh) / sy) + y0, int(math.ceil(min(cy2, rh) / sy)) + y0
            if bx2 - bx1 > 4 and by2 - by1 > 4:
                if score >= self.conf_threshold:
                    found.append((bx1, by1, bx2, by2, score))
                elif low_out is not None and score >= RESCUE_MIN_SCORE:
                    low_out.append((bx1, by1, bx2, by2, score))
        return found

    def page_boxes(
        self,
        image: np.ndarray,
        low_out: list[tuple[int, int, int, int, float]] | None = None,
    ) -> list[tuple[int, int, int, int, float]]:
        h, w = image.shape[:2]
        min_conf = min(self.conf_threshold, RESCUE_MIN_SCORE) if low_out is not None else None
        if self.fixed is None:
            raw = self._call_raw_boxes(image, min_conf)
            if low_out is None:
                return raw
            found = []
            for box in raw:
                if box[4] >= self.conf_threshold:
                    found.append(box)
                elif box[4] >= RESCUE_MIN_SCORE:
                    low_out.append(box)
            return found
        size_h, size_w = self.fixed
        scale = min(1.0, PAGE_WIDTH / w)
        sw = max(1, int(round(w * scale)))
        window = int(size_h / scale)
        step = int(window * (1 - PAGE_OVERLAP))
        starts = [0] if window >= h else list(range(0, h - window, step)) + [h - window]
        per_canvas = max(1, (size_w + COLUMN_GAP) // (sw + COLUMN_GAP))
        found = []
        for first in range(0, len(starts), per_canvas):
            canvas = np.full((size_h, size_w, 3), LETTERBOX_VALUE, np.uint8)
            batch = starts[first:first + per_canvas]
            columns = []
            for k, y0 in enumerate(batch):
                part = image[y0:y0 + window]
                rh = min(size_h, int(round(part.shape[0] * scale)))
                x = k * (sw + COLUMN_GAP)
                canvas[:rh, x:x + sw] = cv2.resize(part, (sw, rh), interpolation=cv2.INTER_AREA)
                columns.append((x, rh, y0, part.shape[0]))
            overview_col = None
            if (
                first + per_canvas >= len(starts)
                and self._aux_session is None
                and h > size_h
                and max(h, w) >= OVERVIEW_MIN_LONG
                and min(h, w) >= OVERVIEW_MIN_SHORT
            ):
                used_w = len(batch) * sw + max(0, len(batch) - 1) * COLUMN_GAP
                ov_scale = min(1.0, 225 / w, max(32, size_h - OVERVIEW_PAD_Y) / h)
                ov_sw = max(1, int(round(w * ov_scale)))
                ov_sh = max(1, int(round(h * ov_scale)))
                if used_w + COLUMN_GAP + ov_sw <= size_w:
                    ov_x = used_w + COLUMN_GAP
                    ov_y = (size_h - ov_sh) // 2
                    canvas[ov_y:ov_y + ov_sh, ov_x:ov_x + ov_sw] = cv2.resize(
                        image, (ov_sw, ov_sh), interpolation=cv2.INTER_AREA
                    )
                    overview_col = (ov_x, ov_y, ov_sw, ov_sh, ov_scale)
            for cx1, cy1, cx2, cy2, score in self._call_raw_boxes(canvas, min_conf):
                centre = (cx1 + cx2) / 2
                column = next((c for c in columns if c[0] <= centre < c[0] + sw), None)
                if column is not None:
                    x, rh, y0, part_h = column
                    bx1, bx2 = int(max(0, cx1 - x) / scale), int(math.ceil(min(sw, cx2 - x) / scale))
                    by1, by2 = int(max(0, cy1) / scale), int(math.ceil(min(rh, cy2) / scale))
                    if bx2 - bx1 > 4 and by2 - by1 > 4:
                        mapped = (min(w, bx1), by1 + y0, min(w, bx2), min(h, by2 + y0), score)
                        if score >= PAGE_CONFIDENCE:
                            found.append(mapped)
                        elif low_out is not None and score >= RESCUE_MIN_SCORE:
                            low_out.append(mapped)
                elif overview_col is not None:
                    ov_x, ov_y, ov_sw, ov_sh, ov_scale = overview_col
                    if ov_x <= centre < ov_x + ov_sw:
                        bx1 = int(max(0, cx1 - ov_x) / ov_scale)
                        bx2 = int(min(w, math.ceil(min(ov_sw, cx2 - ov_x) / ov_scale)))
                        by1 = int(max(0, cy1 - ov_y) / ov_scale)
                        by2 = int(min(h, math.ceil(min(ov_sh, cy2 - ov_y) / ov_scale)))
                        bw, bh = bx2 - bx1, by2 - by1
                        if (
                            max(bw, bh) >= OVERVIEW_MIN_LONG
                            and min(bw, bh) >= OVERVIEW_MIN_SHORT
                            and (
                                score >= PAGE_CONFIDENCE
                                or (
                                    score >= OVERVIEW_WHITE_BUBBLE_CONFIDENCE
                                    and _is_white_bubble_display(image, (bx1, by1, bx2, by2))
                                )
                            )
                        ):
                            found.append((bx1, by1, bx2, by2, float(score)))
        return found

    def _rescue_boxes(self, image: np.ndarray, kept: list[BubbleBox]) -> list[BubbleBox]:
        h, w = image.shape[:2]
        cov = _mask_coverage(image.shape[:2], kept)
        dilated = cv2.dilate(cov.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
        cached_low = getattr(self._low_cache, "value", None)
        self._low_cache.value = None
        if cached_low is not None:
            low = list(cached_low)
        else:
            low = [box for box in self.raw_boxes(image, RESCUE_MIN_SCORE) if box[4] < self.conf_threshold]
        found: list[tuple[BubbleBox, bool]] = []

        kept_rects = [(b.x1, b.y1, b.x2, b.y2) for b in kept]

        def consider(rect, pixels, score, emit=None, welded=False):
            x1, y1, x2, y2 = rect
            rw, rh = x2 - x1, y2 - y1
            if rw < 15 or rh < 10 or not pixels.any():
                return
            rect_area = max(1, rw * rh)
            if any(
                max(0, min(x2, kx2) - max(x1, kx1)) * max(0, min(y2, ky2) - max(y1, ky1)) >= 0.60 * rect_area
                for kx1, ky1, kx2, ky2 in kept_rects
            ):
                return
            if np.count_nonzero(pixels & dilated[y1:y2, x1:x2]) >= 0.5 * np.count_nonzero(pixels):
                return
            cx1, cy1 = max(0, x1 - 8), max(0, y1 - 8)
            cx2, cy2 = min(w, x2 + 8), min(h, y2 + 8)
            raw_crop = image[cy1:cy2, cx1:cx2]
            raw_gray = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2GRAY) if raw_crop.ndim == 3 else raw_crop
            if raw_gray.size and float(np.percentile(raw_gray, 95) - np.percentile(raw_gray, 5)) < RESCUE_MIN_CONTRAST:
                return
            if not welded:
                _, _, pstats, _ = cv2.connectedComponentsWithStats(pixels.astype(np.uint8), connectivity=8)
                n_parts = int(np.count_nonzero(pstats[1:, cv2.CC_STAT_AREA] >= 6))
                if n_parts < 2 and not (rw >= RESCUE_WORD_MIN_ASPECT * rh and score >= self.conf_threshold):
                    return
                if score < self.conf_threshold:
                    ux1, uy1 = max(0, x1 - 8), max(0, y1 - 8)
                    ux2, uy2 = min(w, x2 + 8), min(h, y2 + 8)
                    unstretched_peak = float(probability(image[uy1:uy2, ux1:ux2]).max())
                    if unstretched_peak < RESCUE_UNSTRETCHED_CTD_MIN:
                        if not (unstretched_peak >= 0.18 and n_parts >= 2 and np.count_nonzero(pixels) >= 36):
                            return
            ex1, ey1, ex2, ey2 = emit or rect
            letters = np.zeros((ey2 - ey1, ex2 - ex1), bool)
            letters[y1 - ey1:y2 - ey1, x1 - ex1:x2 - ex1] = pixels
            mask = expand_local_ink(letters)
            if not fills_rectangle(mask):
                box = _text_box(
                    ex1, ey1, ex2, ey2, score, mask, self.source_model, letters, mask_source=LOCAL_INK_MASK,
                )
                found.append((box, welded))

        for x1, y1, x2, y2, score in sorted(low, key=lambda b: (b[1], b[0])):
            if float(dilated[y1:y2, x1:x2].mean()) >= 0.85:
                continue
            dark_evidence = _dark_pieces(image, (x1, y1, x2, y2)) >= MASKLESS_MIN_PIECES
            bright_evidence = False
            if not dark_evidence and score >= 0.18:
                crop_gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image[y1:y2, x1:x2]
                if crop_gray.size and float(np.median(crop_gray)) < 110.0:
                    bright_evidence = _bright_pieces(image, (x1, y1, x2, y2)) >= MASKLESS_MIN_PIECES
            piece_evidence = dark_evidence or bright_evidence
            if score < self.conf_threshold and not piece_evidence:
                continue
            pad = max(64, int(0.5 * max(x2 - x1, y2 - y1)))
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
            raw_patch = image[py1:py2, px1:px2]
            probe_crops = [_stretch(raw_patch)]
            if bright_evidence and raw_patch.ndim == 3:
                probe_crops.append(255 - raw_patch)
            best_letters = None
            best_coords = (0, 0, 0, 0)
            for probe in probe_crops:
                (lsx1, lsy1, lsx2, lsy2), _, cand_letters = letter_mask(
                    probe,
                    (x1 - px1, y1 - py1, x2 - px1, y2 - py1),
                    with_letters=True,
                )
                if cand_letters is not None and cand_letters.any():
                    best_letters = cand_letters
                    best_coords = (px1 + lsx1, py1 + lsy1, px1 + lsx2, py1 + lsy2)
                    break
            sx1, sy1, sx2, sy2 = best_coords
            letters = best_letters
            if letters is not None and letters.any():
                uncov = letters & ~cov[sy1:sy2, sx1:sx2]
                max_h = 120 if score >= self.conf_threshold else 64
                max_w = 480 if score >= self.conf_threshold else 280
                for (wx1, wy1, wx2, wy2), pixels in _word_blobs(uncov, max_h=max_h, max_w=max_w):
                    consider((sx1 + wx1, sy1 + wy1, sx1 + wx2, sy1 + wy2), pixels, score)
            if not dark_evidence:
                continue
            for (wx1, wy1, wx2, wy2), pixels in _welded_words(image, (x1, y1, x2, y2)):
                consider((wx1, wy1, wx2, wy2), pixels, score,
                         emit=(max(0, wx1 - RESCUE_WORD_PAD), max(0, wy1 - RESCUE_WORD_PAD),
                               min(w, wx2 + RESCUE_WORD_PAD), min(h, wy2 + RESCUE_WORD_PAD)),
                         welded=True)
        merged: list[tuple[BubbleBox, bool]] = []
        for box, welded in sorted(found, key=lambda item: (item[0].y1, item[0].x1)):
            for i, (other, other_welded) in enumerate(merged):
                ix = max(0, min(box.x2, other.x2) - max(box.x1, other.x1))
                iy = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
                if ix * iy >= 0.5 * min(box.mask.size, other.mask.size):
                    merged[i] = (_merge_mask_evidence([other, box]), welded or other_welded)
                    break
                oy = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
                gap = max(other.x1 - box.x2, box.x1 - other.x2)
                min_h = min(box.y2 - box.y1, other.y2 - other.y1)
                if oy >= 0.6 * min_h and 0 <= gap <= 0.5 * min_h:
                    merged[i] = (_merge_mask_evidence([other, box]), welded or other_welded)
                    break
            else:
                merged.append((box, welded))
        return [
            box for box, welded in merged
            if not fills_rectangle(box.mask)
            and _has_letter_piece(
                image,
                (max(0, box.x1 - 8), max(0, box.y1 - 8), min(w, box.x2 + 8), min(h, box.y2 + 8)),
                allow_wide=welded,
            )
        ]

    def _braille_ui_boxes(
        self,
        image: np.ndarray,
        existing: list[tuple[int, int, int, int, float]],
    ) -> tuple[list[tuple[int, int, int, int, float]], np.ndarray | None]:
        """Run fast 1:1 per-component blindfolded Opponent-Channel Braille pass on uncovered colored UI panels."""
        built = _build_ui_braille_canvas(image)
        if built is None:
            return [], None
        canvas, ui_mask = built
        h, w = image.shape[:2]

        # Build mask of areas already covered by Pass-1 raw detections (padded by 24px)
        covered = np.zeros((h, w), dtype=np.uint8)
        for ex1, ey1, ex2, ey2, _ in existing:
            covered[max(0, int(ey1) - 24):min(h, int(ey2) + 24), max(0, int(ex1) - 24):min(w, int(ex2) + 24)] = 1

        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ui_mask.astype(np.uint8), connectivity=8)
        comp_list: list[tuple[int, int, int, int, int]] = []
        for k in range(1, n_cc):
            x, y, cw, ch, area = (int(v) for v in stats[k])
            if area < BRAILLE_UI_MIN_REGION_AREA:
                continue
            # Skip colored panels that are already well-covered by Pass-1 boxes
            comp_mask = labels[y:y + ch, x:x + cw] == k
            uncovered_px = int(np.count_nonzero(comp_mask & (covered[y:y + ch, x:x + cw] == 0)))
            if uncovered_px < max(8_000, int(0.30 * area)):
                continue
            comp_list.append((uncovered_px, x, y, cw, ch))

        if not comp_list:
            return [], canvas

        # Process up to 4 largest uncovered high-chroma UI regions at crisp 1:1 resolution
        comp_list.sort(key=lambda t: t[0], reverse=True)
        cands: list[tuple[int, int, int, int, float]] = []
        pad = 48
        for _, x, y, cw, ch in comp_list[:4]:
            rx1, ry1 = max(0, x - pad), max(0, y - pad)
            rx2, ry2 = min(w, x + cw + pad), min(h, y + ch + pad)
            crop = canvas[ry1:ry2, rx1:rx2]
            ch_c, cw_c = crop.shape[:2]
            if min(ch_c, cw_c) < 32:
                continue
            # 1. Upright 1:1 scan on blindfolded UI crop
            for bx1, by1, bx2, by2, score in self._call_raw_boxes(crop, BRAILLE_UI_CONF):
                cands.append((rx1 + int(bx1), ry1 + int(by1), rx1 + int(bx2), ry1 + int(by2), float(score)))
            # 2. 90-deg CCW scan on blindfolded UI crop (unlocks 60°-90° tilted 3D hologram cards!)
            rot = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            for bx1, by1, bx2, by2, score in self._call_raw_boxes(rot, BRAILLE_UI_CONF):
                # Map CCW-rotated coords (rx, ry) back to crop coords:
                # rot[r_y, r_x] = crop[r_x, cw_c - 1 - r_y] -> crop_x = cw_c - 1 - r_y, crop_y = r_x
                ox1 = rx1 + max(0, cw_c - int(by2))
                ox2 = rx1 + min(cw_c, cw_c - int(by1))
                oy1 = ry1 + max(0, int(bx1))
                oy2 = ry1 + min(ch_c, int(bx2))
                if ox2 > ox1 + 4 and oy2 > oy1 + 4:
                    cands.append((ox1, oy1, ox2, oy2, float(score)))

        recovered: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2, score in cands:
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
            bw, bh = ix2 - ix1, iy2 - iy1
            if bw < 16 or bh < 14:
                continue
            if float(ui_mask[iy1:iy2, ix1:ix2].mean()) < 0.55:
                continue
            c_area = max(1, bw * bh)
            already = False
            for ex1, ey1, ex2, ey2, _ in existing:
                ox = max(0, min(ix2, ex2) - max(ix1, ex1))
                oy = max(0, min(iy2, ey2) - max(iy1, ey1))
                if ox * oy >= 0.35 * min(c_area, max(1, (ex2 - ex1) * (ey2 - ey1))):
                    already = True
                    break
            if not already:
                recovered.append((ix1, iy1, ix2, iy2, float(score)))
        return recovered, canvas

    def _split_display_clusters(
        self,
        image: np.ndarray,
        box: BubbleBox,
        core: tuple[int, int, int, int],
        score: float,
    ) -> tuple[list[BubbleBox], list[BubbleBox]] | None:
        """Split a merged border-protected display box into unlike clusters.

        Returns (pieces, proposals) or None when the box is one cluster.
        Enclosed pieces (white ring around the letters) keep the
        border-protected mask; art pieces are re-segmented with CTD and
        never paper-painted.  CTD letter evidence inside the core that no
        piece covers becomes a needs-review proposal instead of vanishing.
        """
        letters = getattr(box, "letters", None)
        if letters is None or box.mask is None:
            return None
        parts = split_display_letters(np.asarray(letters) > 0, np.asarray(box.mask) > 0)
        if parts is None:
            return None
        pieces: list[BubbleBox] = []
        proposals: list[BubbleBox] = []
        enclosed: list[BubbleBox] = []
        for part in parts:
            rx1, ry1, rx2, ry2 = part["rect"]
            rect = (box.x1 + rx1, box.y1 + ry1, box.x1 + rx2, box.y1 + ry2)
            piece_letters = part["letters"]
            share = enclosure_share(image, piece_letters, (rect[0], rect[1]))
            if share >= DISPLAY_ENCLOSURE_MIN and part["mask"] is not None:
                piece = _text_box(
                    *rect, score, part["mask"].astype(np.uint8) * 255,
                    self.source_model, piece_letters,
                    core=rect, mask_source="border_protected_display",
                )
                enclosed.append(piece)
                pieces.append(piece)
                continue
            (cx1, cy1, cx2, cy2), cmask, cletters = self._ctd_segment_core(
                image, rect, score, gate_confidence=False,
            )
            if cmask is None or not cmask.size or cletters is None or not np.any(cletters):
                proposals.append(BubbleBox(
                    *rect, score, None, source_model=self.source_model,
                    class_name="text", semantic_type="text",
                    mask_source="display_cluster_unsegmented",
                    safe_to_inpaint=False, ocr_eligible=True, needs_review=True,
                    source_role="text_proposal",
                    deferred_reason="display_cluster_unsegmented",
                    letters=piece_letters, core=rect,
                ))
                continue
            mask = np.zeros((rect[3] - rect[1], rect[2] - rect[0]), bool)
            ix1, iy1 = max(rect[0], cx1), max(rect[1], cy1)
            ix2, iy2 = min(rect[2], cx2), min(rect[3], cy2)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1 - rect[1]:iy2 - rect[1], ix1 - rect[0]:ix2 - rect[0]] = (
                    np.asarray(cmask)[iy1 - cy1:iy2 - cy1, ix1 - cx1:ix2 - cx1] > 0
                )
            # White outline SFX: the glyph fill enclosed by the outline is
            # part of the glyph, not art to keep.
            silhouette = filled_silhouette(piece_letters)
            mask |= cv2.dilate(
                silhouette.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            ) > 0
            pieces.append(_text_box(
                *rect, score, mask.astype(np.uint8) * 255,
                self.source_model, piece_letters,
                core=rect, mask_source="text_segmenter",
            ))
        if not pieces:
            return None
        for piece in pieces + proposals:
            piece.split_parent = core
        if enclosed:
            primary = max(enclosed, key=lambda p: int(np.count_nonzero(p.letters)))
            primary.split_primary = True
        proposals.extend(self._display_residual_proposals(image, box, core, score, pieces))
        return pieces, proposals

    def _display_residual_proposals(
        self,
        image: np.ndarray,
        box: BubbleBox,
        core: tuple[int, int, int, int],
        score: float,
        pieces: list[BubbleBox],
    ) -> list[BubbleBox]:
        """Needs-review proposals for CTD evidence no split piece covers."""
        cx1, cy1 = max(0, core[0]), max(0, core[1])
        cx2 = min(image.shape[1], core[2])
        cy2 = min(image.shape[0], core[3])
        if cx2 - cx1 < 64 or cy2 - cy1 < 64:
            return []
        try:
            prob = probability(image[cy1:cy2, cx1:cx2])
        except Exception:
            return []
        if prob.shape != (cy2 - cy1, cx2 - cx1):
            return []
        covered = np.zeros(prob.shape, bool)
        letters = np.asarray(box.letters) > 0
        lx1, ly1 = box.x1 - cx1, box.y1 - cy1
        ix1, iy1 = max(0, lx1), max(0, ly1)
        ix2 = min(prob.shape[1], lx1 + letters.shape[1])
        iy2 = min(prob.shape[0], ly1 + letters.shape[0])
        if ix2 > ix1 and iy2 > iy1:
            covered[iy1:iy2, ix1:ix2] = letters[iy1 - ly1:iy2 - ly1, ix1 - lx1:ix2 - lx1]
        covered = cv2.dilate(
            covered.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
        ) > 0
        residual = (prob >= 0.30) & ~covered
        if int(np.count_nonzero(residual)) < 800:
            return []
        grouped = cv2.dilate(
            residual.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81)),
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        proposals = []
        for cid in range(1, count):
            group = residual & (labels == cid)
            px = int(np.count_nonzero(group))
            if px < 800:
                continue
            ys, xs = np.nonzero(group)
            rect = (cx1 + int(xs.min()), cy1 + int(ys.min()),
                    cx1 + int(xs.max()) + 1, cy1 + int(ys.max()) + 1)
            if rect[2] - rect[0] < 50 or rect[3] - rect[1] < 50:
                continue
            centre = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)
            if any(p.x1 <= centre[0] <= p.x2 and p.y1 <= centre[1] <= p.y2
                   for p in pieces):
                continue
            proposals.append((px, BubbleBox(
                *rect, score, None, source_model=self.source_model,
                class_name="text", semantic_type="text",
                mask_source="display_cluster_residual",
                safe_to_inpaint=False, ocr_eligible=True, needs_review=True,
                source_role="text_proposal",
                deferred_reason="uncovered_display_region",
                core=rect,
            )))
        proposals.sort(key=lambda item: -item[0])
        return [proposal for _, proposal in proposals[:4]]

    def text_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        self._low_cache.value = None
        self._medium_aux_cache.value = set()
        raw_boxes = self._raw_slice_boxes(image)
        braille_recovered, _braille_canvas = self._braille_ui_boxes(image, raw_boxes)
        braille_cores: set[tuple[int, int, int, int]] = set()
        if braille_recovered:
            for rb in braille_recovered:
                braille_cores.add((rb[0], rb[1], rb[2], rb[3]))
            raw_boxes = list(raw_boxes) + braille_recovered
        medium_aux = getattr(self._medium_aux_cache, "value", None) or set()
        self._medium_aux_cache.value = set()
        boxes = []
        proposals = []

        def add_box(box: BubbleBox) -> None:
            if box.mask_source == "text_segmenter" and box.core is not None:
                box = _clamp_to_core(box, box.core)
            boxes.append(box)

        def defer_box(core, score, reason):
            proposals.append(BubbleBox(
                *core, score, source_model=self.source_model, class_name="text",
                source_role="text_proposal", semantic_type="text", ocr_eligible=True,
                needs_review=True, deferred_reason=reason,
            ))

        def add_segmented(rect, score, mask, letters, core):
            if letters is None or not letters.any():
                defer_box(core, score, "missing_glyph_mask")
                return
            mask, letters = mask > 0, letters > 0
            add_box(_text_box(
                *rect, score, mask.astype(np.uint8) * 255, self.source_model, letters,
                core=core, mask_source="text_segmenter",
            ))

        for x1, y1, x2, y2, score in raw_boxes:
            core = (x1, y1, x2, y2)
            is_medium_aux = core in medium_aux
            bw, bh = x2 - x1, y2 - y1
            if (
                max(bw, bh) >= OVERVIEW_MIN_LONG
                and min(bw, bh) >= OVERVIEW_MIN_SHORT
                and _is_white_bubble_display(image, core)
            ):
                protected = _white_bubble_display_mask(image, core)
                if protected is not None:
                    (px1, py1, px2, py2), pmask, pletters = protected
                    display_box = _text_box(
                        px1, py1, px2, py2, score, pmask, self.source_model, pletters,
                        core=core, mask_source="border_protected_display",
                    )
                    split = self._split_display_clusters(image, display_box, core, score)
                    if split is None:
                        add_box(display_box)
                    else:
                        pieces, split_proposals = split
                        for piece in pieces:
                            add_box(piece)
                        proposals.extend(split_proposals)
                    continue
            from app.inpaint.smart_fill import closed_flat_island_fill

            # Medium-aux (overview) cores require CTD confirmation; the flat
            # fast-path must not bypass it. Flat acceptance mirrors the CTD
            # path's false-positive gates: score floor, glyph fill bound, and
            # piece evidence on non-small cores; otherwise fall through to CTD.
            flat_hit = None if is_medium_aux else closed_flat_island_fill(image, core)
            if flat_hit is not None:
                _fill_bgr, flat_mask, flat_letters = flat_hit
                flat_ok = (
                    score >= MASKLESS_MIN_SCORE
                    and np.count_nonzero(flat_letters) <= MASKLESS_MAX_LETTER_FILL * flat_letters.size
                    and _passes_glyph_plausibility(
                        image.shape[:2], core, flat_mask, flat_letters, score, is_aux=is_medium_aux,
                    )
                )
                if flat_ok and flat_letters.size > MASKLESS_SMALL_BOX_AREA:
                    flat_ok = (
                        _dark_pieces(image, core) >= MASKLESS_MIN_PIECES
                        or _bright_pieces(image, core) >= MASKLESS_MIN_PIECES
                    )
                if flat_ok:
                    add_box(_text_box(
                        core[0], core[1], core[2], core[3], score, flat_mask, self.source_model, flat_letters,
                        core=core, mask_source=CLOSED_FLAT_MASK,
                    ))
                    continue
            (x1, y1, x2, y2), mask, letters = self._ctd_segment_core(
                image,
                core,
                score,
                is_medium_aux=is_medium_aux,
                is_braille_core=(core in braille_cores),
                gate_confidence=True,
            )
            if not mask.size:
                if not is_medium_aux and score >= MASKLESS_MIN_SCORE:
                    defer_box(core, score, "empty_segmentation")
                continue
            coverage = np.count_nonzero(mask) / mask.size
            dense = fills_rectangle(mask)
            if coverage >= MASKLESS_MIN_COVERAGE and not dense:
                if is_medium_aux and score < NATIVE_AUX_STRICT_CONF and not _has_strong_aux_letter_evidence(letters, mask.size):
                    continue
                if not _passes_glyph_plausibility(image.shape[:2], (x1, y1, x2, y2), mask, letters, score, is_aux=is_medium_aux):
                    continue
                add_segmented((x1, y1, x2, y2), score, mask, letters, core)
                continue
            if (
                (not is_medium_aux and score >= ENHANCED_CTD_MIN_SCORE)
                or (is_medium_aux and score >= ENHANCED_CTD_AUX_MIN_SCORE)
            ):
                enhanced = _enhanced_letter_mask(image, core)
                if enhanced is not None:
                    rect, enhanced_mask, enhanced_letters = enhanced
                    if _passes_glyph_plausibility(image.shape[:2], rect, enhanced_mask, enhanced_letters, score, is_aux=is_medium_aux):
                        add_segmented(rect, score, enhanced_mask, enhanced_letters, core)
                    continue
            if is_medium_aux or score < MASKLESS_MIN_SCORE:
                continue

            crop = image[y1:y2, x1:x2]
            if not dense or letters is None or not 8 <= np.count_nonzero(letters) <= 0.45 * mask.size:
                letters = flat_background_ink(crop)
            local_mask = expand_local_ink(letters) if letters is not None else None
            if local_mask is not None and not fills_rectangle(local_mask):
                if not _passes_glyph_plausibility(
                    image.shape[:2], (x1, y1, x2, y2), local_mask, letters, score, is_aux=is_medium_aux,
                ):
                    continue
                add_box(_text_box(
                    x1, y1, x2, y2, score, local_mask, self.source_model, letters, core=core, mask_source=LOCAL_INK_MASK,
                ))
                continue

            rect = (x1, y1, x2, y2)
            small = mask.size <= MASKLESS_SMALL_BOX_AREA
            if not small:
                dark = _dark_pieces(image, rect)
                bright = _bright_pieces(image, rect)
                if dark < MASKLESS_MIN_PIECES and bright < MASKLESS_MIN_PIECES:
                    if dark == 0 and bright == 0:
                        defer_box(core, score, "insufficient_glyph_components")
                    continue
            defer_box(core, score, "missing_glyph_mask")
        clean_boxes = [b for b in boxes if _passes_anti_junk(b, image=image)]
        kept = [
            part
            for box in clean_boxes
            for piece in _split_blocks(box, image=image)
            for part in _split_sideways(piece, image=image)
        ]

        def _box_overlap_share(a: BubbleBox, b: BubbleBox) -> float:
            ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
            ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = (ix2 - ix1) * (iy2 - iy1)
            min_area = min(max(1, (a.x2 - a.x1) * (a.y2 - a.y1)), max(1, (b.x2 - b.x1) * (b.y2 - b.y1)))
            return inter / min_area

        rescued = [
            rb for rb in self._rescue_boxes(image, kept)
            if _passes_anti_junk(rb, image=image)
        ]
        final = kept + rescued
        _attach_bubble_masks(image, final)
        _attach_solo_obbs(final)
        filtered_proposals = [
            prop for prop in apply_final_nms(proposals)
            if not any(_box_overlap_share(prop, fb) >= 0.5 for fb in final)
        ]
        return _cross_group_nms(final + filtered_proposals)

    def leftover_boxes(self, clean: np.ndarray, targets) -> list[BubbleBox]:
        boxes = []
        for t in targets:
            source = getattr(t, "mask_source", "")
            bmask = getattr(t, "bubble_mask", None)
            has_verified_bubble = isinstance(bmask, dict) and bmask.get("kind") == "bubble" and bool(bmask.get("rows"))
            if source in PRECISE_INK_MASK_SOURCES and source != CLOSED_FLAT_MASK:
                continue
            if source == "border_protected_display" and not has_verified_bubble:
                continue
            if still_reads(clean, (t.x1, t.y1, t.x2, t.y2)):
                (x1, y1, x2, y2), mask = letter_mask(clean, (t.x1, t.y1, t.x2, t.y2))
                if not mask.any():
                    continue
                target_mask = getattr(t, "mask", None)
                target_h, target_w = t.y2 - t.y1, t.x2 - t.x1
                if (
                    target_mask is not None
                    and target_mask.shape == (target_h, target_w)
                    and np.any(target_mask > 0)
                ):
                    support_k = max(13, min(25, int(round(max(12.0, target_h * 0.22))) | 1))
                    support = cv2.dilate(
                        (target_mask > 0).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (support_k, support_k)),
                    ) > 0
                    if has_verified_bubble:
                        # Also allow pass-2 recovery anywhere inside the eroded bubble interior
                        # (catches missed upper/edge lines in large spiky shout bubbles).
                        from app.detector.bubble_mask import bubble_mask_crop
                        b_crop = bubble_mask_crop(bmask, (t.x1, t.y1, t.x2, t.y2))
                        if b_crop is not None and b_crop.shape == (target_h, target_w):
                            eroded = cv2.erode(
                                (b_crop > 0).astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                            ) > 0
                            support |= eroded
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
                    cand_box = _text_box(
                        x1 + mx1,
                        y1 + my1,
                        x1 + mx2,
                        y1 + my2,
                        t.confidence,
                        mask[my1:my2, mx1:mx2].astype(np.uint8) * 255,
                        self.source_model,
                    )
                    cand_box.bubble_mask = bmask
                    boxes.append(cand_box)
        return boxes

    def page_leftover_boxes(self, clean: np.ndarray) -> list[BubbleBox]:
        """Page-level post-clean rescue (P0): re-scan the cleaned image at low
        confidence (RESCUE_MIN_SCORE=0.10) to catch text blocks missed in pass 1."""
        if clean is None or clean.size == 0:
            return []
        try:
            raw = self.raw_boxes(clean, RESCUE_MIN_SCORE)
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
            boxes.append(_text_box(
                lx1 + mx1,
                ly1 + my1,
                lx1 + mx2,
                ly1 + my2,
                score,
                mask[my1:my2, mx1:mx2].astype(np.uint8) * 255,
                "page_post_clean_rescue",
            ))
        return boxes

    def detect_fast_boxes(self, image: np.ndarray) -> list[BubbleBox]:
        """Fast Kiuyha-only detection with geometric NMS and 0 CTD calls.

        Used before Reader-First Pass 1 so Pass 1 can discard SFX/skip/title
        boxes before CTD segmentation and LaMa/Hybrid AI inpainting ever run.
        """
        started = time.perf_counter()
        raw = self._raw_slice_boxes(image)
        # Fast boxes are Pass-1 proposals; vision is the filter. A hard
        # 0.30 floor above conf_threshold silently dropped real SFX
        # (Academy ch5 p009 0.289, p062 0.277, p063 core 0.276,
        # p065 core 0.282, p069 0.297).
        groups = [
            [int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(b[4])]
            for b in raw
            if float(b[4]) >= self.conf_threshold
        ]
        # page_boxes() routes [RESCUE_MIN_SCORE, PAGE_CONFIDENCE=0.45) to
        # _low_cache. Keep the [conf_threshold, PAGE_CONFIDENCE) band in full
        # (never drop it into a black hole), then cap < conf_threshold rescue
        # proposals at 4/slice.
        low = getattr(self._low_cache, "value", None) or []
        for bx1, by1, bx2, by2, score in sorted(low, key=lambda b: -b[4]):
            if score >= self.conf_threshold:
                if bx2 - bx1 < 15 or by2 - by1 < 10:
                    continue
                groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
        added = 0
        for bx1, by1, bx2, by2, score in sorted(low, key=lambda b: -b[4]):
            if added >= 4 or not (RESCUE_MIN_SCORE <= score < self.conf_threshold):
                continue
            if bx2 - bx1 < 15 or by2 - by1 < 10:
                continue
            area = max(1, (bx2 - bx1) * (by2 - by1))
            if any(
                max(0, min(bx2, g[2]) - max(bx1, g[0]))
                * max(0, min(by2, g[3]) - max(by1, g[1]))
                >= 0.5 * min(area, max(1, (g[2] - g[0]) * (g[3] - g[1])))
                for g in groups
            ):
                continue
            groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
            added += 1
        # Colored UI panel Braille pass: fast mode must not miss colored UI
        # panels that raw Kiuyha skips.
        if image is not None and image.ndim == 3:
            try:
                braille_raw, _ = self._braille_ui_boxes(
                    image,
                    [(g[0], g[1], g[2], g[3], g[4]) for g in groups],
                )
                for bx1, by1, bx2, by2, score in braille_raw:
                    if bx2 > bx1 and by2 > by1:
                        groups.append([int(bx1), int(by1), int(bx2), int(by2), float(score)])
            except Exception:
                pass
        if not groups:
            self._metrics.value = {
                "text_model_ms": (time.perf_counter() - started) * 1000.0,
                "result_boxes": 0,
            }
            return []

        def _min_area_overlap(a: list, b: list) -> float:
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            if inter <= 0:
                return 0.0
            aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
            ba = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            return inter / float(min(aa, ba))

        def _separated_by_wall(a: list, b: list) -> bool:
            if image is None:
                return False
            acx, acy = (a[0] + a[2]) // 2, (a[1] + a[3]) // 2
            bcx, bcy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
            if abs(acx - bcx) >= abs(acy - bcy):
                wx1, wx2 = min(acx, bcx), max(acx, bcx)
                wy1, wy2 = max(a[1], b[1]), min(a[3], b[3])
                if wx2 - wx1 >= 8 and wy2 - wy1 >= 12:
                    mid = (wx1 + wx2) // 2
                    return _has_border_wall(image, wy1, wy2, mid - 6, mid + 6, vertical=True)
            else:
                wy1, wy2 = min(acy, bcy), max(acy, bcy)
                wx1, wx2 = max(a[0], b[0]), min(a[2], b[2])
                if wy2 - wy1 >= 8 and wx2 - wx1 >= 12:
                    mid = (wy1 + wy2) // 2
                    return _has_border_wall(image, mid - 6, mid + 6, wx1, wx2, vertical=False)
            return False

        changed = True
        while changed:
            changed = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    a, b = groups[i], groups[j]
                    if _overlaps(a, b) and (
                        _same_detection(a, b) or _min_area_overlap(a, b) >= 0.55
                    ) and not _separated_by_wall(a, b):
                        groups[i] = [
                            min(a[0], b[0]),
                            min(a[1], b[1]),
                            max(a[2], b[2]),
                            max(a[3], b[3]),
                            max(a[4], b[4]),
                        ]
                        del groups[j]
                        changed = True
                        break
                if changed:
                    break

        boxes = [
            BubbleBox(
                x1, y1, x2, y2, score, None,
                source_model=self.source_model,
                class_name="text",
                semantic_type="free_text",
                mask_source="kiuyha_fast",
                safe_to_inpaint=False,
                ocr_eligible=True,
                source_role="text_proposal",
                core=(x1, y1, x2, y2),
            )
            for x1, y1, x2, y2, score in groups
            if x2 > x1 and y2 > y1
        ]
        if boxes:
            _attach_bubble_masks(image, boxes)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(boxes),
        }
        return boxes

    def _ctd_segment_core(
        self,
        image: np.ndarray,
        core: tuple[int, int, int, int],
        score: float,
        *,
        is_medium_aux: bool = False,
        is_braille_core: bool = False,
        gate_confidence: bool = True,
    ) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray | None]:
        """Shared CTD segmentation chain (upright -> rotated -> opponent -> dark-enhanced)."""
        bw, bh = core[2] - core[0], core[3] - core[1]
        (x1, y1, x2, y2), mask, letters = letter_mask(image, core, with_letters=True)
        normal_lpx = int(np.count_nonzero(letters)) if letters is not None and letters.size else 0
        sparse_ctd = not mask.size or normal_lpx < int(0.16 * bw * bh)
        blind_diagonal = (
            (not mask.size or normal_lpx < 40)
            and min(bw, bh) >= 36
            and 0.55 <= bh / max(1.0, float(bw)) <= 1.85
        )
        rot_allowed = (
            not gate_confidence
            or (not is_medium_aux and score >= self.conf_threshold)
            or (is_medium_aux and score >= 0.50)
            or is_braille_core
        )
        if rot_allowed and ((bh > bw * 1.15 and sparse_ctd) or blind_diagonal):
            rotated = _rotated_letter_mask(image, core)
            if rotated is not None:
                rrect, rmask, rletters = rotated
                rot_lpx = int(np.count_nonzero(rletters))
                if rot_lpx >= max(120, int(normal_lpx * 1.5)):
                    if mask.size and rrect == (x1, y1, x2, y2):
                        mask = np.where((mask > 0) | (rmask > 0), np.uint8(255), np.uint8(0))
                        letters = np.where(
                            ((letters > 0) if letters is not None else False) | (rletters > 0),
                            np.uint8(255), np.uint8(0),
                        )
                    else:
                        (x1, y1, x2, y2), mask, letters = rrect, rmask, rletters
                    normal_lpx = int(np.count_nonzero(letters))
        opp_allowed = not gate_confidence or is_braille_core or score >= self.conf_threshold
        if opp_allowed and (not mask.size or normal_lpx < int(0.16 * bw * bh)):
            opp = _opponent_letter_mask(image, core, try_rotated=is_braille_core or (bh > bw * 1.05))
            if opp is not None:
                orect, omask, oletters = opp
                if int(np.count_nonzero(oletters)) >= max(100, int(normal_lpx * 1.35)):
                    (x1, y1, x2, y2), mask, letters = orect, omask, oletters
        if mask.size:
            coverage = np.count_nonzero(mask) / mask.size
            dense = fills_rectangle(mask)
            enh_allowed = (
                not gate_confidence
                or (not is_medium_aux and score >= ENHANCED_CTD_MIN_SCORE)
                or (is_medium_aux and score >= ENHANCED_CTD_AUX_MIN_SCORE)
            )
            if MASKLESS_MIN_COVERAGE <= coverage < 0.06 and not dense and enh_allowed:
                core_crop = image[core[1]:core[3], core[0]:core[2]]
                if core_crop.size and float(np.median(cv2.cvtColor(core_crop, cv2.COLOR_BGR2GRAY))) < 105.0:
                    enhanced = _enhanced_letter_mask(image, core)
                    if enhanced is not None:
                        erect, emask, eletters = enhanced
                        base_lpx = int(np.count_nonzero(letters)) if letters is not None else 0
                        if int(np.count_nonzero(eletters)) >= max(80, int(base_lpx * 1.4)):
                            (x1, y1, x2, y2), mask, letters = erect, emask, eletters
        return (x1, y1, x2, y2), mask, letters

    def segment_boxes(self, image: np.ndarray, boxes: list[BubbleBox]) -> list[list[BubbleBox]]:
        """Run flat-island fast-path or CTD segmentation ONLY on boxes kept after Pass 1.

        Returns one list per input box (empty where segmentation found no
        mask); a merged display box expands to several pieces.
        """
        from app.inpaint.smart_fill import closed_flat_island_fill

        started = time.perf_counter()
        results: list[list[BubbleBox]] = []
        valid_out: list[BubbleBox] = []
        for src in boxes:
            core = (int(src.x1), int(src.y1), int(src.x2), int(src.y2))
            score = float(getattr(src, "confidence", 1.0) or 1.0)
            bw, bh = core[2] - core[0], core[3] - core[1]
            if bw <= 0 or bh <= 0:
                results.append([])
                continue

            if (
                max(bw, bh) >= OVERVIEW_MIN_LONG
                and min(bw, bh) >= OVERVIEW_MIN_SHORT
                and _is_white_bubble_display(image, core)
            ):
                protected = _white_bubble_display_mask(image, core)
                if protected is not None:
                    (px1, py1, px2, py2), pmask, pletters = protected
                    seg = _text_box(
                        px1, py1, px2, py2, score, pmask, self.source_model, pletters,
                        core=core, mask_source="border_protected_display",
                    )
                    split = self._split_display_clusters(image, seg, core, score)
                    if split is None:
                        results.append([seg])
                        valid_out.append(seg)
                    else:
                        pieces, split_proposals = split
                        results.append(pieces + split_proposals)
                        valid_out.extend(pieces)
                    continue

            flat_hit = closed_flat_island_fill(image, core)
            if flat_hit is not None:
                _fill_bgr, flat_mask, flat_letters = flat_hit
                if (
                    flat_letters.size > 0
                    and np.count_nonzero(flat_letters) <= MASKLESS_MAX_LETTER_FILL * flat_letters.size
                ):
                    seg = _text_box(
                        core[0], core[1], core[2], core[3], score, flat_mask,
                        self.source_model, flat_letters,
                        core=core, mask_source=CLOSED_FLAT_MASK,
                    )
                    results.append([seg])
                    valid_out.append(seg)
                    continue

            (x1, y1, x2, y2), mask, letters = self._ctd_segment_core(
                image, core, score, gate_confidence=False,
            )
            chosen_mask_source = "text_segmenter"
            coverage = (
                float(np.count_nonzero(mask)) / mask.size
                if mask is not None and mask.size else 0.0
            )
            fragment_mask = _is_fragment_letters_mask(letters, (x1, y1, x2, y2), core)
            if coverage < 0.02 or fragment_mask or (mask is not None and mask.size and fills_rectangle(mask)):
                # Fragment/empty/rect-fill CTD mask (common on styled/outlined SFX
                # over art): try enhanced + opponent masks (merging when on the same
                # rect so multi-stroke SFX recovers full coverage), then fall
                # through to flat_background_ink if still weak.
                for cand in (
                    _enhanced_letter_mask(image, core),
                    _opponent_letter_mask(image, core, try_rotated=True) if fragment_mask else None,
                ):
                    if (
                        cand is None
                        or cand[1] is None or not cand[1].size
                        or cand[2] is None or not np.any(cand[2])
                        or fills_rectangle(cand[1])
                    ):
                        continue
                    crect, cmask, cletters = cand
                    cand_cov = float(np.count_nonzero(cmask)) / max(1, cmask.size)
                    if (
                        mask is not None and mask.size
                        and not fills_rectangle(mask)
                        and crect == (x1, y1, x2, y2)
                    ):
                        union_mask = ((mask > 0) | (cmask > 0)).astype(np.uint8) * 255
                        union_letters = (
                            ((letters > 0) if letters is not None else False) | (cletters > 0)
                        )
                        if not fills_rectangle(union_mask):
                            mask, letters = union_mask, union_letters
                            coverage = float(np.count_nonzero(mask)) / max(1, mask.size)
                            chosen_mask_source = "text_segmenter"
                            continue
                    if cand_cov > coverage or (mask is not None and mask.size and fills_rectangle(mask)):
                        (x1, y1, x2, y2), mask, letters = crect, cmask, cletters
                        coverage = cand_cov
                        chosen_mask_source = "text_segmenter"
                fragment_mask = _is_fragment_letters_mask(letters, (x1, y1, x2, y2), core)
                if coverage < 0.02 or fragment_mask or (mask is not None and mask.size and fills_rectangle(mask)):
                    crop = image[core[1]:core[3], core[0]:core[2]]
                    ink = flat_background_ink(crop)
                    local = expand_local_ink(ink) if ink is not None else None
                    if (
                        local is not None and not fills_rectangle(local)
                        and ink is not None and np.any(ink)
                        and (
                            float(np.count_nonzero(local)) / max(1, local.size) > coverage
                            or (mask is not None and mask.size and fills_rectangle(mask))
                        )
                    ):
                        (x1, y1, x2, y2), mask, letters = core, local, ink
                        coverage = float(np.count_nonzero(mask)) / max(1, mask.size)
                        chosen_mask_source = LOCAL_INK_MASK
            if (
                mask is not None and mask.size
                and letters is not None and letters.any()
                and fills_rectangle(mask)
                and not fills_rectangle(letters)
            ):
                cand = expand_local_ink(letters)
                mask = cand if not fills_rectangle(cand) else (letters.astype(np.uint8) * 255)
                chosen_mask_source = LOCAL_INK_MASK
            severe_fragment = (
                mask is not None and mask.size
                and letters is not None and letters.any()
                and not fills_rectangle(mask)
                and _is_severe_sfx_fragment(image, core, (x1, y1, x2, y2), mask, letters)
            )
            if (
                mask is not None and mask.size
                and letters is not None and letters.any()
                and not fills_rectangle(mask)
                and not severe_fragment
            ):
                seg = _text_box(
                    x1, y1, x2, y2, score,
                    (mask > 0).astype(np.uint8) * 255,
                    self.source_model,
                    (letters > 0),
                    core=core,
                    mask_source=chosen_mask_source,
                )
                seg = _clamp_to_core(seg, core)
                results.append([seg])
                valid_out.append(seg)
            else:
                # Explicit deferred proposal, not silence: keep the
                # piece so the blocker carries geometry + reason
                # (page_processing flags missing_glyph_mask / fragment_glyph_mask
                # BEFORE LaMa smears a tiny corner of an uncleaned SFX).
                results.append([BubbleBox(
                    core[0], core[1], core[2], core[3], score, None,
                    source_model=self.source_model,
                    class_name="text", semantic_type="free_text",
                    mask_source="kiuyha_fast", safe_to_inpaint=False,
                    ocr_eligible=True, needs_review=True,
                    source_role="text_proposal",
                    deferred_reason="fragment_glyph_mask" if severe_fragment else "missing_glyph_mask",
                    core=core,
                )])

        if valid_out:
            _attach_bubble_masks(image, valid_out)
            _attach_solo_obbs(valid_out)
        self._metrics.value = {
            "text_model_ms": (time.perf_counter() - started) * 1000.0,
            "result_boxes": len(valid_out),
        }
        return results

    def detect(self, image: np.ndarray) -> list[BubbleBox]:
        started = time.perf_counter()
        boxes = self.text_boxes(image)
        self._metrics.value = {"text_model_ms": (time.perf_counter() - started) * 1000.0, "result_boxes": len(boxes)}
        return boxes

    def last_metrics(self) -> dict[str, float | int]:
        return dict(getattr(self._metrics, "value", {}) or {})
