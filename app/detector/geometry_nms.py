"""Detector geometry, OBB attachment, bubble-mask splitting, and cross-group NMS."""
from __future__ import annotations

import math

import cv2
import numpy as np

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
from app.detector.ctd_mask import letter_mask
from app.knobs import knob
from app.parameters import KIUYHA_F2_ALLNMS_IOU, KIUYHA_F2_ALLNMS_OVERLAP_SHARE

SAME_DETECTION_IOU = 0.85
JOIN_STACK_GAP = 0.2
JOIN_STACK_CENTRE = 0.15
OBB_AREA_GAIN_MAX_RATIO = 0.88
BLOCK_GAP = knob("detect.block_gap")
BLOCK_OFFSET = knob("detect.block_offset")
BLOCK_SPACING = knob("detect.block_spacing")
BLOCK_MIN_WIDTH = knob("detect.block_min_width")
BLOCK_LINE_SPREAD = knob("detect.block_line_spread")
UNION_SHARE = knob("detect.union_share")
SAME_LINE = knob("detect.same_line")
SAME_LINE_X = knob("detect.same_line_x")
NMS_IOU = knob("detect.nms_iou")
MASKLESS_DARK_DROP = 25
RESCUE_WORD_MAX_W = 80
RESCUE_WORD_MAX_H = 35
RESCUE_WORD_MIN_AREA = 100
RESCUE_WORD_MIN_FILL = 0.35
RESCUE_WORD_MIN_ASPECT = 2.0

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

