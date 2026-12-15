"""Kiuyha embedding leg: shared decode / ROI-pool / merge-suppress / metrics.

Design (user order 2026-12-15): production nextleg ONNX with neck tensors
exposed as extra outputs (weights untouched) -> per-candidate ROI features
(mean+max pool over P3/P4/P5 neck maps, 896-d) -> small MLP embedding
(dim 64) trained contrastively on darkmix6 -> affinity merge (union) +
null-prototype false-box suppression -> standard NMS -> unchanged F2 S4.

Candidate definition: pre-NMS decode of output0, conf >= conf_threshold,
static top-K=300 by conf. The post-embedding NMS replicates the app's
_rows() exactly (cv2.dnn.NMSBoxes, same conf + NMS_IOU), so embedding-off
is box-identical to production (asserted in smoke).
"""
import math

import numpy as np

NECK_TENSORS = [
    "/model.15/cv2/act/Mul_output_0",  # P3 stride 8,  C=64
    "/model.18/cv2/act/Mul_output_0",  # P4 stride 16, C=128
    "/model.21/cv2/act/Mul_output_0",  # P5 stride 32, C=256
]
NECK_STRIDES = [8, 16, 32]
FEAT_DIM = 2 * (64 + 128 + 256)  # mean+max per scale = 896
TOPK = 300
LETTERBOX_VALUE = 114
STRIDE = 32


def expose_neck(base_onnx, out_onnx):
    """Copy base ONNX adding neck tensors as graph outputs. Weights untouched."""
    import onnx
    from onnx import helper

    m = onnx.load(str(base_onnx))
    have = {o.name for o in m.graph.output}
    for n in NECK_TENSORS:
        if n not in have:
            m.graph.output.append(helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
    onnx.save(m, str(out_onnx))
    return str(out_onnx)


def letterbox(image, fixed):
    """Exact copy of KiuyhaTextDetector._run_raw_boxes canvas construction."""
    import cv2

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
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return blob, scale, pad_x, pad_y


def decode_pre_nms(output, conf_threshold, topk=TOPK):
    """Pre-NMS candidates in canvas coords: (x1,y1,x2,y2,conf) float32 [N,5].

    Mirrors _rows() decoding (single-class [1,5,33600] path) minus the NMS.
    Returns None for the end2end [.,.,6] contract (caller falls back)."""
    output = np.asarray(output)
    if output.ndim == 3 and output.shape[-1] == 6:
        return None
    preds = output.reshape(output.shape[-2], output.shape[-1]).T
    scores = preds[:, 4:].max(axis=1)
    keep = scores >= conf_threshold
    preds, scores = preds[keep], scores[keep]
    if not len(preds):
        return np.zeros((0, 5), np.float32)
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    cand = np.concatenate([boxes, scores[:, None]], axis=1).astype(np.float32)
    if len(cand) > topk:
        cand = cand[np.argsort(-cand[:, 4])[:topk]]
    return cand


def nms_boxes(cand, conf_threshold, nms_iou):
    """App-identical NMS over canvas-coord candidates [N,5] -> kept rows."""
    import cv2

    if not len(cand):
        return cand.reshape(0, 5)
    w = cand[:, 2] - cand[:, 0]
    h = cand[:, 3] - cand[:, 1]
    picked = cv2.dnn.NMSBoxes(
        np.stack([cand[:, 0], cand[:, 1], w, h], axis=1).tolist(),
        cand[:, 4].tolist(), conf_threshold, nms_iou)
    picked = np.asarray(picked, dtype=int).reshape(-1)
    return cand[picked]


def canvas_to_image(rows, scale, pad_x, pad_y, w, h):
    """Exact copy of _run_raw_boxes box mapping."""
    boxes = []
    for x1, y1, x2, y2, score in rows:
        bx1 = int(max(0.0, (x1 - pad_x) / scale))
        by1 = int(max(0.0, (y1 - pad_y) / scale))
        bx2 = int(min(float(w), math.ceil((x2 - pad_x) / scale)))
        by2 = int(min(float(h), math.ceil((y2 - pad_y) / scale)))
        if bx2 > bx1 and by2 > by1:
            boxes.append((bx1, by1, bx2, by2, float(score)))
    return boxes


def roi_features(neck_maps, cand_canvas):
    """ROI mean+max pool per neck scale. neck_maps: list of [C,H,W] arrays
    (batch stripped). cand_canvas: [N,5] canvas coords. Returns [N,896]."""
    n = len(cand_canvas)
    out = np.zeros((n, FEAT_DIM), np.float32)
    if n == 0:
        return out
    off = 0
    for fmap, stride in zip(neck_maps, NECK_STRIDES):
        c, fh, fw = fmap.shape
        for i in range(n):
            x1, y1, x2, y2 = cand_canvas[i, :4]
            fx1 = int(min(max(math.floor(x1 / stride), 0), fw - 1))
            fy1 = int(min(max(math.floor(y1 / stride), 0), fh - 1))
            fx2 = int(min(max(math.ceil(x2 / stride), fx1 + 1), fw))
            fy2 = int(min(max(math.ceil(y2 / stride), fy1 + 1), fh))
            crop = fmap[:, fy1:fy2, fx1:fx2]
            out[i, off:off + c] = crop.mean(axis=(1, 2))
            out[i, off + c:off + 2 * c] = crop.max(axis=(1, 2))
        off += 2 * c
    return out


def _gap(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return dx, dy


def spatial_ok(a, b, gap_px=32.0, growth_max=2.5):
    """Fragment guard: merge candidates must be spatial neighbours (overlap
    or small gap) and their union must not balloon. Affinity decides, this
    only vetoes cross-page look-alikes."""
    dx, dy = _gap(a, b)
    if dx > gap_px or dy > gap_px:
        return False
    ux1, uy1 = min(a[0], b[0]), min(a[1], b[1])
    ux2, uy2 = max(a[2], b[2]), max(a[3], b[3])
    ua = (ux2 - ux1) * (uy2 - uy1)
    sa = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return ua <= growth_max * max(1.0, sa)


def merge_suppress(cand, emb, null_proto, tau_aff, tau_sup, gap_px=32.0):
    """Embedding merge + false suppression over canvas candidates.

    cand [N,5], emb [N,D] L2-normalized, null_proto [D] normalized.
    Returns (kept [M,5], stats dict with suppressed/merged index detail).

    Partner protection counts only NON-duplicate neighbours (IoU<0.5):
    pre-NMS near-duplicates of a false box must not shield it (NMS removes
    duplicates anyway). Merging is complete-linkage greedy (highest sim
    first; groups merge only if min cross-sim >= tau_aff and the union
    growth guard holds), preventing transitive chain-ballooning."""
    n = len(cand)
    stats = {"n_cand": int(n), "suppressed": [], "merge_groups": []}
    if n == 0:
        return cand.reshape(0, 5), stats
    sim = emb @ emb.T
    cos_null = emb @ null_proto
    partner = np.zeros(n, bool)
    best_neighbour = np.full(n, -1.0)
    for i in range(n):
        for j in range(i + 1, n):
            if iou(cand[i, :4], cand[j, :4]) >= 0.5:
                continue
            best_neighbour[i] = max(best_neighbour[i], float(sim[i, j]))
            best_neighbour[j] = max(best_neighbour[j], float(sim[i, j]))
            if sim[i, j] >= tau_aff and spatial_ok(cand[i], cand[j], gap_px):
                partner[i] = partner[j] = True
    keep = np.ones(n, bool)
    for i in range(n):
        # suppress only when null affinity beats the nearest real-cluster
        # affinity (task formulation) and no fragment partner supports it
        if cos_null[i] >= tau_sup and cos_null[i] > best_neighbour[i] and not partner[i]:
            keep[i] = False
            stats["suppressed"].append(
                {"i": int(i), "box": [round(float(v), 1) for v in cand[i, :4]],
                 "conf": round(float(cand[i, 4]), 3), "cos_null": round(float(cos_null[i]), 3)})
    alive = [i for i in range(n) if keep[i]]
    groups = [[i] for i in alive]

    def union_box(idxs):
        b = cand[idxs]
        return (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max())

    def growth_ok(idxs):
        ub = union_box(idxs)
        ua = (ub[2] - ub[0]) * (ub[3] - ub[1])
        sa = sum((cand[k, 2] - cand[k, 0]) * (cand[k, 3] - cand[k, 1]) for k in idxs)
        return ua <= 2.5 * max(1.0, sa)

    pairs = sorted(((float(sim[i, j]), i, j) for i in alive for j in alive if i < j),
                   reverse=True)
    for s, i, j in pairs:
        if s < tau_aff:
            break
        gi = next(g for g in groups if i in g)
        gj = next(g for g in groups if j in g)
        if gi is gj:
            continue
        if min(float(sim[a, b]) for a in gi for b in gj) < tau_aff:
            continue
        if not all(spatial_ok(cand[a], cand[b], gap_px) or iou(cand[a, :4], cand[b, :4]) >= 0.5
                   for a in gi for b in gj):
            continue
        merged_g = gi + gj
        if not growth_ok(merged_g):
            continue
        groups.remove(gi)
        groups.remove(gj)
        groups.append(merged_g)
    out = []
    for idxs in groups:
        if len(idxs) == 1:
            out.append(cand[idxs[0]])
        else:
            b = cand[idxs]
            merged = np.array([b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(),
                               b[:, 4].max()], np.float32)
            out.append(merged)
            stats["merge_groups"].append(
                {"members": [int(k) for k in idxs],
                 "boxes": [[round(float(v), 1) for v in cand[k, :4]] for k in idxs],
                 "union": [round(float(v), 1) for v in merged[:4]],
                 "min_sim": round(float(min(sim[a, b] for a in idxs for b in idxs if a < b)), 3)})
    kept = np.stack(out).astype(np.float32) if out else np.zeros((0, 5), np.float32)
    stats["n_kept_pre_nms"] = int(len(kept))
    return kept, stats


# ------------------------------------------------------------------- metrics
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1.0, ua + ub - inter)


def inter_area(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def cover_frac(box, preds):
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return 0.0
    m = np.zeros((h, w), bool)
    for p in preds:
        ix1, iy1 = max(x1, int(p[0])) - x1, max(y1, int(p[1])) - y1
        ix2, iy2 = min(x2, int(p[2])) - x1, min(y2, int(p[3])) - y1
        if ix2 > ix1 and iy2 > iy1:
            m[iy1:iy2, ix1:ix2] = True
    return float(m.mean())


def fragmentation_per_gt(gt_boxes, preds):
    """Per-GT excess pred count: preds counting as contributors when they
    cover >=30% of their own area inside the GT (fragment) or IoU>=0.1.
    excess = max(0, contributors-1) for GTs with >=1 contributor."""
    rows = []
    for g in gt_boxes:
        ga = max(1.0, (g[2] - g[0]) * (g[3] - g[1]))
        contrib = 0
        for p in preds:
            pa = max(1.0, (p[2] - p[0]) * (p[3] - p[1]))
            inter = inter_area(g, p)
            if inter / pa >= 0.3 or inter / max(1.0, ga + pa - inter) >= 0.1:
                contrib += 1
        rows.append({"contrib": contrib, "excess": max(0, contrib - 1) if contrib else 0,
                     "cover": round(cover_frac(g, preds), 4)})
    return rows


def fp_count(gt_text_boxes, preds):
    """FP pred: no GT text box with overlap-share>=0.1 of pred area and
    pred centre outside every GT text box."""
    n = 0
    for p in preds:
        pa = max(1.0, (p[2] - p[0]) * (p[3] - p[1]))
        cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        hit = False
        for g in gt_text_boxes:
            if inter_area(g, p) / pa >= 0.1 or (g[0] <= cx <= g[2] and g[1] <= cy <= g[3]):
                hit = True
                break
        n += 0 if hit else 1
    return n
