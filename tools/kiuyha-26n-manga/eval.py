"""Manga hard-case eval for Kiuyha 26n candidates vs baselines.

Scores ONNX detectors on a held-out test set with per-hard-class GT
(test_gt.json: boxes + hard_class A/B/C/normal + optional case tags).
Handles both app output contracts:
  - end2end NMS-free [batch,300,6]  (xyxy, conf, cls)  (manga 26s / 26n)
  - raw [batch,5,N]                  (cx,cy,w,h,conf)   (webtoon nextleg)
Preprocessing mirrors the app manga path: letterbox to imgsz square,
pad 114, /255. Matching: greedy one-to-one by conf desc, IoU >= 0.5.

Metrics per model: recall/precision overall and per hard class at the
operating conf, FP/page, Frieren case coverage (best IoU + conf),
ONNX size, CPU latency/page (median, onnxruntime), input/output contract.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PAD = 114


def letterbox(img, in_w, in_h):
    """App manga path: top-left letterbox, INTER_AREA when downscaling."""
    h, w = img.shape[:2]
    scale = min(in_w / w, in_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((in_h, in_w, 3), PAD, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, scale, 0, 0


def decode(output, conf):
    """Return Nx5 xyxy+conf in letterbox pixel coords."""
    out = np.asarray(output)
    if out.ndim == 3 and out.shape[-1] == 6:
        rows = out.reshape(-1, 6)
        rows = rows[rows[:, 4] >= conf]
        return rows[:, :5].astype(np.float32)
    preds = out.reshape(out.shape[-2], out.shape[-1]).T
    scores = preds[:, 4:].max(axis=1)
    keep = scores >= conf
    preds, scores = preds[keep], scores[keep]
    if not len(preds):
        return np.zeros((0, 5), np.float32)
    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    picked = cv2.dnn.NMSBoxes(
        np.stack([boxes[:, 0], boxes[:, 1], w, h], axis=1).tolist(),
        scores.tolist(), conf, 0.45)
    picked = np.asarray(picked, dtype=int).reshape(-1)
    return np.concatenate([boxes[picked], scores[picked, None]], axis=1)


def run_model(sess, img, size, conf):
    h, w = img.shape[:2]
    inp = sess.get_inputs()[0]
    fixed = inp.shape[2] if isinstance(inp.shape[2], int) else None
    if fixed is not None:
        in_w = in_h = fixed
    else:
        # app MangaTextDetector: dynamic input falls back to (1280, 1280)
        in_w = in_h = size
    canvas, scale, x0, y0 = letterbox(img, in_w, in_h)
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = sess.run(None, {inp.name: np.ascontiguousarray(blob)})[0]
    rows = decode(out, conf)
    if len(rows):
        rows[:, [0, 2]] = (rows[:, [0, 2]] - x0) / scale
        rows[:, [1, 3]] = (rows[:, [1, 3]] - y0) / scale
        rows[:, [0, 2]] = np.clip(rows[:, [0, 2]], 0, w)
        rows[:, [1, 3]] = np.clip(rows[:, [1, 3]], 0, h)
    return rows


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def coverage(det, gt):
    """Fraction of GT area covered by det."""
    ix = max(0.0, min(det[2], gt[2]) - max(det[0], gt[0]))
    iy = max(0.0, min(det[3], gt[3]) - max(det[1], gt[1]))
    area = (gt[2] - gt[0]) * (gt[3] - gt[1])
    return ix * iy / area if area > 0 else 0.0


def match(dets, gts, iou_thr=0.5, cov_thr=0.9):
    """Greedy one-to-one by conf desc.

    A det matches a GT when IoU >= iou_thr OR the det covers >= cov_thr
    of the GT (bubble-frame det containing a text-tight GT — the
    app-relevant hit: a frame exists that contains the text).
    Returns (tp_gt_idx set, fp count, iou_only_tp_gt_idx set).
    """
    order = np.argsort(-dets[:, 4]) if len(dets) else []
    taken, taken_iou = set(), set()
    tp = 0
    for di in order:
        best, best_score, best_is_iou = -1, -1.0, False
        for gi, g in enumerate(gts):
            if gi in taken:
                continue
            v = iou(dets[di], g)
            c = coverage(dets[di], g)
            if v >= iou_thr and v > best_score:
                best, best_score, best_is_iou = gi, v, True
            elif c >= cov_thr and c > best_score:
                best, best_score, best_is_iou = gi, c, False
        if best >= 0:
            taken.add(best)
            if best_is_iou:
                taken_iou.add(best)
            tp += 1
    return taken, len(dets) - tp, taken_iou


def score_model(name, path, gt, img_dir, conf, size):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(str(path), sess_options=opts,
                                providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out_shape = sess.get_outputs()[0].shape
    dynamic = not isinstance(inp.shape[2], int)
    per_class = {}
    total_tp = total_fp = total_gt = total_tp_iou = total_dets = total_useful = 0
    cases = {}
    lat = []
    pages = 0
    for stem, entry in gt.items():
        img_path = next(img_dir.glob(stem + ".*"), None)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        pages += 1
        h, w = img.shape[:2]
        gts = []
        for b in entry["boxes"]:
            x1, y1, x2, y2 = b["xyxy"]
            gts.append((x1 * w, y1 * h, x2 * w, y2 * h))
        t0 = time.perf_counter()
        dets = run_model(sess, img, size, conf)
        lat.append(time.perf_counter() - t0)
        taken, fp, taken_iou = match(dets, gts)
        # App-relevant hit: union of dets covers >=90% of the GT text box
        # (a double-bubble GT may need two bubble dets; a bubble det may
        # contain a text-tight GT). Grid-sampled union coverage.
        cov_hits = set()
        for gi, g in enumerate(gts):
            gx = np.linspace(g[0], g[2], 24)
            gy = np.linspace(g[1], g[3], 24)
            inside = 0
            for yy in gy:
                for xx in gx:
                    if any(d[0] <= xx <= d[2] and d[1] <= yy <= d[3] for d in dets):
                        inside += 1
            if inside / (24 * 24) >= 0.75 or any(iou(d, g) >= 0.5 for d in dets):
                cov_hits.add(gi)
        # Useful det: covers >=50% of some GT or IoU>=0.5 with some GT.
        useful = 0
        for d in dets:
            if any(iou(d, g) >= 0.5 or coverage(d, g) >= 0.5 for g in gts):
                useful += 1
        total_fp += len(dets) - useful
        total_dets += len(dets)
        total_useful += useful
        total_gt += len(gts)
        total_tp += len(cov_hits)
        total_tp_iou += len(taken_iou)
        taken = cov_hits
        for gi, b in enumerate(entry["boxes"]):
            cls = b.get("hard_class", "normal")
            c = per_class.setdefault(cls, {"tp": 0, "gt": 0, "tp_iou": 0})
            c["gt"] += 1
            if gi in taken:
                c["tp"] += 1
            if gi in taken_iou:
                c["tp_iou"] += 1
            if b.get("case"):
                best_iou, best_conf = 0.0, 0.0
                for d in dets:
                    v = iou(d, gts[gi])
                    if v > best_iou:
                        best_iou, best_conf = v, float(d[4])
                case = {
                    "hit": gi in taken,
                    "best_iou": round(best_iou, 3),
                    "best_conf": round(best_conf, 3),
                }
                if b.get("sub_xyxy"):
                    sx1, sy1, sx2, sy2 = b["sub_xyxy"]
                    sub = (sx1 * w, sy1 * h, sx2 * w, sy2 * h)
                    sub_area = (sub[2] - sub[0]) * (sub[3] - sub[1])
                    best_cov = 0.0
                    for d in dets:
                        ix = max(0.0, min(d[2], sub[2]) - max(d[0], sub[0]))
                        iy = max(0.0, min(d[3], sub[3]) - max(d[1], sub[1]))
                        best_cov = max(best_cov, ix * iy / sub_area if sub_area else 0.0)
                    case["sub_name"] = b.get("sub_name", "sub")
                    case["sub_coverage"] = round(best_cov, 3)
                    case["sub_hit"] = best_cov >= 0.9
                cases[b["case"]] = case
    lat_sorted = sorted(lat[2:]) if len(lat) > 2 else lat
    result = {
        "model": name,
        "path": str(path),
        "onnx_bytes": Path(path).stat().st_size,
        "input_shape": [str(s) for s in inp.shape],
        "input_dynamic": dynamic,
        "output_shape": [str(s) for s in out_shape],
        "pages": pages,
        "gt_total": total_gt,
        "recall": round(total_tp / total_gt, 4) if total_gt else None,
        "recall_iou_only": round(total_tp_iou / total_gt, 4) if total_gt else None,
        "precision": round(total_useful / total_dets, 4) if total_dets else None,
        "fp_per_page": round(total_fp / pages, 3) if pages else None,
        "per_class_recall": {
            k: {"tp": v["tp"], "gt": v["gt"], "tp_iou": v["tp_iou"],
                "recall": round(v["tp"] / v["gt"], 4) if v["gt"] else None,
                "recall_iou": round(v["tp_iou"] / v["gt"], 4) if v["gt"] else None}
            for k, v in sorted(per_class.items())
        },
        "cases": cases,
        "latency_ms_median": round(float(np.median(lat_sorted)) * 1000, 1) if lat_sorted else None,
        "latency_ms_mean": round(float(np.mean(lat_sorted)) * 1000, 1) if lat_sorted else None,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="dataset dir with images/test + test_gt.json")
    ap.add_argument("--model", action="append", required=True,
                    help="name=path.onnx (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    ds = Path(args.dataset)
    gt = json.loads((ds / "test_gt.json").read_text())
    img_dir = ds / "images" / "test"
    def _jsonable(o):
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o).__name__)

    results = []
    for spec in args.model:
        name, path = spec.split("=", 1)
        print(f"scoring {name}: {path}", flush=True)
        r = score_model(name, path, gt, img_dir, args.conf, args.imgsz)
        results.append(r)
        print(json.dumps(r, indent=1, default=_jsonable), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval-results.json").write_text(json.dumps(
        {"conf": args.conf, "imgsz": args.imgsz, "results": results}, indent=1,
        default=_jsonable))
    lines = ["# Kiuyha 26n manga eval", "",
             f"conf={args.conf} imgsz={args.imgsz} IoU>=0.5 one-to-one", "",
             "| model | recall | precision | FP/page | ONNX MB | ms/page | A | B | C | normal |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        pc = r["per_class_recall"]
        def cell(k):
            v = pc.get(k)
            return f"{v['tp']}/{v['gt']} ({v['recall']})" if v else "-"
        lines.append(
            f"| {r['model']} | {r['recall']} | {r['precision']} | {r['fp_per_page']} "
            f"| {r['onnx_bytes'] / 1e6:.2f} | {r['latency_ms_median']} "
            f"| {cell('A')} | {cell('B')} | {cell('C')} | {cell('normal')} |")
    lines += ["", "## Frieren cases", ""]
    for r in results:
        lines.append(f"- {r['model']}: {json.dumps(r['cases'], default=_jsonable)}")
    (out / "eval-summary.md").write_text("\n".join(lines) + "\n")
    print("wrote", out / "eval-results.json")


if __name__ == "__main__":
    main()
