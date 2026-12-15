"""Extract pre-NMS candidates + ROI features + GT labels from darkmix6.

Per image: letterbox 1280 (app geometry) -> exposed nextleg session ->
pre-NMS candidates (conf>=0.25, topK 300) -> ROI features -> label vs YOLO
GT: real (best IoU>=0.3, gt_id=argmax), fragment-positive (inter/GT>=0.15
and inter/cand>=0.5 -> that GT), false (IoU<0.1 vs all GT), ignore else.

Splits: train (fit) / holdout (series-grouped 1/7 of train, threshold sweep
only) / val (darkmix6 val 45, threshold sweep only). Series key = filename
stem prefix before the first separator run of digits/underscore grouping:
stem split on '_' first token; deterministic hash%7==0 -> holdout.

Output: shards.npz (feats f16, boxes, conf, label, gt_id, img_idx, split)
+ extract_summary.json. Streaming per image; memory-bounded.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import emb_common as ec

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def series_key(stem):
    tok = stem.replace("-", "_").split("_")[0]
    return tok or stem


def is_holdout(stem):
    return int(hashlib.md5(series_key(stem).encode()).hexdigest(), 16) % 7 == 0


def load_gt(label_path, w, h):
    gts = []
    if not label_path.exists():
        return gts
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        gts.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return gts


def label_candidates(cand_img, gts):
    """cand_img: [N,5] image coords. Returns label array: >=0 gt_id real,
    -1 false, -2 ignore; plus best_iou array."""
    n = len(cand_img)
    label = np.full(n, -2, np.int32)
    best_iou = np.zeros(n, np.float32)
    if n == 0:
        return label, best_iou
    if not gts:
        return np.full(n, -1, np.int32), best_iou
    for i in range(n):
        c = cand_img[i, :4]
        ca = max(1.0, (c[2] - c[0]) * (c[3] - c[1]))
        best_g, best_v, frag_g, frag_v = -1, 0.0, -1, 0.0
        for gi, g in enumerate(gts):
            v = ec.iou(c, g)
            if v > best_v:
                best_v, best_g = v, gi
            inter = ec.inter_area(c, g)
            ga = max(1.0, (g[2] - g[0]) * (g[3] - g[1]))
            if inter / ga >= 0.15 and inter / ca >= 0.5 and inter / ga > frag_v:
                frag_v, frag_g = inter / ga, gi
        best_iou[i] = best_v
        if best_v >= 0.3:
            label[i] = best_g
        elif frag_g >= 0:
            label[i] = frag_g
        elif best_v < 0.1:
            label[i] = -1
    return label, best_iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="darkmix6 root (images/{train,val})")
    ap.add_argument("--exposed-onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    import cv2
    import onnxruntime as ort

    sess = ort.InferenceSession(args.exposed_onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    neck_idx = [out_names.index(n) for n in ec.NECK_TENSORS]
    print("outputs:", out_names, flush=True)

    data = Path(args.data_dir)
    rows = {"feats": [], "boxes": [], "label": [], "best_iou": [], "img_idx": [], "split": []}
    images_meta = []
    t0 = time.time()
    img_idx = 0
    for split_name, limit in (("train", args.limit_train), ("val", args.limit_val)):
        files = sorted(p for p in (data / "images" / split_name).rglob("*")
                       if p.suffix.lower() in IMG_EXTS)
        if limit:
            files = files[:limit]
        print(f"{split_name}: {len(files)} images", flush=True)
        for k, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is None:
                print(f"WARN unreadable {f}", flush=True)
                continue
            h, w = img.shape[:2]
            blob, scale, pad_x, pad_y = ec.letterbox(img, (1280, 1280))
            outs = sess.run(None, {in_name: blob})
            cand = ec.decode_pre_nms(outs[0], args.conf)
            split = "val" if split_name == "val" else ("holdout" if is_holdout(f.stem) else "train")
            gts = load_gt(data / "labels" / split_name / (f.stem + ".txt"), w, h)
            images_meta.append({"idx": img_idx, "file": f.name, "split": split,
                                "series": series_key(f.stem), "w": w, "h": h,
                                "gt": [[round(float(v), 1) for v in g] for g in gts]})
            if cand is None or len(cand) == 0:
                img_idx += 1
                continue
            neck = [outs[i][0] for i in neck_idx]
            feats = ec.roi_features(neck, cand)
            cand_img = np.array(ec.canvas_to_image(cand, scale, pad_x, pad_y, w, h), np.float32)
            # canvas_to_image may drop degenerate boxes; realign feats by re-decoding kept set:
            # kept rows are a prefix-preserving filter, recompute mask identically:
            kept_mask = []
            for x1, y1, x2, y2, s in cand:
                bx1 = int(max(0.0, (x1 - pad_x) / scale)); by1 = int(max(0.0, (y1 - pad_y) / scale))
                bx2 = int(min(float(w), np.ceil((x2 - pad_x) / scale)))
                by2 = int(min(float(h), np.ceil((y2 - pad_y) / scale)))
                kept_mask.append(bx2 > bx1 and by2 > by1)
            kept_mask = np.array(kept_mask, bool)
            feats = feats[kept_mask]
            cand = cand[kept_mask]
            # GT in image coords; cand_img aligned with feats rows
            label, biou = label_candidates(cand_img, gts)
            rows["feats"].append(feats.astype(np.float16))
            rows["boxes"].append(cand_img)
            rows["label"].append(label)
            rows["best_iou"].append(biou)
            rows["img_idx"].append(np.full(len(feats), img_idx, np.int32))
            rows["split"].append(np.full(len(feats), {"train": 0, "holdout": 1, "val": 2}[split], np.int32))
            img_idx += 1
            if (k + 1) % 100 == 0:
                print(f"  {split_name} {k+1}/{len(files)} elapsed={time.time()-t0:.0f}s", flush=True)

    def cat(key, dt):
        return np.concatenate(rows[key]).astype(dt) if rows[key] else np.zeros((0,), dt)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "shards.npz",
        feats=cat("feats", np.float16), boxes=cat("boxes", np.float32),
        label=cat("label", np.int32), best_iou=cat("best_iou", np.float32),
        img_idx=cat("img_idx", np.int32), split=cat("split", np.int32))
    (out / "images.json").write_text(json.dumps(images_meta, indent=1))
    lab = cat("label", np.int32)
    spl = cat("split", np.int32)
    summary = {
        "n_images": len(images_meta), "n_cand": int(len(lab)),
        "by_split": {s: int((spl == i).sum()) for i, s in enumerate(["train", "holdout", "val"])},
        "real": int((lab >= 0).sum()), "false": int((lab == -1).sum()), "ignore": int((lab == -2).sum()),
        "images_by_split": {s: sum(1 for m in images_meta if m["split"] == s)
                            for s in ("train", "holdout", "val")},
        "secs": round(time.time() - t0, 1),
    }
    (out / "extract_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
