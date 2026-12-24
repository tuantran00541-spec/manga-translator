"""Held-out val mask gate: candidate vs init ONNX, paired, same entries.

Metric (NOT the deep-dig 80-box probe): pixel F1/IoU/precision/recall of
prob>threshold against the independent ink-mask GT on the chapter-disjoint
val split of the SFX mask dataset, at native crop size (pad to multiple of
64, scale 1.0 — production _prob geometry for these crop sizes).
ghost_fp = FP pixels farther than 3px from any GT ink, as a share of all
predicted-positive pixels (art-bleed proxy). Reports micro (pixel-pooled)
and macro (per-entry mean) numbers per model, plus candidate-minus-init.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def prob(sess, img):
    h, w = img.shape[:2]
    im = cv2.copyMakeBorder(img, 0, (-h) % 64, 0, (-w) % 64,
                            cv2.BORDER_REPLICATE)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
         .transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
    return sess.run(None, {"images": x})[0][0, 0][:h, :w]


def evaluate(sess, entries, data_dir, threshold):
    tp = fp = fn = tn = ghost = 0
    per_entry_f1, per_entry_iou = [], []
    by_type = {}
    for e in entries:
        img = cv2.imread(str(data_dir / e["crop"]), cv2.IMREAD_COLOR)
        gt = cv2.imread(str(data_dir / e["mask"]),
                        cv2.IMREAD_GRAYSCALE) > 0
        pred = prob(sess, img) > threshold
        e_tp = int((pred & gt).sum())
        e_fp = int((pred & ~gt).sum())
        e_fn = int((~pred & gt).sum())
        e_tn = int((~pred & ~gt).sum())
        near = cv2.dilate(gt.astype(np.uint8),
                          np.ones((7, 7), np.uint8)) > 0
        e_ghost = int((pred & ~near).sum())
        tp += e_tp; fp += e_fp; fn += e_fn; tn += e_tn; ghost += e_ghost
        denom = 2 * e_tp + e_fp + e_fn
        per_entry_f1.append(2 * e_tp / denom if denom else 1.0)
        union = e_tp + e_fp + e_fn
        per_entry_iou.append(e_tp / union if union else 1.0)
        t = by_type.setdefault(e["type"], [0, 0, 0])
        t[0] += e_tp; t[1] += e_fp; t[2] += e_fn
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    out = {
        "entries": len(entries),
        "micro_f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
        "micro_iou": round(tp / max(tp + fp + fn, 1), 4),
        "precision": round(prec, 4),
        "recall_coverage": round(rec, 4),
        "fp_rate_neg": round(fp / max(fp + tn, 1), 4),
        "ghost_fp_share_of_pred": round(ghost / max(tp + fp, 1), 4),
        "macro_f1": round(float(np.mean(per_entry_f1)), 4),
        "macro_iou": round(float(np.mean(per_entry_iou)), 4),
        "by_type_f1": {
            k: round(2 * v[0] / max(2 * v[0] + v[1] + v[2], 1), 4)
            for k, v in sorted(by_type.items())},
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="baseline ONNX (pruned init)")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--data", required=True, help="dataset dir with dataset.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    data_dir = Path(args.data)
    man = json.loads((data_dir / "dataset.json").read_text())
    entries = [e for e in man["entries"] if e.get("split") == args.split]
    assert entries, f"no {args.split} entries"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    results = {}
    for label, path in (("init", args.init), ("candidate", args.candidate)):
        sess = ort.InferenceSession(path, opts,
                                    providers=["CPUExecutionProvider"])
        results[label] = evaluate(sess, entries, data_dir, args.threshold)
        print(label, json.dumps(results[label]), flush=True)
    delta = {k: round(results["candidate"][k] - results["init"][k], 4)
             for k in results["init"]
             if isinstance(results["init"][k], (int, float))
             and k != "entries"}
    report = {"metric": f"held-out {args.split} ink-mask pixel gate "
                        f"@threshold {args.threshold} (not the 80-box probe)",
              "init": results["init"], "candidate": results["candidate"],
              "delta_candidate_minus_init": delta}
    print("delta", json.dumps(delta), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
