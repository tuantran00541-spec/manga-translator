"""Parity: torch CTDSeg loaded from an ONNX (A_FT torch-names or V1 names)
must match ORT on the same ONNX. Gate max|diff| <= 1e-4.

Inputs: fixed-seed random 256x256 + 512x384, plus optionally real crops
from a dataset dir (--data, first --n-crops val/train entries, scale
1.0/0.5, pad to multiple of 64 — the app _prob replica of #18).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import build_from_onnx  # noqa: E402
from train_precision import load_any_onnx  # noqa: E402


def prob_ort(sess, img, scale):
    h, w = img.shape[:2]
    im = cv2.resize(img, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA) if scale != 1 else img
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64,
                            cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
         .transpose(2, 0, 1)[None] / 255).astype(np.float32)
    p = sess.run(None, {"images": x})[0][0, 0][:ih, :iw]
    return cv2.resize(p, (w, h)) if scale != 1 else p


def prob_torch(model, img, scale):
    h, w = img.shape[:2]
    im = cv2.resize(img, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA) if scale != 1 else img
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64,
                            cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
         .transpose(2, 0, 1)[None] / 255).astype(np.float32)
    with torch.no_grad():
        p = model(torch.from_numpy(x)).numpy()[0, 0][:ih, :iw]
    return cv2.resize(p, (w, h)) if scale != 1 else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--n-crops", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(2)
    model = build_from_onnx(args.onnx)
    how = load_any_onnx(model, args.onnx)
    model.eval()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, opts,
                                providers=["CPUExecutionProvider"])
    rows = []
    rng = np.random.RandomState(0)
    for shape in [(256, 256), (384, 512)]:
        x = rng.rand(1, 3, shape[0], shape[1]).astype(np.float32)
        with torch.no_grad():
            pt = model(torch.from_numpy(x)).numpy()
        po = sess.run(None, {"images": x})[0]
        rows.append({"id": f"random{shape}", "max_abs_diff":
                     float(np.abs(po - pt).max())})
    if args.data:
        man = json.loads((Path(args.data) / "dataset.json").read_text())
        entries = [e for e in man["entries"] if e.get("split") == "val"]
        entries = (entries or man["entries"])[:args.n_crops]
        for e in entries:
            img = cv2.imread(str(Path(args.data) / e["crop"]),
                             cv2.IMREAD_COLOR)
            for scale in (1.0, 0.5):
                po = prob_ort(sess, img, scale)
                pt = prob_torch(model, img, scale)
                rows.append({"id": e["id"], "scale": scale,
                             "max_abs_diff": float(np.abs(po - pt).max())})
    worst = max(r["max_abs_diff"] for r in rows)
    out = {"onnx": args.onnx, "load": how, "n": len(rows),
           "worst_max_abs_diff": worst,
           "gate": "PASS" if worst <= 1e-4 else "FAIL", "rows": rows}
    print(json.dumps({k: out[k] for k in
                      ("onnx", "load", "n", "worst_max_abs_diff", "gate")},
                     indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    assert worst <= 1e-4, "PARITY FAIL"


if __name__ == "__main__":
    main()
