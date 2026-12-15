#!/usr/bin/env python3
"""Hard-case mine evaluation for CTD-Engram (user decision 2026-12-15 14:36).

Official mines:
- H4 advisor-A (25 boxes: 19 Wudang + 6 ch124) -- mask-coverage hard
  cases from ghost-hunt round 3 (SFX glyphs the mask largely misses,
  incl. 1 glow SFX the GT proxy is blind to). PRIMARY CTD mine.
- H4 missed-GT (80 boxes: 72 Wudang + 8 ch124) -- GT-ghost boxes the
  hunt missed (CTD prob blind to faint residue). Secondary stratum.
- seed0 split (round2 H1): 18 boxes = 2 true_missed_text +
  5 low_contrast (CTD disease, scored) + 11 false_box (Kiuyha disease,
  EXCLUDED from CTD scoring, listed for the record).

No pixel GT exists for chapter boxes, so the metric is ink coverage:
ink = |lum - box-median lum| > 40 inside the box (catches dark and
bright/glow glyphs); coverage = frac of ink px with prob > 0.3.
Prob protocol matches the eval package (pmax 1.0/0.5, pad64 reflect).
Paired deltas vs the first arm (champion) per box.

Usage:
  python mine_eval.py --pkg DIR --mine mine.json \
      --arm champ:champion.onnx [--arm mem:eg1.onnx ...] \
      --out-dir DIR
mine.json is produced by build_mine.py (boxes resolved to pkg paths).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "ctd-distill"))
from eval_distill import raw_prob  # noqa: E402  (pmax 1.0/0.5, BGR in)


def ink_map(crop_rgb: np.ndarray) -> np.ndarray:
    lum = crop_rgb.astype(np.float32).mean(axis=2)
    med = float(np.median(lum))
    return (np.abs(lum - med) > 40).astype(np.uint8)


def box_metrics(prob: np.ndarray, ink: np.ndarray) -> dict:
    n_ink = int(ink.sum())
    if n_ink == 0:
        return {"ink_px": 0, "ink_cov": float("nan"),
                "ink_mean_p": float("nan"), "max_p": float(prob.max()),
                "fp_frac": float((prob > 0.3).mean())}
    sel = prob[ink > 0]
    return {
        "ink_px": n_ink,
        "ink_cov": float((sel > 0.3).mean()),
        "ink_mean_p": float(sel.mean()),
        "max_p": float(prob.max()),
        "fp_frac": float(((prob > 0.3) & (ink == 0)).sum()
                         / max((ink == 0).sum(), 1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--mine", required=True)
    ap.add_argument("--arm", action="append", required=True,
                    help="name:path.onnx (first = paired baseline)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mine = json.load(open(args.mine))
    boxes = mine["boxes"]
    arms = []
    for spec in args.arm:
        name, path = spec.split(":", 1)
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        arms.append((name, ort.InferenceSession(
            path, sess_options=so, providers=["CPUExecutionProvider"])))
    print(f"mine boxes: {len(boxes)} "
          f"({ {s: sum(1 for b in boxes if b['stratum'] == s) for s in sorted({b['stratum'] for b in boxes})} })",
          flush=True)

    rows = []
    img_cache: dict[str, np.ndarray] = {}
    for b in boxes:
        if b["img"] not in img_cache:
            img_cache[b["img"]] = np.asarray(
                Image.open(os.path.join(args.pkg, b["img"])).convert("RGB"))
        img = img_cache[b["img"]]
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        pad = 32
        cx1, cy1 = max(x1 - pad, 0), max(y1 - pad, 0)
        cx2, cy2 = min(x2 + pad, img.shape[1]), min(y2 + pad, img.shape[0])
        crop = img[cy1:cy2, cx1:cx2]
        ink = ink_map(img[y1:y2, x1:x2])
        row = {"stratum": b["stratum"], "chapter": b["chapter"],
               "slice": b["slice"], "box_idx": b["box_idx"],
               "label": b.get("label", "")}
        for name, sess in arms:
            prob = raw_prob(sess, crop[:, :, ::-1].copy())
            pbox = prob[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1]
            m = box_metrics(pbox, ink)
            for k, v in m.items():
                row[f"{name}_{k}"] = v
        rows.append(row)

    base = arms[0][0]
    summary: dict = {"baseline": base, "strata": {}}
    strata = sorted({r["stratum"] for r in rows})
    for st in strata:
        sel = [r for r in rows if r["stratum"] == st]
        entry = {"n": len(sel)}
        for name, _ in arms:
            covs = [r[f"{name}_ink_cov"] for r in sel
                    if not np.isnan(r[f"{name}_ink_cov"])]
            entry[name] = {
                "ink_cov_mean": float(np.mean(covs)) if covs else None,
                "ink_cov_pxweighted": float(
                    sum(r[f"{name}_ink_cov"] * r[f"{name}_ink_px"]
                        for r in sel if not np.isnan(r[f"{name}_ink_cov"]))
                    / max(sum(r[f"{name}_ink_px"] for r in sel
                              if not np.isnan(r[f"{name}_ink_cov"])), 1)),
                "max_p_mean": float(np.mean([r[f"{name}_max_p"] for r in sel])),
                "fp_frac_mean": float(np.mean([r[f"{name}_fp_frac"] for r in sel])),
            }
            if name != base:
                deltas = [r[f"{name}_ink_cov"] - r[f"{base}_ink_cov"]
                          for r in sel
                          if not np.isnan(r[f"{name}_ink_cov"])
                          and not np.isnan(r[f"{base}_ink_cov"])]
                entry[name]["d_ink_cov_vs_base"] = (
                    float(np.mean(deltas)) if deltas else None)
                entry[name]["helped"] = int(sum(1 for d in deltas if d > 0.05))
                entry[name]["hurt"] = int(sum(1 for d in deltas if d < -0.05))
        # seed0 rescue: baseline blind (max_p<=0.35) -> arm sees it
        if st == "seed0_ctd":
            for name, _ in arms[1:]:
                entry[name]["seed0_rescued"] = int(sum(
                    1 for r in sel
                    if r[f"{base}_max_p"] <= 0.35 and r[f"{name}_max_p"] > 0.35))
        summary["strata"][st] = entry

    with open(os.path.join(args.out_dir, "mine_per_box.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "mine_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
