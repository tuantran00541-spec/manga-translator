#!/usr/bin/env python3
"""FP-constrained kNN fusion sweep (kill-switch retest, 2026-12-15).

Full kill-switch verdict was KILL solely on kNN dFP_neg=+0.0121 vs
the predeclared <=+0.01 (oracle +0.2038, kNN +0.1130 IoU). This
sweep asks whether the violation is an artifact of the crude
max-fusion or intrinsic to the retrieval prior: it scans a family
of FP-constrained fusions (extended logit beta, prior-thresholded
max, glowness-gated max, scaled max) and reports the full
dIoU_glow vs dFP_neg trade-off curve. Selection discipline mirrors
the kill-switch: variants are ranked on VAL glow subject to val
neg dFP<=0.01, then the chosen operating point is reported on
val+raw combined. The predeclared verdict rule is NOT changed;
this is evidence for a conditional-PROCEED decision.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from killswitch import (  # noqa: E402
    KeyBuilder, build_bank, crop_metrics, fuse, glowness, load_pair,
    retrieve_prior, trunk_and_prob, THR,
)
from model_engram import CTDSegEngram, load_champion_engram  # noqa: E402


def variants(p0, prior, g):
    """Yield (name, prob) fusion variants."""
    yield "baseline", p0
    for beta in (16.0, 32.0, 64.0, 128.0):
        yield f"logit_b{int(beta)}", fuse(p0, prior, g, beta)
    yield "max", np.maximum(p0, prior * g)
    for tau in (0.3, 0.45, 0.6, 0.75):
        yield f"max_tau{tau}", np.maximum(p0, prior * g * (prior > tau))
    for gam in (0.1, 0.25, 0.5):
        yield f"max_gam{gam}", np.maximum(p0, prior * (g > gam))
    for alpha in (0.6, 0.8):
        yield f"max_a{alpha}", np.maximum(p0, alpha * prior * g)
    for tau, gam in ((0.45, 0.25), (0.6, 0.25), (0.45, 0.5)):
        yield (f"max_tau{tau}_gam{gam}",
               np.maximum(p0, prior * (prior > tau) * (g > gam)))
    # logit with prior clipped to [0.5,1] (add-only logit)
    pc = np.clip(p0, 1e-6, 1 - 1e-6)
    lg = np.log(pc / (1 - pc))
    for beta in (32.0, 64.0):
        add = beta * np.clip(prior - 0.5, 0, None) * g
        yield f"logitadd_b{int(beta)}", 1.0 / (1.0 + np.exp(-(lg + add)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bank-cache", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1234)
    np.random.seed(1234)

    model = CTDSegEngram(arm="glowaug")
    print("init:", load_champion_engram(model, args.champion), flush=True)
    model.eval()
    kb = KeyBuilder()
    data_dir = Path(args.data)
    if Path(args.bank_cache).exists():
        z = np.load(args.bank_cache)
        bank = {k: z[k] for k in z.files}
        print(f"bank from cache: {len(bank['occ'])} cells", flush=True)
    else:
        bank = build_bank(model, kb, data_dir, False, rng)
        np.savez_compressed(args.bank_cache, **bank)
        print("bank cached", flush=True)

    pkg = Path(args.pkg)
    manifest = json.loads((pkg / "manifest.json").read_text())
    crops = []
    for e in manifest["raw"]["samples"]:
        img = cv2.imread(str(pkg / e["crop"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(pkg / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        stratum = {"glow": "glow_raw", "glow_real": "glow_raw",
                   "sfx": "sfx_raw",
                   "dialogue": "dialogue_raw"}.get(e["type"], "other_raw")
        crops.append({"id": e["id"], "stratum": stratum,
                      "img": img, "mask": mask})
    man = json.loads((data_dir / "dataset.json").read_text())
    by_type = {}
    for e in man["entries"]:
        if e.get("split") == "val":
            by_type.setdefault(e["type"], []).append(e)
    for typ, es in sorted(by_type.items()):
        stratum = ("glow_val" if typ in ("glow", "glow_real")
                   else "neg_val" if typ == "glow_neg" else "other_val")
        for e in es[:40]:
            img, msk = load_pair(data_dir / e["crop"], data_dir / e["mask"])
            crops.append({"id": e["id"], "stratum": stratum,
                          "img": img, "mask": msk})
    print(f"crops: {len(crops)}", flush=True)

    rows = []
    for ci, c in enumerate(crops):
        if ci % 20 == 0:
            print(f"crop {ci}/{len(crops)}", flush=True)
        img, mask = c["img"], c["mask"]
        p0, t = trunk_and_prob(model, img)
        h8, w8 = t.shape[1], t.shape[2]
        g = glowness(img)
        kk = kb.knn_keys(t, img)
        prior8 = retrieve_prior(bank["keys"], bank["occ"], kk, (h8, w8))
        prior = cv2.resize(prior8, (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        for name, prob in variants(p0, prior, g):
            m = crop_metrics(prob > THR, mask)
            rows.append({"id": c["id"], "stratum": c["stratum"],
                         "variant": name, **m})

    def agg(variant, strata):
        sel = [r for r in rows if r["variant"] == variant
               and r["stratum"] in strata]
        if not sel:
            return None
        return {k: float(np.mean([r[k] for r in sel if r[k] is not None]))
                for k in ("iou", "core_recall", "rim_fp", "fp")}

    names = sorted({r["variant"] for r in rows})
    base_all = agg("baseline", ("glow_val", "glow_raw"))
    base_neg = agg("baseline", ("neg_val",))
    base_val = agg("baseline", ("glow_val",))
    curve = []
    for v in names:
        ga = agg(v, ("glow_val", "glow_raw"))
        gv = agg(v, ("glow_val",))
        ng = agg(v, ("neg_val",))
        curve.append({
            "variant": v,
            "d_iou_glow_all": ga["iou"] - base_all["iou"],
            "d_iou_glow_val": gv["iou"] - base_val["iou"],
            "d_fp_neg": ng["fp"] - base_neg["fp"],
            "glow_iou": ga["iou"], "core_recall": ga["core_recall"],
            "rim_fp": ga["rim_fp"], "neg_fp": ng["fp"],
        })
    curve.sort(key=lambda r: -r["d_iou_glow_all"])
    # selection: max val-glow dIoU subject to dFP_neg<=0.01
    feasible = [r for r in curve if r["d_fp_neg"] <= 0.01
                and r["variant"] != "baseline"]
    chosen = max(feasible, key=lambda r: r["d_iou_glow_val"]) if feasible else None
    result = {"baseline_glow_iou": base_all["iou"],
              "baseline_neg_fp": base_neg["fp"],
              "curve": curve, "chosen_val_selected": chosen,
              "conditional_proceed_evidence": bool(
                  chosen and chosen["d_iou_glow_all"] >= 0.05
                  and chosen["d_fp_neg"] <= 0.01)}
    (out / "fp_sweep.json").write_text(json.dumps(result, indent=2))
    lines = ["# FP-constrained kNN fusion sweep", "",
             f"baseline glow IoU {base_all['iou']:.4f}, neg FP {base_neg['fp']:.4f}",
             "", "| variant | dIoU glow (all) | dIoU val | dFP neg | core | rim FP |",
             "|---|---|---|---|---|---|"]
    for r in curve:
        lines.append(f"| {r['variant']} | {r['d_iou_glow_all']:+.4f} | "
                     f"{r['d_iou_glow_val']:+.4f} | {r['d_fp_neg']:+.4f} | "
                     f"{r['core_recall']:.4f} | {r['rim_fp']:.4f} |")
    lines += ["", f"chosen (val-selected, dFP<=0.01): "
              f"{chosen['variant'] if chosen else None}",
              f"conditional-PROCEED evidence (dIoU>=0.05 at dFP<=0.01): "
              f"{result['conditional_proceed_evidence']}"]
    (out / "fp_sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
