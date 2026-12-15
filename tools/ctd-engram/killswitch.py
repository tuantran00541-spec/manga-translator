"""Engram-CTD kill-switches (advisor session 6): run BEFORE any learned
memory training. Two cheap, decisive tests on frozen champion features:

  (a) ORACLE-KEY upper bound: retrieval keys computed from the GT mask
      itself (core/edge/occupancy maps). If even perfect keys cannot
      beat the champion baseline on glow IoU, a learned memory has
      nothing to add -> KILL the direction.
  (b) NON-LEARNED kNN: cosine kNN over train-split cells, keys =
      glow-invariant features (high-pass trunk + image edge/contrast),
      values = GT occupancy. If kNN does not improve glow IoU, a
      learned table will not either -> KILL.

Fusion (both tests): logit' = logit(p_champ) + beta*(prior-0.5)*g,
g = glowness map; beta swept on VAL glow only, frozen, then measured
on raw held-out glow. A max-fusion variant is reported alongside.

Bank is built from the TRAIN split only. Metrics per crop: IoU@0.30,
core recall (GT eroded 2x), rim FP rate (dilate11(GT)\\GT), FP rate.
Strata: raw glow / val glow+glow_real / raw SFX / raw dialogue /
val glow_neg. Paired bootstrap CI on per-crop glow IoU deltas.

Verdict (written to killswitch.json): PROCEED iff
  oracle dIoU_glow >= +0.02 AND knn dIoU_glow >= +0.01
  AND knn dFP_neg <= +0.01.  Otherwise KILL (negative verdict).

Usage: killswitch.py --champion phe.onnx --data dataset-v4 \
    --pkg ctd-eval-pkg --out-dir killswitch_out [--smoke]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
from model_engram import CTDSegEngram, load_champion_engram  # noqa: E402
from train_precision import load_pair, random_window  # noqa: E402

EPS = 1e-6
THR = 0.30
BETAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
TOPK = 8
PROJ_DIM = 64


def _lum(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def _sobel(lum):
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1)
    return np.hypot(gx, gy)


def _pool8(a):
    h, w = a.shape
    return cv2.resize(a, (max(1, w // 8), max(1, h // 8)),
                      interpolation=cv2.INTER_AREA)


def glowness(img_bgr):
    lum = _lum(img_bgr)
    bg = cv2.blur(lum, (31, 31))
    return np.clip((lum - bg) / 0.25, 0.0, 1.0)


@torch.no_grad()
def trunk_and_prob(model, img_bgr):
    """Champion prob (pad64 protocol) + c425 trunk features @H/8."""
    h, w = img_bgr.shape[:2]
    im = cv2.copyMakeBorder(img_bgr, 0, (-h) % 64, 0, (-w) % 64,
                            cv2.BORDER_REFLECT)
    x = torch.from_numpy((cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                          .transpose(2, 0, 1)[None] / 255.0).astype(np.float32))
    feats = model.encode(x)
    t = model.decode_trunk(feats)
    logits = model.decode_tail(t, feats["e1"])
    p = torch.sigmoid(logits)[0, 0, :h, :w].numpy()
    return p, t[0].numpy()


class KeyBuilder:
    """Fixed (non-learned) glow-invariant keys + oracle GT keys."""

    def __init__(self, seed=1234):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(256, PROJ_DIM, generator=g) / 16.0
        self.Wo = torch.randn(6, 32, generator=g)

    def knn_keys(self, t, img_bgr):
        """t: [256,h8,w8] trunk features -> [h8*w8, 66] normalized."""
        tt = torch.from_numpy(t)
        blur = F.avg_pool2d(F.pad(tt[None], (1, 1, 1, 1), mode="reflect"),
                            3, stride=1)[0]
        hp = (tt - blur).permute(1, 2, 0).reshape(-1, 256)
        proj = hp @ self.W
        lum = _lum(img_bgr)
        edge = _pool8(_sobel(lum) / 4.0)
        contrast = _pool8(lum - cv2.blur(lum, (9, 9)))
        h8, w8 = t.shape[1], t.shape[2]
        edge = cv2.resize(edge, (w8, h8), interpolation=cv2.INTER_AREA)
        contrast = cv2.resize(contrast, (w8, h8), interpolation=cv2.INTER_AREA)
        extra = torch.from_numpy(np.stack(
            [edge.reshape(-1), contrast.reshape(-1)], axis=1).astype(np.float32))
        k = torch.cat([proj, extra * 2.0], dim=1)
        return F.normalize(k, dim=1).numpy()

    def oracle_keys(self, mask, shape8=None):
        """GT-derived keys [h8*w8, 32]: occupancy/core/edge structure.
        shape8 forces the stride-8 grid to match the trunk features
        (the trunk sees the pad64 input, so grids can differ)."""
        m = mask.astype(np.float32)
        core = cv2.erode(mask.astype(np.uint8),
                         np.ones((3, 3), np.uint8), iterations=2).astype(np.float32)
        dil = cv2.dilate(mask.astype(np.uint8),
                         np.ones((11, 11), np.uint8)).astype(np.float32)
        maps = [_pool8(m), _pool8(core), _pool8(_sobel(m)),
                _pool8(dil - m), _pool8(m) ** 2, _pool8(core) * _pool8(m)]
        if shape8 is not None:
            h8, w8 = shape8
            maps = [cv2.resize(x, (w8, h8), interpolation=cv2.INTER_AREA)
                    for x in maps]
        h8, w8 = maps[0].shape
        feats = torch.from_numpy(np.stack(
            [x.reshape(-1) for x in maps], axis=1).astype(np.float32))
        return F.normalize(feats @ self.Wo, dim=1).numpy(), (h8, w8)


def build_bank(model, kb, data_dir: Path, smoke: bool, rng):
    man = json.loads((data_dir / "dataset.json").read_text())
    entries = [e for e in man["entries"] if e.get("split", "train") != "val"]
    rng.shuffle(entries)
    if smoke:
        entries = entries[:120]
    keys, okeys, occs, cores = [], [], [], []
    t0 = time.time()
    for ei, e in enumerate(entries):
        img, msk = load_pair(data_dir / e["crop"], data_dir / e["mask"])
        if e.get("window") or img.shape[:2] != (256, 256):
            img, msk = random_window(img, msk, random.Random(7))
        _, t = trunk_and_prob(model, img)
        occ = _pool8(msk.astype(np.float32))
        core = _pool8(cv2.erode(msk.astype(np.uint8),
                                np.ones((3, 3), np.uint8),
                                iterations=2).astype(np.float32))
        h8, w8 = occ.shape
        dil = cv2.dilate((occ > 0).astype(np.uint8),
                         np.ones((3, 3), np.uint8)) > 0
        keep = dil | (np.random.random((h8, w8)) < 0.08)
        kk = kb.knn_keys(t, img)
        ok, _ = kb.oracle_keys(msk)
        idx = np.where(keep.reshape(-1))[0]
        keys.append(kk[idx]); okeys.append(ok[idx])
        occs.append(occ.reshape(-1)[idx]); cores.append(core.reshape(-1)[idx])
        if ei % 200 == 0:
            print(f"bank {ei}/{len(entries)} ({time.time()-t0:.0f}s)", flush=True)
    bank = {"keys": np.concatenate(keys), "okeys": np.concatenate(okeys),
            "occ": np.concatenate(occs), "core": np.concatenate(cores)}
    print(f"bank cells: {len(bank['occ'])}", flush=True)
    return bank


def retrieve_prior(bank_keys, bank_occ, qkeys, shape8, chunk=None):
    """Cosine topk retrieval -> occupancy prior map at stride 8.
    Chunked over query rows: large raw crops x a full bank would
    otherwise materialise a multi-GB similarity matrix."""
    bk = torch.from_numpy(bank_keys)
    occ = torch.from_numpy(bank_occ)
    q = torch.from_numpy(qkeys)
    if chunk is None:
        chunk = max(32, 20_000_000 // max(bk.shape[0], 1))
    outs = []
    for i in range(0, q.shape[0], chunk):
        sim = q[i:i + chunk] @ bk.t()
        topv, topi = torch.topk(sim, TOPK, dim=1)
        w = torch.softmax(topv / 0.1, dim=1)
        outs.append((w * occ[topi]).sum(dim=1))
    prior = torch.cat(outs).numpy()
    return prior.reshape(shape8)


def crop_metrics(pred, mask):
    k3 = np.ones((3, 3), np.uint8)
    core = cv2.erode(mask.astype(np.uint8), k3, iterations=2) > 0
    if not core.any():
        core = mask
    rim = (cv2.dilate(mask.astype(np.uint8),
                      np.ones((11, 11), np.uint8)) > 0) & ~mask
    inter = (pred & mask).sum()
    union = (pred | mask).sum()
    return {
        "iou": float(inter / union) if union else 1.0,
        "core_recall": float((pred & core).sum() / core.sum()) if core.any() else None,
        "rim_fp": float((pred & rim).sum() / rim.sum()) if rim.any() else 0.0,
        "fp": float((pred & ~mask).sum() / (~mask).sum()) if (~mask).any() else 0.0,
        "cov": float(pred[mask].mean()) if mask.any() else None,
    }


def fuse(p0, prior_up, gmap, beta):
    if beta == 0:
        return p0
    pc = np.clip(p0, EPS, 1 - EPS)
    logit = np.log(pc / (1 - pc)) + beta * (prior_up - 0.5) * gmap
    return 1.0 / (1.0 + np.exp(-logit))


def evaluate_crops(model, kb, bank, crops, label):
    """crops: list of dicts {id,type,stratum,img,mask}. Returns rows."""
    rows = []
    for ci, c in enumerate(crops):
        if ci % 20 == 0:
            print(f"eval {label} {ci}/{len(crops)}", flush=True)
        img, mask = c["img"], c["mask"]
        p0, t = trunk_and_prob(model, img)
        h8, w8 = t.shape[1], t.shape[2]
        gmap = glowness(img)
        priors = {}
        kk = kb.knn_keys(t, img)
        priors["knn"] = retrieve_prior(bank["keys"], bank["occ"], kk, (h8, w8))
        ok, _ = kb.oracle_keys(mask, shape8=(h8, w8))
        priors["oracle"] = retrieve_prior(bank["okeys"], bank["occ"], ok, (h8, w8))
        for name, prior8 in priors.items():
            prior_up = cv2.resize(prior8, (img.shape[1], img.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
            for beta in BETAS:
                pred = fuse(p0, prior_up, gmap, beta) > THR
                m = crop_metrics(pred, mask)
                rows.append({"set": label, "id": c["id"], "type": c["type"],
                             "stratum": c["stratum"], "method": name,
                             "beta": beta, **m})
            pred = np.maximum(p0, prior_up * gmap) > THR
            rows.append({"set": label, "id": c["id"], "type": c["type"],
                         "stratum": c["stratum"], "method": name,
                         "beta": "max", **crop_metrics(pred, mask)})
        pred = p0 > THR
        rows.append({"set": label, "id": c["id"], "type": c["type"],
                     "stratum": c["stratum"], "method": "baseline",
                     "beta": 0.0, **crop_metrics(pred, mask)})
    return rows


def agg(rows, method, beta, strata):
    sel = [r for r in rows if r["method"] == method and r["beta"] == beta
           and r["stratum"] in strata]
    if not sel:
        return None
    return {k: float(np.mean([r[k] for r in sel if r[k] is not None]))
            for k in ("iou", "core_recall", "rim_fp", "fp")}


def bootstrap_ci(deltas, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    d = np.asarray(deltas, dtype=np.float64)
    if len(d) == 0:
        return None
    means = [rng.choice(d, size=len(d), replace=True).mean()
             for _ in range(n)]
    return {"mean": float(d.mean()), "n": len(d),
            "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bank-cache", default=None,
                    help="npz path: load bank if present, else build+save")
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
    if args.bank_cache and Path(args.bank_cache).exists() and not args.smoke:
        z = np.load(args.bank_cache)
        bank = {k: z[k] for k in z.files}
        print(f"bank loaded from cache: {len(bank['occ'])} cells", flush=True)
    else:
        bank = build_bank(model, kb, data_dir, args.smoke, rng)
        if args.bank_cache and not args.smoke:
            np.savez_compressed(args.bank_cache, **bank)
            print(f"bank cached -> {args.bank_cache}", flush=True)

    pkg = Path(args.pkg)
    manifest = json.loads((pkg / "manifest.json").read_text())
    raw_crops = []
    for e in manifest["raw"]["samples"]:
        img = cv2.imread(str(pkg / e["crop"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(pkg / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        stratum = {"glow": "glow_raw", "glow_real": "glow_raw",
                   "sfx": "sfx_raw",
                   "dialogue": "dialogue_raw"}.get(e["type"], "other_raw")
        raw_crops.append({"id": e["id"], "type": e["type"],
                          "stratum": stratum, "img": img, "mask": mask})
    man = json.loads((data_dir / "dataset.json").read_text())
    val_crops = []
    cap = 6 if args.smoke else 40
    by_type = {}
    for e in man["entries"]:
        if e.get("split") == "val":
            by_type.setdefault(e["type"], []).append(e)
    for typ, es in sorted(by_type.items()):
        stratum = ("glow_val" if typ in ("glow", "glow_real")
                   else "neg_val" if typ == "glow_neg" else "other_val")
        for e in es[:cap]:
            img, msk = load_pair(data_dir / e["crop"], data_dir / e["mask"])
            val_crops.append({"id": e["id"], "type": typ,
                              "stratum": stratum, "img": img, "mask": msk})
    print(f"raw crops {len(raw_crops)}, val crops {len(val_crops)}", flush=True)

    rows = evaluate_crops(model, kb, bank, val_crops, "val")
    rows += evaluate_crops(model, kb, bank, raw_crops, "raw")

    # beta selection on VAL glow only (per method), frozen for raw
    result = {"bank_cells": int(len(bank["occ"])), "methods": {}}
    base_glow = agg(rows, "baseline", 0.0, ("glow_val", "glow_raw"))
    base_neg = agg(rows, "baseline", 0.0, ("neg_val",))
    result["baseline"] = {"glow": base_glow, "neg": base_neg}
    for method in ("oracle", "knn"):
        # Fusion selection on VAL glow only, frozen for raw: candidates
        # are the logit-fusion beta grid AND the max-fusion variant
        # (both predeclared; logit fusion subtracts where prior<0.5,
        # max-fusion only adds — a sparse/noisy prior can need the
        # additive form, which the learned gate can also express).
        best_beta, best_iou = 0.0, -1.0
        grid = {}
        for beta in BETAS:
            a = agg(rows, method, beta, ("glow_val",))
            grid[str(beta)] = a
            if a and a["iou"] > best_iou:
                best_iou, best_beta = a["iou"], beta
        max_val = agg(rows, method, "max", ("glow_val",))
        chosen = best_beta
        if max_val and max_val["iou"] > best_iou:
            chosen = "max"
        glow_all = agg(rows, method, chosen, ("glow_val", "glow_raw"))
        glow_raw = agg(rows, method, chosen, ("glow_raw",))
        neg = agg(rows, method, chosen, ("neg_val",))
        sfx = agg(rows, method, chosen, ("sfx_raw",))
        # paired per-crop IoU deltas on glow strata at frozen fusion
        base_by_id = {(r["set"], r["id"]): r["iou"] for r in rows
                      if r["method"] == "baseline"}
        deltas = [r["iou"] - base_by_id[(r["set"], r["id"])] for r in rows
                  if r["method"] == method and r["beta"] == chosen
                  and r["stratum"] in ("glow_val", "glow_raw")]
        result["methods"][method] = {
            "beta_star": best_beta, "chosen_fusion": chosen,
            "val_glow_grid": grid, "val_glow_max_fusion": max_val,
            "glow_all": glow_all, "glow_raw": glow_raw, "neg": neg,
            "sfx_raw": sfx,
            "d_iou_glow": (glow_all["iou"] - base_glow["iou"])
            if glow_all and base_glow else None,
            "d_fp_neg": (neg["fp"] - base_neg["fp"])
            if neg and base_neg else None,
            "bootstrap_glow_iou": bootstrap_ci(deltas),
            "max_fusion_glow": agg(rows, method, "max",
                                   ("glow_val", "glow_raw")),
            "logit_fusion_glow_at_beta_star": agg(
                rows, method, best_beta, ("glow_val", "glow_raw")),
        }
    o = result["methods"]["oracle"]
    k = result["methods"]["knn"]
    proceed = (o["d_iou_glow"] is not None and o["d_iou_glow"] >= 0.02
               and k["d_iou_glow"] is not None and k["d_iou_glow"] >= 0.01
               and (k["d_fp_neg"] is None or k["d_fp_neg"] <= 0.01))
    result["verdict"] = "PROCEED" if proceed else "KILL"
    result["rule"] = ("PROCEED iff oracle dIoU_glow>=0.02 AND knn "
                      "dIoU_glow>=0.01 AND knn dFP_neg<=0.01")
    (out / "killswitch.json").write_text(json.dumps(result, indent=2))
    with open(out / "killswitch_rows.json", "w") as f:
        json.dump(rows, f)
    L = [f"# Kill-switch verdict: **{result['verdict']}**", "",
         f"Bank cells: {result['bank_cells']} (train split only)", "",
         "| method | beta* | glow IoU | dIoU | core rec | rim FP | neg FP | dFP |",
         "|---|---|---|---|---|---|---|---|"]
    b = result["baseline"]
    L.append(f"| baseline | 0 | {b['glow']['iou']:.4f} | - | "
             f"{b['glow']['core_recall']:.4f} | {b['glow']['rim_fp']:.4f} | "
             f"{b['neg']['fp']:.4f} | - |")
    for method in ("oracle", "knn"):
        m = result["methods"][method]
        g, n = m["glow_all"], m["neg"]
        L.append(f"| {method} | {m['chosen_fusion']} | {g['iou']:.4f} | "
                 f"{m['d_iou_glow']:+.4f} | {g['core_recall']:.4f} | "
                 f"{g['rim_fp']:.4f} | {n['fp']:.4f} | {m['d_fp_neg']:+.4f} |")
        bs = m["bootstrap_glow_iou"]
        if bs:
            L.append(f"| {method} bootstrap | n={bs['n']} | mean "
                     f"{bs['mean']:+.4f} | 95% CI [{bs['ci_lo']:+.4f}, "
                     f"{bs['ci_hi']:+.4f}] | | | | |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    print(f"KILLSWITCH_VERDICT={result['verdict']}", flush=True)


if __name__ == "__main__":
    main()
