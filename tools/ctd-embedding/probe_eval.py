#!/usr/bin/env python3
"""CTD-Embedding probe eval — pre-registered gate computation.

Gate (registered BEFORE training, 2026-12-15; see README.md):
  PRIMARY   pooled glyph-core IoU on the real glow holdout
            (glow_raw, n=5 series-holdout crops from the eval pkg):
            emb - ctl >= +0.02.
  FP        dFP_neg <= 0.01: emb FP minus champion FP on val
            glow_neg (px-weighted, fixed thr 0.3).
  ABLATION  emb - noemb > +0.005 on BOTH glow_raw pooled core IoU
            and val glow_real pooled core IoU (contrastive must
            separate from the same head trained without it).
  MINE      consensus with the H4+seed0 mine (mine_eval.py output):
            emb ink-cov delta >= ctl delta - 0.005 on h4_advisorA
            and h4_missedGT strata (when --mine-summary is given).
  VERDICT   GIU (keep) iff PRIMARY and FP and ABLATION and MINE all
            pass; else GIET (kill). Secondary metrics (full IoU,
            core recall, rim FP, thr 0.5 sensitivity, val glow)
            are reported but do not flip the verdict.

Core GT = GT mask eroded 3x3 x2. Core IoU = |pred & core| /
|pred | core| pooled over pixels. Fixed threshold 0.3 (mine
protocol); 0.5 reported as sensitivity. Prob protocol = eval
package raw_prob (pmax 1.0/0.5, pad64). Paired bootstrap: 2000
resamples over crops, seed 0.

Usage:
  probe_eval.py --pkg DIR --dataset-dir DIR \
      --arm champ:champion.onnx --arm emb:emb.onnx \
      [--arm emb_off:emb_off.onnx] [--arm ctl:ctl.onnx] \
      [--arm noemb:noemb.onnx] \
      [--mine-summary mine_out/mine_summary.json] \
      --out-dir DIR [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "ctd-distill"))
from eval_distill import raw_prob  # noqa: E402

THR_PRIMARY = 0.3
THR_SENS = 0.5
GATE = {"primary_min": 0.02, "dfp_neg_max": 0.01,
        "ablation_min": 0.005, "mine_tol": 0.005}
K3 = np.ones((3, 3), np.uint8)


def core_of(mask: np.ndarray) -> np.ndarray:
    return cv2.erode(mask.astype(np.uint8), K3, iterations=2) > 0


def rim_of(mask: np.ndarray) -> np.ndarray:
    dil = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    return dil & ~mask


def crop_stats(prob: np.ndarray, mask: np.ndarray, thr: float) -> dict:
    pred = prob > thr
    core = core_of(mask)
    rim = rim_of(mask)
    inter = int((pred & mask).sum()); union = int((pred | mask).sum())
    cinter = int((pred & core).sum()); cunion = int((pred | core).sum())
    return {
        "iou": inter / union if union else 1.0,
        "inter": inter, "union": union,
        "core_iou": cinter / cunion if cunion else 1.0,
        "core_inter": cinter, "core_union": cunion,
        "core_recall": float((pred & core).sum() / core.sum()) if core.any() else None,
        "rim_fp": float((pred & rim).sum() / rim.sum()) if rim.any() else None,
        "fp_px": int((pred & ~mask).sum()), "neg_px": int((~mask).sum()),
        "fp": float((pred & ~mask).sum() / (~mask).sum()) if (~mask).any() else None,
        "cov": float((pred & mask).sum() / mask.sum()) if mask.any() else None,
    }


def pooled(rows, key_inter, key_union):
    i = sum(r[key_inter] for r in rows); u = sum(r[key_union] for r in rows)
    return i / u if u else 1.0


def bootstrap_delta(rows_a, rows_b, key="core_iou", n=2000, seed=0):
    """Paired per-crop delta a-b: mean + 95% CI + wins."""
    assert len(rows_a) == len(rows_b)
    deltas = np.array([a[key] - b[key] for a, b in zip(rows_a, rows_b)],
                      dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(deltas), size=(n, len(deltas)))
    means = deltas[idx].mean(axis=1)
    return {"mean": float(deltas.mean()),
            "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)),
            "wins": int((deltas > 0).sum()), "n": int(len(deltas))}


def load_arms(specs, threads):
    arms = []
    for spec in specs:
        name, path = spec.split(":", 1)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        arms.append((name, ort.InferenceSession(
            path, sess_options=so, providers=["CPUExecutionProvider"])))
    return arms


def eval_crops(crops, arms, thr):
    """crops: list of dicts {id,type,img(BGR),mask}. Returns per-arm rows."""
    per_arm = {name: [] for name, _ in arms}
    for c in crops:
        for name, sess in arms:
            prob = raw_prob(sess, c["img"])
            st = crop_stats(prob, c["mask"], thr)
            per_arm[name].append({"id": c["id"], "type": c["type"], **st})
        print(f"crop {c['id']} ({c['type']}) done", flush=True)
    return per_arm


def summarize(per_arm, thr):
    out = {}
    for name, rows in per_arm.items():
        out[name] = {
            "n": len(rows),
            "iou_pooled": pooled(rows, "inter", "union"),
            "core_iou_pooled": pooled(rows, "core_inter", "core_union"),
            "core_iou_mean_crop": float(np.mean([r["core_iou"] for r in rows])) if rows else None,
            "iou_mean_crop": float(np.mean([r["iou"] for r in rows])) if rows else None,
            "core_recall_mean": float(np.mean([r["core_recall"] for r in rows if r["core_recall"] is not None])) if rows else None,
            "rim_fp_mean": float(np.mean([r["rim_fp"] for r in rows if r["rim_fp"] is not None])) if rows else None,
            "fp_pxweighted": (sum(r["fp_px"] for r in rows) / max(sum(r["neg_px"] for r in rows), 1)) if rows else None,
        }
    return out


def eye_sheet(crops, arms, out_dir, thr=THR_PRIMARY):
    """Full-res per-crop panels: img | GT | champ | emb | ctl | noemb
    overlays (pred in red over dimmed image). One PNG per crop plus
    a contact sheet. Eye-check material — view at full resolution."""
    names = [n for n, _ in arms]
    sess = dict(arms)
    sheet_rows = []
    for c in crops:
        img = c["img"]  # BGR
        panels = [img]
        gt = img.copy()
        gt[c["mask"]] = (0, 0, 255)
        panels.append(gt)
        for name in names:
            prob = raw_prob(sess[name], img)
            ov = (img.astype(np.float32) * 0.55).astype(np.uint8)
            ov[prob > thr] = (0, 0, 255)
            panels.append(ov)
        row = np.concatenate(panels, axis=1)
        cv2.imwrite(os.path.join(out_dir, f"eye_{c['id']}.png"), row)
        sheet_rows.append(row)
    if sheet_rows:
        w = max(r.shape[1] for r in sheet_rows)
        padded = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)))
                  for r in sheet_rows]
        cv2.imwrite(os.path.join(out_dir, "eye_sheet_glow_raw.png"),
                    np.concatenate(padded, axis=0))
    with open(os.path.join(out_dir, "eye_sheet_legend.txt"), "w") as f:
        f.write("panels left->right: image | GT(red) | " +
                " | ".join(names) + f"  (pred thr {thr} in red)\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--arm", action="append", required=True,
                    help="name:path.onnx (champ, emb, ctl, noemb, emb_off)")
    ap.add_argument("--mine-summary", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    arms = load_arms(args.arm, args.threads)
    arm_names = [n for n, _ in arms]
    print("arms:", arm_names, flush=True)

    # ---- glow_raw: pkg raw samples of type glow (series holdout, n=5)
    manifest = json.load(open(os.path.join(args.pkg, "manifest.json")))
    raw_glow = []
    for e in manifest["raw"]["samples"]:
        if e["type"] != "glow":
            continue
        img = cv2.imread(os.path.join(args.pkg, e["crop"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(os.path.join(args.pkg, e["mask"]),
                          cv2.IMREAD_GRAYSCALE) > 0
        assert img is not None and mask.shape == img.shape[:2], e["id"]
        raw_glow.append({"id": e["id"], "type": e["type"], "img": img,
                         "mask": mask})
    if args.smoke:
        raw_glow = raw_glow[:2]
    print(f"glow_raw crops: {[c['id'] for c in raw_glow]}", flush=True)

    # ---- val strata: glow_real (support), glow (report), glow_neg (FP)
    entries = json.loads(open(os.path.join(
        args.dataset_dir, "dataset.json")).read())["entries"]
    val = {}
    for typ in ("glow_real", "glow", "glow_neg"):
        sel = [e for e in entries
               if e.get("split") == "val" and e["type"] == typ]
        if args.smoke:
            sel = sel[:4]
        crops = []
        for e in sel:
            img = cv2.imread(os.path.join(args.dataset_dir, e["crop"]),
                             cv2.IMREAD_COLOR)
            mask = cv2.imread(os.path.join(args.dataset_dir, e["mask"]),
                              cv2.IMREAD_GRAYSCALE) > 0
            assert img is not None, e["id"]
            crops.append({"id": e["id"], "type": typ, "img": img,
                          "mask": mask})
        val[typ] = crops
        print(f"val {typ}: {len(crops)} crops", flush=True)

    result = {"thr_primary": THR_PRIMARY, "gate": GATE, "sets": {}}
    per_crop_rows = []

    def run_set(name, crops):
        entry = {}
        for thr, tag in ((THR_PRIMARY, "thr03"), (THR_SENS, "thr05")):
            per_arm = eval_crops(crops, arms, thr)
            entry[tag] = summarize(per_arm, thr)
            if thr == THR_PRIMARY:
                entry["per_arm_rows"] = per_arm
                for arm_name, rows in per_arm.items():
                    for r in rows:
                        per_crop_rows.append({"set": name, "arm": arm_name,
                                              **r})
        result["sets"][name] = entry
        return entry

    glow_entry = run_set("glow_raw", raw_glow)
    real_entry = run_set("val_glow_real", val["glow_real"])
    run_set("val_glow", val["glow"])
    neg_entry = run_set("val_glow_neg", val["glow_neg"])

    # ---- paired bootstraps (primary thr, core_iou per crop)
    def boot(entry, a, b):
        ra, rb = entry["per_arm_rows"].get(a), entry["per_arm_rows"].get(b)
        if ra is None or rb is None or not ra:
            return None
        return bootstrap_delta(ra, rb)

    boots = {}
    for set_name, entry in (("glow_raw", glow_entry),
                            ("val_glow_real", real_entry)):
        for a, b in (("emb", "ctl"), ("emb", "noemb"), ("emb", "champ"),
                     ("ctl", "champ"), ("noemb", "champ"),
                     ("emb", "emb_off")):
            r = boot(entry, a, b)
            if r is not None:
                boots[f"{set_name}:{a}-{b}"] = r
    result["bootstrap_core_iou"] = boots

    # ---- gate
    g03 = glow_entry["thr03"]; r03 = real_entry["thr03"]
    n03 = neg_entry["thr03"]
    have = lambda *ns: all(n in g03 for n in ns)  # noqa: E731
    gate = {}
    if have("emb", "ctl"):
        d = g03["emb"]["core_iou_pooled"] - g03["ctl"]["core_iou_pooled"]
        gate["primary"] = {"emb_minus_ctl_glow_raw_core_iou_pooled": d,
                           "pass": bool(d >= GATE["primary_min"])}
    if have("emb", "champ"):
        d = n03["emb"]["fp_pxweighted"] - n03["champ"]["fp_pxweighted"]
        gate["fp"] = {"dfp_neg_val_glow_neg": d,
                      "emb_fp": n03["emb"]["fp_pxweighted"],
                      "champ_fp": n03["champ"]["fp_pxweighted"],
                      "pass": bool(d <= GATE["dfp_neg_max"])}
    if have("emb", "noemb"):
        d_raw = g03["emb"]["core_iou_pooled"] - g03["noemb"]["core_iou_pooled"]
        d_real = r03["emb"]["core_iou_pooled"] - r03["noemb"]["core_iou_pooled"]
        gate["ablation"] = {
            "emb_minus_noemb_glow_raw": d_raw,
            "emb_minus_noemb_val_glow_real": d_real,
            "pass": bool(d_raw > GATE["ablation_min"]
                         and d_real > GATE["ablation_min"])}
    if args.mine_summary and os.path.exists(args.mine_summary):
        mine = json.load(open(args.mine_summary))
        checks = {}
        ok = True
        for stratum in ("h4_advisorA", "h4_missedGT"):
            st = mine["strata"].get(stratum, {})
            de = st.get("emb", {}).get("d_ink_cov_vs_base")
            dc = st.get("ctl", {}).get("d_ink_cov_vs_base")
            if de is None or dc is None:
                checks[stratum] = {"pass": None, "note": "arm missing"}
                ok = False
            else:
                checks[stratum] = {"emb_delta": de, "ctl_delta": dc,
                                   "pass": bool(de >= dc - GATE["mine_tol"])}
                ok = ok and checks[stratum]["pass"]
        gate["mine"] = {"strata": checks, "pass": bool(ok)}
    parts = [gate.get(k, {}).get("pass") for k in
             ("primary", "fp", "ablation", "mine")]
    if all(p is True for p in parts):
        verdict = "GIU"
    elif any(p is None for p in parts):
        verdict = "INCOMPLETE"
    else:
        verdict = "GIET"
    result["gate_result"] = gate
    result["verdict"] = verdict

    # strip bulky rows from JSON (CSV carries them)
    for entry in result["sets"].values():
        entry.pop("per_arm_rows", None)
    with open(os.path.join(args.out_dir, "probe_summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    if per_crop_rows:
        keys = ["set", "arm", "id", "type", "iou", "core_iou",
                "core_recall", "rim_fp", "fp", "cov", "inter", "union",
                "core_inter", "core_union", "fp_px", "neg_px"]
        with open(os.path.join(args.out_dir, "probe_per_crop.csv"), "w",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader(); w.writerows(per_crop_rows)
    eye_sheet(raw_glow, arms, args.out_dir)

    # ---- human summary
    lines = [f"# CTD-Embedding probe eval — verdict: **{verdict}**", "",
             f"Primary thr {THR_PRIMARY}; core = GT eroded 3x3 x2.", "",
             "| set | arm | core_IoU pooled | IoU pooled | core_rec | rim_FP | FP |",
             "|---|---|---|---|---|---|---|"]
    for set_name in ("glow_raw", "val_glow_real", "val_glow", "val_glow_neg"):
        s = result["sets"][set_name]["thr03"]
        for name in arm_names:
            if name in s:
                v = s[name]
                lines.append(
                    f"| {set_name} | {name} | {v['core_iou_pooled']:.4f} | "
                    f"{v['iou_pooled']:.4f} | "
                    f"{v['core_recall_mean'] if v['core_recall_mean'] is None else round(v['core_recall_mean'], 4)} | "
                    f"{v['rim_fp_mean'] if v['rim_fp_mean'] is None else round(v['rim_fp_mean'], 4)} | "
                    f"{v['fp_pxweighted']:.4f} |")
    lines += ["", "## Gate", "", "```json",
              json.dumps(gate, indent=2), "```", "",
              "## Bootstrap (paired core IoU per crop)", "", "```json",
              json.dumps(boots, indent=2), "```", ""]
    with open(os.path.join(args.out_dir, "probe_summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines), flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
