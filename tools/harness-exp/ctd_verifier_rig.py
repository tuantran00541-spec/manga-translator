#!/usr/bin/env python3
"""Harness experiment E1: CTD verifier loop (feedback-guided retry).

Baseline: v3_s0 + A1 decode (thr 0.35, T 0.75, rescue Rb, suppressor S3; rig config b_v3_a1) on the
ctd-a1-e2e cached-prob rig (tools/ctd-a1-e2e/e2e_rig.py Rig class).
Harness: same first pass, then an image-based ink verifier scores every
box: ink = |gray - median(gray)| > 40 inside the box crop (same ink
definition as the kiuyha-f2-e2e mask-ghost proxy, independent of CTD
prob). residue = ink pixels NOT covered by the grown mask. Boxes with
residue > max(30, 2% of ink) retry with feedback: lower threshold +
sharper temperature (round 1: thr 0.18/T 0.75; round 2: thr 0.10/T 0.75).
A retry is accepted only if it reduces residue (verifier-guided
acceptance); grown masks union across accepted rounds. Max 2 retries.

Both arms then clean with LaMa stack (force_lama) and score ghost_v3
metrics per box (same gate as kiuyha-f2-e2e).

Metrics per arm: seed0 boxes, ink residue px (total + boxes with
residue>0), grown px (swelling proxy), ghost_risk boxes, retries used,
wall secs per stage.
"""
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ctd-a1-e2e"))
from e2e_rig import Rig, make_inpainter, RESCUE_RB, SUPP_S3  # noqa: E402

RETRY_ROUNDS = [(0.22, 0.75), (0.14, 0.75)]  # A1 baseline thr=0.35; one variable per round


def ink_map(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return np.abs(gray.astype(np.int16) - int(np.median(gray))) > 40


def pearson(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a*a).sum() * (b*b).sum())
    return float((a*b).sum()/d) if d > 0 else 0.0


def ghost_metrics(orig, clean, mask_bool):
    """ghost_v3 gate metrics on a grown mask (full-slice coords)."""
    m = mask_bool
    if m.sum() < 50:
        return None
    og = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cg = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~m
    if ring.sum() < 50:
        ring = ~m
    ring_med = float(np.median(og[ring])); ring_std = float(np.std(og[ring]))
    ink = m & (np.abs(og - ring_med) > 40)
    if ink.sum() < 30:
        dev = np.abs(og - ring_med); thr = np.percentile(dev[m], 75)
        ink = m & (dev >= thr)
    pol = 1.0 if float(np.mean(og[ink])) < ring_med else -1.0
    hole = (cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & \
           (cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if hole.sum() < 50 or ink.sum() >= hole.sum():
        return None
    excess = pol * (ring_med - cg)
    tcorr = pearson(excess[hole], ink[hole].astype(np.float32))
    gx = cv2.Sobel(cg, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(cg, cv2.CV_32F, 0, 1, ksize=3)
    emag = np.sqrt(gx*gx + gy*gy)
    ink_edge = cv2.Canny(ink.astype(np.uint8)*255, 50, 150).astype(np.float32)/255.0
    ink_edge_d = cv2.dilate(ink_edge, np.ones((3, 3), np.uint8))
    etc = pearson(emag[hole], ink_edge_d[hole])
    resid = float((excess[ink].mean() - excess[hole & ~ink].mean()) / (ring_std + 5.0))
    risk = bool(etc > 0.15 or (abs(tcorr) > 0.3 and resid > 0.5))
    return {"edge_tcorr": round(etc, 4), "abs_tcorr2": round(abs(tcorr), 4),
            "residual": round(resid, 3), "ghost_risk": risk}


def run_arm(rig, chapter, harness, inpainter, limit=0):
    boxes_meta = rig.meta["boxes"]
    idxs = [i for i, m in enumerate(boxes_meta) if m["chapter"] == chapter]
    slices = {}
    for i in idxs:
        slices.setdefault(boxes_meta[i]["img"], []).append(i)
    if limit:
        slices = dict(list(sorted(slices.items()))[:limit])

    per_box = []
    t_mask = t_clean = 0.0
    t_all = time.time()
    from app.detector.boxes import BubbleBox

    for img_rel in sorted(slices):
        img = cv2.imread(str(rig.pkg / img_rel))
        H, W = img.shape[:2]
        canvas = np.zeros((H, W), bool)
        bb = []
        rows = []
        t0 = time.time()
        for i in slices[img_rel]:
            m = boxes_meta[i]
            b = rig.box_data("v3_s0", i, m)
            seed, p, sp, _rf, _sn = rig.final_seed(b, 0.35, 0.75, RESCUE_RB, SUPP_S3)
            grown = rig.grown_from_seed(b, seed, p)
            ink = ink_map(b["crop"])
            ink_px = int(ink.sum())
            residue = int((ink & ~grown).sum())
            retries = 0
            if harness:
                thr_res = max(30, int(0.02 * ink_px))
                for (rthr, rT) in RETRY_ROUNDS:
                    if residue <= thr_res:
                        break
                    retries += 1
                    seed2, p2, sp2, _r2, _s2 = rig.final_seed(b, rthr, rT, RESCUE_RB, SUPP_S3)
                    if sp2 == 0:
                        continue
                    grown2 = rig.grown_from_seed(b, seed2, p2)
                    cand = grown | grown2
                    residue2 = int((ink & ~cand).sum())
                    if residue2 < residue:  # verifier-guided acceptance
                        grown, residue = cand, residue2
                        sp = max(sp, sp2)
            fx1, fy1, fx2, fy2 = b["first"]
            canvas[fy1:fy2, fx1:fx2] |= grown
            if grown.any():
                bb.append(BubbleBox(fx1, fy1, fx2, fy2, 1.0,
                                    mask=(grown.astype(np.uint8) * 255),
                                    source_model="champ", mask_source="text_segmenter",
                                    safe_to_inpaint=True, ocr_eligible=True))
            core = p > 0.8
            core_cov = float((core & grown).sum() / core.sum()) if core.any() else 1.0
            rows.append({"chapter": chapter, "img": img_rel, "box_i": i,
                         "slice": m["slice"], "seed_px": sp, "grown_px": int(grown.sum()),
                         "ink_px": ink_px, "residue_px": residue, "retries": retries, "core_cov": round(core_cov, 4),
                         "_grown": (fx1, fy1, fx2, fy2, grown)})
        t_mask += time.time() - t0
        t0 = time.time()
        clean = inpainter.inpaint(img, bb) if bb else img.copy()
        t_clean += time.time() - t0
        for r in rows:
            fx1, fy1, fx2, fy2, grown = r.pop("_grown")
            full = np.zeros((H, W), bool); full[fy1:fy2, fx1:fx2] = grown
            gm = ghost_metrics(img, clean, full)
            r["ghost_risk"] = bool(gm and gm["ghost_risk"])
            r["ghost_na"] = gm is None
            per_box.append(r)
        print(f"[{chapter}] {img_rel} boxes={len(rows)} "
              f"residue={sum(r['residue_px'] for r in rows)}", flush=True)

    agg = {
        "n_boxes": len(per_box),
        "seed0": sum(1 for r in per_box if r["seed_px"] == 0),
        "residue_px_total": sum(r["residue_px"] for r in per_box),
        "boxes_with_residue": sum(1 for r in per_box if r["residue_px"] > 30),
        "grown_px_total": sum(r["grown_px"] for r in per_box),
        "ghost_risk_boxes": sum(1 for r in per_box if r["ghost_risk"]),
        "retries_total": sum(r["retries"] for r in per_box),
        "boxes_retried": sum(1 for r in per_box if r["retries"] > 0),
        "t_mask": round(t_mask, 1), "t_clean": round(t_clean, 1),
        "wall_secs": round(time.time() - t_all, 1),
    }
    return per_box, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--appcopy", required=True)
    ap.add_argument("--chapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rig = Rig(args.pkg, args.assets, args.appcopy)
    inpainter = make_inpainter(Path(args.assets) / "models" / "lama-stack-a125-b2.onnx")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    result = {}
    for arm, harness in (("baseline", False), ("verifier", True)):
        per_box, agg = run_arm(rig, args.chapter, harness, inpainter, args.limit)
        result[arm] = agg
        with open(out / f"per_box_{arm}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_box[0].keys()))
            w.writeheader(); w.writerows(per_box)
        print(f"ARM {arm}: {json.dumps(agg)}", flush=True)

    (out / "summary.json").write_text(json.dumps(
        {"chapter": args.chapter, "arms": result}, indent=1))
    print("CELL DONE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
