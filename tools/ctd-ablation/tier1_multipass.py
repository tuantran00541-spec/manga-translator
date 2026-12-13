"""Tier-1 multi-arm single-pass rig v2 (Worker B, 2026-12-13; Worker A map
incorporated: grow sub-layers, prob branches, per-layer instrumentation).

One pass over 604 fixed boxes. Per box, probs computed once:
  prob_v6 (baseline), p1, p05, prob_025off, prob_15off, prob_pad0.
Post arms (18): baseline, faint_off, lineart_off, fringe_off, plate_off,
edgefrag_off, grow_off (worst-case bound), reach06, reach03, outline0,
prune_off, fringe_reach06 (combo), prob_10only, prob_max105, prob_025off,
prob_15off, prob10_faintoff (combo), pad0.
NOT single-pass: reach3_on -> legacy ablation_eval.py (OPEN if not run).

Baseline rows carry per-layer instrumentation: seed_raw_px (prob>thr),
seed_faint_px, seed_lineart_px, grown_prefringe_px, grown_grow_px,
grown_edge_px, grown_final_px, forwards (model forwards for prob_v6).
Equivalence: validate_equivalence.py vs localtest-full (PASS 18/18 smoke
before v2; re-validate after any change).

Usage: tier1_multipass.py --out-dir ../tier1 [--smoke N] [--arms a,b]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WS = Path.home() / "workspace"
sys.path.insert(0, str(HERE))  # eval_full.py ships next to this script
import eval_full as ef
from ablation_eval import box_metrics, label_box, load_dialogue_labels, agg

ARMS = ["baseline", "faint_off", "lineart_off", "fringe_off", "plate_off",
        "edgefrag_off", "grow_off", "reach06", "reach03", "outline0",
        "prune_off", "fringe_reach06", "prob_10only", "prob_max105",
        "prob_025off", "prob_15off", "prob10_faintoff", "pad0"]

FWD = {"n": 0}
_orig_prob = None


def count_forwards(cm):
    global _orig_prob
    _orig_prob = cm._prob
    def wrapped(img, scale):
        FWD["n"] += 1
        return _orig_prob(img, scale)
    cm._prob = wrapped


class ScaleCache:
    """Per-box _prob cache: each scale forward computed once, shared by
    baseline V6 + all prob variants. FWD counts logical forwards per
    variant (cache misses attributed to first requester; per-arm forward
    counts computed analytically from branch taken)."""
    def __init__(self, cm, img):
        self.cm = cm
        self.img = img
        self.cache = {}
        self.real_forwards = 0

    def prob(self, scale):
        if scale not in self.cache:
            self.cache[scale] = self.cm._prob(self.img, scale)
            self.real_forwards += 1
        return self.cache[scale]

    def variant(self, use025=True, use15=True):
        cm, img = self.cm, self.img
        h, w = img.shape[:2]
        fwd = 0
        if min(h, w) < 96:
            prob = self.prob(1.0); fwd += 1
            if use15 and float((prob > cm.CORE).mean()) < 0.02 and max(h, w) <= 1024:
                prob = np.maximum(prob, self.prob(1.5)); fwd += 1
            return prob, fwd
        if min(h, w) >= 480 and h * w >= 350_000:
            p05 = self.prob(0.5); fwd += 1
            if not use025:
                return p05, fwd
            p25 = self.prob(0.25); fwd += 1
            return cm._merge_coarse_prob(p05, p25, min_coarse=0.45), fwd
        p1 = self.prob(1.0); fwd += 1
        if float((p1 > cm.CORE).mean()) >= 0.015:
            return p1, fwd
        p05 = self.prob(0.5); fwd += 1
        prob = cm._merge_coarse_prob(p1, p05, min_coarse=0.35)
        if use025 and min(h, w) >= 360 and max(h, w) >= 560:
            p25 = self.prob(0.25); fwd += 1
            prob = cm._merge_coarse_prob(prob, p25, min_coarse=0.45)
        elif use15 and min(h, w) < 120 and max(h, w) < 320 and \
                float((prob > cm.CORE).mean()) < 0.015:
            prob = np.maximum(prob, self.prob(1.5)); fwd += 1
        return prob, fwd


def grow_noprune(cm, img, seed, bg, reach):
    """cm.grow replica minus prune block (ctd:299-310)."""
    reach = min(int(reach), 48)
    if reach < 1 or not seed.any() or len(bg) < 20:
        return seed
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = bg.astype(np.float32)
    r = max(2, int(reach * cm.OUTLINE))
    start = cv2.dilate(seed.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                 (2*r+1,)*2)) > 0
    far = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 3) > reach
    extra = lab[far][::7]
    if len(extra) >= 20:
        bg = np.concatenate([bg, extra])
    centers = cm._centres(bg, 6 if len(extra) >= 20 else 4)
    smooth = np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0),
                      cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)) < cm.EDGE
    open_ = ((cm._distance(lab.reshape(-1, 3), centers).reshape(lab.shape[:2])
              > np.percentile(cm._distance(bg, centers), 90) + 6) & smooth) | seed
    k3 = np.ones((3, 3), np.uint8)
    region = start
    for _ in range(reach):
        nxt = (cv2.dilate(region.astype(np.uint8), k3) > 0) & (open_ | region)
        if (nxt == region).all():
            break
        region = nxt
    return cm._fringe(lab, seed, region, reach)


def post_chain(cm, image, box, rect, prob, arm, instrument=False,
               grow_cache=None, bg=None, crop=None):
    bx1, by1, bx2, by2 = rect
    h, w = image.shape[:2]
    inst = {}
    seed = prob > cm.THRESHOLD
    inst["seed_raw_px"] = int(seed.sum())
    if arm not in ("faint_off", "prob10_faintoff"):
        seed = cm._faint_letters(seed, prob)
    inst["seed_faint_px"] = int(seed.sum())
    if crop is None:
        crop = image[by1:by2, bx1:bx2]
    ex1, ey1 = max(0, bx1 - cm.RING), max(0, by1 - cm.RING)
    ex2, ey2 = min(w, bx2 + cm.RING), min(h, by2 + cm.RING)
    if arm != "lineart_off":
        seed = cm._line_art(image[ey1:ey2, ex1:ex2], seed,
                            (by1 - ey1, bx1 - ex1), prob=prob)
    inst["seed_lineart_px"] = int(seed.sum())
    if bg is None:
        ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
        ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
        bg = cv2.cvtColor(image[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
    size = cm.text_size(seed, prob)
    reach_val = cm.REACH
    if arm in ("reach06", "fringe_reach06"):
        reach_val = 0.6
    elif arm == "reach03":
        reach_val = 0.3
    reach = int(size * reach_val)
    fringe_off = arm in ("fringe_off", "fringe_reach06")
    outline_val = 0.0 if arm == "outline0" else cm.OUTLINE
    prune = arm != "prune_off"
    if arm == "grow_off":
        r_ = min(reach, 48)
        if r_ >= 1 and seed.any():
            r = max(2, int(r_ * cm.OUTLINE))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)
            grown = cv2.dilate(seed.astype(np.uint8), k) > 0
        else:
            grown = seed
        inst["grown_prefringe_px"] = int(grown.sum())
    else:
        gkey = (hash(seed.tobytes()), reach, fringe_off, outline_val, prune)
        if grow_cache is not None and gkey in grow_cache:
            grown, pre = grow_cache[gkey]
            grown = grown.copy()
            inst["grown_prefringe_px"] = pre
        else:
            fringe_capture = {}
            orig_fringe = cm._fringe
            def fringe_wrap(lab, s, region, rch):
                fringe_capture["pre"] = int(region.sum())
                if fringe_off:
                    return region
                return orig_fringe(lab, s, region, rch)
            cm._fringe = fringe_wrap
            orig_outline = cm.OUTLINE
            cm.OUTLINE = outline_val
            try:
                if prune:
                    grown = cm.grow(crop, seed, bg, reach)
                else:
                    grown = grow_noprune(cm, crop, seed, bg, reach)
            finally:
                cm._fringe = orig_fringe
                cm.OUTLINE = orig_outline
            pre = fringe_capture.get("pre", int(grown.sum()))
            inst["grown_prefringe_px"] = pre
            if grow_cache is not None:
                grow_cache[gkey] = (grown.copy(), pre)
    inst["grown_grow_px"] = int(grown.sum())
    if arm != "edgefrag_off":
        grown = cm._edge_fragments(crop, seed, grown, size,
                                   (by1 == 0, by2 == h))
    inst["grown_edge_px"] = int(grown.sum())
    if arm != "plate_off":
        plate = cm._plate(crop, seed, grown, bg, size,
                          (bx1 > 0, by1 > 0, bx2 < w, by2 < h))
        if plate is not None:
            grown = grown | plate
    inst["grown_final_px"] = int(grown.sum())
    inst["text_size_inst"] = int(size)
    return grown, seed, inst


def metrics_cached(cm, image, box, rect, grown, seed, prob, dist):
    """box_metrics with precomputed Lab-distance map (per rect)."""
    bx1, by1, bx2, by2 = rect
    core = np.zeros(grown.shape, bool)
    cx1, cy1 = max(0, box[0]-bx1), max(0, box[1]-by1)
    cx2, cy2 = min(grown.shape[1], box[2]-bx1), min(grown.shape[0], box[3]-by1)
    if cx2 > cx1 and cy2 > cy1:
        core[cy1:cy2, cx1:cx2] = True
    m = {}
    if prob is not None and prob.shape == grown.shape:
        suspected = prob > 0.12
        m["faint_px"] = int(((prob > 0.12) & (prob <= cm.THRESHOLD)).sum())
        m["residual_prob_px"] = int((suspected & ~grown & core).sum())
        size = cm.text_size(seed, prob) or 12
        r = max(3, size // 2)
        ring = (cv2.dilate(grown.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                     (2*r+1,)*2)) > 0) & ~grown
        m["halo_px"] = int((suspected & ring).sum())
        m["text_size"] = int(size)
    else:
        m.update(faint_px=None, residual_prob_px=None, halo_px=None,
                 text_size=None)
    m["residual_color_px"] = int(((dist > 25.0) & ~grown & core).sum())
    m["inklike_core_px"] = int(((dist > 25.0) & core).sum())
    return m


def rect_dist(image, rect):
    bx1, by1, bx2, by2 = rect
    crop = image[by1:by2, bx1:bx2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.zeros(lab.shape[:2], bool)
    border[:4, :] = border[-4:, :] = True
    border[:, :4] = border[:, -4:] = True
    bg_med = np.median(lab[border], axis=0)
    return np.linalg.norm(lab - bg_med, axis=-1)


def first_rect(cm, image, box, pad_share=None):
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    ps = cm.PAD_SHARE if pad_share is None else pad_share
    pad = min(48, max(8, int((y2 - y1) * ps))) if ps > 0 else 0
    return (max(0, x1 - pad), max(0, y1 - pad),
            min(w, x2 + pad), min(h, y2 + pad))


def run_box_arms(cm, image, box, arms):
    out = {}
    rect = first_rect(cm, image, box)
    bx1, by1, bx2, by2 = rect
    if min(bx2 - bx1, by2 - by1) < 8:
        empty = np.zeros((max(0, by2-by1), max(0, bx2-bx1)), bool)
        return {a: (rect, empty, empty, None, {}, 0, None) for a in arms}
    crop = image[by1:by2, bx1:bx2]
    sc = ScaleCache(cm, crop)
    prob_v6, fwd_v6 = sc.variant()
    probs = {"baseline": prob_v6}
    fwds = {"baseline": fwd_v6}
    if any(a in arms for a in ("prob_10only", "prob_max105",
                               "prob10_faintoff")):
        p1 = sc.prob(1.0)
        probs["prob_10only"] = p1
        probs["prob10_faintoff"] = p1
        fwds["prob_10only"] = fwds["prob10_faintoff"] = 1
        if "prob_max105" in arms:
            probs["prob_max105"] = np.maximum(p1, sc.prob(0.5))
            fwds["prob_max105"] = 2
    if "prob_025off" in arms:
        probs["prob_025off"], fwds["prob_025off"] = sc.variant(use025=False)
    if "prob_15off" in arms:
        probs["prob_15off"], fwds["prob_15off"] = sc.variant(use15=False)
    # shared per-rect assets
    h, w = image.shape[:2]
    ex1, ey1 = max(0, bx1 - cm.RING), max(0, by1 - cm.RING)
    ex2, ey2 = min(w, bx2 + cm.RING), min(h, by2 + cm.RING)
    ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
    ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
    bg = cv2.cvtColor(image[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
    dist = rect_dist(image, rect)
    grow_cache = {}
    for arm in arms:
        if arm == "pad0":
            r0 = first_rect(cm, image, box, pad_share=0.0)
            c0 = image[r0[1]:r0[3], r0[0]:r0[2]]
            if min(c0.shape[:2]) < 8:
                empty = np.zeros(c0.shape[:2], bool)
                out[arm] = (r0, empty, empty, None, {}, 0, None)
            else:
                sc0 = ScaleCache(cm, c0)
                p0, f0 = sc0.variant()
                g, s, inst = post_chain(cm, image, box, r0, p0, "baseline")
                out[arm] = (r0, g, s, p0, inst, f0, rect_dist(image, r0))
            continue
        prob = probs.get(arm, prob_v6)
        g, s, inst = post_chain(cm, image, box, rect, prob, arm,
                                instrument=(arm == "baseline"),
                                grow_cache=grow_cache, bg=bg, crop=crop)
        out[arm] = (rect, g, s, prob, inst, fwds.get(arm, fwd_v6), dist)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    import os
    ap.add_argument("--pkg", default=os.environ.get("CTD_EVAL_PKG", str(
        WS / "data-phe-20261212/work/ctd-eval-pkg-build")))
    ap.add_argument("--appcopy", default=os.environ.get("CTD_APPCOPY", str(
        HERE / "appcopy-pin")))
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--skip-raw", action="store_true")
    args = ap.parse_args()
    arms = args.arms.split(",")
    pkg = Path(args.pkg); out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pkg / "manifest.json").read_text())
    onnx = pkg / manifest["champion"]["file"]
    assert ef.md5_of(onnx) == manifest["champion"]["md5"]
    sys.path.insert(0, args.appcopy)
    import app.config as app_config
    import app.detector.ctd_mask as cm
    app_config.CTD_MODEL = str(onnx); cm.CTD_MODEL = str(onnx)
    cm._session = None
    assert cm.REACH_ROUNDS == 0
    count_forwards(cm)
    labels = load_dialogue_labels()
    consts = {"THRESHOLD": cm.THRESHOLD, "REACH": cm.REACH,
              "OUTLINE": cm.OUTLINE, "EDGE": cm.EDGE, "RING": cm.RING,
              "PAD_SHARE": cm.PAD_SHARE, "FRINGE": cm.FRINGE,
              "REACH_ROUNDS": cm.REACH_ROUNDS, "CHAIN": cm.CHAIN,
              "FAINT": cm.FAINT, "CORE": cm.CORE,
              "ctd_mask_md5": ef.md5_of(
                  Path(args.appcopy) / "app/detector/ctd_mask.py")}
    print("consts:", consts, flush=True)

    boxes_path = out / "boxes.jsonl"
    done = set(); prior = []
    if boxes_path.exists():
        for line in boxes_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["gate"], r["chapter"], r["slice"],
                          r["box_idx"]))
                prior.append(r)
    cap = args.smoke or None
    rows = []
    with open(boxes_path, "a") as bf:
        for gate, jobs in (("chapters", manifest["chapters"]["jobs"]),
                           ("ch124", manifest["ch124"]["jobs"])):
            n_gate = 0
            for job in jobs:
                if cap is not None and n_gate >= cap:
                    break
                img = cv2.imread(str(pkg / job["img"]))
                assert img is not None, job["img"]
                for b in job["boxes"]:
                    if cap is not None and n_gate >= cap:
                        break
                    key0 = (arms[0], gate, job.get("chapter", "ch124"),
                            job["slice"], b["box_idx"])
                    if key0 in done:
                        n_gate += 1
                        continue
                    box = (b["x1"], b["y1"], b["x2"], b["y2"])
                    t0 = time.perf_counter()
                    results = run_box_arms(cm, img, box, arms)
                    wall = time.perf_counter() - t0
                    for arm, (rect, grown, seed, prob, inst, fwd, dist) in \
                            results.items():
                        rec = {"arm": arm, "gate": gate,
                               "chapter": job.get("chapter", "ch124"),
                               "slice": job["slice"], "box_idx": b["box_idx"],
                               "box": list(box), "rect": list(rect),
                               "seed_px": int(seed.sum()),
                               "grown_px": int(grown.sum()),
                               "box_area": int((box[2]-box[0])*(box[3]-box[1])),
                               "seconds": round(wall / len(arms), 3),
                               "forwards": fwd}
                        if arm == "baseline":
                            rec.update(inst)
                        if dist is not None:
                            rec.update(metrics_cached(cm, img, box, rect,
                                                      grown, seed, prob,
                                                      dist))
                        else:
                            rec.update(box_metrics(cm, img, box, rect,
                                                   grown, seed, prob))
                        typ, ghost = label_box(rec["chapter"], rec["slice"],
                                               box, labels)
                        rec["line_type"] = typ
                        rec["fix2_ghost_px"] = ghost
                        rows.append(rec)
                        bf.write(json.dumps(rec) + "\n")
                    bf.flush()
                    n_gate += 1
                print(f"{gate} {job['slice']} done ({n_gate})", flush=True)
    all_rows = prior + rows
    summary = {a: agg([r for r in all_rows if r["arm"] == a])
               for a in arms if any(r["arm"] == a for r in all_rows)}
    # per-layer fire counts from baseline instrumentation
    base_rows = [r for r in all_rows if r["arm"] == "baseline"
                 and "seed_raw_px" in r]
    fires = {}
    for layer, a, b in (("faint", "seed_faint_px", "seed_raw_px"),
                        ("lineart", "seed_lineart_px", "seed_faint_px"),
                        ("fringe", "grown_grow_px", "grown_prefringe_px"),
                        ("edgefrag", "grown_edge_px", "grown_grow_px"),
                        ("plate", "grown_final_px", "grown_edge_px")):
        fires[layer] = {
            "boxes_fired": sum(1 for r in base_rows if r[a] != r[b]),
            "px_delta_total": sum(r[a] - r[b] for r in base_rows),
            "n_boxes": len(base_rows)}
    raw_agg = None
    if not args.skip_raw:
        with open(out / "raw.jsonl", "w") as rf:
            raw_rows = ef.run_raw(onnx, pkg, manifest["raw"]["samples"],
                                  "baseline", rf)
        raw_agg = ef.agg_raw(raw_rows)
    payload = {"config": {"onnx_md5": ef.md5_of(onnx), "arms": arms,
                          "consts": consts, "smoke_cap": cap},
               "arms_summary": summary, "layer_fires": fires,
               "raw_baseline": raw_agg}
    (out / "arms_summary.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(fires, indent=1), flush=True)
    print("MULTIPASS DONE", flush=True)


if __name__ == "__main__":
    main()
