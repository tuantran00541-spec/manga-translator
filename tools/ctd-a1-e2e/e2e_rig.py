#!/usr/bin/env python3
"""CTD A1 e2e chapter-stage gate rig (one config x one chapter per run).

Boxes: 604 Kiuyha k2dark-s2 boxes from the A1 rig (chapters 424 =
wudang 192 + sm 118 + kowloon 114; ch124 180) with cached CTD component
probs for champ phe_hn06v2_s0 and v3_s0 glow_hn06v3_s0 (assets cache/).
Slice images + boxes manifest come from the ctd-eval-v1 package.

Configs:
  a_champ_old : champ, thr 0.30, T 1.0 (old decode)
  b_v3_a1     : v3_s0, thr 0.35, T 0.75 sigmoid(logit(p)/T) + rescue Rb
                (empty seed -> candidate p_merged>0.03, keep comp
                area>=30 & grad_frac>=0.10, total>=50, re-run faint+line_art)
                + suppressor S3 (drop comp area<300 & mean_p<0.55 &
                grad_frac<0.15)
  c_v3_old    : v3_s0, thr 0.30, T 1.0 (old decode)

Seed/grown: exact A1 replica on the pinned appcopy (ctd_mask md5
06117f9a5b6f70c8738f2da958d35983, REACH_ROUNDS=0): seed = p_T>thr ->
_faint_letters -> _line_art; grown = text_size -> grow -> _edge_fragments
-> _plate. Clean: app Inpainter.inpaint with BubbleBox(rect=first,
mask=grown), LaMa stack a125-b2, force_lama=True (same wiring as
strongest-chapter-test run_arm.py). No inpaint_settings.json in appcopy
tree -> hybrid API defaults (disabled); no paid API is called.

Outputs (per run): <out>/<chapter>/<img_stem>/{orig.png, mask_<cfg>.png,
clean_<cfg>.png}, per_box.csv, per_slice.csv, summary.json.
Wudang cells also emit the 34 boxless diagnostic slices (mask 0,
clean = orig) so the chapter is complete.
"""
import argparse, csv, json, shutil, sys, time
from pathlib import Path

import cv2
import numpy as np

EPS = 1e-6
RESCUE_RB = {"thr": 0.03, "A": 30, "G": 0.10, "P": 0.0, "K": 1, "Atot": 50}
SUPP_S3 = {"A": 300, "P": 0.55, "G": 0.15}
CONFIGS = {
    "a_champ_old": {"model": "champ", "thr": 0.30, "T": 1.0, "rescue": None, "suppress": None},
    "b_v3_a1": {"model": "v3_s0", "thr": 0.35, "T": 0.75, "rescue": RESCUE_RB, "suppress": SUPP_S3},
    "c_v3_old": {"model": "v3_s0", "thr": 0.30, "T": 1.0, "rescue": None, "suppress": None},
}
# A1 published gate totals: (chapters grown, chapters seed0, ch124 grown, ch124 seed0)
EXPECTED = {
    "a_champ_old": (13703708, 15, 6949190, 6),
    "b_v3_a1": (11983987, 13, 6840663, 5),
    "c_v3_old": (12548291, 28, 6931996, 8),
}


def temp(p, T):
    if T == 1.0:
        return p
    pc = np.clip(p, EPS, 1 - EPS)
    return 1.0 / (1.0 + np.exp(-np.log(pc / (1 - pc)) / T))


def grad_map(crop):
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1))


def feats2(mask, p, grad):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        m = labels == i
        out.append({"id": i, "area": int(stats[i, cv2.CC_STAT_AREA]),
                    "mean_p": float(p[m].mean()), "max_p": float(p[m].max()),
                    "core_frac": float((p[m] > 0.8).mean()),
                    "grad_frac": float((grad[m] > 60).mean())})
    return labels, out


def rescue_keep(f, r):
    return (f["area"] >= r["A"] and f["grad_frac"] >= r["G"] and f["mean_p"] >= r["P"]
            and f["core_frac"] >= r.get("C", 0.0) and f["max_p"] >= r.get("M", 0.0))


def rescue_box_ok(feats, r):
    keep = [f for f in feats if rescue_keep(f, r)]
    if len(keep) >= r.get("K", 1) and sum(f["area"] for f in keep) >= r.get("Atot", 0):
        return [f["id"] for f in keep]
    return []


def supp_drop(f, s):
    if s.get("mode") == "core":
        return f["core_frac"] < s["C"] and f["area"] < s["A"] and f["grad_frac"] < s["G"]
    return f["area"] < s["A"] and f["mean_p"] < s["P"] and f["grad_frac"] < s["G"]


class Rig:
    def __init__(self, pkg, assets, appcopy):
        sys.path.insert(0, str(appcopy))
        import app.detector.ctd_mask as cm
        self.cm = cm
        assert cm.REACH_ROUNDS == 0, cm.REACH_ROUNDS
        self.pkg = Path(pkg)
        self.cache = Path(assets) / "cache"
        self.meta = json.loads((self.cache / "meta.json").read_text())
        self._img = {}

    def merged_prob(self, branch, d, thr):
        cm = self.cm
        old = cm.THRESHOLD; cm.THRESHOLD = thr
        try:
            if branch == "strip": return d["1.0"]
            if branch == "strip15": return np.maximum(d["1.0"], d["1.5"])
            if branch == "huge": return cm._merge_coarse_prob(d["0.5"], d["0.25"], min_coarse=0.45)
            if branch == "clear": return d["1.0"]
            p = cm._merge_coarse_prob(d["1.0"], d["0.5"], min_coarse=0.35)
            if branch == "midlarge": return cm._merge_coarse_prob(p, d["0.25"], min_coarse=0.45)
            if branch == "small15": return np.maximum(p, d["1.5"])
            return p
        finally:
            cm.THRESHOLD = old

    def load_img(self, rel):
        if rel not in self._img:
            self._img.clear()
            self._img[rel] = cv2.imread(str(self.pkg / rel))
        return self._img[rel]

    def box_data(self, model, idx, meta):
        cm = self.cm
        z = np.load(self.cache / model / f"box_{idx:04d}.npz")
        branch = str(z["branch"]); first = tuple(int(v) for v in z["first"])
        comps = {k[1:]: z[k].astype(np.float32) / 65535.0 for k in z.files if k.startswith("s")}
        img = self.load_img(meta["img"])
        crop = img[first[1]:first[3], first[0]:first[2]].copy()
        ex1, ey1 = max(0, first[0] - cm.RING), max(0, first[1] - cm.RING)
        ex2 = min(img.shape[1], first[2] + cm.RING); ey2 = min(img.shape[0], first[3] + cm.RING)
        around = img[ey1:ey2, ex1:ex2].copy(); at = (first[1] - ey1, first[0] - ex1)
        return {"branch": branch, "first": first, "comps": comps, "crop": crop,
                "grad": grad_map(crop), "around": around, "at": at, "meta": meta, "idx": idx}

    def final_seed(self, b, thr, T, rescue=None, suppress=None):
        cm = self.cm
        pm = self.merged_prob(b["branch"], b["comps"], thr)
        p = temp(pm, T)
        old = cm.THRESHOLD; cm.THRESHOLD = thr
        try:
            seed = p > thr
            seed = cm._faint_letters(seed, p)
            seed = cm._line_art(b["around"], seed, b["at"], prob=p)
            sp = int(seed.sum()); r_flag = False; s_n = 0
            if suppress and sp > 0:
                labels, fs = feats2(seed, p, b["grad"])
                drop = [f["id"] for f in fs if supp_drop(f, suppress)]
                if drop:
                    s_n = len(drop); seed = seed & ~np.isin(labels, drop); sp = int(seed.sum())
            if rescue and sp == 0:
                cand = pm > rescue["thr"]
                if cand.any():
                    labels, fs = feats2(cand, pm, b["grad"])
                    keep = rescue_box_ok(fs, rescue)
                    if keep:
                        s2 = np.isin(labels, keep)
                        s2 = cm._faint_letters(s2, pm)
                        s2 = cm._line_art(b["around"], s2, b["at"], prob=pm)
                        if s2.any():
                            seed = s2; sp = int(s2.sum()); r_flag = True
            return seed, p, sp, r_flag, s_n
        finally:
            cm.THRESHOLD = old

    def grown_from_seed(self, b, seed, p):
        cm = self.cm
        img = self.load_img(b["meta"]["img"])
        H, W = img.shape[:2]
        bx1, by1, bx2, by2 = b["first"]
        ex1, ey1 = max(0, bx1 - cm.RING), max(0, by1 - cm.RING)
        ex2, ey2 = min(W, bx2 + cm.RING), min(H, by2 + cm.RING)
        ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
        ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
        bg = cv2.cvtColor(img[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
        size = cm.text_size(seed, p)
        grown = cm.grow(b["crop"], seed, bg, int(size * cm.REACH))
        grown = cm._edge_fragments(b["crop"], seed, grown, size, (by1 == 0, by2 == H))
        plate = cm._plate(b["crop"], seed, grown, bg, size, (bx1 > 0, by1 > 0, bx2 < W, by2 < H))
        if plate is not None:
            grown = grown | plate
        return grown


def make_inpainter(lama_path):
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    inp._prefer_dynamic = True
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--appcopy", required=True)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--chapter", required=True, choices=["wudang", "sm", "kowloon", "ch124"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = CONFIGS[args.config]
    rig = Rig(args.pkg, args.assets, args.appcopy)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    boxes_meta = rig.meta["boxes"]
    idxs = [i for i, m in enumerate(boxes_meta) if m["chapter"] == args.chapter]
    slices = {}
    for i in idxs:
        slices.setdefault(boxes_meta[i]["img"], []).append(i)
    print(f"config={args.config} chapter={args.chapter} slices={len(slices)} boxes={len(idxs)}", flush=True)

    per_box, per_slice = [], []
    slice_boxes = {}
    tot = {"grown": 0, "seed_px": 0, "seed0": 0, "rescued": 0, "suppressed": 0, "n_boxes": 0}
    t0 = time.time()
    for img_rel in sorted(slices):
        lst = []
        for i in slices[img_rel]:
            m = boxes_meta[i]
            b = rig.box_data(cfg["model"], i, m)
            seed, p, sp, r_flag, s_n = rig.final_seed(b, cfg["thr"], cfg["T"], cfg["rescue"], cfg["suppress"])
            grown = rig.grown_from_seed(b, seed, p)
            gp = int(grown.sum())
            tot["grown"] += gp; tot["seed_px"] += sp; tot["seed0"] += int(sp == 0)
            tot["rescued"] += int(r_flag); tot["suppressed"] += s_n; tot["n_boxes"] += 1
            per_box.append({"chapter": m["chapter"], "gate": m["gate"], "slice": m["slice"],
                            "img": img_rel, "box_idx": m["box_idx"], "box_i": i,
                            "x1": m["box"][0], "y1": m["box"][1], "x2": m["box"][2], "y2": m["box"][3],
                            "first_x1": b["first"][0], "first_y1": b["first"][1],
                            "first_x2": b["first"][2], "first_y2": b["first"][3],
                            "config": args.config, "seed_px": sp, "grown_px": gp,
                            "rescued": int(r_flag), "suppressed": s_n})
            lst.append((b["first"], grown))
        slice_boxes[img_rel] = lst
        print(f"[mask] {img_rel} {time.time()-t0:.0f}s", flush=True)

    with open(out / "per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_box[0].keys())); w.writeheader(); w.writerows(per_box)
    print("cell totals", tot, flush=True)

    from app.detector.boxes import BubbleBox
    inpainter = make_inpainter(Path(args.assets) / "models" / "lama-stack-a125-b2.onnx")

    def emit_slice(chapter, stem, img, canvas, bb, n_boxes, seed0, seed_px, grown_sum, slice_name, img_rel):
        sdir = out / chapter / stem
        sdir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sdir / "orig.png"), img)
        mask_path = sdir / f"mask_{args.config}.png"
        clean_path = sdir / f"clean_{args.config}.png"
        cv2.imwrite(str(mask_path), (canvas.astype(np.uint8) * 255))
        t1 = time.time()
        if bb:
            clean = inpainter.inpaint(img, bb)
            metrics = inpainter.last_metrics()
        else:
            clean = img.copy(); metrics = {}
        cv2.imwrite(str(clean_path), clean)
        print(f"[clean] {chapter}/{stem} boxes={len(bb)} mask_px={int(canvas.sum())} "
              f"{time.time()-t1:.1f}s lama_runs={metrics.get('lama_model_runs')}", flush=True)
        per_slice.append({"chapter": chapter, "slice": slice_name, "img": img_rel,
                          "config": args.config, "n_boxes": n_boxes, "seed0": seed0,
                          "seed_px": seed_px, "grown_px_sum": grown_sum,
                          "mask_union_px": int(canvas.sum()),
                          "mask_file": str(mask_path.relative_to(out)),
                          "clean_file": str(clean_path.relative_to(out))})
        with open(out / "per_slice.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_slice[0].keys())); w.writeheader(); w.writerows(per_slice)

    for img_rel in sorted(slices):
        m0 = boxes_meta[slices[img_rel][0]]
        img = cv2.imread(str(Path(args.pkg) / img_rel))
        H, W = img.shape[:2]
        canvas = np.zeros((H, W), bool)
        bb = []
        for first, grown in slice_boxes[img_rel]:
            canvas[first[1]:first[3], first[0]:first[2]] |= grown
            if grown.any():
                bb.append(BubbleBox(first[0], first[1], first[2], first[3], 1.0,
                                    mask=(grown.astype(np.uint8) * 255),
                                    source_model=cfg["model"], mask_source="text_segmenter",
                                    safe_to_inpaint=True, ocr_eligible=True))
        rows = [r for r in per_box if r["img"] == img_rel]
        emit_slice(args.chapter, Path(img_rel).stem, img, canvas, bb, len(rows),
                   sum(1 for r in rows if r["seed_px"] == 0), sum(r["seed_px"] for r in rows),
                   sum(r["grown_px"] for r in rows), m0["slice"], img_rel)

    if args.chapter == "wudang":
        extra = Path(args.assets) / "wudang_extra"
        for fn in sorted(extra.glob("*.png")):
            img = cv2.imread(str(fn))
            canvas = np.zeros(img.shape[:2], bool)
            emit_slice("wudang", f"wudang__{fn.stem}", img, canvas, [], 0, 0, 0, 0,
                       fn.name, f"wudang_extra/{fn.name}")

    summary = {"config": args.config, "chapter": args.chapter, "cfg": {k: v for k, v in cfg.items()},
               "totals": tot, "slices": len(per_slice),
               "expected_gate_totals": list(EXPECTED[args.config])}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("CELL DONE", summary, flush=True)


if __name__ == "__main__":
    main()
