"""CTD rescue-layer ablation rig (Worker B, 2026-12-13).

Replicates the phe-round baseline (eval_full.py protocol) and adds, per box:
  residual_prob_px   |(prob>FAINT) \\ grown| inside the original box core
                     -> ghost proxy: ink CTD itself suspects, mask missed
  residual_color_px  ink-like by Lab distance to rect-border bg, not grown,
                     inside box core -> ghost proxy independent of CTD prob
  halo_px            |(prob>FAINT) \\ grown| in ring dilate(grown, size/2)\\grown
                     -> halo proxy: suspected ink hugging the mask edge
  faint_px           |(FAINT<prob<=THR)| in rect (sub-threshold suspected ink)
  dialogue label     Wudang boxes matched (slice+IoU>=0.3) to fix2 report
                     lines; dialogue_covered = seed>0 among dialogue/display/
                     narration boxes; dialogue_clean also requires
                     residual_color_px <= max(40, 1% box_area)

Arms patch appcopy ctd_mask functions in-process (no app code edited).
Arm definitions live in arms.json next to this script; --arm NAME selects.
Baseline arm = no patches = production combo RR0+V6, thr 0.3, champion
phe_hn06v2_s0 (md5 b25bb553898796eda0bd43aabf28da1b).

Usage:
  ablation_eval.py --arm baseline --out-dir ../baseline [--smoke N]
                   [--skip-raw] [--pkg DIR] [--appcopy DIR]
Outputs: boxes.jsonl (chapters+ch124 rows), raw.jsonl, arm.json (aggregates).
Resume-safe: existing boxes.jsonl rows for the arm are kept.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WS = Path.home() / "workspace"
sys.path.insert(0, str(HERE))  # eval_full.py ships next to this script
import eval_full as ef  # raw protocol + agg (unchanged rig)

FAINT = 0.12
COLOR_TOL = 25.0  # Lab distance to border bg above which px counts ink-like


def load_dialogue_labels():
    """Wudang fix2 lines: (slice, box, type). slice names like 001_02.png."""
    import os
    assets = os.environ.get("CTD_ABLATION_ASSETS", "")
    p = (Path(assets) / "report_fix2.json" if assets
         else WS / "wudang-ch1-diagnostic/work/fix2-e/report_fix2.json")
    if not p.exists():
        return []
    rep = json.loads(p.read_text())
    return [(l["slice"], l["box"], l.get("type", "?"), l.get("ghost_px", 0))
            for l in rep.get("lines", [])]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua else 0.0


def label_box(chapter, slice_name, box, labels):
    if chapter != "wudang":
        return None, None
    best, bt, bg = 0.3, None, None
    for sl, lb, typ, ghost in labels:
        if sl != slice_name:
            continue
        v = iou(box, lb)
        if v >= best:
            best, bt, bg = v, typ, ghost
    return bt, bg


# ------------------------------------------------------------- arm patches
def apply_arm(cm, ops):
    applied = []
    for op in ops:
        if op == "faint_off":
            cm._faint_letters = lambda seed, prob: seed
        elif op == "lineart_off":
            cm._line_art = lambda around, seed, at, prob=None: seed
        elif op == "fringe_off":
            cm._fringe = lambda lab, seed, region, reach: region
        elif op == "plate_off":
            cm._plate = lambda *a, **k: None
        elif op == "edgefrag_off":
            cm._edge_fragments = lambda img, seed, grown, size, at_edge: grown
        elif op == "grow_off":
            def grow_outline(img, seed, bg, reach):
                reach = min(int(reach), 48)
                if reach < 1 or not seed.any():
                    return seed
                r = max(2, int(reach * cm.OUTLINE))
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)
                return cv2.dilate(seed.astype(np.uint8), k) > 0
            cm.grow = grow_outline
        elif op == "prob_plain":
            cm.probability = lambda img: np.maximum(cm._prob(img, 1.0),
                                                     cm._prob(img, 0.5))
        elif op == "prob_10only":
            cm.probability = lambda img: cm._prob(img, 1.0)
        elif op == "reach3_on":
            cm.REACH_ROUNDS = 3
        elif op == "pad0":
            cm.PAD_SHARE = 0.0
        elif op == "noop":
            pass
        else:
            raise ValueError(f"unknown op {op}")
        applied.append(op)
    return applied


# ------------------------------------------------------------- box metrics
class ProbCapture:
    """Wrap cm.probability to keep the last prob map (RR0: one call/box,
    crop == returned rect)."""
    def __init__(self, cm):
        self.cm = cm
        self.orig = cm.probability
        self.last = None
        cm.probability = self._wrap

    def _wrap(self, img):
        p = self.orig(img)
        self.last = p
        return p

    def restore(self):
        self.cm.probability = self.orig


def box_metrics(cm, img, box, rect, grown, seed, prob):
    bx1, by1, bx2, by2 = rect
    core = np.zeros(grown.shape, bool)
    cx1, cy1 = max(0, box[0]-bx1), max(0, box[1]-by1)
    cx2, cy2 = min(grown.shape[1], box[2]-bx1), min(grown.shape[0], box[3]-by1)
    if cx2 > cx1 and cy2 > cy1:
        core[cy1:cy2, cx1:cx2] = True
    m = {}
    if prob is not None and prob.shape == grown.shape:
        suspected = prob > FAINT
        m["faint_px"] = int(((prob > FAINT) & (prob <= cm.THRESHOLD)).sum())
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
    # color-based residual: Lab distance to rect-border background
    crop = img[by1:by2, bx1:bx2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.zeros(grown.shape, bool)
    border[:4, :] = border[-4:, :] = True
    border[:, :4] = border[:, -4:] = True
    bg_med = np.median(lab[border], axis=0)
    dist = np.linalg.norm(lab - bg_med, axis=-1)
    m["residual_color_px"] = int(((dist > COLOR_TOL) & ~grown & core).sum())
    m["inklike_core_px"] = int(((dist > COLOR_TOL) & core).sum())
    return m


def run_boxes(cm, pkg, jobs, gate, arm, labels, out_f, done, cap=None):
    rows = []
    n = 0
    cap_obj = ProbCapture(cm)
    for job in jobs:
        img = cv2.imread(str(pkg / job["img"]))
        assert img is not None, job["img"]
        for b in job["boxes"]:
            key = (arm, gate, job.get("chapter", "ch124"), job["slice"],
                   b["box_idx"])
            if key in done:
                continue
            if cap is not None and n >= cap:
                cap_obj.restore()
                return rows
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            cap_obj.last = None
            t0 = time.perf_counter()
            rect, grown, seed = cm.letter_mask(img, box, with_letters=True)
            prob = cap_obj.last
            if prob is not None and prob.shape != grown.shape:
                prob = None  # reach-expanded rect: prob crop mismatch
            rec = {"arm": arm, "gate": gate,
                   "chapter": job.get("chapter", "ch124"),
                   "slice": job["slice"], "box_idx": b["box_idx"],
                   "box": list(box), "rect": list(rect),
                   "seed_px": int(seed.sum()),
                   "grown_px": int(grown.sum()),
                   "box_area": int((box[2]-box[0]) * (box[3]-box[1])),
                   "seconds": round(time.perf_counter()-t0, 3)}
            rec.update(box_metrics(cm, img, box, rect, grown, seed, prob))
            typ, ghost = label_box(rec["chapter"], rec["slice"], box, labels)
            rec["line_type"] = typ
            rec["fix2_ghost_px"] = ghost
            rows.append(rec)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            n += 1
        print(f"{gate} {arm} {job['slice']} done ({n} new)", flush=True)
    cap_obj.restore()
    return rows


def agg(rows):
    def sub(rs):
        d = {"n": len(rs),
             "seed0": sum(1 for r in rs if r["seed_px"] == 0),
             "grown_px": sum(r["grown_px"] for r in rs),
             "seed_px": sum(r["seed_px"] for r in rs),
             "residual_prob_px": sum(r["residual_prob_px"] or 0 for r in rs),
             "residual_color_px": sum(r["residual_color_px"] for r in rs),
             "halo_px": sum(r["halo_px"] or 0 for r in rs),
             "faint_px": sum(r["faint_px"] or 0 for r in rs),
             "seconds": round(sum(r["seconds"] for r in rs), 1)}
        dia = [r for r in rs if r.get("line_type") in
               ("dialogue", "display", "narration")]
        if dia:
            d["dialogue_n"] = len(dia)
            d["dialogue_covered"] = round(
                sum(1 for r in dia if r["seed_px"] > 0) / len(dia), 4)
            d["dialogue_clean"] = round(
                sum(1 for r in dia if r["seed_px"] > 0 and
                    r["residual_color_px"] <= max(40, 0.01*r["box_area"]))
                / len(dia), 4)
            d["dialogue_seed0"] = [f"{r['slice']}#{r['box_idx']}"
                                   for r in dia if r["seed_px"] == 0]
        return d
    out = {}
    for gate in ("chapters", "ch124"):
        rs = [r for r in rows if r["gate"] == gate]
        if not rs:
            continue
        g = sub(rs)
        g["by_chapter"] = {ch: sub([r for r in rs if r["chapter"] == ch])
                           for ch in sorted({r["chapter"] for r in rs})}
        g["seed0_boxes"] = [f"{r['slice']}#{r['box_idx']}" for r in rs
                            if r["seed_px"] == 0]
        out[gate] = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-dir", required=True)
    import os
    ap.add_argument("--pkg", default=os.environ.get("CTD_EVAL_PKG", str(
        WS / "data-phe-20261212/work/ctd-eval-pkg-build")))
    ap.add_argument("--appcopy", default=os.environ.get("CTD_APPCOPY", str(
        HERE / "appcopy-pin")))
    ap.add_argument("--onnx", default="")
    ap.add_argument("--smoke", type=int, default=0,
                    help="cap boxes per gate (0=full)")
    ap.add_argument("--skip-raw", action="store_true")
    args = ap.parse_args()

    arms = json.loads((HERE / "arms.json").read_text())
    assert args.arm in arms, f"arm {args.arm} not in arms.json"
    ops = arms[args.arm]["ops"]

    pkg = Path(args.pkg)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pkg / "manifest.json").read_text())
    onnx = Path(args.onnx) if args.onnx else pkg / manifest["champion"]["file"]
    assert ef.md5_of(onnx) == manifest["champion"]["md5"], "onnx md5 mismatch"

    sys.path.insert(0, args.appcopy)
    import app.config as app_config
    import app.detector.ctd_mask as cm
    app_config.CTD_MODEL = str(onnx)
    cm.CTD_MODEL = str(onnx)
    cm._session = None
    applied = apply_arm(cm, ops)
    print(f"arm={args.arm} ops={applied} RR={cm.REACH_ROUNDS} "
          f"THR={cm.THRESHOLD} PAD_SHARE={cm.PAD_SHARE}", flush=True)

    labels = load_dialogue_labels()
    print(f"dialogue labels: {len(labels)} fix2 lines", flush=True)

    boxes_path = out / "boxes.jsonl"
    done = set()
    prior = []
    if boxes_path.exists():
        for line in boxes_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["gate"], r["chapter"], r["slice"],
                          r["box_idx"]))
                prior.append(r)
    cap = args.smoke or None
    with open(boxes_path, "a") as bf:
        rows = run_boxes(cm, pkg, manifest["chapters"]["jobs"], "chapters",
                         args.arm, labels, bf, done, cap)
        rows += run_boxes(cm, pkg, manifest["ch124"]["jobs"], "ch124",
                          args.arm, labels, bf, done, cap)
    all_rows = prior + rows

    raw_agg = None
    if not args.skip_raw:
        with open(out / "raw.jsonl", "w") as rf:
            raw_rows = ef.run_raw(onnx, pkg, manifest["raw"]["samples"],
                                  args.arm, rf)
        raw_agg = ef.agg_raw(raw_rows)

    payload = {"arm": args.arm, "ops": applied,
               "config": {"onnx": str(onnx),
                          "onnx_md5": ef.md5_of(onnx),
                          "reach_rounds": cm.REACH_ROUNDS,
                          "ink_threshold": cm.THRESHOLD,
                          "pad_share": cm.PAD_SHARE,
                          "appcopy": args.appcopy,
                          "pkg": str(pkg),
                          "smoke_cap": cap},
               "boxes": agg(all_rows), "raw": raw_agg}
    (out / "arm.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload["boxes"], indent=1)[:2000], flush=True)
    if raw_agg:
        print(f"raw ALL={raw_agg['ALL_cov']:.4f} FP={raw_agg['FP']:.4f} "
              f"glow={raw_agg['glow_recall']:.4f} "
              f"dialogue={raw_agg['dialogue_cov']:.4f}", flush=True)
    print("ARM DONE", flush=True)


if __name__ == "__main__":
    main()
