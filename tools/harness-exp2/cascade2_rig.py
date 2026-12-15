#!/usr/bin/env python3
"""Harness round 2, H2: Hayai -> LaMa-winner cascade with predicted-delta routing.

Round 1 (E2) verdict: escalating on raw Hayai ghost_pct (tau=8, below the
median) sent 48% of boxes to a LaMa stack that was *weaker* than Hayai on
the Wudang gate, so the cascade lost to Hayai-only. Advisor fix (session5,
E2): escalate on PREDICTED PAIRED DELTA (LaMa minus Hayai) with a 10-15%
budget, and use the production LaMa winner opset18 as the escalation
engine. This rig measures exactly that.

Data: hayai-eval-slices-v1 Wudang package (102 slices, boxes.jsonl +
masks + packaged Kiuyha/CTD ONNX), identical reconstruction to round 1
(train/hayai-bulk/app_gates.py gate_wudang: pad48, leftover x3). Boxes and
masks are FIXED, so every arm is paired per box.

Arms (same boxes/masks):
  A hayai_only      : Hayai ft2 clean (run_clean, leftover x3).
  B cascade_pred    : Hayai clean -> per-box predictor estimates
                      delta_ghost / delta_fringe (LaMa-winner minus Hayai)
                      from Hayai-side box features -> escalate only boxes
                      with pred delta_ghost < -0.5 AND pred delta_fringe
                      <= 0, ranked by predicted gain, hard-capped at
                      --budget-frac of eligible boxes (default 0.125).
                      Escalated boxes are re-cleaned by LaMa winner on the
                      ORIGINAL image and composited into the Hayai clean,
                      then leftover x3 with LaMa on escalated boxes only
                      (round-1 production semantics).
  C cascade_oracle  : same composite path, but escalation selected by the
                      MEASURED paired delta (per-box metrics of the full
                      LaMa-winner clean vs the Hayai clean) under the same
                      thresholds and budget cap. Upper bound: the gap
                      C-B is what the predictor leaves on the table.
  Ref lama_winner_only: full LaMa-winner clean; measured because the
                      paired per-box deltas (calibration + oracle) come
                      from it. Reported as a reference aggregate.

Calibration: only one chapter (Wudang) exists in this package, so
leave-one-chapter-out is impossible; slices are split 50/50 into
calibration / eval by a fixed-seed shuffle (--seed, --calib-frac).
The predictor is fit on calibration-slice boxes only and applied to eval
slices; arm B/C aggregates are reported on EVAL slices (honest held-out
numbers) and, for reference, on all slices. Arm A and the LaMa reference
are reported on eval slices too so all comparisons are same-set paired.

Predictor: two ridge regressions (numpy lstsq on standardized features,
no sklearn dependency) predicting delta_ghost and delta_fringe from
[ghost_hayai, fringe_hayai, resid_hayai, log_box_area, ink_density,
box_aspect]. Fit diagnostics (calibration R2, eval realized-vs-predicted
correlation) land in summary.json.

Stratified reporting subsets (eval slices, by Hayai per-slice metrics):
  top15_ghost, top15_fringe, random10 (fixed seed), screentone_heavy
  (tone-block fraction proxy: share of mask pixels whose |Laplacian|
  falls in the mid band 10..60 -- halftone dots live there; top quartile
  of eval slices. It is a proxy, labelled as such; N/A if the mask is
  empty on every eval slice.)

Outputs (in --out):
  per_box.csv   one row per eligible box (eval + calibration flagged):
                features, ghost/fringe/resid for Hayai and LaMa winner,
                measured deltas, predicted deltas, escalated_B/C,
                helped/hurt flags (measured delta sign).
  per_slice.csv one row per slice per arm (A/B/C/ref): ghost, fringe,
                resid, clean_sec, escalated count, subset tags.
  summary.json  aggregates, predictor coefficients + diagnostics,
                split manifest, subset breakdown, wall times per arm.
  eye/*.jpg     up to ~12 side-by-side JPGs (orig | Hayai | arm B) for
                slices where arm B flipped the slice ghost most strongly
                (top helped + top hurt), box outlines drawn.

Wall time: t_hayai and t_lama_full are measured directly. Arm B/C wall is
production-true: t_hayai + escalated-only LaMa inpaint + leftover time
(the full LaMa reference clean is a measurement cost of this rig, not a
production cost of the cascade; it is reported separately).

Self-test (no assets needed):  python cascade2_rig.py --selftest
"""
import argparse, csv, json, math, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

FEATURE_NAMES = ["ghost_hayai", "fringe_hayai", "resid_hayai",
                 "log_box_area", "ink_density", "box_aspect"]


# --------------------------------------------------------------------------
# Pure logic (numpy only; exercised by --selftest without any assets)
# --------------------------------------------------------------------------

def box_features(ghost_h, fringe_h, resid_h, box_w, box_h, ink_px, mask_px):
    """Feature vector for one box from Hayai-side measurements."""
    area = max(1.0, float(box_w) * float(box_h))
    return [
        float(ghost_h),
        float(fringe_h),
        float(resid_h),
        math.log(area),
        float(ink_px) / max(1.0, float(mask_px)),
        float(box_w) / max(1.0, float(box_h)),
    ]


class RidgePredictor:
    """Ridge regression on standardized features (numpy only)."""

    def __init__(self, lam=1.0):
        self.lam = float(lam)
        self.mu = None
        self.sd = None
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        Xs = (X - self.mu) / self.sd
        self.b = float(y.mean())
        yc = y - self.b
        A = Xs.T @ Xs + self.lam * np.eye(Xs.shape[1])
        self.w = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xs = (X - self.mu) / self.sd
        return Xs @ self.w + self.b

    def r2(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        p = self.predict(X)
        ss_res = float(((y - p) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    def coef_dict(self):
        return {"intercept": round(self.b, 4),
                "weights_standardized": {n: round(float(w), 4)
                                         for n, w in zip(FEATURE_NAMES, self.w)}}


def select_escalations(pred_dghost, pred_dfringe, budget_frac,
                       dghost_thr=-0.5, dfringe_thr=0.0):
    """Indices to escalate: predicted-delta gate + hard budget cap.

    Gate: pred delta_ghost < dghost_thr AND pred delta_fringe <= dfringe_thr.
    Cap: at most floor(budget_frac * n_boxes) boxes, ranked by predicted
    gain (-pred delta_ghost) descending. Returns (selected_set, n_candidates).
    """
    n = len(pred_dghost)
    cand = [i for i in range(n)
            if pred_dghost[i] < dghost_thr and pred_dfringe[i] <= dfringe_thr]
    cand.sort(key=lambda i: -(-pred_dghost[i]))
    cap = int(math.floor(budget_frac * n))
    return set(cand[:cap]), len(cand)


def split_slices(names, calib_frac=0.5, seed=42):
    """Deterministic calibration/eval split (single chapter -> slice split)."""
    order = sorted(names)
    rng = random.Random(seed)
    rng.shuffle(order)
    k = int(round(calib_frac * len(order)))
    return sorted(order[:k]), sorted(order[k:])


def stratified_subsets(slice_ghost, slice_fringe, tone_frac, seed=1234):
    """Subset tags per slice name. Inputs: dicts name -> value (eval slices)."""
    names = sorted(slice_ghost)
    n = len(names)
    out = {name: [] for name in names}
    if n == 0:
        return out
    k15 = max(1, int(math.ceil(0.15 * n)))
    for name in sorted(names, key=lambda s: -slice_ghost[s])[:k15]:
        out[name].append("top15_ghost")
    for name in sorted(names, key=lambda s: -slice_fringe[s])[:k15]:
        out[name].append("top15_fringe")
    rng = random.Random(seed)
    pool = list(names)
    rng.shuffle(pool)
    for name in pool[:max(1, int(math.ceil(0.10 * n)))]:
        out[name].append("random10")
    tone_vals = [tone_frac[s] for s in names if tone_frac.get(s) is not None]
    if tone_vals:
        thr = float(np.percentile(tone_vals, 75))
        for name in names:
            if tone_frac.get(name) is not None and tone_frac[name] >= thr:
                out[name].append("screentone_heavy")
    return out


def pearson_np(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def selftest():
    """Pure-logic smoke on synthetic data. No cv2, no assets."""
    rng = np.random.default_rng(7)
    n = 400
    ghost_h = rng.uniform(0, 60, n)
    fringe_h = rng.uniform(0, 80, n)
    resid_h = rng.uniform(0, 1, n)
    bw = rng.uniform(40, 400, n); bh = rng.uniform(20, 200, n)
    ink = rng.uniform(100, 5000, n); mask = ink * rng.uniform(1.5, 4, n)
    X = [box_features(ghost_h[i], fringe_h[i], resid_h[i], bw[i], bh[i],
                      ink[i], mask[i]) for i in range(n)]
    # ground truth: LaMa helps most where Hayai ghost is high
    dg_true = -0.25 * ghost_h + 0.05 * fringe_h + rng.normal(0, 1.5, n)
    df_true = -0.10 * fringe_h + rng.normal(0, 2.0, n)
    pred_g = RidgePredictor().fit(X[:200], dg_true[:200])
    pred_f = RidgePredictor().fit(X[:200], df_true[:200])
    r2 = pred_g.r2(X[200:], dg_true[200:])
    assert r2 > 0.5, f"predictor R2 too low: {r2}"
    pg = pred_g.predict(X[200:]); pf = pred_f.predict(X[200:])
    sel, ncand = select_escalations(pg, pf, budget_frac=0.125)
    assert len(sel) <= int(0.125 * 200), "budget cap violated"
    assert all(pg[i] < -0.5 and pf[i] <= 0 for i in sel), "gate violated"
    helped = sum(1 for i in sel if dg_true[200 + i] < 0)
    assert helped >= 0.7 * max(1, len(sel)), f"selection mostly hurts: {helped}/{len(sel)}"
    calib, ev = split_slices([f"s{i:03d}" for i in range(102)])
    assert len(calib) == 51 and len(ev) == 51 and not set(calib) & set(ev)
    subs = stratified_subsets({f"s{i}": float(i) for i in range(20)},
                              {f"s{i}": float(20 - i) for i in range(20)},
                              {f"s{i}": 0.1 for i in range(20)})
    assert sum("top15_ghost" in v for v in subs.values()) == 3
    assert sum("random10" in v for v in subs.values()) == 2
    print(f"SELFTEST PASS cascade2: pred R2={r2:.3f} sel={len(sel)}/{ncand} cand "
          f"helped={helped}/{len(sel)} split=51/51 subsets ok")
    return 0


# --------------------------------------------------------------------------
# Rig (runner only; cv2 / app imports are lazy so --selftest stays light)
# --------------------------------------------------------------------------

def make_lama_inpainter(lama_path):
    """Same wiring as round 1: force_lama, model pinned to the given ONNX."""
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    inp._prefer_dynamic = True
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def box_mask(comp, box):
    m = np.zeros(comp.shape, bool)
    x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if box.mask is not None:
        m[y1:y2, x1:x2] = box.mask > 0
    else:
        m[y1:y2, x1:x2] = comp[y1:y2, x1:x2] > 0
    return m


def tone_block_fraction(img, comp):
    """Screentone proxy: share of mask px with mid-band |Laplacian| (10..60)."""
    import cv2
    m = comp > 0
    if m.sum() < 100:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    return float(((lap >= 10) & (lap <= 60) & m).sum() / m.sum())


def escalate_composite(lama_inp, detector, img, clean_h, esc_boxes, comp):
    """Round-1 semantics: LaMa re-cleans escalated boxes on the ORIGINAL
    image, composites into the Hayai clean, leftover x3 with LaMa."""
    import cv2
    if not esc_boxes:
        return clean_h, 0, 0.0
    t0 = time.perf_counter()
    lama_redo = lama_inp.inpaint(img, esc_boxes)
    runs = lama_inp.last_metrics().get("lama_model_runs", 0)
    region = np.zeros(comp.shape, bool)
    for b in esc_boxes:
        region |= box_mask(comp, b)
    region = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    clean = clean_h.copy()
    clean[region] = lama_redo[region]
    targets, seen = esc_boxes, set()
    for _ in range(3):
        leftovers = [b for b in detector.leftover_boxes(clean, targets)
                     if (b.x1, b.y1, b.x2, b.y2) not in seen]
        if not leftovers:
            break
        seen.update((b.x1, b.y1, b.x2, b.y2) for b in leftovers)
        clean = lama_inp.inpaint(clean, leftovers)
        runs += lama_inp.last_metrics().get("lama_model_runs", 0)
        targets = leftovers
    return clean, runs, time.perf_counter() - t0


def draw_eye(img, clean_h, clean_b, boxes, esc_idx, title):
    """Side-by-side orig | Hayai | arm B with escalated boxes outlined."""
    import cv2
    def panel(im, label, draw_esc):
        p = im.copy()
        for i, b in enumerate(boxes):
            col = (0, 0, 255) if (draw_esc and i in esc_idx) else (0, 200, 0)
            cv2.rectangle(p, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), col, 2)
        cv2.putText(p, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 2, cv2.LINE_AA)
        return p
    h = min(img.shape[0], 1400)
    panels = []
    for im, lab, de in ((img, "ORIG", False), (clean_h, "HAYAI A", False),
                        (clean_b, "CASCADE B", True)):
        p = panel(im, lab, de)
        if p.shape[0] != h:
            p = cv2.resize(p, (int(p.shape[1] * h / p.shape[0]), h))
        panels.append(p)
    out = np.hstack(panels)
    cv2.putText(out, title[:110], (8, out.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="run pure-logic smoke on synthetic data and exit")
    ap.add_argument("--slices-dir")
    ap.add_argument("--hayai-onnx")
    ap.add_argument("--lama-winner-onnx",
                    help="LaMa winner opset18 ONNX (escalation engine)")
    ap.add_argument("--lama-onnx", default="",
                    help="round-1 arg name; fallback if --lama-winner-onnx unset")
    ap.add_argument("--out")
    ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--budget-frac", type=float, default=0.125,
                    help="hard escalation budget, fraction of eligible boxes")
    ap.add_argument("--dghost-thr", type=float, default=-0.5)
    ap.add_argument("--dfringe-thr", type=float, default=0.0)
    ap.add_argument("--calib-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eye-max", type=int, default=12)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    lama_path = args.lama_winner_onnx or args.lama_onnx
    if not (args.slices_dir and args.hayai_onnx and lama_path and args.out):
        ap.error("--slices-dir, --hayai-onnx, --lama-winner-onnx, --out required")

    import cv2
    import onnxruntime as ort
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "train" / "hayai-bulk"))
    import app_gates as ag
    from app.detector import ctd_mask as cm
    from app.detector import kiuyha_detector as kd
    from app.inpaint import clustering as cl

    slices_dir = Path(args.slices_dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)
    wdir = slices_dir / "wudang"
    recs = {}
    for line in (wdir / "boxes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["slice"]] = r
    names = sorted(recs)
    if args.max_slices:
        names = names[:args.max_slices]
    calib_names, eval_names = split_slices(names, args.calib_frac, args.seed)
    calib_set = set(calib_names)
    print(f"slices={len(names)} calib={len(calib_names)} eval={len(eval_names)} "
          f"budget={args.budget_frac} dghost_thr={args.dghost_thr}", flush=True)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(str(slices_dir / "models" / "ctd_wudang.onnx"),
                                       opts, providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(str(slices_dir / "models" / "kiuyha_wudang.onnx"))
    hayai_inp = ag.make_inpainter(args.hayai_onnx, ag.HayaiNoStretchWrapper)
    lama_inp = make_lama_inpainter(lama_path)
    cl.INPAINT_CROP_PADDING = 48

    # ---- pass 1: Hayai clean + LaMa-winner clean + per-box paired metrics
    per_box = []          # dicts, one per eligible box
    slice_data = {}       # name -> imgs/cleans/metrics kept for pass 2
    wall = {"hayai": 0.0, "lama_full_ref": 0.0}
    for name in names:
        rec = recs[name]
        img = cv2.imread(str(wdir / "slices" / name))
        comp = cv2.imread(str(wdir / "masks" / name), cv2.IMREAD_GRAYSCALE)
        if img is None or comp is None:
            slice_data[name] = {"error": "slice/mask missing"}
            continue
        boxes = ag.boxes_from_rec(rec, comp)
        t0 = time.perf_counter()
        clean_h, met_h = ag.run_clean(hayai_inp, detector, img, boxes)
        t_h = time.perf_counter() - t0
        t0 = time.perf_counter()
        clean_l, met_l = ag.run_clean(lama_inp, detector, img, boxes)
        t_l = time.perf_counter() - t0
        wall["hayai"] += t_h; wall["lama_full_ref"] += t_l
        sm_h = ag.slice_metrics(img, clean_h, comp)
        sm_l = ag.slice_metrics(img, clean_l, comp)
        slice_data[name] = {
            "img": img, "comp": comp, "boxes": boxes,
            "clean_h": clean_h, "clean_l": clean_l,
            "t_h": t_h, "t_l": t_l,
            "runs_h": met_h.get("lama_model_runs", 0),
            "runs_l": met_l.get("lama_model_runs", 0),
            "sm_h": sm_h, "sm_l": sm_l,
            "tone_frac": tone_block_fraction(img, comp),
            "error": "",
        }
        for bi, b in enumerate(boxes):
            if not (b.safe_to_inpaint and not b.deferred_reason):
                continue
            bm = box_mask(comp, b)
            if bm.sum() < 50:
                continue
            bm_u8 = bm.astype(np.uint8) * 255
            mb_h = ag.slice_metrics(img, clean_h, bm_u8)
            mb_l = ag.slice_metrics(img, clean_l, bm_u8)
            feats = box_features(mb_h["ghost_pct"], mb_h["fringe_pct"],
                                 mb_h["resid_mean"], b.x2 - b.x1, b.y2 - b.y1,
                                 mb_h.get("ink_px", 0), int(bm.sum()))
            per_box.append({
                "slice": name, "box_idx": bi,
                "split": "calib" if name in calib_set else "eval",
                "x1": int(b.x1), "y1": int(b.y1), "x2": int(b.x2), "y2": int(b.y2),
                "ghost_hayai": mb_h["ghost_pct"], "fringe_hayai": mb_h["fringe_pct"],
                "resid_hayai": mb_h["resid_mean"], "ink_px": mb_h.get("ink_px", 0),
                "ghost_lama": mb_l["ghost_pct"], "fringe_lama": mb_l["fringe_pct"],
                "resid_lama": mb_l["resid_mean"],
                "delta_ghost": round(mb_l["ghost_pct"] - mb_h["ghost_pct"], 3),
                "delta_fringe": round(mb_l["fringe_pct"] - mb_h["fringe_pct"], 3),
                "_feats": feats, "_box": b,
            })
        print(f"{name}: hayai ghost={sm_h['ghost_pct']} {t_h:.1f}s | "
              f"lama-winner ghost={sm_l['ghost_pct']} {t_l:.1f}s", flush=True)

    # ---- fit predictor on calibration boxes only
    calib_rows = [r for r in per_box if r["split"] == "calib"]
    eval_rows = [r for r in per_box if r["split"] == "eval"]
    if len(calib_rows) < 5 or len(eval_rows) < 5:
        raise SystemExit(f"not enough boxes: calib={len(calib_rows)} eval={len(eval_rows)}")
    Xc = [r["_feats"] for r in calib_rows]
    pred_g = RidgePredictor().fit(Xc, [r["delta_ghost"] for r in calib_rows])
    pred_f = RidgePredictor().fit(Xc, [r["delta_fringe"] for r in calib_rows])
    Xe = [r["_feats"] for r in eval_rows]
    pg = pred_g.predict(Xe); pf = pred_f.predict(Xe)
    for r, g, f in zip(eval_rows, pg, pf):
        r["pred_delta_ghost"] = round(float(g), 3)
        r["pred_delta_fringe"] = round(float(f), 3)
    for r in calib_rows:
        r["pred_delta_ghost"] = ""; r["pred_delta_fringe"] = ""

    sel_b, ncand_b = select_escalations(pg, pf, args.budget_frac,
                                        args.dghost_thr, args.dfringe_thr)
    sel_c, ncand_c = select_escalations(
        [r["delta_ghost"] for r in eval_rows],
        [r["delta_fringe"] for r in eval_rows],
        args.budget_frac, args.dghost_thr, args.dfringe_thr)
    esc_b = {id(eval_rows[i]) for i in sel_b}
    esc_c = {id(eval_rows[i]) for i in sel_c}
    for r in per_box:
        r["escalated_B"] = int(id(r) in esc_b)
        r["escalated_C"] = int(id(r) in esc_c)
        r["helped"] = int(r["delta_ghost"] < -0.5 and r["delta_fringe"] <= 0)
        r["hurt"] = int(r["delta_ghost"] > 0.5)
    print(f"predictor: calib R2 ghost={pred_g.r2(Xc, [r['delta_ghost'] for r in calib_rows]):.3f} "
          f"fringe={pred_f.r2(Xc, [r['delta_fringe'] for r in calib_rows]):.3f} | "
          f"B candidates={ncand_b} selected={len(sel_b)} | "
          f"C candidates={ncand_c} selected={len(sel_c)} (eval boxes={len(eval_rows)})",
          flush=True)

    # ---- pass 2: arms B and C on eval slices (+ A/ref rows for pairing)
    subsets = stratified_subsets(
        {n: slice_data[n]["sm_h"]["ghost_pct"] for n in eval_names
         if not slice_data[n].get("error")},
        {n: slice_data[n]["sm_h"]["fringe_pct"] for n in eval_names
         if not slice_data[n].get("error")},
        {n: slice_data[n]["tone_frac"] for n in eval_names
         if not slice_data[n].get("error")})
    slice_rows = []
    eye_candidates = []   # (abs_delta, name, clean_b, esc_box_indices)
    wall_b = wall_c = 0.0
    for name in names:
        sd = slice_data[name]
        if sd.get("error"):
            slice_rows.append({"slice": name, "arm": "", "error": sd["error"]})
            continue
        base = {"slice": name,
                "split": "calib" if name in calib_set else "eval",
                "subsets": ";".join(subsets.get(name, [])),
                "tone_frac": sd["tone_frac"], "n_boxes": len(sd["boxes"]),
                "error": ""}
        slice_rows.append({**base, "arm": "hayai_only", "clean_sec": round(sd["t_h"], 2),
                           "model_runs": sd["runs_h"], "escalated": 0, **sd["sm_h"]})
        slice_rows.append({**base, "arm": "lama_winner_only", "clean_sec": round(sd["t_l"], 2),
                           "model_runs": sd["runs_l"], "escalated": 0, **sd["sm_l"]})
        if name in calib_set:
            continue  # arms B/C are eval-only (predictor never sees calib at apply time)
        rows_here = [r for r in eval_rows if r["slice"] == name]
        for arm, esc_ids in (("cascade_pred", esc_b), ("cascade_oracle", esc_c)):
            esc_boxes = [r["_box"] for r in rows_here if id(r) in esc_ids]
            clean_x, runs_x, t_esc = escalate_composite(
                lama_inp, detector, sd["img"], sd["clean_h"], esc_boxes, sd["comp"])
            sm_x = ag.slice_metrics(sd["img"], clean_x, sd["comp"])
            t_arm = sd["t_h"] + t_esc
            if arm == "cascade_pred":
                wall_b += t_arm
                eye_candidates.append((abs(sm_x["ghost_pct"] - sd["sm_h"]["ghost_pct"]),
                                       sm_x["ghost_pct"] - sd["sm_h"]["ghost_pct"],
                                       name, clean_x,
                                       {r["box_idx"] for r in rows_here if id(r) in esc_ids}))
            else:
                wall_c += t_arm
            slice_rows.append({**base, "arm": arm, "clean_sec": round(t_arm, 2),
                               "model_runs": sd["runs_h"] + runs_x,
                               "escalated": len(esc_boxes), **sm_x})
        print(f"{name}: B/C done", flush=True)

    # ---- eye-check images: strongest flips under arm B
    helped = sorted([c for c in eye_candidates if c[1] < -0.2],
                    key=lambda c: -c[0])[: args.eye_max // 2]
    hurt = sorted([c for c in eye_candidates if c[1] > 0.2],
                  key=lambda c: -c[0])[: args.eye_max - len(helped)]
    eye_files = []
    for kind, group in (("helped", helped), ("hurt", hurt)):
        for _, dg, name, clean_b, esc_idx in group:
            sd = slice_data[name]
            img_eye = draw_eye(sd["img"], sd["clean_h"], clean_b, sd["boxes"],
                               esc_idx, f"{name} {kind} d_ghost={dg:+.2f} esc={len(esc_idx)}")
            fn = f"eye/{kind}_{Path(name).stem}.jpg"
            cv2.imwrite(str(out / fn), img_eye, [cv2.IMWRITE_JPEG_QUALITY, 88])
            eye_files.append(fn)

    # ---- write outputs
    box_fields = ["slice", "box_idx", "split", "x1", "y1", "x2", "y2",
                  "ghost_hayai", "fringe_hayai", "resid_hayai", "ink_px",
                  "ghost_lama", "fringe_lama", "resid_lama",
                  "delta_ghost", "delta_fringe",
                  "pred_delta_ghost", "pred_delta_fringe",
                  "escalated_B", "escalated_C", "helped", "hurt"]
    with open(out / "per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=box_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(per_box)
    slice_fields = ["slice", "split", "arm", "clean_sec", "model_runs",
                    "escalated", "n_boxes", "ink_px", "ghost_pct",
                    "resid_mean", "fringe_pct", "tone_frac", "subsets", "error"]
    with open(out / "per_slice.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=slice_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(slice_rows)

    def agg(rows):
        ink = sum(float(r["ink_px"]) for r in rows) or 1.0
        return {
            "slices": len(rows),
            "ghost_pct_inkw": round(sum(float(r["ghost_pct"]) * float(r["ink_px"]) for r in rows) / ink, 2),
            "fringe_pct_inkw": round(sum(float(r["fringe_pct"]) * float(r["ink_px"]) for r in rows) / ink, 2),
            "resid_mean_inkw": round(sum(float(r["resid_mean"]) * float(r["ink_px"]) for r in rows) / ink, 3),
            "clean_sec_total": round(sum(float(r["clean_sec"]) for r in rows), 1),
            "escalated_boxes": sum(int(r["escalated"]) for r in rows),
        }

    arms = {}
    for arm in ("hayai_only", "lama_winner_only", "cascade_pred", "cascade_oracle"):
        rs = [r for r in slice_rows if r.get("arm") == arm
              and r.get("split") == "eval" and not r.get("error")]
        if rs:
            arms[arm] = agg(rs)
    subset_agg = {}
    for tag in ("top15_ghost", "top15_fringe", "random10", "screentone_heavy"):
        subset_agg[tag] = {}
        for arm in ("hayai_only", "cascade_pred", "cascade_oracle"):
            rs = [r for r in slice_rows if r.get("arm") == arm
                  and tag in (r.get("subsets") or "") and not r.get("error")]
            if rs:
                subset_agg[tag][arm] = agg(rs)
    realized_corr = pearson_np(pg, [r["delta_ghost"] for r in eval_rows])
    summary = {
        "experiment": "H2 cascade predicted-delta (round 2)",
        "split": {"mode": "slice 50/50 (single chapter; LOCO impossible)",
                  "seed": args.seed, "calib_slices": calib_names,
                  "eval_slices": eval_names},
        "predictor": {
            "features": FEATURE_NAMES,
            "delta_ghost_model": pred_g.coef_dict(),
            "delta_fringe_model": pred_f.coef_dict(),
            "calib_R2_ghost": round(pred_g.r2(Xc, [r["delta_ghost"] for r in calib_rows]), 3),
            "calib_R2_fringe": round(pred_f.r2(Xc, [r["delta_fringe"] for r in calib_rows]), 3),
            "eval_corr_pred_vs_realized_ghost": (round(realized_corr, 3)
                                                 if realized_corr is not None else None),
        },
        "escalation": {
            "budget_frac": args.budget_frac,
            "dghost_thr": args.dghost_thr, "dfringe_thr": args.dfringe_thr,
            "eval_boxes": len(eval_rows),
            "B_candidates": ncand_b, "B_selected": len(sel_b),
            "C_candidates": ncand_c, "C_selected": len(sel_c),
            "B_selected_helped": sum(1 for i in sel_b if eval_rows[i]["helped"]),
            "B_selected_hurt": sum(1 for i in sel_b if eval_rows[i]["hurt"]),
            "oracle_pool_helped_total": sum(1 for r in eval_rows if r["helped"]),
        },
        "arms_eval": arms,
        "subsets_eval": subset_agg,
        "wall_sec": {"hayai_all_slices": round(wall["hayai"], 1),
                     "lama_full_ref_all_slices": round(wall["lama_full_ref"], 1),
                     "cascade_pred_eval": round(wall_b, 1),
                     "cascade_oracle_eval": round(wall_c, 1)},
        "eye_files": eye_files,
        "tone_proxy": "share of mask px with |Laplacian| in [10,60]; "
                      "screentone_heavy = top quartile of eval slices",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("CELL DONE", json.dumps({"arms_eval": arms, "escalation": summary["escalation"]}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
