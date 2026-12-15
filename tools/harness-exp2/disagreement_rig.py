#!/usr/bin/env python3
"""Harness round 2, H3: Kiuyha S0 disagreement shadow + targeted re-decode.

Round 1 (E3) verdict: an extra 1.5x TTA scale pass at S0 was neutral
(lost 10->10, mask_ghost +1.0%, t_detect +27%) because S0 already runs
several passes (coarse + page windows + overview aux at 3 widths +
native/packed-rotated aux). Advisor fix (session5, E3): delete the extra
pass; instead measure DISAGREEMENT among the existing S0 passes, mine
high-disagreement boxes as hard cases, and spend a <5% budget on targeted
native-crop re-decode of only those boxes, with paired acceptance.

App version: this rig imports the app from a checkout of CURRENT main
(81f46555e at writing). Round 1 pinned app f4f39e792 and applied the F2
gate set by monkeypatch (run_ablation.Gates) because that pin predated
the in-app F2 integration. On current main, F2 + nextleg are deployed
in-app, so NO monkeypatch is needed or applied by default
(--f2-mode app). The monkeypatch path is kept only as a legacy option
for re-running against an old pin; it requires tools/kiuyha-f2-e2e/
run_ablation.py in the rig checkout and prints a loud warning.

S0 pass capture: the detector's per-pass raw-box methods are wrapped
defensively (candidate names from rig-hooks section 3.1: _coarse_boxes,
page_boxes/_page_boxes, _overview_boxes, _native_aux_boxes,
_packed_rotated_aux_boxes, _rotated_boxes). Each wrapped call records
(pass_name, [(x1,y1,x2,y2,score), ...]) for the slice being detected.
Methods missing on the checked-out main are logged and skipped; if fewer
than 2 passes are captured the rig still runs the baseline arm and
reports disagreement as N/A instead of crashing (the capture diagnostic
lands in summary.json so a silent wiring miss cannot fake a result).

Box matching across passes (definition): greedy IoU clustering.
All pass boxes are pooled; repeatedly take the highest-confidence
unassigned box as a cluster seed, then greedily attach the best-IoU
(>= 0.5) unassigned box from each other pass. Leftover boxes form
singleton clusters. Per cluster:
  n_present      passes contributing a box (count agreement)
  mean_iou       mean pairwise IoU of member boxes vs the seed box
  conf_mean/var  confidence mean and variance across members
  disagreement   0.5*(1-mean_iou) + 0.3*(1 - n_present/n_passes)
                 + 0.2*min(1, conf_std/0.15)
High-disagreement := disagreement >= --disagree-thr (default 0.35)
OR n_present == 1 (singleton: only one pass saw it).

Targeted native-crop re-decode: high-disagreement clusters ranked by
disagreement score; at most floor(--budget-frac * n_s0_boxes) clusters
per slice are re-decoded (default budget 0.05). Re-decode crops the
ORIGINAL slice around the cluster box with padding (--crop-pad px,
default 64) and runs the detector's raw forward on the crop at native
scale (no slice-level downscale), mapping boxes back to slice coords.

Paired acceptance (each decision logged with its reason):
  ACCEPT-REPLACE  re-decode returns a box with IoU >= 0.5 to the cluster
                  box and conf >= cluster conf_mean: the native view
                  confirms the box; replace the matched final pred's
                  coords with the re-decoded box (disagreement resolved
                  by a sharper view).
  ACCEPT-ADD      re-decode returns a box with IoU < 0.3 to every S0 box
                  and conf >= --add-conf (default 0.5): a high-confidence
                  box the slice-level passes missed; append as new pred.
  REJECT          anything else (low-conf conflict, or empty re-decode):
                  keep the S0 result unchanged. Deletion is never
                  accepted in this shadow design: an empty crop is not
                  evidence the text is absent.
Accepted changes are applied to the final pred list (replace coords /
append BubbleBox), then CTD letter_mask + LaMa clean + GT scoring run
identically for both arms, so every metric delta is paired. Known
approximation, stated plainly: added/replaced boxes bypass the
text_boxes gate chain that S0 boxes passed through; the conf floor and
the downstream CTD seed measurement are the guards, and seed0_art /
n_pred are reported so gate-bypass cost is visible.

Arms per slice:
  s0_base    det.detect(img) exactly as the app runs it.
  s0_target  s0_base preds + accepted re-decode changes.
Metrics (paired vs s0_base, same definitions as round-1 kiuyha rig):
lost_dialogue, partial_dialogue, seed0_text, seed0_art, mask_ghost_px,
ghost_risk (ghost_v3), n_pred, t_detect (target arm includes re-decode
time), t_ctd, t_clean; plus disagreement_rate (high-disagreement
clusters / all clusters), targeted_rate (re-decoded / S0 boxes),
hard-case yield (high-disagreement count, accepted changes count).

Outputs (in --out):
  per_gt.csv / per_pred.csv / per_slice.csv  (arm column distinguishes)
  summary.json   paired totals per arm + disagreement diagnostics
  hard_cases.json every high-disagreement cluster: slice, box, score,
                  reasons, per-pass presence, re-decode decision+reason,
                  GT overlap when GT exists
  eye/*.jpg      up to ~12 crops around GT dialogue boxes whose lost
                  status flipped between arms (orig crop with GT box,
                  base preds red, target preds green)

Self-test (no assets needed):  python disagreement_rig.py --selftest
"""
import argparse, csv, json, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Candidate S0 pass method names on KiuyhaTextDetector (rig-hooks 3.1).
# The first existing name per pass key is wrapped; misses are reported.
PASS_CANDIDATES = {
    "coarse": ["_coarse_boxes", "coarse_boxes"],
    "page": ["page_boxes", "_page_boxes"],
    "overview": ["_overview_boxes", "overview_boxes"],
    "native_aux": ["_native_aux_boxes", "native_aux_boxes"],
    "packed_rotated_aux": ["_packed_rotated_aux_boxes", "packed_rotated_aux_boxes"],
    "rotated": ["_rotated_boxes", "rotated_boxes"],
}
RAW_FORWARD_CANDIDATES = ["raw_boxes", "_run_raw_boxes", "_raw_slice_boxes"]


# --------------------------------------------------------------------------
# Pure logic (numpy only; exercised by --selftest without any assets)
# --------------------------------------------------------------------------

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def normalize_boxes(raw):
    """Normalize detector raw output to [(x1,y1,x2,y2,conf), ...].

    Accepts tuples/lists of length >=4 (5th = score if present) and
    BubbleBox-like objects with x1..y2 + confidence/conf attributes.
    """
    out = []
    if raw is None:
        return out
    for b in raw:
        if hasattr(b, "x1"):
            conf = float(getattr(b, "confidence", getattr(b, "conf", 1.0)))
            out.append((int(b.x1), int(b.y1), int(b.x2), int(b.y2), conf))
        else:
            seq = list(b)
            if len(seq) < 4:
                continue
            conf = float(seq[4]) if len(seq) >= 5 else 1.0
            out.append((int(seq[0]), int(seq[1]), int(seq[2]), int(seq[3]), conf))
    return out


def cluster_pass_boxes(passes, iou_thr=0.5):
    """Greedy IoU clustering of boxes across S0 passes.

    passes: {pass_name: [(x1,y1,x2,y2,conf), ...]}. Returns list of
    clusters: {seed_box, members: {pass_name: box}, n_present, mean_iou,
    conf_mean, conf_var, disagreement, reasons[]}.
    """
    pass_names = [p for p in passes if passes[p]]
    n_passes = max(1, len(passes))
    pool = []  # (pass_name, box, used)
    for p in pass_names:
        for b in passes[p]:
            pool.append([p, b, False])
    pool.sort(key=lambda e: -e[1][4])  # highest-confidence boxes seed clusters
    clusters = []
    for entry in pool:
        if entry[2]:
            continue
        entry[2] = True
        seed_pass, seed_box = entry[0], entry[1]
        members = {seed_pass: seed_box}
        for p in pass_names:
            if p == seed_pass:
                continue
            best, best_iou = None, iou_thr
            for e in pool:
                if e[2] or e[0] != p:
                    continue
                v = iou(seed_box, e[1])
                if v >= best_iou:
                    best, best_iou = e, v
            if best is not None:
                best[2] = True
                members[p] = best[1]
        ious = [iou(seed_box, b) for p, b in members.items() if p != seed_pass]
        mean_iou = float(np.mean(ious)) if ious else 1.0
        confs = [b[4] for b in members.values()]
        conf_mean = float(np.mean(confs))
        conf_var = float(np.var(confs)) if len(confs) > 1 else 0.0
        conf_std = math.sqrt(conf_var)
        n_present = len(members)
        disagreement = (0.5 * (1.0 - mean_iou)
                        + 0.3 * (1.0 - n_present / n_passes)
                        + 0.2 * min(1.0, conf_std / 0.15))
        reasons = []
        if n_present == 1:
            reasons.append("singleton: seen by 1 pass only")
        if mean_iou < 0.6 and n_present > 1:
            reasons.append(f"low cross-pass IoU {mean_iou:.2f}")
        if n_present < n_passes:
            reasons.append(f"count mismatch: {n_present}/{n_passes} passes")
        if conf_std > 0.1:
            reasons.append(f"confidence spread std={conf_std:.2f}")
        clusters.append({
            "seed_box": list(seed_box[:4]), "seed_conf": seed_box[4],
            "members": {p: list(b) for p, b in members.items()},
            "n_present": n_present, "n_passes": n_passes,
            "mean_iou": round(mean_iou, 4),
            "conf_mean": round(conf_mean, 4), "conf_var": round(conf_var, 4),
            "disagreement": round(float(disagreement), 4),
            "reasons": reasons,
        })
    return clusters


def is_high_disagreement(cluster, thr=0.35):
    return cluster["disagreement"] >= thr or cluster["n_present"] == 1


def select_targets(clusters, n_s0_boxes, budget_frac=0.05, thr=0.35, budget_credit=0.0):
    """High-disagreement clusters to re-decode, budget-capped by score.

    budget_credit carries fractional budget across slices so the
    chapter-level targeted rate stays <= budget_frac while still
    firing on slices with few boxes (per-slice floor would be 0).
    Returns (targets, high, new_credit).
    """
    high = [c for c in clusters if is_high_disagreement(c, thr)]
    high.sort(key=lambda c: -c["disagreement"])
    credit = budget_credit + budget_frac * max(1, n_s0_boxes)
    cap = int(math.floor(credit))
    targets = high[:cap]
    return targets, high, credit - len(targets)


def acceptance_decision(cluster, redecode_boxes, s0_boxes, add_conf=0.5):
    """Paired acceptance for one re-decoded cluster.

    Returns (decision, reason, accepted_box_or_None) where decision is
    ACCEPT-REPLACE / ACCEPT-ADD / REJECT (see module docstring).
    """
    cbox = cluster["seed_box"]
    confirm = None
    for b in redecode_boxes:
        if iou(cbox, b) >= 0.5 and b[4] >= cluster["conf_mean"]:
            if confirm is None or b[4] > confirm[4]:
                confirm = b
    if confirm is not None:
        return ("ACCEPT-REPLACE",
                f"native crop confirms box (IoU {iou(cbox, confirm):.2f}, "
                f"conf {confirm[4]:.2f} >= cluster mean {cluster['conf_mean']:.2f})",
                list(confirm[:4]))
    for b in redecode_boxes:
        if b[4] >= add_conf and all(iou(b, s) < 0.3 for s in s0_boxes):
            return ("ACCEPT-ADD",
                    f"new high-conf box missed by S0 passes (conf {b[4]:.2f})",
                    list(b[:4]))
    if not redecode_boxes:
        return ("REJECT", "native crop returned no box; empty crop is not "
                "evidence of absence, S0 box kept", None)
    return ("REJECT", "re-decode boxes neither confirm the cluster nor add "
            "a high-conf new box; S0 result kept", None)


def cover_frac(box, preds):
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return 0.0
    m = np.zeros((h, w), bool)
    for p in preds:
        ix1, iy1 = max(x1, int(p[0])) - x1, max(y1, int(p[1])) - y1
        ix2, iy2 = min(x2, int(p[2])) - x1, min(y2, int(p[3])) - y1
        if ix2 > ix1 and iy2 > iy1:
            m[iy1:iy2, ix1:ix2] = True
    return float(m.mean())


def pearson(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a*a).sum() * (b*b).sum())
    return float((a*b).sum()/d) if d > 0 else 0.0


def ghost_metrics(orig, clean, mask_bool):
    """ghost_v3 gate metrics (identical to round-1 kiuyha rig)."""
    import cv2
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


def selftest():
    """Pure-logic smoke on synthetic passes. No cv2, no assets."""
    passes = {
        "coarse":   [(100, 100, 300, 200, 0.9), (500, 500, 700, 600, 0.8)],
        "page":     [(105, 102, 298, 199, 0.85), (900, 100, 1000, 180, 0.6)],
        "overview": [(98, 99, 302, 201, 0.88), (505, 498, 695, 602, 0.4)],
    }
    clusters = cluster_pass_boxes(passes)
    assert len(clusters) == 3, f"expected 3 clusters, got {len(clusters)}"
    agree = [c for c in clusters if c["n_present"] == 3]
    assert len(agree) == 1 and agree[0]["disagreement"] < 0.35, agree
    single = [c for c in clusters if c["n_present"] == 1]
    assert len(single) == 1 and is_high_disagreement(single[0])
    targets, high, _credit = select_targets(clusters, n_s0_boxes=40, budget_frac=0.05)
    assert len(targets) <= 2 and len(high) >= 1
    s0 = [(100, 100, 300, 200), (500, 500, 700, 600), (900, 100, 1000, 180)]
    d, _, box = acceptance_decision(single[0], [(902, 101, 999, 179, 0.7)], s0)
    assert d == "ACCEPT-REPLACE" and box is not None, d
    d, _, _ = acceptance_decision(single[0], [], s0)
    assert d == "REJECT", d
    d, _, box = acceptance_decision(single[0], [(1200, 800, 1350, 900, 0.9)], s0)
    assert d == "ACCEPT-ADD" and box == [1200, 800, 1350, 900], d
    d, _, _ = acceptance_decision(single[0], [(905, 105, 995, 175, 0.3)], s0)
    assert d == "REJECT", d  # low-conf conflict must not replace
    assert normalize_boxes([(1, 2, 3, 4)]) == [(1, 2, 3, 4, 1.0)]
    print(f"SELFTEST PASS disagreement: clusters={len(clusters)} "
          f"high={len(high)} targets={len(targets)} acceptance ok")
    return 0


# --------------------------------------------------------------------------
# Rig (runner only; app imports are lazy so --selftest stays light)
# --------------------------------------------------------------------------

class PassCapture:
    """Wraps detector S0 pass methods, recording raw boxes per call."""

    def __init__(self, det):
        self.det = det
        self.current = {}     # pass_name -> [boxes...] for current slice
        self.wrapped = {}     # pass_name -> method name actually wrapped
        self.missing = []
        for pass_name, candidates in PASS_CANDIDATES.items():
            for cand in candidates:
                fn = getattr(det, cand, None)
                if callable(fn):
                    setattr(det, cand, self._wrap(pass_name, fn))
                    self.wrapped[pass_name] = cand
                    break
            else:
                self.missing.append(pass_name)

    def _wrap(self, pass_name, fn):
        def wrapped(*a, **k):
            out = fn(*a, **k)
            try:
                boxes = normalize_boxes(out)
            except Exception:
                boxes = []
            self.current.setdefault(pass_name, []).extend(boxes)
            return out
        return wrapped

    def reset(self):
        self.current = {}

    def passes(self):
        return {k: list(v) for k, v in self.current.items()}


def raw_forward(det, image, conf):
    """One raw detector forward on an image/crop, normalized boxes."""
    for name in RAW_FORWARD_CANDIDATES:
        fn = getattr(det, name, None)
        if not callable(fn):
            continue
        try:
            out = fn(image, conf) if name == "raw_boxes" else fn(image)
        except TypeError:
            out = fn(image)
        return normalize_boxes(out), name
    raise RuntimeError(f"no raw forward found among {RAW_FORWARD_CANDIDATES}")


def redecode_crop(det, img, box, pad, conf):
    """Native-scale crop re-decode; boxes mapped back to slice coords."""
    H, W = img.shape[:2]
    x1 = max(0, int(box[0]) - pad); y1 = max(0, int(box[1]) - pad)
    x2 = min(W, int(box[2]) + pad); y2 = min(H, int(box[3]) + pad)
    crop = img[y1:y2, x1:x2]
    boxes, _ = raw_forward(det, crop, conf)
    return [(b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1, b[4]) for b in boxes]


def make_inpainter(lama_path):
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def letter_mask_compat(cm, img, box):
    """letter_mask across app versions (main vs old pins)."""
    try:
        return cm.letter_mask(img, box, with_letters=True)
    except TypeError:
        return cm.letter_mask(img, box)


def run_downstream(cm, inpainter, BubbleBox, img, preds, stem, arm):
    """CTD mask + clean + per-pred ghost metrics for one arm's pred list."""
    import cv2
    H, W = img.shape[:2]
    grown_full = np.zeros((H, W), bool)
    pred_rows, clean_boxes = [], []
    t = time.time()
    for j, p in enumerate(preds):
        box = p[:4]
        try:
            (fx1, fy1, fx2, fy2), grown, seed = letter_mask_compat(cm, img, box)
        except Exception as e:
            pred_rows.append({"slice": stem, "arm": arm, "pred_idx": j,
                              "box": list(box), "error": f"ctd:{type(e).__name__}:{e}"})
            continue
        grown_full[fy1:fy2, fx1:fx2] |= grown
        pred_rows.append({"slice": stem, "arm": arm, "pred_idx": j,
                          "box": list(box), "conf": p[4],
                          "first": [fx1, fy1, fx2, fy2],
                          "seed_px": int(seed.sum()), "grown_px": int(grown.sum()),
                          "_grown": (fx1, fy1, fx2, fy2, grown)})
        clean_boxes.append(BubbleBox(fx1, fy1, fx2, fy2, 1.0,
                                     mask=grown.astype(np.uint8) * 255,
                                     source_model="ctd_champ",
                                     mask_source="text_segmenter"))
    t_ctd = time.time() - t
    t = time.time()
    try:
        clean = inpainter.inpaint(img, clean_boxes) if clean_boxes else img.copy()
        clean_err = ""
    except Exception as e:
        clean = img.copy(); clean_err = f"clean:{type(e).__name__}:{e}"
    t_clean = time.time() - t
    for r in pred_rows:
        g = r.pop("_grown", None)
        if g is not None:
            fx1, fy1, fx2, fy2, grown = g
            full = np.zeros((H, W), bool); full[fy1:fy2, fx1:fx2] = grown
            gm = ghost_metrics(img, clean, full)
            r.update(gm or {"ghost_risk": False, "ghost_na": True})
    return {"pred_rows": pred_rows, "grown_full": grown_full, "clean": clean,
            "t_ctd": t_ctd, "t_clean": t_clean, "clean_err": clean_err}


def score_gt(gt_rows, preds, pred_rows, grown_full, img, stem, arm):
    """GT scoring identical to round-1 kiuyha rig, per arm."""
    import cv2
    H, W = img.shape[:2]
    out = []
    for g in gt_rows:
        gb = g["box"]
        cov = cover_frac(gb, [p[:4] for p in preds])
        best, best_share = -1, 0.0
        ga = max(1.0, (gb[2]-gb[0]) * (gb[3]-gb[1]))
        for j, p in enumerate(preds):
            ix1, iy1 = max(gb[0], p[0]), max(gb[1], p[1])
            ix2, iy2 = min(gb[2], p[2]), min(gb[3], p[3])
            share = max(0, ix2-ix1) * max(0, iy2-iy1) / ga if ix2 > ix1 and iy2 > iy1 else 0.0
            if share > best_share:
                best, best_share = j, share
        seed_px = None
        if best >= 0:
            for r in pred_rows:
                if r.get("pred_idx") == best:
                    seed_px = r.get("seed_px")
        gx1, gy1 = max(0, gb[0]), max(0, gb[1]); gx2, gy2 = min(W, gb[2]), min(H, gb[3])
        crop = img[gy1:gy2, gx1:gx2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ink = np.abs(gray.astype(np.int16) - int(np.median(gray))) > 40
        mask_ghost_px = int((ink & ~grown_full[gy1:gy2, gx1:gx2]).sum())
        is_dlg = g["label"] == "text" and g["subclass"] in ("dialogue", "narration")
        lost = bool(is_dlg and (cov < 0.5 or seed_px == 0))
        out.append({"i": g["i"], "slice": stem, "arm": arm, "label": g["label"],
                    "subclass": g["subclass"], "box": gb, "cover": round(cov, 4),
                    "best_pred": best, "best_share": round(best_share, 4),
                    "seed_px": seed_px, "seed0": bool(seed_px == 0 or best < 0),
                    "lost_dialogue": lost,
                    "partial_dialogue": bool(is_dlg and 0.1 <= cov < 0.5),
                    "mask_ghost_px": mask_ghost_px})
    return out


def draw_flip_eye(img, gt_box, base_preds, target_preds, title):
    """Crop around a flipped GT box: GT yellow, base red, target green."""
    import cv2
    H, W = img.shape[:2]
    pad = 80
    x1 = max(0, gt_box[0] - pad); y1 = max(0, gt_box[1] - pad)
    x2 = min(W, gt_box[2] + pad); y2 = min(H, gt_box[3] + pad)
    crop = img[y1:y2, x1:x2].copy()
    def rect(b, col, thick=2):
        cv2.rectangle(crop, (int(b[0])-x1, int(b[1])-y1),
                      (int(b[2])-x1, int(b[3])-y1), col, thick)
    rect(gt_box, (0, 255, 255), 3)
    for p in base_preds:
        if iou(gt_box, p) > 0.05 or cover_frac(gt_box, [p[:4]]) > 0:
            rect(p, (0, 0, 255))
    for p in target_preds:
        if iou(gt_box, p) > 0.05 or cover_frac(gt_box, [p[:4]]) > 0:
            rect(p, (0, 220, 0))
    cv2.putText(crop, title[:100], (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(crop, "GT=yellow base=red target=green", (6, crop.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="run pure-logic smoke on synthetic data and exit")
    ap.add_argument("--chapter")
    ap.add_argument("--slices")
    ap.add_argument("--app-copy", help="checkout of CURRENT main (81f46555e+)")
    ap.add_argument("--onnx", help="Kiuyha ONNX (nextleg production)")
    ap.add_argument("--aux-onnx", default="")
    ap.add_argument("--ctd-onnx")
    ap.add_argument("--lama-onnx")
    ap.add_argument("--gt", default=str(HERE.parent / "kiuyha-f2-e2e" / "gt604.json"))
    ap.add_argument("--ref", default="")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gt-first", action="store_true")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--f2-mode", default="app", choices=["app", "monkeypatch"],
                    help="app = main has F2 in-app (default); monkeypatch = legacy pin only")
    ap.add_argument("--disagree-thr", type=float, default=0.35)
    ap.add_argument("--budget-frac", type=float, default=0.05)
    ap.add_argument("--crop-pad", type=int, default=64)
    ap.add_argument("--add-conf", type=float, default=0.5)
    ap.add_argument("--eye-max", type=int, default=12)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    for req in ("chapter", "slices", "app_copy", "onnx", "ctd_onnx", "lama_onnx", "out"):
        if not getattr(args, req):
            ap.error(f"--{req.replace('_', '-')} required")

    import os
    os.environ["MANGA_KIUYHA_F2"] = "1" if args.f2_mode == "app" else "0"
    if args.aux_onnx:
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = str(Path(args.aux_onnx).resolve())

    app_copy = Path(args.app_copy)
    sys.path.insert(0, str(app_copy))
    sys.path.insert(0, str(HERE))
    import cv2
    import app.detector.kiuyha_detector as kd
    import app.detector.ctd_mask as cm
    from app.detector.boxes import BubbleBox

    # CTD wiring, defensive across app versions (main letter_mask differs
    # from the old rig pin; see rig-hooks 1.1).
    if hasattr(cm, "CTD_MODEL"):
        cm.CTD_MODEL = Path(args.ctd_onnx)
    if hasattr(cm, "_session"):
        cm._session = None
    rr = getattr(cm, "REACH_ROUNDS", None)
    print(f"ctd wiring: CTD_MODEL={'CTD_MODEL' in dir(cm)} REACH_ROUNDS={rr}", flush=True)
    if rr not in (None, 0):
        print(f"WARNING: REACH_ROUNDS={rr} (round-1 rig asserted 0)", flush=True)

    det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf)
    applied = []
    if args.f2_mode == "monkeypatch":
        print("WARNING: monkeypatch F2 on a legacy pin; current main needs "
              "--f2-mode app", flush=True)
        sys.path.insert(0, str(HERE.parent / "kiuyha-f2-e2e"))
        import app.detector.bubble_refine as br
        import app.detector.boxes as boxes_mod
        import run_ablation
        gates = run_ablation.Gates(kd, cm, br, boxes_mod)
        for g in ["dedupe", "gl_tiny", "gl_periodic", "aj1", "aj2", "refine",
                  "largetext", "lineart", "join", "tighten", "allnms35xov"]:
            gates.apply(g)
        applied = list(gates.applied)
    capture = PassCapture(det)
    print(f"f2_mode={args.f2_mode} gates_applied={applied} "
          f"passes_wrapped={capture.wrapped} passes_missing={capture.missing}",
          flush=True)

    gt_all = json.loads(Path(args.gt).read_text())
    gt_by_slice = {}
    for g in gt_all:
        if g["chapter"] == args.chapter:
            gt_by_slice.setdefault(Path(g["slice"]).stem, []).append(g)
    ref = {}
    ref_path = args.ref or str(HERE.parent / "kiuyha-f2-e2e" / f"ref_{args.chapter}.jsonl")
    if Path(ref_path).exists():
        for line in open(ref_path):
            d = json.loads(line)
            ref[d["unit"]] = [tuple(b[:4]) for b in d["boxes"]]

    slice_files = sorted(p for p in Path(args.slices).rglob("*")
                         if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if args.gt_first:
        slice_files.sort(key=lambda p: (p.stem not in gt_by_slice, p.name))
    if args.limit:
        slice_files = slice_files[:args.limit]
    print(f"slices={len(slice_files)} gt_slices={len(gt_by_slice)}", flush=True)

    inpainter = make_inpainter(args.lama_onnx)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)
    per_gt, per_pred, per_slice, hard_cases = [], [], [], []
    budget_credit = 0.0
    flips = []  # (slice, gt_row_base, gt_row_target, img, base_preds, target_preds)
    t_all = time.time()

    for sf in slice_files:
        stem = sf.stem
        img = cv2.imread(str(sf))
        if img is None:
            per_slice.append({"slice": stem, "arm": "", "error": "imread_none"})
            continue
        # ---- baseline detect with S0 pass capture
        capture.reset()
        t = time.time()
        try:
            bboxes = det.detect(img)
        except Exception as e:
            per_slice.append({"slice": stem, "arm": "s0_base",
                              "error": f"detect:{type(e).__name__}:{e}"})
            continue
        t_det_base = time.time() - t
        passes = capture.passes()
        base_preds = []
        for b in bboxes:
            conf = float(getattr(b, "confidence", getattr(b, "conf", 1.0)))
            if conf < args.conf:
                continue
            base_preds.append((int(b.x1), int(b.y1), int(b.x2), int(b.y2), conf))

        # ---- disagreement + targeted re-decode
        clusters = cluster_pass_boxes(passes) if len(passes) >= 2 else []
        targets, high, budget_credit = select_targets(
            clusters, len(base_preds), args.budget_frac, args.disagree_thr,
            budget_credit)
        target_preds = [list(p) for p in base_preds]
        decisions = []
        t_redecode = 0.0
        for c in targets:
            t = time.time()
            try:
                rd = redecode_crop(det, img, c["seed_box"], args.crop_pad, args.conf)
            except Exception as e:
                rd = []
                decisions.append({"box": c["seed_box"], "decision": "REJECT",
                                  "reason": f"re-decode error {type(e).__name__}:{e}"})
                t_redecode += time.time() - t
                continue
            t_redecode += time.time() - t
            decision, reason, accepted = acceptance_decision(
                c, rd, [p[:4] for p in base_preds], args.add_conf)
            decisions.append({"box": c["seed_box"], "decision": decision,
                              "reason": reason, "accepted_box": accepted,
                              "redecode_boxes": [list(b) for b in rd]})
            if decision == "ACCEPT-REPLACE" and accepted is not None:
                best_j, best_iou = -1, 0.5
                for j, p in enumerate(target_preds):
                    v = iou(c["seed_box"], p)
                    if v >= best_iou:
                        best_j, best_iou = j, v
                if best_j >= 0:
                    conf_keep = target_preds[best_j][4]
                    target_preds[best_j] = [*accepted, conf_keep]
            elif decision == "ACCEPT-ADD" and accepted is not None:
                new_conf = max(b[4] for b in rd
                               if list(b[:4]) == accepted) if rd else args.add_conf
                target_preds.append([*accepted, new_conf])
        target_preds = [tuple(p) for p in target_preds]
        dec_by_box = {tuple(d["box"]): d for d in decisions}
        for c in high:
            d = dec_by_box.get(tuple(c["seed_box"]))
            gt_overlap = None
            for g in gt_by_slice.get(stem, []):
                if iou(c["seed_box"], g["box"]) > 0.1:
                    gt_overlap = {"gt_i": g["i"], "label": g["label"],
                                  "subclass": g["subclass"],
                                  "iou": round(iou(c["seed_box"], g["box"]), 3)}
                    break
            hard_cases.append({
                "slice": stem, "box": c["seed_box"],
                "disagreement": c["disagreement"], "reasons": c["reasons"],
                "n_present": c["n_present"], "n_passes": c["n_passes"],
                "mean_iou": c["mean_iou"], "conf_mean": c["conf_mean"],
                "conf_var": c["conf_var"],
                "passes_present": sorted(c["members"].keys()),
                "targeted": d is not None,
                "decision": d["decision"] if d else "NOT_TARGETED (budget)",
                "decision_reason": d["reason"] if d else "below budget cut",
                "gt_overlap": gt_overlap,
            })

        # ---- downstream both arms (paired)
        arm_results = {}
        for arm, preds, t_det in (("s0_base", base_preds, t_det_base),
                                  ("s0_target", target_preds, t_det_base + t_redecode)):
            ds = run_downstream(cm, inpainter, BubbleBox, img, preds, stem, arm)
            gt_rows = score_gt(gt_by_slice.get(stem, []), preds,
                               ds["pred_rows"], ds["grown_full"], img, stem, arm)
            arm_results[arm] = (preds, ds, gt_rows)
            per_pred.extend(ds["pred_rows"])
            per_gt.extend(gt_rows)
            ref_boxes = ref.get(stem, [])
            retained = sum(1 for rb in ref_boxes
                           if cover_frac(rb, [p[:4] for p in preds]) >= 0.5)
            per_slice.append({
                "slice": stem, "arm": arm, "n_pred": len(preds),
                "n_ref": len(ref_boxes), "ref_retained": retained,
                "grown_px": int(ds["grown_full"].sum()),
                "t_detect": round(t_det, 2), "t_ctd": round(ds["t_ctd"], 2),
                "t_clean": round(ds["t_clean"], 2),
                "n_clusters": len(clusters), "n_high_disagree": len(high),
                "n_targeted": len(targets) if arm == "s0_target" else 0,
                "passes_captured": len(passes),
                "error": ds["clean_err"],
            })
        # lost-status flips -> eye-check candidates
        base_gt = {r["i"]: r for r in arm_results["s0_base"][2]}
        for r in arm_results["s0_target"][2]:
            b = base_gt.get(r["i"])
            if b and b["lost_dialogue"] != r["lost_dialogue"]:
                flips.append((stem, b, r, img, base_preds, target_preds))
        if not args.no_images:
            d = out / stem; d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / "orig.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(d / "clean_base.jpg"), arm_results["s0_base"][1]["clean"],
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(d / "clean_target.jpg"), arm_results["s0_target"][1]["clean"],
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{stem} pred base={len(base_preds)} target={len(target_preds)} "
              f"clusters={len(clusters)} high={len(high)} targeted={len(targets)} "
              f"det={t_det_base:.1f}s redecode={t_redecode:.1f}s", flush=True)

    # ---- eye-check images for lost flips
    eye_files = []
    for stem, b, r, img, bp, tp in flips[:args.eye_max]:
        kind = "fixed" if b["lost_dialogue"] and not r["lost_dialogue"] else "broken"
        eye = draw_flip_eye(img, r["box"], bp, tp,
                            f"{stem} GT#{r['i']} {kind} base_lost={b['lost_dialogue']}")
        fn = f"eye/{kind}_{stem}_gt{r['i']}.jpg"
        cv2.imwrite(str(out / fn), eye, [cv2.IMWRITE_JPEG_QUALITY, 88])
        eye_files.append(fn)

    def wcsv(name, rows):
        if not rows:
            (out / name).write_text(""); return
        keys = sorted({k for r in rows for k in r})
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                            for k, v in r.items()})

    wcsv("per_gt.csv", per_gt); wcsv("per_pred.csv", per_pred)
    wcsv("per_slice.csv", per_slice)
    (out / "hard_cases.json").write_text(json.dumps(hard_cases, indent=1))

    def arm_summary(arm):
        gt = [r for r in per_gt if r["arm"] == arm]
        pr = [r for r in per_pred if r.get("arm") == arm]
        sl = [r for r in per_slice if r.get("arm") == arm]
        text_gt = [r for r in gt if r["label"] == "text"]
        art_gt = [r for r in gt if r["label"] == "art"]
        dlg_gt = [r for r in gt if r["label"] == "text"
                  and r["subclass"] in ("dialogue", "narration")]
        return {
            "n_pred": sum(s.get("n_pred", 0) for s in sl),
            "lost_dialogue": sum(1 for r in dlg_gt if r["lost_dialogue"]),
            "partial_dialogue": sum(1 for r in dlg_gt if r["partial_dialogue"]),
            "seed0_text": sum(1 for r in text_gt if r["seed0"]),
            "seed0_art": sum(1 for r in art_gt if r["seed0"] and r["best_share"] >= 0.1),
            "mask_ghost_px_total": sum(r["mask_ghost_px"] for r in gt),
            "ghost_risk_boxes": sum(1 for r in pr if r.get("ghost_risk")),
            "grown_px_total": sum(s.get("grown_px", 0) for s in sl),
            "t_detect": round(sum(s.get("t_detect", 0) for s in sl), 1),
            "t_ctd": round(sum(s.get("t_ctd", 0) for s in sl), 1),
            "t_clean": round(sum(s.get("t_clean", 0) for s in sl), 1),
        }

    n_clusters = sum(s.get("n_clusters", 0) for s in per_slice if s.get("arm") == "s0_base")
    n_high = sum(s.get("n_high_disagree", 0) for s in per_slice if s.get("arm") == "s0_base")
    n_targeted = sum(s.get("n_targeted", 0) for s in per_slice if s.get("arm") == "s0_target")
    n_s0 = sum(s.get("n_pred", 0) for s in per_slice if s.get("arm") == "s0_base")
    summary = {
        "experiment": "H3 S0 disagreement + targeted re-decode (round 2)",
        "chapter": args.chapter, "f2_mode": args.f2_mode,
        "gates_applied": applied,
        "app_copy": str(app_copy),
        "pass_capture": {"wrapped": capture.wrapped, "missing": capture.missing,
                         "disagreement_available": len(capture.wrapped) >= 2},
        "disagreement": {
            "thr": args.disagree_thr, "budget_frac": args.budget_frac,
            "n_clusters": n_clusters, "n_high_disagreement": n_high,
            "disagreement_rate": round(n_high / n_clusters, 4) if n_clusters else None,
            "n_targeted": n_targeted,
            "targeted_rate": round(n_targeted / n_s0, 4) if n_s0 else None,
            "accepted_replace": sum(1 for h in hard_cases if h["decision"] == "ACCEPT-REPLACE"),
            "accepted_add": sum(1 for h in hard_cases if h["decision"] == "ACCEPT-ADD"),
            "rejected": sum(1 for h in hard_cases if h["decision"] == "REJECT"),
            "hard_case_yield": len(hard_cases),
        },
        "arms": {"s0_base": arm_summary("s0_base"),
                 "s0_target": arm_summary("s0_target")},
        "lost_flips": {"fixed": sum(1 for _, b, r, *_ in flips
                                    if b["lost_dialogue"] and not r["lost_dialogue"]),
                       "broken": sum(1 for _, b, r, *_ in flips
                                     if not b["lost_dialogue"] and r["lost_dialogue"])},
        "eye_files": eye_files,
        "wall_secs": round(time.time() - t_all, 1),
        "errors": [s for s in per_slice if s.get("error")],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
