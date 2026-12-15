#!/usr/bin/env python3
"""Harness round 3, SCORER: learned CTD component scorer verifier (SHADOW).

Round-2 H1 rig with the prior component scorer replaced/augmented by a
logistic scorer fit offline on distill-v1 weak labels (LOCO weights per
held-out chapter, --scorer-weights JSON). Arms paired on identical
inputs: baseline | verifier_v1 | prior_tau25 (v2 replication) |
learned_tau25 | learned_tau20. Acceptance rule unchanged (component
precision>=0.60, highscore coverage>=0.40); only the scorer defining
textlike/highscore masks changes. Also exports per-component
v1_overlap_frac (exact distill label source for the next fit).
Original round-2 docstring follows.


Round 1 (tools/harness-exp/ctd_verifier_rig.py) proved the verifier loop
direction (residue -4.1%, ghost 61->56) but its ink verifier
(|gray-median|>40) fired on 77% of boxes because it counts art ink.
This rig implements the advisor's replacement as a SHADOW measurement:
it computes candidate masks and paired metrics only; nothing is
deployed and no app code is touched. The durable deliverable is
hard_cases.json (rejected high-score components, seed0 split,
ghost-flip boxes) for the next CTD training leg.

Baseline (paired, identical to round 1): v3_s0 + A1 decode
(thr 0.35, T 0.75, rescue Rb, suppressor S3) via the ctd-a1-e2e Rig
(final_seed / grown_from_seed) on the cached probs (604 boxes,
4 chapters). Clean: LaMa stack force_lama, ghost_v3 gate metrics
(copied from the round-1 rig, same definitions).

Verifier v2 per box:
  residual candidate = ((pm > P_CAND) | ink40) & ~dilate(grown, R)
    pm    = raw merged CTD prob from the cache (rig.merged_prob @0.35)
    ink40 = |gray - median(gray)| > 40 (round-1 ink definition)
    R     = dilate radius, default 3 (7x7 kernel), recorded in summary
  Connected components (8-conn, area >= MIN_COMP_AREA) on the
  candidate are scored text-like in [0,1]:

    s_comp = 0.40*prob_support + 0.30*geom + 0.15*align + 0.15*prox
      prob_support = 0.50*clip(mean_pm/0.35,0,1)
                   + 0.30*frac(p_temp > 0.14)
                   + 0.20*clip(max_pm,0,1)
      geom = 0.35*area_score + 0.30*aspect_score + 0.35*stroke_score
        area_score: 1.0 for 30..2500 px, decays outside (log above)
        aspect_score: 1.0 for bbox w/h in [0.25, 4.0], log-decay outside
        stroke_score: stroke_w = 2*median(distanceTransform in comp);
                      1.0 for 2..11 px, decays outside
      align = min(1, n_aligned/3); aligned = other candidate comps
              whose y-interval overlaps >= 50% of the smaller height
      prox = exp(-dist_min/18), dist_min = min distance (px) from the
             component to the A1 grown mask; 0.30 neutral if the grown
             mask is empty (seed0 boxes have no anchor mask)

  box_score = sum of s_comp over components with s_comp >= 0.45
  (TEXTLIKE_MIN). Components with s_comp >= 0.60 are "high-score".

Fire gate (swept, 3 arms): retry (thr 0.22 then 0.14, T 0.75, same
rounds as round 1) runs only when box_score >= tau. Taus are
calibrated per chapter as quantiles of the box_score distribution
targeting fire rates 30% / 25% / 20% (advisor target 20-30%), floored
at TAU_FLOOR=0.8 so an all-low chapter cannot fire on noise. The
calibration is in-sample (chapter's own distribution); production
would need held-out calibration. Fixed-tau fire rates for
tau in {1.0, 2.0, 3.0} are reported as diagnostics only.

Accept rule per retry round (NO growth cap; grown_px is diagnostic):
  added = cand_grown & ~current_grown, split into components.
  An added component is "matched" if it overlaps the text-like
  residual mask by >= max(5 px, 10% of its area).
  component_precision = matched_added_comps / total_added_comps
  highscore_coverage  = high-score residual px covered by cand /
                        high-score residual px (falls back to the
                        text-like mask when no high-score comp exists)
  Accept iff matched >= 1 AND component_precision >= 0.60
         AND highscore_coverage >= 0.40.
Every fired box logs accepted/rejected + reason per round.

Arms measured paired on identical inputs:
  baseline | verifier_v1 (round-1 ink verifier recomputed exactly) |
  shadow_tau30 | shadow_tau25 | shadow_tau20
Metrics per arm: residue_px (round-1 ink definition), ghost_risk
(ghost_v3 after LaMa clean), grown_px, fire rate, retries, accepted,
component precision, wall. Paired ghost fixed/induced vs baseline.

seed0 split (heuristic labels for hard-case mining, eye-audit needed;
the rule that fired is exported per box as label_rule):
  true_missed_text: max_pm >= 0.20 AND n_textlike >= 1 AND box_score >= 0.9
                    [prob_supported]
  low_contrast:     ink_px >= 100 AND max_pm < 0.30 AND ink_contrast_med < 70
                    [faint_ink_low_prob]
  false_box:        ink_px < 100 AND max_pm < 0.15 AND n_textlike == 0
                    [no_ink_no_prob]
  fallback: n_textlike >= 2 AND box_score >= 0.9 -> true_missed_text
            [geometry_driven_ctd_blind]; faint ink -> low_contrast;
            else false_box [fallback_high_contrast_weak_geometry]
  (ink_contrast_med = median |gray-median| over ink pixels)

Outputs in --out: per_box.csv, components.csv, summary.json,
hard_cases.json, eye/*.jpg (<= --eye-max ghost-flip composites:
orig | baseline clean | shadow clean | mask overlay).
per_box.csv residue_shadow/grown_shadow = the accepted-retry union
(the mask a fired box would use); per-arm aggregates in summary.json
apply each arm's fire gate on top of it.

Assets (same as round 1 E1): ctd-eval-v1 pkg (slice images+manifest),
ctd-a1-e2e cache v3_s0 probs + meta.json, lama-stack-a125-b2.onnx,
appcopy from tools/ctd-a1-e2e/appcopy. Deps: numpy, opencv, plus the
appcopy import deps of the round-1 E1 job (onnxruntime, loguru,
fastapi, requests, pillow).

Smoke: `python ctd_logit_verifier_rig.py --selftest` runs the
scoring/acceptance logic on small synthetic arrays (no assets needed).
"""
import argparse, csv, json, math, sys, time
from pathlib import Path

import cv2
import numpy as np

# ----------------------------- config ---------------------------------
BASE_THR, BASE_T = 0.35, 0.75
RETRY_ROUNDS = [(0.22, 0.75), (0.14, 0.75)]  # one variable per round, as round 1
W_PROB, W_GEOM, W_ALIGN, W_PROX = 0.40, 0.30, 0.15, 0.15
W_AREA, W_ASPECT, W_STROKE = 0.35, 0.30, 0.35
FIRE_TARGETS = [0.30, 0.25, 0.20]
FIXED_TAUS_DIAG = [1.0, 2.0, 3.0]
V1_RESIDUE_MIN, V1_RESIDUE_FRAC = 30, 0.02  # round-1 verifier trigger


def default_cfg(args):
    return {
        "dilate_radius": args.dilate_radius,
        "p_cand": args.p_cand,
        "min_comp_area": args.min_comp_area,
        "textlike_min": args.textlike_min,
        "highscore_min": args.highscore_min,
        "precision_min": args.precision_min,
        "coverage_min": args.coverage_min,
        "tau_floor": args.tau_floor,
        "weights": {"prob": W_PROB, "geom": W_GEOM, "align": W_ALIGN, "prox": W_PROX,
                    "geom_sub": {"area": W_AREA, "aspect": W_ASPECT, "stroke": W_STROKE}},
    }


# ---------------------- round-1 shared definitions ---------------------
def ink_map(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return np.abs(gray.astype(np.int16) - int(np.median(gray))) > 40


def pearson(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def ghost_metrics(orig, clean, mask_bool):
    """ghost_v3 gate metrics, copied verbatim from round-1 ctd_verifier_rig."""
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
    emag = np.sqrt(gx * gx + gy * gy)
    ink_edge = cv2.Canny(ink.astype(np.uint8) * 255, 50, 150).astype(np.float32) / 255.0
    ink_edge_d = cv2.dilate(ink_edge, np.ones((3, 3), np.uint8))
    etc = pearson(emag[hole], ink_edge_d[hole])
    resid = float((excess[ink].mean() - excess[hole & ~ink].mean()) / (ring_std + 5.0))
    risk = bool(etc > 0.15 or (abs(tcorr) > 0.3 and resid > 0.5))
    return {"edge_tcorr": round(etc, 4), "abs_tcorr2": round(abs(tcorr), 4),
            "residual": round(resid, 3), "ghost_risk": risk}


# --------------------------- scoring core ------------------------------
def area_score(a):
    if a < 15:
        return 0.2
    if a < 30:
        return 0.2 + 0.8 * (a - 15) / 15.0
    if a <= 2500:
        return 1.0
    return max(0.0, 1.0 - math.log(a / 2500.0) / math.log(8.0))


def aspect_score(w, h):
    asp = w / max(h, 1)
    if 0.25 <= asp <= 4.0:
        return 1.0
    edge = 0.25 if asp < 0.25 else 4.0
    return max(0.0, 1.0 - abs(math.log(asp / edge)) / math.log(6.0))


def stroke_score(sw):
    if sw < 1.0:
        return 0.2
    if sw < 2.0:
        return 0.2 + 0.8 * (sw - 1.0)
    if sw <= 11.0:
        return 1.0
    return max(0.0, 1.0 - (sw - 11.0) / 15.0)


FEAT_NAMES = ["prob_support", "mean_pm", "max_pm", "frac_p014", "ink_frac",
              "area_score", "aspect_score", "stroke_score", "align", "prox",
              "log_area", "fill_ratio", "touches_border", "n_aligned_cap",
              "no_anchor", "log_stroke_w"]


def comp_features(c):
    return [c["prob_support"], c["mean_pm"], c["max_pm"], c["frac_p014"],
            c["ink_frac"], area_score(c["area"]), aspect_score(c["w"], c["h"]),
            stroke_score(c["stroke_w"]), c["align"], c["prox"],
            math.log(max(c["area"], 1.0)), c["fill_ratio"],
            1.0 if c["touches_border"] else 0.0,
            min(c["n_aligned"], 10.0) / 10.0,
            1.0 if c["dist_to_mask"] < 0 else 0.0,
            math.log(max(c["stroke_w"], 0.5))]


def score_logreg(c, scorer):
    x = comp_features(c)
    z = scorer["intercept"] + sum(
        w * (v - mu) / sd for w, v, mu, sd in zip(
            scorer["coef"], x, scorer["scaler_mean"], scorer["scaler_scale"]))
    return round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))), 4)


def score_gbm(c, scorer):
    x = comp_features(c)
    raw = scorer["init_raw"]
    for tr in scorer["trees"]:
        node = 0
        while tr["left"][node] != -1:
            # sklearn tree predict casts X to float32; mirror it exactly
            xv = float(np.float32(x[tr["feature"][node]]))
            node = tr["left"][node] if xv <= tr["threshold"][node] else tr["right"][node]
        raw += scorer["learning_rate"] * tr["value"][node]
    return round(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw)))), 4)


SCORER_FAMILIES = ("lr", "gbm")


def family_masks(raw, labels, candidate, cfg):
    """textlike/highscore masks per scorer family (prior + learned)."""
    out = {}
    tl = [c["comp_id"] for c in raw if c["score"] >= cfg["textlike_min"]]
    hs = [c["comp_id"] for c in raw if c["score"] >= cfg["highscore_min"]]
    out["prior"] = (np.isin(labels, tl) if tl else np.zeros_like(candidate),
                    np.isin(labels, hs) if hs else np.zeros_like(candidate))
    for fam in SCORER_FAMILIES:
        doc = (cfg.get("scorers") or {}).get(fam)
        key = f"score_{fam}"
        tmin = doc.get("textlike_min", 0.5) if doc else 0.5
        hmin = doc.get("highscore_min", 0.7) if doc else 0.7
        tl = [c["comp_id"] for c in raw if c[key] >= tmin]
        hs = [c["comp_id"] for c in raw if c[key] >= hmin]
        out[fam] = (np.isin(labels, tl) if tl else np.zeros_like(candidate),
                    np.isin(labels, hs) if hs else np.zeros_like(candidate))
    return out


def extract_and_score(crop, pm, p, grown, cfg):
    """Residual components + text-like scores for one box crop.

    Returns (comps, textlike_mask, highscore_mask, candidate_px).
    comps: list of feature dicts (crop coords), each with 'score'.
    """
    ink = ink_map(crop)
    r = cfg["dilate_radius"]
    if grown.any():
        k = 2 * r + 1
        dilated = cv2.dilate(grown.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        dist_to_mask = cv2.distanceTransform((~grown).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        dilated = np.zeros_like(grown)
        dist_to_mask = None
    candidate = ((pm > cfg["p_cand"]) | ink) & ~dilated
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8)
    raw = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg["min_comp_area"]:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT]); y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        m = labels == i
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        stroke_w = 2.0 * float(np.median(dt[m]))
        mean_pm = float(pm[m].mean()); max_pm = float(pm[m].max())
        frac14 = float((p[m] > 0.14).mean())
        prob_support = (0.50 * min(max(mean_pm / 0.35, 0.0), 1.0)
                        + 0.30 * frac14 + 0.20 * min(max(max_pm, 0.0), 1.0))
        geom = (W_AREA * area_score(area) + W_ASPECT * aspect_score(w, h)
                + W_STROKE * stroke_score(stroke_w))
        if dist_to_mask is not None:
            dist_min = float(dist_to_mask[m].min())
            prox = float(math.exp(-dist_min / 18.0))
        else:
            dist_min = -1.0
            prox = 0.30
        raw.append({
            "comp_id": i, "x": x, "y": y, "w": w, "h": h, "area": area,
            "cx": float(cents[i][0]), "cy": float(cents[i][1]),
            "mean_pm": round(mean_pm, 4), "max_pm": round(max_pm, 4),
            "frac_p014": round(frac14, 4),
            "ink_frac": round(float(ink[m].mean()), 4),
            "stroke_w": round(stroke_w, 2),
            "aspect": round(w / max(h, 1), 3),
            "fill_ratio": round(area / float(w * h), 4),
            "dist_to_mask": round(dist_min, 1),
            "prob_support": round(prob_support, 4),
            "geom": round(geom, 4), "prox": round(prox, 4),
            "touches_border": bool(x == 0 or y == 0
                                   or x + w >= crop.shape[1] or y + h >= crop.shape[0]),
        })
    # line alignment: y-interval overlap >= 50% of the smaller height
    for c in raw:
        n_al = 0
        for o in raw:
            if o is c:
                continue
            ov = min(c["y"] + c["h"], o["y"] + o["h"]) - max(c["y"], o["y"])
            if ov >= 0.5 * min(c["h"], o["h"]):
                n_al += 1
        c["n_aligned"] = n_al
        c["align"] = round(min(1.0, n_al / 3.0), 4)
        c["score"] = round(W_PROB * c["prob_support"] + W_GEOM * c["geom"]
                           + W_ALIGN * c["align"] + W_PROX * c["prox"], 4)
    scorers = cfg.get("scorers") or {}
    for c in raw:
        c["score_lr"] = score_logreg(c, scorers["lr"]) if scorers.get("lr") else 0.0
        c["score_gbm"] = score_gbm(c, scorers["gbm"]) if scorers.get("gbm") else 0.0
    masks = family_masks(raw, labels, candidate, cfg)
    return raw, masks, int(candidate.sum()), labels


def box_score_of(comps, cfg):
    return round(sum(c["score"] for c in comps if c["score"] >= cfg["textlike_min"]), 4)


def box_score_family_of(comps, cfg, fam):
    doc = (cfg.get("scorers") or {}).get(fam) or {}
    tmin = doc.get("textlike_min", 0.5)
    key = f"score_{fam}"
    return round(sum(c[key] for c in comps if c[key] >= tmin), 4)


def evaluate_retry(current, cand, textlike_mask, highscore_mask, cfg):
    """Component-precision acceptance for one retry round. No growth cap."""
    added = cand & ~current
    added_px = int(added.sum())
    target = highscore_mask if highscore_mask.any() else textlike_mask
    target_px = int(target.sum())
    coverage = float((target & cand).sum() / target_px) if target_px else 0.0
    if added_px == 0:
        return {"accept": False, "reason": "no_added_pixels", "added_px": 0,
                "n_added_comps": 0, "n_matched_comps": 0,
                "component_precision": 0.0, "px_precision": 0.0,
                "coverage": round(coverage, 4)}
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        added.astype(np.uint8), connectivity=8)
    matched = 0; matched_px = 0; total = 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        total += 1
        ov = int((textlike_mask & (labels == i)).sum())
        if ov >= max(5, 0.10 * area):
            matched += 1; matched_px += area
    precision = matched / total if total else 0.0
    px_precision = matched_px / added_px if added_px else 0.0
    if matched == 0:
        reason = "no_textlike_overlap"
    elif precision < cfg["precision_min"]:
        reason = "low_component_precision"
    elif coverage < cfg["coverage_min"]:
        reason = "low_highscore_coverage"
    else:
        reason = "accepted"
    return {"accept": reason == "accepted", "reason": reason,
            "added_px": added_px, "n_added_comps": total,
            "n_matched_comps": matched,
            "component_precision": round(precision, 4),
            "px_precision": round(px_precision, 4),
            "coverage": round(coverage, 4)}


def calibrate_taus(box_scores, cfg):
    """Quantile taus targeting FIRE_TARGETS fire rates, floored."""
    arr = np.asarray(box_scores, dtype=np.float64)
    taus = {}
    for t in FIRE_TARGETS:
        q = float(np.quantile(arr, 1.0 - t)) if arr.size else cfg["tau_floor"]
        taus[t] = round(max(q, cfg["tau_floor"]), 4)
    return taus


def seed0_label(ev):
    """Heuristic seed0 split; returns (label, rule_fired) for audit.

    Order matters: prob-supported text first, then faint ink, then
    empty boxes; the fallback separates CTD-blind glyph geometry
    (missed text) from high-contrast art ink (false box).
    """
    if ev["max_pm"] >= 0.20 and ev["n_textlike"] >= 1 and ev["box_score"] >= 0.9:
        return "true_missed_text", "prob_supported"
    if ev["ink_px"] >= 100 and ev["max_pm"] < 0.30 and ev["ink_contrast_med"] < 70:
        return "low_contrast", "faint_ink_low_prob"
    if ev["ink_px"] < 100 and ev["max_pm"] < 0.15 and ev["n_textlike"] == 0:
        return "false_box", "no_ink_no_prob"
    if ev["n_textlike"] >= 2 and ev["box_score"] >= 0.9:
        return "true_missed_text", "geometry_driven_ctd_blind"
    if ev["ink_px"] >= 100 and ev["ink_contrast_med"] < 70:
        return "low_contrast", "fallback_faint_ink"
    return "false_box", "fallback_high_contrast_weak_geometry"


def v1_mask(grown, ink, grown_by_thr):
    """Round-1 ink verifier, recomputed exactly (paired comparator)."""
    cur = grown
    residue = int((ink & ~cur).sum())
    ink_px = int(ink.sum())
    thr_res = max(V1_RESIDUE_MIN, int(V1_RESIDUE_FRAC * ink_px))
    retries = 0
    for (rthr, _rT) in RETRY_ROUNDS:
        if residue <= thr_res:
            break
        retries += 1
        g2 = grown_by_thr.get(rthr)
        if g2 is None:
            continue
        cand = cur | g2
        r2 = int((ink & ~cand).sum())
        if r2 < residue:
            cur, residue = cand, r2
    return cur, retries, residue


# ------------------------------ selftest --------------------------------
def selftest():
    cfg = {"dilate_radius": 3, "p_cand": 0.08, "min_comp_area": 8,
           "textlike_min": 0.45, "highscore_min": 0.60,
           "precision_min": 0.60, "coverage_min": 0.40, "tau_floor": 0.8}
    H, W = 200, 320
    crop = np.full((H, W, 3), 255, np.uint8)
    glyph = np.zeros((H, W), bool)
    # four glyph-like stroke clusters on one text line (y ~ 60..84)
    for gx in (40, 80, 120, 160):
        glyph[60:84, gx:gx + 5] = True
        glyph[60:65, gx:gx + 18] = True
        glyph[79:84, gx:gx + 18] = True
    art = np.zeros((H, W), bool)
    for t in range(240):  # long diagonal art line, clear of the glyph band
        y, x = 140 + t // 6, 40 + t
        if 0 <= y < H and 0 <= x < W:
            art[y:y + 3, x:x + 3] = True
    crop[glyph | art] = 0
    pm = np.full((H, W), 0.02, np.float32)
    pm[glyph] = 0.62
    p = pm.copy()
    grown = np.zeros((H, W), bool)
    grown[58:86, 38:100] = True  # covers first two glyphs only
    comps, masks, cand_px, _lab = extract_and_score(crop, pm, p, grown, cfg)
    tl_mask, hs_mask = masks["prior"]
    # learned scorer sanity: prob_support-driven synthetic LR + GBM stump
    cfg["scorers"] = {
        "lr": {"intercept": -2.0, "coef": [6.0] + [0.0] * 15,
               "scaler_mean": [0.0] * 16, "scaler_scale": [1.0] * 16,
               "textlike_min": 0.5, "highscore_min": 0.7},
        "gbm": {"init_raw": -1.0, "learning_rate": 1.0,
                "trees": [{"feature": [0, -2, -2], "threshold": [0.3, -2.0, -2.0],
                           "left": [1, -1, -1], "right": [2, -1, -1],
                           "value": [0.0, -1.0, 2.5]}],
                "textlike_min": 0.3, "highscore_min": 0.5}}
    comps2, masks2, _cp, _l2 = extract_and_score(crop, pm, p, grown, cfg)
    for fam in ("lr", "gbm"):
        gl = [c[f"score_{fam}"] for c in comps2 if c["mean_pm"] > 0.3]
        al = [c[f"score_{fam}"] for c in comps2 if c["mean_pm"] <= 0.3]
        assert gl and max(gl) > 0.5 and max(al) < max(gl), (fam, gl, al)
        assert box_score_family_of(comps2, cfg, fam) > 0
        assert masks2[fam][0].any(), fam
        print(f"[selftest] {fam} glyph max={max(gl):.3f} art max={max(al):.3f}")
    cfg["scorers"] = {"lr": None, "gbm": None}
    assert comps, "no components extracted"
    glyph_scores = [c["score"] for c in comps if c["mean_pm"] > 0.3]
    art_scores = [c["score"] for c in comps if c["mean_pm"] <= 0.3]
    assert glyph_scores and max(glyph_scores) >= 0.60, glyph_scores
    assert art_scores and max(art_scores) < max(glyph_scores), (art_scores, glyph_scores)
    bs = box_score_of(comps, cfg)
    assert bs >= 0.9, bs
    print(f"[selftest] glyph max score={max(glyph_scores):.3f} "
          f"art max score={max(art_scores):.3f} box_score={bs:.3f} cand_px={cand_px}")

    good = grown | glyph
    ev = evaluate_retry(grown, good, tl_mask, hs_mask, cfg)
    assert ev["accept"], ev
    bad = grown | art
    ev2 = evaluate_retry(grown, bad, tl_mask, hs_mask, cfg)
    assert not ev2["accept"], ev2
    print(f"[selftest] accept good={ev} reject art reason={ev2['reason']}")

    taus = calibrate_taus([0.0] * 60 + [1.0] * 20 + [2.0] * 20, cfg)
    assert taus[0.30] >= cfg["tau_floor"], taus
    print(f"[selftest] taus={taus}")

    assert seed0_label({"max_pm": 0.5, "n_textlike": 2, "box_score": 1.4,
                        "ink_px": 800, "ink_contrast_med": 120})[0] == "true_missed_text"
    assert seed0_label({"max_pm": 0.1, "n_textlike": 0, "box_score": 0.0,
                        "ink_px": 500, "ink_contrast_med": 50})[0] == "low_contrast"
    assert seed0_label({"max_pm": 0.05, "n_textlike": 0, "box_score": 0.0,
                        "ink_px": 20, "ink_contrast_med": 0})[0] == "false_box"
    assert seed0_label({"max_pm": 0.28, "n_textlike": 3, "box_score": 2.24,
                        "ink_px": 750, "ink_contrast_med": 255})[0] == "true_missed_text"
    assert seed0_label({"max_pm": 0.05, "n_textlike": 0, "box_score": 0.2,
                        "ink_px": 900, "ink_contrast_med": 200})[0] == "false_box"
    print("[selftest] seed0 labels OK")
    print("SELFTEST PASS")
    return 0


# ------------------------------- rig run --------------------------------
def place_mask(mask, first, region):
    """Place a box-crop mask into an expanded slice region canvas."""
    fx1, fy1, fx2, fy2 = first
    ex1, ey1, ex2, ey2 = region
    canvas = np.zeros((ey2 - ey1, ex2 - ex1), bool)
    sy1, sy2 = max(0, ey1 - fy1), min(fy2 - fy1, ey2 - fy1)
    sx1, sx2 = max(0, ex1 - fx1), min(fx2 - fx1, ex2 - fx1)
    canvas[sy1 + fy1 - ey1:sy2 + fy1 - ey1, sx1 + fx1 - ex1:sx2 + fx1 - ex1] = \
        mask[sy1:sy2, sx1:sx2]
    return canvas


def make_eye_image(orig_crop, base_crop, shadow_crop, base_mask, shadow_mask, title):
    h, w = orig_crop.shape[:2]
    overlay = orig_crop.copy()
    red = np.zeros_like(overlay); red[..., 2] = 255
    sm = shadow_mask.astype(bool)
    overlay[sm] = (0.55 * overlay[sm] + 0.45 * red[sm]).astype(np.uint8)
    cnts, _ = cv2.findContours(base_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 200, 0), 2)
    cells = [("ORIG", orig_crop), ("BASE CLEAN", base_crop),
             ("SHADOW CLEAN", shadow_crop), ("MASK r=shadow g=base", overlay)]
    grid = np.zeros((h * 2 + 96, w * 2, 3), np.uint8)
    tscale = 0.65
    tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, tscale, 2)[0][0]
    if tw > w * 2 - 12:
        tscale *= (w * 2 - 12) / tw
    cv2.putText(grid, title, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, tscale,
                (255, 255, 0), 2)
    for idx, (label, cell) in enumerate(cells):
        y0 = 64 + (idx // 2) * (h + 32); x0 = (idx % 2) * w
        grid[y0:y0 + h, x0:x0 + w] = cell
        cv2.putText(grid, label, (x0 + 6, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2)
    if grid.shape[1] > 1400:
        s = 1400 / grid.shape[1]
        grid = cv2.resize(grid, (1400, int(grid.shape[0] * s)))
    return grid


def run(args):
    cfg = default_cfg(args)
    if args.scorer_weights:
        wdoc = json.loads(Path(args.scorer_weights).read_text())
        sets = wdoc.get("weight_sets", {})
        wset = sets.get(args.chapter) or sets.get("all") or {}
        cfg["scorers"] = {"lr": wset.get("logreg"), "gbm": wset.get("gbm")}
        cfg["scorer_chapter_key"] = args.chapter if args.chapter in sets else "all"
    else:
        cfg["scorers"] = {"lr": None, "gbm": None}
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "ctd-a1-e2e"))
    from e2e_rig import Rig, make_inpainter, RESCUE_RB, SUPP_S3

    rig = Rig(args.pkg, args.assets, args.appcopy)  # inserts appcopy into sys.path
    from app.detector.boxes import BubbleBox
    inpainter = make_inpainter(Path(args.assets) / "models" / "lama-stack-a125-b2.onnx")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)

    boxes_meta = rig.meta["boxes"]
    idxs = [i for i, m in enumerate(boxes_meta) if m["chapter"] == args.chapter]
    slices = {}
    for i in idxs:
        slices.setdefault(boxes_meta[i]["img"], []).append(i)
    if args.limit:
        slices = dict(list(sorted(slices.items()))[:args.limit])

    # ---- pass A: baseline, scoring, retry candidates (mask stage) ----
    t_a0 = time.time()
    t_score = t_retry = 0.0
    records = {}   # box_i -> record dict (masks kept for pass B)
    comp_rows = []
    for img_rel in sorted(slices):
        for i in slices[img_rel]:
            m = boxes_meta[i]
            b = rig.box_data("v3_s0", i, m)
            seed, p, sp, _rf, _sn = rig.final_seed(b, BASE_THR, BASE_T, RESCUE_RB, SUPP_S3)
            grown = rig.grown_from_seed(b, seed, p)
            pm = rig.merged_prob(b["branch"], b["comps"], BASE_THR)
            ink = ink_map(b["crop"])
            ink_px = int(ink.sum())
            residue_base = int((ink & ~grown).sum())

            t0 = time.time()
            comps, masks, cand_px, comp_labels = extract_and_score(b["crop"], pm, p, grown, cfg)
            tl_mask, hs_mask = masks["prior"]
            t_score += time.time() - t0
            bs = box_score_of(comps, cfg)
            bs_lr = box_score_family_of(comps, cfg, "lr")
            bs_gbm = box_score_family_of(comps, cfg, "gbm")
            fx1, fy1, fx2, fy2 = b["first"]

            v1_fires = residue_base > max(V1_RESIDUE_MIN, int(V1_RESIDUE_FRAC * ink_px))
            # retry growns are shared by v1 and shadow arms; compute lazily
            grown_by_thr = {}
            shadow_evals = []
            fam_evals = {fam: [] for fam in SCORER_FAMILIES}
            grown_shadow = grown
            grown_fam = {fam: grown for fam in SCORER_FAMILIES}
            # taus are floored, so a box under both floors can never fire
            if v1_fires or bs >= cfg["tau_floor"] or bs_lr >= 0.5 or bs_gbm >= 0.5:
                t0 = time.time()
                for (rthr, rT) in RETRY_ROUNDS:
                    seed2, p2, sp2, _r2, _s2 = rig.final_seed(b, rthr, rT, RESCUE_RB, SUPP_S3)
                    grown_by_thr[rthr] = (rig.grown_from_seed(b, seed2, p2)
                                          if sp2 > 0 else None)
                # shadow acceptance chain (fire gate applied per arm later)
                cur = grown
                for (rthr, _rT) in RETRY_ROUNDS:
                    g2 = grown_by_thr[rthr]
                    if g2 is None:
                        shadow_evals.append({"thr": rthr, "accept": False,
                                             "reason": "retry_seed_empty",
                                             "added_px": 0, "n_added_comps": 0,
                                             "n_matched_comps": 0,
                                             "component_precision": 0.0,
                                             "px_precision": 0.0, "coverage": 0.0})
                        continue
                    ev = evaluate_retry(cur, cur | g2, tl_mask, hs_mask, cfg)
                    ev["thr"] = rthr
                    shadow_evals.append(ev)
                    if ev["accept"]:
                        cur = cur | g2
                grown_shadow = cur
                # learned-scorer acceptance chains (same retry candidates)
                for fam in SCORER_FAMILIES:
                    tl_f, hs_f = masks[fam]
                    cur_f = grown
                    for (rthr, _rT) in RETRY_ROUNDS:
                        g2 = grown_by_thr[rthr]
                        if g2 is None:
                            fam_evals[fam].append({"thr": rthr, "accept": False,
                                                   "reason": "retry_seed_empty",
                                                   "added_px": 0, "n_added_comps": 0,
                                                   "n_matched_comps": 0,
                                                   "component_precision": 0.0,
                                                   "px_precision": 0.0, "coverage": 0.0})
                            continue
                        evf = evaluate_retry(cur_f, cur_f | g2, tl_f, hs_f, cfg)
                        evf["thr"] = rthr
                        fam_evals[fam].append(evf)
                        if evf["accept"]:
                            cur_f = cur_f | g2
                    grown_fam[fam] = cur_f
                t_retry += time.time() - t0
            grown_v1, v1_retries, residue_v1 = v1_mask(grown, ink, grown_by_thr)
            # component rows (after v1 known: export exact v1-overlap label source)
            added_v1 = grown_v1 & ~grown
            for c in comps:
                cm = comp_labels == c["comp_id"]
                ov = float((cm & added_v1).sum() / max(int(cm.sum()), 1))
                comp_rows.append({
                    "chapter": args.chapter, "img": img_rel, "box_i": i,
                    "comp_id": c["comp_id"],
                    "sx": fx1 + c["x"], "sy": fy1 + c["y"], "w": c["w"], "h": c["h"],
                    "area": c["area"], "score": c["score"],
                    "score_lr": c["score_lr"], "score_gbm": c["score_gbm"],
                    "prob_support": c["prob_support"], "geom": c["geom"],
                    "align": c["align"], "prox": c["prox"],
                    "mean_pm": c["mean_pm"], "max_pm": c["max_pm"],
                    "frac_p014": c["frac_p014"], "ink_frac": c["ink_frac"],
                    "stroke_w": c["stroke_w"], "aspect": c["aspect"],
                    "n_aligned": c["n_aligned"], "dist_to_mask": c["dist_to_mask"],
                    "touches_border": int(c["touches_border"]),
                    "textlike": int(c["score"] >= cfg["textlike_min"]),
                    "highscore": int(c["score"] >= cfg["highscore_min"]),
                    "textlike_lr": int(c["score_lr"] >= ((cfg.get("scorers") or {}).get("lr") or {}).get("textlike_min", 0.5)),
                    "textlike_gbm": int(c["score_gbm"] >= ((cfg.get("scorers") or {}).get("gbm") or {}).get("textlike_min", 0.3)),
                    "highscore_gbm": int(c["score_gbm"] >= ((cfg.get("scorers") or {}).get("gbm") or {}).get("highscore_min", 0.5)),
                    "v1_overlap_frac": round(ov, 4),
                })

            gray = cv2.cvtColor(b["crop"], cv2.COLOR_BGR2GRAY)
            dev = np.abs(gray.astype(np.int16) - int(np.median(gray)))
            seed0_ev = None
            if sp == 0:
                seed0_ev = {
                    "ink_px": ink_px,
                    "ink_contrast_med": float(np.median(dev[ink])) if ink_px else 0.0,
                    "max_pm": round(float(pm.max()), 4),
                    "n_textlike": sum(1 for c in comps if c["score"] >= cfg["textlike_min"]),
                    "box_score": bs,
                    "max_comp_score": max([c["score"] for c in comps], default=0.0),
                }
                seed0_ev["label"], seed0_ev["label_rule"] = seed0_label(seed0_ev)

            records[i] = {
                "chapter": args.chapter, "img": img_rel, "box_i": i,
                "slice": m["slice"], "first": b["first"],
                "seed_px": sp, "ink_px": ink_px,
                "grown_base": grown, "grown_v1": grown_v1,
                "grown_shadow": grown_shadow,
                "residue_base": residue_base, "residue_v1": residue_v1,
                "residue_shadow": int((ink & ~grown_shadow).sum()),
                "grown_lr": grown_fam["lr"], "grown_gbm": grown_fam["gbm"],
                "residue_lr": int((ink & ~grown_fam["lr"]).sum()),
                "residue_gbm": int((ink & ~grown_fam["gbm"]).sum()),
                "lr_evals": fam_evals["lr"], "gbm_evals": fam_evals["gbm"],
                "lr_accepted": bool((grown_fam["lr"] & ~grown).any()),
                "gbm_accepted": bool((grown_fam["gbm"] & ~grown).any()),
                "box_score": bs, "box_score_lr": bs_lr, "box_score_gbm": bs_gbm,
                "n_comps": len(comps),
                "n_textlike": sum(1 for c in comps if c["score"] >= cfg["textlike_min"]),
                "n_highscore": sum(1 for c in comps if c["score"] >= cfg["highscore_min"]),
                "cand_px": cand_px, "v1_retries": v1_retries,
                "shadow_evals": shadow_evals,
                "shadow_accepted": bool((grown_shadow & ~grown).any()),
                "seed0_ev": seed0_ev,
                "comps": comps,
            }
        print(f"[passA {args.chapter}] {img_rel} done "
              f"({time.time() - t_a0:.0f}s)", flush=True)
    t_pass_a = time.time() - t_a0

    taus = calibrate_taus([r["box_score"] for r in records.values()], cfg)
    def fam_taus(key):
        arr = np.asarray([r[key] for r in records.values()], dtype=np.float64)
        return {t: round(max(float(np.quantile(arr, 1.0 - t)) if arr.size else 0.5, 0.5), 4)
                for t in (0.25, 0.20)}
    taus_lr = fam_taus("box_score_lr"); taus_gbm = fam_taus("box_score_gbm")
    arm_names = ["baseline", "verifier_v1", "prior_tau25", "lr_tau25", "gbm_tau25", "gbm_tau20"]
    tau_of_arm = {"prior_tau25": taus[0.25], "lr_tau25": taus_lr[0.25],
                  "gbm_tau25": taus_gbm[0.25], "gbm_tau20": taus_gbm[0.20]}
    ARM_FAM = {"prior_tau25": "prior", "lr_tau25": "lr", "gbm_tau25": "gbm", "gbm_tau20": "gbm"}

    def arm_fired(rec, arm):
        fam = ARM_FAM[arm]
        bs = rec["box_score"] if fam == "prior" else rec[f"box_score_{fam}"]
        return bs >= tau_of_arm[arm] and bs > 0

    def arm_mask(rec, arm):
        if arm == "baseline":
            return rec["grown_base"]
        if arm == "verifier_v1":
            return rec["grown_v1"]
        fam = ARM_FAM[arm]
        grown_acc = rec["grown_shadow"] if fam == "prior" else rec[f"grown_{fam}"]
        return grown_acc if arm_fired(rec, arm) else rec["grown_base"]

    # ---- pass B: per-arm LaMa clean + ghost_v3 (paired) ----
    t_clean = {a: 0.0 for a in arm_names}
    ghost = {a: {} for a in arm_names}      # arm -> box_i -> bool
    eye_candidates = []                      # (priority, box_i, payload)
    for img_rel in sorted(slices):
        img = cv2.imread(str(rig.pkg / img_rel))
        H, W = img.shape[:2]
        cleans = {}
        for arm in arm_names:
            bb = []
            for i in slices[img_rel]:
                rec = records[i]
                g = arm_mask(rec, arm)
                fx1, fy1, fx2, fy2 = rec["first"]
                if g.any():
                    bb.append(BubbleBox(fx1, fy1, fx2, fy2, 1.0,
                                        mask=(g.astype(np.uint8) * 255),
                                        source_model="champ", mask_source="text_segmenter",
                                        safe_to_inpaint=True, ocr_eligible=True))
            t0 = time.time()
            cleans[arm] = inpainter.inpaint(img, bb) if bb else img.copy()
            t_clean[arm] += time.time() - t0
            for i in slices[img_rel]:
                rec = records[i]
                fx1, fy1, fx2, fy2 = rec["first"]
                full = np.zeros((H, W), bool)
                full[fy1:fy2, fx1:fx2] = arm_mask(rec, arm)
                gm = ghost_metrics(img, cleans[arm], full)
                ghost[arm][i] = bool(gm and gm["ghost_risk"])
        # eye-check crops for ghost flips vs baseline (tau25 first)
        for arm in ["gbm_tau25", "gbm_tau20", "lr_tau25", "prior_tau25", "verifier_v1"]:
            for i in slices[img_rel]:
                if ghost[arm][i] == ghost["baseline"][i]:
                    continue
                rec = records[i]
                fx1, fy1, fx2, fy2 = rec["first"]
                ex1, ey1 = max(0, fx1 - 24), max(0, fy1 - 24)
                ex2, ey2 = min(W, fx2 + 24), min(H, fy2 + 24)
                direction = "induced" if ghost[arm][i] else "fixed"
                prio = (0 if arm == "gbm_tau25" else 2) + (0 if direction == "induced" else 1)
                eye_candidates.append((prio, i, {
                    "arm": arm, "direction": direction, "img": img_rel,
                    "orig": img[ey1:ey2, ex1:ex2].copy(),
                    "base_clean": cleans["baseline"][ey1:ey2, ex1:ex2].copy(),
                    "shadow_clean": cleans[arm][ey1:ey2, ex1:ex2].copy(),
                    "region": (ex1, ey1, ex2, ey2), "first": rec["first"],
                }))
        print(f"[passB {args.chapter}] {img_rel} ghost_base="
              f"{sum(ghost['baseline'][i] for i in slices[img_rel])}", flush=True)

    # eye masks need padding when the expanded region leaves the box crop
    eye_files = []
    seen = set()
    for prio, i, pl in sorted(eye_candidates, key=lambda t: (t[0], t[1])):
        if len(eye_files) >= args.eye_max or i in seen:
            continue
        seen.add(i)
        rec = records[i]
        grid = make_eye_image(pl["orig"], pl["base_clean"], pl["shadow_clean"],
                              place_mask(rec["grown_base"], pl["first"], pl["region"]),
                              place_mask(arm_mask(rec, pl["arm"]), pl["first"], pl["region"]),
                              f"{args.chapter} box_i={i} {pl['arm']} ghost {pl['direction']} "
                              f"score={rec['box_score']}")
        fn = f"{args.chapter}_box{i:04d}_{pl['arm']}_{pl['direction']}.jpg"
        cv2.imwrite(str(out / "eye" / fn), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        eye_files.append(fn)

    # ---- aggregates, paired deltas, hard cases ----
    n_boxes = len(records)
    arms = {}
    for arm in arm_names:
        res = grown_tot = 0
        fired = accepted = retries = 0
        prec_num = prec_den = 0
        for i, rec in records.items():
            g = arm_mask(rec, arm)
            if arm == "baseline":
                res += rec["residue_base"]
            elif arm == "verifier_v1":
                res += rec["residue_v1"]
            else:
                fam = ARM_FAM[arm]
                res_acc = rec["residue_shadow"] if fam == "prior" else rec[f"residue_{fam}"]
                res += res_acc if arm_fired(rec, arm) else rec["residue_base"]
            grown_tot += int(g.sum())
            if arm == "verifier_v1":
                retries += rec["v1_retries"]
                fired += int(rec["v1_retries"] > 0)
            elif arm == "baseline":
                pass
            else:
                is_fired = arm_fired(rec, arm)
                fired += int(is_fired)
                if is_fired:
                    fam = ARM_FAM[arm]
                    evals = rec["shadow_evals"] if fam == "prior" else rec[f"{fam}_evals"]
                    retries += len(evals)
                    accepted += int(rec["shadow_accepted"] if fam == "prior"
                                    else rec[f"{fam}_accepted"])
                    for ev in evals:
                        prec_num += ev["n_matched_comps"]
                        prec_den += ev["n_added_comps"]
        arms[arm] = {
            "seed0": sum(1 for r in records.values() if r["seed_px"] == 0),
            "residue_px": res,
            "grown_px": grown_tot,
            "ghost_risk_boxes": sum(ghost[arm].values()),
            "fired_boxes": fired,
            "fire_rate": round(fired / n_boxes, 4) if n_boxes else 0.0,
            "retries": retries,
            "accepted_boxes": accepted if arm not in ("baseline", "verifier_v1") else None,
            "component_precision_pooled": (round(prec_num / prec_den, 4)
                                           if prec_den else None),
            "t_clean": round(t_clean[arm], 1),
        }
    # would-accept sweep (count only, from logged evals; no extra clean):
    # boxes whose best retry round would pass at relaxed precision bars.
    would_accept = {}
    for sname, ekey in (("prior", "shadow_evals"), ("lr", "lr_evals"), ("gbm", "gbm_evals")):
        for pmin in (0.60, 0.40, 0.25):
            n_acc = 0
            for rec in records.values():
                if any(ev["n_matched_comps"] >= 1 and ev["component_precision"] >= pmin
                       and ev["coverage"] >= cfg["coverage_min"]
                       for ev in rec[ekey]):
                    n_acc += 1
            would_accept[f"{sname}_precision>={pmin}"] = n_acc
    paired = {}
    for arm in arm_names[1:]:
        fixed = sum(1 for i in records if ghost["baseline"][i] and not ghost[arm][i])
        induced = sum(1 for i in records if not ghost["baseline"][i] and ghost[arm][i])
        paired[arm] = {
            "residue_delta_pct_vs_baseline": round(
                100.0 * (arms[arm]["residue_px"] - arms["baseline"]["residue_px"])
                / max(1, arms["baseline"]["residue_px"]), 2),
            "grown_delta_pct_vs_baseline": round(
                100.0 * (arms[arm]["grown_px"] - arms["baseline"]["grown_px"])
                / max(1, arms["baseline"]["grown_px"]), 2),
            "ghost_fixed": fixed, "ghost_induced": induced,
            "ghost_net": induced - fixed,
        }

    mid_arm = "gbm_tau25"
    hard = {
        "chapter": args.chapter,
        "rejected_highscore_components": [],
        "rejected_highscore_gbm_components": [],
        "seed0_boxes": [],
        "ghost_flips": [],
        "accepted_boxes_tau25": [],
        "accepted_boxes_gbm_tau25": [],
    }
    gbm_hmin = ((cfg.get("scorers") or {}).get("gbm") or {}).get("highscore_min", 0.5)
    for i, rec in sorted(records.items()):
        fired25 = arm_fired(rec, "prior_tau25")
        fired25_l = arm_fired(rec, mid_arm)
        if rec["seed0_ev"]:
            hard["seed0_boxes"].append({
                "box_i": i, "img": rec["img"], "slice": rec["slice"],
                "first": list(rec["first"]), **rec["seed0_ev"]})
        for c in rec["comps"]:
            if c["score"] < cfg["highscore_min"]:
                continue
            covered = fired25 and rec["shadow_accepted"]
            if not covered:
                hard["rejected_highscore_components"].append({
                    "box_i": i, "img": rec["img"], "comp_id": c["comp_id"],
                    "sx": rec["first"][0] + c["x"], "sy": rec["first"][1] + c["y"],
                    "w": c["w"], "h": c["h"], "area": c["area"],
                    "score": c["score"], "mean_pm": c["mean_pm"],
                    "max_pm": c["max_pm"], "stroke_w": c["stroke_w"],
                    "n_aligned": c["n_aligned"], "dist_to_mask": c["dist_to_mask"],
                    "box_score": rec["box_score"],
                    "box_decision_tau25": ("fired_rejected" if fired25 else "not_fired"),
                    "retry_reasons": [ev["reason"] for ev in rec["shadow_evals"]],
                })
        if fired25 and rec["shadow_accepted"]:
            hard["accepted_boxes_tau25"].append({
                "box_i": i, "img": rec["img"], "box_score": rec["box_score"],
                "evals": rec["shadow_evals"],
                "grown_delta_px": int(rec["grown_shadow"].sum() - rec["grown_base"].sum()),
            })
        for c in rec["comps"]:
            if c["score_gbm"] < gbm_hmin:
                continue
            if not (fired25_l and rec["gbm_accepted"]):
                hard["rejected_highscore_gbm_components"].append({
                    "box_i": i, "img": rec["img"], "comp_id": c["comp_id"],
                    "sx": rec["first"][0] + c["x"], "sy": rec["first"][1] + c["y"],
                    "w": c["w"], "h": c["h"], "area": c["area"],
                    "score_gbm": c["score_gbm"], "score_lr": c["score_lr"],
                    "score_prior": c["score"],
                    "mean_pm": c["mean_pm"], "max_pm": c["max_pm"],
                    "stroke_w": c["stroke_w"], "n_aligned": c["n_aligned"],
                    "dist_to_mask": c["dist_to_mask"],
                    "box_score_gbm": rec["box_score_gbm"],
                    "box_decision_tau25": ("fired_rejected" if fired25_l else "not_fired"),
                    "retry_reasons": [ev["reason"] for ev in rec["gbm_evals"]],
                })
        if fired25_l and rec["gbm_accepted"]:
            hard["accepted_boxes_gbm_tau25"].append({
                "box_i": i, "img": rec["img"], "box_score_gbm": rec["box_score_gbm"],
                "evals": rec["gbm_evals"],
                "grown_delta_px": int(rec["grown_gbm"].sum() - rec["grown_base"].sum()),
            })
        for arm in arm_names[1:]:
            if ghost[arm][i] != ghost["baseline"][i]:
                hard["ghost_flips"].append({
                    "box_i": i, "img": rec["img"], "arm": arm,
                    "direction": "induced" if ghost[arm][i] else "fixed",
                    "box_score": rec["box_score"],
                    "eye_file": next((f for f in eye_files
                                      if f"_box{i:04d}_{arm}_" in f), None),
                })
    (out / "hard_cases.json").write_text(json.dumps(hard, indent=1))

    with open(out / "per_box.csv", "w", newline="") as f:
        fields = ["chapter", "img", "box_i", "slice", "seed_px", "ink_px",
                  "box_score", "box_score_lr", "box_score_gbm",
                  "n_comps", "n_textlike", "n_highscore", "cand_px",
                  "residue_base", "residue_v1", "residue_shadow", "residue_lr", "residue_gbm",
                  "grown_base", "grown_v1", "grown_shadow", "grown_lr", "grown_gbm",
                  "v1_retries", "shadow_accepted", "shadow_reasons",
                  "shadow_precision", "shadow_coverage", "shadow_px_precision",
                  "lr_accepted", "lr_reasons", "lr_precision", "lr_coverage",
                  "gbm_accepted", "gbm_reasons", "gbm_precision", "gbm_coverage",
                  "ghost_baseline", "ghost_verifier_v1",
                  "ghost_prior_tau25", "ghost_lr_tau25", "ghost_gbm_tau25", "ghost_gbm_tau20",
                  "seed0_label"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, rec in sorted(records.items()):
            w.writerow({
                "chapter": rec["chapter"], "img": rec["img"], "box_i": i,
                "slice": rec["slice"], "seed_px": rec["seed_px"],
                "ink_px": rec["ink_px"], "box_score": rec["box_score"],
                "box_score_lr": rec["box_score_lr"], "box_score_gbm": rec["box_score_gbm"],
                "n_comps": rec["n_comps"], "n_textlike": rec["n_textlike"],
                "n_highscore": rec["n_highscore"], "cand_px": rec["cand_px"],
                "residue_base": rec["residue_base"], "residue_v1": rec["residue_v1"],
                "residue_shadow": rec["residue_shadow"],
                "residue_lr": rec["residue_lr"], "residue_gbm": rec["residue_gbm"],
                "grown_base": int(rec["grown_base"].sum()),
                "grown_v1": int(rec["grown_v1"].sum()),
                "grown_shadow": int(rec["grown_shadow"].sum()),
                "grown_lr": int(rec["grown_lr"].sum()),
                "grown_gbm": int(rec["grown_gbm"].sum()),
                "v1_retries": rec["v1_retries"],
                "shadow_accepted": int(rec["shadow_accepted"]),
                "shadow_reasons": ";".join(ev["reason"] for ev in rec["shadow_evals"]),
                "shadow_precision": ";".join(str(ev["component_precision"]) for ev in rec["shadow_evals"]),
                "shadow_coverage": ";".join(str(ev["coverage"]) for ev in rec["shadow_evals"]),
                "shadow_px_precision": ";".join(str(ev["px_precision"]) for ev in rec["shadow_evals"]),
                "lr_accepted": int(rec["lr_accepted"]),
                "lr_reasons": ";".join(ev["reason"] for ev in rec["lr_evals"]),
                "lr_precision": ";".join(str(ev["component_precision"]) for ev in rec["lr_evals"]),
                "lr_coverage": ";".join(str(ev["coverage"]) for ev in rec["lr_evals"]),
                "gbm_accepted": int(rec["gbm_accepted"]),
                "gbm_reasons": ";".join(ev["reason"] for ev in rec["gbm_evals"]),
                "gbm_precision": ";".join(str(ev["component_precision"]) for ev in rec["gbm_evals"]),
                "gbm_coverage": ";".join(str(ev["coverage"]) for ev in rec["gbm_evals"]),
                "ghost_baseline": int(ghost["baseline"][i]),
                "ghost_verifier_v1": int(ghost["verifier_v1"][i]),
                "ghost_prior_tau25": int(ghost["prior_tau25"][i]),
                "ghost_lr_tau25": int(ghost["lr_tau25"][i]),
                "ghost_gbm_tau25": int(ghost["gbm_tau25"][i]),
                "ghost_gbm_tau20": int(ghost["gbm_tau20"][i]),
                "seed0_label": rec["seed0_ev"]["label"] if rec["seed0_ev"] else "",
            })
    with open(out / "components.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()) if comp_rows else
                           ["chapter", "img", "box_i", "comp_id", "score"])
        w.writeheader(); w.writerows(comp_rows)

    seed0_split = {}
    for r in records.values():
        if r["seed0_ev"]:
            seed0_split[r["seed0_ev"]["label"]] = seed0_split.get(r["seed0_ev"]["label"], 0) + 1
    summary = {
        "chapter": args.chapter, "n_boxes": n_boxes,
        "config": cfg, "retry_rounds": RETRY_ROUNDS,
        "taus_calibrated": {f"tau{int(t * 100)}": taus[t] for t in FIRE_TARGETS},
        "taus_lr_calibrated": {f"tau{int(t * 100)}": taus_lr[t] for t in (0.25, 0.20)},
        "taus_gbm_calibrated": {f"tau{int(t * 100)}": taus_gbm[t] for t in (0.25, 0.20)},
        "scorer_chapter_key": cfg.get("scorer_chapter_key"),
        "fixed_tau_fire_rates_diag": {
            str(t): round(sum(1 for r in records.values() if r["box_score"] >= t)
                          / n_boxes, 4) if n_boxes else 0.0
            for t in FIXED_TAUS_DIAG},
        "arms": arms, "paired_vs_baseline": paired,
        "would_accept_sweep": would_accept,
        "seed0_split": seed0_split,
        "hard_case_counts": {k: len(v) for k, v in hard.items()
                             if isinstance(v, list)},
        "eye_files": eye_files,
        "wall": {"t_pass_a": round(t_pass_a, 1), "t_score": round(t_score, 1),
                 "t_retry_grow": round(t_retry, 1),
                 "t_clean_by_arm": {a: round(t_clean[a], 1) for a in arm_names}},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("CELL DONE", json.dumps({"arms": arms, "paired": paired,
                                   "seed0_split": seed0_split}), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg"); ap.add_argument("--assets")
    ap.add_argument("--appcopy"); ap.add_argument("--chapter")
    ap.add_argument("--out"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dilate-radius", type=int, default=3)
    ap.add_argument("--p-cand", type=float, default=0.08)
    ap.add_argument("--min-comp-area", type=int, default=8)
    ap.add_argument("--textlike-min", type=float, default=0.45)
    ap.add_argument("--highscore-min", type=float, default=0.60)
    ap.add_argument("--precision-min", type=float, default=0.60)
    ap.add_argument("--coverage-min", type=float, default=0.40)
    ap.add_argument("--tau-floor", type=float, default=0.8)
    ap.add_argument("--eye-max", type=int, default=12)
    ap.add_argument("--scorer-weights", default="",
                    help="JSON with weight_sets per held-out chapter (LOCO): {logreg, gbm} per set")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    for req in ("pkg", "assets", "appcopy", "chapter", "out"):
        if not getattr(args, req):
            ap.error(f"--{req} is required (or use --selftest)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
