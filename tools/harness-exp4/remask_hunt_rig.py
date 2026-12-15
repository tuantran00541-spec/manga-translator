#!/usr/bin/env python3
"""Harness round 4: crop-ROI ghost-hunt + re-mask escalation (paired arms).

Round 3 verdict (REPORT-round3.md): the advisor hunt definition
(Kiuyha AND CTD on the clean) has real signal (eye precision 0.91) but
escalating with LaMa winner on the OLD mask made ghost worse (+0.45) --
the root cause is mask miss, not weak inpaint. The unmeasured decisive
arm is re-mask + Hayai re-clean. Round 4 measures exactly that, paired:

  A0 = no intervention (Hayai ft2 clean, production run_clean)
  A1 = Hayai re-clean, OLD mask      (pure re-clean contribution)
  A2 = Hayai re-clean, NEW mask = old mask UNION filtered residual
       components dilated 2px        (the decisive arm)
  A3 = LaMa winner re-clean, OLD mask (round-3 control)

Hunt (light crop-ROI, replaces round-3 full-slice S0 which cost +1197%
wall): per original box, crop the Hayai clean around the box
(CROP_PAD=32px), ONE cm.probability() call on the crop, residual
components = prob>=0.35 components lying mostly OUTSIDE the grown mask
(outside_frac >= 0.5 vs grown mask dilated 2px), text-like geometry
score >= 0.5 (round-3 component_score), then a declared bubble-edge
geometric filter, then ONE Kiuyha confirm pass on the crop
(detector.detect_slice, single raw pass -- no multi-pass S0).
Flagged = Kiuyha-confirm AND >= 1 kept component.

Bubble-edge filter (declared; features exported per component):
  elongation = max(w,h)/min(w,h); solidity = area/convex_hull_area;
  border_band_frac = fraction of component pixels within +-3px of the
  grown-mask boundary; crop_border_touch = bbox touches crop edge.
  Reject if any rule fires:
    R1 elongation >= 6.0  and solidity <= 0.45   (arc / line)
    R2 border_band_frac >= 0.55 and elongation >= 3.5 (hugs bubble outline)
    R3 solidity <= 0.22                          (ring / scatter)
    R4 crop_border_touch and elongation >= 8.0   (panel edge)

Evaluation mask per box = old mask UNION kept components (dilated 2px):
the missed-glyph region is inside the eval mask for ALL arms, so A0's
ghost on the eval mask includes the residue A2 is meant to fix (paired,
fair). Old-mask metrics are also kept for round-3 continuity. Slice
metrics use comp_eval = comp UNION all kept components; the round-3
ch124 vacuous-slice bug (comp stored 0/1, slice_metrics thresholds
>127) is fixed by normalising comp to 0/255 at load.

MANHWA_PROFILE sub-measure (ch124 + villainous): paired Hayai ft2 vs
LaMa winner full-clean ghost/fringe/residue + speed, same boxes/masks.

Pre-registered ship gate (evaluated in summary.json):
  precision_eye >= 0.7 (PENDING coordinator eye-audit; GT-proxy
  precision reported alongside) AND escalation < 10% AND wall overhead
  (hunt + A2 re-clean) <= 25% of the Hayai clean stage AND A2 beats A0
  and A1 on paired per-box ghost (bootstrap 95% CI entirely < 0) AND
  hurt <= helped AND mean fringe delta A2-A0 <= +0.5.
  helped: d_ghost < -0.5; hurt: d_ghost > +0.5 (flagged boxes).

Chapters: wudang + ch124 (hayai-eval-slices-v1, as round 3) +
villainous (harness-exp4-villainous.zip: originals + boxes/masks +
metadata.json; loader probes layouts, falls back to boxes derived from
mask connected components; models fall back kiuyha/ctd_wudang).

Outputs (--out): summary.json, per_box.csv, per_slice.csv,
components.csv, candidates.csv (audit slots), hard_cases.json,
eye/*.jpg for EVERY flagged box and every flipped (helped/hurt) box.

Self-test (no assets): python remask_hunt_rig.py --selftest
"""
import argparse, csv, json, math, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# ---- declared hunt parameters -------------------------------------------
GT_GHOST_PCT = 10.0
PROB_THR = 0.35
COMP_THR = 0.5
IOU_THR = 0.3
CENTER_DILATE = 12
CROP_PAD = 32            # px expansion of orig box for the hunt crop
OUTSIDE_FRAC_MIN = 0.5   # component pixels outside grown mask (dilated 2)
GROWN_TOL_DILATE = 2     # px tolerance when testing "outside grown mask"
REMASK_DILATE = 2        # px dilation of kept components in the new mask
COMPOSITE_DILATE = 5     # px dilation of composite region (round-3 parity)
# bubble-edge filter thresholds
EDGE_ELONG_R1, EDGE_SOL_R1 = 6.0, 0.45
EDGE_BAND_R2, EDGE_ELONG_R2 = 0.55, 3.5
EDGE_SOL_R3 = 0.22
EDGE_ELONG_R4 = 8.0
HELPED_D, HURT_D = -0.5, 0.5
BOOT_N, BOOT_SEED = 2000, 42


# --------------------------------------------------------------------------
# Pure logic (numpy only; exercised by --selftest without assets)
# --------------------------------------------------------------------------

def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def overlaps_orig(det, orig, dilate=CENTER_DILATE, iou_thr=IOU_THR):
    if iou(det, orig) > iou_thr:
        return True, "iou"
    cx, cy = (det[0] + det[2]) / 2.0, (det[1] + det[3]) / 2.0
    if (orig[0] - dilate <= cx <= orig[2] + dilate
            and orig[1] - dilate <= cy <= orig[3] + dilate):
        return True, "center"
    return False, ""


def area_score(a):
    if a < 15:
        return 0.0
    if a < 40:
        return 0.4
    if a <= 4000:
        return 1.0
    if a <= 12000:
        return 0.5
    return 0.15


def aspect_score(w, h):
    if h <= 0:
        return 0.0
    r = w / h
    if 0.15 <= r <= 6.0:
        return 1.0
    if 0.08 <= r <= 10.0:
        return 0.5
    return 0.1


def stroke_score(sw):
    if sw <= 0:
        return 0.0
    if 1.5 <= sw <= 14:
        return 1.0
    if sw <= 22:
        return 0.5
    return 0.15


def component_score(area, w, h, stroke_w, mean_prob):
    geom = (area_score(area) * aspect_score(w, h) * stroke_score(stroke_w)) ** (1.0 / 3.0)
    prob_support = min(max(mean_prob / 0.6, 0.0), 1.0)
    return round(0.55 * geom + 0.45 * prob_support, 4)


def edge_filter_verdict(elongation, solidity, border_band_frac, crop_border_touch):
    """Bubble-edge filter. Returns (keep, rule_fired)."""
    if elongation >= EDGE_ELONG_R1 and solidity <= EDGE_SOL_R1:
        return False, "R1_arc_line"
    if border_band_frac >= EDGE_BAND_R2 and elongation >= EDGE_ELONG_R2:
        return False, "R2_hugs_outline"
    if solidity <= EDGE_SOL_R3:
        return False, "R3_ring_scatter"
    if crop_border_touch and elongation >= EDGE_ELONG_R4:
        return False, "R4_panel_edge"
    return True, ""


def precision_recall(n_cand, n_a, n_gt):
    prec = n_a / n_cand if n_cand else 0.0
    rec = n_a / n_gt if n_gt else 0.0
    return round(prec, 4), round(rec, 4)


def classify(gt_ghost, centroid_in_mask):
    """Round-3 heuristic class: A true ghost / B in-mask artifact / C art FP."""
    if gt_ghost:
        return "A"
    return "B" if centroid_in_mask else "C"


def case_type_of(flagged, gt_ghost, helped, hurt, is_flip):
    """Hard-case mine case_type (user decision 2026-12-15: H4 is an
    official hard-case mine). Priority: remask outcome > flip > hunt
    correctness > missed."""
    if helped:
        return "remask_helped"
    if hurt:
        return "remask_hurt"
    if is_flip:
        return "flip"
    if flagged and gt_ghost:
        return "flagged_true"
    if flagged:
        return "flagged_false"
    return "missed_gt"


def bootstrap_ci(deltas, n=BOOT_N, seed=BOOT_SEED):
    """Percentile bootstrap CI of the mean paired delta."""
    d = np.asarray([float(x) for x in deltas], dtype=np.float64)
    if d.size == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(d.size), "mean": round(float(d.mean()), 3),
            "median": round(float(np.median(d)), 3),
            "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3)}


def gate_eval(prec_gt, escalation, wall_overhead_pct, boot_a2_a0, boot_a2_a1,
              helped, hurt, d_fringe_mean):
    def ci_wins(b):
        return bool(b and b.get("ci_hi") is not None and b["ci_hi"] < 0)
    return {
        "precision_eye_min": 0.7,
        "precision_eye": None,
        "precision_eye_status": "PENDING_EYE_AUDIT",
        "precision_gt_proxy": prec_gt,
        "precision_gt_pass": bool(prec_gt >= 0.7),
        "escalation": escalation,
        "escalation_pass": bool(escalation < 0.10),
        "wall_overhead_pct": wall_overhead_pct,
        "wall_pass": bool(wall_overhead_pct <= 25.0),
        "a2_beats_a0": ci_wins(boot_a2_a0),
        "a2_beats_a1": ci_wins(boot_a2_a1),
        "helped": helped, "hurt": hurt,
        "hurt_le_helped": bool(hurt <= helped),
        "d_fringe_a2_a0_mean": d_fringe_mean,
        "fringe_pass": bool(d_fringe_mean is not None and d_fringe_mean <= 0.5),
    }


def selftest():
    assert abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-9
    ok, how = overlaps_orig((2, 2, 12, 12), (0, 0, 10, 10))
    assert ok and how == "iou"
    s_text = component_score(300, 20, 25, 4.0, 0.8)
    s_blob = component_score(30000, 300, 100, 40.0, 0.4)
    assert s_text > 0.8 and s_blob < 0.5, (s_text, s_blob)
    # edge filter: glyph-like kept; arc / outline-hug / ring / panel rejected
    assert edge_filter_verdict(1.2, 0.8, 0.1, False) == (True, "")
    assert edge_filter_verdict(9.0, 0.3, 0.2, False)[1] == "R1_arc_line"
    assert edge_filter_verdict(4.0, 0.6, 0.7, False)[1] == "R2_hugs_outline"
    assert edge_filter_verdict(1.5, 0.15, 0.1, False)[1] == "R3_ring_scatter"
    assert edge_filter_verdict(10.0, 0.9, 0.1, True)[1] == "R4_panel_edge"
    # thin-but-compact glyph stroke must survive R2 (elongation low)
    assert edge_filter_verdict(2.0, 0.7, 0.9, False)[0] is True
    b = bootstrap_ci([-2.0, -1.0, -3.0, -1.5, -2.5] * 4)
    assert b["ci_hi"] < 0 and b["n"] == 20, b
    b0 = bootstrap_ci([1.0, -1.0] * 10)
    assert b0["ci_lo"] < 0 < b0["ci_hi"], b0
    assert bootstrap_ci([])["mean"] is None
    g = gate_eval(0.9, 0.05, 12.0, b, b, 5, 2, 0.1)
    assert g["escalation_pass"] and g["wall_pass"] and g["a2_beats_a0"] \
        and g["hurt_le_helped"] and g["fringe_pass"], g
    g2 = gate_eval(0.5, 0.2, 40.0, b0, b0, 1, 3, 0.9)
    assert not g2["escalation_pass"] and not g2["wall_pass"] \
        and not g2["a2_beats_a0"] and not g2["hurt_le_helped"] \
        and not g2["fringe_pass"], g2
    p, r = precision_recall(10, 7, 20)
    assert p == 0.7 and r == 0.35
    assert classify(True, False) == "A" and classify(False, True) == "B" \
        and classify(False, False) == "C"
    assert case_type_of(True, True, True, False, True) == "remask_helped"
    assert case_type_of(True, True, False, True, False) == "remask_hurt"
    assert case_type_of(True, False, False, False, True) == "flip"
    assert case_type_of(True, True, False, False, False) == "flagged_true"
    assert case_type_of(True, False, False, False, False) == "flagged_false"
    assert case_type_of(False, True, False, False, False) == "missed_gt"
    print(f"SELFTEST PASS remask_hunt: scores text={s_text} blob={s_blob}, "
          f"edge-filter R1-R4 ok, bootstrap ok, gate ok, mine case_type ok")
    return 0


# --------------------------------------------------------------------------
# Rig (runner only; cv2 / app imports are lazy so --selftest stays light)
# --------------------------------------------------------------------------

def ghost_v3(orig, clean, mask_bool):
    """ghost_v3 gate metrics, copied verbatim from round-2/3 rigs."""
    import cv2
    if mask_bool is None or mask_bool.sum() < 50:
        return None
    o = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ys, xs = np.where(mask_bool)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 24
    H, W = o.shape
    y1, y2 = max(0, y1 - pad), min(H, y2 + pad)
    x1, x2 = max(0, x1 - pad), min(W, x2 + pad)
    m = mask_bool[y1:y2, x1:x2]
    ow, cw = o[y1:y2, x1:x2], c[y1:y2, x1:x2]
    ring = (cv2.dilate(m.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0) & ~m
    if ring.sum() < 30:
        return None
    bg = float(np.median(ow[ring]))
    dev_o = np.abs(ow - bg)
    ink = m & (dev_o > 40)
    if ink.sum() < 30:
        return None
    excess = np.abs(cw - bg)
    etc = float((excess[ink] > 0.45 * np.maximum(dev_o[ink], 1.0)).mean())
    a = (dev_o[ink] - dev_o[ink].mean())
    b = (excess[ink] - excess[ink].mean())
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    tcorr = float((a * b).sum() / denom) if denom > 0 else 0.0
    ring_std = float(np.std(ow[ring])) + 1e-6
    hole = m & ~ink
    resid = float((excess[ink].mean() - (excess[hole].mean() if hole.any() else 0.0))
                  / (ring_std + 5.0))
    risk = bool(etc > 0.15 or (abs(tcorr) > 0.3 and resid > 0.5))
    return {"etc": round(etc, 3), "tcorr": round(tcorr, 3),
            "residual": round(resid, 3), "ghost_risk": risk}


def make_lama_inpainter(lama_path):
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    inp._prefer_dynamic = True
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def box_mask_full(comp, box):
    m = np.zeros(comp.shape, bool)
    x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(comp.shape[1], x2), min(comp.shape[0], y2)
    if box.mask is not None:
        bm = box.mask > 0
        m[y1:y2, x1:x2] = bm[:y2 - y1, :x2 - x1]
    else:
        m[y1:y2, x1:x2] = comp[y1:y2, x1:x2] > 0
    return m


def dilate_bool(m, px):
    import cv2
    if px <= 0:
        return m.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def hunt_box(cm, detector, clean_h, box, grown_full):
    """Crop-ROI hunt for one original box.

    Returns dict: comps (all residual components w/ features+verdicts),
    kept (filtered text-like outside-mask components), kiuyha_confirm,
    det tuples (slice coords), crop bounds, prob crop (for eye).
    """
    import cv2
    H, W = clean_h.shape[:2]
    ox1, oy1, ox2, oy2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    cx1, cy1 = max(0, ox1 - CROP_PAD), max(0, oy1 - CROP_PAD)
    cx2, cy2 = min(W, ox2 + CROP_PAD), min(H, oy2 + CROP_PAD)
    crop = clean_h[cy1:cy2, cx1:cx2]
    prob = cm.probability(crop)                      # ONE prob call
    grown_crop = grown_full[cy1:cy2, cx1:cx2]
    grown_tol = dilate_bool(grown_crop, GROWN_TOL_DILATE)
    # +-3px band around grown boundary (bubble-outline zone)
    band = dilate_bool(grown_crop, 3) & ~(
        cv2.erode(grown_crop.astype(np.uint8),
                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0)
    bw = (prob >= PROB_THR).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        lx, ly = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        cw, ch = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        m = lab[ly:ly + ch, lx:lx + cw] == i
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        stroke_w = float(2.0 * np.median(dt[m])) if m.any() else 0.0
        mean_prob = float(prob[ly:ly + ch, lx:lx + cw][m].mean()) if m.any() else 0.0
        score = component_score(area, cw, ch, stroke_w, mean_prob)
        outside_frac = float((m & ~grown_tol[ly:ly + ch, lx:lx + cw]).sum()) / max(area, 1)
        band_frac = float((m & band[ly:ly + ch, lx:lx + cw]).sum()) / max(area, 1)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        hull_area = 0.0
        if contours:
            hull = cv2.convexHull(np.vstack([c.reshape(-1, 2) for c in contours]))
            hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 0 else 1.0
        elongation = max(cw, ch) / max(1, min(cw, ch))
        border_touch = bool(lx <= 0 or ly <= 0 or lx + cw >= crop.shape[1]
                            or ly + ch >= crop.shape[0])
        keep, rule = edge_filter_verdict(elongation, solidity, band_frac, border_touch)
        gx, gy = cx1 + lx, cy1 + ly
        # locality: component must belong to this box (centroid in box+12)
        ccx, ccy = cx1 + float(cents[i][0]), cy1 + float(cents[i][1])
        local = (ox1 - CENTER_DILATE <= ccx <= ox2 + CENTER_DILATE
                 and oy1 - CENTER_DILATE <= ccy <= oy2 + CENTER_DILATE)
        text_like = bool(score >= COMP_THR)
        outside = bool(outside_frac >= OUTSIDE_FRAC_MIN)
        comps.append({
            "x1": gx, "y1": gy, "x2": gx + cw, "y2": gy + ch,
            "area": area, "w": cw, "h": ch,
            "stroke_w": round(stroke_w, 2), "mean_prob": round(mean_prob, 3),
            "score": score, "text_like": text_like,
            "outside_frac": round(outside_frac, 3), "outside": outside,
            "elongation": round(float(elongation), 2),
            "solidity": round(float(solidity), 3),
            "border_band_frac": round(band_frac, 3),
            "crop_border_touch": int(border_touch),
            "edge_keep": bool(keep), "edge_rule": rule,
            "local": bool(local),
            "kept": bool(text_like and outside and keep and local),
            "_lab": i,
        })
    comps.sort(key=lambda c: -c["score"])
    kept = [c for c in comps if c["kept"]]
    # ONE Kiuyha confirm pass on the crop (single raw pass, no S0 multi)
    try:
        raw = detector.detect_slice(crop)
    except Exception:
        raw = [(int(d.x1), int(d.y1), int(d.x2), int(d.y2),
                float(getattr(d, "confidence", 0.0))) for d in detector.detect(crop)]
    dets = []
    confirm = False
    best_iou = 0.0
    for (dx1, dy1, dx2, dy2, sc) in raw:
        d = (cx1 + int(dx1), cy1 + int(dy1), cx1 + int(dx2), cy1 + int(dy2))
        ok, how = overlaps_orig(d, (ox1, oy1, ox2, oy2))
        dets.append({"x1": d[0], "y1": d[1], "x2": d[2], "y2": d[3],
                     "conf": round(float(sc), 3), "iou": round(iou(d, (ox1, oy1, ox2, oy2)), 3),
                     "match": bool(ok), "how": how})
        if ok:
            confirm = True
            best_iou = max(best_iou, dets[-1]["iou"])
    return {"comps": comps, "kept": kept, "kiuyha_confirm": confirm,
            "best_det_iou": best_iou, "dets": dets,
            "crop": (cx1, cy1, cx2, cy2), "prob": prob, "lab": lab}


def kept_mask_full(hunt, shape):
    """Full-slice bool mask of kept components (undilated)."""
    m = np.zeros(shape, bool)
    cx1, cy1, cx2, cy2 = hunt["crop"]
    lab = hunt["lab"]
    for c in hunt["kept"]:
        m[cy1:cy2, cx1:cx2] |= lab == c["_lab"]
    return m


def gt_overlap(img, clean_h, eval_mask, added_mask):
    """GT overlap for the hard-case mine: how much of the GT ghost ink
    (slice_metrics definition: ink = dev_o>40 inside eval mask, ghost =
    ratio>0.45 on A0) is covered by the re-mask addition.
    Returns (overlap_frac, overlap_iou, ghost_ink_px)."""
    import cv2
    m = eval_mask
    if m is None or m.sum() < 50:
        return 0.0, 0.0, 0
    ys, xs = np.where(m)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 24
    H, W = m.shape
    y1, y2 = max(0, y1 - pad), min(H, y2 + pad)
    x1, x2 = max(0, x1 - pad), min(W, x2 + pad)
    mw = m[y1:y2, x1:x2]
    ow = img[y1:y2, x1:x2].astype(np.float32)
    cw = clean_h[y1:y2, x1:x2].astype(np.float32)
    ring = (cv2.dilate(mw.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0) & ~mw
    if ring.sum() < 30:
        return 0.0, 0.0, 0
    bg = np.median(ow[ring], axis=0)
    dev_o = np.max(np.abs(ow - bg), axis=2)
    dev_c = np.max(np.abs(cw - bg), axis=2)
    ink = mw & (dev_o > 40)
    ghost_ink = ink & (dev_c / np.maximum(dev_o, 1.0) > 0.45)
    n_ghost = int(ghost_ink.sum())
    if n_ghost == 0:
        return 0.0, 0.0, 0
    added = added_mask[y1:y2, x1:x2]
    inter = int((ghost_ink & added).sum())
    union = int((ghost_ink | added).sum())
    return round(inter / n_ghost, 4), round(inter / union, 4) if union else 0.0, n_ghost


def reclean_composite(inp, detector, img, clean_h, arm_boxes, region_mask):
    """Round-3 escalation semantics, generalised engine+boxes: re-clean
    arm boxes on the ORIGINAL, composite into clean_h over the dilated
    region, leftover x3 with the same engine."""
    import cv2
    if not arm_boxes:
        return clean_h, 0.0
    t0 = time.perf_counter()
    redo = inp.inpaint(img, arm_boxes)
    region = dilate_bool(region_mask, COMPOSITE_DILATE)
    clean = clean_h.copy()
    clean[region] = redo[region]
    targets, seen = arm_boxes, set()
    for _ in range(3):
        leftovers = [b for b in detector.leftover_boxes(clean, targets)
                     if (b.x1, b.y1, b.x2, b.y2) not in seen]
        if not leftovers:
            break
        seen.update((b.x1, b.y1, b.x2, b.y2) for b in leftovers)
        clean = inp.inpaint(clean, leftovers)
        targets = leftovers
    return clean, time.perf_counter() - t0


def draw_eye(img, clean_a0, clean_a2, hunt, box, old_mask, new_mask, title):
    """4-panel: ORIG | A0 | A2 | HUNT overlay."""
    import cv2
    H, W = img.shape[:2]
    pad = 30
    x1 = max(0, int(box.x1) - pad); y1 = max(0, int(box.y1) - pad)
    x2 = min(W, int(box.x2) + pad); y2 = min(H, int(box.y2) + pad)
    o = img[y1:y2, x1:x2].copy()
    c0 = clean_a0[y1:y2, x1:x2].copy()
    c2 = clean_a2[y1:y2, x1:x2].copy()
    ov = c0.copy()
    cx1, cy1, cx2, cy2 = hunt["crop"]
    prob_full = np.zeros((H, W), np.float32)
    prob_full[cy1:cy2, cx1:cx2] = hunt["prob"]
    p = prob_full[y1:y2, x1:x2]
    tint = np.zeros_like(ov)
    tint[:, :, 2] = (np.clip(p, 0, 1) * 255).astype(np.uint8)
    ov = cv2.addWeighted(ov, 0.65, tint, 0.35, 0)
    for im in (o, c0, c2, ov):
        cv2.rectangle(im, (int(box.x1) - x1, int(box.y1) - y1),
                      (int(box.x2) - x1, int(box.y2) - y1), (0, 200, 0), 2)
    nm = new_mask[y1:y2, x1:x2]
    om = old_mask[y1:y2, x1:x2]
    add = nm & ~om
    ov[add] = (0.5 * ov[add] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
    for d in hunt["dets"]:
        if d["match"]:
            cv2.rectangle(ov, (d["x1"] - x1, d["y1"] - y1),
                          (d["x2"] - x1, d["y2"] - y1), (0, 0, 255), 2)
    for cp in hunt["comps"][:10]:
        col = (0, 255, 255) if cp["kept"] else (255, 0, 255)
        cv2.rectangle(ov, (cp["x1"] - x1, cp["y1"] - y1),
                      (cp["x2"] - x1, cp["y2"] - y1), col, 1)
    for im, lab in ((o, "ORIG"), (c0, "A0"), (c2, "A2"), (ov, "HUNT")):
        cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2, cv2.LINE_AA)
    out = np.hstack([o, c0, c2, ov])
    if out.shape[1] > 2400:
        s = 2400 / out.shape[1]
        out = cv2.resize(out, (2400, int(out.shape[0] * s)))
    cv2.putText(out, title[:140], (6, out.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------
# Chapter loaders
# --------------------------------------------------------------------------

def load_wudang(slices_dir):
    wdir = slices_dir / "wudang"
    recs = {}
    for line in (wdir / "boxes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["slice"]] = r
    return recs


def boxes_from_mask_cc(comp, BubbleBox):
    """Fallback: one box per mask connected component (>=50px)."""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (comp > 0).astype(np.uint8), connectivity=8)
    boxes = []
    H, W = comp.shape
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 50:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT]); y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        x1, y1 = max(0, x - 4), max(0, y - 4)
        x2, y2 = min(W, x + w + 4), min(H, y + h + 4)
        m = ((lab[y1:y2, x1:x2] == i).astype(np.uint8)) * 255
        boxes.append(BubbleBox(x1, y1, x2, y2, 0.9, mask=m,
                               mask_source="mask-cc-fallback",
                               safe_to_inpaint=True))
    return boxes


def load_villainous(vdir, BubbleBox):
    """Probe villainous package layouts. Returns (slices, layout_note).
    slices: list of (name, img, comp_u8, boxes)."""
    import cv2
    vdir = Path(vdir)
    # find package root (zip may nest one level)
    roots = [vdir] + [p for p in sorted(vdir.iterdir()) if p.is_dir()]
    root = vdir
    for r in roots:
        if any((r / d).is_dir() for d in ("slices", "originals", "orig", "images")) \
                or (r / "metadata.json").exists() or (r / "boxes.jsonl").exists():
            root = r
            break
    def find_dir(names):
        for nm in names:
            if (root / nm).is_dir():
                return root / nm
        return None
    img_dir = find_dir(["slices", "originals", "orig", "images", "pages"])
    mask_dir = find_dir(["masks", "mask"])
    if img_dir is None:
        raise FileNotFoundError(f"villainous: no image dir under {root}")
    # boxes source: metadata.json > boxes.jsonl > mask-CC fallback
    recs = {}
    layout = ""
    meta_p = root / "metadata.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        items = meta.get("slices", meta) if isinstance(meta, dict) else meta
        if isinstance(items, dict):
            items = [{"slice": k, **(v if isinstance(v, dict) else {"boxes": v})}
                     for k, v in items.items()]
        for it in items:
            name = it.get("slice") or it.get("original") or it.get("file") or it.get("name")
            if name:
                recs[Path(name).name] = it
        layout = "metadata.json"
    elif (root / "boxes.jsonl").exists():
        for line in (root / "boxes.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[Path(r["slice"]).name] = r
        layout = "boxes.jsonl"
    img_files = sorted(p for p in img_dir.iterdir()
                       if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    slices = []
    for p in img_files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        comp = None
        if mask_dir is not None:
            for cand in (mask_dir / p.name, mask_dir / (p.stem + ".png")):
                if cand.exists():
                    comp = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
                    break
        if comp is None:
            comp = np.zeros(img.shape[:2], np.uint8)
        comp = ((comp > 0).astype(np.uint8)) * 255
        rec = recs.get(p.name) or recs.get(p.stem + ".png")
        boxes = []
        if rec and rec.get("boxes"):
            H, W = comp.shape
            for b in rec["boxes"]:
                x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
                x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                m = comp[y1:y2, x1:x2].copy()
                boxes.append(BubbleBox(
                    x1, y1, x2, y2, float(b.get("confidence", 0.9)), mask=m,
                    mask_source=b.get("mask_source", "villainous-pkg"),
                    safe_to_inpaint=bool(b.get("safe_to_inpaint", True)),
                    deferred_reason=b.get("deferred_reason", "")))
        if not boxes:
            boxes = boxes_from_mask_cc(comp, BubbleBox)
            layout = (layout + "+mask-cc").strip("+")
        slices.append((p.name, img, comp, boxes))
    return slices, layout or "mask-cc"


def pick_model(slices_dir, vdir, kind, chapter):
    """kind: 'kiuyha'|'ctd'. Returns (path, note)."""
    cands = []
    if chapter == "villainous" and vdir:
        cands += [Path(vdir) / "models" / f"{kind}_villainous.onnx",
                  Path(vdir) / f"{kind}_villainous.onnx"]
    cands += [slices_dir / "models" / f"{kind}_{chapter}.onnx"]
    if chapter == "villainous":
        cands += [slices_dir / "models" / f"{kind}_wudang.onnx"]
    for c in cands:
        if c.exists():
            return c, ("native" if chapter in c.name else f"fallback:{c.name}")
    return cands[0], "missing"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--slices-dir")
    ap.add_argument("--villainous-dir", default="")
    ap.add_argument("--hayai-onnx")
    ap.add_argument("--lama-winner-onnx")
    ap.add_argument("--chapter", choices=["wudang", "ch124", "villainous"], default="wudang")
    ap.add_argument("--out")
    ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--eye-max", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.slices_dir and args.hayai_onnx and args.lama_winner_onnx and args.out):
        ap.error("--slices-dir, --hayai-onnx, --lama-winner-onnx, --out required")

    import cv2
    import onnxruntime as ort
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "train" / "hayai-bulk"))
    import app_gates as ag
    from app.detector import ctd_mask as cm
    from app.detector import kiuyha_detector as kd
    from app.detector.boxes import BubbleBox
    from app.inpaint import clustering as cl

    slices_dir = Path(args.slices_dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)
    ch = args.chapter

    if ch == "villainous" and not (args.villainous_dir and Path(args.villainous_dir).is_dir()):
        summary = {"experiment": "round4 remask-hunt", "chapter": ch,
                   "status": "SKIPPED_ASSET_MISSING",
                   "note": "harness-exp4-villainous.zip not present; re-dispatch "
                           "villainous cell when the data release lands."}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print("CELL SKIPPED villainous asset missing", flush=True)
        return 0

    kiuyha_onnx, k_note = pick_model(slices_dir, args.villainous_dir, "kiuyha", ch)
    ctd_onnx, c_note = pick_model(slices_dir, args.villainous_dir, "ctd", ch)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(str(ctd_onnx), opts,
                                       providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(str(kiuyha_onnx))
    hayai_inp = ag.make_inpainter(args.hayai_onnx, ag.HayaiNoStretchWrapper)
    lama_inp = make_lama_inpainter(args.lama_winner_onnx)
    cl.INPAINT_CROP_PADDING = 48

    # ---- slices + fixed boxes/masks
    slices = []
    layout_note = ""
    if ch == "wudang":
        recs = load_wudang(slices_dir)
        names = sorted(recs)
        if args.max_slices:
            names = names[:args.max_slices]
        wdir = slices_dir / "wudang"
        for name in names:
            img = cv2.imread(str(wdir / "slices" / name))
            comp = cv2.imread(str(wdir / "masks" / name), cv2.IMREAD_GRAYSCALE)
            if img is None or comp is None:
                continue
            comp = ((comp > 0).astype(np.uint8)) * 255
            slices.append((name, img, comp, ag.boxes_from_rec(recs[name], comp)))
    elif ch == "ch124":
        cdir = slices_dir / "ch124"
        raw = (cdir / "slices46.txt").read_text().replace(",", " ").split()
        names = [n if n.endswith(".png") else n + ".png" for n in raw]
        if args.max_slices:
            names = names[:args.max_slices]
        for name in names:
            img = cv2.imread(str(cdir / "slices" / name))
            if img is None:
                continue
            det_boxes = detector.detect(img)
            comp = np.zeros(img.shape[:2], np.uint8)
            boxes = []
            for b in det_boxes:
                try:
                    (fx1, fy1, fx2, fy2), grown, seed = cm.letter_mask(
                        img, (int(b.x1), int(b.y1), int(b.x2), int(b.y2)),
                        with_letters=True)
                except TypeError:
                    (fx1, fy1, fx2, fy2), grown, seed = cm.letter_mask(
                        img, (int(b.x1), int(b.y1), int(b.x2), int(b.y2)))
                grown = ((grown > 0).astype(np.uint8)) * 255
                nb = BubbleBox(fx1, fy1, fx2, fy2, float(getattr(b, "confidence", 0.9)),
                               mask=grown, mask_source="ctd-ch124",
                               safe_to_inpaint=True)
                boxes.append(nb)
                comp[fy1:fy2, fx1:fx2] = np.maximum(comp[fy1:fy2, fx1:fx2], grown)
            slices.append((name, img, comp, boxes))
    else:
        slices, layout_note = load_villainous(args.villainous_dir, BubbleBox)
        if args.max_slices:
            slices = slices[:args.max_slices]
    print(f"chapter={ch} slices={len(slices)} kiuyha={kiuyha_onnx.name}({k_note}) "
          f"ctd={ctd_onnx.name}({c_note}) layout={layout_note}", flush=True)

    per_box, comp_rows, cand_rows, slice_rows = [], [], [], []
    wall = {"hayai": 0.0, "lama_ref": 0.0, "hunt": 0.0,
            "a1": 0.0, "a2": 0.0, "a3": 0.0}
    eye_jobs = []
    missed_gt = []
    manhwa_box_deltas = []

    for name, img, comp, boxes in slices:
        t0 = time.perf_counter()
        clean_h, _ = ag.run_clean(hayai_inp, detector, img, boxes)
        t_h = time.perf_counter() - t0
        t0 = time.perf_counter()
        clean_l, _ = ag.run_clean(lama_inp, detector, img, boxes)
        t_l = time.perf_counter() - t0
        wall["hayai"] += t_h; wall["lama_ref"] += t_l

        # ---- crop-ROI hunt per box
        t0 = time.perf_counter()
        hunts = {}
        for bi, b in enumerate(boxes):
            if not (b.safe_to_inpaint and not b.deferred_reason):
                continue
            grown = box_mask_full(comp, b)
            if grown.sum() < 50:
                continue
            hunts[bi] = (grown, hunt_box(cm, detector, clean_h, b, grown))
        t_hunt = time.perf_counter() - t0
        wall["hunt"] += t_hunt

        # ---- build arms for flagged boxes
        flagged = {bi: v for bi, v in hunts.items()
                   if v[1]["kiuyha_confirm"] and v[1]["kept"]}
        a1_boxes, a2_boxes, a3_boxes = [], [], []
        region_old = np.zeros(comp.shape, bool)
        region_new = np.zeros(comp.shape, bool)
        new_masks = {}
        for bi, (grown, hunt) in flagged.items():
            b = boxes[bi]
            kept_m = kept_mask_full(hunt, comp.shape)
            new_mask = grown | dilate_bool(kept_m, REMASK_DILATE)
            new_masks[bi] = new_mask
            region_old |= grown
            region_new |= new_mask
            a1_boxes.append(b)
            a3_boxes.append(b)
            ys, xs = np.where(new_mask)
            nx1, ny1 = max(0, xs.min() - 4), max(0, ys.min() - 4)
            nx2, ny2 = min(comp.shape[1], xs.max() + 5), min(comp.shape[0], ys.max() + 5)
            a2_boxes.append(BubbleBox(
                nx1, ny1, nx2, ny2, float(getattr(b, "confidence", 0.9)),
                mask=(new_mask[ny1:ny2, nx1:nx2].astype(np.uint8)) * 255,
                mask_source="remask-r4", safe_to_inpaint=True))
        clean_a1, t_a1 = reclean_composite(hayai_inp, detector, img, clean_h,
                                           a1_boxes, region_old)
        clean_a2, t_a2 = reclean_composite(hayai_inp, detector, img, clean_h,
                                           a2_boxes, region_new)
        clean_a3, t_a3 = reclean_composite(lama_inp, detector, img, clean_h,
                                           a3_boxes, region_old)
        wall["a1"] += t_a1; wall["a2"] += t_a2; wall["a3"] += t_a3
        arm_cleans = {"A0": clean_h, "A1": clean_a1, "A2": clean_a2, "A3": clean_a3}

        # ---- per-box metrics
        comp_eval = comp.copy()
        for bi, nm in new_masks.items():
            comp_eval = np.maximum(comp_eval, (nm.astype(np.uint8)) * 255)
        n_flag_slice = 0
        for bi, b in enumerate(boxes):
            if bi not in hunts:
                continue
            grown, hunt = hunts[bi]
            is_flag = bi in flagged
            n_flag_slice += int(is_flag)
            eval_mask = new_masks.get(bi, grown)
            eval_u8 = (eval_mask.astype(np.uint8)) * 255
            old_u8 = (grown.astype(np.uint8)) * 255
            m_old = ag.slice_metrics(img, clean_h, old_u8)
            gv3 = ghost_v3(img, clean_h, grown)
            gt_ghost = bool(m_old["ghost_pct"] >= GT_GHOST_PCT
                            or (gv3 and gv3["ghost_risk"]))
            arms_m = {}
            for arm, cl_img in arm_cleans.items():
                if arm == "A0" or is_flag:
                    arms_m[arm] = ag.slice_metrics(img, cl_img, eval_u8)
                else:
                    arms_m[arm] = arms_m["A0"]
            gt_eval = bool(arms_m["A0"]["ghost_pct"] >= GT_GHOST_PCT
                           or (gv3 and gv3["ghost_risk"]))
            mb_l = ag.slice_metrics(img, clean_l, old_u8)
            manhwa_box_deltas.append({
                "slice": name, "box_idx": bi,
                "d_ghost_lama_minus_hayai": round(mb_l["ghost_pct"] - m_old["ghost_pct"], 2),
                "d_fringe_lama_minus_hayai": round(mb_l["fringe_pct"] - m_old["fringe_pct"], 2),
            })
            raw_textlike = [c for c in hunt["comps"]
                            if c["text_like"] and c["outside"] and c["local"]]
            filt_textlike = [c for c in raw_textlike if c["edge_keep"]]
            d_a2_a0 = round(arms_m["A2"]["ghost_pct"] - arms_m["A0"]["ghost_pct"], 2)
            d_a2_a1 = round(arms_m["A2"]["ghost_pct"] - arms_m["A1"]["ghost_pct"], 2)
            d_fr = round(arms_m["A2"]["fringe_pct"] - arms_m["A0"]["fringe_pct"], 2)
            helped_b = bool(is_flag and d_a2_a0 < HELPED_D)
            hurt_b = bool(is_flag and d_a2_a0 > HURT_D)
            is_flip = bool(is_flag and ((arms_m["A0"]["ghost_pct"] >= GT_GHOST_PCT)
                                        != (arms_m["A2"]["ghost_pct"] >= GT_GHOST_PCT)))
            flipped = bool(helped_b or hurt_b or is_flip)
            growth = int(eval_mask.sum() - grown.sum()) if is_flag else 0
            # ---- hard-case mine fields (round-3 schema + round-4 additions)
            gt_strict = bool(m_old["ghost_pct"] >= 25.0
                             or (gv3 and gv3["ghost_risk"]
                                 and m_old["ghost_pct"] >= GT_GHOST_PCT))
            best_comp = (hunt["kept"][0] if hunt["kept"]
                         else (raw_textlike[0] if raw_textlike
                               else (hunt["comps"][0] if hunt["comps"] else None)))
            centroid_in_mask = False
            if best_comp is not None:
                dil = dilate_bool(grown, 3)
                ccy = int(round((best_comp["y1"] + best_comp["y2"]) / 2))
                ccx = int(round((best_comp["x1"] + best_comp["x2"]) / 2))
                if 0 <= ccy < dil.shape[0] and 0 <= ccx < dil.shape[1]:
                    centroid_in_mask = bool(dil[ccy, ccx])
            edge_rejected = [c for c in raw_textlike if not c["edge_keep"]]
            rule_counts = {}
            for c in edge_rejected:
                rule_counts[c["edge_rule"]] = rule_counts.get(c["edge_rule"], 0) + 1
            bubble_edge_reasons = ";".join(
                f"{k}:{v}" for k, v in sorted(rule_counts.items()))
            added_mask = eval_mask & ~grown
            if not is_flag and raw_textlike:
                cx1c, cy1c, cx2c, cy2c = hunt["crop"]
                raw_m = np.zeros(comp.shape, bool)
                for c in raw_textlike:
                    raw_m[cy1c:cy2c, cx1c:cx2c] |= hunt["lab"] == c["_lab"]
                added_mask = dilate_bool(raw_m, REMASK_DILATE) & ~grown
            ov_frac, ov_iou, ghost_ink_px = gt_overlap(img, clean_h, eval_mask, added_mask)
            case_type = case_type_of(is_flag, gt_ghost, helped_b, hurt_b, is_flip)
            row = {
                "slice": name, "box_idx": bi,
                "x1": int(b.x1), "y1": int(b.y1), "x2": int(b.x2), "y2": int(b.y2),
                "ink_px_eval": arms_m["A0"]["ink_px"],
                "ghost_oldmask_A0": m_old["ghost_pct"],
                "gt_ghost": int(gt_ghost), "gt_eval": int(gt_eval),
                "gv3_risk": int(bool(gv3 and gv3["ghost_risk"])),
                "kiuyha_confirm": int(hunt["kiuyha_confirm"]),
                "best_det_iou": hunt["best_det_iou"],
                "n_comps": len(hunt["comps"]),
                "n_raw_textlike_out": len(raw_textlike),
                "n_filt_textlike_out": len(filt_textlike),
                "n_kept": len(hunt["kept"]),
                "n_edge_rejected": sum(1 for c in raw_textlike if not c["edge_keep"]),
                "def_ctd_raw": int(bool(raw_textlike)),
                "def_ctd_filt": int(bool(filt_textlike)),
                "def_hunt_raw": int(bool(hunt["kiuyha_confirm"] and raw_textlike)),
                "flagged": int(is_flag),
                "mask_growth_px": growth,
                "mask_growth_ratio": round(growth / max(int(grown.sum()), 1), 3),
                "ghost_A0": arms_m["A0"]["ghost_pct"], "fringe_A0": arms_m["A0"]["fringe_pct"],
                "residpx_A0": round(arms_m["A0"]["ghost_pct"] * arms_m["A0"]["ink_px"] / 100.0, 1),
                "ghost_A1": arms_m["A1"]["ghost_pct"], "fringe_A1": arms_m["A1"]["fringe_pct"],
                "residpx_A1": round(arms_m["A1"]["ghost_pct"] * arms_m["A1"]["ink_px"] / 100.0, 1),
                "ghost_A2": arms_m["A2"]["ghost_pct"], "fringe_A2": arms_m["A2"]["fringe_pct"],
                "residpx_A2": round(arms_m["A2"]["ghost_pct"] * arms_m["A2"]["ink_px"] / 100.0, 1),
                "ghost_A3": arms_m["A3"]["ghost_pct"], "fringe_A3": arms_m["A3"]["fringe_pct"],
                "residpx_A3": round(arms_m["A3"]["ghost_pct"] * arms_m["A3"]["ink_px"] / 100.0, 1),
                "d_ghost_A2_A0": d_a2_a0, "d_ghost_A2_A1": d_a2_a1,
                "d_fringe_A2_A0": d_fr,
                "helped": int(helped_b),
                "hurt": int(hurt_b),
                "flipped": int(flipped),
                "case_type": case_type,
                "gt_overlap_frac": ov_frac, "gt_overlap_iou": ov_iou,
                "ghost_ink_px": ghost_ink_px,
                "bubble_edge_filtered": int(bool(edge_rejected)),
                "bubble_edge_reasons": bubble_edge_reasons,
            }
            per_box.append(row)
            for c in hunt["comps"]:
                comp_rows.append({"slice": name, "box_idx": bi,
                                  **{k: v for k, v in c.items() if not k.startswith("_")}})
            if is_flag or gt_ghost:
                # hard-case mine entry (round-3 schema + round-4 additions)
                try:
                    still = bool(cm.still_reads(clean_h,
                                                (int(b.x1), int(b.y1), int(b.x2), int(b.y2))))
                except Exception:
                    still = ""
                fn = f"eye/flag_{Path(name).stem}_b{bi:03d}.jpg"
                title = (f"{name} box{bi} {case_type} gt={int(gt_ghost)} "
                         f"gA0={row['ghost_A0']} gA2={row['ghost_A2']} d={d_a2_a0} "
                         f"kept={len(hunt['kept'])} growth={growth}px ov={ov_frac}")
                eye_img = draw_eye(img, clean_h, clean_a2, hunt, b, grown,
                                   eval_mask, title)
                eye_jobs.append((0 if flipped else (1 if is_flag else 2), fn, eye_img))
                mine = {
                    # round-3 field names (kept verbatim)
                    "slice": name, "box_idx": bi,
                    "class_heuristic": classify(gt_ghost, centroid_in_mask),
                    "advisor_candidate": int(is_flag),
                    "cand_leftover": int(bool(hunt["kiuyha_confirm"] and raw_textlike)),
                    "gt_ghost": int(gt_ghost), "gt_strict": int(gt_strict),
                    "ghost_hayai": m_old["ghost_pct"],
                    "fringe_hayai": m_old["fringe_pct"],
                    "gv3_risk": row["gv3_risk"],
                    "n_post_dets": sum(1 for d in hunt["dets"] if d["match"]),
                    "best_det_iou": hunt["best_det_iou"],
                    "n_textlike": len(raw_textlike),
                    "best_comp_score": best_comp["score"] if best_comp else 0.0,
                    "best_comp_area": best_comp["area"] if best_comp else 0,
                    "centroid_in_mask": int(centroid_in_mask),
                    "still_reads": still,
                    "eye_file": fn, "audit_label": "", "audit_note": "",
                    "_dets": hunt["dets"],
                    "_comps": [{k: v for k, v in c.items() if not k.startswith("_")}
                               for c in hunt["comps"][:8]],
                    # round-4 additions
                    "chapter": ch, "case_type": case_type,
                    "x1": int(b.x1), "y1": int(b.y1), "x2": int(b.x2), "y2": int(b.y2),
                    "gt_overlap_frac": ov_frac, "gt_overlap_iou": ov_iou,
                    "ghost_ink_px": ghost_ink_px,
                    "ghost_A0": row["ghost_A0"], "fringe_A0": row["fringe_A0"],
                    "ghost_A1": row["ghost_A1"], "fringe_A1": row["fringe_A1"],
                    "ghost_A2": row["ghost_A2"], "fringe_A2": row["fringe_A2"],
                    "ghost_A3": row["ghost_A3"], "fringe_A3": row["fringe_A3"],
                    "d_ghost_A2_A0": d_a2_a0, "d_ghost_A2_A1": d_a2_a1,
                    "helped": int(helped_b), "hurt": int(hurt_b),
                    "is_flip": int(is_flip),
                    "mask_growth_px": growth,
                    "mask_growth_ratio": row["mask_growth_ratio"],
                    "bubble_edge_filtered": int(bool(edge_rejected)),
                    "bubble_edge_reasons": bubble_edge_reasons,
                    "n_kept": len(hunt["kept"]),
                    "kiuyha_confirm": int(hunt["kiuyha_confirm"]),
                    "gt_eval": int(gt_eval),
                }
                if is_flag:
                    cand_rows.append(mine)
                else:
                    missed_gt.append(mine)

        # ---- slice metrics per arm (eval comp + legacy comp for A0/L)
        sm_eval = {arm: ag.slice_metrics(img, cl_img, comp_eval)
                   for arm, cl_img in arm_cleans.items()}
        sm_h_legacy = ag.slice_metrics(img, clean_h, comp)
        sm_l_legacy = ag.slice_metrics(img, clean_l, comp)
        base = {"slice": name, "n_boxes": len(hunts), "n_flagged": n_flag_slice,
                "t_hunt": round(t_hunt, 2), "t_hayai": round(t_h, 2),
                "t_lama": round(t_l, 2)}
        for arm in ("A0", "A1", "A2", "A3"):
            slice_rows.append({**base, "arm": arm, **sm_eval[arm]})
        slice_rows.append({**base, "arm": "LAMA_FULL", **sm_l_legacy})
        print(f"{name}: A0 ghost(eval)={sm_eval['A0']['ghost_pct']} "
              f"A2={sm_eval['A2']['ghost_pct']} flagged={n_flag_slice}/{len(hunts)} "
              f"hunt={t_hunt:.1f}s hayai={t_h:.1f}s", flush=True)

    # ---- eye files: EVERY flagged + flipped (cap only as safety)
    eye_jobs.sort(key=lambda j: j[0])
    eye_files = []
    for _, fn, im in eye_jobs[:args.eye_max]:
        cv2.imwrite(str(out / fn), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        eye_files.append(fn)
    eye_set = set(eye_files)
    for c in cand_rows + missed_gt:
        if c["eye_file"] not in eye_set:
            c["eye_file"] = ""

    # ---- aggregates
    n_boxes = len(per_box)
    flagged_rows = [r for r in per_box if r["flagged"]]
    n_flag = len(flagged_rows)
    n_gt = sum(r["gt_ghost"] for r in per_box)
    n_gt_eval = sum(r["gt_eval"] for r in per_box)

    def defn_stats(key, gt_key="gt_ghost"):
        nc = sum(r[key] for r in per_box)
        na = sum(1 for r in per_box if r[key] and r[gt_key])
        ng = sum(r[gt_key] for r in per_box)
        pp, rr = precision_recall(nc, na, ng)
        return {"candidates": nc, "A": na, "precision": pp, "recall": rr,
                "escalation_rate": round(nc / n_boxes, 4) if n_boxes else 0.0}

    def arm_agg(arm):
        rs = [r for r in slice_rows if r.get("arm") == arm]
        ink = sum(float(r["ink_px"]) for r in rs) or 1.0
        return {
            "slices": len(rs),
            "ghost_pct_inkw": round(sum(float(r["ghost_pct"]) * float(r["ink_px"]) for r in rs) / ink, 2),
            "fringe_pct_inkw": round(sum(float(r["fringe_pct"]) * float(r["ink_px"]) for r in rs) / ink, 2),
            "resid_mean_inkw": round(sum(float(r["resid_mean"]) * float(r["ink_px"]) for r in rs) / ink, 3),
            "residue_px_total": round(sum(float(r["ghost_pct"]) * float(r["ink_px"]) / 100.0 for r in rs), 1),
        }

    arms = {arm: arm_agg(arm) for arm in ("A0", "A1", "A2", "A3", "LAMA_FULL")}
    boot_a2_a0 = bootstrap_ci([r["d_ghost_A2_A0"] for r in flagged_rows])
    boot_a2_a1 = bootstrap_ci([r["d_ghost_A2_A1"] for r in flagged_rows])
    boot_a1_a0 = bootstrap_ci([round(r["ghost_A1"] - r["ghost_A0"], 2) for r in flagged_rows])
    boot_a3_a0 = bootstrap_ci([round(r["ghost_A3"] - r["ghost_A0"], 2) for r in flagged_rows])
    helped = sum(r["helped"] for r in flagged_rows)
    hurt = sum(r["hurt"] for r in flagged_rows)
    d_fringe_mean = (round(float(np.mean([r["d_fringe_A2_A0"] for r in flagged_rows])), 3)
                     if flagged_rows else None)
    escalation = round(n_flag / n_boxes, 4) if n_boxes else 0.0
    hunt_ovh = round(100.0 * wall["hunt"] / max(wall["hayai"], 1e-9), 2)
    total_ovh = round(100.0 * (wall["hunt"] + wall["a2"]) / max(wall["hayai"], 1e-9), 2)
    prec_gt, rec_gt = precision_recall(n_flag,
                                       sum(1 for r in flagged_rows if r["gt_ghost"]), n_gt)
    gate = gate_eval(prec_gt, escalation, total_ovh, boot_a2_a0, boot_a2_a1,
                     helped, hurt, d_fringe_mean)

    def paired_box_stats(arm):
        if not flagged_rows:
            return {"n": 0}
        dg = [round(r[f"ghost_{arm}"] - r["ghost_A0"], 2) for r in flagged_rows]
        return {"n": len(dg), "mean_d_ghost": round(float(np.mean(dg)), 3),
                "helped": sum(1 for d in dg if d < HELPED_D),
                "hurt": sum(1 for d in dg if d > HURT_D),
                "mean_d_fringe": round(float(np.mean(
                    [r[f"fringe_{arm}"] - r["fringe_A0"] for r in flagged_rows])), 3),
                "mean_d_residpx": round(float(np.mean(
                    [r[f"residpx_{arm}"] - r["residpx_A0"] for r in flagged_rows])), 1)}

    manhwa = None
    if ch in ("ch124", "villainous"):
        dg = [d["d_ghost_lama_minus_hayai"] for d in manhwa_box_deltas]
        manhwa = {
            "hayai": arms["A0"], "lama_winner": arms["LAMA_FULL"],
            "note": "A0 slice agg uses comp_eval; LAMA_FULL uses legacy comp. "
                    "Per-box paired deltas below use old mask for both.",
            "per_box_paired": {
                "n": len(dg),
                "mean_d_ghost_lama_minus_hayai": round(float(np.mean(dg)), 3) if dg else None,
                "mean_d_fringe_lama_minus_hayai": round(float(np.mean(
                    [d["d_fringe_lama_minus_hayai"] for d in manhwa_box_deltas])), 3) if dg else None,
                "lama_better_boxes": sum(1 for d in dg if d < HELPED_D),
                "hayai_better_boxes": sum(1 for d in dg if d > HURT_D),
            },
            "wall_sec": {"hayai": round(wall["hayai"], 1), "lama": round(wall["lama_ref"], 1),
                         "lama_over_hayai": round(wall["lama_ref"] / max(wall["hayai"], 1e-9), 3)},
        }

    summary = {
        "experiment": "round4 crop-ROI hunt + remask paired arms A0-A3",
        "chapter": ch, "status": "DONE",
        "models": {"kiuyha": f"{kiuyha_onnx.name} ({k_note})",
                   "ctd": f"{ctd_onnx.name} ({c_note})",
                   "villainous_layout": layout_note},
        "counts": {"slices": len(slices), "boxes": n_boxes, "flagged": n_flag,
                   "gt_ghost_boxes": n_gt, "gt_eval_boxes": n_gt_eval,
                   "missed_gt": len(missed_gt), "helped": helped, "hurt": hurt},
        "mine_counts": {ct: sum(1 for c in cand_rows + missed_gt
                                if c["case_type"] == ct)
                        for ct in ("flagged_true", "flagged_false", "remask_helped",
                                   "remask_hurt", "missed_gt", "flip")},
        "mine_schema": "round3 hard_cases {candidates, missed_gt_ghost} + "
                       "case_type/gt_overlap/arm outcomes/mask_growth/"
                       "bubble_edge_filtered; eye_audit.csv round3 cols + additions",
        "hunt_definitions_gt": {
            "ctd_raw_outside": defn_stats("def_ctd_raw"),
            "ctd_filt_outside": defn_stats("def_ctd_filt"),
            "hunt_raw_kiuyha_and_raw": defn_stats("def_hunt_raw"),
            "hunt_filt_PRIMARY": defn_stats("flagged"),
        },
        "hunt_definitions_gt_eval": {
            "ctd_raw_outside": defn_stats("def_ctd_raw", "gt_eval"),
            "ctd_filt_outside": defn_stats("def_ctd_filt", "gt_eval"),
            "hunt_filt_PRIMARY": defn_stats("flagged", "gt_eval"),
        },
        "edge_filter_effect": {
            "raw_textlike_outside_comps": sum(r["n_raw_textlike_out"] for r in per_box),
            "edge_rejected_comps": sum(r["n_edge_rejected"] for r in per_box),
            "round3_reference": {"ctd_only_eye_precision": 0.11,
                                 "advisor_eye_precision": 0.91},
        },
        "precision_gt": prec_gt, "recall_gt": rec_gt,
        "escalation_rate": escalation,
        "arms_slice_eval": arms,
        "paired_flagged_boxes": {arm: paired_box_stats(arm) for arm in ("A1", "A2", "A3")},
        "bootstrap": {"A2_minus_A0_ghost": boot_a2_a0, "A2_minus_A1_ghost": boot_a2_a1,
                      "A1_minus_A0_ghost": boot_a1_a0, "A3_minus_A0_ghost": boot_a3_a0},
        "mask_growth": {
            "mean_px": round(float(np.mean([r["mask_growth_px"] for r in flagged_rows])), 1) if flagged_rows else 0,
            "max_px": max([r["mask_growth_px"] for r in flagged_rows], default=0),
            "mean_ratio": round(float(np.mean([r["mask_growth_ratio"] for r in flagged_rows])), 3) if flagged_rows else 0,
            "swelling_gt3x": sum(1 for r in flagged_rows if r["mask_growth_ratio"] > 3.0),
        },
        "wall_sec": {k: round(v, 1) for k, v in wall.items()},
        "wall_overhead_pct": {"hunt_only": hunt_ovh, "hunt_plus_A2": total_ovh},
        "gate": gate,
        "manhwa_profile": manhwa,
        "eye_files": eye_files,
        "eye_coverage": {"flagged": n_flag, "eye_written": len(eye_files),
                         "eye_cap": args.eye_max},
        "params": {"crop_pad": CROP_PAD, "prob_thr": PROB_THR, "comp_thr": COMP_THR,
                   "outside_frac_min": OUTSIDE_FRAC_MIN,
                   "grown_tol_dilate": GROWN_TOL_DILATE,
                   "remask_dilate": REMASK_DILATE,
                   "edge_rules": {"R1": [EDGE_ELONG_R1, EDGE_SOL_R1],
                                  "R2": [EDGE_BAND_R2, EDGE_ELONG_R2],
                                  "R3": EDGE_SOL_R3, "R4": EDGE_ELONG_R4},
                   "gt_ghost_pct": GT_GHOST_PCT, "bootstrap_n": BOOT_N},
    }

    box_fields = ["slice", "box_idx", "x1", "y1", "x2", "y2", "ink_px_eval",
                  "ghost_oldmask_A0", "gt_ghost", "gt_eval", "gv3_risk",
                  "kiuyha_confirm", "best_det_iou", "n_comps", "n_raw_textlike_out",
                  "n_filt_textlike_out", "n_kept", "n_edge_rejected",
                  "def_ctd_raw", "def_ctd_filt", "def_hunt_raw", "flagged",
                  "mask_growth_px", "mask_growth_ratio",
                  "ghost_A0", "fringe_A0", "residpx_A0",
                  "ghost_A1", "fringe_A1", "residpx_A1",
                  "ghost_A2", "fringe_A2", "residpx_A2",
                  "ghost_A3", "fringe_A3", "residpx_A3",
                  "d_ghost_A2_A0", "d_ghost_A2_A1", "d_fringe_A2_A0",
                  "helped", "hurt", "flipped", "case_type",
                  "gt_overlap_frac", "gt_overlap_iou", "ghost_ink_px",
                  "bubble_edge_filtered", "bubble_edge_reasons"]
    with open(out / "per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=box_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(per_box)
    comp_fields = ["slice", "box_idx", "x1", "y1", "x2", "y2", "area", "w", "h",
                   "stroke_w", "mean_prob", "score", "text_like", "outside_frac",
                   "outside", "elongation", "solidity", "border_band_frac",
                   "crop_border_touch", "edge_keep", "edge_rule", "local", "kept"]
    with open(out / "components.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=comp_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(comp_rows)
    cand_fields = ["chapter", "slice", "box_idx", "case_type", "x1", "y1", "x2", "y2",
                   "class_heuristic", "advisor_candidate", "cand_leftover",
                   "gt_ghost", "gt_strict", "gt_eval", "ghost_hayai", "fringe_hayai",
                   "gv3_risk", "n_post_dets", "best_det_iou", "n_textlike",
                   "best_comp_score", "best_comp_area", "centroid_in_mask",
                   "still_reads", "gt_overlap_frac", "gt_overlap_iou", "ghost_ink_px",
                   "ghost_A0", "fringe_A0", "ghost_A1", "fringe_A1",
                   "ghost_A2", "fringe_A2", "ghost_A3", "fringe_A3",
                   "d_ghost_A2_A0", "d_ghost_A2_A1", "helped", "hurt", "is_flip",
                   "n_kept", "kiuyha_confirm", "mask_growth_px", "mask_growth_ratio",
                   "bubble_edge_filtered", "bubble_edge_reasons",
                   "eye_file", "audit_label", "audit_note"]
    with open(out / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cand_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(cand_rows + missed_gt)
    # eye-audit sheet: round-3 columns verbatim + round-4 additions;
    # audit_label/audit_note blank for the coordinator's eye audit.
    audit_fields = ["chapter", "slice", "box_idx", "class_heuristic",
                    "advisor_candidate", "gt_ghost", "ghost_hayai", "eye_file",
                    "audit_label", "audit_note",
                    "case_type", "gt_overlap_frac", "ghost_A0", "ghost_A2",
                    "mask_growth_px", "bubble_edge_filtered"]
    with open(out / "eye_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=audit_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(cand_rows + missed_gt)
    slice_fields = ["slice", "arm", "n_boxes", "n_flagged", "t_hunt", "t_hayai",
                    "t_lama", "mask_px", "ink_px", "ghost_pct", "resid_mean",
                    "fringe_pct", "grad_ratio", "art_grad_ratio", "fill_dev", "seam_out"]
    with open(out / "per_slice.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=slice_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(slice_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    # hard-case mine, round-3 top-level schema {candidates, missed_gt_ghost}
    (out / "hard_cases.json").write_text(json.dumps({
        "candidates": cand_rows,
        "missed_gt_ghost": missed_gt,
    }, indent=1, default=str))
    print("CELL DONE", json.dumps({"counts": summary["counts"],
                                   "precision_gt": prec_gt, "recall_gt": rec_gt,
                                   "escalation": escalation,
                                   "wall_overhead": summary["wall_overhead_pct"],
                                   "gate": {k: gate[k] for k in
                                            ("escalation_pass", "wall_pass",
                                             "a2_beats_a0", "a2_beats_a1",
                                             "hurt_le_helped", "fringe_pass")}}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
