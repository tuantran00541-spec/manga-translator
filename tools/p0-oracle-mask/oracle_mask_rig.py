#!/usr/bin/env python3
"""P0 oracle-mask diagnosis for LaMa ghost-glow (advisor session 7, sec. B).

Decisive experiment: is LaMa's ghost-glow a COVERAGE disease (the CTD
mask does not cover the glow halo, so LaMa is never allowed to repair
it) or a PRIOR disease (the mask covers the halo but LaMa regenerates
a low-frequency ghost inside the mask)?

Per glow case (one box on one slice), LaMa winner
(lama-winner-a125-opset18.onnx) cleans the ORIGINAL slice single-pass
under four masks, production geometry (app Inpainter.inpaint with
force_lama, INPAINT_CROP_PADDING=48, box expanded to mask bbox+4 --
the round-4 arm semantics; build_mask growth inside inpaint() is
common to every arm):

  (i)   M1  = CTD mask as packaged / supplied (ctd_mask_path, else
              packaged comp mask restricted to the box, else CTD
              letter_mask grown mask)
  (ii)  M2a = dilate(M1, 8px);  M2b = dilate(M1, 16px)
  (iii) M3  = oracle mask (oracle_mask_path) when supplied, else a
              declared SILVER-oracle: CTD low-threshold (prob>=0.15)
              components touching dilate(M1,16), union M1, closing
              5px, dilate 3px, clipped to box+24px (fallback when no
              CTD session: ink-deviation components near M1, same
              closing/dilation). oracle_source is recorded per case.

No leftover re-clean loop: the leftover pass re-detects with
Kiuyha+CTD and would confound the mask effect being measured.

Measurement (paired, fixed eval mask E = M1 union M3 for every arm,
so halo ghost counts against arm (i)):
  - ghost_pct / fringe_pct / resid_mean via slice_metrics (vendored
    verbatim from train/hayai-bulk/app_gates.py) on E, plus ghost on
    M1 for round-3/4 continuity
  - ghost_v3 (etc / tcorr / residual / ghost_risk, copied verbatim
    from tools/harness-exp4/remask_hunt_rig.py) on E
  - residual localization: e = |clean_ref - out| when a clean plate
    is supplied (clean_ref_path), else ink-residual vs original
    (e = dev_c on pixels with dev_o > 25, bg = ring median around E,
    ghost_v3 geometry). L1 energy fractions in mask(i) vs annulus
    0-16px outside mask(i) vs farther, inside box+32px. Computed for
    arm (i) and arm (iii) outputs.
  - paired bootstrap 95% CI (2000 resamples, seed 42) for
    ghost(iii)-ghost(i), ghost(ii8)-ghost(i), ghost(ii16)-ghost(i);
    helped d < -0.5, hurt d > +0.5 ghost_pct points (round-4 def.)
  - screentone stratum: delta ghost_pct, delta ghost_v3 residual,
    delta art_grad_ratio for (iii)-(i); declared gate |d gv3| <= 0.3
  - eye sheets: 4-panel ORIG | out(i) | out(iii) | residual map
    (M1 contour green, M3 contour red) for decisive cases

Pre-registered verdict (glow stratum; constants below):
  COVERAGE evidence: bootstrap CI of ghost(iii)-ghost(i) entirely
    below 0 AND ink-weighted relative ghost delta <= -30%, OR
    >= 50% of arm-(i) residual energy in the 0-16px annulus
    outside mask(i).
  PRIOR evidence: mean ghost_v3 residual under (iii) > +0.6 (the
    advisor's Wudang-delta scale) AND >= 50% of arm-(iii) residual
    energy inside mask(i).
  verdict = COVERAGE / PRIOR / MIXED (both fire) / INCONCLUSIVE
  (neither fires, or < 3 usable glow cases). Smoke runs compute the
  same numbers but are flagged smoke_only / decisive=false.

Inputs:
  --cases cases.json   [{id, series, slice, box, stratum,
                         data_source, ctd_mask_path?,
                         oracle_mask_path?, clean_ref_path?,
                         slice_path?}]  (box: [x1,y1,x2,y2] or
                         {x1,y1,x2,y2}; paths relative to --data-root,
                         the cases file dir, or absolute; mask PNGs
                         may be full-slice or box-crop sized)
  --smoke-wudang       build smoke cases from the Wudang package
                         (slices matching 001_46 / 001_60 / 001_93,
                         fallback first 3 slices, recorded)
  --data-root          slices package root (hayai-eval-slices-v1
                         layout: <series>/slices, <series>/masks,
                         <series>/boxes.jsonl, models/ctd_*.onnx)

Outputs (--out): summary.json, SUMMARY.md, per_case.csv,
cases_resolved.json, eye/*.jpg.

Self-test (no assets): python oracle_mask_rig.py --selftest
"""
import argparse, csv, json, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# ---- pre-registered constants -------------------------------------------
BOOT_N, BOOT_SEED = 2000, 42
HELPED_D, HURT_D = -0.5, 0.5          # ghost_pct points, round-4 def.
COV_REL_DROP = 0.30                   # relative ghost drop (iii) vs (i)
COV_ANNULUS_FRAC = 0.50               # residual energy in 0-16px annulus
PRIOR_GV3_RESID = 0.6                 # advisor Wudang-delta threshold
PRIOR_IN_FRAC = 0.50                  # residual energy inside mask(i)
SCREEN_GATE = 0.3                     # |d ghost_v3 residual| screentone
ANNULUS_PX = 16
REGION_PAD = 32                       # residual region = box + 32px
SILVER_PROB_THR = 0.15
SILVER_TOUCH_DILATE = 16
SILVER_CLOSE_PX = 5
SILVER_DILATE_PX = 3
SILVER_CLIP_PAD = 24
INK_DEV_THR = 25.0                    # dev_o gate for ink-residual map
MIN_GLOW_CASES = 3
LAMA_MD5_EXPECTED = "f6066a53e9907c2a4b2284ac71b69cde"


# --------------------------------------------------------------------------
# Pure logic (numpy only; exercised by --selftest without assets)
# --------------------------------------------------------------------------

def bootstrap_ci(deltas, n=BOOT_N, seed=BOOT_SEED):
    """Percentile bootstrap CI of the mean paired delta (round-4 verbatim)."""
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


def parse_box(box):
    """Accept [x1,y1,x2,y2] or {x1,y1,x2,y2}; return int tuple."""
    if isinstance(box, dict):
        vals = [box["x1"], box["y1"], box["x2"], box["y2"]]
    else:
        vals = list(box)
    if len(vals) != 4:
        raise ValueError(f"box must have 4 coords, got {box!r}")
    x1, y1, x2, y2 = (int(round(float(v))) for v in vals)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"degenerate box {box!r}")
    return x1, y1, x2, y2


def energy_fractions(e, zone_in, zone_ann, zone_far):
    """L1 residual-energy fractions across three disjoint zones."""
    ein = float(e[zone_in].sum()) if zone_in.any() else 0.0
    eann = float(e[zone_ann].sum()) if zone_ann.any() else 0.0
    efar = float(e[zone_far].sum()) if zone_far.any() else 0.0
    tot = ein + eann + efar
    if tot <= 0:
        return {"frac_in": None, "frac_annulus": None, "frac_far": None,
                "energy_total": 0.0}
    return {"frac_in": round(ein / tot, 4),
            "frac_annulus": round(eann / tot, 4),
            "frac_far": round(efar / tot, 4),
            "energy_total": round(tot, 1)}


def relative_delta(mean_new, mean_base):
    if mean_base is None or mean_new is None or mean_base <= 0:
        return None
    return round((mean_new - mean_base) / mean_base, 4)


def verdict_eval(boot_iii_i, rel_delta, annulus_frac_i, gv3_resid_iii,
                 in_frac_iii, n_glow):
    """Pre-registered COVERAGE / PRIOR / MIXED / INCONCLUSIVE verdict."""
    ci_below_zero = bool(boot_iii_i and boot_iii_i.get("ci_hi") is not None
                         and boot_iii_i["ci_hi"] < 0)
    rel_drop = bool(rel_delta is not None and rel_delta <= -COV_REL_DROP)
    annulus_hit = bool(annulus_frac_i is not None
                       and annulus_frac_i >= COV_ANNULUS_FRAC)
    coverage = bool((ci_below_zero and rel_drop) or annulus_hit)
    prior_resid = bool(gv3_resid_iii is not None
                       and gv3_resid_iii > PRIOR_GV3_RESID)
    prior_inside = bool(in_frac_iii is not None
                        and in_frac_iii >= PRIOR_IN_FRAC)
    prior = bool(prior_resid and prior_inside)
    if n_glow < MIN_GLOW_CASES:
        verdict = "INCONCLUSIVE"
    elif coverage and prior:
        verdict = "MIXED"
    elif coverage:
        verdict = "COVERAGE"
    elif prior:
        verdict = "PRIOR"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "verdict": verdict,
        "coverage_evidence": coverage,
        "prior_evidence": prior,
        "ci_iii_minus_i_below_zero": ci_below_zero,
        "relative_ghost_delta_iii_vs_i": rel_delta,
        "relative_drop_ge_30pct": rel_drop,
        "annulus_frac_arm_i": annulus_frac_i,
        "annulus_ge_50pct": annulus_hit,
        "gv3_residual_arm_iii": gv3_resid_iii,
        "gv3_residual_gt_0p6": prior_resid,
        "in_mask_frac_arm_iii": in_frac_iii,
        "in_mask_ge_50pct": prior_inside,
        "n_glow_cases": n_glow,
        "thresholds": {"cov_rel_drop": COV_REL_DROP,
                       "cov_annulus_frac": COV_ANNULUS_FRAC,
                       "prior_gv3_resid": PRIOR_GV3_RESID,
                       "prior_in_frac": PRIOR_IN_FRAC,
                       "min_glow_cases": MIN_GLOW_CASES},
    }


def helped_hurt(deltas):
    d = [float(x) for x in deltas if x is not None]
    return {"helped": sum(1 for x in d if x < HELPED_D),
            "hurt": sum(1 for x in d if x > HURT_D),
            "unchanged": sum(1 for x in d if HELPED_D <= x <= HURT_D)}


def selftest():
    assert parse_box([1, 2, 30, 40]) == (1, 2, 30, 40)
    assert parse_box({"x1": 1.4, "y1": 2, "x2": 30, "y2": 40}) == (1, 2, 30, 40)
    try:
        parse_box([5, 5, 5, 9]); raise AssertionError("degenerate accepted")
    except ValueError:
        pass
    b = bootstrap_ci([-4.0, -3.0, -5.0, -3.5, -4.5] * 6)
    assert b["ci_hi"] < 0 and b["n"] == 30, b
    b0 = bootstrap_ci([1.0, -1.0] * 10)
    assert b0["ci_lo"] < 0 < b0["ci_hi"], b0
    assert bootstrap_ci([])["mean"] is None
    # energy fractions on a hand-built map: 3 zones, known split
    e = np.zeros((10, 30), np.float32)
    zin = np.zeros((10, 30), bool); zin[:, :10] = True
    zann = np.zeros((10, 30), bool); zann[:, 10:20] = True
    zfar = np.zeros((10, 30), bool); zfar[:, 20:] = True
    e[zin] = 1.0; e[zann] = 2.0; e[zfar] = 1.0
    fr = energy_fractions(e, zin, zann, zfar)
    assert fr["frac_in"] == 0.25 and fr["frac_annulus"] == 0.5 \
        and fr["frac_far"] == 0.25, fr
    assert energy_fractions(np.zeros((4, 4), np.float32), zin[:4, :4],
                            zann[:4, :4], zfar[:4, :4])["frac_in"] is None
    assert relative_delta(6.0, 10.0) == -0.4
    assert relative_delta(6.0, 0.0) is None
    # verdict: coverage via CI+drop
    v = verdict_eval(b, -0.45, 0.2, 0.3, 0.7, 30)
    assert v["verdict"] == "COVERAGE" and v["coverage_evidence"], v
    # verdict: coverage via annulus alone (CI straddles 0)
    v = verdict_eval(b0, -0.05, 0.62, 0.3, 0.4, 30)
    assert v["verdict"] == "COVERAGE" and v["annulus_ge_50pct"], v
    # verdict: prior (oracle leaves >0.6 residual, mostly inside)
    v = verdict_eval(b0, -0.05, 0.2, 0.91, 0.72, 30)
    assert v["verdict"] == "PRIOR" and v["prior_evidence"], v
    # verdict: mixed (oracle helps a lot but prior residue remains)
    v = verdict_eval(b, -0.5, 0.2, 0.8, 0.66, 30)
    assert v["verdict"] == "MIXED", v
    # verdict: inconclusive (nothing fires / too few cases)
    assert verdict_eval(b0, -0.05, 0.2, 0.3, 0.4, 30)["verdict"] == "INCONCLUSIVE"
    assert verdict_eval(b, -0.9, 0.9, 0.1, 0.9, 2)["verdict"] == "INCONCLUSIVE"
    hh = helped_hurt([-2.0, -0.6, 0.0, 0.7, 3.0])
    assert hh == {"helped": 2, "hurt": 2, "unchanged": 1}, hh
    print("SELFTEST PASS oracle-mask: box parse, bootstrap, energy "
          "fractions, verdict COVERAGE/PRIOR/MIXED/INCONCLUSIVE, "
          "helped/hurt ok")
    return 0


# --------------------------------------------------------------------------
# Metrics (vendored; cv2 imports lazy so --selftest stays light)
# --------------------------------------------------------------------------

def ghost_v3(orig, clean, mask_bool):
    """ghost_v3 gate metrics, copied verbatim from round-2/3/4 rigs."""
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


def slice_metrics(orig, clean, mask):
    """Ghost-ink residual / fringe / smudge / art-damage proxies.
    Vendored verbatim from train/hayai-bulk/app_gates.py slice_metrics
    (worker-b definition) so ghost_pct stays comparable with the
    harness rounds."""
    import cv2
    m = mask > 127
    out = {"mask_px": int(m.sum())}
    if not m.any():
        return {**out, "ink_px": 0, "ghost_pct": 0.0, "resid_mean": 0.0,
                "fringe_pct": 0.0, "grad_ratio": 1.0, "art_grad_ratio": 1.0,
                "fill_dev": 0.0, "seam_out": 0.0}
    o = orig.astype(np.float32)
    c = clean.astype(np.float32)
    gray_o = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_o = np.abs(cv2.Laplacian(gray_o, cv2.CV_32F, ksize=3))
    lap_c = np.abs(cv2.Laplacian(gray_c, cv2.CV_32F, ksize=3))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    ink_total = ghost_total = 0
    resid_sum = 0.0
    fringe_ink = fringe_ghost = 0
    fill_dev_sum = 0.0
    fill_px = 0
    art_o = art_c = 0.0
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    H, W = m.shape
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        x1, y1 = max(0, bx - 24), max(0, by - 24)
        x2, y2 = min(W, bx + bw + 24), min(H, by + bh + 24)
        comp = lab[y1:y2, x1:x2] == i
        ring = (cv2.dilate(comp.astype(np.uint8), k9) > 0) & ~comp
        if ring.sum() < 30:
            continue
        ow = o[y1:y2, x1:x2]
        cw = c[y1:y2, x1:x2]
        bg = np.median(ow[ring], axis=0)
        dev_o = np.max(np.abs(ow - bg), axis=2)
        dev_c = np.max(np.abs(cw - bg), axis=2)
        ink = comp & (dev_o > 40)
        if ink.any():
            ratio = dev_c[ink] / np.maximum(dev_o[ink], 1.0)
            ghost = ratio > 0.45
            ink_total += int(ink.sum())
            ghost_total += int(ghost.sum())
            resid_sum += float(ratio.sum())
            inner_band = comp & ~(cv2.erode(comp.astype(np.uint8), k5) > 0)
            ib_ink = ink & inner_band
            if ib_ink.any():
                r_ib = dev_c[ib_ink] / np.maximum(dev_o[ib_ink], 1.0)
                fringe_ink += int(ib_ink.sum())
                fringe_ghost += int((r_ib > 0.45).sum())
        nonink = comp & ~ink
        if nonink.any():
            fill_dev_sum += float(dev_c[nonink].sum())
            fill_px += int(nonink.sum())
            lo_w = lap_o[y1:y2, x1:x2]
            lc_w = lap_c[y1:y2, x1:x2]
            art = nonink & (lo_w > 18)
            if art.any():
                art_o += float(lo_w[art].sum())
                art_c += float(lc_w[art].sum())
    out["ink_px"] = ink_total
    out["ghost_pct"] = round(100.0 * ghost_total / ink_total, 2) if ink_total else 0.0
    out["resid_mean"] = round(resid_sum / ink_total, 3) if ink_total else 0.0
    out["fringe_pct"] = round(100.0 * fringe_ghost / fringe_ink, 2) if fringe_ink else 0.0
    out["grad_ratio"] = round(float(lap_c[m].mean() / max(lap_o[m].mean(), 1e-6)), 3)
    out["art_grad_ratio"] = round(art_c / art_o, 3) if art_o > 0 else 1.0
    out["fill_dev"] = round(fill_dev_sum / fill_px, 2) if fill_px else 0.0
    ring_out = (cv2.dilate(m.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0) & ~m
    out["seam_out"] = round(float(np.abs(c - o)[ring_out].mean()), 3) if ring_out.any() else 0.0
    return out


# --------------------------------------------------------------------------
# Mask helpers / residual localization
# --------------------------------------------------------------------------

def dilate_bool(m, px):
    import cv2
    if px <= 0:
        return m.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def close_bool(m, px):
    import cv2
    if px <= 0:
        return m.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0


def clip_to_box(m, box, pad):
    H, W = m.shape
    x1, y1, x2, y2 = box
    out = np.zeros_like(m)
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
    out[cy1:cy2, cx1:cx2] = m[cy1:cy2, cx1:cx2]
    return out


def components_touching(seed_bool, touch_bool, min_area=10):
    """Keep connected components of seed_bool that intersect touch_bool."""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        seed_bool.astype(np.uint8), connectivity=8)
    keep = np.zeros(seed_bool.shape, bool)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
            continue
        comp = lab == i
        if (comp & touch_bool).any():
            keep |= comp
    return keep


def residual_map(orig, out_img, eval_mask, clean_ref=None):
    """Residual energy map e (float32, full slice).

    clean_ref given: e = mean-channel |clean_ref - out|.
    else ink-residual: bg = per-channel median of orig in the ring
    around the eval mask (ghost_v3 geometry); e = dev_c where
    dev_o > INK_DEV_THR (ink + halo pixels), else 0.
    """
    import cv2
    if clean_ref is not None:
        return np.abs(clean_ref.astype(np.float32)
                      - out_img.astype(np.float32)).mean(axis=2)
    m = eval_mask
    ring = (cv2.dilate(m.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0) & ~m
    o = orig.astype(np.float32)
    c = out_img.astype(np.float32)
    if ring.sum() < 30:
        bg = np.median(o.reshape(-1, o.shape[2]), axis=0)
    else:
        bg = np.median(o[ring], axis=0)
    dev_o = np.max(np.abs(o - bg), axis=2)
    dev_c = np.max(np.abs(c - bg), axis=2)
    return np.where(dev_o > INK_DEV_THR, dev_c, 0.0).astype(np.float32)


def localize_residual(e, m1, box):
    """Energy fractions: inside mask(i) / 0-16px annulus / farther."""
    region = clip_to_box(np.ones(m1.shape, bool), box, REGION_PAD)
    dil = dilate_bool(m1, ANNULUS_PX)
    zone_in = m1 & region
    zone_ann = dil & ~m1 & region
    zone_far = region & ~dil
    return energy_fractions(e, zone_in, zone_ann, zone_far)


def silver_oracle(img, m1, box, cm=None):
    """Declared silver-oracle when no oracle mask file is supplied.

    CTD path: prob >= SILVER_PROB_THR components touching
    dilate(M1, SILVER_TOUCH_DILATE), union M1, closing, dilate,
    clip to box+SILVER_CLIP_PAD. Ink fallback (no CTD session):
    dev_o > 25 components touching the same zone, same morphology.
    Returns (mask_bool, source_tag).
    """
    touch = dilate_bool(m1, SILVER_TOUCH_DILATE)
    if cm is not None:
        prob = cm.probability(img)
        seed = prob >= SILVER_PROB_THR
        kept = components_touching(seed, touch)
        src = "silver_ctd_lowthr"
    else:
        import cv2
        m = m1
        ring = (cv2.dilate(m.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0) & ~m
        o = img.astype(np.float32)
        bg = (np.median(o[ring], axis=0) if ring.sum() >= 30
              else np.median(o.reshape(-1, o.shape[2]), axis=0))
        dev_o = np.max(np.abs(o - bg), axis=2)
        kept = components_touching(dev_o > INK_DEV_THR, touch)
        src = "silver_ink_dev"
    m3 = m1 | kept
    m3 = close_bool(m3, SILVER_CLOSE_PX)
    m3 = dilate_bool(m3, SILVER_DILATE_PX)
    m3 = clip_to_box(m3, box, SILVER_CLIP_PAD)
    return m3, src


# --------------------------------------------------------------------------
# LaMa arm runner (round-4 semantics)
# --------------------------------------------------------------------------

def make_lama_inpainter(lama_path):
    """Round-4 verbatim: production Inpainter pinned to the winner
    ONNX, smart-fill bypassed via force_lama."""
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    inp._prefer_dynamic = True
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def run_arm(inp, img, mask_bool, BubbleBox, tag):
    """Single-pass LaMa clean of img under one mask. Box = mask bbox+4
    (round-4 A2 semantics). Returns (clean_img, wall_sec)."""
    ys, xs = np.where(mask_bool)
    H, W = img.shape[:2]
    x1, y1 = max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4)
    x2, y2 = min(W, int(xs.max()) + 5), min(H, int(ys.max()) + 5)
    m = (mask_bool[y1:y2, x1:x2].astype(np.uint8)) * 255
    box = BubbleBox(x1, y1, x2, y2, 0.99, mask=m,
                    mask_source=f"p0-oracle-{tag}", safe_to_inpaint=True)
    t0 = time.perf_counter()
    clean = inp.inpaint(img, [box])
    return clean, time.perf_counter() - t0


def arm_metrics(img, clean, eval_u8, eval_bool, m1_u8):
    sm = slice_metrics(img, clean, eval_u8)
    sm_old = slice_metrics(img, clean, m1_u8)
    gv3 = ghost_v3(img, clean, eval_bool)
    return {
        "ghost_pct": sm["ghost_pct"], "fringe_pct": sm["fringe_pct"],
        "resid_mean": sm["resid_mean"], "ink_px": sm["ink_px"],
        "art_grad_ratio": sm["art_grad_ratio"],
        "grad_ratio": sm["grad_ratio"], "fill_dev": sm["fill_dev"],
        "ghost_pct_oldmask": sm_old["ghost_pct"],
        "gv3_residual": (gv3 or {}).get("residual"),
        "gv3_etc": (gv3 or {}).get("etc"),
        "gv3_tcorr": (gv3 or {}).get("tcorr"),
        "gv3_risk": int(bool(gv3 and gv3["ghost_risk"])),
    }


# --------------------------------------------------------------------------
# Case loading / resolution
# --------------------------------------------------------------------------

def load_cases_file(path):
    data = json.loads(Path(path).read_text())
    cases = data["cases"] if isinstance(data, dict) else data
    if not isinstance(cases, list):
        raise ValueError("cases.json must be a list or {cases: [...]}")
    return cases


def resolve_path(raw, data_root, cases_dir):
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.exists() else None
    for base in (cases_dir, data_root, REPO):
        if base is not None and (Path(base) / p).exists():
            return Path(base) / p
    return None


def series_of(case):
    s = case.get("series") or ""
    if not s:
        ds = str(case.get("data_source") or "")
        s = ds.split(":")[-1].strip() if ":" in ds else ds
    return s or "wudang"


def find_slice_image(case, data_root, cases_dir):
    p = resolve_path(case.get("slice_path"), data_root, cases_dir)
    if p:
        return p
    name = Path(str(case.get("slice") or "")).name
    series = series_of(case)
    for cand in (data_root / series / "slices" / name,
                 data_root / "slices" / name,
                 data_root / name,
                 data_root / series / name):
        if cand.exists():
            return cand
    return None


def load_mask_canvas(path, shape, box):
    """Load a mask PNG as a full-slice bool canvas. Accepts full-slice
    masks and box-crop masks (placed at the box origin)."""
    import cv2
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    mb = m > 0
    if mb.shape == shape:
        return mb
    x1, y1, x2, y2 = box
    canvas = np.zeros(shape, bool)
    h = min(mb.shape[0], y2 - y1)
    w = min(mb.shape[1], x2 - x1)
    if h > 0 and w > 0:
        canvas[y1:y1 + h, x1:x1 + w] = mb[:h, :w]
        return canvas
    return None


def build_m1(case, img, box, data_root, cases_dir, cm):
    """CTD mask (i): supplied file > packaged comp > CTD letter_mask."""
    shape = img.shape[:2]
    p = resolve_path(case.get("ctd_mask_path"), data_root, cases_dir)
    if p:
        m = load_mask_canvas(p, shape, box)
        if m is not None and m.any():
            return clip_to_box(m, box, 0), "ctd_mask_path"
    series = series_of(case)
    name = Path(str(case.get("slice") or "")).name
    for cand in (data_root / series / "masks" / name,
                 data_root / "masks" / name):
        if cand.exists():
            m = load_mask_canvas(cand, shape, box)
            if m is not None and m.any():
                return clip_to_box(m, box, 0), "packaged_comp"
    if cm is not None:
        try:
            (fx1, fy1, fx2, fy2), grown, _seed = cm.letter_mask(
                img, box, with_letters=True)
        except TypeError:
            (fx1, fy1, fx2, fy2), grown, _seed = cm.letter_mask(img, box)
        canvas = np.zeros(shape, bool)
        g = np.asarray(grown) > 0
        h = min(g.shape[0], fy2 - fy1); w = min(g.shape[1], fx2 - fx1)
        canvas[fy1:fy1 + h, fx1:fx1 + w] = g[:h, :w]
        return canvas, "ctd_letter_mask"
    return None, "missing"


def build_m3(case, img, m1, box, data_root, cases_dir, cm):
    p = resolve_path(case.get("oracle_mask_path"), data_root, cases_dir)
    if p:
        m = load_mask_canvas(p, img.shape[:2], box)
        if m is not None and m.any():
            return m, "oracle_file"
    return silver_oracle(img, m1, box, cm=cm)


def smoke_cases(data_root, max_boxes_per_slice=16):
    """Smoke case list from the Wudang package: glow slices
    001_46 / 001_60 / 001_93 (fallback: first 3 slices, recorded)."""
    wdir = data_root / "wudang"
    recs = {}
    for line in (wdir / "boxes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["slice"]] = r
    names = sorted(recs)
    picked, note = [], ""
    for tag in ("001_46", "001_60", "001_93"):
        hit = [n for n in names if tag in n]
        if hit:
            picked.append(hit[0])
    if len(picked) < 3:
        for tag in ("_46.", "_60.", "_93."):
            hit = [n for n in names if tag in n and n not in picked]
            if hit:
                picked.append(hit[0])
    if len(picked) < 3:
        picked = names[:3]
        note = "fallback_first3"
    cases = []
    for name in picked[:3]:
        rec = recs[name]
        kept = 0
        for bi, b in enumerate(rec.get("boxes", [])):
            if kept >= max_boxes_per_slice:
                break
            if not b.get("safe_to_inpaint", True) or b.get("deferred_reason"):
                continue
            cases.append({
                "id": f"smoke-{Path(name).stem}-b{bi}",
                "series": "wudang", "slice": name,
                "box": [b["x1"], b["y1"], b["x2"], b["y2"]],
                "stratum": "glow",
                "data_source": "hayai-eval-slices-v1:wudang",
            })
            kept += 1
    return cases, {"smoke_slices": picked[:3], "smoke_note": note or "glow_slices"}


# --------------------------------------------------------------------------
# Eye sheets
# --------------------------------------------------------------------------

def draw_eye(img, out_i, out_iii, e_map, m1, m3, box, title):
    """4-panel: ORIG | out(i) CTD | out(iii) oracle | residual map."""
    import cv2
    H, W = img.shape[:2]
    pad = 30
    x1 = max(0, box[0] - pad); y1 = max(0, box[1] - pad)
    x2 = min(W, box[2] + pad); y2 = min(H, box[3] + pad)
    o = img[y1:y2, x1:x2].copy()
    ci = out_i[y1:y2, x1:x2].copy()
    c3 = out_iii[y1:y2, x1:x2].copy()
    e = e_map[y1:y2, x1:x2]
    scale = max(float(np.percentile(e, 99.5)) if e.size else 1.0, 1.0)
    heat = cv2.applyColorMap(
        (np.clip(e / scale, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    for m, col in ((m1, (0, 220, 0)), (m3, (0, 0, 255))):
        mm = m[y1:y2, x1:x2].astype(np.uint8)
        contours, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heat, contours, -1, col, 1)
    for im in (o, ci, c3, heat):
        cv2.rectangle(im, (box[0] - x1, box[1] - y1),
                      (box[2] - x1, box[3] - y1), (255, 200, 0), 1)
    for im, lab in ((o, "ORIG"), (ci, "OUT(i) CTD"), (c3, "OUT(iii) ORACLE"),
                    (heat, "RESID (g=M1 r=M3)")):
        cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2, cv2.LINE_AA)
    out = np.hstack([o, ci, c3, heat])
    if out.shape[1] > 2400:
        s = 2400 / out.shape[1]
        out = cv2.resize(out, (2400, int(out.shape[0] * s)))
    cv2.putText(out, title[:150], (6, out.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

ARMS = ("i", "ii8", "ii16", "iii")


def inkw_mean(rows, key):
    num = den = 0.0
    for r in rows:
        v, w = r.get(key), float(r.get("ink_px") or 0)
        if v is not None and w > 0:
            num += float(v) * w; den += w
    return round(num / den, 3) if den > 0 else None


def plain_mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return round(float(np.mean(vals)), 3) if vals else None


def energy_weighted_frac(rows, frac_key, energy_key):
    num = den = 0.0
    for r in rows:
        f, e = r.get(frac_key), float(r.get(energy_key) or 0)
        if f is not None and e > 0:
            num += float(f) * e; den += e
    return round(num / den, 4) if den > 0 else None


def stratum_stats(rows):
    """Paired stats for one stratum's usable rows."""
    if not rows:
        return {"n": 0}
    d_iii = [r["d_ghost_iii_i"] for r in rows]
    d_2a = [r["d_ghost_ii8_i"] for r in rows]
    d_2b = [r["d_ghost_ii16_i"] for r in rows]
    mean_i = inkw_mean(rows, "ghost_i")
    mean_iii = inkw_mean(rows, "ghost_iii")
    return {
        "n": len(rows),
        "ghost_inkw": {a: inkw_mean(rows, f"ghost_{a}") for a in ARMS},
        "ghost_mean": {a: plain_mean(rows, f"ghost_{a}") for a in ARMS},
        "gv3_residual_mean": {a: plain_mean(rows, f"gv3res_{a}") for a in ARMS},
        "fringe_inkw": {a: inkw_mean(rows, f"fringe_{a}") for a in ARMS},
        "bootstrap_iii_minus_i": bootstrap_ci(d_iii),
        "bootstrap_ii8_minus_i": bootstrap_ci(d_2a),
        "bootstrap_ii16_minus_i": bootstrap_ci(d_2b),
        "relative_ghost_delta_iii_vs_i": relative_delta(mean_iii, mean_i),
        "helped_hurt_iii": helped_hurt(d_iii),
        "helped_hurt_ii16": helped_hurt(d_2b),
        "residual_localization_arm_i": {
            "frac_in": energy_weighted_frac(rows, "frac_in_i", "energy_i"),
            "frac_annulus": energy_weighted_frac(rows, "frac_ann_i", "energy_i"),
            "frac_far": energy_weighted_frac(rows, "frac_far_i", "energy_i")},
        "residual_localization_arm_iii": {
            "frac_in": energy_weighted_frac(rows, "frac_in_iii", "energy_iii"),
            "frac_annulus": energy_weighted_frac(rows, "frac_ann_iii", "energy_iii"),
            "frac_far": energy_weighted_frac(rows, "frac_far_iii", "energy_iii")},
        "oracle_sources": sorted({r["oracle_source"] for r in rows}),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def md5_of(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cases", default="")
    ap.add_argument("--smoke-wudang", action="store_true")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--lama-onnx", default="")
    ap.add_argument("--ctd-onnx", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--eye-max", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.data_root and args.lama_onnx and args.out):
        ap.error("--data-root, --lama-onnx, --out required")
    if not (args.cases or args.smoke_wudang):
        ap.error("--cases or --smoke-wudang required")

    import cv2
    import onnxruntime as ort
    sys.path.insert(0, str(REPO))
    # optional-dep stubs (same pattern as train/hayai-bulk/app_gates.py)
    import importlib.util, types
    if importlib.util.find_spec("loguru") is None:
        stub = types.ModuleType("loguru")

        class _L:
            def __getattr__(self, _):
                return lambda *a, **k: None
        stub.logger = _L()
        sys.modules["loguru"] = stub
    if importlib.util.find_spec("fastapi") is None:
        _fa = types.ModuleType("fastapi")

        class _HTTPException(Exception):
            def __init__(self, status_code=500, detail=None, **k):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail
        _fa.HTTPException = _HTTPException
        sys.modules["fastapi"] = _fa
    from app.detector import ctd_mask as cm
    from app.detector.boxes import BubbleBox
    from app.inpaint import clustering as cl

    data_root = Path(args.data_root)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)

    lama_md5 = md5_of(args.lama_onnx)
    lama_md5_ok = lama_md5 == LAMA_MD5_EXPECTED
    print(f"lama md5={lama_md5} expected={LAMA_MD5_EXPECTED} ok={lama_md5_ok}",
          flush=True)

    # CTD sessions for silver-oracle / letter_mask fallback (optional).
    # Per-series selection: models/ctd_<series>.onnx, else ctd_wudang,
    # else any ctd_*.onnx; --ctd-onnx overrides every series. The
    # chosen model is recorded per case (ctd_model).
    ctd_sessions = {}
    ctd_models_used = {}

    def get_cm(series):
        if series in ctd_sessions:
            sess = ctd_sessions[series]
            if sess is None:
                return None
            cm._session = sess
            return cm
        cands = []
        if args.ctd_onnx:
            cands.append(Path(args.ctd_onnx))
        else:
            cands.append(data_root / "models" / f"ctd_{series}.onnx")
            cands.append(data_root / "models" / "ctd_wudang.onnx")
            cands += sorted((data_root / "models").glob("ctd_*.onnx"))
        picked = next((c for c in cands if c.exists()), None)
        if picked is None:
            ctd_sessions[series] = None
            ctd_models_used[series] = None
            print(f"ctd session[{series}]: NONE (ink-deviation silver)",
                  flush=True)
            return None
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(picked), opts,
                                    providers=["CPUExecutionProvider"])
        ctd_sessions[series] = sess
        ctd_models_used[series] = str(picked)
        print(f"ctd session[{series}]: {picked}", flush=True)
        cm._session = sess
        return cm

    lama_inp = make_lama_inpainter(args.lama_onnx)
    cl.INPAINT_CROP_PADDING = 48

    smoke_meta = {}
    if args.smoke_wudang:
        cases, smoke_meta = smoke_cases(data_root)
        cases_dir = data_root
    else:
        cases = load_cases_file(args.cases)
        cases_dir = Path(args.cases).resolve().parent
    if args.max_cases:
        cases = cases[:args.max_cases]
    print(f"cases={len(cases)} smoke={args.smoke_wudang} {smoke_meta}", flush=True)

    rows, resolved, eye_jobs = [], [], []
    wall = {a: 0.0 for a in ARMS}
    img_cache = {}
    for case in cases:
        cid = str(case.get("id") or f"case-{len(rows)}")
        stratum = str(case.get("stratum") or "glow")
        row = {"id": cid, "series": series_of(case),
               "slice": Path(str(case.get("slice") or "")).name,
               "stratum": stratum, "error": ""}
        try:
            box = parse_box(case["box"])
            img_p = find_slice_image(case, data_root, cases_dir)
            if img_p is None:
                raise FileNotFoundError(f"slice not found: {case.get('slice')}")
            if str(img_p) not in img_cache:
                im = cv2.imread(str(img_p))
                if im is None:
                    raise FileNotFoundError(f"unreadable slice: {img_p}")
                img_cache[str(img_p)] = im
            img = img_cache[str(img_p)]
            H, W = img.shape[:2]
            box = (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))
            cm_mod = get_cm(series_of(case))
            m1, m1_src = build_m1(case, img, box, data_root, cases_dir, cm_mod)
            if m1 is None or m1.sum() < 50:
                raise ValueError(f"CTD mask missing/too small ({m1_src})")
            m3, oracle_src = build_m3(case, img, m1, box, data_root,
                                      cases_dir, cm_mod)
            row["ctd_model"] = Path(ctd_models_used.get(series_of(case)) or "").name
            masks = {"i": m1,
                     "ii8": dilate_bool(m1, 8),
                     "ii16": dilate_bool(m1, 16),
                     "iii": m3}
            eval_bool = m1 | m3
            eval_u8 = (eval_bool.astype(np.uint8)) * 255
            m1_u8 = (m1.astype(np.uint8)) * 255
            ref_p = resolve_path(case.get("clean_ref_path"), data_root, cases_dir)
            clean_ref = cv2.imread(str(ref_p)) if ref_p else None
            outs, mets = {}, {}
            for a in ARMS:
                clean_a, t_a = run_arm(lama_inp, img, masks[a], BubbleBox, a)
                wall[a] += t_a
                outs[a] = clean_a
                mets[a] = arm_metrics(img, clean_a, eval_u8, eval_bool, m1_u8)
            e_i = residual_map(img, outs["i"], eval_bool, clean_ref)
            e_iii = residual_map(img, outs["iii"], eval_bool, clean_ref)
            loc_i = localize_residual(e_i, m1, box)
            loc_iii = localize_residual(e_iii, m1, box)
            row.update({
                "box": json.dumps(list(box)),
                "m1_source": m1_src, "oracle_source": oracle_src,
                "clean_ref": int(clean_ref is not None),
                "mask_px_i": int(m1.sum()), "mask_px_ii8": int(masks["ii8"].sum()),
                "mask_px_ii16": int(masks["ii16"].sum()),
                "mask_px_iii": int(m3.sum()), "eval_px": int(eval_bool.sum()),
                "ink_px": mets["i"]["ink_px"],
                "frac_in_i": loc_i["frac_in"], "frac_ann_i": loc_i["frac_annulus"],
                "frac_far_i": loc_i["frac_far"], "energy_i": loc_i["energy_total"],
                "frac_in_iii": loc_iii["frac_in"],
                "frac_ann_iii": loc_iii["frac_annulus"],
                "frac_far_iii": loc_iii["frac_far"],
                "energy_iii": loc_iii["energy_total"],
            })
            for a in ARMS:
                row[f"ghost_{a}"] = mets[a]["ghost_pct"]
                row[f"fringe_{a}"] = mets[a]["fringe_pct"]
                row[f"resid_{a}"] = mets[a]["resid_mean"]
                row[f"gv3res_{a}"] = mets[a]["gv3_residual"]
                row[f"gv3etc_{a}"] = mets[a]["gv3_etc"]
                row[f"art_{a}"] = mets[a]["art_grad_ratio"]
                row[f"ghost_old_{a}"] = mets[a]["ghost_pct_oldmask"]
            row["d_ghost_iii_i"] = round(mets["iii"]["ghost_pct"] - mets["i"]["ghost_pct"], 2)
            row["d_ghost_ii8_i"] = round(mets["ii8"]["ghost_pct"] - mets["i"]["ghost_pct"], 2)
            row["d_ghost_ii16_i"] = round(mets["ii16"]["ghost_pct"] - mets["i"]["ghost_pct"], 2)
            row["d_gv3res_iii_i"] = (
                round(mets["iii"]["gv3_residual"] - mets["i"]["gv3_residual"], 3)
                if mets["iii"]["gv3_residual"] is not None
                and mets["i"]["gv3_residual"] is not None else None)
            row["d_art_iii_i"] = round(mets["iii"]["art_grad_ratio"]
                                       - mets["i"]["art_grad_ratio"], 3)
            row["helped_iii"] = int(row["d_ghost_iii_i"] < HELPED_D)
            row["hurt_iii"] = int(row["d_ghost_iii_i"] > HURT_D)
            rows.append(row)
            resolved.append({**{k: case.get(k) for k in
                                ("id", "series", "slice", "box", "stratum",
                                 "data_source")},
                             "m1_source": m1_src, "oracle_source": oracle_src,
                             "slice_path": str(img_p)})
            decisive = (stratum == "glow" and (
                row["helped_iii"] or row["hurt_iii"]
                or abs(row["d_ghost_iii_i"]) >= 2.0
                or (loc_i["frac_annulus"] or 0) >= COV_ANNULUS_FRAC))
            eye_jobs.append((0 if decisive else 1,
                             -abs(row["d_ghost_iii_i"]), cid,
                             img, outs["i"], outs["iii"], e_i, m1, m3, box, row))
            print(f"{cid} [{stratum}] ghost i={row['ghost_i']} "
                  f"ii16={row['ghost_ii16']} iii={row['ghost_iii']} "
                  f"d={row['d_ghost_iii_i']} ann_i={loc_i['frac_annulus']} "
                  f"oracle={oracle_src}", flush=True)
        except Exception as exc:  # per-case errors recorded, never fatal
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print(f"{cid} ERROR {row['error']}", flush=True)

    usable = [r for r in rows if not r["error"]]
    by_stratum = {}
    for s in sorted({r["stratum"] for r in usable}):
        by_stratum[s] = stratum_stats([r for r in usable if r["stratum"] == s])
    glow = by_stratum.get("glow", {"n": 0})
    verdict = verdict_eval(
        glow.get("bootstrap_iii_minus_i"),
        glow.get("relative_ghost_delta_iii_vs_i"),
        (glow.get("residual_localization_arm_i") or {}).get("frac_annulus"),
        (glow.get("gv3_residual_mean") or {}).get("iii"),
        (glow.get("residual_localization_arm_iii") or {}).get("frac_in"),
        glow.get("n", 0))
    screen = by_stratum.get("screentone")
    screen_gate = None
    if screen and screen.get("n"):
        srows = [r for r in usable if r["stratum"] == "screentone"]
        d_gv3 = plain_mean(srows, "d_gv3res_iii_i")
        screen_gate = {
            "n": screen["n"],
            "d_ghost_pct_iii_i_mean": plain_mean(srows, "d_ghost_iii_i"),
            "d_gv3_residual_iii_i_mean": d_gv3,
            "d_art_grad_ratio_iii_i_mean": plain_mean(srows, "d_art_iii_i"),
            "gate_abs_d_gv3_le_0p3": bool(d_gv3 is not None
                                          and abs(d_gv3) <= SCREEN_GATE)}

    # eye sheets: decisive cases first, then largest |delta|
    eye_jobs.sort(key=lambda j: (j[0], j[1]))
    n_eye = 0
    for _dec, _negd, cid, img, oi, o3, e_i, m1, m3, box, row in eye_jobs[:args.eye_max]:
        title = (f"{cid} g_i={row['ghost_i']} g_iii={row['ghost_iii']} "
                 f"d={row['d_ghost_iii_i']} ann_i={row['frac_ann_i']} "
                 f"gv3_iii={row['gv3res_iii']} oracle={row['oracle_source']}")
        sheet = draw_eye(img, oi, o3, e_i, m1, m3, box, title)
        cv2.imwrite(str(out / "eye" / f"{cid}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        n_eye += 1

    status = "DONE" if usable else "FAILED_NO_USABLE_CASES"
    if usable and len(usable) < len(rows):
        status = "DONE_WITH_ERRORS"
    summary = {
        "experiment": "P0 oracle-mask diagnosis (LaMa ghost-glow)",
        "status": status,
        "smoke_only": bool(args.smoke_wudang),
        "decisive": bool(not args.smoke_wudang and glow.get("n", 0) >= MIN_GLOW_CASES),
        "lama_onnx": str(args.lama_onnx), "lama_md5": lama_md5,
        "lama_md5_ok": lama_md5_ok,
        "ctd_models": ctd_models_used,
        "counts": {"cases": len(rows), "usable": len(usable),
                   "errors": len(rows) - len(usable), "eye_sheets": n_eye},
        "smoke_meta": smoke_meta,
        "wall_sec": {a: round(wall[a], 1) for a in ARMS},
        "strata": by_stratum,
        "screentone_gate": screen_gate,
        "verdict": verdict,
        "method": {
            "arms": "i=CTD mask, ii8/ii16=CTD dilated 8/16px, "
                    "iii=oracle or declared silver-oracle",
            "clean": "single-pass app Inpainter.inpaint force_lama, "
                     "pad48, no leftover loop",
            "eval_mask": "M1 union M3 (fixed across arms)",
            "ghost": "slice_metrics ghost_pct (app_gates vendored) + "
                     "ghost_v3 residual (round-4 verbatim)",
            "residual": "clean_ref |ref-out| else ink-residual dev_c "
                        "on dev_o>25; L1 energy in M1 / 0-16px annulus / far",
            "bootstrap": f"{BOOT_N} resamples seed {BOOT_SEED}"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (out / "cases_resolved.json").write_text(
        json.dumps(resolved, indent=1, ensure_ascii=False))
    if rows:
        fields = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(out / "per_case.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    md = build_summary_md(summary)
    (out / "SUMMARY.md").write_text(md)
    print(md, flush=True)
    return 0 if usable else 1


def build_summary_md(s):
    v = s["verdict"]
    lines = ["# P0 oracle-mask diagnosis — LaMa ghost-glow", "",
             f"- status: **{s['status']}** smoke_only={s['smoke_only']} "
             f"decisive={s['decisive']}",
             f"- cases: {s['counts']['cases']} usable {s['counts']['usable']} "
             f"errors {s['counts']['errors']} eye {s['counts']['eye_sheets']}",
             f"- LaMa md5 ok: {s['lama_md5_ok']} ({s['lama_md5']})",
             f"- wall sec: {s['wall_sec']}", "",
             f"## Verdict: **{v['verdict']}**", "",
             f"- coverage evidence: {v['coverage_evidence']} "
             f"(CI<0: {v['ci_iii_minus_i_below_zero']}, rel delta "
             f"{v['relative_ghost_delta_iii_vs_i']}, annulus frac "
             f"{v['annulus_frac_arm_i']})",
             f"- prior evidence: {v['prior_evidence']} "
             f"(gv3 resid iii {v['gv3_residual_arm_iii']} > 0.6: "
             f"{v['gv3_residual_gt_0p6']}, in-mask frac iii "
             f"{v['in_mask_frac_arm_iii']})", ""]
    for name, st in s["strata"].items():
        lines.append(f"## Stratum {name} (n={st.get('n', 0)})")
        if st.get("n"):
            lines.append(f"- ghost ink-weighted: {st['ghost_inkw']}")
            lines.append(f"- gv3 residual mean: {st['gv3_residual_mean']}")
            lines.append(f"- bootstrap iii-i: {st['bootstrap_iii_minus_i']}")
            lines.append(f"- bootstrap ii16-i: {st['bootstrap_ii16_minus_i']}")
            lines.append(f"- helped/hurt iii: {st['helped_hurt_iii']}")
            lines.append(f"- residual loc arm i: {st['residual_localization_arm_i']}")
            lines.append(f"- residual loc arm iii: {st['residual_localization_arm_iii']}")
            lines.append(f"- oracle sources: {st['oracle_sources']}")
        lines.append("")
    if s.get("screentone_gate"):
        lines.append(f"## Screentone gate: {s['screentone_gate']}")
        lines.append("")
    lines.append("```json")
    lines.append(json.dumps(s, indent=1, ensure_ascii=False)[:12000])
    lines.append("```")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
