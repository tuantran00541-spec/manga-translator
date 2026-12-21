#!/usr/bin/env python3
"""RAW TRIO benchmark: Kiuyha -> CTD -> LaMa with minimal glue, no rescue.

User order 2026-12-16: measure the three production models combined but
running RAW first. This rig measures interaction break points between
the three models and how much the current rescue layers carry.

RAW definitions (pre-registered here; any change = new rig version):
  Kiuyha RAW : single model kiuyha-tuned-nextleg.onnx, raw_boxes()
               decode+NMS at conf 0.25 (knob detect.confidence).
               No aux models, no overview/halves, no box pad, no
               merge/split/anti-junk/glyph filters.
  CTD RAW    : ctd_seg.onnx via app ctd_mask.probability() (production
               multi-scale fusion is the model's inference wrapper),
               mask = prob > 0.3 (knob mask.ink_threshold) on a
               context-padded crop (pad = letter_mask formula, context
               only), clipped to the frame ("mask trong frame").
               No faint-letter rescue, no grow/fringe/plate/edge
               fragments, no rim guard, no A1 suppressor.
  LaMa RAW   : lama-winner-a125-opset18.onnx, single pass per mask
               group, crop = mask bbox + 48 context, dynamic single
               (<=640) or tiled forwards, mask passed UNCHANGED
               (no DM10G dilation/guard, no legacy dilation), result
               pasted on mask pixels only (no smart-fill, no feather,
               no re-clean loop).

Arms per P0 case (paired, same slice):
  raw          : Kiuyha frame matched to GT box -> CTD raw in frame
                 -> LaMa raw. Lost frame => clean = original.
  oracle_frame : CTD raw inside oracle frame (bbox(core|oracle)+8px)
                 -> LaMa raw. Isolates Kiuyha frame error.
  oracle_mask  : oracle mask file (glow) else core+fringe halo
                 (declared silver: dilate3+close, clip GT+24) ->
                 LaMa raw. Isolates CTD mask error; residual ghost
                 here = LaMa prior.
  net          : invariant net simulated GT-free on the raw arm:
                 flag border/ghost/glyph violations, auto-fix by
                 re-mask (extend to residual ink dev>25 and CTD
                 prob>=0.08 evidence within frame+24, clip off rim
                 band) + one re-clean, re-measure.
Ghost eval mask E is GT-anchored: core|oracle plus mask components
touching dilate(GT,16); far flood damage is scored via art metrics
and overflow stats, not as glyph ghost. Ring rims are validated
(filled interior encloses core as minority fill) to reject
glyph-outline false rims.

Invariants (slice/case clean): not lost; glyph contained
(core outside frame == 0, P0 with core GT); border survival >= 0.95
and worst sector >= 0.8 (where rim measurable); ghost residual
<= 0.05 (ghost_pct <= 5 on fixed eval mask E). Hard-negative case
clean: no matched frame painting >= 100 mask px.

Failure taxonomy (mutually exclusive, priority order):
  lost_kiuyha       : no raw frame matches GT dialogue box
  frame_induced     : raw dirty, oracle_frame arm clean
                      (frame geometry starves CTD; KxC interaction)
  ctd_mask          : oracle_frame dirty, oracle_mask clean
  lama_prior        : oracle_mask arm dirty
  fp_hardneg        : hard-negative painted
  clean             : raw passes all invariants
Rim chain (subset flag): frame_rim_dist <= 8 AND mask∩rim > 0 AND
raw border fails AND oracle_frame border passes
(frame sat vien -> mask tran -> clean an vien).

Metrics vendored for comparability: slice_metrics + ghost_v3 from
tools/p0-oracle-mask/oracle_mask_rig.py; border survival/sector from
bubble-border-fix bbdiag common.border_metrics (band dilate/erode
9x9, ink gray<110, 8 angular sectors), generalized with a light-rim
polarity variant declared per row.

Inputs: --data-root (raw-trio-data-v1 layout), --shard, model paths.
Outputs: per_case.csv / per_bubble.csv / per_slice.csv, summary.json,
SUMMARY.md, eye/*.jpg. Self-test: --selftest (no assets).
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# ---- pre-registered constants -------------------------------------------
BOOT_N, BOOT_SEED = 2000, 42
CONF = 0.25
CTD_THR = 0.3
CTD_PAD_SHARE = 0.25
LAMA_CTX = 48
LAMA_SINGLE_MAX = 640
MATCH_IOU = 0.3
SURV_MIN, SECTOR_MIN, GHOST_MAX_PCT = 0.95, 0.8, 5.0
RIM_CHAIN_DIST = 8
NET_ZONE_PAD = 24
NET_INK_DEV = 25.0
HARDNEG_MASK_DIRTY = 100
FP_MASK_DIRTY = 200
KIUYHA_MD5 = "01026e2082a6717a9a1b232313533e01"
CTD_MD5 = "c06e98fd6c3ba380f8dd7aaab36f6f2c"
LAMA_MD5 = "7e43932e79f78a9a3d1347e95b23f533"
DIALOGUE_STRATA = {"flat_dialogue", "screentone", "glow"}
SHARDS = {
    "p0a": {"kind": "p0", "series": ["wudang", "ch124"]},
    "p0b": {"kind": "p0", "series": ["kunon", "busybody", "villainous",
                                     "surv", "chc", "cha", "mta", "sm",
                                     "synthetic-tone"]},
    "ch-star": {"kind": "chapter", "chapters": ["star"]},
    "ch-mlr": {"kind": "chapter", "chapters": ["mlr"]},
    "ch-manga": {"kind": "chapter", "chapters": ["aoashi", "moonlight"]},
    "ch-show": {"kind": "chapter", "chapters": ["villainous-ch", "kunon-ch"]},
}


# --------------------------------------------------------------------------
# Pure logic (numpy only; exercised by --selftest)
# --------------------------------------------------------------------------

def bootstrap_ci(deltas, n=BOOT_N, seed=BOOT_SEED):
    d = np.asarray([float(x) for x in deltas if x is not None], dtype=np.float64)
    if d.size == 0:
        return {"n": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(d.size), "mean": round(float(d.mean()), 4),
            "median": round(float(np.median(d)), 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)}


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def match_frame(gt_box, frames):
    """Best raw frame for a GT box: max IoU; match if IoU>0.3 or GT
    center inside frame (EVAL-SPEC Kiuyha lost definition)."""
    gx1, gy1, gx2, gy2 = gt_box
    cx, cy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
    best, best_iou = None, 0.0
    for f in frames:
        iou = box_iou(gt_box, f)
        if iou > best_iou:
            best, best_iou = f, iou
    if best is None:
        return None, 0.0
    center_in = best[0] <= cx <= best[2] and best[1] <= cy <= best[3]
    if best_iou > MATCH_IOU or center_in:
        return best, round(float(best_iou), 4)
    return None, round(float(best_iou), 4)


def mask_iou_f1(pred, gt):
    pred = np.asarray(pred, bool)
    gt = np.asarray(gt, bool)
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    iou = inter / union if union else 1.0
    prec = inter / int(pred.sum()) if pred.any() else (1.0 if not gt.any() else 0.0)
    rec = inter / int(gt.sum()) if gt.any() else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"iou": round(float(iou), 4), "prec": round(float(prec), 4),
            "rec": round(float(rec), 4), "f1": round(float(f1), 4),
            "inter": inter, "pred_px": int(pred.sum()), "gt_px": int(gt.sum())}


def sector_min(values_mask, hit_mask, min_px=20):
    """Worst of 8 angular sectors: fraction of values_mask px that are
    also in hit_mask, per sector around the mask centroid."""
    ys, xs = np.where(values_mask)
    if len(ys) < 50:
        return None
    cy, cx = ys.mean(), xs.mean()
    ang = np.arctan2(ys - cy, xs - cx)
    hits = hit_mask[ys, xs]
    worst = 1.0
    seen = False
    for s in range(8):
        sel = (ang >= -np.pi + s * np.pi / 4) & (ang < -np.pi + (s + 1) * np.pi / 4)
        if sel.sum() >= min_px:
            seen = True
            worst = min(worst, float(hits[sel].mean()))
    return round(worst, 4) if seen else None


def invariants_ok(lost, glyph_contained, surv, sector, ghost_pct):
    """Clean verdict from invariant values; None = not applicable."""
    if lost:
        return False
    if glyph_contained is False:
        return False
    if surv is not None and surv < SURV_MIN:
        return False
    if sector is not None and sector < SECTOR_MIN:
        return False
    if ghost_pct is not None and ghost_pct > GHOST_MAX_PCT:
        return False
    return True


def classify_case(stratum, lost, raw_clean, of_clean, om_clean, fp_painted):
    if stratum == "hard_negative":
        return "fp_hardneg" if fp_painted else "clean"
    if lost:
        return "lost_kiuyha"
    if raw_clean:
        return "clean"
    if of_clean:
        return "frame_induced"
    if om_clean:
        return "ctd_mask"
    return "lama_prior"


def selftest():
    assert abs(box_iou((0, 0, 10, 10), (5, 5, 15, 15)) - 25 / 175) < 1e-9
    f, iou = match_frame((10, 10, 50, 50), [(12, 12, 48, 48, 0.9), (200, 200, 260, 260, 0.8)])
    assert f is not None and iou > 0.3, (f, iou)
    f, _ = match_frame((10, 10, 50, 50), [(200, 200, 260, 260, 0.8)])
    assert f is None
    # center-in match with low IoU (huge frame)
    f, iou = match_frame((40, 40, 60, 60), [(0, 0, 400, 400, 0.9)])
    assert f is not None, iou
    m = mask_iou_f1(np.array([[1, 1], [0, 0]], bool), np.array([[1, 0], [1, 0]], bool))
    assert m["inter"] == 1 and abs(m["iou"] - 1 / 3) < 1e-3, m
    rim = np.zeros((100, 100), bool)
    rim[10, 10:90] = rim[89, 10:90] = True
    rim[10:90, 10] = rim[10:90, 89] = True
    hit = rim.copy(); hit[10, 50:90] = False
    sm = sector_min(rim, hit)
    assert sm is not None and sm < 0.6, sm
    assert invariants_ok(False, True, 0.99, 0.9, 3.0)
    assert not invariants_ok(False, True, 0.99, 0.9, 7.0)
    assert not invariants_ok(True, True, 1.0, 1.0, 0.0)
    assert invariants_ok(False, None, None, None, None)
    assert classify_case("glow", True, False, False, False, False) == "lost_kiuyha"
    assert classify_case("glow", False, False, True, True, False) == "frame_induced"
    assert classify_case("glow", False, False, False, True, False) == "ctd_mask"
    assert classify_case("glow", False, False, False, False, False) == "lama_prior"
    assert classify_case("hard_negative", False, False, False, False, True) == "fp_hardneg"
    b = bootstrap_ci([-1.0] * 20)
    assert b["ci_hi"] <= 0 and b["n"] == 20
    print("SELFTEST PASS raw-trio: iou/match/mask-metrics/sector/invariants/taxonomy ok")
    return 0


# --------------------------------------------------------------------------
# Vendored metrics (slice_metrics + ghost_v3: p0-oracle-mask verbatim)
# --------------------------------------------------------------------------

def ghost_v3(orig, clean, mask_bool):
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
# Border / rim measurement
# --------------------------------------------------------------------------

def dilate_bool(m, px):
    import cv2
    if px <= 0:
        return m.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def border_survival(orig_gray, clean_gray, rim, polarity):
    """surv/sector: rim ink still on the ink side in clean.
    dark: clean<110 (bbdiag verbatim); light: clean>145."""
    n = int(rim.sum())
    if n < 50:
        return None
    if polarity == "dark":
        hit = clean_gray < 110
    else:
        hit = clean_gray > 145
    surv = float((rim & hit).sum()) / n
    return {"rim_px": n, "surv": round(surv, 4),
            "sector": sector_min(rim, hit)}


def border_predicted(mask, rim):
    """Survival predicted from mask alone: 1 - |mask∩rim|/|rim|."""
    n = int(rim.sum())
    if n < 50:
        return None
    inter = int((mask & rim).sum())
    keep = ~mask
    return {"mask_rim_px": inter,
            "pred_surv": round(1.0 - inter / n, 4),
            "pred_sector": sector_min(rim, keep)}


def rim_from_interior(interior, gray):
    """bbdiag border band: dilate/erode 9x9 ring, ink gray<110.
    Light-rim fallback: interior median <110 -> ink gray>145."""
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    band = (cv2.dilate(interior.astype(np.uint8), k) > 0) & \
           (cv2.erode(interior.astype(np.uint8), k) == 0)
    if not band.any() or interior.sum() < 64:
        return None, None
    med = float(np.median(gray[interior]))
    if med >= 110:
        ink = band & (gray < 110)
        pol = "dark"
    else:
        ink = band & (gray > 145)
        pol = "light"
    if int(ink.sum()) < 50:
        return None, None
    return ink, pol


def _ring_only_ink(comp):
    """Vendored from bubble-border-fix mask_builder (not on main):
    component ink near the boundary of its filled shape."""
    import cv2
    padded = np.pad(comp.astype(np.uint8), 3)
    ff = padded.copy()
    ff_mask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 2)
    filled = (ff != 2)[3:-3, 3:-3]
    outer = cv2.dilate(filled.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    inner = cv2.erode(filled.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return comp & outer & ~inner


def _border_ink_components(gray, region, letters):
    """Vendored ring-outline detector (bubble-border-fix); returns
    UNDILATED ring ink for measurement (the app protect variant
    dilates 9x9, which would bias survival denominators)."""
    import cv2
    protected = np.zeros(gray.shape[:2], bool)
    if not np.any(region):
        return protected
    region_vals = gray[region]
    if region_vals.size < 64:
        return protected
    med = float(np.median(region_vals))
    ink = region & (gray < med - 60.0) if med >= 110.0 else region & (gray > med + 60.0)
    if int(np.count_nonzero(ink)) < 80:
        return protected
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 80 or w < 40 or h < 40:
            continue
        if area / float(w * h) > 0.4:
            continue
        comp = labels[y:y + h, x:x + w] == i
        sides = 0
        if np.any(comp[:3, :]):
            sides += 1
        if np.any(comp[-3:, :]):
            sides += 1
        if np.any(comp[:, :3]):
            sides += 1
        if np.any(comp[:, -3:]):
            sides += 1
        if sides < 3:
            continue
        if letters is not None:
            overlap = int(np.count_nonzero(comp & letters[y:y + h, x:x + w]))
            if overlap > 0.25 * area:
                continue
        protected[y:y + h, x:x + w] |= _ring_only_ink(comp)
    if np.any(protected) and letters is not None:
        letter_core = cv2.dilate(letters.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        protected &= ~letter_core
    return protected


def rim_ring_components(gray, region, letters):
    """P0 rim: ring-like outline ink (vendored detector above)."""
    rim = _border_ink_components(gray, region, letters)
    if rim is None or int(rim.sum()) < 50:
        return None, None
    vals = gray[region]
    med = float(np.median(vals)) if vals.size else 128.0
    return rim, ("dark" if med >= 110 else "light")


def rim_flood(gray, gt_box, core, pad=96):
    """Bubble rim via flood-filled interior: barrier = ink dilated,
    glyph core carved out so the flood passes the text; rim = ink in
    the interior contour band (bbdiag band geometry). Region pad
    grows (96 -> 192 -> 320) while the interior touches the region
    border (bubble larger than the first region). Returns
    (rim, polarity) or (None, None) when the rim is not closed."""
    for p in (pad, 192, 320):
        rim, pol, touches = _rim_flood_pad(gray, gt_box, core, p)
        if rim is not None:
            return rim, pol
        if not touches:
            return None, None
    return None, None


def _rim_flood_pad(gray, gt_box, core, pad):
    import cv2
    H, W = gray.shape
    gx1, gy1, gx2, gy2 = gt_box
    rx1, ry1 = max(0, gx1 - pad), max(0, gy1 - pad)
    rx2, ry2 = min(W, gx2 + pad), min(H, gy2 + pad)
    sub = gray[ry1:ry2, rx1:rx2]
    med = float(np.median(sub))
    if med >= 110:
        ink = sub < med - 60.0
        pol = "dark"
    else:
        ink = sub > med + 60.0
        pol = "light"
    barrier = dilate_bool(ink, 2)
    if core is not None:
        csub = core[ry1:ry2, rx1:rx2]
        barrier = barrier & ~dilate_bool(csub, 2)
    # flood seed: core centroid else GT center (must be non-barrier)
    if core is not None and core.any():
        ys, xs = np.where(core)
        sx, sy = int(xs.mean()) - rx1, int(ys.mean()) - ry1
    else:
        sx, sy = (gx1 + gx2) // 2 - rx1, (gy1 + gy2) // 2 - ry1
    sh, sw = sub.shape
    if not (0 <= sx < sw and 0 <= sy < sh) or barrier[sy, sx]:
        return None, None, False
    ff = np.where(barrier, 1, 0).astype(np.uint8)
    ff_mask = np.zeros((sh + 2, sw + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (sx, sy), 2)
    interior = ff == 2
    touches = bool(interior[0, :].any() or interior[-1, :].any()
                   or interior[:, 0].any() or interior[:, -1].any())
    # touching a slice edge is a genuinely open rim; touching only
    # the region edge may just need a larger region
    at_slice_edge = (ry1 == 0 and interior[0, :].any()) or (ry2 == H and interior[-1, :].any()) \
        or (rx1 == 0 and interior[:, 0].any()) or (rx2 == W and interior[:, -1].any())
    if touches:
        return None, None, not at_slice_edge
    if core is not None and core.any():
        csub = core[ry1:ry2, rx1:rx2]
        if int((csub & interior).sum()) < 0.9 * int(csub.sum()):
            return None, None, False
        if int(csub.sum()) / max(1, int(interior.sum())) > 0.55:
            return None, None, False
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    band = (cv2.dilate(interior.astype(np.uint8), k) > 0) & \
           (cv2.erode(interior.astype(np.uint8), k) == 0)
    if pol == "dark":
        rink = band & (sub < 110)
    else:
        rink = band & (sub > 145)
    if int(rink.sum()) < 50:
        return None, None, False
    rim = np.zeros((H, W), bool)
    rim[ry1:ry2, rx1:rx2] = rink
    return rim, pol, False


def frame_rim_distance(rim, frame):
    """Min distance from frame perimeter to rim ink (px)."""
    import cv2
    if rim is None or not rim.any():
        return None
    dist = cv2.distanceTransform((~rim).astype(np.uint8), cv2.DIST_L2, 5)
    x1, y1, x2, y2 = frame[:4]
    H, W = rim.shape
    per = np.zeros(rim.shape, bool)
    per[max(0, y1):min(H, y1 + 1), max(0, x1):min(W, x2)] = True
    per[max(0, y2 - 1):min(H, y2), max(0, x1):min(W, x2)] = True
    per[max(0, y1):min(H, y2), max(0, x1):min(W, x1 + 1)] = True
    per[max(0, y1):min(H, y2), max(0, x2 - 1):min(W, x2)] = True
    if not per.any():
        return None
    return round(float(dist[per].min()), 1)


def mask_rim_distance(rim, mask):
    import cv2
    if rim is None or not rim.any() or not mask.any():
        return None
    dist = cv2.distanceTransform((~rim).astype(np.uint8), cv2.DIST_L2, 5)
    return round(float(dist[mask].min()), 1)


def bubble_interior(bm, shape):
    """bbdiag common.bubble_interior vendored (pixel_spans or rows)."""
    bx1, by1, bx2, by2 = (int(v) for v in bm["bbox"])
    inter = np.zeros(shape, bool)
    exact = bm.get("pixel_spans")
    if exact:
        for span in exact:
            ya, yb, runs = int(span[0]), int(span[1]), span[2]
            for p, q in runs:
                inter[by1 + ya:by1 + yb, bx1 + int(p):bx1 + int(q)] = True
    else:
        from app.detector.bubble_mask import mask_row_spans
        for y in range(by1, by2):
            for a, b in mask_row_spans(bm, y):
                inter[y, int(a):int(b)] = True
    return inter


# --------------------------------------------------------------------------
# Raw model runners
# --------------------------------------------------------------------------

def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_ort_session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class RawTrio:
    def __init__(self, kiuyha_path, ctd_path, lama_path):
        import importlib.util, types
        if importlib.util.find_spec("loguru") is None:
            stub = types.ModuleType("loguru")

            class _L:
                def __getattr__(self, _):
                    return lambda *a, **k: None
            stub.logger = _L()
            sys.modules["loguru"] = stub
        if importlib.util.find_spec("fastapi") is None:
            fa = types.ModuleType("fastapi")

            class _E(Exception):
                def __init__(self, status_code=500, detail=None, **k):
                    super().__init__(detail)
                    self.status_code = status_code
                    self.detail = detail
            fa.HTTPException = _E
            sys.modules["fastapi"] = fa
        sys.path.insert(0, str(REPO))
        from app.detector.kiuyha_detector import KiuyhaTextDetector
        from app.detector import ctd_mask as cm
        from app.inpaint import lama_inpainter as li

        self.kiuyha = KiuyhaTextDetector(
            str(kiuyha_path), conf_threshold=CONF,
            session=make_ort_session(kiuyha_path))
        cm._session = make_ort_session(ctd_path)
        self.cm = cm
        li.LAMA_MODEL = Path(lama_path)
        li.LAMA_DYNAMIC_MODEL = Path(lama_path)
        inp = li.Inpainter()
        inp.lama_model_path = Path(lama_path)
        inp._prefer_dynamic = True
        inp._ensure_session()
        self.lama = inp
        self.dynamic = bool(getattr(inp, "dynamic_lama", False))
        self.wall = {"kiuyha": 0.0, "ctd": 0.0, "lama": 0.0, "lama_runs": 0}

    def frames(self, img):
        t0 = time.perf_counter()
        raw = self.kiuyha.raw_boxes(img, CONF)
        self.wall["kiuyha"] += time.perf_counter() - t0
        H, W = img.shape[:2]
        out = []
        for x1, y1, x2, y2, s in raw:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(W, int(x2)), min(H, int(y2))
            if x2 > x1 and y2 > y1:
                out.append((x1, y1, x2, y2, float(s)))
        return out

    def ctd_mask(self, img, frame):
        """Returns (mask_in_frame, mask_full_canvas, prob_full_canvas, crop_box)."""
        x1, y1, x2, y2 = frame[:4]
        H, W = img.shape[:2]
        pad = min(48, max(8, int((y2 - y1) * CTD_PAD_SHARE)))
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
        crop = img[cy1:cy2, cx1:cx2]
        t0 = time.perf_counter()
        prob = self.cm.probability(crop)
        self.wall["ctd"] += time.perf_counter() - t0
        prob_full = np.zeros((H, W), np.float32)
        prob_full[cy1:cy2, cx1:cx2] = prob
        full = prob_full > CTD_THR
        mask_in = np.zeros((H, W), bool)
        mask_in[y1:y2, x1:x2] = full[y1:y2, x1:x2]
        return mask_in, full, prob_full, (cx1, cy1, cx2, cy2)

    def lama_clean(self, img, mask):
        """Raw LaMa: group mask by 48px-proximity components, crop
        bbox+48, single/tiled forward with mask unchanged, paste
        mask pixels only."""
        import cv2
        result = img.copy()
        if mask is None or not mask.any():
            return result
        H, W = img.shape[:2]
        groups = dilate_bool(mask, LAMA_CTX // 2)
        n, lab = cv2.connectedComponents(groups.astype(np.uint8), connectivity=8)
        for gi in range(1, n):
            gmask = mask & (lab == gi)
            if not gmask.any():
                continue
            ys, xs = np.where(gmask)
            gx1 = max(0, int(xs.min()) - LAMA_CTX)
            gy1 = max(0, int(ys.min()) - LAMA_CTX)
            gx2 = min(W, int(xs.max()) + 1 + LAMA_CTX)
            gy2 = min(H, int(ys.max()) + 1 + LAMA_CTX)
            crop = img[gy1:gy2, gx1:gx2]
            local = (gmask[gy1:gy2, gx1:gx2].astype(np.uint8)) * 255
            t0 = time.perf_counter()
            if max(crop.shape[:2]) <= LAMA_SINGLE_MAX:
                painted = self.lama._lama_fill_single_dynamic(crop, local)
            else:
                painted = self.lama._lama_fill_tiled(crop, local, own=local)
            self.wall["lama"] += time.perf_counter() - t0
            self.wall["lama_runs"] += 1
            sel = local > 127
            region = result[gy1:gy2, gx1:gx2]
            region[sel] = painted[sel]
            result[gy1:gy2, gx1:gx2] = region
        return result


def overflow_stats(mask_full, frame):
    """Mask spill outside frame: raw px + anchored-component px."""
    import cv2
    x1, y1, x2, y2 = frame[:4]
    H, W = mask_full.shape
    inside = np.zeros((H, W), bool)
    inside[y1:y2, x1:x2] = True
    outside = mask_full & ~inside
    anchored = 0
    if outside.any():
        touch = dilate_bool(mask_full & inside, 2)
        n, lab = cv2.connectedComponents(mask_full.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            comp = lab == i
            if (comp & touch).any():
                anchored += int((comp & outside).sum())
    return {"overflow_raw_px": int(outside.sum()),
            "overflow_anchored_px": anchored}


def build_fix_mask(orig, mask_in, frame, rim, prob_full=None):
    """GT-free net auto-fix mask: extend to residual ink (dev>25 vs
    zone-perimeter bg) and low-threshold CTD evidence (prob>=0.08,
    the oracle recipe's halo threshold) inside frame+24 zone, clip
    off rim band (dilated 1px). Uses only model outputs + image."""
    import cv2
    x1, y1, x2, y2 = frame[:4]
    H, W = orig.shape[:2]
    zx1, zy1 = max(0, x1 - NET_ZONE_PAD), max(0, y1 - NET_ZONE_PAD)
    zx2, zy2 = min(W, x2 + NET_ZONE_PAD), min(H, y2 + NET_ZONE_PAD)
    zone = np.zeros((H, W), bool)
    zone[zy1:zy2, zx1:zx2] = True
    per = np.zeros((H, W), bool)
    per[zy1:zy1 + 6, zx1:zx2] = per[zy2 - 6:zy2, zx1:zx2] = True
    per[zy1:zy2, zx1:zx1 + 6] = per[zy1:zy2, zx2 - 6:zx2] = True
    o = orig.astype(np.float32)
    bg = np.median(o[per], axis=0) if per.sum() >= 30 else np.median(o.reshape(-1, 3), axis=0)
    dev = np.max(np.abs(o - bg), axis=2)
    ink = zone & (dev > NET_INK_DEV) & ~mask_in
    if prob_full is not None:
        ink = ink | (zone & (prob_full >= 0.08) & ~mask_in)
    # Precision band (oracle-recipe analog): extension only within
    # 19px of the raw mask, components touching dilate(mask,16).
    # Frame-wide extension floods art and LaMa smears (smoke: net
    # mask 120k vs oracle 88k, ghost stayed ~60).
    touch = dilate_bool(mask_in, 16)
    band = dilate_bool(mask_in, 19)
    keep = np.zeros((H, W), bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < 12:
            continue
        comp = lab == i
        if (comp & touch).any():
            keep |= comp
    fix = (mask_in | (keep & band)) & zone
    fix = cv2.morphologyEx(fix.astype(np.uint8), cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    fix = dilate_bool(fix, 2) & zone
    if rim is not None and rim.any():
        fix = fix & ~dilate_bool(rim, 1)
    return fix


def eval_mask_build(mask_in, mask_of, core, oracle):
    """Fixed eval mask: GT zone (core|oracle) plus mask components
    touching dilate(GT,16). Far flood components are excluded from
    the ghost denominator (their damage is scored via art metrics
    and overflow stats, not as glyph ghost)."""
    import cv2
    gt = None
    if core is not None:
        gt = core.copy()
    if oracle is not None:
        gt = oracle.copy() if gt is None else (gt | oracle)
    if gt is None or not gt.any():
        return mask_in | mask_of
    touch = dilate_bool(gt, 16)
    cand = mask_in | mask_of
    keep = np.zeros(gt.shape, bool)
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        comp = lab == i
        if (comp & touch).any():
            keep |= comp
    return gt | keep


def rim_validate(rim, core, gt_box, gray):
    """Reject glyph-outline false rims: a bubble rim's filled
    interior encloses the glyph core as a minority fill."""
    import cv2
    if rim is None or not rim.any():
        return False
    padded = np.pad(rim.astype(np.uint8), 3)
    ff = padded.copy()
    ff_mask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 2)
    interior = (ff != 2)[3:-3, 3:-3]
    inter_px = int(interior.sum())
    if inter_px < 200:
        return False
    if core is not None and core.any():
        inside = int((core & interior).sum())
        if inside < 0.9 * int(core.sum()):
            return False
        return (int(core.sum()) / inter_px) <= 0.55
    gx1, gy1, gx2, gy2 = gt_box
    cx, cy = (gx1 + gx2) // 2, (gy1 + gy2) // 2
    if not interior[cy, cx]:
        return False
    crop = gray[gy1:gy2, gx1:gx2].astype(np.float32)
    med = float(np.median(crop)) if crop.size else 128.0
    ink_px = int((np.abs(crop - med) > 40).sum())
    return (ink_px / inter_px) <= 0.55


def arm_ghost_border(orig, clean, eval_mask, rim, polarity):
    """Ghost + border metrics for one clean arm."""
    import cv2
    ev_u8 = (eval_mask.astype(np.uint8)) * 255
    sm = slice_metrics(orig, clean, ev_u8)
    gv = ghost_v3(orig, clean, eval_mask)
    out = {"ghost_pct": sm["ghost_pct"], "fringe_pct": sm["fringe_pct"],
           "resid_mean": sm["resid_mean"], "ink_px": sm["ink_px"],
           "art_grad_ratio": sm["art_grad_ratio"], "fill_dev": sm["fill_dev"],
           "grad_ratio": sm["grad_ratio"], "seam_out": sm["seam_out"],
           "gv3_residual": (gv or {}).get("residual"),
           "gv3_risk": int(bool(gv and gv["ghost_risk"])),
           "surv": None, "sector": None}
    if rim is not None:
        og = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
        cg = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        bs = border_survival(og, cg, rim, polarity)
        if bs:
            out["surv"], out["sector"] = bs["surv"], bs["sector"]
    return out


# --------------------------------------------------------------------------
# P0 runner
# --------------------------------------------------------------------------

def load_canvas(path, shape, box):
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


def run_p0(trio, data_root, series_list, out_dir, max_cases=0, eye_max=24):
    import cv2
    cases = json.loads((data_root / "p0/cases.json").read_text())["cases"]
    cases = [c for c in cases if c["series"] in series_list]
    if max_cases:
        cases = cases[:max_cases]
    rows, slice_rows, eye_jobs = [], [], []
    img_cache, frame_cache = {}, {}
    # group cases by slice for slice-level verdicts
    by_slice = {}
    for c in cases:
        by_slice.setdefault((c["series"], c["slice"]), []).append(c)

    for (series, slice_name), scases in sorted(by_slice.items()):
        sub = series if series in ("wudang", "ch124", "kunon", "busybody", "villainous") else "raw"
        img_p = data_root / "p0/slices" / sub / slice_name
        img = cv2.imread(str(img_p))
        if img is None:
            for c in scases:
                rows.append({"id": c["id"], "series": series, "slice": slice_name,
                             "stratum": c["stratum"], "error": f"slice missing {img_p}"})
            continue
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        frames = trio.frames(img)
        case_clean_raw, case_clean_net = {}, {}
        for c in scases:
            row = {"id": c["id"], "series": series, "slice": slice_name,
                   "stratum": c["stratum"], "subtype": c.get("subtype", ""),
                   "error": ""}
            try:
                gt = tuple(int(v) for v in c["box"])
                gt = (max(0, gt[0]), max(0, gt[1]), min(W, gt[2]), min(H, gt[3]))
                core = None
                if c.get("core_gt_path"):
                    core = load_canvas(data_root / "p0" / c["core_gt_path"], (H, W), gt)
                oracle = None
                if c.get("oracle_mask_path"):
                    oracle = load_canvas(data_root / "p0" / c["oracle_mask_path"], (H, W), gt)
                frame, miou = match_frame(gt, frames)
                lost = frame is None and c["stratum"] != "hard_negative"
                row.update({"gt_box": json.dumps(list(gt)), "match_iou": miou,
                            "lost": int(lost), "n_frames_slice": len(frames),
                            "frame": json.dumps(list(frame[:4])) if frame else "",
                            "frame_score": frame[4] if frame else None})
                # rim (ring components around GT box + 32)
                region = np.zeros((H, W), bool)
                region[max(0, gt[1] - 32):min(H, gt[3] + 32),
                       max(0, gt[0] - 32):min(W, gt[2] + 32)] = True
                letters = core
                rim, pol = (None, None)
                if c["stratum"] in DIALOGUE_STRATA:
                    rim, pol = rim_flood(gray, gt, core)
                    if rim is None:
                        rim, pol = rim_ring_components(gray, region, letters)
                        if rim is not None and not rim_validate(rim, core, gt, gray):
                            rim, pol = None, None
                            row["rim_rejected"] = 1
                row["rim_px"] = int(rim.sum()) if rim is not None else 0
                row["rim_polarity"] = pol or ""
                # CTD raw in matched frame
                mask_in = np.zeros((H, W), bool)
                mask_full = np.zeros((H, W), bool)
                prob_full = None
                if frame is not None:
                    mask_in, mask_full, prob_full, _cb = trio.ctd_mask(img, frame)
                row["mask_px"] = int(mask_in.sum())
                row.update(overflow_stats(mask_full, frame) if frame else
                           {"overflow_raw_px": 0, "overflow_anchored_px": 0})
                # glyph containment vs frame
                glyph_contained = None
                if core is not None and frame is not None:
                    fin = np.zeros((H, W), bool)
                    fin[frame[1]:frame[3], frame[0]:frame[2]] = True
                    out_px = int((core & ~fin).sum())
                    row["core_outside_frame_px"] = out_px
                    row["core_outside_share"] = round(out_px / max(1, int(core.sum())), 4)
                    glyph_contained = out_px == 0
                    if oracle is not None:
                        row["oracle_outside_frame_px"] = int((oracle & ~fin).sum())
                elif core is not None:
                    row["core_outside_frame_px"] = int(core.sum())
                    glyph_contained = False
                # CTD metrics vs core
                if core is not None:
                    mm = mask_iou_f1(mask_in, core)
                    row.update({f"ctd_{k}": v for k, v in mm.items()})
                    row["core_miss_px"] = int((core & ~mask_in).sum())
                    if oracle is not None:
                        halo = oracle & ~core
                        row["halo_px"] = int(halo.sum())
                        row["halo_cov"] = round(float((mask_in & halo).sum()) / max(1, int(halo.sum())), 4)
                # border predicted from mask
                if rim is not None:
                    bp = border_predicted(mask_in, rim)
                    if bp:
                        row.update(bp)
                    row["frame_rim_dist"] = frame_rim_distance(rim, frame) if frame else None
                    row["mask_rim_dist"] = mask_rim_distance(rim, mask_in)
                # oracle frame arm
                mask_of = np.zeros((H, W), bool)
                of_clean = None
                if core is not None:
                    ref = core | oracle if oracle is not None else core
                    ys, xs = np.where(ref)
                    if len(ys):
                        oframe = (max(0, int(xs.min()) - 8), max(0, int(ys.min()) - 8),
                                  min(W, int(xs.max()) + 9), min(H, int(ys.max()) + 9))
                        mask_of, _f, _p, _c = trio.ctd_mask(img, oframe)
                        mm = mask_iou_f1(mask_of, core)
                        row.update({f"ctd_of_{k}": v for k, v in mm.items()})
                        row["d_iou_of_raw"] = round(mm["iou"] - row.get("ctd_iou", 0.0), 4)
                # oracle mask arm mask (non-glow: core + fringe halo,
                # declared silver; fringe coverage is CTD's job and is
                # scored in the raw/of arms, not against LaMa here)
                mask_om = None
                if oracle is not None:
                    mask_om = oracle
                    row["om_source"] = "oracle_file"
                elif core is not None:
                    import cv2 as _cv2
                    om = dilate_bool(core, 3)
                    om = _cv2.morphologyEx(om.astype(np.uint8), _cv2.MORPH_CLOSE,
                                           _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5))) > 0
                    clip = np.zeros((H, W), bool)
                    clip[max(0, gt[1] - 24):min(H, gt[3] + 24),
                         max(0, gt[0] - 24):min(W, gt[2] + 24)] = True
                    mask_om = om & clip
                    row["om_source"] = "core_halo_silver"
                # eval mask fixed across arms (GT-anchored)
                eval_m = eval_mask_build(mask_in, mask_of, core, oracle)
                if mask_om is not None:
                    eval_m = eval_m | (mask_om & dilate_bool(eval_m, 16)) if eval_m.any() else mask_om
                if not eval_m.any():
                    eval_m = mask_in
                # LaMa arms (oracle arms N/A without core GT, e.g. villainous)
                clean_raw = trio.lama_clean(img, mask_in) if mask_in.any() else img.copy()
                m_raw = arm_ghost_border(img, clean_raw, eval_m, rim, pol)
                row.update({f"raw_{k}": v for k, v in m_raw.items()})
                if core is not None:
                    clean_of = trio.lama_clean(img, mask_of) if mask_of.any() else img.copy()
                    m_of = arm_ghost_border(img, clean_of, eval_m, rim, pol)
                    row.update({f"of_{k}": v for k, v in m_of.items()})
                    clean_om = trio.lama_clean(img, mask_om) if mask_om is not None and mask_om.any() else img.copy()
                    m_om = arm_ghost_border(img, clean_om, eval_m, rim, pol)
                    row.update({f"om_{k}": v for k, v in m_om.items()})
                else:
                    m_of = m_om = {"ghost_pct": None, "surv": None, "sector": None}
                    for pre in ("of", "om"):
                        row[f"{pre}_ghost_pct"] = None
                        row[f"{pre}_surv"] = None
                        row[f"{pre}_sector"] = None
                # verdicts
                def arm_clean(m, glyph=glyph_contained, lost_=lost):
                    return invariants_ok(lost_, glyph, m["surv"], m["sector"], m["ghost_pct"])
                raw_clean = arm_clean(m_raw)
                of_ok = invariants_ok(False, True, m_of["surv"], m_of["sector"], m_of["ghost_pct"])
                om_ok = invariants_ok(False, True, m_om["surv"], m_om["sector"], m_om["ghost_pct"])
                fp_painted = bool(frame is not None and int(mask_in.sum()) >= HARDNEG_MASK_DIRTY)
                if c["stratum"] == "hard_negative":
                    raw_clean = not fp_painted
                row["raw_clean"] = int(raw_clean)
                row["of_clean"] = int(of_ok)
                row["om_clean"] = int(om_ok)
                if core is None and not raw_clean and not lost and c["stratum"] != "hard_negative":
                    row["taxonomy"] = "unclassified_no_oracle"
                else:
                    row["taxonomy"] = classify_case(c["stratum"], lost, raw_clean, of_ok, om_ok, fp_painted)
                # rim chain flag
                chain = bool(
                    rim is not None and frame is not None
                    and (row.get("frame_rim_dist") is not None and row["frame_rim_dist"] <= RIM_CHAIN_DIST)
                    and row.get("mask_rim_px", 0) > 0
                    and (m_raw["surv"] is not None and m_raw["surv"] < SURV_MIN)
                    and (m_of["surv"] is None or m_of["surv"] >= SURV_MIN))
                row["rim_chain"] = int(chain)
                # net simulation
                net_clean = raw_clean
                row["net_applied"] = 0
                if not raw_clean and frame is not None and c["stratum"] != "hard_negative":
                    fix = build_fix_mask(img, mask_in, frame, rim, prob_full=prob_full)
                    if fix.any() and not (fix == mask_in).all():
                        clean_net = trio.lama_clean(img, fix)
                        m_net = arm_ghost_border(img, clean_net, eval_m, rim, pol)
                        row.update({f"net_{k}": v for k, v in m_net.items()})
                        row["net_mask_px"] = int(fix.sum())
                        row["net_applied"] = 1
                        net_clean = invariants_ok(False, True, m_net["surv"],
                                                  m_net["sector"], m_net["ghost_pct"])
                        if chain or row["taxonomy"] in ("frame_induced", "ctd_mask"):
                            eye_jobs.append((c["id"], img, clean_raw, clean_net, mask_in, fix, gt, row))
                row["net_clean"] = int(net_clean)
                case_clean_raw[c["id"]] = raw_clean
                case_clean_net[c["id"]] = net_clean
                rows.append(row)
                print(f"{c['id']} [{c['stratum']}] lost={int(lost)} ghost={m_raw['ghost_pct']} "
                      f"surv={m_raw['surv']} tax={row['taxonomy']} net={int(net_clean)}", flush=True)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
                print(f"{c['id']} ERROR {row['error']}", flush=True)
        # slice verdict: all dialogue/sfx cases clean + no hardneg FP
        srows = [r for r in rows if r.get("series") == series and r.get("slice") == slice_name and not r.get("error")]
        slice_rows.append({
            "series": series, "slice": slice_name, "n_cases": len(scases),
            "n_frames": len(frames),
            "raw_slice_clean": int(all(r.get("raw_clean") for r in srows)) if srows else 0,
            "net_slice_clean": int(all(r.get("net_clean") for r in srows)) if srows else 0,
            "lost_cases": sum(int(r.get("lost") or 0) for r in srows),
        })
    # eye sheets
    eye_dir = out_dir / "eye"
    eye_dir.mkdir(parents=True, exist_ok=True)
    for cid, img, craw, cnet, m1, fix, gt, row in eye_jobs[:eye_max]:
        sheet = draw_eye4(img, craw, cnet, m1, fix, gt,
                          f"{cid} tax={row.get('taxonomy')} ghost={row.get('raw_ghost_pct')}->{row.get('net_ghost_pct')} surv={row.get('raw_surv')}->{row.get('net_surv')}")
        cv2.imwrite(str(eye_dir / f"{cid}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return rows, slice_rows


def draw_eye4(img, craw, cnet, m1, fix, box, title):
    import cv2
    H, W = img.shape[:2]
    pad = 30
    x1 = max(0, box[0] - pad); y1 = max(0, box[1] - pad)
    x2 = min(W, box[2] + pad); y2 = min(H, box[3] + pad)
    o = img[y1:y2, x1:x2].copy()
    cr = craw[y1:y2, x1:x2].copy()
    cn = cnet[y1:y2, x1:x2].copy()
    ov = o.copy()
    for m, col in ((m1, (0, 220, 0)), (fix, (0, 0, 255))):
        mm = m[y1:y2, x1:x2].astype(np.uint8)
        contours, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, contours, -1, col, 1)
    for im, lab in ((o, "ORIG"), (cr, "RAW"), (cn, "NET"), (ov, "MASK g=raw r=fix")):
        cv2.rectangle(im, (box[0] - x1, box[1] - y1), (box[2] - x1, box[3] - y1), (255, 200, 0), 1)
        cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    out = np.hstack([o, cr, cn, ov])
    if out.shape[1] > 2400:
        s = 2400 / out.shape[1]
        out = cv2.resize(out, (2400, int(out.shape[0] * s)))
    cv2.putText(out, title[:150], (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------
# Chapter runner
# --------------------------------------------------------------------------

def run_chapter(trio, data_root, chapter, out_dir, max_slices=0, eye_max=12):
    import cv2
    cdir = data_root / "chapters" / chapter
    man = json.loads((cdir / "manifest_trim.json").read_text())
    pages = man["pages"]
    if max_slices:
        pages = pages[:max_slices]
    bubble_rows, slice_rows, eye_jobs = [], [], []
    for pi, pg in enumerate(pages):
        try:
            _run_chapter_page(trio, cdir, chapter, pi, pg, bubble_rows, slice_rows, eye_jobs, eye_max)
        except Exception as exc:
            slice_rows.append({"chapter": chapter, "slice": pg["slice_file"], "page": pi,
                               "error": f"{type(exc).__name__}: {exc}"})
            print(f"{chapter} {pg['slice_file']} PAGE ERROR {type(exc).__name__}: {exc}", flush=True)
    eye_dir = out_dir / "eye"
    eye_dir.mkdir(parents=True, exist_ok=True)
    for cid, img, craw, cnet, m1, fix, gt, brow in eye_jobs[:eye_max]:
        sheet = draw_eye4(img, craw, cnet, m1, fix, gt,
                          f"{cid} ghost={brow.get('raw_ghost_pct')} surv={brow.get('raw_surv')} app_surv={brow.get('app_surv')}")
        cv2.imwrite(str(eye_dir / f"{cid}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return bubble_rows, slice_rows


def _run_chapter_page(trio, cdir, chapter, pi, pg, bubble_rows, slice_rows, eye_jobs, eye_max):
    import cv2
    if True:
        img = cv2.imread(str(cdir / "slices" / pg["slice_file"]))
        if img is None:
            slice_rows.append({"chapter": chapter, "slice": pg["slice_file"],
                               "error": "slice unreadable"})
            return
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        app_clean = None
        if pg.get("appclean_file"):
            app_clean = cv2.imread(str(cdir / "appclean" / pg["appclean_file"]))
        frames = trio.frames(img)
        # CTD raw per frame
        frame_masks = []
        union = np.zeros((H, W), bool)
        for f in frames:
            mi, mf, pf, _c = trio.ctd_mask(img, f)
            frame_masks.append((f, mi, mf, pf))
            union |= mi
        clean_raw = trio.lama_clean(img, union) if union.any() else img.copy()
        boxes = pg.get("boxes") or []
        # match manifest boxes to frames
        matched_frame_idx = set()
        page_bubbles = []
        for b in boxes:
            gt = (b["x1"], b["y1"], b["x2"], b["y2"])
            frame, miou = match_frame(gt, frames)
            fidx = frames.index(frame) if frame in frames else -1
            if fidx >= 0:
                matched_frame_idx.add(fidx)
            mask_in = frame_masks[fidx][1] if fidx >= 0 else np.zeros((H, W), bool)
            mask_full = frame_masks[fidx][2] if fidx >= 0 else np.zeros((H, W), bool)
            letters = None
            if b.get("letters_file"):
                letters = load_canvas(cdir / "letters" / b["letters_file"], (H, W), gt)
            rim, pol = None, None
            bm = b.get("bubble_mask")
            if isinstance(bm, dict) and bm.get("bbox"):
                try:
                    inter = bubble_interior(bm, (H, W))
                    rim, pol = rim_from_interior(inter, gray)
                except Exception:
                    rim, pol = None, None
            if rim is None:
                rim, pol = rim_flood(gray, gt, letters)
            if rim is None:
                region = np.zeros((H, W), bool)
                region[max(0, gt[1] - 32):min(H, gt[3] + 32),
                       max(0, gt[0] - 32):min(W, gt[2] + 32)] = True
                rim, pol = rim_ring_components(gray, region, letters)
                if rim is not None and not rim_validate(rim, letters, gt, gray):
                    rim, pol = None, None
            # eval mask anchored to letters (fair to app arm: raw-mask
            # flood far from letters does not count as ghost ink)
            if letters is not None and letters.any():
                eval_m = letters | (mask_in & dilate_bool(letters, 16))
            else:
                eval_m = mask_in.copy()
            brow = {"chapter": chapter, "slice": pg["slice_file"], "page": pi,
                    "box_id": b["id"], "gt_box": json.dumps(list(gt)),
                    "semantic_type": b.get("semantic_type", ""),
                    "lost": int(frame is None), "match_iou": miou,
                    "frame": json.dumps(list(frame[:4])) if frame else "",
                    "mask_px": int(mask_in.sum()),
                    "rim_px": int(rim.sum()) if rim is not None else 0,
                    "rim_polarity": pol or "", "error": ""}
            brow.update(overflow_stats(mask_full, frame) if frame else
                        {"overflow_raw_px": 0, "overflow_anchored_px": 0})
            if rim is not None:
                bp = border_predicted(mask_in, rim)
                if bp:
                    brow.update(bp)
                bpu = border_predicted(union, rim)
                if bpu:
                    brow["union_mask_rim_px"] = bpu["mask_rim_px"]
                    brow["pred_surv_union"] = bpu["pred_surv"]
                    brow["pred_sector_union"] = bpu["pred_sector"]
                brow["frame_rim_dist"] = frame_rim_distance(rim, frame) if frame else None
                brow["mask_rim_dist"] = mask_rim_distance(rim, mask_in)
            m_raw = arm_ghost_border(img, clean_raw, eval_m, rim, pol)
            brow.update({f"raw_{k}": v for k, v in m_raw.items()})
            raw_ok = invariants_ok(frame is None, None, m_raw["surv"], m_raw["sector"], m_raw["ghost_pct"])
            brow["raw_clean"] = int(raw_ok)
            if app_clean is not None:
                m_app = arm_ghost_border(img, app_clean, eval_m, rim, pol)
                brow.update({f"app_{k}": v for k, v in m_app.items()})
                brow["app_clean"] = int(invariants_ok(False, None, m_app["surv"], m_app["sector"], m_app["ghost_pct"]))
                if m_raw["surv"] is not None and m_app["surv"] is not None:
                    brow["d_surv_app_raw"] = round(m_app["surv"] - m_raw["surv"], 4)
                brow["d_ghost_app_raw"] = round(m_app["ghost_pct"] - m_raw["ghost_pct"], 2)
            brow["_frame_idx"] = fidx
            brow["_rim"] = rim
            brow["_pol"] = pol
            brow["_eval"] = eval_m
            page_bubbles.append(brow)
        # FP frames: unmatched raw frames painting art. A frame whose
        # mask overlaps manifest letters is a split/duplicate of a
        # real text (app merged it), not an FP.
        letters_union = np.zeros((H, W), bool)
        for b in boxes:
            if b.get("letters_file"):
                lt = load_canvas(cdir / "letters" / b["letters_file"], (H, W),
                                 (b["x1"], b["y1"], b["x2"], b["y2"]))
                if lt is not None:
                    letters_union |= lt
        fp_frames = 0
        fp_mask_px = 0
        for fi, (f, mi, mf, _pf) in enumerate(frame_masks):
            if fi in matched_frame_idx or not boxes:
                continue
            if int(mi.sum()) >= FP_MASK_DIRTY and int((mi & letters_union).sum()) < 50:
                fp_frames += 1
                fp_mask_px += int(mi.sum())
        # net: fix flagged matched frames, re-clean slice from orig
        union_net = union.copy()
        net_applied = 0
        for brow in page_bubbles:
            if brow["raw_clean"] or brow["_frame_idx"] < 0:
                continue
            f = frames[brow["_frame_idx"]]
            mi = frame_masks[brow["_frame_idx"]][1]
            pf = frame_masks[brow["_frame_idx"]][3]
            fix = build_fix_mask(img, mi, f, brow["_rim"], prob_full=pf)
            if fix.any() and not (fix == mi).all():
                union_net = (union_net & ~mi) | fix
                brow["net_mask_px"] = int(fix.sum())
                net_applied += 1
        clean_net = trio.lama_clean(img, union_net) if net_applied else clean_raw
        for brow in page_bubbles:
            m_net = arm_ghost_border(img, clean_net, brow["_eval"], brow["_rim"], brow["_pol"])
            brow.update({f"net_{k}": v for k, v in m_net.items()})
            brow["net_clean"] = int(invariants_ok(brow["lost"] == 1, None,
                                                  m_net["surv"], m_net["sector"], m_net["ghost_pct"]))
            brow["net_applied"] = int(net_applied > 0 and brow["raw_clean"] == 0 and brow["_frame_idx"] >= 0)
            # rim chain (chapter form): frame sat vien + mask tran + raw border fail
            brow["rim_chain"] = int(bool(
                brow.get("frame_rim_dist") is not None and brow["frame_rim_dist"] <= RIM_CHAIN_DIST
                and brow.get("mask_rim_px", 0) > 0
                and brow.get("raw_surv") is not None and brow["raw_surv"] < SURV_MIN))
            for k in ("_frame_idx", "_rim", "_pol", "_eval"):
                brow.pop(k, None)
            bubble_rows.append(brow)
        # slice verdicts
        if boxes:
            raw_slice = int(all(b["raw_clean"] for b in page_bubbles) and fp_frames == 0)
            net_slice = int(all(b["net_clean"] for b in page_bubbles) and fp_frames == 0)
            app_slice = None
            if app_clean is not None:
                app_slice = int(all(b.get("app_clean", 0) for b in page_bubbles))
        else:
            # showcase chapters without manifest boxes: slice clean =
            # no FP-style painting damage measurable; use ghost on union
            sm = slice_metrics(img, clean_raw, (union.astype(np.uint8)) * 255) if union.any() else {"ghost_pct": 0.0}
            raw_slice = int(sm["ghost_pct"] <= GHOST_MAX_PCT)
            smn = slice_metrics(img, clean_net, (union_net.astype(np.uint8)) * 255) if union_net.any() else {"ghost_pct": 0.0}
            net_slice = int(smn["ghost_pct"] <= GHOST_MAX_PCT)
            app_slice = None
        slice_rows.append({
            "chapter": chapter, "slice": pg["slice_file"], "page": pi,
            "n_frames": len(frames), "n_boxes": len(boxes),
            "lost_boxes": sum(int(b["lost"]) for b in page_bubbles),
            "fp_frames": fp_frames, "fp_mask_px": fp_mask_px,
            "raw_slice_clean": raw_slice, "net_slice_clean": net_slice,
            "app_slice_clean": app_slice, "net_applied_frames": net_applied,
            "error": ""})
        print(f"{chapter} {pg['slice_file']} frames={len(frames)} boxes={len(boxes)} "
              f"raw_clean={raw_slice} net={net_slice} app={app_slice}", flush=True)
        if boxes and not raw_slice and len(eye_jobs) < eye_max:
            bad = [b for b in page_bubbles if not b["raw_clean"]]
            if bad:
                b0 = bad[0]
                gt = tuple(json.loads(b0["gt_box"]))
                eye_jobs.append((f"{chapter}-{pg['slice_file']}-{b0['box_id']}", img,
                                 clean_raw, clean_net, union, union_net, gt, b0))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def write_csv(rows, path):
    if not rows:
        Path(path).write_text("")
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rate(rows, key):
    vals = [r.get(key) for r in rows if r.get(key) is not None and not r.get("error")]
    if not vals:
        return None
    return round(float(np.mean([float(v) for v in vals])), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--kiuyha-onnx", default="")
    ap.add_argument("--ctd-onnx", default="")
    ap.add_argument("--lama-onnx", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--max-slices", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.shard not in SHARDS:
        ap.error(f"--shard must be one of {sorted(SHARDS)}")
    data_root = Path(args.data_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md5s = {"kiuyha": md5_of(args.kiuyha_onnx), "ctd": md5_of(args.ctd_onnx),
            "lama": md5_of(args.lama_onnx)}
    print(f"md5s={md5s}", flush=True)
    assert md5s["kiuyha"] == KIUYHA_MD5, md5s
    assert md5s["ctd"] == CTD_MD5, md5s
    assert md5s["lama"] == LAMA_MD5, md5s
    trio = RawTrio(args.kiuyha_onnx, args.ctd_onnx, args.lama_onnx)
    print(f"lama dynamic={trio.dynamic}", flush=True)
    spec = SHARDS[args.shard]
    summary = {"shard": args.shard, "md5s": md5s, "lama_dynamic": trio.dynamic,
               "constants": {"conf": CONF, "ctd_thr": CTD_THR,
                             "surv_min": SURV_MIN, "sector_min": SECTOR_MIN,
                             "ghost_max_pct": GHOST_MAX_PCT}}
    if spec["kind"] == "p0":
        rows, slice_rows = run_p0(trio, data_root, spec["series"], out_dir,
                                  max_cases=args.max_cases)
        write_csv(rows, out_dir / "per_case.csv")
        write_csv(slice_rows, out_dir / "per_slice.csv")
        usable = [r for r in rows if not r.get("error")]
        from collections import Counter
        summary.update({
            "n_cases": len(rows), "n_usable": len(usable),
            "n_slices": len(slice_rows),
            "raw_slice_clean_rate": rate(slice_rows, "raw_slice_clean"),
            "net_slice_clean_rate": rate(slice_rows, "net_slice_clean"),
            "raw_case_clean_rate": rate(usable, "raw_clean"),
            "net_case_clean_rate": rate(usable, "net_clean"),
            "taxonomy": dict(Counter(r.get("taxonomy") for r in usable)),
            "rim_chain_cases": sum(int(r.get("rim_chain") or 0) for r in usable),
            "lost_cases": sum(int(r.get("lost") or 0) for r in usable),
        })
    else:
        all_b, all_s = [], []
        for ch in spec["chapters"]:
            b, s = run_chapter(trio, data_root, ch, out_dir, max_slices=args.max_slices)
            all_b.extend(b)
            all_s.extend(s)
        write_csv(all_b, out_dir / "per_bubble.csv")
        write_csv(all_s, out_dir / "per_slice.csv")
        usable_s = [r for r in all_s if not r.get("error")]
        summary.update({
            "n_slices": len(all_s), "n_bubbles": len(all_b),
            "raw_slice_clean_rate": rate(usable_s, "raw_slice_clean"),
            "net_slice_clean_rate": rate(usable_s, "net_slice_clean"),
            "app_slice_clean_rate": rate(usable_s, "app_slice_clean"),
            "raw_bubble_clean_rate": rate(all_b, "raw_clean"),
            "net_bubble_clean_rate": rate(all_b, "net_clean"),
            "app_bubble_clean_rate": rate(all_b, "app_clean"),
            "rim_chain_bubbles": sum(int(r.get("rim_chain") or 0) for r in all_b),
            "lost_boxes": sum(int(r.get("lost") or 0) for r in all_b),
        })
    summary["wall"] = {k: round(v, 1) if isinstance(v, float) else v
                       for k, v in trio.wall.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    md = ["# Raw trio shard summary", "", "```json",
          json.dumps(summary, indent=1, ensure_ascii=False), "```", ""]
    (out_dir / "SUMMARY.md").write_text("\n".join(md))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
