"""CTD v4 two-heads embedded eval — NEW GATE (advisor spec, 2026-12-14).

Runs in the SAME workflow as the v4 train (user rule 2026-12-13: every
train run evals itself in-workflow, no separate eval dispatch). Compares
FOUR arms, paired in-run (same app code, same boxes, same ink proxy):

  champ_old   champion phe_hn06v2_s0, old decode (thr 0.30, T 1.0)
  champ_a1    champion + A1 decode (thr 0.35, T 0.75, rescue Rb,
              suppressor S3)  <- the spec baseline ("gate so champion+A1")
  v4          two-head candidate, union decode (per-head thresholds
              thrA/thrB chosen on VAL only, class-aware suppressor)
  v4_a1       two-head candidate, A1 decode on p_union = max(pA, pB)

Candidate ONNX must emit 2 channels [1,2,H,W] (head A / head B). A 1ch
candidate is duplicated to both heads with a loud warning (smoke path).
Head routing (Worker A, frozen): A={dialogue,narration,dialogue_edge,
small,flatwhite}, B={sfx,sfx_hollow,glow,glow_real,credits,harvest_pos,
other}, AB={single,sfx_shadow} (both heads supervised), NEG={hard_negative,
negative,screentone,glow_neg}. Inference: max(A,B) with per-head
thresholds. Override with --head-map JSON or <candidate>.heads.json.

Val cannot gate this model (Worker A: val supervised-A = 16 entries, 0
real; real-SFX val = 0). Per-box SFX metrics therefore live on the
chapter gates (604 boxes with worker-b text/art + dialogue/sfx_sign
labels) and pixel-recall gates on raw held-out22 GT crops. Val is used
for glow subsets + credits/harvest_pos diagnostics + threshold sweep.

Chapter boxes have NO GT pixel mask. Per-box SFX recall uses the frozen
worker-b ink proxy as denominator: ink = (champ p>0.5) | (v3_s0 p>0.5)
on the app-merged prob, recomputed in-run from --v3-proxy and verified
px-exact against boxes_labeled.csv ink_proxy_px. Proxy bias (known,
reported, not hidden): the proxy contains art streaks the champion
seeds on, so proxy recall is optimistic where the proxy is thin and
penalizes arms that correctly ignore champ's art seeds; raw GT
aggregate is reported alongside as the unbiased pixel anchor.
  recall_proxy(box) = |seed ∩ ink| / |ink|      (ink>0 boxes only;
  ink==0 boxes are "proxy-blind": excluded, counted, eye-sheeted).
  Seed-based, not grown-based: grown expands over the proxy by
  construction (published grown-based P10 = 0.60-0.69 for every arm —
  toothless at bar 0.25); grown-based recall is reported secondarily.

NEW GATE (hard, per candidate arm; see worker-c.md for full definitions):
  lost_dialogue == 0        chapter dialogue boxes (331) with seed_px == 0
  sfx_frac_recall03 >= 0.95 chapter SFX boxes (221) with recall_proxy>=0.3
                            (box coverage seed>=max(50,2% area) reported too)
  sfx_agg_raw >= 0.40       raw held-out SFX px-weighted GT recall (9 crops;
                            target 0.42; chapter proxy aggregate reported)
  sfx_p10_proxy >= 0.25     P10 of per-box recall_proxy over chapter SFX
                            boxes (raw GT P10 n=9 reported alongside)
  swelling <= 80            worker-b definition: text boxes with grown
                            outside dilate(ink,11) > max(300, 50% ink) —
                            comparable to published champ 114 / v3 79 / A1 58
  seed0_text_chapters <= champ_a1   (paired, 382 text boxes)
  ch124_seed0 <= 6          raw seed0 over 180 ch124 boxes
  glow_raw >= 0.05          raw px-weighted glow recall (5 GT crops)
  fp_raw <= 0.05            raw px-weighted FP (22 real crops)

Threshold protocol: thrA/thrB are swept on raw held-out22 + val glow
subsets ONLY, frozen, then chapter gates are measured once. Chapter
boxes are never used for selection. Known tradeoff: raw22 metrics are
mildly optimistic after tuning on them; the chapter gates (604 boxes)
remain the untouched holdout that decides the verdict, and the sweep
grid is coarse (7x7) with hard feasibility constraints.

v4+A1 decode order (explicit): per-head thresholds first ->
p_union = max(clip(pA*0.3/thrA), clip(pB*0.3/thrB)) (merged at
THRESHOLD=0.35) -> temperature T=0.75 -> seed = p_T>0.35 ->
_faint_letters -> _line_art -> suppressor S3 -> rescue Rb on
p_union>0.03 (empty-seed only) -> grown.

Chapter adapter: app ctd_mask reads 1ch. The rig monkeypatches
cm._prob to return the normalized union prob
  p_norm = max(pA * 0.30/thrA, pB * 0.30/thrB)   (clipped to [0,1])
so cm.probability() (V6 merge, branch logic) and the seed pipeline
(seed = prob > 0.30 -> _faint_letters -> _line_art) run the exact app
path; seed = union of the two heads by construction. Seed/grown are
computed with the A1 replica (phase3b final_seed + grown_from_seed,
REACH_ROUNDS=0) so suppressor/rescue can sit between seed and grown;
an equivalence check against cm.letter_mask runs on a box subset.

Outputs in --out-dir: per_box.csv, raw_per_crop.csv, val_per_crop.csv,
threshold_sweep.csv, gates.csv, gates.json, summary.md, sheets/*.jpg,
run_meta.json, cache/ (per-box merged probs, uint16 npz).
Exit 0 iff the gates table was produced (a failed gate is a result).

Usage:
  eval_twoheads.py --candidate v4.onnx --candidate-name v4_s0 \
      --pkg ctd-eval-pkg --dataset-dir dataset-v4 --out-dir eval_twoheads \
      [--app-dir .] [--labels boxes_labeled.csv] [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ------------------------------------------------------------------ constants
EPS = 1e-6
HEADLINE_THR = 0.30          # app THRESHOLD knob value the union normalizes to
A1_THR, A1_T = 0.35, 0.75
RESCUE_RB = {"thr": 0.03, "A": 30, "G": 0.10, "P": 0.0, "K": 1, "Atot": 50}
SUPP_S3 = {"A": 300, "P": 0.55, "G": 0.15}
SUPP_S3_B = {"A": 150, "P": 0.45, "G": 0.10}   # gentler for SFX-dominant comps
SWEEP_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
DEFAULT_HEAD_MAP = {
    "A": ["dialogue", "narration", "dialogue_edge", "small", "flatwhite"],
    "B": ["sfx", "sfx_hollow", "glow", "glow_real", "credits",
          "harvest_pos", "other"],
    "AB": ["single", "sfx_shadow"],
    "NEG": ["hard_negative", "negative", "screentone", "glow_neg"],
}
SFX_TYPES = ("sfx", "sfx_shadow", "sfx_hollow")
ARMS = ("champ_old", "champ_a1", "v4", "v4_a1")
BASELINE_ARM = "champ_a1"
GATE = {
    "lost_dialogue_max": 0,
    "sfx_box_coverage_min": 0.95,
    "sfx_agg_raw_min": 0.40,
    "sfx_agg_raw_target": 0.42,
    "sfx_p10_min": 0.25,
    "swelling_max": 80,
    "ch124_seed0_max": 6,
    "glow_raw_min": 0.05,
    "fp_raw_max": 0.05,
}


def md5_of(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def temp(p: np.ndarray, T: float) -> np.ndarray:
    if T == 1.0:
        return p
    pc = np.clip(p, EPS, 1 - EPS)
    return 1.0 / (1.0 + np.exp(-np.log(pc / (1 - pc)) / T))


def grad_map(crop: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0),
                    cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1))


def comp_feats(mask: np.ndarray, p: np.ndarray, grad: np.ndarray):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        m = labels == i
        out.append({"id": i, "area": int(stats[i, cv2.CC_STAT_AREA]),
                    "mean_p": float(p[m].mean()), "max_p": float(p[m].max()),
                    "core_frac": float((p[m] > 0.8).mean()),
                    "grad_frac": float((grad[m] > 60).mean())})
    return labels, out


def supp_drop(f: dict, s: dict) -> bool:
    return (f["area"] < s["A"] and f["mean_p"] < s["P"]
            and f["grad_frac"] < s["G"])


def rescue_keep_ids(feats: list, r: dict) -> list:
    keep = [f for f in feats
            if f["area"] >= r["A"] and f["grad_frac"] >= r["G"]
            and f["mean_p"] >= r["P"]]
    if len(keep) >= r.get("K", 1) and \
            sum(f["area"] for f in keep) >= r.get("Atot", 0):
        return [f["id"] for f in keep]
    return []


# ------------------------------------------------------- pure metric functions
# These operate on flat per-box records (one dict per box, per-arm fields
# f"{arm}_seed" etc.) — the exact shape of worker-b boxes_labeled.csv, so
# validate_published.py exercises the identical code on published data.

def cov_class(seed_px: int, box_area: int) -> str:
    """covered iff seed >= max(50, 2% box_area); lost iff seed == 0."""
    if seed_px == 0:
        return "lost"
    return "covered" if seed_px >= max(50, 0.02 * box_area) else "partial"


def _seed0(rs, arm):
    return sum(1 for r in rs if r[f"{arm}_seed"] == 0)


def box_metrics(records: list, arm: str) -> dict:
    """All chapter-box metrics for one arm from flat records."""
    text = [r for r in records if r["label"] == "text"]
    art = [r for r in records if r["label"] == "art"]
    dia = [r for r in text if r["subclass"] == "dialogue"]
    sfx = [r for r in text if r["subclass"] == "sfx_sign"]
    ch = [r for r in records if r["gate"] == "chapters"]
    x124 = [r for r in records if r["gate"] == "ch124"]
    ch_text = [r for r in ch if r["label"] == "text"]
    x_text = [r for r in x124 if r["label"] == "text"]

    def cls_counts(rs):
        out = {"covered": 0, "partial": 0, "lost": 0,
               "partial_list": [], "lost_list": []}
        for r in rs:
            c = cov_class(r[f"{arm}_seed"], r["box_area"])
            out[c] += 1
            if c in ("partial", "lost"):
                out[f"{c}_list"].append(r["i"])
        return out

    dia_c, sfx_c = cls_counts(dia), cls_counts(sfx)

    def proxy_stats(rs):
        """Per-box recall vs frozen ink proxy. PRIMARY (gated) is seed-based
        |seed ∩ ink| / |ink| — grown-based recall saturates (grown expands
        over the proxy by construction; published grown-based P10 is
        0.60-0.69 for every arm, toothless at bar 0.25). Grown-based is
        reported secondarily. ink==0 boxes are proxy-blind."""
        recs, grecs, blind = [], [], []
        hit = ghit = ink_tot = 0
        for r in rs:
            ink = r["ink_proxy_px"]
            if ink <= 0:
                blind.append(r["i"])
                continue
            gh = r.get(f"{arm}_ink_hit_px")
            if gh is None:
                gh = ink - r[f"{arm}_ghost_px"]
            sh = r.get(f"{arm}_seed_hit_px", gh)
            recs.append(sh / ink)
            grecs.append(gh / ink)
            hit += sh
            ghit += gh
            ink_tot += ink
        return {"agg": (hit / ink_tot) if ink_tot else None,
                "p10": p10(recs), "frac_ge03": frac_ge(recs, 0.3),
                "grown_agg": (ghit / ink_tot) if ink_tot else None,
                "grown_p10": p10(grecs), "grown_frac_ge03": frac_ge(grecs, 0.3),
                "recalls": recs, "blind": blind, "n": len(recs)}

    sfx_proxy = proxy_stats(sfx)
    dia_proxy = proxy_stats(dia)
    swell, ghost, miss = [], [], []
    for r in text:
        ink = r["ink_proxy_px"]
        if r[f"{arm}_swell_px"] > max(300, 0.5 * max(ink, 1)):
            swell.append(r["i"])
        if ink > 0 and r[f"{arm}_ghost_px"] > max(100, 0.15 * ink):
            ghost.append(r["i"])
        if ink > 0 and r[f"{arm}_ghost_px"] > 0.35 * ink:
            miss.append(r["i"])
    return {
        "n_boxes": len(records), "n_text": len(text),
        "n_dialogue": len(dia), "n_sfx": len(sfx),
        "seed0_all": _seed0(records, arm),
        "chapters_seed0_all": _seed0(ch, arm),
        "chapters_seed0_text": _seed0(ch_text, arm),
        "chapters_n_text": len(ch_text),
        "ch124_seed0_all": _seed0(x124, arm),
        "ch124_seed0_text": _seed0(x_text, arm),
        "ch124_n_text": len(x_text),
        "lost_dialogue": dia_c["lost"],
        "dialogue_partial": dia_c["partial"],
        "dialogue_partial_list": dia_c["partial_list"],
        "dialogue_lost_list": dia_c["lost_list"],
        "sfx_covered": sfx_c["covered"], "sfx_partial": sfx_c["partial"],
        "sfx_lost": sfx_c["lost"],
        "sfx_partial_list": sfx_c["partial_list"],
        "sfx_lost_list": sfx_c["lost_list"],
        "sfx_box_coverage": (sfx_c["covered"] / len(sfx)) if sfx else None,
        "sfx_agg_proxy": sfx_proxy["agg"],
        "sfx_p10_proxy": sfx_proxy["p10"],
        "sfx_frac_recall03": sfx_proxy["frac_ge03"],
        "sfx_grown_agg_proxy": sfx_proxy["grown_agg"],
        "sfx_grown_p10_proxy": sfx_proxy["grown_p10"],
        "sfx_grown_frac_recall03": sfx_proxy["grown_frac_ge03"],
        "sfx_proxy_blind": sfx_proxy["blind"],
        "sfx_proxy_n": sfx_proxy["n"],
        "dia_agg_proxy": dia_proxy["agg"],
        "dia_p10_proxy": dia_proxy["p10"],
        "swelling_boxes": len(swell), "swelling_list": swell,
        "ghost_boxes": len(ghost), "ghost_list": ghost,
        "mask_miss_text": len(miss), "mask_miss_list": miss,
        "false_grown_art_px": sum(r[f"{arm}_grown"] for r in art),
        "art_seeded": sum(1 for r in art if r[f"{arm}_seed"] > 0),
        "grown_chapters": sum(r[f"{arm}_grown"] for r in ch),
        "grown_ch124": sum(r[f"{arm}_grown"] for r in x124),
        "seed_px_total": sum(r[f"{arm}_seed"] for r in records),
        "rescued": sum(int(r.get(f"{arm}_rescued", 0)) for r in records),
        "suppressed": sum(int(r.get(f"{arm}_suppressed", 0)) for r in records),
    }


def _pxw(rs, cov_key="cov"):
    rs = [r for r in rs if r.get(cov_key) is not None]
    den = sum(r["mask_px"] for r in rs)
    return (sum(r[cov_key] * r["mask_px"] for r in rs) / den) if den else None


def _pxw_fp(rs):
    den = sum(r["crop_px"] - r["mask_px"] for r in rs)
    return (sum(r["fp"] * (r["crop_px"] - r["mask_px"]) for r in rs) / den
            if den else None)


def p10(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, 10)) if xs else None


def frac_ge(xs, thr: float = 0.3) -> float | None:
    xs = [x for x in xs if x is not None]
    return (sum(1 for x in xs if x >= thr) / len(xs)) if xs else None


def raw_metrics(crops: list) -> dict:
    """crops: per-crop dicts with id/type/subset/mask_px/crop_px/cov/fp
    for ONE arm (cov/fp already decoded)."""
    r22 = [r for r in crops if set(r["subset"]) & {"newGT24", "hayai4"}]
    tone = [r for r in crops if r["type"] == "screentone"]
    d = {"n_real22": len(r22)}
    for typ in ("sfx", "dialogue", "glow", "narration"):
        sub = [r for r in r22 if r["type"] == typ]
        d[f"{typ}_cov"] = _pxw(sub)
        d[f"{typ}_n"] = len(sub)
        d[f"{typ}_recalls"] = [r["cov"] for r in sub]
    vals = [d[f"{t}_cov"] for t in ("sfx", "dialogue", "glow", "narration")
            if d[f"{t}_cov"] is not None]
    d["ALL_cov"] = float(np.mean(vals)) if vals else None
    d["FP"] = _pxw_fp(r22)
    d["tone_FP"] = _pxw_fp(tone)
    d["sfx_p10_raw"] = p10(d["sfx_recalls"])
    d["sfx_frac_ge03_raw"] = frac_ge(d["sfx_recalls"])
    return d


def val_metrics(crops: list) -> dict:
    """crops: val per-crop dicts (type/group/mask_px/crop_px/cov/fp)."""
    subsets = {
        "glow_synth": [r for r in crops if r.get("group") == "synth_glow2"
                       and r["type"] == "glow"],
        "glow_real": [r for r in crops if r["type"] == "glow_real"],
        "glow_neg": [r for r in crops if r["type"] == "glow_neg"],
        "glow_old": [r for r in crops if r["type"] == "glow"
                     and r.get("group") != "synth_glow2"],
        "sfx": [r for r in crops if r["type"] in SFX_TYPES],
        "dialogue": [r for r in crops
                     if r["type"] in ("dialogue", "narration")],
        "neg": [r for r in crops
                if r["type"] in ("hard_negative", "negative", "glow_neg")],
    }
    d = {}
    for name, rs in subsets.items():
        d[name] = {"n": len(rs), "cov": _pxw(rs), "FP": _pxw_fp(rs),
                   "recalls": [r["cov"] for r in rs]}
    d["FP_all"] = _pxw_fp(crops)
    d["sfx_p10"] = p10(d["sfx"]["recalls"])
    d["sfx_frac_ge03"] = frac_ge(d["sfx"]["recalls"])
    return d


def build_gates(arm_box: dict, arm_raw: dict, base_box: dict) -> list:
    """Hard gates for one candidate arm vs the champ_a1 baseline box metrics."""
    def g(name, val, bar, ok, note=""):
        return {"gate": name, "value": val, "bar": bar,
                "pass": bool(ok) if ok is not None else None, "note": note}
    sfx_agg = arm_raw.get("sfx_cov")
    frac03 = arm_box.get("sfx_frac_recall03")
    p10p = arm_box.get("sfx_p10_proxy")
    return [
        g("lost_dialogue==0", arm_box["lost_dialogue"], 0,
          arm_box["lost_dialogue"] == 0,
          f"of {arm_box['n_dialogue']} dialogue boxes; "
          f"partial={arm_box['dialogue_partial']}"),
        g("sfx_frac_recall03>=0.95",
          round(frac03, 4) if frac03 is not None else None, 0.95,
          frac03 is not None and frac03 >= 0.95,
          f"chapter SFX boxes with recall_proxy>=0.3 "
          f"(n={arm_box.get('sfx_proxy_n')}, blind="
          f"{len(arm_box.get('sfx_proxy_blind', []))}); box coverage="
          f"{arm_box['sfx_covered']}/{arm_box['n_sfx']}"),
        g("sfx_agg_raw>=0.40", round(sfx_agg, 4) if sfx_agg is not None
          else None, 0.40,
          sfx_agg is not None and sfx_agg >= GATE["sfx_agg_raw_min"],
          f"px-weighted GT, {arm_raw.get('sfx_n')} crops; target "
          f"{GATE['sfx_agg_raw_target']}; chapter proxy agg="
          f"{arm_box.get('sfx_agg_proxy')}"),
        g("sfx_p10_proxy>=0.25",
          round(p10p, 4) if p10p is not None else None, 0.25,
          p10p is not None and p10p >= GATE["sfx_p10_min"],
          f"P10 per-box recall_proxy, chapter SFX n="
          f"{arm_box.get('sfx_proxy_n')}; raw GT P10="
          f"{arm_raw.get('sfx_p10_raw')}"),
        g("swelling<=80", arm_box["swelling_boxes"], 80,
          arm_box["swelling_boxes"] <= GATE["swelling_max"],
          "worker-b def, frozen ink proxy champ|v3>0.5 "
          "(published champ 114 / A1 58)"),
        g("seed0_text_chapters<=champ_a1", arm_box["chapters_seed0_text"],
          base_box["chapters_seed0_text"],
          arm_box["chapters_seed0_text"] <= base_box["chapters_seed0_text"],
          f"of {arm_box['chapters_n_text']} text boxes (paired)"),
        g("ch124_seed0<=6", arm_box["ch124_seed0_all"], 6,
          arm_box["ch124_seed0_all"] <= GATE["ch124_seed0_max"],
          f"text-weighted ch124 seed0={arm_box['ch124_seed0_text']}"
          f"/{arm_box['ch124_n_text']}"),
        g("glow_raw>=0.05",
          round(arm_raw["glow_cov"], 4) if arm_raw.get("glow_cov")
          is not None else None, 0.05,
          arm_raw.get("glow_cov") is not None
          and arm_raw["glow_cov"] >= GATE["glow_raw_min"],
          f"px-weighted, {arm_raw.get('glow_n')} GT crops"),
        g("fp_raw<=0.05",
          round(arm_raw["FP"], 4) if arm_raw.get("FP") is not None
          else None, 0.05,
          arm_raw.get("FP") is not None
          and arm_raw["FP"] <= GATE["fp_raw_max"],
          "px-weighted over 22 real crops"),
    ]


# axis comparison tolerances (candidate vs champ_a1): |delta| within tol = tie
AXIS_TOL = {"sfx_agg": 0.02, "sfx_box_coverage": 0.01, "sfx_p10": 0.03,
            "glow": 0.005, "fp": 0.005, "swelling": 5, "ghost": 5,
            "mask_miss": 3, "dialogue_partial": 0, "grown_rel": 0.02}


def axis_table(cand: dict, base: dict) -> list:
    """cand/base: merged metric dicts (box+raw+val+p10). Returns rows
    (axis, cand, base, verdict in win/tie/loss)."""
    spec = [
        ("lost_dialogue", "lost_dialogue", False, 0),
        ("dialogue_partial", "dialogue_partial", False,
         AXIS_TOL["dialogue_partial"]),
        ("sfx_agg_raw", "sfx_cov", True, AXIS_TOL["sfx_agg"]),
        ("sfx_agg_proxy", "sfx_agg_proxy", True, AXIS_TOL["sfx_agg"]),
        ("sfx_frac_recall03", "sfx_frac_recall03", True,
         AXIS_TOL["sfx_box_coverage"]),
        ("sfx_box_coverage", "sfx_box_coverage", True,
         AXIS_TOL["sfx_box_coverage"]),
        ("sfx_p10_proxy", "sfx_p10_proxy", True, AXIS_TOL["sfx_p10"]),
        ("glow_raw", "glow_cov", True, AXIS_TOL["glow"]),
        ("fp_raw", "FP", False, AXIS_TOL["fp"]),
        ("swelling", "swelling_boxes", False, AXIS_TOL["swelling"]),
        ("ghost_boxes", "ghost_boxes", False, AXIS_TOL["ghost"]),
        ("mask_miss_text", "mask_miss_text", False, AXIS_TOL["mask_miss"]),
        ("seed0_text_chapters", "chapters_seed0_text", False, 0),
        ("ch124_seed0", "ch124_seed0_all", False, 0),
    ]
    rows = []
    for axis, key, hib, tol in spec:
        c, b = cand.get(key), base.get(key)
        if c is None or b is None:
            rows.append((axis, c, b, "n/a"))
            continue
        delta = (c - b) if hib else (b - c)   # >0 means candidate better
        verdict = "win" if delta > tol else ("loss" if delta < -tol else "tie")
        rows.append((axis, c, b, verdict))
    cg = cand.get("grown_chapters", 0) + cand.get("grown_ch124", 0)
    bg = base.get("grown_chapters", 0) + base.get("grown_ch124", 0)
    if bg:
        rel = (bg - cg) / bg
        rows.append(("grown_total", cg, bg,
                     "win" if rel > AXIS_TOL["grown_rel"] else
                     ("loss" if rel < -AXIS_TOL["grown_rel"] else "tie")))
    return rows


def verdict_for(gates: list, axes: list) -> str:
    """WIN / WIN_WITH_CAVEATS / NEAR_MISS / FAIL for one candidate arm."""
    fails = [x for x in gates if x["pass"] is False]
    losses = [a for a in axes if a[3] == "loss"]
    wins = [a for a in axes if a[3] == "win"]
    if not fails:
        if not losses and wins:
            return "WIN"
        return "WIN_WITH_CAVEATS"
    if len(fails) == 1:
        f = fails[0]
        near = {
            "sfx_agg_raw>=0.40": lambda v: v is not None and v >= 0.38,
            "sfx_p10_proxy>=0.25": lambda v: v is not None and v >= 0.22,
            "sfx_frac_recall03>=0.95": lambda v: v is not None and v >= 0.94,
            "swelling<=80": lambda v: v is not None and v <= 88,
            "glow_raw>=0.05": lambda v: v is not None and v >= 0.045,
            "fp_raw<=0.05": lambda v: v is not None and v <= 0.055,
            "ch124_seed0<=6": lambda v: v is not None and v <= 7,
        }
        if f["gate"] in near and near[f["gate"]](f["value"]):
            return "NEAR_MISS"
    return "FAIL"


# ------------------------------------------------------------------ ONNX probs
def make_session(path: Path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts,
                                providers=["CPUExecutionProvider"])
    shape = sess.get_outputs()[0].shape
    nch = shape[1] if len(shape) > 1 and isinstance(shape[1], int) else None
    return sess, nch


def prob_at(sess, img_bgr, scale, nch):
    """eval_full raw-protocol replica (pad64 REFLECT, RGB/255).
    Returns (C,H,W) float32; 1ch sessions are duplicated to 2ch."""
    h, w = img_bgr.shape[:2]
    im = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA) if scale != 1 else img_bgr
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64,
                            cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
         .transpose(2, 0, 1)[None] / 255).astype(np.float32)
    out = sess.run(None, {"images": x})[0][0][:, :ih, :iw]
    if out.shape[0] == 1:
        out = np.concatenate([out, out], axis=0)
    if scale != 1:
        out = np.stack([cv2.resize(out[c], (w, h))
                        for c in range(out.shape[0])])
    return out


def raw_probs(sess, img, nch):
    """(2,H,W) max over scales 1.0 + 0.5 (raw protocol)."""
    return np.maximum(prob_at(sess, img, 1.0, nch),
                      prob_at(sess, img, 0.5, nch))


# ------------------------------------------------------------------ decoders
def decode_a1_raw(p, grad):
    """A1 decode on a raw crop prob (wb_compute.raw_pred semantics)."""
    pT = temp(p, A1_T)
    pred = pT > A1_THR
    if pred.any():
        labels, fs = comp_feats(pred, pT, grad)
        drop = [f["id"] for f in fs if supp_drop(f, SUPP_S3)]
        if drop:
            pred = pred & ~np.isin(labels, drop)
    if not pred.any():
        cand = p > RESCUE_RB["thr"]
        if cand.any():
            labels, fs = comp_feats(cand, p, grad)
            keep = rescue_keep_ids(fs, RESCUE_RB)
            if keep:
                pred = np.isin(labels, keep)
    return pred


def suppress_class_aware(seed, p_norm, pA_n, pB_n, grad):
    """S3 inherited; SFX-dominant (B) components get the gentler S3B rule.
    Returns (seed, n_suppressed, n_suppressed_b)."""
    if not seed.any():
        return seed, 0, 0
    labels, fs = comp_feats(seed, p_norm, grad)
    drop, drop_b = [], 0
    for f in fs:
        m = labels == f["id"]
        b_dom = float((pB_n[m] >= pA_n[m]).mean()) > 0.5
        if supp_drop(f, SUPP_S3_B if b_dom else SUPP_S3):
            drop.append(f["id"])
            drop_b += int(b_dom)
    if drop:
        seed = seed & ~np.isin(labels, drop)
    return seed, len(drop), drop_b


def decode_twoheads_raw(pA, pB, thrA, thrB, grad):
    pA_n = np.clip(pA * (HEADLINE_THR / thrA), 0, 1)
    pB_n = np.clip(pB * (HEADLINE_THR / thrB), 0, 1)
    p_norm = np.maximum(pA_n, pB_n)
    pred = p_norm > HEADLINE_THR
    pred, _, _ = suppress_class_aware(pred, p_norm, pA_n, pB_n, grad)
    return pred


def crop_cov_fp(pred, mask):
    cov = float(pred[mask].mean()) if mask.any() else None
    fp = float(pred[~mask].mean()) if (~mask).any() else None
    return cov, fp


# ------------------------------------------- threshold sweep (raw22 + val glow)
def sweep_thresholds(raw_probs_list, val_glow_probs, champ_ref):
    """Grid-sweep (thrA, thrB) on raw held-out22 + val glow subsets ONLY
    (coordinator protocol; chapter boxes never tune). raw_probs_list /
    val_glow_probs: dicts {type, group, subset, mask, pA, pB, grad,
    mask_px, crop_px}. champ_ref: {"raw_dia": float, "val_glow_neg_fp":
    float} from the champion arm. Feasible: raw FP<=0.05, raw dialogue
    >= champ-0.02, val glow_neg FP <= champ+0.01. Score rewards SFX agg
    + glow; near-ties keep the conservative default (0.30, 0.30)."""
    def agg_at(thrA, thrB):
        rows = []
        for v in raw_probs_list:
            pred = decode_twoheads_raw(v["pA"], v["pB"], thrA, thrB, v["grad"])
            cov, fp = crop_cov_fp(pred, v["mask"])
            rows.append({"type": v["type"], "subset": v["subset"],
                         "mask_px": v["mask_px"], "crop_px": v["crop_px"],
                         "cov": cov, "fp": fp})
        rm = raw_metrics(rows)
        grows = []
        for v in val_glow_probs:
            pred = decode_twoheads_raw(v["pA"], v["pB"], thrA, thrB, v["grad"])
            cov, fp = crop_cov_fp(pred, v["mask"])
            grows.append({"type": v["type"], "group": v.get("group"),
                          "mask_px": v["mask_px"], "crop_px": v["crop_px"],
                          "cov": cov, "fp": fp})
        vm = val_metrics(grows) if grows else {}
        return {"sfx": rm["sfx_cov"], "dia": rm["dialogue_cov"],
                "glow": rm["glow_cov"], "FP": rm["FP"],
                "val_glow_real": vm.get("glow_real", {}).get("cov"),
                "val_glow_synth": vm.get("glow_synth", {}).get("cov"),
                "val_glow_neg_fp": vm.get("glow_neg", {}).get("FP")}

    rows = []
    dia_floor = (champ_ref["raw_dia"] - 0.02) \
        if champ_ref.get("raw_dia") is not None else 0.0
    neg_cap = (champ_ref["val_glow_neg_fp"] + 0.01) \
        if champ_ref.get("val_glow_neg_fp") is not None else 1.0
    for thrA in SWEEP_GRID:
        for thrB in SWEEP_GRID:
            a = agg_at(thrA, thrB)
            feasible = (a["FP"] is not None and a["FP"] <= 0.05
                        and (a["dia"] or 0) >= dia_floor
                        and (a["val_glow_neg_fp"] is None
                             or a["val_glow_neg_fp"] <= neg_cap))
            score = ((a["sfx"] or 0) + 0.5 * min(a["glow"] or 0, 0.3)
                     + 0.3 * min(a["val_glow_real"] or 0, 0.3)
                     - 3 * max(0.0, (a["FP"] or 0) - 0.05)
                     - 2 * max(0.0, dia_floor - (a["dia"] or 0)))
            rows.append({"thrA": thrA, "thrB": thrB, **a,
                         "feasible": feasible, "score": round(score, 4)})
    feas = [r for r in rows if r["feasible"]]
    feasible_found = bool(feas)
    pool = feas or rows
    best = max(pool, key=lambda r: (r["score"], r["thrA"] + r["thrB"]))
    default = next(r for r in rows if r["thrA"] == 0.30 and r["thrB"] == 0.30)
    if feasible_found and best["score"] < default["score"] + 0.01 \
            and default["feasible"]:
        best = default
    return best["thrA"], best["thrB"], rows, feasible_found


# ------------------------------------------------------------ chapter adapter
class AppAdapter:
    """Monkeypatch layer over app.detector.ctd_mask.

    _prob modes: 'session' (app original, 1ch session = champion),
    'chanA'/'chanB' (raw head), 'norm' (normalized union). probability()
    itself is never replaced — V6 merge/branch logic stays the app's."""

    def __init__(self, app_dir: Path, cand_path: Path, champ_path: Path):
        sys.path.insert(0, str(app_dir))
        import app.config as app_config
        import app.detector.ctd_mask as cm
        self.cm = cm
        self.app_config = app_config
        self._orig_prob = cm._prob
        self.cand_sess, self.cand_nch = make_session(cand_path)
        self.champ_path = champ_path
        self.thrA = self.thrB = HEADLINE_THR
        self._mode = "session"
        print(f"app ctd_mask: REACH_ROUNDS={cm.REACH_ROUNDS} "
              f"THRESHOLD={cm.THRESHOLD} cand_nch={self.cand_nch}",
              flush=True)
        assert cm.REACH_ROUNDS == 0, (
            "replica assumes REACH_ROUNDS=0 (production combo); "
            f"got {cm.REACH_ROUNDS}")

    def _prob2ch(self, img, scale):
        h, w = img.shape[:2]
        if scale != 1:
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            im = cv2.resize(img, None, fx=scale, fy=scale,
                            interpolation=interp)
        else:
            im = img
        ih, iw = im.shape[:2]
        im = cv2.copyMakeBorder(im, 0, (-ih) % self.cm.STRIDE,
                                0, (-iw) % self.cm.STRIDE,
                                cv2.BORDER_REPLICATE)
        x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
             .transpose(2, 0, 1)[None] / 255).astype(np.float32)
        out = self.cand_sess.run(None, {"images": x})[0][0][:, :ih, :iw]
        if out.shape[0] == 1:
            out = np.concatenate([out, out], axis=0)
        if self._mode == "chanA":
            p = out[0]
        elif self._mode == "chanB":
            p = out[1]
        else:  # norm
            p = np.maximum(
                np.clip(out[0] * (HEADLINE_THR / self.thrA), 0, 1),
                np.clip(out[1] * (HEADLINE_THR / self.thrB), 0, 1))
        return (cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
                if scale != 1 else p)

    def set_model(self, path):
        """1ch session model (champion / v3 proxy) via app _prob."""
        self.cm._prob = self._orig_prob
        self.app_config.CTD_MODEL = str(path)
        self.cm.CTD_MODEL = str(path)
        self.cm._session = None

    def set_champion(self):
        self.set_model(self.champ_path)

    def set_candidate(self, mode: str):
        self._mode = mode
        self.cm._prob = self._prob2ch

    def components(self, crop):
        """Per-scale probs + V6 branch (A1 cache_probs replica; branch
        decided on the THRESHOLD=0.30 merge, merge recomputed per thr)."""
        cm = self.cm
        h, w = crop.shape[:2]
        if min(h, w) < 96:
            p1 = cm._prob(crop, 1.0)
            d = {"1.0": p1}
            if float((p1 > cm.CORE).mean()) < 0.02 and max(h, w) <= 1024:
                d["1.5"] = cm._prob(crop, 1.5)
                return "strip15", d
            return "strip", d
        if min(h, w) >= 480 and h * w >= 350_000:
            return "huge", {"0.5": cm._prob(crop, 0.5),
                            "0.25": cm._prob(crop, 0.25)}
        p1 = cm._prob(crop, 1.0)
        d = {"1.0": p1}
        mid_large = min(h, w) >= 360 and max(h, w) >= 560
        if not mid_large and float((p1 > cm.CORE).mean()) >= \
                cm.V6_CLEAR_CORE_SHARE:
            return "clear", d
        d["0.5"] = cm._prob(crop, 0.5)
        if mid_large:
            d["0.25"] = cm._prob(crop, 0.25)
            return "midlarge", d
        merged = self.merged("fuse05", d, HEADLINE_THR)
        if min(h, w) < 120 and max(h, w) < 320 and \
                float((merged > cm.CORE).mean()) < cm.V6_CLEAR_CORE_SHARE:
            d["1.5"] = cm._prob(crop, 1.5)
            return "small15", d
        return "fuse05", d

    def merged(self, branch, d, thr):
        cm = self.cm
        old = cm.THRESHOLD
        cm.THRESHOLD = thr
        try:
            if branch in ("strip", "clear"):
                return d["1.0"]
            if branch == "strip15":
                return np.maximum(d["1.0"], d["1.5"])
            if branch == "huge":
                return cm._merge_coarse_prob(d["0.5"], d["0.25"],
                                             min_coarse=0.45)
            p = cm._merge_coarse_prob(d["1.0"], d["0.5"], min_coarse=0.35)
            if branch == "midlarge":
                return cm._merge_coarse_prob(p, d["0.25"], min_coarse=0.45)
            if branch == "small15":
                return np.maximum(p, d["1.5"])
            return p
        finally:
            cm.THRESHOLD = old

    def probability(self, crop, thr: float):
        branch, d = self.components(crop)
        return self.merged(branch, d, thr)

    def first_rect(self, img_shape, box):
        x1, y1, x2, y2 = box
        h, w = img_shape[:2]
        pad = min(48, max(8, int((y2 - y1) * self.cm.PAD_SHARE)))
        return (max(0, x1 - pad), max(0, y1 - pad),
                min(w, x2 + pad), min(h, y2 + pad))


class BoxCtx:
    def __init__(self, adapter: AppAdapter, img, box):
        self.first = adapter.first_rect(img.shape, box)
        fx1, fy1, fx2, fy2 = self.first
        self.crop = img[fy1:fy2, fx1:fx2].copy()
        self.grad = grad_map(self.crop)
        H, W = img.shape[:2]
        ex1, ey1 = max(0, fx1 - adapter.cm.RING), max(0, fy1 - adapter.cm.RING)
        ex2, ey2 = min(W, fx2 + adapter.cm.RING), min(H, fy2 + adapter.cm.RING)
        self.around = img[ey1:ey2, ex1:ex2].copy()
        self.at = (fy1 - ey1, fx1 - ex1)
        self.img_shape = (H, W)


def grown_from_seed(adapter: AppAdapter, ctx: BoxCtx, img, seed, p):
    cm = adapter.cm
    H, W = ctx.img_shape
    bx1, by1, bx2, by2 = ctx.first
    ex1, ey1 = max(0, bx1 - cm.RING), max(0, by1 - cm.RING)
    ex2, ey2 = min(W, bx2 + cm.RING), min(H, by2 + cm.RING)
    ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
    ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
    bg = cv2.cvtColor(img[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
    size = cm.text_size(seed, p)
    grown = cm.grow(ctx.crop, seed, bg, int(size * cm.REACH))
    grown = cm._edge_fragments(ctx.crop, seed, grown, size,
                               (by1 == 0, by2 == H))
    plate = cm._plate(ctx.crop, seed, grown, bg, size,
                      (bx1 > 0, by1 > 0, bx2 < W, by2 < H))
    if plate is not None:
        grown = grown | plate
    return grown


def final_seed_a1(adapter, ctx, pm, thr, T, rescue, suppress):
    """phase3b final_seed replica (canonical A1 semantics)."""
    cm = adapter.cm
    p = temp(pm, T)
    old = cm.THRESHOLD
    cm.THRESHOLD = thr
    try:
        seed = cm._line_art(ctx.around, cm._faint_letters(p > thr, p),
                            ctx.at, prob=p)
        r_flag, s_n = False, 0
        if suppress and seed.any():
            labels, fs = comp_feats(seed, p, ctx.grad)
            drop = [f["id"] for f in fs if supp_drop(f, suppress)]
            if drop:
                s_n = len(drop)
                seed = seed & ~np.isin(labels, drop)
        if rescue and not seed.any():
            cand = pm > rescue["thr"]
            if cand.any():
                labels, fs = comp_feats(cand, pm, ctx.grad)
                keep = rescue_keep_ids(fs, rescue)
                if keep:
                    s2 = cm._line_art(
                        ctx.around,
                        cm._faint_letters(np.isin(labels, keep), pm),
                        ctx.at, prob=pm)
                    if s2.any():
                        seed, r_flag = s2, True
        return seed, p, r_flag, s_n
    finally:
        cm.THRESHOLD = old


def final_seed_twoheads(adapter, ctx, pm_norm, pA_m, pB_m, thrA, thrB):
    cm = adapter.cm
    old = cm.THRESHOLD
    cm.THRESHOLD = HEADLINE_THR
    try:
        seed = cm._line_art(ctx.around,
                            cm._faint_letters(pm_norm > HEADLINE_THR, pm_norm),
                            ctx.at, prob=pm_norm)
        pA_n = np.clip(pA_m * (HEADLINE_THR / thrA), 0, 1)
        pB_n = np.clip(pB_m * (HEADLINE_THR / thrB), 0, 1)
        seed, s_n, s_b = suppress_class_aware(seed, pm_norm, pA_n, pB_n,
                                              ctx.grad)
        both = (pA_m > thrA) & (pB_m > thrB)
        either = (pA_m > thrA) | (pB_m > thrB)
        overlap_px = int(both.sum())
        symdiff = int((either & ~both).sum())
        stats = {"overlap_px": overlap_px,
                 "overlap_share": (overlap_px / max(int(either.sum()), 1)),
                 "symdiff_share": (symdiff / max(int(either.sum()), 1)),
                 "suppressed_b": s_b}
        return seed, pm_norm, False, s_n, stats
    finally:
        cm.THRESHOLD = old


# ------------------------------------------------------------------ eye sheets
def _tile(img, label, w=340):
    h = max(40, min(340, int(img.shape[0] * w / max(img.shape[1], 1))))
    t = cv2.resize(img, (w, h))
    bar = np.full((22, w, 3), 30, np.uint8)
    cv2.putText(bar, label[:54], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1)
    return np.vstack([bar, t])


def _sheet(tiles, path, cols=4):
    if not tiles:
        return
    H = max(t.shape[0] for t in tiles)
    W = tiles[0].shape[1]
    tiles = [np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0)),
                    constant_values=0) for t in tiles]
    grid = []
    for i in range(0, len(tiles), cols):
        chunk = tiles[i:i + cols]
        while len(chunk) < cols:
            chunk.append(np.zeros((H, W, 3), np.uint8))
        grid.append(np.hstack(chunk))
    cv2.imwrite(str(path), np.vstack(grid))


def _overlay(crop, mask, color):
    o = crop.copy()
    o[mask] = (o[mask] * 0.35 + np.array(color) * 0.65).astype(np.uint8)
    return o


# ----------------------------------------------------------------------- main
def load_labels(path: Path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        key = (r["gate"], r["chapter"], r["slice"], int(r["box_idx"]))
        out[key] = {"i": int(r["i"]), "label": r["label"],
                    "subclass": r["subclass"],
                    "box_area": int(r["box_area"]),
                    "ink_proxy_px": int(r["ink_proxy_px"])}
    return out


def select_smoke(jobs, cap):
    """Round-robin 1 box per job across chapters (eval_full replica)."""
    by_ch = {}
    for j in jobs:
        by_ch.setdefault(j.get("chapter", "ch124"), []).append(j)
    pools = {ch: [dict(j, boxes=list(j["boxes"])) for j in js]
             for ch, js in by_ch.items()}
    ptr = {ch: 0 for ch in pools}
    picked, order, total = {}, [], 0
    chapters = sorted(pools)
    while total < cap:
        progressed = False
        for ch in chapters:
            if total >= cap:
                break
            js = pools[ch]
            j = None
            for _ in range(len(js)):
                cand = js[ptr[ch] % len(js)]
                ptr[ch] += 1
                if cand["boxes"]:
                    j = cand
                    break
            if j is None:
                continue
            key = f"{ch}|{j['slice']}"
            if key not in picked:
                picked[key] = {"chapter": j.get("chapter", "ch124"),
                               "slice": j["slice"], "img": j["img"],
                               "boxes": []}
                order.append(picked[key])
            picked[key]["boxes"].append(j["boxes"].pop(0))
            total += 1
            progressed = True
        if not progressed:
            break
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--candidate-name", default="v4")
    ap.add_argument("--champion", default="",
                    help="champion ONNX (default: pkg manifest)")
    ap.add_argument("--v3-proxy", default="",
                    help="v3_s0 ONNX (glow_hn06v3_s0) for the frozen ink "
                         "proxy champ|v3>0.5; empty = fallback champ|v4 "
                         "proxy (swelling not comparable to 114/79/58)")
    ap.add_argument("--reuse-cache", action="store_true",
                    help="reuse cache/box_*.npz component probs when present")
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--dataset-dir", default="",
                    help="training dataset dir (dataset.json) for val "
                         "threshold sweep + val gates; empty = default thr")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--app-dir", default=".",
                    help="repo checkout root containing app/ (GH runner: .)")
    ap.add_argument("--labels", default="",
                    help="boxes_labeled.csv (default: next to this script)")
    ap.add_argument("--head-map", default="",
                    help="JSON string or path: {\"A\":[...],\"B\":[...]}")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--equiv-check", type=int, default=24,
                    help="boxes cross-checked vs cm.letter_mask (0=skip)")
    args = ap.parse_args()

    pkg, out = Path(args.pkg), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    (out / "sheets").mkdir(exist_ok=True)
    manifest = json.loads((pkg / "manifest.json").read_text())
    champ_path = Path(args.champion) if args.champion else \
        pkg / manifest["champion"]["file"]
    champ_md5 = md5_of(champ_path)
    assert champ_md5 == manifest["champion"]["md5"], "champion md5 mismatch"
    cand_path = Path(args.candidate)
    cand_md5 = md5_of(cand_path)

    head_map = dict(DEFAULT_HEAD_MAP)
    hm_src = args.head_map
    sidecar = cand_path.with_suffix(".heads.json")
    if not hm_src and sidecar.exists():
        hm_src = str(sidecar)
    if hm_src:
        head_map = json.loads(Path(hm_src).read_text()) \
            if Path(hm_src).exists() else json.loads(hm_src)
    labels_path = Path(args.labels) if args.labels else \
        Path(__file__).parent / "boxes_labeled.csv"
    labels = load_labels(labels_path)

    cand_sess, cand_nch = make_session(cand_path)
    champ_sess, _ = make_session(champ_path)
    cand_1ch = (cand_nch == 1)
    print(f"candidate {args.candidate_name} md5={cand_md5} nch={cand_nch}"
          f"{' (1CH DUPLICATED — smoke path)' if cand_1ch else ''}",
          flush=True)
    print(f"champion phe_hn06v2_s0 md5={champ_md5}", flush=True)

    samples = manifest["raw"]["samples"]
    ch_jobs = manifest["chapters"]["jobs"]
    x_jobs = manifest["ch124"]["jobs"]
    if args.smoke:
        ch_jobs = select_smoke(ch_jobs, 16)
        x_jobs = select_smoke(x_jobs, 8)

    # ---- stage 1: raw + val probs
    raw_data = []
    for e in samples:
        img = cv2.imread(str(pkg / e["crop"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(pkg / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        assert img is not None and mask.shape == img.shape[:2], e["id"]
        raw_data.append({"e": e, "img": img, "mask": mask,
                         "grad": grad_map(img),
                         "champ": raw_probs(champ_sess, img, 1)[0],
                         "cand": raw_probs(cand_sess, img, cand_nch)})
        print(f"raw probs {e['id']}", flush=True)

    val_data = []
    if args.dataset_dir:
        ds = Path(args.dataset_dir)
        entries = json.loads((ds / "dataset.json").read_text())["entries"]
        val_entries = [e for e in entries if e.get("split") == "val"]
        if args.smoke:
            by_type = {}
            for e in val_entries:
                by_type.setdefault(e["type"], []).append(e)
            val_entries = [e for es in by_type.values() for e in es[:8]]
        for e in val_entries:
            img = cv2.imread(str(ds / e["crop"]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(ds / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
            assert img is not None and mask.shape == img.shape[:2], e["id"]
            val_data.append({"e": e, "img": img, "mask": mask,
                             "grad": grad_map(img),
                             "champ": raw_probs(champ_sess, img, 1)[0],
                             "cand": raw_probs(cand_sess, img, cand_nch)})
        print(f"val probs: {len(val_data)} entries", flush=True)

    # champion references for sweep feasibility (raw dialogue, val glow_neg)
    champ_ref = {"raw_dia": None, "val_glow_neg_fp": None}
    _rows = []
    for d in raw_data:
        cov, fp = crop_cov_fp(d["champ"] > HEADLINE_THR, d["mask"])
        _rows.append({"type": d["e"]["type"], "subset": d["e"]["subset"],
                      "mask_px": int(d["mask"].sum()),
                      "crop_px": int(d["mask"].size), "cov": cov, "fp": fp})
    champ_ref["raw_dia"] = raw_metrics(_rows)["dialogue_cov"]
    if val_data:
        _rows = []
        for v in val_data:
            cov, fp = crop_cov_fp(v["champ"] > HEADLINE_THR, v["mask"])
            _rows.append({"type": v["e"]["type"], "group": v["e"].get("group"),
                          "mask_px": int(v["mask"].sum()),
                          "crop_px": int(v["mask"].size), "cov": cov, "fp": fp})
        champ_ref["val_glow_neg_fp"] = \
            val_metrics(_rows)["glow_neg"]["FP"]

    # ---- stage 2: threshold sweep on raw22 + val glow (frozen before gates)
    thrA = thrB = HEADLINE_THR
    sweep_rows = []
    raw_vp = [{"type": d["e"]["type"], "subset": d["e"]["subset"],
               "mask": d["mask"], "pA": d["cand"][0], "pB": d["cand"][1],
               "grad": d["grad"], "mask_px": int(d["mask"].sum()),
               "crop_px": int(d["mask"].size)} for d in raw_data]
    val_glow_vp = [{"type": v["e"]["type"], "group": v["e"].get("group"),
                    "mask": v["mask"], "pA": v["cand"][0],
                    "pB": v["cand"][1], "grad": v["grad"],
                    "mask_px": int(v["mask"].sum()),
                    "crop_px": int(v["mask"].size)}
                   for v in val_data
                   if v["e"]["type"] in ("glow", "glow_real", "glow_neg")]
    thrA, thrB, sweep_rows, sweep_feasible = sweep_thresholds(
        raw_vp, val_glow_vp, champ_ref)
    print(f"frozen thresholds: thrA={thrA} thrB={thrB} "
          f"(sweep raw n={len(raw_vp)}, val glow n={len(val_glow_vp)}, "
          f"feasible_found={sweep_feasible})", flush=True)
    if not sweep_feasible:
        print("WARNING: no (thrA,thrB) satisfied all sweep feasibility "
              "constraints — best-score fallback chosen; gates will "
              "likely fail FP/dialogue. See threshold_sweep.csv.",
              flush=True)
    with open(out / "threshold_sweep.csv", "w", newline="") as f:
        if sweep_rows:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

    # ---- stage 3: raw + val decode per arm
    def arm_pred(arm, d):
        if arm == "champ_old":
            return d["champ"] > HEADLINE_THR
        if arm == "champ_a1":
            return decode_a1_raw(d["champ"], d["grad"])
        if arm == "v4":
            return decode_twoheads_raw(d["cand"][0], d["cand"][1],
                                       thrA, thrB, d["grad"])
        # v4_a1: per-head thresholds first -> normalized union -> A1 decode
        p_u = np.maximum(np.clip(d["cand"][0] * (HEADLINE_THR / thrA), 0, 1),
                         np.clip(d["cand"][1] * (HEADLINE_THR / thrB), 0, 1))
        return decode_a1_raw(p_u, d["grad"])

    raw_per_arm, raw_rows_out = {}, []
    for arm in ARMS:
        crops = []
        for d in raw_data:
            pred = arm_pred(arm, d)
            cov, fp = crop_cov_fp(pred, d["mask"])
            rec = {"arm": arm, "id": d["e"]["id"], "type": d["e"]["type"],
                   "subset": d["e"]["subset"],
                   "mask_px": int(d["mask"].sum()),
                   "crop_px": int(d["mask"].size), "cov": cov, "fp": fp}
            if arm in ("v4", "v4_a1"):
                for head, ch in (("A", 0), ("B", 1)):
                    thr = thrA if head == "A" else thrB
                    rec[f"head{head}_cov"] = crop_cov_fp(
                        d["cand"][ch] > thr, d["mask"])[0]
            crops.append(rec)
            raw_rows_out.append(rec)
        raw_per_arm[arm] = raw_metrics(crops)
    with open(out / "raw_per_crop.csv", "w", newline="") as f:
        keys = sorted({k for r in raw_rows_out for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(raw_rows_out)

    val_per_arm, val_rows_out = {}, []
    for arm in ARMS:
        crops = []
        for v in val_data:
            pred = arm_pred(arm, v)
            cov, fp = crop_cov_fp(pred, v["mask"])
            rec = {"arm": arm, "id": v["e"]["id"], "type": v["e"]["type"],
                   "group": v["e"].get("group"),
                   "mask_px": int(v["mask"].sum()),
                   "crop_px": int(v["mask"].size), "cov": cov, "fp": fp}
            crops.append(rec)
            val_rows_out.append(rec)
        val_per_arm[arm] = val_metrics(crops) if crops else None
    with open(out / "val_per_crop.csv", "w", newline="") as f:
        if val_rows_out:
            w = csv.DictWriter(f, fieldnames=list(val_rows_out[0].keys()))
            w.writeheader()
            w.writerows(val_rows_out)

    # raw GT SFX P10/frac reported alongside chapter proxy gates (n=9)
    p10_raw = {arm: raw_per_arm[arm]["sfx_p10_raw"] for arm in ARMS}

    # ---- stage 4: chapter gate (adapter + replica)
    adapter = AppAdapter(Path(args.app_dir), cand_path, champ_path)
    adapter.thrA, adapter.thrB = thrA, thrB
    cm = adapter.cm

    boxes = []
    for gate, jobs in (("chapters", ch_jobs), ("ch124", x_jobs)):
        for job in jobs:
            for b in job["boxes"]:
                boxes.append((gate, job, b))
    v3_path = Path(args.v3_proxy) if args.v3_proxy else None
    proxy_mode = "frozen_champ_v3" if v3_path else "fallback_champ_v4"
    proxy_check = {"n": 0, "exact": 0, "max_diff": 0, "mode": proxy_mode}
    print(f"ink proxy mode: {proxy_mode}", flush=True)
    records = []
    sheet_store = {}
    equiv = {"checked": 0, "max_seed_diff": 0, "max_grown_diff": 0}
    img_cache = {}
    t0 = time.time()
    for bi, (gate, job, b) in enumerate(boxes):
        chapter = job.get("chapter", "ch124")
        key = (gate, chapter, job["slice"], int(b["box_idx"]))
        lab = labels.get(key)
        assert lab is not None, f"no label for box {key}"
        if job["img"] not in img_cache:
            img_cache.clear()
            img_cache[job["img"]] = cv2.imread(str(pkg / job["img"]))
        img = img_cache[job["img"]]
        assert img is not None, job["img"]
        box = (b["x1"], b["y1"], b["x2"], b["y2"])
        ctx = BoxCtx(adapter, img, box)

        cache_path = out / "cache" / f"box_{lab['i']:04d}.npz"
        probs = {}
        if args.reuse_cache and cache_path.exists():
            z = np.load(cache_path)
            probs = {k: z[k].astype(np.float32) / 65535.0 for k in z.files}
        if not probs:
            adapter.set_champion()
            br, d = adapter.components(ctx.crop)
            probs["champ30"] = adapter.merged(br, d, HEADLINE_THR)
            probs["champ35"] = adapter.merged(br, d, A1_THR)
            if v3_path is not None:
                adapter.set_model(v3_path)
                br, d = adapter.components(ctx.crop)
                probs["v3_30"] = adapter.merged(br, d, HEADLINE_THR)
            adapter.set_candidate("norm")
            br, d = adapter.components(ctx.crop)
            probs["v4norm"] = adapter.merged(br, d, HEADLINE_THR)
            adapter.set_candidate("chanA")
            br, d = adapter.components(ctx.crop)
            probs["v4A30"] = adapter.merged(br, d, HEADLINE_THR)
            probs["v4A35"] = adapter.merged(br, d, A1_THR)
            adapter.set_candidate("chanB")
            br, d = adapter.components(ctx.crop)
            probs["v4B30"] = adapter.merged(br, d, HEADLINE_THR)
            probs["v4B35"] = adapter.merged(br, d, A1_THR)
            np.savez_compressed(
                cache_path,
                **{k: (np.clip(v, 0, 1) * 65535).astype(np.uint16)
                   for k, v in probs.items()})

        v4_union = np.maximum(probs["v4A30"], probs["v4B30"])
        if "v3_30" in probs:
            ink = (probs["champ30"] > 0.5) | (probs["v3_30"] > 0.5)
        else:
            ink = (probs["champ30"] > 0.5) | (v4_union > 0.5)
        ink_champ_only = probs["champ30"] > 0.5
        proxy_check["n"] += 1
        if int(ink.sum()) == lab["ink_proxy_px"]:
            proxy_check["exact"] += 1
        proxy_check["max_diff"] = max(
            proxy_check["max_diff"], abs(int(ink.sum()) - lab["ink_proxy_px"]))
        dil = cv2.dilate(ink.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        dil_c = cv2.dilate(ink_champ_only.astype(np.uint8),
                           np.ones((11, 11), np.uint8)) > 0

        rec = {"i": lab["i"], "gate": gate, "chapter": chapter,
               "slice": job["slice"], "box_idx": int(b["box_idx"]),
               "box_area": lab["box_area"], "label": lab["label"],
               "subclass": lab["subclass"],
               "ink_proxy_px": int(ink.sum()),
               "ink_champ_px": int(ink_champ_only.sum())}
        seeds, growns = {}, {}
        seed, p, rf, sn = final_seed_a1(adapter, ctx, probs["champ30"],
                                        HEADLINE_THR, 1.0, None, None)
        seeds["champ_old"] = seed
        growns["champ_old"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["champ_old_rescued"], rec["champ_old_suppressed"] = int(rf), sn
        seed, p, rf, sn = final_seed_a1(adapter, ctx, probs["champ35"],
                                        A1_THR, A1_T, RESCUE_RB, SUPP_S3)
        seeds["champ_a1"] = seed
        growns["champ_a1"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["champ_a1_rescued"], rec["champ_a1_suppressed"] = int(rf), sn
        seed, p, rf, sn, stats = final_seed_twoheads(
            adapter, ctx, probs["v4norm"], probs["v4A30"], probs["v4B30"],
            thrA, thrB)
        seeds["v4"] = seed
        growns["v4"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["v4_rescued"], rec["v4_suppressed"] = int(rf), sn
        rec["v4_overlap_px"] = stats["overlap_px"]
        rec["v4_overlap_share"] = round(stats["overlap_share"], 4)
        rec["v4_symdiff_share"] = round(stats["symdiff_share"], 4)
        rec["v4_suppressed_b"] = stats["suppressed_b"]
        # v4_a1 order: per-head thresholds -> normalized union -> A1 decode
        pm_union35 = np.maximum(
            np.clip(probs["v4A35"] * (HEADLINE_THR / thrA), 0, 1),
            np.clip(probs["v4B35"] * (HEADLINE_THR / thrB), 0, 1))
        seed, p, rf, sn = final_seed_a1(adapter, ctx, pm_union35,
                                        A1_THR, A1_T, RESCUE_RB, SUPP_S3)
        seeds["v4_a1"] = seed
        growns["v4_a1"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["v4_a1_rescued"], rec["v4_a1_suppressed"] = int(rf), sn

        for arm in ARMS:
            g = growns[arm]
            rec[f"{arm}_seed"] = int(seeds[arm].sum())
            rec[f"{arm}_grown"] = int(g.sum())
            rec[f"{arm}_ghost_px"] = int((ink & ~g).sum())
            rec[f"{arm}_ink_hit_px"] = int((ink & g).sum())
            rec[f"{arm}_seed_hit_px"] = int((ink & seeds[arm]).sum())
            rec[f"{arm}_swell_px"] = int((g & ~dil).sum())
            rec[f"{arm}_swell_champonly_px"] = int((g & ~dil_c).sum())
        # per-head proxy recall (diagnostic): head prob>thr vs ink
        ink_n = max(int(ink.sum()), 1)
        rec["v4_headA_recall_proxy"] = round(
            int(((probs["v4A30"] > thrA) & ink).sum()) / ink_n, 4)
        rec["v4_headB_recall_proxy"] = round(
            int(((probs["v4B30"] > thrB) & ink).sum()) / ink_n, 4)
        records.append(rec)
        sheet_store[lab["i"]] = {"crop": ctx.crop, "ink": ink,
                                 "seeds": seeds, "growns": growns}

        if equiv["checked"] < args.equiv_check:
            adapter.set_champion()
            _r, grown_lm, seed_lm = cm.letter_mask(img, box,
                                                   with_letters=True)
            equiv["checked"] += 1
            equiv["max_seed_diff"] = max(
                equiv["max_seed_diff"],
                abs(int(seed_lm.sum()) - rec["champ_old_seed"]))
            equiv["max_grown_diff"] = max(
                equiv["max_grown_diff"],
                abs(int(grown_lm.sum()) - rec["champ_old_grown"]))
        if bi % 100 == 0:
            print(f"chapter boxes {bi}/{len(boxes)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"chapter done: {len(records)} boxes, equiv={equiv}, "
          f"proxy_check={proxy_check}", flush=True)

    with open(out / "per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    # ---- stage 5: gates + verdict
    box_per_arm = {arm: box_metrics(records, arm) for arm in ARMS}
    merged = {}
    for arm in ARMS:
        m = dict(box_per_arm[arm])
        m.update({k: raw_per_arm[arm][k] for k in
                  ("sfx_cov", "glow_cov", "FP", "ALL_cov", "tone_FP")})
        merged[arm] = m
    gates_by_arm, verdicts = {}, {}
    for arm in ARMS:
        gates_by_arm[arm] = build_gates(box_per_arm[arm], raw_per_arm[arm],
                                        box_per_arm[BASELINE_ARM])
    for arm in ("v4", "v4_a1"):
        axes = axis_table(merged[arm], merged[BASELINE_ARM])
        verdicts[arm] = {"verdict": verdict_for(gates_by_arm[arm], axes),
                         "axes": axes}

    # per-head diagnostics (Worker A: report A-box / B-box recall separately)
    def _head_mean(rs, key):
        xs = [r[key] for r in rs if r["ink_proxy_px"] > 0]
        return float(np.mean(xs)) if xs else None

    dia_recs = [r for r in records if r["subclass"] == "dialogue"]
    sfx_recs_all = [r for r in records if r["subclass"] == "sfx_sign"]
    head_diag = {
        "A_box_recall_proxy": _head_mean(dia_recs, "v4_headA_recall_proxy"),
        "B_box_recall_proxy": _head_mean(sfx_recs_all,
                                         "v4_headB_recall_proxy"),
        "A_on_sfx_proxy": _head_mean(sfx_recs_all, "v4_headA_recall_proxy"),
        "B_on_dialogue_proxy": _head_mean(dia_recs, "v4_headB_recall_proxy"),
    }
    # credits B-bet check on val credits GT crops (raw protocol, per-head)
    def _val_head_cov(typ):
        rowsA, rowsB, rowsU = [], [], []
        for v in val_data:
            if v["e"]["type"] != typ:
                continue
            mp, cp = int(v["mask"].sum()), int(v["mask"].size)
            for rows, pred in (
                    (rowsA, v["cand"][0] > thrA), (rowsB, v["cand"][1] > thrB),
                    (rowsU, decode_twoheads_raw(v["cand"][0], v["cand"][1],
                                                thrA, thrB, v["grad"]))):
                cov, fp = crop_cov_fp(pred, v["mask"])
                rows.append({"mask_px": mp, "crop_px": cp, "cov": cov,
                             "fp": fp, "id": v["e"]["id"]})
        return {"n": len(rowsA), "A": _pxw(rowsA), "B": _pxw(rowsB),
                "union": _pxw(rowsU), "rowsB": rowsB}

    head_diag["credits_val"] = _val_head_cov("credits")
    head_diag["harvest_pos_val"] = _val_head_cov("harvest_pos")
    cr = head_diag["credits_val"]
    head_diag["credits_ab_fallback"] = bool(
        cr["B"] is not None and (cr["B"] < 0.3
                                 or (cr["A"] is not None
                                     and cr["B"] < cr["A"] - 0.10)))
    payload_head_diag = {k: ({kk: vv for kk, vv in v.items() if kk != "rowsB"}
                             if isinstance(v, dict) else v)
                         for k, v in head_diag.items()}

    with open(out / "gates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "gate", "value", "bar", "pass", "note"])
        for arm in ARMS:
            for x in gates_by_arm[arm]:
                w.writerow([arm, x["gate"], x["value"], x["bar"],
                            x["pass"], x["note"]])
    payload = {"candidate_name": args.candidate_name,
               "candidate_md5": cand_md5, "champion_md5": champ_md5,
               "candidate_1ch_duplicated": cand_1ch,
               "head_map": head_map, "thrA": thrA, "thrB": thrB,
               "sweep_feasible_found": sweep_feasible,
               "smoke": args.smoke, "equiv_check": equiv,
               "box": box_per_arm,
               "raw": {a: {k: v for k, v in raw_per_arm[a].items()
                           if not k.endswith("recalls")} for a in ARMS},
               "val": {a: ({k: ({kk: vv for kk, vv in v.items()
                                  if kk != "recalls"}
                                 if isinstance(v, dict) else v)
                             for k, v in val_per_arm[a].items()}
                            if val_per_arm[a] else None) for a in ARMS},
               "sfx_p10_raw": p10_raw, "proxy_check": proxy_check,
               "head_diag": payload_head_diag,
               "gates": gates_by_arm, "verdicts": verdicts}
    (out / "gates.json").write_text(json.dumps(payload, indent=1, default=str))
    (out / "run_meta.json").write_text(json.dumps({
        "candidate": str(cand_path), "candidate_md5": cand_md5,
        "champion_md5": champ_md5, "thrA": thrA, "thrB": thrB,
        "head_map": head_map, "smoke": args.smoke,
        "ctd_mask_md5": md5_of(Path(cm.__file__)),
        "reach_rounds": cm.REACH_ROUNDS, "labels": str(labels_path),
        "v3_proxy": str(v3_path) if v3_path else None,
        "proxy_check": proxy_check,
        "n_boxes": len(records), "equiv_check": equiv}, indent=1))

    # ---- stage 6: eye sheets
    by_i = {r["i"]: r for r in records}

    def box_tiles(idxs, cap=12):
        tiles = []
        for i in idxs[:cap]:
            st = sheet_store.get(i)
            if st is None:
                continue
            r = by_i[i]
            tiles.append(_tile(st["crop"],
                               f"i{i} {r['chapter']} {r['slice']} "
                               f"b{r['box_idx']} {r['subclass']} orig"))
            tiles.append(_tile(_overlay(st["crop"], st["ink"], (0, 255, 255)),
                               f"i{i} ink_proxy {r['ink_proxy_px']}px"))
            for arm, col in (("champ_a1", (0, 255, 0)), ("v4", (255, 0, 255)),
                             ("v4_a1", (255, 255, 0))):
                tiles.append(_tile(
                    _overlay(st["crop"], st["growns"][arm], col),
                    f"i{i} {arm} seed={r[f'{arm}_seed']} "
                    f"grown={r[f'{arm}_grown']}"))
        return tiles

    sfx_recs = [r for r in records if r["subclass"] == "sfx_sign"]
    hard_sfx = [r["i"] for r in sfx_recs
                if cov_class(r["v4_seed"], r["box_area"]) != "covered"
                or cov_class(r["v4_a1_seed"], r["box_area"]) != "covered"]
    hard_sfx.sort(key=lambda i: by_i[i]["v4_seed"])
    _sheet(box_tiles(hard_sfx), out / "sheets" / "sheet_hard_sfx.jpg")
    dia_bad = [r["i"] for r in records if r["subclass"] == "dialogue"
               and any(cov_class(r[f"{a}_seed"], r["box_area"]) != "covered"
                       for a in ARMS)]
    _sheet(box_tiles(dia_bad), out / "sheets" / "sheet_dialogue.jpg")
    dispute = sorted(records, key=lambda r: -r.get("v4_symdiff_share", 0))
    _sheet(box_tiles([r["i"] for r in dispute[:12]]),
           out / "sheets" / "sheet_dispute.jpg")
    glow_like = [r["i"] for r in sfx_recs
                 if r["champ_old_seed"] < 0.25 * max(r["ink_proxy_px"], 1)
                 and r["ink_proxy_px"] > 200]
    _sheet(box_tiles(glow_like), out / "sheets" / "sheet_glow_chapter.jpg")
    for typ, fname in (("glow", "sheet_glow_raw.jpg"),
                       ("sfx", "sheet_sfx_raw.jpg")):
        tiles = []
        for d in raw_data:
            if d["e"]["type"] != typ:
                continue
            tiles.append(_tile(d["img"], f"{d['e']['id']} orig"))
            tiles.append(_tile(_overlay(d["img"], d["mask"], (0, 255, 255)),
                               f"{d['e']['id']} GT {int(d['mask'].sum())}px"))
            for arm, col in (("champ_a1", (0, 255, 0)), ("v4", (255, 0, 255)),
                             ("v4_a1", (255, 255, 0))):
                pred = arm_pred(arm, d)
                cov, _ = crop_cov_fp(pred, d["mask"])
                tiles.append(_tile(_overlay(d["img"], pred, col),
                                   f"{d['e']['id']} {arm} cov={cov:.3f}"
                                   if cov is not None else d["e"]["id"]))
        _sheet(tiles, out / "sheets" / fname)
    # val credits (B bet) + harvest_pos (fat masks) sheets
    for typ, fname, sortkey in (
            ("credits", "sheet_credits_val.jpg",
             lambda v: crop_cov_fp(v["cand"][1] > thrB, v["mask"])[0] or 0),
            ("harvest_pos", "sheet_harvestpos_val.jpg",
             lambda v: -int(v["mask"].sum()))):
        sel = sorted((v for v in val_data if v["e"]["type"] == typ),
                     key=sortkey)[:8]
        tiles = []
        for v in sel:
            tiles.append(_tile(v["img"], f"{v['e']['id']} orig"))
            tiles.append(_tile(_overlay(v["img"], v["mask"], (0, 255, 255)),
                               f"{v['e']['id']} GT {int(v['mask'].sum())}px"))
            for head, ch, thr, col in (("A", 0, thrA, (0, 255, 0)),
                                       ("B", 1, thrB, (255, 0, 255))):
                pred = v["cand"][ch] > thr
                cov, _ = crop_cov_fp(pred, v["mask"])
                tiles.append(_tile(_overlay(v["img"], pred, col),
                                   f"{v['e']['id']} head{head} cov={cov:.3f}"
                                   if cov is not None else v["e"]["id"]))
            pred = decode_twoheads_raw(v["cand"][0], v["cand"][1],
                                       thrA, thrB, v["grad"])
            cov, _ = crop_cov_fp(pred, v["mask"])
            tiles.append(_tile(_overlay(v["img"], pred, (255, 255, 0)),
                               f"{v['e']['id']} union cov={cov:.3f}"
                               if cov is not None else v["e"]["id"]))
        _sheet(tiles, out / "sheets" / fname, cols=5)

    # ---- stage 7: summary.md
    write_summary(out / "summary.md", args, merged, val_per_arm,
                  gates_by_arm, verdicts, equiv, thrA, thrB, cand_1ch,
                  head_diag, proxy_check, p10_raw, sweep_feasible)
    print((out / "summary.md").read_text(), flush=True)
    print("EVAL TWOHEADS DONE", flush=True)


def _f(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, int) and abs(v) >= 10000:
        return f"{v:,}"
    return str(v)


def write_summary(path, args, merged, val_per_arm, gates_by_arm, verdicts,
                  equiv, thrA, thrB, cand_1ch, head_diag, proxy_check,
                  p10_raw, sweep_feasible=True):
    L = [f"## CTD v4 two-heads eval — `{args.candidate_name}`"
         f"{' (SMOKE)' if args.smoke else ''}", ""]
    if cand_1ch:
        L.append("**WARNING: candidate ONNX is 1ch — duplicated to both "
                 "heads (smoke path only).**")
        L.append("")
    if not sweep_feasible:
        L.append("**WARNING: threshold sweep found NO feasible (thrA,thrB) "
                 "(raw FP<=0.05 + dialogue floor + glow_neg cap) — "
                 "best-score fallback used; expect FP/dialogue gate "
                 "failures. See threshold_sweep.csv.**")
        L.append("")
    L.append(f"Frozen decode thresholds (raw22+val-glow sweep): thrA={thrA}, "
             f"thrB={thrB}. Baseline = champ_a1 (champion + A1 decode). "
             f"Replica equivalence vs letter_mask: {equiv['checked']} "
             f"boxes, max seed diff {equiv['max_seed_diff']}, max grown "
             f"diff {equiv['max_grown_diff']}. Ink proxy: {proxy_check['mode']}"
             f", px-exact vs labels {proxy_check['exact']}/{proxy_check['n']}"
             f" (max diff {proxy_check['max_diff']}).")
    L.append("")
    L.append(f"Per-head chapter proxy recall: A-box (dialogue)="
             f"{_f(head_diag['A_box_recall_proxy'])}, B-box (SFX)="
             f"{_f(head_diag['B_box_recall_proxy'])}, A-on-SFX="
             f"{_f(head_diag['A_on_sfx_proxy'])}, B-on-dialogue="
             f"{_f(head_diag['B_on_dialogue_proxy'])}. Val credits "
             f"(n={head_diag['credits_val']['n']}): A="
             f"{_f(head_diag['credits_val']['A'])} B="
             f"{_f(head_diag['credits_val']['B'])} union="
             f"{_f(head_diag['credits_val']['union'])}"
             f"{' — CREDITS AB FALLBACK RECOMMENDED' if head_diag['credits_ab_fallback'] else ''}."
             f" Val harvest_pos (n={head_diag['harvest_pos_val']['n']}): "
             f"B={_f(head_diag['harvest_pos_val']['B'])} union="
             f"{_f(head_diag['harvest_pos_val']['union'])}.")
    L.append("")
    L.append("| metric | champ_old | champ_a1 | v4 | v4_a1 |")
    L.append("|---|---|---|---|---|")
    rows = [
        ("lost dialogue (331)", "lost_dialogue"),
        ("dialogue partial", "dialogue_partial"),
        ("SFX frac recall_proxy>=0.3 (221)", "sfx_frac_recall03"),
        ("SFX box coverage (221)", "sfx_box_coverage"),
        ("SFX agg raw GT", "sfx_cov"),
        ("SFX agg chapter proxy", "sfx_agg_proxy"),
        ("SFX P10 chapter proxy", "sfx_p10_proxy"),
        ("glow raw", "glow_cov"),
        ("FP raw", "FP"),
        ("swelling boxes", "swelling_boxes"),
        ("ghost boxes", "ghost_boxes"),
        ("mask-miss text", "mask_miss_text"),
        ("seed0-text chapters (382)", "chapters_seed0_text"),
        ("ch124 seed0 (180)", "ch124_seed0_all"),
        ("ch124 seed0-text (170)", "ch124_seed0_text"),
        ("grown chapters px", "grown_chapters"),
        ("grown ch124 px", "grown_ch124"),
        ("false-grown art px", "false_grown_art_px"),
    ]
    for name, key in rows:
        L.append(f"| {name} | " + " | ".join(_f(merged[a].get(key))
                                             for a in ARMS) + " |")
    if val_per_arm.get("v4"):
        L.append("")
        L.append("Val subsets (cov|FP; SFX/dialogue = probe only — val "
                 "cannot gate, real-SFX val = 0):")
        for sub in ("glow_synth", "glow_real", "glow_old", "glow_neg",
                    "sfx", "dialogue"):
            L.append(f"- {sub}: " + " | ".join(
                f"{_f(val_per_arm[a][sub]['cov'])}|"
                f"{_f(val_per_arm[a][sub]['FP'])}" for a in ARMS)
                + f" (n={val_per_arm['v4'][sub]['n']})")
    for arm in ("v4", "v4_a1"):
        L.append("")
        L.append(f"### Gates — {arm}: **{verdicts[arm]['verdict']}**")
        L.append("")
        L.append("| gate | value | bar | verdict | note |")
        L.append("|---|---|---|---|---|")
        for x in gates_by_arm[arm]:
            L.append(f"| {x['gate']} | {_f(x['value'])} | {_f(x['bar'])} | "
                     f"{'PASS' if x['pass'] else 'FAIL'} | {x['note']} |")
        L.append("")
        L.append("Axes vs champ_a1 (win/tie/loss with tolerances):")
        for axis, c, b, v in verdicts[arm]["axes"]:
            L.append(f"- {axis}: {_f(c)} vs {_f(b)} → {v}")
    L.append("")
    L.append("Production-candidate rule: a v4 arm is eligible to replace "
             "champion+A1 only on WIN (all hard gates pass, no axis loss "
             "beyond tolerance, ≥1 axis win). WIN_WITH_CAVEATS requires "
             "human eye-check of sheets/ before any deploy decision. "
             "NEAR_MISS/FAIL: iterate (threshold/data), do not deploy. "
             "Eligibility here is necessary, not sufficient: deploy still "
             "needs the strongest-chapter test + user order.")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
