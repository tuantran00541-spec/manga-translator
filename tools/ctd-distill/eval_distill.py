"""CTD DISTILL-RESCUE embedded eval — model-only gate (Worker C, 2026-12-14).

GOAT goal: the bare student CTD (no rescue code) must carry what the
teacher pipeline carried with decode rescue. This eval runs in the SAME
workflow as the distill train (user rule 2026-12-13: every train run
evals itself in-workflow). Four arms, paired in-run (same app code,
same 604 boxes, same frozen ink proxy):

  champ_old    champion phe_hn06v2_s0, old decode (thr 0.30, T 1.0)
  champ_a1     champion + A1 decode (thr 0.35, T 0.75, rescue Rb,
               suppressor S3)  <- the TEACHER
  student_raw  student 1ch, MODEL-ONLY decode: seed = line_art(faint(
               p > thr_frozen)); NO temperature, NO rescue Rb, NO
               suppressor. Production T1 grown pipeline (grow/fringe/
               plate/edge) still applies — removing those layers is
               judged separately by ablation_after_distill.py.
               <- the GATED arm
  student_a1   student + A1 decode (reference only: the raw-vs-a1 gap
               measures residual rescue dependence after distill)

Gate (hard, on student_raw; full spec in worker-c.md). Old v4 bars,
tightened where the v4 gate audit found eval-chosen looseness:
  lost_dialogue == 0            331 dialogue boxes, seed == 0
  dialogue_partial <= champ_a1  paired (partial = seed < max(50, 2%))
  sfx_frac03_n221 >= 0.95       recall_proxy>=0.3 over ALL 221 SFX
                                boxes; 3 proxy-blind boxes count as
                                FAIL (n218 reported alongside)
  sfx_agg_raw >= 0.40           raw GT px-weighted (9 crops; 0.42 tgt)
  sfx_p10_proxy >= 0.25         chapter proxy P10; raw GT P10 >= 0.25
                                additionally required for a CLEAN win
  swelling <= 80                worker-b def, frozen ink proxy
  seed0_text_chapters <= 1      bar1 = champ_old paired (382 text);
                                <=2 incumbent-parity reported
  ch124_seed0_text <= 1         text-only (170); all-box <=6 reported
                                (art-empty is correct, not a failure)
  glow_raw >= 0.05              raw GT px-weighted (5 crops)
  fp_raw <= 0.05                raw px-weighted (22 crops)
  retention_R29 >= 28/29        T2-13 rescue-recovered boxes (rescue29
                                .json) still covered by student_raw
                                with rescue OFF (fixed-box surrogate;
                                app-stage confirm in ablation script)
  retention_Rb >= 0.97          boxes champ_a1's rescue Rb fired on
                                (in-run rescued flag) still covered
  gate60_lines >= 25/26         Wudang GT dialogue lines covered
                                (fixed-box surrogate: union cover>=0.5
                                by student_raw-covered boxes; app-stage
                                alive-cover is the deciding measure)
  tail strata drop <= 2pp       glow / shout / single-small / BW
                                signage: covered-rate and proxy-agg
                                vs best incumbent (max of champ_old,
                                champ_a1), drop <= 0.02 each
Eye gate (verdict modifier): 7 named cases (glow 001_46/60/93, shout
001_24/54, i575, i61) must cover the glyph CORE (eroded ink), not the
bright rim (the v4 disease): student core_recall >= teacher - 0.05 and
rim fire rate <= teacher + 0.05 per case. Eye FAIL caps the verdict at
DISTILL_WIN_WITH_CAVEATS.

Threshold protocol: student thr is swept on raw held-out22 + val glow
subsets ONLY (decode = p>thr, no suppressor — student_raw has none),
frozen, then chapter gates are measured once. Chapter boxes never tune.
Sweep frontier (max glow on grid, dialogue at FP<=0.05) is reported so
"not a threshold problem" is provable, as in v4.

Outputs in --out-dir: per_box.csv, raw_per_crop.csv, val_per_crop.csv,
threshold_sweep.csv, retention.csv, strata.csv, eye_metrics.csv,
gates.csv, gates.json, summary.md, sheets/*.jpg, run_meta.json,
cache/ (per-box merged probs, uint16 npz).
Exit 0 iff the gates table was produced (a failed gate is a result).

Usage:
  eval_distill.py --student distill.onnx --student-name ds1_s0 \
      --pkg ctd-eval-pkg --dataset-dir dataset-distill \
      --out-dir eval_distill [--app-dir .] [--labels boxes_labeled.csv]
      [--rescue29 rescue29.json] [--gt-lines wudang_instances.json]
      [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# ------------------------------------------------------------------ constants
EPS = 1e-6
HEADLINE_THR = 0.30
A1_THR, A1_T = 0.35, 0.75
RESCUE_RB = {"thr": 0.03, "A": 30, "G": 0.10, "P": 0.0, "K": 1, "Atot": 50}
SUPP_S3 = {"A": 300, "P": 0.55, "G": 0.15}
SWEEP_GRID = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
SFX_TYPES = ("sfx", "sfx_shadow", "sfx_hollow")
ARMS = ("champ_old", "champ_a1", "student_raw", "student_a1")
TEACHER_ARM = "champ_a1"
GATED_ARM = "student_raw"
GATE = {
    "lost_dialogue_max": 0,
    "sfx_frac03_n221_min": 0.95,
    "sfx_agg_raw_min": 0.40,
    "sfx_agg_raw_target": 0.42,
    "sfx_p10_min": 0.25,
    "swelling_max": 80,
    "seed0_text_max_bar1": 1,
    "seed0_text_max_bar2": 2,
    "ch124_seed0_text_max": 1,
    "ch124_seed0_all_report": 6,
    "glow_raw_min": 0.05,
    "fp_raw_max": 0.05,
    "retention_r29_min": 28,          # of 29
    "retention_rb_min": 0.97,
    "gate60_lines_min": 25,           # of 26
    "tail_drop_max": 0.02,            # 2pp, covered-rate and proxy-agg
    "eye_core_tol": 0.05,
    "eye_rim_tol": 0.05,
}
# Tail strata (worker-c.md §4): shout = Wudang display/shout slices.
SHOUT_SLICES = {"001_11.png", "001_16.png", "001_24.png", "001_54.png",
                "001_58.png", "001_70.png", "001_77.png"}
SMALL_AREA_MAX = 6000
# Eye cases: (case_id, box i in boxes_labeled, note). i81/i109/i182 are
# the SFX boxes on glow slices 001_46/001_60/001_93; i96/i97 shout
# 001_54; 001_24 fixed boxes are dialogue-labelled (the app-stage
# "Nooo!!" box is not a fixed box) — i487 is its largest fixed box.
EYE_CASES = [
    ("glow_001_46", 81, "glow slice 001_46 SFX box"),
    ("glow_001_60", 109, "glow slice 001_60 SFX box"),
    ("glow_001_93", 182, "glow slice 001_93 SFX box"),
    ("shout_001_24", 487, "shout slice 001_24 (Nooo!! slice)"),
    ("shout_001_54", 96, "shout slice 001_54 red-display box"),
    ("i575", 575, "ch124 001_72 dialogue (v3 partial, A1 fixed)"),
    ("i61", 61, "wudang 001_35 glow-SFX (A1 rescued)"),
]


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
def cov_class(seed_px: int, box_area: int) -> str:
    """covered iff seed >= max(50, 2% box_area); lost iff seed == 0."""
    if seed_px == 0:
        return "lost"
    return "covered" if seed_px >= max(50, 0.02 * box_area) else "partial"


def _seed0(rs, arm):
    return sum(1 for r in rs if r[f"{arm}_seed"] == 0)


def p10(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, 10)) if xs else None


def frac_ge(xs, thr: float = 0.3) -> float | None:
    xs = [x for x in xs if x is not None]
    return (sum(1 for x in xs if x >= thr) / len(xs)) if xs else None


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
        """Seed-based recall vs frozen ink proxy. ink==0 = proxy-blind:
        excluded from n218 stats, counted as FAIL in n221 stats."""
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
        n_all = len(rs)
        n_ge03 = sum(1 for x in recs if x >= 0.3)
        return {"agg": (hit / ink_tot) if ink_tot else None,
                "p10": p10(recs), "frac_ge03": frac_ge(recs, 0.3),
                "frac_ge03_n221": (n_ge03 / n_all) if n_all else None,
                "n_ge03": n_ge03, "n_all": n_all,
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
        "chapters_seed0_text_list": [r["i"] for r in ch_text
                                     if r[f"{arm}_seed"] == 0],
        "ch124_seed0_all": _seed0(x124, arm),
        "ch124_seed0_text": _seed0(x_text, arm),
        "ch124_n_text": len(x_text),
        "ch124_seed0_text_list": [r["i"] for r in x_text
                                  if r[f"{arm}_seed"] == 0],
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
        "sfx_frac03_n221": sfx_proxy["frac_ge03_n221"],
        "sfx_n_ge03": sfx_proxy["n_ge03"],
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


def raw_metrics(crops: list) -> dict:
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


# ------------------------------------------------------------ tail strata
def strata_defs(records: list) -> dict:
    """Stratum name -> record subset. Definitions frozen in worker-c.md."""
    text = [r for r in records if r["label"] == "text"]
    glow = [r for r in text if r["subclass"] == "sfx_sign"
            and r["ink_proxy_px"] > 200
            and r["champ_old_seed"] < 0.25 * r["ink_proxy_px"]]
    shout = [r for r in text if r["chapter"] == "wudang"
             and r["slice"] in SHOUT_SLICES]
    small = [r for r in text if r["box_area"] <= SMALL_AREA_MAX]
    bw = [r for r in text if r["chapter"] == "kowloon"]
    return {"glow_chapter": glow, "shout": shout,
            "single_small": small, "bw_signage": bw}


def stratum_metrics(rs: list, arm: str) -> dict:
    if not rs:
        return {"n": 0, "covered_rate": None, "proxy_agg": None,
                "seed0": 0, "p10": None}
    cov = sum(1 for r in rs
              if cov_class(r[f"{arm}_seed"], r["box_area"]) == "covered")
    recs, hit, ink_tot = [], 0, 0
    for r in rs:
        ink = r["ink_proxy_px"]
        if ink > 0:
            sh = r.get(f"{arm}_seed_hit_px", ink - r[f"{arm}_ghost_px"])
            recs.append(sh / ink)
            hit += sh
            ink_tot += ink
    return {"n": len(rs), "covered_rate": cov / len(rs),
            "proxy_agg": (hit / ink_tot) if ink_tot else None,
            "seed0": _seed0(rs, arm), "p10": p10(recs),
            "seed0_list": [r["i"] for r in rs if r[f"{arm}_seed"] == 0]}


# ------------------------------------------------------------ retention
def retention_metrics(records: list, r29_rows: list) -> dict:
    """r29_rows: per-R29-box dicts with {arm}_covered flags (surrogate).
    Rb set: fixed boxes where champ_a1 rescue fired in-run."""
    out = {}
    n29 = len(r29_rows)
    for arm in ARMS:
        kept = sum(1 for r in r29_rows if r.get(f"{arm}_covered"))
        out[f"r29_{arm}"] = kept
    out["r29_n"] = n29
    out["r29_student_raw_rate"] = (out["r29_student_raw"] / n29) if n29 else None
    out["r29_lost_list"] = [f"{r['chapter']}/{r['unit']}#{r['box']}"
                            for r in r29_rows if not r.get("student_raw_covered")]
    rb = [r for r in records if int(r.get("champ_a1_rescued", 0)) == 1]
    out["rb_n"] = len(rb)
    for arm in ARMS:
        kept = sum(1 for r in rb
                   if cov_class(r[f"{arm}_seed"], r["box_area"]) == "covered")
        out[f"rb_{arm}"] = kept
    out["rb_student_raw_rate"] = (out["rb_student_raw"] / len(rb)) if rb else None
    out["rb_lost_list"] = [r["i"] for r in rb
                           if cov_class(r["student_raw_seed"],
                                        r["box_area"]) != "covered"]
    # A1 net-gain set: teacher covered, champ_old not covered
    gain = [r for r in records
            if cov_class(r["champ_a1_seed"], r["box_area"]) == "covered"
            and cov_class(r["champ_old_seed"], r["box_area"]) != "covered"]
    out["a1_gain_n"] = len(gain)
    out["a1_gain_student_raw"] = sum(
        1 for r in gain
        if cov_class(r["student_raw_seed"], r["box_area"]) == "covered")
    return out


def cover_frac(box, others):
    """Union cover of box by rects (analyze_appstage replica)."""
    x1, y1, x2, y2 = box[:4]
    area = max(1.0, (x2 - x1) * (y2 - y1))
    rects = []
    for o in others:
        cx1, cy1 = max(o[0], x1), max(o[1], y1)
        cx2, cy2 = min(o[2], x2), min(o[3], y2)
        if cx2 > cx1 and cy2 > cy1:
            rects.append((cx1, cy1, cx2, cy2))
    if not rects:
        return 0.0
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            continue
        ys = sorted((r[1], r[3]) for r in rects if r[0] <= a and r[2] >= b)
        merged, c0, c1 = 0.0, None, None
        for y0, y1_ in ys:
            if c0 is None:
                c0, c1 = y0, y1_
            elif y0 <= c1:
                c1 = max(c1, y1_)
            else:
                merged += c1 - c0
                c0, c1 = y0, y1_
        if c0 is not None:
            merged += c1 - c0
        total += (b - a) * merged
    return total / area


def gate60_metrics(records: list, gt_lines: list, box_by_i: dict) -> dict:
    """Fixed-box surrogate for the app-stage GATE60 line gate: a GT line
    is covered iff student_raw-covered Wudang fixed boxes union-cover
    >=0.5 of it. The deciding measure is app-stage alive-cover in
    ablation_after_distill.py; this surrogate must agree directionally."""
    out = {}
    for arm in ARMS:
        covered_boxes = {}
        for r in records:
            if r["chapter"] != "wudang":
                continue
            if cov_class(r[f"{arm}_seed"], r["box_area"]) == "covered":
                covered_boxes.setdefault(r["slice"], []).append(box_by_i[r["i"]])
        cov = gate = 0
        lost = []
        for g in gt_lines:
            sl = g["slice"] if g["slice"].endswith(".png") else g["slice"] + ".png"
            c = cover_frac(g["box"], covered_boxes.get(sl, []))
            ok = c >= 0.5
            cov += ok
            if g.get("split") == "gate":
                gate += ok
            if not ok:
                lost.append(f"{g['slice']}:{str(g.get('text',''))[:24]}")
        out[arm] = {"covered": cov, "gate6": gate, "lost": lost}
    out["n_lines"] = len(gt_lines)
    return out


# ------------------------------------------------------------ gates/verdict
def build_gates(arm: str, box: dict, raw: dict, base_box: dict,
                champ_old_box: dict, ret: dict, g60: dict,
                strata: dict, strata_ref: dict) -> list:
    """Hard gates for one arm. seed0 bar: student_raw bar1 (<=1),
    student_a1 bar2 (<=2, it carries the suppressor that caused the
    i377 regression). strata_ref: stratum -> {covered_rate, proxy_agg}
    best-incumbent reference."""
    def g(name, val, bar, ok, note=""):
        return {"gate": name, "value": val, "bar": bar,
                "pass": bool(ok) if ok is not None else None, "note": note}
    sfx_agg = raw.get("sfx_cov")
    frac221 = box.get("sfx_frac03_n221")
    frac218 = box.get("sfx_frac_recall03")
    p10p = box.get("sfx_p10_proxy")
    seed0_bar = (GATE["seed0_text_max_bar1"] if arm == "student_raw"
                 else GATE["seed0_text_max_bar2"])
    gates = [
        g("lost_dialogue==0", box["lost_dialogue"], 0,
          box["lost_dialogue"] == 0,
          f"of {box['n_dialogue']} dialogue boxes; "
          f"partial={box['dialogue_partial']}"),
        g("dialogue_partial<=champ_a1", box["dialogue_partial"],
          base_box["dialogue_partial"],
          box["dialogue_partial"] <= base_box["dialogue_partial"],
          f"partial list={box['dialogue_partial_list']}"),
        g("sfx_frac03_n221>=0.95",
          round(frac221, 4) if frac221 is not None else None, 0.95,
          frac221 is not None and frac221 >= GATE["sfx_frac03_n221_min"],
          f"{box.get('sfx_n_ge03')}/{box.get('n_sfx')} boxes recall>=0.3, "
          f"blind={box.get('sfx_proxy_blind')} counted FAIL; "
          f"n218={round(frac218, 4) if frac218 is not None else None}; "
          f"box coverage={box['sfx_covered']}/{box['n_sfx']}"),
        g("sfx_agg_raw>=0.40", round(sfx_agg, 4) if sfx_agg is not None
          else None, 0.40,
          sfx_agg is not None and sfx_agg >= GATE["sfx_agg_raw_min"],
          f"px-weighted GT, {raw.get('sfx_n')} crops; target "
          f"{GATE['sfx_agg_raw_target']}; chapter proxy agg="
          f"{box.get('sfx_agg_proxy')}"),
        g("sfx_p10_proxy>=0.25",
          round(p10p, 4) if p10p is not None else None, 0.25,
          p10p is not None and p10p >= GATE["sfx_p10_min"],
          f"P10 per-box recall_proxy n={box.get('sfx_proxy_n')}; "
          f"raw GT P10={raw.get('sfx_p10_raw')} "
          f"(>=0.25 required for clean WIN)"),
        g("swelling<=80", box["swelling_boxes"], 80,
          box["swelling_boxes"] <= GATE["swelling_max"],
          "worker-b def, frozen ink proxy champ|v3>0.5; paired in-run "
          "champ_old/champ_a1 are the comparison, not published 114/58"),
        g(f"seed0_text_chapters<={seed0_bar}", box["chapters_seed0_text"],
          seed0_bar,
          box["chapters_seed0_text"] <= seed0_bar,
          f"of {box['chapters_n_text']} text boxes; bar1=champ_old paired "
          f"({champ_old_box['chapters_seed0_text']}), bar2=champ_a1 "
          f"({base_box['chapters_seed0_text']}); "
          f"list={box['chapters_seed0_text_list']}"),
        g("ch124_seed0_text<=1", box["ch124_seed0_text"],
          GATE["ch124_seed0_text_max"],
          box["ch124_seed0_text"] <= GATE["ch124_seed0_text_max"],
          f"text-only of {box['ch124_n_text']}; all-box="
          f"{box['ch124_seed0_all']}/180 reported (art-empty is correct); "
          f"list={box['ch124_seed0_text_list']}"),
        g("glow_raw>=0.05",
          round(raw["glow_cov"], 4) if raw.get("glow_cov") is not None
          else None, 0.05,
          raw.get("glow_cov") is not None
          and raw["glow_cov"] >= GATE["glow_raw_min"],
          f"px-weighted, {raw.get('glow_n')} GT crops"),
        g("fp_raw<=0.05",
          round(raw["FP"], 4) if raw.get("FP") is not None else None, 0.05,
          raw.get("FP") is not None and raw["FP"] <= GATE["fp_raw_max"],
          "px-weighted over 22 real crops"),
        g("retention_R29>=28/29", ret.get(f"r29_{arm}"),
          GATE["retention_r29_min"],
          ret.get(f"r29_{arm}") is not None
          and ret[f"r29_{arm}"] >= GATE["retention_r29_min"],
          f"T2-13 rescue-recovered boxes covered with rescue OFF "
          f"(fixed-box surrogate); lost={ret.get('r29_lost_list')}"),
        g("retention_Rb>=0.97",
          round(ret["rb_student_raw_rate"], 4)
          if arm == "student_raw" and ret.get("rb_student_raw_rate") is not None
          else (round(ret[f"rb_{arm}"] / ret["rb_n"], 4)
                if ret.get("rb_n") else None),
          GATE["retention_rb_min"],
          ret.get("rb_n") not in (None, 0)
          and (ret[f"rb_{arm}"] / ret["rb_n"]) >= GATE["retention_rb_min"],
          f"champ_a1 rescue-Rb boxes n={ret.get('rb_n')}; "
          f"lost={ret.get('rb_lost_list')}"),
        g("gate60_lines>=25/26", g60[arm]["covered"],
          GATE["gate60_lines_min"],
          g60[arm]["covered"] >= GATE["gate60_lines_min"],
          f"Wudang GT lines (fixed-box surrogate; app-stage decides); "
          f"gate6={g60[arm]['gate6']}/6; lost={g60[arm]['lost']}"),
    ]
    for name, sm in strata.items():
        ref = strata_ref[name]
        m = sm[arm]
        if m["n"] == 0:
            gates.append(g(f"tail_{name}_drop<=0.02", None,
                           GATE["tail_drop_max"], None,
                           "stratum empty in this run (smoke?) — "
                           "NOT EVALUATED; a full run must have n>0"))
            continue
        drop_cov = (ref["covered_rate"] - m["covered_rate"]
                    if ref["covered_rate"] is not None
                    and m["covered_rate"] is not None else None)
        drop_agg = (ref["proxy_agg"] - m["proxy_agg"]
                    if ref["proxy_agg"] is not None
                    and m["proxy_agg"] is not None else None)
        # Covered-rate allowance: 2pp, or one box (1/n) when the stratum
        # is too small to resolve 2pp (glow n=7, shout n=11). The
        # continuous proxy-agg drop stays at a strict 0.02.
        cov_allow = max(GATE["tail_drop_max"], 1.0 / m["n"])
        ok = (drop_cov is not None and drop_cov <= cov_allow + 1e-9
              and drop_agg is not None
              and drop_agg <= GATE["tail_drop_max"] + 1e-9)
        gates.append(g(
            f"tail_{name}_drop<=0.02",
            round(max(drop_cov or 0, drop_agg or 0), 4)
            if drop_cov is not None else None,
            GATE["tail_drop_max"], ok,
            f"n={m['n']}; covered {m['covered_rate']} vs ref "
            f"{ref['covered_rate']} (drop {drop_cov}, allow {cov_allow}); "
            f"proxy_agg {m['proxy_agg']} vs ref {ref['proxy_agg']} "
            f"(drop {drop_agg}, allow {GATE['tail_drop_max']}); "
            f"seed0={m['seed0']}"))
    return gates


AXIS_TOL = {"sfx_agg": 0.02, "sfx_box_coverage": 0.01, "sfx_p10": 0.03,
            "glow": 0.005, "fp": 0.005, "swelling": 5, "ghost": 5,
            "mask_miss": 3, "dialogue_partial": 0, "grown_rel": 0.02}


def axis_table(cand: dict, base: dict) -> list:
    spec = [
        ("lost_dialogue", "lost_dialogue", False, 0),
        ("dialogue_partial", "dialogue_partial", False,
         AXIS_TOL["dialogue_partial"]),
        ("sfx_agg_raw", "sfx_cov", True, AXIS_TOL["sfx_agg"]),
        ("sfx_agg_proxy", "sfx_agg_proxy", True, AXIS_TOL["sfx_agg"]),
        ("sfx_frac03_n221", "sfx_frac03_n221", True,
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
        ("ch124_seed0_text", "ch124_seed0_text", False, 0),
    ]
    rows = []
    for axis, key, hib, tol in spec:
        c, b = cand.get(key), base.get(key)
        if c is None or b is None:
            rows.append((axis, c, b, "n/a"))
            continue
        delta = (c - b) if hib else (b - c)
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


def verdict_for(gates: list, axes: list, raw_p10, eye_pass) -> str:
    """DISTILL_WIN / DISTILL_WIN_WITH_CAVEATS / NEAR_MISS / FAIL.
    Clean WIN additionally requires raw GT P10 >= 0.25 and eye PASS."""
    fails = [x for x in gates if x["pass"] is False]
    losses = [a for a in axes if a[3] == "loss"]
    wins = [a for a in axes if a[3] == "win"]
    if not fails:
        clean = (not losses and bool(wins)
                 and raw_p10 is not None and raw_p10 >= GATE["sfx_p10_min"]
                 and eye_pass)
        return "DISTILL_WIN" if clean else "DISTILL_WIN_WITH_CAVEATS"
    if len(fails) == 1:
        f = fails[0]
        near = {
            "sfx_agg_raw>=0.40": lambda v: v is not None and v >= 0.38,
            "sfx_p10_proxy>=0.25": lambda v: v is not None and v >= 0.22,
            "sfx_frac03_n221>=0.95": lambda v: v is not None and v >= 0.94,
            "swelling<=80": lambda v: v is not None and v <= 88,
            "glow_raw>=0.05": lambda v: v is not None and v >= 0.045,
            "fp_raw<=0.05": lambda v: v is not None and v <= 0.055,
            "retention_R29>=28/29": lambda v: v is not None and v >= 27,
            "retention_Rb>=0.97": lambda v: v is not None and v >= 0.94,
            "gate60_lines>=25/26": lambda v: v is not None and v >= 24,
            "seed0_text_chapters<=1": lambda v: v is not None and v <= 2,
            "ch124_seed0_text<=1": lambda v: v is not None and v <= 2,
        }
        if f["gate"] in near and near[f["gate"]](f["value"]):
            return "NEAR_MISS"
        if f["gate"].startswith("tail_") and f["value"] is not None \
                and f["value"] <= 0.03:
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


def prob_at(sess, img_bgr, scale):
    """eval_full raw-protocol replica (pad64 REFLECT, RGB/255). 1ch."""
    h, w = img_bgr.shape[:2]
    im = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA) if scale != 1 else img_bgr
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64,
                            cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
         .transpose(2, 0, 1)[None] / 255).astype(np.float32)
    out = sess.run(None, {"images": x})[0][0][0, :ih, :iw]
    if scale != 1:
        out = cv2.resize(out, (w, h))
    return out


def raw_prob(sess, img):
    """max over scales 1.0 + 0.5 (raw protocol)."""
    return np.maximum(prob_at(sess, img, 1.0), prob_at(sess, img, 0.5))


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


def crop_cov_fp(pred, mask):
    cov = float(pred[mask].mean()) if mask.any() else None
    fp = float(pred[~mask].mean()) if (~mask).any() else None
    return cov, fp


# ------------------------------------------- threshold sweep (raw22 + val glow)
def sweep_threshold(thr_probs_raw, thr_probs_val_glow, champ_ref):
    """Grid-sweep the single student thr on raw held-out22 + val glow
    subsets ONLY. Decode = p>thr (student_raw has no suppressor).
    Feasible: raw FP<=0.05, raw dialogue >= champ_old-0.02, val
    glow_neg FP <= champ+0.01. Score rewards SFX agg + glow; near-ties
    keep the conservative default 0.30. Returns (thr, rows, feasible,
    frontier) where frontier proves whether failure is threshold-level."""
    def agg_at(thr):
        rows = []
        for v in thr_probs_raw:
            cov, fp = crop_cov_fp(v["p"] > thr, v["mask"])
            rows.append({"type": v["type"], "subset": v["subset"],
                         "mask_px": v["mask_px"], "crop_px": v["crop_px"],
                         "cov": cov, "fp": fp})
        rm = raw_metrics(rows)
        grows = []
        for v in thr_probs_val_glow:
            cov, fp = crop_cov_fp(v["p"] > thr, v["mask"])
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
    for thr in SWEEP_GRID:
        a = agg_at(thr)
        feasible = (a["FP"] is not None and a["FP"] <= 0.05
                    and (a["dia"] or 0) >= dia_floor
                    and (a["val_glow_neg_fp"] is None
                         or a["val_glow_neg_fp"] <= neg_cap))
        score = ((a["sfx"] or 0) + 0.5 * min(a["glow"] or 0, 0.3)
                 + 0.3 * min(a["val_glow_real"] or 0, 0.3)
                 - 3 * max(0.0, (a["FP"] or 0) - 0.05)
                 - 2 * max(0.0, dia_floor - (a["dia"] or 0)))
        rows.append({"thr": thr, **a, "feasible": feasible,
                     "score": round(score, 4)})
    feas = [r for r in rows if r["feasible"]]
    feasible_found = bool(feas)
    pool = feas or rows
    best = max(pool, key=lambda r: (r["score"], r["thr"]))
    default = next(r for r in rows if r["thr"] == 0.30)
    if feasible_found and best["score"] < default["score"] + 0.01 \
            and default["feasible"]:
        best = default
    at_fp = [r for r in rows if r["FP"] is not None and r["FP"] <= 0.05]
    frontier = {
        "n_feasible": len(feas),
        "max_glow_on_grid": max((r["glow"] or 0) for r in rows),
        "max_dia_at_fp_le_005": max((r["dia"] or 0) for r in at_fp)
        if at_fp else None,
        "max_sfx_at_fp_le_005": max((r["sfx"] or 0) for r in at_fp)
        if at_fp else None,
        "min_fp_on_grid": min((r["FP"] for r in rows
                               if r["FP"] is not None), default=None),
        "thr_at_grid_edge": best["thr"] in (SWEEP_GRID[0], SWEEP_GRID[-1]),
        "dia_floor": dia_floor, "neg_cap": neg_cap,
    }
    return best["thr"], rows, feasible_found, frontier


# ------------------------------------------------------------ chapter adapter
class AppAdapter:
    """1ch adapter over app.detector.ctd_mask. Models are swapped via
    the app's own session path (set_model); probability() itself is
    never replaced — V6 merge/branch logic stays the app's. The
    components/merged replica exists so the merge can be recomputed
    at a second threshold (A1 0.35 / frozen student thr) from cached
    per-scale probs, exactly as eval_twoheads does."""

    def __init__(self, app_dir: Path, champ_path: Path):
        sys.path.insert(0, str(app_dir))
        import app.config as app_config
        import app.detector.ctd_mask as cm
        self.cm = cm
        self.app_config = app_config
        self.champ_path = champ_path
        # Pin/live compat: live ctd_mask knob-ized REACH_ROUNDS away
        # and gained V6_CLEAR_CORE_SHARE; the ablation pin has the
        # reverse. Normalise both, and mirror the F2 line_art
        # identity (champ_a1/teacher semantics: live F2 default
        # makes _line_art a no-op — proven in worker-a-fix.md).
        if not hasattr(cm, "V6_CLEAR_CORE_SHARE"):
            cm.V6_CLEAR_CORE_SHARE = 0.015
        self.reach_rounds = int(getattr(cm, "REACH_ROUNDS", 0))
        _f2 = os.environ.get("MANGA_KIUYHA_F2", "1") not in ("0", "false")
        _la = os.environ.get("MANGA_KIUYHA_F2_LINEART", "")
        _lineart_on = _la in ("1", "true") if _la else (not _f2)
        if not _lineart_on:
            cm._line_art = lambda around, seed, at, prob=None: seed
            print("F2 replica: _line_art -> identity", flush=True)
        print(f"app ctd_mask: REACH_ROUNDS={self.reach_rounds} "
              f"THRESHOLD={cm.THRESHOLD}", flush=True)
        assert self.reach_rounds == 0, (
            "replica assumes REACH_ROUNDS=0 (production combo); "
            f"got {self.reach_rounds}")

    def set_model(self, path):
        self.app_config.CTD_MODEL = str(path)
        self.cm.CTD_MODEL = str(path)
        self.cm._session = None

    def set_champion(self):
        self.set_model(self.champ_path)

    def components(self, crop):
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


def final_seed_raw(adapter, ctx, pm, thr):
    """MODEL-ONLY seed: production T1 seed path at thr — faint + line_art
    only. NO temperature, NO suppressor, NO rescue. Returns (seed, p,
    pure_seed_px) where pure_seed_px = |(pm>thr)| before faint/line_art
    (diagnostic: how much of the seed is the bare model)."""
    cm = adapter.cm
    old = cm.THRESHOLD
    cm.THRESHOLD = thr
    try:
        pure = pm > thr
        seed = cm._line_art(ctx.around, cm._faint_letters(pure, pm),
                            ctx.at, prob=pm)
        return seed, pm, int(pure.sum())
    finally:
        cm.THRESHOLD = old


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


# ------------------------------------------------------------------ eye sheets
def _tile(img, label, w=340):
    h = max(40, min(340, int(img.shape[0] * w / max(img.shape[1], 1))))
    t = cv2.resize(img, (w, h))
    bar = np.full((22, w, 3), 30, np.uint8)
    cv2.putText(bar, label[:54], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (255, 255, 255), 1)
    return np.vstack([bar, t])


def _sheet(tiles, path, cols=3):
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


def eye_case_metrics(ink, seed_teacher, seed_student):
    """Core-vs-rim criterion (v4 disease = firing on the bright rim
    around the glyph instead of its core). core = ink eroded 2x3x3;
    rim = dilate(ink,11) \\ ink. Returns per-case numbers + pass."""
    k3 = np.ones((3, 3), np.uint8)
    core = cv2.erode(ink.astype(np.uint8), k3, iterations=2) > 0
    if not core.any():
        core = ink
    rim = (cv2.dilate(ink.astype(np.uint8),
                      np.ones((11, 11), np.uint8)) > 0) & ~ink

    def cr(seed):
        return float((seed & core).sum() / core.sum()) if core.any() else None

    def rr(seed):
        return float((seed & rim).sum() / rim.sum()) if rim.any() else 0.0

    ct, cs = cr(seed_teacher), cr(seed_student)
    rt, rs = rr(seed_teacher), rr(seed_student)
    ok = (ct is not None and cs is not None
          and cs >= ct - GATE["eye_core_tol"]
          and rs <= rt + GATE["eye_rim_tol"])
    return {"core_px": int(core.sum()), "rim_px": int(rim.sum()),
            "core_recall_teacher": ct, "core_recall_student": cs,
            "rim_rate_teacher": rt, "rim_rate_student": rs,
            "pass": bool(ok)}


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
    ap.add_argument("--student", required=True, help="student 1ch ONNX")
    ap.add_argument("--student-name", default="distill")
    ap.add_argument("--champion", default="",
                    help="champion ONNX (default: pkg manifest)")
    ap.add_argument("--v3-proxy", default="",
                    help="v3_s0 ONNX for the frozen ink proxy champ|v3>0.5; "
                         "empty = fallback champ|student proxy (swelling "
                         "not comparable)")
    ap.add_argument("--reuse-cache", action="store_true",
                    help="reuse cache/box_*.npz component probs when present")
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--dataset-dir", default="",
                    help="training dataset dir (dataset.json) for val "
                         "threshold sweep; empty = default thr 0.30")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--app-dir", default=".",
                    help="repo checkout root containing app/ (GH runner: .)")
    ap.add_argument("--labels", default="",
                    help="boxes_labeled.csv (default: next to this script)")
    ap.add_argument("--rescue29", default="",
                    help="rescue29.json (default: next to this script)")
    ap.add_argument("--gt-lines", default="",
                    help="wudang_instances.json for GATE60 lines "
                         "(default: $CTD_ABLATION_ASSETS/wudang_instances"
                         ".json or next to this script)")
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
    stu_path = Path(args.student)
    stu_md5 = md5_of(stu_path)

    labels_path = Path(args.labels) if args.labels else \
        Path(__file__).parent / "boxes_labeled.csv"
    labels = load_labels(labels_path)
    rescue29_path = Path(args.rescue29) if args.rescue29 else \
        Path(__file__).parent / "rescue29.json"
    rescue29 = json.loads(rescue29_path.read_text())["boxes"] \
        if rescue29_path.exists() else []
    if not rescue29:
        print("WARNING: rescue29.json missing/empty — retention_R29 "
              "gate will FAIL closed (n=0)", flush=True)
    gt_lines = []
    gt_candidates = [Path(args.gt_lines)] if args.gt_lines else []
    import os
    if os.environ.get("CTD_ABLATION_ASSETS"):
        gt_candidates.append(Path(os.environ["CTD_ABLATION_ASSETS"])
                             / "wudang_instances.json")
    gt_candidates.append(Path(__file__).parent / "wudang_instances.json")
    for c in gt_candidates:
        if c.exists():
            gt_lines = json.loads(c.read_text())
            break
    if not gt_lines:
        print("WARNING: wudang_instances.json not found — gate60 gate "
              "will FAIL closed (n=0)", flush=True)

    stu_sess, stu_nch = make_session(stu_path)
    champ_sess, _ = make_session(champ_path)
    assert stu_nch == 1, (f"distill student must be 1ch, got nch={stu_nch} "
                          f"— a 2ch candidate belongs to eval_twoheads.py")
    print(f"student {args.student_name} md5={stu_md5} nch={stu_nch}",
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
                         "champ": raw_prob(champ_sess, img),
                         "stu": raw_prob(stu_sess, img)})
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
                             "champ": raw_prob(champ_sess, img),
                             "stu": raw_prob(stu_sess, img)})
        print(f"val probs: {len(val_data)} entries", flush=True)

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
    raw_vp = [{"type": d["e"]["type"], "subset": d["e"]["subset"],
               "mask": d["mask"], "p": d["stu"],
               "mask_px": int(d["mask"].sum()),
               "crop_px": int(d["mask"].size)} for d in raw_data]
    val_glow_vp = [{"type": v["e"]["type"], "group": v["e"].get("group"),
                    "mask": v["mask"], "p": v["stu"],
                    "mask_px": int(v["mask"].sum()),
                    "crop_px": int(v["mask"].size)}
                   for v in val_data
                   if v["e"]["type"] in ("glow", "glow_real", "glow_neg")]
    thr, sweep_rows, sweep_feasible, frontier = sweep_threshold(
        raw_vp, val_glow_vp, champ_ref)
    print(f"frozen student thr={thr} (sweep raw n={len(raw_vp)}, val glow "
          f"n={len(val_glow_vp)}, feasible_found={sweep_feasible}, "
          f"frontier={frontier})", flush=True)
    if not sweep_feasible:
        print("WARNING: no thr satisfied all sweep feasibility constraints "
              "— best-score fallback chosen; expect FP/dialogue gate "
              "failures. See threshold_sweep.csv.", flush=True)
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
        if arm == "student_raw":
            return d["stu"] > thr
        return decode_a1_raw(d["stu"], d["grad"])  # student_a1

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

    p10_raw = {arm: raw_per_arm[arm]["sfx_p10_raw"] for arm in ARMS}

    # ---- stage 4: chapter gate (adapter + replica)
    adapter = AppAdapter(Path(args.app_dir), champ_path)
    cm = adapter.cm

    boxes = []
    box_by_i = {}
    for gate, jobs in (("chapters", ch_jobs), ("ch124", x_jobs)):
        for job in jobs:
            for b in job["boxes"]:
                boxes.append((gate, job, b))
    v3_path = Path(args.v3_proxy) if args.v3_proxy else None
    proxy_mode = "frozen_champ_v3" if v3_path else "fallback_champ_student"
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
        box_by_i[lab["i"]] = list(box)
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
            adapter.set_model(stu_path)
            br, d = adapter.components(ctx.crop)
            probs["stu30"] = adapter.merged(br, d, HEADLINE_THR)
            probs["stu_thr"] = adapter.merged(br, d, thr)
            probs["stu35"] = adapter.merged(br, d, A1_THR)
            np.savez_compressed(
                cache_path,
                **{k: (np.clip(v, 0, 1) * 65535).astype(np.uint16)
                   for k, v in probs.items()})

        if "v3_30" in probs:
            ink = (probs["champ30"] > 0.5) | (probs["v3_30"] > 0.5)
        else:
            ink = (probs["champ30"] > 0.5) | (probs["stu30"] > 0.5)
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
        seed, p, pure = final_seed_raw(adapter, ctx, probs["champ30"],
                                       HEADLINE_THR)
        seeds["champ_old"] = seed
        growns["champ_old"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["champ_old_rescued"], rec["champ_old_suppressed"] = 0, 0
        rec["champ_old_pure_seed"] = pure
        seed, p, rf, sn = final_seed_a1(adapter, ctx, probs["champ35"],
                                        A1_THR, A1_T, RESCUE_RB, SUPP_S3)
        seeds["champ_a1"] = seed
        growns["champ_a1"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["champ_a1_rescued"], rec["champ_a1_suppressed"] = int(rf), sn
        rec["champ_a1_pure_seed"] = int((probs["champ35"] > A1_THR).sum())
        seed, p, pure = final_seed_raw(adapter, ctx, probs["stu_thr"], thr)
        seeds["student_raw"] = seed
        growns["student_raw"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["student_raw_rescued"], rec["student_raw_suppressed"] = 0, 0
        rec["student_raw_pure_seed"] = pure
        seed, p, rf, sn = final_seed_a1(adapter, ctx, probs["stu35"],
                                        A1_THR, A1_T, RESCUE_RB, SUPP_S3)
        seeds["student_a1"] = seed
        growns["student_a1"] = grown_from_seed(adapter, ctx, img, seed, p)
        rec["student_a1_rescued"], rec["student_a1_suppressed"] = int(rf), sn
        rec["student_a1_pure_seed"] = int((probs["stu35"] > A1_THR).sum())

        for arm in ARMS:
            g = growns[arm]
            rec[f"{arm}_seed"] = int(seeds[arm].sum())
            rec[f"{arm}_grown"] = int(g.sum())
            rec[f"{arm}_ghost_px"] = int((ink & ~g).sum())
            rec[f"{arm}_ink_hit_px"] = int((ink & g).sum())
            rec[f"{arm}_seed_hit_px"] = int((ink & seeds[arm]).sum())
            rec[f"{arm}_swell_px"] = int((g & ~dil).sum())
            rec[f"{arm}_swell_champonly_px"] = int((g & ~dil_c).sum())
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

    # ---- stage 4b: R29 retention surrogate (fixed-box, rescue OFF)
    unit_img = {}
    for jobs in (manifest["chapters"]["jobs"], manifest["ch124"]["jobs"]):
        for job in jobs:
            unit_img[(job.get("chapter", "ch124"),
                      Path(job["slice"]).stem)] = job["img"]
    r29_rows = []
    for rb in rescue29:
        img_rel = unit_img.get((rb["chapter"], rb["unit"]))
        row = {"chapter": rb["chapter"], "unit": rb["unit"],
               "box": rb["box"], "mask_source": rb.get("mask_source"),
               "img_found": bool(img_rel)}
        if img_rel:
            img = cv2.imread(str(pkg / img_rel))
            box = tuple(rb["box"])
            ctx = BoxCtx(adapter, img, box)
            area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
            adapter.set_champion()
            br, d = adapter.components(ctx.crop)
            p35 = adapter.merged(br, d, A1_THR)
            seed, _p, rf, _sn = final_seed_a1(adapter, ctx, p35, A1_THR,
                                              A1_T, RESCUE_RB, SUPP_S3)
            row["champ_a1_seed"] = int(seed.sum())
            row["champ_a1_covered"] = cov_class(int(seed.sum()), area) == "covered"
            row["champ_a1_rescued_flag"] = int(rf)
            p30 = adapter.merged(br, d, HEADLINE_THR)
            seed, _p, _pure = final_seed_raw(adapter, ctx, p30, HEADLINE_THR)
            row["champ_old_seed"] = int(seed.sum())
            row["champ_old_covered"] = cov_class(int(seed.sum()), area) == "covered"
            adapter.set_model(stu_path)
            br, d = adapter.components(ctx.crop)
            pthr = adapter.merged(br, d, thr)
            seed, _p, pure = final_seed_raw(adapter, ctx, pthr, thr)
            row["student_raw_seed"] = int(seed.sum())
            row["student_raw_pure_seed"] = pure
            row["student_raw_covered"] = cov_class(int(seed.sum()), area) == "covered"
            p35s = adapter.merged(br, d, A1_THR)
            seed, _p, rf, _sn = final_seed_a1(adapter, ctx, p35s, A1_THR,
                                              A1_T, RESCUE_RB, SUPP_S3)
            row["student_a1_seed"] = int(seed.sum())
            row["student_a1_covered"] = cov_class(int(seed.sum()), area) == "covered"
            row["student_a1_rescued_flag"] = int(rf)
        else:
            for arm in ARMS:
                row[f"{arm}_covered"] = False
        r29_rows.append(row)
    with open(out / "retention.csv", "w", newline="") as f:
        if r29_rows:
            w = csv.DictWriter(f, fieldnames=list(r29_rows[0].keys()))
            w.writeheader()
            w.writerows(r29_rows)
    print(f"R29 surrogate: student_raw covered "
          f"{sum(1 for r in r29_rows if r.get('student_raw_covered'))}"
          f"/{len(r29_rows)}", flush=True)

    # ---- stage 5: gates + verdict
    box_per_arm = {arm: box_metrics(records, arm) for arm in ARMS}
    merged = {}
    for arm in ARMS:
        m = dict(box_per_arm[arm])
        m.update({k: raw_per_arm[arm][k] for k in
                  ("sfx_cov", "glow_cov", "FP", "ALL_cov", "tone_FP")})
        merged[arm] = m
    ret = retention_metrics(records, r29_rows)
    g60 = gate60_metrics(records, gt_lines, box_by_i) if gt_lines else {
        arm: {"covered": 0, "gate6": 0, "lost": ["gt_lines_missing"]}
        for arm in ARMS}
    g60["n_lines"] = len(gt_lines)
    strata_sets = strata_defs(records)
    strata = {name: {arm: stratum_metrics(rs, arm) for arm in ARMS}
              for name, rs in strata_sets.items()}
    strata_ref = {}
    for name, sm in strata.items():
        strata_ref[name] = {
            "covered_rate": max(sm[a]["covered_rate"] or 0
                                for a in ("champ_old", "champ_a1")),
            "proxy_agg": max(sm[a]["proxy_agg"] or 0
                             for a in ("champ_old", "champ_a1")),
        }
    with open(out / "strata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "arm", "n", "covered_rate", "proxy_agg",
                    "p10", "seed0", "ref_covered_rate", "ref_proxy_agg"])
        for name, sm in strata.items():
            for arm in ARMS:
                m = sm[arm]
                w.writerow([name, arm, m["n"], m["covered_rate"],
                            m["proxy_agg"], m["p10"], m["seed0"],
                            strata_ref[name]["covered_rate"],
                            strata_ref[name]["proxy_agg"]])

    eye_rows = []
    by_i = {r["i"]: r for r in records}
    for case_id, i, note in EYE_CASES:
        st = sheet_store.get(i)
        if st is None:
            eye_rows.append({"case": case_id, "i": i, "note": note,
                             "pass": False, "missing": True})
            continue
        em = eye_case_metrics(st["ink"], st["seeds"]["champ_a1"],
                              st["seeds"]["student_raw"])
        eye_rows.append({"case": case_id, "i": i, "note": note,
                         "missing": False, **em})
    eye_pass = all(r["pass"] for r in eye_rows)
    with open(out / "eye_metrics.csv", "w", newline="") as f:
        keys = sorted({k for r in eye_rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(eye_rows)

    gates_by_arm, verdicts = {}, {}
    for arm in ARMS:
        gates_by_arm[arm] = build_gates(
            arm, box_per_arm[arm], raw_per_arm[arm],
            box_per_arm[TEACHER_ARM], box_per_arm["champ_old"],
            ret, g60, strata, strata_ref)
    for arm in ("student_raw", "student_a1"):
        axes = axis_table(merged[arm], merged[TEACHER_ARM])
        verdicts[arm] = {"verdict": verdict_for(
            gates_by_arm[arm], axes, p10_raw[arm],
            eye_pass if arm == "student_raw" else True),
            "axes": axes}
    gap = {
        "seed0_text_raw_minus_a1": (box_per_arm["student_raw"]["chapters_seed0_text"]
                                    - box_per_arm["student_a1"]["chapters_seed0_text"]),
        "sfx_agg_raw_minus_a1": (raw_per_arm["student_raw"]["sfx_cov"] or 0)
        - (raw_per_arm["student_a1"]["sfx_cov"] or 0),
        "student_a1_rescued": box_per_arm["student_a1"]["rescued"],
        "student_a1_suppressed": box_per_arm["student_a1"]["suppressed"],
        "r29_raw": ret.get("r29_student_raw"), "r29_a1": ret.get("r29_student_a1"),
    }

    with open(out / "gates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "gate", "value", "bar", "pass", "note"])
        for arm in ARMS:
            for x in gates_by_arm[arm]:
                w.writerow([arm, x["gate"], x["value"], x["bar"],
                            x["pass"], x["note"]])
    payload = {"student_name": args.student_name,
               "student_md5": stu_md5, "champion_md5": champ_md5,
               "thr": thr, "sweep_feasible_found": sweep_feasible,
               "sweep_frontier": frontier,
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
               "retention": ret, "gate60": g60,
               "strata": {n: {a: {k: v for k, v in sm[a].items()
                                  if k != "seed0_list"}
                              for a in ARMS} for n, sm in strata.items()},
               "strata_ref": strata_ref,
               "eye": eye_rows, "eye_pass": eye_pass,
               "distill_gap": gap,
               "gates": gates_by_arm, "verdicts": verdicts}
    (out / "gates.json").write_text(json.dumps(payload, indent=1, default=str))
    (out / "run_meta.json").write_text(json.dumps({
        "student": str(stu_path), "student_md5": stu_md5,
        "champion_md5": champ_md5, "thr": thr,
        "sweep_frontier": frontier, "smoke": args.smoke,
        "ctd_mask_md5": md5_of(Path(cm.__file__)),
        "reach_rounds": adapter.reach_rounds, "labels": str(labels_path),
        "rescue29": str(rescue29_path), "n_rescue29": len(rescue29),
        "gt_lines_n": len(gt_lines),
        "v3_proxy": str(v3_path) if v3_path else None,
        "proxy_check": proxy_check,
        "n_boxes": len(records), "equiv_check": equiv}, indent=1))

    # ---- stage 6: eye sheets
    def case_tiles(case_id, i, note):
        st = sheet_store.get(i)
        if st is None:
            return []
        r = by_i[i]
        em = next((x for x in eye_rows if x["case"] == case_id), {})
        diff = np.zeros((*st["crop"].shape[:2], 3), np.uint8)
        both = st["seeds"]["student_raw"] & st["seeds"]["champ_a1"]
        stu_only = st["seeds"]["student_raw"] & ~st["seeds"]["champ_a1"]
        tea_only = st["seeds"]["champ_a1"] & ~st["seeds"]["student_raw"]
        diff[both] = (120, 120, 120)
        diff[stu_only] = (0, 255, 0)
        diff[tea_only] = (0, 0, 255)
        diff_img = (st["crop"] * 0.4 + diff * 0.6).astype(np.uint8)
        return [
            _tile(st["crop"], f"{case_id} i{i} {r['chapter']} {r['slice']} orig"),
            _tile(_overlay(st["crop"], st["ink"], (0, 255, 255)),
                  f"i{i} ink_proxy {r['ink_proxy_px']}px"),
            _tile(_overlay(st["crop"], st["seeds"]["champ_a1"], (0, 255, 0)),
                  f"i{i} TEACHER champ_a1 seed={r['champ_a1_seed']} "
                  f"core={em.get('core_recall_teacher')}"),
            _tile(_overlay(st["crop"], st["seeds"]["student_raw"], (255, 0, 255)),
                  f"i{i} student_raw seed={r['student_raw_seed']} "
                  f"core={em.get('core_recall_student')}"),
            _tile(_overlay(st["crop"], st["growns"]["student_raw"], (255, 255, 0)),
                  f"i{i} student_raw grown={r['student_raw_grown']}"),
            _tile(diff_img,
                  f"i{i} diff grey=both green=stu-only red=teacher-only "
                  f"rim stu={em.get('rim_rate_student')} "
                  f"tea={em.get('rim_rate_teacher')}"),
        ]

    for case_id, i, note in EYE_CASES:
        _sheet(case_tiles(case_id, i, note),
               out / "sheets" / f"eye_{case_id}.jpg", cols=3)

    def box_tiles(idxs, cap=8):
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
            for arm, col in (("champ_a1", (0, 255, 0)),
                             ("student_raw", (255, 0, 255)),
                             ("student_a1", (255, 255, 0))):
                tiles.append(_tile(
                    _overlay(st["crop"], st["growns"][arm], col),
                    f"i{i} {arm} seed={r[f'{arm}_seed']} "
                    f"grown={r[f'{arm}_grown']}"))
        return tiles

    sfx_recs = [r for r in records if r["subclass"] == "sfx_sign"]
    hard_sfx = [r["i"] for r in sfx_recs
                if cov_class(r["student_raw_seed"], r["box_area"]) != "covered"]
    hard_sfx.sort(key=lambda i: by_i[i]["student_raw_seed"])
    _sheet(box_tiles(hard_sfx), out / "sheets" / "sheet_hard_sfx.jpg")
    dia_bad = [r["i"] for r in records if r["subclass"] == "dialogue"
               and any(cov_class(r[f"{a}_seed"], r["box_area"]) != "covered"
                       for a in ARMS)]
    _sheet(box_tiles(dia_bad), out / "sheets" / "sheet_dialogue.jpg")
    for typ, fname in (("glow", "sheet_glow_raw.jpg"),
                       ("sfx", "sheet_sfx_raw.jpg")):
        tiles = []
        for d in raw_data:
            if d["e"]["type"] != typ:
                continue
            tiles.append(_tile(d["img"], f"{d['e']['id']} orig"))
            tiles.append(_tile(_overlay(d["img"], d["mask"], (0, 255, 255)),
                               f"{d['e']['id']} GT {int(d['mask'].sum())}px"))
            for arm, col in (("champ_a1", (0, 255, 0)),
                             ("student_raw", (255, 0, 255)),
                             ("student_a1", (255, 255, 0))):
                pred = arm_pred(arm, d)
                cov, _ = crop_cov_fp(pred, d["mask"])
                tiles.append(_tile(_overlay(d["img"], pred, col),
                                   f"{d['e']['id']} {arm} cov={cov:.3f}"
                                   if cov is not None else d["e"]["id"]))
        _sheet(tiles, out / "sheets" / fname)

    # ---- stage 7: summary.md
    write_summary(out / "summary.md", args, merged, val_per_arm,
                  gates_by_arm, verdicts, equiv, thr, frontier,
                  proxy_check, p10_raw, sweep_feasible, ret, g60,
                  strata, strata_ref, eye_rows, eye_pass, gap)
    print((out / "summary.md").read_text(), flush=True)
    print("EVAL DISTILL DONE", flush=True)


def _f(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, int) and abs(v) >= 10000:
        return f"{v:,}"
    return str(v)


def write_summary(path, args, merged, val_per_arm, gates_by_arm, verdicts,
                  equiv, thr, frontier, proxy_check, p10_raw,
                  sweep_feasible, ret, g60, strata, strata_ref,
                  eye_rows, eye_pass, gap):
    L = [f"## CTD distill-rescue eval — `{args.student_name}`"
         f"{' (SMOKE)' if args.smoke else ''}", ""]
    if not sweep_feasible:
        L.append("**WARNING: threshold sweep found NO feasible thr "
                 "(raw FP<=0.05 + dialogue floor + glow_neg cap) — "
                 "best-score fallback used. See threshold_sweep.csv.**")
        L.append("")
    L.append(f"Frozen student thr (raw22+val-glow sweep): {thr}. "
             f"Frontier: feasible={frontier['n_feasible']}, "
             f"max glow on grid={_f(frontier['max_glow_on_grid'])}, "
             f"max dialogue at FP<=0.05={_f(frontier['max_dia_at_fp_le_005'])}, "
             f"max SFX at FP<=0.05={_f(frontier['max_sfx_at_fp_le_005'])}, "
             f"min FP={_f(frontier['min_fp_on_grid'])}, "
             f"thr at grid edge={frontier['thr_at_grid_edge']}. "
             f"Teacher = champ_a1. Gated arm = student_raw (model-only). "
             f"Replica equivalence vs letter_mask: {equiv['checked']} "
             f"boxes, max seed diff {equiv['max_seed_diff']}, max grown "
             f"diff {equiv['max_grown_diff']}. Ink proxy: "
             f"{proxy_check['mode']}, px-exact vs labels "
             f"{proxy_check['exact']}/{proxy_check['n']} (max diff "
             f"{proxy_check['max_diff']}).")
    L.append("")
    L.append(f"Retention: R29 student_raw={ret.get('r29_student_raw')}/"
             f"{ret.get('r29_n')} (teacher={ret.get('r29_champ_a1')}, "
             f"student_a1={ret.get('r29_student_a1')}); "
             f"Rb student_raw={ret.get('rb_student_raw')}/{ret.get('rb_n')}; "
             f"A1-gain set={ret.get('a1_gain_student_raw')}/"
             f"{ret.get('a1_gain_n')}. GATE60 lines student_raw="
             f"{g60['student_raw']['covered']}/{g60.get('n_lines')} "
             f"(gate6={g60['student_raw']['gate6']}/6, teacher="
             f"{g60['champ_a1']['covered']}). Eye core/rim: "
             f"{'PASS' if eye_pass else 'FAIL'} "
             f"({sum(1 for r in eye_rows if r['pass'])}/{len(eye_rows)} cases). "
             f"Distill gap (raw-a1): seed0 {_f(gap['seed0_text_raw_minus_a1'])}, "
             f"SFX agg {_f(gap['sfx_agg_raw_minus_a1'])}, "
             f"student_a1 rescued={gap['student_a1_rescued']} "
             f"suppressed={gap['student_a1_suppressed']}.")
    L.append("")
    L.append("| metric | champ_old | champ_a1 (teacher) | student_raw | student_a1 |")
    L.append("|---|---|---|---|---|")
    rows = [
        ("lost dialogue (331)", "lost_dialogue"),
        ("dialogue partial", "dialogue_partial"),
        ("SFX frac03 n221 (blind=fail)", "sfx_frac03_n221"),
        ("SFX frac03 n218", "sfx_frac_recall03"),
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
        ("ch124 seed0-text (170)", "ch124_seed0_text"),
        ("ch124 seed0 all (180)", "ch124_seed0_all"),
        ("grown chapters px", "grown_chapters"),
        ("grown ch124 px", "grown_ch124"),
        ("false-grown art px", "false_grown_art_px"),
    ]
    for name, key in rows:
        L.append(f"| {name} | " + " | ".join(_f(merged[a].get(key))
                                             for a in ARMS) + " |")
    L.append("")
    L.append("Tail strata (covered-rate | proxy-agg; ref = best incumbent):")
    for name, sm in strata.items():
        L.append(f"- {name} (n={sm['student_raw']['n']}): " + " | ".join(
            f"{a} {_f(sm[a]['covered_rate'])}|{_f(sm[a]['proxy_agg'])}"
            for a in ARMS)
            + f" (ref {_f(strata_ref[name]['covered_rate'])}|"
              f"{_f(strata_ref[name]['proxy_agg'])})")
    if val_per_arm.get("student_raw"):
        L.append("")
        L.append("Val subsets (cov|FP; probe only — val cannot gate):")
        for sub in ("glow_synth", "glow_real", "glow_old", "glow_neg",
                    "sfx", "dialogue"):
            L.append(f"- {sub}: " + " | ".join(
                f"{_f(val_per_arm[a][sub]['cov'])}|"
                f"{_f(val_per_arm[a][sub]['FP'])}" for a in ARMS)
                + f" (n={val_per_arm['student_raw'][sub]['n']})")
    L.append("")
    L.append("Eye cases (core_recall teacher→student | rim teacher→student):")
    for r in eye_rows:
        if r.get("missing"):
            L.append(f"- {r['case']} i{r['i']}: MISSING (smoke?)")
        else:
            L.append(f"- {r['case']} i{r['i']}: "
                     f"{_f(r['core_recall_teacher'])}→"
                     f"{_f(r['core_recall_student'])} | "
                     f"{_f(r['rim_rate_teacher'])}→"
                     f"{_f(r['rim_rate_student'])} → "
                     f"{'PASS' if r['pass'] else 'FAIL'}")
    for arm in ("student_raw", "student_a1"):
        L.append("")
        L.append(f"### Gates — {arm}: **{verdicts[arm]['verdict']}**"
                 f"{' (REFERENCE arm — verdict does not gate distill)' if arm == 'student_a1' else ''}")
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
    L.append("Distill rule: DISTILL_WIN (student_raw passes every hard "
             "gate, no axis loss, raw P10>=0.25, eye PASS) makes the "
             "student eligible to replace champion+A1 decode and "
             "triggers ablation_after_distill.py for layer removal. "
             "DISTILL_WIN_WITH_CAVEATS requires human eye-check of "
             "sheets/ + app-stage GATE60/R29 confirmation before any "
             "deploy decision. NEAR_MISS/FAIL: iterate (data/teacher "
             "targets), do not deploy. Eligibility is necessary, not "
             "sufficient: deploy still needs the strongest-chapter "
             "test + user order.")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
