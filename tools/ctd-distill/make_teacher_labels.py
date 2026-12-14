#!/usr/bin/env python3
"""CTD DISTILL-RESCUE — teacher label generator (Worker A).

Teacher = champion `phe_hn06v2_s0` + A1 decode (thr 0.35 / T 0.75 +
rescue Rb + suppressor S3) + the full rescue pipeline of the ablation
rig (31 layers minus `_expand_bubble_blur_halo`, the one layer the
ablation removed). The student (single-head CTD) learns the
post-rescue mask produced here.

Nothing in this file re-implements rescue logic. Every rescue step is
the real appcopy code of `tools/ctd-ablation/appcopy-pin`
(ctd_mask md5 963199297a447a4d780a06c3494ddc36, REACH_ROUNDS=0):

  * probability components + V6 merge branch replica
    (eval_twoheads.AppAdapter.components/merged — the A1 cache replica,
    proven to reproduce the published A1/champ_a1 gate numbers;
    `--prob-mode app` switches to cm.probability() directly)
  * cm._merge_coarse_prob, cm._faint_letters, cm._line_art
    (F2-gated to identity at load: champ_a1 was computed against
    the live app where KIUYHA_F2_LINEART=False — see load_app),
    cm.text_size, cm.grow (outline + Lab spread + prune + cm._fringe),
    cm._edge_fragments, cm._plate
  * slice mode: KiuyhaTextDetector.detect (all T2 mask-source swaps,
    gates, box surgery, _rescue_boxes, bubble refine) with
    kd.letter_mask patched to the A1 teacher letter_mask, then
    mask_builder.build_mask (repair-ink + adaptive dilate; blur-halo
    expand patched to identity = removed layer)

The only new code is the A1 decode glue (temperature / S3 / Rb
component filters, copied semantics from
tools/ctd-v4-twoheads/eval_twoheads.py:final_seed_a1) and the label
policy (GT anchor / negative policy, see worker-a.md).

Modes:
  crops     dataset-v4 crops -> per-crop teacher planes + label_final
  boxes604  ctd-eval-v1 604 fixed Kiuyha boxes -> per-box crops
            (teacher grown + build_mask final), slice-level T2-16
  detect    ctd-eval-v1 slices -> full Kiuyha detect (T2-1..T2-16)
            -> per-alive-box crops
  agnes     Agnes clean pairs (dataset-hayai-bulk) -> extra crops
            whose GT anchor is diff(orig, clean)
  verify604 boxes604 teacher only; assert published champ_a1 totals

Outputs (under --out):
  labels/<id>.npz      planes: label_final, grown, seed (uint8 0/255),
                       pT (uint16 prob*65535), pm (uint16, optional),
                       gt (uint8, when a GT/anchor mask exists)
  masks/<id>_mask.png  label_final as PNG (train-rig drop-in)
  crops/<id>_crop.png  crop image (copied; boxes604/detect/agnes)
  meta.jsonl           one row per crop/box (see META_FIELDS)
  summary.json         aggregates + sanity verdicts
  sheets/*.png         eye-check sheets (worst GT-miss / NEG FP /
                       highest rescued share)
  dataset.json         (crops/agnes) drop-in dataset manifest whose
                       `mask` points at the teacher label_final

Resume-safe: existing labels/<id>.npz are skipped (meta rows are
rebuilt from the npz sidecar `meta_json` entry). Shard with
--shard i/n (deterministic on sorted ids).

Deps (v4 workflow): numpy, opencv-python-headless, onnxruntime,
Pillow. No torch.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)

# ------------------------------------------------------------------ constants
EPS = 1e-6
A1_THR, A1_T = 0.35, 0.75
PLAIN_THR = 0.30                      # old decode (counterfactual)
RESCUE_RB = {"thr": 0.03, "A": 30, "G": 0.10, "P": 0.0, "K": 1, "Atot": 50}
SUPP_S3 = {"A": 300, "P": 0.55, "G": 0.15}
CHAMPION_MD5 = "b25bb553898796eda0bd43aabf28da1b"
CTD_MASK_PIN_MD5 = "963199297a447a4d780a06c3494ddc36"
# Published champ_a1 gate totals (eval_twoheads results s0, 604 boxes):
# chapters seed0/grown, ch124 seed0/grown; seed px totals alongside.
# Values = per_box.csv sums of artifact ctd-twoheads-eval-th2r0-s0
# (run 49201248172), cross-checked against its summary.md grown px
# and reproduced px-exact per box by the Worker-A2 repro. The earlier
# chapters values (seed 7764687 / grown 12794233, old 8480468 /
# 13786933) disagreed with that artifact by 2/4 px (old: -3/+47).
EXPECTED_CHAMP_A1 = {
    "chapters": {"seed0": 5, "seed": 7764689, "grown": 12794237, "n": 424},
    "ch124": {"seed0": 2, "seed": 3627828, "grown": 6756312, "n": 180},
}
EXPECTED_CHAMP_OLD = {
    "chapters": {"seed0": 15, "seed": 8480465, "grown": 13786980, "n": 424},
    "ch124": {"seed0": 6, "seed": 3806839, "grown": 6994029, "n": 180},
}
NEG_TYPES = {"hard_negative", "negative", "glow_neg", "screentone"}
CANVAS_PAD = 72          # replicate border around standalone crops
BOX_EXPAND = 0.12        # GT-bbox -> emulated Kiuyha frame looseness
SLICE_CROP_MARGIN = 16   # build_mask dilate (7-9px) + repair reach
META_FIELDS = [
    "id", "mode", "type", "group", "split", "subtype", "slice", "box",
    "first", "crop_w", "crop_h", "gt_px", "seed_raw_px", "faint_added_px",
    "lineart_removed_px", "seed_px", "seed_plain_px", "suppressed_px",
    "suppressed_comps", "rb_fired", "rb_seed_px", "grown_px",
    "grow_added_px", "fringe_added_px", "plate_added_px",
    "grown_plain_px", "rescued_px", "suppressed_net_px",
    "gt_recall_teacher", "gt_missed_px", "teacher_fp_px",
    "anchor_added_px", "anchor_comps", "teacher_total_miss",
    "label_px", "label_source", "mask_source", "branch", "secs",
    "seg_px", "raw_px", "rescue_seg_px", "suppress_seg_px",
    "suppressed_seg_px", "rb_seg_px", "rescue_px", "suppress_px",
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


# ------------------------------------------------------------------ app load
def load_app(appcopy: Path, ctd_model: Path):
    """Import the pinned appcopy; point its CTD session at the champion."""
    os.environ["MANGA_CTD_MODEL"] = str(ctd_model)
    os.environ.setdefault("MANGA_ORT_INTRA_OP_THREADS", "1")
    os.environ.setdefault("MANGA_ORT_CPU_MEM_ARENA", "0")
    os.environ.setdefault("MANGA_ORT_MEM_PATTERN", "0")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.path.insert(0, str(appcopy))
    if (appcopy / "vendor").is_dir():
        sys.path.insert(0, str(appcopy / "vendor"))
    import importlib.util
    if importlib.util.find_spec("loguru") is None:
        stub = types.ModuleType("loguru")

        class _L:
            def __getattr__(self, _):
                return lambda *a, **k: None
        stub.logger = _L()
        sys.modules["loguru"] = stub
    if importlib.util.find_spec("fastapi") is None:
        fa = types.ModuleType("fastapi")

        class H(Exception):
            def __init__(self, status_code=500, detail=None, **k):
                super().__init__(detail)
                self.status_code = status_code
        fa.HTTPException = H
        sys.modules["fastapi"] = fa
    import app.config as app_config
    import app.detector.ctd_mask as cm
    pin = appcopy / "app" / "detector" / "ctd_mask.py"
    got = md5_of(pin) if pin.exists() else "?"
    print(f"appcopy={appcopy} ctd_mask md5={got} "
          f"REACH_ROUNDS={cm.REACH_ROUNDS} THRESHOLD={cm.THRESHOLD}",
          flush=True)
    if "appcopy-pin" in str(appcopy) and got != CTD_MASK_PIN_MD5:
        raise SystemExit(f"ctd_mask pin md5 mismatch: {got} != "
                         f"{CTD_MASK_PIN_MD5}")
    assert cm.REACH_ROUNDS == 0, "teacher assumes REACH_ROUNDS=0"
    # F2 replica. The champ_a1 gate numbers were produced by
    # eval_twoheads against the LIVE repo app (--app-dir ., run
    # 49201248172 @ 6e782ac), not against this pin. Live ctd_mask
    # _line_art opens with `if not KIUYHA_F2_LINEART: return seed`,
    # and app/parameters.py defaults MANGA_KIUYHA_F2=True ->
    # KIUYHA_F2_LINEART=False, so champ_a1 ran with _line_art as
    # identity. The pin predates the gate and really deletes
    # line-art px: verify604 then under-seeds chapters by 21,091 px
    # (-0.27%) and zeroes one extra ch124 box (run 49289162685).
    # Mirror parameters.py _env_bool semantics exactly.
    def _env_bool(name, default):
        raw = os.getenv(name, "").strip().lower()
        if not raw:
            return bool(default)
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
        return bool(default)

    _f2 = _env_bool("MANGA_KIUYHA_F2", True)
    if not _env_bool("MANGA_KIUYHA_F2_LINEART", not _f2):
        cm._line_art = lambda around, seed, at, prob=None: seed
        print("F2 replica: _line_art -> identity "
              "(KIUYHA_F2_LINEART=False, live-app semantics)",
              flush=True)
    app_config.CTD_MODEL = str(ctd_model)
    cm.CTD_MODEL = str(ctd_model)
    cm._session = None
    if md5_of(ctd_model) != CHAMPION_MD5:
        print(f"WARNING champion md5 {md5_of(ctd_model)} != "
              f"{CHAMPION_MD5} (teacher model differs from spec)",
              flush=True)
    return cm


# ------------------------------------------------- probability (A1 replica)
def components(cm, crop):
    """Per-scale probs + V6 branch (eval_twoheads AppAdapter replica).

    Branch logic mirrors the a1-e2e appcopy probability() (mid_large
    guard on the clear branch); cm._prob and cm._merge_coarse_prob are
    the real appcopy functions.
    """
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
    clear_share = getattr(cm, "V6_CLEAR_CORE_SHARE", 0.015)
    if not mid_large and float((p1 > cm.CORE).mean()) >= clear_share:
        return "clear", d
    d["0.5"] = cm._prob(crop, 0.5)
    if mid_large:
        d["0.25"] = cm._prob(crop, 0.25)
        return "midlarge", d
    merged = merged_prob(cm, "fuse05", d, PLAIN_THR)
    if min(h, w) < 120 and max(h, w) < 320 and \
            float((merged > cm.CORE).mean()) < clear_share:
        d["1.5"] = cm._prob(crop, 1.5)
        return "small15", d
    return "fuse05", d


def merged_prob(cm, branch, d, thr):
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


def teacher_pm(cm, crop, prob_mode):
    """Merged champion probabilities for a first-rect crop.

    Returns (pm35, branch, pm30): the A1 merge at THRESHOLD=0.35 and
    the old-decode merge at THRESHOLD=0.30, both from the same
    components (eval_twoheads probs["champ35"] / probs["champ30"]).
    The plain counterfactual must decode pm30 — decoding pm35 at
    thr 0.30 is not champ_old (_merge_coarse_prob is THRESHOLD-
    dependent; chapters plain seed then misses champ_old by ~130k px).
    """
    if prob_mode == "app":
        pm = cm.probability(crop)
        return pm, "app", pm
    branch, d = components(cm, crop)
    # A1 merge is computed at THRESHOLD=0.35 (eval_twoheads semantics:
    # merged at the A1 thr, then temperature, then seed = p_T > 0.35).
    return (merged_prob(cm, branch, d, A1_THR), branch,
            merged_prob(cm, branch, d, PLAIN_THR))


# ------------------------------------------------------------------ box ctx
class BoxCtx:
    """First-rect context, same geometry as cm.letter_mask/eval BoxCtx."""

    def __init__(self, cm, img, box, at_edge=None, inner=None):
        x1, y1, x2, y2 = (int(v) for v in box)
        h, w = img.shape[:2]
        pad = min(48, max(8, int((y2 - y1) * cm.PAD_SHARE)))
        self.first = (max(0, x1 - pad), max(0, y1 - pad),
                      min(w, x2 + pad), min(h, y2 + pad))
        fx1, fy1, fx2, fy2 = self.first
        self.crop = img[fy1:fy2, fx1:fx2].copy()
        self.grad = grad_map(self.crop)
        ex1, ey1 = max(0, fx1 - cm.RING), max(0, fy1 - cm.RING)
        ex2, ey2 = min(w, fx2 + cm.RING), min(h, fy2 + cm.RING)
        self.around = img[ey1:ey2, ex1:ex2].copy()
        self.at = (fy1 - ey1, fx1 - ex1)
        self.img_shape = (h, w)
        self.at_edge = at_edge if at_edge is not None else \
            (fy1 == 0, fy2 == h)
        self.inner = inner if inner is not None else \
            (fx1 > 0, fy1 > 0, fx2 < w, fy2 < h)
        ring = np.ones(self.around.shape[:2], bool)
        oy, ox = self.at
        ring[oy:oy + self.crop.shape[0], ox:ox + self.crop.shape[1]] = False
        self.bg = cv2.cvtColor(self.around, cv2.COLOR_BGR2LAB)[ring]


FRINGE_ADDED = {"px": 0}


def grown_from_seed(cm, ctx, seed, p):
    """cm.grow (+_fringe inside) -> _edge_fragments -> _plate. Real code."""
    size = cm.text_size(seed, p)
    FRINGE_ADDED["px"] = 0
    grown = cm.grow(ctx.crop, seed, ctx.bg, int(size * cm.REACH))
    fringe_px = FRINGE_ADDED["px"]
    grown = cm._edge_fragments(ctx.crop, seed, grown, size, ctx.at_edge)
    plate = cm._plate(ctx.crop, seed, grown, ctx.bg, size, ctx.inner)
    plate_px = 0
    if plate is not None:
        plate_px = int((plate & ~grown).sum())
        grown = grown | plate
    return grown, fringe_px, plate_px


def final_seed_a1(cm, ctx, pm):
    """A1 decode: temp -> seed -> faint -> line_art -> S3 -> Rb.

    Semantics copied from eval_twoheads.final_seed_a1; faint/line_art
    are the real cm functions. Returns (seed, pT, stats, seg_planes).

    seg_planes implements the Worker-B dataset contract: mask_teacher
    is seg-level (p_T>thr OR Rb-kept, minus S3-cut, BEFORE
    _faint_letters/_line_art) so the student does not learn a
    line_art-thinned mask. S3 for the seg plane is evaluated on
    seg0 components with the same rule; the A1 seed path keeps the
    canonical post-faint/line_art S3 (suppressed_px).
    """
    p = temp(pm, A1_T)
    old = cm.THRESHOLD
    cm.THRESHOLD = A1_THR
    try:
        seed = p > A1_THR
        st = {"seed_raw_px": int(seed.sum())}
        # --- seg-level teacher plane (Worker B contract) ---
        seg = seed.copy()
        st["suppressed_seg_px"] = 0
        if seg.any():
            labels0, fs0 = comp_feats(seg, p, ctx.grad)
            drop0 = [f["id"] for f in fs0 if supp_drop(f, SUPP_S3)]
            if drop0:
                dm0 = np.isin(labels0, drop0)
                st["suppressed_seg_px"] = int((seg & dm0).sum())
                seg = seg & ~dm0
        seg_planes = {"seg": seg, "raw": pm > PLAIN_THR,
                      "rb_comps": np.zeros_like(seg)}
        # --- canonical A1 seed path ---
        s2 = cm._faint_letters(seed, p)
        st["faint_added_px"] = int(s2.sum() - seed.sum())
        seed = s2
        s2 = cm._line_art(ctx.around, seed, ctx.at, prob=p)
        st["lineart_removed_px"] = int(seed.sum() - s2.sum())
        seed = s2
        st.update(suppressed_px=0, suppressed_comps=0,
                  rb_fired=0, rb_seed_px=0)
        if seed.any():
            labels, fs = comp_feats(seed, p, ctx.grad)
            drop = [f["id"] for f in fs if supp_drop(f, SUPP_S3)]
            if drop:
                drop_mask = np.isin(labels, drop)
                st["suppressed_px"] = int((seed & drop_mask).sum())
                st["suppressed_comps"] = len(drop)
                seed = seed & ~drop_mask
        if not seed.any():
            cand = pm > RESCUE_RB["thr"]
            if cand.any():
                labels, fs = comp_feats(cand, pm, ctx.grad)
                keep = rescue_keep_ids(fs, RESCUE_RB)
                if keep:
                    rb_comps = np.isin(labels, keep)
                    seg_planes["rb_comps"] = rb_comps
                    seg_planes["seg"] = seg_planes["seg"] | rb_comps
                    s2 = cm._faint_letters(rb_comps, pm)
                    s2 = cm._line_art(ctx.around, s2, ctx.at, prob=pm)
                    if s2.any():
                        seed = s2
                        st["rb_fired"] = 1
                        st["rb_seed_px"] = int(s2.sum())
        st["seed_px"] = int(seed.sum())
        seg = seg_planes["seg"]
        raw = seg_planes["raw"]
        seg_planes["rescue"] = seg & ~raw
        seg_planes["suppress"] = raw & ~seg
        st["seg_px"] = int(seg.sum())
        st["raw_px"] = int(raw.sum())
        st["rescue_seg_px"] = int(seg_planes["rescue"].sum())
        st["suppress_seg_px"] = int(seg_planes["suppress"].sum())
        st["rb_seg_px"] = int(seg_planes["rb_comps"].sum())
        return seed, p, st, seg_planes
    finally:
        cm.THRESHOLD = old


def final_seed_plain(cm, ctx, pm):
    """Old decode counterfactual: thr 0.30, T 1.0, faint+line_art."""
    old = cm.THRESHOLD
    cm.THRESHOLD = PLAIN_THR
    try:
        seed = cm._line_art(ctx.around,
                            cm._faint_letters(pm > PLAIN_THR, pm),
                            ctx.at, prob=pm)
        return seed
    finally:
        cm.THRESHOLD = old


def teacher_box(cm, ctx, prob_mode="components"):
    """Full T1 teacher for one box context. Returns (planes, stats)."""
    pm, branch, pm30 = teacher_pm(cm, ctx.crop, prob_mode)
    seed, pT, st, seg_planes = final_seed_a1(cm, ctx, pm)
    grown, fringe_px, plate_px = grown_from_seed(cm, ctx, seed, pT)
    seed_plain = final_seed_plain(cm, ctx, pm30)
    grown_plain, _, _ = grown_from_seed(cm, ctx, seed_plain, pm30)
    st.update(
        branch=branch,
        seed_plain_px=int(seed_plain.sum()),
        grown_px=int(grown.sum()),
        grow_added_px=int(grown.sum() - seed.sum()),
        fringe_added_px=int(fringe_px),
        plate_added_px=int(plate_px),
        grown_plain_px=int(grown_plain.sum()),
        rescued_px=int((grown & ~grown_plain).sum()),
        suppressed_net_px=int((grown_plain & ~grown).sum()),
    )
    planes = {"pm": pm, "pT": pT, "seed": seed, "grown": grown,
              "grown_plain": grown_plain, "seed_plain": seed_plain,
              **seg_planes}
    return planes, st


# ------------------------------------------------------------- label policy
def apply_label_policy(grown, gt, entry_type, neg_policy="empty",
                       anchor="gt"):
    """label_final from teacher grown + GT anchor (worker-a.md §4).

    NEG types: label is empty (teacher FP is metadata, not taught).
    Positive: GT components with zero teacher overlap are added whole
    (teacher total/partial glyph miss must not teach "glyph = bg");
    components the teacher touches keep the teacher boundary.
    """
    label = grown.copy()
    out = {"anchor_added_px": 0, "anchor_comps": 0,
           "teacher_total_miss": 0}
    if entry_type in NEG_TYPES and neg_policy == "empty":
        return np.zeros_like(grown), out
    if gt is None or anchor == "none" or not gt.any():
        return label, out
    if not grown.any():
        out["teacher_total_miss"] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        gt.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        comp = labels == i
        if not (comp & grown).any():
            label |= comp
            out["anchor_added_px"] += int(comp.sum())
            out["anchor_comps"] += 1
    return label, out


def gt_stats(grown, gt):
    if gt is None:
        return {"gt_px": -1, "gt_recall_teacher": -1.0,
                "gt_missed_px": -1, "teacher_fp_px": -1}
    gt_px = int(gt.sum())
    hit = int((grown & gt).sum())
    dil = cv2.dilate(gt.astype(np.uint8),
                     np.ones((7, 7), np.uint8)) > 0 if gt_px else gt
    return {
        "gt_px": gt_px,
        "gt_recall_teacher": round(hit / gt_px, 4) if gt_px else -1.0,
        "gt_missed_px": gt_px - hit,
        "teacher_fp_px": int((grown & ~dil).sum()),
    }


# ------------------------------------------------------------------ IO utils
def shard_ok(idx, shard):
    if not shard:
        return True
    i, n = shard
    return idx % n == i


def parse_shard(s):
    if not s:
        return None
    i, n = s.split("/")
    return int(i), int(n)


def save_label(out: Path, cid: str, planes: dict, meta: dict,
               crop_img=None, save_pm=False):
    """Persist planes + Worker-B-contract PNGs.

    Layout: masks/<id>_mask.png = GT ink (empty for teacher-only
    entries is written as an all-zero PNG; the manifest `mask` field
    is "" there per contract), teacher/<id>_teacher.png = seg-level
    mask_teacher, teacher/<id>_rescue.png / _suppress.png / _raw.png
    / _grown.png / _seed.png auxiliary planes.
    """
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "teacher").mkdir(parents=True, exist_ok=True)
    npz = {
        "label_final": (planes["label_final"] > 0).astype(np.uint8) * 255,
        "grown": (planes["grown"] > 0).astype(np.uint8) * 255,
        "seed": (planes["seed"] > 0).astype(np.uint8) * 255,
        "pT": np.clip(planes["pT"] * 65535, 0, 65535).astype(np.uint16),
        "meta_json": json.dumps(meta),
    }
    for k in ("seg", "raw", "rescue", "suppress", "rb_comps"):
        if k in planes:
            npz[k] = (planes[k] > 0).astype(np.uint8) * 255
    if "final" in planes:
        npz["final"] = (planes["final"] > 0).astype(np.uint8) * 255
    if planes.get("gt") is not None:
        npz["gt"] = (planes["gt"] > 0).astype(np.uint8) * 255
    if save_pm:
        npz["pm"] = np.clip(planes["pm"] * 65535, 0, 65535).astype(np.uint16)
    np.savez_compressed(out / "labels" / f"{cid}.npz", **npz)
    gt_png = npz.get("gt", np.zeros_like(npz["label_final"]))
    cv2.imwrite(str(out / "masks" / f"{cid}_mask.png"), gt_png)
    cv2.imwrite(str(out / "teacher" / f"{cid}_teacher.png"),
                npz.get("seg", npz["seed"]))
    for k, suffix in (("rescue", "rescue"), ("suppress", "suppress"),
                      ("raw", "raw"), ("grown", "grown"),
                      ("seed", "seed")):
        if k in npz:
            cv2.imwrite(str(out / "teacher" / f"{cid}_{suffix}.png"),
                        npz[k])
    if crop_img is not None:
        (out / "crops").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "crops" / f"{cid}_crop.png"), crop_img)


def contract_entry(cid, entry_type, group, split, meta, has_gt,
                   extra=None):
    """One dataset.json entry in the Worker-B contract shape."""
    e = {
        "id": cid, "type": entry_type, "group": group,
        "crop": f"crops/{cid}_crop.png",
        "mask": f"masks/{cid}_mask.png" if has_gt else "",
        "split": split, "weight": 1.0, "repeat": 1, "window": True,
        "label_source": ("gt+teacher" if has_gt else "teacher"),
        "mask_teacher": f"teacher/{cid}_teacher.png",
        "mask_rescue": f"teacher/{cid}_rescue.png",
        "mask_suppress": f"teacher/{cid}_suppress.png",
        "mask_raw": f"teacher/{cid}_raw.png",
        "mask_grown": f"teacher/{cid}_grown.png",
        "rescue_px": int(meta.get("rescue_seg_px", 0)),
        "suppress_px": int(meta.get("suppress_seg_px", 0)),
        "teacher_seed_px": int(meta.get("seed_px", 0)),
        "teacher_grown_px": int(meta.get("grown_px", 0)),
        "rb_fired": int(meta.get("rb_fired", 0)),
    }
    if extra:
        e.update(extra)
    return e


def load_meta_sidecar(out: Path, cid: str):
    p = out / "labels" / f"{cid}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return json.loads(str(z["meta_json"]))


def write_meta(out: Path, rows: list):
    with open(out / "meta.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def base_meta(cid, mode, entry_type="", group="", split="", subtype="",
              slice_name="", box=None, first=None, shape=(0, 0)):
    return {"id": cid, "mode": mode, "type": entry_type, "group": group,
            "split": split, "subtype": subtype, "slice": slice_name,
            "box": list(box) if box is not None else None,
            "first": list(first) if first is not None else None,
            "crop_w": int(shape[1]), "crop_h": int(shape[0]),
            "mask_source": "text_segmenter", "label_source": "grown"}


def finish_meta(meta, st, planes, gt, label, pol, t0):
    meta.update(st)
    meta.update(gt_stats(planes["grown"], gt))
    meta.update(pol)
    meta["label_px"] = int(label.sum())
    # Worker-B manifest aliases (seg-level rescue/suppress px)
    meta["rescue_px"] = int(meta.get("rescue_seg_px", 0))
    meta["suppress_px"] = int(meta.get("suppress_seg_px", 0))
    meta["secs"] = round(time.time() - t0, 2)
    return meta


# ------------------------------------------------------------------ crops
def crop_box_from_gt(gt, w, h):
    """Emulated Kiuyha frame: GT bbox + looseness; centered box if empty."""
    ys, xs = np.nonzero(gt)
    if len(xs) == 0:
        return (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    mx = max(6, int(BOX_EXPAND * (x2 - x1)))
    my = max(6, int(BOX_EXPAND * (y2 - y1)))
    return (max(0, x1 - mx), max(0, y1 - my),
            min(w, x2 + mx), min(h, y2 + my))


def run_crops(cm, args):
    ds = Path(args.dataset_dir)
    man = json.loads((ds / "dataset.json").read_text())
    entries = sorted(man["entries"], key=lambda e: e["id"])
    out = Path(args.out)
    rows, out_entries = [], []
    P = CANVAS_PAD
    for idx, e in enumerate(entries):
        if not shard_ok(idx, args.shard):
            continue
        if args.limit and len(rows) >= args.limit:
            break
        cid = e["id"]
        done = load_meta_sidecar(out, cid)
        if done is not None:
            rows.append(done)
            out_entries.append(e)
            continue
        t0 = time.time()
        img = cv2.imread(str(ds / e["crop"]))
        gt = cv2.imread(str(ds / e["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        h, w = img.shape[:2]
        canvas = cv2.copyMakeBorder(img, P, P, P, P, cv2.BORDER_REPLICATE)
        box = crop_box_from_gt(gt, w, h)
        cbox = (box[0] + P, box[1] + P, box[2] + P, box[3] + P)
        ys, _ = np.nonzero(gt)
        at_edge = (bool(len(ys) and ys.min() == 0),
                   bool(len(ys) and ys.max() == h - 1))
        inner = (box[0] > 0, box[1] > 0, box[2] < w, box[3] < h)
        ctx = BoxCtx(cm, canvas, cbox, at_edge=at_edge, inner=inner)
        planes, st = teacher_box(cm, ctx, args.prob_mode)
        # map first-rect planes back to crop coordinates
        fx1, fy1, fx2, fy2 = ctx.first
        ox, oy = fx1 - P, fy1 - P

        def place(plane, fill=0.0):
            full = np.full((h, w), fill, dtype=plane.dtype)
            sx1, sy1 = max(0, -ox), max(0, -oy)
            dx1, dy1 = max(0, ox), max(0, oy)
            sx2 = min(plane.shape[1], w - ox)
            sy2 = min(plane.shape[0], h - oy)
            if sx2 > sx1 and sy2 > sy1:
                full[dy1:dy1 + (sy2 - sy1), dx1:dx1 + (sx2 - sx1)] = \
                    plane[sy1:sy2, sx1:sx2]
            return full

        grown = place(planes["grown"].astype(bool))
        label, pol = apply_label_policy(grown, gt, e["type"],
                                        args.neg_policy, args.anchor)
        meta = base_meta(cid, "crops", e["type"], e.get("group", ""),
                         e.get("split", ""), slice_name=e["crop"],
                         box=box, first=(ox, oy, ox + ctx.crop.shape[1],
                                         oy + ctx.crop.shape[0]),
                         shape=(h, w))
        finish_meta(meta, st, {"grown": grown}, gt, label, pol, t0)
        save_label(out, cid,
                   {"label_final": label, "grown": grown,
                    "seed": place(planes["seed"].astype(bool)),
                    "seg": place(planes["seg"].astype(bool)),
                    "raw": place(planes["raw"].astype(bool)),
                    "rescue": place(planes["rescue"].astype(bool)),
                    "suppress": place(planes["suppress"].astype(bool)),
                    "rb_comps": place(planes["rb_comps"].astype(bool)),
                    "pT": place(planes["pT"].astype(np.float32)),
                    "pm": place(planes["pm"].astype(np.float32)),
                    "gt": gt},
                   meta, crop_img=img, save_pm=args.save_pm)
        rows.append(meta)
        out_entries.append(e)
        if len(rows) % 200 == 0:
            print(f"crops {len(rows)} last={cid} "
                  f"grown={meta['grown_px']} gt_recall="
                  f"{meta['gt_recall_teacher']}", flush=True)
    # drop-in dataset manifest in the Worker-B contract shape:
    # mask = GT ink, mask_teacher = seg-level teacher, GT wins
    # conflicts in the student loss (label_source gt+teacher).
    meta_by_id = {r["id"]: r for r in rows}
    new_entries = []
    for e in out_entries:
        m = meta_by_id[e["id"]]
        ne = contract_entry(
            e["id"], e["type"], e.get("group", ""), e.get("split", ""),
            m, has_gt=True,
            extra={"weight": float(e.get("weight", 1.0)),
                   "repeat": e.get("repeat", 1),
                   "window": bool(e.get("window", False)),
                   "source": e.get("source", ""),
                   "gt_mask_src": e["mask"]})
        new_entries.append(ne)
    (out / "dataset.json").write_text(json.dumps(
        {"entries": new_entries,
         "teacher_meta": {"teacher": "phe_hn06v2_s0+A1+rescue31-halo",
                          "mask_teacher": "seg-level p_T>0.35 OR Rb-kept "
                                          "minus S3-cut, pre-faint/line_art",
                          "neg_policy": args.neg_policy,
                          "anchor": args.anchor,
                          "prob_mode": args.prob_mode}}, indent=1))
    return rows


# ------------------------------------------------------------- slice helpers
def load_boxes_labeled(path):
    if not path:
        return {}
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["chapter"], r["slice"], int(r["box_idx"]))] = r
    return out


def slice_final_mask(cm, img, box_planes):
    """build_mask over per-box grown planes (blur-halo layer removed)."""
    import app.detector.mask_builder as mb
    from app.detector.boxes import BubbleBox
    mb._expand_bubble_blur_halo = lambda mask, *a, **k: mask
    boxes = []
    for first, grown in box_planes:
        if not grown.any():
            continue
        boxes.append(BubbleBox(
            first[0], first[1], first[2], first[3], 1.0,
            mask=(grown.astype(np.uint8) * 255),
            source_model="phe_hn06v2_s0", mask_source="text_segmenter",
            safe_to_inpaint=True, ocr_eligible=True))
    return mb.build_mask(img.shape[:2], boxes, crop_img=img,
                         repair_ink=True) > 127


def emit_slice_crop(out, cid, img, rect, planes, meta, args):
    x1, y1, x2, y2 = rect
    crop = img[y1:y2, x1:x2]
    sub = {}
    for k in ("grown", "seed", "pT", "pm", "seg", "raw", "rescue",
              "suppress", "rb_comps"):
        if k in planes:
            sub[k] = planes[k][y1:y2, x1:x2]
    if "final" in planes:
        sub["final"] = planes["final"][y1:y2, x1:x2]
    label_src = sub["final"] if (args.label_source == "final"
                                 and "final" in sub) else sub["grown"]
    label, pol = apply_label_policy(label_src, None, "", "teacher",
                                    "none")
    meta["label_source"] = args.label_source
    save_label(out, cid, {**sub, "label_final": label}, meta,
               crop_img=crop, save_pm=args.save_pm)
    return label, pol


def run_boxes604(cm, args, verify_only=False):
    pkg = Path(args.pkg)
    man = json.loads((pkg / "manifest.json").read_text())
    labeled = load_boxes_labeled(args.boxes_labeled)
    out = Path(args.out)
    rows = []
    totals = {"chapters": {"seed0": 0, "seed": 0, "grown": 0, "n": 0},
              "ch124": {"seed0": 0, "seed": 0, "grown": 0, "n": 0}}
    jobs = []
    for gate in ("chapters", "ch124"):
        for j in man[gate]["jobs"]:
            jobs.append((gate, j))
    jobs.sort(key=lambda gj: (gj[0], gj[1]["img"]))
    expect = {}
    if args.expect_per_box:
        for r in csv.DictReader(open(args.expect_per_box)):
            expect[int(r["i"])] = r
    box_i = -1
    mismatches = []
    for jidx, (gate, j) in enumerate(jobs):
        if not shard_ok(jidx, args.shard):
            box_i += len(j["boxes"])
            continue
        img = cv2.imread(str(pkg / j["img"]))
        H, W = img.shape[:2]
        chapter = j.get("chapter", "ch124")
        canv = {k: np.zeros((H, W), bool)
                for k in ("grown", "seed", "seg", "raw", "rescue",
                          "suppress", "rb_comps")}
        canv_pT = np.zeros((H, W), np.float32)
        canv_pm = np.zeros((H, W), np.float32)
        box_planes, pending = [], []
        for b in j["boxes"]:
            box_i += 1
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            ctx = BoxCtx(cm, img, box)
            planes, st = teacher_box(cm, ctx, args.prob_mode)
            fx1, fy1, fx2, fy2 = ctx.first
            for k in canv:
                canv[k][fy1:fy2, fx1:fx2] |= planes[k]
            canv_pT[fy1:fy2, fx1:fx2] = np.maximum(
                canv_pT[fy1:fy2, fx1:fx2], planes["pT"])
            canv_pm[fy1:fy2, fx1:fx2] = np.maximum(
                canv_pm[fy1:fy2, fx1:fx2], planes["pm"])
            box_planes.append((ctx.first, planes["grown"]))
            totals[gate]["n"] += 1
            totals[gate]["seed"] += st["seed_px"]
            totals[gate]["grown"] += st["grown_px"]
            totals[gate]["seed0"] += int(st["seed_px"] == 0)
            if box_i in expect:
                er = expect[box_i]
                if int(er["champ_a1_seed"]) != st["seed_px"] or \
                        int(er["champ_a1_grown"]) != st["grown_px"]:
                    mismatches.append((box_i, st["seed_px"],
                                       er["champ_a1_seed"],
                                       st["grown_px"],
                                       er["champ_a1_grown"]))
            lab = labeled.get((chapter, j["slice"], b["box_idx"]), {})
            subtype = lab.get("subclass", "")
            if lab.get("label") == "art":
                subtype = "art"
            cid = f"{gate}_{chapter}_{Path(j['slice']).stem}_b{b['box_idx']:02d}"
            meta = base_meta(cid, "boxes604", lab.get("label", ""),
                             chapter, gate, subtype=subtype,
                             slice_name=j["slice"], box=box,
                             first=ctx.first, shape=(H, W))
            meta["box_i"] = box_i
            pending.append((cid, ctx, planes, st, meta))
        if verify_only:
            continue
        final = slice_final_mask(cm, img, box_planes)
        all_planes = {**canv, "pT": canv_pT, "pm": canv_pm,
                      "final": final}
        for cid, ctx, planes, st, meta in pending:
            done = load_meta_sidecar(out, cid)
            if done is not None:
                rows.append(done)
                continue
            t0 = time.time()
            fx1, fy1, fx2, fy2 = ctx.first
            M = SLICE_CROP_MARGIN
            rect = (max(0, fx1 - M), max(0, fy1 - M),
                    min(W, fx2 + M), min(H, fy2 + M))
            meta["crop_w"], meta["crop_h"] = rect[2] - rect[0], \
                rect[3] - rect[1]
            label, pol = emit_slice_crop(out, cid, img, rect,
                                         all_planes, meta, args)
            finish_meta(meta, st, {"grown": planes["grown"]}, None,
                        label, pol, t0)
            # meta was saved inside emit before finish; rewrite sidecar
            seg_sub = {k: all_planes[k][rect[1]:rect[3], rect[0]:rect[2]]
                       for k in ("seg", "raw", "rescue", "suppress",
                                 "rb_comps")}
            save_label(out, cid,
                       {"label_final": label,
                        "grown": all_planes["grown"][rect[1]:rect[3],
                                                      rect[0]:rect[2]],
                        "seed": all_planes["seed"][rect[1]:rect[3],
                                                    rect[0]:rect[2]],
                        **seg_sub,
                        "pT": all_planes["pT"][rect[1]:rect[3],
                                                rect[0]:rect[2]],
                        "pm": all_planes["pm"][rect[1]:rect[3],
                                                rect[0]:rect[2]],
                        "final": final[rect[1]:rect[3],
                                       rect[0]:rect[2]]},
                       meta, save_pm=args.save_pm)
            rows.append(meta)
        print(f"boxes604 {j['img']} boxes={len(j['boxes'])} "
              f"totals={totals}", flush=True)
        if args.limit and len(rows) >= args.limit:
            break
    print("TOTALS", json.dumps(totals), flush=True)
    if verify_only:
        ok = True
        for gate in ("chapters", "ch124"):
            exp = EXPECTED_CHAMP_A1[gate]
            got = totals[gate]
            # seed0/n exact; seed/grown within ORT float-noise
            # tolerance (runner instances vary by a few px:
            # run 49317373736 drifted 6 px on 12.79M grown).
            match = all(
                got[k] == exp[k] if k in ("seed0", "n")
                else abs(got[k] - exp[k]) <= max(64, exp[k] // 20000)
                for k in exp)
            print(f"verify {gate}: got={got} expected={exp} "
                  f"{'MATCH' if match else 'MISMATCH'}", flush=True)
            ok = ok and match
        if mismatches:
            print(f"per-box mismatches: {len(mismatches)} "
                  f"(first 10: {mismatches[:10]})", flush=True)
            ok = False
        if not ok:
            raise SystemExit("verify604 FAILED — teacher does not "
                             "reproduce champ_a1; do not label")
        print("verify604 PASS", flush=True)
    else:
        entries = [contract_entry(
            r["id"], r.get("subtype") or "other", r.get("group", ""),
            "train", r, has_gt=False,
            extra={"source": f"boxes604 {r.get('slice')}",
                   "box_i": r.get("box_i")}) for r in rows]
        (out / "dataset_slice.json").write_text(
            json.dumps({"entries": entries}, indent=1))
    return rows


def run_detect(cm, args):
    from app.detector import kiuyha_detector as kd
    import app.detector.mask_builder as mb
    mb._expand_bubble_blur_halo = lambda mask, *a, **k: mask
    calls = []

    def teacher_letter_mask(image, box, *, with_letters=False):
        ctx = BoxCtx(cm, image, box)
        planes, st = teacher_box(cm, ctx, args.prob_mode)
        calls.append({"core": tuple(int(v) for v in box),
                      "first": ctx.first, "stats": st,
                      "planes": planes})
        grown = planes["grown"].astype(np.uint8) * 255
        seed = planes["seed"].astype(np.uint8) * 255
        return (ctx.first, grown, seed) if with_letters else \
            (ctx.first, grown)

    kd.letter_mask = teacher_letter_mask
    cm.letter_mask = teacher_letter_mask
    det = kd.KiuyhaTextDetector(args.kiuyha_model)

    def alive(b):
        return (not getattr(b, "deferred_reason", None)) and \
            bool(getattr(b, "safe_to_inpaint", False)) and \
            int(np.count_nonzero(getattr(b, "letters", []))) > 0

    pkg = Path(args.pkg)
    man = json.loads((pkg / "manifest.json").read_text())
    slices = {}
    for gate in ("chapters", "ch124"):
        for j in man[gate]["jobs"]:
            slices[j["img"]] = (gate, j.get("chapter", "ch124"),
                                j["slice"])
    out = Path(args.out)
    rows = []
    for sidx, img_rel in enumerate(sorted(slices)):
        if not shard_ok(sidx, args.shard):
            continue
        gate, chapter, slice_name = slices[img_rel]
        img = cv2.imread(str(pkg / img_rel))
        H, W = img.shape[:2]
        calls.clear()
        boxes = det.detect(img)
        alive_boxes = [b for b in boxes if alive(b)]
        final = mb.build_mask(img.shape[:2], alive_boxes, crop_img=img,
                              repair_ink=True) > 127
        canv = {k: np.zeros((H, W), bool)
                for k in ("grown", "seed", "seg", "raw", "rescue",
                          "suppress", "rb_comps")}
        canv_pT = np.zeros((H, W), np.float32)
        canv_pm = np.zeros((H, W), np.float32)
        by_core = {}
        for c in calls:
            by_core.setdefault(c["core"], []).append(c)
            fx1, fy1, fx2, fy2 = c["first"]
            for k in canv:
                canv[k][fy1:fy2, fx1:fx2] |= c["planes"][k]
            canv_pT[fy1:fy2, fx1:fx2] = np.maximum(
                canv_pT[fy1:fy2, fx1:fx2], c["planes"]["pT"])
            canv_pm[fy1:fy2, fx1:fx2] = np.maximum(
                canv_pm[fy1:fy2, fx1:fx2], c["planes"]["pm"])
        all_planes = {**canv, "pT": canv_pT, "pm": canv_pm,
                      "final": final}
        for bi, b in enumerate(alive_boxes):
            cid = f"det_{chapter}_{Path(slice_name).stem}_b{bi:02d}"
            done = load_meta_sidecar(out, cid)
            if done is not None:
                rows.append(done)
                continue
            t0 = time.time()
            core = getattr(b, "core", None)
            core = tuple(int(v) for v in core) if core else \
                (b.x1, b.y1, b.x2, b.y2)
            cand = by_core.get(core, [])
            st = cand[0]["stats"] if cand else {}
            M = SLICE_CROP_MARGIN
            rect = (max(0, b.x1 - M), max(0, b.y1 - M),
                    min(W, b.x2 + M), min(H, b.y2 + M))
            meta = base_meta(cid, "detect", "", chapter, gate,
                             subtype=getattr(b, "semantic_type", "") or "",
                             slice_name=slice_name, box=core,
                             first=rect, shape=(H, W))
            meta["mask_source"] = getattr(b, "mask_source", "") or ""
            meta["crop_w"], meta["crop_h"] = rect[2] - rect[0], \
                rect[3] - rect[1]
            # box mask from detect is the T2 output for this box; prefer
            # it over the canvas union inside the rect.
            if getattr(b, "mask", None) is not None:
                bm = np.zeros((H, W), bool)
                sub = (b.mask > 0)
                y1, x1 = max(0, b.y1), max(0, b.x1)
                bm[y1:y1 + sub.shape[0], x1:x1 + sub.shape[1]] = sub
                all_planes["grown"] = all_planes["grown"] | bm
            label, pol = emit_slice_crop(out, cid, img, rect,
                                         all_planes, meta, args)
            finish_meta(meta, st, {"grown": label}, None, label, pol, t0)
            seg_sub = {k: all_planes[k][rect[1]:rect[3], rect[0]:rect[2]]
                       for k in ("seg", "raw", "rescue", "suppress",
                                 "rb_comps")}
            save_label(out, cid,
                       {"label_final": label,
                        "grown": all_planes["grown"][rect[1]:rect[3],
                                                      rect[0]:rect[2]],
                        "seed": all_planes["seed"][rect[1]:rect[3],
                                                    rect[0]:rect[2]],
                        **seg_sub,
                        "pT": all_planes["pT"][rect[1]:rect[3],
                                                rect[0]:rect[2]],
                        "pm": all_planes["pm"][rect[1]:rect[3],
                                                rect[0]:rect[2]],
                        "final": final[rect[1]:rect[3],
                                       rect[0]:rect[2]]},
                       meta, save_pm=args.save_pm)
            rows.append(meta)
        print(f"detect {img_rel} boxes={len(boxes)} "
              f"alive={len(alive_boxes)}", flush=True)
        if args.limit and len(rows) >= args.limit:
            break
    entries = [contract_entry(
        r["id"], "other", r.get("group", ""), "train", r, has_gt=False,
        extra={"source": f"detect {r.get('slice')}",
               "mask_source": r.get("mask_source", "")}) for r in rows]
    (out / "dataset_slice.json").write_text(
        json.dumps({"entries": entries}, indent=1))
    return rows


def run_agnes(cm, args):
    adir = Path(args.agnes_dir)
    man = [json.loads(l) for l in
           (adir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    out = Path(args.out)
    rows, out_entries = [], []
    P = CANVAS_PAD
    man.sort(key=lambda r: r["id"])
    for idx, r in enumerate(man):
        if not shard_ok(idx, args.shard):
            continue
        if args.agnes_tier and r.get("tier") not in args.agnes_tier:
            continue
        cid = f"agnes_{r['id']}"
        done = load_meta_sidecar(out, cid)
        if done is not None:
            rows.append(done)
            out_entries.append(r)
            continue
        t0 = time.time()
        orig = cv2.imread(str(adir / r["orig"]))
        clean = cv2.imread(str(adir / r["clean"]))
        if orig is None or clean is None or orig.shape != clean.shape:
            print(f"skip {cid}: unreadable/shape", flush=True)
            continue
        diff = np.abs(orig.astype(np.int16) - clean.astype(np.int16))
        anchor = (diff.max(axis=2) > 16)
        anchor = cv2.morphologyEx(anchor.astype(np.uint8),
                                  cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8)) > 0
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            anchor.astype(np.uint8), connectivity=8)
        keep = [i for i in range(1, n)
                if stats[i, cv2.CC_STAT_AREA] >= 30]
        anchor = np.isin(labels, keep) if keep else np.zeros_like(anchor)
        if not anchor.any():
            continue
        h, w = orig.shape[:2]
        canvas = cv2.copyMakeBorder(orig, P, P, P, P,
                                    cv2.BORDER_REPLICATE)
        box = crop_box_from_gt(anchor, w, h)
        cbox = (box[0] + P, box[1] + P, box[2] + P, box[3] + P)
        ctx = BoxCtx(cm, canvas, cbox)
        planes, st = teacher_box(cm, ctx, args.prob_mode)
        fx1, fy1, fx2, fy2 = ctx.first
        ox, oy = fx1 - P, fy1 - P

        def place(plane, fill=0.0):
            full = np.full((h, w), fill, dtype=plane.dtype)
            sx1, sy1 = max(0, -ox), max(0, -oy)
            dx1, dy1 = max(0, ox), max(0, oy)
            sx2 = min(plane.shape[1], w - ox)
            sy2 = min(plane.shape[0], h - oy)
            if sx2 > sx1 and sy2 > sy1:
                full[dy1:dy1 + (sy2 - sy1), dx1:dx1 + (sx2 - sx1)] = \
                    plane[sy1:sy2, sx1:sx2]
            return full

        grown = place(planes["grown"].astype(bool))
        label, pol = apply_label_policy(grown, anchor, r["kind"],
                                        "teacher", args.anchor)
        meta = base_meta(cid, "agnes", r["kind"], r.get("group", ""),
                         "train", subtype=r.get("tier", ""),
                         slice_name=r["orig"], box=box,
                         first=(ox, oy, ox + ctx.crop.shape[1],
                                oy + ctx.crop.shape[0]), shape=(h, w))
        finish_meta(meta, st, {"grown": grown}, anchor, label, pol, t0)
        save_label(out, cid,
                   {"label_final": label, "grown": grown,
                    "seed": place(planes["seed"].astype(bool)),
                    "seg": place(planes["seg"].astype(bool)),
                    "raw": place(planes["raw"].astype(bool)),
                    "rescue": place(planes["rescue"].astype(bool)),
                    "suppress": place(planes["suppress"].astype(bool)),
                    "rb_comps": place(planes["rb_comps"].astype(bool)),
                    "pT": place(planes["pT"].astype(np.float32)),
                    "pm": place(planes["pm"].astype(np.float32)),
                    "gt": anchor},
                   meta, crop_img=orig, save_pm=args.save_pm)
        rows.append(meta)
        out_entries.append(r)
        if args.limit and len(rows) >= args.limit:
            break
    meta_by_id = {r["id"]: r for r in rows}
    new_entries = [contract_entry(
        f"agnes_{r['id']}", r["kind"], f"agnes_{r.get('group', '')}",
        "train", meta_by_id[f"agnes_{r['id']}"], has_gt=True,
        extra={"source": f"agnes diff anchor tier={r.get('tier')}"})
        for r in out_entries if f"agnes_{r['id']}" in meta_by_id]
    (out / "dataset_agnes.json").write_text(
        json.dumps({"entries": new_entries}, indent=1))
    return rows


# ------------------------------------------------------------------ summary
def summarize(rows, out: Path):
    def agg(rs):
        if not rs:
            return {"n": 0}
        grown = sum(r.get("grown_px", 0) for r in rs)
        rescued = sum(r.get("rescued_px", 0) for r in rs)
        seg_px = sum(r.get("seg_px", 0) for r in rs)
        rescue_seg = sum(r.get("rescue_seg_px", 0) for r in rs)
        rec = [r["gt_recall_teacher"] for r in rs
               if r.get("gt_recall_teacher", -1) >= 0]
        return {
            "n": len(rs),
            "grown_px": grown,
            "seg_px": seg_px,
            "rescue_seg_px": rescue_seg,
            "rescue_seg_share_of_seg": round(rescue_seg / seg_px, 4)
            if seg_px else 0,
            "suppress_seg_px": sum(r.get("suppress_seg_px", 0)
                                   for r in rs),
            "rescued_share": round(rescued / grown, 4) if grown else 0,
            "suppressed_net_share": round(
                sum(r.get("suppressed_net_px", 0) for r in rs) / grown, 4)
            if grown else 0,
            "rb_fire_rate": round(
                float(np.mean([r.get("rb_fired", 0) for r in rs])), 4),
            "suppressed_px": sum(r.get("suppressed_px", 0) for r in rs),
            "anchor_added_px": sum(r.get("anchor_added_px", 0)
                                   for r in rs),
            "teacher_total_miss": sum(r.get("teacher_total_miss", 0)
                                      for r in rs),
            "gt_recall_mean": round(float(np.mean(rec)), 4) if rec else None,
            "gt_recall_p10": round(float(np.percentile(rec, 10)), 4)
            if rec else None,
        }

    by_type = {}
    for t in sorted({r.get("type", "") for r in rows}):
        by_type[t] = agg([r for r in rows if r.get("type") == t])
    dia = [r for r in rows if r.get("type") in ("dialogue", "narration")
           or r.get("subtype") == "dialogue"]
    dia_bad = [r["id"] for r in dia
               if 0 <= r.get("gt_recall_teacher", 1) < 0.9]
    neg = [r for r in rows if r.get("type") in NEG_TYPES]
    neg_fp = [r for r in neg if r.get("grown_px", 0) > 0]
    summary = {
        "all": agg(rows),
        "by_type": by_type,
        "sanity": {
            "dialogue_recall_lt_0.9": dia_bad[:50],
            "dialogue_recall_lt_0.9_n": len(dia_bad),
            "neg_teacher_nonempty_rate": round(
                len(neg_fp) / len(neg), 4) if neg else None,
            "neg_teacher_fp_px_mean": round(float(np.mean(
                [r.get("teacher_fp_px", 0) for r in neg])), 1)
            if neg else None,
            "worst_gt_missed": [r["id"] for r in sorted(
                rows, key=lambda r: -r.get("gt_missed_px", 0))[:20]],
            "top_rescued_share": [r["id"] for r in sorted(
                rows, key=lambda r: -(r.get("rescued_px", 0) /
                                      max(1, r.get("grown_px", 1))))[:20]],
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def make_sheets(rows, out: Path, dataset_dir=None):
    """Eye sheets: orig | GT(green) | teacher grown(red) | label(blue)."""
    def tile(cid):
        z = np.load(out / "labels" / f"{cid}.npz")
        crop_p = out / "crops" / f"{cid}_crop.png"
        img = cv2.imread(str(crop_p))
        if img is None:
            return None
        h, w = img.shape[:2]
        canvas = img.copy()
        if "gt" in z:
            canvas[z["gt"] > 0] = (0, 200, 0)
        grown = z["grown"] > 0
        canvas[grown] = (0, 0, 220)
        if "gt" in z:
            canvas[grown & (z["gt"] > 0)] = (0, 200, 200)
        lab = z["label_final"] > 0
        canvas[lab & ~grown] = (255, 120, 0)
        tw = 256
        th = max(40, min(256, int(h * tw / max(w, 1))))
        t = cv2.resize(canvas, (tw, th))
        bar = np.full((20, tw, 3), 30, np.uint8)
        cv2.putText(bar, cid[:42], (3, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1)
        return np.vstack([bar, t])

    def sheet(ids, name, cols=6):
        tiles = [t for t in (tile(i) for i in ids) if t is not None]
        if not tiles:
            return
        H = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0)))
                 for t in tiles]
        rows_ = [np.hstack(tiles[i:i + cols])
                 for i in range(0, len(tiles), cols)]
        W = max(r.shape[1] for r in rows_)
        rows_ = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)))
                 for r in rows_]
        (out / "sheets").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "sheets" / name), np.vstack(rows_))

    sheet([r["id"] for r in sorted(
        rows, key=lambda r: -r.get("gt_missed_px", 0))[:24]],
        "worst_gt_missed.png")
    sheet([r["id"] for r in sorted(
        [r for r in rows if r.get("type") in NEG_TYPES],
        key=lambda r: -r.get("grown_px", 0))[:24]], "neg_fp.png")
    sheet([r["id"] for r in sorted(
        rows, key=lambda r: -(r.get("rescued_px", 0) /
                              max(1, r.get("grown_px", 1))))[:24]],
        "top_rescued.png")
    sheet([r["id"] for r in rows if r.get("anchor_added_px", 0) > 0][:24],
          "anchor_added.png")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["crops", "boxes604", "detect", "agnes",
                             "verify604"])
    ap.add_argument("--appcopy", default="tools/ctd-ablation/appcopy-pin")
    ap.add_argument("--ctd-model", required=True)
    ap.add_argument("--dataset-dir", default="")
    ap.add_argument("--pkg", default="")
    ap.add_argument("--kiuyha-model", default="")
    ap.add_argument("--agnes-dir", default="")
    ap.add_argument("--agnes-tier", default="keep,dilate_close_fill",
                    help="comma list of Agnes tiers to anchor from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prob-mode", default="components",
                    choices=["components", "app"])
    ap.add_argument("--label-source", default="grown",
                    choices=["grown", "final"])
    ap.add_argument("--neg-policy", default="empty",
                    choices=["empty", "teacher"])
    ap.add_argument("--anchor", default="gt", choices=["gt", "none"])
    ap.add_argument("--save-pm", action="store_true")
    ap.add_argument("--expect-per-box", default="")
    ap.add_argument("--boxes-labeled", default="")
    args = ap.parse_args()
    args.shard = parse_shard(args.shard)
    args.agnes_tier = set(args.agnes_tier.split(",")) \
        if args.agnes_tier else set()

    cm = load_app(Path(args.appcopy), Path(args.ctd_model))
    # instrument _fringe (calls the real function, counts its delta)
    _orig_fringe = cm._fringe

    def fringe_counted(lab, seed, region, reach):
        out_ = _orig_fringe(lab, seed, region, reach)
        FRINGE_ADDED["px"] = int(out_.sum() - region.sum())
        return out_
    cm._fringe = fringe_counted

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.mode == "verify604":
        run_boxes604(cm, args, verify_only=True)
        return
    if args.mode == "crops":
        rows = run_crops(cm, args)
    elif args.mode == "boxes604":
        rows = run_boxes604(cm, args)
    elif args.mode == "detect":
        rows = run_detect(cm, args)
    else:
        rows = run_agnes(cm, args)
    write_meta(out, rows)
    summarize(rows, out)
    make_sheets(rows, out, args.dataset_dir)
    print(f"DONE mode={args.mode} rows={len(rows)} "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
