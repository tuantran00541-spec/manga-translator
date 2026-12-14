"""CTD DISTILL-RESCUE — student train rig (Worker B, 2026-12-14).

Student: single-head CTDSeg (champion architecture phe_hn06v2_s0),
init FROM champion ONNX (never from scratch, never two-heads).
Goal: bake the A1 decode behaviour (temperature sharpen + rescue Rb +
suppressor S3, see worker-a1.md) into weights so the plain decode
(seed = p > thr) reproduces champion+A1 without rescue code.

Teacher labels come from Worker A (dataset contract below). The rig
mixes two supervision sources and never confuses them:

  * label_source="gt"      -> target = GT ink mask (phe / glow2 synth /
                              real GT). GT anchors true ink; this is
                              what protects dialogue + SFX cores.
  * label_source="teacher" -> target = teacher seg-level mask
                              (p_T > thr OR rescue-kept, MINUS
                              suppressor-cut, BEFORE _faint_letters /
                              _line_art thinning). Used for chapter /
                              harvest crops that have no GT.
  * label_source="gt+teacher" -> target = GT; teacher aux maps still
                              drive rescue/suppressor weighting, but
                              GT wins every conflict (a suppressor-cut
                              px inside GT ink is NOT a hard negative;
                              a rescue px outside GT ink is NOT forced
                              positive).

Dataset contract (Worker A must emit; rig validates + logs):
  dataset.json {"entries": [ {id, type, group, crop, mask, split,
    weight, repeat, window, label_source, mask_teacher?, mask_rescue?,
    mask_suppress?, mask_raw?, rescue_px?, suppress_px?} ]}
  mask          GT ink mask {0,255}; may be "" for teacher-only entries
  mask_teacher  teacher seg-level mask {0,255}
  mask_rescue   255 = rescue-added px (teacher & ~raw-champion-seed)
  mask_suppress 255 = suppressor-cut px (raw-champion-seed & ~teacher)
  mask_raw      raw champion seed mask; fallback source to derive
                rescue/suppress when the explicit maps are absent:
                rescue = teacher & ~raw, suppress = raw & ~teacher.
  Types follow head_routing.TYPE_HEAD (dialogue/narration/.../glow/
  glow_real/sfx/.../hard_negative/screentone/glow_neg/...).

Loss (single head, pool-normalised — the single-head analogue of the
v4 per-head 1:1 normalisation; B/A positive-mass ratio was 7.2x and
sank v3/v4 by gradient dominance):

  total = BCE_poolnorm + tv_w*Tversky(a=.45,b=.55) + dice_w*Dice
        + rescue_w * BCE_rescue_px + suppress_w * BCE_suppress_px

  * BCE_poolnorm: per-pool weighted-mean BCE (DIA/SFX/GLOW/NEG),
    averaged with fixed pool weights. Per-pixel weights: pos_w on
    ink, neg_w on background, x far_mult far from ink, x core_mult
    on eroded ink core (glow/white-core disease: v4 learned the
    bright rim, not the core — core px carry the gradient), x
    boundary_mult (0.5, glow/harvest only) on the 1px boundary band
    (reduced, NOT ignored: full ignore let rim-FP grow into swelling
    in v4). harvest_pos keeps the v4 3px boundary-ignore (fat
    dilated masks are unreliable at the edge). Focal gamma + soft-
    OHEM (easy negatives x0.15) as in the 837e0b94e rig; rescue /
    suppressor / core px are EXEMPT from OHEM down-weighting.
  * BCE_rescue_px: mean focal-BCE over rescue-added px only. This is
    the distill signal proper; a dedicated term guarantees gradient
    even when rescue px are <1% of positive mass (the collapse-to-
    champion failure mode). Rescue px also get pos_w*rescue_mult in
    the pool BCE.
  * BCE_suppress_px: mean BCE toward 0 over suppressor-cut px
    (hard negatives: S3 cuts weak small low-grad art components;
    the student must learn to stay quiet there). GT-conflicting px
    excluded (see gt+teacher rule above).

Sampling: 4 pools DIA .32 / SFX .33 / GLOW .12 / NEG .23 + rescue
overlay (15% of draws from rescue-bearing entries, rescue-biased
256 windows so the few rescue px actually enter the crop). Real SFX
repeat x2.5, glow_real repeat x2.5, synth-glow weight cap 0.6 with
anneal 1.0 -> 0.5 over 60% of steps (synth glow is already easy:
val cov 0.95 in v3; real glow is the gap). Scale jitter 0.75-1.20,
photometric p=0.35 (837e0b94e complex aug, applied identically to
crop + every mask channel).

Freeze: stem+E1 (c0..c20) frozen always, BN eval (both rigs' rule).
Trunk (E2..up3 incl. c425) frozen for --trunk-freeze-steps (default
150 — shorter than v4's 300: there is no new branch to specialise,
only a decoder tail to adapt), then unfrozen at lr*0.3. Decoder tail
(up4 stage + up5 + c446) trainable from step 0. Student starts AT
the teacher's backbone; the schedule exists to not break champion.

Parity: (1) init parity — student vs champion ONNX (ORT) on fixed
inputs, max|diff| <= 1e-4 asserted before step 1 (same weights, so
~0 expected; v4 smoke measured 0.0). (2) export parity — every
exported ONNX verified ORT-vs-torch <= 1e-4 (export_onnx.py rules).

Checkpoints: <name>_step<N>.pt every --save-every (250) + explicit
mid/late/final saves; ONNX (single-channel seg, opset 17, dynamic
H/W) exported for mid+late+final so the coordinator can gate all
three (mid is the catastrophic-forgetting insurance). train_log.jsonl
line 1 = full config + dataset stats + knob asserts; every log line
carries rescue_cov / suppressor_fp / core_cov (the three distill
progress metrics) + pool shares + anneal multiplier.

Runs on GitHub CPU runners like the v4 rig (batch 4, grad-accum 2).
Place under tools/ctd-distill/ next to tools/ctd-aft-precision/
(model.py + train_precision.py + export_onnx.py are imported, not
copied). --self-test exercises loss/bands/aug on synthetic tensors.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
# tools/ctd-distill/ -> ../ctd-aft-precision ; worker-b scratch dir ->
# search the usual repo layouts so the file also runs pre-integration.
_CANDIDATES = [HERE.parent / "ctd-aft-precision", HERE / "ctd-aft-precision",
               HERE.parent.parent / "tools" / "ctd-aft-precision"]
for _c in _CANDIDATES:
    if (_c / "model.py").exists():
        sys.path.insert(0, str(_c))
        break
sys.path.insert(0, str(HERE))
from model import CTDSeg  # noqa: E402
from train_precision import (  # noqa: E402
    _PAIR_CACHE_LIMIT, load_any_onnx, parse_scale_range, resolve_device)

FREEZE_SHALLOW = ["c0", "c3", "c6", "c9", "c12", "c16", "c20"]
TRUNK_MODULES = ([f"c{n}" for n in (23, 26, 29, 32, 36, 39, 43, 47, 50, 53,
                                    56, 59, 63, 66, 70, 73, 77, 81, 84, 87,
                                    90, 93, 97, 101, 104, 111, 355, 357, 359,
                                    362, 365, 367, 369, 371, 374, 377, 383,
                                    385, 387, 390, 393, 399, 401, 403, 406,
                                    409, 415, 417, 419, 422, 425)]
                 + ["up1", "up2", "up3"])
TAIL_MODULES = ["up4", "c431", "c433", "c435", "c438", "c441", "up5", "c446"]

# type -> pool (head_routing.TYPE_HEAD collapsed to single-head pools;
# AB types: single -> DIA (bubble/display glyphs, dialogue-adjacent),
# sfx_shadow -> SFX; "other" is a blue-glow title -> GLOW)
TYPE_POOL = {
    "dialogue": "DIA", "narration": "DIA", "dialogue_edge": "DIA",
    "small": "DIA", "flatwhite": "DIA", "single": "DIA",
    "sfx": "SFX", "sfx_hollow": "SFX", "sfx_shadow": "SFX",
    "credits": "SFX", "harvest_pos": "SFX",
    "glow": "GLOW", "glow_real": "GLOW", "other": "GLOW",
    "hard_negative": "NEG", "negative": "NEG", "screentone": "NEG",
    "glow_neg": "NEG",
}
SFX_TYPES = {"sfx", "sfx_shadow", "sfx_hollow"}
# per-sample negative-pixel multiplier for NEG subtypes (v4 _neg_weights
# collapsed to one head: art/tone/glow negatives are the FP risk)
NEG_MULT = {"screentone": 1.5, "glow_neg": 1.5, "hard_negative": 1.25,
            "negative": 1.0}
BOUNDARY_SOFT_TYPES = {"glow", "glow_real", "other"}  # band x0.5, not ignore


def pool_of(e) -> str:
    t = e["type"]
    if t not in TYPE_POOL:
        raise KeyError(f"unrouted type {t!r} entry {e.get('id')}")
    return TYPE_POOL[t]


def is_synth(e) -> bool:
    return e.get("group", "").startswith("synth")


def is_synth_glow(e) -> bool:
    return e["type"] == "glow" and is_synth(e)


# ---------------- multi-mask IO + aug (all masks move together) ----------------

_CACHE: dict[tuple, tuple] = {}
_CACHE_BYTES = 0


def _read_mask(path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert m is not None, path
    return m > 0


def load_multi(rec, cache_limit=_PAIR_CACHE_LIMIT):
    """(img BGR uint8, target bool, rescue bool, suppress bool).

    Target resolution: teacher mask for label_source=teacher, else GT.
    Rescue/suppress: explicit maps when present, else derived from
    teacher vs mask_raw; GT-conflict filtering applied for
    gt+teacher entries. Empty maps are all-False arrays.
    """
    global _CACHE_BYTES
    key = (str(rec["crop"]), str(rec.get("mask") or ""),
           str(rec.get("mask_teacher") or ""), str(rec.get("mask_rescue") or ""),
           str(rec.get("mask_suppress") or ""), str(rec.get("mask_raw") or ""),
           rec["label_source"])
    if cache_limit > 0 and key in _CACHE:
        v = _CACHE.pop(key)
        _CACHE[key] = v
        return v
    img = cv2.imread(key[0], cv2.IMREAD_COLOR)
    assert img is not None, key[0]
    gt = _read_mask(rec["mask"]) if rec.get("mask") else None
    teacher = (_read_mask(rec["mask_teacher"])
               if rec.get("mask_teacher") else None)
    if rec["label_source"] == "teacher":
        assert teacher is not None, f"{rec['id']}: teacher entry w/o mask_teacher"
        target = teacher
    else:
        assert gt is not None, f"{rec['id']}: gt entry w/o mask"
        target = gt
    rescue = (_read_mask(rec["mask_rescue"])
              if rec.get("mask_rescue") else None)
    suppress = (_read_mask(rec["mask_suppress"])
                if rec.get("mask_suppress") else None)
    if (rescue is None or suppress is None) and teacher is not None \
            and rec.get("mask_raw"):
        raw = _read_mask(rec["mask_raw"])
        if rescue is None:
            rescue = teacher & ~raw
        if suppress is None:
            suppress = raw & ~teacher
    shape = target.shape
    if rescue is None:
        rescue = np.zeros(shape, dtype=bool)
    if suppress is None:
        suppress = np.zeros(shape, dtype=bool)
    # aux must agree with the target; GT wins conflicts
    rescue = rescue & target
    suppress = suppress & ~target
    if gt is not None and rec["label_source"] != "teacher":
        suppress = suppress & ~gt
    out = (img, target, rescue, suppress)
    if cache_limit > 0:
        sz = sum(a.nbytes for a in out)
        while _CACHE and _CACHE_BYTES + sz > cache_limit:
            _k = next(iter(_CACHE))
            _CACHE_BYTES -= sum(a.nbytes for a in _CACHE.pop(_k))
        if sz <= cache_limit:
            _CACHE[key] = out
            _CACHE_BYTES += sz
    return out


def aug_multi(img, masks, rng, scale_range=None, photometric_p=0.0):
    """apply_complex_aug generalised: photometric on img only, scale
    on img (interp) + every mask (NEAREST). masks: list of bool arrays."""
    if scale_range is not None and scale_range[1] > scale_range[0] \
            and rng.random() < 0.7:
        s = rng.uniform(scale_range[0], scale_range[1])
        if abs(s - 1.0) > 0.03:
            nh = max(32, int(round(img.shape[0] * s)))
            nw = max(32, int(round(img.shape[1] * s)))
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (nw, nh), interpolation=interp)
            masks = [cv2.resize(m.astype(np.uint8), (nw, nh),
                                interpolation=cv2.INTER_NEAREST) > 0
                     for m in masks]
    if photometric_p > 0.0 and rng.random() < photometric_p:
        out = img.astype(np.float32)
        out = np.clip(out * rng.uniform(0.82, 1.18)
                      + rng.uniform(-16.0, 16.0), 0.0, 255.0)
        out = np.power(out / 255.0, rng.uniform(0.85, 1.18)) * 255.0
        img = np.clip(out, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.35:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))
    return img, masks


def window_multi(img, masks, rng, size=256, bias_mask=None):
    """Ink-biased 256 window (train_precision.random_window semantics);
    with bias_mask (rescue px), half the tries must contain bias px —
    a plain ink-biased window on a chapter crop can miss the handful
    of rescue px that carry the whole distill signal."""
    h, w = img.shape[:2]
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        masks = [cv2.copyMakeBorder(m.astype(np.uint8), 0, ph, 0, pw,
                                    cv2.BORDER_REFLECT).astype(bool)
                 for m in masks]
        if bias_mask is not None:
            bias_mask = cv2.copyMakeBorder(bias_mask.astype(np.uint8), 0, ph,
                                           0, pw, cv2.BORDER_REFLECT).astype(bool)
        h, w = img.shape[:2]
    target = masks[0]
    best = None
    for t in range(16):
        y = rng.randint(0, h - size)
        x = rng.randint(0, w - size)
        if bias_mask is not None and t < 8 \
                and not bias_mask[y:y + size, x:x + size].any():
            continue
        frac = target[y:y + size, x:x + size].mean()
        if 0.02 <= frac <= 0.6:
            return (img[y:y + size, x:x + size],
                    [m[y:y + size, x:x + size] for m in masks])
        if best is None or abs(frac - 0.15) < abs(best[2] - 0.15):
            best = (y, x, frac)
    y, x, _ = best
    return (img[y:y + size, x:x + size],
            [m[y:y + size, x:x + size] for m in masks])


# ---------------- loss ----------------

def _dilate(y, r):
    return F.max_pool2d(y, 2 * r + 1, stride=1, padding=r)


def _erode(y, r):
    return 1 - F.max_pool2d(1 - y, 2 * r + 1, stride=1, padding=r)


def distill_loss(logits, y, rescue, suppress, valid, pool_ids, sup_w,
                 neg_mult, knobs):
    """Pool-normalised BCE + Tversky/Dice + rescue/suppress terms.

    logits/y/rescue/suppress/valid: [N,1,H,W] float (valid=0 px are
    excluded everywhere). pool_ids: [N] int (0 DIA,1 SFX,2 GLOW,3 NEG).
    sup_w: [N] sample weights. neg_mult: [N] NEG-subtype multiplier.
    Returns (total, detail dict of floats).
    """
    pos_w, neg_w = knobs["pos_w"], knobs["neg_w"]
    wmap = torch.where(y > 0.5, torch.full_like(y, pos_w),
                       torch.full_like(y, neg_w) * neg_mult.view(-1, 1, 1, 1))
    # far-FP penalty (erases art; near-ink halo is comparatively harmless)
    if knobs["far_mult"] != 1.0 and knobs["far_px"] > 0:
        near = _dilate(y, knobs["far_px"])
        far_neg = (y <= 0.5) & (near <= 0.5)
        wmap = torch.where(far_neg, wmap * knobs["far_mult"], wmap)
    # ink core: eroded interior carries extra weight (white/glow cores)
    core = _erode(y, knobs["core_px"]) > 0.5
    if knobs["core_mult"] != 1.0:
        wmap = torch.where(core, wmap * knobs["core_mult"], wmap)
    # boundary band softening (per-sample flag via valid trick: caller
    # encodes soft-band samples by boundary_soft mask input below)
    band = ((_dilate(y, 1) - _erode(y, 1)).clamp(0, 1) > 0.5)
    soft = knobs["_boundary_soft"].view(-1, 1, 1, 1) > 0.5
    if knobs["boundary_mult"] != 1.0:
        wmap = torch.where(band & soft, wmap * knobs["boundary_mult"], wmap)
    # rescue px: core distill signal
    rescue_b = rescue > 0.5
    if knobs["rescue_mult"] != 1.0:
        wmap = torch.where(rescue_b, wmap * knobs["rescue_mult"], wmap)
    suppress_b = suppress > 0.5
    if knobs["suppress_mult"] != 1.0:
        wmap = torch.where(suppress_b, wmap * knobs["suppress_mult"], wmap)
    wmap = wmap * valid * sup_w.view(-1, 1, 1, 1)

    bce_map = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    fg = knobs["focal_gamma"]
    if fg > 0:
        p = torch.sigmoid(logits)
        pt = torch.where(y > 0.5, p, 1 - p)
        bce_map = bce_map * ((1 - pt).clamp(min=1e-4) ** fg)
    # soft-OHEM on negatives; rescue/suppress/core px exempt
    exempt = rescue_b | suppress_b | core
    ohem = knobs["ohem_frac"]
    if 0.0 < ohem < 1.0:
        neg_active = (y <= 0.5) & (valid > 0.5) & ~exempt
        n_neg = int(neg_active.sum().item())
        if n_neg > 32:
            k = max(1, int(np.ceil(ohem * n_neg)))
            scores = (bce_map.detach() * wmap.detach())[neg_active]
            thresh = torch.kthvalue(scores, max(1, n_neg - k + 1)).values
            easy = neg_active & ((bce_map.detach() * wmap.detach()) < thresh)
            wmap = torch.where(easy, wmap * 0.15, wmap)

    # pool-normalised BCE: each pool is a weighted mean, pools averaged
    # with fixed weights (anti gradient-dominance, v4 1:1 analogue)
    pool_w = knobs["_pool_weights"]  # [4] tensor
    bce_total = torch.zeros((), device=logits.device)
    wsum = torch.zeros((), device=logits.device)
    detail = {}
    for pi, pname in enumerate(("DIA", "SFX", "GLOW", "NEG")):
        sel = pool_ids == pi
        if not bool(sel.any()):
            continue
        wm = wmap[sel]
        denom = wm.sum().clamp(min=1e-6)
        b = (bce_map[sel] * wm).sum() / denom
        bce_total = bce_total + pool_w[pi] * b
        wsum = wsum + pool_w[pi]
        detail[f"bce_{pname}"] = round(float(b.detach()), 4)
    bce_pool = bce_total / wsum.clamp(min=1e-6)

    def tversky(alpha, beta):
        p = torch.sigmoid(logits) * valid
        t = y * valid
        tp = (p * t).sum(dim=(1, 2, 3))
        fp = (p * (1 - t) * valid).sum(dim=(1, 2, 3))
        fn = ((1 - p) * t).sum(dim=(1, 2, 3))
        per = 1 - (tp + 1e-6) / (tp + alpha * fp + beta * fn + 1e-6)
        return (per * sup_w).sum() / sup_w.sum().clamp(min=1e-6)

    tv = tversky(knobs["tv_alpha"], knobs["tv_beta"]) \
        if knobs["tv_w"] else torch.zeros((), device=logits.device)
    dice = tversky(0.5, 0.5) \
        if knobs["dice_w"] else torch.zeros((), device=logits.device)

    # dedicated rescue / suppressor terms (mean over their px only)
    def px_term(mask_b):
        m = mask_b & (valid > 0.5)
        if not bool(m.any()):
            return torch.zeros((), device=logits.device), 0
        return bce_map[m].mean(), int(m.sum().item())

    rescue_bce, n_rescue = px_term(rescue_b)
    suppress_bce, n_suppress = px_term(suppress_b)

    total = (bce_pool + knobs["tv_w"] * tv + knobs["dice_w"] * dice
             + knobs["rescue_w"] * rescue_bce
             + knobs["suppress_w"] * suppress_bce)
    detail.update({
        "bce_pool": round(float(bce_pool.detach()), 4),
        "tversky": round(float(tv.detach()), 4),
        "dice": round(float(dice.detach()), 4),
        "rescue_bce": round(float(rescue_bce.detach()), 4),
        "suppress_bce": round(float(suppress_bce.detach()), 4),
        "n_rescue_px": n_rescue, "n_suppress_px": n_suppress,
    })
    return total, detail


def ignore_band(y, radius):
    """valid mask excluding a boundary band (v4 rig-side generation)."""
    if radius <= 0:
        return torch.ones_like(y)
    return 1 - (_dilate(y, radius) - _erode(y, radius)).clamp(0, 1)


# ---------------- dataset ----------------

POOL_IDX = {"DIA": 0, "SFX": 1, "GLOW": 2, "NEG": 3}


class TrainSet:
    """4-pool sampler + rescue overlay + synth-glow anneal."""

    def __init__(self, data_dir: Path, args):
        self.rng = random.Random(1234 + args.seed)
        self.dir = data_dir
        self.args = args
        man = json.loads((data_dir / "dataset.json").read_text())
        entries = list(man["entries"])
        seen_ids = {e["id"] for e in entries}
        # Merge slice/agnes teacher manifests (604-box hard cases:
        # glow/shout/i575) — teacher-only entries Worker A writes to
        # dataset_slice.json / dataset_agnes.json next to dataset.json.
        for extra_name in ("dataset_slice.json", "dataset_agnes.json"):
            extra_path = data_dir / extra_name
            if not extra_path.is_file():
                continue
            extra = json.loads(extra_path.read_text())
            added = 0
            for e in extra.get("entries", []):
                if e["id"] in seen_ids:
                    continue
                seen_ids.add(e["id"])
                entries.append(e)
                added += 1
            print(f"merged {added} entries from {extra_name}", flush=True)
        self.pools = {"DIA": [], "SFX": [], "GLOW": [], "NEG": []}
        self.val = []
        self.ignore_radius = {}
        self.stats = Counter()
        for e in entries:
            pool = pool_of(e)
            src = e.get("label_source") or (
                "teacher" if e.get("mask_teacher") and not e.get("mask")
                else "gt")
            rec = {"crop": data_dir / e["crop"],
                   "mask": (data_dir / e["mask"]) if e.get("mask") else None,
                   "mask_teacher": (data_dir / e["mask_teacher"])
                   if e.get("mask_teacher") else None,
                   "mask_rescue": (data_dir / e["mask_rescue"])
                   if e.get("mask_rescue") else None,
                   "mask_suppress": (data_dir / e["mask_suppress"])
                   if e.get("mask_suppress") else None,
                   "mask_raw": (data_dir / e["mask_raw"])
                   if e.get("mask_raw") else None,
                   "type": e["type"], "group": e.get("group", ""),
                   "window": bool(e.get("window", False)),
                   "id": e["id"], "pool": pool, "label_source": src,
                   "rescue_px": int(e.get("rescue_px", 0)),
                   "suppress_px": int(e.get("suppress_px", 0))}
            assert src in ("gt", "teacher", "gt+teacher"), (e["id"], src)
            if src == "teacher":
                assert rec["mask_teacher"], f"{e['id']}: teacher w/o mask_teacher"
            else:
                assert rec["mask"], f"{e['id']}: {src} w/o GT mask"
            # rig-side weight adjustments (dataset untouched)
            w = float(e.get("weight", 1.0))
            if e["type"] == "dialogue":
                w *= args.dialogue_weight_mult
            if e["type"] == "small":
                w *= args.small_weight_mult
            if e["type"] in SFX_TYPES and is_synth(e):
                w = args.synth_sfx_weight
            if is_synth_glow(e):
                w = min(w, args.synth_glow_cap)
            rec["weight"] = w
            rec["neg_mult"] = NEG_MULT.get(e["type"], 1.0) \
                if pool == "NEG" else 1.0
            self.ignore_radius[e["id"]] = args.ignore_harvest_px \
                if e["type"] == "harvest_pos" else 0
            self.stats[f"entries_{pool}_{src}"] += 1
            self.stats["rescue_px_manifest"] += rec["rescue_px"]
            self.stats["suppress_px_manifest"] += rec["suppress_px"]
            if e.get("split", "train") == "val":
                self.val.append(rec)
                continue
            rep = float(e.get("repeat", 1))
            if e["type"] in SFX_TYPES and not is_synth(e):
                rep = min(rep * args.real_sfx_repeat_mult, 20.0)
            if e["type"] == "glow_real":
                rep = min(rep * args.real_glow_repeat_mult, 20.0)
            if pool == "DIA" and not is_synth(e):
                rep *= args.real_dia_repeat_mult
            if e["type"] == "credits":
                rep *= args.credits_repeat_mult
            n = int(rep) + (1 if self.rng.random() < rep - int(rep) else 0)
            self.pools[pool].extend([rec] * max(n, 0))
        for k, p in self.pools.items():
            assert p, f"empty pool {k} — distill needs all 4 pools"
            print(f"pool {k}: {len(p)} items",
                  dict(Counter(i["type"] for i in p)), flush=True)
        print(f"val: {len(self.val)} items",
              dict(Counter(i["type"] for i in self.val)), flush=True)
        # rescue-bearing entries (manifest px>0 or explicit rescue map);
        # px recount happens lazily on first draw and is logged
        self.rescue_pool = [r for p in self.pools.values() for r in p
                            if r["rescue_px"] > 0 or r["mask_rescue"]]
        print(f"rescue pool: {len(self.rescue_pool)} item-copies; "
              f"manifest rescue_px={self.stats['rescue_px_manifest']} "
              f"suppress_px={self.stats['suppress_px_manifest']}",
              flush=True)
        if not self.rescue_pool:
            print("WARNING: no rescue-bearing entries — distill signal "
                  "absent, student will collapse to champion", flush=True)
        # synth-glow anneal sub-pool inside GLOW
        self.glow_synth = [r for r in self.pools["GLOW"] if is_synth_glow(r)]
        self._synth_ids = {id(r) for r in self.glow_synth}
        self.glow_rest = [r for r in self.pools["GLOW"]
                          if id(r) not in self._synth_ids]
        print(f"GLOW anneal pools: synth={len(self.glow_synth)} "
              f"rest={len(self.glow_rest)}", flush=True)

    def anneal_mult(self, step, total):
        a = self.args
        if a.anneal_start == a.anneal_end or not self.glow_synth:
            return a.anneal_start
        frac = step / max(total, 1)
        if frac >= a.anneal_end_frac:
            return a.anneal_end
        t = frac / a.anneal_end_frac
        return a.anneal_start + (a.anneal_end - a.anneal_start) * t

    def batch(self, n, step, total_steps, cache_limit=_PAIR_CACHE_LIMIT,
              scale_range=None, photometric_p=0.0):
        a = self.args
        mult = self.anneal_mult(step, total_steps)
        p_synth = None
        if self.glow_synth and self.glow_rest:
            s = len(self.glow_synth) * mult
            p_synth = s / (s + len(self.glow_rest))
        fracs = [a.pool_dia_frac, a.pool_sfx_frac, a.pool_glow_frac]
        xs, ys, rs, ss, vs, ws, pools, nms, soft = [], [], [], [], [], [], [], [], []
        drawn = Counter()
        n_synth = 0
        for _ in range(n):
            if self.rescue_pool and self.rng.random() < a.rescue_draw_p:
                rec = self.rng.choice(self.rescue_pool)
                drawn["RESCUE"] += 1
            else:
                u = self.rng.random()
                if u < fracs[0]:
                    rec = self.rng.choice(self.pools["DIA"]); drawn["DIA"] += 1
                elif u < fracs[0] + fracs[1]:
                    rec = self.rng.choice(self.pools["SFX"]); drawn["SFX"] += 1
                elif u < sum(fracs):
                    if p_synth is not None and self.rng.random() < p_synth:
                        rec = self.rng.choice(self.glow_synth); n_synth += 1
                    elif p_synth is not None:
                        rec = self.rng.choice(self.glow_rest)
                    else:
                        rec = self.rng.choice(self.pools["GLOW"])
                        n_synth += 1 if id(rec) in self._synth_ids else 0
                    drawn["GLOW"] += 1
                else:
                    rec = self.rng.choice(self.pools["NEG"]); drawn["NEG"] += 1
            img, target, rescue, suppress = load_multi(
                rec, cache_limit=cache_limit)
            masks = [target, rescue, suppress]
            if scale_range is not None or photometric_p > 0.0:
                img, masks = aug_multi(img, masks, self.rng,
                                       scale_range=scale_range,
                                       photometric_p=photometric_p)
            bias = masks[1] if masks[1].any() else None
            if rec["window"] or img.shape[:2] != (256, 256):
                img, masks = window_multi(img, masks, self.rng, bias_mask=bias)
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
                masks = [np.fliplr(m) for m in masks]
            x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                 .transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
            xs.append(torch.from_numpy(x))
            y = torch.from_numpy(np.ascontiguousarray(
                masks[0][None, None].astype(np.float32)))
            ys.append(y)
            rs.append(torch.from_numpy(np.ascontiguousarray(
                masks[1][None, None].astype(np.float32))))
            ss.append(torch.from_numpy(np.ascontiguousarray(
                masks[2][None, None].astype(np.float32))))
            vs.append(ignore_band(y, self.ignore_radius[rec["id"]]))
            ws.append(rec["weight"])
            pools.append(POOL_IDX[rec["pool"]])
            nms.append(rec["neg_mult"])
            soft.append(1.0 if rec["type"] in BOUNDARY_SOFT_TYPES else 0.0)
        meta = {"pool_share": {k: round(drawn[k] / n, 3)
                               for k in ("DIA", "SFX", "GLOW", "NEG", "RESCUE")},
                "anneal_mult": round(mult, 3),
                "glow_synth_share": round(n_synth / max(drawn["GLOW"], 1), 3)}
        return (torch.cat(xs), torch.cat(ys), torch.cat(rs), torch.cat(ss),
                torch.cat(vs), torch.tensor(ws, dtype=torch.float32),
                torch.tensor(pools, dtype=torch.long),
                torch.tensor(nms, dtype=torch.float32),
                torch.tensor(soft, dtype=torch.float32), meta)


# ---------------- parity / export / val ----------------

@torch.no_grad()
def init_parity(model, init_onnx, max_diff=1e-4):
    """Student (torch, eval) vs champion ONNX (ORT) on fixed inputs.
    Same weights -> diff ~0; anything above max_diff means the loader
    mapped tensors wrong and training must not start."""
    import onnxruntime as ort
    model.eval()
    sess = ort.InferenceSession(init_onnx, providers=["CPUExecutionProvider"])
    rng = np.random.RandomState(1234)
    diffs = []
    for shape in ((1, 3, 256, 256), (1, 3, 320, 256)):
        x = rng.rand(*shape).astype(np.float32)
        ref = sess.run(None, {"images": x})[0]
        got = model(torch.from_numpy(x)).numpy()
        assert ref.shape == got.shape, (ref.shape, got.shape)
        diffs.append(float(np.abs(ref - got).max()))
    d = max(diffs)
    print(f"init parity: max|diff|={d:.3e} (bar {max_diff:.0e})", flush=True)
    assert d <= max_diff, "INIT PARITY FAILED — loader mismatch, aborting"
    return d


def export_checkpoint(ckpt_path, out_onnx, seed=0):
    """Single-channel ONNX via tools/ctd-aft-precision/export_onnx.py
    (opset 17 legacy, ORT-vs-torch <= 1e-4, .json sidecar). Falls back
    to an inline export with identical checks if the script is absent.
    NOTE: scripts/export_ctd_onnx.py converts the ORIGINAL
    comictextdetector.pt.onnx (Poly rewrite) and cannot take
    checkpoints; checkpoint export is export_onnx.py's job."""
    script = None
    for c in _CANDIDATES + [HERE]:
        if (c / "export_onnx.py").exists():
            script = c / "export_onnx.py"
            break
    if script is not None:
        r = subprocess.run([sys.executable, str(script), "--ckpt",
                            str(ckpt_path), "--out", str(out_onnx),
                            "--seed", str(seed)],
                           capture_output=True, text=True)
        print(r.stdout[-2000:], flush=True)
        assert r.returncode == 0, f"export failed: {r.stderr[-2000:]}"
        side = json.loads(Path(out_onnx).with_suffix(".json").read_text())
        return side
    import hashlib

    import onnx
    import onnxruntime as ort
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck.get("config", {"d4res": True, "e1_gate": False})
    model = CTDSeg(d4res=cfg.get("d4res", True),
                   e1_gate=cfg.get("e1_gate", False),
                   up_widths=tuple(cfg.get("up_widths", (256, 256, 256))))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    rng = np.random.RandomState(seed)
    x = torch.from_numpy(rng.rand(1, 3, 256, 256).astype(np.float32))
    with torch.no_grad():
        ref = model(x).numpy()
    torch.onnx.export(model, x, str(out_onnx), input_names=["images"],
                      output_names=["seg"], opset_version=17, dynamo=False,
                      dynamic_axes={"images": {2: "h", 3: "w"},
                                    "seg": {2: "h", 3: "w"}})
    onnx.checker.check_model(onnx.load(str(out_onnx)))
    got = ort.InferenceSession(str(out_onnx),
                               providers=["CPUExecutionProvider"]).run(
                                   None, {"images": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    h = hashlib.md5(Path(out_onnx).read_bytes()).hexdigest()
    side = {"ckpt": str(ckpt_path), "md5": h,
            "verify_max_abs_diff_256": diff,
            "verify": "PASS" if diff <= 1e-4 else "FAIL"}
    Path(out_onnx).with_suffix(".json").write_text(json.dumps(side, indent=1))
    assert diff <= 1e-4, "inline export verify FAILED"
    return side


@torch.no_grad()
def val_probe(model, ds: TrainSet, n_per_type=8):
    """Per-type cov/FP @0.3 + distill metrics (rescue_cov,
    suppressor_fp, core_cov). Monitoring only — val has no real-SFX
    gate power (v4 finding); chapter + raw GT decide."""
    by_type = {}
    for rec in ds.val:
        by_type.setdefault(rec["type"], []).append(rec)
    model.eval()
    out = {}
    for typ, recs in sorted(by_type.items()):
        covs, fps, rcovs, sfps, ccovs = [], [], [], [], []
        for rec in recs[:n_per_type]:
            img, target, rescue, suppress = load_multi(rec)
            if rec["window"] or img.shape[:2] != (256, 256):
                img, ms = window_multi(img, [target, rescue, suppress],
                                       random.Random(7),
                                       bias_mask=rescue if rescue.any() else None)
                target, rescue, suppress = ms
            x = torch.from_numpy((cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                  .transpose(2, 0, 1)[None] / 255.0).astype(np.float32))
            p = model(x).numpy()[0, 0] > 0.3
            if target.any():
                covs.append(float((p & target).sum() / target.sum()))
                core = cv2.erode(target.astype(np.uint8),
                                 np.ones((5, 5), np.uint8)) > 0
                if core.any():
                    ccovs.append(float((p & core).sum() / core.sum()))
            if (~target).any():
                fps.append(float((p & ~target).sum() / (~target).sum()))
            if rescue.any():
                rcovs.append(float((p & rescue).sum() / rescue.sum()))
            if suppress.any():
                sfps.append(float((p & suppress).sum() / suppress.sum()))
        out[typ] = {"cov": round(float(np.mean(covs)), 4) if covs else None,
                    "fp": round(float(np.mean(fps)), 4) if fps else None,
                    "core_cov": round(float(np.mean(ccovs)), 4) if ccovs else None,
                    "rescue_cov": round(float(np.mean(rcovs)), 4) if rcovs else None,
                    "suppressor_fp": round(float(np.mean(sfps)), 4) if sfps else None,
                    "n": min(len(recs), n_per_type)}
    return out


def batch_distill_metrics(logits, y, rescue, suppress, core_px=2):
    """rescue_cov / suppressor_fp / core_cov / cov / fp @0.3 on a batch."""
    with torch.no_grad():
        p = torch.sigmoid(logits.float().cpu()) > 0.3
        ink = y.cpu() > 0.5
        res = rescue.cpu() > 0.5
        sup = suppress.cpu() > 0.5
        core = _erode(y.cpu(), core_px) > 0.5
        def frac(a, b):
            return round(float((a & b).sum() / b.sum()), 4) if bool(b.any()) else None
        return {"batch_cov": frac(p, ink), "batch_fp": frac(p, ~ink),
                "rescue_cov": frac(p, res), "suppressor_fp": frac(p, sup),
                "core_cov": frac(p, core)}


def param_groups(model):
    def params_of(names):
        out = []
        for n in names:
            out.extend(getattr(model, n).parameters())
        return out
    return {"frozen_shallow": params_of(FREEZE_SHALLOW),
            "trunk": params_of(TRUNK_MODULES),
            "tail": params_of(TAIL_MODULES)}


def self_test():
    """Loss/bands/aug on synthetic tensors (CI compile-smoke)."""
    rng = random.Random(0)
    img = np.full((256, 256, 3), 220, dtype=np.uint8)
    img[64:96, 64:192] = 40
    m = np.zeros((256, 256), dtype=bool)
    m[70:90, 70:180] = True
    r = np.zeros((256, 256), dtype=bool)
    r[70:90, 180:190] = True
    s = np.zeros((256, 256), dtype=bool)
    s[10:20, 10:20] = True
    ai, am = aug_multi(img, [m, r, s], rng, scale_range=(0.75, 1.2),
                       photometric_p=1.0)
    wi, wm = window_multi(ai, am, rng, bias_mask=am[1])
    assert wi.shape == (256, 256, 3) and all(x.shape == (256, 256) for x in wm)
    logits = torch.randn(4, 1, 64, 64, requires_grad=True)
    y = torch.zeros(4, 1, 64, 64)
    y[0, 0, 16:24, 16:40] = 1.0
    y[1, 0, 20:40, 20:44] = 1.0
    y[2, 0, 10:30, 10:30] = 1.0
    rescue = torch.zeros_like(y)
    rescue[1, 0, 20:40, 44:48] = 1.0
    y[1, 0, 20:40, 44:48] = 1.0
    suppress = torch.zeros_like(y)
    suppress[3, 0, 5:10, 5:10] = 1.0
    valid = ignore_band(y, 2)
    knobs = {"pos_w": 2.0, "neg_w": 1.8, "far_mult": 2.5, "far_px": 3,
             "tv_alpha": 0.45, "tv_beta": 0.55, "tv_w": 0.5, "dice_w": 0.5,
             "focal_gamma": 0.75, "ohem_frac": 0.6, "core_px": 2,
             "core_mult": 2.0, "boundary_mult": 0.5, "rescue_mult": 3.0,
             "suppress_mult": 2.5, "rescue_w": 1.0, "suppress_w": 0.5,
             "_boundary_soft": torch.tensor([0.0, 0.0, 1.0, 0.0]),
             "_pool_weights": torch.tensor([1.0, 1.0, 0.7, 0.7])}
    loss, detail = distill_loss(
        logits, y, rescue, suppress, valid,
        torch.tensor([0, 1, 2, 3]), torch.ones(4), torch.ones(4), knobs)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None
    assert detail["n_rescue_px"] > 0 and detail["n_suppress_px"] > 0
    print("SELF-TEST PASS:", detail)


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--init", default="", help="champion single-head ONNX")
    ap.add_argument("--data", default="", help="dataset dir (Worker A output)")
    ap.add_argument("--out", default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--trunk-freeze-steps", type=int, default=150)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.3)
    ap.add_argument("--shallow-unfreeze-step", type=int, default=0,
                    help="0 = stem+E1 stay frozen (default; distill must not move them)")
    ap.add_argument("--shallow-lr-mult", type=float, default=0.1)
    # loss knobs
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--neg-weight", type=float, default=1.8)
    ap.add_argument("--far-mult", type=float, default=2.5)
    ap.add_argument("--far-px", type=int, default=3)
    ap.add_argument("--tversky-alpha", type=float, default=0.45)
    ap.add_argument("--tversky-beta", type=float, default=0.55)
    ap.add_argument("--tversky-w", type=float, default=0.5)
    ap.add_argument("--dice-w", type=float, default=0.5)
    ap.add_argument("--focal-gamma", type=float, default=0.75)
    ap.add_argument("--ohem-frac", type=float, default=0.6)
    ap.add_argument("--core-px", type=int, default=2)
    ap.add_argument("--core-mult", type=float, default=2.0)
    ap.add_argument("--boundary-mult", type=float, default=0.5)
    ap.add_argument("--rescue-mult", type=float, default=3.0)
    ap.add_argument("--suppress-mult", type=float, default=2.5)
    ap.add_argument("--rescue-w", type=float, default=1.0)
    ap.add_argument("--suppress-w", type=float, default=0.5)
    ap.add_argument("--pool-weight-dia", type=float, default=1.0)
    ap.add_argument("--pool-weight-sfx", type=float, default=1.0)
    ap.add_argument("--pool-weight-glow", type=float, default=0.7)
    ap.add_argument("--pool-weight-neg", type=float, default=0.7)
    # sampling knobs
    ap.add_argument("--pool-dia-frac", type=float, default=0.32)
    ap.add_argument("--pool-sfx-frac", type=float, default=0.33)
    ap.add_argument("--pool-glow-frac", type=float, default=0.12)
    ap.add_argument("--rescue-draw-p", type=float, default=0.15)
    ap.add_argument("--anneal-start", type=float, default=1.0)
    ap.add_argument("--anneal-end", type=float, default=0.5)
    ap.add_argument("--anneal-end-frac", type=float, default=0.6)
    ap.add_argument("--synth-glow-cap", type=float, default=0.6)
    ap.add_argument("--real-sfx-repeat-mult", type=float, default=2.5)
    ap.add_argument("--real-glow-repeat-mult", type=float, default=2.5)
    ap.add_argument("--real-dia-repeat-mult", type=float, default=1.5)
    ap.add_argument("--credits-repeat-mult", type=float, default=1.5)
    ap.add_argument("--dialogue-weight-mult", type=float, default=1.5)
    ap.add_argument("--small-weight-mult", type=float, default=4.0 / 3.0)
    ap.add_argument("--synth-sfx-weight", type=float, default=1.5)
    ap.add_argument("--ignore-harvest-px", type=int, default=3)
    # aug / runtime
    ap.add_argument("--scale-jitter", default="0.75,1.20")
    ap.add_argument("--photometric-p", type=float, default=0.35)
    ap.add_argument("--cache-mb", type=int, default=256)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--mid-step", type=int, default=750)
    ap.add_argument("--late-step", type=int, default=1250)
    ap.add_argument("--export-onnx", type=int, default=1,
                    help="1 = export mid/late/final ONNX + parity verify")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.name and args.init and args.data and args.out):
        raise SystemExit("--name, --init, --data, and --out are required")
    # ---- knob asserts (v4 discipline: fail loud before burning runner time)
    assert args.grad_accum >= 1 and args.steps >= 1 and args.lr > 0
    assert 0 < args.pool_dia_frac < 1 and 0 < args.pool_sfx_frac < 1 \
        and 0 < args.pool_glow_frac < 1
    assert args.pool_dia_frac + args.pool_sfx_frac + args.pool_glow_frac < 1.0, \
        "NEG pool would be empty"
    assert args.rescue_mult > 1.0 and args.rescue_w > 0, \
        "rescue weighting off = not a distill run"
    assert args.suppress_mult >= 1.0 and args.suppress_w >= 0
    assert 0 <= args.rescue_draw_p < 0.5
    if not (0 < args.mid_step < args.late_step <= args.steps):
        # smoke/short runs: clamp checkpoint marks into range
        args.mid_step = max(1, args.steps // 2)
        args.late_step = max(args.mid_step + 1, args.steps * 5 // 6)
        if args.late_step > args.steps:
            args.late_step = args.steps
        print(f"clamped mid/late steps -> {args.mid_step}/{args.late_step} "
              f"(steps={args.steps})", flush=True)
    if args.trunk_freeze_steps >= args.steps:
        args.trunk_freeze_steps = max(0, args.steps // 4)
        print(f"clamped trunk_freeze_steps -> {args.trunk_freeze_steps} "
              f"(steps={args.steps})", flush=True)
    if args.shallow_unfreeze_step >= args.steps:
        args.shallow_unfreeze_step = max(1, args.steps // 2)
        print(f"clamped shallow_unfreeze_step -> "
              f"{args.shallow_unfreeze_step} (steps={args.steps})",
              flush=True)
    scale_range = parse_scale_range(args.scale_jitter)
    cache_limit = max(0, int(args.cache_mb)) * 1024 * 1024

    knobs = {"pos_w": args.pos_weight, "neg_w": args.neg_weight,
             "far_mult": args.far_mult, "far_px": args.far_px,
             "tv_alpha": args.tversky_alpha, "tv_beta": args.tversky_beta,
             "tv_w": args.tversky_w, "dice_w": args.dice_w,
             "focal_gamma": args.focal_gamma, "ohem_frac": args.ohem_frac,
             "core_px": args.core_px, "core_mult": args.core_mult,
             "boundary_mult": args.boundary_mult,
             "rescue_mult": args.rescue_mult,
             "suppress_mult": args.suppress_mult,
             "rescue_w": args.rescue_w, "suppress_w": args.suppress_w}

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)
    use_amp = bool(args.amp and dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = CTDSeg()
    how = load_any_onnx(model, args.init)
    print("init:", args.init, how, "device:", dev, "amp:", use_amp, flush=True)
    parity_diff = init_parity(model, args.init)  # asserts <= 1e-4
    model.to(dev)
    groups = param_groups(model)
    shallow_frozen = True
    for p in groups["frozen_shallow"]:
        p.requires_grad = False
    trunk_frozen = args.trunk_freeze_steps > 0
    if trunk_frozen:
        for p in groups["trunk"]:
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"frozen stem+E1 {FREEZE_SHALLOW}; trunk frozen={trunk_frozen} "
          f"for {args.trunk_freeze_steps} steps; trainable now "
          f"{n_train}/{n_total}", flush=True)
    model.eval()  # BN stats frozen, as both parent rigs

    opt = torch.optim.AdamW([
        {"params": groups["tail"], "lr": args.lr},
        {"params": groups["trunk"], "lr": args.lr * args.trunk_lr_mult},
        {"params": groups["frozen_shallow"],
         "lr": args.lr * args.shallow_lr_mult},
    ], weight_decay=1e-4)
    if args.warmup_frac > 0:
        warm = max(1, int(args.steps * args.warmup_frac))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1,
                                               total_iters=warm),
             torch.optim.lr_scheduler.CosineAnnealingLR(
                 opt, T_max=max(1, args.steps - warm), eta_min=args.lr_min)],
            milestones=[warm])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps, eta_min=args.lr_min)
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        if "scheduler" in ck:
            sched.load_state_dict(ck["scheduler"])
        else:
            for _ in range(start_step):
                sched.step()
        if start_step >= args.trunk_freeze_steps and trunk_frozen:
            for p in groups["trunk"]:
                p.requires_grad = True
            trunk_frozen = False
        if args.shallow_unfreeze_step > 0 \
                and start_step >= args.shallow_unfreeze_step:
            for p in groups["frozen_shallow"]:
                p.requires_grad = True
            shallow_frozen = False
        print(f"resumed {args.resume} at step {start_step}", flush=True)

    ds = TrainSet(Path(args.data), args)
    cfg = {"train_args": vars(args), "loss_knobs": knobs,
           "type_pool": TYPE_POOL, "init_loader": how,
           "init_parity_max_diff": parity_diff,
           "dataset_stats": dict(ds.stats),
           "pool_items": {k: len(v) for k, v in ds.pools.items()},
           "rescue_pool_items": len(ds.rescue_pool),
           "arch": {"d4res": True, "e1_gate": False,
                    "up_widths": list(model.up_widths)}}
    print("config:", json.dumps(cfg), flush=True)
    log_path = out / "train_log.jsonl"
    t0 = time.perf_counter()
    trainable = lambda: [p for p in model.parameters() if p.requires_grad]  # noqa: E731
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    pool_weights = torch.tensor([args.pool_weight_dia, args.pool_weight_sfx,
                                 args.pool_weight_glow, args.pool_weight_neg],
                                dtype=torch.float32, device=dev)
    save_steps = set(range(args.save_every, args.steps + 1, args.save_every)) \
        | {args.mid_step, args.late_step, args.steps}

    def save(step):
        ck = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
              "optimizer": opt.state_dict(),
              "scheduler": sched.state_dict(),
              "variant": args.name, "seed": args.seed, "step": step,
              "config": {"d4res": True, "e1_gate": False,
                         "up_widths": list(model.up_widths)},
              "train_config": cfg}
        torch.save(ck, out / f"{args.name}_step{step}.pt")
        torch.save(ck, out / "checkpoint_latest.pt")
        print("saved", out / f"{args.name}_step{step}.pt", flush=True)

    with open(log_path, "a" if start_step else "w") as lf:
        lf.write(json.dumps({"event": "start", "config": cfg,
                             "start_step": start_step}) + "\n"); lf.flush()
        if ds.val and dev.type == "cpu":
            v0 = val_probe(model, ds)
            print("val@init:", json.dumps(v0), flush=True)
            lf.write(json.dumps({"step": start_step, "val": v0}) + "\n"); lf.flush()
        for step in range(start_step + 1, args.steps + 1):
            if trunk_frozen and step > args.trunk_freeze_steps:
                for p in groups["trunk"]:
                    p.requires_grad = True
                trunk_frozen = False
                print(f"step {step}: trunk unfrozen at lr x{args.trunk_lr_mult}",
                      flush=True)
                lf.write(json.dumps({"step": step,
                                     "event": "trunk_unfreeze"}) + "\n"); lf.flush()
            if shallow_frozen and args.shallow_unfreeze_step > 0 \
                    and step > args.shallow_unfreeze_step:
                for p in groups["frozen_shallow"]:
                    p.requires_grad = True
                shallow_frozen = False
                lf.write(json.dumps({"step": step,
                                     "event": "shallow_unfreeze"}) + "\n"); lf.flush()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            last = None
            for _ in range(args.grad_accum):
                (x, y, rescue, suppress, valid, w, pools, nms, soft,
                 meta) = ds.batch(args.batch, step, args.steps,
                                  cache_limit=cache_limit,
                                  scale_range=scale_range,
                                  photometric_p=args.photometric_p)
                x, y, rescue, suppress, valid, w, pools, nms, soft = (
                    t.to(dev) for t in (x, y, rescue, suppress, valid, w,
                                        pools, nms, soft))
                step_knobs = dict(knobs)
                step_knobs["_boundary_soft"] = soft
                step_knobs["_pool_weights"] = pool_weights
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x, return_logits=True)
                    loss, detail = distill_loss(
                        logits, y, rescue, suppress, valid, pools, w, nms,
                        step_knobs)
                    scaled = loss / args.grad_accum
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                loss_acc += float(loss.detach()) / args.grad_accum
                last = (logits, y, rescue, suppress, detail, meta)
            if scaler is not None:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(trainable(), 1.0)
                opt.step()
            sched.step()
            if step % args.log_every == 0 or step == start_step + 1:
                logits, y, rescue, suppress, detail, meta = last
                rec = {"step": step, "loss": round(loss_acc, 4),
                       **detail, **meta,
                       **batch_distill_metrics(logits, y, rescue, suppress,
                                               core_px=args.core_px),
                       "lr": opt.param_groups[0]["lr"],
                       "trunk_frozen": trunk_frozen,
                       "shallow_frozen": shallow_frozen,
                       "elapsed_s": round(time.perf_counter() - t0, 1)}
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if ds.val and step % args.val_every == 0:
                model_cpu = model if dev.type == "cpu" else model.cpu()
                vc = val_probe(model_cpu, ds)
                if dev.type != "cpu":
                    model.to(dev)
                print(f"step {step} val:", json.dumps(vc), flush=True)
                lf.write(json.dumps({"step": step, "val": vc}) + "\n"); lf.flush()
            if step in save_steps:
                save(step)
        # ---- export mid/late/final ONNX (single-channel) + parity
        exports = {}
        if args.export_onnx:
            for tag, st in (("mid", args.mid_step), ("late", args.late_step),
                            ("final", args.steps)):
                ckpt = out / f"{args.name}_step{st}.pt"
                onnx_path = out / f"{args.name}_step{st}.onnx"
                exports[tag] = export_checkpoint(ckpt, onnx_path,
                                                 seed=args.seed)
                print(f"export {tag} step{st}: "
                      f"{exports[tag].get('verify')} "
                      f"md5={exports[tag].get('md5')}", flush=True)
            (out / "export_report.json").write_text(
                json.dumps(exports, indent=1))
            lf.write(json.dumps({"event": "export", "exports": exports}) + "\n")
            lf.flush()
    print(f"DONE {args.name} steps={args.steps} "
          f"wall={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
