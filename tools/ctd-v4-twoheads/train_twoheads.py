"""CTD v4 two-heads train rig.

Shared trunk init from champion phe_hn06v2_s0; branch A (dialogue/
narration) and branch B (display/SFX/glow/free) duplicate the up4
stage (see model_twoheads.py). Routing: head_routing.py (Worker A) —
route(entry) -> {head: A|B|AB|NEG, wA, wB, neg_wA, neg_wB}.

Loss contract (coordinator-mandated):
  * per-head normalization: loss_A and loss_B are each a mean over
    that head's supervised pixels/samples in the batch, summed 1:1.
    (B positive-pixel mass is 7.2x A; without this the backbone is
    still B-dominated and two-heads is meaningless.)
  * AB entries supervise both heads with the same mask.
  * NEG entries supervise both heads with target 0, weighted by the
    subtype neg_wA/neg_wB from routing.
  * cross-head negative term (knob --cross-neg-w, default 0.5):
    samples routed to head A only also penalise head B with target 0
    (BCE only, reduced weight), and vice versa. Union decode max(A,B)
    ORs both heads' false positives, so each head must stay quiet
    outside its domain. Set 0 to ablate.
  * head A precision-lean: Tversky alpha .6 / beta .4, pos_w 1.5,
    neg_w 2.0, far_mult 3. Head B recall-lean: alpha .4 / beta .6,
    pos_w 2.5, neg_w 1.2, far_mult 2, halo_neg_mult 1.5 (empty-mask
    bloom negatives). Far-FP penalty on both heads. Synth-glow sample
    weight capped at 0.6 (B dose control).
  * boundary-ignore bands generated rig-side from the binary mask
    (dataset masks are pure {0,255}, no 128 band): harvest_pos 3px
    (fat dilated masks), synth glow 2px (halo edge). Ignored pixels
    are excluded from BCE and Tversky.

Sampling: 3 explicit pools per batch — A-pos 30% / B-pos 40% / NEG
30% (AB entries sit in both pos pools; one draw supervises both
heads). Inside the B pool, synth-glow anneal: multiplier 1.0 -> 0.45
over the first 60% of steps (synth-glow share of B-pos items
51.7% -> ~32%). Rig-side repeat/weight adjustments (dataset untouched):
real SFX repeat x2.5 (cap 20), real A repeat x2 (4->8 effective),
credits repeat x1.5; dialogue weight x1.5, small weight x4/3
(1.5->2.0), synth SFX weight -> 1.8, harvest_pos weight -> 1.0.
Actual pool shares are logged every log line.

Freeze schedule: stem+E1 (c0..c20) frozen always (BN eval, as the
old rig). Shared trunk frozen for the first --trunk-freeze-steps
(default 300) while the two branches specialise, then unfrozen at
lr * --trunk-lr-mult (default 0.5). LR: linear warmup 5% then cosine
to lr/10 (v4 prep).

Checkpoint: state_dict + optimizer + step + full config (arch,
routing snapshot, sampling, anneal, weight adjustments, head knobs,
freeze schedule, ignore radii). --resume continues weights+optimizer
+step and restores the freeze state from the step count.

Val probe reports per-head and union(max) coverage/FP per type.
NOTE: val A has only 16 entries / 0 real and real-SFX val is 0 —
the probe is monitoring only, never a gate (Worker A §3).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ctd-aft-precision"))
from model_twoheads import CTDSegTwoHeads, load_champion_twoheads, FREEZE_SHALLOW  # noqa: E402
from train_precision import (  # noqa: E402
    _PAIR_CACHE_LIMIT,
    apply_complex_aug,
    load_pair,
    parse_scale_range,
    random_window,
    resolve_device,
)
import head_routing  # noqa: E402

SFX_TYPES = {"sfx", "sfx_shadow", "sfx_hollow"}


def is_synth(e):
    return e.get("group", "").startswith("synth")


def is_synth_glow(e):
    return e["type"] == "glow" and is_synth(e)


def is_real_sfx(e):
    return e["type"] in SFX_TYPES and not is_synth(e)


def is_real_a(e):
    # pure-A only: AB entries (single/sfx_shadow) get the real-SFX
    # multiplier instead — stacking both would give sfx_shadow
    # repeat 2.5 x2.5 x2 = 12.5 per entry.
    return head_routing.route(e)["head"] == "A" and not is_synth(e)


# ---------------- loss ----------------

def ignore_band(y, radius):
    """valid mask: 1 everywhere except the boundary band of width
    `radius` around ink edges (dilate XOR erode). radius 0 -> all valid."""
    if radius <= 0:
        return torch.ones_like(y)
    k = 2 * radius + 1
    dil = F.max_pool2d(y, k, stride=1, padding=radius)
    ero = 1 - F.max_pool2d(1 - y, k, stride=1, padding=radius)
    return 1 - (dil - ero).clamp(0, 1)


def head_loss(logits, y, valid, sup_w, neg_mult, knobs):
    """Per-head loss over the supervised subset.

    logits/y/valid: [n,1,H,W] already subset to this head's supervised
    samples (routed positives + NEG). sup_w: [n] sample weights
    (NEG samples carry their routing neg_w for this head). neg_mult:
    [n] extra negative-pixel multiplier (routing neg_w for NEG, 1 else).
    Supports optional focal_gamma and Soft-OHEM (ohem_frac < 1.0) on negatives.
    """
    pos_w, neg_w = knobs["pos_w"], knobs["neg_w"]
    wmap = torch.where(y > 0.5, torch.full_like(y, pos_w),
                       torch.full_like(y, neg_w) * neg_mult.view(-1, 1, 1, 1))
    far_mult, far_px = knobs["far_mult"], knobs["far_px"]
    if far_mult != 1.0 and far_px > 0:
        near = F.max_pool2d(y, 2 * far_px + 1, stride=1, padding=far_px)
        far_neg = (y <= 0.5) & (near <= 0.5)
        wmap = torch.where(far_neg, wmap * far_mult, wmap)
    if knobs.get("halo_neg_mult", 1.0) != 1.0:
        empty = (y.sum(dim=(1, 2, 3)) == 0).view(-1, 1, 1, 1)
        wmap = torch.where(empty & (y <= 0.5), wmap * knobs["halo_neg_mult"], wmap)
    wmap = wmap * valid * sup_w.view(-1, 1, 1, 1)
    bce_map = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    focal_gamma = float(knobs.get("focal_gamma", 0.0))
    if focal_gamma > 0.0:
        prob = torch.sigmoid(logits)
        pt = torch.where(y > 0.5, prob, 1.0 - prob)
        bce_map = bce_map * ((1.0 - pt).clamp(min=1e-4) ** focal_gamma)
    ohem_frac = float(knobs.get("ohem_frac", 1.0))
    if 0.0 < ohem_frac < 1.0:
        neg_active = (y <= 0.5) & (valid > 0.5)
        n_neg = int(neg_active.sum().item())
        if n_neg > 32:
            k = max(1, int(np.ceil(ohem_frac * n_neg)))
            neg_scores = (bce_map.detach() * wmap.detach())[neg_active]
            thresh = torch.kthvalue(neg_scores, max(1, n_neg - k + 1)).values
            easy_neg = neg_active & ((bce_map.detach() * wmap.detach()) < thresh)
            # Soft-OHEM: keep 15% weight on easy background to prevent drift,
            # while amplifying hard art/glow negatives.
            wmap = torch.where(easy_neg, wmap * 0.15, wmap)
    bce = (bce_map * wmap).sum() / wmap.sum().clamp(min=1e-6)

    def tversky(alpha, beta):
        p = torch.sigmoid(logits) * valid
        t = y * valid
        tp = (p * t).sum(dim=(1, 2, 3))
        fp = (p * (1 - t) * valid).sum(dim=(1, 2, 3))
        fn = ((1 - p) * t).sum(dim=(1, 2, 3))
        per = 1 - (tp + 1e-6) / (tp + alpha * fp + beta * fn + 1e-6)
        return (per * sup_w).sum() / sup_w.sum().clamp(min=1e-6)

    tv = tversky(knobs["tv_alpha"], knobs["tv_beta"]) if knobs["tv_w"] else torch.zeros((), device=logits.device)
    dice = tversky(0.5, 0.5) if knobs["dice_w"] else torch.zeros((), device=logits.device)
    loss = bce + knobs["tv_w"] * tv + knobs["dice_w"] * dice
    return loss, bce.detach(), tv.detach()


def cross_neg_loss(logits, valid, sup_w, neg_w):
    """BCE toward 0 on samples routed to the OTHER head only."""
    wmap = valid * sup_w.view(-1, 1, 1, 1) * neg_w
    bce_map = F.binary_cross_entropy_with_logits(
        logits, torch.zeros_like(logits), reduction="none")
    return (bce_map * wmap).sum() / wmap.sum().clamp(min=1e-6)


def two_head_loss(logits2, y, valid, routes, sup_w, knobs_a, knobs_b, cross_w):
    """logits2 [N,2,H,W]; routes: list of route dicts; sup_w [N] sample
    weights (post adjustments). Returns (total, detail dict)."""
    total = torch.zeros((), device=logits2.device)
    detail = {}
    for h, knobs, wkey, nkey in ((0, knobs_a, "wA", "neg_wA"),
                                 (1, knobs_b, "wB", "neg_wB")):
        sup_idx = [i for i, r in enumerate(routes)
                   if r[wkey] > 0 or r["head"] == "NEG"]
        cross_idx = [i for i, r in enumerate(routes)
                     if r[wkey] == 0 and r["head"] != "NEG"]
        lh = torch.zeros((), device=logits2.device)
        if sup_idx:
            idx = torch.tensor(sup_idx, device=logits2.device)
            neg_mult = torch.tensor(
                [routes[i][nkey] if routes[i]["head"] == "NEG" else 1.0
                 for i in sup_idx], dtype=torch.float32, device=logits2.device)
            lh, bce, tv = head_loss(
                logits2[idx, h:h + 1], y[idx], valid[idx],
                sup_w[idx], neg_mult, knobs)
            detail[f"{'AB'[h]}_bce"] = round(float(bce), 4)
            detail[f"{'AB'[h]}_tv"] = round(float(tv), 4)
            detail[f"{'AB'[h]}_nsup"] = len(sup_idx)
        if cross_w > 0 and cross_idx:
            idx = torch.tensor(cross_idx, device=logits2.device)
            cl = cross_neg_loss(logits2[idx, h:h + 1], valid[idx],
                                sup_w[idx], knobs["neg_w"])
            lh = lh + cross_w * cl
            detail[f"{'AB'[h]}_cross"] = round(float(cl.detach()), 4)
        detail[f"{'AB'[h]}_loss"] = round(float(lh.detach()), 4)
        total = total + lh
    return total, detail


# ---------------- dataset (helpers imported from train_precision) ----------------


class TrainSet:
    """3-pool sampler: A-pos / B-pos / NEG with B synth-glow anneal."""

    def __init__(self, data_dir: Path, args):
        self.rng = random.Random(1234 + args.seed)
        self.dir = data_dir
        self.args = args
        man = json.loads((data_dir / "dataset.json").read_text())
        self.pools = {"A": [], "B": [], "NEG": []}
        self.val = []
        self.ignore_radius = {}   # id -> radius (per entry, from type/group)
        for e in man["entries"]:
            r = head_routing.route(e)
            rec = {"crop": data_dir / e["crop"], "mask": data_dir / e["mask"],
                   "type": e["type"], "group": e.get("group", ""),
                   "window": bool(e.get("window", False)), "route": r,
                   "id": e["id"]}
            # rig-side weight adjustments (dataset untouched)
            w = float(e.get("weight", 1.0))
            if e["type"] == "dialogue":
                w *= args.dialogue_weight_mult
            if e["type"] == "small":
                w *= args.small_weight_mult
            if e["type"] in SFX_TYPES and is_synth(e):
                w = args.synth_sfx_weight
            if e["type"] == "harvest_pos":
                w = args.harvest_pos_weight
            if is_synth_glow(e):
                w = min(w, args.synth_glow_cap)
            rec["weight"] = w
            # boundary-ignore radius
            if e["type"] == "harvest_pos":
                rad = args.ignore_harvest_px
            elif is_synth_glow(e):
                rad = args.ignore_glow_px
            else:
                rad = 0
            self.ignore_radius[e["id"]] = rad
            if e.get("split", "train") == "val":
                self.val.append(rec)
                continue
            rep = float(e.get("repeat", 1))
            if is_real_sfx(e):
                rep = min(rep * args.real_sfx_repeat_mult, 20.0)
            if e["type"] == "glow_real":
                # real glow is scarce real data like real SFX; leg1 B
                # learned synth glow (val cov 0.81) but raw real-glow
                # recall stayed <=0.033 — boost real glow repeats.
                rep = min(rep * args.real_sfx_repeat_mult, 20.0)
            if is_real_a(e):
                rep *= args.real_a_repeat_mult
            if e["type"] == "credits":
                rep *= args.credits_repeat_mult
            n = int(rep) + (1 if self.rng.random() < rep - int(rep) else 0)
            if r["head"] in ("A", "AB"):
                self.pools["A"].extend([rec] * max(n, 0))
            if r["head"] in ("B", "AB"):
                self.pools["B"].extend([rec] * max(n, 0))
            if r["head"] == "NEG":
                self.pools["NEG"].extend([rec] * max(n, 0))
        for k, p in self.pools.items():
            assert p, f"empty pool {k}"
            print(f"pool {k}: {len(p)} items", dict(Counter(i['type'] for i in p)),
                  flush=True)
        print(f"val: {len(self.val)} items",
              dict(Counter(i['type'] for i in self.val)), flush=True)
        # B anneal sub-pools (identity-based split; dicts are shared objects)
        self.b_synth = [r for r in self.pools["B"]
                        if r["type"] == "glow" and r["group"].startswith("synth")]
        self._synth_ids = {id(r) for r in self.b_synth}
        self.b_rest = [r for r in self.pools["B"] if id(r) not in self._synth_ids]
        print(f"B anneal pools: synth_glow={len(self.b_synth)} rest={len(self.b_rest)}",
              flush=True)

    def anneal_mult(self, step, total):
        a = self.args
        if a.anneal_start == a.anneal_end or not self.b_synth:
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
        if self.b_synth and self.b_rest:
            s = len(self.b_synth) * mult
            p_synth = s / (s + len(self.b_rest))
        xs, ys, vs, ws, routes = [], [], [], [], []
        drawn = Counter()
        n_synth = 0
        for _ in range(n):
            u = self.rng.random()
            if u < a.pool_a_frac:
                rec = self.rng.choice(self.pools["A"]); drawn["A"] += 1
            elif u < a.pool_a_frac + a.pool_b_frac:
                if p_synth is not None and self.rng.random() < p_synth:
                    rec = self.rng.choice(self.b_synth); n_synth += 1
                elif p_synth is not None:
                    rec = self.rng.choice(self.b_rest)
                else:
                    rec = self.rng.choice(self.pools["B"])
                    n_synth += 1 if id(rec) in self._synth_ids else 0
                drawn["B"] += 1
            else:
                rec = self.rng.choice(self.pools["NEG"]); drawn["NEG"] += 1
            img, msk = load_pair(rec["crop"], rec["mask"], cache_limit=cache_limit)
            if scale_range is not None or photometric_p > 0.0:
                img, msk = apply_complex_aug(
                    img, msk, self.rng, scale_range=scale_range, photometric_p=photometric_p)
            if rec["window"] or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, self.rng)
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
                msk = np.fliplr(msk)
            x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                 .transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
            xs.append(torch.from_numpy(x))
            y = torch.from_numpy(np.ascontiguousarray(msk[None, None].astype(np.float32)))
            ys.append(y)
            vs.append(ignore_band(y, self.ignore_radius[rec["id"]]))
            ws.append(rec["weight"])
            routes.append(rec["route"])
        meta = {"pool_share": {k: round(drawn[k] / n, 3) for k in ("A", "B", "NEG")},
                "anneal_mult": round(mult, 3),
                "b_synth_share": round(n_synth / max(drawn["B"], 1), 3)}
        return (torch.cat(xs), torch.cat(ys), torch.cat(vs),
                torch.tensor(ws, dtype=torch.float32), routes, meta)


@torch.no_grad()
def val_probe(model, ds: TrainSet, n_per_type=8):
    """Per-head + union coverage/FP @0.3 per val type. Monitoring only."""
    by_type = {}
    for rec in ds.val:
        by_type.setdefault(rec["type"], []).append(rec)
    model.eval()
    out = {}
    for typ, recs in sorted(by_type.items()):
        acc = {h: {"cov": [], "fp": []} for h in ("A", "B", "union")}
        for rec in recs[:n_per_type]:
            img, msk = load_pair(rec["crop"], rec["mask"])
            if rec["window"] or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, random.Random(7))
            x = torch.from_numpy((cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                  .transpose(2, 0, 1)[None] / 255.0).astype(np.float32))
            p = model(x).numpy()[0]
            preds = {"A": p[0] > 0.3, "B": p[1] > 0.3,
                     "union": (p.max(axis=0) > 0.3)}
            for h, pr in preds.items():
                if msk.any():
                    acc[h]["cov"].append(float((pr & msk).sum() / msk.sum()))
                if (~msk).any():
                    acc[h]["fp"].append(float((pr & ~msk).sum() / (~msk).sum()))
        out[typ] = {h: {"cov": round(float(np.mean(v["cov"])), 4) if v["cov"] else None,
                        "fp": round(float(np.mean(v["fp"])), 4) if v["fp"] else None}
                    for h, v in acc.items()}
        out[typ]["n"] = min(len(recs), n_per_type)
    return out


def parse_head_spec(spec, defaults):
    """'A:pos=1.5,neg=2,far=3,ta=0.6,tb=0.4;B:pos=2.5,...' -> knobs dicts."""
    knobs = {"A": dict(defaults["A"]), "B": dict(defaults["B"])}
    keymap = {"pos": "pos_w", "neg": "neg_w", "far": "far_mult", "farpx": "far_px",
              "ta": "tv_alpha", "tb": "tv_beta", "tvw": "tv_w", "dice": "dice_w",
              "halo": "halo_neg_mult", "fg": "focal_gamma", "ohem": "ohem_frac"}
    for part in (spec or "").split(";"):
        part = part.strip()
        if not part:
            continue
        head, rest = part.split(":", 1)
        head = head.strip().upper()
        assert head in knobs, f"bad head in spec: {head}"
        for kv in rest.split(","):
            k, v = kv.split("=", 1)
            k = k.strip()
            assert k in keymap, f"bad knob {k}"
            knobs[head][keymap[k]] = int(v) if keymap[k] == "far_px" else float(v)
    return knobs


def self_test():
    """Verify two-head focal/OHEM loss, ignore_band, and complex aug on synthetic tensors."""
    rng = random.Random(0)
    img = np.full((256, 256, 3), 220, dtype=np.uint8)
    img[64:96, 64:192] = 40
    msk = np.zeros((256, 256), dtype=bool)
    msk[70:90, 70:180] = True
    ai, am = apply_complex_aug(img, msk, rng, scale_range=(0.75, 1.2), photometric_p=1.0)
    wi, wm = random_window(ai, am, rng, size=256)
    assert wi.shape == (256, 256, 3) and wm.shape == (256, 256) and wm.dtype == bool
    logits = torch.randn(3, 2, 64, 64, requires_grad=True)
    y = torch.zeros(3, 1, 64, 64)
    y[0, 0, 16:24, 16:40] = 1.0
    y[1, 0, 20:40, 20:44] = 1.0
    valid = ignore_band(y, 2)
    routes = [head_routing.route({"id": "d1", "type": "dialogue"}),
              head_routing.route({"id": "s1", "type": "sfx"}),
              head_routing.route({"id": "n1", "type": "hard_negative"})]
    ka = {"pos_w": 1.5, "neg_w": 2.0, "far_mult": 3.0, "far_px": 3,
          "tv_alpha": 0.6, "tv_beta": 0.4, "tv_w": 0.5, "dice_w": 0.5,
          "halo_neg_mult": 1.0, "focal_gamma": 1.0, "ohem_frac": 0.5}
    kb = {"pos_w": 2.5, "neg_w": 1.2, "far_mult": 2.0, "far_px": 3,
          "tv_alpha": 0.4, "tv_beta": 0.6, "tv_w": 0.5, "dice_w": 0.5,
          "halo_neg_mult": 1.5, "focal_gamma": 1.0, "ohem_frac": 0.5}
    loss, detail = two_head_loss(logits, y, valid, routes, torch.ones(3), ka, kb, 0.5)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None
    print("SELF-TEST PASS:", detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--init", default="", help="champion single-head ONNX")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--trunk-freeze-steps", type=int, default=300)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.5)
    ap.add_argument("--shallow-unfreeze-step", type=int, default=0,
                    help="unfreeze shallow E1 skip encoder after N steps (0 = stay frozen)")
    ap.add_argument("--shallow-lr-mult", type=float, default=0.1)
    ap.add_argument("--head-spec", default="",
                    help="'A:pos=..,neg=..,far=..,ta=..,tb=..,fg=..,ohem=..;B:...' overrides")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="default focal gamma for both heads unless overridden in head-spec")
    ap.add_argument("--ohem-frac", type=float, default=1.0,
                    help="soft-OHEM top negative fraction (1.0 = off)")
    ap.add_argument("--scale-jitter", default="",
                    help="random resize range 'lo,hi' before crop (e.g. '0.75,1.20')")
    ap.add_argument("--photometric-p", type=float, default=0.0,
                    help="probability of contrast/gamma/blur augmentation")
    ap.add_argument("--cache-mb", type=int, default=256,
                    help="in-memory LRU pair cache size in MB (0 = off)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--amp", action="store_true", help="enable autocast on CUDA")
    ap.add_argument("--cross-neg-w", type=float, default=0.5)
    ap.add_argument("--pool-a-frac", type=float, default=0.30)
    ap.add_argument("--pool-b-frac", type=float, default=0.40)
    ap.add_argument("--anneal-start", type=float, default=1.0)
    ap.add_argument("--anneal-end", type=float, default=0.45)
    ap.add_argument("--anneal-end-frac", type=float, default=0.6)
    ap.add_argument("--synth-glow-cap", type=float, default=0.6)
    ap.add_argument("--real-sfx-repeat-mult", type=float, default=2.5)
    ap.add_argument("--real-a-repeat-mult", type=float, default=2.0,
                    help="on top of baked repeat (real53 4 -> 8 effective)")
    ap.add_argument("--credits-repeat-mult", type=float, default=1.5)
    ap.add_argument("--dialogue-weight-mult", type=float, default=1.5)
    ap.add_argument("--small-weight-mult", type=float, default=4.0 / 3.0)
    ap.add_argument("--synth-sfx-weight", type=float, default=1.8)
    ap.add_argument("--harvest-pos-weight", type=float, default=1.0)
    ap.add_argument("--ignore-harvest-px", type=int, default=3)
    ap.add_argument("--ignore-glow-px", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.name and args.init and args.data and args.out):
        raise SystemExit("--name, --init, --data, and --out are required")
    if args.grad_accum < 1 or args.steps < 1 or args.lr <= 0:
        raise SystemExit("--grad-accum >= 1, --steps >= 1, and --lr > 0 required")
    assert 0 < args.pool_a_frac < 1 and 0 < args.pool_b_frac < 1
    assert args.pool_a_frac + args.pool_b_frac < 1.0, "NEG pool would be empty"
    scale_range = parse_scale_range(args.scale_jitter)
    cache_limit = max(0, int(args.cache_mb)) * 1024 * 1024

    knobs = parse_head_spec(args.head_spec, {
        "A": {"pos_w": 1.5, "neg_w": 2.0, "far_mult": 3.0, "far_px": 3,
              "tv_alpha": 0.6, "tv_beta": 0.4, "tv_w": 0.5, "dice_w": 0.5,
              "halo_neg_mult": 1.0, "focal_gamma": args.focal_gamma, "ohem_frac": args.ohem_frac},
        "B": {"pos_w": 2.5, "neg_w": 1.2, "far_mult": 2.0, "far_px": 3,
              "tv_alpha": 0.4, "tv_beta": 0.6, "tv_w": 0.5, "dice_w": 0.5,
              "halo_neg_mult": 1.5, "focal_gamma": args.focal_gamma, "ohem_frac": args.ohem_frac},
    })

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)
    use_amp = bool(args.amp and dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = CTDSegTwoHeads()
    init_report = load_champion_twoheads(model, args.init)
    print("init:", json.dumps(init_report), "device:", dev, "amp:", use_amp, flush=True)
    model.to(dev)
    groups = model.param_groups()
    shallow_frozen = True
    for p in groups["frozen_shallow"]:
        p.requires_grad = False
    trunk_frozen = args.trunk_freeze_steps > 0
    if trunk_frozen:
        for p in groups["trunk"]:
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"frozen stem+E1 {FREEZE_SHALLOW} (unfreeze@{args.shallow_unfreeze_step}); "
          f"trunk frozen={trunk_frozen} for {args.trunk_freeze_steps} steps; "
          f"trainable now {n_train}/{n_total}", flush=True)
    model.eval()  # BN stats frozen, as the old rig

    opt = torch.optim.AdamW([
        {"params": groups["branch_a"] + groups["branch_b"], "lr": args.lr},
        {"params": groups["trunk"], "lr": args.lr * args.trunk_lr_mult},
        {"params": groups["frozen_shallow"], "lr": args.lr * args.shallow_lr_mult},
    ], weight_decay=1e-4)
    if args.warmup_frac > 0:
        warm = max(1, int(args.steps * args.warmup_frac))
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm),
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
        if args.shallow_unfreeze_step > 0 and start_step >= args.shallow_unfreeze_step:
            for p in groups["frozen_shallow"]:
                p.requires_grad = True
            shallow_frozen = False
        print(f"resumed {args.resume} at step {start_step}", flush=True)

    ds = TrainSet(Path(args.data), args)
    cfg = {"train_args": vars(args), "head_knobs": knobs,
           "routing_type_head": head_routing.TYPE_HEAD,
           "init_report": init_report, "arch": model.config_dict()}
    print("config:", json.dumps(cfg), flush=True)
    log_path = out / "train_log.jsonl"
    t0 = time.perf_counter()
    trainable = lambda: [p for p in model.parameters() if p.requires_grad]  # noqa: E731
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    def save(step):
        ck = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
              "optimizer": opt.state_dict(),
              "scheduler": sched.state_dict(),
              "variant": args.name, "seed": args.seed, "step": step,
              "config": model.config_dict(), "train_config": cfg}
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
                lf.write(json.dumps({"step": step, "event": "trunk_unfreeze"}) + "\n")
                lf.flush()
            if shallow_frozen and args.shallow_unfreeze_step > 0 and step > args.shallow_unfreeze_step:
                for p in groups["frozen_shallow"]:
                    p.requires_grad = True
                shallow_frozen = False
                print(f"step {step}: shallow E1 unfrozen at lr x{args.shallow_lr_mult}",
                      flush=True)
                lf.write(json.dumps({"step": step, "event": "shallow_unfreeze"}) + "\n")
                lf.flush()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            last_logits = last_y = last_detail = last_meta = None
            for _ in range(args.grad_accum):
                x, y, valid, w, routes, meta = ds.batch(
                    args.batch, step, args.steps, cache_limit=cache_limit,
                    scale_range=scale_range, photometric_p=args.photometric_p)
                x, y, valid, w = x.to(dev), y.to(dev), valid.to(dev), w.to(dev)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x, return_logits=True)
                    loss, detail = two_head_loss(
                        logits, y, valid, routes, w, knobs["A"], knobs["B"], args.cross_neg_w)
                    scaled = loss / args.grad_accum
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                loss_acc += float(loss.detach()) / args.grad_accum
                last_logits, last_y, last_detail, last_meta = logits, y, detail, meta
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
                with torch.no_grad():
                    p = torch.sigmoid(last_logits.float().cpu())
                    ink = last_y.cpu() > 0.5
                    rec = {"step": step, "loss": round(loss_acc, 4),
                           **last_detail, **last_meta,
                           "lr": opt.param_groups[0]["lr"],
                           "trunk_frozen": trunk_frozen,
                           "shallow_frozen": shallow_frozen,
                           "elapsed_s": round(time.perf_counter() - t0, 1)}
                    for h, nm in ((0, "A"), (1, "B")):
                        pr = p[:, h:h + 1] > 0.3
                        rec[f"batch_cov_{nm}"] = round(float((pr & ink).sum() / ink.sum()), 4) if ink.any() else None
                        rec[f"batch_fp_{nm}"] = round(float((pr & ~ink).sum() / (~ink).sum()), 4) if (~ink).any() else None
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if ds.val and step % args.val_every == 0:
                model_cpu = model if dev.type == "cpu" else model.cpu()
                vc = val_probe(model_cpu, ds)
                if dev.type != "cpu":
                    model.to(dev)
                print(f"step {step} val:", json.dumps(vc), flush=True)
                lf.write(json.dumps({"step": step, "val": vc}) + "\n"); lf.flush()
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    print(f"DONE {args.name} steps={args.steps} wall={time.perf_counter() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
