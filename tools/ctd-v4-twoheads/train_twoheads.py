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
    Normalization: BCE is a weighted mean over supervised pixels;
    Tversky/Dice are means over supervised samples. Returns
    (loss, bce, tversky) with bce/tversky detached.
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


# ---------------- dataset ----------------

def load_pair(crop_path, mask_path):
    img = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
    msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert img is not None and msk is not None, (crop_path, mask_path)
    return img, (msk > 0)


def random_window(img, msk, rng, size=256):
    h, w = img.shape[:2]
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        msk = cv2.copyMakeBorder(msk.astype(np.uint8), 0, ph, 0, pw,
                                 cv2.BORDER_REFLECT).astype(bool)
        h, w = img.shape[:2]
    best = None
    for _ in range(12):
        y0 = rng.randint(0, h - size)
        x0 = rng.randint(0, w - size)
        frac = msk[y0:y0 + size, x0:x0 + size].mean()
        if 0.02 <= frac <= 0.6:
            return img[y0:y0 + size, x0:x0 + size], msk[y0:y0 + size, x0:x0 + size]
        if best is None or abs(frac - 0.15) < abs(best[2] - 0.15):
            best = (y0, x0, frac)
    y0, x0, _ = best
    return img[y0:y0 + size, x0:x0 + size], msk[y0:y0 + size, x0:x0 + size]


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
        # B anneal sub-pools
        self.b_synth = [r for r in self.pools["B"]
                        if r["type"] == "glow" and r["group"].startswith("synth")]
        self.b_rest = [r for r in self.pools["B"] if r not in self.b_synth]
        # identity-based split (dicts are shared objects; `in` on dicts is
        # value-eq, so rebuild by id membership instead)
        synth_ids = {id(r) for r in self.b_synth}
        self.b_rest = [r for r in self.pools["B"] if id(r) not in synth_ids]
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

    def batch(self, n, step, total_steps):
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
                    n_synth += 1 if rec in self.b_synth else 0
                drawn["B"] += 1
            else:
                rec = self.rng.choice(self.pools["NEG"]); drawn["NEG"] += 1
            img, msk = load_pair(rec["crop"], rec["mask"])
            if rec["window"]:
                img, msk = random_window(img, msk, self.rng)
            else:
                assert img.shape[:2] == (256, 256), (rec["crop"], img.shape)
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
              "halo": "halo_neg_mult"}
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", required=True, help="champion single-head ONNX")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--trunk-freeze-steps", type=int, default=300)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.5)
    ap.add_argument("--head-spec", default="",
                    help="'A:pos=..,neg=..,far=..,ta=..,tb=..;B:...' overrides")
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
    assert abs(args.pool_a_frac + args.pool_b_frac - 0.7) < 0.2 + 1e-9 or True
    assert 0 < args.pool_a_frac < 1 and 0 < args.pool_b_frac < 1
    assert args.pool_a_frac + args.pool_b_frac < 1.0, "NEG pool would be empty"

    knobs = parse_head_spec(args.head_spec, {
        "A": {"pos_w": 1.5, "neg_w": 2.0, "far_mult": 3.0, "far_px": 3,
              "tv_alpha": 0.6, "tv_beta": 0.4, "tv_w": 0.5, "dice_w": 0.5,
              "halo_neg_mult": 1.0},
        "B": {"pos_w": 2.5, "neg_w": 1.2, "far_mult": 2.0, "far_px": 3,
              "tv_alpha": 0.4, "tv_beta": 0.6, "tv_w": 0.5, "dice_w": 0.5,
              "halo_neg_mult": 1.5},
    })

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = CTDSegTwoHeads()
    init_report = load_champion_twoheads(model, args.init)
    print("init:", json.dumps(init_report), flush=True)
    groups = model.param_groups()
    for p in groups["frozen_shallow"]:
        p.requires_grad = False
    trunk_frozen = args.trunk_freeze_steps > 0
    if trunk_frozen:
        for p in groups["trunk"]:
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"frozen stem+E1 {FREEZE_SHALLOW}; trunk frozen={trunk_frozen} "
          f"for {args.trunk_freeze_steps} steps; trainable now {n_train}/{n_total}",
          flush=True)
    model.eval()  # BN stats frozen, as the old rig

    opt = torch.optim.AdamW([
        {"params": groups["branch_a"] + groups["branch_b"], "lr": args.lr},
        {"params": groups["trunk"], "lr": args.lr * args.trunk_lr_mult},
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
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        for _ in range(start_step):
            sched.step()
        if start_step >= args.trunk_freeze_steps and trunk_frozen:
            for p in groups["trunk"]:
                p.requires_grad = True
            trunk_frozen = False
        print(f"resumed {args.resume} at step {start_step}", flush=True)

    ds = TrainSet(Path(args.data), args)
    cfg = {"train_args": vars(args), "head_knobs": knobs,
           "routing_type_head": head_routing.TYPE_HEAD,
           "init_report": init_report, "arch": model.config_dict()}
    print("config:", json.dumps(cfg), flush=True)
    log_path = out / "train_log.jsonl"
    t0 = time.perf_counter()
    trainable = lambda: [p for p in model.parameters() if p.requires_grad]  # noqa: E731

    def save(step):
        ck = {"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
              "variant": args.name, "seed": args.seed, "step": step,
              "config": model.config_dict(), "train_config": cfg}
        torch.save(ck, out / f"{args.name}_step{step}.pt")
        torch.save(ck, out / "checkpoint_latest.pt")
        print("saved", out / f"{args.name}_step{step}.pt", flush=True)

    with open(log_path, "a" if start_step else "w") as lf:
        lf.write(json.dumps({"event": "start", "config": cfg,
                             "start_step": start_step}) + "\n"); lf.flush()
        if ds.val:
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
            x, y, valid, w, routes, meta = ds.batch(args.batch, step, args.steps)
            logits = model(x, return_logits=True)
            loss, detail = two_head_loss(logits, y, valid, routes, w,
                                         knobs["A"], knobs["B"], args.cross_neg_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable(), 1.0)
            opt.step()
            sched.step()
            if step % args.log_every == 0 or step == start_step + 1:
                with torch.no_grad():
                    p = torch.sigmoid(logits)
                    ink = y > 0.5
                    rec = {"step": step, "loss": round(float(loss.detach()), 4),
                           **detail, **meta,
                           "lr": opt.param_groups[0]["lr"],
                           "trunk_frozen": trunk_frozen,
                           "elapsed_s": round(time.perf_counter() - t0, 1)}
                    for h, nm in ((0, "A"), (1, "B")):
                        pr = p[:, h:h + 1] > 0.3
                        rec[f"batch_cov_{nm}"] = round(float((pr & ink).sum() / ink.sum()), 4) if ink.any() else None
                        rec[f"batch_fp_{nm}"] = round(float((pr & ~ink).sum() / (~ink).sum()), 4) if (~ink).any() else None
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if ds.val and step % args.val_every == 0:
                vc = val_probe(model, ds)
                print(f"step {step} val:", json.dumps(vc), flush=True)
                lf.write(json.dumps({"step": step, "val": vc}) + "\n"); lf.flush()
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    print(f"DONE {args.name} steps={args.steps} wall={time.perf_counter() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
