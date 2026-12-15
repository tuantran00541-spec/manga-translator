"""CTD Engram train rig — three arms, one shared recipe.

Arms (advisor session 6 controls):
  memory  : EngramBlock codebook (glow-invariant key, glowness gate)
  convctl : equal-parameter conv block (capacity control, no table)
  glowaug : no block — glow-augmentation + boundary-loss baseline

ALL arms share: champion init, dataset-v4 sampling (POS 70% / NEG
30%, synth-glow anneal 1.0->0.55, synth-glow weight cap 0.7, real
SFX/glow_real repeats x2.5), glow augmentation (synthetic halo lift,
clean GT — the denoising signal), boundary-weighted BCE (x3 within
2px of the GT boundary), ignore bands (harvest 3px / synth-glow 2px),
freeze schedule (stem+E1 always; trunk 200 steps), LR schedule.
Arms differ ONLY in the block inserted after c425, so memory-vs-
convctl isolates the table and memory-vs-glowaug isolates block+table.

Loss: single-head head_loss (two-heads rig) with balanced knobs
(pos 2.0 / neg 1.5 / far 2.5@4px / Tversky .45/.55 / focal 0.5 /
soft-OHEM 0.8) + boundary weight + memory aux (load-balance 0.01,
commitment 0.01; zero for other arms).

Checkpoints: <out>/<name>_step<N>.pt every --save-every + final.
Verdict checkpoint = FINAL step (mid ckpts diagnostic only).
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
sys.path.insert(0, str(HERE.parent / "ctd-v4-twoheads"))
from model_engram import CTDSegEngram, load_champion_engram  # noqa: E402
from train_precision import (  # noqa: E402
    _PAIR_CACHE_LIMIT, apply_complex_aug, load_any_onnx, load_pair,
    parse_scale_range, random_window, resolve_device)
from train_twoheads import head_loss, ignore_band  # noqa: E402
import head_routing  # noqa: E402

SFX_TYPES = {"sfx", "sfx_shadow", "sfx_hollow"}
KNOBS = {"pos_w": 2.0, "neg_w": 1.5, "far_mult": 2.5, "far_px": 4,
         "tv_alpha": 0.45, "tv_beta": 0.55, "tv_w": 0.5, "dice_w": 0.5,
         "halo_neg_mult": 1.5, "focal_gamma": 0.5, "ohem_frac": 0.8}


def is_synth(e):
    return e.get("group", "").startswith("synth")


def is_synth_glow(e):
    return e["type"] == "glow" and is_synth(e)


def glow_augment(img, msk, rng, p=0.35):
    """Synthetic glow corruption: bright halo around the glyph core,
    GT mask unchanged (denoising pair: corrupted patch -> clean mask)."""
    if not msk.any() or rng.random() >= p:
        return img
    k = rng.choice([9, 13, 17, 21])
    dil = cv2.dilate(msk.astype(np.uint8), np.ones((k, k), np.uint8))
    halo = cv2.GaussianBlur(dil.astype(np.float32),
                            (0, 0), rng.uniform(3.0, 7.0))
    halo = halo / max(halo.max(), 1e-6)
    lift = rng.uniform(50.0, 120.0)
    out = img.astype(np.float32) + halo[..., None] * lift
    out += msk[..., None].astype(np.float32) * lift * 0.25
    return np.clip(out, 0, 255).astype(np.uint8)


def boundary_weighted_loss(logits, y, valid, w, knobs, boundary_mult):
    """head_loss + extra BCE weight near the GT boundary.

    Implemented by folding the boundary band into the sample-weight
    path: head_loss already weights per-pixel via wmap; we emulate
    the boundary emphasis by scaling valid-weighted BCE through a
    second head_loss call on the band? No — direct: replicate the
    wmap construction is fragile. Instead: compute base loss, then
    add a band-only BCE term (weight boundary_mult-1 relative)."""
    base, bce, tv = head_loss(logits, y, valid, w,
                              torch.ones_like(w), knobs)
    if boundary_mult <= 1.0:
        return base, bce, tv
    k = 5
    dil = F.max_pool2d(y, k, stride=1, padding=2)
    ero = 1 - F.max_pool2d(1 - y, k, stride=1, padding=2)
    band = ((dil - ero) > 0).float() * valid
    if band.sum() < 1:
        return base, bce, tv
    bce_map = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    wmap = torch.where(y > 0.5, torch.full_like(y, knobs["pos_w"]),
                       torch.full_like(y, knobs["neg_w"]))
    band_loss = (bce_map * wmap * band).sum() / (wmap * band).sum().clamp(min=1e-6)
    return base + (boundary_mult - 1.0) * 0.25 * band_loss, bce, tv


class TrainSet:
    """POS/NEG pools with synth-glow anneal (two-heads adjustments)."""

    def __init__(self, data_dir: Path, args):
        self.rng = random.Random(1234 + args.seed)
        self.dir = data_dir
        self.args = args
        man = json.loads((data_dir / "dataset.json").read_text())
        self.pools = {"POS": [], "NEG": []}
        self.val = []
        self.ignore_radius = {}
        for e in man["entries"]:
            r = head_routing.route(e)
            rec = {"crop": data_dir / e["crop"], "mask": data_dir / e["mask"],
                   "type": e["type"], "group": e.get("group", ""),
                   "window": bool(e.get("window", False)), "id": e["id"]}
            w = float(e.get("weight", 1.0))
            if e["type"] == "dialogue":
                w *= 1.5
            if e["type"] == "small":
                w *= 4.0 / 3.0
            if e["type"] in SFX_TYPES and is_synth(e):
                w = 1.8
            if e["type"] == "harvest_pos":
                w = 1.0
            if is_synth_glow(e):
                w = min(w, args.synth_glow_cap)
            rec["weight"] = w
            rec["synth_glow"] = is_synth_glow(e)
            if e["type"] == "harvest_pos":
                rad = 3
            elif is_synth_glow(e):
                rad = 2
            else:
                rad = 0
            self.ignore_radius[e["id"]] = rad
            if e.get("split", "train") == "val":
                self.val.append(rec)
                continue
            rep = float(e.get("repeat", 1))
            if (e["type"] in SFX_TYPES and not is_synth(e)) \
                    or e["type"] == "glow_real":
                rep = min(rep * 2.5, 20.0)
            if r["head"] == "A" and not is_synth(e):
                rep *= 2.0
            if e["type"] == "credits":
                rep *= 1.5
            n = int(rep) + (1 if self.rng.random() < rep - int(rep) else 0)
            self.pools["NEG" if r["head"] == "NEG" else "POS"].extend(
                [rec] * max(n, 0))
        for k, p in self.pools.items():
            assert p, f"empty pool {k}"
            print(f"pool {k}: {len(p)} items",
                  dict(Counter(i['type'] for i in p)), flush=True)
        print(f"val: {len(self.val)} items",
              dict(Counter(i['type'] for i in self.val)), flush=True)
        self.pos_synth = [r for r in self.pools["POS"] if r["synth_glow"]]
        self._synth_ids = {id(r) for r in self.pos_synth}
        self.pos_rest = [r for r in self.pools["POS"]
                         if id(r) not in self._synth_ids]
        print(f"POS anneal pools: synth_glow={len(self.pos_synth)} "
              f"rest={len(self.pos_rest)}", flush=True)

    def anneal_mult(self, step, total):
        a = self.args
        if a.anneal_start == a.anneal_end or not self.pos_synth:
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
        if self.pos_synth and self.pos_rest:
            s = len(self.pos_synth) * mult
            p_synth = s / (s + len(self.pos_rest))
        xs, ys, vs, ws = [], [], [], []
        drawn = Counter()
        n_synth = 0
        for _ in range(n):
            if self.rng.random() < a.pos_frac:
                if p_synth is not None and self.rng.random() < p_synth:
                    rec = self.rng.choice(self.pos_synth); n_synth += 1
                elif p_synth is not None:
                    rec = self.rng.choice(self.pos_rest)
                else:
                    rec = self.rng.choice(self.pools["POS"])
                drawn["POS"] += 1
            else:
                rec = self.rng.choice(self.pools["NEG"]); drawn["NEG"] += 1
            img, msk = load_pair(rec["crop"], rec["mask"],
                                 cache_limit=cache_limit)
            if scale_range is not None or photometric_p > 0.0:
                img, msk = apply_complex_aug(
                    img, msk, self.rng, scale_range=scale_range,
                    photometric_p=photometric_p)
            if rec["window"] or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, self.rng)
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
                msk = np.fliplr(msk)
            img = glow_augment(img, msk, self.rng, p=a.glow_aug_p)
            x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                 .transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
            xs.append(torch.from_numpy(x))
            y = torch.from_numpy(np.ascontiguousarray(
                msk[None, None].astype(np.float32)))
            ys.append(y)
            vs.append(ignore_band(y, self.ignore_radius[rec["id"]]))
            ws.append(rec["weight"])
        meta = {"pool_share": {k: round(drawn[k] / n, 3)
                               for k in ("POS", "NEG")},
                "anneal_mult": round(mult, 3),
                "synth_glow_share_pos": round(n_synth / max(drawn["POS"], 1), 3)}
        return (torch.cat(xs), torch.cat(ys), torch.cat(vs),
                torch.tensor(ws, dtype=torch.float32), meta)


@torch.no_grad()
def val_probe(model, ds: TrainSet, n_per_type=8):
    """Per-type coverage/FP @0.3 + glow core/rim. Monitoring only."""
    by_type = {}
    for rec in ds.val:
        by_type.setdefault(rec["type"], []).append(rec)
    model.eval()
    out = {}
    k3 = np.ones((3, 3), np.uint8)
    for typ, recs in sorted(by_type.items()):
        covs, fps, cores, rims = [], [], [], []
        for rec in recs[:n_per_type]:
            img, msk = load_pair(rec["crop"], rec["mask"])
            if rec["window"] or img.shape[:2] != (256, 256):
                img, msk = random_window(img, msk, random.Random(7))
            x = torch.from_numpy((cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                                  .transpose(2, 0, 1)[None] / 255.0).astype(np.float32))
            p = model(x).numpy()[0, 0]
            pr = p > 0.3
            if msk.any():
                covs.append(float((pr & msk).sum() / msk.sum()))
                core = cv2.erode(msk.astype(np.uint8), k3, iterations=2) > 0
                if core.any():
                    cores.append(float((pr & core).sum() / core.sum()))
                rim = (cv2.dilate(msk.astype(np.uint8),
                                  np.ones((11, 11), np.uint8)) > 0) & ~msk
                if rim.any():
                    rims.append(float((pr & rim).sum() / rim.sum()))
            if (~msk).any():
                fps.append(float((pr & ~msk).sum() / (~msk).sum()))
        out[typ] = {"cov": round(float(np.mean(covs)), 4) if covs else None,
                    "fp": round(float(np.mean(fps)), 4) if fps else None,
                    "core_recall": round(float(np.mean(cores)), 4) if cores else None,
                    "rim_fp": round(float(np.mean(rims)), 4) if rims else None,
                    "n": min(len(recs), n_per_type)}
    return out


def self_test(init_path: str = ""):
    """Parity, ablation parity, param match, grad flow (synthetic)."""
    torch.manual_seed(0)
    x = torch.rand(2, 3, 256, 256)
    mem = CTDSegEngram(arm="memory").eval()
    ctl = CTDSegEngram(arm="convctl").eval()
    aug = CTDSegEngram(arm="glowaug").eval()
    # identical trunk/tail weights for the parity comparisons
    mem.load_state_dict(aug.state_dict(), strict=False)
    ctl.load_state_dict(aug.state_dict(), strict=False)
    with torch.no_grad():
        p_mem, p_aug = mem(x), aug(x)
    diff = float((p_mem - p_aug).abs().max())
    assert diff < 1e-6, f"init parity memory-vs-bare diff {diff}"
    print(f"SELF-TEST parity memory@init vs bare trunk: maxdiff={diff:.2e}")
    # ablation parity: randomize value proj, gate_scale=0 -> bare trunk
    with torch.no_grad():
        nn_init = torch.nn.init.normal_(mem.block.value_proj.weight, std=0.5)
        mem.block.gate_scale.fill_(0.0)
        p_off = mem(x)
    diff2 = float((p_off - p_aug).abs().max())
    assert diff2 < 1e-6, f"ablation parity diff {diff2}"
    print(f"SELF-TEST ablation gate=0 vs bare trunk: maxdiff={diff2:.2e}")
    pm, pc = mem.block.table_params(), ctl.block.table_params()
    ratio = abs(pm - pc) / pm
    assert ratio < 0.08, f"param mismatch memory {pm} vs convctl {pc}"
    print(f"SELF-TEST param match: memory tables={pm} convctl={pc} "
          f"ratio={ratio:.3f}")
    print(f"SELF-TEST block totals: memory="
          f"{sum(p.numel() for p in mem.block.parameters())} convctl="
          f"{sum(p.numel() for p in ctl.block.parameters())}")
    # grad flow into codebook (eval mode, mirroring the train rig's
    # frozen-BN setup — aux losses must still fire)
    mem.eval()
    mem.block.gate_scale.fill_(1.0)
    y = (torch.rand(2, 1, 256, 256) > 0.9).float()
    logits = mem(x, return_logits=True)
    loss, _, _ = boundary_weighted_loss(
        logits, y, torch.ones_like(y), torch.ones(2), KNOBS, 3.0)
    lb, cm = mem.block.aux_loss()
    total = loss + 0.01 * lb + 0.01 * cm
    total.backward()
    gv = mem.block.codebook_values.grad
    gk = mem.block.codebook_keys.grad
    assert gv is not None and float(gv.abs().sum()) > 0, "no grad to values"
    assert gk is not None and float(gk.abs().sum()) > 0, "no grad to keys"
    print(f"SELF-TEST grad flow: loss={float(loss):.4f} lb={float(lb):.3f} "
          f"commit={float(cm):.4f} |gv|={float(gv.abs().sum()):.2f} "
          f"|gk|={float(gk.abs().sum()):.2f} diag={mem.block.last_diag}")
    # glow aug sanity
    img = np.full((256, 256, 3), 200, np.uint8)
    msk = np.zeros((256, 256), bool); msk[100:120, 60:180] = True
    img[msk] = 30
    out = glow_augment(img, msk, random.Random(1), p=1.0)
    assert out.shape == img.shape and out[95, 120].mean() > img[95, 120].mean()
    print("SELF-TEST glow_augment halo lift ok")
    if init_path:
        m2 = CTDSegEngram(arm="memory").eval()
        rep = load_champion_engram(m2, init_path)
        from model import CTDSeg
        ref = CTDSeg(d4res=True, e1_gate=False).eval()
        load_any_onnx(ref, init_path)
        with torch.no_grad():
            d = float((m2(x) - ref(x)).abs().max())
        assert d < 1e-5, f"champion parity diff {d}"
        print(f"SELF-TEST champion parity: {rep} maxdiff={d:.2e}")
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--arm", default="memory",
                    choices=["memory", "convctl", "glowaug"])
    ap.add_argument("--init", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--trunk-freeze-steps", type=int, default=200)
    ap.add_argument("--trunk-lr-mult", type=float, default=0.5)
    ap.add_argument("--block-lr-mult", type=float, default=3.0)
    ap.add_argument("--pos-frac", type=float, default=0.70)
    ap.add_argument("--anneal-start", type=float, default=1.0)
    ap.add_argument("--anneal-end", type=float, default=0.55)
    ap.add_argument("--anneal-end-frac", type=float, default=0.6)
    ap.add_argument("--synth-glow-cap", type=float, default=0.7)
    ap.add_argument("--glow-aug-p", type=float, default=0.35)
    ap.add_argument("--boundary-mult", type=float, default=3.0)
    ap.add_argument("--lb-w", type=float, default=0.002,
                    help="load-balance weight (lb=K*sum(p_bar^2) is ~445 "
                         "at init; 0.002 keeps it ~0.9 vs task loss ~1.7)")
    ap.add_argument("--commit-w", type=float, default=0.01)
    ap.add_argument("--scale-jitter", default="0.75,1.20")
    ap.add_argument("--photometric-p", type=float, default=0.35)
    ap.add_argument("--cache-mb", type=int, default=256)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", default="")
    ap.add_argument("--no-init-val", action="store_true",
                    help="skip the val probe at init (smoke speed)")
    args = ap.parse_args()
    if args.self_test:
        self_test(args.init)
        return
    if not (args.name and args.init and args.data and args.out):
        raise SystemExit("--name, --init, --data, and --out are required")
    scale_range = parse_scale_range(args.scale_jitter)
    cache_limit = max(0, int(args.cache_mb)) * 1024 * 1024

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = resolve_device(args.device)
    use_amp = bool(args.amp and dev.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = CTDSegEngram(arm=args.arm)
    init_report = load_champion_engram(model, args.init)
    print("init:", json.dumps(init_report), "arm:", args.arm,
          "device:", dev, flush=True)
    model.to(dev)
    groups = model.param_groups()
    for p in groups["frozen_shallow"]:
        p.requires_grad = False
    trunk_frozen = args.trunk_freeze_steps > 0
    if trunk_frozen:
        for p in groups["trunk"]:
            p.requires_grad = False
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable now {n_train}/{n_total}; trunk frozen "
          f"{args.trunk_freeze_steps} steps", flush=True)
    model.eval()  # BN stats frozen, as the old rigs

    opt = torch.optim.AdamW([
        {"params": groups["block"], "lr": args.lr * args.block_lr_mult},
        {"params": groups["tail"], "lr": args.lr},
        {"params": groups["trunk"], "lr": args.lr * args.trunk_lr_mult},
        {"params": groups["frozen_shallow"], "lr": args.lr * 0.1},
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
        print(f"resumed {args.resume} at step {start_step}", flush=True)

    ds = TrainSet(Path(args.data), args)
    cfg = {"train_args": vars(args), "knobs": KNOBS,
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
              "variant": args.name, "arm": args.arm, "seed": args.seed,
              "step": step, "config": model.config_dict(),
              "train_config": cfg}
        torch.save(ck, out / f"{args.name}_step{step}.pt")
        torch.save(ck, out / "checkpoint_latest.pt")
        print("saved", out / f"{args.name}_step{step}.pt", flush=True)

    with open(log_path, "a" if start_step else "w") as lf:
        lf.write(json.dumps({"event": "start", "config": cfg,
                             "start_step": start_step}) + "\n"); lf.flush()
        if ds.val and dev.type == "cpu" and not args.no_init_val:
            v0 = val_probe(model, ds)
            print("val@init:", json.dumps(v0), flush=True)
            lf.write(json.dumps({"step": start_step, "val": v0}) + "\n"); lf.flush()
        for step in range(start_step + 1, args.steps + 1):
            if trunk_frozen and step > args.trunk_freeze_steps:
                for p in groups["trunk"]:
                    p.requires_grad = True
                trunk_frozen = False
                print(f"step {step}: trunk unfrozen", flush=True)
                lf.write(json.dumps({"step": step,
                                     "event": "trunk_unfreeze"}) + "\n")
                lf.flush()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            last_logits = last_y = last_meta = None
            last_aux = (0.0, 0.0)
            for _ in range(args.grad_accum):
                x, y, valid, w, meta = ds.batch(
                    args.batch, step, args.steps, cache_limit=cache_limit,
                    scale_range=scale_range,
                    photometric_p=args.photometric_p)
                x, y, valid, w = x.to(dev), y.to(dev), valid.to(dev), w.to(dev)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x, return_logits=True)
                    loss, bce, tv = boundary_weighted_loss(
                        logits, y, valid, w, KNOBS, args.boundary_mult)
                    if model.block is not None:
                        lb, cm = model.block.aux_loss()
                        loss = loss + args.lb_w * lb + args.commit_w * cm
                        last_aux = (float(lb.detach()), float(cm.detach()))
                    scaled = loss / args.grad_accum
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                loss_acc += float(loss.detach()) / args.grad_accum
                last_logits, last_y, last_meta = logits, y, meta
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
                    pr = p > 0.3
                    rec = {"step": step, "loss": round(loss_acc, 4),
                           "lb": round(last_aux[0], 4),
                           "commit": round(last_aux[1], 4),
                           **last_meta,
                           "lr_block": opt.param_groups[0]["lr"],
                           "lr_tail": opt.param_groups[1]["lr"],
                           "trunk_frozen": trunk_frozen,
                           "batch_cov": round(float((pr & ink).sum() / ink.sum()), 4) if ink.any() else None,
                           "batch_fp": round(float((pr & ~ink).sum() / (~ink).sum()), 4) if (~ink).any() else None,
                           "elapsed_s": round(time.perf_counter() - t0, 1)}
                    if model.block is not None:
                        rec["block_diag"] = model.block.last_diag
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if ds.val and step % args.val_every == 0:
                vc = val_probe(model, ds)
                print(f"step {step} val:", json.dumps(vc), flush=True)
                lf.write(json.dumps({"step": step, "val": vc}) + "\n"); lf.flush()
            if step % args.save_every == 0 or step == args.steps:
                save(step)
    print(f"DONE {args.name} arm={args.arm} steps={args.steps} "
          f"wall={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
