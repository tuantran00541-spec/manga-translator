#!/usr/bin/env python3
"""LaMa-D6 glow probe: short fine-tune of the LaMa WINNER on D6 exact-alpha
glow pairs (leg D6, Worker D). Copies only -- never deploys.

Start state = production winner exactly as exported (ORIG manga weights
+ alpha1.25 vs ft1000 base, winner ckpt step4500, B-combo channel x2
hooks ON), reproduced with export_winner.py's construction and parity-
gated on s40 (stack_ref 25.58, winner 24.33) before any training step.

Data (d6-lama-glow-v1.zip, from d6-v2): per sample I = img (webp
lossless composite), B = plate (clean target), alpha core/halo PNGs.
Effective alpha a = ac + (1-ac)*ah. Unlike the Agnes rig (input built
from GT with the hole zeroed), the input here is the REAL I masked by
the train mask, so under-coverage masks leave genuine halo ink in the
collar -- the exact failure DM10G patches at inference.

Mask variants per draw:
  full   (0.40): dilate(a>0.02, r in 0..6)
  dm10g  (0.25): dilate(a>0.02, 10)          -- eval geometry
  partial(0.35): dilate(ac>0.5, r in 0..2)   -- halo ink stays visible

Loss = compute_loss (hole/valid/wavelet/edge, hole_focus, w_fft=0)
  + w_res * residual-in-mask: ink-weighted L1 |out-B| inside
    dilate(mask,16), ink weight = clip(max_c|I-B|*4, 0, 1)
  + counterfactual consistency (full/dm10g draws, p=0.6): second
    forward under the partial (core-only) mask; L1(out_cf, sg(out))
    over dilate(a>0.02, 6) + residual loss on out_cf. Teaches: the
    clean must not depend on the halo being inside the mask.

Sampling weights: glow 0.70, screentone 0.12, flat 0.10, sfx 0.08
(replay strata guard the screentone/flat gates; all D6 exact-alpha).

Val (D6 val split, exact GT): hole MAE over a>0.02, ink-residual ratio
|out-B|/|I-B| on ink pixels, ghost |tcorr| -- before / every 500 / after,
under DM10G-geometry masks (dilate(a>0.02, 10)).

Trainable: bottleneck+decoder (17/20-22 + >=23 at 0.3x lr), AdamW
lr 2e-5 -> 5e-6 cosine, warmup 50, grad_accum 2, batch 1 @ 512.
2 seeds = probe (declared; gate reads seed-mean paired deltas).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT_DIR = os.path.join(os.path.dirname(HERE), "lama-github-train")
sys.path.insert(0, GT_DIR)

EXPECTED_STACK_S40 = 25.58
EXPECTED_WINNER_S40 = 24.33
STRATUM_W = {"glow": 0.70, "screentone": 0.12, "flat_dialogue": 0.10,
             "sfx_nonglow": 0.08}


def log(*a):
    print(f"[lama-d6 {time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------
# Winner start state (export_winner.py construction, verbatim formula)
# --------------------------------------------------------------------------
def build_winner(args):
    import torch
    from train_lama import build_manga_torch
    from export_winner import (bcombo_map, load_bgr, load_gray, load_sd,
                               max_diff, painted_from_raw, prep_canvas,
                               canvas_tensors, set_bcombo_hook, synth_mae)
    torch.set_num_threads(args.threads)
    model = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    model.eval()
    msd0 = model.state_dict()
    model_keys = set(msd0)
    base_sd, base_step = load_sd(args.base_ckpt)
    BASE, ORIG = {}, {}
    for k, t in base_sd.items():
        if k not in model_keys or "num_batches_tracked" in k:
            continue
        if max_diff(t, msd0[k]) > 0:
            BASE[k] = t.detach().clone().float()
            ORIG[k] = msd0[k].detach().clone().float()
    del base_sd

    def base_of(k):
        return BASE.get(k, ORIG[k])

    ck_sd, ck_step = load_sd(args.ckpt)
    CK = {}
    for k, t in ck_sd.items():
        if k not in model_keys or "num_batches_tracked" in k:
            continue
        ref = BASE.get(k, msd0[k])
        if k in BASE or max_diff(t, ref) > 0:
            CK[k] = t.detach().clone().float()
            if k not in ORIG:
                ORIG[k] = msd0[k].detach().clone().float()
    del ck_sd
    tensors = sorted(set(BASE) | set(CK))
    for k in tensors:
        CK.setdefault(k, base_of(k))

    def set_weights(fn):
        msd = model.state_dict()
        with torch.no_grad():
            for k in tensors:
                msd[k].copy_(fn(k))

    cases = os.path.join(GT_DIR, "eval_cases")
    bgr = load_bgr(os.path.join(cases, "synth", "screentone_s40.png"))
    mask = load_gray(os.path.join(cases, "synth", "screentone_s40_mask_tight.png"))
    gt = load_bgr(os.path.join(cases, "synth", "screentone.png"))
    canvas, mcanvas, geom = prep_canvas(bgr, mask)
    img_np, mm_np = canvas_tensors(canvas, mcanvas)
    img_t, mm_t = torch.from_numpy(img_np), torch.from_numpy(mm_np)
    x_t = torch.cat([img_t * (1.0 - mm_t), mm_t], dim=1)
    bmap = bcombo_map(os.path.join(cases, "bcombo_selectivity.csv"))
    handles = []

    def run_raw():
        with torch.inference_mode():
            return model(x_t).numpy()

    set_weights(lambda k: ORIG[k] + 1.25 * (base_of(k) - ORIG[k]))
    set_bcombo_hook(model, bmap, True, handles)
    stack_mae = synth_mae(painted_from_raw(run_raw(), geom), gt, mask)
    log(f"stack_ref s40={stack_mae} (expect {EXPECTED_STACK_S40})")
    assert abs(stack_mae - EXPECTED_STACK_S40) <= 0.15, "winner start-state parity FAIL (stack_ref)"
    set_weights(lambda k: base_of(k) + 1.25 * (CK[k] - base_of(k)))
    win_mae = synth_mae(painted_from_raw(run_raw(), geom), gt, mask)
    log(f"winner s40={win_mae} (expect {EXPECTED_WINNER_S40})")
    assert abs(win_mae - EXPECTED_WINNER_S40) <= 0.15, "winner start-state parity FAIL (winner)"
    info = {"base_step": base_step, "ckpt_step": ck_step,
            "stack_ref_s40": stack_mae, "winner_s40": win_mae,
            "union_tensors": len(tensors)}
    return model, bmap, handles, info


# --------------------------------------------------------------------------
# D6 pairs
# --------------------------------------------------------------------------
class D6Pairs:
    def __init__(self, data_dir, cache_mb=512):
        self.root = data_dir
        man = None
        for dp, _d, fs in os.walk(data_dir):
            if "manifest.jsonl" in fs:
                man = os.path.join(dp, "manifest.jsonl")
                break
        assert man, f"manifest.jsonl not found under {data_dir}"
        self.base = os.path.dirname(man)
        rows = [json.loads(l) for l in open(man) if l.strip()]
        self.train = [r for r in rows if r.get("split", "train") == "train"]
        self.val = [r for r in rows if r.get("split") == "val"]
        self.by_stratum = {}
        for r in self.train:
            self.by_stratum.setdefault(r["stratum"], []).append(r)
        strata = [s for s in STRATUM_W if s in self.by_stratum]
        w = np.array([STRATUM_W[s] for s in strata], dtype=np.float64)
        self.strata, self.strata_p = strata, w / w.sum()
        self.cache_limit = max(0, int(cache_mb)) * 1024 * 1024
        self._cache, self._cache_bytes = {}, 0
        log(f"d6 pairs train={len(self.train)} val={len(self.val)} "
            f"strata={ {s: len(v) for s, v in self.by_stratum.items()} }")

    def _load(self, row):
        from PIL import Image
        key = row["id"]
        if key in self._cache:
            v = self._cache.pop(key)
            self._cache[key] = v
            return v
        s, i = row["split"], row["id"]
        I = np.asarray(Image.open(os.path.join(self.base, s, "img", i + ".webp")).convert("RGB"),
                       dtype=np.float32) / 255.0
        B = np.asarray(Image.open(os.path.join(self.base, s, "plate", i + ".jpg")).convert("RGB"),
                       dtype=np.float32) / 255.0
        ac = np.asarray(Image.open(os.path.join(self.base, s, "alpha", i + "_core.png")).convert("L"),
                        dtype=np.float32) / 255.0
        ah = np.asarray(Image.open(os.path.join(self.base, s, "alpha", i + "_halo.png")).convert("L"),
                        dtype=np.float32) / 255.0
        v = (I, B, ac, ah)
        if self.cache_limit > 0:
            sz = sum(x.nbytes for x in v)
            while self._cache and self._cache_bytes + sz > self.cache_limit:
                og = self._cache.pop(next(iter(self._cache)))
                self._cache_bytes -= sum(x.nbytes for x in og)
            if sz <= self.cache_limit:
                self._cache[key] = v
                self._cache_bytes += sz
        return v

    @staticmethod
    def _dilate(m, it):
        from train_lama import RealPairs
        return RealPairs._dilate(m, it)

    def _canvas(self, row, rng, size=512):
        from PIL import Image
        I, B, ac, ah = self._load(row)
        s = float(rng.uniform(1.0, 1.6))
        h, w = ac.shape
        nh, nw = max(8, int(round(h * s))), max(8, int(round(w * s)))
        if (nh, nw) != (h, w):
            I = np.asarray(Image.fromarray((I * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                           dtype=np.float32) / 255.0
            B = np.asarray(Image.fromarray((B * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                           dtype=np.float32) / 255.0
            ac = np.asarray(Image.fromarray((ac * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                            dtype=np.float32) / 255.0
            ah = np.asarray(Image.fromarray((ah * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                            dtype=np.float32) / 255.0
        ph, pw = size - nh, size - nw
        if ph < 0 or pw < 0:  # center-crop oversize (s>1.6 never; guard anyway)
            y0, x0 = max(0, -ph // 2), max(0, -pw // 2)
            I, B = I[y0:y0 + size, x0:x0 + size], B[y0:y0 + size, x0:x0 + size]
            ac, ah = ac[y0:y0 + size, x0:x0 + size], ah[y0:y0 + size, x0:x0 + size]
            ph, pw = 0, 0
        top = int(rng.integers(0, ph + 1)) if ph else 0
        left = int(rng.integers(0, pw + 1)) if pw else 0
        I = np.pad(I, ((top, ph - top), (left, pw - left), (0, 0)), mode="edge")
        B = np.pad(B, ((top, ph - top), (left, pw - left), (0, 0)), mode="edge")
        ac = np.pad(ac, ((top, ph - top), (left, pw - left)), mode="constant")
        ah = np.pad(ah, ((top, ph - top), (left, pw - left)), mode="constant")
        if rng.random() < 0.5:
            I, B, ac, ah = I[:, ::-1].copy(), B[:, ::-1].copy(), ac[:, ::-1].copy(), ah[:, ::-1].copy()
        a = ac + (1.0 - ac) * ah
        full = (a > 0.02).astype(np.float32)
        core = (ac > 0.5).astype(np.float32)
        return I, B, a, full, core

    def sample(self, step, seed):
        rng = np.random.default_rng(seed * 7919 + step * 31 + 7)
        stratum = self.strata[int(rng.choice(len(self.strata), p=self.strata_p))]
        pool = self.by_stratum[stratum]
        row = pool[int(rng.integers(0, len(pool)))]
        I, B, a, full, core = self._canvas(row, rng)
        u = rng.random()
        if u < 0.40:
            mask, variant = self._dilate(full, int(rng.integers(0, 7))), "full"
        elif u < 0.65:
            mask, variant = self._dilate(full, 10), "dm10g"
        else:
            mask, variant = self._dilate(core, int(rng.integers(0, 3))), "partial"
        if mask.sum() < 50:  # degenerate draw: fall back to full
            mask, variant = self._dilate(full, 4), "full_fb"
        return {"stratum": stratum, "variant": variant, "id": row["id"],
                "I": np.ascontiguousarray(I), "B": np.ascontiguousarray(B),
                "mask": np.ascontiguousarray(mask), "full": full, "core": core}

    def val_sample(self, idx):
        row = self.val[idx % len(self.val)]
        rng = np.random.default_rng(4242 + idx)
        I, B, a, full, core = self._canvas(row, rng)
        mask = self._dilate(full, 10)
        return row, np.ascontiguousarray(I), np.ascontiguousarray(B), mask, full


# --------------------------------------------------------------------------
# Loss pieces
# --------------------------------------------------------------------------
def _t(arr, device):
    import torch
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device)


def residual_loss(out, B_t, I_t, mask_t):
    """Ink-weighted L1 |out-B| in dilate(mask,16): penalizes residual ink
    exactly where the original ink evidence lives (mask union halo)."""
    import torch.nn.functional as F
    band = F.max_pool2d(mask_t, kernel_size=33, stride=1, padding=16)
    ink_w = ((I_t - B_t).abs().amax(dim=1, keepdim=True) * 4.0).clamp(0, 1) * band
    diff = (out - B_t).abs().mean(dim=1, keepdim=True)
    return (diff * ink_w).sum() / ink_w.sum().clamp(min=1.0)


def run_val(model, d6, tag, limit=48, device=None):
    import torch
    from train_lama import ghost_tcorr
    maes, ratios, tcs = [], [], []
    n = min(limit, len(d6.val))
    with torch.no_grad():
        for i in range(n):
            row, I, B, mask, full = d6.val_sample(i)
            x = torch.cat([_t(I.transpose(2, 0, 1)[None], device) * (1.0 - _t(mask[None, None], device)),
                           _t(mask[None, None], device)], dim=1)
            out = model(x)[0].cpu().numpy().transpose(1, 2, 0)
            out255 = np.clip(out, 0, 1) * 255.0
            B255, I255 = B * 255.0, I * 255.0
            hole = full > 0.5
            if hole.any():
                maes.append(float(np.abs(out255 - B255)[hole].mean()))
            ink = hole & (np.abs(I255 - B255).max(axis=2) > 40)
            if ink.sum() >= 30:
                r = np.abs(out255 - B255)[ink].mean(axis=1) / np.maximum(
                    np.abs(I255 - B255)[ink].mean(axis=1), 1.0)
                ratios.append(float(np.clip(r, 0, 2).mean()))
            tc = ghost_tcorr(out255, B255, mask)
            if tc is not None:
                tcs.append(tc)
    res = {"tag": tag, "n": n,
           "hole_mae_mean": round(float(np.mean(maes)), 3) if maes else None,
           "ink_resid_ratio_mean": round(float(np.mean(ratios)), 4) if ratios else None,
           "tcorr_median": round(float(np.median(tcs)), 4) if tcs else None,
           "tcorr_gt_0.05": int(sum(1 for t in tcs if t > 0.05)), "tcorr_n": len(tcs)}
    log(f"[val:{tag}] mae={res['hole_mae_mean']} ink_ratio={res['ink_resid_ratio_mean']} "
        f"tcorr_med={res['tcorr_median']} ghost>0.05={res['tcorr_gt_0.05']}/{len(tcs)}")
    return res


def train(args):
    import torch
    import torch.nn.functional as F
    from train_lama import compute_loss, lr_at_leg, target_params
    torch.manual_seed(args.seed)
    model, bmap, handles, winfo = build_winner(args)
    bot, dec = target_params(model, "bottleneck+decoder")
    tgt = bot + dec
    for p in model.parameters():
        p.requires_grad = False
    for _, p in tgt:
        p.requires_grad = True
    n_tgt = sum(p.numel() for _, p in tgt)
    log(f"trainable={n_tgt} bot={len(bot)} dec={len(dec)}")
    model.eval()  # BN frozen; B-combo hooks stay ON (winner function)
    dev = torch.device("cpu")
    groups = [{"params": [p for _, p in bot], "lr": args.lr, "lr_scale": 1.0},
              {"params": [p for _, p in dec], "lr": args.lr * 0.3, "lr_scale": 0.3}]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    d6 = D6Pairs(args.data_dir)
    os.makedirs(args.out, exist_ok=True)
    history = {"winner": winfo, "val": []}
    history["val"].append(run_val(model, d6, "before", device=dev))
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    mf = open(metrics_path, "w")
    trainable = [p for g in opt.param_groups for p in g["params"]]
    for step in range(args.steps):
        lr = lr_at_leg(step, args.steps, args.lr, args.lr_min, args.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_scale"]
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        acc = {"total": 0.0, "hole": 0.0, "residual": 0.0, "cf": 0.0}
        last = {}
        for mb in range(args.grad_accum):
            draw = step * args.grad_accum + mb
            smp = d6.sample(draw, args.seed)
            I_t = _t(smp["I"].transpose(2, 0, 1)[None], dev)
            B_t = _t(smp["B"].transpose(2, 0, 1)[None], dev)
            m_t = _t(smp["mask"][None, None], dev)
            x = torch.cat([I_t * (1.0 - m_t), m_t], dim=1)
            out = model(x)
            base, comps = compute_loss(out, B_t, m_t, 0.0, hole_focus=True)
            l_res = residual_loss(out, B_t, I_t, m_t)
            loss = base + args.w_res * l_res
            l_cf_val = 0.0
            rng_cf = np.random.default_rng(args.seed * 104729 + draw)
            if smp["variant"] in ("full", "dm10g", "full_fb") and rng_cf.random() < 0.6:
                m_cf_np = D6Pairs._dilate(smp["core"], 2)
                m_cf = _t(m_cf_np[None, None], dev)
                x_cf = torch.cat([I_t * (1.0 - m_cf), m_cf], dim=1)
                out_cf = model(x_cf)
                region = _t(D6Pairs._dilate(smp["full"], 6)[None, None], dev)
                l_cf = ((out_cf - out.detach()).abs().mean(dim=1, keepdim=True) * region).sum() \
                    / region.sum().clamp(min=1.0)
                l_res_cf = residual_loss(out_cf, B_t, I_t, m_cf)
                loss = loss + args.w_cf * (l_cf + l_res_cf)
                l_cf_val = float(l_cf)
            (loss / args.grad_accum).backward()
            acc["total"] += float(loss) / args.grad_accum
            acc["hole"] += comps["hole"] / args.grad_accum
            acc["residual"] += float(l_res) / args.grad_accum
            acc["cf"] += l_cf_val / args.grad_accum
            last = smp
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        rec = {"step": step, "lr": lr, "stratum": last["stratum"],
               "variant": last["variant"], "id": last["id"],
               "time_s": round(time.perf_counter() - t0, 3),
               **{k: round(v, 6) for k, v in acc.items()}}
        mf.write(json.dumps(rec) + "\n")
        mf.flush()
        if step % 50 == 0 or step == args.steps - 1:
            log(f"step {step} total={acc['total']:.5f} hole={acc['hole']:.5f} "
                f"res={acc['residual']:.5f} cf={acc['cf']:.5f} lr={lr:.2e} "
                f"{last['stratum']}/{last['variant']}")
        if (step + 1) % 500 == 0 and step + 1 < args.steps:
            history["val"].append(run_val(model, d6, f"step{step + 1}", device=dev))
        if (step + 1) % 250 == 0 and step + 1 < args.steps:
            _ck = os.path.join(args.out, "checkpoint_latest.pt")
            torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "step": step + 1, "seed": args.seed,
                        "config": {"lr": args.lr, "lr_min": args.lr_min,
                                   "w_res": args.w_res, "w_cf": args.w_cf,
                                   "grad_accum": args.grad_accum, "winner": winfo,
                                   "partial": True},
                        "history": history}, _ck + ".tmp")
            os.replace(_ck + ".tmp", _ck)
            log(f"periodic checkpoint at step {step + 1}")
    history["val"].append(run_val(model, d6, "after", device=dev))
    ckpt = os.path.join(args.out, "checkpoint_latest.pt")
    tmp = ckpt + ".tmp"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "step": args.steps, "seed": args.seed,
                "config": {"lr": args.lr, "lr_min": args.lr_min,
                           "w_res": args.w_res, "w_cf": args.w_cf,
                           "grad_accum": args.grad_accum, "winner": winfo},
                "history": history}, tmp)
    os.replace(tmp, ckpt)
    json.dump(history, open(os.path.join(args.out, "history.json"), "w"), indent=1)
    log(f"saved {ckpt} ({os.path.getsize(ckpt)/1e6:.0f} MB)")
    mf.close()
    return 0


def self_test():
    rng = np.random.default_rng(0)
    ac = (rng.random((320, 320)) > 0.8).astype(np.float32)
    ah = (rng.random((320, 320)) > 0.7).astype(np.float32) * 0.5
    a = ac + (1 - ac) * ah
    assert a.max() <= 1.0 and a.min() >= 0.0
    m = D6Pairs._dilate((a > 0.02).astype(np.float32), 3)
    assert m.shape == a.shape and m.sum() >= (a > 0.02).sum()
    log("self-test PASS (alpha composite + dilate)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx")
    ap.add_argument("--mapping", default=os.path.join(GT_DIR, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo")
    ap.add_argument("--base-ckpt", default="", help="ft1000 checkpoint_latest.pt")
    ap.add_argument("--ckpt", default="", help="winner checkpoint_step4500.pt")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-min", type=float, default=5e-6)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--w-res", type=float, default=2.0)
    ap.add_argument("--w-cf", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="lama-d6-out")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not (args.base_ckpt and args.ckpt and args.data_dir):
        ap.error("--base-ckpt, --ckpt, --data-dir required for training")
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
