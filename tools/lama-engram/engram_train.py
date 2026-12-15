#!/usr/bin/env python3
"""Engram-transfer Phase 2b: train clean-key memory (or equal-param control)
on frozen LaMa winner weights (step4500 alpha1.25 + B-combo).

Only memory/control parameters train; base is frozen, so gate=0 ablation
reproduces the winner bit-exactly in torch. Training masks use the B*
mask geometry from Phase 2a (--mask-mode uniform --mask-k K, or
--mask-mode glow for DG geometry). Embedded eval per checkpoint:
off / on / shuffled(memory only) on s40/s80/gradient/busy + LO09 +
Wudang-5 + real-val, at both raw masks and B* masks. Best checkpoint
(lowest s40_B* + 10*LO09_B*) exported to opset18 ONNX with parity check.
"""
import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "lama-github-train"))


def log(*a):
    print(*a, flush=True)


def dilate_np(mask, k):
    if k == 0:
        return mask
    import cv2
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return cv2.dilate(mask, kern, iterations=1)


def glow_dilate_np(img, mask):
    """DG geometry on a training sample: base 3 + glow-boost 10."""
    import cv2
    out = dilate_np(mask, 3)
    lum = (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1]
           + 0.114 * img[:, :, 0]) * 255.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0.5).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        comp = (lab == i).astype(np.uint8)
        ring1 = (cv2.dilate(comp, np.ones((9, 9), np.uint8)) > 0) & (comp == 0)
        far = (cv2.dilate(comp, np.ones((33, 33), np.uint8)) > 0) & \
            ~(cv2.dilate(comp, np.ones((17, 17), np.uint8)) > 0)
        if ring1.sum() < 30 or far.sum() < 30:
            continue
        excess = float(np.percentile(lum[ring1], 90) - np.median(lum[far]))
        dev_frac = float((np.abs(lum[ring1] - np.median(lum[far])) > 40).mean())
        if excess > 40.0 or dev_frac > 0.30:
            out = np.maximum(out, dilate_np(comp.astype(np.float32), 10))
    return out


def apply_mask_geometry(img, mask, mode, k):
    if mode == "uniform":
        return dilate_np(mask, k)
    if mode == "glow":
        return glow_dilate_np(img, mask)
    return mask


def build_winner(args):
    import torch
    import train_lama as tl
    import eval_gate as eg
    import export_winner as ew
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(max(1, min(args.threads, 4)))
    except RuntimeError:
        pass
    torch.manual_seed(args.seed)
    model = tl.build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    model.eval()
    msd0 = model.state_dict()
    model_keys = set(msd0)
    base_sd, base_step = ew.load_sd(args.base_ckpt)
    BASE, ORIG = {}, {}
    for kk, t in base_sd.items():
        if kk not in model_keys or "num_batches_tracked" in kk:
            continue
        if ew.max_diff(t, msd0[kk]) > 0:
            BASE[kk] = t.detach().clone().float()
            ORIG[kk] = msd0[kk].detach().clone().float()
    del base_sd
    gc.collect()

    def base_of(kk):
        return BASE.get(kk, ORIG[kk])

    ck_sd, ck_step = ew.load_sd(args.ckpt)
    tensors = []
    for kk, t in ck_sd.items():
        if kk in BASE and ew.max_diff(t, BASE[kk]) > 0:
            tensors.append(kk)
    log(f"winner bake: base_step={base_step} ckpt_step={ck_step} "
        f"tensors={len(tensors)} alpha={args.alpha}")
    with torch.no_grad():
        msd = model.state_dict()
        for kk in tensors:
            msd[kk].copy_(base_of(kk) + args.alpha * (ck_sd[kk].float()
                                                      - base_of(kk)))
    del ck_sd
    gc.collect()
    bmap = eg.bcombo_map(os.path.join(
        os.path.dirname(args.mapping), "eval_cases", "bcombo_selectivity.csv"))
    return model, bmap


def set_bcombo_hook(model, bmap, on, handles):
    for h in handles:
        h.remove()
    handles.clear()
    if not on:
        return
    for ffc, chans in bmap.items():
        mod = model.get_submodule(ffc)

        def mk(chans=chans):
            def h(mod, inp, out):
                xl, xg = out
                xg2 = xg.clone()
                xg2[:, chans] *= 2.0
                return (xl, xg2)
            return h
        handles.append(mod.register_forward_hook(mk()))


def suite(model, synth, lo09, wudang, mask_mode, mask_k, tag):
    """eval_gate suite with optional B* mask geometry applied to inputs.

    Scoring masks stay ORIGINAL (paired); input masks get B* geometry.
    """
    import eval_gate as eg
    res = {}
    for cid, (bgr, mask, gt) in synth.items():
        m_in = apply_mask_geometry(
            bgr.astype(np.float32) / 255.0,
            (mask > 127).astype(np.float32), mask_mode, mask_k)
        out, ms = eg.run_torch(model, bgr, (m_in * 255).astype(np.uint8))
        s = eg.synth_scores(out, gt, mask)
        s["ms"] = round(ms)
        res[cid] = s
    lo_bgr, lo_mask, lo_core = lo09
    m_in = apply_mask_geometry(
        lo_bgr.astype(np.float32) / 255.0,
        (lo_mask > 127).astype(np.float32), mask_mode, mask_k)
    out, ms = eg.run_torch(model, lo_bgr, (m_in * 255).astype(np.uint8))
    m = eg.ghost_metrics(out, lo_bgr, lo_mask, lo_core)
    m["ms"] = round(ms)
    res["LO09"] = m
    for pid, (orig, mask, stack) in wudang.items():
        m_in = apply_mask_geometry(
            orig.astype(np.float32) / 255.0,
            (mask > 127).astype(np.float32), mask_mode, mask_k)
        out, ms = eg.run_torch(model, orig, (m_in * 255).astype(np.uint8))
        core = (eg._erode((mask > 127).astype(np.float32), 2) * 255).astype(
            np.uint8)
        mm = eg.ghost_metrics(out, orig, mask, core)
        mm["mae_vs_stack"] = round(eg.synth_mae(out, stack, mask), 2)
        mm["ms"] = round(ms)
        res[pid] = mm
    log(f"[suite:{tag}] s40={res['screentone_s40']['mae']} "
        f"s80={res['screentone_s80']['mae']} "
        f"LO09|t|={res['LO09']['abs_template_corr']}")
    return res


def eval_arms(model, mem, synth, lo09, wudang, args, tag):
    arms = {}
    for geom_name, (mm, mk) in (("raw", ("none", 0)),
                                ("bstar", (args.mask_mode, args.mask_k))):
        mem.enabled = False
        arms[f"{geom_name}_off"] = suite(model, synth, lo09, wudang, mm, mk,
                                         f"{tag}-{geom_name}-off")
        mem.enabled = True
        if hasattr(mem, "set_shuffled"):
            mem.set_shuffled(False)
        arms[f"{geom_name}_on"] = suite(model, synth, lo09, wudang, mm, mk,
                                        f"{tag}-{geom_name}-on")
        if hasattr(mem, "set_shuffled"):
            mem.set_shuffled(True)
            arms[f"{geom_name}_shuffled"] = suite(
                model, synth, lo09, wudang, mm, mk,
                f"{tag}-{geom_name}-shuffled")
            mem.set_shuffled(False)
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["memory", "control"], required=True)
    ap.add_argument("--mode", choices=["smoke", "train"], default="train")
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx")
    ap.add_argument("--mapping", default=os.path.join(
        HERE, "..", "lama-github-train", "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo")
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--alpha", type=float, default=1.25)
    ap.add_argument("--data-dir", default="lama-dataset")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-min", type=float, default=5e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--real-frac", type=float, default=0.65)
    ap.add_argument("--mask-mode", choices=["uniform", "glow", "none"],
                    default="uniform")
    ap.add_argument("--mask-k", type=int, default=10)
    ap.add_argument("--checkpoint-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "smoke":
        args.steps = 6
        args.checkpoint_every = 3

    import torch
    import train_lama as tl
    import eval_gate as eg
    import engram_model as em

    os.makedirs(args.out, exist_ok=True)
    gen, bmap = build_winner(args)
    mem, ctl, hidden = em.matched_control()
    module = mem if args.variant == "memory" else ctl
    log(f"params: memory={em.count_params(mem)} control={em.count_params(ctl)} "
        f"(hidden={hidden}) variant={args.variant}")
    if args.variant == "memory":
        del ctl
    else:
        del mem
    gc.collect()
    model = em.EngramLaMa(gen, module)
    for p in model.parameters():
        p.requires_grad = False
    for p in module.parameters():
        p.requires_grad = True
    model.eval()
    handles = []
    set_bcombo_hook(model, bmap, True, handles)

    cases_dir = os.path.join(HERE, "..", "lama-github-train", "eval_cases")
    synth, lo09, wudang = eg.load_cases(cases_dir)

    # Identity-at-init check: memory on == off (zero-init r_proj/Wloc).
    module.enabled = True
    with torch.no_grad():
        x = torch.rand(1, 4, 256, 256)
        x[:, 3] = (torch.rand(1, 256, 256) > 0.7).float()
        out_on = model(x)
        module.enabled = False
        out_off = model(x)
    d0 = float((out_on - out_off).abs().max())
    log(f"[init] on-vs-off maxdiff={d0:.3e} (expect 0)")
    assert d0 == 0.0, "zero-init identity broken"
    module.enabled = True

    real = None
    if args.mode == "train" and os.path.isdir(args.data_dir):
        real = tl.RealPairs(args.data_dir, crop_context_p=0.20,
                            scale_aug_p=0.20, irregular_mask_p=0.15)
        log(f"real pairs: train={len(real.train)} val={len(real.val)}")

    opt = torch.optim.AdamW(module.parameters(), lr=args.lr)
    trainable = [p for p in module.parameters() if p.requires_grad]

    def lr_at(i):
        if i < args.warmup_steps:
            return args.lr * (i + 1) / max(1, args.warmup_steps)
        t = (i - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (
            1 + math.cos(math.pi * min(1.0, t)))

    history = []
    evals = {}
    evals["init"] = eval_arms(model, module, synth, lo09, wudang, args, "init")
    t_start = time.perf_counter()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        comps_last = {}
        for mb in range(args.grad_accum):
            draw = step * args.grad_accum + mb
            if real is not None:
                pick = np.random.default_rng(
                    args.seed * 104729 + draw).random()
                if pick < args.real_frac:
                    kind, img, mask = real.sample(draw, args.seed)
                else:
                    kind, img, mask = tl.train_sample(draw, 512, args.seed)
            else:
                kind, img, mask = tl.train_sample(draw, 512, args.seed)
            mask = apply_mask_geometry(img, mask, args.mask_mode, args.mask_k)
            x, gt, mm = tl.make_input(img, mask)
            out = model(x)
            loss, comps = tl.compute_loss(out, gt, mm, 0.0, hole_focus=True)
            (loss / args.grad_accum).backward()
            acc += comps["total"] / args.grad_accum
            comps_last = comps
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        done = step + 1
        if done % 25 == 0 or done == args.steps:
            st = getattr(module, "last_stats", {})
            row = {"step": done, "loss": round(acc, 5),
                   "hole": round(comps_last.get("hole", 0), 5),
                   "lr": opt.param_groups[0]["lr"],
                   "grad_norm": round(float(gn), 3),
                   "elapsed_s": round(time.perf_counter() - t_start, 1), **st}
            history.append(row)
            log(f"[train] {row}")
        if done % args.checkpoint_every == 0 or done == args.steps:
            ck = os.path.join(args.out, f"engram_step{done}.pt")
            torch.save({"memory": module.state_dict(), "step": done,
                        "variant": args.variant,
                        "mask_mode": args.mask_mode, "mask_k": args.mask_k,
                        "history": history}, ck)
            log(f"[ckpt] {ck}")
            evals[f"step{done}"] = eval_arms(model, module, synth, lo09,
                                             wudang, args, f"step{done}")
            with open(os.path.join(args.out, "engram_eval.json"), "w") as fh:
                json.dump(evals, fh, indent=1, default=str)

    # Pick best checkpoint: lowest s40_bstar_on + 10*LO09_bstar_on.
    def score(tag):
        a = evals[tag]["bstar_on"]
        return a["screentone_s40"]["mae"] + 10 * a["LO09"]["abs_template_corr"]
    cands = [t for t in evals if t.startswith("step")]
    best = min(cands, key=score)
    best_step = int(best[4:])
    log(f"[select] best={best} score={score(best):.3f} "
        f"(init off score={score('init'):.3f} via bstar_on==off at init)")

    # Export best (opset18) + parity.
    import export_winner as ew
    ck = torch.load(os.path.join(args.out, f"engram_step{best_step}.pt"),
                    map_location="cpu", weights_only=False)
    module.load_state_dict(ck["memory"])
    module.enabled = True
    if hasattr(module, "set_shuffled"):
        module.set_shuffled(False)
    # Torch references FIRST (B-combo hook ON); export folds B-combo into
    # the graph, so a post-export hook-on reference would double-apply it.
    refs = {}
    for (h, w) in ((512, 512), (320, 448)):
        rng = np.random.default_rng(7)
        img = rng.random((1, 3, h, w), dtype=np.float32)
        msk = (rng.random((1, 1, h, w)) > 0.7).astype(np.float32)
        with torch.no_grad():
            set_bcombo_hook(model, bmap, True, handles)
            refs[(h, w)] = model(torch.cat(
                [torch.from_numpy(img) * (1 - torch.from_numpy(msk)),
                 torch.from_numpy(msk)], dim=1)).numpy()
            set_bcombo_hook(model, bmap, False, handles)
    onnx_path = os.path.join(
        args.out, f"lama-engram-{args.variant}-step{best_step}-opset18.onnx")
    ew.export_onnx(model, bmap, onnx_path, opset=18)
    log(f"[export] {onnx_path}")
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(onnx_path, opts,
                                providers=["CPUExecutionProvider"])
    parity = {}
    for (h, w) in ((512, 512), (320, 448)):
        rng = np.random.default_rng(7)
        img = rng.random((1, 3, h, w), dtype=np.float32)
        msk = (rng.random((1, 1, h, w)) > 0.7).astype(np.float32)
        got = sess.run(None, {"image": img, "mask": msk})[0]
        parity[f"{h}x{w}"] = float(np.abs(refs[(h, w)] - got).max())
        log(f"[parity] {h}x{w} maxdiff={parity[f'{h}x{w}']:.3e}")
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        sess.run(None, {"image": img, "mask": msk})
        times.append((time.perf_counter() - t0) * 1000)
    parity["ort_median_ms_320x448"] = round(float(np.median(times)), 1)
    summary = {"variant": args.variant, "best_step": best_step,
               "best_score": score(best), "onnx": os.path.basename(onnx_path),
               "parity": parity, "params_memory": em.count_params(module),
               "mask_mode": args.mask_mode, "mask_k": args.mask_k,
               "steps": args.steps, "history_tail": history[-3:]}
    with open(os.path.join(args.out, "engram_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(args.out, "engram_eval.json"), "w") as fh:
        json.dump(evals, fh, indent=1, default=str)
    log(f"DONE {summary}")


if __name__ == "__main__":
    main()
