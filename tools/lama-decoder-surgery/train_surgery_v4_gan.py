#!/usr/bin/env python3
"""LaMa Body-12 + SkipDecoder v4 GAN — Fixes measured defects of body12_v3:

Measured body12_v3 defects (ab_body12_vs_winner_vs_migan.png):
  1. No adversarial loss -> L1+VGG mush: brown blotch on cold blue stone (p73_b0),
     dark smear near UH! (p33_b2), Laplacian variance down 4x-8x vs winner.
     FIX: Spectral-norm PatchGAN discriminator (0.7M params) + Hinge adv loss
          + feature matching loss (composite pred*m + target*(1-m) vs target).
  2. Warm/glow sampling bias (glow=0.35, sfx_nonglow=0.15).
     FIX: Rebalanced manga/manhwa strata:
          flat_dialogue=0.30, sfx_nonglow=0.30, screentone=0.25, glow=0.15.
  3. Dead encoder skips (DIAG @3000: bot=0.5569 vs s4=0.0012, s2=0.0013, s1=0.0033).
     FIX: Stochastic f_bot feature dropout (p=0.15 during training) +
          3x boundary-ring L1/Sobel emphasis around mask edge so s4/s2/s1 carry detail.
  4. Optional warm-start from body12_v3 surgery_dec_v2_step3000.pt (instant jumpstart!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D6_DIR = os.path.join(os.path.dirname(HERE), "lama-d6")
GT_DIR = os.path.join(os.path.dirname(HERE), "lama-github-train")
sys.path.insert(0, HERE)
sys.path.insert(0, D6_DIR)
sys.path.insert(0, GT_DIR)

import train_surgery_v3 as v3

REBALANCED_STRATUM_W = {
    "flat_dialogue": 0.30,
    "sfx_nonglow": 0.30,
    "screentone": 0.25,
    "glow": 0.15,
}


def log(*a):
    print(f"[lama-surgery-v4-gan {time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_patch_discriminator(torch, nn):
    """Lightweight Spectral-Norm PatchGAN (~0.7M params, 3-ch RGB -> patch logits + feats)."""
    sn = nn.utils.spectral_norm

    class PatchD(nn.Module):
        def __init__(self, base: int = 48):
            super().__init__()
            self.l1 = nn.Sequential(sn(nn.Conv2d(3, base, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.l2 = nn.Sequential(sn(nn.Conv2d(base, base * 2, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.l3 = nn.Sequential(sn(nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.l4 = nn.Sequential(sn(nn.Conv2d(base * 4, base * 4, 4, stride=1, padding=1)), nn.LeakyReLU(0.2, inplace=True))
            self.out = sn(nn.Conv2d(base * 4, 1, 4, stride=1, padding=1))

        def forward(self, x):
            f1 = self.l1(x)
            f2 = self.l2(f1)
            f3 = self.l3(f2)
            f4 = self.l4(f3)
            logits = self.out(f4)
            return logits, [f1, f2, f3, f4]

    return PatchD()


def boundary_ring(F, mask, k: int = 9):
    """Returns 1.0 on a narrow band around mask border (inside+outside), else 0.0."""
    dil = F.max_pool2d(mask, kernel_size=k, stride=1, padding=k // 2)
    ero = -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=k // 2)
    return (dil - ero).clamp(0.0, 1.0)


def generator_loss_v4(torch, F, out, target, mask, disc, vgg_fn=None, adv_w: float = 0.08, fm_w: float = 1.0):
    comp = out * mask + target * (1.0 - mask)

    # Pixel L1 with 3x emphasis on hole boundary ring to wake up s1/s2/s4 skips
    ring = boundary_ring(F, mask, k=11)
    diff = (out - target).abs()
    hole_w = mask.expand_as(diff)
    valid_w = (1.0 - mask).expand_as(diff)
    ring_w = ring.expand_as(diff)
    l_hole = (diff * hole_w).sum() / hole_w.sum().clamp_min(1.0)
    l_ring = (diff * ring_w).sum() / ring_w.sum().clamp_min(1.0)
    l_valid = (diff * valid_w).sum() / valid_w.sum().clamp_min(1.0)

    # Sobel edge loss (inside hole + ring)
    gx_k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=out.dtype, device=out.device).view(1, 1, 3, 3)
    gy_k = gx_k.transpose(-1, -2)
    og = out.mean(dim=1, keepdim=True)
    tg = target.mean(dim=1, keepdim=True)
    o_edge = torch.sqrt(F.conv2d(og, gx_k, padding=1) ** 2 + F.conv2d(og, gy_k, padding=1) ** 2 + 1e-6)
    t_edge = torch.sqrt(F.conv2d(tg, gx_k, padding=1) ** 2 + F.conv2d(tg, gy_k, padding=1) ** 2 + 1e-6)
    em = (mask + ring).clamp(0.0, 1.0)
    l_edge = ((o_edge - t_edge).abs() * em).sum() / em.sum().clamp_min(1.0)

    # Perceptual VGG16
    l_vgg = out.new_tensor(0.0)
    if vgg_fn is not None:
        l_vgg = vgg_fn(comp, target)

    # Adversarial Hinge + Feature Matching
    logits_fake, feats_fake = disc(comp)
    l_adv = -logits_fake.mean()
    with torch.no_grad():
        _, feats_real = disc(target)
    l_fm = sum((ff - fr).abs().mean() for ff, fr in zip(feats_fake, feats_real)) / float(len(feats_real))

    total = (
        1.5 * l_hole
        + 1.0 * l_ring
        + 0.3 * l_valid
        + 0.8 * l_edge
        + 0.5 * l_vgg
        + adv_w * l_adv
        + fm_w * l_fm
    )
    return total, {
        "hole": float(l_hole.detach()),
        "ring": float(l_ring.detach()),
        "edge": float(l_edge.detach()),
        "vgg": float(l_vgg.detach()),
        "adv": float(l_adv.detach()),
        "fm": float(l_fm.detach()),
    }


def self_test():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dec = v3.build_surgery_v2_module(torch, nn, F, {"s1": 64, "s2": 128, "s4": 256}, 512)
    disc = build_patch_discriminator(torch, nn)
    fb = torch.randn(2, 512, 16, 16)
    s4 = torch.randn(2, 256, 32, 32)
    s2 = torch.randn(2, 128, 64, 64)
    s1 = torch.randn(2, 64, 128, 128)
    m = (torch.rand(2, 1, 128, 128) > 0.8).float()
    out = dec(fb, s4, s2, s1, m)
    tgt = torch.rand_like(out)
    # D step
    lr, _ = disc(tgt)
    lf, _ = disc((out * m + tgt * (1 - m)).detach())
    d_loss = F.relu(1.0 - lr).mean() + F.relu(1.0 + lf).mean()
    d_loss.backward()
    # G step
    g_loss, parts = generator_loss_v4(torch, F, out, tgt, m, disc)
    g_loss.backward()
    log(
        f"self-test PASS | dec={sum(p.numel() for p in dec.parameters()):,} "
        f"| disc={sum(p.numel() for p in disc.parameters()):,} "
        f"| d_loss={float(d_loss):.3f} g_loss={float(g_loss):.3f} {parts}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--mapping", default=os.path.join(GT_DIR, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-dir", default="out_body12_gan")
    ap.add_argument("--resume-decoder", default="")
    ap.add_argument("--drop-blocks", default="10,16,18,19,20,21")
    ap.add_argument("--tag", default="body12-gan")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr-g", type=float, default=1.5e-4)
    ap.add_argument("--lr-d", type=float, default=1.0e-4)
    ap.add_argument("--adv-w", type=float, default=0.08)
    ap.add_argument("--bot-drop", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--no-vgg", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import train_lama_d6 as d6
    from train_lama import build_manga_torch

    d6.STRATUM_W = REBALANCED_STRATUM_W
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    backbone.eval()
    drop_blocks = tuple(int(x.strip()) for x in args.drop_blocks.split(",") if x.strip())
    model = v3.wrap_lama_with_surgery_v2(backbone, torch, nn, F, drop_blocks=drop_blocks)

    if args.resume_decoder:
        ck = torch.load(args.resume_decoder, map_location="cpu", weights_only=False)
        sd = ck["decoder"] if isinstance(ck, dict) and "decoder" in ck else ck
        missing, unexpected = model.decoder.load_state_dict(sd, strict=False)
        log(f"Warm-started decoder from {args.resume_decoder} missing={missing} unexpected={unexpected}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    disc = build_patch_discriminator(torch, nn).to(device)
    vgg_fn = None if args.no_vgg else v3.try_build_vgg_perceptual(torch, nn, device)

    ds = d6.D6Pairs(args.data_dir, cache_mb=512)
    rng = np.random.default_rng(args.seed)

    # Probe batch for diagnostics
    p_imgs, p_msks = [], []
    for _ in range(2):
        row = ds.by_stratum[rng.choice(ds.strata, p=ds.strata_p)]
        sample = row[int(rng.integers(0, len(row)))]
        I, _B, _a, full, _core = ds._canvas(sample, rng, size=512)
        mask = ds._dilate(full, 3).astype(np.float32)
        p_imgs.append(I.transpose(2, 0, 1))
        p_msks.append(mask[None])
    probe_img = torch.from_numpy(np.stack(p_imgs, axis=0)).to(device)
    probe_msk = torch.from_numpy(np.stack(p_msks, axis=0)).to(device)

    opt_g = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr_g, betas=(0.5, 0.999), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999), weight_decay=1e-4)

    def lr_lambda(step_idx: int) -> float:
        warmup = min(100, args.steps // 10)
        if step_idx < warmup:
            return float(step_idx + 1) / float(max(1, warmup))
        prog = float(step_idx - warmup) / float(max(1, args.steps - warmup))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda)

    history = []
    t_start = time.time()
    bs = max(1, int(args.batch_size))
    log(
        f"Device={device} | steps={args.steps} | bs={bs} | lr_g={args.lr_g} lr_d={args.lr_d} "
        f"| adv_w={args.adv_w} bot_drop={args.bot_drop} | vgg={vgg_fn is not None} | strata={REBALANCED_STRATUM_W}"
    )

    for step in range(1, args.steps + 1):
        imgs, tgts, msks = [], [], []
        for _ in range(bs):
            row = ds.by_stratum[rng.choice(ds.strata, p=ds.strata_p)]
            sample = row[int(rng.integers(0, len(row)))]
            I, B, _a, full, _core = ds._canvas(sample, rng, size=512)
            mask = ds._dilate(full, int(rng.integers(1, 7))).astype(np.float32)
            imgs.append(I.transpose(2, 0, 1))
            tgts.append(B.transpose(2, 0, 1))
            msks.append(mask[None])

        img_t = torch.from_numpy(np.stack(imgs, axis=0)).to(device)
        tgt_t = torch.from_numpy(np.stack(tgts, axis=0)).to(device)
        msk_t = torch.from_numpy(np.stack(msks, axis=0)).to(device)

        model.train()
        disc.train()

        # Extract frozen prefix features once per step
        f_bot, s4, s2, s1 = model.extract_feats(img_t, msk_t)
        # Stochastic f_bot dropout forces decoder to actually read s4/s2/s1 skips!
        if args.bot_drop > 0.0:
            keep = (torch.rand(bs, 1, 1, 1, device=device) >= args.bot_drop).float()
            f_bot_in = f_bot * keep
        else:
            f_bot_in = f_bot

        out = model.decoder(f_bot_in, s4, s2, s1, msk_t)
        comp_det = (out * msk_t + tgt_t * (1.0 - msk_t)).detach()

        # 1) Discriminator step (Hinge loss)
        opt_d.zero_grad(set_to_none=True)
        logits_r, _ = disc(tgt_t)
        logits_f, _ = disc(comp_det)
        d_loss = F.relu(1.0 - logits_r).mean() + F.relu(1.0 + logits_f).mean()
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        opt_d.step()
        sched_d.step()

        # 2) Generator step
        opt_g.zero_grad(set_to_none=True)
        g_loss, parts = generator_loss_v4(
            torch, F, out, tgt_t, msk_t, disc, vgg_fn=vgg_fn, adv_w=args.adv_w, fm_w=1.0
        )
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
        opt_g.step()
        sched_g.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.time() - t_start
            rec = {
                "step": step,
                "g_tot": float(g_loss.detach()),
                "d_loss": float(d_loss.detach()),
                "lr_g": float(sched_g.get_last_lr()[0]),
                "sec": round(elapsed, 1),
                **parts,
            }
            history.append(rec)
            log(
                f"step {step:4d}/{args.steps} | g={rec['g_tot']:.4f} d={rec['d_loss']:.3f} "
                f"hole={rec['hole']:.4f} ring={rec['ring']:.4f} edge={rec['edge']:.4f} "
                f"vgg={rec['vgg']:.4f} adv={rec['adv']:.3f} fm={rec['fm']:.4f} | {elapsed:.0f}s"
            )

        if step % args.save_every == 0 or step == args.steps:
            diag = v3.diagnose_decoder(torch, model, probe_img, probe_msk)
            log(f"DIAG @{step}: {diag}")
            torch.save(
                {"step": step, "decoder": model.decoder.state_dict(), "args": vars(args), "diag": diag},
                out_dir / f"surgery_dec_v4_step{step}.pt",
            )

    (out_dir / "history_v4.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    v3.export_standalone_decoder_onnx(torch, model.decoder, out_dir / f"skip_dec_v4-{args.tag}.onnx")
    v3.export_full_onnx(torch, nn, model, out_dir / f"lama-skipdec-{args.tag}-s{args.seed}-opset18.onnx")


if __name__ == "__main__":
    main()
