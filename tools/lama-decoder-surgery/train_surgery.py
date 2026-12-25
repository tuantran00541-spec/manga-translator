#!/usr/bin/env python3
"""LaMa Decoder Block Surgery: keep frozen LaMa Encoder (0..4) + FFC Backbone (5..22),
replace Decoder (23..35, 3x3 ConvTranspose without skips) with a clean
Skip-Connection UNet Decoder (Bilinear Upsample + Conv + GroupNorm + SiLU)
using mask-gated encoder skip connections so sharp art/hair/borders outside
the hole transfer directly into the output without checkerboard artifacts.

Training mix is intentionally balanced to prevent the dark-collapse observed
in LaMa-D6 (which used 70% dark glow / 10% flat dialogue):
  glow=0.35, flat_dialogue=0.30, screentone=0.20, sfx_nonglow=0.15

Never auto-deploys: always verify the exported ONNX with pure-LaMa
(Hybrid AI OFF) on the real-box visual gate (chron_p33_b2, chron_p73_b2,
chron_p95_b0/b5, opm_p12) before promoting.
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
sys.path.insert(0, D6_DIR)
sys.path.insert(0, GT_DIR)

# Anti-dark-collapse balanced sampling mix (3x more flat dialogue than D6)
BALANCED_STRATUM_W = {
    "glow": 0.35,
    "flat_dialogue": 0.30,
    "screentone": 0.20,
    "sfx_nonglow": 0.15,
}


def log(*a):
    print(f"[lama-surgery {time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_surgery_module(torch, nn, F, skip_channels: dict[str, int], bot_ch: int):
    """Build a checkerboard-free SkipDecoder using Upsample+Conv+GroupNorm+SiLU.

    skip_channels keys: 's1' (1/1 res), 's2' (1/2 res), 's4' (1/4 res).
    Every skip tensor is mask-gated: skip * (1 - mask_down), so erased text
    inside the hole never leaks through while sharp unmasked art transfers cleanly.
    """

    class ResBlock(nn.Module):
        def __init__(self, ch: int, groups: int = 8):
            super().__init__()
            g = min(groups, ch)
            while ch % g != 0:
                g -= 1
            self.net = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                nn.GroupNorm(g, ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                nn.GroupNorm(g, ch),
            )
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.act(x + self.net(x))

    class UpStage(nn.Module):
        def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
            super().__init__()
            g = min(8, out_ch)
            while out_ch % g != 0:
                g -= 1
            self.up_conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.GroupNorm(g, out_ch),
                nn.SiLU(inplace=True),
            )
            # Fuse upsampled features + mask-gated skip + 1-ch mask indicator
            self.fuse = nn.Sequential(
                nn.Conv2d(out_ch + skip_ch + 1, out_ch, 1, bias=False),
                nn.GroupNorm(g, out_ch),
                nn.SiLU(inplace=True),
            )
            self.res = ResBlock(out_ch)

        def forward(self, x, skip, mask_full):
            target_hw = skip.shape[-2:]
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
            x = self.up_conv(x)
            m = F.interpolate(mask_full, size=target_hw, mode="nearest")
            skip_gated = skip * (1.0 - m)
            x = self.fuse(torch.cat([x, skip_gated, m], dim=1))
            return self.res(x)

    class SkipDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.stage4 = UpStage(bot_ch, skip_channels["s4"], 256)
            self.stage2 = UpStage(256, skip_channels["s2"], 128)
            self.stage1 = UpStage(128, skip_channels["s1"], 64)
            self.head = nn.Sequential(
                nn.Conv2d(64, 3, 3, padding=1),
                nn.Sigmoid(),
            )

        def forward(self, f_bot, s4, s2, s1, mask_full):
            x = self.stage4(f_bot, s4, mask_full)
            x = self.stage2(x, s2, mask_full)
            x = self.stage1(x, s1, mask_full)
            return self.head(x)

    return SkipDecoder()


def wrap_lama_with_surgery(backbone, torch, nn, F):
    """Freeze LaMa model.0..22, attach forward hooks on enc (1/1, 1/2, 1/4) and
    bot (model.22 output at 1/8), and graft the new SkipDecoder.
    """
    seq = backbone.model  # advimman/lama FFCResNetGenerator.model (Sequential 0..35)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    # Probe exact layer indices & resolutions with a 128x128 dummy tensor
    feats = {}
    hooks = []
    for idx in range(23):
        def _make_hook(i):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    # FFC layers return (x_l, 0) when ratio_gout == 0
                    ts = [x for x in out if isinstance(x, torch.Tensor) and x.dim() == 4]
                    if ts:
                        feats[i] = torch.cat(ts, dim=1) if len(ts) > 1 else ts[0]
                elif isinstance(out, torch.Tensor) and out.dim() == 4:
                    feats[i] = out
            return _hook
        hooks.append(seq[idx].register_forward_hook(_make_hook(idx)))

    with torch.no_grad():
        dummy = torch.zeros(1, 4, 128, 128)
        _ = backbone(dummy)

    for hk in hooks:
        hk.remove()

    # Pick latest encoder feature at each resolution (1/1=128, 1/2=64, 1/4=32)
    def pick_res(target_h: int):
        cands = [i for i, t in feats.items() if t.shape[-1] == target_h and i <= 4]
        if not cands:
            raise RuntimeError(f"Could not find encoder layer at res {target_h}; got { {i: tuple(t.shape) for i, t in feats.items()} }")
        return max(cands)

    i_s1 = pick_res(128)
    i_s2 = pick_res(64)
    i_s4 = pick_res(32)
    i_bot = 22
    skip_ch = {
        "s1": int(feats[i_s1].shape[1]),
        "s2": int(feats[i_s2].shape[1]),
        "s4": int(feats[i_s4].shape[1]),
    }
    bot_ch = int(feats[i_bot].shape[1])
    log(f"Surgery hooks: s1=model.{i_s1}({skip_ch['s1']}), s2=model.{i_s2}({skip_ch['s2']}), s4=model.{i_s4}({skip_ch['s4']}), bot=model.{i_bot}({bot_ch})")

    dec = build_surgery_module(torch, nn, F, skip_ch, bot_ch)
    n_train = sum(p.numel() for p in dec.parameters())
    log(f"New SkipDecoder trainable params: {n_train:,}")

    class LaMaSkipSurgery(nn.Module):
        def __init__(self):
            super().__init__()
            # Store frozen prefix layers 0..22 only (drops old ConvTranspose decoder 23..35!)
            self.prefix = nn.ModuleList([seq[i] for i in range(23)])
            self.i_s1 = i_s1
            self.i_s2 = i_s2
            self.i_s4 = i_s4
            self.decoder = dec

        def train(self, mode: bool = True):
            super().train(mode)
            # Always keep frozen encoder+FFC+BN in eval mode
            self.prefix.eval()
            return self

        def forward(self, image, mask):
            # image: [B,3,H,W] in [0,1], mask: [B,1,H,W] in {0,1} (1=hole)
            masked_img = image * (1.0 - mask)
            x = torch.cat([masked_img, mask], dim=1)
            skips = {}
            with torch.no_grad():
                for i, mod in enumerate(self.prefix):
                    x = mod(x)
                    if isinstance(x, tuple):
                        ts = [t for t in x if isinstance(t, torch.Tensor) and t.dim() == 4]
                        cat = torch.cat(ts, dim=1) if len(ts) > 1 else ts[0]
                    else:
                        cat = x
                    if i == self.i_s1:
                        skips["s1"] = cat
                    elif i == self.i_s2:
                        skips["s2"] = cat
                    elif i == self.i_s4:
                        skips["s4"] = cat
                f_bot = cat
            # Ensure frozen features don't block decoder autograd
            out = self.decoder(f_bot, skips["s4"], skips["s2"], skips["s1"], mask)
            return out

    return LaMaSkipSurgery()


def surgery_loss(torch, F, out, target, mask):
    """Balanced hole + valid + Sobel edge + mid-band FFT loss."""
    diff = (out - target).abs()
    hole_w = mask.expand_as(diff)
    valid_w = (1.0 - mask).expand_as(diff)
    l_hole = (diff * hole_w).sum() / hole_w.sum().clamp_min(1.0)
    l_valid = (diff * valid_w).sum() / valid_w.sum().clamp_min(1.0)

    # Sobel edge loss inside hole (keeps hair/borders crisp!)
    gx_k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=out.dtype, device=out.device).view(1, 1, 3, 3)
    gy_k = gx_k.transpose(-1, -2)
    og = out.mean(dim=1, keepdim=True)
    tg = target.mean(dim=1, keepdim=True)
    o_edge = torch.sqrt(F.conv2d(og, gx_k, padding=1) ** 2 + F.conv2d(og, gy_k, padding=1) ** 2 + 1e-6)
    t_edge = torch.sqrt(F.conv2d(tg, gx_k, padding=1) ** 2 + F.conv2d(tg, gy_k, padding=1) ** 2 + 1e-6)
    l_edge = ((o_edge - t_edge).abs() * mask).sum() / mask.sum().clamp_min(1.0)

    # Mid-band FFT magnitude loss (recovers the 71-86% MID-frequency collapse)
    l_fft = out.new_tensor(0.0)
    if tg.std() > 0.01:
        fo = torch.fft.fftshift(torch.fft.fft2(og.squeeze(1) * mask.squeeze(1)))
        ft = torch.fft.fftshift(torch.fft.fft2(tg.squeeze(1) * mask.squeeze(1)))
        h, w = og.shape[-2:]
        yy = torch.linspace(-1.0, 1.0, h, device=out.device).view(-1, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=out.device).view(1, -1)
        rr = torch.sqrt(yy * yy + xx * xx)
        mid = ((rr >= 0.22) & (rr < 0.62)).unsqueeze(0)
        l_fft = (fo.abs()[mid] - ft.abs()[mid]).abs().mean().clamp_max(5.0)

    total = 2.0 * l_hole + 0.5 * l_valid + 0.5 * l_edge + 0.20 * l_fft
    return total, {"hole": float(l_hole), "valid": float(l_valid), "edge": float(l_edge), "fft": float(l_fft)}


def export_onnx(torch, model, out_onnx: Path):
    model.eval()
    dummy_img = torch.zeros(1, 3, 512, 512)
    dummy_mask = torch.zeros(1, 1, 512, 512)
    torch.onnx.export(
        model,
        (dummy_img, dummy_mask),
        str(out_onnx),
        input_names=["image", "mask"],
        output_names=["output"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "mask": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=18,
    )
    log(f"Exported ONNX: {out_onnx} ({out_onnx.stat().st_size / 1048576:.2f} MB)")


def self_test():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dec = build_surgery_module(torch, nn, F, {"s1": 64, "s2": 128, "s4": 256}, 512)
    fb = torch.randn(1, 512, 16, 16)
    s4 = torch.randn(1, 256, 32, 32)
    s2 = torch.randn(1, 128, 64, 64)
    s1 = torch.randn(1, 64, 128, 128)
    m = (torch.rand(1, 1, 128, 128) > 0.8).float()
    out = dec(fb, s4, s2, s1, m)
    assert out.shape == (1, 3, 128, 128), f"Unexpected shape {out.shape}"
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    tgt = torch.rand_like(out)
    loss, parts = surgery_loss(torch, F, out, tgt, m)
    loss.backward()
    log(f"self-test PASS | params={sum(p.numel() for p in dec.parameters()):,} | loss={float(loss):.4f} {parts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--mapping", default=os.path.join(GT_DIR, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--base-ckpt", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-dir", default="out_surgery")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=250)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import train_lama_d6 as d6

    # Override D6 sampling weights to balanced anti-dark-collapse mix
    d6.STRATUM_W = BALANCED_STRATUM_W
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ckpt and args.base_ckpt:
        backbone, _bmap, _handles, win_info = d6.build_winner(args)
        log(f"Loaded winner backbone: {win_info}")
    else:
        from train_lama import build_manga_torch
        backbone = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
        backbone.eval()
        log(f"Loaded ONNX backbone directly (no ckpt delta): {args.onnx}")
    model = wrap_lama_with_surgery(backbone, torch, nn, F)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log(f"Device: {device} | steps={args.steps} | lr={args.lr} | seed={args.seed}")

    ds = d6.D6Pairs(args.data_dir, cache_mb=512)
    rng = np.random.default_rng(args.seed)

    opt = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)

    history = []
    t_start = time.time()
    bs = max(1, int(args.batch_size))
    for step in range(1, args.steps + 1):
        imgs, tgts, msks = [], [], []
        for _ in range(bs):
            row = ds.by_stratum[rng.choice(ds.strata, p=ds.strata_p)]
            sample = row[int(rng.integers(0, len(row)))]
            I, B, ac, ah = ds._canvas(sample, rng, size=512)
            a = np.clip(ac + (1.0 - ac) * ah, 0.0, 1.0)
            mask = ds._dilate((a > 0.02).astype(np.uint8), int(rng.integers(1, 7))).astype(np.float32)
            imgs.append(I.transpose(2, 0, 1))
            tgts.append(B.transpose(2, 0, 1))
            msks.append(mask[None])

        img_t = torch.from_numpy(np.stack(imgs, axis=0)).to(device)
        tgt_t = torch.from_numpy(np.stack(tgts, axis=0)).to(device)
        msk_t = torch.from_numpy(np.stack(msks, axis=0)).to(device)

        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(img_t, msk_t)
        loss, parts = surgery_loss(torch, F, out, tgt_t, msk_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.time() - t_start
            rec = {"step": step, "total": float(loss), "lr": float(sched.get_last_lr()[0]), "sec": round(elapsed, 1), **parts}
            history.append(rec)
            log(f"step {step:4d}/{args.steps} | total={rec['total']:.4f} hole={rec['hole']:.4f} edge={rec['edge']:.4f} fft={rec['fft']:.4f} | lr={rec['lr']:.2e} | {elapsed:.0f}s")

        if step % args.save_every == 0 or step == args.steps:
            ckpt = out_dir / f"surgery_dec_step{step}.pt"
            torch.save({"step": step, "decoder": model.decoder.state_dict(), "args": vars(args)}, ckpt)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    export_onnx(torch, model.cpu(), out_dir / "lama_surgery_skip_dec.onnx")


if __name__ == "__main__":
    main()
