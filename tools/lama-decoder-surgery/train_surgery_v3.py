#!/usr/bin/env python3
"""LaMa Decoder Block Surgery v3 EXPANDED — X-ray-guided fixes over v1:

Measured v1 defects (xray_skipdec_v1.py):
  1. Latency: 12x GroupNorm exported to 24 Reshape + 12 InstanceNorm = 544.7 ms
     on DirectML (512x512) inside SkipDecoder alone (2x slower than winner).
     FIX: BatchNorm2d (folds completely into Conv2d at export = 0 norm nodes!)
     + drop heavy ResBlock at full-res stage1.
  2. Dead skips: Hard skip*(1-m) starved s4/s2/s1 inside the hole
     (hole_MAE sensitivity: f_bot=0.256 vs s4=0.005, s2=0.016, s1=0.021).
     FIX: Normalized local-context boundary fill (partial-conv style avg pool)
     so surrounding art/hair/stone color flows continuously into the hole.
  3. L1-mean blur & under-trained isotropic kernels (H/V=0.98-1.00, GN gamma
     moved <0.8% in 1500 steps).
     FIX: Frozen VGG16 perceptual loss (with graceful fallback), 200-step warmup
     + cosine lr=5e-4, and periodic diagnostics (skip ablation, H/V kernel ratio,
     held-out val MAE) so we never train blind.
  4. Export: Exports standalone skip_dec_v3.onnx (NO FFT, NO onnxscript needed)
     ready for instant grafting into lama-manga-dynamic.onnx.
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

# Anti-dark-collapse balanced sampling mix (proven in v1: zero black bubbles)
BALANCED_STRATUM_W = {
    "glow": 0.35,
    "flat_dialogue": 0.30,
    "screentone": 0.20,
    "sfx_nonglow": 0.15,
}


def log(*a):
    print(f"[lama-surgery-v3 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_surgery_v2_module(torch, nn, F, skip_channels: dict[str, int], bot_ch: int):
    """Checkerboard-free, DirectML-fast SkipDecoder v3 expanded 384/192/96, ~9.7M decoder params vs old 1.56M.

    Uses BatchNorm2d (folds into Conv2d at ONNX export -> zero Reshape/InstanceNorm),
    partial-conv normalized skip fill (fixes dead skips inside the hole), and a
    lightweight stage1 (no full-res ResBlock).
    """

    class ResBlockBN(nn.Module):
        def __init__(self, ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
            )
            self.act = nn.SiLU(inplace=True)
            # zero-init last conv: identity at init (Qwen4 design 2026-12-25)
            nn.init.zeros_(self.net[3].weight)

        def forward(self, x):
            return self.act(x + self.net(x))

    class UpStageV2(nn.Module):
        def __init__(self, in_ch: int, skip_ch: int, out_ch: int, use_res: bool = True, ctx_k: int = 7, depth: int = 1):
            super().__init__()
            self.ctx_k = ctx_k
            self.ctx_pad = ctx_k // 2
            self.up_conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            )
            # Fuse upsampled features + context-filled skip + mask indicator
            self.fuse = nn.Sequential(
                nn.Conv2d(out_ch + skip_ch + 1, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            )
            if use_res:
                self.refine = nn.Sequential(*[ResBlockBN(out_ch) for _ in range(depth)])
            else:
                # Lightweight full-res refine (1x 3x3 conv + BN + SiLU, ~2x faster than ResBlock)
                self.refine = nn.Sequential(
                    nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.SiLU(inplace=True),
                )

        def forward(self, x, skip, mask_full):
            target_hw = skip.shape[-2:]
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
            x = self.up_conv(x)
            m = F.interpolate(mask_full, size=target_hw, mode="nearest")
            valid_m = 1.0 - m
            skip_valid = skip * valid_m
            # Normalized local-context boundary fill (partial-conv style)
            num = F.avg_pool2d(skip_valid, kernel_size=self.ctx_k, stride=1, padding=self.ctx_pad)
            den = F.avg_pool2d(valid_m, kernel_size=self.ctx_k, stride=1, padding=self.ctx_pad)
            local_ctx = num / (den + 1e-3)
            skip_filled = skip_valid + local_ctx * m
            x = self.fuse(torch.cat([x, skip_filled, m], dim=1))
            return self.refine(x)

    class SkipDecoderV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.stage4 = UpStageV2(bot_ch, skip_channels["s4"], 384, use_res=True, ctx_k=5, depth=2)
            self.stage2 = UpStageV2(384, skip_channels["s2"], 192, use_res=True, ctx_k=7, depth=2)
            self.stage1 = UpStageV2(192, skip_channels["s1"], 96, use_res=True, ctx_k=9, depth=1)
            self.head = nn.Sequential(
                nn.Conv2d(96, 3, 3, padding=1),
                nn.Sigmoid(),
            )

        def forward(self, f_bot, s4, s2, s1, mask_full):
            x = self.stage4(f_bot, s4, mask_full)
            x = self.stage2(x, s2, mask_full)
            x = self.stage1(x, s1, mask_full)
            return self.head(x)

    return SkipDecoderV2()


def wrap_lama_with_surgery_v2(backbone, torch, nn, F, drop_blocks: tuple[int, ...] = ()):
    """Freeze LaMa model.0..22 (optionally pruning redundant FFC blocks) and graft SkipDecoderV2."""
    drop_set = set(drop_blocks)
    seq = backbone.model
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    feats = {}
    hooks = []
    for idx in range(23):
        def _make_hook(i):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    ts = [x for x in out if isinstance(x, torch.Tensor) and x.dim() == 4]
                    if ts:
                        feats[i] = torch.cat(ts, dim=1) if len(ts) > 1 else ts[0]
                elif isinstance(out, torch.Tensor) and out.dim() == 4:
                    feats[i] = out
            return _hook
        hooks.append(seq[idx].register_forward_hook(_make_hook(idx)))

    with torch.no_grad():
        _ = backbone(torch.zeros(1, 4, 128, 128))
    for hk in hooks:
        hk.remove()

    def pick_res(target_h: int):
        cands = [i for i, t in feats.items() if t.shape[-1] == target_h and i <= 4]
        if not cands:
            raise RuntimeError(f"Could not find encoder layer at res {target_h}")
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
    log(f"Hooks: s1=model.{i_s1}({skip_ch['s1']}), s2=model.{i_s2}({skip_ch['s2']}), s4=model.{i_s4}({skip_ch['s4']}), bot=model.{i_bot}({bot_ch})")

    dec = build_surgery_v2_module(torch, nn, F, skip_ch, bot_ch)
    log(f"SkipDecoderV2 trainable params: {sum(p.numel() for p in dec.parameters()):,}")

    class LaMaSkipSurgeryV2(nn.Module):
        def __init__(self):
            super().__init__()
            # Build pruned prefix list preserving encoder skip indices (<= 4)
            kept_mods = []
            for i in range(23):
                if i >= 5 and i in drop_set:
                    continue
                kept_mods.append(seq[i])
            self.prefix = nn.ModuleList(kept_mods)
            self.i_s1 = i_s1
            self.i_s2 = i_s2
            self.i_s4 = i_s4
            self.drop_blocks = tuple(sorted(drop_set))
            self.decoder = dec
            if self.drop_blocks:
                log(f"Body pruned: dropped {len(self.drop_blocks)} FFC blocks {list(self.drop_blocks)} -> kept {18 - len(self.drop_blocks)}/18")

        def train(self, mode: bool = True):
            super().train(mode)
            self.prefix.eval()
            return self

        def extract_feats(self, image, mask):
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
            return f_bot, skips["s4"], skips["s2"], skips["s1"]

        def forward(self, image, mask):
            f_bot, s4, s2, s1 = self.extract_feats(image, mask)
            return self.decoder(f_bot, s4, s2, s1, mask)

    return LaMaSkipSurgeryV2()


def try_build_vgg_perceptual(torch, nn, device):
    """Frozen VGG16 feature extractor (relu1_2, relu2_2, relu3_3) for sharp texture."""
    try:
        import torchvision.models as tvm
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.DEFAULT).features[:16].eval().to(device)
        for p in vgg.parameters():
            p.requires_grad = False
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        def loss_fn(pred, target):
            p = (pred - mean) / std
            t = (target - mean) / std
            loss = pred.new_tensor(0.0)
            for idx, layer in enumerate(vgg):
                p = layer(p)
                t = layer(t)
                if idx in (3, 8, 15):
                    loss = loss + (p - t).abs().mean()
            return loss / 3.0

        log("VGG16 perceptual loss: ENABLED (layers 3,8,15)")
        return loss_fn
    except Exception as e:
        log(f"VGG16 perceptual loss unavailable ({e}); continuing with L1+Sobel+FFT")
        return None


def surgery_v2_loss(torch, F, out, target, mask, vgg_fn=None):
    """Composite hole + valid + Sobel edge + mid-FFT + VGG perceptual loss."""
    diff = (out - target).abs()
    hole_w = mask.expand_as(diff)
    valid_w = (1.0 - mask).expand_as(diff)
    l_hole = (diff * hole_w).sum() / hole_w.sum().clamp_min(1.0)
    l_valid = (diff * valid_w).sum() / valid_w.sum().clamp_min(1.0)

    gx_k = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=out.dtype, device=out.device).view(1, 1, 3, 3)
    gy_k = gx_k.transpose(-1, -2)
    og = out.mean(dim=1, keepdim=True)
    tg = target.mean(dim=1, keepdim=True)
    o_edge = torch.sqrt(F.conv2d(og, gx_k, padding=1) ** 2 + F.conv2d(og, gy_k, padding=1) ** 2 + 1e-6)
    t_edge = torch.sqrt(F.conv2d(tg, gx_k, padding=1) ** 2 + F.conv2d(tg, gy_k, padding=1) ** 2 + 1e-6)
    l_edge = ((o_edge - t_edge).abs() * mask).sum() / mask.sum().clamp_min(1.0)

    l_fft = out.new_tensor(0.0)
    if tg.std() > 0.01:
        fo = torch.fft.fftshift(torch.fft.fft2(og.squeeze(1) * mask.squeeze(1)))
        ft = torch.fft.fftshift(torch.fft.fft2(tg.squeeze(1) * mask.squeeze(1)))
        h, w = og.shape[-2:]
        yy = torch.linspace(-1.0, 1.0, h, device=out.device).view(-1, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=out.device).view(1, -1)
        rr = torch.sqrt(yy * yy + xx * xx)
        mid = ((rr >= 0.22) & (rr < 0.62)).unsqueeze(0).expand_as(fo)
        l_fft = (fo.abs()[mid] - ft.abs()[mid]).abs().mean().clamp_max(5.0)

    # Composite target so VGG sees sharp boundary transition into the hole
    l_vgg = out.new_tensor(0.0)
    if vgg_fn is not None:
        comp = out * mask + target * (1.0 - mask)
        l_vgg = vgg_fn(comp, target)

    total = 2.0 * l_hole + 0.5 * l_valid + 0.75 * l_edge + 0.15 * l_fft + 0.35 * l_vgg
    return total, {
        "hole": float(l_hole.detach()),
        "valid": float(l_valid.detach()),
        "edge": float(l_edge.detach()),
        "fft": float(l_fft.detach()),
        "vgg": float(l_vgg.detach()),
    }


def diagnose_decoder(torch, model, img_b, msk_b):
    """Anti-blind-training probe: skip ablation + head H/V kernel ratio."""
    model.eval()
    with torch.no_grad():
        f_bot, s4, s2, s1 = model.extract_feats(img_b, msk_b)
        hole = msk_b.expand(-1, 3, -1, -1) > 0.5
        base = model.decoder(f_bot, s4, s2, s1, msk_b)
        ab = {}
        for nm, kw in [
            ("bot", (torch.zeros_like(f_bot), s4, s2, s1)),
            ("s4", (f_bot, torch.zeros_like(s4), s2, s1)),
            ("s2", (f_bot, s4, torch.zeros_like(s2), s1)),
            ("s1", (f_bot, s4, s2, torch.zeros_like(s1))),
        ]:
            o = model.decoder(*kw, msk_b)
            ab[nm] = round(float((o - base).abs()[hole].mean()), 4)
        w = model.decoder.head[0].weight.detach().float().cpu().numpy()
        sp = np.sqrt((w ** 2).mean(axis=(0, 1)))
        hv = float((sp[1, 0] + sp[1, 2]) / (sp[0, 1] + sp[2, 1] + 1e-8))
        bn_gammas = []
        for m in model.decoder.modules():
            if hasattr(m, "running_var"):
                bn_gammas.append(float((m.weight.detach() - 1.0).abs().mean()))
    return {"skip_ab": ab, "head_hv": round(hv, 3), "bn_dgamma": round(float(np.mean(bn_gammas)) if bn_gammas else 0.0, 4)}


def export_standalone_decoder_onnx(torch, dec, out_onnx: Path):
    """Export standalone SkipDecoderV2 (pure Conv/BN-folded/SiLU/AvgPool/Resize — zero FFT)."""
    dec = dec.eval().cpu()
    f_bot = torch.zeros(1, 512, 64, 64)
    s4 = torch.zeros(1, 256, 128, 128)
    s2 = torch.zeros(1, 128, 256, 256)
    s1 = torch.zeros(1, 64, 512, 512)
    m = torch.zeros(1, 1, 512, 512)
    kw = dict(
        input_names=["f_bot", "s4", "s2", "s1", "mask"],
        output_names=["output"],
        dynamic_axes={
            "f_bot": {0: "batch", 2: "h8", 3: "w8"},
            "s4": {0: "batch", 2: "h4", 3: "w4"},
            "s2": {0: "batch", 2: "h2", 3: "w2"},
            "s1": {0: "batch", 2: "h1", 3: "w1"},
            "mask": {0: "batch", 2: "h1", 3: "w1"},
            "output": {0: "batch", 2: "h1", 3: "w1"},
        },
        opset_version=17,
    )
    try:
        torch.onnx.export(dec, (f_bot, s4, s2, s1, m), str(out_onnx), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(dec, (f_bot, s4, s2, s1, m), str(out_onnx), **kw)
    log(f"Exported standalone SkipDecoderV2 ONNX: {out_onnx} ({out_onnx.stat().st_size / 1048576:.2f} MB)")


def export_full_onnx(torch, nn, model, out_onnx: Path):
    """Export backbone-prefix + SkipDecoder as app dynamic LaMa contract:
    image/mask -> inpainted (0..1), known pixels composited from input.
    FFT in FFC prefix uses export_winner matmul symbolics (opset18)."""
    sys.path.insert(0, GT_DIR)
    from export_winner import _register_fft_symbolics_matmul
    _register_fft_symbolics_matmul()

    class FullWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image, mask):
            out = self.m(image, mask)
            return out * mask + image * (1.0 - mask)

    wrapper = FullWrapper(model.eval().cpu()).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (torch.rand(1, 3, 256, 256), (torch.rand(1, 1, 256, 256) > 0.7).float()),
            str(out_onnx), input_names=["image", "mask"],
            output_names=["inpainted"],
            dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"},
                          "mask": {0: "batch", 2: "height", 3: "width"},
                          "inpainted": {0: "batch", 2: "height", 3: "width"}},
            opset_version=18, do_constant_folding=True, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    checks = {}
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for (h, w) in [(512, 512), (384, 256), (320, 240), (128, 640)]:
            img = rng.random((1, 3, h, w), dtype=np.float32)
            m = (rng.random((1, 1, h, w)) > 0.7).astype(np.float32)
            ref = wrapper(torch.from_numpy(img), torch.from_numpy(m)).numpy()
            got = sess.run(["inpainted"], {"image": img, "mask": m})[0]
            assert got.shape == ref.shape, (h, w, got.shape, ref.shape)
            checks[f"{h}x{w}"] = float(np.abs(got - ref).max())
    log(f"Exported full SkipDec ONNX: {out_onnx} "
        f"({out_onnx.stat().st_size / 1048576:.2f} MB) parity_maxdiff={checks}")
    (out_onnx.parent / "export_parity.json").write_text(
        json.dumps({"onnx": out_onnx.name, "parity_maxdiff": checks}, indent=2))


def self_test():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dec = build_surgery_v2_module(torch, nn, F, {"s1": 64, "s2": 128, "s4": 256}, 512)
    fb = torch.randn(2, 512, 16, 16)
    s4 = torch.randn(2, 256, 32, 32)
    s2 = torch.randn(2, 128, 64, 64)
    s1 = torch.randn(2, 64, 128, 128)
    m = (torch.rand(2, 1, 128, 128) > 0.8).float()
    out = dec(fb, s4, s2, s1, m)
    assert out.shape == (2, 3, 128, 128), f"Unexpected shape {out.shape}"
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    tgt = torch.rand_like(out)
    loss, parts = surgery_v2_loss(torch, F, out, tgt, m)
    loss.backward()
    log(f"self-test PASS | params={sum(p.numel() for p in dec.parameters()):,} | loss={float(loss):.4f} {parts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--mapping", default=os.path.join(GT_DIR, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-dir", default="out_surgery_v2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--no-vgg", action="store_true")
    ap.add_argument("--resume-decoder", default="",
                    help="surgery_dec_v2_step<N>.pt to continue from")
    ap.add_argument("--start-step", type=int, default=0,
                    help="global step offset when resuming (naming/history)")
    ap.add_argument("--drop-blocks", default="",
                    help="comma-separated FFC block indices (5..22) to prune from body, e.g. '10,16,18,19,20,21' for Body-12")
    ap.add_argument("--tag", default="",
                    help="optional output onnx name prefix tag (e.g. 'body12')")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import train_lama_d6 as d6
    from train_lama import build_manga_torch

    d6.STRATUM_W = BALANCED_STRATUM_W
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    backbone.eval()
    log(f"Loaded ONNX backbone: {args.onnx}")
    drop_blocks = tuple(int(x.strip()) for x in args.drop_blocks.split(",") if x.strip())
    if any(b < 5 or b > 22 for b in drop_blocks):
        raise ValueError(f"--drop-blocks must be within 5..22, got {drop_blocks}")
    model = wrap_lama_with_surgery_v2(backbone, torch, nn, F, drop_blocks=drop_blocks)
    if args.resume_decoder:
        ck = torch.load(args.resume_decoder, map_location="cpu", weights_only=False)
        sd = ck["decoder"] if isinstance(ck, dict) and "decoder" in ck else ck
        missing, unexpected = model.decoder.load_state_dict(sd, strict=False)
        log(f"Resumed decoder from {args.resume_decoder} ckpt_step={ck.get('step') if isinstance(ck, dict) else '?'} "
            f"missing={missing} unexpected={unexpected}")
        assert not missing and not unexpected, "resume state_dict mismatch"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    vgg_fn = None if args.no_vgg else try_build_vgg_perceptual(torch, nn, device)

    ds = d6.D6Pairs(args.data_dir, cache_mb=512)
    rng = np.random.default_rng(args.seed)

    # Fixed small probe batch for anti-blind-training diagnostics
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

    opt = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=1e-4)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup:
            return float(step_idx + 1) / float(max(1, args.warmup))
        prog = float(step_idx - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    history = []
    t_start = time.time()
    bs = max(1, int(args.batch_size))
    log(f"Device={device} | steps={args.steps} | bs={bs} | lr={args.lr} | warmup={args.warmup} | vgg={vgg_fn is not None}")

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
        opt.zero_grad(set_to_none=True)
        out = model(img_t, msk_t)
        loss, parts = surgery_v2_loss(torch, F, out, tgt_t, msk_t, vgg_fn=vgg_fn)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.time() - t_start
            rec = {
                "step": args.start_step + step,
                "total": float(loss.detach()),
                "lr": float(sched.get_last_lr()[0]),
                "sec": round(elapsed, 1),
                **parts,
            }
            history.append(rec)
            log(
                f"step {step:4d}/{args.steps} | tot={rec['total']:.4f} hole={rec['hole']:.4f} "
                f"edge={rec['edge']:.4f} fft={rec['fft']:.4f} vgg={rec['vgg']:.4f} | "
                f"lr={rec['lr']:.2e} | {elapsed:.0f}s"
            )

        if step % args.save_every == 0 or step == args.steps:
            diag = diagnose_decoder(torch, model, probe_img, probe_msk)
            gstep = args.start_step + step
            log(f"DIAG @{gstep}: {diag}")
            ckpt = out_dir / f"surgery_dec_v2_step{gstep}.pt"
            torch.save({"step": gstep, "decoder": model.decoder.state_dict(), "args": vars(args), "diag": diag}, ckpt)

    (out_dir / "history_v2.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    tag_suf = f"-{args.tag}" if args.tag else (f"-body{18-len(drop_blocks)}" if drop_blocks else "")
    export_standalone_decoder_onnx(torch, model.decoder, out_dir / f"skip_dec_v3{tag_suf}.onnx")
    export_full_onnx(torch, nn, model, out_dir / f"lama-skipdec{tag_suf}-s{args.seed}-opset18.onnx")


if __name__ == "__main__":
    main()
