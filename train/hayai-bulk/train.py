"""Fine-tune Hayai Inpaint Nano on screentone-heavy data (CPU-capable).

Recipe (from the model card, https://huggingface.co/JustANormalTinkerer/hayai-inpaint-nano):
  20,000 steps, eff. batch 32, 2x T4 DDP, FP16 AMP, AdamW lr 3e-4 -> 1e-5
  cosine, EMA 0.995. Loss: area-normalized hole/valid RGB L1 + high-frequency
  luma Haar wavelet L1 + Scharr luma edge L1 (+ VGG/GAN terms in the original,
  deliberately NOT included in this trial — see README note in train/).

This trial version runs on CPU (GitHub runner has no GPU): small batch,
--crop 256 for smoke tests, --crop 512 for real runs.

Dataset (--data DIR): ground-truth PNGs + hole-mask PNGs, paired by stem.
  Bulk triplet layout (hayai-bulk-train-v1): ``<id>_input.png`` (pre-holed
  input, NOT used for training — the model masks the GT itself),
  ``<id>_gt.png`` (clean ground truth), ``<id>_mask.png`` (hole mask;
  ``_mask_tight``/``_mask_d3`` suffix variants also pair). Training pairs
  are (``_gt``, ``_mask``) matched on the exact ``<id>`` base; ``_input``
  files are never taken as GT.
  Legacy pair layout (ft1/ft2 rig): ``page03_gt.png`` + ``page03_mask.png``
  or ``a.png`` + ``a_mask.png`` — longest-common-stem pairing, kept as a
  fallback when no ``_gt`` files exist. If no pairs are found the script
  exits with a clear error.
Synthetic fallback (--synthetic N): N procedurally generated screentone-like
  pairs (dot screens, hatching, panel borders + random box/brush masks), used
  for smoke-testing the loop without any dataset.

Init (--init):
  ema    load train/weights/hayai_inpaint_nano_latest_ema.pt (unfolded EMA,
         the checkpoint the author marks "(for fine-tuning)"). Loaded with
         torch.load(..., weights_only=True) — restricted unpickler only.
         NOTE: .pt files are pickle containers; do not load checkpoints from
         untrusted sources. The EMA file here comes from the author's HF repo.
  onnx   build from the BN-folded ONNX initializers (pure protobuf data,
         no pickle) via model.build_from_fused_onnx, then UNFUSE is not
         possible — this mode is for inference checks only, NOT training
         (BN stats are identity). Refused for training unless --allow-fused-init.
  random fresh init (smoke tests).

Checkpoints: {"gen": state_dict, "ema_gen": state_dict, "step": int,
  "config": {...}} — same key layout the author's infer script reads
  (it prefers "ema_gen", falls back to "gen").

Usage:
  smoke (CPU, ~tens of seconds):
    python train.py --synthetic 64 --steps 20 --batch 1 --crop 256 --out runs/smoke
  real (needs Worker B's dataset + EMA weights):
    python train.py --data /path/to/pairs --weights train/weights/hayai_inpaint_nano_latest_ema.pt \\
        --steps 20000 --batch 4 --crop 512 --out runs/ft1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import HayaiInpaintNano, build_from_fused_onnx, count_params, haar_dwt2

# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
SCHARR_X = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]]) / 32.0
SCHARR_Y = SCHARR_X.t().contiguous()


def luma(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def fft_mag_rel_l1(out, gt, eps=1e-6):
    """FFT-magnitude relative L1 on mean-subtracted luma, FULL image.

    Mirrors eval.py's fft_mag_rel_l1 (|rfft2(og)| vs |rfft2(gg)| on luma,
    mean-subtracted) but as a per-bin mean ratio so it is a mean over
    frequencies like the other loss terms:
        mean(|M_out - M_gt| / (|M_gt| + eps))
    (eval's metric is the equivalent sum/sum ratio on the hole bbox crop;
    the loss uses the full image, not hole-only, so the model also keeps
    the valid region's spectrum intact. Mean-subtraction kills the DC bin,
    which would otherwise dominate |M_gt| and swamp the term.)
    """
    lo = luma(out)
    lg = luma(gt)
    lo = lo - lo.mean(dim=(1, 2), keepdim=True)
    lg = lg - lg.mean(dim=(1, 2), keepdim=True)
    m_out = torch.fft.rfft2(lo).abs()
    m_gt = torch.fft.rfft2(lg).abs()
    return ((m_out - m_gt).abs() / (m_gt + eps)).mean()


def compute_loss(out, gt, mask, w_hole=1.0, w_valid=1.0, w_wave=1.0, w_edge=1.0,
                 w_fft=1.0):
    """Returns (total, dict of components). All terms are means (area-normalised)."""
    diff = (out - gt).abs()
    hole = mask.clamp(0, 1)
    valid = 1.0 - hole
    n_hole = hole.sum().clamp(min=1.0)
    n_valid = valid.sum().clamp(min=1.0)
    l_hole = (diff * hole).sum() / n_hole
    l_valid = (diff * valid).sum() / n_valid
    # high-frequency luma Haar wavelet L1 (HL+LH+HH bands, all channels of luma)
    d_out = haar_dwt2(luma(out))
    d_gt = haar_dwt2(luma(gt))
    c = d_out.shape[1] // 4
    hf_out = torch.cat([d_out[:, c:2 * c], d_out[:, 2 * c:3 * c], d_out[:, 3 * c:4 * c]], dim=1)
    hf_gt = torch.cat([d_gt[:, c:2 * c], d_gt[:, 2 * c:3 * c], d_gt[:, 3 * c:4 * c]], dim=1)
    l_wave = (hf_out - hf_gt).abs().mean()
    # Scharr luma edge L1
    kx = SCHARR_X.to(out.device, out.dtype).view(1, 1, 3, 3)
    ky = SCHARR_Y.to(out.device, out.dtype).view(1, 1, 3, 3)
    lo, lg = luma(out), luma(gt)
    ex_o = F.conv2d(F.pad(lo, (1, 1, 1, 1), mode="replicate"), kx)
    ey_o = F.conv2d(F.pad(lo, (1, 1, 1, 1), mode="replicate"), ky)
    ex_g = F.conv2d(F.pad(lg, (1, 1, 1, 1), mode="replicate"), kx)
    ey_g = F.conv2d(F.pad(lg, (1, 1, 1, 1), mode="replicate"), ky)
    l_edge = ((ex_o - ex_g).abs() + (ey_o - ey_g).abs()).mean()
    # FFT-magnitude relative L1 (round-3 term: L1-only hit its ceiling on
    # screentone lattice — fft 3.002 at s80 in REPORT3; this term penalises
    # wrong dot amplitude / missing dots, which pixel L1 cannot see past
    # a 1-2px phase shift).
    l_fft = fft_mag_rel_l1(out, gt)
    total = (w_hole * l_hole + w_valid * l_valid + w_wave * l_wave
             + w_edge * l_edge + w_fft * l_fft)
    return total, {
        "hole_l1": l_hole.detach().item(), "valid_l1": l_valid.detach().item(),
        "wave_l1": l_wave.detach().item(), "edge_l1": l_edge.detach().item(),
        "fft_l1": l_fft.detach().item(),
    }


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _mask_base(stem_lower: str) -> str:
    """Base id of a mask stem: everything before the first '_mask'."""
    return stem_lower.split("_mask", 1)[0].strip("_- ")


def find_pairs(data_dir: Path):
    imgs = (sorted(data_dir.rglob("*.png")) + sorted(data_dir.rglob("*.jpg"))
            + sorted(data_dir.rglob("*.jpeg")))
    masks = [p for p in imgs if "mask" in p.stem.lower()]
    # Triplet layout first: <id>_gt + <id>_mask (+ <id>_input, ignored).
    gt_by_base = {}
    for p in imgs:
        s = p.stem.lower()
        if s.endswith("_gt"):
            gt_by_base.setdefault(s[:-3], p)
    pairs, seen_gt, matched_masks = [], set(), set()
    for m in masks:
        g = gt_by_base.get(_mask_base(m.stem.lower()))
        if g is not None and g not in seen_gt:
            pairs.append((g, m))
            seen_gt.add(g)
            matched_masks.add(m)
    # Legacy fallback (ft1/ft2 rig): longest-common-stem pairing for any
    # mask the triplet pass did not match (pure-legacy dirs, mixed dirs).
    # *_input files are excluded from GT candidates so a stray triplet
    # dir can never pair the pre-holed input as ground truth.
    gts = [p for p in imgs if "mask" not in p.stem.lower()
           and not p.stem.lower().endswith("_input") and p not in seen_gt]
    for m in masks:
        if m in matched_masks:
            continue
        stem = _mask_base(m.stem.lower())
        best, best_len = None, -1
        for g in gts:
            gs = g.stem.lower().replace("_gt", "").replace("gt", "")
            # longest common prefix
            n = 0
            for a, b in zip(stem, gs):
                if a == b:
                    n += 1
                else:
                    break
            if n > best_len and (stem[:4] == gs[:4] if len(stem) >= 4 and len(gs) >= 4 else n > 0):
                best, best_len = g, n
        if best is not None:
            pairs.append((best, m))
            gts.remove(best)
    return sorted(pairs, key=lambda t: str(t[0]))


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, crop, seed=0):
        self.pairs = pairs
        self.crop = crop
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        from PIL import Image
        import numpy as np
        gt_p, m_p = self.pairs[idx % len(self.pairs)]
        gt = np.asarray(Image.open(gt_p).convert("RGB")).astype(np.float32) / 255.0
        m_img = Image.open(m_p).convert("L")
        if m_img.size != (gt.shape[1], gt.shape[0]):  # bulk data safety
            m_img = m_img.resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
        m = (np.asarray(m_img) > 127).astype(np.float32)
        h, w = gt.shape[:2]
        c = self.crop
        if h < c or w < c:  # centre-pad small images by edge replication
            pad_h, pad_w = max(0, c - h), max(0, c - w)
            gt = np.pad(gt, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            m = np.pad(m, ((0, pad_h), (0, pad_w)), mode="constant")
            h, w = gt.shape[:2]
        y = self.rng.randint(0, h - c)
        x = self.rng.randint(0, w - c)
        gt = gt[y:y + c, x:x + c]
        m = m[y:y + c, x:x + c]
        if self.rng.random() < 0.5:
            gt, m = gt[:, ::-1].copy(), m[:, ::-1].copy()
        if self.rng.random() < 0.5:
            gt, m = gt[::-1].copy(), m[::-1].copy()
        return (torch.from_numpy(gt.transpose(2, 0, 1)),
                torch.from_numpy(m[None]))


def synth_pair(rng: random.Random, size: int):
    """One synthetic screentone-like (image, mask) pair, values in [0, 1]."""
    import numpy as np
    img = np.ones((size, size), dtype=np.float32)
    # screentone dots: regular grid, random spacing / angle / radius
    spacing = rng.choice([3, 4, 5, 6, 8])
    yy, xx = np.mgrid[0:size, 0:size]
    ang = rng.uniform(0, math.pi)
    u = xx * math.cos(ang) + yy * math.sin(ang)
    v = -xx * math.sin(ang) + yy * math.cos(ang)
    dots = ((u % spacing) - spacing / 2) ** 2 + ((v % spacing) - spacing / 2) ** 2
    r = rng.uniform(0.5, 1.6)
    tone = (dots < r * r).astype(np.float32)
    gray = rng.choice([0.35, 0.5, 0.65, 0.8])
    img = np.where(tone > 0, gray, img)
    # hatching lines
    if rng.random() < 0.7:
        gap = rng.choice([4, 6, 8])
        hatch = (((xx + yy) % gap) < 1).astype(np.float32)
        img = np.where(hatch > 0, 0.15, img)
    # a couple of flat gray patches + a black panel border
    for _ in range(rng.randint(1, 3)):
        y0, x0 = rng.randint(0, size - 40), rng.randint(0, size - 40)
        h, w = rng.randint(20, 80), rng.randint(20, 80)
        img[y0:y0 + h, x0:x0 + w] = rng.choice([0.2, 0.5, 0.85])
    if rng.random() < 0.5:
        img[2:5, :] = 0.0
        img[:, 2:5] = 0.0
    img3 = np.stack([img, img, img], axis=2)
    # mask: 1-3 dialogue-box-like rects (+ occasional ellipse)
    m = np.zeros((size, size), dtype=np.float32)
    for _ in range(rng.randint(1, 3)):
        y0, x0 = rng.randint(0, size - 60), rng.randint(0, size - 60)
        h, w = rng.randint(24, 90), rng.randint(24, 90)
        m[y0:y0 + h, x0:x0 + w] = 1.0
    return (torch.from_numpy(img3.transpose(2, 0, 1)),
            torch.from_numpy(m[None]))


class SynthDataset(torch.utils.data.Dataset):
    def __init__(self, n, crop, seed=0):
        self.n, self.crop = n, crop
        self.seed = seed

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return synth_pair(random.Random(self.seed * 100003 + idx), self.crop)


# --------------------------------------------------------------------------- #
# EMA
# --------------------------------------------------------------------------- #
class EMA:
    def __init__(self, model: nn.Module, decay: float):
        import copy
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)

    def state_dict(self):
        return self.shadow.state_dict()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Fine-tune Hayai Inpaint Nano (CPU).")
    ap.add_argument("--data", type=str, default=None, help="dir of gt/mask pairs (Worker B)")
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic pairs instead of --data")
    ap.add_argument("--weights", type=str, default="weights/hayai_inpaint_nano_latest_ema.pt")
    ap.add_argument("--init", choices=["ema", "onnx", "random"], default="ema")
    ap.add_argument("--onnx", type=str, default="hayai_inpaint_nano_512.onnx")
    ap.add_argument("--allow-fused-init", action="store_true",
                    help="allow training from ONNX/fused weights (BN stats are identity; not recommended)")
    ap.add_argument("--resume", type=str, default=None,
                    help="resume from a checkpoint .pt produced by this script: "
                    "loads its 'gen' into the model and 'ema_gen' into the EMA "
                    "shadow; overrides --init. LR restarts its cosine over "
                    "--steps and the step counter restarts at 1 (leg-local). "
                    "The shipped EMA pickle "
                    "(train/weights/hayai_inpaint_nano_latest_ema.pt) is NEVER "
                    "loaded through this path — passing it is refused.")
    ap.add_argument("--out", type=str, required=True)
    # Bulk-leg defaults (resume ft2): LR 3e-05 -> 1e-05 cosine, 2000 steps.
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--w-hole", type=float, default=1.0)
    ap.add_argument("--w-valid", type=float, default=1.0)
    ap.add_argument("--w-wave", type=float, default=1.0)
    ap.add_argument("--w-edge", type=float, default=1.0)
    ap.add_argument("--w-fft", type=float, default=0.0,
                    help="weight of the FFT-magnitude relative-L1 term. "
                    "Bulk leg: 0 (FFT-mag banned — confirmed residual "
                    "culprit on screentone; ft2 itself trained FFT-free). "
                    "The term is still computed and logged as fft_l1.")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    # --- data ---
    if args.synthetic > 0:
        ds = SynthDataset(args.synthetic, args.crop, seed=args.seed)
        print(f"data: synthetic x{args.synthetic} @ {args.crop}px")
    else:
        assert args.data, "--data or --synthetic is required"
        pairs = find_pairs(Path(args.data))
        assert pairs, f"no gt/mask pairs found under {args.data}"
        ds = PairDataset(pairs, args.crop, seed=args.seed)
        print(f"data: {len(pairs)} pairs under {args.data} @ {args.crop}px "
              f"(e.g. gt={pairs[0][0].name} mask={pairs[0][1].name})")
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                         num_workers=0, drop_last=False)
    it = iter(loader)

    # --- model ---
    ema_sd = None
    if args.resume:
        # Resume ONLY from a checkpoint produced by this script. The shipped
        # EMA pickle is never loaded through this path (see --resume help).
        rpath = Path(args.resume)
        if "hayai_inpaint_nano_latest_ema" in rpath.name:
            raise SystemExit(
                "--resume refuses the shipped EMA pickle "
                "(train/weights/hayai_inpaint_nano_latest_ema.pt): resume "
                "only from a checkpoint produced by this script")
        model = HayaiInpaintNano()
        ckpt = torch.load(str(rpath), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "gen" in ckpt:
            gen_sd, ema_sd = ckpt["gen"], ckpt.get("ema_gen")
            src_step = ckpt.get("step")
        else:
            gen_sd, src_step = ckpt, None
        # Checkpoints written by this script store FUSED state dicts (BN
        # folded into convs, no BN keys — the ft1 model itself was built and
        # trained fused). A fresh model is unfused, so fuse first, then load
        # — same order as build_from_fused_onnx and eval.py's .pt path.
        model.fuse_for_export()
        missing, unexpected = model.load_state_dict(gen_sd, strict=False)
        assert not missing and not unexpected, f"resume load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        print(f"resume: {rpath} (source step {src_step}, "
              f"{sum(p.numel() for p in model.parameters())} params; "
              f"EMA shadow {'restored' if ema_sd is not None else 'fresh from model'})")
    elif args.init == "random":
        model = HayaiInpaintNano()
        print("init: random")
    elif args.init == "onnx":
        assert args.allow_fused_init, "--init onnx needs --allow-fused-init (BN stats are identity)"
        model = build_from_fused_onnx(args.onnx)
        print(f"init: fused ONNX weights from {args.onnx}")
    else:
        model = HayaiInpaintNano()
        ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
        sd = ckpt.get("ema_gen", ckpt.get("gen", ckpt)) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, f"EMA load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        print(f"init: EMA weights from {args.weights} ({sum(p.numel() for p in model.parameters())} params)")
    model.train()
    ema = EMA(model, args.ema_decay)
    if ema_sd is not None:
        missing, unexpected = ema.shadow.load_state_dict(ema_sd, strict=False)
        assert not missing and not unexpected, f"EMA shadow load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        print("resume: EMA shadow restored from checkpoint ema_gen")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (args.lr_min + 0.5 * (args.lr - args.lr_min)
                        * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))) / args.lr)

    def save(step):
        path = out_dir / f"ckpt_step{step}.pt"
        torch.save({"gen": model.state_dict(), "ema_gen": ema.state_dict(),
                    "step": step, "config": vars(args)}, path)
        torch.save({"gen": model.state_dict(), "ema_gen": ema.state_dict(),
                    "step": step, "config": vars(args)}, out_dir / "last.pt")
        return path

    t_start = time.perf_counter()
    loss_hist = []
    for step in range(1, args.steps + 1):
        try:
            imgs, masks = next(it)
        except StopIteration:
            it = iter(loader)
            imgs, masks = next(it)
        out = model(imgs, masks)["rgb_comp"]
        loss, comp = compute_loss(out, imgs, masks, args.w_hole, args.w_valid,
                                  args.w_wave, args.w_edge, args.w_fft)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)
        sched.step()
        loss_hist.append(loss.detach().item())
        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t_start
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            print(f"step {step}/{args.steps} loss {float(loss):.4f} "
                  f"(hole {comp['hole_l1']:.4f} valid {comp['valid_l1']:.4f} "
                  f"wave {comp['wave_l1']:.4f} edge {comp['edge_l1']:.4f} "
                  f"fft {comp['fft_l1']:.4f}) "
                  f"lr {sched.get_last_lr()[0]:.2e} {el / step:.2f}s/step "
                  f"RSS {rss:.0f}MB", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            p = save(step)
            print(f"saved {p}", flush=True)
    el = time.perf_counter() - t_start
    print(f"DONE {args.steps} steps in {el:.1f}s ({el / args.steps:.2f}s/step), "
          f"mean loss(last 10) {sum(loss_hist[-10:]) / max(1, len(loss_hist[-10:])):.4f}")


if __name__ == "__main__":
    main()
