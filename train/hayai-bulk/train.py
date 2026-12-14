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

Leg4 knobs (every default reproduces the pre-leg4 rig exactly):
  --warmup-steps N   linear LR warmup 0.2*lr -> lr over N steps, then
                     cosine -> lr_min (0 = plain cosine, as before).
  --l2sp C           L2-SP anchor to the start-of-leg (resume) weights:
                     loss += C * mean per-parameter squared deviation
                     (0 = off).
  --native-p / --native-p-screentone
                     canvas-aug native-geometry probability; screentone-bg
                     pairs (manifest bg_class) get native 0.45 with
                     crop-context pinned at 0.20, other pairs keep the
                     leg2/leg3 draw (native 0.20).
  --mask-pad-loss    exclude replicate-pad bands from the hole/valid/
                     wave/edge loss (datasets return a valid-region mask:
                     1 on real image pixels, 0 on replicate-pad bands).
  Per-kind hole_l1 strata are logged every --log-every steps when a
  manifest with kind fields is available.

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
import random
try:
    import resource
except ImportError:
    resource = None
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import HayaiInpaintNano, build_from_fused_onnx, haar_dwt2

# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
SCHARR_X = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]]) / 32.0
SCHARR_Y = SCHARR_X.t().contiguous()


def luma(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def fft_mag_rel_l1(out, gt, eps=1e-6):
    """FFT-magnitude relative L1 on 2D mean-subtracted luma (sum/sum ratio)."""
    lo = luma(out)
    lg = luma(gt)
    lo = lo - lo.mean(dim=(2, 3), keepdim=True)
    lg = lg - lg.mean(dim=(2, 3), keepdim=True)
    m_out = torch.fft.rfft2(lo).abs()
    m_gt = torch.fft.rfft2(lg).abs()
    num = (m_out - m_gt).abs().sum(dim=(1, 2, 3))
    den = m_gt.sum(dim=(1, 2, 3)).clamp(min=eps)
    return (num / den).mean()


def compute_loss(out, gt, mask, w_hole=1.0, w_valid=1.0, w_wave=1.0, w_edge=1.0,
                 w_fft=1.0, out_raw=None, valid_region=None, mask_pad=False,
                 hole_focus=False, w_wave_ms=0.0):
    """Returns (total, dict of components). All terms are per-channel area-normalised means.

    Leg4 pad-band masking excludes replicate-pad bands from the loss via
    ``valid_region``. When ``hole_focus`` is True, wave/edge terms are focused
    on the hole+4px collar inside ``valid_region`` so small/thin SFX masks do
    not get diluted by zero-residual composite pixels outside the hole.
    """
    channels = float(max(1, out.shape[1]))
    diff = (out - gt).abs()
    raw_diff = (out_raw - gt).abs() if out_raw is not None else diff
    hole = mask.clamp(0, 1)
    valid = 1.0 - hole
    if mask_pad and valid_region is not None:
        vr = valid_region.clamp(0, 1).to(out.dtype)
        hole_eff = hole * vr
        valid_eff = valid * vr
    else:
        vr = None
        hole_eff, valid_eff = hole, valid
    n_hole = (hole_eff.sum() * channels).clamp(min=1.0)
    n_valid = (valid_eff.sum() * channels).clamp(min=1.0)
    l_hole = (diff * hole_eff).sum() / n_hole
    l_valid = (raw_diff * valid_eff).sum() / n_valid
    # per-sample hole L1 (strata logging; identical masking as l_hole)
    per_num = (diff * hole_eff).sum(dim=(1, 2, 3))
    per_den = (hole_eff.sum(dim=(1, 2, 3)) * channels).clamp(min=1.0)
    hole_per_sample = (per_num / per_den).detach().tolist()
    active_region = F.max_pool2d(hole, kernel_size=9, stride=1, padding=4) if hole_focus else None
    if active_region is not None and vr is not None:
        active_region = active_region * vr
    elif active_region is None:
        active_region = vr
    # high-frequency luma Haar wavelet L1 (HL+LH+HH bands, all channels of luma)
    lo, lg = luma(out), luma(gt)
    d_out = haar_dwt2(lo)
    d_gt = haar_dwt2(lg)
    c = d_out.shape[1] // 4
    hf_out = torch.cat([d_out[:, c:2 * c], d_out[:, 2 * c:3 * c], d_out[:, 3 * c:4 * c]], dim=1)
    hf_gt = torch.cat([d_gt[:, c:2 * c], d_gt[:, 2 * c:3 * c], d_gt[:, 3 * c:4 * c]], dim=1)
    hf_diff = (hf_out - hf_gt).abs()
    if active_region is not None:
        ar_h = F.interpolate(active_region, size=hf_diff.shape[2:], mode="area")
        l_wave = (hf_diff * ar_h).sum() / (ar_h.sum() * hf_diff.shape[1]).clamp(min=1.0)
    else:
        l_wave = hf_diff.mean()
    # Optional 2nd-level Haar HF (H/4) for coarse screentone & complex art texture
    if w_wave_ms > 0.0 and d_out.shape[2] >= 4 and d_out.shape[3] >= 4:
        d2_out = haar_dwt2(d_out[:, :c])
        d2_gt = haar_dwt2(d_gt[:, :c])
        c2 = d2_out.shape[1] // 4
        hf2_out = torch.cat([d2_out[:, c2:2 * c2], d2_out[:, 2 * c2:3 * c2], d2_out[:, 3 * c2:4 * c2]], dim=1)
        hf2_gt = torch.cat([d2_gt[:, c2:2 * c2], d2_gt[:, 2 * c2:3 * c2], d2_gt[:, 3 * c2:4 * c2]], dim=1)
        hf2_diff = (hf2_out - hf2_gt).abs()
        if active_region is not None:
            ar_h2 = F.interpolate(active_region, size=hf2_diff.shape[2:], mode="area")
            l_wave_ms = (hf2_diff * ar_h2).sum() / (ar_h2.sum() * hf2_diff.shape[1]).clamp(min=1.0)
        else:
            l_wave_ms = hf2_diff.mean()
    else:
        l_wave_ms = torch.zeros((), device=out.device, dtype=out.dtype)
    # Scharr luma edge L1
    kx = SCHARR_X.to(out.device, out.dtype).view(1, 1, 3, 3)
    ky = SCHARR_Y.to(out.device, out.dtype).view(1, 1, 3, 3)
    ex_o = F.conv2d(F.pad(lo, (1, 1, 1, 1), mode="replicate"), kx)
    ey_o = F.conv2d(F.pad(lo, (1, 1, 1, 1), mode="replicate"), ky)
    ex_g = F.conv2d(F.pad(lg, (1, 1, 1, 1), mode="replicate"), kx)
    ey_g = F.conv2d(F.pad(lg, (1, 1, 1, 1), mode="replicate"), ky)
    edge_diff = (ex_o - ex_g).abs() + (ey_o - ey_g).abs()
    if active_region is not None:
        # Erode only when valid-region replicate padding could bleed into edge support
        ar_e = -F.max_pool2d(-vr, kernel_size=3, stride=1, padding=1) if vr is not None else 1.0
        if hole_focus:
            ar_e = ar_e * F.max_pool2d(hole, kernel_size=9, stride=1, padding=4)
        l_edge = (edge_diff * ar_e).sum() / ar_e.sum().clamp(min=1.0)
    else:
        l_edge = edge_diff.mean()
    # Skip FFT computation entirely when w_fft == 0 so 0.0 * inf cannot produce NaN.
    l_fft = fft_mag_rel_l1(out, gt) if w_fft > 0.0 else torch.zeros((), device=out.device, dtype=out.dtype)
    total = (w_hole * l_hole + w_valid * l_valid + w_wave * l_wave
             + (w_wave_ms * l_wave_ms if w_wave_ms > 0.0 else 0.0)
             + w_edge * l_edge + (w_fft * l_fft if w_fft > 0.0 else 0.0))
    return total, {
        "hole_l1": l_hole.detach().item(), "valid_l1": l_valid.detach().item(),
        "wave_l1": l_wave.detach().item(), "wave_ms_l1": l_wave_ms.detach().item(),
        "edge_l1": l_edge.detach().item(), "fft_l1": l_fft.detach().item(),
        "hole_l1_samples": hole_per_sample,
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


def _pair_id(gt_path) -> str:
    """Manifest id of a pair: GT stem minus the '_gt' suffix (sampler rule)."""
    stem = Path(gt_path).stem
    return stem[:-3] if stem.endswith("_gt") else stem


def _is_screentone_bg(row) -> bool:
    """True when a manifest row's background class is a screentone class.

    Balanced manifests carry ``bg_class`` (screentone_dark/_mid/_light,
    flat_*, gradient_*, busy_*, dark_hard); ``bg`` is accepted as a
    fallback field name. Unknown/missing bg -> False (pre-leg4 geometry).
    """
    if not row:
        return False
    bg = str(row.get("bg_class") or row.get("bg") or "")
    return "screentone" in bg.lower()


def find_manifest_path(data_root: Path, explicit=None):
    """Locate manifest.jsonl: --manifest if given, else the sampler's search.

    The manifest sits next to the split dirs (dataset/manifest.jsonl,
    --data points at dataset/train), so look in --data, its parent, then
    anywhere below --data.
    """
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        print(f"manifest: --manifest {explicit} not found — falling back to auto-find",
              flush=True)
    for cand in (data_root / "manifest.jsonl",
                 data_root.parent / "manifest.jsonl"):
        if cand.is_file():
            return cand
    return next(data_root.rglob("manifest.jsonl"), None)


def load_manifest_rows(man_path):
    """manifest.jsonl -> {id: row} (rows without an id are skipped)."""
    rows = {}
    with open(man_path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("id") is not None:
                    rows[str(row["id"])] = row
    return rows


def _dilate_mask(m, iters):
    """Binary dilation by ``iters`` px (3x3 max filter, edge-safe)."""
    import numpy as np
    for _ in range(iters):
        p = np.pad(m, 1, mode="constant")
        m = np.maximum.reduce([p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                               p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
                               p[2:, :-2], p[2:, 1:-1], p[2:, 2:]])
    return m


def _pad_canvas(gt, m, c, rng, v=None):
    """Fit (gt, m) to a c x c canvas the way the app wrapper does.

    Per axis: if the axis is longer than c, take a random c-window; if
    shorter, replicate-pad (edge) the GT and zero-pad the mask, with the
    pad split randomly between the two sides. Replicate bands therefore
    appear in the GT as valid context while the mask stays 0 there —
    exactly the app geometry (crop + replicate-pad to 512) where 47-66%
    of the model input can be dot-free replicate bands.

    ``v`` is the valid-region mask (1 = real image, 0 = replicate-pad
    band) threaded through every geometry transform for --mask-pad-loss:
    it is cropped with the image and zero-padded wherever the GT is
    replicate-padded. Returns (gt, m, v).
    """
    import numpy as np
    if v is None:
        v = np.ones(gt.shape[:2], dtype=np.float32)
    h, w = gt.shape[:2]
    if h > c:
        y0 = rng.randint(0, h - c)
        gt, m, v = gt[y0:y0 + c], m[y0:y0 + c], v[y0:y0 + c]
        h = c
    if w > c:
        x0 = rng.randint(0, w - c)
        gt, m, v = gt[:, x0:x0 + c], m[:, x0:x0 + c], v[:, x0:x0 + c]
        w = c
    if h < c or w < c:
        pt = rng.randint(0, c - h) if h < c else 0
        pl = rng.randint(0, c - w) if w < c else 0
        gt = np.pad(gt, ((pt, c - h - pt), (pl, c - w - pl), (0, 0)), mode="edge")
        m = np.pad(m, ((pt, c - h - pt), (pl, c - w - pl)), mode="constant")
        v = np.pad(v, ((pt, c - h - pt), (pl, c - w - pl)), mode="constant")
    return gt, m, v


def _crop_context_aug(gt, m, c, rng, v=None):
    """App crop geometry: keep mask bbox + ~48px context, replicate-pad to c.

    Mirrors the app's crop_padding=48 cluster crop: context around the
    hole is thin and the rest of the 512 canvas is replicate bands with
    no screentone dots, so the model must synthesise dot ink density
    from its prior instead of copying a wide context (the raw->app sign
    flip mechanism: step500 drew pale dots exactly in this geometry).
    Context is jittered 36-60px around the app's 48px.
    Returns (gt, m, v) with v the valid-region mask (see _pad_canvas).
    """
    import numpy as np
    if v is None:
        v = np.ones(gt.shape[:2], dtype=np.float32)
    ys, xs = np.where(m > 0.5)
    if len(ys) == 0:
        return gt, m, v
    ctx = rng.randint(36, 60)
    y0, y1 = max(0, int(ys.min()) - ctx), min(c, int(ys.max()) + 1 + ctx)
    x0, x1 = max(0, int(xs.min()) - ctx), min(c, int(xs.max()) + 1 + ctx)
    return _pad_canvas(gt[y0:y1, x0:x1], m[y0:y1, x0:x1], c, rng, v[y0:y1, x0:x1])


def _upscale_aug(gt, m, c, rng, v=None):
    """App dynamic-canvas upscale: a small region blown up 1.5-3x to c.

    The app wrapper scales small cluster crops up to a 512 canvas, so
    screentone periods reach 21-32px at model input (training otherwise
    only sees native ~3-8px periods; upscale >=2.67x was the second
    sign-flip penalty). Crops a c/u window (centred on the mask when
    present) and resizes it to c: GT bilinear, mask nearest (binary).
    Returns (gt, m, v) with v resized nearest alongside the mask.
    """
    from PIL import Image
    import numpy as np
    if v is None:
        v = np.ones(gt.shape[:2], dtype=np.float32)
    u = rng.uniform(1.5, 3.0)
    ws = max(32, int(round(c / u)))
    ys, xs = np.where(m > 0.5)
    if len(ys):
        cy = int(ys.mean()) + rng.randint(-ws // 4, ws // 4)
        cx = int(xs.mean()) + rng.randint(-ws // 4, ws // 4)
        y0 = min(max(0, cy - ws // 2), c - ws)
        x0 = min(max(0, cx - ws // 2), c - ws)
    else:
        y0, x0 = rng.randint(0, c - ws), rng.randint(0, c - ws)
    gt_w = gt[y0:y0 + ws, x0:x0 + ws]
    m_w = m[y0:y0 + ws, x0:x0 + ws]
    v_w = v[y0:y0 + ws, x0:x0 + ws]
    gt_r = np.asarray(Image.fromarray((gt_w * 255).astype(np.uint8))
                      .resize((c, c), Image.BILINEAR)).astype(np.float32) / 255.0
    m_r = (np.asarray(Image.fromarray((m_w * 255).astype(np.uint8))
                      .resize((c, c), Image.NEAREST)) > 127).astype(np.float32)
    v_r = (np.asarray(Image.fromarray((v_w * 255).astype(np.uint8))
                      .resize((c, c), Image.NEAREST)) > 127).astype(np.float32)
    return gt_r, m_r, v_r


def _scaledown_aug(gt, m, c, rng, v=None):
    """Dynamic-canvas downscale: resize pair by 0.7-1.0, pad back to c.

    Returns (gt, m, v); the pad back to c replicate-pads the GT, so v
    gains a zero band there via _pad_canvas.
    """
    from PIL import Image
    import numpy as np
    if v is None:
        v = np.ones(gt.shape[:2], dtype=np.float32)
    s = rng.uniform(0.7, 1.0)
    nh, nw = max(16, int(c * s)), max(16, int(c * s))
    gt_r = np.asarray(Image.fromarray((gt * 255).astype(np.uint8))
                      .resize((nw, nh), Image.BILINEAR)).astype(np.float32) / 255.0
    m_r = (np.asarray(Image.fromarray((m * 255).astype(np.uint8))
                      .resize((nw, nh), Image.NEAREST)) > 127).astype(np.float32)
    v_r = (np.asarray(Image.fromarray((v * 255).astype(np.uint8))
                      .resize((nw, nh), Image.NEAREST)) > 127).astype(np.float32)
    return _pad_canvas(gt_r, m_r, c, rng, v_r)


class PairDataset(torch.utils.data.Dataset):
    """GT/mask pairs with app-geometry augmentation (balanced leg).

    After the native c x c crop + flips, two augmentation stages mirror
    the geometry the app actually feeds the model (mechanism: crop
    +-48px + replicate-pad flipped step500 raw->app on screentone):

    1. Mask geometry (independent draw): dilate 1-3px with p=0.30
       (CTD grown halo) or box-fill the mask bbox with p=0.12 (app
       boxfill tier).
    2. Canvas geometry (one draw, mutually exclusive): crop-context
       (mask bbox + ~48px, replicate-pad to c), upscale 1.5-3x
       (dynamic canvas), downscale 0.7-1.0 + pad, or native crop.
       Probabilities: leg2/leg3 draw is crop-context 0.35 / upscale
       0.20 / downscale 0.25 / native 0.20. Leg4 raises the native
       share for screentone-bg pairs only (native 0.45, crop-context
       pinned 0.20, upscale/downscale split the rest 20:25) so the
       dot prior is trained at native geometry instead of on dot-free
       replicate bands; every other pair keeps the leg2/leg3 draw.

    Every transform is applied to GT and mask together; the mask is
    re-thresholded to {0, 1} before returning. Returns
    (gt, mask, valid_region, pair_idx): valid_region is 1 on real
    image pixels and 0 on replicate-pad bands (centre-pad, crop-context
    and downscale pads), for --mask-pad-loss; pair_idx indexes
    self.pairs (per-kind strata logging).
    """

    def __init__(self, pairs, crop, seed=0, screentone_flags=None,
                 native_p=0.20, native_p_screentone=0.45, irregular_mask_p=0.0):
        self.pairs = pairs
        self.crop = crop
        self.seed = seed
        self.rng = random.Random(seed)
        self._worker_rngs = {}
        # per-pair screentone-bg flags from the manifest (None = unknown
        # bg for every pair -> pre-leg4 geometry everywhere)
        self.screentone_flags = screentone_flags
        self.native_p = native_p
        self.native_p_screentone = native_p_screentone
        self.irregular_mask_p = irregular_mask_p

    def _rng(self):
        wi = torch.utils.data.get_worker_info()
        if wi is None:
            return self.rng
        r = self._worker_rngs.get(wi.id)
        if r is None:
            r = random.Random(self.seed + 997 * (wi.id + 1))
            self._worker_rngs[wi.id] = r
        return r

    def __len__(self):
        return len(self.pairs)

    def _canvas_probs(self, is_screentone):
        """(p_crop_context, p_upscale, p_downscale, p_native) for one pair.

        Non-screentone / unknown-bg: native = native_p (default 0.20)
        and the remaining mass splits crop-context:upscale:downscale =
        35:20:25 — at the default this is exactly the leg2/leg3 draw
        (0.35/0.20/0.25/0.20, same single RNG draw).
        Screentone-bg (leg4): native = native_p_screentone (default
        0.45), crop-context pinned at 0.20, the remainder splits
        upscale:downscale = 20:25.
        """
        if is_screentone:
            p_nat = min(max(self.native_p_screentone, 0.0), 1.0)
            p_cc = min(0.20, max(0.0, 1.0 - p_nat))
            rest = max(0.0, 1.0 - p_nat - p_cc)
            return p_cc, rest * 20.0 / 45.0, rest * 25.0 / 45.0, p_nat
        p_nat = min(max(self.native_p, 0.0), 1.0)
        rest = 1.0 - p_nat
        return rest * 35.0 / 80.0, rest * 20.0 / 80.0, rest * 25.0 / 80.0, p_nat

    def __getitem__(self, idx):
        from PIL import Image, ImageDraw
        import numpy as np
        rng = self._rng()
        pidx = idx % len(self.pairs)
        gt_p, m_p = self.pairs[pidx]
        gt = np.asarray(Image.open(gt_p).convert("RGB")).astype(np.float32) / 255.0
        m_img = Image.open(m_p).convert("L")
        if m_img.size != (gt.shape[1], gt.shape[0]):  # bulk data safety
            m_img = m_img.resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
        m = (np.asarray(m_img) > 127).astype(np.float32)
        h, w = gt.shape[:2]
        v = np.ones((h, w), dtype=np.float32)  # valid region: real pixels
        c = self.crop
        if h < c or w < c:  # centre-pad small images by edge replication
            pad_h, pad_w = max(0, c - h), max(0, c - w)
            gt = np.pad(gt, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            m = np.pad(m, ((0, pad_h), (0, pad_w)), mode="constant")
            v = np.pad(v, ((0, pad_h), (0, pad_w)), mode="constant")
            h, w = gt.shape[:2]
        y = rng.randint(0, h - c)
        x = rng.randint(0, w - c)
        gt = gt[y:y + c, x:x + c]
        m = m[y:y + c, x:x + c]
        v = v[y:y + c, x:x + c]
        if rng.random() < 0.5:
            gt, m, v = gt[:, ::-1].copy(), m[:, ::-1].copy(), v[:, ::-1].copy()
        if rng.random() < 0.5:
            gt, m, v = gt[::-1].copy(), m[::-1].copy(), v[::-1].copy()
        # --- app-geometry aug stage 1: mask grown / box-fill / irregular SFX strokes ---
        r = rng.random()
        if r < 0.30:  # grown mask (CTD halo)
            m = _dilate_mask(m, rng.randint(1, 3))
        elif r < 0.42:  # box-fill mask (app boxfill tier)
            ys, xs = np.where(m > 0.5)
            if len(ys):
                m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 1.0
        if self.irregular_mask_p > 0.0 and rng.random() < self.irregular_mask_p:
            stroke_img = Image.new("L", (c, c), 0)
            draw = ImageDraw.Draw(stroke_img)
            for _ in range(rng.randint(1, 3)):
                x0, y0 = rng.randint(0, c - 1), rng.randint(0, c - 1)
                x1, y1 = rng.randint(0, c - 1), rng.randint(0, c - 1)
                draw.line([(x0, y0), (x1, y1)], fill=255, width=rng.randint(8, 22))
            m = np.maximum(m, (np.asarray(stroke_img) > 127).astype(np.float32))
        # --- app-geometry aug stage 2: canvas geometry (one draw) ---
        is_st = bool(self.screentone_flags[pidx]) if self.screentone_flags else False
        p_cc, p_up, p_down, _p_nat = self._canvas_probs(is_st)
        g = rng.random()
        if g < p_cc:  # crop +-48px around mask + replicate-pad (app crop)
            gt, m, v = _crop_context_aug(gt, m, c, rng, v)
        elif g < p_cc + p_up:  # upscale small region 1.5-3x (dynamic canvas)
            gt, m, v = _upscale_aug(gt, m, c, rng, v)
        elif g < p_cc + p_up + p_down:  # downscale 0.7-1.0 + pad (dynamic canvas)
            gt, m, v = _scaledown_aug(gt, m, c, rng, v)
        # else native crop: v is all-ones except any centre-pad band
        m = (m > 0.5).astype(np.float32)  # mask stays strictly binary
        v = (v > 0.5).astype(np.float32)  # valid region stays strictly binary
        return (torch.from_numpy(np.ascontiguousarray(gt).transpose(2, 0, 1)),
                torch.from_numpy(np.ascontiguousarray(m)[None]),
                torch.from_numpy(np.ascontiguousarray(v)[None]),
                torch.tensor(pidx))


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
        gt, m = synth_pair(random.Random(self.seed * 100003 + idx), self.crop)
        # synthetic canvases have no replicate-pad band and no manifest
        # kind: valid_region all-ones, pair_idx -1 (strata logging skips)
        return gt, m, torch.ones(1, self.crop, self.crop), torch.tensor(-1)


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
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="linear LR warmup from 0.2*lr to lr over N steps, "
                    "then cosine -> lr_min (leg4 anti-shock; 0 = pre-leg4 "
                    "plain cosine)")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--l2sp", type=float, default=0.0,
                    help="L2-SP anchor coefficient: loss += l2sp * (sum of "
                    "squared deviations from the start-of-leg weights) / "
                    "(total parameter count); 0 = off (leg4 uses a small "
                    "value to keep the ft2 screentone prior)")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--w-hole", type=float, default=1.0)
    ap.add_argument("--w-valid", type=float, default=1.0)
    ap.add_argument("--w-wave", type=float, default=1.0)
    ap.add_argument("--w-wave-ms", type=float, default=0.0,
                    help="2nd-level Haar HF wavelet weight for multi-scale screentone/texture")
    ap.add_argument("--w-edge", type=float, default=1.0)
    ap.add_argument("--w-fft", type=float, default=0.0,
                    help="weight of the FFT-magnitude relative-L1 term. "
                    "Bulk leg: 0 (FFT-mag banned — confirmed residual "
                    "culprit on screentone; ft2 itself trained FFT-free). "
                    "The term is still computed and logged as fft_l1.")
    ap.add_argument("--hole-focus-loss", action="store_true",
                    help="focus wave/edge loss on the hole+4px collar inside valid_region")
    ap.add_argument("--irregular-mask-p", type=float, default=0.0,
                    help="probability of overlaying angled SFX/stroke holes onto mask")
    ap.add_argument("--hard-kind-boost", type=float, default=0.0,
                    help="adaptive per-kind loss boost using EMA hole_l1 (0 = off)")
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="gradient accumulation microbatches per optimizer step")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--manifest", type=str, default=None,
                    help="dataset manifest.jsonl (id/kind/bg_class/weight) "
                    "for the weighted sampler, screentone-bg geometry and "
                    "per-kind strata logging; default: auto-find next to "
                    "--data exactly as the sampler always did")
    ap.add_argument("--native-p", type=float, default=0.20,
                    help="native-canvas aug probability for non-screentone "
                    "and unknown-bg pairs (0.20 = leg2/leg3 draw)")
    ap.add_argument("--native-p-screentone", type=float, default=0.45,
                    help="native-canvas aug probability for screentone-bg "
                    "pairs (leg4: 0.45 with crop-context pinned at 0.20; "
                    "needs manifest bg_class)")
    ap.add_argument("--mask-pad-loss", action="store_true",
                    help="exclude replicate-pad bands from the hole/valid/"
                    "wave/edge loss via the dataset valid-region mask "
                    "(leg4; default off = pre-leg4 loss over the full frame)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--save-steps", type=str, default="",
                    help="leg5: comma-separated explicit checkpoint steps "
                    "(e.g. '100,200,250,350,500,750,1000'); save when step "
                    "is in the set or step == --steps. Empty = legacy "
                    "--save-every behaviour.")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.lr <= 0:
        raise SystemExit("--lr must be > 0")
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if args.grad_accum < 1:
        raise SystemExit("--grad-accum must be >= 1")
    save_steps_set = set()
    if args.save_steps.strip():
        try:
            save_steps_set = {int(x) for x in args.save_steps.split(",") if x.strip()}
        except ValueError:
            raise SystemExit(f"--save-steps must be comma-separated ints, got {args.save_steps!r}")
        if not save_steps_set or min(save_steps_set) < 1:
            raise SystemExit("--save-steps entries must be ints > 0")
    save_steps_sorted = sorted(save_steps_set)
    print(f"save_steps: {save_steps_sorted if save_steps_sorted else '(empty — legacy save_every=' + str(args.save_every) + ')'}",
          flush=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
           if args.device == "auto" else torch.device(args.device))
    use_amp = bool(args.amp and dev.type == "cuda")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))

    # --- data ---
    kind_by_pair = {}  # pair_idx -> manifest kind (strata logging)
    weights = None
    if args.synthetic > 0:
        ds = SynthDataset(args.synthetic, args.crop, seed=args.seed)
        print(f"data: synthetic x{args.synthetic} @ {args.crop}px")
    else:
        assert args.data, "--data or --synthetic is required"
        pairs = find_pairs(Path(args.data))
        assert pairs, f"no gt/mask pairs found under {args.data}"
        man_path = find_manifest_path(Path(args.data), args.manifest)
        man_rows = load_manifest_rows(man_path) if man_path is not None else {}
        screentone_flags, weights, n_hit = [], [], 0
        for i, (gt_p, _m_p) in enumerate(pairs):
            row = man_rows.get(_pair_id(gt_p))
            if row is not None:
                n_hit += 1
            weights.append(float(row.get("weight", 1.0)) if row else 1.0)
            screentone_flags.append(_is_screentone_bg(row))
            if row and row.get("kind"):
                kind_by_pair[i] = str(row["kind"])
        ds = PairDataset(pairs, args.crop, seed=args.seed,
                         screentone_flags=screentone_flags,
                         native_p=args.native_p,
                         native_p_screentone=args.native_p_screentone,
                         irregular_mask_p=args.irregular_mask_p)
        print(f"data: {len(pairs)} pairs under {args.data} @ {args.crop}px "
              f"(e.g. gt={pairs[0][0].name} mask={pairs[0][1].name})")
        if man_path is not None:
            print(f"weighted sampler: manifest={man_path} matched {n_hit}/{len(weights)} "
                  f"pairs, weight range {min(weights):.2f}-{max(weights):.2f}",
                  flush=True)
            print(f"manifest strata: screentone-bg {sum(screentone_flags)}/{len(pairs)} "
                  f"pairs, kinds {sorted(set(kind_by_pair.values()))}", flush=True)
            if n_hit == 0:
                print("weighted sampler: no manifest id matched a pair — "
                      "falling back to shuffle", flush=True)
                weights = None
        else:
            print("manifest: none found — shuffle sampler, bg/kind unknown "
                  "(pre-leg4 geometry, no strata logging)", flush=True)
            weights = None
    sampler = (torch.utils.data.WeightedRandomSampler(weights, len(weights),
                                                      replacement=True)
               if weights else None)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch,
                                         shuffle=sampler is None, sampler=sampler,
                                         num_workers=args.workers, drop_last=False)
    it = iter(loader)

    # --- model ---
    ema_sd = None
    if args.resume:
        rpath = Path(args.resume)
        if "hayai_inpaint_nano_latest_ema" in rpath.name:
            raise SystemExit(
                "--resume refuses the shipped EMA pickle "
                "(train/weights/hayai_inpaint_nano_latest_ema.pt): resume "
                "only from a checkpoint produced by this script")
        model = HayaiInpaintNano()
        ckpt = torch.load(str(rpath), map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "gen" in ckpt:
            gen_sd, ema_sd = ckpt["gen"], ckpt.get("ema_gen")
            src_step = ckpt.get("step")
        else:
            gen_sd, src_step = ckpt, None
        has_bn = any("running_mean" in k for k in gen_sd)
        if not has_bn:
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
    model.to(dev)
    model.train()
    ema = EMA(model, args.ema_decay)
    if ema_sd is not None:
        missing, unexpected = ema.shadow.load_state_dict(ema_sd, strict=False)
        assert not missing and not unexpected, f"EMA shadow load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        print("resume: EMA shadow restored from checkpoint ema_gen")
    ema.shadow.to(dev)

    anchor, n_anchor_params = None, 0
    if args.l2sp > 0.0:
        anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        n_anchor_params = sum(p.numel() for p in anchor.values())
        print(f"l2sp: anchor = start-of-leg weights ({n_anchor_params} params), "
              f"coef {args.l2sp:g}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_factor(s):
        if args.warmup_steps > 0 and s < args.warmup_steps:
            return 0.2 + 0.8 * (s / max(1, args.warmup_steps))
        t = (s - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        t = min(max(t, 0.0), 1.0)
        return (args.lr_min + 0.5 * (args.lr - args.lr_min)
                * (1 + math.cos(math.pi * t))) / args.lr

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    def save(step):
        path = out_dir / f"ckpt_step{step}.pt"
        gen_cpu = {k: v.cpu() for k, v in model.state_dict().items()}
        ema_cpu = {k: v.cpu() for k, v in ema.state_dict().items()}
        torch.save({"gen": gen_cpu, "ema_gen": ema_cpu,
                    "step": step, "config": vars(args)}, path)
        torch.save({"gen": gen_cpu, "ema_gen": ema_cpu,
                    "step": step, "config": vars(args)}, out_dir / "last.pt")
        return path

    t_start = time.perf_counter()
    loss_hist = []
    strata = {}  # kind -> [hole_l1 sum, sample count] over the log window
    kind_ema = {}  # kind -> EMA hole_l1 for adaptive hard-kind weighting
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        comp = {}
        for _ in range(args.grad_accum):
            try:
                imgs, masks, vrs, idxs = next(it)
            except StopIteration:
                it = iter(loader)
                imgs, masks, vrs, idxs = next(it)
            imgs, masks, vrs = imgs.to(dev), masks.to(dev), vrs.to(dev)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(imgs, masks)
                out = pred["rgb_comp"]
                loss, comp = compute_loss(
                    out, imgs, masks, args.w_hole, args.w_valid,
                    args.w_wave, args.w_edge, args.w_fft,
                    out_raw=pred.get("rgb_raw"),
                    valid_region=vrs, mask_pad=args.mask_pad_loss,
                    hole_focus=args.hole_focus_loss, w_wave_ms=args.w_wave_ms)
                if args.hard_kind_boost > 0.0 and kind_by_pair:
                    sample_kinds = [kind_by_pair.get(int(p)) for p in idxs.tolist()]
                    for s_hole, knd in zip(comp["hole_l1_samples"], sample_kinds):
                        if knd:
                            prev = kind_ema.get(knd, s_hole)
                            kind_ema[knd] = 0.9 * prev + 0.1 * s_hole
                    if len(kind_ema) >= 2:
                        mean_k = sum(kind_ema.values()) / len(kind_ema)
                        ratios = [kind_ema[k] / max(mean_k, 1e-6) for k in sample_kinds if k in kind_ema]
                        if ratios:
                            boost = sum(ratios) / len(ratios)
                            mult = min(1.0 + args.hard_kind_boost, max(0.85, 1.0 + args.hard_kind_boost * (boost - 1.0)))
                            loss = loss * mult
                if anchor is not None:
                    msq = (sum(((p - anchor[n]) ** 2).sum()
                               for n, p in model.named_parameters())
                           / max(1, n_anchor_params))
                    loss = loss + args.l2sp * msq
                    comp["l2sp_msq"] = msq.detach().item()
                scaled = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += float(loss.detach()) / args.grad_accum
            if kind_by_pair:
                for s_hole, pidx in zip(comp["hole_l1_samples"], idxs.tolist()):
                    kind = kind_by_pair.get(int(pidx))
                    if kind:
                        acc = strata.setdefault(kind, [0.0, 0])
                        acc[0] += s_hole
                        acc[1] += 1
        if scaler is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ema.update(model)
        sched.step()
        loss_hist.append(step_loss)
        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t_start
            rss = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0) if resource is not None else 0.0
            extra = f" l2sp_msq {comp['l2sp_msq']:.3e}" if anchor is not None else ""
            ms_str = f" wave_ms {comp['wave_ms_l1']:.4f}" if args.w_wave_ms > 0.0 else ""
            print(f"step {step}/{args.steps} loss {step_loss:.4f} "
                  f"(hole {comp['hole_l1']:.4f} valid {comp['valid_l1']:.4f} "
                  f"wave {comp['wave_l1']:.4f}{ms_str} edge {comp['edge_l1']:.4f} "
                  f"fft {comp['fft_l1']:.4f}{extra}) "
                  f"lr {sched.get_last_lr()[0]:.2e} {el / step:.2f}s/step "
                  f"RSS {rss:.0f}MB", flush=True)
            if strata:
                parts = " ".join(
                    f"{k}={v[0] / max(1, v[1]):.4f}(n={v[1]})"
                    for k, v in sorted(strata.items()))
                print(f"  strata hole_l1[{step}]: {parts}", flush=True)
                strata.clear()
        if save_steps_set:
            do_save = step in save_steps_set or step == args.steps
        else:
            do_save = step % args.save_every == 0 or step == args.steps
        if do_save:
            p = save(step)
            print(f"saved {p}", flush=True)
    el = time.perf_counter() - t_start
    print(f"DONE {args.steps} steps in {el:.1f}s ({el / args.steps:.2f}s/step), "
          f"mean loss(last 10) {sum(loss_hist[-10:]) / max(1, len(loss_hist[-10:])):.4f}")


if __name__ == "__main__":
    main()
