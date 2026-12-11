#!/usr/bin/env python3
"""LaMa (manga weights) targeted fine-tune rig for GitHub CPU runners.

Fixes the three bugs of the earlier feasibility smoke rig:
  1. runs from this repo's main checkout (no foreign branch/repo),
  2. trains the MANGA weights (production ONNX from HF, sha256-verified),
     rebuilt as a torch replica -- NOT stock big-lama,
  3. FFT-mag loss is SUM-RATIO hole-only. The per-bin-mean form
     mean(|M_out-M_gt|/(|M_gt|+eps)) explodes on screentone (measured
     13,339,335 with 5% noise; worker-b-deep-surgery.md section 1.4).
     It must never come back.

Torch replica of the manga ONNX (logic ported from
weight-inspection/work/lama/04b_ablate.py::build_manga_torch, parity-verified
there): BN-folded convs get their BatchNorm replaced by Identity, the anon
ONNX initializer IS the folded manga weight (loaded directly, never re-folded
from stock), folded biases are assigned as Parameters on the bias=False
convs, and the only state_dict gap allowed is num_batches_tracked buffers.
Model code: advimman/lama cloned at runtime (only ffc.py is imported, with
the same namespace/stub trick as the old rig). Mapping: anon_mapping.json
next to this script.

Trainable target: model.17.conv2 (whole) + blocks model.20/21/22
(~9.30M of ~50.95M params), everything else frozen. model.eval() throughout
(BN running stats frozen; folded BNs are Identity anyway). AdamW, batch 1,
512 crop, lr cosine lr -> lr_min over the schedule horizon.

Data: SYNTHETIC ONLY for this first leg, generated in-script, deterministic
per (seed, step): screentone dot lattices (period 4-8px, several angles and
levels), gradients, busy shapes/lines, flat; masks are text-line glyph bars,
SFX strokes and boxes with varied hole fraction. No manga download. The
Hayai pairs are deliberately NOT used: their target is a LaMa-distill, so
training LaMa on them would teach it its own output.

Loss: L1 hole + L1 valid + Haar wavelet detail L1 + Scharr edge L1
      + w_fft * FFT-mag SUM-RATIO on the hole bbox (+padding).
All components are logged per step.

Modes:
  smoke  fwd512 x2, train512 x --steps, train256 x --steps256; per-step
         time/loss, median excl. step 1, peak RSS, param counts.
  train  --steps more steps at 512; fixed-seed eval before/after
         (hole MAE 0-255, phase-tolerant best-shift +-6 MAE, FFT-mag rel on
         hole bbox) with before/after PNGs; atomic checkpoint
         (full state_dict + optimizer + step + config + history) every
         --checkpoint-every steps and at the end; --resume <ckpt.pt>
         continues from a previous leg's checkpoint.

torch/onnx/Pillow are imported lazily so --help and --self-test run with
numpy only (local validation without a torch install).
"""
import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ONNX_SHA256 = (
    "de31ffa5ba26916b8ea35319f6c12151ff9654d4261bccf0583a69bb095315f9"
)
# Screentone is the failure mode being fixed, so it is over-represented.
TRAIN_KINDS = ["screentone", "screentone", "gradient", "busy", "flat",
               "screentone"]
EVAL_CASES = [  # (name, kind, fixed seed) -- never derived from train seed
    ("screentone_a", "screentone", 910001),
    ("screentone_b", "screentone", 910002),
    ("gradient", "gradient", 910003),
    ("busy", "busy", 910004),
    ("flat", "flat", 910005),
]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# --------------------------------------------------------------------------
# Synthetic data (numpy only, deterministic per seed/step)
# --------------------------------------------------------------------------
def _coords(size):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    return xx, yy


def _screentone(size, rng):
    xx, yy = _coords(size)
    period = float(rng.uniform(4.0, 8.0))
    angle = math.radians(float(rng.choice([0, 15, 30, 45, -15, -30])))
    ca, sa = math.cos(angle), math.sin(angle)
    u = (xx * ca + yy * sa) % period
    v = (-xx * sa + yy * ca) % period
    dist2 = (u - period / 2) ** 2 + (v - period / 2) ** 2
    radius = period * float(rng.uniform(0.22, 0.38))
    dots = (dist2 < radius ** 2).astype(np.float32)
    base = float(rng.uniform(0.78, 1.0))
    depth = float(rng.uniform(0.35, 0.75))
    gray = base - depth * dots
    if rng.random() < 0.4:
        # second region (split by a random line) with its own tone level,
        # so the hole often straddles a tone boundary.
        split = (xx * float(rng.uniform(-1, 1)) + yy * float(rng.uniform(-1, 1))
                 > float(rng.uniform(0.2, 0.8)) * size)
        gray = np.where(split, np.clip(gray - float(rng.uniform(0.1, 0.35)), 0, 1),
                        gray)
    if rng.random() < 0.5:  # gentle shading over the lattice
        gray = np.clip(gray - 0.15 * (xx + yy) / (2 * size), 0, 1)
    return gray


def _gradient(size, rng):
    xx, yy = _coords(size)
    a, b = float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))
    t = (a * xx + b * yy) / size
    gray = 0.55 + 0.4 * np.sin(t * float(rng.uniform(2.0, 6.0))
                               + float(rng.uniform(0, 6.28)))
    if rng.random() < 0.5:  # soft radial blob
        cx, cy = rng.uniform(0, size, 2)
        r = float(rng.uniform(0.25, 0.6)) * size
        gray = gray - 0.3 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2))
    return np.clip(gray, 0.05, 1.0).astype(np.float32)


def _busy(size, rng):
    xx, yy = _coords(size)
    gray = np.full((size, size), float(rng.uniform(0.75, 0.95)), np.float32)
    for _ in range(int(rng.integers(14, 30))):
        level = float(rng.uniform(0.05, 0.85))
        kind = rng.integers(0, 3)
        if kind == 0:  # rectangle
            x0, y0 = rng.integers(0, size, 2)
            w, h = rng.integers(8, size // 2, 2)
            gray[y0:y0 + h, x0:x0 + w] = level
        elif kind == 1:  # disc / ring
            cx, cy = rng.uniform(0, size, 2)
            r = float(rng.uniform(6, size / 4))
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            region = d2 < r ** 2 if rng.random() < 0.6 else (
                (d2 < r ** 2) & (d2 > (0.7 * r) ** 2))
            gray[region] = level
        else:  # thick line segment
            x0, y0, x1, y1 = rng.uniform(0, size, 4)
            width = float(rng.uniform(1.5, 7.0))
            vx, vy = x1 - x0, y1 - y0
            tt = np.clip(((xx - x0) * vx + (yy - y0) * vy)
                         / max(vx * vx + vy * vy, 1.0), 0, 1)
            d2 = (xx - (x0 + tt * vx)) ** 2 + (yy - (y0 + tt * vy)) ** 2
            gray[d2 < width ** 2] = level
    return np.clip(gray, 0, 1)


def _flat(size, rng):
    gray = np.full((size, size), float(rng.uniform(0.15, 1.0)), np.float32)
    if rng.random() < 0.5:  # two flat regions, hard edge
        cut = int(rng.integers(size // 4, 3 * size // 4))
        level = float(rng.uniform(0.1, 1.0))
        if rng.random() < 0.5:
            gray[:, cut:] = level
        else:
            gray[cut:, :] = level
    return gray


_BACKGROUNDS = {"screentone": _screentone, "gradient": _gradient,
                "busy": _busy, "flat": _flat}


def _mask_text_lines(size, rng):
    mask = np.zeros((size, size), np.float32)
    line_h = int(rng.integers(10, 24))
    gap = int(rng.integers(6, 20))
    x_margin = int(rng.integers(0, size // 5))
    y = int(rng.integers(0, size // 4))
    while y + line_h < size:
        x = x_margin + int(rng.integers(0, 30))
        x_end = size - x_margin - int(rng.integers(0, 30))
        while x < x_end:  # glyph bars with word gaps
            w = int(rng.integers(4, 16))
            mask[y:y + line_h, x:min(x + w, size)] = 1.0
            x += w + int(rng.integers(2, 14))
        y += line_h + gap
        if rng.random() < 0.35:
            break
    return mask


def _mask_sfx(size, rng):
    xx, yy = _coords(size)
    mask = np.zeros((size, size), np.float32)
    for _ in range(int(rng.integers(2, 6))):
        x0, y0 = rng.uniform(0, size, 2)
        ang = float(rng.uniform(0, 6.28))
        length = float(rng.uniform(0.25, 0.8)) * size
        x1, y1 = x0 + length * math.cos(ang), y0 + length * math.sin(ang)
        width = float(rng.uniform(3.0, 10.0))  # half-width of the stroke
        vx, vy = x1 - x0, y1 - y0
        tt = np.clip(((xx - x0) * vx + (yy - y0) * vy)
                     / max(vx * vx + vy * vy, 1.0), 0, 1)
        d2 = (xx - (x0 + tt * vx)) ** 2 + (yy - (y0 + tt * vy)) ** 2
        mask[d2 < width ** 2] = 1.0
    return mask


def _mask_box(size, rng):
    mask = np.zeros((size, size), np.float32)
    for _ in range(int(rng.integers(1, 3))):
        w = int(rng.uniform(0.15, 0.5) * size)
        h = int(rng.uniform(0.15, 0.5) * size)
        x0 = int(rng.integers(0, max(size - w, 1)))
        y0 = int(rng.integers(0, max(size - h, 1)))
        mask[y0:y0 + h, x0:x0 + w] = 1.0
    return mask


_MASKS = [_mask_text_lines, _mask_sfx, _mask_box]


def make_sample(kind, size, rng):
    """Return (img HxWx3 float32 in [0,1], mask HxW float32 in {0,1})."""
    gray = _BACKGROUNDS[kind](size, rng)
    tint = rng.uniform(0.94, 1.0, 3).astype(np.float32)  # near-gray, slight tint
    img = np.clip(gray[:, :, None] * tint[None, None, :], 0, 1).astype(np.float32)
    for _ in range(20):  # keep hole fraction in a sane, varied band
        mask = _MASKS[int(rng.integers(0, len(_MASKS)))](size, rng)
        if rng.random() < 0.35:  # sometimes combine two mask styles
            mask = np.maximum(mask, _MASKS[int(rng.integers(0, len(_MASKS)))](size, rng))
        frac = float(mask.mean())
        if 0.02 <= frac <= 0.60:
            break
    return img, mask.astype(np.float32)


def train_sample(step, size, seed):
    rng = np.random.default_rng(seed * 1_000_003 + step)
    kind = TRAIN_KINDS[(step + seed) % len(TRAIN_KINDS)]
    img, mask = make_sample(kind, size, rng)
    return kind, img, mask


# --------------------------------------------------------------------------
# FFT-mag sum-ratio (numpy reference; the torch loss mirrors this exactly)
# --------------------------------------------------------------------------
def fft_mag_sum_ratio_np(out_gray, gt_gray):
    """sum|M_out-M_gt| / (sum|M_gt| + eps) on mean-centered gray crops.

    Shift-invariant (magnitude spectrum), bounded, 0 for a perfect match.
    eps floors the denominator at a mean magnitude of 1.0 (in the caller's
    intensity scale) so a near-flat GT does not make the ratio explode.
    """
    mo = np.abs(np.fft.rfft2(out_gray - out_gray.mean()))
    mg = np.abs(np.fft.rfft2(gt_gray - gt_gray.mean()))
    return float(np.abs(mo - mg).sum() / (mg.sum() + mo.size * 1.0))


def hole_bbox(mask, pad=16):
    ys, xs = np.where(mask > 0.5)
    h, w = mask.shape
    return (max(int(ys.min()) - pad, 0), min(int(ys.max()) + 1 + pad, h),
            max(int(xs.min()) - pad, 0), min(int(xs.max()) + 1 + pad, w))


# --------------------------------------------------------------------------
# Eval metrics (numpy; images float 0-255 HxWx3, mask HxW in {0,1})
# --------------------------------------------------------------------------
def _erode(mask_bool, r):
    out = mask_bool.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= np.roll(np.roll(mask_bool, dy, 0), dx, 1)
    out[:r, :] = out[-r:, :] = False
    out[:, :r] = out[:, -r:] = False
    return out


def eval_metrics(out255, gt255, mask):
    hole = mask > 0.5
    mae = float(np.abs(out255 - gt255)[hole].mean())
    use = _erode(hole, 6)
    if not use.any():
        use = hole
    best = None
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            sh = np.roll(np.roll(out255, dy, 0), dx, 1)
            v = float(np.abs(sh - gt255)[use].mean())
            if best is None or v < best[0]:
                best = (v, dx, dy)
    y0, y1, x0, x1 = hole_bbox(mask)
    og = out255[y0:y1, x0:x1].mean(axis=2)
    gg = gt255[y0:y1, x0:x1].mean(axis=2)
    return {"hole_mae": round(mae, 3),
            "best_shift_mae": round(best[0], 3),
            "best_dx": best[1], "best_dy": best[2],
            "fft_mag_rel": round(fft_mag_sum_ratio_np(og, gg), 4),
            "hole_frac": round(float(mask.mean()), 4)}


# --------------------------------------------------------------------------
# Torch model: manga-weights replica
# --------------------------------------------------------------------------
def _namespace_pkg(name, path):
    import types
    mod = types.ModuleType(name)
    mod.__path__ = [path]
    sys.modules[name] = mod
    return mod


def import_ffc(lama_repo):
    import types
    import torch
    _namespace_pkg("saicinpainting", f"{lama_repo}/saicinpainting")
    _namespace_pkg("saicinpainting.training",
                   f"{lama_repo}/saicinpainting/training")
    _namespace_pkg("saicinpainting.training.modules",
                   f"{lama_repo}/saicinpainting/training/modules")
    utils = types.ModuleType("saicinpainting.utils")
    utils.get_shape = lambda t: tuple(t.shape) if torch.is_tensor(t) else None
    sys.modules["saicinpainting.utils"] = utils
    st = types.ModuleType("saicinpainting.training.modules.spatial_transform")

    class LearnableSpatialTransformWrapper(torch.nn.Module):
        def __init__(self, *a, **k):
            super().__init__()
            raise RuntimeError("spatial transform stub must never be instantiated")

    st.LearnableSpatialTransformWrapper = LearnableSpatialTransformWrapper
    sys.modules["saicinpainting.training.modules.spatial_transform"] = st
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "saicinpainting.training.modules.ffc",
        f"{lama_repo}/saicinpainting/training/modules/ffc.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.FFCResNetGenerator


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manga_torch(onnx_path, mapping_path, lama_repo):
    """Stock arch + manga weights (named direct, BN-folded convs + Identity BN).

    Ported from 04b_ablate.py::build_manga_torch. Difference: no stock
    safetensors are loaded first -- the arch is constructed bare and every
    tensor comes from the manga ONNX. The gap assert below proves nothing
    but num_batches_tracked buffers is left at random init.
    """
    import onnx
    import torch
    from onnx import numpy_helper

    FFCResNetGenerator = import_ffc(lama_repo)
    model = FFCResNetGenerator(
        input_nc=4, output_nc=3, ngf=64, n_downsampling=3, n_blocks=18,
        add_out_act="sigmoid",
        init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0, "enable_lfu": False},
        downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0,
                                "enable_lfu": False},
        resnet_conv_kwargs={"ratio_gin": 0.75, "ratio_gout": 0.75,
                            "enable_lfu": False},
    )
    with open(mapping_path) as fh:
        anon_map = json.load(fh)["anon_map"]

    proto = onnx.load(onnx_path, load_external_data=False)
    onnx_inits = {i.name: numpy_helper.to_array(i).astype(np.float32).copy()
                  for i in proto.graph.initializer}
    del proto

    # 1) replace folded BNs with Identity (before state_dict load)
    folded_bn_paths = set()
    for anon, skey in anon_map.items():
        if skey.endswith(".bias_folded"):
            continue
        mod = skey[len("generator."):].rsplit(".weight", 1)[0]
        if ".convg2g.conv1.0" in skey:
            bn_path = mod.rsplit(".conv1.0", 1)[0] + ".conv1.1"
        elif ".convg2g.fu.conv_layer" in skey:
            bn_path = mod.rsplit(".conv_layer", 1)[0] + ".bn"
        else:
            base = mod.rsplit(".ffc.", 1)[0]
            branch = skey.split(".ffc.")[1].split(".")[0]
            bn_path = base + (".bn_l" if branch == "convl2l" else ".bn_g")
        folded_bn_paths.add(bn_path)
    for p in sorted(folded_bn_paths):
        parent = model.get_submodule(p.rsplit(".", 1)[0])
        setattr(parent, p.rsplit(".", 1)[1], torch.nn.Identity())
    print(f"folded BNs replaced with Identity: {len(folded_bn_paths)}",
          flush=True)

    # 2) state dict: named initializers + anon folded weights.
    # The anon ONNX initializer IS the manga folded weight already (the
    # exporter folded BN into it). Load it directly -- do NOT re-fold stock
    # weights here (that silently put STOCK weights in the "manga" model in
    # an earlier probe).
    sd = {}
    for name, arr in onnx_inits.items():
        if name.startswith("onnx::"):
            continue
        sd[name[len("generator."):]] = torch.from_numpy(arr)
    for anon, skey in anon_map.items():
        if skey.endswith(".bias_folded"):
            continue
        sd[skey[len("generator."):]] = torch.from_numpy(onnx_inits[anon])
    gap = set(model.state_dict()) - set(sd)
    assert all("num_batches_tracked" in k for k in gap), (
        f"unexpected gap between model keys and manga sd: {sorted(gap)[:10]}")
    print(f"state_dict gap (num_batches_tracked only): {len(gap)}", flush=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"load_state_dict: missing={len(missing)} "
          f"unexpected={len(unexpected)}", flush=True)
    assert not unexpected, unexpected
    assert all("num_batches_tracked" in k for k in missing), missing[:10]

    # 3) folded biases -> assign Parameter on the bias=False convs.
    # The anon ONNX bias initializer IS the manga folded bias already.
    n_bias = 0
    for anon, skey in anon_map.items():
        if not skey.endswith(".bias_folded"):
            continue
        wkey = skey[:-len(".bias_folded")] + ".weight"
        mod_path = wkey[len("generator."):].rsplit(".weight", 1)[0]
        conv = model.get_submodule(mod_path)
        conv.bias = torch.nn.Parameter(torch.from_numpy(onnx_inits[anon]))
        n_bias += 1
    print(f"folded biases assigned: {n_bias}", flush=True)
    model.eval()
    return model


def target_params(model):
    prefixes = ("model.17.conv2.", "model.20.", "model.21.", "model.22.")
    return [(n, p) for n, p in model.named_parameters()
            if n.startswith(prefixes)]


def make_input(img, mask):
    import torch
    gt = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)[None]))
    mm = torch.from_numpy(np.ascontiguousarray(mask[None, None]))
    x = torch.cat([gt * (1.0 - mm), mm], dim=1)
    return x, gt, mm


# --------------------------------------------------------------------------
# Loss (torch)
# --------------------------------------------------------------------------
def _luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _haar_details(x):
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    return torch_cat([(a + c - b - d) / 2.0, (a + b - c - d) / 2.0,
                      (a - b - c + d) / 2.0])


def torch_cat(parts):
    import torch
    return torch.cat(parts, dim=1)


_SCHARR = None


def compute_loss(out, gt, mask, w_fft):
    """Return (total, components dict of floats). Batch 1 assumed."""
    import torch
    import torch.nn.functional as F
    global _SCHARR
    if _SCHARR is None:
        _SCHARR = torch.tensor([[-3., 0., 3.], [-10., 0., 10.],
                                [-3., 0., 3.]]) / 32.0
    diff = (out - gt).abs()
    hole = mask.clamp(0, 1)
    valid = 1.0 - hole
    l_hole = (diff * hole).sum() / (hole.sum().clamp(min=1.0) * 3)
    l_valid = (diff * valid).sum() / (valid.sum().clamp(min=1.0) * 3)
    l_wave = (_haar_details(_luma(out)) - _haar_details(_luma(gt))).abs().mean()
    kx = _SCHARR.view(1, 1, 3, 3)
    ky = _SCHARR.t().contiguous().view(1, 1, 3, 3)
    lo, lg = _luma(out), _luma(gt)
    l_edge = sum(
        (F.conv2d(F.pad(lo, (1, 1, 1, 1), mode="replicate"), k)
         - F.conv2d(F.pad(lg, (1, 1, 1, 1), mode="replicate"), k)).abs().mean()
        for k in (kx, ky))
    # FFT-mag SUM-RATIO, hole bbox + padding only. Never per-bin-mean.
    y0, y1, x0, x1 = hole_bbox(mask[0, 0].detach().numpy())
    co = lo[0, 0, y0:y1, x0:x1]
    cg = lg[0, 0, y0:y1, x0:x1]
    m_out = torch.fft.rfft2(co - co.mean()).abs()
    m_gt = torch.fft.rfft2(cg - cg.mean()).abs()
    # eps mirrors fft_mag_sum_ratio_np in [0,1] intensity scale:
    # mean-magnitude floor 1/255.
    l_fft_raw = (m_out - m_gt).abs().sum() / (
        m_gt.sum() + m_out.numel() / 255.0)
    # Smoke run 48757466819 exposed a flat-hole pathology: a constant GT
    # has ~zero spectral energy, so even the sum-ratio reached 23.8-33.1
    # and swamped every other term. The lattice term is only meaningful
    # when the GT hole actually carries texture; gate near-flat holes to
    # L1/wavelet/edge, and cap pathological low-energy cases at 5.
    fft_gated = bool(float(cg.detach().std()) < 0.01)
    if fft_gated:
        l_fft = torch.zeros_like(l_fft_raw)
    else:
        l_fft = torch.clamp(l_fft_raw, max=5.0)
    total = l_hole + l_valid + l_wave + l_edge + w_fft * l_fft
    comps = {"hole": float(l_hole), "valid": float(l_valid),
             "wavelet": float(l_wave), "edge": float(l_edge),
             "fft_sum_ratio": float(l_fft),
             "fft_sum_ratio_raw": float(l_fft_raw),
             "fft_gated_flat": fft_gated, "w_fft": w_fft,
             "total": float(total)}
    return total, comps


# --------------------------------------------------------------------------
# Eval / checkpoint helpers
# --------------------------------------------------------------------------
def run_eval(model, size, out_dir, tag, save_png=True):
    import torch
    results = {}
    for name, kind, seed in EVAL_CASES:
        rng = np.random.default_rng(seed)
        img, mask = make_sample(kind, size, rng)
        x, gt, mm = make_input(img, mask)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(x)
        dt = time.perf_counter() - t0
        out255 = np.clip(out[0].numpy().transpose(1, 2, 0), 0, 1) * 255.0
        gt255 = img * 255.0
        m = eval_metrics(out255, gt255, mask)
        m["fwd_s"] = round(dt, 3)
        results[name] = m
        print(f"[eval:{tag}] {name:14s} hole_mae={m['hole_mae']:8.3f} "
              f"shift_mae={m['best_shift_mae']:8.3f} "
              f"fft_rel={m['fft_mag_rel']:.4f} hole={m['hole_frac']:.3f}",
              flush=True)
        if save_png:
            from PIL import Image
            Image.fromarray(np.rint(out255).astype(np.uint8)).save(
                os.path.join(out_dir, f"eval_{name}_{tag}.png"))
            if tag == "before":  # gt/mask once, for eye-check context
                Image.fromarray(np.rint(gt255).astype(np.uint8)).save(
                    os.path.join(out_dir, f"eval_{name}_gt.png"))
                Image.fromarray((mask * 255).astype(np.uint8)).save(
                    os.path.join(out_dir, f"eval_{name}_mask.png"))
    return results


def save_checkpoint(path, model, opt, step, config, history):
    import torch
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "step": step, "config": config, "history": history}, tmp)
    os.replace(tmp, path)  # atomic: a killed leg never leaves a torn ckpt
    print(f"checkpoint saved: {path} (step {step}, "
          f"{os.path.getsize(path) / 1e6:.0f} MB)", flush=True)


def lr_at(global_step, horizon, lr, lr_min):
    t = min(global_step, horizon) / max(horizon, 1)
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * t))


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def setup_model(args):
    import torch
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(max(1, min(args.threads, 4)))
    except RuntimeError:
        pass  # already set / parallel work started
    torch.manual_seed(args.seed)
    if not args.skip_sha_check:
        digest = sha256_file(args.onnx)
        print(f"onnx sha256: {digest}", flush=True)
        assert digest == args.onnx_sha256, (
            f"ONNX sha256 mismatch: {digest} != {args.onnx_sha256}")
    t0 = time.perf_counter()
    model = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    print(f"build: {time.perf_counter() - t0:.1f}s rss_MB={rss_mb():.1f}",
          flush=True)
    total = sum(p.numel() for p in model.parameters())
    tgt = target_params(model)
    n_tgt = sum(p.numel() for _, p in tgt)
    print(f"params total={total} target={n_tgt} ({100 * n_tgt / total:.1f}%) "
          f"target_tensors={len(tgt)}", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    for _, p in tgt:
        p.requires_grad = True
    model.eval()  # BN frozen; only target params take gradients
    return model, tgt, {"total": total, "target": n_tgt,
                        "target_tensors": len(tgt)}


def train_step(model, opt, step, size, seed, w_fft):
    kind, img, mask = train_sample(step, size, seed)
    x, gt, mm = make_input(img, mask)
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    out = model(x)
    loss, comps = compute_loss(out, gt, mm, w_fft)
    loss.backward()
    opt.step()
    comps.update({"step": step, "kind": kind, "size": size,
                  "hole_frac": round(float(mask.mean()), 4),
                  "time_s": round(time.perf_counter() - t0, 3),
                  "rss_mb": round(rss_mb(), 1)})
    return comps


def median_excl_first(times):
    if not times:
        return None
    return float(np.median(times[1:])) if len(times) > 1 else float(times[0])


def run_smoke(args):
    import torch
    os.makedirs(args.out, exist_ok=True)
    model, tgt, params = setup_model(args)
    opt = torch.optim.AdamW([p for _, p in tgt], lr=args.lr)
    res = {"mode": "smoke", "params": params, "threads": args.threads,
           "lr": args.lr, "w_fft": args.w_fft, "seed": args.seed,
           "data": "synthetic-only (see module docstring)"}
    kind, img, mask = train_sample(0, 512, args.seed)
    x, gt, mm = make_input(img, mask)
    fwd_times = []
    for i in range(2):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x)
        fwd_times.append(round(time.perf_counter() - t0, 3))
        print(f"[fwd512] run{i + 1}: {fwd_times[-1]:.2f}s "
              f"rss_MB={rss_mb():.1f}", flush=True)
    res["fwd512_s"] = fwd_times
    for size, n, key in ((512, args.steps, "train512"),
                         (256, args.steps256, "train256")):
        rows = []
        for i in range(n):
            row = train_step(model, opt, i, size, args.seed, args.w_fft)
            rows.append(row)
            print(f"[{key}] step{i + 1}/{n}: {row['time_s']:.2f}s "
                  f"loss={row['total']:.4f} hole={row['hole']:.4f} "
                  f"fft={row['fft_sum_ratio']:.4f} kind={row['kind']} "
                  f"rss_MB={row['rss_mb']:.1f}", flush=True)
        times = [r["time_s"] for r in rows]
        med = median_excl_first(times)
        res[key] = {"steps": rows, "median_excl_step1_s": med,
                    "peak_rss_mb": round(rss_mb(), 1)}
        print(f"[{key}] median(excl step1)={med:.2f}s/step "
              f"peak_rss_MB={rss_mb():.1f}", flush=True)
    res["peak_rss_mb"] = round(rss_mb(), 1)
    with open(os.path.join(args.out, "smoke_results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print("DONE smoke", flush=True)
    return res



def run_train(args):
    import torch
    os.makedirs(args.out, exist_ok=True)
    model, tgt, params = setup_model(args)
    opt = torch.optim.AdamW([p for _, p in tgt], lr=args.lr)
    start_step = 0
    history = []
    if args.resume:
        # Own artifact from a previous leg of this same workflow.
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        assert not unexpected, unexpected
        assert all("num_batches_tracked" in k for k in missing), missing[:10]
        opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))
        print(f"resumed from {args.resume}: step={start_step} "
              f"history_rows={len(history)}", flush=True)
    horizon = args.schedule_steps or (start_step + args.steps)
    config = {"mode": "train", "lr": args.lr, "lr_min": args.lr_min,
              "w_fft": args.w_fft, "seed": args.seed,
              "threads": args.threads, "size": 512, "batch": 1,
              "steps_this_leg": args.steps, "start_step": start_step,
              "schedule_horizon": horizon,
              "checkpoint_every": args.checkpoint_every,
              "params": params,
              "data": "synthetic-only (see module docstring)",
              "target": "model.17.conv2 + model.20/21/22, rest frozen, "
                        "model.eval()"}
    print(f"config: {json.dumps(config)}", flush=True)

    eval_before = run_eval(model, 512, args.out, "before")
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    ckpt_path = os.path.join(args.out, "checkpoint_latest.pt")
    rows = []
    with open(metrics_path, "a") as mf:
        for i in range(args.steps):
            step = start_step + i
            lr_now = lr_at(step, horizon, args.lr, args.lr_min)
            for group in opt.param_groups:
                group["lr"] = lr_now
            row = train_step(model, opt, step, 512, args.seed, args.w_fft)
            row["lr"] = lr_now
            rows.append(row)
            history.append(row)
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            print(f"[train] step{step + 1}/{horizon} "
                  f"(leg {i + 1}/{args.steps}): {row['time_s']:.2f}s "
                  f"loss={row['total']:.4f} hole={row['hole']:.4f} "
                  f"valid={row['valid']:.4f} wave={row['wavelet']:.4f} "
                  f"edge={row['edge']:.4f} fft={row['fft_sum_ratio']:.4f} "
                  f"lr={lr_now:.2e} kind={row['kind']} "
                  f"rss_MB={row['rss_mb']:.1f}", flush=True)
            done = step + 1
            if args.checkpoint_every and done % args.checkpoint_every == 0:
                save_checkpoint(ckpt_path, model, opt, done, config, history)
    final_step = start_step + args.steps
    save_checkpoint(ckpt_path, model, opt, final_step, config, history)
    eval_after = run_eval(model, 512, args.out, "after")
    times = [r["time_s"] for r in rows]
    summary = {"config": config, "final_step": final_step,
               "median_excl_step1_s": median_excl_first(times),
               "peak_rss_mb": round(rss_mb(), 1),
               "eval_before": eval_before, "eval_after": eval_after,
               "loss_first": rows[0]["total"] if rows else None,
               "loss_last": rows[-1]["total"] if rows else None}
    with open(os.path.join(args.out, "train_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("DONE train", flush=True)
    return summary


# --------------------------------------------------------------------------
# Self-test (numpy only): loss form + data generator shapes
# --------------------------------------------------------------------------
def self_test():
    rng = np.random.default_rng(0)
    img, mask = make_sample("screentone", 512, rng)
    gray = img.mean(axis=2) * 255.0
    perfect = fft_mag_sum_ratio_np(gray, gray)
    shifted = fft_mag_sum_ratio_np(np.roll(gray, 3, axis=1), gray)
    noise = np.clip(gray + rng.normal(0, 0.05 * 255, gray.shape), 0, 255)
    noisy = fft_mag_sum_ratio_np(noise, gray)
    flat = fft_mag_sum_ratio_np(np.full_like(gray, 128.0), gray)
    print(f"fft sum-ratio: perfect={perfect:.6f} shift3={shifted:.6f} "
          f"noise5%={noisy:.4f} flat={flat:.4f}")
    assert perfect == 0.0
    assert shifted < 0.05, "sum-ratio must be (near) shift-invariant"
    assert math.isfinite(noisy) and noisy < 100, "must not explode like per-bin-mean"
    assert math.isfinite(flat)
    for kind in ("screentone", "gradient", "busy", "flat"):
        for size in (512, 256):
            im, mk = make_sample(kind, size, np.random.default_rng(7))
            assert im.shape == (size, size, 3) and mk.shape == (size, size)
            assert im.dtype == np.float32 and mk.dtype == np.float32
            assert 0.0 <= im.min() and im.max() <= 1.0
            assert set(np.unique(mk)) <= {0.0, 1.0}
            assert 0.02 <= mk.mean() <= 0.60, (kind, size, mk.mean())
    # determinism: same (seed, step) -> identical sample
    k1, i1, m1 = train_sample(5, 256, 0)
    k2, i2, m2 = train_sample(5, 256, 0)
    assert k1 == k2 and np.array_equal(i1, i2) and np.array_equal(m1, m2)
    # eval metrics on a perfect output
    m = eval_metrics(gray[:, :, None].repeat(3, 2),
                     gray[:, :, None].repeat(3, 2), mask)
    assert m["hole_mae"] == 0.0 and m["fft_mag_rel"] == 0.0, m
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx",
                    help="production manga LaMa ONNX (HF ogkalu/lama-manga-onnx-dynamic)")
    ap.add_argument("--onnx-sha256", default=DEFAULT_ONNX_SHA256)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--mapping", default=os.path.join(HERE, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo",
                    help="advimman/lama clone (model code only)")
    ap.add_argument("--steps", type=int, default=10,
                    help="smoke: train512 steps; train: steps this leg")
    ap.add_argument("--steps256", type=int, default=5,
                    help="smoke only: train256 steps")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--schedule-steps", type=int, default=0,
                    help="cosine horizon in global steps (0 = start+steps)")
    ap.add_argument("--w-fft", type=float, default=0.08)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="",
                    help="checkpoint .pt from a previous leg")
    ap.add_argument("--out", default="lama-train-out")
    ap.add_argument("--self-test", action="store_true",
                    help="numpy-only loss/data checks, then exit")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    print(f"mode={args.mode} threads={args.threads} lr={args.lr} "
          f"w_fft={args.w_fft} seed={args.seed} "
          f"loadavg={open('/proc/loadavg').read().strip() if os.path.exists('/proc/loadavg') else 'n/a'}",
          flush=True)
    if args.mode == "smoke":
        run_smoke(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
