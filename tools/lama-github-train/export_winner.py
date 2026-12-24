#!/usr/bin/env python3
"""Export the LaMa Agnes-leg winner to ONNX (step4500 + alpha1.25 + B-combo).

Reproduces eval_gate.py's winner construction exactly, without re-running
the full gate:

  ORIG  = production manga weights (rebuilt from lama-manga-dynamic.onnx)
  BASE  = tensors where the base checkpoint (ft1000) differs from ORIG
  CK    = tensors in BASE, or differing from (BASE or ORIG), in the winner
          checkpoint (step4500); absent tensors default to base_of(k)
  w[k]  = base_of(k) + alpha * (CK[k] - base_of(k))   for k in BASE | CK
  B-combo: FFC global-branch channels x2 (early blocks 5-10 top128 +
  mid blocks 11-16 top32 by selectivity ratio, screen_hole >= 5).
  Torch checks use forward hooks; the export folds a ChannelScale
  after act_g (identical numerics, verified before export).

ONNX export route (torch 2.5.1, opset 17, TorchScript exporter):
eval_gate.py's export failed with "fft_rfftn symbolic: rfftn() takes 4
positional arguments but 5 were given". Root causes fixed here:
  1. aten::fft_rfftn is (self, s, dim, norm) -- the old symbolic missed
     the `s` argument.
  2. `norm` arrives as the string "ortho", not an int.
  3. ONNX DFT requires a trailing complex dim (1 real / 2 complex) and
     axis in [-r, -2]; the old symbolic fed the raw 4D tensor with
     axis=-1. Here: Unsqueeze(-1) -> DFT(axis=-2, onesided) ->
     DFT(axis=-3); inverse mirrors with a final Squeeze(-1).
  4. aten::real / aten::imag / aten::complex (used by FFC's
     SpectralTransform) have no opset-17 symbolics; registered here as
     Slice/Squeeze and Unsqueeze/Concat on the trailing-2 layout.
  Ortho scaling: ONNX DFT forward is unscaled, inverse divides by N
  per axis; explicit 1/sqrt(H*W) (forward) / sqrt(H*W) (inverse)
  factors are applied from the runtime shape. Inverse onesided DFT
  infers even W = 2*(W2-1), which holds for /16-padded app inputs
  (bottleneck W = input/8, even).

Parity gates (all on eval_cases/synth/screentone_s40, prep = scale to
512 + pad /16, MAE over hole pixels vs GT):
  - stack_ref sanity: ORIG + 1.25*(BASE-ORIG) + B-combo == 25.58
  - winner torch (hooked): 24.33
  - folded torch vs hooked torch raw output: ~0
  - exported ONNX (onnxruntime): 24.33 +/- 0.5, raw diff vs torch small
Any gate failure exits nonzero; numbers land in parity.json.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPECTED_STACK_S40 = 25.58
EXPECTED_WINNER_S40 = 24.33


def log(*a):
    print(f"[export-winner {time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------------------------------------------------------
# Image helpers (same definitions as eval_gate.py: BGR uint8, PIL resize)
# --------------------------------------------------------------------------
def load_bgr(path):
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return rgb[:, :, ::-1].copy()


def load_gray(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"))


def _resize(img, nw, nh, resample):
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((nw, nh), resample))


def prep_canvas(bgr, mask, max_side=512):
    from PIL import Image
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    if (nh, nw) != (h, w):
        img_r = _resize(bgr, nw, nh, Image.BILINEAR)
        m_r = (_resize((mask > 127).astype(np.float32), nw, nh, Image.BOX)
               > 0.0).astype(np.uint8) * 255
    else:
        img_r, m_r = bgr, (mask > 127).astype(np.uint8) * 255
    ch = max(16, ((nh + 15) // 16) * 16)
    cw = max(16, ((nw + 15) // 16) * 16)
    py, px = (ch - nh) // 2, (cw - nw) // 2
    canvas = np.pad(img_r, ((py, ch - nh - py), (px, cw - nw - px), (0, 0)),
                    mode="edge")
    mcanvas = np.pad(m_r, ((py, ch - nh - py), (px, cw - nw - px)),
                     mode="edge")
    return canvas, mcanvas, (py, px, nh, nw, h, w)


def unpad(painted, geom):
    from PIL import Image
    py, px, nh, nw, h, w = geom
    crop = painted[py:py + nh, px:px + nw]
    if (nh, nw) != (h, w):
        crop = _resize(crop, w, h, Image.BICUBIC)
    return crop


def synth_mae(out, gt, mask):
    hole = mask > 127
    return round(float(np.abs(out.astype(np.float32)
                              - gt.astype(np.float32))[hole].mean()), 2)


def canvas_tensors(canvas, mcanvas):
    rgb = canvas[:, :, ::-1]
    img = np.ascontiguousarray(
        (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    mm = np.ascontiguousarray(
        (mcanvas > 127).astype(np.float32)[None, None])
    return img, mm


def painted_from_raw(raw, geom):
    arr = raw[0].transpose(1, 2, 0)
    painted_rgb = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    return unpad(painted_rgb[:, :, ::-1].copy(), geom)


# --------------------------------------------------------------------------
# B-combo (mul_merge.bcombo_map, same rule as eval_gate.py)
# --------------------------------------------------------------------------
def bcombo_map(sel_csv):
    rows = list(csv.DictReader(open(sel_csv)))
    for r in rows:
        r["channel"] = int(r["channel"])
        r["block"] = int(r["ffc"].split(".")[1])
        for kk in ("screen_hole", "ratio"):
            r[kk] = float(r[kk]) if r[kk] not in ("", "None") else None
    good = sorted([r for r in rows
                   if r["ratio"] is not None and r["screen_hole"] >= 5],
                  key=lambda r: -r["ratio"])
    m = defaultdict(list)
    for lo, hi, k in [(5, 10, 128), (11, 16, 32)]:
        for r in [r for r in good if lo <= r["block"] <= hi][:k]:
            m[r["ffc"]].append(r["channel"])
    return dict(m)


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


# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------
def load_sd(path):
    import torch
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False,
                        mmap=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck:
        return ck["model"], ck.get("step")
    return ck, None


def max_diff(a, b):
    return float((a.float() - b.float()).abs().max() or 0)


# --------------------------------------------------------------------------
# ONNX FFT symbolics (fixed; see module docstring)
# --------------------------------------------------------------------------
def _register_fft_symbolics():
    import torch
    from torch.onnx import symbolic_helper

    def _const(g, t):
        return g.op("Constant", value_t=t)

    def _norm(normalized):
        if isinstance(normalized, int):
            return normalized
        try:
            v = symbolic_helper._get_const(normalized, "s", "norm")
            return {"backward": 0, "ortho": 1, "forward": 2}[v]
        except Exception:
            return symbolic_helper._get_const(normalized, "i", "norm")

    def _hw(g, shape_src, from_spectrum=False):
        shape = g.op("Shape", shape_src)
        two = _const(g, torch.tensor([2]))
        three = _const(g, torch.tensor([3]))
        one = _const(g, torch.tensor([1]))
        h = g.op("Gather", shape, two, axis_i=0)
        w = g.op("Gather", shape, three, axis_i=0)
        if from_spectrum:
            w = g.op("Mul", g.op("Sub", w, one), two)
        return g.op("Cast", g.op("Mul", h, w), to_i=1)

    def rfftn(g, input, s, dim, normalized):
        norm = _norm(normalized)
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        x = g.op("Unsqueeze", input, axes)
        d = g.op("DFT", x, axis_i=-2, onesided_i=1, inverse_i=0)
        out = g.op("DFT", d, axis_i=-3, onesided_i=0, inverse_i=0)
        if norm == 1:
            out = g.op("Mul", out,
                       g.op("Reciprocal", g.op("Sqrt", _hw(g, input))))
        elif norm == 2:
            out = g.op("Mul", out, g.op("Reciprocal", _hw(g, input)))
        return out

    def irfftn(g, input, s, dim, normalized):
        norm = _norm(normalized)
        d = g.op("DFT", input, axis_i=-3, onesided_i=0, inverse_i=1)
        # ORT (<=1.20, the app pin) rejects DFT onesided+inverse together,
        # so rebuild the full spectrum by conjugate symmetry and run a
        # plain inverse DFT: full = [X0..X_{W2-1}, conj(X_{W2-2}..X_1)]
        # along the W axis (even W = 2*(W2-1), true for /16-padded inputs).
        shape = g.op("Shape", d)
        w2 = g.op("Gather", shape, _const(g, torch.tensor([3])), axis_i=0)
        starts = g.op("Sub", w2, _const(g, torch.tensor([2])))
        rev = g.op("Slice", d, starts, _const(g, torch.tensor([0])),
                   _const(g, torch.tensor([3])),
                   _const(g, torch.tensor([-1])))
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        re = g.op("Slice", rev, _const(g, torch.tensor([0])),
                  _const(g, torch.tensor([1])), axes)
        im = g.op("Slice", rev, _const(g, torch.tensor([1])),
                  _const(g, torch.tensor([2])), axes)
        conj_rev = g.op("Concat", re, g.op("Neg", im), axis_i=-1)
        full = g.op("Concat", d, conj_rev, axis_i=3)
        out = g.op("DFT", full, axis_i=-2, onesided_i=0, inverse_i=1)
        if norm == 1:
            out = g.op("Mul", out, g.op("Sqrt", _hw(g, input, True)))
        elif norm == 2:
            out = g.op("Mul", out, _hw(g, input, True))
        # plain inverse DFT returns complex (trailing 2, imag ~ 0): take real
        real = g.op("Slice", out, _const(g, torch.tensor([0])),
                    _const(g, torch.tensor([1])), axes)
        return g.op("Squeeze", real, axes)

    def _slice_last(g, input, idx):
        starts = _const(g, torch.tensor([idx], dtype=torch.long))
        ends = _const(g, torch.tensor([idx + 1], dtype=torch.long))
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        s = g.op("Slice", input, starts, ends, axes)
        return g.op("Squeeze", s, axes)

    def real_sym(g, input):
        return _slice_last(g, input, 0)

    def imag_sym(g, input):
        return _slice_last(g, input, 1)

    def complex_sym(g, real, imag):
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        r = g.op("Unsqueeze", real, axes)
        i = g.op("Unsqueeze", imag, axes)
        return g.op("Concat", r, i, axis_i=-1)

    torch.onnx.register_custom_op_symbolic("aten::fft_rfftn", rfftn, 17)
    torch.onnx.register_custom_op_symbolic("aten::fft_irfftn", irfftn, 17)
    torch.onnx.register_custom_op_symbolic("aten::real", real_sym, 17)
    torch.onnx.register_custom_op_symbolic("aten::imag", imag_sym, 17)
    torch.onnx.register_custom_op_symbolic("aten::complex", complex_sym, 17)


def _register_fft_symbolics_matmul():
    """Opset-18 FFT symbolics via runtime-shape DFT matrices + MatMul.

    The opset-17 DFT route is correct but slow in ORT (the winner ONNX
    ran ~3.55x slower than the stack's MatMul-based export). Here every
    DFT is decomposed into cos/sin matrices built in-graph from the
    runtime H/W (Range -> outer product -> Cos/Sin), so dynamic shapes
    keep working and the heavy work lands on MatMul kernels.

    Math (trailing complex dim = 2, even W = 2*(W2-1) as in the DFT
    route; /16-padded app inputs guarantee even W):
      forward  X[k] = sum_n x[n] * exp(-2pi i k n / N)
      inverse  x[n] = (1/N) sum_k X[k] * exp(+2pi i k n / N)
    C[m,j] = cos(2pi m j / N), S[m,j] = sin(2pi m j / N) (both symmetric).
    Norm handling mirrors the DFT route: base = backward (forward
    unscaled, inverse 1/N per axis); ortho rescales by 1/sqrt(HW) /
    sqrt(HW); forward-norm by 1/(HW) / (HW).
    """
    import math as _math

    import torch
    from torch.onnx import symbolic_helper

    def _const(g, t):
        return g.op("Constant", value_t=t)

    def _norm(normalized):
        if isinstance(normalized, int):
            return normalized
        try:
            v = symbolic_helper._get_const(normalized, "s", "norm")
            return {"backward": 0, "ortho": 1, "forward": 2}[v]
        except Exception:
            return symbolic_helper._get_const(normalized, "i", "norm")

    def _dim(g, src, idx):
        shape = g.op("Shape", src)
        return g.op("Gather", shape, _const(g, torch.tensor(idx)), axis_i=0)

    def _dim1(g, src, idx):
        shape = g.op("Shape", src)
        return g.op("Gather", shape, _const(g, torch.tensor([idx])), axis_i=0)

    def _range_f(g, n):
        zero = _const(g, torch.tensor(0, dtype=torch.long))
        one = _const(g, torch.tensor(1, dtype=torch.long))
        r = g.op("Range", zero, n, one)
        return g.op("Cast", r, to_i=1)

    def _mats(g, rows, cols, denom):
        k = _range_f(g, rows)
        n = _range_f(g, cols)
        kc = g.op("Unsqueeze", k, _const(g, torch.tensor([1], dtype=torch.long)))
        nr = g.op("Unsqueeze", n, _const(g, torch.tensor([0], dtype=torch.long)))
        prod = g.op("Mul", kc, nr)
        ang = g.op("Div",
                   g.op("Mul", prod,
                        _const(g, torch.tensor(2.0 * _math.pi))),
                   g.op("Cast", denom, to_i=1))
        return g.op("Cos", ang), g.op("Sin", ang)

    def _hw_f(g, h, w):
        return g.op("Mul", g.op("Cast", h, to_i=1), g.op("Cast", w, to_i=1))

    def _t(g, x):
        return g.op("Transpose", x, perm_i=[1, 0])

    def rfftn(g, input, s, dim, normalized):
        norm = _norm(normalized)
        h = _dim(g, input, 2)
        w = _dim(g, input, 3)
        two = _const(g, torch.tensor(2, dtype=torch.long))
        one = _const(g, torch.tensor(1, dtype=torch.long))
        w2 = g.op("Add", g.op("Div", w, two), one)
        cw, sw = _mats(g, w2, w, w)
        xr = g.op("MatMul", input, _t(g, cw))
        xi = g.op("Neg", g.op("MatMul", input, _t(g, sw)))
        ch, sh = _mats(g, h, h, h)
        yr = g.op("Add", g.op("MatMul", ch, xr), g.op("MatMul", sh, xi))
        yi = g.op("Sub", g.op("MatMul", ch, xi), g.op("MatMul", sh, xr))
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        out = g.op("Concat", g.op("Unsqueeze", yr, axes),
                   g.op("Unsqueeze", yi, axes), axis_i=-1)
        if norm == 1:
            out = g.op("Mul", out,
                       g.op("Reciprocal", g.op("Sqrt", _hw_f(g, h, w))))
        elif norm == 2:
            out = g.op("Mul", out, g.op("Reciprocal", _hw_f(g, h, w)))
        return out

    def irfftn(g, input, s, dim, normalized):
        norm = _norm(normalized)
        h = _dim(g, input, 2)
        w2 = _dim(g, input, 3)
        two = _const(g, torch.tensor(2, dtype=torch.long))
        one = _const(g, torch.tensor(1, dtype=torch.long))
        w = g.op("Mul", g.op("Sub", w2, one), two)
        axes = _const(g, torch.tensor([-1], dtype=torch.long))

        def _part(idx):
            sl = g.op("Slice", input,
                      _const(g, torch.tensor([idx], dtype=torch.long)),
                      _const(g, torch.tensor([idx + 1], dtype=torch.long)),
                      axes)
            return g.op("Squeeze", sl, axes)

        yr, yi = _part(0), _part(1)
        ch, sh = _mats(g, h, h, h)
        hf = g.op("Cast", h, to_i=1)
        xr = g.op("Div", g.op("Sub", g.op("MatMul", ch, yr),
                                g.op("MatMul", sh, yi)), hf)
        xi = g.op("Div", g.op("Add", g.op("MatMul", ch, yi),
                                g.op("MatMul", sh, yr)), hf)
        # conjugate-symmetry rebuild of the full W spectrum
        w2_1 = _dim1(g, input, 3)
        starts = g.op("Sub", w2_1, _const(g, torch.tensor([2], dtype=torch.long)))
        ends = _const(g, torch.tensor([0], dtype=torch.long))
        ax3 = _const(g, torch.tensor([3], dtype=torch.long))
        step = _const(g, torch.tensor([-1], dtype=torch.long))
        rev_r = g.op("Slice", xr, starts, ends, ax3, step)
        rev_i = g.op("Neg", g.op("Slice", xi, starts, ends, ax3, step))
        full_r = g.op("Concat", xr, rev_r, axis_i=3)
        full_i = g.op("Concat", xi, rev_i, axis_i=3)
        cw, sw = _mats(g, w, w, w)
        wf = g.op("Cast", w, to_i=1)
        out = g.op("Div", g.op("Sub", g.op("MatMul", full_r, cw),
                                   g.op("MatMul", full_i, sw)), wf)
        if norm == 1:
            out = g.op("Mul", out, g.op("Sqrt", _hw_f(g, h, w)))
        elif norm == 2:
            out = g.op("Mul", out, _hw_f(g, h, w))
        return out

    def _slice_last(g, input, idx):
        starts = _const(g, torch.tensor([idx], dtype=torch.long))
        ends = _const(g, torch.tensor([idx + 1], dtype=torch.long))
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        s = g.op("Slice", input, starts, ends, axes)
        return g.op("Squeeze", s, axes)

    def real_sym(g, input):
        return _slice_last(g, input, 0)

    def imag_sym(g, input):
        return _slice_last(g, input, 1)

    def complex_sym(g, real, imag):
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        r = g.op("Unsqueeze", real, axes)
        i = g.op("Unsqueeze", imag, axes)
        return g.op("Concat", r, i, axis_i=-1)

    torch.onnx.register_custom_op_symbolic("aten::fft_rfftn", rfftn, 18)
    torch.onnx.register_custom_op_symbolic("aten::fft_irfftn", irfftn, 18)
    torch.onnx.register_custom_op_symbolic("aten::real", real_sym, 18)
    torch.onnx.register_custom_op_symbolic("aten::imag", imag_sym, 18)
    torch.onnx.register_custom_op_symbolic("aten::complex", complex_sym, 18)


def export_onnx(model, bmap, out_path, opset=17, bcombo_vecs=None):
    """Fold B-combo (ChannelScale after act_g) and export dynamic ONNX.

    opset 17 = DFT symbolics (proven, slow); opset 18 = MatMul
    DFT-matrix symbolics (runtime-shape matrices, fast kernels).
    """
    import torch
    import torch.nn as nn
    if opset >= 18:
        _register_fft_symbolics_matmul()
    else:
        _register_fft_symbolics()

    class ChannelScale(nn.Module):
        def __init__(self, vec):
            super().__init__()
            self.register_buffer("vec", vec.view(1, -1, 1, 1))

        def forward(self, x):
            return x * self.vec

    for ffc, chans in bmap.items():
        mod = model.get_submodule(ffc)
        nch = (mod.bn_g.num_features if hasattr(mod.bn_g, "num_features")
               else mod.ffc.convl2g.out_channels)
        vec = torch.ones(nch)
        if bcombo_vecs and ffc in bcombo_vecs:
            learned = torch.tensor(bcombo_vecs[ffc], dtype=torch.float32)
            assert learned.shape == vec.shape, \
                f"bcombo vec {ffc}: {learned.shape} != ({nch},)"
            vec = learned
        else:
            vec[chans] = 2.0
        mod.act_g = nn.Sequential(mod.act_g, ChannelScale(vec))
    model.eval()

    class LamaWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image, mask):
            return self.m(torch.cat([image * (1.0 - mask), mask], dim=1))

    wrapper = LamaWrapper(model).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (torch.rand(1, 3, 256, 256),
             (torch.rand(1, 1, 256, 256) > 0.7).float()),
            out_path, input_names=["image", "mask"],
            output_names=["inpainted"],
            dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"},
                          "mask": {0: "batch", 2: "height", 3: "width"},
                          "inpainted": {0: "batch", 2: "height", 3: "width"}},
            opset_version=opset, do_constant_folding=True, dynamo=False)
    return wrapper


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx")
    ap.add_argument("--mapping", default=os.path.join(HERE, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo")
    ap.add_argument("--base-ckpt", required=True,
                    help="ft1000 checkpoint_latest.pt (alpha moc)")
    ap.add_argument("--ckpt", required=True,
                    help="winner checkpoint_step4500.pt")
    ap.add_argument("--alpha", type=float, default=1.25)
    ap.add_argument("--cases", default=os.path.join(HERE, "eval_cases"))
    ap.add_argument("--out", default="lama-winner-out")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opset", type=int, default=17, choices=[17, 18],
                    help="17 = DFT symbolics; 18 = MatMul DFT-matrix symbolics")
    ap.add_argument("--expected-s40", type=float, default=None,
                    help="override EXPECTED_WINNER_S40 for non-step4500 "
                         "checkpoints (parity gate still +/-0.5)")
    args = ap.parse_args()
    expected_s40 = (args.expected_s40 if args.expected_s40 is not None
                    else EXPECTED_WINNER_S40)

    import torch
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    parity = {"alpha": args.alpha, "base_ckpt": args.base_ckpt,
              "ckpt": args.ckpt, "torch": torch.__version__,
              "opset": args.opset, "expected_s40": expected_s40}

    from train_lama import build_manga_torch
    log("build model (production manga weights)")
    model = build_manga_torch(args.onnx, args.mapping, args.lama_repo)
    model.eval()
    msd0 = model.state_dict()
    model_keys = set(msd0)

    # ---- winner weight construction (eval_gate.py Phase 1) ----
    base_sd, base_step = load_sd(args.base_ckpt)
    log(f"base ckpt step={base_step}")
    BASE, ORIG = {}, {}
    for k, t in base_sd.items():
        if k not in model_keys or "num_batches_tracked" in k:
            continue
        if max_diff(t, msd0[k]) > 0:
            BASE[k] = t.detach().clone().float()
            ORIG[k] = msd0[k].detach().clone().float()
    del base_sd
    gc.collect()
    log(f"BASE tensors={len(BASE)}")

    def base_of(k):
        return BASE.get(k, ORIG[k])

    ck_sd, ck_step = load_sd(args.ckpt)
    log(f"winner ckpt step={ck_step}")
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
    gc.collect()
    tensors = sorted(set(BASE) | set(CK))
    for k in tensors:
        CK.setdefault(k, base_of(k))
    parity.update({"base_step": base_step, "ckpt_step": ck_step,
                   "base_tensors": len(BASE), "union_tensors": len(tensors)})
    log(f"union tensors={len(tensors)}")

    def set_weights(fn):
        msd = model.state_dict()
        with torch.no_grad():
            for k in tensors:
                msd[k].copy_(fn(k))

    # ---- s40 case ----
    bgr = load_bgr(os.path.join(args.cases, "synth", "screentone_s40.png"))
    mask = load_gray(os.path.join(args.cases, "synth",
                                  "screentone_s40_mask_tight.png"))
    gt = load_bgr(os.path.join(args.cases, "synth", "screentone.png"))
    canvas, mcanvas, geom = prep_canvas(bgr, mask)
    img_np, mm_np = canvas_tensors(canvas, mcanvas)
    img_t = torch.from_numpy(img_np)
    mm_t = torch.from_numpy(mm_np)
    x_t = torch.cat([img_t * (1.0 - mm_t), mm_t], dim=1)

    bmap = bcombo_map(os.path.join(args.cases, "bcombo_selectivity.csv"))
    log(f"bcombo modules={len(bmap)} "
        f"chans={sum(len(v) for v in bmap.values())}")
    handles = []

    def run_torch_raw():
        with torch.inference_mode():
            return model(x_t).numpy()

    # ---- sanity: stack_ref reproduction ----
    set_weights(lambda k: ORIG[k] + 1.25 * (base_of(k) - ORIG[k]))
    set_bcombo_hook(model, bmap, True, handles)
    stack_mae = synth_mae(painted_from_raw(run_torch_raw(), geom), gt, mask)
    parity["stack_ref_s40_torch"] = stack_mae
    log(f"stack_ref s40 torch={stack_mae} (expect {EXPECTED_STACK_S40})")
    assert abs(stack_mae - EXPECTED_STACK_S40) <= 0.15, (
        f"stack_ref reproduction off: {stack_mae} vs {EXPECTED_STACK_S40}")

    # ---- winner torch ----
    a = args.alpha
    set_weights(lambda k: base_of(k) + a * (CK[k] - base_of(k)))
    hooked_raw = run_torch_raw()
    win_mae = synth_mae(painted_from_raw(hooked_raw, geom), gt, mask)
    parity["winner_s40_torch_hooked"] = win_mae
    log(f"winner s40 torch(hooked)={win_mae} (expect {expected_s40})")
    if args.expected_s40 is not None or ck_step == 4500:
        assert abs(win_mae - expected_s40) <= 0.15, (
            f"winner reproduction off: {win_mae} vs {expected_s40}")
    set_bcombo_hook(model, bmap, False, handles)

    # ---- export (folds B-combo into the model) ----
    onnx_name = ("lama-winner-a125.onnx" if args.opset < 18
                 else "lama-winner-a125-opset18.onnx")
    onnx_path = os.path.join(args.out, onnx_name)
    wrapper = export_onnx(model, bmap, onnx_path, opset=args.opset)
    size = os.path.getsize(onnx_path)
    log(f"exported {onnx_path} {size / 1e6:.1f}MB")

    with torch.inference_mode():
        folded_raw = wrapper(img_t, mm_t).numpy()
    fold_diff = float(np.abs(folded_raw - hooked_raw).max())
    parity["folded_vs_hooked_maxdiff"] = fold_diff
    log(f"folded vs hooked maxdiff={fold_diff:.3e}")
    assert fold_diff < 1e-5, f"B-combo fold mismatch: {fold_diff}"

    import onnx
    onnx.checker.check_model(onnx_path)
    log("onnx checker PASS")

    # ---- ONNX parity ----
    import onnxruntime as ort
    parity["onnxruntime"] = ort.__version__
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_raw = sess.run(None, {"image": img_np, "mask": mm_np})[0]
    _times = []
    for _ in range(5):
        _t0 = time.perf_counter()
        sess.run(None, {"image": img_np, "mask": mm_np})
        _times.append((time.perf_counter() - _t0) * 1000.0)
    _times.sort()
    parity["ort_ms_median_s40case"] = _times[len(_times) // 2]
    log(f"ORT median {_times[len(_times) // 2]:.1f} ms (s40 case, opset {args.opset})")
    ort_mae = synth_mae(painted_from_raw(ort_raw, geom), gt, mask)
    raw_max = float(np.abs(ort_raw - folded_raw).max())
    raw_mean = float(np.abs(ort_raw - folded_raw).mean())
    parity.update({"winner_s40_onnx": ort_mae,
                   "onnx_vs_torch_raw_maxdiff": raw_max,
                   "onnx_vs_torch_raw_meandiff": raw_mean})
    log(f"winner s40 ONNX={ort_mae} raw_maxdiff={raw_max:.3e} "
        f"raw_meandiff={raw_mean:.3e}")

    # dynamic-shape smoke (non-square, /16-padded app geometry)
    rng = np.random.default_rng(0)
    img2 = rng.random((1, 3, 256, 320), dtype=np.float32)
    mm2 = (rng.random((1, 1, 256, 320)) > 0.7).astype(np.float32)
    out2 = sess.run(None, {"image": img2, "mask": mm2})[0]
    with torch.inference_mode():
        ref2 = wrapper(torch.from_numpy(img2), torch.from_numpy(mm2)).numpy()
    dyn_max = float(np.abs(out2 - ref2).max())
    parity["dynamic_256x320_maxdiff"] = dyn_max
    log(f"dynamic 256x320 maxdiff={dyn_max:.3e}")

    md5 = hashlib.md5(open(onnx_path, "rb").read()).hexdigest()
    sha = hashlib.sha256(open(onnx_path, "rb").read()).hexdigest()
    parity.update({"onnx_file": os.path.basename(onnx_path),
                   "onnx_bytes": size, "onnx_md5": md5, "onnx_sha256": sha})
    ok = (abs(ort_mae - expected_s40) <= 0.5 and raw_max < 0.02
          and dyn_max < 0.02)
    parity["parity_pass"] = bool(ok)
    with open(os.path.join(args.out, "parity.json"), "w") as fh:
        json.dump(parity, fh, indent=1)
    log(f"md5={md5} sha256={sha}")
    log(f"PARITY {'PASS' if ok else 'FAIL'}: onnx s40={ort_mae} "
        f"(expect {expected_s40} +/-0.5)")
    if not ok:
        sys.exit(1)
    log("ALL DONE")


if __name__ == "__main__":
    main()
