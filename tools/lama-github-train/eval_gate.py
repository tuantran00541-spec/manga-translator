#!/usr/bin/env python3
"""LaMa train-leg eval gate: alpha sweep + B-combo, screentone/ghost/Wudang.

Runs inside the lama-github-train workflow right after a train leg (and
locally for verification). For every checkpoint_step{N}.pt in --ckpt-dir:

  1. alpha sweep vs the base checkpoint (the resume checkpoint, e.g.
     ft1000): w = base + a*(ckpt - base) on the train-target tensors,
     B-combo hook ON (early+mid screentone-selective channels x2 on the
     FFC global branch), scored on synth screentone s40. Alphas cover
     0.875-1.5 around the known 1.0-1.375 band.
  2. Best alpha -> screentone s80, gradient s40, busy s40, LO09 ghost
     |template_corr|, and the 5 Wudang eval-only crops (clean output PNGs
     + smudge/ghost numbers; the eye verdict stays with whoever reads
     the artifact).
  3. Gate vs the current stack mốc: PASS iff s40 < 25.58 AND LO09
     |template_corr| <= 0.05. Winner = lowest s40 among PASS, else the
     lowest s40 overall (reported as FAIL).
  4. Winner exported to ONNX with B-combo folded in (ChannelScale after
     act_g), ready for an app-mode check. Export failure is recorded,
     never fatal to the eval numbers.

References measured in the same run: baseline (production manga weights),
base checkpoint plain, and stack_ref = orig + 1.25*(base-orig) + B-combo
(reproduces s40 25.58 / LO09 |t| ~0.13 when base is ft1000).

Metric definitions are ports of the rigs that produced the mốc numbers:
kiuyha-lama-untapped metrics.gt_metrics / engines.prep_canvas,
04b_ablate.best_shift_mae / fft_mag_err, s3_ghost.candidate_metrics
(template_corr, hf_energy, dark_frac), mul_merge.bcombo_map. numpy+PIL
only (no cv2): gray = 0.114B+0.587G+0.299R, resize BILINEAR/BOX in place
of cv2 INTER_AREA, Laplacian = cv2 ksize-3 kernel. Cases live in
eval_cases/ next to this script (synth GT, LO09 panel, Wudang crops,
s5 channel selectivity CSV).

Outputs in --out: eval_gate.json, eval_gate.md (step-summary table),
imgs/ (s40 + LO09 + Wudang out/trio PNGs per checkpoint at best alpha),
lama-winner-step{N}-a{alpha}.onnx.

Usage:
  eval_gate.py --ckpt-dir lama-train-out --base-ckpt resume/checkpoint_latest.pt \
      --onnx lama-manga-dynamic.onnx --lama-repo lama-repo --out lama-eval-out
  eval_gate.py --self-test          # numpy-only metric/case checks
"""
import argparse
import csv
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GATE_S40 = 25.58
GATE_TCORR = 0.05
DEFAULT_ALPHAS = [0.875, 1.0, 1.125, 1.25, 1.375, 1.5]
WUDANG_IDS = ["wudang_001_25_b1_evalonly", "wudang_001_58_b0_evalonly",
              "wudang_001_61_b3_evalonly", "wudang_001_75_b0_evalonly",
              "wudang_001_77_b0_evalonly"]


def log(*a):
    print(f"[eval-gate {time.strftime('%H:%M:%S')}]", *a, flush=True)


def _trim():
    """Return freed arenas to the OS (peak shaving on shared VMs)."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Image helpers (numpy/PIL ports of the cv2 rig; images are BGR uint8)
# --------------------------------------------------------------------------
def load_bgr(path):
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"))
    return rgb[:, :, ::-1].copy()


def load_gray(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"))


def save_bgr(path, bgr):
    from PIL import Image
    Image.fromarray(bgr[:, :, ::-1]).save(path)


def gray_of(bgr):
    b = bgr.astype(np.float64)
    return 0.114 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.299 * b[:, :, 2]


def _dilate(m, it):
    out = m.copy()
    for _ in range(it):
        p = np.pad(out, 1, mode="constant")
        out = np.maximum.reduce([p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                                 p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
                                 p[2:, :-2], p[2:, 1:-1], p[2:, 2:]])
    return out


def _erode(m, it):
    out = m.copy()
    for _ in range(it):
        p = np.pad(out, 1, mode="constant")
        out = np.minimum.reduce([p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
                                 p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
                                 p[2:, :-2], p[2:, 1:-1], p[2:, 2:]])
    return out


def _resize(img, nw, nh, resample):
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((nw, nh), resample))


def prep_canvas(bgr, mask, max_side=512):
    """Port of engines.prep_canvas: scale to max_side, pad /16 replicate."""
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


def enable_block_checkpointing(model):
    """Recompute FFC block activations in the backward-free eval forward.

    Numerically identical in eval mode (deterministic recompute; folded
    BNs are Identity, no dropout), but peak activation memory drops
    sharply -- lets the gate run on memory-shared VMs. B-combo hooks sit
    on conv submodules inside the blocks and re-fire on recompute with
    the same input, so the x2 scaling is applied exactly once per pass.
    """
    import torch
    for n in range(5, 23):
        blk = model.get_submodule(f"model.{n}")
        orig = blk.forward

        def wrapped(x, _orig=orig):
            return torch.utils.checkpoint.checkpoint(
                _orig, x, use_reentrant=False)
        blk.forward = wrapped


def run_torch(model, bgr, mask, max_side=512):
    """Port of common.run_torch: one forward, returns painted BGR + ms."""
    import torch
    canvas, mcanvas, geom = prep_canvas(bgr, mask, max_side=max_side)
    rgb = canvas[:, :, ::-1]
    img = torch.from_numpy(np.ascontiguousarray(
        (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]))
    mm = torch.from_numpy(np.ascontiguousarray(
        (mcanvas > 127).astype(np.float32)[None, None]))
    x = torch.cat([img * (1.0 - mm), mm], dim=1)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(x)
    ms = (time.perf_counter() - t0) * 1000.0
    arr = out[0].detach().numpy().transpose(1, 2, 0)
    painted_rgb = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    return unpad(painted_rgb[:, :, ::-1].copy(), geom), ms


# --------------------------------------------------------------------------
# Metrics (ports; see module docstring for sources)
# --------------------------------------------------------------------------
def synth_mae(out, gt, mask):
    hole = mask > 127
    return float(np.abs(out.astype(np.float32)
                        - gt.astype(np.float32))[hole].mean())


def best_shift_mae(out, gt, mask, max_shift=6):
    hole = (mask > 127).astype(np.float32)
    use = _erode(hole, max_shift) > 0
    if not use.any():
        use = hole > 0
    o = out.astype(np.float32)
    g = gt.astype(np.float32)
    best = None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            sh = np.zeros_like(o)
            ys = slice(max(0, dy), o.shape[0] + min(0, dy))
            xs = slice(max(0, dx), o.shape[1] + min(0, dx))
            yt = slice(max(0, -dy), o.shape[0] + min(0, -dy))
            xt = slice(max(0, -dx), o.shape[1] + min(0, -dx))
            sh[yt, xt] = o[ys, xs]
            mae = float(np.abs(sh - g)[use].mean())
            if best is None or mae < best[0]:
                best = (mae, dx, dy)
    return round(best[0], 2), best[1], best[2]


def fft_mag_err(out, gt, mask):
    ys, xs = np.where(mask > 127)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    og = gray_of(out[y0:y1, x0:x1]).astype(np.float32)
    gg = gray_of(gt[y0:y1, x0:x1]).astype(np.float32)
    mo = np.abs(np.fft.rfft2(og - og.mean()))
    mg = np.abs(np.fft.rfft2(gg - gg.mean()))
    raw = float(np.abs(mo - mg).mean())
    return round(raw / max(float(mg.mean()), 1.0), 3), round(raw, 2)


def synth_scores(out, gt, mask):
    pt, dx, dy = best_shift_mae(out, gt, mask)
    fe, fe_abs = fft_mag_err(out, gt, mask)
    return {"mae": round(synth_mae(out, gt, mask), 2), "pt_mae": pt,
            "best_dx": dx, "best_dy": dy, "fft_mag_rel": fe,
            "fft_mag_abs": fe_abs}


def pearson(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def ghost_metrics(out, inp, mask, core):
    """s3_ghost.candidate_metrics subset: template_corr + hf + dark_frac.

    template_corr: Pearson r between (ring_median_gray - out_gray) and the
    glyph-core template inside the hole; ghost = darkness ON the glyphs.
    ring_median comes from the INPUT (s3 definition)."""
    hole = mask > 127
    gray = gray_of(out)
    ring = (_dilate(hole.astype(np.float32), 3) > 0) & ~hole
    ring_med = float(np.median(gray_of(inp)[ring])) if ring.any() else 0.0
    dark_excess = ring_med - gray
    tcorr = pearson(dark_excess[hole], (core[hole] > 127).astype(np.float32))
    g = gray.astype(np.float32)
    p = np.pad(g, 1, mode="edge")
    lap = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
           - 4.0 * p[1:-1, 1:-1])
    hf = float(lap[hole].var())
    dark_frac = round(100.0 * int((gray[hole] < 110).sum())
                      / max(1, int(hole.sum())), 2)
    return {"template_corr": round(tcorr, 4),
            "abs_template_corr": round(abs(tcorr), 4),
            "hf_energy": round(hf, 1), "dark_frac_pct": dark_frac,
            "hole_gray_std": round(float(gray[hole].std()), 2)}


def lo09_mask_core(bgr):
    """common.mask_lo09 + s3_ghost.core_lo09 (white-text threshold)."""
    bi = bgr.astype(np.int32)
    mn = bi.min(axis=2)
    mx = bi.max(axis=2)
    core = ((mn > 180) & ((mx - mn) < 50)).astype(np.uint8) * 255
    mask = (_dilate((core > 0).astype(np.float32), 1) * 255).astype(np.uint8)
    return mask, core


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
def load_cases(cases_dir):
    synth = {}
    for cid, name, var in [("screentone_s40", "screentone", "s40"),
                           ("screentone_s80", "screentone", "s80"),
                           ("gradient_s40", "gradient", "s40"),
                           ("busy_s40", "busy", "s40")]:
        synth[cid] = (load_bgr(os.path.join(
            cases_dir, "synth", f"{name}_{var}.png")),
            load_gray(os.path.join(
                cases_dir, "synth", f"{name}_{var}_mask_tight.png")),
            load_bgr(os.path.join(cases_dir, "synth", f"{name}.png")))
    lo_bgr = load_bgr(os.path.join(cases_dir, "lo09", "lo09_orig.png"))
    lo_mask, lo_core = lo09_mask_core(lo_bgr)
    wudang = {}
    for pid in WUDANG_IDS:
        wudang[pid] = (load_bgr(os.path.join(cases_dir, "wudang",
                                             f"{pid}_orig.png")),
                       load_gray(os.path.join(cases_dir, "wudang",
                                              f"{pid}_mask.png")),
                       load_bgr(os.path.join(cases_dir, "wudang",
                                             f"{pid}_clean_stack.png")))
    return synth, (lo_bgr, lo_mask, lo_core), wudang


def bcombo_map(sel_csv):
    """mul_merge.bcombo_map: early(5-10) top128 + mid(11-16) top32 by ratio."""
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


# --------------------------------------------------------------------------
# Model / weights plumbing
# --------------------------------------------------------------------------
def build_manga_torch_lean(onnx_path, mapping_path, lama_repo):
    """train_lama.build_manga_torch, memory-lean: stream ONNX initializers
    straight into model params (no 204MB inits dict held beside the proto
    and the model). Same BN-fold handling, same gap asserts; each tensor
    is asserted equal to its initializer right after the copy."""
    import onnx
    import torch
    from onnx import numpy_helper
    from train_lama import import_ffc

    FFCResNetGenerator = import_ffc(lama_repo)
    model = FFCResNetGenerator(
        input_nc=4, output_nc=3, ngf=64, n_downsampling=3, n_blocks=18,
        add_out_act="sigmoid",
        init_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0,
                          "enable_lfu": False},
        downsample_conv_kwargs={"ratio_gin": 0, "ratio_gout": 0,
                                "enable_lfu": False},
        resnet_conv_kwargs={"ratio_gin": 0.75, "ratio_gout": 0.75,
                            "enable_lfu": False},
    )
    with open(mapping_path) as fh:
        anon_map = json.load(fh)["anon_map"]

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
    log(f"folded BNs replaced with Identity: {len(folded_bn_paths)}")

    msd = model.state_dict()
    filled = set()
    proto = onnx.load(onnx_path, load_external_data=False)
    inits = {i.name: i for i in proto.graph.initializer}

    def assign(skey, init_name):
        arr = numpy_helper.to_array(inits[init_name])
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        key = skey[len("generator."):]
        with torch.no_grad():
            msd[key].copy_(torch.from_numpy(np.ascontiguousarray(arr)))
        if arr.size:
            assert float(np.abs(msd[key].numpy() - arr).max()) == 0.0, key
        filled.add(key)

    for name in list(inits):
        if name.startswith("onnx::"):
            continue
        assign(name, name)
    for anon, skey in anon_map.items():
        if skey.endswith(".bias_folded"):
            continue
        assign(skey, anon)
    n_bias = 0
    for anon, skey in anon_map.items():
        if not skey.endswith(".bias_folded"):
            continue
        wkey = skey[:-len(".bias_folded")] + ".weight"
        mod_path = wkey[len("generator."):].rsplit(".weight", 1)[0]
        conv = model.get_submodule(mod_path)
        arr = numpy_helper.to_array(inits[anon])
        conv.bias = torch.nn.Parameter(
            torch.from_numpy(np.ascontiguousarray(
                arr.astype(np.float32))))
        n_bias += 1
    del proto, inits
    gap = set(msd) - filled
    assert all("num_batches_tracked" in k for k in gap), (
        f"unexpected gap: {sorted(gap)[:10]}")
    log(f"lean build: filled={len(filled)} gap(num_batches_tracked)="
        f"{len(gap)} folded biases={n_bias}")
    model.eval()
    return model


def load_sd(path):
    import torch
    try:
        # mmap: checkpoint files carry optimizer state too; page tensors in
        # lazily instead of materialising ~600MB per load
        ck = torch.load(path, map_location="cpu", weights_only=False,
                        mmap=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck:
        return ck["model"], ck.get("step")
    return ck, None


def changed_tensors(sd_a, sd_b, model_keys):
    out = []
    for k, t in sd_b.items():
        if k not in model_keys or "num_batches_tracked" in k:
            continue
        if k not in sd_a:
            continue
        if float((t.float() - sd_a[k].float()).abs().max() or 0) > 0:
            out.append(k)
    return out


class Evaluator:
    def __init__(self, model, synth, lo09, wudang, bmap, imgs_dir):
        self.model = model
        self.synth = synth
        self.lo09 = lo09
        self.wudang = wudang
        self.bmap = bmap
        self.imgs_dir = imgs_dir
        self._handles = []

    def set_hook(self, on):
        for h in self._handles:
            h.remove()
        self._handles = []
        if not on:
            return
        for ffc, chans in self.bmap.items():
            mod = self.model.get_submodule(ffc)

            def mk(chans=chans):
                def h(mod, inp, out):
                    xl, xg = out
                    xg2 = xg.clone()
                    xg2[:, chans] *= 2.0
                    return (xl, xg2)
                return h
            self._handles.append(mod.register_forward_hook(mk()))

    def synth_case(self, cid):
        bgr, mask, gt = self.synth[cid]
        out, ms = run_torch(self.model, bgr, mask)
        s = synth_scores(out, gt, mask)
        s["ms"] = round(ms)
        return out, s

    def lo09_case(self):
        bgr, mask, core = self.lo09
        out, ms = run_torch(self.model, bgr, mask)
        m = ghost_metrics(out, bgr, mask, core)
        m["ms"] = round(ms)
        return out, m

    def wudang_case(self, pid, tag, save=True):
        orig, mask, stack = self.wudang[pid]
        out, ms = run_torch(self.model, orig, mask)
        core = (_erode((mask > 127).astype(np.float32), 2) * 255).astype(
            np.uint8)
        m = ghost_metrics(out, orig, mask, core)
        m["mae_vs_stack"] = round(synth_mae(out, stack, mask), 2)
        m["ms"] = round(ms)
        if save:
            save_bgr(os.path.join(self.imgs_dir, f"wudang_{tag}_{pid}.png"),
                     out)
            trio = np.concatenate([orig, stack, out], axis=1)
            save_bgr(os.path.join(self.imgs_dir,
                                  f"wudang_{tag}_{pid}_trio.png"), trio)
        return out, m

    def full_suite(self, tag, save=True, quick=False):
        """s40/s80/gradient/busy + LO09 + Wudang x5 at current weights/hook.

        quick=True (local verification on shared VMs): gradient/busy and
        the Wudang set are skipped for references; the winner suite keeps
        Wudang. Gate numbers (s40/s80/LO09) are computed identically."""
        res = {}
        synth_ids = (("screentone_s40", "screentone_s80") if quick else
                     ("screentone_s40", "screentone_s80",
                      "gradient_s40", "busy_s40"))
        for cid in synth_ids:
            out, s = self.synth_case(cid)
            res[cid] = s
            if save and cid == "screentone_s40":
                save_bgr(os.path.join(self.imgs_dir,
                                      f"raw_{tag}_{cid}.png"), out)
            log(tag, cid, f"mae={s['mae']} pt={s['pt_mae']} "
                          f"fft={s['fft_mag_rel']} ms={s['ms']}")
            del out
            _trim()
        out, m = self.lo09_case()
        res["LO09"] = m
        if save:
            save_bgr(os.path.join(self.imgs_dir, f"raw_{tag}_LO09.png"), out)
        log(tag, "LO09", f"|t|={m['abs_template_corr']} "
                         f"dark={m['dark_frac_pct']} hf={m['hf_energy']}")
        del out
        res["wudang"] = {}
        for pid in (() if quick and tag in ("baseline", "base", "stack_ref")
                    else WUDANG_IDS):
            out, m = self.wudang_case(pid, tag, save=save)
            res["wudang"][pid] = m
            log(tag, pid, f"|t|={m['abs_template_corr']} "
                          f"dark={m['dark_frac_pct']} "
                          f"mae_vs_stack={m['mae_vs_stack']}")
            del out
        gc.collect()
        return res


def _register_fft_symbolics():
    """aten::fft_rfftn/irfftn + complex accessors -> ONNX DFT (opset 17) for torch 2.5.1."""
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
            out = g.op("Mul", out, g.op("Reciprocal", g.op("Sqrt", _hw(g, input))))
        elif norm == 2:
            out = g.op("Mul", out, g.op("Reciprocal", _hw(g, input)))
        return out

    def irfftn(g, input, s, dim, normalized):
        norm = _norm(normalized)
        d = g.op("DFT", input, axis_i=-3, onesided_i=0, inverse_i=1)
        shape = g.op("Shape", d)
        w2 = g.op("Gather", shape, _const(g, torch.tensor([3])), axis_i=0)
        starts = g.op("Sub", w2, _const(g, torch.tensor([2])))
        rev = g.op("Slice", d, starts, _const(g, torch.tensor([0])),
                   _const(g, torch.tensor([3])), _const(g, torch.tensor([-1])))
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        re = g.op("Slice", rev, _const(g, torch.tensor([0])), _const(g, torch.tensor([1])), axes)
        im = g.op("Slice", rev, _const(g, torch.tensor([1])), _const(g, torch.tensor([2])), axes)
        conj_rev = g.op("Concat", re, g.op("Neg", im), axis_i=-1)
        full = g.op("Concat", d, conj_rev, axis_i=3)
        out = g.op("DFT", full, axis_i=-2, onesided_i=0, inverse_i=1)
        if norm == 1:
            out = g.op("Mul", out, g.op("Sqrt", _hw(g, input, True)))
        elif norm == 2:
            out = g.op("Mul", out, _hw(g, input, True))
        real = g.op("Slice", out, _const(g, torch.tensor([0])), _const(g, torch.tensor([1])), axes)
        return g.op("Squeeze", real, axes)

    def _slice_last(g, input, idx):
        starts = _const(g, torch.tensor([idx], dtype=torch.long))
        ends = _const(g, torch.tensor([idx + 1], dtype=torch.long))
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        return g.op("Squeeze", g.op("Slice", input, starts, ends, axes), axes)

    def real_sym(g, input):
        return _slice_last(g, input, 0)

    def imag_sym(g, input):
        return _slice_last(g, input, 1)

    def complex_sym(g, real, imag):
        axes = _const(g, torch.tensor([-1], dtype=torch.long))
        return g.op("Concat", g.op("Unsqueeze", real, axes), g.op("Unsqueeze", imag, axes), axis_i=-1)

    torch.onnx.register_custom_op_symbolic("aten::fft_rfftn", rfftn, 17)
    torch.onnx.register_custom_op_symbolic("aten::fft_irfftn", irfftn, 17)
    torch.onnx.register_custom_op_symbolic("aten::real", real_sym, 17)
    torch.onnx.register_custom_op_symbolic("aten::imag", imag_sym, 17)
    torch.onnx.register_custom_op_symbolic("aten::complex", complex_sym, 17)


def export_winner_onnx(model, bmap, out_path):
    """Fold B-combo (ChannelScale after act_g) and export dynamic ONNX."""
    import torch
    import torch.nn as nn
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
            opset_version=17, do_constant_folding=True, dynamo=False)
    return os.path.getsize(out_path)


# --------------------------------------------------------------------------
# Gate + report
# --------------------------------------------------------------------------
def gate_row(res):
    s40 = res["screentone_s40"]["mae"]
    s80 = res["screentone_s80"]["mae"]
    tc = res["LO09"]["abs_template_corr"]
    return {"s40": s40, "s80": s80, "lo09_abs_t": tc,
            "pass": bool(s40 < GATE_S40 and tc <= GATE_TCORR)}


def wudang_summary(res):
    ws = res.get("wudang") or {}
    if not ws:
        return {"max_abs_t": None, "max_dark_frac": None,
                "mean_mae_vs_stack": None}
    return {"max_abs_t": max(m["abs_template_corr"] for m in ws.values()),
            "max_dark_frac": max(m["dark_frac_pct"] for m in ws.values()),
            "mean_mae_vs_stack": round(
                float(np.mean([m["mae_vs_stack"] for m in ws.values()])), 2)}


def build_markdown(report):
    lines = ["## LaMa eval gate (alpha + B-combo, raw torch rig)", "",
             f"Gate: s40 < {GATE_S40} AND LO09 |template_corr| <= "
             f"{GATE_TCORR}. Base (alpha mốc): "
             f"`{report['base_ckpt'] or 'production weights'}`.", "",
             "| variant | alpha | s40 | s80 | LO09 \\|t\\| | Wudang max\\|t\\| "
             "| Wudang max dark% | gate |",
             "|---|---|---|---|---|---|---|---|"]
    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    for name, r in report["references"].items():
        g = r["gate"]
        w = r["wudang_summary"]
        lines.append(
            f"| {name} (ref) | {r.get('alpha', '-')} | {g['s40']:.2f} | "
            f"{g['s80']:.2f} | {g['lo09_abs_t']:.3f} | "
            f"{fmt(w['max_abs_t'], '.3f')} "
            f"| {fmt(w['max_dark_frac'], '.2f')} | "
            f"{'PASS' if g['pass'] else 'FAIL'} |")
    for c in report["checkpoints"]:
        g = c["gate"]
        w = c["wudang_summary"]
        lines.append(
            f"| step{c['step']} | {c['best_alpha']} | {g['s40']:.2f} | "
            f"{g['s80']:.2f} | {g['lo09_abs_t']:.3f} | "
            f"{fmt(w['max_abs_t'], '.3f')} "
            f"| {fmt(w['max_dark_frac'], '.2f')} | "
            f"{'**PASS**' if g['pass'] else 'FAIL'} |")
    win = report["winner"]
    lines += ["",
              f"**Winner: step{win['step']} alpha={win['alpha']} "
              f"s40={win['s40']:.2f} — {'PASS' if win['pass'] else 'FAIL'}**"
              + (f" · ONNX: `{win['onnx']}`" if win.get("onnx") else
                 " · ONNX export: " + str(win.get("onnx_error", "skipped"))),
              "",
              "Alpha sweep (s40, B-combo on):"]
    for c in report["checkpoints"]:
        sweep = " · ".join(f"a{a}={v:.2f}" for a, v in
                            sorted(c["alpha_sweep"].items(),
                                   key=lambda kv: float(kv[0])))
        lines.append(f"- step{c['step']}: {sweep} "
                     f"(plain a1.0 s40={c['plain_s40']:.2f})")
    lines += ["",
              "Wudang 5 ca: số smudge/ghost trong eval_gate.json, ảnh "
              "orig|stack|candidate trong artifact `lama-eval-gate` — "
              "eye-check là của người đọc artifact."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Main eval
# --------------------------------------------------------------------------
def run_eval(args):
    import torch

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    imgs_dir = os.path.join(args.out, "imgs")
    os.makedirs(imgs_dir, exist_ok=True)
    synth, lo09, wudang = load_cases(args.cases)
    bmap = bcombo_map(os.path.join(args.cases, "bcombo_selectivity.csv"))
    log(f"bcombo modules={len(bmap)} "
        f"chans={sum(len(v) for v in bmap.values())}")

    log("build model (production manga weights)")
    model = build_manga_torch_lean(args.onnx, args.mapping, args.lama_repo)
    model.eval()
    if args.checkpoint_blocks:
        enable_block_checkpointing(model)
        log("activation checkpointing ON (identical numerics, lower peak)")
    _trim()
    # Phase 1 (model still pristine): clone ONLY the train-target tensors
    # of base + checkpoints. No full state_dict clone -- the VM cell OOM'd
    # on that; target tensors are ~9.3M params (~37MB) per checkpoint.
    msd0 = model.state_dict()
    model_keys = set(msd0)
    base_step = None
    BASE = {}
    if args.base_ckpt:
        base_sd, base_step = load_sd(args.base_ckpt)
        log(f"base ckpt {args.base_ckpt} step={base_step}")
        for k in changed_tensors(msd0, base_sd, model_keys):
            BASE[k] = base_sd[k].detach().clone().float()
        del base_sd
        gc.collect()

    import glob
    paths = sorted(glob.glob(os.path.join(args.ckpt_dir,
                                          "checkpoint_step*.pt")))
    if not paths:
        latest = os.path.join(args.ckpt_dir, "checkpoint_latest.pt")
        if os.path.exists(latest):
            paths = [latest]
    assert paths, f"no checkpoint_step*.pt / checkpoint_latest.pt in {args.ckpt_dir}"
    log(f"checkpoints: {[os.path.basename(p) for p in paths]}")
    only = set(args.only_steps) if args.only_steps else None

    ckpts = []
    union = set(BASE)
    for p in paths:
        sd, step = load_sd(p)
        if step is None:
            m = re.search(r"step(\d+)", os.path.basename(p))
            step = int(m.group(1)) if m else -1
        if only and step not in only:
            del sd
            continue
        ref = {k: BASE.get(k, msd0[k]) for k in sd if k in model_keys}
        here = set(BASE) | set(changed_tensors(ref, sd, model_keys))
        CK = {k: sd[k].detach().clone().float() for k in here if k in sd}
        max_nontarget = 0.0
        for k, t in sd.items():
            if k in model_keys and k not in here \
                    and "num_batches_tracked" not in k:
                d = float((t.float() - ref[k].float()).abs().max() or 0)
                max_nontarget = max(max_nontarget, d)
        del sd
        gc.collect()
        ckpts.append({"step": step, "file": os.path.basename(p), "CK": CK,
                      "max_nontarget": max_nontarget})
        union |= here
        log(f"loaded step={step} file={os.path.basename(p)} "
            f"tensors={len(here)} max_nontarget_diff={max_nontarget:.3e}")
        _trim()
    assert ckpts, "no checkpoints selected"
    tensors = sorted(union)
    ORIG = {k: msd0[k].detach().clone().float() for k in tensors}

    def base_of(k):
        return BASE.get(k, ORIG[k])

    for c in ckpts:  # a tensor absent from a CK equals base there
        for k in tensors:
            c["CK"].setdefault(k, base_of(k))

    ev = Evaluator(model, synth, lo09, wudang, bmap, imgs_dir)

    def set_weights(fn, ts):
        msd = model.state_dict()
        with torch.no_grad():
            for k in ts:
                msd[k].copy_(fn(k))

    report = {"gate": {"s40_lt": GATE_S40, "lo09_abs_t_le": GATE_TCORR},
              "base_ckpt": args.base_ckpt or None, "base_step": base_step,
              "alphas": args.alphas, "references": {}, "checkpoints": []}

    # Resume cache: each finished unit (reference suite, sweep alpha,
    # plain, checkpoint suite) is persisted immediately; a rerun after an
    # OOM/kill skips finished units instead of starting over.
    partial_path = os.path.join(args.out, "eval_gate_partial.json")
    partial = {"refs": {}, "sweeps": {}, "plains": {}, "suites": {}}
    if os.path.exists(partial_path):
        try:
            partial.update(json.load(open(partial_path)))
            log(f"resume cache: refs={list(partial['refs'])} "
                f"sweeps={list(partial['sweeps'])} "
                f"suites={list(partial['suites'])}")
        except Exception as e:
            log("resume cache unreadable, starting fresh:", e)

    def save_partial():
        tmp = partial_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(partial, fh, default=str)
        os.replace(tmp, partial_path)

    def ref_suite(name, weights_fn, hook):
        if name in partial["refs"]:
            log(f"ref {name}: cached")
            return partial["refs"][name]
        set_weights(weights_fn, tensors)
        ev.set_hook(hook)
        res = ev.full_suite(name, quick=args.quick)
        partial["refs"][name] = res
        save_partial()
        return res

    # ---- references ----
    res = ref_suite("baseline", lambda k: ORIG[k], False)
    report["references"]["baseline"] = {
        "gate": gate_row(res), "wudang_summary": wudang_summary(res),
        "detail": res}
    if args.base_ckpt:
        res = ref_suite("base", lambda k: base_of(k), False)
        report["references"]["base"] = {
            "gate": gate_row(res), "wudang_summary": wudang_summary(res),
            "detail": res}
        res = ref_suite(
            "stack_ref",
            lambda k: ORIG[k] + 1.25 * (base_of(k) - ORIG[k]), True)
        report["references"]["stack_ref_a1.25_bcombo"] = {
            "alpha": 1.25, "gate": gate_row(res),
            "wudang_summary": wudang_summary(res), "detail": res}
    ev.set_hook(False)

    # ---- checkpoints ----
    for c in ckpts:
        step = c["step"]
        CK = c["CK"]
        max_nontarget = c["max_nontarget"]
        skey = str(step)

        # alpha sweep on s40, B-combo on
        sweep = dict(partial["sweeps"].get(skey, {}))
        ev.set_hook(True)
        for a in args.alphas:
            if str(a) in sweep:
                log(f"step{step} a={a} s40={sweep[str(a)]} (cached)")
                continue
            set_weights(lambda k, a=a: base_of(k) + a * (CK[k] - base_of(k)),
                        tensors)
            out, s = ev.synth_case("screentone_s40")
            sweep[str(a)] = s["mae"]
            log(f"step{step} a={a} s40={s['mae']}")
            del out
            partial["sweeps"][skey] = sweep
            save_partial()
            _trim()
        # plain alpha=1.0 reference (no B-combo)
        if skey in partial["plains"]:
            plain_s40 = partial["plains"][skey]
            log(f"step{step} plain s40={plain_s40} (cached)")
        else:
            ev.set_hook(False)
            set_weights(lambda k: CK[k], tensors)
            out, s = ev.synth_case("screentone_s40")
            plain_s40 = s["mae"]
            del out
            partial["plains"][skey] = plain_s40
            save_partial()
            _trim()
        best_alpha = min(sweep, key=lambda a: sweep[a])
        ba = float(best_alpha)
        log(f"step{step} best alpha={ba} s40={sweep[best_alpha]} "
            f"plain={plain_s40}")
        # full suite at best alpha, B-combo on
        if skey in partial["suites"]:
            res = partial["suites"][skey]
            log(f"step{step} suite cached")
        else:
            ev.set_hook(True)
            set_weights(lambda k: base_of(k) + ba * (CK[k] - base_of(k)),
                        tensors)
            res = ev.full_suite(f"step{step}_a{ba}", quick=args.quick)
            partial["suites"][skey] = res
            save_partial()
        ev.set_hook(False)
        entry = {"step": step, "file": c["file"],
                 "alpha_sweep": sweep, "best_alpha": ba,
                 "plain_s40": plain_s40,
                 "max_nontarget_diff": max_nontarget,
                 "gate": gate_row(res),
                 "wudang_summary": wudang_summary(res), "detail": res,
                 "_CK": CK, "_tensors": tensors}
        report["checkpoints"].append(entry)
        gc.collect()

    assert report["checkpoints"], "no checkpoints evaluated"
    passing = [c for c in report["checkpoints"] if c["gate"]["pass"]]
    pool = passing or report["checkpoints"]
    winner = min(pool, key=lambda c: c["gate"]["s40"])
    win = {"step": winner["step"], "alpha": winner["best_alpha"],
           "s40": winner["gate"]["s40"], "s80": winner["gate"]["s80"],
           "lo09_abs_t": winner["gate"]["lo09_abs_t"],
           "pass": winner["gate"]["pass"], "onnx": None,
           "onnx_error": None}
    log(f"winner step{win['step']} a={win['alpha']} s40={win['s40']} "
        f"pass={win['pass']}")

    # ---- export winner ONNX (B-combo folded) ----
    if not args.skip_export:
        try:
            tensors = winner["_tensors"]
            CK = winner["_CK"]
            ba = winner["best_alpha"]
            set_weights(lambda k: base_of(k) + ba * (CK[k] - base_of(k)),
                        tensors)
            ev.set_hook(False)
            onnx_name = f"lama-winner-step{win['step']}-a{ba}.onnx"
            size = export_winner_onnx(model, bmap,
                                      os.path.join(args.out, onnx_name))
            win["onnx"] = onnx_name
            win["onnx_mb"] = round(size / 1e6, 1)
            log(f"exported {onnx_name} {win['onnx_mb']}MB")
        except Exception as e:  # export must never sink the eval numbers
            win["onnx_error"] = f"{type(e).__name__}: {e}"
            log("ONNX export failed:", win["onnx_error"])
    report["winner"] = win
    for c in report["checkpoints"]:
        c.pop("_CK", None)
        c.pop("_tensors", None)

    with open(os.path.join(args.out, "eval_gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    md = build_markdown(report)
    with open(os.path.join(args.out, "eval_gate.md"), "w") as fh:
        fh.write(md)
    print(md, flush=True)
    log("ALL DONE")
    return report


# --------------------------------------------------------------------------
# Self-test (numpy only)
# --------------------------------------------------------------------------
def self_test(cases_dir):
    synth, lo09, wudang = load_cases(cases_dir)
    bgr, mask, gt = synth["screentone_s40"]
    assert bgr.shape == gt.shape == (512, 512, 3), bgr.shape
    assert mask.shape == (512, 512)
    s = synth_scores(gt, gt, mask)
    assert s["mae"] == 0.0 and s["pt_mae"] == 0.0 and s["fft_mag_rel"] == 0.0, s
    noisy = np.clip(gt.astype(np.int32)
                    + np.random.default_rng(0).normal(0, 5, gt.shape),
                    0, 255).astype(np.uint8)
    s2 = synth_scores(noisy, gt, mask)
    assert 0 < s2["mae"] < 20, s2
    lb, lm, lc = lo09
    assert lm.shape == lb.shape[:2] and (lm > 127).sum() > 1000
    assert (lc > 127).sum() < (lm > 127).sum()
    gm = ghost_metrics(lb, lb, lm, lc)
    # input itself = full ghost; LO09 text is white-on-dark so the signed
    # corr is negative (-0.96) -- the gate reads |template_corr|
    assert gm["abs_template_corr"] > 0.9, gm
    assert len(wudang) == 5
    for pid, (o, m, st) in wudang.items():
        assert o.shape == st.shape and m.shape == o.shape[:2], pid
        assert (m > 127).any(), pid
    bmap = bcombo_map(os.path.join(cases_dir, "bcombo_selectivity.csv"))
    nch = sum(len(v) for v in bmap.values())
    assert nch == 160, (nch, {k: len(v) for k, v in bmap.items()})
    canvas, mcanvas, geom = prep_canvas(lb, lm)
    assert canvas.shape[0] % 16 == 0 and canvas.shape[1] % 16 == 0
    back = unpad(canvas, geom)
    assert back.shape == lb.shape, (back.shape, lb.shape)
    print(f"SELF-TEST PASS (bcombo chans={nch}, lo09 hole="
          f"{int((lm > 127).sum())}px, ghost-on-input tcorr="
          f"{gm['template_corr']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt-dir", default="lama-train-out")
    ap.add_argument("--base-ckpt", default="",
                    help="alpha mốc checkpoint (resume leg); empty = "
                         "production weights")
    ap.add_argument("--onnx", default="lama-manga-dynamic.onnx")
    ap.add_argument("--mapping",
                    default=os.path.join(HERE, "anon_mapping.json"))
    ap.add_argument("--lama-repo", default="lama-repo")
    ap.add_argument("--cases", default=os.path.join(HERE, "eval_cases"))
    ap.add_argument("--out", default="lama-eval-out")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--alphas", default=",".join(str(a)
                                                 for a in DEFAULT_ALPHAS))
    ap.add_argument("--only-steps", default="",
                    help="comma list of steps to evaluate (default: all)")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="reduced suites for local verification (gate "
                         "numbers identical; refs skip gradient/busy/"
                         "Wudang). Workflow runs without it.")
    ap.add_argument("--checkpoint-blocks", action="store_true",
                    help="activation-checkpoint the FFC blocks (identical "
                         "numerics, much lower fwd peak; for shared VMs)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    args.alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    args.only_steps = [int(x) for x in args.only_steps.split(",")
                       if x.strip()] or None
    if args.self_test:
        self_test(args.cases)
        return
    run_eval(args)


if __name__ == "__main__":
    main()
