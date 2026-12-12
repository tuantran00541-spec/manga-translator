#!/usr/bin/env python3
"""Eval harness for Hayai Inpaint Nano (bulk fine-tune leg).

Runs the EXACT synthetic suite used for the published baseline
(~/workspace/lama-exploit-tests/work/worker3/results_hayai_raw.csv):
8 cases, tight masks, 512x512, same inputs/ and gt/ files, same
gt_metrics() code (vendored verbatim below from
kiuyha-lama-untapped/work/metrics.py) so the raw columns
(mae/psnr/bad25/comp_*/dark/bright phantom/seam_ring_mae/outside_mae)
are directly comparable. The case PNGs are vendored under
eval_cases/{inputs,gt}/ next to this script so the harness runs on a
bare GitHub runner with no VM paths; --eval-root overrides the location.

Adds PHASE-TOLERANT metrics, because raw MAE punishes a screentone
that is correct except for a 1-2px phase shift (see research report
~/workspace/research_notes/lama-inpainting-exploitation-20261210-1003/
report.md, "phase problem"): a dot lattice shifted by one period is
perceptually right and pixel-wise catastrophic.

  pt_mae / pt_bad25_pct / best_dx / best_dy:
      Let H = hole eroded by 3px (keeps shifts inside the hole, off the
      seam). For integer shifts (dx,dy) in [-2,2]^2:
          MAE(dx,dy) = mean | roll(out, dy, dx) - gt | over H
      pt_mae = min over shifts; pt_bad25_pct = bad25 at that shift.
      A phase-correct tone scores pt_mae << raw mae.
  fft_mag_rel_l1:
      On the hole bounding-box crop (grayscale, mean-subtracted):
          R = sum(| |F(out)| - |F(gt)| |) / sum(|F(gt)|),  F = rFFT2.
      |F| is shift-invariant, so a pure phase shift gives R ~ 0 while a
      grey smear (wrong dot amplitude / no dots) gives R ~ 1.
  fft_logmag_mae:
      mean | log(1+|F(out)|) - log(1+|F(gt)|) | over the same crop.

Weights:
  --weights *.onnx : ONNX Runtime CPU (primary path; the trial ships
                     the stock hayai_inpaint_nano_512.onnx, and the
                     fine-tuned model is expected as an ONNX export).
  --weights *.pt   : PyTorch checkpoint; needs the training module
                     `train_hayai_inpaint_nano.HayaiInpaintNano`
                     importable (from the training worker). Architecture
                     is auto-detected from the state dict exactly as in
                     work/infer_hayai_inpaint_nano.py. If the module is
                     absent the run fails with a clear message instead of
                     silently scoring nothing.

Usage:
  python3 eval.py --weights <onnx|pt> --out results.csv [--threads 1,4]
  python3 eval.py --weights ... --out results.csv --cases screentone_s40_mtight,busy_s40_mtight

Python deps: torch (for .pt), onnxruntime (for .onnx), opencv, numpy.
"""
import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
# Vendored case PNGs (inputs/ + gt/) ship next to this script; the old VM
# work dir is only a fallback for local runs against the original suite.
DEFAULT_EVAL_ROOT = HERE / "eval_cases"
if not (DEFAULT_EVAL_ROOT / "inputs").is_dir():
    DEFAULT_EVAL_ROOT = Path("/home/hatch/workspace/kiuyha-lama-untapped/work")


def gt_metrics(out, gt, mask, inp=None):
    """mask = hole mask (uint8 0/255). Returns dict of numbers.

    Vendored verbatim from kiuyha-lama-untapped/work/metrics.py (the
    baseline code) so bulk-leg CSVs stay comparable with ft1/ft2 evals.
    """
    hole = mask > 127
    if not hole.any():
        return {}
    o = out.astype(np.float32)
    g = gt.astype(np.float32)
    d = np.abs(o - g)
    hole_d = d[hole]
    mae = float(hole_d.mean())
    mse = float((hole_d ** 2).mean())
    psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else 99.0
    bad25 = float((np.max(hole_d, axis=1) > 25).mean() * 100) if hole_d.ndim > 1 else float((hole_d > 25).mean() * 100)
    # composited variant: model output only inside the hole, original outside
    # (what the app path does; raw stock output used as-is drifts outside too)
    if inp is not None:
        comp = np.where(hole[:, :, None], out, inp).astype(np.float32)
        cd = np.abs(comp - g)[hole]
        cmae = float(cd.mean())
        cmse = float((cd ** 2).mean())
        cpsnr = 20 * np.log10(255.0 / np.sqrt(cmse)) if cmse > 0 else 99.0
        cbad25 = float((np.max(cd, axis=1) > 25).mean() * 100) if cd.ndim > 1 else float((cd > 25).mean() * 100)
    else:
        cmae = cpsnr = cbad25 = None
    # phantom: invented dark blob on a light bg (or bright blob on dark bg)
    signed = (o - g)[hole]
    dark_phantom = float((signed.max(axis=1) < -40).mean() * 100) if signed.ndim > 1 else 0.0
    bright_phantom = float((signed.min(axis=1) > 40).mean() * 100) if signed.ndim > 1 else 0.0
    # seam: 3px ring just outside hole — output should equal input there
    ring = cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ring = ring & ~hole
    seam = None
    if inp is not None and ring.any():
        seam = float(np.abs(out.astype(np.float32) - inp.astype(np.float32))[ring].mean())
    # outside-hole preservation (whole image minus hole)
    outside = ~hole
    out_pres = float(np.abs(out.astype(np.float32) - inp.astype(np.float32))[outside].mean()) if inp is not None else None
    return {
        "hole_px": int(hole.sum()),
        "mae": round(mae, 2),
        "psnr": round(float(psnr), 2),
        "bad25_pct": round(bad25, 2),
        "comp_mae": None if cmae is None else round(cmae, 2),
        "comp_psnr": None if cpsnr is None else round(float(cpsnr), 2),
        "comp_bad25_pct": None if cbad25 is None else round(cbad25, 2),
        "dark_phantom_pct": round(dark_phantom, 2),
        "bright_phantom_pct": round(bright_phantom, 2),
        "seam_ring_mae": None if seam is None else round(seam, 3),
        "outside_mae": None if out_pres is None else round(out_pres, 3),
    }

CASES = [
    ("flat_white_s40_mtight", "flat_white_s40", "flat_white"),
    ("flat_black_s40_mtight", "flat_black_s40", "flat_black"),
    ("gradient_s40_mtight", "gradient_s40", "gradient"),
    ("screentone_s40_mtight", "screentone_s40", "screentone"),
    ("busy_s40_mtight", "busy_s40", "busy"),
    ("photo_like_s40_mtight", "photo_like_s40", "photo_like"),
    ("busy_s80_mtight", "busy_s80", "busy"),
    ("screentone_s80_mtight", "screentone_s80", "screentone"),
]

FIELDNAMES = ["case", "engine", "model_ms", "wall_ms", "hole_px", "mae",
              "psnr", "bad25_pct", "comp_mae", "comp_psnr", "comp_bad25_pct",
              "dark_phantom_pct", "bright_phantom_pct", "seam_ring_mae",
              "outside_mae",
              "pt_mae", "pt_bad25_pct", "best_dx", "best_dy",
              "pt_mae_shift0",
              "fft_mag_rel_l1", "fft_logmag_mae", "fft_gt_energy"]


# ---------------------------------------------------------------------------
# phase-tolerant metrics
# ---------------------------------------------------------------------------

def phase_tolerant(out_bgr, gt_bgr, mask, max_shift=2):
    """Best integer-shift MAE/bad25 + FFT-magnitude metrics. See docstring."""
    hole = mask > 127
    eroded = cv2.erode(hole.astype(np.uint8),
                       np.ones((7, 7), np.uint8)) > 0
    if not eroded.any():
        eroded = hole
    o = out_bgr.astype(np.float32)
    g = gt_bgr.astype(np.float32)
    best = None
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            shifted = np.roll(o, shift=(dy, dx), axis=(0, 1))
            d = np.abs(shifted - g)[eroded]
            mae = float(d.mean())
            bad25 = float((np.max(d, axis=1) > 25).mean() * 100)
            if best is None or mae < best[0]:
                best = (mae, bad25, dx, dy)
    pt_mae, pt_bad25, bdx, bdy = best

    # FFT magnitude on the hole bbox crop (grayscale, mean-subtracted)
    ys, xs = np.where(hole)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 8
    y0 = max(0, y0 - pad); x0 = max(0, x0 - pad)
    y1 = min(o.shape[0], y1 + pad); x1 = min(o.shape[1], x1 + pad)
    og = cv2.cvtColor(out_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float64)
    gg = cv2.cvtColor(gt_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float64)
    og -= og.mean(); gg -= gg.mean()
    fo = np.abs(np.fft.rfft2(og))
    fg = np.abs(np.fft.rfft2(gg))
    denom = float(fg.sum())
    fft_rel = float(np.abs(fo - fg).sum() / denom) if denom > 0 else 0.0
    fft_log = float(np.mean(np.abs(np.log1p(fo) - np.log1p(fg))))
    # MAE at shift (0,0) on the SAME eroded support: the only fair
    # baseline for pt_mae (raw mae uses the full, un-eroded hole).
    mae0 = float(np.abs(o - g)[eroded].mean())
    return {"pt_mae": round(pt_mae, 2), "pt_bad25_pct": round(pt_bad25, 2),
            "best_dx": bdx, "best_dy": bdy,
            "pt_mae_shift0": round(mae0, 2),
            "fft_mag_rel_l1": round(fft_rel, 4),
            "fft_logmag_mae": round(fft_log, 4),
            "fft_gt_energy": round(denom, 1)}


# ---------------------------------------------------------------------------
# model backends
# ---------------------------------------------------------------------------

class OnnxModel:
    def __init__(self, path, threads):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so,
                                         providers=["CPUExecutionProvider"])
        self.tag = f"ONNX-t{threads}"

    def run(self, bgr, mask):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = np.ascontiguousarray((rgb.astype(np.float32) / 255.0)
                                   .transpose(2, 0, 1)[None])
        m = np.ascontiguousarray((mask > 127).astype(np.float32)[None, None])
        img = np.ascontiguousarray(img * (1.0 - m))
        t0 = time.perf_counter()
        out = self.sess.run(["rgb_comp"], {"img": img, "hole_mask": m})[0]
        ms = (time.perf_counter() - t0) * 1000.0
        arr = out[0].transpose(1, 2, 0)
        return cv2.cvtColor(np.clip(np.rint(arr * 255.0), 0, 255)
                            .astype(np.uint8), cv2.COLOR_RGB2BGR), ms


def _find_train_module():
    """Locate the PyTorch model definition (HayaiInpaintNano). In this
    repo it ships as model.py next to eval.py; the old trial locations
    and train_hayai_inpaint_nano.py name are accepted as fallbacks."""
    trial = Path("/home/hatch/workspace/hayai-finetune-trial")
    for name in ("model.py", "train_hayai_inpaint_nano.py"):
        for cand in (HERE, trial / "train", trial / "work", Path.cwd()):
            p = cand / name
            if p.exists():
                return p
    return None


class TorchModel:
    """PyTorch checkpoint. Needs train_hayai_inpaint_nano.py (training
    worker's module) importable; mirrors work/infer_hayai_inpaint_nano.py."""
    def __init__(self, path, threads):
        import torch
        mod_path = _find_train_module()
        if mod_path is None:
            raise RuntimeError(
                "cannot eval .pt weights: train_hayai_inpaint_nano.py not "
                "found under train/, work/ or cwd. The fine-tuned model "
                "must be exported to ONNX, or the training module supplied.")
        spec = importlib.util.spec_from_file_location(
            "train_hayai_inpaint_nano", str(mod_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        torch.set_num_threads(threads)
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        sd = ckpt.get("ema_gen", ckpt.get("gen", ckpt)) \
            if isinstance(ckpt, dict) else ckpt
        c0 = sd["stem.conv.weight"].shape[0]
        c1 = sd["down1.pw.weight"].shape[0] // 2
        c2 = sd["down2.pw.weight"].shape[0] // 2
        n_blocks = max(int(k.split(".")[1]) for k in sd
                       if k.startswith("bottleneck.")) + 1
        model = mod.HayaiInpaintNano(c0=c0, c1=c1, c2=c2,
                                     num_ffc_blocks=n_blocks,
                                     default_img_hw=512).eval()
        has_bn = any("running_mean" in k for k in sd)
        if has_bn:
            model.load_state_dict(sd, strict=True)
            model.fuse_for_export()
        else:
            model.fuse_for_export()
            model.load_state_dict(sd, strict=True)
        self.model = model
        self.torch = torch
        self.tag = f"TORCH-t{threads}"

    def run(self, bgr, mask):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        m = (mask > 127).astype(np.float32)[None, None]
        img = img * (1.0 - m)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(img),
                             self.torch.from_numpy(m))["rgb_comp"][0] \
                .cpu().numpy()
        ms = (time.perf_counter() - t0) * 1000.0
        arr = out.transpose(1, 2, 0)
        return cv2.cvtColor(np.clip(np.rint(arr * 255.0), 0, 255)
                            .astype(np.uint8), cv2.COLOR_RGB2BGR), ms


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True,
                    help=".onnx (ONNX Runtime) or .pt (needs train module)")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--threads", default="1",
                    help="comma list, e.g. 1,4 (one row-set per value)")
    ap.add_argument("--cases", default=None,
                    help="comma list of case names (default: all 8)")
    ap.add_argument("--save-dir", default=None,
                    help="optional dir to save per-case output PNGs")
    ap.add_argument("--eval-root", default=str(DEFAULT_EVAL_ROOT),
                    help="dir holding inputs/ + gt/ case PNGs "
                    "(default: vendored eval_cases/ next to this script)")
    a = ap.parse_args()
    eval_root = Path(a.eval_root)
    if not (eval_root / "inputs").is_dir() or not (eval_root / "gt").is_dir():
        raise SystemExit(f"eval root lacks inputs/ or gt/: {eval_root}")
    print(f"eval root: {eval_root}", flush=True)

    weights = Path(a.weights)
    if not weights.exists():
        raise SystemExit(f"weights not found: {weights}")
    want = None
    if a.cases:
        want = set(a.cases.split(","))
    cases = [c for c in CASES if want is None or c[0] in want]
    if not cases:
        raise SystemExit("no cases selected")

    save_dir = Path(a.save_dir) if a.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for threads in [int(t) for t in a.threads.split(",")]:
        if weights.suffix.lower() == ".onnx":
            model = OnnxModel(weights, threads)
        elif weights.suffix.lower() in (".pt", ".pth", ".bin"):
            model = TorchModel(weights, threads)
        else:
            raise SystemExit(f"unsupported weights suffix: {weights.suffix}")
        print(f"== {model.tag} weights={weights}", flush=True)
        for case, stem, gtname in cases:
            inp_p = eval_root / "inputs" / f"{stem}.png"
            mask_p = eval_root / "inputs" / f"{stem}_mask_tight.png"
            gt_p = eval_root / "gt" / f"{gtname}.png"
            for p in (inp_p, mask_p, gt_p):
                if not p.exists():
                    raise SystemExit(f"eval case file missing: {p}")
            inp = cv2.imread(str(inp_p))
            mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            gt = cv2.imread(str(gt_p))
            out, ms = model.run(inp, mask)   # warmup
            out, ms = model.run(inp, mask)   # timed
            m = gt_metrics(out, gt, mask, inp=inp)
            pt = phase_tolerant(out, gt, mask)
            rows.append({"case": case, "engine": model.tag,
                         "model_ms": round(ms, 1), "wall_ms": round(ms, 1),
                         **m, **pt})
            print(f"   {case}: ms={ms:.0f} mae={m['mae']} "
                  f"pt_mae={pt['pt_mae']} fft_rel={pt['fft_mag_rel_l1']} "
                  f"outside={m['outside_mae']}", flush=True)
            if save_dir:
                cv2.imwrite(str(save_dir / f"{case}_{model.tag}.png"), out)

    with open(a.out, "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        wtr.writeheader()
        wtr.writerows(rows)
    print("WROTE", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
