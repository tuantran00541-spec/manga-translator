#!/usr/bin/env python3
"""App-mode eval gates for Hayai checkpoints (in-workflow, 2026-12-13).

Runs the three app-mode rigs proven locally, against the repo's own
app/ code (current main) on a bare runner:

1. APP SCREENTONE (pad48 + pad160): the no-stretch app harness
   (hayai-ft2-nostretch-retest rig). Cases screentone s40/s80 from the
   vendored eval_cases/, line_boxes() from the tight mask, real
   Inpainter path with clustering.INPAINT_CROP_PADDING monkeypatched
   per pad. Metric: gt_metrics MAE vs GT in the tight mask.
   ft2 reference (local rig): s40 25.83 / s80 28.77 at pad48.

2. WUDANG ch1 (102 slices): worker-b rig. Boxes/masks reconstructed
   from the packaged diagnostic checkpoints (slices package:
   wudang/boxes.jsonl + wudang/masks/), production leftover x3 with
   Kiuyha k2dark-s2 + CTD ctd_seg (packaged), square-stretch Hayai
   adapter exactly as worker-b. Metric: slice_metrics ghost_pct /
   resid_mean / fringe_pct (ink-weighted chapter aggregate) +
   grad/art/fill medians. Lower ghost = cleaner.

3. ch124 (46 slices): stage-c/leg2 rig. Detect once per slice
   (Kiuyha k2-ft-sppfcut-t2h + CTD opt_hn06, packaged), identical
   boxes/masks for every arm, no-stretch adapter, leftover x3.
   Metrics: ink80/ink160 (% dark px in box rects), ghost_px vs the
   ft2 pad48 reference arm (computed in-run), mae_rect_vs_ref.

The ft2 arm (label "ft2") is always run as the in-run reference so
chapter/app numbers stay paired even if app/ drifts between legs.
Chapter cleans run at pad48 (production) unless --chapter-pads adds 160.

Slices package layout (--slices-dir):
  wudang/slices/*.png  wudang/masks/*.png  wudang/boxes.jsonl
  ch124/slices/*.png   ch124/slices46.txt
  models/kiuyha_wudang.onnx  models/ctd_wudang.onnx
  models/kiuyha_ch124.onnx   models/ctd_ch124.onnx

Usage:
  python train/hayai-bulk/app_gates.py --slices-dir slices_pkg \
      --out-dir eval_full/app \
      ft2=eval_full/onnx/ft2.onnx step500=eval_full/onnx/step500.onnx ...

Writes: app_screentone.csv, wudang.csv, ch124.csv, app_summary.json.
Per-slice errors are recorded in the CSVs, never fatal to other gates.
Exit 0 if at least the screentone gate produced rows, else 1.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

# --- optional-dep stubs (same pattern as the local chapter rigs) ----------
if importlib.util.find_spec("loguru") is None:
    stub = types.ModuleType("loguru")

    class _L:
        def __getattr__(self, _):
            return lambda *a, **k: None
    stub.logger = _L()
    sys.modules["loguru"] = stub
if importlib.util.find_spec("requests") is None:
    m = types.ModuleType("app.downloader.http")
    m.public_request = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("hybrid API disabled in eval"))
    sys.modules["app.downloader.http"] = m
    s = types.ModuleType("app.security")
    s.validate_url = lambda url, **k: url
    sys.modules["app.security"] = s
if importlib.util.find_spec("fastapi") is None:
    _fa = types.ModuleType("fastapi")

    class _HTTPException(Exception):
        def __init__(self, status_code=500, detail=None, **k):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail
    _fa.HTTPException = _HTTPException
    sys.modules["fastapi"] = _fa

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

# gt_metrics / phase_tolerant from the sibling raw-eval rig (single source).
_spec = importlib.util.spec_from_file_location("hayai_eval", HERE / "eval.py")
_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval)
gt_metrics = _eval.gt_metrics
phase_tolerant = _eval.phase_tolerant

from app.detector import ctd_mask as cm  # noqa: E402
from app.detector import kiuyha_detector as kd  # noqa: E402
from app.detector.boxes import BubbleBox  # noqa: E402
from app.inpaint import clustering as cl  # noqa: E402
from app.inpaint import lama_inpainter as li  # noqa: E402
from app.inpaint.lama_inpainter import Inpainter  # noqa: E402
from app.model_contracts import LamaModelContract  # noqa: E402


# --------------------------------------------------------------------------
# Hayai session adapters (vendored verbatim from the local rigs)
# --------------------------------------------------------------------------

class HayaiNoStretchWrapper:
    """No-stretch adapter (hayai_adapter.py / nostretch rig): aspect-
    preserving resize longest side -> 512, replicate-pad image /
    zero-pad mask, crop+resize back, clip [0,1]."""

    def __init__(self, model_path, threads=2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(model_path), so,
                                          providers=["CPUExecutionProvider"])

    def run(self, output_names, feed):
        img = feed["image"][0].transpose(1, 2, 0)
        msk = feed["mask"][0, 0]
        h, w = img.shape[:2]
        undo = None
        if (h, w) != (512, 512):
            scale = 512.0 / max(h, w)
            nh = max(1, int(round(h * scale)))
            nw = max(1, int(round(w * scale)))
            interp = cv2.INTER_AREA if max(h, w) > 512 else cv2.INTER_CUBIC
            img_r = cv2.resize(img, (nw, nh), interpolation=interp)
            m_r = (cv2.resize(msk, (nw, nh),
                              interpolation=cv2.INTER_LINEAR) > 0.5
                   ).astype(np.float32)
            top = (512 - nh) // 2
            bottom = 512 - nh - top
            left = (512 - nw) // 2
            right = 512 - nw - left
            img512 = cv2.copyMakeBorder(img_r, top, bottom, left, right,
                                        cv2.BORDER_REPLICATE)
            m512 = cv2.copyMakeBorder(m_r, top, bottom, left, right,
                                      cv2.BORDER_CONSTANT, value=0)
            undo = (top, left, nh, nw)
        else:
            img512, m512 = img, msk.astype(np.float32)
        img_t = np.ascontiguousarray(img512.transpose(2, 0, 1)[None])
        m_t = np.ascontiguousarray(m512[None, None])
        out = self._sess.run(["rgb_comp"], {"img": img_t, "hole_mask": m_t})[0]
        arr = out[0].transpose(1, 2, 0)
        if undo is not None:
            top, left, nh, nw = undo
            arr = arr[top:top + nh, left:left + nw]
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC)
        arr = np.clip(arr, 0.0, 1.0)
        return [np.ascontiguousarray(arr.transpose(2, 0, 1)[None].astype(np.float32))]


class HayaiStretchWrapper:
    """Worker-b Wudang adapter: square resize to 512 (the rig that
    produced the Wudang ft2/step500 chapter numbers)."""

    def __init__(self, model_path, threads=2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(model_path), so,
                                          providers=["CPUExecutionProvider"])

    def run(self, output_names, feed):
        img = feed["image"][0].transpose(1, 2, 0)
        msk = feed["mask"][0, 0]
        h, w = img.shape[:2]
        if (h, w) != (512, 512):
            interp = cv2.INTER_AREA if max(h, w) > 512 else cv2.INTER_CUBIC
            img512 = cv2.resize(img, (512, 512), interpolation=interp)
            m512 = (cv2.resize(msk, (512, 512),
                               interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
        else:
            img512, m512 = img, msk.astype(np.float32)
        img_t = np.ascontiguousarray(img512.transpose(2, 0, 1)[None])
        m_t = np.ascontiguousarray(m512[None, None])
        out = self._sess.run(["rgb_comp"], {"img": img_t, "hole_mask": m_t})[0]
        arr = out[0].transpose(1, 2, 0)
        if (h, w) != (512, 512):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC)
        arr = np.clip(arr, 0.0, 1.0)
        return [np.ascontiguousarray(arr.transpose(2, 0, 1)[None].astype(np.float32))]


def make_inpainter(onnx_path, wrapper_cls):
    inp = Inpainter()
    inp.session = wrapper_cls(onnx_path, threads=2)
    inp.lama_contract = LamaModelContract(
        dynamic=True, image_input_name="image", mask_input_name="mask",
        output_name="inpainted", output_range="zero_to_one")
    inp.image_input = "image"
    inp.mask_input = "mask"
    inp.output_name = "inpainted"
    inp.dynamic_lama = True
    inp.lama_model_path = str(onnx_path)
    return inp


def run_clean(inp, detector, image, boxes):
    """Production semantics: inpaint effective boxes, then leftover x3
    on the arm's own clean (worker-b run_slice, verbatim logic)."""
    effective = [b for b in boxes if b.safe_to_inpaint and not b.deferred_reason]
    metrics = collections.Counter()
    clean = inp.inpaint(image, effective)
    metrics.update(inp.last_metrics())
    targets, seen = effective, set()
    leftover_n = 0
    for _ in range(3 if effective else 0):
        leftovers = [b for b in detector.leftover_boxes(clean, targets)
                     if (b.x1, b.y1, b.x2, b.y2) not in seen]
        if not leftovers:
            break
        seen.update((b.x1, b.y1, b.x2, b.y2) for b in leftovers)
        leftover_n += len(leftovers)
        clean = inp.inpaint(clean, leftovers)
        metrics.update(inp.last_metrics())
        targets = leftovers
    metrics["leftover_boxes_total"] = leftover_n
    return clean, dict(metrics)


# --------------------------------------------------------------------------
# Gate 1: app screentone pad48/pad160
# --------------------------------------------------------------------------

def line_boxes(tight_mask):
    rows = np.where((tight_mask > 127).any(axis=1))[0]
    if len(rows) == 0:
        return []
    groups, cur = [], [rows[0]]
    for r in rows[1:]:
        if r - cur[-1] <= 10:
            cur.append(r)
        else:
            groups.append(cur)
            cur = [r]
    groups.append(cur)
    boxes = []
    for g in groups:
        y1, y2 = int(g[0]), int(g[-1]) + 1
        cols = np.where((tight_mask[y1:y2] > 127).any(axis=0))[0]
        x1, x2 = int(cols[0]), int(cols[-1]) + 1
        m = (tight_mask[y1:y2, x1:x2] > 127).astype(np.uint8) * 255
        boxes.append(BubbleBox(x1, y1, x2, y2, 0.99, mask=m,
                               safe_to_inpaint=True, mask_source="synthetic-tight"))
    return boxes


def gate_screentone(models, out_dir):
    cases = [("screentone_s40", "s40"), ("screentone_s80", "s80")]
    rows = []
    inpainters = {k: make_inpainter(p, HayaiNoStretchWrapper)
                  for k, p in models.items()}
    # The app's synthetic-screentone fill (try_screentone_fill) reconstructs
    # these perfect periodic tones exactly (MAE 0.0, model never runs),
    # which makes this gate vacuous. The local rig that produced the ft2
    # constants 25.83/28.77 ran an app tree without that fill, so disable
    # it HERE ONLY: this gate measures Hayai in app geometry (pad48/160).
    # Chapter gates keep production behavior (fill on), matching the
    # local chapter rigs whose app copies contain the fill.
    _orig_st_fill = li.try_screentone_fill
    li.try_screentone_fill = lambda *a, **k: None
    try:
        return _gate_screentone_inner(models, out_dir, inpainters, cases, rows)
    finally:
        li.try_screentone_fill = _orig_st_fill


def _gate_screentone_inner(models, out_dir, inpainters, cases, rows):
    for stem, tag in cases:
        img = cv2.imread(str(HERE / "eval_cases" / "inputs" / f"{stem}.png"))
        tight = cv2.imread(str(HERE / "eval_cases" / "inputs" / f"{stem}_mask_tight.png"),
                           cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(HERE / "eval_cases" / "gt" / "screentone.png"))
        if img is None or tight is None or gt is None:
            raise RuntimeError(f"screentone case files missing for {stem}")
        boxes = line_boxes(tight)
        for label in models:
            for pad in (48, 160):
                cl.INPAINT_CROP_PADDING = pad
                t0 = time.perf_counter()
                out = inpainters[label].inpaint(img, boxes)
                met = inpainters[label].last_metrics()
                sc = gt_metrics(out, gt, tight, inp=img)
                pt = phase_tolerant(out, gt, tight)
                row = {"case": tag, "model": label, "pad": pad,
                       "mae": sc["mae"], "psnr": sc["psnr"],
                       "bad25_pct": sc["bad25_pct"],
                       "dark_phantom_pct": sc["dark_phantom_pct"],
                       "bright_phantom_pct": sc["bright_phantom_pct"],
                       "seam_ring_mae": sc["seam_ring_mae"],
                       "outside_mae": sc["outside_mae"],
                       "pt_mae": pt["pt_mae"], "fft_mag_rel_l1": pt["fft_mag_rel_l1"],
                       "lama_regions": met.get("lama_regions", 0),
                       "smart_fill_regions": met.get("smart_fill_regions", 0),
                       "screentone_fill_regions": met.get("screentone_fill_regions", 0),
                       "lama_model_runs": met.get("lama_model_runs", 0),
                       "wall_ms": round((time.perf_counter() - t0) * 1000, 1)}
                rows.append(row)
                print(f"screentone {tag} {label} pad{pad}: mae={sc['mae']} "
                      f"pt={pt['pt_mae']} fft={pt['fft_mag_rel_l1']}", flush=True)
    if rows and all(float(r["mae"]) == 0.0 for r in rows):
        raise RuntimeError(
            "screentone gate vacuous: every MAE is 0.0 (model never ran — "
            "a non-model fill intercepted the cases; check try_screentone_fill patch)")
    with open(out_dir / "app_screentone.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg = {}
    for label in models:
        agg[label] = {}
        for tag in ("s40", "s80"):
            for pad in (48, 160):
                r = next(x for x in rows if x["model"] == label
                         and x["case"] == tag and x["pad"] == pad)
                agg[label][f"{tag}_pad{pad}_mae"] = r["mae"]
                agg[label][f"{tag}_pad{pad}_pt_mae"] = r["pt_mae"]
    return agg


# --------------------------------------------------------------------------
# Gate 2: Wudang 102 slices
# --------------------------------------------------------------------------

def slice_metrics(orig, clean, mask):
    """Ghost-ink residual / fringe / smudge / art-damage proxies
    (worker-b slice_metrics, vendored verbatim)."""
    m = mask > 127
    out = {"mask_px": int(m.sum())}
    if not m.any():
        return {**out, "ink_px": 0, "ghost_pct": 0.0, "resid_mean": 0.0,
                "fringe_pct": 0.0, "grad_ratio": 1.0, "art_grad_ratio": 1.0,
                "fill_dev": 0.0, "seam_out": 0.0}
    o = orig.astype(np.float32)
    c = clean.astype(np.float32)
    gray_o = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_o = np.abs(cv2.Laplacian(gray_o, cv2.CV_32F, ksize=3))
    lap_c = np.abs(cv2.Laplacian(gray_c, cv2.CV_32F, ksize=3))

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    ink_total = ghost_total = 0
    resid_sum = 0.0
    fringe_ink = fringe_ghost = 0
    fill_dev_sum = 0.0
    fill_px = 0
    art_o = art_c = 0.0
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    H, W = m.shape
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        x1, y1 = max(0, bx - 24), max(0, by - 24)
        x2, y2 = min(W, bx + bw + 24), min(H, by + bh + 24)
        comp = lab[y1:y2, x1:x2] == i
        ring = (cv2.dilate(comp.astype(np.uint8), k9) > 0) & ~comp
        if ring.sum() < 30:
            continue
        ow = o[y1:y2, x1:x2]
        cw = c[y1:y2, x1:x2]
        bg = np.median(ow[ring], axis=0)
        dev_o = np.max(np.abs(ow - bg), axis=2)
        dev_c = np.max(np.abs(cw - bg), axis=2)
        ink = comp & (dev_o > 40)
        if ink.any():
            ratio = dev_c[ink] / np.maximum(dev_o[ink], 1.0)
            ghost = ratio > 0.45
            ink_total += int(ink.sum())
            ghost_total += int(ghost.sum())
            resid_sum += float(ratio.sum())
            inner_band = comp & ~(cv2.erode(comp.astype(np.uint8), k5) > 0)
            ib_ink = ink & inner_band
            if ib_ink.any():
                r_ib = dev_c[ib_ink] / np.maximum(dev_o[ib_ink], 1.0)
                fringe_ink += int(ib_ink.sum())
                fringe_ghost += int((r_ib > 0.45).sum())
        nonink = comp & ~ink
        if nonink.any():
            fill_dev_sum += float(dev_c[nonink].sum())
            fill_px += int(nonink.sum())
            lo_w = lap_o[y1:y2, x1:x2]
            lc_w = lap_c[y1:y2, x1:x2]
            art = nonink & (lo_w > 18)
            if art.any():
                art_o += float(lo_w[art].sum())
                art_c += float(lc_w[art].sum())
    out["ink_px"] = ink_total
    out["ghost_pct"] = round(100.0 * ghost_total / ink_total, 2) if ink_total else 0.0
    out["resid_mean"] = round(resid_sum / ink_total, 3) if ink_total else 0.0
    out["fringe_pct"] = round(100.0 * fringe_ghost / fringe_ink, 2) if fringe_ink else 0.0
    out["grad_ratio"] = round(float(lap_c[m].mean() / max(lap_o[m].mean(), 1e-6)), 3)
    out["art_grad_ratio"] = round(art_c / art_o, 3) if art_o > 0 else 1.0
    out["fill_dev"] = round(fill_dev_sum / fill_px, 2) if fill_px else 0.0
    ring_out = (cv2.dilate(m.astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0) & ~m
    out["seam_out"] = round(float(np.abs(c - o)[ring_out].mean()), 3) if ring_out.any() else 0.0
    return out


def boxes_from_rec(rec, comp):
    H, W = comp.shape
    boxes = []
    for b in rec["boxes"]:
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        if cx2 > cx1 and cy2 > cy1:
            mask[cy1 - y1:cy2 - y1, cx1 - x1:cx2 - x1] = comp[cy1:cy2, cx1:cx2]
        boxes.append(BubbleBox(
            x1, y1, x2, y2, float(b["confidence"]), mask=mask,
            mask_source=b["mask_source"], safe_to_inpaint=bool(b["safe_to_inpaint"]),
            deferred_reason=b["deferred_reason"], class_name=b.get("class_name", "?"),
        ))
    return boxes


WUDANG_FIELDS = ["slice", "model", "pad", "clean_sec", "model_runs",
                 "lama_regions", "smart_fill_regions", "screentone_fill_regions",
                 "leftover_boxes_total",
                 "mask_px", "ink_px", "ghost_pct", "resid_mean", "fringe_pct",
                 "grad_ratio", "art_grad_ratio", "fill_dev", "seam_out", "error"]


def wudang_agg(rows, label, pad):
    rs = [r for r in rows if r["model"] == label and r["pad"] == pad
          and not r.get("error") and float(r.get("ink_px") or 0) > 0]
    if not rs:
        return None
    ink = sum(float(r["ink_px"]) for r in rs)
    return {
        "n": len(rs),
        "ghost_pct": round(sum(float(r["ghost_pct"]) * float(r["ink_px"]) for r in rs) / ink, 2),
        "resid_mean": round(sum(float(r["resid_mean"]) * float(r["ink_px"]) for r in rs) / ink, 3),
        "fringe_pct": round(sum(float(r["fringe_pct"]) * float(r["ink_px"]) for r in rs) / ink, 2),
        "grad_med": round(statistics.median(float(r["grad_ratio"]) for r in rs), 3),
        "art_med": round(statistics.median(float(r["art_grad_ratio"]) for r in rs), 3),
        "fill_med": round(statistics.median(float(r["fill_dev"]) for r in rs), 2),
        "errors": sum(1 for r in rows if r["model"] == label and r["pad"] == pad and r.get("error")),
    }


def gate_wudang(models, slices_dir, out_dir, pads, max_slices):
    wdir = slices_dir / "wudang"
    recs = {}
    for line in (wdir / "boxes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["slice"]] = r
    names = sorted(recs)
    if max_slices:
        names = names[:max_slices]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(str(slices_dir / "models" / "ctd_wudang.onnx"),
                                       opts, providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(str(slices_dir / "models" / "kiuyha_wudang.onnx"))
    inpainters = {k: make_inpainter(p, HayaiStretchWrapper) for k, p in models.items()}
    configs = [(m, p) for m in models for p in pads]
    rows = []
    for si, name in enumerate(names):
        rec = recs[name]
        img = cv2.imread(str(wdir / "slices" / name))
        comp = cv2.imread(str(wdir / "masks" / name), cv2.IMREAD_GRAYSCALE)
        if img is None or comp is None:
            rows.append({"slice": name, "model": "", "pad": "",
                         "error": "slice/mask file missing"})
            continue
        order = configs[si % len(configs):] + configs[:si % len(configs)]
        for label, pad in order:
            cl.INPAINT_CROP_PADDING = pad
            t0 = time.perf_counter()
            try:
                clean, met = run_clean(inpainters[label], detector, img,
                                       boxes_from_rec(rec, comp))
            except Exception as exc:  # per-slice error, keep going
                rows.append({"slice": name, "model": label, "pad": pad,
                             "clean_sec": round(time.perf_counter() - t0, 2),
                             "error": f"{type(exc).__name__}: {exc}"[:200]})
                print(f"wudang {name} {label} pad{pad}: ERROR {exc}", flush=True)
                continue
            sm = slice_metrics(img, clean, comp)
            rows.append({"slice": name, "model": label, "pad": pad,
                         "clean_sec": round(time.perf_counter() - t0, 2),
                         "model_runs": met.get("lama_model_runs", 0),
                         "lama_regions": met.get("lama_regions", 0),
                         "smart_fill_regions": met.get("smart_fill_regions", 0),
                         "screentone_fill_regions": met.get("screentone_fill_regions", 0),
                         "leftover_boxes_total": met.get("leftover_boxes_total", 0),
                         **sm, "error": ""})
            print(f"wudang {name} {label} pad{pad}: ghost={sm['ghost_pct']} "
                  f"resid={sm['resid_mean']} ink={sm['ink_px']}", flush=True)
    with open(out_dir / "wudang.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=WUDANG_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in WUDANG_FIELDS})
    agg = {}
    for label in models:
        agg[label] = {f"pad{p}": wudang_agg(rows, label, p) for p in pads}
    return agg


# --------------------------------------------------------------------------
# Gate 3: ch124 46 slices
# --------------------------------------------------------------------------

CH124_FIELDS = ["slice", "model", "pad", "boxes", "safe", "clean_sec",
                "model_runs", "lama_regions", "smart_fill_regions",
                "screentone_fill_regions",
                "leftover_boxes_total", "ink80", "ink160", "rect_px",
                "mae_rect_vs_ref", "changed25_vs_ref", "ghost_px_vs_ref",
                "light_px_vs_ref", "outside_changed_vs_ref", "error"]


def rect_mask(shape, boxes):
    m = np.zeros(shape, bool)
    h, w = shape
    for b in boxes:
        m[max(0, b.y1):min(h, b.y2), max(0, b.x1):min(w, b.x2)] = True
    return m


def gate_ch124(models, slices_dir, out_dir, pads, max_slices):
    cdir = slices_dir / "ch124"
    slices = (cdir / "slices46.txt").read_text().strip().split(",")
    if max_slices:
        slices = slices[:max_slices]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cm._session = ort.InferenceSession(str(slices_dir / "models" / "ctd_ch124.onnx"),
                                       opts, providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(str(slices_dir / "models" / "kiuyha_ch124.onnx"))
    inpainters = {k: make_inpainter(p, HayaiNoStretchWrapper) for k, p in models.items()}
    configs = [(m, p) for m in models for p in pads]
    ref_pad = pads[0]
    rows = []
    for si, sl in enumerate(slices):
        name = sl + ".png"
        image = cv2.imread(str(cdir / "slices" / name))
        if image is None:
            rows.append({"slice": sl, "model": "", "pad": "", "error": "slice missing"})
            continue
        boxes = detector.detect(image)
        boxes = kd.split_waist_boxes(boxes)
        m = rect_mask(image.shape[:2], boxes)
        order = configs[si % len(configs):] + configs[:si % len(configs)]
        if ("ft2", ref_pad) in order and order[0] != ("ft2", ref_pad):
            order = [("ft2", ref_pad)] + [c for c in order if c != ("ft2", ref_pad)]
        cleans = {}
        for label, pad in order:
            cl.INPAINT_CROP_PADDING = pad
            t0 = time.perf_counter()
            try:
                clean, met = run_clean(inpainters[label], detector, image, boxes)
            except Exception as exc:
                rows.append({"slice": sl, "model": label, "pad": pad,
                             "boxes": len(boxes),
                             "safe": sum(1 for b in boxes if b.safe_to_inpaint),
                             "clean_sec": round(time.perf_counter() - t0, 2),
                             "error": f"{type(exc).__name__}: {exc}"[:200]})
                print(f"ch124 {sl} {label} pad{pad}: ERROR {exc}", flush=True)
                continue
            cleans[(label, pad)] = clean
            ref = cleans.get(("ft2", ref_pad))
            gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
            if m.any():
                px = gray[m]
                ink80 = round(float((px < 80).mean() * 100), 2)
                ink160 = round(float((px < 160).mean() * 100), 2)
            else:
                ink80 = ink160 = None
            row = {"slice": sl, "model": label, "pad": pad, "boxes": len(boxes),
                   "safe": sum(1 for b in boxes if b.safe_to_inpaint),
                   "clean_sec": round(time.perf_counter() - t0, 2),
                   "model_runs": met.get("lama_model_runs", 0),
                   "lama_regions": met.get("lama_regions", 0),
                   "smart_fill_regions": met.get("smart_fill_regions", 0),
                   "screentone_fill_regions": met.get("screentone_fill_regions", 0),
                   "leftover_boxes_total": met.get("leftover_boxes_total", 0),
                   "ink80": ink80, "ink160": ink160, "rect_px": int(m.sum()),
                   "error": ""}
            if ref is not None:
                d = gray.astype(np.int32) - cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.int32)
                ad = np.abs(clean.astype(np.int32) - ref.astype(np.int32))
                if m.any():
                    row["mae_rect_vs_ref"] = round(float(ad[m].mean()), 3)
                    row["changed25_vs_ref"] = int(((np.abs(d) > 25) & m).sum())
                    row["ghost_px_vs_ref"] = int(((d < -25) & m).sum())
                    row["light_px_vs_ref"] = int(((d > 25) & m).sum())
                else:
                    row.update(mae_rect_vs_ref=0.0, changed25_vs_ref=0,
                               ghost_px_vs_ref=0, light_px_vs_ref=0)
                row["outside_changed_vs_ref"] = int(((ad.max(axis=2) > 0) & ~m).sum())
            rows.append(row)
            print(f"ch124 {sl} {label} pad{pad}: ink80={ink80} "
                  f"ghost={row.get('ghost_px_vs_ref')}", flush=True)
    with open(out_dir / "ch124.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CH124_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CH124_FIELDS})
    agg = {}
    ref_rows = {(r["slice"]): r for r in rows
                if r["model"] == "ft2" and r["pad"] == ref_pad and not r.get("error")}
    for label in models:
        agg[label] = {}
        for pad in pads:
            rs = [r for r in rows if r["model"] == label and r["pad"] == pad
                  and not r.get("error") and r.get("ink80") is not None]
            if not rs:
                agg[label][f"pad{pad}"] = None
                continue
            wins = ties = losses = 0
            for r in rs:
                fr = ref_rows.get(r["slice"])
                if fr is None or fr.get("ink80") is None:
                    continue
                if float(r["ink80"]) < float(fr["ink80"]) - 0.05:
                    wins += 1
                elif float(r["ink80"]) > float(fr["ink80"]) + 0.05:
                    losses += 1
                else:
                    ties += 1
            agg[label][f"pad{pad}"] = {
                "n": len(rs),
                "ink80_mean": round(statistics.mean(float(r["ink80"]) for r in rs), 3),
                "ink160_mean": round(statistics.mean(float(r["ink160"]) for r in rs), 3),
                "ghost_px_total": int(sum(int(r.get("ghost_px_vs_ref") or 0) for r in rs)),
                "mae_rect_vs_ref_mean": round(statistics.mean(
                    float(r.get("mae_rect_vs_ref") or 0) for r in rs), 3),
                "ink80_wins_vs_ft2": wins, "ink80_ties_vs_ft2": ties,
                "ink80_losses_vs_ft2": losses,
                "errors": sum(1 for r in rows if r["model"] == label
                              and r["pad"] == pad and r.get("error")),
            }
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slices-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wudang-max", type=int, default=0, help="0 = all 102")
    ap.add_argument("--ch124-max", type=int, default=0, help="0 = all 46")
    ap.add_argument("--chapter-pads", default="48",
                    help="comma list, e.g. 48 or 48,160")
    ap.add_argument("--skip-chapters", action="store_true")
    ap.add_argument("models", nargs="+", help="label=onnx (must include ft2=...)")
    a = ap.parse_args()
    models = {}
    for spec in a.models:
        label, path = spec.split("=", 1)
        if not Path(path).exists():
            raise SystemExit(f"onnx not found: {path}")
        models[label] = path
    if "ft2" not in models:
        raise SystemExit("models must include ft2=<onnx> as the reference arm")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = Path(a.slices_dir)
    pads = [int(p) for p in a.chapter_pads.split(",") if p.strip()]

    summary = {"models": list(models), "gates": {}}
    ok = False
    try:
        summary["gates"]["screentone"] = gate_screentone(models, out_dir)
        summary["gates"]["screentone_status"] = "ok"
        ok = True
    except Exception as exc:
        summary["gates"]["screentone_status"] = f"fail: {type(exc).__name__}: {exc}"[:300]
        print(f"SCREENTONE GATE FAILED: {exc}", flush=True)
    if not a.skip_chapters:
        for name, fn in (("wudang", gate_wudang), ("ch124", gate_ch124)):
            try:
                mx = a.wudang_max if name == "wudang" else a.ch124_max
                summary["gates"][name] = fn(models, slices_dir, out_dir, pads, mx)
                summary["gates"][f"{name}_status"] = "ok"
            except Exception as exc:
                summary["gates"][f"{name}_status"] = f"fail: {type(exc).__name__}: {exc}"[:300]
                print(f"{name.upper()} GATE FAILED: {exc}", flush=True)
    (out_dir / "app_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
