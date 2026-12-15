#!/usr/bin/env python3
"""Engram-transfer Phase 2a: mask-side fixes vs naive uniform dilation.

Phase 1 finding: build_mask-side uniform dilation cures Wudang ghost-glow
(ghost meanD +1.263 -> -4.515 at k16) but flips ch124 routing on 2-3
slices (dilated mask -> screentone-fill misroute, ghost +28..+32) and
inflates seam/fill costs. Arms here (all X3, paired vs S0/W0 rerun):

  DM6 / DM10 : model-side dilation only (radius override inside
               _lama_fill; routing/smart-fill/stfill see the ORIGINAL
               mask, LaMa sees mask+K). Rim guard intact.
  DM10NG     : DM10 + ABLATE_RIM_GUARD=1 (guard bypassed).
  DG         : build-side base k=3 + glow-boost k=10 on components whose
               outer ring shows luminance excess (halo signature).
  W10        : Phase 1 uniform build-side k=10 (comparator).
  S0 / W0    : references.

Winner for Phase 2b (B*) must keep the Wudang cure and minimize the
ch124 cost. Runs inside the lama-ablation-assets pkg (PKG env).
"""
import argparse
import csv
import inspect
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("ABL_MODEL", "winner")
PKG = Path(os.environ["PKG"])
sys.path.insert(0, str(PKG / "rig"))
import run_ablation as ra  # noqa: E402

wb = ra.wb
kd = ra.kd
cm = ra.cm

from app.detector import mask_builder as mb  # noqa: E402
from app.inpaint import lama_inpainter as li  # noqa: E402

_orig_build_mask = mb.build_mask
_orig_fill = li.Inpainter._lama_fill

_R1 = "max_ctx_radius = min(LAMA_MASK_DILATE_MAX, 2 if textured_art else 4)"
_R2 = "radius = int(np.clip(round(side * 0.015), 1, max_ctx_radius))"
_fill_src = textwrap.dedent(inspect.getsource(_orig_fill))
assert _R1 in _fill_src and _R2 in _fill_src, "model-dilate lines not found"
# X3 applies the __NOTRIM__ pad replacement on top of _orig_fill; compose:
_TEX = "pad = min(84, max(40, int(round(0.50 * max(mh, mw)))))"
_SMO = "pad = min(48, max(24, int(round(0.35 * max(mh, mw)))))"
assert _TEX in _fill_src and _SMO in _fill_src

GLOW_LOG = {"fired": 0, "total": 0}
_LAST_FILL_SRC = [""]


def _dilate(m, k):
    if k == 0 or not np.any(m > 127):
        return m
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return cv2.dilate(m, kern, iterations=1)


def _glow_fires(comp, crop_img):
    """Halo signature: bright excess just outside the mask vs far ring."""
    if crop_img is None:
        return False
    lum = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = (comp > 127).astype(np.uint8)
    ring1 = (cv2.dilate(c, np.ones((9, 9), np.uint8)) > 0) & (c == 0)
    far = (cv2.dilate(c, np.ones((33, 33), np.uint8)) > 0) & \
        ~(cv2.dilate(c, np.ones((17, 17), np.uint8)) > 0)
    if ring1.sum() < 30 or far.sum() < 30:
        return False
    excess = float(np.percentile(lum[ring1], 90) - np.median(lum[far]))
    dev_frac = float((np.abs(lum[ring1] - np.median(lum[far])) > 40).mean())
    return excess > 40.0 or dev_frac > 0.30


def install_patch(arm):
    """Arm-specific mask patch. Call AFTER ra.set_variant('X3')."""
    os.environ.pop("ABLATE_RIM_GUARD", None)
    mb.build_mask = _orig_build_mask
    li.build_mask = _orig_build_mask
    li.Inpainter._lama_fill = ra._notrim()  # X3 baseline (pad=10000)
    if arm in ("S0", "W0"):
        return
    if arm == "W10":
        def wrapped(*args, **kwargs):
            return _dilate(_orig_build_mask(*args, **kwargs), 10)
        mb.build_mask = wrapped
        li.build_mask = wrapped
        return
    if arm == "DG":
        def wrapped(image_shape, boxes, crop_img=None, **kwargs):
            m = _orig_build_mask(image_shape, boxes, crop_img, **kwargs)
            if not np.any(m > 127):
                return m
            out = _dilate(m, 3)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(
                (m > 127).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < 40:
                    continue
                comp = (lab == i).astype(np.uint8) * 255
                GLOW_LOG["total"] += 1
                if _glow_fires(comp, crop_img):
                    GLOW_LOG["fired"] += 1
                    out = np.maximum(out, _dilate(comp, 10))
            return out
        mb.build_mask = wrapped
        li.build_mask = wrapped
        return
    if arm in ("DM6", "DM10", "DM10NG", "DM10GG"):
        k = 6 if arm == "DM6" else 10
        src = (_fill_src.replace(_TEX, "pad = 10000")
               .replace(_SMO, "pad = 10000")
               .replace(_R1, f"max_ctx_radius = {k}")
               .replace(_R2, f"radius = {k}"))
        if arm == "DM10GG":
            # Glow-gated rim guard: block dilation only when the collar is
            # a sharp wall (edge-dense); diffuse halo collars bypass.
            _G1 = "and float(crop_gray[collar].std()) >= 55.0"
            assert _G1 in src
            src = src.replace(
                _G1,
                "and float(crop_gray[collar].std()) >= 55.0 and float("
                "(np.abs(cv2.Sobel(crop_gray, cv2.CV_32F, 1, 0, ksize=3))"
                "[collar] > 40).mean()) >= 0.25")
        _LAST_FILL_SRC[0] = src
        ns = dict(li.__dict__)
        exec(src, ns)
        li.Inpainter._lama_fill = ns["_lama_fill"]
        if arm == "DM10NG":
            os.environ["ABLATE_RIM_GUARD"] = "1"
        return
    raise ValueError(arm)


ARMS = [("S0", "stack"), ("W0", "winner"), ("W10", "winner"),
        ("DM6", "winner"), ("DM10", "winner"), ("DM10NG", "winner"),
        ("DM10GG", "winner"), ("DG", "winner")]


def make_inpainter_for(model_name):
    wb.LAMA = str(PKG / "models" / f"lama-{model_name}.onnx")
    inp = wb.make_inpainter("lama")
    inp.preload()
    return inp


def append_row(csv_path, row):
    fields = ["arm", "model", "boxes"] + ra.WFIELDS
    new = not csv_path.is_file() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def run_arm(inp, detector, img, boxes, comp, arm, model_name, outdir, name):
    ra.set_variant("X3")
    install_patch(arm)
    for g in ra.GEOM.values():
        g.clear()
    t0 = time.perf_counter()
    try:
        clean, met = wb.run_slice(inp, detector, img, boxes)
    except Exception as exc:
        row = {"arm": arm, "model": model_name, "slice": name, "variant": "X3",
               "clean_sec": round(time.perf_counter() - t0, 2),
               "error": f"{type(exc).__name__}: {exc}"[:200]}
        print(f"{name} {arm}: ERROR {row['error']}", flush=True)
        return row
    sec = time.perf_counter() - t0
    sm = wb.slice_metrics(img, clean, comp)
    cap_hit, downscaled = ra.geom_summary()
    row = {"arm": arm, "model": model_name, "slice": name, "variant": "X3",
           "clean_sec": round(sec, 2),
           "model_ms": met.get("lama_model_ms", 0),
           "model_runs": met.get("lama_model_runs", 0),
           "lama_regions": met.get("lama_regions", 0),
           "smart_fill_regions": met.get("smart_fill_regions", 0),
           "screentone_fill_regions": met.get("screentone_fill_regions", 0),
           "telea_fast_regions": met.get("telea_fast_regions", 0),
           "tiled_regions": met.get("lama_tiled_regions", 0),
           "native_single_regions": met.get("lama_native_single_regions", 0),
           "refine_passes": met.get("lama_refine_passes", 0),
           "leftover_boxes_total": met.get("leftover_boxes_total", 0),
           **sm,
           "crop_dims": json.dumps(ra.GEOM["crops"]),
           "work_dims": json.dumps(ra.GEOM["work"]),
           "canvas_dims": json.dumps(ra.GEOM["canvas"]),
           "model_input_dims": json.dumps(ra.GEOM["model_inputs"]),
           "max_side_values": json.dumps(ra.GEOM["max_side"]),
           "cap_hit_regions": cap_hit, "downscaled_regions": downscaled,
           "error": ""}
    od = outdir / f"clean-{arm}"
    od.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(od / name.replace(".png", ".jpg")), clean,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{name} {arm}: {sec:.1f}s ghost={sm['ghost_pct']} "
          f"fringe={sm['fringe_pct']} filldev={sm['fill_dev']} "
          f"seam={sm['seam_out']} art={sm['art_grad_ratio']} "
          f"runs={row['model_runs']} stfill={row['screentone_fill_regions']} "
          f"left={row['leftover_boxes_total']}", flush=True)
    return row


def _sessions():
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(wb.CTD, opts,
                                       providers=["CPUExecutionProvider"])
    return kd.KiuyhaTextDetector(wb.KIUYHA)


def run_wudang(slices, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "maskside_wudang.csv"
    detector = _sessions()
    recs = wb.load_checkpoints()
    names = sorted(recs)
    if slices != "all":
        keep = set(slices.split(","))
        names = [n for n in names if n.replace(".png", "") in keep]
    inps = {}
    done = set()
    if csv_path.is_file():
        for r in csv.DictReader(open(csv_path)):
            if r.get("error", "") == "":
                done.add((r["slice"], r["arm"]))
    # Patch probe: DM10 radius override must be live in _lama_fill source.
    ra.set_variant("X3")
    install_patch("DM10")
    assert "radius = 10" in _LAST_FILL_SRC[0], "DM10 patch not live"
    assert li.Inpainter._lama_fill is not ra._orig_fill
    print("[probe] DM10 radius override live", flush=True)
    for name in names:
        src_arm, rec = recs[name]
        img = cv2.imread(str(ra.ROOT / "slices" / name))
        comp = cv2.imread(str(ra.ROOT / "runs" / src_arm / "masks" / name),
                          cv2.IMREAD_GRAYSCALE)
        boxes = wb.boxes_from_rec(rec, comp)
        for arm, model_name in ARMS:
            if (name, arm) in done:
                continue
            if model_name not in inps:
                inps[model_name] = make_inpainter_for(model_name)
            append_row(csv_path, run_arm(inps[model_name], detector, img,
                                         boxes, comp, arm, model_name,
                                         outdir, name))
            ra.trim_memory()
    print(f"[glow] DG fired {GLOW_LOG['fired']}/{GLOW_LOG['total']} components",
          flush=True)
    print("MASKSIDE WUDANG DONE", flush=True)


def run_ch124(slices, outdir):
    import copy
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "maskside_ch124.csv"
    detector = _sessions()
    chdir = PKG / "ch124" / "slices"
    names = sorted(p.name for p in chdir.glob("*.png"))
    if slices != "all":
        keep = set(slices.split(","))
        names = [n for n in names if n.replace(".png", "") in keep]
    inps = {}
    done = set()
    if csv_path.is_file():
        for r in csv.DictReader(open(csv_path)):
            if r.get("error", "") == "":
                done.add((r["slice"], r["arm"]))

    def comp_mask(shape, boxes):
        m = np.zeros(shape, np.uint8)
        H, W = shape
        for b in boxes:
            x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
            cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            if b.mask is not None:
                sub = b.mask[cy1 - y1:cy2 - y1, cx1 - x1:cx2 - x1]
                m[cy1:cy2, cx1:cx2] = np.maximum(m[cy1:cy2, cx1:cx2], sub)
            else:
                m[cy1:cy2, cx1:cx2] = 255
        return m

    for name in names:
        img = cv2.imread(str(chdir / name))
        boxes = detector.detect(img)
        boxes = kd.split_waist_boxes(boxes)
        comp = comp_mask(img.shape[:2], boxes)
        for arm, model_name in ARMS:
            if (name, arm) in done:
                continue
            if model_name not in inps:
                inps[model_name] = make_inpainter_for(model_name)
            row = run_arm(inps[model_name], detector, img,
                          copy.deepcopy(boxes), comp, arm, model_name,
                          outdir, name)
            row["boxes"] = len(boxes)
            append_row(csv_path, row)
            ra.trim_memory()
    print(f"[glow] DG fired {GLOW_LOG['fired']}/{GLOW_LOG['total']} components",
          flush=True)
    print("MASKSIDE CH124 DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["wudang", "ch124"])
    ap.add_argument("--slices", default="all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "wudang":
        run_wudang(args.slices, Path(args.out))
    else:
        run_ch124(args.slices, Path(args.out))


if __name__ == "__main__":
    main()
