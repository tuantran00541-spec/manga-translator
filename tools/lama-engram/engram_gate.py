#!/usr/bin/env python3
"""Engram-transfer Phase 2b chapter gate: memory vs control vs B* mask-side.

Arms (all X3, paired per slice, ghost on fixed composite mask):
  S0    stack, no patch (reference)
  BSTAR winner opset18 + B* mask patch (Phase 2a winner geometry)
  MEM   engram-memory ONNX + B* patch
  CTL   equal-param control ONNX + B* patch
Primary comparison: MEM vs BSTAR and MEM vs CTL on ch124 ghost (the
Phase 1 dilation cost) with Wudang glow cure retained.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("ABL_MODEL", "winner")
PKG = Path(os.environ["PKG"])
sys.path.insert(0, str(PKG / "rig"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import maskside_gate as ms  # noqa: E402

ra = ms.ra
wb = ms.wb
kd = ms.kd
cm = ms.cm


def arms(bstar):
    return [("S0", "stack", "S0"), ("BSTAR", "winner", bstar),
            ("MEM", "engrammem", bstar), ("CTL", "engramctl", bstar)]


def run_arm(inp, detector, img, boxes, comp, arm, model_name, patch,
            outdir, name):
    ra.set_variant("X3")
    ms.install_patch(patch)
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
          f"runs={row['model_runs']} ms={row['model_ms']} "
          f"left={row['leftover_boxes_total']}", flush=True)
    return row


def run_wudang(slices, bstar, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "engram_wudang.csv"
    detector = ms._sessions()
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
    for name in names:
        src_arm, rec = recs[name]
        img = cv2.imread(str(ra.ROOT / "slices" / name))
        comp = cv2.imread(str(ra.ROOT / "runs" / src_arm / "masks" / name),
                          cv2.IMREAD_GRAYSCALE)
        boxes = wb.boxes_from_rec(rec, comp)
        for arm, model_name, patch in arms(bstar):
            if (name, arm) in done:
                continue
            if model_name not in inps:
                inps[model_name] = ms.make_inpainter_for(model_name)
            ms.append_row(csv_path, run_arm(
                inps[model_name], detector, img, boxes, comp,
                arm, model_name, patch, outdir, name))
            ra.trim_memory()
    print("ENGRAM WUDANG DONE", flush=True)


def run_ch124(slices, bstar, outdir):
    import copy
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "engram_ch124.csv"
    detector = ms._sessions()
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
        for arm, model_name, patch in arms(bstar):
            if (name, arm) in done:
                continue
            if model_name not in inps:
                inps[model_name] = ms.make_inpainter_for(model_name)
            row = run_arm(inps[model_name], detector, img,
                          copy.deepcopy(boxes), comp,
                          arm, model_name, patch, outdir, name)
            row["boxes"] = len(boxes)
            ms.append_row(csv_path, row)
            ra.trim_memory()
    print("ENGRAM CH124 DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["wudang", "ch124"])
    ap.add_argument("--slices", default="all")
    ap.add_argument("--bstar", required=True,
                    help="B* patch arm from Phase 2a (DM6/DM10/DM10NG/DG/W10)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "wudang":
        run_wudang(args.slices, args.bstar, Path(args.out))
    else:
        run_ch124(args.slices, args.bstar, Path(args.out))


if __name__ == "__main__":
    main()
