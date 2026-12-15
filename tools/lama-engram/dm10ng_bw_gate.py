#!/usr/bin/env python3
"""DM10NG deploy gate: B/W manga screentone + 001_64 brightness guard.

Engram-transfer verdict: DM10NG (model-side dilation radius 10, rim-guard
ablated) cures ghost-glow on Wudang/ch124 (ghost +1.263 -> -3.625) but the
band repaint on real B/W screentone was never measured, and case 001_64
(white SFX on night sky) amplifies +33.4. This gate measures, paired vs
winner W0 (X3):

  bw     Kunon ch31 (21p) + Busybody ch29 (10p) real B/W pages:
         outside-mask MAE (art damage), band MAE (dilation repaint cost),
         band gradient ratio (screentone lattice), ghost, seam, wall.
  tone   s40/s80 forced-model screentone cases (gt_metrics).
  glow64 ch124 subset incl 001_64 + Wudang glow slices: does the
         brightness-capped guard cure 001_64 without losing the glow cure?

Arms: W0 (winner X3), DM10NG, DM10G (guard collar-far>80 cap r=2),
DM10G40 (guard collar-far>50 cap r=2). Guard v2 (smoke-calibrated): cap
model-side radius when the collar is bright (>=180) but the far field is
dark — the 001_64 trap where dilation lets LaMa rebuild white glyphs
from the bright collar. Smoke stats: 001_64 collar_med 254 vs glow
slices collar_med ~10, so the rule separates the trap from glow cures.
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
from metrics import gt_metrics  # noqa: E402
from eval import phase_tolerant  # noqa: E402

_orig_build_mask = mb.build_mask
_fill_src = textwrap.dedent(inspect.getsource(li.Inpainter._lama_fill))
_R1 = "max_ctx_radius = min(LAMA_MASK_DILATE_MAX, 2 if textured_art else 4)"
_R2 = "radius = int(np.clip(round(side * 0.015), 1, max_ctx_radius))"
_TEX = "pad = min(84, max(40, int(round(0.50 * max(mh, mw)))))"
_SMO = "pad = min(48, max(24, int(round(0.35 * max(mh, mw)))))"
for s in (_R1, _R2, _TEX, _SMO):
    assert s in _fill_src, f"patch anchor missing: {s}"

GUARD_LOG = []
_LAST_FILL_SRC = [""]

_GUARD_TEMPLATE = [
    "radius = 10",
    "_hm = local_mask > 127",
    "_pk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))",
    "_col = (cv2.dilate(local_mask, _pk, iterations=1) > 127) & ~_hm",
    "_fk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))",
    "_mk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))",
    "_far = (cv2.dilate(local_mask, _fk, iterations=1) > 127) & ~(cv2.dilate(local_mask, _mk, iterations=1) > 127)",
    "if hole is not None:",
    "    _col &= hole <= 127",
    "    _far &= hole <= 127",
    "_hl = float(crop_gray[_hm].mean()) if _hm.any() else 0.0",
    "_bf = float((crop_gray[_hm] > 200).mean()) if _hm.any() else 0.0",
    "_cm = float(np.median(crop_gray[_col])) if int(_col.sum()) >= 24 else -1.0",
    "_fm = float(np.median(crop_gray[_far])) if int(_far.sum()) >= 24 else -1.0",
    "_delta = _cm - _fm if (_cm >= 0 and _fm >= 0) else 0.0",
    "if _cm >= 180.0 and _delta > __THR__:",
    "    radius = 2",
    "_GUARD_LOG.append({'hole_lum': round(_hl, 1), 'collar_med': round(_cm, 1),",
    "                   'far_med': round(_fm, 1), 'bright_frac': round(_bf, 3),",
    "                   'delta': round(_delta, 1), 'radius': radius, 'side': int(side)})",
]


def _guard_code(thr):
    """Re-indent guard block to match the anchor line's indent in _fill_src."""
    for line in _fill_src.splitlines():
        if _R2 in line:
            indent = line[:len(line) - len(line.lstrip())]
            break
    else:
        raise AssertionError("radius anchor line not found")
    lines = [indent + t.replace("__THR__", thr) for t in _GUARD_TEMPLATE]
    lines[0] = lines[0][len(indent):]  # anchor line already carries the indent
    return "\n".join(lines)


def install_patch(arm):
    os.environ.pop("ABLATE_RIM_GUARD", None)
    mb.build_mask = _orig_build_mask
    li.build_mask = _orig_build_mask
    li.Inpainter._lama_fill = ra._notrim()
    if arm == "W0":
        return
    src = (_fill_src.replace(_TEX, "pad = 10000")
           .replace(_SMO, "pad = 10000")
           .replace(_R1, "max_ctx_radius = 10"))
    if arm == "DM10NG":
        src = src.replace(_R2, "radius = 10")
    elif arm in ("DM10G", "DM10G40"):
        thr = "80.0" if arm == "DM10G" else "50.0"
        src = src.replace(_R2, _guard_code(thr))
    else:
        raise ValueError(arm)
    _LAST_FILL_SRC[0] = src
    ns = dict(li.__dict__)
    ns["_GUARD_LOG"] = GUARD_LOG
    exec(src, ns)
    li.Inpainter._lama_fill = ns["_lama_fill"]
    os.environ["ABLATE_RIM_GUARD"] = "1"


ARMS_BW = ["W0", "DM10NG", "DM10G"]
ARMS_GLOW = ["W0", "DM10NG", "DM10G", "DM10G40"]


def make_inpainter():
    wb.LAMA = str(PKG / "models" / "lama-winner.onnx")
    inp = wb.make_inpainter("lama")
    inp.preload()
    return inp


def _sessions():
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(wb.CTD, opts,
                                       providers=["CPUExecutionProvider"])
    return kd.KiuyhaTextDetector(wb.KIUYHA)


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


def bw_metrics(orig, clean, comp):
    """Art-damage metrics outside the composite mask + dilation band cost."""
    o = orig.astype(np.float32)
    c = clean.astype(np.float32)
    diff = np.abs(o - c).mean(axis=2)
    m = comp > 127
    k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    outside = ~(cv2.dilate(comp, k4) > 127)
    band = (cv2.dilate(comp, k10) > 127) & ~m
    gray_o = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_o = np.abs(cv2.Laplacian(gray_o, cv2.CV_32F, ksize=3))
    lap_c = np.abs(cv2.Laplacian(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32),
                                 cv2.CV_32F, ksize=3))
    tone_band = band & (gray_o >= 30) & (gray_o <= 225)
    return {
        "outside_mae": round(float(diff[outside].mean()) / 255.0, 5) if outside.any() else 0.0,
        "band_mae": round(float(diff[band].mean()), 3) if band.any() else 0.0,
        "band_px": int(band.sum()),
        "band_tone_mae": round(float(diff[tone_band].mean()), 3) if tone_band.any() else 0.0,
        "band_tone_px": int(tone_band.sum()),
        "band_grad_ratio": round(float(lap_c[band].mean() / max(lap_o[band].mean(), 1e-6)), 4)
        if band.any() else 1.0,
    }


FIELDS = ["series", "page", "arm", "boxes", "clean_sec", "model_ms", "model_runs",
          "lama_regions", "smart_fill_regions", "screentone_fill_regions",
          "leftover_boxes_total", "ghost_pct", "fringe_pct", "fill_dev",
          "seam_out", "art_grad_ratio", "outside_mae", "band_mae", "band_px",
          "band_tone_mae", "band_tone_px", "band_grad_ratio", "guard_caps",
          "guard_calls", "error"]


def append_row(csv_path, row):
    new = not csv_path.is_file() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def run_page(inp, detector, img, boxes, comp, arm, outdir, series, page):
    import copy
    ra.set_variant("X3")
    install_patch(arm)
    GUARD_LOG.clear()
    for g in ra.GEOM.values():
        g.clear()
    t0 = time.perf_counter()
    try:
        clean, met = wb.run_slice(inp, detector, img, copy.deepcopy(boxes))
    except Exception as exc:
        row = {"series": series, "page": page, "arm": arm,
               "clean_sec": round(time.perf_counter() - t0, 2),
               "error": f"{type(exc).__name__}: {exc}"[:200]}
        print(f"{series}/{page} {arm}: ERROR {row['error']}", flush=True)
        return row
    sec = time.perf_counter() - t0
    sm = wb.slice_metrics(img, clean, comp)
    bm = bw_metrics(img, clean, comp)
    caps = sum(1 for g in GUARD_LOG if g["radius"] == 2)
    row = {"series": series, "page": page, "arm": arm, "boxes": len(boxes),
           "clean_sec": round(sec, 2), "model_ms": met.get("lama_model_ms", 0),
           "model_runs": met.get("lama_model_runs", 0),
           "lama_regions": met.get("lama_regions", 0),
           "smart_fill_regions": met.get("smart_fill_regions", 0),
           "screentone_fill_regions": met.get("screentone_fill_regions", 0),
           "leftover_boxes_total": met.get("leftover_boxes_total", 0),
           "ghost_pct": sm["ghost_pct"], "fringe_pct": sm["fringe_pct"],
           "fill_dev": sm["fill_dev"], "seam_out": sm["seam_out"],
           "art_grad_ratio": sm["art_grad_ratio"], **bm,
           "guard_caps": caps, "guard_calls": len(GUARD_LOG), "error": ""}
    od = outdir / f"clean-{arm}"
    od.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(od / f"{series}_{page}.jpg"), clean,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    if arm == "W0":
        od0 = outdir / "orig"
        od0.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(od0 / f"{series}_{page}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{series}/{page} {arm}: {sec:.1f}s ghost={sm['ghost_pct']} "
          f"out={bm['outside_mae']} band={bm['band_mae']} "
          f"btone={bm['band_tone_mae']} bgrad={bm['band_grad_ratio']} "
          f"seam={sm['seam_out']} caps={caps}/{len(GUARD_LOG)}", flush=True)
    return row


def run_bw(pages_arg, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "bw_gate.csv"
    detector = _sessions()
    inp = make_inpainter()
    # probe: guard patch must be live
    ra.set_variant("X3")
    install_patch("DM10G")
    assert "_GUARD_LOG" in _LAST_FILL_SRC[0], "guard patch not live"
    print("[probe] DM10G guard patch live", flush=True)
    pages = []
    for series in ("kunon", "busybody"):
        for p in sorted((PKG / "bw" / series).glob("*.png")):
            pages.append((series, p.stem, p))
    if pages_arg != "all":
        keep = set(pages_arg.split(","))
        pages = [x for x in pages if f"{x[0]}_{x[1]}" in keep]
    done = set()
    if csv_path.is_file():
        for r in csv.DictReader(open(csv_path)):
            if r.get("error", "") == "":
                done.add((r["series"], r["page"], r["arm"]))
    for series, page, path in pages:
        img = cv2.imread(str(path))
        boxes = detector.detect(img)
        boxes = kd.split_waist_boxes(boxes)
        comp = comp_mask(img.shape[:2], boxes)
        for arm in ARMS_BW:
            if (series, page, arm) in done:
                continue
            append_row(csv_path, run_page(inp, detector, img, boxes, comp,
                                          arm, outdir, series, page))
            ra.trim_memory()
    print("BW GATE DONE", flush=True)


def run_tone(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "tone_gate.csv"
    inp = make_inpainter()
    fields = ["case", "arm", "mae", "psnr", "bad25_pct", "dark_phantom_pct",
              "bright_phantom_pct", "seam_ring_mae", "outside_mae", "pt_mae",
              "fft_mag_rel_l1", "wall_ms_median", "model_ms_median",
              "guard_caps", "guard_calls", "error"]
    OLD = PKG / "screentone"
    for stem, tag in [("screentone_s40", "s40"), ("screentone_s80", "s80")]:
        img = cv2.imread(str(OLD / "inputs" / f"{stem}.png"))
        tight = cv2.imread(str(OLD / "inputs" / f"{stem}_mask_tight.png"),
                           cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(OLD / "gt" / "screentone.png"))
        boxes = ra.line_boxes(tight)
        for arm in ARMS_BW:
            ra.set_variant("X3")
            install_patch(arm)
            os.environ["ABLATE_SCREENTONE_FILL"] = "1"
            GUARD_LOG.clear()
            try:
                inp.inpaint(img, boxes)
                timings, model_ms, out0 = [], [], None
                for rep in range(2):
                    t0 = time.perf_counter()
                    out = inp.inpaint(img, boxes)
                    timings.append((time.perf_counter() - t0) * 1000)
                    model_ms.append(float(inp.last_metrics().get("lama_model_ms", 0)))
                    if rep == 0:
                        out0 = out
            except Exception as exc:
                row = {"case": tag, "arm": arm,
                       "error": f"{type(exc).__name__}: {exc}"[:200]}
                print(f"{tag} {arm}: ERROR {exc}", flush=True)
            else:
                sc = gt_metrics(out0, gt, tight, inp=img)
                pt = phase_tolerant(out0, gt, tight)
                import statistics
                row = {"case": tag, "arm": arm, "mae": sc["mae"], "psnr": sc["psnr"],
                       "bad25_pct": sc["bad25_pct"],
                       "dark_phantom_pct": sc["dark_phantom_pct"],
                       "bright_phantom_pct": sc["bright_phantom_pct"],
                       "seam_ring_mae": sc["seam_ring_mae"],
                       "outside_mae": sc["outside_mae"], "pt_mae": pt["pt_mae"],
                       "fft_mag_rel_l1": pt["fft_mag_rel_l1"],
                       "wall_ms_median": round(statistics.median(timings), 1),
                       "model_ms_median": round(statistics.median(model_ms), 1),
                       "guard_caps": sum(1 for g in GUARD_LOG if g["radius"] == 2),
                       "guard_calls": len(GUARD_LOG), "error": ""}
                cv2.imwrite(str(outdir / f"{tag}-{arm}.png"), out0)
                print(f"{tag} {arm}: mae={sc['mae']} pt={pt['pt_mae']} "
                      f"seam={sc['seam_ring_mae']} out={sc['outside_mae']}", flush=True)
            new = not csv_path.is_file() or csv_path.stat().st_size == 0
            with open(csv_path, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k, "") for k in fields})
            ra.trim_memory()
    print("TONE GATE DONE", flush=True)


CH124_SUB = ["001_64", "001_46", "001_47", "001_36", "001_37", "001_38",
             "001_76", "001_81", "001_10", "001_50"]
WUD_GLOW = ["001_46", "001_60", "001_93"]


def run_glow64(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "glow64_gate.csv"
    detector = _sessions()
    inp = make_inpainter()
    guard_dump = {}
    # ch124 subset
    chdir = PKG / "ch124" / "slices"
    for stem in CH124_SUB:
        img = cv2.imread(str(chdir / f"{stem}.png"))
        boxes = kd.split_waist_boxes(detector.detect(img))
        comp = comp_mask(img.shape[:2], boxes)
        for arm in ARMS_GLOW:
            row = run_page(inp, detector, img, boxes, comp, arm, outdir,
                           "ch124", stem)
            append_row(csv_path, row)
            guard_dump[f"ch124/{stem}/{arm}"] = list(GUARD_LOG)
            ra.trim_memory()
    # wudang glow slices via checkpoints
    recs = wb.load_checkpoints()
    for stem in WUD_GLOW:
        name = f"{stem}.png"
        if name not in recs:
            print(f"wudang {stem}: no checkpoint rec, skip", flush=True)
            continue
        src_arm, rec = recs[name]
        img = cv2.imread(str(ra.ROOT / "slices" / name))
        comp = cv2.imread(str(ra.ROOT / "runs" / src_arm / "masks" / name),
                          cv2.IMREAD_GRAYSCALE)
        boxes = wb.boxes_from_rec(rec, comp)
        for arm in ARMS_GLOW:
            row = run_page(inp, detector, img, boxes, comp, arm, outdir,
                           "wudang", stem)
            append_row(csv_path, row)
            guard_dump[f"wudang/{stem}/{arm}"] = list(GUARD_LOG)
            ra.trim_memory()
    (outdir / "guard_stats.json").write_text(json.dumps(guard_dump, indent=1))
    print("GLOW64 GATE DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bw", "tone", "glow64"])
    ap.add_argument("--pages", default="all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if args.mode == "bw":
        run_bw(args.pages, out)
    elif args.mode == "tone":
        run_tone(out)
    else:
        run_glow64(out)


if __name__ == "__main__":
    main()
