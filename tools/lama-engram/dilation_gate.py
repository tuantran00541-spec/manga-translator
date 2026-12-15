#!/usr/bin/env python3
"""Engram-transfer Phase 1: mask-dilation ablation for LaMa ghost-glow.

Advisor-mandated decisive test (session6-engram-claudecode): before any
texture memory, prove the ghost-glow disease is not plain mask coverage.
Arms (all X3 config, paired per slice, ghost scored on the FIXED saved
composite mask so numbers stay comparable across arms):

  W{k}: winner opset18 + extra mask dilation k px, k in --ks
  S0 : stack + k=0 (paired reference; must reproduce the prior gate)
  S{k}: stack + extra dilation k (--stack-ks), disease attribution control

Extra dilation wraps mask_builder.build_mask's RETURN value (covers the
precise-mask path, which adaptive_dilate_mask does not touch) with an
ellipse kernel of radius k. k=0 is a strict no-op.

Runs inside the lama-ablation-assets pkg (PKG env), reusing the
run_ablation / run_ch124_gate machinery: same boxes, same detector
sessions, same slice_metrics. Modes: wudang | ch124 | halo | tone.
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
PKG = Path(os.environ.get("PKG", "."))

ra = wb = kd = cm = None


def _load_rig():
    """Import the pkg rig lazily (tone mode runs without the pkg)."""
    global ra, wb, kd, cm
    if ra is None:
        sys.path.insert(0, str(PKG / "rig"))
        import run_ablation as _ra
        ra = _ra
        wb, kd, cm = _ra.wb, _ra.kd, _ra.cm
    return ra

EXTRA_K = [0]
_orig_build_mask = None


def install_dilation_patch():
    """Wrap build_mask so every mask the inpainter sees grows by EXTRA_K px."""
    global _orig_build_mask
    from app.detector import mask_builder as mb
    from app.inpaint import lama_inpainter as li
    _orig_build_mask = mb.build_mask

    def wrapped(*args, **kwargs):
        m = _orig_build_mask(*args, **kwargs)
        k = EXTRA_K[0]
        if k and m is not None and np.any(m > 127):
            kern = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
            m = cv2.dilate(m, kern, iterations=1)
        return m

    mb.build_mask = wrapped
    li.build_mask = wrapped
    return wrapped


def make_inpainter_for(model_name):
    wb.LAMA = str(PKG / "models" / f"lama-{model_name}.onnx")
    inp = wb.make_inpainter("lama")
    inp.preload()
    return inp


FIELDS = None  # set in _load_rig callers via ra.WFIELDS


def append_row(csv_path, row):
    fields = ["arm", "model", "k", "boxes"] + ra.WFIELDS
    new = not csv_path.is_file() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def run_arm(inp, detector, img, boxes, comp, arm, model_name, k, outdir, name):
    EXTRA_K[0] = k
    ra.set_variant("X3")
    for g in ra.GEOM.values():
        g.clear()
    t0 = time.perf_counter()
    try:
        clean, met = wb.run_slice(inp, detector, img, boxes)
    except Exception as exc:
        row = {"arm": arm, "model": model_name, "k": k, "slice": name,
               "variant": "X3", "clean_sec": round(time.perf_counter() - t0, 2),
               "error": f"{type(exc).__name__}: {exc}"[:200]}
        print(f"{name} {arm}: ERROR {row['error']}", flush=True)
        return row
    sec = time.perf_counter() - t0
    sm = wb.slice_metrics(img, clean, comp)
    cap_hit, downscaled = ra.geom_summary()
    row = {"arm": arm, "model": model_name, "k": k, "slice": name,
           "variant": "X3", "clean_sec": round(sec, 2),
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
          f"runs={row['model_runs']} left={row['leftover_boxes_total']}",
          flush=True)
    return row


def arms_list(ks, stack_ks):
    arms = [(f"W{k}", "winner", k) for k in ks]
    arms += [(f"S{k}", "stack", k) for k in stack_ks]
    return arms


def run_wudang(slices, ks, stack_ks, outdir):
    _load_rig()
    import onnxruntime as ort
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "dilation_wudang.csv"
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(wb.CTD, opts,
                                       providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(wb.KIUYHA)
    recs = wb.load_checkpoints()
    names = sorted(recs)
    if slices != "all":
        keep = set(slices.split(","))
        names = [n for n in names if n.replace(".png", "") in keep]
    arms = arms_list(ks, stack_ks)
    inps = {}
    done = set()
    if csv_path.is_file():
        for r in csv.DictReader(open(csv_path)):
            if r.get("error", "") == "":
                done.add((r["slice"], r["arm"]))
    # Patch probe: extra dilation must strictly grow a real built mask.
    src_arm, rec = recs[names[0]]
    img0 = cv2.imread(str(ra.ROOT / "slices" / names[0]))
    comp0 = cv2.imread(str(ra.ROOT / "runs" / src_arm / "masks" / names[0]),
                       cv2.IMREAD_GRAYSCALE)
    boxes0 = wb.boxes_from_rec(rec, comp0)
    from app.detector.mask_builder import build_mask as _bm  # patched
    areas = {}
    for k in (0, max(ks)):
        EXTRA_K[0] = k
        m = _bm(img0.shape[:2], boxes0, img0)
        areas[k] = int((m > 127).sum())
    print(f"[probe] build_mask area k=0:{areas[0]} k={max(ks)}:{areas[max(ks)]}",
          flush=True)
    assert areas[max(ks)] > areas[0], "dilation patch does not grow mask"
    for name in names:
        src_arm, rec = recs[name]
        img = cv2.imread(str(ra.ROOT / "slices" / name))
        comp = cv2.imread(str(ra.ROOT / "runs" / src_arm / "masks" / name),
                          cv2.IMREAD_GRAYSCALE)
        boxes = wb.boxes_from_rec(rec, comp)
        for arm, model_name, k in arms:
            if (name, arm) in done:
                continue
            if model_name not in inps:
                inps[model_name] = make_inpainter_for(model_name)
            row = run_arm(inps[model_name], detector, img, boxes, comp,
                          arm, model_name, k, outdir, name)
            append_row(csv_path, row)
            ra.trim_memory()
    print("DILATION WUDANG DONE", flush=True)


def run_ch124(slices, ks, stack_ks, outdir):
    _load_rig()
    import copy
    import onnxruntime as ort
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "dilation_ch124.csv"
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(wb.CTD, opts,
                                       providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(wb.KIUYHA)
    chdir = PKG / "ch124" / "slices"
    names = sorted(p.name for p in chdir.glob("*.png"))
    if slices != "all":
        keep = set(slices.split(","))
        names = [n for n in names if n.replace(".png", "") in keep]
    arms = arms_list(ks, stack_ks)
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
        for arm, model_name, k in arms:
            if (name, arm) in done:
                continue
            if model_name not in inps:
                inps[model_name] = make_inpainter_for(model_name)
            row = run_arm(inps[model_name], detector, img,
                          copy.deepcopy(boxes), comp,
                          arm, model_name, k, outdir, name)
            row["boxes"] = len(boxes)
            append_row(csv_path, row)
            ra.trim_memory()
    print("DILATION CH124 DONE", flush=True)


# --------------------------------------------------------------------------
# Halo-width profile on glow slices (grounds the k grid)
# --------------------------------------------------------------------------
def halo_profile(orig, comp, max_d=32):
    m = comp > 127
    o = orig.astype(np.float32)
    k19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    ring = (cv2.dilate(m.astype(np.uint8), k19) > 0) & ~m
    bg = np.median(o[ring], axis=0)
    dev = np.max(np.abs(o - bg), axis=2)
    lum = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    ink = m & (dev > 40)
    bands = []
    for d in range(1, max_d + 1):
        band = (~m) & (dist >= d - 0.5) & (dist < d + 0.5)
        if band.sum() < 20:
            bands.append({"d": d, "n": int(band.sum())})
            continue
        bands.append({
            "d": d, "n": int(band.sum()),
            "dev_mean": round(float(dev[band].mean()), 2),
            "frac_dev40": round(float((dev[band] > 40).mean()), 4),
            "lum_mean": round(float(lum[band].mean()), 2),
            "lum_p90": round(float(np.percentile(lum[band], 90)), 2),
        })
    width = 0
    for b in bands:
        if b.get("frac_dev40", 0) > 0.05:
            width = b["d"]
        elif width and b.get("frac_dev40", 0) <= 0.02:
            break
    return {"ink_px": int(ink.sum()), "mask_px": int(m.sum()),
            "bg_median": [round(float(v), 1) for v in bg],
            "halo_width_px": width, "bands": bands}


def run_halo(slice_names, outdir):
    _load_rig()
    outdir.mkdir(parents=True, exist_ok=True)
    recs = wb.load_checkpoints()
    res = {}
    for name in slice_names:
        src_arm, _rec = recs[name]
        img = cv2.imread(str(ra.ROOT / "slices" / name))
        comp = cv2.imread(str(ra.ROOT / "runs" / src_arm / "masks" / name),
                          cv2.IMREAD_GRAYSCALE)
        res[name] = halo_profile(img, comp)
        print(f"[halo] {name}: width={res[name]['halo_width_px']}px "
              f"ink={res[name]['ink_px']}", flush=True)
    with open(outdir / "halo_profile.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("HALO DONE", flush=True)


# --------------------------------------------------------------------------
# Raw tone/LO09 dilation cost (winner ONNX direct, ORT)
# --------------------------------------------------------------------------
def run_tone(ks, outdir):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                           / "lama-github-train"))
    import eval_gate as eg
    import onnxruntime as ort
    outdir.mkdir(parents=True, exist_ok=True)
    cases_dir = (Path(__file__).resolve().parent.parent
                 / "lama-github-train" / "eval_cases")
    synth, lo09, _w = eg.load_cases(str(cases_dir))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(PKG / "models" / "lama-winner.onnx"),
                                opts, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]

    def ort_run(bgr, mask):
        canvas, mcanvas, geom = eg.prep_canvas(bgr, mask)
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        img = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        mm = np.ascontiguousarray(
            (mcanvas > 127).astype(np.float32)[None, None])
        feed = {in_names[0]: img, in_names[1]: mm}
        out = sess.run(None, feed)[0]
        arr = np.clip(np.rint(out[0].transpose(1, 2, 0) * 255.0),
                      0, 255).astype(np.uint8)
        return eg.unpad(arr[:, :, ::-1].copy(), geom)

    def dilate(mask, k):
        if k == 0:
            return mask
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                         (2 * k + 1, 2 * k + 1))
        return cv2.dilate(mask, kern, iterations=1)

    res = {"synth": {}, "lo09": {}}
    for cid, (bgr, mask, gt) in synth.items():
        res["synth"][cid] = {}
        for k in ks:
            out = ort_run(bgr, dilate(mask, k))
            s = eg.synth_scores(out, gt, mask)  # scored on ORIGINAL hole
            band = (dilate(mask, k) > 127) & ~(mask > 127)
            s["band_mae"] = (round(float(np.abs(
                out.astype(np.float32) - gt.astype(np.float32))[band].mean()), 2)
                if band.any() else 0.0)
            s["mae_dilated_hole"] = round(eg.synth_mae(out, gt,
                                                       dilate(mask, k)), 2)
            res["synth"][cid][str(k)] = s
            print(f"[tone] {cid} k={k}: mae={s['mae']} pt={s['pt_mae']} "
                  f"band={s['band_mae']}", flush=True)
    lo_bgr, lo_mask, lo_core = lo09
    for k in ks:
        out = ort_run(lo_bgr, dilate(lo_mask, k))
        m = eg.ghost_metrics(out, lo_bgr, lo_mask, lo_core)
        res["lo09"][str(k)] = m
        print(f"[tone] LO09 k={k}: |t|={m['abs_template_corr']}", flush=True)
    with open(outdir / "tone_dilation.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("TONE DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["wudang", "ch124", "halo", "tone"])
    ap.add_argument("--slices", default="all")
    ap.add_argument("--ks", default="0,3,6,10,16")
    ap.add_argument("--stack-ks", default="0,6")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ks = [int(v) for v in args.ks.split(",") if v.strip() != ""]
    stack_ks = [int(v) for v in args.stack_ks.split(",") if v.strip() != ""]
    outdir = Path(args.out)
    if args.mode != "tone":
        _load_rig()  # puts app-copy on sys.path via run_worker_b
        install_dilation_patch()
    if args.mode == "wudang":
        run_wudang(args.slices, ks, stack_ks, outdir)
    elif args.mode == "ch124":
        run_ch124(args.slices, ks, stack_ks, outdir)
    elif args.mode == "halo":
        names = (["001_46.png", "001_60.png", "001_93.png"]
                 if args.slices == "all" else args.slices.split(","))
        run_halo(names, outdir)
    elif args.mode == "tone":
        run_tone(ks, outdir)


if __name__ == "__main__":
    main()
