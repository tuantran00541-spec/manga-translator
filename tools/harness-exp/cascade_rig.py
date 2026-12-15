#!/usr/bin/env python3
"""Harness experiment E2: Hayai -> LaMa cascade with ghost verifier.

Data: hayai-eval-slices-v1 Wudang package (102 slices, boxes.jsonl +
masks + packaged Kiuyha/CTD ONNX), same reconstruction as
train/hayai-bulk/app_gates.py gate_wudang (pad48, leftover x3).

Arms (same boxes/masks for every arm):
  hayai_only : Hayai ft2 clean (run_clean, leftover x3)
  lama_only  : LaMa stack clean (app Inpainter, force_lama, leftover x3)
  cascade    : Hayai clean -> per-box ghost verifier (slice_metrics on
               the box mask: ghost_pct) -> boxes with ghost_pct > THR
               escalate to LaMa inpaint on the Hayai clean -> final
               leftover x3 with LaMa on escalated boxes only.

Metrics per arm: ink-weighted ghost_pct, resid_mean, fringe_pct
(slice_metrics chapter aggregate, app_gates.wudang_agg semantics),
clean_sec total, model runs, escalation rate (cascade).
"""
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train" / "hayai-bulk"))
import app_gates as ag  # noqa: E402
from app.detector import ctd_mask as cm  # noqa: E402
from app.detector import kiuyha_detector as kd  # noqa: E402
from app.inpaint import clustering as cl  # noqa: E402

GHOST_THR = 8.0  # per-box ghost_pct escalation threshold


def make_lama_inpainter(lama_path):
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    inp._prefer_dynamic = True
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def box_mask(comp, box):
    m = np.zeros(comp.shape, bool)
    x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if box.mask is not None:
        m[y1:y2, x1:x2] = box.mask > 0
    else:
        m[y1:y2, x1:x2] = comp[y1:y2, x1:x2] > 0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices-dir", required=True)
    ap.add_argument("--hayai-onnx", required=True)
    ap.add_argument("--lama-onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--ghost-thr", type=float, default=GHOST_THR)
    args = ap.parse_args()

    slices_dir = Path(args.slices_dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    wdir = slices_dir / "wudang"
    recs = {}
    for line in (wdir / "boxes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["slice"]] = r
    names = sorted(recs)
    if args.max_slices:
        names = names[:args.max_slices]
    print(f"slices={len(names)} ghost_thr={args.ghost_thr}", flush=True)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(str(slices_dir / "models" / "ctd_wudang.onnx"),
                                       opts, providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(str(slices_dir / "models" / "kiuyha_wudang.onnx"))
    hayai_inp = ag.make_inpainter(args.hayai_onnx, ag.HayaiNoStretchWrapper)
    lama_inp = make_lama_inpainter(args.lama_onnx)
    cl.INPAINT_CROP_PADDING = 48

    rows = []
    for name in names:
        rec = recs[name]
        img = cv2.imread(str(wdir / "slices" / name))
        comp = cv2.imread(str(wdir / "masks" / name), cv2.IMREAD_GRAYSCALE)
        if img is None or comp is None:
            rows.append({"slice": name, "arm": "", "error": "slice/mask missing"})
            continue
        boxes = ag.boxes_from_rec(rec, comp)

        # --- hayai_only ---
        t0 = time.perf_counter()
        clean_h, met_h = ag.run_clean(hayai_inp, detector, img, boxes)
        t_h = time.perf_counter() - t0
        sm_h = ag.slice_metrics(img, clean_h, comp)
        rows.append({"slice": name, "arm": "hayai_only", "clean_sec": round(t_h, 2),
                     "model_runs": met_h.get("lama_model_runs", 0),
                     "escalated": 0, "n_boxes": len(boxes), **sm_h, "error": ""})

        # --- lama_only ---
        t0 = time.perf_counter()
        clean_l, met_l = ag.run_clean(lama_inp, detector, img, boxes)
        t_l = time.perf_counter() - t0
        sm_l = ag.slice_metrics(img, clean_l, comp)
        rows.append({"slice": name, "arm": "lama_only", "clean_sec": round(t_l, 2),
                     "model_runs": met_l.get("lama_model_runs", 0),
                     "escalated": 0, "n_boxes": len(boxes), **sm_l, "error": ""})

        # --- cascade: verifier per box on hayai clean, escalate failures ---
        t0 = time.perf_counter()
        esc = []
        for b in boxes:
            if not (b.safe_to_inpaint and not b.deferred_reason):
                continue
            bm = box_mask(comp, b)
            if bm.sum() < 50:
                continue
            smb = ag.slice_metrics(img, clean_h, bm.astype(np.uint8) * 255)
            if smb["ghost_pct"] > args.ghost_thr:
                esc.append(b)
        clean_c = clean_h
        runs_c = met_h.get("lama_model_runs", 0)
        if esc:
            # LaMa re-cleans escalated boxes on the ORIGINAL image (no
            # error accumulation on Hayai output), then composites the
            # escalated regions into the Hayai clean.
            lama_redo = lama_inp.inpaint(img, esc)
            runs_c += lama_inp.last_metrics().get("lama_model_runs", 0)
            region = np.zeros(comp.shape, bool)
            for b in esc:
                region |= box_mask(comp, b)
            region = cv2.dilate(region.astype(np.uint8),
                                 np.ones((5, 5), np.uint8)) > 0
            clean_c = clean_h.copy()
            clean_c[region] = lama_redo[region]
            # leftover x3 on escalated boxes with LaMa (production semantics)
            targets, seen = esc, set()
            for _ in range(3):
                leftovers = [b for b in detector.leftover_boxes(clean_c, targets)
                             if (b.x1, b.y1, b.x2, b.y2) not in seen]
                if not leftovers:
                    break
                seen.update((b.x1, b.y1, b.x2, b.y2) for b in leftovers)
                clean_c = lama_inp.inpaint(clean_c, leftovers)
                runs_c += lama_inp.last_metrics().get("lama_model_runs", 0)
                targets = leftovers
        t_c = time.perf_counter() - t0 + t_h
        sm_c = ag.slice_metrics(img, clean_c, comp)
        rows.append({"slice": name, "arm": "cascade", "clean_sec": round(t_c, 2),
                     "model_runs": runs_c, "escalated": len(esc),
                     "n_boxes": len(boxes), **sm_c, "error": ""})
        print(f"{name}: hayai ghost={sm_h['ghost_pct']} {t_h:.1f}s | "
              f"lama ghost={sm_l['ghost_pct']} {t_l:.1f}s | "
              f"cascade ghost={sm_c['ghost_pct']} esc={len(esc)}/{len(boxes)} {t_c:.1f}s",
              flush=True)

    fields = ["slice", "arm", "clean_sec", "model_runs", "escalated", "n_boxes",
              "ink_px", "ghost_pct", "resid_mean", "fringe_pct", "error"]
    with open(out / "cascade.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    agg = {}
    for arm in ("hayai_only", "lama_only", "cascade"):
        rs = [r for r in rows if r["arm"] == arm and not r["error"]]
        ink = sum(float(r["ink_px"]) for r in rs) or 1.0
        agg[arm] = {
            "slices": len(rs),
            "ghost_pct_inkw": round(sum(float(r["ghost_pct"]) * float(r["ink_px"]) for r in rs) / ink, 2),
            "resid_mean_inkw": round(sum(float(r["resid_mean"]) * float(r["ink_px"]) for r in rs) / ink, 3),
            "fringe_pct_inkw": round(sum(float(r["fringe_pct"]) * float(r["ink_px"]) for r in rs) / ink, 2),
            "clean_sec_total": round(sum(float(r["clean_sec"]) for r in rs), 1),
            "model_runs_total": sum(int(r["model_runs"]) for r in rs),
            "escalated_boxes": sum(int(r["escalated"]) for r in rs),
            "n_boxes_total": sum(int(r["n_boxes"]) for r in rs),
        }
    (out / "summary.json").write_text(json.dumps({"arms": agg}, indent=1))
    print("CELL DONE", json.dumps(agg), flush=True)


if __name__ == "__main__":
    main()
