#!/usr/bin/env python3
"""Narrow-strip shout diagnostic: which remaining S4 gate mops isolated
shout bubbles on narrow strips? (OPEN from ablation run 49129518870:
detect() gate 1/6 meanIoU 0.159 -> F2 0.326 vs detect_slice 5/6 0.722.)

Method: dm5-s2 + F2 base (monkeypatch spec). For each gate slice
(001_37/43/54/70/90 + 001_24 shout slice, GT v2-fixed 6 instances):
  - detect_slice (raw S0-ish path, reference)
  - detect() full slice
  - detect() on narrow crop (GT box +-25% margin, full width) — strip effect
  - detect() full slice with ONE extra remaining gate disabled per arm:
    white_display, mask_swap, clamp, split, rescue, paper_nms, coverage,
    bridge, glyph, antijunk, bubble_masks, braille, largetext(already off),
    overview, halves, page_boxes, native_aux, packed_rotated, rotated_fallback
  - detect() with ALL remaining gates off (floor test)
Score per GT instance: best IoU, cover, pass@0.5, best pred box.
One process per arm (monkeypatch is single-config): this script re-execs
itself per arm via --arm-one. Output: diag.json + DIAG.md table.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
F2 = ["dedupe", "gl_tiny", "gl_periodic", "aj1", "aj2", "refine",
      "largetext", "lineart", "join", "tighten", "allnms35xov"]
EXTRA = ["white_display", "mask_swap", "clamp", "split", "rescue", "paper_nms",
         "coverage", "bridge", "glyph", "antijunk", "bubble_masks", "braille",
         "overview", "halves", "page_boxes", "native_aux", "packed_rotated",
         "rotated_fallback", "aux_strict", "maskless_score", "enhanced_ctd",
         "rotated_mask", "opponent_mask"]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2-ix1)*(iy2-iy1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def cover(box, preds):
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2-x1, y2-y1
    if w <= 0 or h <= 0:
        return 0.0
    m = np.zeros((h, w), bool)
    for p in preds:
        ix1, iy1 = max(x1, int(p[0]))-x1, max(y1, int(p[1]))-y1
        ix2, iy2 = min(x2, int(p[2]))-x1, min(y2, int(p[3]))-y1
        if ix2 > ix1 and iy2 > iy1:
            m[iy1:iy2, ix1:ix2] = True
    return float(m.mean())


def score(preds, gt_rows):
    out = []
    for g in gt_rows:
        gb = g["box"]
        best = max((iou(gb, p[:4]) for p in preds), default=0.0)
        bp = max(preds, key=lambda p: iou(gb, p[:4]), default=None) if preds else None
        out.append({"slice": g["slice"], "text": g["text"], "iou": round(best, 4),
                    "cover": round(cover(gb, [p[:4] for p in preds]), 4),
                    "pass": bool(best >= 0.5),
                    "best_pred": [int(v) for v in bp[:4]] if bp else None})
    return out


def run_arm(args):
    os.environ["MANGA_KIUYHA_F2"] = "0"
    if args.aux_onnx:
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = str(Path(args.aux_onnx).resolve())
    sys.path.insert(0, str(args.app_copy)); sys.path.insert(0, str(HERE))
    import app.detector.kiuyha_detector as kd
    import app.detector.ctd_mask as cm
    import app.detector.bubble_refine as br
    import app.detector.boxes as boxes_mod
    import run_ablation
    cm.CTD_MODEL = Path(args.ctd_onnx); cm._session = None
    det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=0.25)
    gates = run_ablation.Gates(kd, cm, br, boxes_mod)
    for g in F2 + ([args.arm_one] if args.arm_one not in ("base", "alloff") else
                   (EXTRA if args.arm_one == "alloff" else [])):
        try:
            gates.apply(g)
        except Exception as e:
            print(f"gate {g} apply failed: {e}", flush=True)

    gt = json.loads((HERE / "wudang_gate_gt_v2_fixed.json").read_text())
    by_slice = {}
    for g in gt:
        by_slice.setdefault(g["slice"], []).append(g)
    slices = sorted(set(list(by_slice) + ["001_24"]))
    rows = []
    for stem in slices:
        p = Path(args.slices) / f"{stem}.png"
        if not p.exists():
            p = next(Path(args.slices).glob(f"{stem}.*"), None)
        if p is None:
            continue
        img = cv2.imread(str(p))
        grows = by_slice.get(stem, [])
        # detect_slice reference
        try:
            ds = [(int(a), int(b), int(c), int(d), float(e)) for a, b, c, d, e in det.detect_slice(img)]
        except Exception as e:
            ds = []; print(f"{stem} detect_slice err {e}", flush=True)
        rows.append({"arm": args.arm_one, "mode": "detect_slice", "slice": stem,
                     "n_pred": len(ds), "scores": score(ds, grows)})
        # detect() full
        try:
            full = [(int(b.x1), int(b.y1), int(b.x2), int(b.y2), float(b.confidence))
                    for b in det.detect(img)]
        except Exception as e:
            full = []; print(f"{stem} detect err {e}", flush=True)
        rows.append({"arm": args.arm_one, "mode": "detect_full", "slice": stem,
                     "n_pred": len(full), "scores": score(full, grows)})
        # detect() narrow crop per GT instance (full width, GT y +-25% h)
        for g in grows:
            gb = g["box"]; H = img.shape[0]
            m = int(0.25 * (gb[3]-gb[1]))
            y1, y2 = max(0, gb[1]-m), min(H, gb[3]+m)
            crop = img[y1:y2]
            try:
                cp = [(int(b.x1), int(b.y1)+y1, int(b.x2), int(b.y2)+y1, float(b.confidence))
                      for b in det.detect(crop)]
            except Exception as e:
                cp = []; print(f"{stem} crop err {e}", flush=True)
            rows.append({"arm": args.arm_one, "mode": "detect_crop", "slice": stem,
                         "text": g["text"], "n_pred": len(cp), "scores": score(cp, [g])})
    Path(args.out_one).write_text(json.dumps(rows, indent=1))
    print(f"arm {args.arm_one}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-copy", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--aux-onnx", default="")
    ap.add_argument("--ctd-onnx", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm-one", default="")
    ap.add_argument("--out-one", default="")
    ap.add_argument("--arms", default="")
    args = ap.parse_args()
    if args.arm_one:
        run_arm(args); return
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] or ["base", "alloff"] + EXTRA
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for arm in arms:
        one = out / f"diag_{arm}.json"
        cmd = [sys.executable, __file__, "--app-copy", args.app_copy, "--onnx", args.onnx,
               "--ctd-onnx", args.ctd_onnx, "--slices", args.slices, "--out", str(out),
               "--arm-one", arm, "--out-one", str(one)]
        if args.aux_onnx:
            cmd += ["--aux-onnx", args.aux_onnx]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(f"--- {arm} rc={r.returncode}\n{r.stdout[-500:]}\n{r.stderr[-500:]}", flush=True)
        if one.exists():
            all_rows += json.loads(one.read_text())
    (out / "diag.json").write_text(json.dumps(all_rows, indent=1))
    # DIAG.md: per arm x mode meanIoU/pass over 6 GT instances
    lines = ["# Strip diagnostic — meanIoU / pass@0.5 (6 GT v2-fixed)", "",
             "| arm | detect_slice | detect_full | detect_crop |", "|---|---|---|---|"]
    for arm in arms:
        cells = []
        for mode in ("detect_slice", "detect_full", "detect_crop"):
            sc = [s for r in all_rows if r["arm"] == arm and r["mode"] == mode for s in r["scores"]]
            cells.append(f"{np.mean([s['iou'] for s in sc]):.3f} / {sum(s['pass'] for s in sc)}/{len(sc)}"
                         if sc else "—")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "Per-instance detect_full IoU:", "",
              "| arm | " + " | ".join(f"{g['slice']} {g['text'][:14]}" for g in
              json.loads((HERE/'wudang_gate_gt_v2_fixed.json').read_text())) + " |",
              "|---|" + "---|" * 6]
    for arm in arms:
        sc = [s for r in all_rows if r["arm"] == arm and r["mode"] == "detect_full" for s in r["scores"]]
        lines.append(f"| {arm} | " + " | ".join(f"{s['iou']:.3f}" for s in sc) + " |")
    (out / "DIAG.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
