#!/usr/bin/env python3
"""Kiuyha embedding e2e gate rig (one arm x one chapter per run).

Adapted from tools/kiuyha-f2-e2e/e2e_gate_rig.py (same CTD/LaMa/ghost/lost
scoring). Arms: A = production nextleg+F2 (no hook), E = embedding on,
Eoff = hook identity (must equal A), Eshuffle = permuted-embedding control.
Extra outputs: s0_boxes.jsonl, emb_log.json, emb_stats.json.

Pipeline per slice: Kiuyha detect() (full S4 path, conf 0.25) -> CTD champion
phe_hn06v2_s0 live mask via app ctd_mask.letter_mask (current decode,
REACH_ROUNDS=0) -> LaMa stack a125-b2 clean with X3 finishing gates at app
defaults (main >= f1c0752bf: X3 off-by-default), force_lama wiring copied
from tools/ctd-a1-e2e/e2e_rig.py make_inpainter.

Arms:
  dm5f2      dm5-s2 (md5 5599d1d5...) + F2. --f2-mode monkeypatch applies the
             exact ablation F2 spec (run_ablation Gates: disable dedupe,
             gl_tiny, gl_periodic, aj1, aj2, refine, largetext, lineart,
             join, tighten + allnms35xov). --f2-mode app applies nothing
             (worker A's F2 knobs live in the app copy; equivalence proven
             separately by worker A).
  k2dark_old k2dark-s2 (md5 938d42c0...) + old S4 (no disables).

Metrics (per CTD A1 e2e pattern, text-box-weighted):
  GT = gt604.json (604 k2dark-era boxes, label text/art/uncertain, subclass).
  Per GT text box: matched pred = pred with max overlap-share of GT area.
    lost_dialogue: subclass dialogue/narration text box with no pred covering
      >=50% of GT area, OR matched pred CTD seed==0.
    seed0_text / seed0_art: GT text/art box whose matched pred seed==0
      (no pred at all counts as seed0 for text, excluded for art denom parity
      with CTD A1: art seed0 counted only when a pred overlaps >=10%).
    partial: dialogue box covered 10-50%.
  Per pred box: seed_px, grown_px (letter_mask live), ghost-risk after clean
    (ghost_v3 gate: edge_tcorr>0.15 OR (abs_tcorr2>0.3 AND residual>0.5) on
    grown mask vs clean), mask-ghost proxy (ink pixels inside GT box not in
    grown union).
  Churn: cover-retained vs ref_<chapter>.jsonl (k2dark detect_slice boxes,
    cover>=0.5), n_pred, errors, wall secs per stage.

Outputs: boxes.jsonl (churn format), per_gt.csv, per_pred.csv, per_slice.csv,
summary.json, and (unless --no-images) <slice>/{orig,mask,clean}.jpg.
Smoke: --limit N slices (first N sorted, GT slices first if --gt-first).
"""
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np

F2_DISABLE = ["dedupe", "gl_tiny", "gl_periodic", "aj1", "aj2", "refine",
              "largetext", "lineart", "join", "tighten", "allnms35xov"]
HERE = Path(__file__).resolve().parent


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def cover_frac(box, preds):
    x1, y1, x2, y2 = [int(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return 0.0
    m = np.zeros((h, w), bool)
    for p in preds:
        ix1, iy1 = max(x1, int(p[0])) - x1, max(y1, int(p[1])) - y1
        ix2, iy2 = min(x2, int(p[2])) - x1, min(y2, int(p[3])) - y1
        if ix2 > ix1 and iy2 > iy1:
            m[iy1:iy2, ix1:ix2] = True
    return float(m.mean())


def pearson(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a*a).sum() * (b*b).sum())
    return float((a*b).sum()/d) if d > 0 else 0.0


def ghost_metrics(orig, clean, mask_bool):
    """ghost_v3 gate metrics on a grown mask (full-slice coords)."""
    m = mask_bool
    if m.sum() < 50:
        return None
    og = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cg = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & ~m
    if ring.sum() < 50:
        ring = ~m
    ring_med = float(np.median(og[ring])); ring_std = float(np.std(og[ring]))
    ink = m & (np.abs(og - ring_med) > 40)
    if ink.sum() < 30:
        dev = np.abs(og - ring_med); thr = np.percentile(dev[m], 75)
        ink = m & (dev >= thr)
    pol = 1.0 if float(np.mean(og[ink])) < ring_med else -1.0
    hole = (cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & \
           (cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if hole.sum() < 50 or ink.sum() >= hole.sum():
        return None
    excess = pol * (ring_med - cg)
    tcorr = pearson(excess[hole], ink[hole].astype(np.float32))
    gx = cv2.Sobel(cg, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(cg, cv2.CV_32F, 0, 1, ksize=3)
    emag = np.sqrt(gx*gx + gy*gy)
    ink_edge = cv2.Canny(ink.astype(np.uint8)*255, 50, 150).astype(np.float32)/255.0
    ink_edge_d = cv2.dilate(ink_edge, np.ones((3, 3), np.uint8))
    etc = pearson(emag[hole], ink_edge_d[hole])
    resid = float((excess[ink].mean() - excess[hole & ~ink].mean()) / (ring_std + 5.0))
    risk = bool(etc > 0.15 or (abs(tcorr) > 0.3 and resid > 0.5))
    return {"edge_tcorr": round(etc, 4), "abs_tcorr2": round(abs(tcorr), 4),
            "residual": round(resid, 3), "ghost_risk": risk}


def make_inpainter(lama_path):
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


F2_DIR = HERE.parent / "kiuyha-f2-e2e"
EMB_MODE = {"A": None, "E": "on", "Eoff": "off", "Eshuffle": "shuffle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "E", "Eoff", "Eshuffle"])
    ap.add_argument("--f2-mode", default="monkeypatch", choices=["monkeypatch", "app"])
    ap.add_argument("--chapter", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--app-copy", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--aux-onnx", default="")
    ap.add_argument("--ctd-onnx", required=True)
    ap.add_argument("--lama-onnx", required=True)
    ap.add_argument("--exposed-onnx", default="")
    ap.add_argument("--emb-onnx", default="")
    ap.add_argument("--emb-meta", default="")
    ap.add_argument("--gt", default=str(F2_DIR / "gt604.json"))
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gt-first", action="store_true")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    # F2 app-mode env must be set before app.parameters import:
    # dm5f2+app -> MANGA_KIUYHA_F2=1; k2dark_old -> 0 (old S4);
    # monkeypatch mode runs on a pre-F2 app copy, env irrelevant (set 0).
    import os
    os.environ["MANGA_KIUYHA_F2"] = "1" if args.f2_mode == "app" else "0"
    if args.aux_onnx:
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = str(Path(args.aux_onnx).resolve())

    app_copy = Path(args.app_copy)
    sys.path.insert(0, str(app_copy))
    sys.path.insert(0, str(F2_DIR))
    sys.path.insert(0, str(HERE))
    import app.detector.kiuyha_detector as kd
    import app.detector.ctd_mask as cm
    import app.detector.bubble_refine as br
    import app.detector.boxes as boxes_mod
    from app.detector.boxes import BubbleBox

    # CTD champion session: point ctd_mask at champion ONNX
    cm.CTD_MODEL = Path(args.ctd_onnx)
    cm._session = None
    assert cm.REACH_ROUNDS == 0, f"REACH_ROUNDS={cm.REACH_ROUNDS}"

    det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf)
    applied = []
    if args.f2_mode == "monkeypatch":
        import run_ablation
        gates = run_ablation.Gates(kd, cm, br, boxes_mod)
        for g in F2_DISABLE:
            gates.apply(g)
        applied = list(gates.applied)
    emb_mode = EMB_MODE[args.arm]
    if emb_mode is not None:
        import hook as emb_hook
        meta = emb_hook.load_meta(args.emb_meta)
        emb_hook.install_hook(det, kd, args.exposed_onnx, args.emb_onnx, meta,
                              mode=emb_mode, log=True)
        print(f"embedding hook mode={emb_mode} tau_aff={meta.get('tau_aff')} "
              f"tau_sup={meta.get('tau_sup')}", flush=True)
    # capture S0 boxes per slice without a second detect pass
    s0_capture = {}
    _orig_raw_slice = det._raw_slice_boxes

    def _capturing_raw_slice(image):
        found = _orig_raw_slice(image)
        s0_capture["boxes"] = [list(b) for b in found]
        return found

    det._raw_slice_boxes = _capturing_raw_slice
    print(f"arm={args.arm} f2_mode={args.f2_mode} gates_applied={applied}", flush=True)

    gt_all = json.loads(Path(args.gt).read_text())
    gt_by_slice = {}
    for g in gt_all:
        if g["chapter"] == args.chapter:
            stem = Path(g["slice"]).stem
            gt_by_slice.setdefault(stem, []).append(g)

    ref = {}
    ref_path = args.ref or str(F2_DIR / f"ref_{args.chapter}.jsonl")
    if Path(ref_path).exists():
        for line in open(ref_path):
            d = json.loads(line)
            ref[d["unit"]] = [tuple(b[:4]) for b in d["boxes"]]

    slice_files = sorted(p for p in Path(args.slices).rglob("*")
                           if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if args.gt_first:
        slice_files.sort(key=lambda p: (p.stem not in gt_by_slice, p.name))
    if args.limit:
        slice_files = slice_files[:args.limit]
    print(f"slices={len(slice_files)} gt_slices={len(gt_by_slice)}", flush=True)

    inpainter = make_inpainter(args.lama_onnx)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    per_gt, per_pred, per_slice, boxes_out = [], [], [], []
    s0_out, emb_log_out = [], []
    t_all = time.time()

    for sf in slice_files:
        stem = sf.stem
        t0 = time.time()
        img = cv2.imread(str(sf))
        if img is None:
            per_slice.append({"slice": stem, "error": "imread_none"})
            boxes_out.append({"slice": stem, "file": sf.name, "boxes": [], "error": "imread_none"})
            continue
        H, W = img.shape[:2]
        log_mark = len(getattr(det, "_emb_log", []) or [])
        s0_capture.clear()
        try:
            t = time.time(); bboxes = det.detect(img); t_det = time.time() - t
        except Exception as e:
            per_slice.append({"slice": stem, "error": f"detect:{type(e).__name__}:{e}"})
            boxes_out.append({"slice": stem, "file": sf.name, "boxes": [], "error": str(e)})
            continue
        preds = []
        for b in bboxes:
            conf = float(getattr(b, "confidence", getattr(b, "conf", 1.0)))
            if conf < args.conf:
                continue
            preds.append((int(b.x1), int(b.y1), int(b.x2), int(b.y2), conf,
                          str(getattr(b, "source_role", "")), str(getattr(b, "mask_source", ""))))
        boxes_out.append({"slice": stem, "file": sf.name,
                          "boxes": [list(p) for p in preds]})
        s0_out.append({"slice": stem, "file": sf.name,
                       "boxes": s0_capture.get("boxes", [])})
        for entry in (getattr(det, "_emb_log", []) or [])[log_mark:]:
            emb_log_out.append({"slice": stem, **entry})

        # CTD live mask per pred
        t = time.time()
        grown_full = np.zeros((H, W), bool)
        pred_rows = []
        clean_boxes = []
        for j, p in enumerate(preds):
            box = p[:4]
            try:
                (fx1, fy1, fx2, fy2), grown, seed = cm.letter_mask(img, box, with_letters=True)
            except Exception as e:
                pred_rows.append({"slice": stem, "pred_idx": j, "box": list(box),
                                  "error": f"ctd:{type(e).__name__}:{e}"})
                continue
            grown_full[fy1:fy2, fx1:fx2] |= grown
            pred_rows.append({"slice": stem, "pred_idx": j, "box": list(box), "conf": p[4],
                              "first": [fx1, fy1, fx2, fy2],
                              "seed_px": int(seed.sum()), "grown_px": int(grown.sum()),
                              "_grown": (fx1, fy1, fx2, fy2, grown)})
            clean_boxes.append(BubbleBox(fx1, fy1, fx2, fy2, 1.0,
                                         mask=grown.astype(np.uint8) * 255,
                                         source_model="ctd_champ",
                                         mask_source="text_segmenter"))
        t_ctd = time.time() - t

        # Clean
        t = time.time()
        try:
            clean = inpainter.inpaint(img, clean_boxes) if clean_boxes else img.copy()
            clean_err = ""
        except Exception as e:
            clean = img.copy(); clean_err = f"clean:{type(e).__name__}:{e}"
        t_clean = time.time() - t

        for r in pred_rows:
            g = r.pop("_grown", None)
            if g is not None:
                fx1, fy1, fx2, fy2, grown = g
                full = np.zeros((H, W), bool); full[fy1:fy2, fx1:fx2] = grown
                gm = ghost_metrics(img, clean, full)
                r.update(gm or {"ghost_risk": False, "ghost_na": True})
            per_pred.append(r)

        # GT scoring (text-box-weighted)
        for g in gt_by_slice.get(stem, []):
            gb = g["box"]
            cov = cover_frac(gb, [p[:4] for p in preds])
            best, best_share = -1, 0.0
            ga = max(1.0, (gb[2]-gb[0]) * (gb[3]-gb[1]))
            for j, p in enumerate(preds):
                ix1, iy1 = max(gb[0], p[0]), max(gb[1], p[1])
                ix2, iy2 = min(gb[2], p[2]), min(gb[3], p[3])
                share = max(0, ix2-ix1) * max(0, iy2-iy1) / ga if ix2 > ix1 and iy2 > iy1 else 0.0
                if share > best_share:
                    best, best_share = j, share
            seed_px = None
            if best >= 0:
                for r in pred_rows:
                    if r.get("pred_idx") == best:
                        seed_px = r.get("seed_px")
            # mask-ghost proxy: ink inside GT box not covered by grown union
            gx1, gy1 = max(0, gb[0]), max(0, gb[1]); gx2, gy2 = min(W, gb[2]), min(H, gb[3])
            crop = img[gy1:gy2, gx1:gx2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            ink = np.abs(gray.astype(np.int16) - int(np.median(gray))) > 40
            mask_ghost_px = int((ink & ~grown_full[gy1:gy2, gx1:gx2]).sum())
            is_dlg = g["label"] == "text" and g["subclass"] in ("dialogue", "narration")
            lost = bool(is_dlg and (cov < 0.5 or seed_px == 0))
            per_gt.append({"i": g["i"], "slice": stem, "label": g["label"],
                           "subclass": g["subclass"], "box": gb, "cover": round(cov, 4),
                           "best_pred": best, "best_share": round(best_share, 4),
                           "seed_px": seed_px, "seed0": bool(seed_px == 0 or best < 0),
                           "lost_dialogue": lost,
                           "partial_dialogue": bool(is_dlg and 0.1 <= cov < 0.5),
                           "mask_ghost_px": mask_ghost_px})

        if not args.no_images:
            d = out / stem; d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / "orig.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(d / "mask.jpg"), (grown_full * 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            cv2.imwrite(str(d / "clean.jpg"), clean, [cv2.IMWRITE_JPEG_QUALITY, 85])

        ref_boxes = ref.get(stem, [])
        retained = sum(1 for rb in ref_boxes if cover_frac(rb, [p[:4] for p in preds]) >= 0.5)
        per_slice.append({"slice": stem, "n_pred": len(preds), "n_ref": len(ref_boxes),
                          "ref_retained": retained, "grown_px": int(grown_full.sum()),
                          "t_detect": round(t_det, 2), "t_ctd": round(t_ctd, 2),
                          "t_clean": round(t_clean, 2), "secs": round(time.time()-t0, 2),
                          "error": clean_err})
        print(f"{stem} pred={len(preds)} grown={int(grown_full.sum())} "
              f"det={t_det:.1f}s ctd={t_ctd:.1f}s clean={t_clean:.1f}s", flush=True)

    def wcsv(name, rows):
        if not rows:
            (out / name).write_text(""); return
        keys = sorted({k for r in rows for k in r})
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                            for k, v in r.items()})

    wcsv("per_gt.csv", per_gt); wcsv("per_pred.csv", per_pred); wcsv("per_slice.csv", per_slice)
    with open(out / "boxes.jsonl", "w") as f:
        for b in boxes_out:
            f.write(json.dumps(b) + "\n")
    with open(out / "s0_boxes.jsonl", "w") as f:
        for b in s0_out:
            f.write(json.dumps(b) + "\n")
    (out / "emb_log.json").write_text(json.dumps(emb_log_out, indent=1))
    (out / "emb_stats.json").write_text(json.dumps(getattr(det, "_emb_stats", {"mode": "none"}), indent=1))

    text_gt = [r for r in per_gt if r["label"] == "text"]
    art_gt = [r for r in per_gt if r["label"] == "art"]
    dlg_gt = [r for r in per_gt if r["label"] == "text" and r["subclass"] in ("dialogue", "narration")]
    summary = {
        "arm": args.arm, "f2_mode": args.f2_mode, "chapter": args.chapter,
        "gates_applied": applied, "n_slices": len(per_slice),
        "errors": [s for s in per_slice if s.get("error")],
        "n_pred": sum(s.get("n_pred", 0) for s in per_slice),
        "gt_text_n": len(text_gt), "gt_art_n": len(art_gt), "gt_dialogue_n": len(dlg_gt),
        "seed0_text": sum(1 for r in text_gt if r["seed0"]),
        "seed0_art": sum(1 for r in art_gt if r["seed0"] and r["best_share"] >= 0.1),
        "lost_dialogue": sum(1 for r in dlg_gt if r["lost_dialogue"]),
        "partial_dialogue": sum(1 for r in dlg_gt if r["partial_dialogue"]),
        "grown_px_total": sum(s.get("grown_px", 0) for s in per_slice),
        "ghost_risk_boxes": sum(1 for r in per_pred if r.get("ghost_risk")),
        "pred_seed0": sum(1 for r in per_pred if r.get("seed_px") == 0),
        "mask_ghost_px_total": sum(r["mask_ghost_px"] for r in per_gt),
        "ref_retained": sum(s.get("ref_retained", 0) for s in per_slice),
        "ref_total": sum(s.get("n_ref", 0) for s in per_slice),
        "wall_secs": round(time.time() - t_all, 1),
        "t_detect": round(sum(s.get("t_detect", 0) for s in per_slice), 1),
        "t_ctd": round(sum(s.get("t_ctd", 0) for s in per_slice), 1),
        "t_clean": round(sum(s.get("t_clean", 0) for s in per_slice), 1),
    }
    summary["cover_retained"] = round(summary["ref_retained"] / summary["ref_total"], 4) \
        if summary["ref_total"] else None
    summary["emb_stats"] = getattr(det, "_emb_stats", {"mode": "none"})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
