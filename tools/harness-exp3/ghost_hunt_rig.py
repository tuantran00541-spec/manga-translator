#!/usr/bin/env python3
"""Harness round 3, H4: ghost-hunt SHADOW (detector-in-the-loop after clean).

Advisor (session5, "Untested ghost-hunt"): re-running Kiuyha+CTD on the
cleaned image is NOT ground truth -- detectors fire on inpaint artifacts,
screentone and art ink. Run it as a shadow measurement / hard-case miner
first. Candidate ghost = post-clean detection overlapping an original
text box (IoU > 0.3 OR center inside the dilated original box) AND a
CTD residual component with text-like geometry. Classify candidates:
  A: residual original glyph / true ghost
  B: inpainted hallucinated text-like artifact
  C: art / screentone false positive
Ship gate (advisor): precision >= 0.7 AND escalation rate < 10%.

This rig measures exactly that, paired per box, on:
  - Wudang ch1, 102 slices (hayai-eval-slices-v1 package; boxes/masks
    fixed, identical reconstruction to rounds 1-2).
  - ch124, 46 slices (same package; boxes detected ONCE on the original
    with the packaged kiuyha_ch124 + ctd_ch124, then fixed for all arms;
    manga B/W screentone chapter -- the class-C stress test).

Pipeline per slice:
  1. Hayai ft2 clean (production run_clean, leftover x3) -> clean_h.
     LaMa winner opset18 clean -> clean_l (reference arm).
  2. Ghost-hunt shadow on clean_h (and, detect-only, on clean_l):
       Kiuyha det.detect(clean) -> post-clean boxes;
       CTD cm.probability(clean) -> prob map; residual components =
       connected components of prob >= 0.35 inside each original box
       (dilated 8px), scored for text-like geometry (area / aspect /
       stroke width / prob support, H1-style).
       Candidate(orig box) = overlap condition AND >= 1 text-like
       component (score >= --comp-thr).
       Also records cm.still_reads(clean, box) as a comparison signal.
  3. Ground truth per original box (round 1-2 definitions):
       gt_ghost = per-box ghost_pct >= 10 (slice_metrics ink-ratio
       definition: residual deviation > 0.45 of original ink) OR
       ghost_v3 ghost_risk (H1 rig, copied verbatim).
     Candidate on a gt_ghost box -> class A (proxy; eye-audit corrects).
     Non-A candidates: B if the best component centroid lies inside the
     original mask (dilated 3px) -- artifact inside the inpainted hole;
     else C (art/screentone outside the hole).
  4. Paired escalation gain: re-clean class-A boxes with LaMa winner on
     the ORIGINAL image, composite into clean_h, leftover x3 (round-2
     cascade semantics) -> clean_escA; same for ALL candidate boxes ->
     clean_escAll. Paired ghost/fringe/resid vs hayai_only per slice.
  5. Wall: t_hayai, t_hunt (detect+CTD prob+components), t_esc.

Metrics: precision = A / candidates; recall = A / gt_ghost boxes;
escalation rate = A / total boxes (candidate rate also reported);
paired deltas for esc arms; high-risk subset (top 20% slices by Hayai
ghost + 5% random, advisor shadow scope) reported alongside full-run.

Outputs (in --out):
  per_box.csv    one row per eligible original box: GT ghost, hunt
                 signals, candidate/class, paired metrics per arm.
  candidates.csv one row per candidate: components, scores, class,
                 eye file, audit label slot (blank; filled by eye-audit).
  per_slice.csv  one row per slice per arm.
  summary.json   aggregates, precision/recall/escalation, paired gains,
                 wall times, subset breakdown.
  eye/*.jpg      per-candidate composites (orig | clean_h | overlay with
                 orig box green, post-clean det red, CTD prob tinted)
                 + full-slice overlays for slices with candidates.
  hard_cases.json candidates + gt_ghost boxes the hunt missed.

Self-test (no assets needed):  python ghost_hunt_rig.py --selftest
"""
import argparse, csv, json, math, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

GT_GHOST_PCT = 10.0     # per-box ghost_pct at/above this = true ghost
PROB_THR = 0.35         # CTD residual component threshold
IOU_THR = 0.3
CENTER_DILATE = 12      # px dilation of orig box for center-inside test
BOX_DILATE = 8          # px dilation for residual-component search region


# --------------------------------------------------------------------------
# Pure logic (numpy only; exercised by --selftest without any assets)
# --------------------------------------------------------------------------

def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def overlaps_orig(det, orig, dilate=CENTER_DILATE, iou_thr=IOU_THR):
    """Advisor overlap rule: IoU > thr OR det center inside dilated orig."""
    if iou(det, orig) > iou_thr:
        return True, "iou"
    cx, cy = (det[0] + det[2]) / 2.0, (det[1] + det[3]) / 2.0
    if (orig[0] - dilate <= cx <= orig[2] + dilate
            and orig[1] - dilate <= cy <= orig[3] + dilate):
        return True, "center"
    return False, ""


def area_score(a):
    if a < 15:
        return 0.0
    if a < 40:
        return 0.4
    if a <= 4000:
        return 1.0
    if a <= 12000:
        return 0.5
    return 0.15


def aspect_score(w, h):
    if h <= 0:
        return 0.0
    r = w / h
    if 0.15 <= r <= 6.0:
        return 1.0
    if 0.08 <= r <= 10.0:
        return 0.5
    return 0.1


def stroke_score(sw):
    if sw <= 0:
        return 0.0
    if 1.5 <= sw <= 14:
        return 1.0
    if sw <= 22:
        return 0.5
    return 0.15


def component_score(area, w, h, stroke_w, mean_prob):
    """Text-like geometry score in [0,1] (H1-style weights).

    Geometry subscores combine as a geometric mean so a single failing
    axis (tiny dot, huge blob, fat stroke) cannot be averaged away.
    """
    geom = (area_score(area) * aspect_score(w, h) * stroke_score(stroke_w)) ** (1.0 / 3.0)
    prob_support = min(max(mean_prob / 0.6, 0.0), 1.0)
    return round(0.55 * geom + 0.45 * prob_support, 4)


def classify(gt_ghost, centroid_in_mask):
    if gt_ghost:
        return "A"
    return "B" if centroid_in_mask else "C"


def precision_recall(n_cand, n_a, n_gt):
    prec = n_a / n_cand if n_cand else 0.0
    rec = n_a / n_gt if n_gt else 0.0
    return round(prec, 4), round(rec, 4)


def selftest():
    assert abs(iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-9
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    ok, how = overlaps_orig((2, 2, 12, 12), (0, 0, 10, 10))
    assert ok and how == "iou", (ok, how)
    ok, how = overlaps_orig((100, 100, 130, 130), (90, 90, 200, 200))
    assert ok  # center inside (IoU small)
    ok, _ = overlaps_orig((500, 500, 530, 530), (0, 0, 100, 100))
    assert not ok
    s_text = component_score(300, 20, 25, 4.0, 0.8)
    s_blob = component_score(30000, 300, 100, 40.0, 0.4)
    s_dot = component_score(8, 3, 3, 1.0, 0.9)
    assert s_text > 0.8 and s_blob < 0.5 and s_dot < 0.5, (s_text, s_blob, s_dot)
    assert classify(True, False) == "A"
    assert classify(False, True) == "B"
    assert classify(False, False) == "C"
    p, r = precision_recall(10, 7, 20)
    assert p == 0.7 and r == 0.35
    print(f"SELFTEST PASS ghost_hunt: iou/overlap ok, scores text={s_text} "
          f"blob={s_blob} dot={s_dot}, classify A/B/C ok, P/R ok")
    return 0


# --------------------------------------------------------------------------
# Rig (runner only; cv2 / app imports are lazy so --selftest stays light)
# --------------------------------------------------------------------------

def ghost_v3(orig, clean, mask_bool):
    """ghost_v3 gate metrics, copied verbatim from round-2 H1 rig."""
    import cv2
    if mask_bool is None or mask_bool.sum() < 50:
        return None
    o = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ys, xs = np.where(mask_bool)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    pad = 24
    H, W = o.shape
    y1, y2 = max(0, y1 - pad), min(H, y2 + pad)
    x1, x2 = max(0, x1 - pad), min(W, x2 + pad)
    m = mask_bool[y1:y2, x1:x2]
    ow, cw = o[y1:y2, x1:x2], c[y1:y2, x1:x2]
    ring = (cv2.dilate(m.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0) & ~m
    if ring.sum() < 30:
        return None
    bg = float(np.median(ow[ring]))
    dev_o = np.abs(ow - bg)
    ink = m & (dev_o > 40)
    if ink.sum() < 30:
        return None
    excess = np.abs(cw - bg)
    etc = float((excess[ink] > 0.45 * np.maximum(dev_o[ink], 1.0)).mean())
    a = (dev_o[ink] - dev_o[ink].mean())
    b = (excess[ink] - excess[ink].mean())
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    tcorr = float((a * b).sum() / denom) if denom > 0 else 0.0
    ring_std = float(np.std(ow[ring])) + 1e-6
    hole = m & ~ink
    resid = float((excess[ink].mean() - (excess[hole].mean() if hole.any() else 0.0))
                  / (ring_std + 5.0))
    risk = bool(etc > 0.15 or (abs(tcorr) > 0.3 and resid > 0.5))
    return {"etc": round(etc, 3), "tcorr": round(tcorr, 3),
            "residual": round(resid, 3), "ghost_risk": risk}


def make_lama_inpainter(lama_path):
    """Same wiring as rounds 1-2: force_lama, model pinned to the ONNX."""
    from app.inpaint import lama_inpainter as li
    li.LAMA_MODEL = Path(lama_path)
    li.LAMA_DYNAMIC_MODEL = Path(lama_path)
    inp = li.Inpainter()
    inp.lama_model_path = Path(lama_path)
    inp._prefer_dynamic = True
    _sp = inp._smart_paint_region
    inp._smart_paint_region = lambda *a, **k: _sp(*a, **{**k, "force_lama": True})
    return inp


def box_mask_full(comp, box):
    m = np.zeros(comp.shape, bool)
    x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)
    if box.mask is not None:
        m[y1:y2, x1:x2] = box.mask > 0
    else:
        m[y1:y2, x1:x2] = comp[y1:y2, x1:x2] > 0
    return m


def residual_components(prob, box, comp_thr):
    """Text-like residual components inside the (dilated) original box."""
    import cv2
    H, W = prob.shape
    x1 = max(0, int(box.x1) - BOX_DILATE); y1 = max(0, int(box.y1) - BOX_DILATE)
    x2 = min(W, int(box.x2) + BOX_DILATE); y2 = min(H, int(box.y2) + BOX_DILATE)
    crop = prob[y1:y2, x1:x2]
    bw = (crop >= PROB_THR).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        cx, cy, cw, ch = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                          int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        m = lab[cy:cy + ch, cx:cx + cw] == i
        dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        stroke_w = float(2.0 * np.median(dt[m])) if m.any() else 0.0
        mean_prob = float(crop[cy:cy + ch, cx:cx + cw][m].mean()) if m.any() else 0.0
        score = component_score(area, cw, ch, stroke_w, mean_prob)
        comps.append({
            "x1": x1 + cx, "y1": y1 + cy, "x2": x1 + cx + cw, "y2": y1 + cy + ch,
            "area": area, "w": cw, "h": ch, "stroke_w": round(stroke_w, 2),
            "mean_prob": round(mean_prob, 3), "score": score,
            "cx": round(x1 + float(cents[i][0]), 1), "cy": round(y1 + float(cents[i][1]), 1),
            "text_like": bool(score >= comp_thr),
        })
    comps.sort(key=lambda c: -c["score"])
    return comps


def escalate_composite(lama_inp, detector, img, clean_h, esc_boxes, comp):
    """Round-2 semantics: LaMa re-cleans escalated boxes on the ORIGINAL,
    composites into the Hayai clean, leftover x3 with LaMa."""
    import cv2
    if not esc_boxes:
        return clean_h, 0.0
    t0 = time.perf_counter()
    lama_redo = lama_inp.inpaint(img, esc_boxes)
    region = np.zeros(comp.shape, bool)
    for b in esc_boxes:
        region |= box_mask_full(comp, b)
    region = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    clean = clean_h.copy()
    clean[region] = lama_redo[region]
    targets, seen = esc_boxes, set()
    for _ in range(3):
        leftovers = [b for b in detector.leftover_boxes(clean, targets)
                     if (b.x1, b.y1, b.x2, b.y2) not in seen]
        if not leftovers:
            break
        seen.update((b.x1, b.y1, b.x2, b.y2) for b in leftovers)
        clean = lama_inp.inpaint(clean, leftovers)
        targets = leftovers
    return clean, time.perf_counter() - t0


def draw_candidate_eye(img, clean_h, prob, orig_box, det_boxes, comps, title):
    """Crop composite: orig | clean | clean+prob tint+boxes."""
    import cv2
    H, W = img.shape[:2]
    pad = 30
    x1 = max(0, int(orig_box.x1) - pad); y1 = max(0, int(orig_box.y1) - pad)
    x2 = min(W, int(orig_box.x2) + pad); y2 = min(H, int(orig_box.y2) + pad)
    o = img[y1:y2, x1:x2].copy()
    c = clean_h[y1:y2, x1:x2].copy()
    ov = c.copy()
    p = prob[y1:y2, x1:x2]
    tint = np.zeros_like(ov)
    tint[:, :, 2] = (np.clip(p, 0, 1) * 255).astype(np.uint8)
    ov = cv2.addWeighted(ov, 0.65, tint, 0.35, 0)
    for im in (o, c, ov):
        cv2.rectangle(im, (int(orig_box.x1) - x1, int(orig_box.y1) - y1),
                      (int(orig_box.x2) - x1, int(orig_box.y2) - y1), (0, 200, 0), 2)
    for d in det_boxes:
        cv2.rectangle(ov, (int(d[0]) - x1, int(d[1]) - y1),
                      (int(d[2]) - x1, int(d[3]) - y1), (0, 0, 255), 2)
    for cp in comps[:6]:
        col = (0, 255, 255) if cp["text_like"] else (255, 0, 255)
        cv2.rectangle(ov, (cp["x1"] - x1, cp["y1"] - y1),
                      (cp["x2"] - x1, cp["y2"] - y1), col, 1)
    for im, lab in ((o, "ORIG"), (c, "CLEAN-H"), (ov, "HUNT")):
        cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255), 2, cv2.LINE_AA)
    out = np.hstack([o, c, ov])
    if out.shape[1] > 1800:
        s = 1800 / out.shape[1]
        out = cv2.resize(out, (1800, int(out.shape[0] * s)))
    cv2.putText(out, title[:120], (6, out.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def load_wudang(slices_dir):
    wdir = slices_dir / "wudang"
    recs = {}
    for line in (wdir / "boxes.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["slice"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--slices-dir")
    ap.add_argument("--hayai-onnx")
    ap.add_argument("--lama-winner-onnx")
    ap.add_argument("--chapter", choices=["wudang", "ch124"], default="wudang")
    ap.add_argument("--out")
    ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--comp-thr", type=float, default=0.5,
                    help="text-like component score threshold")
    ap.add_argument("--eye-max", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.slices_dir and args.hayai_onnx and args.lama_winner_onnx and args.out):
        ap.error("--slices-dir, --hayai-onnx, --lama-winner-onnx, --out required")

    import cv2
    import onnxruntime as ort
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "train" / "hayai-bulk"))
    import app_gates as ag
    from app.detector import ctd_mask as cm
    from app.detector import kiuyha_detector as kd
    from app.detector.boxes import BubbleBox
    from app.inpaint import clustering as cl

    slices_dir = Path(args.slices_dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)
    ch = args.chapter
    kiuyha_onnx = slices_dir / "models" / f"kiuyha_{ch}.onnx"
    ctd_onnx = slices_dir / "models" / f"ctd_{ch}.onnx"

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    cm._session = ort.InferenceSession(str(ctd_onnx), opts,
                                       providers=["CPUExecutionProvider"])
    detector = kd.KiuyhaTextDetector(str(kiuyha_onnx))
    hayai_inp = ag.make_inpainter(args.hayai_onnx, ag.HayaiNoStretchWrapper)
    lama_inp = make_lama_inpainter(args.lama_winner_onnx)
    cl.INPAINT_CROP_PADDING = 48

    # ---- slice list + fixed boxes/masks
    slices = []  # (name, img, comp, boxes)
    if ch == "wudang":
        recs = load_wudang(slices_dir)
        names = sorted(recs)
        if args.max_slices:
            names = names[:args.max_slices]
        wdir = slices_dir / "wudang"
        for name in names:
            img = cv2.imread(str(wdir / "slices" / name))
            comp = cv2.imread(str(wdir / "masks" / name), cv2.IMREAD_GRAYSCALE)
            if img is None or comp is None:
                continue
            slices.append((name, img, comp, ag.boxes_from_rec(recs[name], comp)))
    else:  # ch124: detect once on original, fix boxes/masks
        cdir = slices_dir / "ch124"
        raw = (cdir / "slices46.txt").read_text().replace(",", " ").split()
        names = [n if n.endswith(".png") else n + ".png" for n in raw]
        if args.max_slices:
            names = names[:args.max_slices]
        for name in names:
            img = cv2.imread(str(cdir / "slices" / name))
            if img is None:
                continue
            det_boxes = detector.detect(img)
            comp = np.zeros(img.shape[:2], np.uint8)
            boxes = []
            for b in det_boxes:
                try:
                    (fx1, fy1, fx2, fy2), grown, seed = cm.letter_mask(
                        img, (int(b.x1), int(b.y1), int(b.x2), int(b.y2)),
                        with_letters=True)
                except TypeError:
                    (fx1, fy1, fx2, fy2), grown, seed = cm.letter_mask(
                        img, (int(b.x1), int(b.y1), int(b.x2), int(b.y2)))
                nb = BubbleBox(fx1, fy1, fx2, fy2, float(getattr(b, "confidence", 0.9)),
                               mask=grown, mask_source="ctd-ch124",
                               safe_to_inpaint=True)
                boxes.append(nb)
                comp[fy1:fy2, fx1:fx2] = np.maximum(comp[fy1:fy2, fx1:fx2], grown)
            slices.append((name, img, comp, boxes))
    print(f"chapter={ch} slices={len(slices)} comp_thr={args.comp_thr}", flush=True)

    per_box, candidates, slice_rows = [], [], []
    wall = {"hayai": 0.0, "lama_ref": 0.0, "hunt": 0.0, "escA": 0.0, "escAll": 0.0}
    eye_jobs = []  # (priority, filename, image)
    missed_gt = []

    for name, img, comp, boxes in slices:
        t0 = time.perf_counter()
        clean_h, _ = ag.run_clean(hayai_inp, detector, img, boxes)
        t_h = time.perf_counter() - t0
        t0 = time.perf_counter()
        clean_l, _ = ag.run_clean(lama_inp, detector, img, boxes)
        t_l = time.perf_counter() - t0
        wall["hayai"] += t_h; wall["lama_ref"] += t_l

        # ---- ghost-hunt shadow on clean_h
        t0 = time.perf_counter()
        post_dets = detector.detect(clean_h)
        det_tuples = [(int(d.x1), int(d.y1), int(d.x2), int(d.y2),
                       float(getattr(d, "confidence", 0.0))) for d in post_dets]
        prob = cm.probability(clean_h)
        t_hunt = time.perf_counter() - t0
        wall["hunt"] += t_hunt
        leftovers = detector.leftover_boxes(clean_h, boxes)
        leftover_tuples = [(int(d.x1), int(d.y1), int(d.x2), int(d.y2)) for d in leftovers]
        # detect-only hunt signal on LaMa clean (comparison)
        post_dets_l = detector.detect(clean_l)
        det_tuples_l = [(int(d.x1), int(d.y1), int(d.x2), int(d.y2)) for d in post_dets_l]

        sm_h = ag.slice_metrics(img, clean_h, comp)
        sm_l = ag.slice_metrics(img, clean_l, comp)

        box_rows_here = []
        cand_boxes_A, cand_boxes_all = [], []
        for bi, b in enumerate(boxes):
            if not (b.safe_to_inpaint and not b.deferred_reason):
                continue
            bm = box_mask_full(comp, b)
            if bm.sum() < 50:
                continue
            bm_u8 = bm.astype(np.uint8) * 255
            mb_h = ag.slice_metrics(img, clean_h, bm_u8)
            mb_l = ag.slice_metrics(img, clean_l, bm_u8)
            gv3 = ghost_v3(img, clean_h, bm)
            gt_ghost = bool(mb_h["ghost_pct"] >= GT_GHOST_PCT
                            or (gv3 and gv3["ghost_risk"]))
            gt_strict = bool(mb_h["ghost_pct"] >= 25.0
                             or (gv3 and gv3["ghost_risk"] and mb_h["ghost_pct"] >= GT_GHOST_PCT))
            orig_t = (int(b.x1), int(b.y1), int(b.x2), int(b.y2))
            matched = []
            for d in det_tuples:
                ok, how = overlaps_orig(d[:4], orig_t)
                if ok:
                    matched.append({**{"x1": d[0], "y1": d[1], "x2": d[2], "y2": d[3],
                                       "conf": round(d[4], 3),
                                       "iou": round(iou(d[:4], orig_t), 3), "how": how}})
            comps = residual_components(prob, b, args.comp_thr)
            textlike = [c for c in comps if c["text_like"]]
            is_cand = bool(matched and textlike)
            cand_ctd = bool(textlike)
            cand_left = bool(textlike and any(
                overlaps_orig(d, orig_t)[0] for d in leftover_tuples))
            best = textlike[0] if textlike else (comps[0] if comps else None)
            centroid_in_mask = False
            if best is not None:
                dil = cv2.dilate(bm.astype(np.uint8),
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
                cyi, cxi = int(round(best["cy"])), int(round(best["cx"]))
                if 0 <= cyi < dil.shape[0] and 0 <= cxi < dil.shape[1]:
                    centroid_in_mask = bool(dil[cyi, cxi])
            cls = classify(gt_ghost, centroid_in_mask) if is_cand else ""
            try:
                still = bool(cm.still_reads(clean_h, orig_t))
            except Exception:
                still = ""
            matched_l = any(overlaps_orig(d, orig_t)[0] for d in det_tuples_l)
            row = {
                "slice": name, "box_idx": bi,
                "x1": orig_t[0], "y1": orig_t[1], "x2": orig_t[2], "y2": orig_t[3],
                "ink_px": mb_h.get("ink_px", 0),
                "ghost_hayai": mb_h["ghost_pct"], "fringe_hayai": mb_h["fringe_pct"],
                "resid_hayai": mb_h["resid_mean"],
                "ghost_lama": mb_l["ghost_pct"], "fringe_lama": mb_l["fringe_pct"],
                "gv3_etc": gv3["etc"] if gv3 else "",
                "gv3_risk": int(bool(gv3 and gv3["ghost_risk"])),
                "gt_ghost": int(gt_ghost), "gt_strict": int(gt_strict),
                "n_post_dets": len(matched),
                "best_det_iou": max([m["iou"] for m in matched], default=0.0),
                "n_comps": len(comps), "n_textlike": len(textlike),
                "best_comp_score": best["score"] if best else 0.0,
                "best_comp_area": best["area"] if best else 0,
                "centroid_in_mask": int(centroid_in_mask),
                "candidate": int(is_cand), "class": cls,
                "cand_ctd_only": int(cand_ctd),
                "class_ctd": classify(gt_ghost, centroid_in_mask) if cand_ctd else "",
                "cand_leftover": int(cand_left),
                "still_reads": still,
                "lama_clean_det_overlap": int(matched_l),
                "_box": b,
            }
            per_box.append(row)
            box_rows_here.append(row)
            if is_cand or cand_ctd:
                cand_boxes_all.append(b)
                if cls == "A":
                    cand_boxes_A.append(b)
                cls_eye = cls if is_cand else classify(gt_ghost, centroid_in_mask)
                fn = f"eye/cand_{Path(name).stem}_b{bi:03d}_{cls_eye}.jpg"
                title = (f"{name} box{bi} class={cls_eye} advisor={int(is_cand)} gt={int(gt_ghost)} "
                         f"ghost%={mb_h['ghost_pct']} dets={len(matched)} "
                         f"textlike={len(textlike)} best={best['score'] if best else 0}")
                eye_img = draw_candidate_eye(img, clean_h, prob, b,
                                             [tuple(m[k] for k in ("x1", "y1", "x2", "y2"))
                                              for m in matched],
                                             comps, title)
                eye_jobs.append((0 if cls_eye == "A" else 1, fn, eye_img))
                candidates.append({
                    "slice": name, "box_idx": bi, "class_heuristic": cls_eye,
                    "advisor_candidate": int(is_cand), "cand_leftover": int(cand_left),
                    "gt_ghost": int(gt_ghost), "gt_strict": int(gt_strict), "ghost_hayai": mb_h["ghost_pct"],
                    "fringe_hayai": mb_h["fringe_pct"], "gv3_risk": row["gv3_risk"],
                    "n_post_dets": len(matched), "best_det_iou": row["best_det_iou"],
                    "n_textlike": len(textlike),
                    "best_comp_score": row["best_comp_score"],
                    "best_comp_area": row["best_comp_area"],
                    "centroid_in_mask": int(centroid_in_mask),
                    "still_reads": still, "eye_file": fn,
                    "audit_label": "", "audit_note": "",
                    "_dets": matched, "_comps": comps[:8],
                })
            elif gt_ghost:
                missed_gt.append({"slice": name, "box_idx": bi,
                                  "ghost_hayai": mb_h["ghost_pct"],
                                  "n_post_dets": len(matched),
                                  "n_textlike": len(textlike),
                                  "best_comp_score": row["best_comp_score"]})

        # ---- paired escalation arms
        clean_ea, t_ea = escalate_composite(lama_inp, detector, img, clean_h,
                                            cand_boxes_A, comp)
        clean_eall, t_eall = escalate_composite(lama_inp, detector, img, clean_h,
                                                cand_boxes_all, comp)
        wall["escA"] += t_ea; wall["escAll"] += t_eall
        sm_ea = ag.slice_metrics(img, clean_ea, comp)
        sm_eall = ag.slice_metrics(img, clean_eall, comp)
        base = {"slice": name, "n_boxes": len(box_rows_here),
                "n_candidates": len(cand_boxes_all), "n_A": len(cand_boxes_A),
                "n_gt_ghost": sum(r["gt_ghost"] for r in box_rows_here),
                "t_hunt": round(t_hunt, 2)}
        for arm, sm, tsec, esc in (
                ("hayai_only", sm_h, t_h, 0),
                ("lama_winner_only", sm_l, t_l, 0),
                ("esc_A", sm_ea, t_h + t_hunt + t_ea, len(cand_boxes_A)),
                ("esc_allcand", sm_eall, t_h + t_hunt + t_eall, len(cand_boxes_all))):
            slice_rows.append({**base, "arm": arm, "clean_sec": round(tsec, 2),
                               "escalated": esc, **sm})
        print(f"{name}: hayai ghost={sm_h['ghost_pct']} cand={len(cand_boxes_all)} "
              f"A={len(cand_boxes_A)} gt={base['n_gt_ghost']} hunt={t_hunt:.1f}s "
              f"escA ghost={sm_ea['ghost_pct']}", flush=True)

    # ---- eye files (A first, cap)
    eye_jobs.sort(key=lambda j: j[0])
    eye_files = []
    for _, fn, im in eye_jobs[:args.eye_max]:
        cv2.imwrite(str(out / fn), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        eye_files.append(fn)
    eye_set = set(eye_files)
    for c in candidates:
        if c["eye_file"] not in eye_set:
            c["eye_file"] = ""

    # ---- aggregates
    n_boxes = len(per_box)
    n_cand = sum(r["candidate"] for r in per_box)
    n_a = sum(1 for r in per_box if r["class"] == "A")
    n_b = sum(1 for r in per_box if r["class"] == "B")
    n_c = sum(1 for r in per_box if r["class"] == "C")
    n_gt = sum(r["gt_ghost"] for r in per_box)
    prec, rec = precision_recall(n_cand, n_a, n_gt)
    esc_rate = round(n_a / n_boxes, 4) if n_boxes else 0.0
    cand_rate = round(n_cand / n_boxes, 4) if n_boxes else 0.0

    def agg(rows):
        ink = sum(float(r["ink_px"]) for r in rows) or 1.0
        return {
            "slices": len(rows),
            "ghost_pct_inkw": round(sum(float(r["ghost_pct"]) * float(r["ink_px"]) for r in rows) / ink, 2),
            "fringe_pct_inkw": round(sum(float(r["fringe_pct"]) * float(r["ink_px"]) for r in rows) / ink, 2),
            "resid_mean_inkw": round(sum(float(r["resid_mean"]) * float(r["ink_px"]) for r in rows) / ink, 3),
            "clean_sec_total": round(sum(float(r["clean_sec"]) for r in rows), 1),
            "escalated_boxes": sum(int(r["escalated"]) for r in rows),
        }

    arms = {}
    for arm in ("hayai_only", "lama_winner_only", "esc_A", "esc_allcand"):
        rs = [r for r in slice_rows if r.get("arm") == arm]
        if rs:
            arms[arm] = agg(rs)
    paired = {}
    if "hayai_only" in arms:
        for arm in ("esc_A", "esc_allcand", "lama_winner_only"):
            if arm in arms:
                paired[arm] = {
                    "delta_ghost": round(arms[arm]["ghost_pct_inkw"] - arms["hayai_only"]["ghost_pct_inkw"], 2),
                    "delta_fringe": round(arms[arm]["fringe_pct_inkw"] - arms["hayai_only"]["fringe_pct_inkw"], 2),
                    "delta_sec": round(arms[arm]["clean_sec_total"] - arms["hayai_only"]["clean_sec_total"], 1),
                }
    # advisor shadow scope: top 20% slices by Hayai ghost + 5% random
    hay_rows = sorted([r for r in slice_rows if r.get("arm") == "hayai_only"],
                      key=lambda r: -float(r["ghost_pct"]))
    k20 = max(1, int(math.ceil(0.20 * len(hay_rows))))
    scope = {r["slice"] for r in hay_rows[:k20]}
    rng = random.Random(args.seed)
    rest = [r["slice"] for r in hay_rows[k20:]]
    rng.shuffle(rest)
    scope |= set(rest[:max(1, int(math.ceil(0.05 * len(hay_rows))))])
    sb = [r for r in per_box if r["slice"] in scope]
    s_prec, s_rec = precision_recall(sum(r["candidate"] for r in sb),
                                     sum(1 for r in sb if r["class"] == "A"),
                                     sum(r["gt_ghost"] for r in sb))
    subset = {"slices": len(scope), "boxes": len(sb),
              "candidates": sum(r["candidate"] for r in sb),
              "A": sum(1 for r in sb if r["class"] == "A"),
              "precision": s_prec, "recall": s_rec,
              "escalation_rate": round(sum(1 for r in sb if r["class"] == "A") / len(sb), 4) if sb else 0.0}

    def defn_stats(key, gt_key="gt_ghost"):
        nc = sum(r[key] for r in per_box)
        na = sum(1 for r in per_box if r[key] and r[gt_key])
        ng = sum(r[gt_key] for r in per_box)
        pp, rr = precision_recall(nc, na, ng)
        return {"candidates": nc, "A": na, "precision": pp, "recall": rr,
                "escalation_rate": round(na / n_boxes, 4) if n_boxes else 0.0}
    summary = {
        "experiment": "H4 ghost-hunt shadow (round 3)",
        "definitions": {
            "advisor_kiuyha_and_ctd": defn_stats("candidate"),
            "ctd_only": defn_stats("cand_ctd_only"),
            "leftover_and_ctd": defn_stats("cand_leftover"),
            "advisor_strict_gt": defn_stats("candidate", "gt_strict"),
            "ctd_only_strict_gt": defn_stats("cand_ctd_only", "gt_strict"),
        },
        "chapter": ch,
        "gate": {"precision_min": 0.7, "escalation_max": 0.10},
        "counts": {"slices": len(slices), "boxes": n_boxes, "candidates": n_cand,
                   "A": n_a, "B": n_b, "C": n_c, "gt_ghost_boxes": n_gt,
                   "missed_gt": len(missed_gt)},
        "precision": prec, "recall": rec,
        "escalation_rate_A": esc_rate, "candidate_rate": cand_rate,
        "verdict_gate": {"precision_pass": bool(prec >= 0.7),
                         "escalation_pass": bool(esc_rate < 0.10)},
        "arms": arms, "paired_vs_hayai": paired,
        "advisor_scope_subset": subset,
        "wall_sec": {k: round(v, 1) for k, v in wall.items()},
        "hunt_overhead_pct_vs_hayai": round(100.0 * wall["hunt"] / max(wall["hayai"], 1e-9), 1),
        "eye_files": eye_files,
        "params": {"comp_thr": args.comp_thr, "prob_thr": PROB_THR,
                   "iou_thr": IOU_THR, "center_dilate": CENTER_DILATE,
                   "gt_ghost_pct": GT_GHOST_PCT},
    }

    box_fields = ["slice", "box_idx", "x1", "y1", "x2", "y2", "ink_px",
                  "ghost_hayai", "fringe_hayai", "resid_hayai",
                  "ghost_lama", "fringe_lama", "gv3_etc", "gv3_risk",
                  "gt_ghost", "n_post_dets", "best_det_iou", "n_comps",
                  "n_textlike", "best_comp_score", "best_comp_area",
                  "centroid_in_mask", "candidate", "class", "cand_ctd_only",
                  "class_ctd", "cand_leftover", "gt_strict", "still_reads",
                  "lama_clean_det_overlap"]
    with open(out / "per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=box_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(per_box)
    cand_fields = ["slice", "box_idx", "class_heuristic", "advisor_candidate",
                   "cand_leftover", "gt_ghost",
                   "ghost_hayai", "fringe_hayai", "gv3_risk", "n_post_dets",
                   "best_det_iou", "n_textlike", "best_comp_score",
                   "best_comp_area", "centroid_in_mask", "still_reads",
                   "eye_file", "audit_label", "audit_note"]
    with open(out / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cand_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(candidates)
    slice_fields = ["slice", "arm", "clean_sec", "escalated", "n_boxes",
                    "n_candidates", "n_A", "n_gt_ghost", "t_hunt", "ink_px",
                    "ghost_pct", "resid_mean", "fringe_pct"]
    with open(out / "per_slice.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=slice_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(slice_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "hard_cases.json").write_text(json.dumps({
        "candidates": [{k: v for k, v in c.items()} for c in candidates],
        "missed_gt_ghost": missed_gt,
    }, indent=1))
    print("CELL DONE", json.dumps({"counts": summary["counts"],
                                   "precision": prec, "recall": rec,
                                   "escalation_rate_A": esc_rate,
                                   "paired": paired}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
