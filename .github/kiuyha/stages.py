"""Detection-stage breakdown for evaluate.py (user's stage decomposition table).

Per split, per model, alongside score(), the eval now reports the detection
rows of the table (raw inference -> AI screening):

  raw        raw YOLO proposals vs GT (score() numbers, conf 0.25)
  conf       S0->S1: proposals dropped by the production conf threshold
  nms        S1->S2: merged/suppressed by the real _dedupe_raw_boxes
  ctd        S2->S3: boxes without a CTD letter mask
  glyph      S3->S4, glyph-heuristic rejections
  ai_screen  S3->S4, judged artwork / unverified (= deferred proposals)
  other      S3->S4, remaining gate drops (maskless_below_score, aux_strict,
             pieces_fail) — reported so the stage arithmetic closes

Two chains, stated explicitly in the output (they measure different things):
  (A) score chain: score() preds -> conf filter -> dedupe. Always measured;
      cheap, reuses score() predictions.
  (B) detector chain: an instrumented copy of the app detector's
      KiuyhaTextDetector.text_boxes (audit harness technique: built from
      inspect.getsource with recording lines; verified box-for-box against a
      real detect() call on the first tile of each split/model). Gives the
      audit's S0..S4. Measured ONLY when a CTD model is available
      (models/ctd_seg.onnx in the checkout, or CTD_MODEL_PATH env); the
      train runner has no CTD model (ctd_seg.onnx is gitignored, built by an
      install step that no longer exists in-repo, no download URL in-repo),
      so on a fresh runner these rows are reported measured=False with the
      reason — never faked. The aux model is attached only if its file sits
      next to the model ONNX (as in production); recorded in the output.
"""
import inspect
import os
from collections import Counter
from pathlib import Path

from evaluate import covered, iou, labels

PROD_CONF = 0.45  # PAGE_CONFIDENCE in app/detector/kiuyha_detector.py
PROBE_SPLITS = ("realval", "synth")


# ------------------------------------------------------------------ matching
def _match(preds, gt):
    """One-to-one greedy by score desc, IoU >= 0.5. preds: [(x1,y1,x2,y2,score)].
    Returns (matched_gt_idx, matched_pred_idx)."""
    matched_gt, matched_pred = set(), set()
    for i in sorted(range(len(preds)), key=lambda k: -preds[k][4]):
        best, best_iou = None, 0.5
        for j, g in enumerate(gt):
            if j in matched_gt:
                continue
            v = iou(g, preds[i][:4])
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            matched_gt.add(best)
            matched_pred.add(i)
    return matched_gt, matched_pred


def _stage_numbers(preds, gt, w, h):
    """Recall/precision/covered for one tile's stage. preds: [(x1,y1,x2,y2,score)]."""
    mg, mp = _match(preds, gt)
    cover = sum(covered(g, [p[:4] for p in preds], w, h) >= 0.5 for g in gt)
    return {"n": len(preds), "matched": len(mg), "pred_matched": len(mp),
            "cover": cover, "gt": len(gt), "mg": mg}


def _agg(rows):
    """Aggregate per-tile _stage_numbers rows into recall/precision/covered."""
    n = sum(r["n"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    pm = sum(r["pred_matched"] for r in rows)
    cover = sum(r["cover"] for r in rows)
    gt = sum(r["gt"] for r in rows)
    return {"n_boxes": n, "gt_boxes": gt, "matched_gt": matched,
            "recall_iou50": round(matched / max(gt, 1), 4),
            "precision_iou50": round(pm / max(n, 1), 4),
            "covered_recall": round(cover / max(gt, 1), 4)}


# ------------------------------------------------------------- score chain
def score_chain(folder, per_image, per_image_conf):
    """Rows raw/conf/nms from score() predictions. per_image: name -> [xyxy];
    per_image_conf: name -> [conf]. Always measured."""
    import cv2
    out = {"measured": True}
    raw_rows, conf_rows, nms_rows = [], [], []
    nms_ok = True
    try:
        from app.detector.kiuyha_detector import _dedupe_raw_boxes
    except Exception as exc:  # noqa: BLE001 - runner without detector deps
        nms_ok = False
        nms_reason = f"cannot import app.detector.kiuyha_detector: {exc}"
    for name in sorted(per_image):
        image_path = folder / "images" / name
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"score_chain: cannot read {image_path}")
        h, w = img.shape[:2]
        gt = labels(folder / "labels" / f"{Path(name).stem}.txt", w, h)
        preds = [(int(p[0]), int(p[1]), int(p[2]), int(p[3]), float(c))
                 for p, c in zip(per_image[name], per_image_conf[name])]
        raw_rows.append(_stage_numbers(preds, gt, w, h))
        kept = [p for p in preds if p[4] >= PROD_CONF]
        conf_rows.append(_stage_numbers(kept, gt, w, h))
        if nms_ok:
            try:
                ded = _dedupe_raw_boxes(kept)
            except Exception as exc:  # noqa: BLE001
                nms_ok = False
                nms_reason = f"_dedupe_raw_boxes failed: {exc}"
                ded = kept
            nms_rows.append(_stage_numbers(ded, gt, w, h))
    raw, conf = _agg(raw_rows), _agg(conf_rows)
    out["raw"] = raw
    out["conf_filter"] = {"measured": True, "threshold": PROD_CONF,
                          "n_in": raw["n_boxes"], "n_out": conf["n_boxes"],
                          "n_dropped": raw["n_boxes"] - conf["n_boxes"],
                          "gt_matched_in": raw["matched_gt"], "gt_matched_out": conf["matched_gt"],
                          "gt_lost": raw["matched_gt"] - conf["matched_gt"]}
    if nms_ok:
        nms = _agg(nms_rows)
        out["nms"] = {"measured": True, "method": "_dedupe_raw_boxes (real function, IoU 0.72 union-merge)",
                      "n_in": conf["n_boxes"], "n_out": nms["n_boxes"],
                      "n_merged_suppressed": conf["n_boxes"] - nms["n_boxes"],
                      "gt_matched_in": conf["matched_gt"], "gt_matched_out": nms["matched_gt"],
                      "gt_lost": conf["matched_gt"] - nms["matched_gt"]}
    else:
        out["nms"] = {"measured": False, "reason": nms_reason}
    return out


# ---------------------------------------------------------- detector chain
def find_ctd():
    """(path or None, source note). Env override first, then models/ctd_seg.onnx."""
    env = os.environ.get("CTD_MODEL_PATH", "").strip()
    if env:
        p = Path(env)
        return (p, "CTD_MODEL_PATH env") if p.exists() else (None, f"CTD_MODEL_PATH set but missing: {env}")
    cand = Path(__file__).resolve().parents[2] / "models" / "ctd_seg.onnx"
    return (cand, "models/ctd_seg.onnx in checkout") if cand.exists() else (None, "no ctd_seg.onnx in checkout")


def ensure_onnx(weights, workdir):
    """KiuyhaTextDetector needs ONNX. .onnx as-is; .pt -> sibling .onnx if present,
    else export with ultralytics (imgsz 1280, opset 17, as the audit did)."""
    p = Path(weights)
    if p.suffix == ".onnx":
        return p
    sib = p.with_suffix(".onnx")
    if sib.exists():
        return sib
    from ultralytics import YOLO
    Path(workdir).mkdir(parents=True, exist_ok=True)
    return Path(YOLO(str(p)).export(format="onnx", imgsz=1280, opset=17))


def _replace_once(src, old, new, tag):
    n = src.count(old)
    assert n == 1, f"instrumentation {tag}: expected 1 occurrence, found {n}: {old[:90]!r}"
    return src.replace(old, new)


def build_instrumented():
    """Instrumented copy of KiuyhaTextDetector.text_boxes (audit harness
    technique). Raises AssertionError if the detector source changed under us."""
    import app.detector.kiuyha_detector as kdmod
    src = inspect.getsource(kdmod.KiuyhaTextDetector.text_boxes)
    src = src.replace("def text_boxes(self, image: np.ndarray) -> list[BubbleBox]:",
                      "def text_boxes_inst(self, image: np.ndarray) -> list[BubbleBox]:", 1)
    src = _replace_once(src, "        raw_boxes = self._raw_slice_boxes(image)",
                        "        raw_boxes = self._raw_slice_boxes(image)\n        _REC[\"s0\"] = [tuple(b) for b in raw_boxes]", "s0")
    src = _replace_once(src, "        for x1, y1, x2, y2, score in _dedupe_raw_boxes(raw_boxes):",
                        "        _REC[\"s1\"] = _dedupe_raw_boxes(raw_boxes)\n        for x1, y1, x2, y2, score in _dedupe_raw_boxes(raw_boxes):", "s1")
    src = _replace_once(src, "                paper_boxes.append(tight)",
                        "                paper_boxes.append(tight)\n                _REC[\"kept\"].append((tuple(box.core) if box.core is not None else None, (tight.x1, tight.y1, tight.x2, tight.y2), float(tight.confidence), tight.mask_source))", "kept-paper")
    src = _replace_once(src, "                cores.append(tight.core)",
                        "                cores.append(tight.core)\n                _REC[\"kept\"].append((tuple(box.core) if box.core is not None else None, (tight.x1, tight.y1, tight.x2, tight.y2), float(tight.confidence), tight.mask_source))", "kept-normal")
    src = _replace_once(src, '                source_role="text_proposal", needs_review=True, deferred_reason=reason,\n            ))',
                        '                source_role="text_proposal", needs_review=True, deferred_reason=reason,\n            ))\n            _REC["deferred"].append((tuple(core), float(score), reason))', "deferred")
    src = _replace_once(src, '                        core=core, mask_source="border_protected_display",\n                    ))\n                    continue',
                        '                        core=core, mask_source="border_protected_display",\n                    ))\n                    _REC["white_bubble"].append((core, float(score)))\n                    continue', "white-bubble")
    src = _replace_once(src, "            if not mask.size:\n                continue",
                        "            if not mask.size:\n                _REC[\"drops\"].append((core, \"mask_empty\"))\n                continue", "mask-empty")
    src = _replace_once(src, "            coverage = np.count_nonzero(mask) / mask.size",
                        "            _REC[\"s2\"].append((core, float(score)))\n            coverage = np.count_nonzero(mask) / mask.size", "s2")
    src = _replace_once(src, "                if is_medium_aux and score < NATIVE_AUX_STRICT_CONF and not _has_strong_aux_letter_evidence(letters, mask.size):\n                    continue",
                        "                if is_medium_aux and score < NATIVE_AUX_STRICT_CONF and not _has_strong_aux_letter_evidence(letters, mask.size):\n                    _REC[\"drops\"].append((core, \"aux_strict\"))\n                    continue", "aux-strict")
    src = _replace_once(src, "                if not _passes_glyph_plausibility(image.shape[:2], (x1, y1, x2, y2), mask, letters, score, is_aux=is_medium_aux):\n                    continue",
                        "                if not _passes_glyph_plausibility(image.shape[:2], (x1, y1, x2, y2), mask, letters, score, is_aux=is_medium_aux):\n                    _REC[\"drops\"].append((core, \"glyph_plausibility\"))\n                    continue", "glyph-main")
    src = _replace_once(src, "                    if _passes_glyph_plausibility(image.shape[:2], rect, enhanced_mask, enhanced_letters, score, is_aux=is_medium_aux):\n                        add_segmented(rect, score, enhanced_mask, enhanced_letters, core)\n                    continue",
                        "                    if _passes_glyph_plausibility(image.shape[:2], rect, enhanced_mask, enhanced_letters, score, is_aux=is_medium_aux):\n                        add_segmented(rect, score, enhanced_mask, enhanced_letters, core)\n                    else:\n                        _REC[\"drops\"].append((core, \"glyph_plausibility_enhanced\"))\n                    continue", "glyph-enhanced")
    src = _replace_once(src, "            if is_medium_aux or score < MASKLESS_MIN_SCORE:\n                continue",
                        "            if is_medium_aux or score < MASKLESS_MIN_SCORE:\n                _REC[\"drops\"].append((core, \"maskless_below_score\"))\n                continue", "maskless-score")
    src = _replace_once(src, "            if not small and not (\n                _dark_pieces(image, rect) >= MASKLESS_MIN_PIECES\n                or _bright_pieces(image, rect) >= MASKLESS_MIN_PIECES\n            ):\n                continue",
                        "            if not small and not (\n                _dark_pieces(image, rect) >= MASKLESS_MIN_PIECES\n                or _bright_pieces(image, rect) >= MASKLESS_MIN_PIECES\n            ):\n                _REC[\"drops\"].append((core, \"pieces_fail\"))\n                continue", "pieces-fail")
    ns = dict(vars(kdmod))
    exec(compile("class _Inst:\n" + src, "<text_boxes_inst>", "exec"), ns)
    ns["text_boxes_inst"] = ns["_Inst"].text_boxes_inst
    return ns["text_boxes_inst"], ns


def _new_rec():
    return {"s0": [], "s1": [], "s2": [], "white_bubble": [], "kept": [], "deferred": [], "drops": []}


def _boxkey(b):
    return (b.x1, b.y1, b.x2, b.y2, round(float(b.confidence), 4), bool(getattr(b, "needs_review", False)))


def detector_chain(folder, weights, workdir):
    """Audit S0..S4 on the split's tiles via the instrumented detector.
    Returns a dict; measured=False + reason when CTD (or anything else) is missing."""
    if os.environ.get("KIUYHA_STAGE_PROBE", "1") == "0":
        return {"measured": False, "reason": "skipped by KIUYHA_STAGE_PROBE=0"}
    ctd_path, ctd_note = find_ctd()
    if ctd_path is None:
        return {"measured": False,
                "reason": "no CTD model available in this context (" + ctd_note + "); "
                          "ctd_seg.onnx is gitignored and built by an install step that no longer "
                          "exists in-repo, with no download URL in the repo — CTD/glyph/AI rows "
                          "cannot be measured here. Set CTD_MODEL_PATH to measure them."}
    try:
        import cv2
        import app.detector.ctd_mask as cm
        cm.CTD_MODEL = ctd_path  # audit technique: patch before any letter_mask call
        from app.detector.kiuyha_detector import KiuyhaTextDetector
        onnx_path = ensure_onnx(weights, workdir)
        det = KiuyhaTextDetector(str(onnx_path), conf_threshold=PROD_CONF)
        inst_fn, ns = build_instrumented()
    except Exception as exc:  # noqa: BLE001 - never let the probe kill the eval
        return {"measured": False, "reason": f"detector probe setup failed: {type(exc).__name__}: {exc}"}

    per_stage = {k: [] for k in ("S0", "S1", "S2", "S3kept", "S3def", "S3all", "S4")}
    drops = Counter()
    defers = Counter()
    kept_sources = Counter()
    unaccounted = 0
    verify = None
    images = sorted((folder / "images").glob("*.jpg"))
    for idx, image_path in enumerate(images):
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        gt = labels(folder / "labels" / f"{image_path.stem}.txt", w, h)
        rec = _new_rec()
        ns["_REC"] = rec
        try:
            final = inst_fn(det, img)
        except Exception as exc:  # noqa: BLE001
            return {"measured": False,
                    "reason": f"instrumented text_boxes failed on {image_path.name}: {type(exc).__name__}: {exc}"}
        if idx == 0:  # verify instrumented copy == real detect() on the first tile
            real = det.detect(img)
            verify = {"equal": sorted(_boxkey(b) for b in final) == sorted(_boxkey(x) for x in real),
                      "n_inst": len(final), "n_real": len(real)}
            if not verify["equal"]:
                return {"measured": False,
                        "reason": "instrumented text_boxes != real detect() on first tile; probe aborted",
                        "verify_first_tile": verify}
        s0 = [(a, b, c, d, s) for a, b, c, d, s in rec["s0"]]
        s1 = [(a, b, c, d, s) for a, b, c, d, s in rec["s1"]]
        s2 = [(c[0], c[1], c[2], c[3], s) for c, s in rec["s2"]]
        s2 += [(c[0], c[1], c[2], c[3], s) for c, s in rec["white_bubble"]]
        s3kept = [(r[0], r[1], r[2], r[3], s) for _, r, s, _ in rec["kept"]]
        s3def = [(c[0], c[1], c[2], c[3], s) for c, s, _ in rec["deferred"]]
        s3all = s3kept + s3def
        s4 = [(b.x1, b.y1, b.x2, b.y2, float(b.confidence)) for b in final]
        for k, preds in [("S0", s0), ("S1", s1), ("S2", s2), ("S3kept", s3kept),
                         ("S3def", s3def), ("S3all", s3all), ("S4", s4)]:
            per_stage[k].append(_stage_numbers(preds, gt, w, h))
        drops.update(r for _, r in rec["drops"])
        defers.update(r for _, _, r in rec["deferred"])
        kept_sources.update(s for *_, s in rec["kept"])
        # closure: every S2 core -> kept | deferred | glyph drop | other drop
        # (per-tile counters here, not the running totals above)
        tile_drops = Counter(r for _, r in rec["drops"])
        glyph = tile_drops["glyph_plausibility"] + tile_drops["glyph_plausibility_enhanced"]
        other = sum(v for k, v in tile_drops.items()
                    if k not in ("glyph_plausibility", "glyph_plausibility_enhanced", "mask_empty"))
        unaccounted += len(s2) - (len(s3kept) + len(s3def) + glyph + other)

    glyph_total = drops["glyph_plausibility"] + drops["glyph_plausibility_enhanced"]
    other_reasons = {k: v for k, v in drops.items()
                     if k not in ("glyph_plausibility", "glyph_plausibility_enhanced", "mask_empty")}
    agg = {k: _agg(v) for k, v in per_stage.items()}
    return {
        "measured": True, "conf": PROD_CONF, "ctd_source": ctd_note,
        "onnx": str(onnx_path), "aux_attached": det._aux_session is not None,
        "verify_first_tile": verify,
        "per_stage": agg,
        "transitions": {
            "S0_S1_nms": {"n_in": agg["S0"]["n_boxes"], "n_out": agg["S1"]["n_boxes"],
                          "n_merged_suppressed": agg["S0"]["n_boxes"] - agg["S1"]["n_boxes"],
                          "gt_lost": agg["S0"]["matched_gt"] - agg["S1"]["matched_gt"]},
            "S1_S2_ctd": {"n_in": agg["S1"]["n_boxes"], "n_out": agg["S2"]["n_boxes"],
                          "n_without_mask": agg["S1"]["n_boxes"] - agg["S2"]["n_boxes"],
                          "mask_empty_drops": drops["mask_empty"],
                          "gt_lost": agg["S1"]["matched_gt"] - agg["S2"]["matched_gt"]},
            "S2_S3": {"n_in": agg["S2"]["n_boxes"], "n_out": agg["S3all"]["n_boxes"],
                      "gt_lost": agg["S2"]["matched_gt"] - agg["S3all"]["matched_gt"]},
            "S3_S4": {"n_in": agg["S3all"]["n_boxes"], "n_out": agg["S4"]["n_boxes"],
                      "note": "S4 count also moves via join/split/tighten + rescue boxes; "
                              "rejections are the rows below, not this delta",
                      "gt_matched_in": agg["S3all"]["matched_gt"], "gt_matched_out": agg["S4"]["matched_gt"]},
        },
        "rows": {
            "ctd_without_mask": agg["S1"]["n_boxes"] - agg["S2"]["n_boxes"],
            "glyph_rejected": {"total": glyph_total,
                               "by_reason": {k: drops[k] for k in ("glyph_plausibility", "glyph_plausibility_enhanced") if drops[k]}},
            "ai_screened": {"total": sum(defers.values()), "by_reason": dict(defers),
                            "note": "deferred proposals (missing_glyph_mask / possible_artwork); "
                                    "they survive in S4 as needs_review proposals"},
            "other_gates": {"total": sum(other_reasons.values()), "by_reason": other_reasons},
        },
        "kept_mask_sources": dict(kept_sources),
        "closure_unaccounted": unaccounted,
    }


def probe_split(folder, per_image, per_image_conf, weights, workdir):
    """Full stage breakdown for one split/model. Never raises: failures are
    reported as measured=False rows so the eval still completes."""
    try:
        sc = score_chain(folder, per_image, per_image_conf)
    except Exception as exc:  # noqa: BLE001
        sc = {"measured": False, "reason": f"score chain failed: {type(exc).__name__}: {exc}"}
    try:
        dc = detector_chain(folder, weights, workdir)
    except Exception as exc:  # noqa: BLE001
        dc = {"measured": False, "reason": f"detector chain failed: {type(exc).__name__}: {exc}"}
    return {"scope": "score chain: raw/conf/nms from score() preds; detector chain: audit S0..S4 "
                     "via instrumented text_boxes (needs CTD model)",
            "score_chain": sc, "detector_chain": dc}
