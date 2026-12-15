"""P0 Kiuyha eval (series-holdout lock 2026-12-15, EVAL-SPEC §5 Kiuyha).

Ruler: raw single-model ONNX detector (detector_onnx.RawDetector,
imgsz 1280 letterbox, conf 0.25) applied identically to every candidate
and to the production control. Per case:
  - dialogue cases (flat_dialogue + screentone + glow-dialogue):
    LOST when no prediction has IoU>0.3 with the GT box and no
    prediction center falls inside the GT box.
  - hard_negative cases: FP when a prediction has IoU>0.3 with the HN
    box or its center falls inside the HN box.
  - sfx_nonglow + glow-SFX: secondary lost-SFX (same lost rule).
  - fragmentation: GT dialogue box not matched (no IoU>0.3) but covered
    >50% by the union of >=2 predictions -> fragmented (the
    fragmentation disease), reported separately from lost.
glow-dialogue = glow cases whose subtype mentions bubble / narration /
dialogue / laughter / system-window.

Series surv/chc/cha carry legacy r7 contamination for Kiuyha
(EVAL-SPEC OPEN-1): they are measured but flagged conclusive=false and
excluded from pooled verdicts.

Slice roots are passed per series group; series whose slices are not
available are reported as unavailable (never silently dropped).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

DIALOGUE_SUBTYPE_KEYS = ("bubble", "narration", "dialogue", "laughter", "system-window")
NONCONCLUSIVE = {"surv", "chc", "cha"}


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def center_in(pred, gt):
    cx, cy = (pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2
    return gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]


def union_cover(gt, preds):
    """Fraction of GT area covered by union of pred boxes (x-slab sweep)."""
    x1, y1, x2, y2 = gt
    gt_area = max(1.0, (x2 - x1) * (y2 - y1))
    rects = []
    for p in preds:
        cx1, cy1 = max(p[0], x1), max(p[1], y1)
        cx2, cy2 = min(p[2], x2), min(p[3], y2)
        if cx2 > cx1 and cy2 > cy1:
            rects.append((cx1, cy1, cx2, cy2))
    if not rects:
        return 0.0
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            continue
        ys = sorted((r[1], r[3]) for r in rects if r[0] <= a and r[2] >= b)
        merged, c0, c1 = 0.0, None, None
        for y0, y1_ in ys:
            if c0 is None:
                c0, c1 = y0, y1_
            elif y0 <= c1:
                c1 = max(c1, y1_)
            else:
                merged += c1 - c0
                c0, c1 = y0, y1_
        if c0 is not None:
            merged += c1 - c0
        total += (b - a) * merged
    return total / gt_area


def case_group(case):
    st = case["stratum"]
    if st in ("flat_dialogue", "screentone"):
        return "dialogue"
    if st == "glow":
        sub = (case.get("subtype") or "").lower()
        return "dialogue" if any(k in sub for k in DIALOGUE_SUBTYPE_KEYS) else "sfx"
    if st == "sfx_nonglow":
        return "sfx"
    if st == "hard_negative":
        return "hard_negative"
    return "other"


def eval_case(case, preds):
    gt = case["box"]
    grp = case_group(case)
    best_iou = max([iou(p[:4], gt) for p in preds] + [0.0])
    hit = best_iou > 0.3 or any(center_in(p, gt) for p in preds)
    rec = {"id": case["id"], "series": case["series"], "stratum": case["stratum"],
           "group": grp, "slice": case["slice"], "best_iou": round(best_iou, 4),
           "conclusive": case["series"] not in NONCONCLUSIVE}
    if grp in ("dialogue", "sfx"):
        rec["lost"] = not hit
        # fragmented: no single pred matches (IoU>0.3) yet >=2 preds jointly
        # cover >50% of the GT box -- a split box, even when a fragment
        # center-in saves it from counting as lost.
        n_cover = sum(1 for p in preds if iou(p[:4], gt) > 0.05)
        rec["fragmented"] = bool(best_iou <= 0.3 and n_cover >= 2
                                 and union_cover(gt, preds) > 0.5)
    elif grp == "hard_negative":
        rec["fp"] = bool(hit)
    return rec


def find_slice(roots, series, slice_name):
    """Locate a case slice image. Slice names collide across series
    (e.g. wudang 000_00.png vs villainous 000_00.png), so prefer paths
    that carry the series token; bare-name hits are last resort."""
    scored = []
    for root in roots:
        p = Path(root)
        if not p.exists():
            continue
        cand = p / series / slice_name
        if cand.exists():
            return cand
        for hit in p.rglob(slice_name):
            parts = [q.lower() for q in hit.parts]
            score = 2 if series.lower() in parts else (1 if series.lower() in str(hit).lower() else 0)
            scored.append((score, str(hit), hit))
    if scored:
        scored.sort(key=lambda t: (-t[0], t[1]))
        return scored[0][2]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--cases", default="tools/kiuyha-d6/p0_cases.json")
    ap.add_argument("--slice-roots", required=True,
                    help="comma list of dirs searched (series/slice, slice, recursive)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import cv2
    from detector_onnx import RawDetector

    cases = json.loads(Path(args.cases).read_text())["cases"]
    roots = args.slice_roots.split(",")
    det = RawDetector(args.onnx, conf=args.conf)

    by_slice = defaultdict(list)
    for c in cases:
        by_slice[(c["series"], c["slice"])].append(c)

    records, unavailable = [], Counter()
    for (series, slice_name), cs in sorted(by_slice.items()):
        path = find_slice(roots, series, slice_name)
        if path is None:
            unavailable[series] += len(cs)
            continue
        img = cv2.imread(str(path))
        if img is None:
            unavailable[series] += len(cs)
            continue
        preds = det.detect_bgr(img)
        for c in cs:
            records.append(eval_case(c, preds))

    summary = {"tag": args.tag or Path(args.onnx).stem, "onnx": args.onnx,
               "conf": args.conf, "unavailable_cases_by_series": dict(unavailable),
               "per_series": {}, "pooled_conclusive": {}}
    agg = defaultdict(Counter)
    for r in records:
        for key in (r["series"], "POOLED" if r["conclusive"] else "POOLED_NONCONCLUSIVE"):
            a = agg[key]
            if r["group"] == "dialogue":
                a["dlg_n"] += 1
                a["dlg_lost"] += int(r["lost"])
                a["dlg_frag"] += int(r["fragmented"])
            elif r["group"] == "sfx":
                a["sfx_n"] += 1
                a["sfx_lost"] += int(r["lost"])
            elif r["group"] == "hard_negative":
                a["hn_n"] += 1
                a["hn_fp"] += int(r["fp"])
            a[f"stratum_{r['stratum']}_n"] += 1
            if r["group"] in ("dialogue", "sfx"):
                a[f"stratum_{r['stratum']}_lost"] += int(r["lost"])
    for key, a in agg.items():
        row = dict(a)
        if a["dlg_n"]:
            row["dlg_lost_rate"] = round(a["dlg_lost"] / a["dlg_n"], 4)
        if a["hn_n"]:
            row["hn_fp_rate"] = round(a["hn_fp"] / a["hn_n"], 4)
        if a["sfx_n"]:
            row["sfx_lost_rate"] = round(a["sfx_lost"] / a["sfx_n"], 4)
        summary["per_series"][key] = row
    summary["pooled_conclusive"] = summary["per_series"].get("POOLED", {})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"p0_eval: {len(records)} cases scored, unavailable={dict(unavailable)}")


if __name__ == "__main__":
    main()
