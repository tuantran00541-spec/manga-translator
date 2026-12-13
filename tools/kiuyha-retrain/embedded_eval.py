"""Kiuyha embedded eval — runs inside the train workflow, right after ONNX export.

Measures the freshly trained candidate in the SAME run (train-run rule
2026-12-13: every train run embeds its eval tests, no separate dispatch):

1. Raw gate (S0) + app gate (S4) on the 24-page / 371-GT audit set
   (kiuyha-recall-audit pack), conf 0.45, greedy IoU>=0.5 matching.
     S0 = detector._raw_slice_boxes(page)   (raw slice boxes, pre-dedupe)
     S4 = detector.detect(page)             (full app detector output)
   Deploy bar: S0 >= 129/371, S4 >= 112/371, single/small S4 > 0
   (plus the rest of the 9-item bar that this rig can compute).
2. Wudang gate: 6 held-out gate instances (shout-spiky x2, white-on-dark x2,
   red-display, truncated-redgrad), detect_slice conf 0.25 on the full gate
   slices. Primary metric = single-box IoU >= 0.5 (cover is reported but
   does NOT count as a pass — cover was 6/6 even for NEW5). Also reports
   signed area error per instance: area(best-IoU pred)/area(GT) - 1
   (positive = box inflated / "phinh"), mean over gate + shout subset.
   Acceptance (r8 rule): gate IoU >= 5/6.
3. Baseline rows (k2dark-s2, NEW5) recomputed from shipped baseline boxes
   on the same gate slices, for context. Optional live control: run the
   production NEW5 ONNX through the audit rig (--control-onnx).

Outputs in --out: eval_summary.json, eval_table.md, boxes_audit.jsonl,
boxes_wudang_gate.jsonl. If GITHUB_STEP_SUMMARY is set, the markdown
table is appended to it.

Exit code: 0 when the rig ran (bar PASS/FAIL is data, not a job failure);
nonzero only on rig errors (missing model/pack, detector API drift), so a
broken rig is loud while a failing candidate still uploads its artifacts.

Pure metric functions (iou/greedy_match/cover/gate_metrics/audit_metrics)
have no app imports and are unit-tested against published numbers.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

AUDIT_CONF = 0.45
GATE_CONF = 0.25
BAR = {
    "s0_min": 129,
    "s4_min": 112,
    "single_small_s4_min": 1,      # > 0
    "single_small_s0_min": 2,
    "sfx_s4_min": 22,
    "dialogue_s4_min": 54,
    "s4_precision_min": 0.336,
    "wudang_gate_min": 5,          # of 6, IoU-only
}
GT_TOTAL = 371
SINGLE_SMALL_TOTAL = 13


# ---------------------------------------------------------------- pure math
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1.0, ua + ub - inter)


def area(b):
    return max(0.0, (b[2] - b[0]) * (b[3] - b[1]))


def greedy_match(preds, gts, iou_thr=0.5):
    """preds: [(x1,y1,x2,y2,score)]; gts: [(x1,y1,x2,y2)].
    Score-descending greedy one-to-one matching (stage3h harness rule).
    Returns (matched_gt_idx set, matched_pred_idx set, pairs {gt_idx: pred_idx})."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][4])
    used_gt, used_pred, pairs = set(), set(), {}
    for pi in order:
        best, best_iou = None, iou_thr
        for gi, g in enumerate(gts):
            if gi in used_gt:
                continue
            v = iou(preds[pi][:4], g)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is not None:
            used_gt.add(best)
            used_pred.add(pi)
            pairs[best] = pi
    return used_gt, used_pred, pairs


def cover_frac(gt, preds):
    """Fraction of GT area covered by the union of pred boxes (x-slab sweep)."""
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
    return min(1.0, total / gt_area)


def audit_stage_metrics(preds, gts):
    """gts: list of dicts {box:(x1,y1,x2,y2), type:str}."""
    gt_boxes = [g["box"] for g in gts]
    mg, mp, _ = greedy_match(preds, gt_boxes)
    by_type = {}
    for gi, g in enumerate(gts):
        t = g.get("type", "other")
        d = by_type.setdefault(t, {"matched": 0, "total": 0})
        d["total"] += 1
        d["matched"] += 1 if gi in mg else 0
    covered = sum(1 for g in gt_boxes if cover_frac(g, preds) >= 0.5)
    return {
        "matched": len(mg),
        "matched_pred": len(mp),
        "n_gt": len(gts),
        "n_pred": len(preds),
        "precision": round(len(mp) / len(preds), 4) if preds else 0.0,
        "covered": covered,
        "by_type": by_type,
    }


def combine_audit(per_page):
    """per_page: {page: {stage: audit_stage_metrics(...), gts:[...]}} -> totals."""
    out = {}
    for stage in ("S0", "S4"):
        matched = n_gt = n_pred = covered = 0
        matched_pred = 0
        by_type = {}
        for page, d in per_page.items():
            m = d[stage]
            matched += m["matched"]
            n_gt += m["n_gt"]
            n_pred += m["n_pred"]
            covered += m["covered"]
            matched_pred += m.get("matched_pred", 0)
            for t, td in m["by_type"].items():
                bt = by_type.setdefault(t, {"matched": 0, "total": 0})
                bt["matched"] += td["matched"]
                bt["total"] += td["total"]
        out[stage] = {
            "matched": matched,
            "n_gt": n_gt,
            "n_pred": n_pred,
            "precision": round(matched_pred / n_pred, 4) if n_pred else 0.0,
            "covered": covered,
            "by_type": by_type,
            "single_small": (
                by_type.get("single", {"matched": 0})["matched"]
                + by_type.get("small", {"matched": 0})["matched"]
            ),
        }
    return out


def audit_verdict(totals):
    s0, s4 = totals["S0"], totals["S4"]
    items = [
        ("S0 recall", f">= {BAR['s0_min']}/{GT_TOTAL}", s0["matched"], s0["matched"] >= BAR["s0_min"]),
        ("S4 recall", f">= {BAR['s4_min']}/{GT_TOTAL}", s4["matched"], s4["matched"] >= BAR["s4_min"]),
        ("single/small S4", "> 0", s4["single_small"], s4["single_small"] >= BAR["single_small_s4_min"]),
        ("single/small S0", f">= {BAR['single_small_s0_min']}/{SINGLE_SMALL_TOTAL}", s0["single_small"], s0["single_small"] >= BAR["single_small_s0_min"]),
        ("SFX S4", f">= {BAR['sfx_s4_min']}", s4["by_type"].get("sfx", {"matched": 0})["matched"], s4["by_type"].get("sfx", {"matched": 0})["matched"] >= BAR["sfx_s4_min"]),
        ("dialogue S4", f">= {BAR['dialogue_s4_min']}", s4["by_type"].get("dialogue", {"matched": 0})["matched"], s4["by_type"].get("dialogue", {"matched": 0})["matched"] >= BAR["dialogue_s4_min"]),
        ("S4 precision", f">= {BAR['s4_precision_min']}", s4["precision"], s4["precision"] >= BAR["s4_precision_min"]),
    ]
    return [{"bar": n, "required": r, "value": v, "pass": bool(p)} for n, r, v, p in items]


def gate_metrics(boxes_by_slice, instances):
    """boxes_by_slice: {slice: [(x1,y1,x2,y2,score)]}; instances: gate GT list.
    Primary pass = best single-box IoU >= 0.5. Signed area error uses the
    best-IoU pred: area(pred)/area(gt) - 1 (>0 inflated, <0 shrunk)."""
    rows = []
    for g in instances:
        preds = boxes_by_slice.get(g["slice"], [])
        gt = g["box"]
        best_iou, best_pred = 0.0, None
        for p in preds:
            v = iou(gt, p[:4])
            if v > best_iou:
                best_iou, best_pred = v, p
        cov = cover_frac(gt, preds)
        sae = (area(best_pred) / area(gt) - 1.0) if best_pred is not None and area(gt) > 0 else None
        swe = None
        if best_pred is not None:
            gw, gh = gt[2] - gt[0], gt[3] - gt[1]
            swe = {
                "w": round((best_pred[2] - best_pred[0]) / gw - 1.0, 3) if gw else None,
                "h": round((best_pred[3] - best_pred[1]) / gh - 1.0, 3) if gh else None,
            }
        rows.append({
            "slice": g["slice"], "disease": g["disease"], "text": g["text"],
            "iou": round(best_iou, 3), "cover": round(cov, 3),
            "pass_iou50": best_iou >= 0.5,
            "signed_area_error": round(sae, 3) if sae is not None else None,
            "signed_wh_error": swe,
            "best_pred": [round(float(x), 1) for x in best_pred[:4]] if best_pred else None,
            "best_conf": round(float(best_pred[4]), 3) if best_pred else None,
        })
    n_pass = sum(1 for r in rows if r["pass_iou50"])
    shout = [r for r in rows if r["disease"] == "shout-spiky"]
    saes = [r["signed_area_error"] for r in rows if r["signed_area_error"] is not None]
    shout_saes = [r["signed_area_error"] for r in shout if r["signed_area_error"] is not None]
    return {
        "rows": rows,
        "gate_iou_pass": n_pass,
        "gate_total": len(rows),
        "gate_cover_pass": sum(1 for r in rows if r["cover"] >= 0.5),
        "mean_iou": round(sum(r["iou"] for r in rows) / len(rows), 3) if rows else 0.0,
        "shout_ious": [r["iou"] for r in shout],
        "mean_signed_area_error": round(sum(saes) / len(saes), 3) if saes else None,
        "shout_mean_signed_area_error": round(sum(shout_saes) / len(shout_saes), 3) if shout_saes else None,
        "pass": n_pass >= BAR["wudang_gate_min"],
    }


# ---------------------------------------------------------------- pack IO
def load_audit_gt(pack):
    gt_dir = Path(pack) / "audit" / "gt"
    pages = {}
    total = 0
    for f in sorted(gt_dir.glob("*.json")):
        d = json.loads(f.read_text())
        boxes = []
        for b in d["boxes"]:
            boxes.append({"box": (b["x1"], b["y1"], b["x2"], b["y2"]), "type": b.get("type", "other")})
        pages[f.stem] = boxes
        total += len(boxes)
    assert total == GT_TOTAL, f"audit GT total {total} != {GT_TOTAL} (pack drift?)"
    return pages


def load_gate_instances(pack):
    inst = json.loads((Path(pack) / "wudang" / "wudang_instances.json").read_text())
    gate = [x for x in inst if x["split"] == "gate"]
    assert len(gate) == 6, f"gate instances {len(gate)} != 6"
    return gate


def load_baseline_boxes(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["unit"]] = [tuple(b) for b in r["boxes"]]
    return out


# ---------------------------------------------------------------- live rig
def make_detector(onnx_path, conf):
    import cv2  # noqa: F401  (fail loud here if eval deps missing)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.detector.kiuyha_detector import KiuyhaTextDetector

    det = KiuyhaTextDetector(str(onnx_path), conf_threshold=conf)
    for meth in ("_raw_slice_boxes", "detect_slice", "detect"):
        assert hasattr(det, meth), f"detector API drift: missing {meth}"
    return det


def run_audit(det, pack, gt_pages):
    import cv2

    per_page, boxes_out = {}, []
    pages_dir = Path(pack) / "audit" / "pages"
    for page in sorted(gt_pages):
        img = cv2.imread(str(pages_dir / f"{page}.webp"))
        assert img is not None, f"cannot read audit page {page}"
        t0 = time.perf_counter()
        s0 = [tuple(b) for b in det._raw_slice_boxes(img)]
        s4 = [(b.x1, b.y1, b.x2, b.y2, float(b.confidence)) for b in det.detect(img)]
        gts = gt_pages[page]
        per_page[page] = {"S0": audit_stage_metrics(s0, gts), "S4": audit_stage_metrics(s4, gts)}
        boxes_out.append({"page": page, "S0": s0, "S4": s4, "secs": round(time.perf_counter() - t0, 1)})
        m = per_page[page]
        print(f"  audit {page}: S0 {m['S0']['matched']}/{m['S0']['n_gt']} "
              f"S4 {m['S4']['matched']}/{m['S4']['n_gt']} ({boxes_out[-1]['secs']}s)", flush=True)
    return combine_audit(per_page), boxes_out


def run_gate(det, pack, instances):
    import cv2

    slices = sorted({g["slice"] for g in instances})
    boxes_by_slice, boxes_out = {}, []
    for sl in slices:
        img = cv2.imread(str(Path(pack) / "wudang" / "slices" / f"{sl}.png"))
        assert img is not None, f"cannot read wudang slice {sl}"
        boxes = [tuple(b) for b in det.detect_slice(img)]
        boxes_by_slice[sl] = boxes
        boxes_out.append({"unit": sl, "boxes": boxes})
        print(f"  gate slice {sl}: {len(boxes)} boxes", flush=True)
    return gate_metrics(boxes_by_slice, instances), boxes_out


def fmt_table(summary):
    a = summary["audit"]
    g = summary["wudang_gate"]
    lines = [
        f"## Kiuyha embedded eval — {summary['arm']}",
        "",
        f"Model: `{summary['onnx']}` (md5 `{summary['onnx_md5']}`) · audit conf {AUDIT_CONF} · gate conf {GATE_CONF} · aux={'on' if summary['aux_on'] else 'OFF'}",
        "",
        "| Gate | Value | Bar | Verdict |",
        "|---|---|---|---|",
        f"| S0 raw recall | {a['S0']['matched']}/{GT_TOTAL} | >= {BAR['s0_min']} | {'PASS' if a['S0']['matched'] >= BAR['s0_min'] else 'FAIL'} |",
        f"| S4 app recall | {a['S4']['matched']}/{GT_TOTAL} | >= {BAR['s4_min']} | {'PASS' if a['S4']['matched'] >= BAR['s4_min'] else 'FAIL'} |",
        f"| single/small S4 | {a['S4']['single_small']}/{SINGLE_SMALL_TOTAL} | > 0 | {'PASS' if a['S4']['single_small'] > 0 else 'FAIL'} |",
        f"| single/small S0 | {a['S0']['single_small']}/{SINGLE_SMALL_TOTAL} | >= {BAR['single_small_s0_min']} | {'PASS' if a['S0']['single_small'] >= BAR['single_small_s0_min'] else 'FAIL'} |",
        f"| SFX S4 | {a['S4']['by_type'].get('sfx', {'matched': 0})['matched']} | >= {BAR['sfx_s4_min']} | {'PASS' if a['S4']['by_type'].get('sfx', {'matched': 0})['matched'] >= BAR['sfx_s4_min'] else 'FAIL'} |",
        f"| dialogue S4 | {a['S4']['by_type'].get('dialogue', {'matched': 0})['matched']} | >= {BAR['dialogue_s4_min']} | {'PASS' if a['S4']['by_type'].get('dialogue', {'matched': 0})['matched'] >= BAR['dialogue_s4_min'] else 'FAIL'} |",
        f"| S4 precision | {a['S4']['precision']} | >= {BAR['s4_precision_min']} | {'PASS' if a['S4']['precision'] >= BAR['s4_precision_min'] else 'FAIL'} |",
        f"| Wudang gate IoU>=0.5 | {g['gate_iou_pass']}/{g['gate_total']} | >= {BAR['wudang_gate_min']}/6 | {'PASS' if g['pass'] else 'FAIL'} |",
        "",
        f"S0 covered {a['S0']['covered']}/{GT_TOTAL} · S4 covered {a['S4']['covered']}/{GT_TOTAL} · S4 boxes {a['S4']['n_pred']} · gate meanIoU {g['mean_iou']} · shout IoU {g['shout_ious']} · signed area err mean {g['mean_signed_area_error']} (shout {g['shout_mean_signed_area_error']})",
        "",
        "| Wudang gate instance | IoU | cover | signed area err | conf |",
        "|---|---|---|---|---|",
    ]
    for r in g["rows"]:
        lines.append(f"| {r['slice']} {r['disease']} `{r['text']}` | {r['iou']} | {r['cover']} | {r['signed_area_error']} | {r['best_conf']} |")
    if summary.get("baselines"):
        lines += ["", "| Baseline (shipped boxes, same slices) | gate IoU | shout IoU | signed area err (shout) |", "|---|---|---|---|"]
        for name, bg in summary["baselines"].items():
            lines.append(f"| {name} | {bg['gate_iou_pass']}/{bg['gate_total']} | {bg['shout_ious']} | {bg['shout_mean_signed_area_error']} |")
    if summary.get("control"):
        c = summary["control"]["audit"]
        lines += ["", f"Control (production NEW5, same rig): S0 {c['S0']['matched']}/{GT_TOTAL} · S4 {c['S4']['matched']}/{GT_TOTAL} · single/small S4 {c['S4']['single_small']}"]
    lines += ["", "Notes: mined-NEG + `ready` bar items are not computable in this rig (need NEG regions / contact-sheet scoring) — measured post-run. S4 uses the current main app detector + CTD; historical NEW5 S4=107 was measured on the older audit code, so read S4 against the control row too."]
    return "\n".join(lines) + "\n"


def md5_of(path):
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--pack", required=True, help="dir containing audit/ + wudang/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", default="candidate")
    ap.add_argument("--control-onnx", default="", help="optional production ONNX for a control audit row")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt_pages = load_audit_gt(args.pack)
    instances = load_gate_instances(args.pack)

    det = make_detector(args.onnx, AUDIT_CONF)
    aux_on = getattr(det, "_aux_session", None) is not None
    print(f"detector ready: fixed={det.fixed} aux={aux_on} conf={AUDIT_CONF}", flush=True)
    aux_env = os.environ.get("MANGA_KIUYHA_AUX_MODEL", "").strip()
    if aux_env and aux_env.lower() not in {"0", "false", "no", "off", "none"}:
        assert aux_on, "aux model configured but failed to load; rig would not match historical aux-on audit"
    audit_totals, audit_boxes = run_audit(det, args.pack, gt_pages)

    gate_det = make_detector(args.onnx, GATE_CONF)
    gate, gate_boxes = run_gate(gate_det, args.pack, instances)

    baselines = {}
    for name in ("k2dark-s2", "new5"):
        p = Path(args.pack) / "wudang" / f"baseline_boxes_{name}.jsonl"
        if p.exists():
            baselines[name] = gate_metrics(load_baseline_boxes(p), instances)

    summary = {
        "arm": args.arm,
        "onnx": str(args.onnx),
        "onnx_md5": md5_of(args.onnx),
        "aux_on": aux_on,
        "audit": audit_totals,
        "audit_bar": audit_verdict(audit_totals),
        "wudang_gate": gate,
        "baselines": baselines,
        "deploy_bar_pass": all(x["pass"] for x in audit_verdict(audit_totals)) and gate["pass"],
    }

    if args.control_onnx:
        print(f"control audit: {args.control_onnx}", flush=True)
        # Production NEW5 runs with aux OFF (its own file IS the aux model);
        # disable the aux override so the control matches production exactly.
        prev_aux = os.environ.get("MANGA_KIUYHA_AUX_MODEL")
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = "0"
        try:
            cdet = make_detector(args.control_onnx, AUDIT_CONF)
        finally:
            if prev_aux is None:
                os.environ.pop("MANGA_KIUYHA_AUX_MODEL", None)
            else:
                os.environ["MANGA_KIUYHA_AUX_MODEL"] = prev_aux
        assert getattr(cdet, "_aux_session", None) is None, "control aux must be off"
        ctotals, _ = run_audit(cdet, args.pack, gt_pages)
        summary["control"] = {"onnx": args.control_onnx, "audit": ctotals}

    (out / "eval_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    table = fmt_table(summary)
    (out / "eval_table.md").write_text(table)
    with open(out / "boxes_audit.jsonl", "w") as f:
        for r in audit_boxes:
            f.write(json.dumps(r) + "\n")
    with open(out / "boxes_wudang_gate.jsonl", "w") as f:
        for r in gate_boxes:
            f.write(json.dumps(r) + "\n")
    print(table, flush=True)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as f:
            f.write(table)
    print(f"EVAL DONE deploy_bar_pass={summary['deploy_bar_pass']}", flush=True)


if __name__ == "__main__":
    main()
