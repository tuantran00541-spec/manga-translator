"""Audit-371 S0/S4 + Wudang gate for embedding arms (body convention).

Reuses tools/kiuyha-retrain/embedded_eval.py metric functions and
tools/kiuyha-f2-e2e body GT (audit_body_gt.json, wudang_gate_gt_v2_fixed.json)
so S4 body r50 compares directly with production nextleg+F2 numbers.
Detector built from --app-copy (same pin as e2e cells) with F2 monkeypatch
gates + optional embedding hook. Arms run in one process sequentially with
fresh detector instances (gate monkeypatches are module-level; embedding
hook is instance-level, so arms stay clean).
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
F2_DIR = HERE.parent / "kiuyha-f2-e2e"
EMB_MODE = {"A": None, "E": "on", "Eoff": "off", "Eshuffle": "shuffle"}


def load_ee():
    spec = importlib.util.spec_from_file_location(
        "ee", HERE.parent / "kiuyha-retrain" / "embedded_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-copy", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--aux-onnx", default="")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--exposed-onnx", default="")
    ap.add_argument("--emb-onnx", default="")
    ap.add_argument("--emb-meta", default="")
    ap.add_argument("--arms", default="A,E,Eoff,Eshuffle")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    import os
    os.environ["MANGA_KIUYHA_F2"] = "0"
    if args.aux_onnx:
        os.environ["MANGA_KIUYHA_AUX_MODEL"] = str(Path(args.aux_onnx).resolve())
    sys.path.insert(0, str(Path(args.app_copy)))
    sys.path.insert(0, str(F2_DIR))
    sys.path.insert(0, str(HERE))
    import cv2
    import app.detector.kiuyha_detector as kd
    import app.detector.ctd_mask as cm
    import app.detector.bubble_refine as br
    import app.detector.boxes as boxes_mod
    import run_ablation

    ee = load_ee()
    audit_gt = json.loads((F2_DIR / "audit_body_gt.json").read_text())
    gt_pages = {p: [{"box": tuple(b["body"]), "type": b.get("type", "other")} for b in v]
                for p, v in audit_gt.items()}
    assert sum(len(v) for v in gt_pages.values()) == 371
    gate_inst = json.loads((F2_DIR / "wudang_gate_gt_v2_fixed.json").read_text())
    assert len(gate_inst) == 6

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        t0 = time.time()
        det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf)
        gates = run_ablation.Gates(kd, cm, br, boxes_mod)
        for g in ["dedupe", "gl_tiny", "gl_periodic", "aj1", "aj2", "refine",
                  "largetext", "lineart", "join", "tighten", "allnms35xov"]:
            gates.apply(g)
        mode = EMB_MODE[arm]
        if mode is not None:
            import hook as emb_hook
            meta = emb_hook.load_meta(args.emb_meta)
            emb_hook.install_hook(det, kd, args.exposed_onnx, args.emb_onnx, meta, mode=mode)
        per_page, boxes_out = {}, []
        pages_dir = Path(args.pack) / "audit" / "pages"
        for page in sorted(gt_pages):
            img = cv2.imread(str(pages_dir / f"{page}.webp"))
            assert img is not None, page
            s0 = [tuple(b) for b in det._raw_slice_boxes(img)]
            s4 = [(b.x1, b.y1, b.x2, b.y2, float(b.confidence)) for b in det.detect(img)]
            per_page[page] = {"S0": ee.audit_stage_metrics(s0, gt_pages[page]),
                              "S4": ee.audit_stage_metrics(s4, gt_pages[page])}
            boxes_out.append({"page": page, "S0": s0, "S4": s4})
        totals = ee.combine_audit(per_page)
        boxes_by_slice, gate_boxes = {}, []
        for sl in sorted({g["slice"] for g in gate_inst}):
            img = cv2.imread(str(Path(args.pack) / "wudang" / "slices" / f"{sl}.png"))
            assert img is not None, sl
            boxes = [tuple(b) for b in det.detect_slice(img)]
            boxes_by_slice[sl] = boxes
            gate_boxes.append({"unit": sl, "boxes": boxes})
        gate = ee.gate_metrics(boxes_by_slice, gate_inst)
        arm_dir = out / arm
        arm_dir.mkdir(exist_ok=True)
        with open(arm_dir / "boxes_audit.jsonl", "w") as f:
            for b in boxes_out:
                f.write(json.dumps(b) + "\n")
        with open(arm_dir / "boxes_wudang_gate.jsonl", "w") as f:
            for b in gate_boxes:
                f.write(json.dumps(b) + "\n")
        results[arm] = {"audit_body": totals, "wudang_gate_v2_fixed": gate,
                        "emb_stats": getattr(det, "_emb_stats", {"mode": "none"}),
                        "secs": round(time.time() - t0, 1)}
        print(f"{arm}: S0 {totals['S0']['matched']}/371 S4 {totals['S4']['matched']}/371 "
              f"prec {totals['S4']['precision']} gate {gate['gate_iou_pass']}/6 "
              f"({results[arm]['secs']}s)", flush=True)
    (out / "audit_summary.json").write_text(json.dumps(results, indent=1))
    print("wrote", out / "audit_summary.json", flush=True)


if __name__ == "__main__":
    main()
