"""ENGRAM-TRANSFER Kiuyha: low-conf single/small evidence probe.

Embedded eval audits at conf 0.45. This probe re-runs the raw detector at
conf 0.25 on the audit pages and reports, per single/small GT (13) and per
GT-area bucket: best IoU, cover, and the strongest weak candidate (max conf
among boxes with IoU>=0.05). It answers two questions:
  (b) does resolution create any candidate near single/small GTs?
  (c) is there weak proposal evidence a set-level completion memory could
      complete, or is the evidence absent entirely (oracle kill)?
"""
import argparse, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "ee", HERE.parent / "kiuyha-retrain" / "embedded_eval.py")
ee = importlib.util.module_from_spec(spec); spec.loader.exec_module(ee)

GT = json.loads((HERE.parent / "kiuyha-f2-e2e" / "audit_body_gt.json").read_text())
BUCKETS = [(0, 5000, "<5k"), (5000, 20000, "5-20k"), (20000, 80000, "20-80k"),
           (80000, 10 ** 12, ">80k")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--pack", default="kiuyha-eval-v1")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import cv2
    det = ee.make_detector(args.onnx, args.conf)
    ss_rows, buckets = [], {b[2]: {"gt": 0, "r50": 0, "covered": 0} for b in BUCKETS}
    pages_dir = Path(args.pack) / "audit" / "pages"
    for page in sorted(GT):
        img = cv2.imread(str(pages_dir / f"{page}.webp"))
        assert img is not None, f"cannot read audit page {page}"
        preds = [tuple(b) for b in det._raw_slice_boxes(img)]
        for g in GT[page]:
            box = tuple(g["body"]); a = ee.area(box)
            best = max((ee.iou(p[:4], box) for p in preds), default=0.0)
            cov = ee.cover_frac(box, [p[:4] for p in preds])
            weak = max((p[4] for p in preds if ee.iou(p[:4], box) >= 0.05), default=0.0)
            for lo, hi, name in BUCKETS:
                if lo <= a < hi:
                    buckets[name]["gt"] += 1
                    buckets[name]["r50"] += int(best >= 0.5)
                    buckets[name]["covered"] += int(cov >= 0.5)
            if g["type"] in ("single", "small"):
                ss_rows.append({"page": page, "type": g["type"], "box": list(box),
                                "area": int(a), "best_iou": round(best, 3),
                                "cover": round(cov, 3), "weak_conf": round(weak, 3)})
    res = {"onnx": args.onnx, "conf": args.conf,
           "ss_r50": sum(int(r["best_iou"] >= 0.5) for r in ss_rows),
           "ss_with_weak_candidate": sum(int(r["weak_conf"] > 0) for r in ss_rows),
           "ss_rows": ss_rows, "area_buckets": buckets}
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
