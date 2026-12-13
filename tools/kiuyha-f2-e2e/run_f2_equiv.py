"""Kiuyha F2 equivalence runner (worker A, e2e chapter gate, 2026-12-13).

Proves the real env-knob F2 implementation (f2.patch on the pinned app
2d160589 == e36930a62) reproduces the monkeypatch ablation numbers exactly,
with NO monkeypatching: the S4 profile comes only from MANGA_KIUYHA_F2*
env knobs read by app.parameters at import.

Arms (one process each, env set by the workflow):
  f2       defaults (MANGA_KIUYHA_F2 unset/1): dedupe, gl_tiny, gl_periodic,
           aj1, aj2, refine, largetext, lineart, join, tighten OFF;
           cross-group NMS allnms35xov ON.
  baseline MANGA_KIUYHA_F2=0: every gate restored, allnms OFF (pre-F2 app).

Metrics (embedded_eval math, same as the ablation rig): 371-GT audit
letters S0/S4 (conf 0.45), mixed body-GT audit (bubble-mode non-suspect
dialogue/narration -> body box, everything else letters; rescore proven to
reproduce the ablation body table bit-for-bit), Wudang gate detect_slice
(conf 0.25) against GT v1 letters + v2-fixed body.

Equivalence targets (ablation runs 49129534542 / 49118933172, report
REPORT-kiuyha-ablation.md section 4): tolerance is zero — same rig, same
pinned app, deterministic CPU inference.
  f2:       letters S4 88/239 prec 0.2581 dlg 30 sfx 24 n 341;
            body S4 117/219 prec 0.3431 dlg 60; gate v2-fixed 5/6 IoU 0.722
  baseline: letters S4 47/123 prec 0.1829 dlg 17 n 257;
            body S4 51/104 prec 0.1984 dlg 22; gate v2-fixed 5/6 IoU 0.722
  both:     S0 letters 120/241, S0 body 143/231 (S0 sanity; S0 n_pred may
            differ between arms because dedupe also feeds _raw_slice_boxes)
Exit code: 0 iff every target matches exactly; the JSON verdict is written
either way so a FAIL still uploads its evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

TARGETS = {
    "f2": {
        "letters_S4": {"matched": 88, "covered": 239, "precision": 0.2581,
                       "n_pred": 341, "dialogue": 30, "sfx": 24},
        "body_S4": {"matched": 117, "covered": 219, "precision": 0.3431,
                    "dialogue": 60, "sfx": 24},
        "gate_v2fixed": {"gate_iou_pass": 5, "mean_iou": 0.722},
    },
    "baseline": {
        "letters_S4": {"matched": 47, "covered": 123, "precision": 0.1829,
                       "n_pred": 257, "dialogue": 17, "sfx": 12},
        "body_S4": {"matched": 51, "covered": 104, "precision": 0.1984,
                    "dialogue": 22},
        "gate_v2fixed": {"gate_iou_pass": 5, "mean_iou": 0.722},
    },
}
S0_TARGETS = {
    "letters_S0": {"matched": 120, "covered": 241},
    "body_S0": {"matched": 143, "covered": 231, "dialogue": 77},
}


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_embedded_eval(app_copy):
    p = Path(app_copy) / "tools" / "kiuyha-retrain" / "embedded_eval.py"
    spec = importlib.util.spec_from_file_location("embedded_eval", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def body_gts(body_gt_page):
    """Mixed body GT: bubble-mode non-suspect -> body box, else letters box."""
    out = []
    for e in body_gt_page:
        box = e["body"] if (e["mode"] == "bubble" and not e.get("suspect")) else e["box_letters"]
        out.append({"box": tuple(box), "type": e["type"]})
    return out


def check_arm_profile(arm, params):
    """Fail loud if the env wiring did not produce the requested profile."""
    gates = {
        "DEDUPE": params.KIUYHA_F2_DEDUPE, "GL_TINY": params.KIUYHA_F2_GL_TINY,
        "GL_PERIODIC": params.KIUYHA_F2_GL_PERIODIC, "AJ1": params.KIUYHA_F2_AJ1,
        "AJ2": params.KIUYHA_F2_AJ2, "REFINE": params.KIUYHA_F2_REFINE,
        "LARGETEXT": params.KIUYHA_F2_LARGETEXT, "LINEART": params.KIUYHA_F2_LINEART,
        "JOIN": params.KIUYHA_F2_JOIN, "TIGHTEN": params.KIUYHA_F2_TIGHTEN,
    }
    if arm == "f2":
        assert params.KIUYHA_F2_PROFILE is True, "f2 arm: MANGA_KIUYHA_F2 profile off"
        assert not any(gates.values()), f"f2 arm: gates still active {gates}"
        assert params.KIUYHA_F2_ALLNMS is True, "f2 arm: allnms off"
        assert params.KIUYHA_F2_ALLNMS_IOU == 0.35, params.KIUYHA_F2_ALLNMS_IOU
        assert params.KIUYHA_F2_ALLNMS_OVERLAP_SHARE == 0.5, params.KIUYHA_F2_ALLNMS_OVERLAP_SHARE
    else:
        assert params.KIUYHA_F2_PROFILE is False, "baseline arm: set MANGA_KIUYHA_F2=0"
        assert all(gates.values()), f"baseline arm: gates not restored {gates}"
        assert params.KIUYHA_F2_ALLNMS is False, "baseline arm: allnms still on"
    return gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--arm", choices=("f2", "baseline"), required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--app-copy", default=os.environ.get("KIUYHA_APP_COPY", ""))
    ap.add_argument("--body-gt", default=str(HERE / "audit_body_gt.json"))
    ap.add_argument("--gate-v2fixed", default=str(HERE / "wudang_gate_gt_v2_fixed.json"))
    ap.add_argument("--conf-audit", type=float, default=0.45)
    ap.add_argument("--conf-gate", type=float, default=0.25)
    ap.add_argument("--pages", default="", help="comma list subset of audit pages (smoke; skips verdict)")
    ap.add_argument("--dump-boxes", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app_copy = Path(args.app_copy).resolve()
    assert (app_copy / "app" / "detector" / "kiuyha_detector.py").exists(), f"app copy missing: {app_copy}"
    os.environ.setdefault("MANGA_ORT_PROVIDER", "cpu")
    os.environ["MANGA_KIUYHA_AUX_MODEL"] = str(app_copy / "models" / "kiuyha-tuned-new5.onnx")
    sys.path.insert(0, str(app_copy))

    import cv2
    import numpy as np
    import onnxruntime as ort
    import app.parameters as params
    gates = check_arm_profile(args.arm, params)
    import app.detector.kiuyha_detector as kd
    ee = load_embedded_eval(app_copy)

    label = f"dm5-{args.arm}"
    det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf_audit)
    # Replay cached raw boxes inside detect() (numerically identical to the
    # ablation rig's --reuse-s0; content-hash key, same as the fixed harness).
    _orig_raw = det._raw_slice_boxes
    _cache = {}

    def _cached_raw(image, _orig=_orig_raw, _cache=_cache, _det=det):
        key = (image.shape, hashlib.blake2b(image.tobytes(), digest_size=16).digest())
        if key in _cache:
            boxes, low, medium = _cache[key]
            _det._low_cache.value = list(low)
            _det._medium_aux_cache.value = set(medium)
            return list(boxes)
        boxes = _orig(image)
        _cache[key] = (list(boxes),
                       list(getattr(_det._low_cache, "value", []) or []),
                       set(getattr(_det._medium_aux_cache, "value", set()) or set()))
        return boxes

    det._raw_slice_boxes = _cached_raw
    aux_on = getattr(det, "_aux_session", None) is not None
    print(f"[{label}] aux={aux_on} profile={params.KIUYHA_F2_PROFILE} gates_active="
          f"{[k for k, v in gates.items() if v]} allnms={params.KIUYHA_F2_ALLNMS}", flush=True)

    result = {
        "label": label, "arm": args.arm, "onnx": str(args.onnx), "onnx_md5": md5_of(args.onnx),
        "app_copy": str(app_copy),
        "ctd_md5": md5_of(app_copy / "models" / "ctd_seg.onnx"),
        "aux_model_md5": md5_of(app_copy / "models" / "kiuyha-tuned-new5.onnx"),
        "aux_on": aux_on,
        "f2_knobs": {k: getattr(params, f"KIUYHA_F2_{k}") for k in
                     ("PROFILE", "DEDUPE", "GL_TINY", "GL_PERIODIC", "AJ1", "AJ2", "REFINE",
                      "LARGETEXT", "LINEART", "JOIN", "TIGHTEN", "ALLNMS", "ALLNMS_IOU",
                      "ALLNMS_OVERLAP_SHARE")},
        "conf_audit": args.conf_audit, "conf_gate": args.conf_gate,
        "versions": {"python": sys.version.split()[0], "cv2": cv2.__version__,
                     "ort": ort.__version__, "numpy": np.__version__},
    }
    t_all = time.perf_counter()
    dump = open(args.dump_boxes, "w") if args.dump_boxes else None

    gt_pages = ee.load_audit_gt(args.pack)
    body_gt = json.loads(Path(args.body_gt).read_text())
    pages = sorted(gt_pages)
    if args.pages:
        want = [p.strip() for p in args.pages.split(",") if p.strip()]
        pages = [p for p in pages if p in want]
        assert pages, "no audit pages matched --pages"
    per_letters, per_body, rows = {}, {}, []
    for page in pages:
        img = cv2.imread(str(Path(args.pack) / "audit" / "pages" / f"{page}.webp"))
        assert img is not None, page
        t0 = time.perf_counter()
        s0 = [tuple(b) for b in det._raw_slice_boxes(img)]
        s4 = [(b.x1, b.y1, b.x2, b.y2, float(b.confidence)) for b in det.detect(img)]
        gts_l = gt_pages[page]
        gts_b = body_gts(body_gt[page])
        per_letters[page] = {"S0": ee.audit_stage_metrics(s0, gts_l),
                             "S4": ee.audit_stage_metrics(s4, gts_l)}
        per_body[page] = {"S0": ee.audit_stage_metrics(s0, gts_b),
                          "S4": ee.audit_stage_metrics(s4, gts_b)}
        secs = round(time.perf_counter() - t0, 1)
        rows.append({"page": page, "secs": secs,
                     "S0_matched": per_letters[page]["S0"]["matched"],
                     "S4_matched": per_letters[page]["S4"]["matched"]})
        if dump:
            dump.write(json.dumps({"page": page, "S0": s0, "S4": s4}) + "\n")
        print(f"  {page}: S0 {rows[-1]['S0_matched']} S4 {rows[-1]['S4_matched']} ({secs}s)", flush=True)
    result["letters"] = ee.combine_audit(per_letters)
    result["body"] = ee.combine_audit(per_body)
    result["per_page"] = rows
    for name in ("letters", "body"):
        a = result[name]
        print(f"[{label}] {name}: S0 {a['S0']['matched']}/{a['S0']['covered']} | "
              f"S4 {a['S4']['matched']}/{a['S4']['covered']} prec {a['S4']['precision']} "
              f"n_pred {a['S4']['n_pred']} dlg {a['S4']['by_type'].get('dialogue', {}).get('matched')}",
              flush=True)

    gate_det = kd.KiuyhaTextDetector(str(args.onnx), conf_threshold=args.conf_gate)
    instances_v1 = ee.load_gate_instances(args.pack)
    boxes_by_slice = {}
    for sl in sorted({g["slice"] for g in instances_v1}):
        img = cv2.imread(str(Path(args.pack) / "wudang" / "slices" / f"{sl}.png"))
        assert img is not None, sl
        boxes_by_slice[sl] = [tuple(b) for b in gate_det.detect_slice(img)]
        if dump:
            dump.write(json.dumps({"gate_slice": sl, "boxes": boxes_by_slice[sl]}) + "\n")
    result["gate_v1"] = ee.gate_metrics(boxes_by_slice, instances_v1)
    v2fixed = json.loads(Path(args.gate_v2fixed).read_text())
    result["gate_v2fixed"] = ee.gate_metrics(boxes_by_slice, v2fixed)
    print(f"[{label}] gate v1 {result['gate_v1']['gate_iou_pass']}/6 "
          f"v2-fixed {result['gate_v2fixed']['gate_iou_pass']}/6 "
          f"meanIoU {result['gate_v2fixed']['mean_iou']}", flush=True)
    if dump:
        dump.close()

    # ------------------------------------------------ equivalence verdict
    def stage_view(audit, stage):
        m = audit[stage]
        return {"matched": m["matched"], "covered": m["covered"], "precision": m["precision"],
                "n_pred": m["n_pred"],
                "dialogue": m["by_type"].get("dialogue", {}).get("matched"),
                "sfx": m["by_type"].get("sfx", {}).get("matched")}

    got = {
        "letters_S0": stage_view(result["letters"], "S0"),
        "letters_S4": stage_view(result["letters"], "S4"),
        "body_S0": stage_view(result["body"], "S0"),
        "body_S4": stage_view(result["body"], "S4"),
        "gate_v2fixed": {"gate_iou_pass": result["gate_v2fixed"]["gate_iou_pass"],
                         "mean_iou": result["gate_v2fixed"]["mean_iou"]},
    }
    checks = []
    if not args.pages:
        want = dict(S0_TARGETS)
        want.update(TARGETS[args.arm])
        for section, fields in want.items():
            for field, target in fields.items():
                actual = got[section][field]
                checks.append({"check": f"{section}.{field}", "target": target,
                               "actual": actual, "pass": actual == target})
    verdict = {
        "arm": args.arm, "smoke": bool(args.pages),
        "pass": all(c["pass"] for c in checks) if checks else None,
        "checks": checks, "got": got,
    }
    result["equivalence"] = verdict
    result["secs_total"] = round(time.perf_counter() - t_all, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"WROTE {args.out} ({result['secs_total']}s)", flush=True)
    if checks:
        for c in checks:
            print(f"  {'PASS' if c['pass'] else 'FAIL'} {c['check']}: target {c['target']} actual {c['actual']}",
                  flush=True)
        print(f"EQUIVALENCE {args.arm}: {'PASS' if verdict['pass'] else 'FAIL'}", flush=True)
        return 0 if verdict["pass"] else 1
    print("SMOKE run: equivalence verdict skipped (--pages subset)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
