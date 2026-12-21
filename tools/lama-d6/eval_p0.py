#!/usr/bin/env python3
"""LaMa-D6 probe eval: candidate(s) vs DM10G control on the P0 lock.

Paired design: every case is cleaned by the production app Inpainter
(force_lama, crop pad 48, DM10G model-side dilation radius 10 +
brightness guard ON) under the SAME CTD mask M1 -- the only difference
between arms is the LaMa ONNX weights. Control = winner
(lama-winner-a125-opset18.onnx, md5 7e43932e...) + DM10G = current
production. Candidates = lama-d6-s{seed} exports.

Cases: P0 lock glow (40) + screentone (22). Metrics per arm via the
oracle rig's arm_metrics on fixed eval mask E = M1 union M3 (oracle
file or declared silver-oracle): ghost_pct, fringe_pct, gv3 residual,
art_grad_ratio. Paired deltas cand-control per seed + seed-mean,
bootstrap 95% CI (2000x, seed 42), per-series breakdown.

Pre-registered gate (task Worker D):
  G1 glow ghost: seed-mean paired dGhost <= -0.5 points AND each
     seed's dGhost < 0.
  G2 screentone: |seed-mean d gv3_residual| <= 0.3.
  G3 no glow case with seed-mean dGhost > +5.
  Reading rule (P0 OPEN-1: ghost_pct saturates/inverts on ch124 flood
  backgrounds): KEEP additionally requires glow seed-mean
  d gv3_residual <= 0; a ghost_pct pass with gv3 regression is
  NOT-PROVEN -> KILL. Per-series numbers always reported; pooled
  never overrides a per-series contradiction without the gv3/eye
  evidence agreeing.
Verdict KEEP only if G1+G2+G3+reading rule all pass; else KILL
(DM10G remains the glow treatment).

Eye sheets (full-res crops): ORIG | control | cand... | residual,
for wudang 001_46/60/93 glow cases + best/worst seed-mean dGhost.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools" / "p0-oracle-mask"))
import oracle_mask_rig as omr  # noqa: E402

BOOT_N, BOOT_SEED = 2000, 42
GATE_GHOST = -0.5
GATE_SCREEN_GV3 = 0.3
GATE_WORST = 5.0


def log(*a):
    print(f"[eval-p0 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def boot(deltas):
    d = [x for x in deltas if x is not None]
    if not d:
        return None
    return omr.bootstrap_ci(d, n=BOOT_N, seed=BOOT_SEED)


def mean_ci(deltas):
    d = [x for x in deltas if x is not None]
    if not d:
        return {"n": 0, "mean": None, "ci95": None}
    ci = boot(d)
    return {"n": len(d), "mean": round(float(np.mean(d)), 3),
            "median": round(float(np.median(d)), 3),
            "ci95": [ci["ci_lo"], ci["ci_hi"]] if ci and ci["ci_lo"] is not None else None}


def make_inpainter_checked(path):
    inp = omr.make_lama_inpainter(str(path))
    inp.preload()
    loaded = str(getattr(inp, "lama_model_path", ""))
    assert Path(loaded).name == Path(path).name, (
        f"inpainter loaded {loaded}, expected {path}")
    log(f"inpainter ready: {loaded}")
    return inp


def draw_eye_multi(img, outs, labels, e_map, m1, m3, box, title):
    import cv2
    x1, y1, x2, y2 = box
    H, W = img.shape[:2]
    pad = 32
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
    panels = []
    orig = img[cy1:cy2, cx1:cx2].copy()
    for m, color in ((m1, (0, 255, 0)), (m3, (0, 0, 255))):
        mc = m[cy1:cy2, cx1:cx2].astype(np.uint8)
        cnts, _ = cv2.findContours(mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(orig, cnts, -1, color, 1)
    panels.append(("ORIG", orig))
    for lab, o in zip(labels, outs):
        panels.append((lab, o[cy1:cy2, cx1:cx2].copy()))
    e = np.clip(e_map[cy1:cy2, cx1:cx2] * 3.0, 0, 255).astype(np.uint8)
    panels.append(("RESID-ctl", cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)))
    h = max(p.shape[0] for _, p in panels)
    w = max(p.shape[1] for _, p in panels)
    sheet = np.zeros((h + 28, w * len(panels), 3), np.uint8)
    for i, (lab, p) in enumerate(panels):
        sheet[28:28 + p.shape[0], i * w:i * w + p.shape[1]] = p
        cv2.putText(sheet, lab, (i * w + 4, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)
    cv2.putText(sheet, title[:160], (4, h + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 0), 1)
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--control-onnx", required=True)
    ap.add_argument("--cand-onnx", action="append", required=True,
                    help="label=path, repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import cv2
    import onnxruntime as ort
    sys.path.insert(0, str(REPO))
    import importlib.util, types
    if importlib.util.find_spec("loguru") is None:
        stub = types.ModuleType("loguru")
        class _L:
            def __getattr__(self, _):
                return lambda *a, **k: None
        stub.logger = _L()
        sys.modules["loguru"] = stub
    if importlib.util.find_spec("fastapi") is None:
        _fa = types.ModuleType("fastapi")
        class _HTTPException(Exception):
            def __init__(self, status_code=500, detail=None, **k):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail
        _fa.HTTPException = _HTTPException
        sys.modules["fastapi"] = _fa
    from app.detector import ctd_mask as cm
    from app.detector.boxes import BubbleBox
    from app.inpaint import clustering as cl
    from app.inpaint import lama_inpainter as li
    assert li._dm10g_enabled(), "DM10G must be ON for the control definition"
    cl.INPAINT_CROP_PADDING = 48

    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eye").mkdir(exist_ok=True)

    cands = []
    for spec in args.cand_onnx:
        lab, p = spec.split("=", 1)
        cands.append((lab, p))
    arms = [("control", args.control_onnx)] + cands
    inpainters = {lab: make_inpainter_checked(p) for lab, p in arms}
    md5s = {lab: omr.md5_of(p) for lab, p in arms}
    log(f"arm md5s: {md5s}")
    assert md5s["control"] == omr.LAMA_MD5_EXPECTED, "control is not the winner ONNX"

    ctd_sessions, ctd_models_used = {}, {}

    def get_cm(series):
        if series in ctd_sessions:
            sess = ctd_sessions[series]
            if sess is None:
                return None
            cm._session = sess
            return cm
        cands_p = [data_root / "models" / f"ctd_{series}.onnx",
                   data_root / "models" / "ctd_wudang.onnx"]
        cands_p += sorted((data_root / "models").glob("ctd_*.onnx"))
        picked = next((c for c in cands_p if c.exists()), None)
        if picked is None:
            ctd_sessions[series] = None
            ctd_models_used[series] = None
            return None
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(picked), opts, providers=["CPUExecutionProvider"])
        ctd_sessions[series] = sess
        ctd_models_used[series] = str(picked)
        cm._session = sess
        return cm

    cases_all = omr.load_cases_file(args.cases)
    cases_dir = Path(args.cases).resolve().parent
    cases = [c for c in cases_all if str(c.get("stratum")) in ("glow", "screentone")]
    if args.max_cases:
        cases = cases[:args.max_cases]
    log(f"cases glow+screentone = {len(cases)} (of {len(cases_all)} locked)")

    rows, eye_jobs = [], []
    wall = {lab: 0.0 for lab, _ in arms}
    img_cache = {}
    for case in cases:
        cid = str(case.get("id"))
        stratum = str(case.get("stratum"))
        row = {"id": cid, "series": omr.series_of(case),
               "slice": Path(str(case.get("slice") or "")).name,
               "stratum": stratum, "error": ""}
        try:
            box = omr.parse_box(case["box"])
            img_p = omr.find_slice_image(case, data_root, cases_dir)
            if img_p is None:
                raise FileNotFoundError(f"slice not found: {case.get('slice')}")
            if str(img_p) not in img_cache:
                im = cv2.imread(str(img_p))
                if im is None:
                    raise FileNotFoundError(f"unreadable slice: {img_p}")
                img_cache[str(img_p)] = im
            img = img_cache[str(img_p)]
            H, W = img.shape[:2]
            box = (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))
            cm_mod = get_cm(omr.series_of(case))
            m1, m1_src = omr.build_m1(case, img, box, data_root, cases_dir, cm_mod)
            if m1 is None or m1.sum() < 50:
                raise ValueError(f"CTD mask missing/too small ({m1_src})")
            m3, oracle_src = omr.build_m3(case, img, m1, box, data_root, cases_dir, cm_mod)
            eval_bool = m1 | m3
            eval_u8 = (eval_bool.astype(np.uint8)) * 255
            m1_u8 = (m1.astype(np.uint8)) * 255
            outs, mets = {}, {}
            for lab, _p in arms:
                clean_a, t_a = omr.run_arm(inpainters[lab], img, m1, BubbleBox, lab)
                wall[lab] += t_a
                outs[lab] = clean_a
                mets[lab] = omr.arm_metrics(img, clean_a, eval_u8, eval_bool, m1_u8)
            row.update({"box": json.dumps(list(box)), "m1_source": m1_src,
                        "oracle_source": oracle_src, "mask_px": int(m1.sum()),
                        "eval_px": int(eval_bool.sum()),
                        "ink_px": mets["control"]["ink_px"]})
            for lab, _p in arms:
                row[f"ghost_{lab}"] = mets[lab]["ghost_pct"]
                row[f"fringe_{lab}"] = mets[lab]["fringe_pct"]
                row[f"resid_{lab}"] = mets[lab]["resid_mean"]
                row[f"gv3res_{lab}"] = mets[lab]["gv3_residual"]
                row[f"art_{lab}"] = mets[lab]["art_grad_ratio"]
            cand_labs = [lab for lab, _ in cands]
            for lab in cand_labs:
                row[f"d_ghost_{lab}"] = round(mets[lab]["ghost_pct"] - mets["control"]["ghost_pct"], 2)
                row[f"d_fringe_{lab}"] = round(mets[lab]["fringe_pct"] - mets["control"]["fringe_pct"], 2)
                gv_c, gv_0 = mets[lab]["gv3_residual"], mets["control"]["gv3_residual"]
                row[f"d_gv3res_{lab}"] = round(gv_c - gv_0, 3) if (gv_c is not None and gv_0 is not None) else None
                row[f"d_art_{lab}"] = round(mets[lab]["art_grad_ratio"] - mets["control"]["art_grad_ratio"], 3)
            row["d_ghost_mean"] = round(float(np.mean([row[f"d_ghost_{l}"] for l in cand_labs])), 2)
            gv_ds = [row[f"d_gv3res_{l}"] for l in cand_labs if row[f"d_gv3res_{l}"] is not None]
            row["d_gv3res_mean"] = round(float(np.mean(gv_ds)), 3) if gv_ds else None
            row["d_fringe_mean"] = round(float(np.mean([row[f"d_fringe_{l}"] for l in cand_labs])), 2)
            rows.append(row)
            e_ctl = omr.residual_map(img, outs["control"], eval_bool, None)
            eye_jobs.append((cid, img, outs, e_ctl, m1, m3, box, row))
            log(f"{cid} [{stratum}] ghost ctl={row['ghost_control']} "
                + " ".join(f"{l}={row[f'ghost_{l}']}(d{row[f'd_ghost_{l}']:+.2f})" for l in cand_labs)
                + f" dmean={row['d_ghost_mean']:+.2f} d_gv3={row['d_gv3res_mean']}")
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            log(f"{cid} ERROR {row['error']}")

    usable = [r for r in rows if not r["error"]]
    glow = [r for r in usable if r["stratum"] == "glow"]
    screen = [r for r in usable if r["stratum"] == "screentone"]
    cand_labs = [lab for lab, _ in cands]

    def block(rs):
        b = {"n": len(rs),
             "d_ghost_mean": mean_ci([r["d_ghost_mean"] for r in rs]),
             "d_gv3res_mean": mean_ci([r["d_gv3res_mean"] for r in rs]),
             "d_fringe_mean": mean_ci([r["d_fringe_mean"] for r in rs]),
             "ghost_control_mean": round(float(np.mean([r["ghost_control"] for r in rs])), 2) if rs else None}
        for lab in cand_labs:
            b[f"d_ghost_{lab}"] = mean_ci([r[f"d_ghost_{lab}"] for r in rs])
            b[f"d_gv3res_{lab}"] = mean_ci([r[f"d_gv3res_{lab}"] for r in rs])
        return b

    per_series = {}
    for s in sorted({r["series"] for r in glow}):
        per_series[s] = block([r for r in glow if r["series"] == s])
    worst = max(glow, key=lambda r: r["d_ghost_mean"]) if glow else None
    best = min(glow, key=lambda r: r["d_ghost_mean"]) if glow else None
    g_block, s_block = block(glow), block(screen)

    g1 = bool(g_block["d_ghost_mean"]["mean"] is not None
              and g_block["d_ghost_mean"]["mean"] <= GATE_GHOST
              and all(g_block[f"d_ghost_{l}"]["mean"] < 0 for l in cand_labs))
    g2 = bool(s_block["d_gv3res_mean"]["mean"] is not None
              and abs(s_block["d_gv3res_mean"]["mean"]) <= GATE_SCREEN_GV3)
    g3 = bool(worst is not None and worst["d_ghost_mean"] <= GATE_WORST)
    reading = bool(g_block["d_gv3res_mean"]["mean"] is not None
                   and g_block["d_gv3res_mean"]["mean"] <= 0)
    keep = bool(g1 and g2 and g3 and reading)
    verdict = "KEEP" if keep else "KILL"
    if args.smoke:
        verdict = "SMOKE_ONLY"

    summary = {
        "experiment": "LaMa-D6 glow probe vs DM10G control (P0 lock)",
        "smoke_only": bool(args.smoke),
        "arms_md5": md5s, "ctd_models": ctd_models_used,
        "counts": {"cases": len(rows), "usable": len(usable),
                   "glow": len(glow), "screentone": len(screen),
                   "errors": len(rows) - len(usable)},
        "wall_sec": {k: round(v, 1) for k, v in wall.items()},
        "glow": g_block, "screentone": s_block, "glow_per_series": per_series,
        "worst_glow_case": ({"id": worst["id"], "d_ghost_mean": worst["d_ghost_mean"]}
                            if worst else None),
        "best_glow_case": ({"id": best["id"], "d_ghost_mean": best["d_ghost_mean"]}
                           if best else None),
        "gate": {"G1_glow_ghost_le_-0.5_and_each_seed_neg": g1,
                 "G2_screentone_abs_dgv3_le_0.3": g2,
                 "G3_no_glow_case_gt_+5": g3,
                 "reading_glow_dgv3_le_0": reading},
        "verdict": verdict,
        "method": "same CTD mask M1 per case; app Inpainter force_lama crop48 DM10G on; "
                  "metrics on E=M1|M3 via oracle-rig arm_metrics; paired bootstrap 2000x seed42",
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    keys = sorted({k for r in rows for k in r})
    with open(out / "per_case.csv", "w", newline="") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=keys)
        wcsv.writeheader()
        wcsv.writerows(rows)

    # eye sheets: 001_46/60/93 + best/worst
    want = []
    for cid, img, outs, e_ctl, m1, m3, box, row in eye_jobs:
        if any(t in cid for t in ("001_46", "001_60", "001_93")):
            want.append((cid, img, outs, e_ctl, m1, m3, box, row))
    for pick in (best, worst):
        if pick:
            want += [j for j in eye_jobs if j[0] == pick["id"] and j not in want]
    for cid, img, outs, e_ctl, m1, m3, box, row in want:
        title = (f"{cid} ghost ctl={row['ghost_control']} dmean={row['d_ghost_mean']:+.2f} "
                 f"d_gv3={row['d_gv3res_mean']} oracle={row['oracle_source']}")
        sheet = draw_eye_multi(img, [outs[l] for l, _ in arms],
                               [l for l, _ in arms], e_ctl, m1, m3, box, title)
        cv2.imwrite(str(out / "eye" / f"{cid}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    log(f"eye sheets: {len(want)}")

    def fmt(b):
        if not b or b["mean"] is None:
            return "n/a"
        return f"{b['mean']:+.3f} CI[{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}] n={b['n']}"

    md = [f"# LaMa-D6 probe eval — verdict: {verdict}", "",
          f"Glow (n={len(glow)}): dGhost seed-mean {fmt(g_block['d_ghost_mean'])}; "
          f"dGv3 {fmt(g_block['d_gv3res_mean'])}; dFringe {fmt(g_block['d_fringe_mean'])}; "
          f"control ghost mean {g_block['ghost_control_mean']}", ""]
    for lab in cand_labs:
        md.append(f"- {lab}: dGhost {fmt(g_block[f'd_ghost_{lab}'])}; "
                  f"dGv3 {fmt(g_block[f'd_gv3res_{lab}'])}")
    md += ["", "Per-series glow:"]
    for s, b in per_series.items():
        md.append(f"- {s}: dGhost {fmt(b['d_ghost_mean'])}; dGv3 {fmt(b['d_gv3res_mean'])}")
    md += ["", f"Screentone (n={len(screen)}): dGv3 {fmt(s_block['d_gv3res_mean'])}; "
           f"dGhost {fmt(s_block['d_ghost_mean'])}", "",
           f"Worst glow case: {summary['worst_glow_case']}; best: {summary['best_glow_case']}", "",
           f"Gate: {json.dumps(summary['gate'])}", "",
           "KEEP requires G1+G2+G3+reading rule. KILL = DM10G remains the glow treatment."]
    (out / "SUMMARY.md").write_text("\n".join(md) + "\n")
    log(f"VERDICT {verdict} gate={summary['gate']}")
    log(f"glow dGhost {fmt(g_block['d_ghost_mean'])} screentone dGv3 {fmt(s_block['d_gv3res_mean'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
