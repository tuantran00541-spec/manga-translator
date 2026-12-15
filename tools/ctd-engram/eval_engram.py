"""CTD Engram embedded eval — paired multi-candidate gate.

Runs in the SAME workflow as the train (user rule 2026-12-13). Arms,
paired in-run (same app code, same 604 boxes, same frozen ink proxy):

  champ_old / champ_a1   champion phe_hn06v2_s0, old / A1 decode
                         (champ_a1 = the spec baseline)
  mem_raw / mem_a1       Engram memory candidate, model-only / A1
  nomem_raw / nomem_a1   ABLATION twin (same weights, gate=0 baked)
  ctl_raw / ctl_a1       equal-parameter conv control
  aug_raw / aug_a1       glow-augmentation + boundary-loss baseline

Any candidate may be omitted (single-arm train runs eval champ +
that candidate; the eval-all run passes all four for the verdict).

Gate: the distill hard-gate set (eval_distill.build_gates) applied
to each candidate's raw arm, PLUS the advisor kill criterion:
  glow IoU (raw GT glow crops, pooled) mem_raw - ctl_raw >= 0.02
else the memory direction is KILLED (gain is capacity, not memory).
Memory contribution = mem vs nomem paired deltas (ablation must
fall back toward the no-memory arms if the table truly helps).

Thresholds: swept per candidate on raw held-out22 + val glow only
(eval_distill.sweep_threshold), frozen before chapter gates.

Helpers (box metrics, gates, app adapter, seeds, sheets primitives)
are imported from tools/ctd-distill/eval_distill.py so the gate
definitions stay byte-identical to the distill verdict.

Usage: eval_engram.py --memory mem.onnx [--nomem nomem.onnx]
  [--convctl ctl.onnx] [--glowaug aug.onnx] --candidate-name eg1
  --pkg ctd-eval-pkg --dataset-dir dataset-v4 --out-dir eval_engram
  [--champion ...] [--v3-proxy ...] [--app-dir .] [--smoke]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ctd-distill"))
import eval_distill as ed  # noqa: E402

CAND_TAGS = ("mem", "nomem", "ctl", "aug")
TEACHER = "champ_a1"


def crop_iou(pred, mask):
    inter = int((pred & mask).sum())
    union = int((pred | mask).sum())
    return (inter / union if union else 1.0), inter, union


def retention_metrics_generic(records, r29_rows, arms):
    """eval_distill.retention_metrics with generic arm names (the
    original hardcodes student_raw keys)."""
    out = {}
    n29 = len(r29_rows)
    for arm in arms:
        out[f"r29_{arm}"] = sum(1 for r in r29_rows
                                if r.get(f"{arm}_covered"))
    out["r29_n"] = n29
    rb = [r for r in records if int(r.get("champ_a1_rescued", 0)) == 1]
    out["rb_n"] = len(rb)
    for arm in arms:
        out[f"rb_{arm}"] = sum(
            1 for r in rb
            if ed.cov_class(r[f"{arm}_seed"], r["box_area"]) == "covered")
    gain = [r for r in records
            if ed.cov_class(r["champ_a1_seed"], r["box_area"]) == "covered"
            and ed.cov_class(r["champ_old_seed"], r["box_area"]) != "covered"]
    out["a1_gain_n"] = len(gain)
    for arm in arms:
        out[f"a1_gain_{arm}"] = sum(
            1 for r in gain
            if ed.cov_class(r[f"{arm}_seed"], r["box_area"]) == "covered")
        out[f"r29_lost_{arm}"] = [
            f"{r['chapter']}/{r['unit']}#{r['box']}" for r in r29_rows
            if not r.get(f"{arm}_covered")]
        out[f"rb_lost_{arm}"] = [
            r["i"] for r in rb
            if ed.cov_class(r[f"{arm}_seed"], r["box_area"]) != "covered"]
    return out


def build_gates_generic(arm, box, raw, base_box, champ_old_box, ret,
                        g60, strata, strata_ref):
    """eval_distill.build_gates with generic arm names: raw candidate
    arms get seed0 bar1 (<=1), a1 arms bar2 (<=2). Gate definitions
    otherwise identical to the distill verdict."""
    GATE = ed.GATE

    def g(name, val, bar, ok, note=""):
        return {"gate": name, "value": val, "bar": bar,
                "pass": bool(ok) if ok is not None else None, "note": note}
    sfx_agg = raw.get("sfx_cov")
    frac221 = box.get("sfx_frac03_n221")
    frac218 = box.get("sfx_frac_recall03")
    p10p = box.get("sfx_p10_proxy")
    seed0_bar = (GATE["seed0_text_max_bar1"] if arm.endswith("_raw")
                 else GATE["seed0_text_max_bar2"])
    rb_rate = (ret[f"rb_{arm}"] / ret["rb_n"]) if ret.get("rb_n") else None
    gates = [
        g("lost_dialogue==0", box["lost_dialogue"], 0,
          box["lost_dialogue"] == 0,
          f"of {box['n_dialogue']} dialogue boxes; "
          f"partial={box['dialogue_partial']}"),
        g("dialogue_partial<=champ_a1", box["dialogue_partial"],
          base_box["dialogue_partial"],
          box["dialogue_partial"] <= base_box["dialogue_partial"],
          f"partial list={box['dialogue_partial_list']}"),
        g("sfx_frac03_n221>=0.95",
          round(frac221, 4) if frac221 is not None else None, 0.95,
          frac221 is not None and frac221 >= GATE["sfx_frac03_n221_min"],
          f"{box.get('sfx_n_ge03')}/{box.get('n_sfx')} boxes recall>=0.3, "
          f"blind={box.get('sfx_proxy_blind')} counted FAIL; "
          f"n218={round(frac218, 4) if frac218 is not None else None}; "
          f"box coverage={box['sfx_covered']}/{box['n_sfx']}"),
        g("sfx_agg_raw>=0.40", round(sfx_agg, 4) if sfx_agg is not None
          else None, 0.40,
          sfx_agg is not None and sfx_agg >= GATE["sfx_agg_raw_min"],
          f"px-weighted GT, {raw.get('sfx_n')} crops; target "
          f"{GATE['sfx_agg_raw_target']}; chapter proxy agg="
          f"{box.get('sfx_agg_proxy')}"),
        g("sfx_p10_proxy>=0.25",
          round(p10p, 4) if p10p is not None else None, 0.25,
          p10p is not None and p10p >= GATE["sfx_p10_min"],
          f"P10 per-box recall_proxy n={box.get('sfx_proxy_n')}; "
          f"raw GT P10={raw.get('sfx_p10_raw')} "
          f"(>=0.25 required for clean WIN)"),
        g("swelling<=80", box["swelling_boxes"], 80,
          box["swelling_boxes"] <= GATE["swelling_max"],
          "worker-b def, frozen ink proxy champ|v3>0.5; paired in-run "
          "champ_old/champ_a1 are the comparison, not published 114/58"),
        g(f"seed0_text_chapters<={seed0_bar}", box["chapters_seed0_text"],
          seed0_bar,
          box["chapters_seed0_text"] <= seed0_bar,
          f"of {box['chapters_n_text']} text boxes; bar1=champ_old paired "
          f"({champ_old_box['chapters_seed0_text']}), bar2=champ_a1 "
          f"({base_box['chapters_seed0_text']}); "
          f"list={box['chapters_seed0_text_list']}"),
        g("ch124_seed0_text<=1", box["ch124_seed0_text"],
          GATE["ch124_seed0_text_max"],
          box["ch124_seed0_text"] <= GATE["ch124_seed0_text_max"],
          f"text-only of {box['ch124_n_text']}; all-box="
          f"{box['ch124_seed0_all']}/180 reported (art-empty is correct); "
          f"list={box['ch124_seed0_text_list']}"),
        g("glow_raw>=0.05",
          round(raw["glow_cov"], 4) if raw.get("glow_cov") is not None
          else None, 0.05,
          raw.get("glow_cov") is not None
          and raw["glow_cov"] >= GATE["glow_raw_min"],
          f"px-weighted, {raw.get('glow_n')} GT crops"),
        g("fp_raw<=0.05",
          round(raw["FP"], 4) if raw.get("FP") is not None else None, 0.05,
          raw.get("FP") is not None and raw["FP"] <= GATE["fp_raw_max"],
          "px-weighted over 22 real crops"),
        g("retention_R29>=28/29", ret.get(f"r29_{arm}"),
          GATE["retention_r29_min"],
          ret.get(f"r29_{arm}") is not None
          and ret[f"r29_{arm}"] >= GATE["retention_r29_min"],
          f"T2-13 rescue-recovered boxes covered with rescue OFF "
          f"(fixed-box surrogate); lost={ret.get(f'r29_lost_{arm}')}"),
        g("retention_Rb>=0.97",
          round(rb_rate, 4) if rb_rate is not None else None,
          GATE["retention_rb_min"],
          rb_rate is not None and rb_rate >= GATE["retention_rb_min"],
          f"champ_a1 rescue-Rb boxes n={ret.get('rb_n')}; "
          f"lost={ret.get(f'rb_lost_{arm}')}"),
        g("gate60_lines>=25/26", g60[arm]["covered"],
          GATE["gate60_lines_min"],
          g60[arm]["covered"] >= GATE["gate60_lines_min"],
          f"Wudang GT lines (fixed-box surrogate; app-stage decides); "
          f"gate6={g60[arm]['gate6']}/6; lost={g60[arm]['lost']}"),
    ]
    for name, sm in strata.items():
        ref = strata_ref[name]
        m = sm[arm]
        if m["n"] == 0:
            gates.append(g(f"tail_{name}_drop<=0.02", None,
                           GATE["tail_drop_max"], None,
                           "stratum empty in this run (smoke?) — "
                           "NOT EVALUATED; a full run must have n>0"))
            continue
        drop_cov = (ref["covered_rate"] - m["covered_rate"]
                    if ref["covered_rate"] is not None
                    and m["covered_rate"] is not None else None)
        drop_agg = (ref["proxy_agg"] - m["proxy_agg"]
                    if ref["proxy_agg"] is not None
                    and m["proxy_agg"] is not None else None)
        cov_allow = max(GATE["tail_drop_max"], 1.0 / m["n"])
        ok = (drop_cov is not None and drop_cov <= cov_allow + 1e-9
              and drop_agg is not None
              and drop_agg <= GATE["tail_drop_max"] + 1e-9)
        gates.append(g(
            f"tail_{name}_drop<=0.02",
            round(max(drop_cov or 0, drop_agg or 0), 4)
            if drop_cov is not None else None,
            GATE["tail_drop_max"], ok,
            f"n={m['n']}; covered {m['covered_rate']} vs ref "
            f"{ref['covered_rate']} (drop {drop_cov}, allow {cov_allow}); "
            f"proxy_agg {m['proxy_agg']} vs ref {ref['proxy_agg']} "
            f"(drop {drop_agg}, allow {GATE['tail_drop_max']}); "
            f"seed0={m['seed0']}"))
    return gates


def glow_iou_pooled(rows):
    """Pooled IoU over glow crops from raw_per_crop rows of one arm."""
    sel = [r for r in rows if r["type"] in ("glow", "glow_real")]
    inter = sum(r["inter"] for r in sel)
    union = sum(r["union"] for r in sel)
    mean_iou = float(np.mean([r["iou"] for r in sel])) if sel else None
    return {"pooled": inter / union if union else None,
            "mean_crop": mean_iou, "n": len(sel)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default="")
    ap.add_argument("--nomem", default="")
    ap.add_argument("--convctl", default="")
    ap.add_argument("--glowaug", default="")
    ap.add_argument("--candidate-name", default="engram")
    ap.add_argument("--champion", default="")
    ap.add_argument("--v3-proxy", default="")
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--dataset-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--app-dir", default=".")
    ap.add_argument("--labels", default="")
    ap.add_argument("--rescue29", default="")
    ap.add_argument("--gt-lines", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--equiv-check", type=int, default=24)
    args = ap.parse_args()

    cand_paths = {}
    for tag, p in (("mem", args.memory), ("nomem", args.nomem),
                   ("ctl", args.convctl), ("aug", args.glowaug)):
        if p:
            cand_paths[tag] = Path(p)
    assert cand_paths, "at least one candidate ONNX is required"
    tags = [t for t in CAND_TAGS if t in cand_paths]
    ARMS = ["champ_old", "champ_a1"] + \
        [f"{t}_{s}" for t in tags for s in ("raw", "a1")]
    ed.ARMS = tuple(ARMS)  # helpers loop the module-level ARMS

    pkg, out = Path(args.pkg), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    (out / "sheets").mkdir(exist_ok=True)
    manifest = json.loads((pkg / "manifest.json").read_text())
    champ_path = Path(args.champion) if args.champion else \
        pkg / manifest["champion"]["file"]
    champ_md5 = ed.md5_of(champ_path)
    assert champ_md5 == manifest["champion"]["md5"], "champion md5 mismatch"
    cand_md5 = {t: ed.md5_of(p) for t, p in cand_paths.items()}

    labels_path = Path(args.labels) if args.labels else HERE / "boxes_labeled.csv"
    labels = ed.load_labels(labels_path)
    rescue29_path = Path(args.rescue29) if args.rescue29 else HERE / "rescue29.json"
    rescue29 = json.loads(rescue29_path.read_text())["boxes"] \
        if rescue29_path.exists() else []
    if not rescue29:
        print("WARNING: rescue29 missing — R29 gate fails closed", flush=True)
    gt_lines = []
    gt_candidates = [Path(args.gt_lines)] if args.gt_lines else []
    if os.environ.get("CTD_ABLATION_ASSETS"):
        gt_candidates.append(Path(os.environ["CTD_ABLATION_ASSETS"])
                             / "wudang_instances.json")
    gt_candidates.append(HERE / "wudang_instances.json")
    for c in gt_candidates:
        if c.exists():
            gt_lines = json.loads(c.read_text())
            break
    if not gt_lines:
        print("WARNING: wudang_instances.json not found — gate60 fails closed",
              flush=True)

    champ_sess, _ = ed.make_session(champ_path)
    cand_sess = {}
    for t, p in cand_paths.items():
        sess, nch = ed.make_session(p)
        assert nch == 1, f"candidate {t} must be 1ch, got {nch}"
        cand_sess[t] = sess
        print(f"candidate {t}: {p} md5={cand_md5[t]}", flush=True)
    print(f"champion phe_hn06v2_s0 md5={champ_md5}", flush=True)

    samples = manifest["raw"]["samples"]
    ch_jobs = manifest["chapters"]["jobs"]
    x_jobs = manifest["ch124"]["jobs"]
    if args.smoke:
        ch_jobs = ed.select_smoke(ch_jobs, 16)
        x_jobs = ed.select_smoke(x_jobs, 8)

    # ---- stage 1: raw + val probs
    raw_data = []
    for e in samples:
        img = cv2.imread(str(pkg / e["crop"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(pkg / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        assert img is not None and mask.shape == img.shape[:2], e["id"]
        d = {"e": e, "img": img, "mask": mask, "grad": ed.grad_map(img),
             "champ": ed.raw_prob(champ_sess, img)}
        for t in tags:
            d[t] = ed.raw_prob(cand_sess[t], img)
        raw_data.append(d)
        print(f"raw probs {e['id']}", flush=True)

    val_data = []
    if args.dataset_dir:
        ds = Path(args.dataset_dir)
        entries = json.loads((ds / "dataset.json").read_text())["entries"]
        val_entries = [e for e in entries if e.get("split") == "val"]
        if args.smoke:
            by_type = {}
            for e in val_entries:
                by_type.setdefault(e["type"], []).append(e)
            val_entries = [e for es in by_type.values() for e in es[:8]]
        for e in val_entries:
            img = cv2.imread(str(ds / e["crop"]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(ds / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
            assert img is not None and mask.shape == img.shape[:2], e["id"]
            d = {"e": e, "img": img, "mask": mask, "grad": ed.grad_map(img),
                 "champ": ed.raw_prob(champ_sess, img)}
            for t in tags:
                d[t] = ed.raw_prob(cand_sess[t], img)
            val_data.append(d)
        print(f"val probs: {len(val_data)} entries", flush=True)

    champ_ref = {"raw_dia": None, "val_glow_neg_fp": None}
    _rows = []
    for d in raw_data:
        cov, fp = ed.crop_cov_fp(d["champ"] > ed.HEADLINE_THR, d["mask"])
        _rows.append({"type": d["e"]["type"], "subset": d["e"]["subset"],
                      "mask_px": int(d["mask"].sum()),
                      "crop_px": int(d["mask"].size), "cov": cov, "fp": fp})
    champ_ref["raw_dia"] = ed.raw_metrics(_rows)["dialogue_cov"]
    if val_data:
        _rows = []
        for v in val_data:
            cov, fp = ed.crop_cov_fp(v["champ"] > ed.HEADLINE_THR, v["mask"])
            _rows.append({"type": v["e"]["type"], "group": v["e"].get("group"),
                          "mask_px": int(v["mask"].sum()),
                          "crop_px": int(v["mask"].size), "cov": cov, "fp": fp})
        champ_ref["val_glow_neg_fp"] = ed.val_metrics(_rows)["glow_neg"]["FP"]

    # ---- stage 2: per-candidate threshold sweep (raw22 + val glow)
    thr, sweeps = {}, {}
    for t in tags:
        raw_vp = [{"type": d["e"]["type"], "subset": d["e"]["subset"],
                   "mask": d["mask"], "p": d[t],
                   "mask_px": int(d["mask"].sum()),
                   "crop_px": int(d["mask"].size)} for d in raw_data]
        val_glow_vp = [{"type": v["e"]["type"], "group": v["e"].get("group"),
                        "mask": v["mask"], "p": v[t],
                        "mask_px": int(v["mask"].sum()),
                        "crop_px": int(v["mask"].size)}
                       for v in val_data
                       if v["e"]["type"] in ("glow", "glow_real", "glow_neg")]
        t_thr, srows, sfeas, frontier = ed.sweep_threshold(
            raw_vp, val_glow_vp, champ_ref)
        thr[t] = t_thr
        sweeps[t] = {"rows": srows, "feasible": sfeas, "frontier": frontier}
        print(f"candidate {t}: frozen thr={t_thr} feasible={sfeas} "
              f"frontier={frontier}", flush=True)
        with open(out / f"threshold_sweep_{t}.csv", "w", newline="") as f:
            if srows:
                w = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
                w.writeheader(); w.writerows(srows)

    # ---- stage 3: raw + val decode per arm
    def arm_pred(arm, d):
        if arm == "champ_old":
            return d["champ"] > ed.HEADLINE_THR
        if arm == "champ_a1":
            return ed.decode_a1_raw(d["champ"], d["grad"])
        tag, kind = arm.rsplit("_", 1)
        if kind == "raw":
            return d[tag] > thr[tag]
        return ed.decode_a1_raw(d[tag], d["grad"])

    raw_per_arm, raw_rows_out = {}, []
    for arm in ARMS:
        crops = []
        for d in raw_data:
            pred = arm_pred(arm, d)
            cov, fp = ed.crop_cov_fp(pred, d["mask"])
            iou, inter, union = crop_iou(pred, d["mask"])
            rec = {"arm": arm, "id": d["e"]["id"], "type": d["e"]["type"],
                   "subset": d["e"]["subset"],
                   "mask_px": int(d["mask"].sum()),
                   "crop_px": int(d["mask"].size), "cov": cov, "fp": fp,
                   "iou": iou, "inter": inter, "union": union}
            crops.append(rec)
            raw_rows_out.append(rec)
        raw_per_arm[arm] = ed.raw_metrics(crops)
        raw_per_arm[arm]["glow_iou"] = glow_iou_pooled(crops)
    with open(out / "raw_per_crop.csv", "w", newline="") as f:
        keys = sorted({k for r in raw_rows_out for k in r})
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows(raw_rows_out)

    val_per_arm, val_rows_out = {}, []
    for arm in ARMS:
        crops = []
        for v in val_data:
            pred = arm_pred(arm, v)
            cov, fp = ed.crop_cov_fp(pred, v["mask"])
            iou, inter, union = crop_iou(pred, v["mask"])
            rec = {"arm": arm, "id": v["e"]["id"], "type": v["e"]["type"],
                   "group": v["e"].get("group"),
                   "mask_px": int(v["mask"].sum()),
                   "crop_px": int(v["mask"].size), "cov": cov, "fp": fp,
                   "iou": iou, "inter": inter, "union": union}
            crops.append(rec)
            val_rows_out.append(rec)
        val_per_arm[arm] = ed.val_metrics(crops) if crops else None
    with open(out / "val_per_crop.csv", "w", newline="") as f:
        if val_rows_out:
            w = csv.DictWriter(f, fieldnames=list(val_rows_out[0].keys()))
            w.writeheader(); w.writerows(val_rows_out)
    p10_raw = {arm: raw_per_arm[arm]["sfx_p10_raw"] for arm in ARMS}

    # ---- stage 4: chapter gate (adapter + replica)
    adapter = ed.AppAdapter(Path(args.app_dir), champ_path)
    cm = adapter.cm
    boxes = []
    box_by_i = {}
    for gate, jobs in (("chapters", ch_jobs), ("ch124", x_jobs)):
        for job in jobs:
            for b in job["boxes"]:
                boxes.append((gate, job, b))
    v3_path = Path(args.v3_proxy) if args.v3_proxy else None
    proxy_mode = "frozen_champ_v3" if v3_path else "fallback_champ_mem"
    proxy_check = {"n": 0, "exact": 0, "max_diff": 0, "mode": proxy_mode}
    print(f"ink proxy mode: {proxy_mode}", flush=True)
    records, sheet_store = [], {}
    equiv = {"checked": 0, "max_seed_diff": 0, "max_grown_diff": 0}
    img_cache = {}
    t0 = time.time()
    for bi, (gate, job, b) in enumerate(boxes):
        chapter = job.get("chapter", "ch124")
        key = (gate, chapter, job["slice"], int(b["box_idx"]))
        lab = labels.get(key)
        assert lab is not None, f"no label for box {key}"
        if job["img"] not in img_cache:
            img_cache.clear()
            img_cache[job["img"]] = cv2.imread(str(pkg / job["img"]))
        img = img_cache[job["img"]]
        assert img is not None, job["img"]
        box = (b["x1"], b["y1"], b["x2"], b["y2"])
        box_by_i[lab["i"]] = list(box)
        ctx = ed.BoxCtx(adapter, img, box)

        cache_path = out / "cache" / f"box_{lab['i']:04d}.npz"
        probs = {}
        if args.reuse_cache and cache_path.exists():
            z = np.load(cache_path)
            probs = {k: z[k].astype(np.float32) / 65535.0 for k in z.files}
        need = ["champ30", "champ35"] + \
            [f"{t}{s}" for t in tags for s in ("30", "35", "_thr")]
        if not probs or any(k not in probs for k in need):
            adapter.set_champion()
            br, d = adapter.components(ctx.crop)
            probs["champ30"] = adapter.merged(br, d, ed.HEADLINE_THR)
            probs["champ35"] = adapter.merged(br, d, ed.A1_THR)
            if v3_path is not None:
                adapter.set_model(v3_path)
                br, d = adapter.components(ctx.crop)
                probs["v3_30"] = adapter.merged(br, d, ed.HEADLINE_THR)
            for t in tags:
                adapter.set_model(cand_paths[t])
                br, d = adapter.components(ctx.crop)
                probs[f"{t}30"] = adapter.merged(br, d, ed.HEADLINE_THR)
                probs[f"{t}_thr"] = adapter.merged(br, d, thr[t])
                probs[f"{t}35"] = adapter.merged(br, d, ed.A1_THR)
            np.savez_compressed(
                cache_path,
                **{k: (np.clip(v, 0, 1) * 65535).astype(np.uint16)
                   for k, v in probs.items()})

        if "v3_30" in probs:
            ink = (probs["champ30"] > 0.5) | (probs["v3_30"] > 0.5)
        else:
            fb = "mem30" if "mem30" in probs else f"{tags[0]}30"
            ink = (probs["champ30"] > 0.5) | (probs[fb] > 0.5)
        ink_champ_only = probs["champ30"] > 0.5
        proxy_check["n"] += 1
        if int(ink.sum()) == lab["ink_proxy_px"]:
            proxy_check["exact"] += 1
        proxy_check["max_diff"] = max(
            proxy_check["max_diff"], abs(int(ink.sum()) - lab["ink_proxy_px"]))
        dil = cv2.dilate(ink.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        dil_c = cv2.dilate(ink_champ_only.astype(np.uint8),
                           np.ones((11, 11), np.uint8)) > 0

        rec = {"i": lab["i"], "gate": gate, "chapter": chapter,
               "slice": job["slice"], "box_idx": int(b["box_idx"]),
               "box_area": lab["box_area"], "label": lab["label"],
               "subclass": lab["subclass"],
               "ink_proxy_px": int(ink.sum()),
               "ink_champ_px": int(ink_champ_only.sum())}
        seeds, growns = {}, {}
        seed, p, pure = ed.final_seed_raw(adapter, ctx, probs["champ30"],
                                          ed.HEADLINE_THR)
        seeds["champ_old"] = seed
        growns["champ_old"] = ed.grown_from_seed(adapter, ctx, img, seed, p)
        rec["champ_old_rescued"], rec["champ_old_suppressed"] = 0, 0
        rec["champ_old_pure_seed"] = pure
        seed, p, rf, sn = ed.final_seed_a1(adapter, ctx, probs["champ35"],
                                           ed.A1_THR, ed.A1_T, ed.RESCUE_RB,
                                           ed.SUPP_S3)
        seeds["champ_a1"] = seed
        growns["champ_a1"] = ed.grown_from_seed(adapter, ctx, img, seed, p)
        rec["champ_a1_rescued"], rec["champ_a1_suppressed"] = int(rf), sn
        rec["champ_a1_pure_seed"] = int((probs["champ35"] > ed.A1_THR).sum())
        for t in tags:
            seed, p, pure = ed.final_seed_raw(adapter, ctx, probs[f"{t}_thr"],
                                              thr[t])
            seeds[f"{t}_raw"] = seed
            growns[f"{t}_raw"] = ed.grown_from_seed(adapter, ctx, img, seed, p)
            rec[f"{t}_raw_rescued"], rec[f"{t}_raw_suppressed"] = 0, 0
            rec[f"{t}_raw_pure_seed"] = pure
            seed, p, rf, sn = ed.final_seed_a1(adapter, ctx, probs[f"{t}35"],
                                               ed.A1_THR, ed.A1_T, ed.RESCUE_RB,
                                               ed.SUPP_S3)
            seeds[f"{t}_a1"] = seed
            growns[f"{t}_a1"] = ed.grown_from_seed(adapter, ctx, img, seed, p)
            rec[f"{t}_a1_rescued"], rec[f"{t}_a1_suppressed"] = int(rf), sn
            rec[f"{t}_a1_pure_seed"] = int((probs[f"{t}35"] > ed.A1_THR).sum())

        for arm in ARMS:
            g = growns[arm]
            rec[f"{arm}_seed"] = int(seeds[arm].sum())
            rec[f"{arm}_grown"] = int(g.sum())
            rec[f"{arm}_ghost_px"] = int((ink & ~g).sum())
            rec[f"{arm}_ink_hit_px"] = int((ink & g).sum())
            rec[f"{arm}_seed_hit_px"] = int((ink & seeds[arm]).sum())
            rec[f"{arm}_swell_px"] = int((g & ~dil).sum())
            rec[f"{arm}_swell_champonly_px"] = int((g & ~dil_c).sum())
        records.append(rec)
        sheet_store[lab["i"]] = {"crop": ctx.crop, "ink": ink,
                                 "seeds": seeds, "growns": growns}

        if equiv["checked"] < args.equiv_check:
            adapter.set_champion()
            _r, grown_lm, seed_lm = cm.letter_mask(img, box, with_letters=True)
            equiv["checked"] += 1
            equiv["max_seed_diff"] = max(
                equiv["max_seed_diff"],
                abs(int(seed_lm.sum()) - rec["champ_old_seed"]))
            equiv["max_grown_diff"] = max(
                equiv["max_grown_diff"],
                abs(int(grown_lm.sum()) - rec["champ_old_grown"]))
        if bi % 100 == 0:
            print(f"chapter boxes {bi}/{len(boxes)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"chapter done: {len(records)} boxes, equiv={equiv}, "
          f"proxy_check={proxy_check}", flush=True)
    with open(out / "per_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader(); w.writerows(records)

    # ---- stage 4b: R29 retention surrogate
    unit_img = {}
    for jobs in (manifest["chapters"]["jobs"], manifest["ch124"]["jobs"]):
        for job in jobs:
            unit_img[(job.get("chapter", "ch124"),
                      Path(job["slice"]).stem)] = job["img"]
    r29_rows = []
    for rb in rescue29:
        img_rel = unit_img.get((rb["chapter"], rb["unit"]))
        row = {"chapter": rb["chapter"], "unit": rb["unit"],
               "box": rb["box"], "mask_source": rb.get("mask_source"),
               "img_found": bool(img_rel)}
        if img_rel:
            img = cv2.imread(str(pkg / img_rel))
            box = tuple(rb["box"])
            ctx = ed.BoxCtx(adapter, img, box)
            area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
            adapter.set_champion()
            br, d = adapter.components(ctx.crop)
            p35 = adapter.merged(br, d, ed.A1_THR)
            seed, _p, rf, _sn = ed.final_seed_a1(adapter, ctx, p35, ed.A1_THR,
                                                 ed.A1_T, ed.RESCUE_RB, ed.SUPP_S3)
            row["champ_a1_seed"] = int(seed.sum())
            row["champ_a1_covered"] = ed.cov_class(int(seed.sum()), area) == "covered"
            row["champ_a1_rescued_flag"] = int(rf)
            p30 = adapter.merged(br, d, ed.HEADLINE_THR)
            seed, _p, _pure = ed.final_seed_raw(adapter, ctx, p30, ed.HEADLINE_THR)
            row["champ_old_seed"] = int(seed.sum())
            row["champ_old_covered"] = ed.cov_class(int(seed.sum()), area) == "covered"
            for t in tags:
                adapter.set_model(cand_paths[t])
                br, d = adapter.components(ctx.crop)
                pthr = adapter.merged(br, d, thr[t])
                seed, _p, pure = ed.final_seed_raw(adapter, ctx, pthr, thr[t])
                row[f"{t}_raw_seed"] = int(seed.sum())
                row[f"{t}_raw_pure_seed"] = pure
                row[f"{t}_raw_covered"] = ed.cov_class(int(seed.sum()), area) == "covered"
                p35s = adapter.merged(br, d, ed.A1_THR)
                seed, _p, rf, _sn = ed.final_seed_a1(adapter, ctx, p35s,
                                                     ed.A1_THR, ed.A1_T,
                                                     ed.RESCUE_RB, ed.SUPP_S3)
                row[f"{t}_a1_seed"] = int(seed.sum())
                row[f"{t}_a1_covered"] = ed.cov_class(int(seed.sum()), area) == "covered"
                row[f"{t}_a1_rescued_flag"] = int(rf)
        else:
            for arm in ARMS:
                row[f"{arm}_covered"] = False
        r29_rows.append(row)
    with open(out / "retention.csv", "w", newline="") as f:
        if r29_rows:
            w = csv.DictWriter(f, fieldnames=list(r29_rows[0].keys()))
            w.writeheader(); w.writerows(r29_rows)

    # ---- stage 5: gates + verdicts
    box_per_arm = {arm: ed.box_metrics(records, arm) for arm in ARMS}
    merged = {}
    for arm in ARMS:
        m = dict(box_per_arm[arm])
        m.update({k: raw_per_arm[arm][k] for k in
                  ("sfx_cov", "glow_cov", "FP", "ALL_cov", "tone_FP")})
        m["glow_iou"] = raw_per_arm[arm]["glow_iou"]["pooled"]
        merged[arm] = m
    ret = retention_metrics_generic(records, r29_rows, ARMS)
    g60 = ed.gate60_metrics(records, gt_lines, box_by_i) if gt_lines else {
        arm: {"covered": 0, "gate6": 0, "lost": ["gt_lines_missing"]}
        for arm in ARMS}
    g60["n_lines"] = len(gt_lines)
    strata_sets = ed.strata_defs(records)
    strata = {name: {arm: ed.stratum_metrics(rs, arm) for arm in ARMS}
              for name, rs in strata_sets.items()}
    strata_ref = {}
    for name, sm in strata.items():
        strata_ref[name] = {
            "covered_rate": max(sm[a]["covered_rate"] or 0
                                for a in ("champ_old", "champ_a1")),
            "proxy_agg": max(sm[a]["proxy_agg"] or 0
                             for a in ("champ_old", "champ_a1"))}
    with open(out / "strata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "arm", "n", "covered_rate", "proxy_agg",
                    "p10", "seed0", "ref_covered_rate", "ref_proxy_agg"])
        for name, sm in strata.items():
            for arm in ARMS:
                m = sm[arm]
                w.writerow([name, arm, m["n"], m["covered_rate"],
                            m["proxy_agg"], m["p10"], m["seed0"],
                            strata_ref[name]["covered_rate"],
                            strata_ref[name]["proxy_agg"]])

    # eye cases: mem (or first candidate) vs teacher; + mem vs ctl
    eye_tag = "mem" if "mem" in tags else tags[0]
    eye_rows = []
    for case_id, i, note in ed.EYE_CASES:
        st = sheet_store.get(i)
        if st is None:
            eye_rows.append({"case": case_id, "i": i, "note": note,
                             "pass": False, "missing": True})
            continue
        em = ed.eye_case_metrics(st["ink"], st["seeds"][TEACHER],
                                 st["seeds"][f"{eye_tag}_raw"])
        row = {"case": case_id, "i": i, "note": note, "missing": False,
               "arm": f"{eye_tag}_raw", **em}
        if "mem" in tags and "ctl" in tags:
            emc = ed.eye_case_metrics(st["ink"], st["seeds"]["ctl_raw"],
                                      st["seeds"]["mem_raw"])
            row["ctl_core_recall"] = emc["core_recall_teacher"]
            row["ctl_rim_rate"] = emc["rim_rate_teacher"]
            row["mem_vs_ctl_core_delta"] = (
                (emc["core_recall_student"] or 0) - (emc["core_recall_teacher"] or 0))
        eye_rows.append(row)
    eye_pass = all(r["pass"] for r in eye_rows)
    with open(out / "eye_metrics.csv", "w", newline="") as f:
        keys = sorted({k for r in eye_rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        w.writerows(eye_rows)

    gates_by_arm, verdicts = {}, {}
    for arm in ARMS:
        gates_by_arm[arm] = build_gates_generic(
            arm, box_per_arm[arm], raw_per_arm[arm],
            box_per_arm[TEACHER], box_per_arm["champ_old"],
            ret, g60, strata, strata_ref)
    for arm in ARMS:
        if arm.startswith("champ"):
            continue
        axes = ed.axis_table(merged[arm], merged[TEACHER])
        v = ed.verdict_for(gates_by_arm[arm], axes, p10_raw[arm],
                           eye_pass if arm == f"{eye_tag}_raw" else True)
        verdicts[arm] = {"verdict": v.replace("DISTILL", "ENGRAM"),
                         "axes": axes}

    # advisor kill criterion: glow IoU mem vs equal-param control
    kill = {"criterion": "glow_iou_pooled(mem_raw) - glow_iou_pooled(ctl_raw) >= 0.02",
            "mem_glow_iou": None, "ctl_glow_iou": None, "delta": None,
            "verdict": "NOT_EVALUABLE"}
    if "mem" in tags and "ctl" in tags:
        mi = raw_per_arm["mem_raw"]["glow_iou"]["pooled"]
        ci = raw_per_arm["ctl_raw"]["glow_iou"]["pooled"]
        kill.update({"mem_glow_iou": mi, "ctl_glow_iou": ci,
                     "delta": (mi - ci) if (mi is not None and ci is not None) else None,
                     "mem_glow_iou_mean_crop": raw_per_arm["mem_raw"]["glow_iou"]["mean_crop"],
                     "ctl_glow_iou_mean_crop": raw_per_arm["ctl_raw"]["glow_iou"]["mean_crop"],
                     "n_glow_crops": raw_per_arm["mem_raw"]["glow_iou"]["n"]})
        kill["verdict"] = ("PASS" if kill["delta"] is not None
                           and kill["delta"] >= 0.02 else "KILL")

    # memory contribution (ablation): mem vs nomem paired deltas
    contrib = None
    if "mem" in tags and "nomem" in tags:
        keys = ["lost_dialogue", "chapters_seed0_text", "ch124_seed0_text",
                "swelling_boxes", "sfx_frac03_n221", "sfx_p10_proxy",
                "ghost_boxes"]
        contrib = {k: {"mem": box_per_arm["mem_raw"].get(k),
                       "nomem": box_per_arm["nomem_raw"].get(k)}
                   for k in keys}
        for k in ("sfx_cov", "glow_cov", "FP"):
            contrib[k] = {"mem": raw_per_arm["mem_raw"].get(k),
                          "nomem": raw_per_arm["nomem_raw"].get(k)}
        contrib["glow_iou"] = {
            "mem": raw_per_arm["mem_raw"]["glow_iou"]["pooled"],
            "nomem": raw_per_arm["nomem_raw"]["glow_iou"]["pooled"]}

    with open(out / "gates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "gate", "value", "bar", "pass", "note"])
        for arm in ARMS:
            for x in gates_by_arm[arm]:
                w.writerow([arm, x["gate"], x["value"], x["bar"],
                            x["pass"], x["note"]])
    payload = {"candidate_name": args.candidate_name,
               "candidate_md5": cand_md5, "champion_md5": champ_md5,
               "thr": thr, "sweeps": {t: {"feasible": s["feasible"],
                                          "frontier": s["frontier"]}
                                      for t, s in sweeps.items()},
               "smoke": args.smoke, "equiv_check": equiv,
               "box": box_per_arm,
               "raw": {a: {k: v for k, v in raw_per_arm[a].items()
                           if not k.endswith("recalls")} for a in ARMS},
               "val": {a: ({k: ({kk: vv for kk, vv in v.items()
                                  if kk != "recalls"}
                                 if isinstance(v, dict) else v)
                            for k, v in val_per_arm[a].items()}
                           if val_per_arm[a] else None) for a in ARMS},
               "sfx_p10_raw": p10_raw, "proxy_check": proxy_check,
               "retention": ret, "gate60": g60,
               "strata": {n: {a: {k: v for k, v in sm[a].items()
                                  if k != "seed0_list"}
                              for a in ARMS} for n, sm in strata.items()},
               "strata_ref": strata_ref,
               "eye": eye_rows, "eye_pass": eye_pass,
               "kill_criterion": kill, "memory_contribution": contrib,
               "gates": gates_by_arm, "verdicts": verdicts}
    (out / "gates.json").write_text(json.dumps(payload, indent=1, default=str))
    (out / "run_meta.json").write_text(json.dumps({
        "candidates": {t: str(p) for t, p in cand_paths.items()},
        "candidate_md5": cand_md5, "champion_md5": champ_md5, "thr": thr,
        "smoke": args.smoke, "ctd_mask_md5": ed.md5_of(Path(cm.__file__)),
        "reach_rounds": adapter.reach_rounds, "labels": str(labels_path),
        "rescue29": str(rescue29_path), "n_rescue29": len(rescue29),
        "gt_lines_n": len(gt_lines),
        "v3_proxy": str(v3_path) if v3_path else None,
        "proxy_check": proxy_check, "n_boxes": len(records),
        "equiv_check": equiv}, indent=1))

    # ---- stage 6: eye sheets
    by_i = {r["i"]: r for r in records}
    sheet_arms = [("champ_a1", (0, 255, 0))]
    palette = {"mem": (255, 0, 255), "nomem": (255, 128, 0),
               "ctl": (0, 200, 255), "aug": (255, 255, 0)}
    for t in tags:
        sheet_arms.append((f"{t}_raw", palette[t]))

    def case_tiles(case_id, i, note):
        st = sheet_store.get(i)
        if st is None:
            return []
        r = by_i[i]
        em = next((x for x in eye_rows if x["case"] == case_id), {})
        tiles = [
            ed._tile(st["crop"], f"{case_id} i{i} {r['chapter']} {r['slice']} orig"),
            ed._tile(ed._overlay(st["crop"], st["ink"], (0, 255, 255)),
                     f"i{i} ink_proxy {r['ink_proxy_px']}px"),
        ]
        for arm, col in sheet_arms:
            tiles.append(ed._tile(
                ed._overlay(st["crop"], st["seeds"][arm], col),
                f"i{i} {arm} seed={r[f'{arm}_seed']}"))
        tiles.append(ed._tile(
            ed._overlay(st["crop"], st["growns"][f"{eye_tag}_raw"], (255, 255, 0)),
            f"i{i} {eye_tag}_raw grown={r[f'{eye_tag}_raw_grown']} "
            f"core={em.get('core_recall_student')} rim={em.get('rim_rate_student')}"))
        return tiles

    for case_id, i, note in ed.EYE_CASES:
        ed._sheet(case_tiles(case_id, i, note),
                  out / "sheets" / f"eye_{case_id}.jpg", cols=3)

    def box_tiles(idxs, cap=8):
        tiles = []
        for i in idxs[:cap]:
            st = sheet_store.get(i)
            if st is None:
                continue
            r = by_i[i]
            tiles.append(ed._tile(st["crop"],
                                  f"i{i} {r['chapter']} {r['slice']} "
                                  f"b{r['box_idx']} {r['subclass']} orig"))
            tiles.append(ed._tile(ed._overlay(st["crop"], st["ink"], (0, 255, 255)),
                                  f"i{i} ink_proxy {r['ink_proxy_px']}px"))
            for arm, col in sheet_arms:
                tiles.append(ed._tile(
                    ed._overlay(st["crop"], st["growns"][arm], col),
                    f"i{i} {arm} seed={r[f'{arm}_seed']} grown={r[f'{arm}_grown']}"))
        return tiles

    sfx_recs = [r for r in records if r["subclass"] == "sfx_sign"]
    hard_sfx = [r["i"] for r in sfx_recs
                if ed.cov_class(r[f"{eye_tag}_raw_seed"], r["box_area"]) != "covered"]
    hard_sfx.sort(key=lambda i: by_i[i][f"{eye_tag}_raw_seed"])
    ed._sheet(box_tiles(hard_sfx), out / "sheets" / "sheet_hard_sfx.jpg")
    dia_bad = [r["i"] for r in records if r["subclass"] == "dialogue"
               and any(ed.cov_class(r[f"{a}_seed"], r["box_area"]) != "covered"
                       for a in ARMS)]
    ed._sheet(box_tiles(dia_bad), out / "sheets" / "sheet_dialogue.jpg")
    for typ, fname in (("glow", "sheet_glow_raw.jpg"),
                       ("sfx", "sheet_sfx_raw.jpg")):
        tiles = []
        for d in raw_data:
            if d["e"]["type"] != typ:
                continue
            tiles.append(ed._tile(d["img"], f"{d['e']['id']} orig"))
            tiles.append(ed._tile(ed._overlay(d["img"], d["mask"], (0, 255, 255)),
                                  f"{d['e']['id']} GT {int(d['mask'].sum())}px"))
            for arm, col in sheet_arms:
                pred = arm_pred(arm, d)
                cov, _ = ed.crop_cov_fp(pred, d["mask"])
                iou, _, _ = crop_iou(pred, d["mask"])
                tiles.append(ed._tile(
                    ed._overlay(d["img"], pred, col),
                    f"{d['e']['id']} {arm} cov={cov:.3f} iou={iou:.3f}"
                    if cov is not None else d["e"]["id"]))
        ed._sheet(tiles, out / "sheets" / fname)

    # ---- stage 7: summary.md
    write_summary(out / "summary.md", args, ARMS, tags, thr, merged,
                  box_per_arm, raw_per_arm, gates_by_arm, verdicts,
                  kill, contrib, eye_rows, eye_pass, equiv, proxy_check,
                  sweeps)
    print((out / "summary.md").read_text(), flush=True)


def _f(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def write_summary(path, args, ARMS, tags, thr, merged, box_per_arm,
                  raw_per_arm, gates_by_arm, verdicts, kill, contrib,
                  eye_rows, eye_pass, equiv, proxy_check, sweeps):
    L = [f"# CTD Engram eval — {args.candidate_name}"
         f"{' (SMOKE)' if args.smoke else ''}", "",
         f"Frozen thresholds: " +
         ", ".join(f"{t}={thr[t]}" for t in tags) +
         f" · proxy exact {proxy_check['exact']}/{proxy_check['n']} · "
         f"equiv max_seed_diff={equiv['max_seed_diff']} "
         f"max_grown_diff={equiv['max_grown_diff']}", "",
         "## Paired gate table (same boxes/proxy, in-run)", "",
         "| arm | lost_dia | seed0_text | ch124_text | swelling | FP_raw | "
         "glow_cov | glow_IoU | SFX_agg | SFX_frac03 | SFX_P10 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        b, r = box_per_arm[arm], raw_per_arm[arm]
        L.append(f"| {arm} | {b['lost_dialogue']} | "
                 f"{b['chapters_seed0_text']} | {b['ch124_seed0_text']} | "
                 f"{b['swelling_boxes']} | {_f(r['FP'])} | {_f(r['glow_cov'])} | "
                 f"{_f(r['glow_iou']['pooled'])} | {_f(r['sfx_cov'])} | "
                 f"{_f(b['sfx_frac03_n221'])} | {_f(b['sfx_p10_proxy'])} |")
    L += ["", "## Advisor kill criterion (memory vs equal-param control)", "",
          f"- {kill['criterion']}",
          f"- mem glow IoU={_f(kill['mem_glow_iou'])} ctl={_f(kill['ctl_glow_iou'])} "
          f"delta={_f(kill['delta'])} -> **{kill['verdict']}**", ""]
    if contrib:
        L += ["## Memory contribution (ablation: mem vs gate=0 twin)", "",
              "| metric | mem_raw | nomem_raw |", "|---|---|---|"]
        for k, v in contrib.items():
            L.append(f"| {k} | {_f(v['mem'])} | {_f(v['nomem'])} |")
        L.append("")
    L += ["## Eye cases (core vs rim; teacher=champ_a1)", ""]
    for r in eye_rows:
        if r.get("missing"):
            L.append(f"- {r['case']} i{r['i']}: MISSING (smoke?)")
        else:
            extra = (f" | ctl core={_f(r.get('ctl_core_recall'))} "
                     f"mem-ctl core d={_f(r.get('mem_vs_ctl_core_delta'))}"
                     if "ctl_core_recall" in r else "")
            L.append(f"- {r['case']} i{r['i']}: core "
                     f"{_f(r['core_recall_teacher'])}->{_f(r['core_recall_student'])} "
                     f"| rim {_f(r['rim_rate_teacher'])}->{_f(r['rim_rate_student'])} "
                     f"-> {'PASS' if r['pass'] else 'FAIL'}{extra}")
    L.append(f"\nEye gate: **{'PASS' if eye_pass else 'FAIL'}**")
    for arm in ARMS:
        if arm.startswith("champ"):
            continue
        L += ["", f"### Gates — {arm}: **{verdicts[arm]['verdict']}**", "",
              "| gate | value | bar | verdict | note |",
              "|---|---|---|---|---|"]
        for x in gates_by_arm[arm]:
            L.append(f"| {x['gate']} | {_f(x['value'])} | {_f(x['bar'])} | "
                     f"{'PASS' if x['pass'] else 'FAIL'} | {x['note']} |")
        L += ["", "Axes vs champ_a1:"]
        for axis, c, b, v in verdicts[arm]["axes"]:
            L.append(f"- {axis}: {_f(c)} vs {_f(b)} -> {v}")
    L += ["", "Engram rule: the memory direction survives only if "
          "mem_raw passes the hard gates AND the kill criterion "
          "(glow IoU gain >= 2 points over the equal-parameter conv "
          "control) AND the ablation shows the table carries the gain "
          "(nomem falls back toward ctl/aug). Any deploy still needs "
          "the strongest-chapter test + user order. This eval never "
          "deploys."]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
