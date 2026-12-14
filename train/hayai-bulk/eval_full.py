#!/usr/bin/env python3
"""Full in-workflow eval for Hayai bulk-train checkpoints (2026-12-13).

User rule: every train run evals itself in the SAME workflow — no
separate eval dispatch. This orchestrator runs, per checkpoint
(500/1000/1500/2000 + ft2 reference):

  1. EXPORT   .pt -> ONNX (export_onnx.py) + torch/ORT parity.
  2. RAW      eval.py 8-case rig, TORCH-t1. Gate = screentone s40/s80
              MAE vs the ft2 constants (28.79 / 29.09, baseline_ft2.json).
  3. VAL      ORT MAE on the dataset val split (manifest groups:
              ALL / old-pairs (forgetting check) / new). Preprocessing
              identical to the local val rig.
  4. APP      app_gates.py subprocess: app-harness screentone s40/s80
              at pad48 AND pad160 (ft2 constants 25.83 / 28.77),
              Wudang 102 + ch124 46 chapter slices, ghost metrics,
              ft2 arm computed in-run as the paired reference.

Outputs in --out-dir:
  gates.csv    one wide row per checkpoint (all gate numbers)
  gates.json   structured results + per-gate status/errors
  summary.md   markdown table checkpoint x gate with deltas vs ft2
               (also appended to $GITHUB_STEP_SUMMARY when set)
  raw/  val/  app/  onnx/  logs/

A failed gate never aborts the others: status is recorded per gate and
the table is still written. Exit 0 when gates.csv was written with at
least one checkpoint row carrying raw numbers; 1 otherwise. The
workflow uploads train checkpoints BEFORE this runs, so an eval
failure cannot lose them.

Usage:
  python train/hayai-bulk/eval_full.py \
      --ckpts runs/hayai-bulk/ckpt_step500.pt ... \
      --dataset-root dataset_dl/unpacked/dataset \
      --slices-dir slices_pkg --out-dir eval_full \
      [--wudang-max N] [--ch124-max N] [--val-max N] [--skip-chapters]

--render-only <gates.json>: re-render gates.csv + summary.md from an
existing gates.json (table-pipeline self-test; runs no models).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = json.loads((HERE / "baseline_ft2.json").read_text())

GATE_COLUMNS = [
    "label", "step", "parity_status", "parity_maxdiff",
    "raw_s40_mae", "raw_s80_mae", "raw_s40_pt_mae", "raw_s80_pt_mae",
    "raw_s40_fft", "raw_s80_fft", "raw_gate",
    "val_all_mae", "val_old_mae", "val_new_mae", "val_all_bad25", "val_n",
    "val_v2_159_mae", "val_v2_159_n",
    "app_s40_pad48", "app_s80_pad48", "app_s40_pad160", "app_s80_pad160",
    "wudang_ghost_pct", "wudang_resid", "wudang_fringe",
    "wudang_grad_med", "wudang_fill_med", "wudang_n",
    "ch124_ink80", "ch124_ink160", "ch124_ghost_px",
    "ch124_mae_vs_ft2", "ch124_wins", "ch124_losses", "ch124_n",
    "status",
]


def run(cmd, log_path):
    print("== " + " ".join(str(c) for c in cmd), flush=True)
    with open(log_path, "w") as lf:
        r = subprocess.run([str(c) for c in cmd], stdout=lf,
                           stderr=subprocess.STDOUT)
    tail = Path(log_path).read_text(errors="replace").strip().splitlines()
    for line in tail[-6:]:
        print("   " + line, flush=True)
    return r.returncode


def label_of(path: Path) -> str:
    stem = path.stem
    if stem.startswith("ckpt_"):
        return stem[len("ckpt_"):]
    return stem


def step_of(label: str):
    m = re.search(r"(?:step|avg)(\d+)", label)
    return int(m.group(1)) if m else ""


# --------------------------------------------------------------------------
# VAL gate (ORT; preprocessing identical to the local val rig)
# --------------------------------------------------------------------------

def load_val_rows(dataset_root: Path):
    man = dataset_root / "manifest.jsonl"
    if man.exists():
        rows = [json.loads(l) for l in man.read_text().splitlines() if l.strip()]
        val = []
        for r in rows:
            if r.get("split") != "val":
                continue
            # Balanced-dataset manifests (v2/v3) carry gt/mask paths, no
            # "files" dict and no _input files: the model input is the GT
            # with the hole zeroed (train.py pairs (_gt, _mask) the same
            # way, and val_gate applies img * (1 - m) before inference).
            files = r.get("files") or {"input": r.get("gt"), "gt": r.get("gt"),
                                       "mask": r.get("mask")}
            if not files.get("gt") or not files.get("mask"):
                continue
            val.append({**r, "files": files})
        if val:
            return val, "manifest"
    # fallback: scan val/ triplets (old/new split unavailable)
    val_dir = dataset_root / "val"
    if not val_dir.is_dir():
        cand = list(dataset_root.rglob("val"))
        val_dir = cand[0] if cand else val_dir
    rows = []
    if val_dir.is_dir():
        for gt in sorted(val_dir.rglob("*_gt.*")):
            if gt.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            stem = gt.name[: -len("_gt" + gt.suffix)]
            inp = gt.with_name(stem + "_input" + gt.suffix)
            masks = sorted(gt.parent.glob(stem + "_mask*"))
            if masks:
                # _input is optional: without it the GT doubles as input
                # (val_gate zeroes the hole before inference).
                rows.append({"id": stem, "source": "unknown", "kind": "unknown",
                             "files": {"input": str((inp if inp.exists() else gt)
                                                    .relative_to(dataset_root)),
                                       "gt": str(gt.relative_to(dataset_root)),
                                       "mask": str(masks[0].relative_to(dataset_root))}})
    return rows, "scan"


def load_v2_159_ids():
    """Leg3 val v2-159 slice ids (159 ids present in val v4), if shipped."""
    p = HERE / "val_v2_159_ids.txt"
    if not p.exists():
        return None
    ids = {l.strip() for l in p.read_text().splitlines() if l.strip()}
    return ids or None


def val_gate(onnx_path, val_rows, dataset_root, out_csv, val_max):
    import cv2
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    rows = val_rows[:val_max] if val_max else val_rows
    fields = ["id", "source", "kind", "mask_px", "mae_mask", "bad25_pct_mask"]
    done_rows = []
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows):
            files = r.get("files") or {"input": r.get("gt"), "gt": r.get("gt"),
                                       "mask": r.get("mask")}
            if not files.get("gt") or not files.get("mask"):
                continue
            inp = cv2.imread(str(dataset_root / (files.get("input") or files["gt"])))
            gt = cv2.imread(str(dataset_root / files["gt"]))
            mk = cv2.imread(str(dataset_root / files["mask"]), cv2.IMREAD_GRAYSCALE)
            if inp is None or gt is None or mk is None:
                continue
            h0, w0 = inp.shape[:2]
            if w0 > 512 or h0 > 512:
                s = 512 / max(w0, h0)
                nw, nh = max(1, round(w0 * s)), max(1, round(h0 * s))
                inp = cv2.resize(inp, (nw, nh), interpolation=cv2.INTER_LINEAR)
                gt = cv2.resize(gt, (nw, nh), interpolation=cv2.INTER_LINEAR)
                mk = cv2.resize(mk, (nw, nh), interpolation=cv2.INTER_NEAREST)
                h0, w0 = nh, nw
            if (h0, w0) != (512, 512):
                inp = np.pad(inp, ((0, 512 - h0), (0, 512 - w0), (0, 0)), mode="edge")
                gt = np.pad(gt, ((0, 512 - h0), (0, 512 - w0), (0, 0)), mode="edge")
                mk = np.pad(mk, ((0, 512 - h0), (0, 512 - w0)), mode="constant")
            rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
            img = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
            m = np.ascontiguousarray((mk > 127).astype(np.float32)[None, None])
            img = np.ascontiguousarray(img * (1.0 - m))
            out = sess.run(["rgb_comp"], {"img": img, "hole_mask": m})[0][0].transpose(1, 2, 0)
            pred = cv2.cvtColor(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8),
                                cv2.COLOR_RGB2BGR)
            hole = mk > 127
            diff = np.abs(pred.astype(np.float32) - gt.astype(np.float32))
            mae_mask = float(diff[hole].mean()) if hole.any() else 0.0
            bad25 = float((diff.max(axis=2)[hole] > 25).mean() * 100) if hole.any() else 0.0
            row = {"id": r["id"], "source": r.get("source", "unknown"),
                   "kind": r.get("kind", "unknown"), "mask_px": int(hole.sum()),
                   "mae_mask": round(mae_mask, 3), "bad25_pct_mask": round(bad25, 2)}
            w.writerow(row)
            done_rows.append(row)
            if (i + 1) % 50 == 0:
                print(f"   val {i + 1}/{len(rows)}", flush=True)

    def agg(rs):
        if not rs:
            return None
        return {"n": len(rs),
                "mae_mean": round(sum(float(x["mae_mask"]) for x in rs) / len(rs), 3),
                "bad25_mean": round(sum(float(x["bad25_pct_mask"]) for x in rs) / len(rs), 2)}

    v2_ids = load_v2_159_ids()
    return {"ALL": agg(done_rows),
            "old": agg([x for x in done_rows if str(x["source"]).startswith("old")]),
            "new": agg([x for x in done_rows if str(x["source"]).startswith("new")]),
            "v2_159": agg([x for x in done_rows if x["id"] in v2_ids]) if v2_ids else None}


# --------------------------------------------------------------------------
# Table rendering (pure; also used by --render-only self-test)
# --------------------------------------------------------------------------

def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fmt(v, nd=2):
    x = fnum(v)
    return "—" if x is None else f"{x:.{nd}f}"


def delta(v, base, nd=2):
    x, b = fnum(v), fnum(base)
    if x is None or b is None:
        return "—"
    return f"{x - b:+.{nd}f}"


def build_rows(results):
    """results: {label: {...gate dicts...}} -> wide rows for gates.csv."""
    rows = []
    for label in results:
        r = results[label]
        raw = r.get("raw") or {}
        val = r.get("val") or {}
        app = (r.get("app") or {}).get("screentone", {}).get(label) or {}
        wu = ((r.get("app") or {}).get("wudang", {}).get(label) or {}).get("pad48") or {}
        ch = ((r.get("app") or {}).get("ch124", {}).get(label) or {}).get("pad48") or {}
        par = r.get("parity") or {}
        s40 = fnum((raw.get("screentone_s40_mtight") or {}).get("mae"))
        s80 = fnum((raw.get("screentone_s80_mtight") or {}).get("mae"))
        if label == "ft2":
            gate = "ref"
        elif s40 is None or s80 is None:
            gate = "n/a"
        elif s40 <= BASELINE["raw"]["s40_mae"] and s80 <= BASELINE["raw"]["s80_mae"]:
            gate = "PASS"
        else:
            gate = "FAIL"
        notes = []
        for gname, gstat in (r.get("gate_status") or {}).items():
            if gstat != "ok":
                notes.append(f"{gname}:{gstat}")
        rows.append({
            "label": label, "step": step_of(label),
            "parity_status": par.get("status", ""),
            "parity_maxdiff": par.get("maxdiff", ""),
            "raw_s40_mae": (raw.get("screentone_s40_mtight") or {}).get("mae", ""),
            "raw_s80_mae": (raw.get("screentone_s80_mtight") or {}).get("mae", ""),
            "raw_s40_pt_mae": (raw.get("screentone_s40_mtight") or {}).get("pt_mae", ""),
            "raw_s80_pt_mae": (raw.get("screentone_s80_mtight") or {}).get("pt_mae", ""),
            "raw_s40_fft": (raw.get("screentone_s40_mtight") or {}).get("fft_mag_rel_l1", ""),
            "raw_s80_fft": (raw.get("screentone_s80_mtight") or {}).get("fft_mag_rel_l1", ""),
            "raw_gate": gate,
            "val_all_mae": (val.get("ALL") or {}).get("mae_mean", ""),
            "val_old_mae": (val.get("old") or {}).get("mae_mean", ""),
            "val_new_mae": (val.get("new") or {}).get("mae_mean", ""),
            "val_all_bad25": (val.get("ALL") or {}).get("bad25_mean", ""),
            "val_n": (val.get("ALL") or {}).get("n", ""),
            "val_v2_159_mae": (val.get("v2_159") or {}).get("mae_mean", ""),
            "val_v2_159_n": (val.get("v2_159") or {}).get("n", ""),
            "app_s40_pad48": app.get("s40_pad48_mae", ""),
            "app_s80_pad48": app.get("s80_pad48_mae", ""),
            "app_s40_pad160": app.get("s40_pad160_mae", ""),
            "app_s80_pad160": app.get("s80_pad160_mae", ""),
            "wudang_ghost_pct": wu.get("ghost_pct", ""),
            "wudang_resid": wu.get("resid_mean", ""),
            "wudang_fringe": wu.get("fringe_pct", ""),
            "wudang_grad_med": wu.get("grad_med", ""),
            "wudang_fill_med": wu.get("fill_med", ""),
            "wudang_n": wu.get("n", ""),
            "ch124_ink80": ch.get("ink80_mean", ""),
            "ch124_ink160": ch.get("ink160_mean", ""),
            "ch124_ghost_px": ch.get("ghost_px_total", ""),
            "ch124_mae_vs_ft2": ch.get("mae_rect_vs_ref_mean", ""),
            "ch124_wins": ch.get("ink80_wins_vs_ft2", ""),
            "ch124_losses": ch.get("ink80_losses_vs_ft2", ""),
            "ch124_n": ch.get("n", ""),
            "status": "; ".join(notes) if notes else "ok",
        })
    rows.sort(key=lambda x: (x["label"] != "ft2",
                             x["step"] if isinstance(x["step"], int) else 10 ** 9,
                             x["label"]))
    return rows


def render_summary(results, rows, meta):
    ft2 = next((r for r in rows if r["label"] == "ft2"), {})
    b_raw40, b_raw80 = BASELINE["raw"]["s40_mae"], BASELINE["raw"]["s80_mae"]
    b_app40, b_app80 = BASELINE["app"]["s40_mae"], BASELINE["app"]["s80_mae"]
    L = []
    L.append("## Hayai in-workflow eval — checkpoint × gate")
    L.append("")
    L.append(f"Mode: `{meta.get('mode', '?')}` · run `{meta.get('run_id', '?')}` · "
             f"slices: wudang {meta.get('wudang_n', '?')} / ch124 {meta.get('ch124_n', '?')} · "
             f"val pairs: {meta.get('val_n', '?')} ({meta.get('val_source', '?')})")
    L.append("")
    L.append(f"ft2 constants — raw s40/s80 MAE **{b_raw40} / {b_raw80}** · "
             f"app pad48 s40/s80 **{b_app40} / {b_app80}** · "
             f"val ALL/old/new **{BASELINE['val']['all_mae']} / {BASELINE['val']['old_mae']} / "
             f"{BASELINE['val']['new_mae']}** (n={BASELINE['val']['n']}). "
             "Raw gate PASS = both screentone MAEs at or below ft2 (leg5 gate: s40<=28.79, s80<=29.09). "
             "Chapter/app deltas are vs the in-run ft2 arm (paired, same app code).")
    L.append("")
    L.append("### Raw + val gates (lower MAE = better)")
    L.append("")
    L.append("| ckpt | parity | raw s40 (Δ) | raw s80 (Δ) | raw gate | pt s40/s80 | fft s40/s80 | val ALL (Δft2run) | val old | val new | val v2-159 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        parity_cell = r["parity_status"] or "—"
        if r["parity_maxdiff"] != "":
            parity_cell += f" (max{r['parity_maxdiff']})"
        L.append(
            f"| {r['label']} | {parity_cell} "
            f"| {fmt(r['raw_s40_mae'])} ({delta(r['raw_s40_mae'], b_raw40)}) "
            f"| {fmt(r['raw_s80_mae'])} ({delta(r['raw_s80_mae'], b_raw80)}) "
            f"| **{r['raw_gate']}** "
            f"| {fmt(r['raw_s40_pt_mae'])}/{fmt(r['raw_s80_pt_mae'])} "
            f"| {fmt(r['raw_s40_fft'], 3)}/{fmt(r['raw_s80_fft'], 3)} "
            f"| {fmt(r['val_all_mae'], 3)} ({delta(r['val_all_mae'], ft2.get('val_all_mae'), 3)}) "
            f"| {fmt(r['val_old_mae'], 3)} | {fmt(r['val_new_mae'], 3)} "
            f"| {fmt(r['val_v2_159_mae'], 3)} (n={r['val_v2_159_n'] if r['val_v2_159_n'] != '' else '—'}) |")
    L.append("")
    L.append("### App + chapter gates (lower = better; Δ vs in-run ft2)")
    L.append("")
    L.append("| ckpt | app s40 p48 (Δconst) | app s80 p48 (Δconst) | app s40 p160 | app s80 p160 | Wudang ghost% (Δ) | Wudang resid | ch124 ink80 (Δ) | ch124 ghost px | ch124 W/L vs ft2 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        wl = "—" if r["ch124_wins"] == "" else f"{r['ch124_wins']}/{r['ch124_losses']}"
        L.append(
            f"| {r['label']} "
            f"| {fmt(r['app_s40_pad48'])} ({delta(r['app_s40_pad48'], b_app40)}) "
            f"| {fmt(r['app_s80_pad48'])} ({delta(r['app_s80_pad48'], b_app80)}) "
            f"| {fmt(r['app_s40_pad160'])} | {fmt(r['app_s80_pad160'])} "
            f"| {fmt(r['wudang_ghost_pct'])} ({delta(r['wudang_ghost_pct'], ft2.get('wudang_ghost_pct'))}) "
            f"| {fmt(r['wudang_resid'], 3)} "
            f"| {fmt(r['ch124_ink80'], 3)} ({delta(r['ch124_ink80'], ft2.get('ch124_ink80'), 3)}) "
            f"| {r['ch124_ghost_px'] if r['ch124_ghost_px'] != '' else '—'} "
            f"| {wl} |")
    L.append("")
    L.append("### Gate status")
    L.append("")
    for r in rows:
        L.append(f"- `{r['label']}`: {r['status']}")
    for gname, gstat in (meta.get("app_gate_status") or {}).items():
        L.append(f"- app gate `{gname}`: {gstat}")
    L.append("")
    L.append("Artifacts: `gates.csv` / `gates.json` + per-gate CSVs (raw/, val/, app/) "
             "in the `hayai-bulk-eval-<run_id>` artifact. Train checkpoints are in the "
             "separate `hayai-bulk-train-<run_id>` artifact (uploaded before eval ran).")
    L.append("")
    return "\n".join(L)


def write_outputs(results, meta, out_dir: Path):
    rows = build_rows(results)
    with open(out_dir / "gates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GATE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "gates.json").write_text(json.dumps(
        {"meta": meta, "baseline_ft2": BASELINE, "results": results,
         "rows": rows}, indent=1))
    summary = render_summary(results, rows, meta)
    (out_dir / "summary.md").write_text(summary)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as fh:
            fh.write(summary + "\n")
    print(summary, flush=True)
    return rows


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="*", default=[],
                    help=".pt checkpoints to eval (ft2 reference is added automatically)")
    ap.add_argument("--ft2-pt", default=str(HERE / "ft2_step4000.pt"))
    ap.add_argument("--dataset-root", default=None,
                    help="dir holding manifest.jsonl + train/val (val gate)")
    ap.add_argument("--slices-dir", default=None, help="slices package dir (app gates)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wudang-max", type=int, default=0)
    ap.add_argument("--ch124-max", type=int, default=0)
    ap.add_argument("--val-max", type=int, default=0)
    ap.add_argument("--skip-chapters", action="store_true")
    ap.add_argument("--skip-app", action="store_true")
    ap.add_argument("--mode", default="train")
    ap.add_argument("--render-only", default=None,
                    help="gates.json to re-render (no models run)")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.render_only:
        data = json.loads(Path(a.render_only).read_text())
        write_outputs(data["results"], data.get("meta", {}), out_dir)
        print("RENDER-ONLY OK", flush=True)
        return

    t_start = time.time()
    for sub in ("raw", "val", "app", "onnx", "logs", "raw_outputs"):
        (out_dir / sub).mkdir(exist_ok=True)

    specs = [("ft2", Path(a.ft2_pt))]
    for c in a.ckpts:
        p = Path(c)
        specs.append((label_of(p), p))
    seen, uniq = set(), []
    for label, p in specs:
        if label not in seen:
            seen.add(label)
            uniq.append((label, p))
    specs = uniq
    for label, p in specs:
        if not p.exists():
            raise SystemExit(f"checkpoint not found: {p}")

    results = {label: {"gate_status": {}} for label, _ in specs}
    onnx_ok = {}

    # 1) export + parity -------------------------------------------------
    for label, pt in specs:
        onnx_path = out_dir / "onnx" / f"{label}.onnx"
        parity_json = out_dir / "onnx" / f"{label}.parity.json"
        rc = run([sys.executable, HERE / "export_onnx.py", "--pt", pt,
                  "--onnx", onnx_path, "--parity-json", parity_json],
                 out_dir / "logs" / f"export_{label}.log")
        if parity_json.exists():
            results[label]["parity"] = json.loads(parity_json.read_text())
        if rc == 0:
            results[label]["gate_status"]["export"] = "ok"
            onnx_ok[label] = onnx_path
        elif parity_json.exists():
            results[label]["gate_status"]["export"] = "parity-fail"
        else:
            results[label]["gate_status"]["export"] = f"fail(rc={rc})"

    # 2) raw gate ---------------------------------------------------------
    for label, pt in specs:
        csv_path = out_dir / "raw" / f"eval_{label}.csv"
        rc = run([sys.executable, HERE / "eval.py", "--weights", pt,
                  "--out", csv_path, "--threads", "1",
                  "--save-dir", out_dir / "raw_outputs" / label],
                 out_dir / "logs" / f"raw_{label}.log")
        if rc == 0 and csv_path.exists():
            results[label]["raw"] = {r["case"]: r for r in csv.DictReader(open(csv_path))}
            results[label]["gate_status"]["raw"] = "ok"
        else:
            results[label]["gate_status"]["raw"] = f"fail(rc={rc})"

    # 3) val gate ---------------------------------------------------------
    meta = {"mode": a.mode, "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
            "wudang_n": a.wudang_max or 102, "ch124_n": a.ch124_max or 46}
    if a.dataset_root:
        dataset_root = Path(a.dataset_root)
        val_rows, val_source = load_val_rows(dataset_root)
        meta["val_n"] = min(len(val_rows), a.val_max) if a.val_max else len(val_rows)
        meta["val_source"] = val_source
        print(f"val pairs: {len(val_rows)} ({val_source})", flush=True)
        for label, _ in specs:
            if label not in onnx_ok:
                results[label]["gate_status"]["val"] = "skipped(no-onnx)"
                continue
            try:
                results[label]["val"] = val_gate(
                    onnx_ok[label], val_rows, dataset_root,
                    out_dir / "val" / f"val_{label}.csv", a.val_max)
                results[label]["gate_status"]["val"] = "ok"
            except Exception as exc:
                results[label]["gate_status"]["val"] = f"fail: {type(exc).__name__}: {exc}"[:200]
                print(f"val {label} FAILED: {exc}", flush=True)
    else:
        meta["val_n"] = 0
        meta["val_source"] = "skipped"
        for label, _ in specs:
            results[label]["gate_status"]["val"] = "skipped(no-dataset)"

    # 4) app + chapter gates ---------------------------------------------
    if not a.skip_app and a.slices_dir and "ft2" in onnx_ok:
        cmd = [sys.executable, HERE / "app_gates.py",
               "--slices-dir", a.slices_dir, "--out-dir", out_dir / "app",
               "--wudang-max", a.wudang_max, "--ch124-max", a.ch124_max]
        if a.skip_chapters:
            cmd.append("--skip-chapters")
        cmd += [f"{label}={onnx_ok[label]}" for label, _ in specs if label in onnx_ok]
        rc = run(cmd, out_dir / "logs" / "app_gates.log")
        app_json = out_dir / "app" / "app_summary.json"
        if app_json.exists():
            app_data = json.loads(app_json.read_text())
            gates = app_data.get("gates", {})
            meta["app_gate_status"] = {k: v for k, v in gates.items()
                                       if k.endswith("_status")}
            for label, _ in specs:
                results[label]["app"] = {
                    "screentone": gates.get("screentone", {}),
                    "wudang": gates.get("wudang", {}),
                    "ch124": gates.get("ch124", {}),
                }
                results[label]["gate_status"]["app"] = (
                    "ok" if gates.get("screentone_status") == "ok" else "partial")
        else:
            for label, _ in specs:
                results[label]["gate_status"]["app"] = f"fail(rc={rc})"
    else:
        why = "skipped(no-slices)" if not a.slices_dir else "skipped"
        for label, _ in specs:
            results[label]["gate_status"]["app"] = why

    meta["elapsed_sec"] = round(time.time() - t_start, 1)
    rows = write_outputs(results, meta, out_dir)
    have_raw = [r for r in rows if r["raw_s40_mae"] != ""]
    print(f"EVAL DONE in {meta['elapsed_sec']}s — {len(have_raw)}/{len(rows)} "
          f"checkpoints with raw numbers", flush=True)
    if not have_raw:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
