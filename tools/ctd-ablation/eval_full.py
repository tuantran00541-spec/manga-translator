"""CTD embedded eval (user rule 2026-12-13: every train run evals itself in
the SAME workflow — no separate eval dispatch).

Runs the three gates that decided the phe round (2026-12-12/13) against a
candidate ONNX, with the champion phe_hn06v2_s0 as a paired in-run arm
(same app code, same boxes — thresholds stay valid if app code moves):

  raw gate      held-out real22 + screentone5, app _prob replica
                (scales 1.0+0.5 max, pad64 reflect, RGB/255), thr 0.3
                headline. Phe aggregation: cov px-weighted by mask_px
                per type, ALL = macro(sfx, dialogue, glow, narration),
                FP px-weighted exact. GLOW RECALL = glow cov@0.3
                (px-weighted headline, per-sample secondary; n=5 real
                glow samples — small-n, read with the delta, not alone).
  chapter gate  424 fixed boxes (Wudang 192 + SM 118 + Kowloon 114) on
                harvest-disjoint slices via app letter_mask RR0+V6
                (ink_threshold 0.3, reach_rounds 0): seed0 count +
                grown px total (+ per-chapter split).
  ch124 gate    180 fixed boxes, same letter_mask: seed0 + grown.
  val glow gate (train mode, --dataset-dir): dataset val split glow
                subsets under the raw protocol — synth_glow2 pos (80),
                real Wudang glow (8, slices never CTD-harvested),
                glow_neg bloom negatives (40, FP), old-style glow val
                (13, regression guard). Champion paired same subsets.

Reference (champion, measured 2026-12-12/13): chapters 15 / 13,533,456;
ch124 6 / 6,823,539; raw ALL 0.518, FP 0.078, SFX 0.474, glow 0.018.

Gates (candidate vs in-run champion): chapters seed0 <= champ,
chapters grown <= champ, ch124 seed0 <= champ, raw FP <= 0.20,
raw glow >= champ (glow leg must not lose glow; delta reported),
val glow_real/synth cov >= champ, val glow_neg FP <= champ.

Outputs in --out-dir: raw.jsonl, chapters.jsonl, ch124.jsonl,
gates.json, gates.csv, summary.md (markdown table for the job summary).
Exit 0 iff the gates table was produced; per-gate PASS/FAIL lives in
the table (a failed gate is a result, not a crash).

Usage:
  eval_full.py --candidate cand.onnx --candidate-name NAME \
      --pkg ctd-eval-pkg --out-dir eval_full [--smoke] \
      [--train-log train_log.jsonl] [--raw-only]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

THRS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)
HEADLINE_THR = "0.3"
RAW_TYPES = ("sfx", "dialogue", "glow", "narration")
FP_BAR = 0.20


def md5_of(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------- raw gate
def prob_at(sess, img_bgr, scale):
    """App _prob replica (published rig): resize, pad to multiple of 64
    BORDER_REFLECT, RGB/255, crop back, resize back."""
    h, w = img_bgr.shape[:2]
    im = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                    interpolation=cv2.INTER_AREA) if scale != 1 else img_bgr
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64,
                            cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
         .transpose(2, 0, 1)[None] / 255).astype(np.float32)
    p = sess.run(None, {"images": x})[0][0, 0][:ih, :iw]
    return cv2.resize(p, (w, h)) if scale != 1 else p


def run_raw(onnx_path: Path, pkg: Path, samples: list, arm: str,
            out_f) -> list:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts,
                                providers=["CPUExecutionProvider"])
    rows = []
    for e in samples:
        t0 = time.time()
        img = cv2.imread(str(pkg / e["crop"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(pkg / e["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        assert img is not None and mask.shape == img.shape[:2], e["id"]
        pmax = np.maximum(prob_at(sess, img, 1.0), prob_at(sess, img, 0.5))
        rec = {"arm": arm, "id": e["id"], "type": e["type"],
               "subset": e["subset"], "mask_px": int(mask.sum()),
               "crop_px": int(mask.size),
               "mean_p": float(pmax.mean()),
               "wall_s": round(time.time() - t0, 2)}
        for thr in THRS:
            rec[f"cov@{thr}"] = (float((pmax[mask] > thr).mean())
                                 if mask.any() else None)
            rec[f"fp@{thr}"] = (float((pmax[~mask] > thr).mean())
                                if (~mask).any() else None)
        rows.append(rec)
        out_f.write(json.dumps(rec) + "\n")
        out_f.flush()
        print(f"raw {arm} {e['id']} {e['type']} "
              f"cov@0.3={rec['cov@0.3']} fp@0.3={rec['fp@0.3']:.4f}",
              flush=True)
    del sess
    return rows


def _pxw_cov(rs, thr=HEADLINE_THR):
    num = sum(r[f"cov@{thr}"] * r["mask_px"] for r in rs
              if r[f"cov@{thr}"] is not None)
    den = sum(r["mask_px"] for r in rs if r[f"cov@{thr}"] is not None)
    return num / den if den else None


def _pxw_fp(rs, thr=HEADLINE_THR):
    num = sum(r[f"fp@{thr}"] * (r["crop_px"] - r["mask_px"]) for r in rs)
    den = sum(r["crop_px"] - r["mask_px"] for r in rs)
    return num / den if den else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def agg_raw(rows: list) -> dict:
    r22 = [r for r in rows if set(r["subset"]) & {"newGT24", "hayai4"}]
    tone = [r for r in rows if r["type"] == "screentone"]
    d = {"n_real22": len(r22), "n_tone": len(tone)}
    cov_pxw = {}
    for typ in RAW_TYPES:
        sub = [r for r in r22 if r["type"] == typ]
        cov_pxw[typ] = _pxw_cov(sub)
        d[f"{typ}_cov"] = cov_pxw[typ]
        d[f"{typ}_cov_persample"] = _mean([r[f"cov@{HEADLINE_THR}"]
                                           for r in sub])
        d[f"{typ}_n"] = len(sub)
        d[f"{typ}_mask_px"] = sum(r["mask_px"] for r in sub)
    vals = [v for v in cov_pxw.values() if v is not None]
    d["ALL_cov"] = float(np.mean(vals)) if vals else None
    d["ALL_cov_persample"] = _mean([r[f"cov@{HEADLINE_THR}"] for r in r22])
    d["FP"] = _pxw_fp(r22)
    d["FP_persample"] = _mean([r[f"fp@{HEADLINE_THR}"] for r in r22])
    d["glow_recall"] = cov_pxw.get("glow")
    d["glow_recall_persample"] = d.get("glow_cov_persample")
    d["tone_FP"] = _pxw_fp(tone)
    d["tone_FP_persample"] = _mean([r[f"fp@{HEADLINE_THR}"] for r in tone])
    for thr in ("0.2", "0.25", "0.3", "0.4", "0.5"):
        d[f"ALL_cov@{thr}"] = _pxw_cov(r22, thr)
        d[f"FP@{thr}"] = _pxw_fp(r22, thr)
    return d


# --------------------------------------------------------- val glow gate
VAL_GLOW_SUBSETS = {
    "glow_synth": lambda e: e.get("group") == "synth_glow2"
    and e["type"] == "glow",
    "glow_real": lambda e: e["type"] == "glow_real",
    "glow_neg": lambda e: e["type"] == "glow_neg",
    "glow_old": lambda e: e["type"] == "glow"
    and e.get("group") != "synth_glow2",
}


def run_val_glow(onnx_path: Path, dataset_dir: Path, arm: str,
                 out_f) -> dict | None:
    """Glow recall on the training dataset's val split (raw protocol,
    full crop). Subsets: synth glow2 pos / real Wudang glow / bloom
    negatives (FP) / old-style glow (regression guard)."""
    man_path = dataset_dir / "dataset.json"
    if not man_path.exists():
        print(f"val glow {arm}: no dataset.json at {dataset_dir} — skip",
              flush=True)
        return None
    entries = json.loads(man_path.read_text())["entries"]
    val = [e for e in entries if e.get("split") == "val"]
    subsets = {name: [e for e in val if pred(e)]
               for name, pred in VAL_GLOW_SUBSETS.items()}
    if not any(subsets.values()):
        print(f"val glow {arm}: no glow val entries — skip", flush=True)
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts,
                                providers=["CPUExecutionProvider"])
    result = {}
    for name, es in subsets.items():
        rows = []
        for e in es:
            img = cv2.imread(str(dataset_dir / e["crop"]),
                             cv2.IMREAD_COLOR)
            mask = cv2.imread(str(dataset_dir / e["mask"]),
                              cv2.IMREAD_GRAYSCALE) > 0
            assert img is not None and mask.shape == img.shape[:2], e["id"]
            pmax = np.maximum(prob_at(sess, img, 1.0),
                              prob_at(sess, img, 0.5))
            rec = {"arm": arm, "subset": name, "id": e["id"],
                   "type": e["type"], "group": e.get("group"),
                   "mask_px": int(mask.sum()),
                   "crop_px": int(mask.size)}
            for thr in THRS:
                rec[f"cov@{thr}"] = (float((pmax[mask] > thr).mean())
                                     if mask.any() else None)
                rec[f"fp@{thr}"] = (float((pmax[~mask] > thr).mean())
                                    if (~mask).any() else None)
            rows.append(rec)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
        d = {"n": len(rows),
             "mask_px": sum(r["mask_px"] for r in rows),
             "cov": _pxw_cov(rows), "FP": _pxw_fp(rows),
             "cov_persample": _mean([r[f"cov@{HEADLINE_THR}"]
                                     for r in rows]),
             "FP_persample": _mean([r[f"fp@{HEADLINE_THR}"]
                                    for r in rows]),
             "FP_max": max((r[f"fp@{HEADLINE_THR}"] for r in rows),
                           default=None)}
        result[name] = d
        print(f"val glow {arm} {name}: n={d['n']} cov={d['cov']} "
              f"FP={d['FP']}", flush=True)
    del sess
    return result


# ------------------------------------------------------------ chapter gates
def select_smoke(jobs: list, cap: int) -> list:
    """Round-robin 1 box per job (jobs grouped by chapter first) so a
    smoke subset spans chapters/slices instead of eating the first
    chapter whole. Returns reduced job dicts with the same shape."""
    by_ch: dict[str, list] = {}
    for j in jobs:
        by_ch.setdefault(j.get("chapter", "ch124"), []).append(j)
    pools = {ch: [dict(j, boxes=list(j["boxes"])) for j in js]
             for ch, js in by_ch.items()}
    ptr = {ch: 0 for ch in pools}  # next job index per chapter
    picked: dict[str, dict] = {}
    order = []
    total = 0
    chapters = sorted(pools)
    while total < cap:
        progressed = False
        for ch in chapters:
            if total >= cap:
                break
            js = pools[ch]
            # advance to next job with boxes left (round-robin jobs)
            for _ in range(len(js)):
                j = js[ptr[ch] % len(js)]
                ptr[ch] += 1
                if j["boxes"]:
                    break
            else:
                continue
            if not j["boxes"]:
                continue
            key = f"{ch}|{j['slice']}"
            if key not in picked:
                picked[key] = {"chapter": j.get("chapter", "ch124"),
                               "slice": j["slice"], "img": j["img"],
                               "boxes": []}
                order.append(picked[key])
            picked[key]["boxes"].append(j["boxes"].pop(0))
            total += 1
            progressed = True
        if not progressed:
            break
    return order


def run_boxes(onnx_path: Path, pkg: Path, jobs: list, arm: str,
              gate: str, out_f, box_cap: int | None) -> list:
    """letter_mask seed0/grown over fixed boxes. Imports the app from the
    repo checkout (cwd / PYTHONPATH) — same code the app ships."""
    import app.config as app_config
    import app.detector.ctd_mask as cm

    print(f"{gate} {arm}: REACH_ROUNDS={cm.REACH_ROUNDS} "
          f"THRESHOLD={cm.THRESHOLD}", flush=True)
    app_config.CTD_MODEL = str(onnx_path)
    cm.CTD_MODEL = str(onnx_path)
    cm._session = None
    rows = []
    done_boxes = 0
    for job in jobs:
        if box_cap is not None and done_boxes >= box_cap:
            break
        img = cv2.imread(str(pkg / job["img"]))
        assert img is not None, job["img"]
        for b in job["boxes"]:
            if box_cap is not None and done_boxes >= box_cap:
                break
            box = (b["x1"], b["y1"], b["x2"], b["y2"])
            t0 = time.perf_counter()
            _rect, grown, seed = cm.letter_mask(img, box,
                                                with_letters=True)
            rec = {"arm": arm, "gate": gate,
                   "chapter": job.get("chapter", "ch124"),
                   "slice": job["slice"], "box_idx": b["box_idx"],
                   "seed_px": int(seed.sum()),
                   "grown_px": int(grown.sum()),
                   "box_area": int((box[2] - box[0]) * (box[3] - box[1])),
                   "seconds": round(time.perf_counter() - t0, 3)}
            rows.append(rec)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            done_boxes += 1
        print(f"{gate} {arm} {job['slice']} done "
              f"({done_boxes} boxes)", flush=True)
    return rows


def agg_boxes(rows: list) -> dict:
    d = {"n_boxes": len(rows),
         "seed0": sum(1 for r in rows if r["seed_px"] == 0),
         "grown_px": sum(r["grown_px"] for r in rows),
         "seed_px": sum(r["seed_px"] for r in rows)}
    by_ch = {}
    for ch in sorted({r["chapter"] for r in rows}):
        sub = [r for r in rows if r["chapter"] == ch]
        by_ch[ch] = {"n": len(sub),
                     "seed0": sum(1 for r in sub if r["seed_px"] == 0),
                     "grown_px": sum(r["grown_px"] for r in sub)}
    d["by_chapter"] = by_ch
    d["seed0_boxes"] = [f"{r['slice']}#{r['box_idx']}" for r in rows
                        if r["seed_px"] == 0]
    return d


# ------------------------------------------------------------------- gates
def build_gates(cand: dict, champ: dict, smoke: bool) -> list:
    def g(name, cval, hval, ok, note=""):
        return {"gate": name, "candidate": cval, "champion": hval,
                "pass": bool(ok), "note": note}
    gates = [
        g("chapters_seed0<=", cand["chapters"]["seed0"],
          champ["chapters"]["seed0"],
          cand["chapters"]["seed0"] <= champ["chapters"]["seed0"],
          f"of {cand['chapters']['n_boxes']} boxes"),
        g("chapters_grown<=", cand["chapters"]["grown_px"],
          champ["chapters"]["grown_px"],
          cand["chapters"]["grown_px"] <= champ["chapters"]["grown_px"]),
        g("ch124_seed0<=", cand["ch124"]["seed0"],
          champ["ch124"]["seed0"],
          cand["ch124"]["seed0"] <= champ["ch124"]["seed0"],
          f"of {cand['ch124']['n_boxes']} boxes"),
        g("ch124_grown<=", cand["ch124"]["grown_px"],
          champ["ch124"]["grown_px"],
          cand["ch124"]["grown_px"] <= champ["ch124"]["grown_px"]),
        g(f"raw_FP<={FP_BAR}", round(cand["raw"]["FP"], 4),
          round(champ["raw"]["FP"], 4),
          cand["raw"]["FP"] <= FP_BAR),
        g("raw_glow_recall>=", round(cand["raw"]["glow_recall"], 4),
          round(champ["raw"]["glow_recall"], 4),
          cand["raw"]["glow_recall"] >= champ["raw"]["glow_recall"],
          f"n={cand['raw']['glow_n']} real glow samples (small-n); "
          f"delta={cand['raw']['glow_recall'] - champ['raw']['glow_recall']:+.4f}"),
        g("raw_ALL>=", round(cand["raw"]["ALL_cov"], 4),
          round(champ["raw"]["ALL_cov"], 4),
          cand["raw"]["ALL_cov"] >= champ["raw"]["ALL_cov"],
          "informational in phe round (chapter gates decided)"),
        g("raw_SFX>=", round(cand["raw"]["sfx_cov"], 4),
          round(champ["raw"]["sfx_cov"], 4),
          cand["raw"]["sfx_cov"] >= champ["raw"]["sfx_cov"],
          "informational"),
    ]
    cv, hv = cand.get("val_glow"), champ.get("val_glow")
    if cv and hv:
        gates += [
            g("val_glow_real_cov>=", round(cv["glow_real"]["cov"], 4),
              round(hv["glow_real"]["cov"], 4),
              cv["glow_real"]["cov"] >= hv["glow_real"]["cov"],
              f"8 real Wudang glow val (pseudo-GT); "
              f"delta={cv['glow_real']['cov'] - hv['glow_real']['cov']:+.4f}"),
            g("val_glow_synth_cov>=", round(cv["glow_synth"]["cov"], 4),
              round(hv["glow_synth"]["cov"], 4),
              cv["glow_synth"]["cov"] >= hv["glow_synth"]["cov"],
              f"80 synth glow2 val; "
              f"delta={cv['glow_synth']['cov'] - hv['glow_synth']['cov']:+.4f}"),
            g("val_glow_neg_FP<=", round(cv["glow_neg"]["FP"], 4),
              round(hv["glow_neg"]["FP"], 4),
              cv["glow_neg"]["FP"] <= hv["glow_neg"]["FP"],
              "40 bloom negatives — must not fire on bare glow"),
            g("val_glow_old_cov>=", round(cv["glow_old"]["cov"], 4),
              round(hv["glow_old"]["cov"], 4),
              cv["glow_old"]["cov"] >= hv["glow_old"]["cov"] - 0.05,
              "13 old-style glow val, regression guard (tol 0.05)"),
        ]
    if smoke:
        for x in gates:
            x["note"] = ("SMOKE subset — paired same-subset comparison, "
                         "not the full gate. " + x["note"])
    return gates


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, int) and abs(v) >= 10000:
        return f"{v:,}"
    return str(v)


def write_summary(path: Path, cand_name: str, cand: dict, champ: dict,
                  gates: list, ref: dict, smoke: bool,
                  train_val: dict | None):
    L = []
    L.append(f"## CTD embedded eval — `{cand_name}` vs champion "
             f"`phe_hn06v2_s0`{' (SMOKE)' if smoke else ''}")
    L.append("")
    L.append("| metric | candidate | champion (in-run) | reference |")
    L.append("|---|---|---|---|")
    rows = [
        ("chapters seed0 (424)", cand["chapters"]["seed0"],
         champ["chapters"]["seed0"], ref["chapters_seed0"]),
        ("chapters grown px", cand["chapters"]["grown_px"],
         champ["chapters"]["grown_px"], ref["chapters_grown"]),
        ("ch124 seed0 (180)", cand["ch124"]["seed0"],
         champ["ch124"]["seed0"], ref["ch124_seed0"]),
        ("ch124 grown px", cand["ch124"]["grown_px"],
         champ["ch124"]["grown_px"], ref["ch124_grown"]),
        ("raw ALL cov@0.3", cand["raw"]["ALL_cov"],
         champ["raw"]["ALL_cov"], ref["raw_ALL"]),
        ("raw FP@0.3", cand["raw"]["FP"], champ["raw"]["FP"],
         ref["raw_FP"]),
        ("raw SFX cov@0.3", cand["raw"]["sfx_cov"],
         champ["raw"]["sfx_cov"], ref["raw_SFX"]),
        ("raw GLOW recall@0.3", cand["raw"]["glow_recall"],
         champ["raw"]["glow_recall"], ref["raw_glow"]),
        ("raw glow (per-sample)", cand["raw"]["glow_recall_persample"],
         champ["raw"]["glow_recall_persample"], "—"),
        ("tone FP@0.3", cand["raw"]["tone_FP"],
         champ["raw"]["tone_FP"], "—"),
    ]
    for name, c, h, r in rows:
        L.append(f"| {name} | {fmt(c)} | {fmt(h)} | {fmt(r)} |")
    cv, hv = cand.get("val_glow"), champ.get("val_glow")
    if cv and hv:
        L.append(f"| val glow_real cov@0.3 (n=8) | "
                 f"{fmt(cv['glow_real']['cov'])} | "
                 f"{fmt(hv['glow_real']['cov'])} | — |")
        L.append(f"| val glow_synth cov@0.3 (n=80) | "
                 f"{fmt(cv['glow_synth']['cov'])} | "
                 f"{fmt(hv['glow_synth']['cov'])} | — |")
        L.append(f"| val glow_neg FP@0.3 (n=40) | "
                 f"{fmt(cv['glow_neg']['FP'])} | "
                 f"{fmt(hv['glow_neg']['FP'])} | — |")
        L.append(f"| val glow_old cov@0.3 (n=13) | "
                 f"{fmt(cv['glow_old']['cov'])} | "
                 f"{fmt(hv['glow_old']['cov'])} | — |")
    L.append("")
    L.append("Per-chapter seed0/grown (candidate | champion):")
    for ch in ("wudang", "sm", "kowloon"):
        c = cand["chapters"]["by_chapter"].get(ch, {})
        h = champ["chapters"]["by_chapter"].get(ch, {})
        L.append(f"- {ch}: {c.get('seed0')}/{fmt(c.get('grown_px'))} | "
                 f"{h.get('seed0')}/{fmt(h.get('grown_px'))} "
                 f"(n={c.get('n')})")
    L.append("")
    L.append("| gate | candidate | champion | verdict | note |")
    L.append("|---|---|---|---|---|")
    for x in gates:
        L.append(f"| {x['gate']} | {fmt(x['candidate'])} | "
                 f"{fmt(x['champion'])} | "
                 f"{'PASS' if x['pass'] else 'FAIL'} | {x['note']} |")
    n_pass = sum(1 for x in gates if x["pass"])
    L.append("")
    L.append(f"**Gates: {n_pass}/{len(gates)} PASS.** "
             f"Chapter gates + FP decide (phe-round rule); raw ALL/SFX "
             f"informational; glow delta is this leg's target.")
    if train_val:
        L.append("")
        L.append("Dataset val probe (last train-log entry, per type):")
        L.append("")
        L.append("| type | cov | fp | n |")
        L.append("|---|---|---|---|")
        for typ, v in sorted(train_val.items()):
            if isinstance(v, dict):
                L.append(f"| {typ} | {fmt(v.get('cov'))} | "
                         f"{fmt(v.get('fp'))} | {v.get('n')} |")
    path.write_text("\n".join(L) + "\n")


def load_train_val(p: Path | None):
    if not p or not p.exists():
        return None
    last = None
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r.get("val"), dict):
            last = r["val"]
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--candidate-name", default="candidate")
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="subset chapters/ch124 boxes (paired smoke)")
    ap.add_argument("--raw-only", action="store_true",
                    help="skip chapter gates (local rig check)")
    ap.add_argument("--train-log", default="")
    ap.add_argument("--dataset-dir", default="",
                    help="training dataset dir (dataset.json) for the "
                         "val glow gate; empty = skip")
    args = ap.parse_args()

    pkg = Path(args.pkg)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((pkg / "manifest.json").read_text())
    champ_path = pkg / manifest["champion"]["file"]
    champ_md5 = md5_of(champ_path)
    assert champ_md5 == manifest["champion"]["md5"], (
        f"champion md5 mismatch {champ_md5}")
    cand_path = Path(args.candidate)
    cand_md5 = md5_of(cand_path)
    print(f"candidate {args.candidate_name} md5={cand_md5}", flush=True)
    print(f"champion phe_hn06v2_s0 md5={champ_md5}", flush=True)

    samples = manifest["raw"]["samples"]
    ch_jobs = manifest["chapters"]["jobs"]
    c124_jobs = manifest["ch124"]["jobs"]
    ch_cap = 40 if args.smoke else None
    c124_cap = 24 if args.smoke else None

    results = {}
    arms = [("candidate", cand_path, args.candidate_name)]
    if cand_md5 != champ_md5:
        arms.append(("champion", champ_path, "phe_hn06v2_s0"))
    else:
        print("candidate == champion (smoke): single arm reused",
              flush=True)

    with open(out / "raw.jsonl", "w") as rf, \
            open(out / "chapters.jsonl", "w") as cf, \
            open(out / "ch124.jsonl", "w") as xf, \
            open(out / "val_glow.jsonl", "w") as vf:
        for arm, path, _name in arms:
            raw_rows = run_raw(path, pkg, samples, arm, rf)
            entry = {"raw": agg_raw(raw_rows)}
            if args.dataset_dir:
                entry["val_glow"] = run_val_glow(
                    path, Path(args.dataset_dir), arm, vf)
            else:
                entry["val_glow"] = None
            if args.raw_only:
                entry["chapters"] = {"n_boxes": 0, "seed0": 0,
                                     "grown_px": 0, "by_chapter": {}}
                entry["ch124"] = {"n_boxes": 0, "seed0": 0,
                                  "grown_px": 0, "by_chapter": {}}
            else:
                ch_sel = select_smoke(ch_jobs, ch_cap) if ch_cap else ch_jobs
                ch_rows = run_boxes(path, pkg, ch_sel, arm,
                                    "chapters", cf, None)
                entry["chapters"] = agg_boxes(ch_rows)
                x_sel = select_smoke(c124_jobs, c124_cap) if c124_cap \
                    else c124_jobs
                x_rows = run_boxes(path, pkg, x_sel, arm,
                                   "ch124", xf, None)
                entry["ch124"] = agg_boxes(x_rows)
            results[arm] = entry
    if "champion" not in results:
        results["champion"] = results["candidate"]

    cand, champ = results["candidate"], results["champion"]
    gates = build_gates(cand, champ, args.smoke)
    ref = manifest["reference_gates"]
    train_val = load_train_val(Path(args.train_log)) if args.train_log \
        else None

    payload = {"candidate_name": args.candidate_name,
               "candidate_md5": cand_md5, "champion_md5": champ_md5,
               "smoke": args.smoke, "candidate": cand,
               "champion": champ, "gates": gates, "reference": ref,
               "train_val": train_val}
    (out / "gates.json").write_text(json.dumps(payload, indent=1))
    with open(out / "gates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gate", "candidate", "champion", "pass", "note"])
        for x in gates:
            w.writerow([x["gate"], x["candidate"], x["champion"],
                        x["pass"], x["note"]])
        w.writerow([])
        w.writerow(["metric", "candidate", "champion"])
        for k in ("ALL_cov", "FP", "sfx_cov", "glow_recall",
                  "glow_recall_persample", "tone_FP"):
            w.writerow([f"raw_{k}", cand["raw"][k], champ["raw"][k]])
        w.writerow(["chapters_seed0", cand["chapters"]["seed0"],
                    champ["chapters"]["seed0"]])
        w.writerow(["chapters_grown", cand["chapters"]["grown_px"],
                    champ["chapters"]["grown_px"]])
        w.writerow(["ch124_seed0", cand["ch124"]["seed0"],
                    champ["ch124"]["seed0"]])
        w.writerow(["ch124_grown", cand["ch124"]["grown_px"],
                    champ["ch124"]["grown_px"]])
        if cand.get("val_glow") and champ.get("val_glow"):
            for sub in ("glow_real", "glow_synth", "glow_old"):
                w.writerow([f"val_{sub}_cov",
                            cand["val_glow"][sub]["cov"],
                            champ["val_glow"][sub]["cov"]])
            w.writerow(["val_glow_neg_FP",
                        cand["val_glow"]["glow_neg"]["FP"],
                        champ["val_glow"]["glow_neg"]["FP"]])
    write_summary(out / "summary.md", args.candidate_name, cand, champ,
                  gates, ref, args.smoke, train_val)
    print((out / "summary.md").read_text(), flush=True)
    print("EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
