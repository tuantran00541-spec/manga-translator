"""P0 eval for CTD D6 arms (EVAL-SPEC §5-6, pre-registered).

Runs ONNX models on p0pack crops (box+64 window, pad to mult-of-32),
raw decode prob>0.35 for every model incl. champion (paired).
Primary: glyph-core IoU/F1 per-case -> per-series + pooled (glow
separate). Secondary: mask area in halo (oracle\\core), hard_negative
FP rate, flat/screentone core recall, P0 retention (core recall>=0.5
share on text cases), R29 fixed-box retention surrogate (pred px in
box >= 0.3*letters_px; labelled surrogate). Bootstrap paired CI 2000x
on Δ vs champion and mix-vs-real. Overlay sheets for glow cases.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

THR = 0.35


def run_model(sess, img_rgb):
    h, w = img_rgb.shape[:2]
    # CTDSeg SPP pools to H/64; skip concats need exact halving ->
    # pad to a multiple of 64 (min 192) or Concat dims mismatch.
    th = max(192, ((h + 63) // 64) * 64)
    tw = max(192, ((w + 63) // 64) * 64)
    ph, pw = th - h, tw - w
    x = cv2.copyMakeBorder(img_rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    x = x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    p = sess.run(None, {"images": x})[0][0, 0]
    return p[:h, :w]


def case_metrics(pred, core, oracle, box_rel):
    x0, y0, x1, y1 = box_rel
    pr = pred[y0:y1, x0:x1] > THR
    co = core[y0:y1, x0:x1] > 0
    inter = int((pr & co).sum()); union = int((pr | co).sum())
    iou = inter / union if union else (1.0 if not co.any() else 0.0)
    prec = inter / max(int(pr.sum()), 1)
    rec = inter / max(int(co.sum()), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    out = {"iou": iou, "f1": f1, "core_recall": rec, "prec": prec,
           "pred_px": int(pr.sum()), "core_px": int(co.sum()),
           "fp_rate": float((pr & ~co).sum() / max(int((~co).sum()), 1))}
    if oracle is not None:
        ora = oracle[y0:y1, x0:x1] > 0
        halo = ora & ~co
        out["halo_px"] = int(halo.sum())
        out["halo_pred_frac"] = float((pr & halo).sum() / max(int(halo.sum()), 1))
        out["halo_pred_px"] = int((pr & halo).sum())
    return out


def boot_ci(deltas, n=2000, seed=0):
    d = np.asarray(deltas, dtype=np.float64)
    if len(d) == 0:
        return None
    rng = np.random.RandomState(seed)
    means = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)]
    return {"mean": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))], "n": len(d)}


def agg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--model", action="append", required=True,
                    help="tag:path.onnx (first must be champ)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pkg", default="",
                    help="ctd-eval pkg dir (resolves R29 kowloon/sm slices)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import onnxruntime as ort
    pack_dir = Path(args.pack)
    pack = json.loads((pack_dir / "pack.json").read_text())
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    models = []
    for spec in args.model:
        tag, path = spec.split(":", 1)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        models.append((tag, sess))
    tags = [t for t, _ in models]
    if args.smoke:
        seen = {}
        cases = []
        for c in pack["cases"]:
            if seen.get(c["stratum"], 0) < 6:
                cases.append(c)
                seen[c["stratum"]] = seen.get(c["stratum"], 0) + 1
    else:
        cases = pack["cases"]
    rows = []  # per case per model
    preds = {}  # (case_id, tag) -> pred prob (glow only, for overlays)
    for c in cases:
        img = cv2.cvtColor(cv2.imread(str(pack_dir / c["img"])), cv2.COLOR_BGR2RGB)
        core = cv2.imread(str(pack_dir / c["core"]), cv2.IMREAD_GRAYSCALE)
        oracle = (cv2.imread(str(pack_dir / c["oracle"]), cv2.IMREAD_GRAYSCALE)
                  if c["oracle"] else None)
        wx0, wy0 = c["win"][0], c["win"][1]
        box_rel = [c["box"][0] - wx0, c["box"][1] - wy0,
                   c["box"][2] - wx0, c["box"][3] - wy0]
        for tag, sess in models:
            p = run_model(sess, img)
            m = case_metrics(p, core, oracle, box_rel)
            rows.append({"id": c["id"], "series": c["series"],
                         "stratum": c["stratum"], "model": tag, **m})
            if c["stratum"] == "glow":
                preds[(c["id"], tag)] = p
    fields = sorted({k for r in rows for k in r})
    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    # R29 surrogate
    unit_img = {}
    if args.pkg:
        man = json.loads((Path(args.pkg) / "manifest.json").read_text())
        for jobs in (man.get("chapters", {}).get("jobs", []),
                     man.get("ch124", {}).get("jobs", [])):
            for job in jobs:
                unit_img[(job.get("chapter", "ch124"),
                          Path(job["slice"]).stem)] = job["img"]
    r29_rows = []
    for rb in pack["r29"]:
        row = {"idx": rb["idx"], "chapter": rb["chapter"], "unit": rb["unit"]}
        img = None
        if rb["img"]:
            img = cv2.cvtColor(cv2.imread(str(pack_dir / rb["img"])),
                               cv2.COLOR_BGR2RGB)
            wx0, wy0 = rb["win"][0], rb["win"][1]
        elif args.pkg:
            rel = unit_img.get((rb["chapter"], rb["unit"]))
            if rel:
                full = cv2.cvtColor(cv2.imread(str(Path(args.pkg) / rel)),
                                    cv2.COLOR_BGR2RGB)
                h, w = full.shape[:2]
                wx0 = max(0, rb["box"][0] - 64); wy0 = max(0, rb["box"][1] - 64)
                img = full[wy0:min(h, rb["box"][3] + 64),
                           wx0:min(w, rb["box"][2] + 64)]
        if img is not None:
            bx0, by0 = rb["box"][0] - wx0, rb["box"][1] - wy0
            bx1, by1 = rb["box"][2] - wx0, rb["box"][3] - wy0
            for tag, sess in models:
                p = run_model(sess, img)
                px = int((p[by0:by1, bx0:bx1] > THR).sum())
                row[f"{tag}_px"] = px
                row[f"{tag}_covered"] = bool(px >= 0.3 * rb.get("letters_px", 0))
        r29_rows.append(row)
    rfields = sorted({k for r in r29_rows for k in r})
    with open(out / "r29.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rfields)
        w.writeheader(); w.writerows(r29_rows)
    # aggregates
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["stratum"])].append(r)
        by[(r["model"], "ALL")].append(r)
        by[(r["model"], f"series:{r['series']}")].append(r)
        by[(r["model"], f"{r['series']}|{r['stratum']}")].append(r)
    summary = {"thr": THR, "models": tags, "agg": {}, "deltas": {},
               "retention": {}, "r29": {}}
    for (tag, grp), rs in sorted(by.items()):
        summary["agg"].setdefault(tag, {})[grp] = {
            "n": len(rs), "iou": agg(rs, "iou"), "f1": agg(rs, "f1"),
            "core_recall": agg(rs, "core_recall"), "fp_rate": agg(rs, "fp_rate"),
            "halo_pred_frac": agg(rs, "halo_pred_frac")}
    champ = tags[0]
    idx = {(r["id"], r["model"]): r for r in rows}
    strata = sorted({r["stratum"] for r in rows})
    for tag in tags[1:]:
        for stratum in strata + ["ALL"]:
            ds = [idx[(r["id"], tag)]["iou"] - idx[(r["id"], champ)]["iou"]
                  for r in rows if r["model"] == champ
                  and (stratum == "ALL" or r["stratum"] == stratum)]
            summary["deltas"][f"{tag}-vs-{champ}|{stratum}|iou"] = boot_ci(ds)
        # halo reduction on glow
        g_ch = [idx[(r["id"], champ)]["halo_pred_px"] for r in rows
                if r["model"] == champ and r["stratum"] == "glow"
                and r.get("halo_pred_px") is not None]
        g_tg = [idx[(r["id"], tag)]["halo_pred_px"] for r in rows
                if r["model"] == champ and r["stratum"] == "glow"
                and r.get("halo_pred_px") is not None]
        if g_ch and sum(g_ch) > 0:
            summary["deltas"][f"{tag}|halo_px_reduction_frac"] = \
                1.0 - sum(g_tg) / sum(g_ch)
    for tag in tags:
        text = [r for r in rows if r["model"] == tag
                and r["stratum"] != "hard_negative"]
        summary["retention"][tag] = {
            "p0_retention": float(np.mean([r["core_recall"] >= 0.5
                                           for r in text])),
            "n_text": len(text)}
        summary["r29"][tag] = int(sum(1 for r in r29_rows
                                      if r.get(f"{tag}_covered")))
    # glow per-image table (glow_raw reading: raw-crop series chc/surv)
    glow_rows = [r for r in rows if r["stratum"] == "glow"]
    if glow_rows:
        with open(out / "glow_per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(glow_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    # overlay sheets for glow cases: img | core | champ | each cand
    sheets = out / "overlays"; sheets.mkdir(exist_ok=True)
    glow_cases = [c for c in cases if c["stratum"] == "glow"]
    for c in glow_cases:
        img = cv2.imread(str(pack_dir / c["img"]))
        core = cv2.imread(str(pack_dir / c["core"]), cv2.IMREAD_GRAYSCALE)
        tiles = [img]
        gt = img.copy(); gt[core > 0] = (0, 255, 0)
        tiles.append(cv2.addWeighted(img, 0.6, gt, 0.4, 0))
        for tag, _ in models:
            p = preds.get((c["id"], tag))
            if p is None:
                continue
            ov = img.copy(); ov[p > THR] = (0, 0, 255)
            tiles.append(cv2.addWeighted(img, 0.6, ov, 0.4, 0))
        sheet = np.hstack(tiles)
        cv2.imwrite(str(sheets / f"{c['id']}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    # markdown summary
    lines = ["# P0 eval (D6 rig)", "", f"decode thr={THR} raw, models: {tags}", ""]
    for stratum in strata + ["ALL"]:
        lines.append(f"## {stratum}")
        lines.append("| model | n | IoU | F1 | core_rec | FP | halo_frac |")
        lines.append("|---|---|---|---|---|---|---|")
        for tag in tags:
            a = summary["agg"][tag][stratum]
            f = lambda v: f"{v:.4f}" if v is not None else "-"  # noqa: E731
            lines.append(f"| {tag} | {a['n']} | {f(a['iou'])} | {f(a['f1'])} | "
                         f"{f(a['core_recall'])} | {f(a['fp_rate'])} | "
                         f"{f(a['halo_pred_frac'])} |")
        lines.append("")
    lines.append("## Deltas vs champ (paired bootstrap 2000x)")
    for k, v in summary["deltas"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append(f"## Retention: {summary['retention']}")
    lines.append(f"## R29 surrogate covered/29: {summary['r29']}")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
