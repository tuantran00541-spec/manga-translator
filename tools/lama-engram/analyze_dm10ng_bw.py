#!/usr/bin/env python3
"""Paired analysis for DM10NG B/W deploy gate.

Gates (pre-registered):
  G1 screentone: mean outside_mae(arm) - outside_mae(W0) <= +0.002 (normalized)
  G2 ghost: mean ghost_pct(arm) < mean ghost_pct(W0) on B/W pages
  G3 no 001_64-style blowup: ch124 001_64 ghost(arm) - ghost(W0) <= +5
     and no B/W page ghost delta > +10
  G4 wall: total model_ms(arm) <= 1.2x W0
Tone s40/s80 and glow slices reported as supporting evidence.
"""
import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path


def load(pattern):
    rows = []
    for f in glob.glob(pattern, recursive=True):
        rows.extend(csv.DictReader(open(f)))
    return [r for r in rows if r.get("error", "") == ""]


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return 0.0


def paired(rows, key_fields, metric):
    by = defaultdict(dict)
    for r in rows:
        by[tuple(r[k] for k in key_fields)][r["arm"]] = f(r, metric)
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bw", required=True)
    ap.add_argument("--tone", required=True)
    ap.add_argument("--glow64", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bw = load(args.bw)
    tone = load(args.tone)
    glow = load(args.glow64)
    arms = ["DM10NG", "DM10G"]
    res = {"gates": {}, "bw": {}, "tone": {}, "glow64": {}}
    lines = ["# DM10NG B/W gate — paired analysis", ""]

    # --- BW pages ---
    lines += ["## B/W pages (Kunon 21 + Busybody 10)", "",
              "| metric | W0 | DM10NG | DM10G |", "|---|---|---|---|"]
    metrics = ["outside_mae", "band_mae", "band_tone_mae", "band_grad_ratio",
               "ghost_pct", "fringe_pct", "seam_out", "fill_dev"]
    means = {}
    for m in metrics:
        by = paired(bw, ["series", "page"], m)
        vals = {}
        for arm in ["W0"] + arms:
            xs = [v[arm] for v in by.values() if arm in v]
            vals[arm] = sum(xs) / len(xs) if xs else 0.0
        means[m] = vals
        lines.append(f"| {m} | {vals['W0']:.4f} | {vals['DM10NG']:.4f} | {vals['DM10G']:.4f} |")
    res["bw"]["means"] = means

    # per-page worst deltas
    worst = {}
    for arm in arms:
        by = paired(bw, ["series", "page"], "ghost_pct")
        deltas = sorted(((k, v[arm] - v["W0"]) for k, v in by.items()
                         if arm in v and "W0" in v), key=lambda x: -x[1])
        worst[arm] = {"ghost_worst5": [(f"{k[0]}/{k[1]}", round(d, 2)) for k, d in deltas[:5]],
                      "ghost_best5": [(f"{k[0]}/{k[1]}", round(d, 2)) for k, d in deltas[-5:]]}
        by_o = paired(bw, ["series", "page"], "outside_mae")
        od = sorted(((k, v[arm] - v["W0"]) for k, v in by_o.items()
                     if arm in v and "W0" in v), key=lambda x: -x[1])
        worst[arm]["outside_worst5"] = [(f"{k[0]}/{k[1]}", round(d, 5)) for k, d in od[:5]]
    res["bw"]["worst"] = worst
    lines += ["", "Per-page worst ghost deltas (arm − W0):"]
    for arm in arms:
        lines.append(f"- {arm}: {worst[arm]['ghost_worst5']}")
        lines.append(f"  outside worst: {worst[arm]['outside_worst5']}")

    wall = {}
    for arm in ["W0"] + arms:
        wall[arm] = sum(f(r, "model_ms") for r in bw if r["arm"] == arm)
    res["bw"]["wall_model_ms"] = wall

    # --- Tone ---
    lines += ["", "## s40/s80 screentone (forced-model)", "",
              "| case | arm | mae | pt_mae | seam_ring | outside | bright_phantom |",
              "|---|---|---|---|---|---|---|"]
    for r in sorted(tone, key=lambda r: (r["case"], r["arm"])):
        lines.append(f"| {r['case']} | {r['arm']} | {f(r,'mae'):.2f} | {f(r,'pt_mae'):.2f} | "
                     f"{f(r,'seam_ring_mae'):.2f} | {f(r,'outside_mae'):.3f} | {f(r,'bright_phantom_pct'):.2f} |")
        res["tone"][f"{r['case']}/{r['arm']}"] = {k: f(r, k) for k in
            ("mae", "pt_mae", "seam_ring_mae", "outside_mae", "bright_phantom_pct",
             "fft_mag_rel_l1", "wall_ms_median", "model_ms_median")}

    # --- Glow64 ---
    lines += ["", "## 001_64 + glow slices (ghost_pct, delta vs W0)", "",
              "| slice | W0 | DM10NG | DM10G | DM10G40 |", "|---|---|---|---|---|"]
    by = paired(glow, ["series", "page"], "ghost_pct")
    glow_table = {}
    for k in sorted(by):
        v = by[k]
        glow_table[f"{k[0]}/{k[1]}"] = v
        lines.append(f"| {k[0]}/{k[1]} | {v.get('W0', 0):.2f} | {v.get('DM10NG', 0):.2f} | "
                     f"{v.get('DM10G', 0):.2f} | {v.get('DM10G40', 0):.2f} |")
    res["glow64"] = glow_table

    # --- Gates ---
    lines += ["", "## Gates"]
    for arm in arms:
        g1 = means["outside_mae"][arm] - means["outside_mae"]["W0"] <= 0.002
        g2 = means["ghost_pct"][arm] < means["ghost_pct"]["W0"]
        d64 = glow_table.get("ch124/001_64", {})
        d64_delta = d64.get(arm, 0) - d64.get("W0", 0)
        bw_max_ghost_delta = worst[arm]["ghost_worst5"][0][1] if worst[arm]["ghost_worst5"] else 0
        g3 = d64_delta <= 5 and bw_max_ghost_delta <= 10
        g4 = wall[arm] <= 1.2 * wall["W0"] if wall["W0"] else False
        res["gates"][arm] = {"G1_screentone_outside": g1, "G2_ghost": g2,
                             "G3_no_blowup": g3, "G4_wall": g4,
                             "outside_delta": round(means["outside_mae"][arm] - means["outside_mae"]["W0"], 5),
                             "ghost_delta": round(means["ghost_pct"][arm] - means["ghost_pct"]["W0"], 3),
                             "d64_delta": round(d64_delta, 2),
                             "bw_max_ghost_delta": bw_max_ghost_delta,
                             "wall_ratio": round(wall[arm] / wall["W0"], 3) if wall["W0"] else None,
                             "deploy": bool(g1 and g2 and g3 and g4)}
        lines.append(f"- **{arm}**: G1={g1} (Δoutside {res['gates'][arm]['outside_delta']:+.5f}) · "
                     f"G2={g2} (Δghost {res['gates'][arm]['ghost_delta']:+.3f}) · "
                     f"G3={g3} (001_64 Δ {d64_delta:+.2f}, B/W max Δ {bw_max_ghost_delta:+.2f}) · "
                     f"G4={g4} (wall ×{res['gates'][arm]['wall_ratio']}) → "
                     f"**{'DEPLOY' if res['gates'][arm]['deploy'] else 'NO-DEPLOY'}**")

    (out / "dm10ng_bw_analysis.json").write_text(json.dumps(res, indent=1))
    (out / "dm10ng_bw_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
