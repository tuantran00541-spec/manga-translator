#!/usr/bin/env python3
"""Paired analysis for the LaMa-Embedding probe (pre-registered gates).

Gates (EMB vs DM10G, same DM10G mask; lower ghost/seam/mae = better):
  G1 primary ghost: mean paired ghost_pct(EMB) - ghost_pct(DM10G)
     over the glow set (glow64 slices + Wudang 001_46/60/93) <= -0.5
  G2 seam: mean paired seam_out delta <= +0.5 AND band_mae delta <= +0.5
     on the glow set (Busybody p001 reported separately)
  G3 screentone: s40 MAE(EMB) <= MAE(DM10G) + 0.3 (paired, same run)
  G4 wall: total model_ms(EMB) <= 1.5x DM10G (glow + bw)
  G5 ablation: uniform-attention ABL falls back to CTL:
     |ghost(ABL) - ghost(CTL)| mean <= 0.5 AND ghost(ABL) >= ghost(EMB)+0.3
Verdict GIU (keep) iff G1..G5 all pass, else GIET (kill).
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


def paired(rows, metric):
    by = defaultdict(dict)
    for r in rows:
        by[(r["series"], r["page"])][r["arm"]] = f(r, metric)
    return by


def mean_delta(by, arm, ref):
    ds = [v[arm] - v[ref] for v in by.values() if arm in v and ref in v]
    if not ds:
        return None, 0, 0, 0
    w = sum(1 for d in ds if d < -1e-9)
    l = sum(1 for d in ds if d > 1e-9)
    return sum(ds) / len(ds), len(ds), w, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glow", required=True)
    ap.add_argument("--tone", required=True)
    ap.add_argument("--bw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    glow = load(args.glow)
    tone = load(args.tone)
    bw = load(args.bw)
    res = {"gates": {}, "glow": {}, "tone": {}, "bw": {}}
    lines = ["# LaMa-Embedding probe — paired analysis", ""]

    arms = ["W0", "DM10G", "EMB", "CTL", "ABL"]
    by_ghost = paired(glow, "ghost_pct")
    lines += ["## Glow set ghost_pct (paired)", "",
              "| slice | W0 | DM10G | EMB | CTL | ABL | EMB-DM10G | EMB-CTL |",
              "|---|---|---|---|---|---|---|---|"]
    glow_table = {}
    for k in sorted(by_ghost):
        v = by_ghost[k]
        glow_table[f"{k[0]}/{k[1]}"] = v
        d1 = v.get("EMB", 0) - v.get("DM10G", 0)
        d2 = v.get("EMB", 0) - v.get("CTL", 0)
        lines.append(
            f"| {k[0]}/{k[1]} | {v.get('W0', 0):.2f} | {v.get('DM10G', 0):.2f} | "
            f"{v.get('EMB', 0):.2f} | {v.get('CTL', 0):.2f} | {v.get('ABL', 0):.2f} | "
            f"{d1:+.2f} | {d2:+.2f} |")
    res["glow"]["ghost"] = glow_table

    d_emb_dm, n, w, l = mean_delta(by_ghost, "EMB", "DM10G")
    d_emb_ctl, _, w2, l2 = mean_delta(by_ghost, "EMB", "CTL")
    d_abl_ctl, _, _, _ = mean_delta(by_ghost, "ABL", "CTL")
    d_abl_emb, _, _, _ = mean_delta(by_ghost, "ABL", "EMB")
    d_dm_w0, _, _, _ = mean_delta(by_ghost, "DM10G", "W0")
    wud = {k: v for k, v in by_ghost.items() if k[0] == "wudang"}
    d_wud, nw, _, _ = mean_delta(wud, "EMB", "DM10G")
    d64 = glow_table.get("ch124/001_64", {})
    d64_emb = d64.get("EMB", 0) - d64.get("DM10G", 0)
    res["glow"].update({
        "emb_minus_dm10g": d_emb_dm, "n": n, "w": w, "l": l,
        "emb_minus_ctl": d_emb_ctl, "emb_ctl_w": w2, "emb_ctl_l": l2,
        "abl_minus_ctl": d_abl_ctl, "abl_minus_emb": d_abl_emb,
        "dm10g_minus_w0": d_dm_w0, "wudang_emb_minus_dm10g": d_wud,
        "case001_64_emb_minus_dm10g": d64_emb})
    lines += ["",
              f"- EMB-DM10G ghost mean {d_emb_dm:+.3f} (n={n}, W/L {w}/{l}); "
              f"Wudang-3 {d_wud:+.3f}; 001_64 {d64_emb:+.2f}",
              f"- EMB-CTL ghost mean {d_emb_ctl:+.3f} (W/L {w2}/{l2}) "
              f"— retrieval contribution",
              f"- ABL-CTL {d_abl_ctl:+.3f}; ABL-EMB {d_abl_emb:+.3f}",
              f"- DM10G-W0 ghost mean {d_dm_w0:+.3f} (rig sanity)"]

    by_seam = paired(glow, "seam_out")
    by_band = paired(glow, "band_mae")
    d_seam, _, _, _ = mean_delta(by_seam, "EMB", "DM10G")
    d_band, _, _, _ = mean_delta(by_band, "EMB", "DM10G")
    res["glow"].update({"seam_emb_minus_dm10g": d_seam,
                        "band_emb_minus_dm10g": d_band})
    lines += [f"- seam_out EMB-DM10G {d_seam:+.3f}; band_mae {d_band:+.3f}"]

    # --- Tone ---
    lines += ["", "## s40/s80 screentone (forced-model)", "",
              "| case | arm | mae | pt_mae | seam_ring | model_ms |",
              "|---|---|---|---|---|---|"]
    tone_map = {}
    for r in sorted(tone, key=lambda r: (r["case"], r["arm"])):
        lines.append(f"| {r['case']} | {r['arm']} | {f(r,'mae'):.2f} | "
                     f"{f(r,'pt_mae'):.2f} | {f(r,'seam_ring_mae'):.2f} | "
                     f"{f(r,'model_ms_median'):.0f} |")
        tone_map[(r["case"], r["arm"])] = f(r, "mae")
        res["tone"][f"{r['case']}/{r['arm']}"] = {
            k: f(r, k) for k in ("mae", "pt_mae", "seam_ring_mae",
                                  "outside_mae", "model_ms_median")}
    s40_delta = tone_map.get(("s40", "EMB"), 0) - tone_map.get(("s40", "DM10G"), 0)
    res["tone"]["s40_emb_minus_dm10g"] = s40_delta

    # --- BW seam/band (Busybody p001 decisive) ---
    lines += ["", "## B/W pages seam/band", "",
              "| page | metric | W0 | DM10G | EMB | CTL | ABL |",
              "|---|---|---|---|---|---|---|"]
    bw_res = {}
    for metric in ("seam_out", "band_mae", "band_tone_mae", "ghost_pct"):
        bym = paired(bw, metric)
        for k in sorted(bym):
            v = bym[k]
            bw_res[f"{k[0]}/{k[1]}/{metric}"] = v
            lines.append(
                f"| {k[0]}/{k[1]} | {metric} | {v.get('W0', 0):.3f} | "
                f"{v.get('DM10G', 0):.3f} | {v.get('EMB', 0):.3f} | "
                f"{v.get('CTL', 0):.3f} | {v.get('ABL', 0):.3f} |")
    res["bw"] = bw_res
    bb_seam = bw_res.get("busybody/001/seam_out", {})
    bb_band = bw_res.get("busybody/001/band_tone_mae", {})
    res["bw_busybody001"] = {
        "seam_emb_minus_dm10g": bb_seam.get("EMB", 0) - bb_seam.get("DM10G", 0),
        "bandtone_emb_minus_dm10g": bb_band.get("EMB", 0) - bb_band.get("DM10G", 0)}

    # --- Wall ---
    wall = {}
    for arm in arms:
        wall[arm] = sum(f(r, "model_ms") for r in glow + bw if r["arm"] == arm)
    wall_ratio = wall["EMB"] / wall["DM10G"] if wall["DM10G"] else None
    res["wall_model_ms"] = wall
    res["wall_ratio_emb_dm10g"] = wall_ratio

    # --- Gates ---
    g1 = d_emb_dm is not None and d_emb_dm <= -0.5
    g2 = (d_seam is not None and d_seam <= 0.5
          and d_band is not None and d_band <= 0.5)
    g3 = s40_delta <= 0.3
    g4 = wall_ratio is not None and wall_ratio <= 1.5
    g5 = (d_abl_ctl is not None and abs(d_abl_ctl) <= 0.5
          and d_abl_emb is not None and d_abl_emb >= 0.3)
    keep = bool(g1 and g2 and g3 and g4 and g5)
    res["gates"] = {
        "G1_ghost": g1, "G2_seam": g2, "G3_s40": g3, "G4_wall": g4,
        "G5_ablation": g5, "keep": keep,
        "ghost_emb_minus_dm10g": d_emb_dm,
        "seam_delta": d_seam, "band_delta": d_band,
        "s40_delta": s40_delta, "wall_ratio": wall_ratio,
        "abl_minus_ctl": d_abl_ctl, "abl_minus_emb": d_abl_emb}
    lines += ["", "## Gates (pre-registered)",
              f"- G1 ghost EMB-DM10G {d_emb_dm:+.3f} <= -0.5: **{g1}**",
              f"- G2 seam {d_seam:+.3f} / band {d_band:+.3f} <= +0.5: **{g2}**",
              f"- G3 s40 EMB-DM10G {s40_delta:+.3f} <= +0.3: **{g3}**",
              f"- G4 wall x{wall_ratio:.3f} <= 1.5: **{g4}**",
              f"- G5 ablation |ABL-CTL| {abs(d_abl_ctl):.3f} <= 0.5 and "
              f"ABL-EMB {d_abl_emb:+.3f} >= 0.3: **{g5}**",
              f"- **VERDICT: {'GIU (keep)' if keep else 'GIET (kill)'}**"]

    # paired per-slice CSV
    with open(out / "paired_glow.csv", "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["slice", "W0", "DM10G", "EMB", "CTL", "ABL",
                      "EMB-DM10G", "EMB-CTL", "ABL-CTL"])
        for k in sorted(by_ghost):
            v = by_ghost[k]
            wtr.writerow([f"{k[0]}/{k[1]}", v.get("W0", ""), v.get("DM10G", ""),
                          v.get("EMB", ""), v.get("CTL", ""), v.get("ABL", ""),
                          round(v.get("EMB", 0) - v.get("DM10G", 0), 3),
                          round(v.get("EMB", 0) - v.get("CTL", 0), 3),
                          round(v.get("ABL", 0) - v.get("CTL", 0), 3)])

    (out / "emb_analysis.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "emb_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
