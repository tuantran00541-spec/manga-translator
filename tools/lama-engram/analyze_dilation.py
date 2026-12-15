#!/usr/bin/env python3
"""Paired analysis for the Engram-transfer Phase 1 dilation ablation.

Reads dilation_{wudang,ch124}.csv (arm/model/k columns) from shard dirs,
plus optional tone_dilation.json + halo_profile.json. Emits
dilation_analysis.json + dilation_report.md with the pre-registered
decision rule:

  Dilation CURES ghost-glow iff some k<=16 gives, paired vs S0:
    Wudang ghost meanD <= +0.10, ch124 ghost meanD <= +0.10,
    glow slices 001_46/60/93 each ghost D <= +2.0,
    Wudang fringe meanD <= +0.30, leftover(Wk) <= leftover(S0)+1,
    s40 original-hole MAE degradation vs W0 <= +0.50.
  PARTIAL iff ghost meanD improves >=50% vs W0 but cure fails.
  NO-EFFECT otherwise. PARTIAL/NO-EFFECT -> Phase 2 clean-key memory.

--prior mode validates the analyzer on the lama-nextleg-gate artifacts
(candidate=step4500 winner vs stack, run 49240054326): expects Wudang
ghost meanD +1.263 and glow +19.07/+20.04/+10.59.
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys

GLOW = ["001_46.png", "001_60.png", "001_93.png"]
PRIOR = {"wudang_meanD": 1.263, "ch124_meanD": 0.800,
         "glow": {"001_46.png": 19.07, "001_60.png": 20.04,
                  "001_93.png": 10.59}}


def load_rows(patterns):
    rows = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat, recursive=True)):
            for r in csv.DictReader(open(path)):
                if r.get("error", "") not in ("", None):
                    continue
                rows[(r["slice"], r["arm"])] = r
    return rows


def f(r, key, default=0.0):
    try:
        return float(r.get(key, default))
    except (TypeError, ValueError):
        return default


def paired(rows, arm, ref="S0"):
    slices = sorted({s for (s, a) in rows if a == arm}
                    & {s for (s, a) in rows if a == ref})
    out = {"arm": arm, "ref": ref, "n": len(slices)}
    for metric in ("ghost_pct", "fringe_pct", "resid_mean", "fill_dev",
                   "seam_out", "art_grad_ratio"):
        ds = [f(rows[(s, arm)], metric) - f(rows[(s, ref)], metric)
              for s in slices]
        if ds:
            out[metric] = {
                "meanD": round(statistics.mean(ds), 3),
                "medianD": round(statistics.median(ds), 3),
                "W": sum(1 for d in ds if d < -0.05),
                "L": sum(1 for d in ds if d > 0.05),
                "T": sum(1 for d in ds if abs(d) <= 0.05),
            }
    out["leftover"] = {
        arm: int(sum(f(rows[(s, arm)], "leftover_boxes_total") for s in slices)),
        ref: int(sum(f(rows[(s, ref)], "leftover_boxes_total") for s in slices)),
    }
    out["model_ms_ratio"] = round(
        statistics.median([f(rows[(s, arm)], "model_ms") for s in slices])
        / max(statistics.median([f(rows[(s, ref)], "model_ms")
                                 for s in slices]), 1e-9), 3) if slices else None
    out["glow"] = {}
    for g in GLOW:
        if (g, arm) in rows and (g, ref) in rows:
            out["glow"][g] = {
                ref: f(rows[(g, ref)], "ghost_pct"),
                arm: f(rows[(g, arm)], "ghost_pct"),
                "D": round(f(rows[(g, arm)], "ghost_pct")
                           - f(rows[(g, ref)], "ghost_pct"), 2),
            }
    return out


def arm_means(rows, arm):
    slices = sorted({s for (s, a) in rows if a == arm})
    if not slices:
        return {}
    return {m: round(statistics.mean([f(rows[(s, arm)], m) for s in slices]), 3)
            for m in ("ghost_pct", "fringe_pct", "resid_mean", "fill_dev",
                      "seam_out", "art_grad_ratio")}


def decide(wud, ch124, tone, ks):
    w0 = wud.get("W0", {}).get("ghost_pct", {}).get("meanD")
    verdicts = {}
    cure_k = None
    for k in ks:
        arm = f"W{k}"
        if arm not in wud:
            continue
        w, c = wud[arm], ch124.get(arm, {})
        glow_ok = all(v["D"] <= 2.0 for v in w.get("glow", {}).values()) \
            and len(w.get("glow", {})) == 3
        s40_deg = None
        if tone and "screentone_s40" in tone.get("synth", {}):
            s = tone["synth"]["screentone_s40"]
            if str(k) in s and "0" in s:
                s40_deg = round(s[str(k)]["mae"] - s["0"]["mae"], 2)
        checks = {
            "wudang_ghost_meanD<=0.10":
                w.get("ghost_pct", {}).get("meanD", 99) <= 0.10,
            "ch124_ghost_meanD<=0.10":
                c.get("ghost_pct", {}).get("meanD", 99) <= 0.10,
            "glow_each_D<=2.0": glow_ok,
            "wudang_fringe_meanD<=0.30":
                w.get("fringe_pct", {}).get("meanD", 99) <= 0.30,
            "leftover<=S0+1":
                w.get("leftover", {}).get(arm, 99)
                <= w.get("leftover", {}).get("S0", 0) + 1,
            "s40_degradation<=0.50": (s40_deg is None or s40_deg <= 0.50),
        }
        verdicts[arm] = {"checks": checks, "s40_degradation": s40_deg,
                         "cure": all(checks.values())}
        if verdicts[arm]["cure"] and cure_k is None:
            cure_k = k
    if cure_k is not None:
        verdict = f"CURE (k={cure_k})"
    elif w0 is not None and w0 > 0:
        best = min((wud[f"W{k}"]["ghost_pct"]["meanD"] for k in ks
                    if f"W{k}" in wud), default=None)
        if best is not None and best <= 0.5 * w0:
            verdict = "PARTIAL"
        else:
            verdict = "NO-EFFECT"
    else:
        verdict = "INCONCLUSIVE"
    return verdict, cure_k, verdicts


def render_md(res):
    L = ["# Dilation ablation — paired analysis", ""]
    L.append(f"**Verdict: {res['verdict']}** (pre-registered rule; "
             f"W0 ghost meanD={res.get('w0_ghost_meanD')})")
    L.append("")
    for chapter in ("wudang", "ch124"):
        L.append(f"## {chapter}")
        L.append("| arm | n | ghost meanD | W/L/T | fringe meanD | "
                 "resid meanD | filldev meanD | seam meanD | art meanD | "
                 "leftover | ms ratio |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for arm, p in res[chapter].items():
            g = p.get("ghost_pct", {})
            L.append(
                f"| {arm} | {p['n']} | {g.get('meanD')} | "
                f"{g.get('W')}/{g.get('L')}/{g.get('T')} | "
                f"{p.get('fringe_pct', {}).get('meanD')} | "
                f"{p.get('resid_mean', {}).get('meanD')} | "
                f"{p.get('fill_dev', {}).get('meanD')} | "
                f"{p.get('seam_out', {}).get('meanD')} | "
                f"{p.get('art_grad_ratio', {}).get('meanD')} | "
                f"{p.get('leftover', {}).get(arm)}/{p.get('leftover', {}).get('S0')} | "
                f"{p.get('model_ms_ratio')} |")
        L.append("")
        L.append("Glow slices (ghost % S0 -> arm):")
        for arm, p in res[chapter].items():
            for g, v in p.get("glow", {}).items():
                L.append(f"- {arm} {g}: {v['S0']} -> {v[arm]} (D {v['D']:+})")
        L.append("")
    if res.get("halo"):
        L.append("## Halo width (glow slices)")
        for name, h in res["halo"].items():
            L.append(f"- {name}: halo_width={h['halo_width_px']}px "
                     f"ink_px={h['ink_px']} mask_px={h['mask_px']}")
        L.append("")
    if res.get("tone"):
        L.append("## Raw tone / LO09 vs dilation k (winner ONNX, orig-hole scoring)")
        L.append("| case | " + " | ".join(
            f"k={k}" for k in res["tone_ks"]) + " |")
        L.append("|---|" + "---|" * len(res["tone_ks"]))
        for cid, per_k in res["tone"]["synth"].items():
            cells = " | ".join(
                f"{per_k[str(k)]['mae']} (band {per_k[str(k)]['band_mae']})"
                for k in res["tone_ks"])
            L.append(f"| {cid} MAE | {cells} |")
        cells = " | ".join(
            f"{res['tone']['lo09'][str(k)]['abs_template_corr']}"
            for k in res["tone_ks"])
        L.append(f"| LO09 |t| | {cells} |")
        L.append("")
    L.append("## Cure checks per k")
    for arm, v in res.get("cure_checks", {}).items():
        L.append(f"- {arm}: cure={v['cure']} s40_deg={v['s40_degradation']} "
                 f"checks={v['checks']}")
    L.append("")
    L.append(f"Consistency vs prior gate (run 49240054326): {res.get('consistency')}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wudang", nargs="+", required=True)
    ap.add_argument("--ch124", nargs="+", required=True)
    ap.add_argument("--tone", default="")
    ap.add_argument("--halo", default="")
    ap.add_argument("--ks", default="0,3,6,10,16")
    ap.add_argument("--stack-ks", default="0,6")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior", action="store_true",
                    help="validate on prior gate CSVs (candidate=W0, stack=S0)")
    args = ap.parse_args()
    ks = [int(v) for v in args.ks.split(",")]
    stack_ks = [int(v) for v in args.stack_ks.split(",")]

    if args.prior:
        def relabel(patterns, arm):
            rows = {}
            for pat in patterns:
                for path in sorted(glob.glob(pat, recursive=True)):
                    for r in csv.DictReader(open(path)):
                        if r.get("error", "") in ("", None):
                            r["arm"] = arm
                            rows[(r["slice"], arm)] = r
            return rows
        wud_rows = {**relabel(args.wudang, "W0")}
        # wudang patterns order: candidate..., stack... split by 'out-stack'
        wud_rows = {}
        for pat in args.wudang:
            for path in sorted(glob.glob(pat, recursive=True)):
                arm = "S0" if "out-stack" in path else "W0"
                for r in csv.DictReader(open(path)):
                    if r.get("error", "") in ("", None):
                        r["arm"] = arm
                        wud_rows[(r["slice"], arm)] = r
        ch_rows = {}
        for pat in args.ch124:
            for path in sorted(glob.glob(pat, recursive=True)):
                arm = "S0" if "out-stack" in path else "W0"
                for r in csv.DictReader(open(path)):
                    if r.get("error", "") in ("", None):
                        r["arm"] = arm
                        ch_rows[(r["slice"], arm)] = r
        w = paired(wud_rows, "W0")
        c = paired(ch_rows, "W0")
        print(f"prior Wudang ghost meanD={w['ghost_pct']['meanD']} "
              f"(expect {PRIOR['wudang_meanD']}) W/L/T="
              f"{w['ghost_pct']['W']}/{w['ghost_pct']['L']}/{w['ghost_pct']['T']}")
        print(f"prior ch124 ghost meanD={c['ghost_pct']['meanD']} "
              f"(expect {PRIOR['ch124_meanD']})")
        for g in GLOW:
            print(f"prior glow {g}: D={w['glow'][g]['D']} "
                  f"(expect {PRIOR['glow'][g]})")
        ok = (abs(w["ghost_pct"]["meanD"] - PRIOR["wudang_meanD"]) < 0.01
              and abs(c["ghost_pct"]["meanD"] - PRIOR["ch124_meanD"]) < 0.01
              and all(abs(w["glow"][g]["D"] - PRIOR["glow"][g]) < 0.05
                      for g in GLOW))
        print("PRIOR VALIDATION:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    wud_rows = load_rows(args.wudang)
    ch_rows = load_rows(args.ch124)
    arms = [f"W{k}" for k in ks] + [f"S{k}" for k in stack_ks if k != 0]
    res = {"wudang": {}, "ch124": {}, "arm_means": {}}
    for arm in arms:
        res["wudang"][arm] = paired(wud_rows, arm)
        res["ch124"][arm] = paired(ch_rows, arm)
        res["arm_means"][arm] = arm_means(wud_rows, arm)
    res["arm_means"]["S0"] = arm_means(wud_rows, "S0")
    tone = json.load(open(args.tone)) if args.tone else None
    halo = json.load(open(args.halo)) if args.halo else None
    verdict, cure_k, checks = decide(res["wudang"], res["ch124"], tone, ks)
    res["verdict"] = verdict
    res["cure_k"] = cure_k
    res["cure_checks"] = checks
    res["w0_ghost_meanD"] = res["wudang"].get("W0", {}).get(
        "ghost_pct", {}).get("meanD")
    res["tone"] = tone
    res["tone_ks"] = ks
    res["halo"] = halo
    w0d = res["w0_ghost_meanD"]
    res["consistency"] = (
        f"W0 Wudang ghost meanD={w0d} vs prior {PRIOR['wudang_meanD']} "
        f"(run 49240054326); drift={None if w0d is None else round(w0d - PRIOR['wudang_meanD'], 3)}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "dilation_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(args.out, "dilation_report.md"), "w") as fh:
        fh.write(render_md(res))
    print(f"VERDICT: {verdict}")
    print(res["consistency"])


if __name__ == "__main__":
    main()
