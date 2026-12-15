#!/usr/bin/env python3
"""Paired analysis for Engram-transfer Phase 2a mask-side arms.

B* (best mask-side arm, input geometry for Phase 2b memory) must satisfy:
  Wudang ghost meanD vs S0 <= +0.10, glow slices each D <= +2.0,
  Wudang fringe meanD <= +0.30, leftover <= S0+2;
among satisfying arms, minimize ch124 ghost meanD, then ch124 fill_dev
meanD, then Wudang seam meanD. Also reports paired vs W0 (does the arm
beat plain winner on ch124?) and routing-flip counts (screentone-fill
regions vs W0) that explain Phase 1 ch124 outliers.
"""
import argparse
import csv
import glob
import json
import os
import statistics

GLOW = ["001_46.png", "001_60.png", "001_93.png"]
ARMS = ["W0", "W10", "DM6", "DM10", "DM10NG", "DM10GG", "DG"]


def load_rows(patterns):
    rows = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat, recursive=True)):
            for r in csv.DictReader(open(path)):
                if r.get("error", "") in ("", None):
                    rows[(r["slice"], r["arm"])] = r
    return rows


def f(r, key, default=0.0):
    try:
        return float(r.get(key, default))
    except (TypeError, ValueError):
        return default


def paired(rows, arm, ref):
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
    out["stfill_total"] = {
        arm: int(sum(f(rows[(s, arm)], "screentone_fill_regions") for s in slices)),
        ref: int(sum(f(rows[(s, ref)], "screentone_fill_regions") for s in slices)),
    }
    out["worst_ghost"] = sorted(
        ((round(f(rows[(s, arm)], "ghost_pct") - f(rows[(s, ref)], "ghost_pct"), 2), s)
         for s in slices), reverse=True)[:5]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wudang", nargs="+", required=True)
    ap.add_argument("--ch124", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wud_rows = load_rows(args.wudang)
    ch_rows = load_rows(args.ch124)
    res = {"wudang_vs_S0": {}, "ch124_vs_S0": {}, "ch124_vs_W0": {}}
    for arm in ARMS:
        res["wudang_vs_S0"][arm] = paired(wud_rows, arm, "S0")
        res["ch124_vs_S0"][arm] = paired(ch_rows, arm, "S0")
        res["ch124_vs_W0"][arm] = paired(ch_rows, arm, "W0")
    cands = []
    for arm in ARMS:
        if arm == "W0":
            continue
        w = res["wudang_vs_S0"][arm]
        c = res["ch124_vs_S0"][arm]
        ok = (w["ghost_pct"]["meanD"] <= 0.10
              and len(w["glow"]) == 3
              and all(v["D"] <= 2.0 for v in w["glow"].values())
              and w["fringe_pct"]["meanD"] <= 0.30
              and w["leftover"][arm] <= w["leftover"]["S0"] + 2)
        cands.append({"arm": arm, "cure_ok": ok,
                      "ch124_ghost_meanD": c["ghost_pct"]["meanD"],
                      "ch124_filldev_meanD": c["fill_dev"]["meanD"],
                      "wudang_seam_meanD": w["seam_out"]["meanD"]})
    ok_cands = [c for c in cands if c["cure_ok"]]
    pool = ok_cands if ok_cands else cands
    pool.sort(key=lambda c: (c["ch124_ghost_meanD"],
                             c["ch124_filldev_meanD"],
                             c["wudang_seam_meanD"]))
    res["bstar"] = pool[0]["arm"] if pool else None
    res["bstar_cure_ok"] = bool(ok_cands)
    res["candidates"] = cands
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "maskside_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Mask-side arms — paired analysis", "",
         f"**B\\* = {res['bstar']}** (cure_ok={res['bstar_cure_ok']})", ""]
    for title, key in (("Wudang vs S0", "wudang_vs_S0"),
                       ("ch124 vs S0", "ch124_vs_S0"),
                       ("ch124 vs W0", "ch124_vs_W0")):
        L.append(f"## {title}")
        L.append("| arm | n | ghost meanD (med) | W/L/T | fringe | filldev | seam | art | leftover | stfill |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            p = res[key][arm]
            g = p["ghost_pct"]
            ref = p["ref"]
            L.append(f"| {arm} | {p['n']} | {g['meanD']} ({g['medianD']}) | "
                     f"{g['W']}/{g['L']}/{g['T']} | {p['fringe_pct']['meanD']} | "
                     f"{p['fill_dev']['meanD']} | {p['seam_out']['meanD']} | "
                     f"{p['art_grad_ratio']['meanD']} | "
                     f"{p['leftover'][arm]}/{p['leftover'][ref]} | "
                     f"{p['stfill_total'][arm]}/{p['stfill_total'][ref]} |")
        L.append("")
        for arm in ARMS:
            L.append(f"- {arm} worst ghost D vs {res[key][arm]['ref']}: "
                     f"{res[key][arm]['worst_ghost']}")
        L.append("")
    L.append("## Glow slices (Wudang, vs S0)")
    for arm in ARMS:
        for g, v in res["wudang_vs_S0"][arm]["glow"].items():
            L.append(f"- {arm} {g}: {v['S0']} -> {v[arm]} (D {v['D']:+})")
    L.append("")
    L.append("## B* candidates")
    for c in cands:
        L.append(f"- {c}")
    with open(os.path.join(args.out, "maskside_report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"B* = {res['bstar']} cure_ok={res['bstar_cure_ok']}")


if __name__ == "__main__":
    main()
