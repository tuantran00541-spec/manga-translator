#!/usr/bin/env python3
"""Paired analysis for Engram-transfer Phase 2b chapter gate.

Memory verdict (pre-registered): memory is WORTH IT iff
  (a) MEM beats CTL on ch124 ghost meanD (MEM-CTL < 0), AND
  (b) MEM beats BSTAR on ch124 ghost meanD (MEM-BSTAR < 0), AND
  (c) Wudang cure retained: MEM ghost meanD vs S0 <= +0.10 and glow
      slices each D <= +2.0.
Tone win (embedded eval s40) is reported separately in the train
artifacts; this gate decides the ghost axis.
"""
import argparse
import csv
import glob
import json
import os
import statistics

GLOW = ["001_46.png", "001_60.png", "001_93.png"]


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
    out["model_ms_median"] = {
        arm: round(statistics.median(
            [f(rows[(s, arm)], "model_ms") for s in slices]), 1) if slices else None,
        ref: round(statistics.median(
            [f(rows[(s, ref)], "model_ms") for s in slices]), 1) if slices else None,
    }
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


def h4_paired(patterns):
    rows = {}
    for pat in patterns:
        for path in sorted(glob.glob(pat, recursive=True)):
            for r in csv.DictReader(open(path)):
                rows[(r["chapter"], r["slice"], int(r["box_idx"]), r["arm"])] = r
    out = {}
    for chapter in ("ch124", "wudang"):
        boxes = sorted({(s, b) for (ch, s, b, a) in rows if ch == chapter})
        for arm, ref in (("BSTAR", "S0"), ("MEM", "BSTAR"), ("CTL", "BSTAR"),
                         ("MEM", "CTL"), ("MEM", "S0")):
            sub = {}
            for metric in ("ghost_pct", "fringe_pct", "glow_dev", "fill_dev"):
                ds = []
                for (s, b) in boxes:
                    ka = (chapter, s, b, arm); kr = (chapter, s, b, ref)
                    if ka in rows and kr in rows:
                        ds.append(f(rows[ka], metric) - f(rows[kr], metric))
                if ds:
                    sub[metric] = {"meanD": round(statistics.mean(ds), 3),
                                   "medianD": round(statistics.median(ds), 3),
                                   "n": len(ds)}
            per_box = []
            for (s, b) in boxes:
                ka = (chapter, s, b, arm); kr = (chapter, s, b, ref)
                if ka in rows and kr in rows:
                    per_box.append({
                        "slice": s, "box_idx": b,
                        "glow_primary": rows[ka].get("glow_primary"),
                        ref: f(rows[kr], "ghost_pct"),
                        arm: f(rows[ka], "ghost_pct"),
                        "D": round(f(rows[ka], "ghost_pct")
                                   - f(rows[kr], "ghost_pct"), 2),
                        "glow_dev_D": round(f(rows[ka], "glow_dev")
                                            - f(rows[kr], "glow_dev"), 3)})
            sub["per_box"] = per_box
            out[f"h4_{chapter}_{arm}_vs_{ref}"] = sub
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wudang", nargs="+", required=True)
    ap.add_argument("--ch124", nargs="+", required=True)
    ap.add_argument("--h4", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wud = load_rows(args.wudang)
    ch = load_rows(args.ch124)
    res = {}
    for arm, ref in (("BSTAR", "S0"), ("MEM", "S0"), ("CTL", "S0"),
                     ("MEM", "BSTAR"), ("CTL", "BSTAR"), ("MEM", "CTL")):
        res[f"wudang_{arm}_vs_{ref}"] = paired(wud, arm, ref)
        res[f"ch124_{arm}_vs_{ref}"] = paired(ch, arm, ref)
    a = res["ch124_MEM_vs_CTL"]["ghost_pct"]["meanD"] < 0
    b = res["ch124_MEM_vs_BSTAR"]["ghost_pct"]["meanD"] < 0
    wmem = res["wudang_MEM_vs_S0"]
    c = (wmem["ghost_pct"]["meanD"] <= 0.10 and len(wmem["glow"]) == 3
         and all(v["D"] <= 2.0 for v in wmem["glow"].values()))
    res["verdict_checks"] = {"a_mem_beats_ctl_ch124": a,
                             "b_mem_beats_bstar_ch124": b,
                             "c_wudang_cure_retained": c}
    res["memory_worth_it_ghost"] = bool(a and b and c)
    if args.h4:
        res["h4"] = h4_paired(args.h4)
        # H4 glow-primary gate: MEM must not amplify glow vs BSTAR/CTL on
        # the ch124 glow boxes (ghost D and glow_dev D both <= 0 mean)
        g1 = res["h4"].get("h4_ch124_MEM_vs_BSTAR", {})
        g2 = res["h4"].get("h4_ch124_MEM_vs_CTL", {})
        res["verdict_checks"]["d_h4_glow_not_amplified"] = bool(
            g1.get("ghost_pct", {}).get("meanD", 1) <= 0
            and g1.get("glow_dev", {}).get("meanD", 1) <= 0
            and g2.get("ghost_pct", {}).get("meanD", 1) <= 0)
        res["memory_worth_it_ghost"] = bool(
            res["memory_worth_it_ghost"]
            and res["verdict_checks"]["d_h4_glow_not_amplified"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "engram_gate_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Engram chapter gate — paired analysis", "",
         f"**Memory worth it (ghost axis): {res['memory_worth_it_ghost']}** "
         f"checks={res['verdict_checks']}", ""]
    for key in sorted(res):
        if not isinstance(res[key], dict) or "ghost_pct" not in res[key]:
            continue
        p = res[key]
        g = p["ghost_pct"]
        L.append(f"## {key} (n={p['n']})")
        L.append(f"- ghost meanD {g['meanD']} (median {g['medianD']}) "
                 f"W/L/T {g['W']}/{g['L']}/{g['T']}")
        L.append(f"- fringe {p['fringe_pct']['meanD']} filldev "
                 f"{p['fill_dev']['meanD']} seam {p['seam_out']['meanD']} "
                 f"art {p['art_grad_ratio']['meanD']} resid "
                 f"{p['resid_mean']['meanD']}")
        L.append(f"- leftover {p['leftover']} model_ms_median "
                 f"{p['model_ms_median']}")
        for gn, v in p["glow"].items():
            L.append(f"- glow {gn}: {v[p['ref']]} -> {v[p['arm']]} "
                     f"(D {v['D']:+})")
        L.append("")
    if "h4" in res:
        L.append("# H4 hard-case mine (paired per box)")
        for key in sorted(res["h4"]):
            sub = res["h4"][key]
            if "ghost_pct" not in sub:
                continue
            L.append(f"## {key} (n={sub['ghost_pct']['n']})")
            L.append(f"- ghost meanD {sub['ghost_pct']['meanD']} "
                     f"fringe {sub['fringe_pct']['meanD']} "
                     f"glow_dev {sub['glow_dev']['meanD']} "
                     f"filldev {sub['fill_dev']['meanD']}")
            for pb in sub["per_box"]:
                L.append(f"- {pb['slice']} b{pb['box_idx']}"
                         f"{' [glow]' if pb['glow_primary'] in ('True', True) else ''}"
                         f": ghost D {pb['D']:+} glow_dev D {pb['glow_dev_D']:+}")
            L.append("")
    with open(os.path.join(args.out, "engram_gate_report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"memory_worth_it_ghost={res['memory_worth_it_ghost']} "
          f"checks={res['verdict_checks']}")


if __name__ == "__main__":
    main()
