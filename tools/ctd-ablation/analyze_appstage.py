"""Analyze Tier-2 arms (Worker A §6 verdict): removable only if dialogue
lost=0 (Wudang GT covered not worse; gate6 intact), ghost/blocked not
worse, halo not worse, junk not worse, AND cost drops (leftover regions /
lm_calls / mask_px / secs). Ghost = render-gate ghost_check, not still_reads.
Usage: analyze_appstage.py DIR [DIR...]"""
import json, os, sys
from pathlib import Path

WS = Path.home() / "workspace"
_assets = os.environ.get("CTD_ABLATION_ASSETS", "")
GT = json.load(open(
    Path(_assets) / "wudang_instances.json" if _assets
    else WS / "data-phe-20261212/kiuyha/wudang_instances.json"))

def cover_frac(box, others):
    x1, y1, x2, y2 = box[:4]
    area = max(1.0, (x2-x1)*(y2-y1))
    rects = []
    for o in others:
        cx1, cy1 = max(o[0], x1), max(o[1], y1)
        cx2, cy2 = min(o[2], x2), min(o[3], y2)
        if cx2 > cx1 and cy2 > cy1:
            rects.append((cx1, cy1, cx2, cy2))
    if not rects:
        return 0.0
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for a, b in zip(xs, xs[1:]):
        if b <= a:
            continue
        ys = sorted((r[1], r[3]) for r in rects if r[0] <= a and r[2] >= b)
        merged, c0, c1 = 0.0, None, None
        for y0, y1_ in ys:
            if c0 is None:
                c0, c1 = y0, y1_
            elif y0 <= c1:
                c1 = max(c1, y1_)
            else:
                merged += c1 - c0; c0, c1 = y0, y1_
        if c0 is not None:
            merged += c1 - c0
        total += (b - a) * merged
    return total / area

rows = []
for d in sys.argv[1:]:
    p = Path(d) / "appstage.jsonl"
    if p.exists():
        rows += [json.loads(l) for l in open(p) if l.strip()]
by = {}
for r in rows:
    by[(r["arm"], r["chapter"], r["unit"])] = r
arms = sorted({r["arm"] for r in rows})

def alive_boxes(arm, ch, unit):
    r = by.get((arm, ch, unit))
    return [b["box"] for b in r["boxes"] if b["alive"]] if r else []

def stats(arm):
    cov = gate = 0
    lost = []
    for g in GT:
        c = cover_frac(g["box"], alive_boxes(arm, "wudang", g["slice"]))
        ok = c >= 0.5
        cov += ok
        if g["split"] == "gate":
            gate += ok
        if not ok:
            lost.append(f"{g['slice']}:{g['text'][:24]}")
    s = {"cov": cov, "gate": gate, "lost": lost, "ghost": 0, "halo": 0,
         "blocked": 0, "junk": 0, "regions": 0, "lm": 0, "mask_px": 0,
         "secs": 0.0, "alive": {}}
    for (a, ch, unit), r in by.items():
        if a != arm:
            continue
        s["alive"][ch] = s["alive"].get(ch, 0) + sum(
            1 for b in r["boxes"] if b["alive"])
        s["ghost"] += sum(b.get("ghost_px", 0) for b in r["boxes"])
        s["halo"] += sum(b.get("halo_px", 0) for b in r["boxes"])
        s["blocked"] += sum(1 for b in r["boxes"] if b.get("blocked"))
        s["regions"] += r.get("leftover_regions", 0)
        s["lm"] += r.get("lm_calls", 0)
        s["mask_px"] += r.get("mask_px_total", 0)
        s["secs"] += r.get("secs", 0)
        if unit in ("000_00", "001_53", "001_83", "001_100"):
            s["junk"] += sum(1 for b in r["boxes"] if b["alive"])
    return s

all_stats = {a: stats(a) for a in arms}
b = all_stats.get("baseline")
print("| arm | GT cov | gate6 | ghost | blocked | halo | junk | regions | lm_calls | mask_px | verdict |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for arm in arms:
    s = all_stats[arm]
    if arm == "baseline" or b is None:
        v = "baseline"
    else:
        fails = []
        if s["cov"] < b["cov"]:
            fails.append(f"dialogue_lost={b['cov']-s['cov']}")
        if s["gate"] < b["gate"]:
            fails.append("gate6_worse")
        if s["ghost"] > b["ghost"] * 1.05 + 200:
            fails.append("ghost_worse")
        if s["blocked"] > b["blocked"]:
            fails.append("blocked_worse")
        if s["halo"] > b["halo"] * 1.05 + 200:
            fails.append("halo_worse")
        if s["junk"] > b["junk"]:
            fails.append("junk_worse")
        cost = (s["regions"] < b["regions"] or s["lm"] < b["lm"] or
                s["mask_px"] < b["mask_px"] * 0.995 or s["secs"] < b["secs"] * 0.9)
        if not cost:
            fails.append("no_cost_drop")
        v = "RESTORE: " + ",".join(fails) if fails else \
            "CANDIDATE-REMOVE (pending eye)"
    print(f"| {arm} | {s['cov']}/{len(GT)} | {s['gate']}/6 | {s['ghost']} | "
          f"{s['blocked']} | {s['halo']} | {s['junk']} | {s['regions']} | "
          f"{s['lm']} | {s['mask_px']:,} | {v} |")
    if s["lost"]:
        print(f"  lost GT: {s['lost']}")
