"""Compare Tier-1 arms vs baseline (Worker A §6 verdict rule):
removable only if dialogue lost=0 (eye; here: dialogue_covered not worse
AND seed-lost boxes exported for Worker C eye-classify), ghost/halo proxy
not worse, junk n/a at T1, AND cost (forwards or mask_px) actually drops.
Grown drop alone is NOT a pass. lineart_off: grown increase => KEEP.

Usage: compare_arms.py TIER1_DIR [OUT.md]
Outputs: comparison.md/json + seed_lost_boxes.json (per arm, for Worker C)."""
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
rows = [json.loads(l) for l in open(d / "boxes.jsonl") if l.strip()]
arms = sorted({r["arm"] for r in rows})
base = {(r["gate"], r["chapter"], r["slice"], r["box_idx"]): r
        for r in rows if r["arm"] == "baseline"}

def totals(rs, gate):
    s = [r for r in rs if r["gate"] == gate]
    return {"n": len(s), "seed0": sum(1 for r in s if r["seed_px"] == 0),
            "grown": sum(r["grown_px"] for r in s),
            "seed_px": sum(r["seed_px"] for r in s),
            "resid_c": sum(r["residual_color_px"] for r in s),
            "halo": sum(r["halo_px"] or 0 for r in s),
            "forwards": sum(r.get("forwards", 0) for r in s),
            "seconds": round(sum(r["seconds"] for r in s), 1)}

def dialogue(rs):
    dia = [r for r in rs if r.get("line_type") in
           ("dialogue", "display", "narration")]
    if not dia:
        return None
    cov = sum(1 for r in dia if r["seed_px"] > 0) / len(dia)
    clean = sum(1 for r in dia if r["seed_px"] > 0 and
                r["residual_color_px"] <= max(40, 0.01 * r["box_area"])) / len(dia)
    return {"n": len(dia), "covered": round(cov, 4), "clean": round(clean, 4)}

b_ch = totals(list(base.values()), "chapters")
b_124 = totals(list(base.values()), "ch124")
b_dia = dialogue(list(base.values()))

def verdict(arm, t_ch, t_124, dia, lost_dia):
    if arm == "baseline":
        return "baseline"
    if arm == "lineart_off" and t_ch["grown"] > b_ch["grown"]:
        return "KEEP (grown increased; screening stop per A)"
    fails = []
    if dia and b_dia and dia["covered"] < b_dia["covered"]:
        fails.append("dialogue_covered_worse")
    if lost_dia:
        fails.append(f"dialogue_seed_lost={lost_dia}")
    if t_ch["resid_c"] > b_ch["resid_c"] * 1.05 + 500:
        fails.append("ghost_proxy_worse")
    if t_ch["halo"] > b_ch["halo"] * 1.05 + 500:
        fails.append("halo_proxy_worse")
    if t_ch["seed0"] > b_ch["seed0"] + 2 or t_124["seed0"] > b_124["seed0"] + 1:
        fails.append("seed0_over_margin(pending eye)")
    cost_drops = (t_ch["forwards"] < b_ch["forwards"] or
                  t_ch["grown"] < b_ch["grown"] * 0.995 or
                  t_ch["seconds"] < b_ch["seconds"] * 0.9)
    if not cost_drops:
        fails.append("no_cost_drop")
    if fails:
        return "RESTORE/KEEP: " + ",".join(fails)
    return "CANDIDATE-REMOVE (pending eye C + app-stage ghost)"

L = ["# Tier-1 ablation comparison vs baseline", ""]
L.append("| arm | ch seed0 (Δ) | ch grown Δ% | c124 seed0 (Δ) | resid_color Δ% | halo Δ% | dialogue cov | fwd Δ | verdict |")
L.append("|---|---|---|---|---|---|---|---|---|")
detail, seed_lost = {}, {}
for arm in arms:
    rs = [r for r in rows if r["arm"] == arm]
    t_ch, t_124, dia = totals(rs, "chapters"), totals(rs, "ch124"), dialogue(rs)
    lost, gained, lost_dia = [], [], 0
    per_ch = {}
    for r in rs:
        k = (r["gate"], r["chapter"], r["slice"], r["box_idx"])
        b = base.get(k)
        if not b:
            continue
        bid = f"{r['gate']}/{r['chapter']}/{r['slice']}#{r['box_idx']}"
        if b["seed_px"] > 0 and r["seed_px"] == 0:
            lost.append(bid)
            if b.get("line_type") in ("dialogue", "display", "narration"):
                lost_dia += 1
        if b["seed_px"] == 0 and r["seed_px"] > 0:
            gained.append(bid)
        pc = per_ch.setdefault(r["chapter"], {"lost": 0, "gained": 0, "dgrown": 0})
        pc["lost"] += int(b["seed_px"] > 0 and r["seed_px"] == 0)
        pc["gained"] += int(b["seed_px"] == 0 and r["seed_px"] > 0)
        pc["dgrown"] += r["grown_px"] - b["grown_px"]
    seed_lost[arm] = {"lost": lost, "gained": gained}
    detail[arm] = {"chapters": t_ch, "ch124": t_124, "dialogue": dia,
                   "seed_lost": len(lost), "seed_gained": len(gained),
                   "dialogue_seed_lost": lost_dia, "per_chapter": per_ch}
    v = verdict(arm, t_ch, t_124, dia, lost_dia)
    L.append(f"| {arm} | {t_ch['seed0']} ({t_ch['seed0']-b_ch['seed0']:+d}) | "
             f"{100*(t_ch['grown']/b_ch['grown']-1):+.2f} | "
             f"{t_124['seed0']} ({t_124['seed0']-b_124['seed0']:+d}) | "
             f"{100*(t_ch['resid_c']/max(b_ch['resid_c'],1)-1):+.1f} | "
             f"{100*(t_ch['halo']/max(b_ch['halo'],1)-1):+.1f} | "
             f"{dia['covered'] if dia else '—'} | "
             f"{t_ch['forwards']-b_ch['forwards']:+d} | {v} |")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else d / "comparison.md"
out.write_text("\n".join(L) + "\n")
(d / "comparison.json").write_text(json.dumps(detail, indent=1))
(d / "seed_lost_boxes.json").write_text(json.dumps(seed_lost, indent=1))
print("\n".join(L))
