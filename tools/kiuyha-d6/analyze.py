"""Gate analysis for the Kiuyha D6 leg (EVAL-SPEC §6 + task gates).

Inputs: p0_eval JSON outputs named <arm>-s<seed>.json (arms: real, mix,
synth) plus control.json (production nextleg). Metrics are paired by
case id across arms/seeds.

Statistics
  - seed sigma: std across the 3 seeds of the pooled metric (per arm).
  - paired bootstrap CI (2000 resamples over cases, fixed RNG seed) for
    mix-minus-real deltas: HN FP rate, dialogue lost rate, per-series
    and pooled-conclusive, plus per-stratum lost-rate deltas.

Gates (task §5)
  G1 false-box: mix HN FP rate <= 0.70 * real HN FP rate (pooled).
  G2 lost: mix dialogue lost rate does not increase by > 1 sigma_seed
     (sigma from the real arm seeds); improvement claim needs > 2 sigma.
  G3 stratum regression: no stratum lost-rate increase > 1 sigma.
  KILL synthetic when mix fails G1 and does not improve G2.
  Reweight trigger: any stratum regression > 1 sigma.

Output: markdown report + verdict JSON. surv/chc/cha are excluded from
pooled verdicts (legacy r7 contamination, EVAL-SPEC OPEN-1).
"""
import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

NONCONCLUSIVE = {"surv", "chc", "cha"}


def load_records(path):
    d = json.loads(Path(path).read_text())
    return {r["id"]: r for r in d["records"]}


def rate(records, ids, group, field):
    vals = [records[i][field] for i in ids
            if i in records and (group is None or records[i]["group"] == group)
            and field in records[i]]
    return (sum(vals) / len(vals)) if vals else None


def bootstrap_delta(rec_a, rec_b, ids, group, field, n=2000, seed=20261215):
    """Paired bootstrap of rate(b)-rate(a) over shared case ids."""
    shared = [i for i in ids if i in rec_a and i in rec_b
              and (group is None or rec_a[i]["group"] == group)
              and field in rec_a[i] and field in rec_b[i]]
    if not shared:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(n):
        sample = [rng.choice(shared) for _ in shared]
        ra = sum(rec_a[i][field] for i in sample) / len(sample)
        rb = sum(rec_b[i][field] for i in sample) / len(sample)
        deltas.append(rb - ra)
    deltas.sort()
    return {"n_cases": len(shared),
            "delta": round(rate(rec_b, shared, group, field) - rate(rec_a, shared, group, field), 4),
            "ci95": [round(deltas[int(0.025 * n)], 4), round(deltas[int(0.975 * n) - 1], 4)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out-md", default="KIUYHA-D6-ANALYSIS.md")
    ap.add_argument("--out-json", default="kiuyha-d6-verdict.json")
    args = ap.parse_args()

    ev = Path(args.eval_dir)
    arms = defaultdict(dict)  # arm -> seed -> records
    control = None
    for p in sorted(ev.glob("*.json")):
        stem = p.stem
        if stem.endswith("-best"):
            continue  # primary ruler is last; best variants are secondary
        if stem == "control":
            control = load_records(p)
            continue
        if "-s" in stem:
            arm, seed = stem.rsplit("-s", 1)
            arms[arm][int(seed)] = load_records(p)
    assert "real" in arms and "mix" in arms, f"need real+mix arms, got {list(arms)}"

    all_ids = sorted(set().union(*[set(r) for a in arms.values() for r in a.values()]))
    concl_ids = [i for i in all_ids
                 if next(iter(arms["real"].values()))[i]["series"] not in NONCONCLUSIVE]
    series_list = sorted({next(iter(arms["real"].values()))[i]["series"] for i in concl_ids})

    def pooled(arm, group, field, ids=concl_ids):
        vals = [rate(rec, ids, group, field) for rec in arms[arm].values()]
        vals = [v for v in vals if v is not None]
        mean = statistics.mean(vals) if vals else None
        sigma = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        return mean, sigma, vals

    lines = ["# Kiuyha D6 leg — gate analysis", ""]
    verdict = {"arms": {}, "gates": {}}

    for arm in sorted(arms):
        fp_m, fp_s, _ = pooled(arm, "hard_negative", "fp")
        lost_m, lost_s, _ = pooled(arm, "dialogue", "lost")
        frag_m, _, _ = pooled(arm, "dialogue", "fragmented")
        sfx_m, _, _ = pooled(arm, "sfx", "lost")
        verdict["arms"][arm] = {"hn_fp_rate": fp_m, "hn_fp_sigma": fp_s,
                                "dlg_lost_rate": lost_m, "dlg_lost_sigma": lost_s,
                                "dlg_frag_rate": frag_m, "sfx_lost_rate": sfx_m,
                                "seeds": sorted(arms[arm])}
        lines.append(f"- **{arm}** (seeds {sorted(arms[arm])}): HN FP rate {fp_m:.4f} "
                     f"(σ {fp_s:.4f}) · dialogue lost {lost_m:.4f} (σ {lost_s:.4f}) · "
                     f"fragmented {frag_m:.4f} · SFX lost {sfx_m:.4f}")
    if control:
        c_fp = rate(control, concl_ids, "hard_negative", "fp")
        c_lost = rate(control, concl_ids, "dialogue", "lost")
        verdict["control_nextleg"] = {"hn_fp_rate": c_fp, "dlg_lost_rate": c_lost}
        lines.append(f"- **control (production nextleg)**: HN FP rate {c_fp:.4f} · "
                     f"dialogue lost {c_lost:.4f}")

    # seed-mean records for paired bootstrap (average field across seeds)
    def seed_mean_records(arm):
        out = {}
        seeds = list(arms[arm].values())
        for i in all_ids:
            if all(i in s for s in seeds):
                rec = dict(seeds[0][i])
                for f in ("lost", "fp", "fragmented"):
                    if f in rec:
                        rec[f] = statistics.mean(s[i][f] for s in seeds)
                out[i] = rec
        return out

    real_m = seed_mean_records("real")
    mix_m = seed_mean_records("mix")

    lines += ["", "## Paired bootstrap deltas (mix − real, 2000 resamples)", ""]
    deltas = {}
    for label, group, field in (("HN FP rate", "hard_negative", "fp"),
                                ("dialogue lost rate", "dialogue", "lost"),
                                ("SFX lost rate", "sfx", "lost")):
        d = bootstrap_delta(real_m, mix_m, concl_ids, group, field)
        deltas[label] = d
        lines.append(f"- {label} pooled: Δ {d['delta']:+.4f} CI95 [{d['ci95'][0]:+.4f}, "
                     f"{d['ci95'][1]:+.4f}] (n={d['n_cases']})")
    verdict["deltas_pooled"] = deltas

    lines += ["", "### Per-series (dialogue lost / HN FP)", ""]
    per_series = {}
    for s in series_list:
        ids = [i for i in concl_ids if real_m[i]["series"] == s]
        dl = bootstrap_delta(real_m, mix_m, ids, "dialogue", "lost")
        df = bootstrap_delta(real_m, mix_m, ids, "hard_negative", "fp")
        per_series[s] = {"dlg_lost": dl, "hn_fp": df}
        def fmt(d):
            return f"Δ {d['delta']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] n={d['n_cases']}" if d else "n/a"
        lines.append(f"- {s}: lost {fmt(dl)} · FP {fmt(df)}")
    verdict["deltas_per_series"] = per_series

    # stratum regression
    lines += ["", "### Per-stratum lost-rate deltas", ""]
    stratum_deltas = {}
    strata = sorted({real_m[i]["stratum"] for i in concl_ids})
    for st in strata:
        ids = [i for i in concl_ids if real_m[i]["stratum"] == st]
        if st == "hard_negative":
            d = bootstrap_delta(real_m, mix_m, ids, "hard_negative", "fp")
        else:
            # all cases of the stratum carry `lost` (dialogue and sfx groups)
            d = bootstrap_delta(real_m, mix_m, ids, None, "lost")
        stratum_deltas[st] = d
        if d:
            lines.append(f"- {st}: Δ {d['delta']:+.4f} CI95 [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] n={d['n_cases']}")
    verdict["deltas_per_stratum"] = stratum_deltas

    # gates
    real_fp, real_fp_s, _ = pooled("real", "hard_negative", "fp")
    mix_fp, _, _ = pooled("mix", "hard_negative", "fp")
    real_lost, real_lost_s, _ = pooled("real", "dialogue", "lost")
    mix_lost, _, _ = pooled("mix", "dialogue", "lost")
    sigma = max(real_lost_s, 1e-9)
    g1 = bool(real_fp and mix_fp <= 0.70 * real_fp)
    g2 = bool(mix_lost - real_lost <= sigma)
    g2_improve = bool(real_lost - mix_lost > 2 * sigma)
    regressions = {st: d for st, d in stratum_deltas.items()
                   if d and d["delta"] > sigma and st != "hard_negative"}
    g3 = not regressions
    kill = bool((not g1) and (not g2_improve))
    verdict["gates"] = {
        "G1_false_box_minus30pct": g1,
        "G1_detail": f"mix FP {mix_fp:.4f} vs real {real_fp:.4f} (need <= {0.7 * real_fp:.4f})",
        "G2_lost_not_worse_1sigma": g2,
        "G2_detail": f"mix lost {mix_lost:.4f} vs real {real_lost:.4f}, sigma_seed {sigma:.4f}",
        "G2_improvement_2sigma": g2_improve,
        "G3_no_stratum_regression_1sigma": g3,
        "G3_regressions": {k: v["delta"] for k, v in regressions.items()},
        "KILL_synthetic": kill,
        "REWEIGHT_trigger": bool(regressions),
    }
    lines += ["", "## Gates", "",
              f"- G1 false-box −30%: {'PASS' if g1 else 'FAIL'} — {verdict['gates']['G1_detail']}",
              f"- G2 lost ≤ +1σ: {'PASS' if g2 else 'FAIL'} — {verdict['gates']['G2_detail']}",
              f"- G2 improvement >2σ: {'YES' if g2_improve else 'no'}",
              f"- G3 no stratum regression >1σ: {'PASS' if g3 else 'FAIL'} — regressions: "
              f"{verdict['gates']['G3_regressions']}",
              f"- KILL synthetic: {'YES' if kill else 'no'} · REWEIGHT 1 vòng: "
              f"{'YES' if regressions else 'no'}",
              "", "Verdict scope: pooled-conclusive excludes surv/chc/cha (EVAL-SPEC OPEN-1). "
              "Raw-detector ruler; app-stage rulers (371 audit, F2 lost/331) reported separately."]

    Path(args.out_md).write_text("\n".join(lines) + "\n")
    Path(args.out_json).write_text(json.dumps(verdict, indent=1, ensure_ascii=False))
    print("\n".join(lines))
    print("analyze: PASS")


if __name__ == "__main__":
    main()
