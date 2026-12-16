"""Finalize: eye labels, drops, cases.json + counts for EVAL-SPEC."""
import json, os
from collections import Counter

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
cases = json.load(open(f"{ROOT}/cases_draft.json"))

DROP = {
 "wudang-001_00-b02": "oracle empty (giant-glyph fragment, ink comp rejected); glyph covered by 001_00-b04",
 "wudang-001_00-b03": "core is rectangle over glyph counter, oracle misses left stroke (giant-glyph fragment)",
 "wudang-001_02-b02": "core blob offset from stroke, oracle partial (giant-glyph fragment)",
 "wudang-001_02-b03": "core blob offset, oracle misses most of stroke (giant-glyph fragment)",
 "ch124-001_37-b04": "box cuts glyph (fragment), core/oracle partial",
 "raw-chc-000_2_glow_x2": "core floods sail art, oracle eats art",
 "raw-chc-003_4_sfx_x2": "core floods building windows (raw GT noise), oracle invalid",
 "raw-surv-006_30_glow_x2": "core floods lights + bubble text, oracle eats bubble art",
 "raw-surv-009_11_glow_x2": "core misses white glyph interior, oracle leaves glyph body uncovered",
 "raw-surv-010_1_glow_x2": "core includes torso/face art, oracle invalid",
}
WEAK = {
 "wudang-001_15-b01": "oracle covers glyph+halo; core overfilled between strokes",
 "wudang-001_45-b01": "oracle covers glyph; small spill onto explosion art",
 "wudang-001_46-b00": "partial text line at box edge; oracle covers in-box part",
 "ch124-001_37-b02": "oracle covers glyph+fringe but generous on speedline bg",
 "ch124-001_37-b07": "oracle covers glyph+fringe but generous on speedline bg",
 "ch124-001_46-b01": "oracle covers glyph; moderate art noise around",
 "ch124-001_46-b03": "oracle covers glyph strokes+halo; interior fill partly thin",
 "ch124-001_47-b00": "oracle covers pale glyph; includes panel border line segment",
 "ch124-001_49-b00": "oracle covers pale glyph; spill below panel line",
 "ch124-001_64-b00": "oracle covers text; moon included in core (minor)",
 "raw-surv-002_9_glow_x2": "oracle covers glyph; rain-streak art partly eaten",
}

kept, dropped = [], []
for c in cases:
    cid = c["id"]
    # synthetic tone crops have empty GT masks -> tone-without-text hard negatives
    if cid in ("raw-tone_screentone_s20", "raw-tone_screentone_s80", "raw-tone_screentone_only"):
        c["stratum"] = "hard_negative"
        c["subtype"] = "synthetic screentone, no text (GT mask empty)"
        c["core_gt_path"] = None
        c["core_recipe"] = "n/a (no text)"
    if cid == "wudang-001_16-b02":
        c["core_gt_path"] = None
        c["core_recipe"] = "core build failed (prob+ink empty on giant SFX); usable for Kiuyha detection eval only"
    if cid in DROP:
        c["eye_label"] = f"DROP: {DROP[cid]}"
        dropped.append(c)
        continue
    if c["stratum"] == "glow":
        c["eye_label"] = f"pass-weak: {WEAK[cid]}" if cid in WEAK else "pass: oracle covers glyph+glow, art eaten minor (overlays2/)"
    elif c["series"] == "villainous":
        c["eye_label"] = "eye-sheet labeled (stratum); slices runner-packaged, re-slice before mask eval"
    else:
        c["eye_label"] = "eye-sheet labeled (stratum); core silver (prob/ink), not per-case overlay-validated"
    kept.append(c)

counts = Counter((c["stratum"], c["series"]) for c in kept)
by_stratum = Counter(c["stratum"] for c in kept)
glow_series = sorted({c["series"] for c in kept if c["stratum"] == "glow"})
out = {
 "meta": {
  "name": "P0 series-holdout eval lock",
  "locked": "2026-12-15",
  "spec": "EVAL-SPEC.md",
  "total_cases": len(kept),
  "dropped_cases": len(dropped),
  "counts_by_stratum": dict(by_stratum),
  "counts_by_stratum_series": {f"{k[0]}|{k[1]}": v for k, v in sorted(counts.items())},
  "glow_series": glow_series,
  "holdout_series": ["wudang", "ch124", "villainous", "kunon", "busybody", "surv", "chc", "cha", "mta", "sm"],
  "synthetic_control_series": ["synthetic-tone"],
  "oracle_validation": "overlays2/ov2_*.jpg + ov3_*.jpg (orig|oracle+core per glow case)",
 },
 "cases": kept,
 "dropped": [{"id": d["id"], "series": d["series"], "stratum": d["stratum"], "reason": DROP[d["id"]]} for d in dropped],
}
json.dump(out, open(f"{ROOT}/cases.json", "w"), indent=1, ensure_ascii=False)
print("kept", len(kept), "dropped", len(dropped))
print("by_stratum", dict(by_stratum))
print("glow series", glow_series)
for k in sorted(counts):
    print(k, counts[k])
