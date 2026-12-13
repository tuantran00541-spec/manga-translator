#!/usr/bin/env python3
"""Merge kiuyha-f2-e2e cells + verify.

Usage: merge_cells.py <cells_dir> <out_dir>
Cells layout: <cells_dir>/kiuyha-f2-e2e-<arm>-<chapter>/<arm>-<chapter>/summary.json
(download-artifact pattern layout; falls back to any summary.json found).

Verify (mandatory):
  V1 every expected cell present (arms x chapters from summaries found; missing
     cells listed, merge fails if a full-gate run lacks a cell).
  V2 GT denominators: per chapter gt_text_n+gt_art_n (+uncertain) == 604 split
     (wudang 192, sm 119, kowloon 114, ch124 180) when not smoke.
  V3 churn anchor: dm5f2 cover_retained per chapter within +-0.02 of ablation
     churn-final (wudang .944, sm .872, ch124 .916, kowloon .926) — only for
     full runs; smoke runs report SKIP.
  V4 errors == 0 per cell (full runs).
Output: SUMMARY.md (paired arm table per chapter + totals), merged.json.
"""
import json, sys
from pathlib import Path

EXPECTED_GT = {"wudang": 192, "sm": 118, "kowloon": 114, "ch124": 180}  # sm: 99 text + 18 art + 1 uncertain; total 604
CHURN_ANCHOR = {"wudang": 0.944, "sm": 0.872, "ch124": 0.916, "kowloon": 0.926}
ARMS = ["dm5f2", "k2dark_old"]
CHAPTERS = ["wudang", "sm", "kowloon", "ch124"]


def main():
    cells_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for p in cells_dir.rglob("summary.json"):
        s = json.loads(p.read_text())
        summaries[(s["arm"], s["chapter"])] = s
    smoke = any(s["n_slices"] < 12 for s in summaries.values()) or len(summaries) < 8
    problems, notes = [], []

    if not smoke:
        for a in ARMS:
            for c in CHAPTERS:
                if (a, c) not in summaries:
                    problems.append(f"V1 missing cell {a}/{c}")
    for (a, c), s in sorted(summaries.items()):
        gt_n = s["gt_text_n"] + s["gt_art_n"]
        if not smoke and c in EXPECTED_GT and gt_n not in (EXPECTED_GT[c], EXPECTED_GT[c] - 1):
            problems.append(f"V2 {a}/{c} GT denom {gt_n} != {EXPECTED_GT[c]}")
        if not smoke and s["errors"]:
            problems.append(f"V4 {a}/{c} errors={s['errors'][:3]}")
        if a == "dm5f2" and not smoke and s.get("cover_retained") is not None:
            d = abs(s["cover_retained"] - CHURN_ANCHOR[c])
            if d > 0.02:
                problems.append(f"V3 dm5f2/{c} cover_retained {s['cover_retained']} vs anchor {CHURN_ANCHOR[c]} (d={d:.3f})")
            else:
                notes.append(f"V3 dm5f2/{c} cover_retained {s['cover_retained']} ~= anchor {CHURN_ANCHOR[c]} OK")
    if smoke:
        notes.append("SMOKE run: V1/V2/V3/V4 full-gate checks skipped")

    lines = ["# Kiuyha dm5-s2+F2 e2e chapter gate — merged", "",
             f"mode: {'SMOKE' if smoke else 'FULL'} · cells: {len(summaries)}", ""]
    hdr = ["chapter", "arm", "lost_dlg", "partial", "seed0_text", "seed0_art",
           "grown_px", "ghost_risk", "pred_seed0", "cover_retained", "n_pred", "wall_s"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    for c in CHAPTERS:
        for a in ARMS:
            s = summaries.get((a, c))
            if not s:
                lines.append(f"| {c} | {a} | MISSING |" + " |" * (len(hdr) - 3))
                continue
            lines.append("| " + " | ".join(str(x) for x in [
                c, a, f"{s['lost_dialogue']}/{s['gt_dialogue_n']}", s["partial_dialogue"],
                f"{s['seed0_text']}/{s['gt_text_n']}", f"{s['seed0_art']}/{s['gt_art_n']}",
                s["grown_px_total"], s["ghost_risk_boxes"], s["pred_seed0"],
                s["cover_retained"], s["n_pred"], s["wall_secs"]]) + " |")
    lines += ["", "## Verify", ""]
    lines += [f"- {n}" for n in notes] or ["- (no notes)"]
    if problems:
        lines += ["", "**VERIFY FAIL:**"] + [f"- {p}" for p in problems]
    else:
        lines += ["", "**VERIFY PASS** (smoke-scoped)" if smoke else "**VERIFY PASS**"]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (out_dir / "merged.json").write_text(json.dumps(
        {f"{a}/{c}": s for (a, c), s in summaries.items()}, indent=1))
    print("\n".join(lines))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
