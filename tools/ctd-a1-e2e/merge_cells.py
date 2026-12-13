#!/usr/bin/env python3
"""Merge ctd-a1-e2e cell artifacts: concat CSVs, verify A1 gate totals."""
import csv, json, sys
from pathlib import Path

EXPECTED = {
    "a_champ_old": (13703708, 15, 6949190, 6),
    "b_v3_a1": (11983987, 13, 6840663, 5),
    "c_v3_old": (12548291, 28, 6931996, 8),
}


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def main():
    root = Path(sys.argv[1])  # dir containing cell artifact dirs
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    box_files = sorted(root.rglob("per_box.csv"))
    slice_files = sorted(root.rglob("per_slice.csv"))
    print("box csvs:", [str(p) for p in box_files])
    assert box_files, "no per_box.csv found"
    boxes = [r for p in box_files for r in read_csv(p)]
    slices = [r for p in slice_files for r in read_csv(p)]
    for name, rows in (("per_box.csv", boxes), ("per_slice.csv", slices)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    summary = {}
    ok = True
    for cfg, exp in EXPECTED.items():
        rows = [r for r in boxes if r["config"] == cfg]
        def agg(gate):
            rs = [r for r in rows if r["gate"] == gate]
            return (sum(int(r["grown_px"]) for r in rs), sum(1 for r in rs if int(r["seed_px"]) == 0),
                    sum(int(r["seed_px"]) for r in rs), sum(int(r["rescued"]) for r in rs),
                    sum(int(r["suppressed"]) for r in rs), len(rs))
        ch, c124 = agg("chapters"), agg("ch124")
        got = (ch[0], ch[1], c124[0], c124[1])
        match = got == exp
        ok = ok and match
        per_ch = {}
        for chapter in sorted({r["chapter"] for r in rows}):
            rs = [r for r in rows if r["chapter"] == chapter]
            per_ch[chapter] = {"n_boxes": len(rs), "seed0": sum(1 for r in rs if int(r["seed_px"]) == 0),
                               "seed_px": sum(int(r["seed_px"]) for r in rs),
                               "grown_px": sum(int(r["grown_px"]) for r in rs),
                               "rescued": sum(int(r["rescued"]) for r in rs),
                               "suppressed": sum(int(r["suppressed"]) for r in rs)}
        summary[cfg] = {"gate_totals": {"chapters_grown": ch[0], "chapters_seed0": ch[1],
                                        "chapters_seed_px": ch[2], "chapters_rescued": ch[3],
                                        "chapters_suppressed": ch[4], "chapters_n": ch[5],
                                        "ch124_grown": c124[0], "ch124_seed0": c124[1],
                                        "ch124_seed_px": c124[2], "ch124_rescued": c124[3],
                                        "ch124_suppressed": c124[4], "ch124_n": c124[5]},
                        "expected": list(exp), "match_expected": match, "per_chapter": per_ch}
        print(cfg, "got", got, "expected", exp, "match", match)
    summary["all_match"] = ok
    summary["n_box_rows"] = len(boxes)
    summary["n_slice_rows"] = len(slices)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["# CTD A1 e2e chapter gate — merged summary", "",
             f"box rows {len(boxes)} · slice rows {len(slices)} · gate totals match A1: {ok}", ""]
    for cfg in EXPECTED:
        s = summary[cfg]; g = s["gate_totals"]
        lines.append(f"## {cfg}")
        lines.append(f"- chapters: n={g['chapters_n']} seed0={g['chapters_seed0']} "
                     f"seed_px={g['chapters_seed_px']} grown={g['chapters_grown']} "
                     f"rescued={g['chapters_rescued']} suppressed={g['chapters_suppressed']}")
        lines.append(f"- ch124: n={g['ch124_n']} seed0={g['ch124_seed0']} "
                     f"seed_px={g['ch124_seed_px']} grown={g['ch124_grown']} "
                     f"rescued={g['ch124_rescued']} suppressed={g['ch124_suppressed']}")
        lines.append(f"- match A1 expected {s['expected']}: {s['match_expected']}")
        for chapter, v in s["per_chapter"].items():
            lines.append(f"  - {chapter}: n={v['n_boxes']} seed0={v['seed0']} seed_px={v['seed_px']} "
                         f"grown={v['grown_px']} rescued={v['rescued']} suppressed={v['suppressed']}")
        lines.append("")
    (out / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))
    if not ok:
        print("MISMATCH vs A1 expected gate totals", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
