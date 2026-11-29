#!/usr/bin/env python3
"""Stage 4 sample builder — real-manga benchmark grading.

Stratified sample from translation_responses.json (one file per run):
- per config x chapter cell: 8 regions, quotas dialogue 3 / narration 2 /
  free_text 1 / thought-or-shout 1 / other-role 1; deterministic RNG seed
  20261130; eligible = non-empty source AND non-empty translation, source
  != 'ASURASCANS.COM' (scanlator watermark, not story text).
- error-slice extras (flagged): ch337 slices 25/26/28/33 (leftover-text
  hunt fails, all configs), B-ch337 slice 20 (invalid JSON), E-ch337
  slice 53 (omitted text-object IDs), A-ch338 slice 57 (invalid JSON):
  +1 region per config from the slice if a translated region exists there
  and it is not already sampled.
- unreadable probe set (NOT judge-scored — no translation exists):
  D/E-ch338 regions present with non-empty source in the A/B/C-ch338 union
  but absent or empty-translation in D/E (cross-config diff; per-region
  unreadable IDs are NOT recorded in any artifact, so these are
  candidates, labelled as such).

Outputs: sample.json (pairs + extras + unreadable candidates + design).
"""
import json, random
from collections import defaultdict
from pathlib import Path

RUNS = Path("/home/hatch/workspace/manga-benchmark/runs")
OUT = Path("/home/hatch/workspace/manga-benchmark/grading")
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = ["A", "B", "C", "D", "E"]
CHAPTERS = ["336", "337", "338"]
SEED = 20261130

QUOTAS = [("dialogue", 3), ("narration", 2), ("free_text", 1),
          ("thought_shout", 1), ("other", 1)]


def load(run):
    p = RUNS / run / f"benchmark-{run}" / "benchmark" / run / "translation_responses.json"
    return json.load(open(p))["regions"]


def eligible(r):
    src = (r.get("source") or "").strip()
    tr = (r.get("translation") or "").strip()
    return bool(src) and bool(tr) and src != "ASURASCANS.COM"


def role_bucket(r):
    role = r.get("role")
    if role == "dialogue":
        return "dialogue"
    if role == "narration":
        return "narration"
    if role == "free_text":
        return "free_text"
    if role in ("thought", "shout"):
        return "thought_shout"
    return "other"


def main():
    rng = random.Random(SEED)
    pairs = []
    counts = {}
    for cfg in CONFIGS:
        for ch in CHAPTERS:
            run = f"{cfg}-ch{ch}"
            regs = [r for r in load(run) if eligible(r)]
            by_bucket = defaultdict(list)
            for r in regs:
                by_bucket[role_bucket(r)].append(r)
            for b in by_bucket:
                rng.shuffle(by_bucket[b])
            cell = []
            for bucket, q in QUOTAS:
                take = by_bucket[bucket][:q]
                cell.extend(take)
                by_bucket[bucket] = by_bucket[bucket][q:]
            # fill shortfalls from any remaining eligible region
            rest = [r for b in by_bucket.values() for r in b]
            rng.shuffle(rest)
            while len(cell) < 8 and rest:
                cell.append(rest.pop())
            assert len(cell) == 8, (run, len(cell))
            for r in cell:
                pairs.append({
                    "pair_id": f"{cfg}-ch{ch}-{r['id']}",
                    "config": cfg, "chapter": ch, "run": run,
                    "region_id": r["id"], "slice": r["slice"],
                    "source_page": r.get("source_page"),
                    "role": r.get("role"), "speaker": r.get("speaker"),
                    "en": (r.get("source") or "").strip(),
                    "vi": (r.get("translation") or "").strip(),
                    "sample_kind": "stratified",
                })
            counts[run] = len(cell)

    # error-slice extras
    extras_spec = []
    for cfg in CONFIGS:
        extras_spec.append((cfg, "337", [25, 26, 28, 33], "ch337-leftover-hunt-slices"))
    extras_spec += [("B", "337", [20], "B-ch337-slice20-invalid-json"),
                    ("E", "337", [53], "E-ch337-slice53-omitted-ids"),
                    ("A", "338", [57], "A-ch338-slice57-invalid-json")]
    sampled_ids = {p["region_id"] for p in pairs}
    extras = []
    for cfg, ch, slices, kind in extras_spec:
        run = f"{cfg}-ch{ch}"
        regs = [r for r in load(run) if eligible(r) and r["slice"] in slices
                and r["id"] not in sampled_ids]
        if not regs:
            extras.append({"config": cfg, "chapter": ch, "kind": kind,
                           "note": "no translated region on those slices (or already sampled)",
                           "pair_id": None})
            continue
        regs.sort(key=lambda r: (r["slice"], r["id"]))
        r = regs[0]
        sampled_ids.add(r["id"])
        extras.append({
            "pair_id": f"{cfg}-ch{ch}-{r['id']}-extra",
            "config": cfg, "chapter": ch, "run": run,
            "region_id": r["id"], "slice": r["slice"],
            "source_page": r.get("source_page"),
            "role": r.get("role"), "speaker": r.get("speaker"),
            "en": (r.get("source") or "").strip(),
            "vi": (r.get("translation") or "").strip(),
            "sample_kind": kind,
        })
    pairs.extend([e for e in extras if e.get("pair_id")])

    # unreadable probe: cross-config diff on ch338 (A/B/C union vs D/E)
    def bkey(r):
        b = r.get("box") or [0, 0, 0, 0]
        return (r.get("slice"), round((b[0] + b[2]) / 2 / 50),
                round((b[1] + b[3]) / 2 / 50))
    union = {}
    for run in ["A-ch338", "B-ch338", "C-ch338"]:
        for r in load(run):
            if (r.get("source") or "").strip():
                union.setdefault(bkey(r), r)
    unreadable = {}
    for cfg in ["D", "E"]:
        run = f"{cfg}-ch338"
        bykey = {bkey(r): r for r in load(run)}
        lost = []
        for k, r in union.items():
            m = bykey.get(k)
            if m is None or not (m.get("translation") or "").strip():
                lost.append({"config": cfg, "chapter": "338",
                             "slice": r["slice"], "role": r.get("role"),
                             "speaker": r.get("speaker"),
                             "source": (r.get("source") or "").strip()[:160],
                             "status_in_run": "ABSENT" if m is None else "EMPTY"})
        unreadable[cfg] = lost

    doc = {
        "design": {
            "seed": SEED,
            "per_cell_n": 8,
            "quotas": dict(QUOTAS),
            "eligibility": "non-empty source AND non-empty translation; "
                           "source 'ASURASCANS.COM' watermark excluded",
            "cells": "5 configs x 3 chapters = 15 cells",
            "stratified_n": 120,
            "extras_n": len([e for e in extras if e.get('pair_id')]),
            "total_judge_pairs": len(pairs),
            "unreadable_probe": "cross-config diff vs A/B/C-ch338 union; "
                "per-region unreadable IDs are NOT in any artifact, so these "
                "are candidates, not ground truth",
        },
        "counts_per_run": counts,
        "pairs": pairs,
        "extras_notes": [e for e in extras if not e.get("pair_id")],
        "unreadable_candidates": unreadable,
    }
    with open(OUT / "sample.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    print(f"stratified=120 extras={len([e for e in extras if e.get('pair_id')])} "
          f"total_pairs={len(pairs)}")
    print("unreadable candidates D:", len(unreadable["D"]), "E:", len(unreadable["E"]))
    from collections import Counter
    print("roles in sample:", Counter(p["role"] for p in pairs))
    print("per config:", Counter(p["config"] for p in pairs))


if __name__ == "__main__":
    main()
