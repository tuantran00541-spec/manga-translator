"""Validate multipass baseline arm vs localtest-full per-box seed/grown.
Usage: validate_equivalence.py MULTIPASS_BOXES.jsonl [ARM]"""
import json, os, sys
from pathlib import Path

WS = Path.home() / "workspace"
_assets = os.environ.get("CTD_ABLATION_ASSETS", "")
REF_DIR = Path(os.environ.get("CTD_EQUIV_REF", "")) if os.environ.get(
    "CTD_EQUIV_REF") else (
    Path(_assets) / "localtest-full" if _assets
    else WS / "data-phe-20261212/work/ctd-eval-rig/localtest-full")
ref = {}
for gate in ("chapters", "ch124"):
    for line in open(REF_DIR / f"{gate}.jsonl"):
        r = json.loads(line)
        ref[(gate, r["chapter"], r["slice"], r["box_idx"])] = (r["seed_px"], r["grown_px"])

path = sys.argv[1]
arm = sys.argv[2] if len(sys.argv) > 2 else "baseline"
rows = [json.loads(l) for l in open(path) if l.strip()]
rows = [r for r in rows if r["arm"] == arm]
bad = []
for r in rows:
    k = (r["gate"], r["chapter"], r["slice"], r["box_idx"])
    if k not in ref:
        bad.append((k, "missing-in-ref", None))
    elif ref[k] != (r["seed_px"], r["grown_px"]):
        bad.append((k, ref[k], (r["seed_px"], r["grown_px"])))
print(f"arm={arm} boxes={len(rows)} mismatches={len(bad)}")
for b in bad[:20]:
    print(b)
print("EQUIVALENCE", "PASS" if not bad and rows else "FAIL")
