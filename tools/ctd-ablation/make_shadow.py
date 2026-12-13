"""Generate shadow copies of kiuyha_detector.py with inline edits:
gate60: periodic threshold 0.60 -> 0.85 (2 sites, negative control)
bridge: bridge-suppression drop disabled (drop_bridge.add -> pass)"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "appcopy-pin/app/detector/kiuyha_detector.py"
src = SRC.read_text()

g = src.replace("score < 0.60 and _is_periodic_pattern_texture",
                "score < 0.85 and _is_periodic_pattern_texture")
assert g != src and g.count("0.85 and _is_periodic") == 2
d = HERE / "shadow" / "gate60"; d.mkdir(parents=True, exist_ok=True)
(d / "kiuyha_detector.py").write_text(g)

b = src.replace("                    drop_bridge.add(i)",
                "                    pass  # bridge suppression OFF (ablation)")
assert b != src
d = HERE / "shadow" / "bridge"; d.mkdir(parents=True, exist_ok=True)
(d / "kiuyha_detector.py").write_text(b)
print("shadow copies written")
