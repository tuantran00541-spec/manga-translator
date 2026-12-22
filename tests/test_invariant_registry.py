"""Invariant gate registry consistency.

Doctrine: only enforced invariant gates stay on paper. The gate set is
I-M1, I-C1, I-T2, I-R3, I-J1; each must map to a live enforcement path
and its own test module. The stacked-line merge that used to sit next
to I-T2 was disabled by the user 2026-12-16 and its implementation
deleted; no stacked-merge name may remain in app/ or scripts/ implying
the merge still runs. I-T2 itself is the overlap-duplicate invariant
and stays enforced.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# gate id -> test module that exercises its enforcement path
GATES = {
    "I-M1": "tests/test_invariant_m1.py",
    "I-C1": "tests/test_invariant_c1.py",
    "I-T2": "tests/test_invariant_t2.py",
    "I-R3": "tests/test_invariant_r3.py",
    "I-J1": "tests/test_invariant_j1.py",
}

# Names of the retired stacked-line merge. Built by concatenation so
# this file does not itself carry the tokens it bans elsewhere.
RETIRED_TOKENS = (
    "_join_" + "stacked_lines",
    "join_" + "stacked_lines",
    "lines_" + "joined",
    "STACK_" + "CENTRE",
    "STACK_" + "LETTER_GAP",
)


def test_every_invariant_gate_maps_to_a_test_module():
    for gate, module in GATES.items():
        path = ROOT / module
        assert path.is_file(), f"{gate}: missing {module}"
        assert gate in path.read_text(encoding="utf-8"), (
            f"{gate}: {module} never names its gate"
        )


def test_i_t2_overlap_invariant_is_still_enforced():
    from app.ai_mode.seams import enforce_overlap_text_invariant

    text = "Ta sẽ không tha cho ngươi đâu, đồ khốn kiếp."
    keeper = {"id": "keeper", "region": {"x1": 100, "y1": 100, "x2": 420, "y2": 220},
              "translation": text}
    dup = {"id": "dup", "region": {"x1": 380, "y1": 180, "x2": 700, "y2": 300},
           "translation": text}
    manifest = {"pages": [{"text_objects": [keeper, dup]}]}
    assert enforce_overlap_text_invariant(manifest) == [(0, "dup")]


def test_no_stacked_merge_references_remain_in_app_or_scripts():
    offenders = []
    for base in ("app", "scripts"):
        for path in sorted((ROOT / base).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            for token in RETIRED_TOKENS:
                # Identifier-boundary match: live names that merely
                # contain a retired token inside a longer identifier
                # (e.g. the detector's JOIN_..._CENTRE constant) are
                # not the retired merge.
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", source):
                    offenders.append(f"{path.relative_to(ROOT)}: {token}")
    assert offenders == [], (
        "retired stacked-merge references remain: " + "; ".join(offenders)
    )


def test_seams_mixin_prepares_balloons_under_its_real_name():
    from app.ai_mode.job_seams import AIModeSeamsMixin

    assert hasattr(AIModeSeamsMixin, "_prepare_balloons_and_bounds")
    assert not hasattr(AIModeSeamsMixin, "_join_" + "stacked_lines")
