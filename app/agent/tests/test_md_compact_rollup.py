from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.agent.session import AgentSession
from app.agent.tools import Workspace


def test_md_compact_rollup_preserves_prior_compact_after_segment_deletion(tmp_path: Path) -> None:
    calls: list[list[dict]] = []

    def fake_complete(provider, api_key, model, messages, *, tools=None, **kw):
        calls.append(messages)
        user_text = str(messages[-1].get("content") or "")
        if "Merge the prior compact" in user_text:
            # Verify prior compact memory AND new segment extract are both in the merge input
            assert "DECISION_SEG1_ALPHA" in user_text
            assert "DECISION_SEG2_BETA" in user_text
            return {"text": "MERGED: DECISION_SEG1_ALPHA + DECISION_SEG2_BETA", "calls": [], "usage": {}}
        if '<source file="segment-0001.md">' in user_text:
            return {"text": "Decisions: DECISION_SEG1_ALPHA", "calls": [], "usage": {}}
        if '<source file="segment-0002.md">' in user_text:
            return {"text": "Decisions: DECISION_SEG2_BETA", "calls": [], "usage": {}}
        return {"text": "Decisions: OTHER", "calls": [], "usage": {}}

    provider = SimpleNamespace(id="mock", label="Mock", api_base="https://example.invalid")
    s = AgentSession(
        "rollup-test",
        provider,
        "sk-test",
        "mock-model",
        Workspace(tmp_path),
        complete=fake_complete,
        store=tmp_path / "rollup-test.json",
        home=tmp_path / ".home",
    )
    assert s.session_md is not None

    # Turn 1 content in segment-0001.md
    s.history.append({"role": "user", "content": "Decide DECISION_SEG1_ALPHA for app/foo.py:10", "from_user": True})
    res1 = s.md_compact()
    first_compact = Path(res1["path"])
    assert first_compact.is_file()
    assert "DECISION_SEG1_ALPHA" in first_compact.read_text(encoding="utf-8")
    assert res1["rolled_up"] is False
    assert len(calls) == 1  # only 1 extract call for segment-0001

    # Delete old sealed segment-0001.md (just like /md_compact del segment-0001.md)
    s.session_md.delete_file("segment-0001.md")
    assert s.session_md.has_deleted_sources() is True

    # Add new content to segment-0002.md
    s.history.append({"role": "user", "content": "Decide DECISION_SEG2_BETA for app/bar.py:20", "from_user": True})
    calls.clear()
    res2 = s.md_compact()
    second_compact = Path(res2["path"])
    assert second_compact.is_file()
    assert second_compact != first_compact
    assert res2["rolled_up"] is True
    assert res2["extracted_segments"] == 1  # only extracted segment-0002, did NOT re-extract old segments
    assert len(calls) == 2  # 1 extract (segment-0002) + 1 merge (prior compact + segment-0002)

    body2 = second_compact.read_text(encoding="utf-8")
    assert "DECISION_SEG1_ALPHA" in body2
    assert "DECISION_SEG2_BETA" in body2
    assert f"Rolled up from: {first_compact.name}" in body2
    assert f"{first_compact.name} (prior compact)" in body2
