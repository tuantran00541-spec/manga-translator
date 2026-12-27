from __future__ import annotations

import hashlib
from pathlib import Path

from app.agent.session import AgentSessionManager
from app.agent.session_md import SessionMarkdown, word_count
from app.agent.tools import Workspace


class Provider:
    id = "test"
    label = "Test"


def words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


def test_long_session_rollover_sealed_immutable_and_resume(tmp_path):
    root = tmp_path / "session.md"
    store = SessionMarkdown(root, "abc123", limit=600)
    history = []
    for turn in range(30):
        history.append({"role": "user", "content": f"Decision {turn}: keep 42% at app/agent/session_loop.py:{100 + turn} " + words(f"u{turn}_", 90), "from_user": True})
        history.append({"role": "assistant", "content": f"Done {turn} commit abc{turn:04d} " + words(f"a{turn}_", 90), "calls": []})
        history.append({"role": "tool", "id": f"t{turn}", "name": "grep_src", "content": words(f"tool{turn}_", 90)})
    info = store.sync_history(history)
    segments = sorted(root.glob("segment-*.md"))
    assert info["segments"] >= 8
    assert info["rollovers"] >= 7
    assert all(word_count(p.read_text()) <= 620 for p in segments)
    sealed_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in segments[:-1]}

    # Syncing the same history again is a no-op; sealed files never change.
    again = store.sync_history(history)
    assert again["appended"] == 0
    assert sealed_hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in segments[:-1]}

    # Resume after restart: fingerprints/index survive, new work appends only.
    resumed = SessionMarkdown(root, "abc123", limit=600)
    assert resumed.status()["segments"] == info["segments"]
    history.append({"role": "user", "content": "Resume decision: preserve 99.5% and app/agent/session_md.py:1", "from_user": True})
    resumed_info = resumed.sync_history(history)
    assert resumed_info["appended"] == 1
    assert sealed_hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in segments[:-1]}

    listing = resumed.listing()
    assert "★ LATEST" in listing
    assert "raw" in listing
    assert "tok" in listing
    assert resumed.status()["files"][-1]["latest"] is True
    packet = resumed.lazy_packet()
    assert "★ LATEST" in packet
    assert 'latest="segment-' in packet
    # Segment chain rides append-only until /md_compact covers it: that is
    # what keeps prefix cache alive across rollover.
    assert "u0_0" in packet
    assert "Resume decision" in packet


def test_single_huge_item_splits_across_segments(tmp_path):
    store = SessionMarkdown(tmp_path / "s.md", "huge", limit=500)
    info = store.sync_history([{"role": "tool", "id": "x", "name": "read_file", "content": words("w", 2400)}])
    assert info["segments"] >= 5
    assert all(word_count(p.read_text()) <= 520 for p in sorted((tmp_path / "s.md").glob("segment-*.md")))


def make_session(tmp_path, complete):
    home = tmp_path / "home"
    ws_root = tmp_path / "ws"
    home.mkdir()
    ws_root.mkdir()
    mgr = AgentSessionManager(store_dir=tmp_path / "store", home=home)
    session = mgr.create(Provider(), "k", "m", Workspace(ws_root), complete=complete,
                         session_id="abc123def456")
    return mgr, session


def test_md_compact_multiple_times_preserves_originals_and_lazy_packet(tmp_path):
    calls = []

    def complete(provider, key, model, messages, tools=None, **kwargs):
        calls.append(messages)
        return {"text": "Decisions: keep 42% at app/agent/session_loop.py:123; OPEN: verify 99.5%.",
                "calls": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 2}}

    mgr, session = make_session(tmp_path, complete)
    try:
        session.history = [
            {"role": "user", "content": "Decision: keep 42% at app/agent/session_loop.py:123", "from_user": True},
            {"role": "assistant", "content": "Done, OPEN verify 99.5%", "calls": []},
        ]
        session._sync_session_md()
        root = session.session_md.root
        originals = {p.name: p.read_bytes() for p in root.glob("segment-*.md")}
        first = session.md_compact("keep numbers")
        second = session.md_compact("keep numbers again")
        assert Path(first["path"]).is_file()
        assert Path(second["path"]).is_file()
        assert first["path"] != second["path"]
        assert originals == {p.name: p.read_bytes() for p in root.glob("segment-*.md")}
        compact_text = Path(second["path"]).read_text()
        assert "Provenance" in compact_text
        assert "app/agent/session_loop.py:123" in compact_text
        assert "42%" in compact_text
        packet = session._lazy_history()[0]["content"]
        assert "compact_derivative" in packet
        assert "keep 42%" in packet
        assert session.snapshot()["session_md"]["compact"] == Path(second["path"]).name
        assert "compacted" in session.session_md.listing()
        assert session.snapshot()["session_md"]["files"][-1]["compacted"] is True
        assert calls  # model really scanned the Markdown
    finally:
        session.close()
        mgr.close_all()


def test_md_compact_command_is_registered(tmp_path):
    mgr, session = make_session(tmp_path, lambda *a, **k: {"text": "x", "calls": []})
    try:
        assert "md_compact" in session._builtin_commands()
    finally:
        session.close()
        mgr.close_all()


def test_current_request_not_duplicated_after_rollover(tmp_path):
    mgr, session = make_session(tmp_path, lambda *a, **k: {"text": "x", "calls": []})
    try:
        session.session_md.limit = 6000
        session.history = [
            {"role": "user", "content": "CURRENT TASK MD-CHECK-42 " + words("old", 7000), "from_user": True},
            {"role": "tool", "id": "t", "name": "grep_src", "content": words("new", 3000)},
        ]
        packet = session._lazy_history()[0]["content"]
        # Request is inside the segment chain, so no volatile duplicate pin.
        assert "<current_request>" not in packet
        assert packet.count("CURRENT TASK MD-CHECK-42") == 1
        assert session.session_md.status()["segments"] >= 2
    finally:
        session.close(); mgr.close_all()


def test_lazy_packet_extends_previous_packet_prefix(tmp_path):
    """Cache shape: each step extends the previous packet, volatile tail last."""
    root = tmp_path / "cache.md"
    store = SessionMarkdown(root, "cache123", limit=6000)
    history = [{"role": "user", "content": "Task CACHE-42 " + words("u", 200), "from_user": True}]
    store.sync_history(history)
    first = store.lazy_packet()
    history.append({"role": "assistant", "content": "Working " + words("a", 200), "calls": []})
    history.append({"role": "tool", "id": "t1", "name": "grep_src", "content": words("tool", 200)})
    store.sync_history(history)
    second = store.lazy_packet()
    # Everything before the volatile tail of packet 1 is a prefix of packet 2:
    # divergence may only start at packet 1's closing active tag / index.
    cut = first.index("</segment>")
    assert second.startswith(first[:cut])
    assert "<index>" not in second
    assert "previous_segment_bridge" not in second


def test_header_frozen_across_session(tmp_path):
    mgr, session = make_session(tmp_path, lambda *a, **k: {"text": "x", "calls": []})
    try:
        session._new_request("go")
        system1, specs1 = session._header()
        session._create({"name": "cacheprobe", "code": "def cacheprobe():\n    return 1\n"})
        system2, specs2 = session._header()
        assert system1 == system2
        assert [s["name"] for s in specs1] == [s["name"] for s in specs2]
        # Header stays frozen across requests too (session-lifetime);
        # the new tool is callable by name without rewriting specs.
        session._new_request("again")
        system3, specs3 = session._header()
        assert system3 == system1
        assert [s["name"] for s in specs3] == [s["name"] for s in specs1]
        assert "job_output" in [s["name"] for s in specs3]
        assert "goal_done" in [s["name"] for s in specs3]
    finally:
        session.close(); mgr.close_all()


def test_packet_prefix_survives_rollover(tmp_path):
    """Rollover must only append: packet after sealing extends packet before."""
    root = tmp_path / "roll.md"
    store = SessionMarkdown(root, "roll123", limit=600)
    history = [{"role": "user", "content": "Task " + words("u", 400), "from_user": True}]
    store.sync_history(history)
    first = store.lazy_packet()
    history.append({"role": "tool", "id": "t", "name": "grep_src", "content": words("tool", 500)})
    info = store.sync_history(history)
    assert info["rollovers"] >= 1
    second = store.lazy_packet()
    cut = first.index("</segment>")
    assert second.startswith(first[:cut])


def test_cache_request_stats_min_median_p95(tmp_path):
    mgr, session = make_session(tmp_path, lambda *a, **k: {"text": "x", "calls": []})
    try:
        for prompt, cached in [(1000, 0), (1000, 500), (1000, 950), (1000, 990)]:
            session._record_cache_request("step", {"prompt_tokens": prompt, "cached_tokens": cached})
        stats = session._stats()
        assert stats["cache_requests"] == 4
        assert stats["cache_min_pct"] == 0.0
        assert stats["cache_median_pct"] == 95.0
        assert stats["cache_p95_pct"] == 99.0
        assert stats["cache_below_90"] == 2
        assert stats["cache_below_95"] == 2
    finally:
        session.close(); mgr.close_all()
