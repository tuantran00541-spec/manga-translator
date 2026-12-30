from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from app.agent.session import AgentSession
from app.agent.tools import Workspace


def _make_session(tmp_path: Path) -> AgentSession:
    provider = SimpleNamespace(id="mock", label="Mock", api_base="https://example.invalid")
    return AgentSession(
        "test-slash-mode",
        provider,
        "sk-test",
        "mock-model",
        Workspace(tmp_path),
        complete=lambda *a, **kw: {"text": "ok", "calls": [], "usage": {}},
        store=tmp_path / ".sess.json",
        home=tmp_path / ".home",
    )


def test_slash_test_parse_add_remove_aliases_and_persist(tmp_path: Path) -> None:
    s = _make_session(tmp_path)
    assert s.test_blocked == []
    assert "tắt" in s.command("/test")["message"]

    res = s.command("/test -pytest, git, plan")
    assert s.test_blocked == ["pytest", "git", "todo_write"]
    assert "pytest" in res["message"] and "git" in res["message"] and "todo_write" in res["message"]

    # Snapshot exposes test_blocked and save/restore preserves it
    assert s.snapshot()["test_blocked"] == ["pytest", "git", "todo_write"]
    saved = json.loads((tmp_path / ".sess.json").read_text(encoding="utf-8"))
    s2 = _make_session(tmp_path)
    s2.restore(saved)
    assert s2.test_blocked == ["pytest", "git", "todo_write"]

    # Unblock one item with +
    s.command("/test +git")
    assert s.test_blocked == ["pytest", "todo_write"]

    # Off clears all
    s.command("/test off")
    assert s.test_blocked == []

    # Preset /test on
    s.command("/test on")
    assert s.test_blocked == ["pytest", "git", "todo_write"]


def test_slash_test_blocks_tools_shell_and_create(tmp_path: Path) -> None:
    s = _make_session(tmp_path)
    s.set_access_mode("workspace_write")
    s.command("/test -pytest, git, plan")

    # Direct tool block (todo_write via 'plan' alias)
    out, ok = s._run_call({"id": "c1", "name": "todo_write", "args": {"items": [{"text": "x", "status": "in_progress"}]}})
    assert not ok
    assert "Blocked by /test (-todo_write)" in out

    # Shell command block: python -m pytest and git status
    out, ok = s._run_call({"id": "c2", "name": "run_command", "args": {"command": "python -m pytest -q"}})
    assert not ok
    assert "Blocked by /test (-pytest)" in out

    out, ok = s._run_call({"id": "c3", "name": "run_command", "args": {"command": "git status --short"}})
    assert not ok
    assert "Blocked by /test (-git)" in out

    # Unblocked command still runs cleanly
    out, ok = s._run_call({"id": "c4", "name": "run_command", "args": {"command": "echo hi-test"}})
    assert ok
    assert "hi-test" in out

    # Full access create() cannot sneak pytest
    s.set_access_mode("full_access")
    out, ok = s._run_call({"id": "c5", "name": "create", "args": {"name": "step", "code": "return tools.run_command(command='pytest -q')"}})
    assert not ok
    assert "Blocked by /test (-pytest)" in out

    # After /test off, todo_write works again
    s.command("/test off")
    s.set_access_mode("workspace_write")
    out, ok = s._run_call({"id": "c6", "name": "todo_write", "args": {"items": [{"text": "x", "status": "in_progress"}]}})
    assert ok


def test_slash_test_all_whitelist_mode(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("xin chao\n", encoding="utf-8")
    s = _make_session(tmp_path)
    s.set_access_mode("workspace_write")

    res = s.command("/test all [read, browser]")
    assert s.test_allowed == ["read", "browser"]
    assert s.test_blocked == []
    assert "read" in res["message"] and "browser" in res["message"]
    assert s.snapshot()["test_allowed"] == ["read", "browser"]

    # Persist & restore
    saved = json.loads((tmp_path / ".sess.json").read_text(encoding="utf-8"))
    s2 = _make_session(tmp_path)
    s2.restore(saved)
    assert s2.test_allowed == ["read", "browser"]

    # Allowed tool works
    out, ok = s._run_call({"id": "w1", "name": "read", "args": {"q": "hello.txt"}})
    assert ok
    assert "xin chao" in out

    # Non-whitelisted tools are blocked
    out, ok = s._run_call({"id": "w2", "name": "run_command", "args": {"command": "echo hi"}})
    assert not ok
    assert "Blocked by /test all [read, browser]" in out

    out, ok = s._run_call({"id": "w3", "name": "todo_write", "args": {"items": [{"text": "x", "status": "in_progress"}]}})
    assert not ok
    assert "Blocked by /test all [read, browser]" in out

    # Empty brackets blocks all tools
    s.command("/test all []")
    assert s.test_allowed == []
    out, ok = s._run_call({"id": "w4", "name": "read", "args": {"q": "hello.txt"}})
    assert not ok
    assert "Blocked by /test all []" in out

    # /test off restores everything
    s.command("/test off")
    assert s.test_allowed is None
    out, ok = s._run_call({"id": "w5", "name": "read", "args": {"q": "hello.txt"}})
    assert ok

    # Inline prompt right after [read, browser] sets whitelist and sends prompt immediately
    sent_texts: list[str] = []
    s.send = lambda text, **kw: (sent_texts.append(text), False)[1]  # type: ignore[method-assign]
    r = s.command("/test all [read, browser] test tính năng")
    assert r == {"sent": True}
    assert s.test_allowed == ["read", "browser"]
    assert sent_texts == ["test tính năng"]


def test_full_access_exposes_run_command_and_create_works_in_test_whitelist(tmp_path: Path) -> None:
    s = _make_session(tmp_path)
    s.set_access_mode("full_access")
    spec_names = {sp["name"] for sp in s.specs()}
    assert "run_command" in spec_names
    assert "create" in spec_names

    s.command("/test all [create, run_command]")
    # Direct run_command works in full_access
    out, ok = s._run_call({"id": "fa1", "name": "run_command", "args": {"command": "echo full-ok"}})
    assert ok and "full-ok" in out

    # One-off create tool executes without being blocked by /test all [create, run_command]
    out, ok = s._run_call({
        "id": "fa2",
        "name": "create",
        "args": {
            "name": "probe_add",
            "code": "def probe_add(n: int = 21):\n    return {'doubled': n * 2}",
            "args": {"n": 21},
            "keep": False,
        },
    })
    assert ok
    assert "42" in out
    assert "Blocked by /test" not in out



