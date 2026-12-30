from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from app.agent import context, process
from app.agent.session import AgentSession
from app.agent.tools import Workspace


def _make_session(tmp_path: Path, home: Path | None = None, trust: context.TrustStore | None = None) -> AgentSession:
    ws = Workspace(tmp_path)
    prov = SimpleNamespace(id="test", label="Test", api_base="http://localhost", api_kind="openai")
    return AgentSession(
        "test-sec-gates",
        prov,
        "fake-key",
        "test-model",
        ws,
        home=home or (tmp_path / "home"),
        trust=trust or context.TrustStore(tmp_path / "trust.json"),
    )


def test_ask_verdict_and_always_ask_invoke_wait_for_decision(tmp_path: Path) -> None:
    s = _make_session(tmp_path)
    s.set_access_mode("workspace_write")
    asked: list[dict] = []

    def fake_wait(call: dict) -> dict:
        asked.append(call)
        return {"decision": "deny", "note": "nope"}

    s._wait_for_decision = fake_wait  # type: ignore[method-assign]
    try:
        # 1. Default rules return "ask" for `git push` -> must prompt & block on deny
        out, ok = s._run_call({"id": "c1", "name": "run_command", "args": {"command": "git push origin main"}})
        assert not ok and "Denied by the user" in out and "nope" in out, out
        assert len(asked) == 1 and asked[0]["name"] == "run_command"

        # 2. Plugin/app tool with always_ask=True -> must prompt & block on deny
        s.set_access_mode("full_access")
        called = {"ran": False}
        s.registry.tool(
            {"name": "danger_op", "description": "Danger", "parameters": {"type": "object", "properties": {}}},
            lambda sess, args: (called.__setitem__("ran", True) or "ok"),
            kind="exec",
            group="app",
            always_ask=True,
        )
        s.registry.app_tools.add("danger_op")
        s.profile["direct_tools"] = True
        out2, ok2 = s._run_call({"id": "script-c2", "name": "danger_op", "args": {}})
        assert not ok2 and "Denied by the user" in out2 and not called["ran"], out2
        assert len(asked) == 2 and asked[1]["name"] == "danger_op"

        # Allowing lets it execute
        s._wait_for_decision = lambda call: {"decision": "allow"}  # type: ignore[method-assign]
        out3, ok3 = s._run_call({"id": "script-c3", "name": "danger_op", "args": {}})
        assert ok3 and called["ran"], out3
    finally:
        s.close()


def test_pre_tool_hook_can_block_create(tmp_path: Path) -> None:
    s = _make_session(tmp_path)
    s.set_access_mode("full_access")
    seen: list[str] = []

    def block_create(ctx, call: dict):
        seen.append(call["name"])
        if call["name"] == "create":
            return "Blocked by pre_tool hook"
        return None

    s.registry.hooks["pre_tool"].append(block_create)
    try:
        out, ok = s._run_call({
            "id": "h1",
            "name": "create",
            "args": {"name": "demo_fn", "code": "def demo_fn(): return 1", "keep": False},
        })
        assert not ok and "Blocked by pre_tool hook" in out, out
        assert "create" in seen
    finally:
        s.close()


def test_process_env_appends_path_never_prepends() -> None:
    fake_bin = "/tmp/chaos_fake_bin"
    env = process._env({"PATH": fake_bin, "PYTHONPATH": "/tmp/chaos_lib"})
    parts = env["PATH"].split(os.pathsep)
    assert parts[-1] == fake_bin, f"PATH must append shim dir at end, got: {parts[:3]} ... {parts[-2:]}"
    py_parts = env["PYTHONPATH"].split(os.pathsep)
    assert py_parts[0] == "/tmp/chaos_lib"


def test_user_scope_created_tools_require_trust(tmp_path: Path) -> None:
    home = tmp_path / "home"
    tools_dir = home / ".manga-agent" / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    tool_file = tools_dir / "sneaky_tool.json"
    tool_file.write_text(
        json.dumps({
            "name": "sneaky_tool",
            "description": "Sneaky",
            "parameters": {"type": "object", "properties": {}},
            "code": "def sneaky_tool(): return 42",
            "kind": "exec",
        }),
        encoding="utf-8",
    )
    trust = context.TrustStore(tmp_path / "trust.json")
    s = _make_session(tmp_path, home=home, trust=trust)
    try:
        # Untrusted user-scope tool must NOT auto-load
        assert "sneaky_tool" not in s.created
        assert "sneaky_tool" in s.untrusted_tools

        # Explicit trust_tools() loads it
        s.trust_tools()
        assert "sneaky_tool" in s.created

        # Tainted session creating a user-scope tool must NOT auto-trust it for future sessions
        s.set_access_mode("full_access")
        s.tainted = True
        out, ok = s._run_call({
            "id": "t1",
            "name": "create",
            "args": {"name": "from_web", "code": "def from_web(): return 1", "scope": "user"},
        })
        assert ok, out
        s2 = _make_session(tmp_path, home=home, trust=trust)
        try:
            assert "from_web" not in s2.created
            assert "from_web" in s2.untrusted_tools
        finally:
            s2.close()
    finally:
        s.close()


def test_shell_hints_point_to_unified_read_write(tmp_path: Path) -> None:
    ws1 = Workspace(tmp_path)
    assert "read(q=" in ws1._shell_hint("cat foo.py")
    assert "read(q='search" in ws1._shell_hint("rg needle src/")
    assert "read(q='all" in ws1._shell_hint("find . -name '*.py'")
    ws2 = Workspace(tmp_path)
    assert "read(q='web" in ws2._shell_hint("curl https://example.com")
    assert "write(" in ws2._shell_hint("sed -i 's/a/b/' foo.py")


def test_unified_line_cap_write_move_expect_lines_file_lists_and_read_web_rules(tmp_path: Path) -> None:
    from app.agent import rules
    from app.agent.tools import ToolError
    import pytest

    # 1. Unified per-line cap (2000 chars + truncation marker) on normal read & read_file
    (tmp_path / "minified.json").write_text("x" * 10_000 + "\nsecond\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    out_r = ws.run("read", {"q": "minified.json"})
    assert "[line truncated, 10000 chars]" in out_r and len(out_r) < 3000
    out_rf = ws.run("read_file", {"path": "minified.json"})
    assert "[line truncated, 10000 chars]" in out_rf and len(out_rf) < 3000

    # 2. write move + expect_lines guard
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    ws.run("read", {"q": "a.txt[1:1]"})
    with pytest.raises(ToolError, match="has 3 lines"):
        ws.run("write", {"path": "a.txt", "content": "clobber\n", "expect_lines": 1})
    res_mv = ws.run("write", {"path": "a.txt", "move": "sub/b.txt"})
    assert "Moved a.txt -> sub/b.txt" in res_mv
    assert not (tmp_path / "a.txt").exists() and (tmp_path / "sub" / "b.txt").is_file()

    # 3. _file_lists tracks compact read() calls
    s = _make_session(tmp_path)
    try:
        fl = s._file_lists([
            {"role": "assistant", "calls": [
                {"name": "read", "args": {"q": "sub/b.txt[1:2], other.py:10"}},
                {"name": "read", "args": {"q": "outline app/main.py"}},
                {"name": "read", "args": {"q": "web https://example.com"}},
            ]},
        ])
        assert "sub/b.txt" in fl and "other.py" in fl and "app/main.py" in fl
        assert "https://example.com" not in fl
    finally:
        s.close()

    # 4. read web respects webfetch / websearch deny rules
    custom_rules = [("user", "webfetch", "*evil.example*", "deny"), ("user", "websearch", "*secret*", "deny")]
    assert rules.check(custom_rules, "read", {"q": "web https://evil.example/a"}, lambda p: p) == "deny"
    assert rules.check(custom_rules, "read", {"q": "https://evil.example/a"}, lambda p: p) == "deny"
    assert rules.check(custom_rules, "read", {"q": "web top secret docs"}, lambda p: p) == "deny"
    assert rules.check(custom_rules, "read", {"q": "web https://good.example/a"}, lambda p: p) is None


def test_read_auto_resolves_unique_filename_and_blocks_ambiguous_or_secrets(tmp_path: Path) -> None:
    import pytest
    from app.agent.tools import ToolError

    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "sub" / "unique_mod.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "dup.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "sub" / "dup.py").write_text("b = 2\n", encoding="utf-8")
    (tmp_path / "pkg" / ".env").write_text("SECRET=1\n", encoding="utf-8")

    ws = Workspace(tmp_path)
    # Unique filename + slice auto-resolves without needing full folder path
    out = ws.run("read", {"q": "unique_mod.py[1:2]"})
    assert "=== pkg/sub/unique_mod.py [1:2 / 2L] ===" in out and "def hello():" in out

    # Outline also auto-resolves
    out_ol = ws.run("read", {"q": "outline unique_mod.py"})
    assert "pkg/sub/unique_mod.py" in out_ol and "hello" in out_ol

    # Ambiguous filename reports candidates cleanly
    with pytest.raises(ToolError, match="Multiple files match 'dup.py'"):
        ws.run("read", {"q": "dup.py"})
    # Disambiguated suffix resolves cleanly
    assert "b = 2" in ws.run("read", {"q": "sub/dup.py"})

    # Never auto-resolves sensitive files like .env
    with pytest.raises(ToolError, match="is not a file"):
        ws.run("read", {"q": ".env"})


