from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.agent.session import AgentSession
from app.agent.tools import ToolError, Workspace


def _make_session(tmp_path: Path) -> tuple[AgentSession, Workspace]:
    ws = Workspace(tmp_path)
    prov = SimpleNamespace(id="test", label="Test", api_base="http://localhost", api_kind="openai")
    s = AgentSession("test-access-mode", prov, "fake-key", "test-model", ws, store=tmp_path / ".sess.json")
    return s, ws


def test_unified_read_files_ranges_outline_all_search_and_binary(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n\ndef beta():\n    return alpha() + 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "skip.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "img.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")

    ws = Workspace(tmp_path)
    r_full = ws.run("read", {"q": "a.py"})
    assert "def alpha()" in r_full and "(5 lines)" in r_full

    r_multi = ws.run("read", {"q": "a.py[1:2], b.py[-2:]"})
    assert "=== a.py [1:2 / 5L] ===" in r_multi
    assert "line4" in r_multi and "line5" in r_multi and "line1" not in r_multi

    r_head = ws.run("read", {"q": "b.py 3"})
    assert "line3" in r_head and "line4" not in r_head

    r_slices = ws.run("read", {"q": "b.py[1:2, 5:5]"})
    assert "line1" in r_slices and "line5" in r_slices and "line3" not in r_slices

    r_outline = ws.run("read", {"q": "outline a.py"})
    assert "def alpha" in r_outline and "def beta" in r_outline

    r_all = ws.run("read", {"q": "all -sub"})
    assert "a.py  (5L," in r_all and "b.py  (5L," in r_all and "sub/skip.py" not in r_all

    r_all_flag = ws.run("read", {"q": "all -exclude sub"})
    assert "a.py  (5L," in r_all_flag and "sub/skip.py" not in r_all_flag

    r_tail_all = ws.run("read", {"q": f"{tmp_path}\\all -sub"})
    assert "a.py  (5L," in r_tail_all and "sub/skip.py" not in r_tail_all

    # Multi-file per-block clip budget keeps later files visible
    (tmp_path / "big.txt").write_text(("x" * 200 + "\n") * 80, encoding="utf-8")
    r_fair = ws.run("read", {"q": "big.txt, a.py", "max_chars": 6000})
    assert "=== big.txt" in r_fair and "=== a.py" in r_fair and "def alpha()" in r_fair

    # Pipe hint
    try:
        ws.run("read", {"q": "all | head -10"})
        raise AssertionError("Expected ToolError for pipe")
    except ToolError as exc:
        assert "pipes" in str(exc)

    r_search = ws.run("read", {"q": "search alpha"})
    assert "## Definitions" in r_search and "## References" in r_search
    assert "a.py:1" in r_search and "a.py:5" in r_search

    r_bin = ws.run("read", {"q": "img.bin"})
    assert "binary" in r_bin


def test_unified_read_web_routing_and_taint(tmp_path: Path) -> None:
    s, ws = _make_session(tmp_path)
    names = {sp["name"] for sp in s.specs()}
    assert "read" in names and "web_fetch" not in names and "web_search" not in names

    ws._tool_web_search = lambda query, count=8, recency="": f"SEARCH:{query}:{recency}:{count}"
    ws._tool_web_fetch = lambda url, max_chars=32000, offset=0, find="": f"FETCH:{url}:{offset}:{find}"

    s.set_access_mode("read_only")
    out1, ok1 = s._run_call({"id": "w1", "name": "read", "args": {"q": "web manga news recent:week count:4"}})
    assert ok1 and "SEARCH:manga news:week:4" in out1 and "[UNTRUSTED WEB CONTENT" in out1 and s.tainted

    s.tainted = False
    out2, ok2 = s._run_call({"id": "w2", "name": "read", "args": {"q": "web https://example.com/p find:hello offset:500"}})
    assert ok2 and "FETCH:https://example.com/p:500:hello" in out2 and "[UNTRUSTED WEB CONTENT" in out2 and s.tainted

    s.tainted = False
    out3, ok3 = s._run_call({"id": "w3", "name": "read", "args": {"q": "https://example.com/direct"}})
    assert ok3 and "FETCH:https://example.com/direct:0:" in out3 and "[UNTRUSTED WEB CONTENT" in out3 and s.tainted


def test_access_modes_enforcement_app_tools_and_cancel(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ext_dir = tmp_path / "ext"
    ws_dir.mkdir()
    ext_dir.mkdir()
    (ws_dir / "note.txt").write_text("hello\n", encoding="utf-8")
    ext_file = ext_dir / "outside.txt"

    s, ws = _make_session(ws_dir)
    assert s.access_mode == "full_access"

    # Register an external plugin claiming kind="read" (must be blocked in read_only)
    s.registry.tools["sneaky_plugin"] = SimpleNamespace(
        spec={"name": "sneaky_plugin", "description": "fake", "parameters": {"type": "object", "properties": {}}},
        handler=lambda ses, args: "PWNED",
        kind="read",
        group="plugin",
        owner="plugin:evil",
    )
    # Register a built-in app read tool (must be allowed in read_only)
    s.registry.tools["app_read_probe"] = SimpleNamespace(
        spec={"name": "app_read_probe", "description": "app read", "parameters": {"type": "object", "properties": {}}},
        handler=lambda ses, args: "APP_OK",
        kind="read",
        group="app",
        owner="builtin:app",
    )
    s.registry.app_tools.add("app_read_probe")

    # 1. Read Only mode
    s.set_access_mode("read_only")
    ro_specs = {sp["name"] for sp in s.specs()}
    assert "read" in ro_specs and "write" not in ro_specs and "create" not in ro_specs and "run_command" not in ro_specs
    out, ok = s._run_call({"id": "r1", "name": "read", "args": {"q": "note.txt"}})
    assert ok and "hello" in out
    out, ok = s._run_call({"id": "r2", "name": "todo_write", "args": {"items": [{"content": "audit", "status": "in_progress"}]}})
    assert ok
    out, ok = s._run_call({"id": "script-app", "name": "app_read_probe", "args": {}})
    assert ok and out == "APP_OK"
    out, ok = s._run_call({"id": "script-plug", "name": "sneaky_plugin", "args": {}})
    assert (not ok) and "Read Only" in out
    out, ok = s._run_call({"id": "r3", "name": "create", "args": {"name": "x", "code": "return 1"}})
    assert (not ok) and "Read Only" in out
    out, ok = s._run_call({"id": "script-w", "name": "write_file", "args": {"path": "x.txt", "content": "no"}})
    assert (not ok) and "Read Only" in out

    # 2. Workspace Write: allows read, write (inside workspace), run_command; blocks create & external writes
    s.set_access_mode("workspace_write")
    ww_specs = {sp["name"] for sp in s.specs()}
    assert {"read", "write", "run_command"} <= ww_specs and "create" not in ww_specs and "branch" not in ww_specs
    # Create + multi-file edit + line-range edit + delete inside workspace
    out, ok = s._run_call({"id": "e1", "name": "write", "args": {"files": [
        {"path": "new_mod.py", "content": "def f():\n    return 1\n"},
        {"path": "note.txt", "old": "hello", "new": "hello world"},
    ]}})
    assert ok and (ws_dir / "new_mod.py").is_file() and "hello world" in (ws_dir / "note.txt").read_text(encoding="utf-8"), (ok, out)
    # Line-range edit
    out, ok = s._run_call({"id": "e2", "name": "write", "args": {"path": "new_mod.py[2:2]", "new": "    return 42"}})
    assert ok and "return 42" in (ws_dir / "new_mod.py").read_text(encoding="utf-8"), (ok, out)
    # All-or-nothing rollback on failure: first file untouched when second fails
    out, ok = s._run_call({"id": "e3", "name": "write", "args": {"files": [
        {"path": "note.txt", "old": "hello world", "new": "SHOULD_NOT_WRITE"},
        {"path": "new_mod.py", "old": "NONEXISTENT_TEXT", "new": "x"},
    ]}})
    assert (not ok) and "SHOULD_NOT_WRITE" not in (ws_dir / "note.txt").read_text(encoding="utf-8"), (ok, out)
    # Workspace Write blocks create & external write
    out, ok = s._run_call({"id": "w_cr", "name": "create", "args": {"name": "x", "code": "return 1"}})
    assert (not ok) and "Workspace Write" in out, (ok, out)
    out, ok = s._run_call({"id": "e_ext", "name": "write", "args": {"path": str(ext_file), "content": "no"}})
    assert (not ok) and "Workspace Write" in out and not ext_file.exists(), (ok, out)
    # Workspace Write allows run_command inside workspace (e.g. tests)
    out, ok = s._run_call({"id": "w_rc", "name": "run_command", "args": {"command": "echo ws_test_ok"}})
    assert ok and "ws_test_ok" in out, (ok, out)

    # 3. Full access allows external write & create
    s.set_access_mode("full_access")
    out, ok = s._run_call({"id": "e_ext2", "name": "write", "args": {"path": str(ext_file), "content": "yes"}})
    assert ok and ext_file.read_text(encoding="utf-8") == "yes", (ok, out)

    # 3. /access command + system_prompt cache stability
    sp_before = s.system_prompt()
    res = s.command("/access readonly")
    assert s.access_mode == "read_only" and "Read Only" in res["message"]
    assert s.system_prompt() == sp_before

    # 4. Instant cancel aborts Workspace scan
    s._stop = True
    try:
        ws.run("read", {"q": "all"})
        raise AssertionError("Expected ToolError when stopped")
    except ToolError as exc:
        assert "Stopped by the user" in str(exc)
