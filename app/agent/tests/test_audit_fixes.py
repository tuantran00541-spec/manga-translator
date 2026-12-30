from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent import browser, process, rules, webread, websearch
from app.agent.session import AgentSession
from app.agent.session_config import BRANCH_LOCAL
from app.agent.session_md import has_real_content
from app.agent.tools import ToolError, Workspace


def test_branch_local_includes_unified_read_write() -> None:
    assert {"read", "write", "view_image", "web_download"} <= BRANCH_LOCAL


def test_rules_blocks_range_colon_and_windows_case_and_backslashes(tmp_path: Path) -> None:
    rule_list = rules.load(tmp_path, tmp_path / ".home")
    rel = lambda p: str(p)
    assert rules.check(rule_list, "write", {"path": ".env[1:5]", "new": "x"}, rel) == "deny"
    assert rules.check(rule_list, "read", {"q": ".env:10"}, rel) == "deny"
    assert rules.check(rule_list, "read", {"q": "server.pem:1:20"}, rel) == "deny"
    assert rules.check(rule_list, "read", {"q": r"C:\Users\alice\.ssh\id_rsa"}, rel) == "deny"
    if os.name == "nt":
        assert rules.check(rule_list, "read", {"q": ".ENV"}, rel) == "deny"


def test_process_env_preserves_windows_path_casing(monkeypatch) -> None:
    monkeypatch.setattr(process, "clean_env", lambda: {"Path": r"C:\Windows\System32"})
    env = process._env({"PATH": r"C:\shim\bin"})
    if os.name == "nt":
        assert "Path" in env and "PATH" not in env
        assert env["Path"].startswith(r"C:\Windows\System32")
        assert env["Path"].endswith(r"C:\shim\bin")
        assert env["PYTHONUTF8"] == "1"


def test_write_rejects_binary_or_non_utf8_file(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    bad = tmp_path / "latin1.txt"
    bad.write_bytes(b"hello \xff\xfe world\n")
    ws.run("read", {"q": "latin1.txt"})
    with pytest.raises(ToolError, match="UTF-8"):
        ws.run("write", {"path": "latin1.txt", "old": "hello", "new": "hi"})
    assert bad.read_bytes() == b"hello \xff\xfe world\n"


def test_webread_skips_comments_and_small_main_falls_back_to_body() -> None:
    html = """
    <html><body>
      <main>Hi</main>
      <!-- SECRET PROMPT INJECTION -->
      <div><p>Real article body with plenty of useful text for the agent to read.</p></div>
    </body></html>
    """
    md = webread.to_markdown(html, base="https://example.com")
    assert "SECRET PROMPT INJECTION" not in md
    assert "Real article body" in md


def test_websearch_constraints_negated_filetype_and_site_www() -> None:
    c = websearch.constraints("fastapi -filetype:pdf site:www.example.com")
    assert c["not_types"] == ["pdf"]
    assert c["types"] == []
    kept, dropped = websearch.filter_results([
        ("A", "https://example.com:8443/doc.html", "ok"),
        ("B", "https://example.com/spec.pdf", "pdf"),
    ], c)
    assert [r[0] for r in kept] == ["A"]
    assert dropped == []


def test_browser_type_strips_quotes_after_enter_flag() -> None:
    b = browser.BrowserSession()
    captured = []
    b._call = lambda op, *args, **kw: captured.append((op, args))  # type: ignore[method-assign]
    b._run_one('type @e1 "a ; b" --enter')
    assert captured == [("type", ("@e1", "a ; b", True))]


def test_has_real_content_ignores_empty_segment_header() -> None:
    header_only = "# Session abc — segment 0002\n\n<!-- append-only; word-limit: 524000; previous: segment-0001.md -->\n\n"
    assert has_real_content(header_only) is False
    assert has_real_content(header_only + "## User · 2026\nhello\n") is True


def test_workspace_access_mode_synced_and_test_all_bare_rejected(tmp_path: Path) -> None:
    provider = SimpleNamespace(id="mock", label="Mock", api_base="https://example.invalid")
    s = AgentSession(
        "sync-test", provider, "sk-test", "mock-model", Workspace(tmp_path),
        complete=lambda *a, **kw: {"text": "ok", "calls": [], "usage": {}},
        store=tmp_path / ".sess.json", home=tmp_path / ".home",
    )
    s.set_access_mode("read_only")
    assert s.workspace.access_mode == "read_only"
    with pytest.raises(RuntimeError, match=r"/test all \["):
        s.command("/test all")


def test_clear_todos_persists_to_disk(tmp_path: Path) -> None:
    import json

    provider = SimpleNamespace(id="mock", label="Mock", api_base="https://example.invalid")
    store = tmp_path / ".sess.json"
    s = AgentSession(
        "todo-clear", provider, "sk-test", "mock-model", Workspace(tmp_path),
        complete=lambda *a, **kw: {"text": "ok", "calls": [], "usage": {}},
        store=store, home=tmp_path / ".home",
    )
    s.todos = [{"content": "Step 1", "status": "in_progress"}]
    s.save()
    assert json.loads(store.read_text(encoding="utf-8"))["todos"] == [
        {"content": "Step 1", "status": "in_progress"}
    ]
    s.clear_todos()
    assert s.todos == []
    assert json.loads(store.read_text(encoding="utf-8"))["todos"] == []
