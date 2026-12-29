from __future__ import annotations

from pathlib import Path

import pytest

from app.agent.browser import READ_ONLY_BROWSER_COMMANDS, _validate_url, parse_steps, step_command
from app.agent.tools import ToolError, Workspace


def test_parse_steps_quoted_semicolon_is_literal() -> None:
    steps = parse_steps('type @e1 "hello ; click @e3" ; click @e2')
    assert steps == ['type @e1 "hello ; click @e3"', "click @e2"]
    assert [step_command(s) for s in parse_steps("open https://x.test ; hover @e1")] == ["open", "hover"]
    assert "hover" not in READ_ONLY_BROWSER_COMMANDS
    assert "close" not in READ_ONLY_BROWSER_COMMANDS
    assert "tab" not in READ_ONLY_BROWSER_COMMANDS
    assert "reload" not in READ_ONLY_BROWSER_COMMANDS


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/admin", "http://10.0.0.1/", "http://192.168.1.1/",
    "http://[::1]/", "http://0.0.0.0/", "http://[::ffff:127.0.0.1]/",
    "http://2130706433/", "http://0x7f000001/", "http://017700000001/",
    "http://127.1/", "http://metadata.google.internal/", "http://localhost:8000/",
    "http://foo.local/", "http://169.254.169.254/latest/meta-data/",
    "file:///etc/passwd", "javascript:alert(1)", "data:text/html,hi",
])
def test_validate_url_blocks_private_and_schemes(url: str) -> None:
    with pytest.raises(ValueError):
        _validate_url(url)


def test_validate_url_allow_local_opt_in() -> None:
    assert _validate_url("http://127.0.0.1:8000/", allow_local=True).startswith("http://127.0.0.1")
    assert _validate_url("example.com/docs").startswith("https://example.com")


def test_read_write_containment_by_access_mode(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (tmp_path / "outside.txt").write_text("OUTSIDE", encoding="utf-8")
    (ws_dir / "inside.txt").write_text("INSIDE", encoding="utf-8")
    ws = Workspace(ws_dir)
    ws.access_mode = "read_only"
    assert "INSIDE" in ws.run("read", {"q": "inside.txt"})
    with pytest.raises(ToolError):
        ws.run("read", {"q": "../outside.txt"})
    with pytest.raises(ToolError):
        ws.run("read", {"q": str(tmp_path / "outside.txt")})
    (ws_dir / "link.txt").symlink_to(tmp_path / "outside.txt")
    with pytest.raises(ToolError):
        ws.run("read", {"q": "link.txt"})
    ws.access_mode = "workspace_write"
    with pytest.raises(ToolError):
        ws.run("write", {"path": "../evil.txt", "content": "x"})
    ws.access_mode = "full_access"
    assert "OUTSIDE" in ws.run("read", {"q": "../outside.txt"})


def test_secret_files_blocked_below_full_access(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("KEY=secret", encoding="utf-8")
    (tmp_path / ".env.example").write_text("KEY=", encoding="utf-8")
    ws = Workspace(tmp_path)
    ws.access_mode = "read_only"
    with pytest.raises(ToolError):
        ws.run("read", {"q": ".env"})
    assert "KEY=" in ws.run("read", {"q": ".env.example"})


def test_write_duplicate_targets_rejected(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    with pytest.raises(ToolError):
        ws.run("write", {"files": [
            {"path": "a.txt", "content": "one"},
            {"path": "./a.txt", "content": "two"},
        ]})
    assert not (tmp_path / "a.txt").exists()


def test_read_comma_filename_and_huge_range(tmp_path: Path) -> None:
    (tmp_path / "a,b.txt").write_text("comma-name", encoding="utf-8")
    ws = Workspace(tmp_path)
    assert "comma-name" in ws.run("read", {"q": "a,b.txt"})
    big = tmp_path / "big.log"
    with big.open("w", encoding="utf-8") as fh:
        fh.write("first\nsecond\n")
        for i in range(200_000):
            fh.write(f"line {i}\n")
    out = ws.run("read", {"q": "big.log[1:2]"})
    assert "first" in out and "second" in out


def test_search_regex_timeout_not_hang(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a" * 5000 + "b\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    out = ws.run("read", {"q": "search (a+)+$"})
    assert isinstance(out, str)


def test_command_card_classes_distinct() -> None:
    root = Path(__file__).resolve().parents[3]
    css = (root / "app/static/css/app.css").read_text(encoding="utf-8")
    js = (root / "app/static/js/agent.js").read_text(encoding="utf-8")
    assert css.count(".agent-cmd-card {") == 1
    assert "agent-run-card" in css and "agent-run-card" in js


def test_rules_cover_one_door_tools():
    from app.agent import rules
    path_of = lambda p: str(p or ".")
    assert rules.check(rules._DEFAULT_RULES, "read", {"q": ".env"}, path_of) == "deny"
    assert rules.check(rules._DEFAULT_RULES, "read", {"q": ".env.example"}, path_of) != "deny"
    assert rules.check(rules._DEFAULT_RULES, "write", {"path": ".git/hooks/pre-commit"}, path_of) == "deny"
    assert rules.check(rules._DEFAULT_RULES, "write", {"files": [{"path": "x.pem"}]}, path_of) == "deny"
    assert rules.check(rules._DEFAULT_RULES, "view_image", {"path": "id_rsa.png"}, path_of) == "deny"
    from app.agent.tools import SPECS
    for spec in SPECS:
        assert spec["name"] in rules.CATEGORY, spec["name"]


def test_targets_coerces_json_string_files(tmp_path):
    from app.agent.tools import Workspace
    ws = Workspace(tmp_path)
    out = ws.targets("write", {"files": '[{"path": "/tmp/outside.txt", "content": "x"}]'})
    assert [str(p) for p in out] == ["/tmp/outside.txt"]


def test_view_image_rejects_fake_png(tmp_path):
    from app.agent.tools import Workspace, ToolError
    (tmp_path / "x.png").write_text("SECRET", encoding="utf-8")
    ws = Workspace(tmp_path)
    try:
        ws._tool_view_image("x.png")
        raise AssertionError("fake png accepted")
    except ToolError as exc:
        assert "magic" in str(exc)


def test_session_md_forged_state_cannot_traverse(tmp_path):
    from app.agent.session_md import SessionMarkdown
    store = SessionMarkdown(tmp_path, "test-session")
    store.index_path.write_text(
        '## <!-- session-md-state {"synced":[],"compact":"../secret.txt","compact_sources":["segment-0001.md","../../etc/passwd"]} -->',
        encoding="utf-8")
    store2 = SessionMarkdown(tmp_path, "test-session")
    assert store2._compact_name == ""
    assert store2._compact_sources == {"segment-0001.md"}
