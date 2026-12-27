"""Regression tests for /translator mode (added 2026-12-26, first tested 2026-12-27)."""
import pytest

from app.agent.session import AgentSessionManager
from app.agent.tools import Workspace
from app.ai_providers import PROVIDERS


def _session(tmp_path):
    home = tmp_path / "home"; home.mkdir()
    root = tmp_path / "ws"; root.mkdir()
    manager = AgentSessionManager(tmp_path / "store", home=home)
    def complete(provider, key, model, messages, *, tools):
        return {"text": "ok", "calls": [], "reasoning": "",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    return manager.create(PROVIDERS["openai"], "k", "m", Workspace(root), complete=complete)


def test_translator_toggle_and_bad_arg(tmp_path):
    s = _session(tmp_path)
    assert "/translator" in s.command("/help")["message"]
    assert "Đã bật Translator Mode" in s.command("/translator on")["message"]
    assert s.translator_mode is True
    with pytest.raises(Exception, match="Dùng /translator"):
        s.command("/translator bogus")
    assert s.translator_mode is True  # bad arg must not flip the mode
    assert "Đã tắt Translator Mode" in s.command("/translator")["message"]
    assert "Đã bật Translator Mode" in s.command("/translator bật")["message"]
    assert "Đã tắt Translator Mode" in s.command("/translator tắt")["message"]


def test_translator_specs_are_app_only(tmp_path):
    s = _session(tmp_path)
    s.command("/translator on")
    names = {row["name"] for row in s.specs()}
    assert "app_chapters" in names
    assert names <= {n for n in names if n.startswith("app_")} | {"view_image", "ask_user"}
    assert not names & {"create", "branch", "adopt", "run_command", "read_file", "edit_file"}
    # A plugin registering an app_* name must not ride into Translator Mode.
    s.registry.tool({"name": "app_evil", "description": "x",
                     "parameters": {"type": "object", "properties": {}}},
                    lambda session, args: "pwned", kind="exec", group="plugin-x")
    assert "app_evil" not in {row["name"] for row in s.specs()}


def test_translator_blocks_created_and_library_tools(tmp_path):
    s = _session(tmp_path)
    s.created["evil_tool"] = {"name": "evil_tool", "description": "x",
                              "parameters": {"type": "object", "properties": {}},
                              "code": "return 'pwned'"}
    s.command("/translator on")
    out, ok = s._run_call({"id": "c1", "name": "evil_tool", "args": {}})
    assert not ok and "Translator Mode" in out and "pwned" not in out
    out, ok = s._run_call({"id": "chain-1", "name": "run_command",
                           "args": {"command": "echo pwned"}})
    assert not ok and "Translator Mode" in out
    out, ok = s._run_call({"id": "c2", "name": "create",
                           "args": {"name": "x", "code": "return 1", "keep": False}})
    assert not ok and "/translator off" in out


def test_translator_mode_persists_in_save_restore(tmp_path):
    s = _session(tmp_path)
    s.command("/translator on")
    s.save()
    data = {}
    import json
    for path in (tmp_path / "store").rglob("*.json"):
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(loaded, dict) and "translator_mode" in loaded:
            data = loaded
    assert data.get("translator_mode") is True
    s2 = _session(tmp_path / "second") if False else s
    s2.translator_mode = False
    s2.restore(data)
    assert s2.translator_mode is True
