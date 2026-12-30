from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.session import AgentSession
from app.agent.tools import Workspace


def _session(tmp_path: Path, script: list[dict], **profile_overrides) -> tuple[AgentSession, list[list[dict]]]:
    seen: list[list[dict]] = []
    turns = list(script)

    def complete(provider, api_key, model, messages, tools=None, **kwargs):
        seen.append(messages)
        turn = turns.pop(0) if turns else {"text": "extra turn", "calls": []}
        if callable(turn.get("side_effect")):
            turn["side_effect"]()
        return {"text": turn.get("text", ""), "calls": turn.get("calls", []), "reasoning": "",
                "usage": turn.get("usage") or {"prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 90}}

    prov = SimpleNamespace(id="test", label="Test", api_base="http://localhost", api_kind="openai")
    s = AgentSession("test-persistent", prov, "fake-key", "test-model", Workspace(tmp_path),
                     complete=complete, store=tmp_path / ".sess.json", home=tmp_path)
    s.profile.update(profile_overrides)
    s.set_access_mode("workspace_write")  # run_command is top-level here; full access wraps it in create
    return s, seen


def _run(s: AgentSession, request: str = "Do the task and check it.") -> None:
    s._new_request(request)
    s.history.append({"role": "user", "content": request, "from_user": True})
    s._steps(30)


def _call(name: str, args: dict, cid: str = "c1") -> dict:
    return {"id": cid, "name": name, "args": args}


def test_slash_parse_status_toggle_invalid_and_resume(tmp_path: Path) -> None:
    s, _ = _session(tmp_path, [])
    assert "persistent" in s._builtin_commands()
    assert "tắt" in s.command("/persistent status")["message"]
    assert "tắt" in s.command("/persistent")["message"]  # bare = status, no flip
    assert s.persistent_mode is False
    assert "Đã bật" in s.command("/persistent on")["message"]
    assert s.persistent_mode is True and s.snapshot()["persistent_mode"] is True
    with pytest.raises(RuntimeError):
        s.command("/persistent sideways")
    assert s.persistent_mode is True  # invalid arg must not flip the mode
    s.save()
    saved = json.loads((tmp_path / ".sess.json").read_text(encoding="utf-8"))
    assert saved["persistent_mode"] is True
    s2, _ = _session(tmp_path, [])
    s2.restore(saved)
    assert s2.persistent_mode is True
    assert s2.persistent_state["status"] in ("idle", "off")
    assert "Đã tắt" in s.command("/persistent toggle")["message"]
    assert s.persistent_mode is False
    s.command("/persistent toggle")
    assert s.persistent_mode is True
    s.command("/persistent off")
    assert s.persistent_mode is False


def test_clean_task_one_verify_round_then_pass(tmp_path: Path) -> None:
    import sys
    (tmp_path / "answer.txt").write_text("42\n", encoding="utf-8")
    py = sys.executable if " " not in sys.executable else f'"{sys.executable}"'
    s, seen = _session(tmp_path, [
        {"text": "Done: answer.txt contains 42."},
        {"text": "", "calls": [_call("run_command", {"command": f"{py} -c \"print(open('answer.txt').read().strip())\""})]},
        {"text": "Verified.\nPERSISTENT_VERDICT: PASS printed 42, exit 0"},
    ])
    s.command("/persistent on")
    _run(s, "Write answer.txt with 42 and check it.")
    assert len(seen) == 3
    assert s.persistent_state["status"] == "pass"
    assert s.persistent_state["round"] == 1
    assert any("Persistent mode — verify round 1/3" in str(m.get("content")) for m in s.history)
    assert any(e["type"] == "notice" and "Persistent:" in e.get("text", "") for e in s.events)


def test_defect_found_fixed_and_rerun_in_verify_round(tmp_path: Path) -> None:
    import sys
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    py = sys.executable if " " not in sys.executable else f'"{sys.executable}"'
    s, seen = _session(tmp_path, [
        {"text": "Done, add() implemented."},
        {"text": "", "calls": [_call("run_command", {"command": f"{py} -B -c \"from calc import add; assert add(2,3)==5, add(2,3)\""})]},
        {"text": "", "calls": [_call("write", {"path": "calc.py", "old": "return a - b", "new": "return a + b"}, "c2")]},
        {"text": "", "calls": [_call("run_command", {"command": f"{py} -B -c \"from calc import add; assert add(2,3)==5; print('PASS')\""}, "c3")]},
        {"text": "Fixed sign bug.\nPERSISTENT_VERDICT: PASS re-ran assert add(2,3)==5, printed PASS"},
    ])
    s.command("/persistent on")
    _run(s, "Implement add(a,b) in calc.py and check add(2,3)==5.")
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")
    assert s.persistent_state["status"] == "pass" and s.persistent_state["round"] == 1
    assert len(seen) == 5


def test_pass_without_tool_evidence_is_rejected(tmp_path: Path) -> None:
    s, seen = _session(tmp_path, [
        {"text": "Done."},
        {"text": "Trust me.\nPERSISTENT_VERDICT: PASS looks fine to me"},
        {"text": "", "calls": [_call("run_command", {"command": "echo checked"})]},
        {"text": "Now checked.\nPERSISTENT_VERDICT: PASS echo checked exit 0"},
    ])
    s.command("/persistent on")
    _run(s)
    assert len(seen) == 4
    assert s.persistent_state["status"] == "pass" and s.persistent_state["round"] == 2
    assert any("verdict rejected" in str(m.get("content")) for m in s.history)


def test_pass_with_failing_last_command_is_rejected_then_blocked(tmp_path: Path) -> None:
    s, _ = _session(tmp_path, [
        {"text": "Done."},
        {"text": "", "calls": [_call("run_command", {"command": "python3 -c \"raise SystemExit(3)\""})]},
        {"text": "Fine.\nPERSISTENT_VERDICT: PASS check passed honestly"},
        {"text": "Cannot proceed.\nPERSISTENT_VERDICT: BLOCKED check exits 3 and needs a user decision"},
    ])
    s.command("/persistent on")
    _run(s)
    assert s.persistent_state["status"] == "blocked"
    assert s.persistent_state["round"] == 2


def test_edit_without_recheck_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("old\n", encoding="utf-8")
    s, _ = _session(tmp_path, [
        {"text": "Done."},
        {"text": "", "calls": [_call("write", {"path": "x.txt", "old": "old", "new": "new"})]},
        {"text": "Fixed.\nPERSISTENT_VERDICT: PASS edited x.txt to new"},
        {"text": "", "calls": [_call("read", {"q": "x.txt"}, "c2")]},
        {"text": "Read back.\nPERSISTENT_VERDICT: PASS read x.txt shows new"},
    ])
    s.command("/persistent on")
    _run(s)
    assert s.persistent_state["status"] == "pass" and s.persistent_state["round"] == 2


def test_no_verdict_repeated_is_no_progress(tmp_path: Path) -> None:
    s, seen = _session(tmp_path, [
        {"text": "Done."},
        {"text": "Still done, no marker."},
        {"text": "Still done, no marker."},
        {"text": "should not be reached"},
    ])
    s.command("/persistent on")
    _run(s)
    assert s.persistent_state["status"] == "no_progress"
    assert len(seen) == 3


def test_max_rounds_limit(tmp_path: Path) -> None:
    s, seen = _session(tmp_path, [
        {"text": "Done."},
        {"text": "No marker one."},
        {"text": "No marker two, different words."},
        {"text": "should not be reached"},
    ], persistent_max_rounds=2)
    s.command("/persistent on")
    _run(s)
    assert s.persistent_state["status"] == "limit"
    assert s.persistent_state["round"] == 2
    assert len(seen) == 3


def test_token_budget_limit_on_reject(tmp_path: Path) -> None:
    big = {"prompt_tokens": 100_000, "completion_tokens": 1000, "cached_tokens": 0}
    s, _ = _session(tmp_path, [
        {"text": "Done.", "usage": big},
        {"text": "No marker.", "usage": big},
        {"text": "should not be reached"},
    ], persistent_token_budget=1000)
    s.command("/persistent on")
    _run(s)
    assert s.persistent_state["status"] == "limit"
    assert "token" in s.persistent_state["reason"]


def test_stop_cancels_verify_but_keeps_mode(tmp_path: Path) -> None:
    holder: dict = {}
    s, seen = _session(tmp_path, [
        {"text": "Done."},
        {"text": "Stopping now.", "side_effect": lambda: holder["s"].stop()},
        {"text": "should not be reached"},
    ])
    holder["s"] = s
    s.command("/persistent on")
    _run(s)
    assert len(seen) == 2
    assert s.persistent_mode is True
    assert s.persistent_state["status"] == "cancelled"


def test_off_mode_finishes_immediately_and_header_unchanged_by_toggle(tmp_path: Path) -> None:
    s, seen = _session(tmp_path, [{"text": "Done."}])
    header_before = s._header()
    s.command("/persistent on")
    header_on = s._header()
    assert header_on[0] == header_before[0]
    assert [t["name"] for t in header_on[1]] == [t["name"] for t in header_before[1]]
    s.command("/persistent off")
    _run(s)
    assert len(seen) == 1
    assert not any("Persistent mode — verify" in str(m.get("content")) for m in s.history)


def test_verify_injection_is_append_only(tmp_path: Path) -> None:
    s, _ = _session(tmp_path, [
        {"text": "Done."},
        {"text": "", "calls": [_call("run_command", {"command": "echo ok"})]},
        {"text": "Ok.\nPERSISTENT_VERDICT: PASS echo ok exit 0"},
    ])
    s.command("/persistent on")
    s._new_request("Task.")
    s.history.append({"role": "user", "content": "Task.", "from_user": True})
    prefix = [dict(m) for m in s.history]
    s._steps(30)
    assert s.history[:len(prefix)] == prefix  # verify prompt only appended
