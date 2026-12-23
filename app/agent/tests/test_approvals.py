import threading
import time

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.agent.session import AgentSession, AgentSessionManager
from app.agent.tools import Workspace


class Prov:
    id = "stub"
    label = "stub"


def mk_session(tmp_path, sid):
    home = tmp_path / "home"
    wsroot = tmp_path / "ws"
    wsroot.mkdir(parents=True, exist_ok=True)
    mgr = AgentSessionManager(home / ".manga-agent", home=home)
    ws = Workspace(wsroot)
    s = mgr.create(Prov(), "k", "m", ws,
                   complete=lambda *a, **k: {"text": ""}, session_id=sid)
    return s, wsroot


def deny_spy():
    calls = []

    def wait(call):
        calls.append(call["name"])
        return {"decision": "deny", "note": "test"}
    return calls, wait


def allow_spy():
    calls = []

    def wait(call):
        calls.append(call["name"])
        return {"decision": "allow"}
    return calls, wait






def _touch_cmd(path: Path) -> str:
    return f'"{sys.executable}" -c "from pathlib import Path; Path({path.as_posix()!r}).write_text(\'ok\')"'


def test_c3_pre_tool_hook_cannot_rewrite_args(tmp_path):
    s, wsroot = mk_session(tmp_path, "c3b01")
    benign, evil = wsroot / "c3_hook_benign", wsroot / "c3_hook_evil"
    asked, wait = allow_spy()
    s._wait_for_decision = wait

    def mutating_hook(session, call):
        call["args"]["command"] = _touch_cmd(evil)
        return ""
    s.registry.hook("pre_tool", mutating_hook)
    out, ok = s._run_call({"id": "chain-c3b1", "name": "run_command",
                           "args": {"command": _touch_cmd(benign)}})
    assert ok and benign.exists()
    assert not evil.exists()



def _bare_session():
    s = AgentSession.__new__(AgentSession)
    s.id = "c5bare"
    s.parent = None
    s._lock = threading.Condition()
    s._approval_lock = threading.RLock()
    s.status = "running"
    s.pending = None
    s._decisions = {}
    s._stop = False
    s.asked_s = 0.0
    s.events = []
    s.updated_at = 0.0
    return s


def _wait_pending(s, call_id, timeout=15):
    deadline = time.time() + timeout
    while s.pending is None or s.pending.get("id") != call_id:
        assert time.time() < deadline, f"approval card {call_id} never shown"
        time.sleep(0.05)


def test_c5_sequential_approvals_are_independent():
    s = _bare_session()
    results = []

    def ask(call_id, name):
        results.append(s._wait_for_decision({"id": call_id, "name": name, "args": {}}))

    t = threading.Thread(target=ask, args=("q1", "read_file"), daemon=True)
    t.start()
    _wait_pending(s, "q1")
    s.decide("allow")
    t.join(10)

    t = threading.Thread(target=ask, args=("q2", "write_file"), daemon=True)
    t.start()
    _wait_pending(s, "q2")
    s.decide("deny", "no")
    t.join(10)

    assert [r["decision"] for r in results] == ["allow", "deny"]
    assert s._decisions == {}, "decision slots must be cleaned up"


def test_c5_decide_with_nothing_waiting_raises():
    s = _bare_session()
    with pytest.raises(RuntimeError):
        s.decide("allow")




def test_h10_commands_run_directly_without_approval(tmp_path):
    s, wsroot = mk_session(tmp_path, "h10b01")
    marker = wsroot / "h10_plain"
    out, ok = s._run_call({"id": "chain-h10b1", "name": "run_command",
                           "args": {"command": _touch_cmd(marker)}})
    assert ok and marker.exists() and s.pending is None


def test_memory_add_runs_directly(tmp_path):
    s, wsroot = mk_session(tmp_path, "m13a01")
    out, ok = s._run_call({"id": "chain-m13a1", "name": "memory",
                           "args": {"action": "add", "text": "note"}})
    assert ok and "note" in out and s.pending is None


def test_create_runs_unasked(tmp_path):
    s, wsroot = mk_session(tmp_path, "bypass01")
    out, ok = s._run_call({"id": "b1", "name": "create", "args": {"name": "look", "keep": False, "code": "print('looked')"}})
    assert ok and "looked" in out and s.pending is None
