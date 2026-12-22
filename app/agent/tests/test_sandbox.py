from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest

from app.agent import sandbox

POC_LEAKY = ["R3_AGNES_KEY2", "R3_OPENAI_API_KEY2", "R3_KEY2", "R3_SECRET1",
             "R3_PASSWORD2", "R3_MYSECRET", "R3_OAUTH_TOKEN2", "R3_BEARER2"]
POC_CONTROLS = ["R3_OPENAI_API_KEY", "R3_TINYFISH_API_KEY", "R3_GITHUB_TOKEN",
                "R3_AWS_SECRET_ACCESS_KEY", "R3_HF_TOKEN"]
BENIGN = ["PATH", "HOME", "USER", "LANG", "TERM", "PYTHONPATH", "SHELL", "PWD",
          "HOSTNAME", "DISPLAY", "TMPDIR", "DEBIAN_FRONTEND", "XDG_SESSION_TYPE",
          "LOGNAME", "TZ", "EDITOR", "JAVA_HOME", "GOPATH"]
CANARY = "test-canary-value"


@pytest.fixture(autouse=True)
def _canary_env(monkeypatch):
    for name in POC_LEAKY + POC_CONTROLS:
        monkeypatch.setenv(name, CANARY)
    for name in BENIGN:
        if name not in __import__("os").environ:
            monkeypatch.setenv(name, "benign")


def test_h2_poc_leaky_names_scrubbed():
    env = sandbox.clean_env()
    leaked = [n for n in POC_LEAKY if n in env]
    assert not leaked, f"secret-ish names survived clean_env(): {leaked}"


def test_h2_control_secret_names_still_scrubbed():
    env = sandbox.clean_env()
    leaked = [n for n in POC_CONTROLS if n in env]
    assert not leaked, f"control secret names survived clean_env(): {leaked}"


def test_h2_benign_vars_preserved():
    env = sandbox.clean_env()
    missing = [n for n in BENIGN if n not in env]
    assert not missing, f"benign vars were over-scrubbed: {missing}"


def test_h2_leaky_names_do_not_reach_confined_command(tmp_path):
    cmd = f'"{sys.executable}" -c "import os; print(chr(10).join(f\'{{k}}={{v}}\' for k, v in os.environ.items()))"'
    code, out = sandbox.run(cmd, sandbox.Policy("workspace-write", False), tmp_path, 30)
    assert code == 0, f"confined env dump failed: {out[:200]}"
    leaked = [n for n in POC_LEAKY + POC_CONTROLS if f"{n}={CANARY}" in out]
    assert not leaked, f"secret-ish vars visible to confined command: {leaked}"


def test_m4_none_backend_describe_says_unsandboxed(monkeypatch):
    monkeypatch.setattr(sandbox, "backend", lambda: "none")
    desc = sandbox.Policy("workspace-write", False).describe(Path("/tmp"))
    assert "unsandboxed" in desc.lower(), f"none-backend describe() not honest: {desc!r}"
    assert "run in a sandbox" not in desc.lower(), f"still claims a sandbox: {desc!r}"


@pytest.mark.parametrize("kind", ["landlock", "seatbelt", "docker", "low-integrity"])
def test_m4_real_backends_do_not_claim_unsandboxed(monkeypatch, kind):
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    desc = sandbox.Policy("workspace-write", False).describe(Path("/tmp"))
    assert "unsandboxed" not in desc.lower(), f"{kind} backend claims unsandboxed: {desc!r}"


def test_m4_full_access_describe_unchanged(monkeypatch):
    monkeypatch.setattr(sandbox, "backend", lambda: "none")
    desc = sandbox.Policy("full-access", False).describe(Path("/tmp"))
    assert "without a sandbox" in desc


def test_save_settings_retries_past_a_locked_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    real_replace, attempts = sandbox.os.replace, []

    def flaky(src, dst):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("held by another process")
        return real_replace(src, dst)

    monkeypatch.setattr(sandbox.os, "replace", flaky)
    out = sandbox.save_settings("docker", "python:3.12-slim")
    assert out["engine"] == "docker"
    assert (tmp_path / ".manga-agent" / "sandbox.json").exists()
    assert len(attempts) == 3


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_network_false_refuses_on_backends_that_cannot_block_network(monkeypatch, tmp_path, kind):
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    policy = sandbox.Policy("workspace-write", False)
    assert policy.network_enforced() is False
    assert issubclass(sandbox.NetworkNotEnforcedError, PermissionError)
    for action in (
        lambda: sandbox.wrap("echo hi", policy, tmp_path, str(tmp_path)),
        lambda: sandbox.run("echo hi", policy, tmp_path, 10),
        lambda: sandbox.Job("echo hi", policy, tmp_path),
    ):
        with pytest.raises(sandbox.NetworkNotEnforcedError) as exc:
            action()
        assert isinstance(exc.value, OSError)
        message = str(exc.value)
        assert "network=False" in message
        assert kind in message
        assert "cannot block network" in message
        assert "Enable network" in message
        assert "Docker" in message
        assert "full-access" not in message.lower()


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_network_true_proceeds_on_backends_that_cannot_block_network(monkeypatch, tmp_path, kind):
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    if kind == "low-integrity":
        import app.agent as agent_pkg

        monkeypatch.setattr(agent_pkg, "win_low", types.SimpleNamespace(label=lambda path: None), raising=False)
    target, shell = sandbox.wrap("echo hi", sandbox.Policy("workspace-write", True), tmp_path, str(tmp_path))
    if kind == "none":
        assert target[-1] == "echo hi"
    else:
        assert any("win_low.py" in str(part) for part in target)


@pytest.mark.parametrize("kind", ["landlock", "seatbelt", "docker"])
def test_enforcing_backends_still_wrap_network_false(monkeypatch, tmp_path, kind):
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    if kind == "docker":
        monkeypatch.setattr(sandbox, "settings", lambda: {"engine": "auto", "image": sandbox.DOCKER_IMAGE})
    policy = sandbox.Policy("workspace-write", False)
    assert policy.network_enforced() is True
    target, shell = sandbox.wrap("echo hi", policy, tmp_path, str(tmp_path))
    if kind == "landlock":
        assert "--no-network" in target
    elif kind == "seatbelt":
        assert target[0] == "sandbox-exec" and "deny network-outbound" in target[2]
    else:
        assert not shell and target[:2] == ["docker", "run"] and "--network" in target


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_full_access_proceeds_even_with_network_false(monkeypatch, tmp_path, kind):
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    policy = sandbox.Policy("full-access", False)
    assert policy.network_enforced() is True
    target, shell = sandbox.wrap("echo hi", policy, tmp_path, str(tmp_path))
    assert (shell is True and target == "echo hi") or (shell is False and target[-1] == "echo hi")


def test_network_enforced_reporting_is_unchanged(monkeypatch):
    expected = {"none": False, "low-integrity": False, "landlock": True, "seatbelt": True, "docker": True}
    for kind, enforced in expected.items():
        monkeypatch.setattr(sandbox, "backend", lambda kind=kind: kind)
        assert sandbox.Policy("workspace-write", False).network_enforced() is enforced
        assert sandbox.Policy("read-only", False).network_enforced() is enforced
        assert sandbox.Policy("workspace-write", True).network_enforced() is True
        assert sandbox.Policy("full-access", False).network_enforced() is True


def test_low_integrity_describe_refuses_offline_and_keeps_network_wording(monkeypatch):
    monkeypatch.setattr(sandbox, "backend", lambda: "low-integrity")
    refused = sandbox.Policy("workspace-write", False).describe(Path("/tmp"))
    assert "refused" in refused.lower() and "cannot block network" in refused.lower()
    allowed = sandbox.Policy("workspace-write", True).describe(Path("/tmp"))
    assert "refused" not in allowed.lower() and "use the network" in allowed


def test_none_describe_refuses_offline_and_stays_honest(monkeypatch):
    monkeypatch.setattr(sandbox, "backend", lambda: "none")
    refused = sandbox.Policy("workspace-write", False).describe(Path("/tmp"))
    assert "unsandboxed" in refused.lower() and "refused" in refused.lower()
    assert "run in a sandbox" not in refused.lower()
    allowed = sandbox.Policy("workspace-write", True).describe(Path("/tmp"))
    assert "unsandboxed" in allowed.lower() and "refused" not in allowed.lower()


def _hook_session(tmp_path, monkeypatch, kind, event):
    import json
    from app.agent.session import AgentSessionManager
    from app.agent.tools import Workspace
    from app.ai_providers import PROVIDERS

    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "ws"
    (root / ".agents").mkdir(parents=True)
    (root / ".agents" / "settings.json").write_text(
        json.dumps({"hooks": {event: [{"matcher": "Write", "command": "echo hook"}]}}), encoding="utf-8"
    )
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    session = AgentSessionManager(None, home=home).create(
        PROVIDERS["openai"], "k", "m", Workspace(root, sandbox.Policy("workspace-write", False)), "bypass",
        complete=lambda *a, **k: {"text": "", "calls": [], "usage": {}})
    session.trust_hooks()
    return session, root


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_pre_tool_hook_fails_closed_when_it_cannot_run(tmp_path, monkeypatch, kind):
    session, root = _hook_session(tmp_path, monkeypatch, kind, "PreToolUse")
    output, ok = session._run_call({"id": "chain-h1", "name": "write_file", "args": {"path": "made.txt", "content": "x"}})
    assert not ok
    assert "Blocked" in output and "cannot run" in output and "network=False" in output and kind in output
    assert not (root / "made.txt").exists()


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_post_tool_hook_refusal_is_surfaced_as_a_note(tmp_path, monkeypatch, kind):
    session, root = _hook_session(tmp_path, monkeypatch, kind, "PostToolUse")
    output, ok = session._run_call({"id": "chain-h2", "name": "write_file", "args": {"path": "made.txt", "content": "x"}})
    assert ok and (root / "made.txt").read_text() == "x"
    assert "hook" in output and "cannot run" in output and "network=False" in output


def _offline_session(tmp_path, monkeypatch, kind):
    from app.agent.session import AgentSessionManager
    from app.agent.tools import Workspace
    from app.ai_providers import PROVIDERS

    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.setattr(sandbox, "backend", lambda: kind)
    session = AgentSessionManager(None, home=home).create(
        PROVIDERS["openai"], "k", "m", Workspace(root, sandbox.Policy("workspace-write", False)), "bypass",
        complete=lambda *a, **k: {"text": "", "calls": [], "usage": {}})
    return session, root


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_refusal_surfaces_as_a_tool_error_for_run_command_and_jobs(tmp_path, monkeypatch, kind):
    session, root = _offline_session(tmp_path, monkeypatch, kind)
    output, ok = session._run_call({"id": "chain-r1", "name": "run_command", "args": {"command": "echo hi"}})
    assert not ok and "NetworkNotEnforcedError" in output and "network=False" in output
    output, ok = session._run_call({"id": "chain-r2", "name": "run_command", "args": {"command": "echo hi", "background": True}})
    assert not ok and "NetworkNotEnforcedError" in output and "network=False" in output
    assert not session.jobs


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_refusal_surfaces_as_a_tool_error_for_created_tools(tmp_path, monkeypatch, kind):
    session, root = _offline_session(tmp_path, monkeypatch, kind)
    output, ok = session._run_call({"id": "c0", "name": "create", "args": {"name": "one", "code": "def one():\n    return 1\n"}})
    assert ok, output
    output, ok = session._run_call({"id": "c1", "name": "one", "args": {}})
    assert not ok and "NetworkNotEnforcedError" in output and "network=False" in output
    output, ok = session._run_call({"id": "c2", "name": "create", "args": {"name": "look", "kind": "read",
                                                                          "code": "def look():\n    return 2\n"}})
    assert ok, output
    output, ok = session._run_call({"id": "c3", "name": "look", "args": {}})
    assert not ok and "NetworkNotEnforcedError" in output and "network=False" in output


@pytest.mark.parametrize("kind", ["none", "low-integrity"])
def test_refusal_surfaces_as_a_tool_error_for_branch_chains(tmp_path, monkeypatch, kind):
    session, root = _offline_session(tmp_path, monkeypatch, kind)
    (root / "note.txt").write_text("hi")
    output, ok = session._run_call({"id": "b1", "name": "branch", "args": {"branches": {"a": "pass", "b": "pass"}}})
    assert not ok and "NetworkNotEnforcedError" in output and "network=False" in output
