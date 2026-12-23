"""Regression tests for review findings F1-F10 and G1-G3 (2026-12-23)."""
from __future__ import annotations

import json
import shlex
import sys

import pytest
from fastapi import HTTPException

from app.agent import process


def _python_cmd(script: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"


def test_process_run_and_job_scrub_secret_env(tmp_path, monkeypatch):
    monkeypatch.setenv("REVIEW_TEST_API_KEY", "canary-secret-value")
    monkeypatch.setenv("REVIEW_SAFE_FLAG", "visible-value")
    script = (
        "import os; "
        "print('SECRET=' + str(os.environ.get('REVIEW_TEST_API_KEY'))); "
        "print('SAFE=' + str(os.environ.get('REVIEW_SAFE_FLAG')))"
    )
    cmd = _python_cmd(script)

    code, out = process.run(cmd, tmp_path, 20)
    assert code == 0, out
    assert "canary-secret-value" not in out and "SECRET=None" in out
    assert "SAFE=visible-value" in out

    job = process.Job(cmd, tmp_path)
    try:
        job.join_output(20)
        out = job.output_text()
    finally:
        job.stop()
    assert "canary-secret-value" not in out and "SECRET=None" in out
    assert "SAFE=visible-value" in out


def test_validate_url_exempts_only_configured_host_port_pair(monkeypatch):
    import app.security as security

    monkeypatch.setattr(security, "_configured_provider_endpoints", lambda: {("localhost", 11434)})
    assert security.validate_url("http://localhost:11434/v1/models") == "http://localhost:11434/v1/models"
    assert security.validate_url("https://localhost:11434/v1/models") == "https://localhost:11434/v1/models"
    for blocked in ("http://localhost:8000/v1/models", "http://localhost/v1/models"):
        with pytest.raises(HTTPException):
            security.validate_url(blocked)


def test_validate_url_default_port_endpoint_and_fail_closed(monkeypatch):
    import socket

    import app.security as security

    real_getaddrinfo = socket.getaddrinfo

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if str(host).lower() == "api.relay.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.172.8", port or 443))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(security, "_configured_provider_endpoints", lambda: {("api.relay.test", 443)})
    assert security.validate_url("https://api.relay.test/v1") == "https://api.relay.test/v1"
    with pytest.raises(HTTPException):
        security.validate_url("http://api.relay.test/v1")

    monkeypatch.setattr(security, "_configured_provider_endpoints", lambda: {("api.relay.test", 8443)})
    with pytest.raises(HTTPException):
        security.validate_url("https://api.relay.test/v1")

    from app import secret_store

    def broken():
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(secret_store, "configured_provider_endpoints", broken)
    with pytest.raises(HTTPException):
        security.validate_url("https://api.relay.test/v1")


def test_configured_provider_endpoints_reads_provider_bases(monkeypatch):
    from app import secret_store

    fake_providers = {"custom": type("P", (), {"api_base": "http://localhost:11434/v1"})()}
    monkeypatch.setattr(secret_store, "PROVIDERS", fake_providers)
    monkeypatch.setattr(secret_store, "list_provider_configs", lambda: [{"api_base": "https://api.relay.test/v1"}])
    endpoints = secret_store.configured_provider_endpoints()
    assert ("localhost", 11434) in endpoints
    assert ("api.relay.test", 443) in endpoints
    assert ("localhost", 443) not in endpoints


def test_event_args_redacts_secret_values():
    from app.agent.session_loop import AgentLoopMixin

    args = {
        "path": "pkg/a.txt",
        "api_key": "sk-abcdefghijklmnopqrstuvwx",
        "password": "hunter2hunter2",
        "command": "curl -H 'Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123456789'",
    }
    out = AgentLoopMixin._event_args(args)
    text = json.dumps(out)
    assert "sk-abcdefghijklmnopqrstuvwx" not in text
    assert "hunter2hunter2" not in text
    assert "abcdefghijklmnopqrstuvwxyz0123456789" not in text
    assert out["path"] == "pkg/a.txt"
    assert "[REDACTED:secret]" in text


def test_prompt_contradictions_resolved_without_literal_prompt_asserts():
    from app.agent import session_config as cfg

    assert "structured report" not in cfg.READ_ONLY_SYSTEM_PROMPT
    assert "full plan" not in cfg.PREWALK_PLAN
    assert "concrete plan" in cfg.PREWALK_PLAN and "concrete steps" in cfg.PREWALK_PLAN
    assert "plain text" in cfg.RHYTHM and "plain text" in cfg.READ_ONLY_RHYTHM
    for prompt in (cfg.SYSTEM_PROMPT, cfg.READ_ONLY_SYSTEM_PROMPT, cfg.LEAN_PROMPT):
        assert prompt.strip()


def test_docs_and_ui_no_longer_advertise_sandbox():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for rel in ("README.md", "docs/FEATURES.md", "docs/ARCHITECTURE.md",
                "docs/DEVELOPMENT.md", "docs/CONFIGURATION.md",
                "app/static/js/i18n.js",
                "app/agent/builtin_skills/using-git-worktrees/SKILL.md"):
        text = (root / rel).read_text(encoding="utf-8")
        assert "sandbox" not in text.lower(), f"sandbox leftover in {rel}"
    assert "MANGA_AGENT_SANDBOX" not in (root / "docs/CONFIGURATION.md").read_text(encoding="utf-8")
