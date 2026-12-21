from __future__ import annotations

from app.agent import mcp, sandbox
from app.agent.session import AgentSession, AgentSessionManager
from app.agent.tools import Workspace


class _Prov:
    id = "stub"
    label = "stub"


def test_mcp_server_stores_constructor_media_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp.Server, "_connect", lambda self: None)
    media = tmp_path / "mcp-media"
    server = mcp.Server("srv", {"type": "http", "url": "http://example.com"}, tmp_path, media_dir=media)
    assert server.media_dir == media
    default = mcp.Server("srv", {"type": "http", "url": "http://example.com"}, tmp_path)
    assert default.media_dir is None


def test_agent_session_manager_create_propagates_provider_callbacks(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "ws"
    root.mkdir()
    workspace = Workspace(root, sandbox.Policy("workspace-write", False))
    manager = AgentSessionManager(home=home)
    finder = lambda pid: (_Prov, ["k"])
    lister = lambda: [("stub", "Stub")]
    manager.find_provider = finder
    manager.list_providers = lister
    session = manager.create(
        _Prov(), "k", "m", workspace, "edits",
        complete=lambda *a, **k: {"text": ""},
        session_id="sess0001",
    )
    try:
        assert session.find_provider is finder
        assert session.list_providers is lister
        session.find_provider = lambda pid: None
        assert session.find_provider("x") is None
    finally:
        session.close()


def test_agent_session_accepts_provider_callbacks_in_constructor(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    workspace = Workspace(root, sandbox.Policy("workspace-write", False))
    finder = lambda pid: (_Prov, ["k"])
    lister = lambda: [("stub", "Stub")]
    session = AgentSession(
        "sess0002", _Prov(), "k", "m", workspace, "edits",
        complete=lambda *a, **k: {"text": ""},
        find_provider=finder, list_providers=lister,
    )
    try:
        assert session.find_provider is finder
        assert session.list_providers is lister
    finally:
        session.close()
