"""Worker C targeted tests: S3/S4, bug10/11/13/14, L4/L5."""
from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest


def test_s3_qc_render_blockers_and_budget_warning_decoupled():
    from app.ai_mode.job import budget_warning_from_ledger, report_has_blockers

    assert report_has_blockers({"qc_errors": ["x"]})
    assert report_has_blockers({"render_errors": ["x"]})
    # bug10a: budget alone is a warning, not a blocker.
    assert not report_has_blockers(
        {"translate_out_of_budget": True, "chapter_budget_exceeded": True})
    assert budget_warning_from_ledger({"budget_committed_usd": 0.5}, 0.3)
    assert not budget_warning_from_ledger({"budget_committed_usd": 0.2}, 0.3)


def test_s4_count_no_floor_rules_newest_story_notes(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PROJECT_MEMORY_DIR", str(tmp_path))
    from app.project_mode import memory_chapter as mc

    counts = mc.count_appearances(["Alice", "Bob"], ["Alice runs. Alice hides."])
    assert counts == {"Alice": 2, "Bob": 0}
    for i in range(70):
        mc.update_after_chapter("p1", "P", f"Chapter {i}", {"Alice": 1},
                                [f"rule-{i}"], f"summary {i} happened here.")
    state = mc.parse(mc.read("p1", "P"))
    assert len(state["rules"]) == mc.MAX_RULES
    assert state["rules"][-1] == "rule-69" and "rule-0" not in state["rules"]
    notes = mc.story_notes_context("p1", "base note " * 200, limit=1500)
    assert len(notes) <= 1500
    assert "rule-69" in notes and "summary 69" in notes


def test_bug11_publish_rollback_finally_and_pattern(tmp_path):
    from app.manifest_utils import (
        _STALE_TEMP_PATTERNS, publish_group_then_commit, publish_then_commit)

    assert ".*.publish-rollback" in _STALE_TEMP_PATTERNS
    dst = tmp_path / "page.png"; dst.write_bytes(b"old")
    src = tmp_path / "new.png"; src.write_bytes(b"new")
    with pytest.raises(RuntimeError):
        publish_then_commit(src, dst, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert dst.read_bytes() == b"old"
    assert not list(tmp_path.glob("*.publish-rollback"))

    # Group: second pair invalid -> first restored, no backup leaks.
    d1 = tmp_path / "a.png"; d1.write_bytes(b"a-old")
    s1 = tmp_path / "a-new.png"; s1.write_bytes(b"a-new")
    with pytest.raises(ValueError):
        publish_group_then_commit([(s1, d1), (s1, d1)], lambda: None)
    assert d1.read_bytes() == b"a-old"
    assert not list(tmp_path.glob("*.publish-rollback"))


def test_bug11_free_bytes_preflight_helper(monkeypatch):
    from app.routers import ai_mode as router

    monkeypatch.setattr(router.os, "statvfs", lambda p: type(
        "S", (), {"f_bavail": 10, "f_frsize": 4096, "f_favail": 99999, "f_files": 1})())
    assert router._free_bytes() == 40960 < router.MIN_FREE_BYTES


def test_bug13_cleanup_bg_outside_seed():
    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((60, 120, 3), 255, np.uint8)
    seed = np.zeros((40, 100), np.uint8)
    seed[5:35, 5:95] = 255  # seed covers most of box; ink inside it
    raw[15:45, 15:105] = 0  # retained black glyph block
    clean = raw.copy()  # nothing cleaned
    page = {"boxes": [{"x1": 10, "y1": 10, "x2": 110, "y2": 50,
                       "_letters_array": seed}]}
    verify_cleanup(page, raw, clean, [])
    assert page["residue_regions"], "retained ink must be flagged"
    assert page["cleanup_verified"] is False


def test_bug14_ledger_reuse_guard_closed_or_configured(monkeypatch):
    from app.project_mode import memory_chapter as mc
    from app.translation.request_ledger import RequestLedger, active_ledger

    seen = {}

    class FakeResp:
        status_code = 200
        def json(self):
            return {"choices": [{"message": {"content": "Anh ta chạy đi. Rồi dừng lại."}}]}
        def close(self):
            pass

    import app.api_proxy as api_proxy
    monkeypatch.setattr(api_proxy, "proxy_post",
                        lambda **kw: (seen.update(ledger=active_ledger.get()),
                                      (FakeResp(), {}, {}))[1])
    monkeypatch.setattr(api_proxy, "is_success_response", lambda r: True)
    # Provider/key resolution: use a real configured-shape stub via monkeypatch
    # of the helpers summarize_with_model imports.
    import app.ai_providers as providers
    import app.secret_store as secrets
    import app.translation.helpers as helpers
    from types import SimpleNamespace
    monkeypatch.setattr(helpers, "resolve_text_provider", lambda pid: SimpleNamespace(
        id="x", label="X", chat_url="https://example.invalid/v1", builtin=False,
        default_translation_model="m", default_qc_model="m"))
    monkeypatch.setattr(secrets, "get_provider_api_key", lambda *a, **k: "k")
    monkeypatch.setattr(providers, "auth_headers", lambda p, k: {})
    monkeypatch.setattr(providers, "reasoning_payload_fields", lambda *a, **k: {})

    closed = RequestLedger(); closed.close_chapter()
    token = active_ledger.set(closed)
    try:
        summary, written, meta = mc.summarize_with_model(
            "x", "m", "vi", "Chapter 1", ["dialogue line here ok"], ["Alice"])
    finally:
        active_ledger.reset(token)
    assert written and seen["ledger"] is not closed


def test_l4_cancel_zombie_active_and_stop_after_start(monkeypatch):
    from app.ai_mode import job as job_mod
    from app.ai_mode.job import AIModeJobManager, AIModeSettings
    from types import SimpleNamespace

    monkeypatch.setattr(job_mod, "save_job_checkpoint", lambda job: None)
    ran = []

    class Runner:
        def __init__(self, job, provider, key):
            self.report = job.report
        async def download(self):
            ran.append("download")
            await asyncio.sleep(0.2)
        detect = translate = clean = review = render = finish = download

    mgr = AIModeJobManager(runner_factory=Runner)
    provider = SimpleNamespace(tracks_cost=False)

    async def scenario():
        snap = mgr.start(AIModeSettings(url="https://e.com/1", provider="x", model="m"),
                         provider=provider, api_key="k")
        await asyncio.sleep(0.02)
        mgr.cancel(snap["job_id"])
        assert mgr.active_job() is not None, "zombie must hold the slot"
        with pytest.raises(RuntimeError):
            mgr.start(AIModeSettings(url="https://e.com/2", provider="x", model="m"),
                      provider=provider, api_key="k")
        await mgr.wait_for_job(snap["job_id"])
        assert mgr.active_job() is None
        # Stop-after-start: cancel before task first step -> no stage runs.
        ran.clear()
        snap2 = mgr.start(AIModeSettings(url="https://e.com/3", provider="x", model="m"),
                          provider=provider, api_key="k")
        mgr.cancel(snap2["job_id"])
        final = await mgr.wait_for_job(snap2["job_id"])
        assert final["status"] == "cancelled" and ran == []

    asyncio.run(scenario())


def test_l5_store_corrupt_quarantine_no_overwrite(tmp_path, monkeypatch):
    store_file = tmp_path / "projects.json"
    store_file.write_text("{corrupt json with projects", encoding="utf-8")
    monkeypatch.setenv("MANGA_PROJECT_MODE_STORE", str(store_file))
    from app.project_mode import store

    assert store.list_projects() == []
    quarantined = list(tmp_path.glob("projects.json.corrupt-*"))
    assert len(quarantined) == 1
    assert "corrupt json" in quarantined[0].read_text(encoding="utf-8")
    project = store.create_project({"name": "New"})
    assert json.loads(store_file.read_text(encoding="utf-8"))["projects"][0]["id"] == project["id"]
    assert quarantined[0].exists()  # original bytes survive the save


def test_l5_delete_stops_run_and_s4_blockers_text():
    from app.routers import project_mode as pm

    text = pm._blockers_text({"report": {"qc_errors": ["a", "b"],
                                         "render_fit_blockers": 3,
                                         "render_errors": ["x"]}})
    assert "qc_errors=2" in text and "render_fit_blockers=3" in text
    assert "render_errors=1" in text
    # _request_stop on unknown project is a no-op, delete path calls it.
    assert pm._request_stop("nope-xyz")["stopped"] is False
