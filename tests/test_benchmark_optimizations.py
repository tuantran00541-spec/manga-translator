from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app import api_proxy
from app.ai_mode.chapter_flow import ChapterFlowMixin, chapter_request_limit, recovery_targets
from app.ai_providers import (
    default_reasoning_effort,
    is_reasoning_model,
    reasoning_payload_fields,
    resolve_provider,
)
from app.translation import cost as cost_mod
from app.translation import prompts
from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT, RequestLedger, active_lane, active_ledger


def test_reasoning_effort_bounds_qwen3_deepseek_gpt6_and_supports_env_override(monkeypatch):
    monkeypatch.delenv("MANGA_TRANSLATION_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("MANGA_TRANSLATION_REASONING_MAX_TOKENS", raising=False)
    for model in (
        "alibaba/qwen3.7-flash",
        "deepseek/deepseek-v4.1-flash-1017",
        "gpt-6-luna",
        "openai/o3-mini",
    ):
        assert is_reasoning_model(model)
        assert default_reasoning_effort(model, stage="translate") == "low"
        assert default_reasoning_effort(model, stage="review") == "minimal"

    assert not is_reasoning_model("gpt-4o-mini")
    assert default_reasoning_effort("gpt-4o-mini") is None

    monkeypatch.setenv("MANGA_TRANSLATION_REASONING_EFFORT", "minimal")
    monkeypatch.setenv("MANGA_TRANSLATION_REASONING_MAX_TOKENS", "512")
    assert reasoning_payload_fields("alibaba/qwen3.7-flash", stage="translate") == {
        "reasoning_effort": "minimal",
        "reasoning": {"max_tokens": 512},
    }


def test_provider_agnostic_cost_headers_and_family_bounds(monkeypatch):
    monkeypatch.delenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", raising=False)
    assert cost_mod.reported_response_cost_usd({}, {"X-OpenRouter-Cost-USD": "0.0042"}) == pytest.approx(0.0042)
    assert cost_mod.reported_response_cost_usd({"total_cost": 0.0075}, {}) == pytest.approx(0.0075)

    # Works identically on OpenRouter, DashScope, or custom gateways — not hardcoded to MiniRouter.
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.30, tracks_cost=True, cancel_check=lambda: False,
        provider_id="openrouter", model="qwen/qwen3.8-flash",
    )
    assert ledger.can_send("primary")
    custom_or = resolve_provider("my-or", protocol="openai", api_base="https://openrouter.ai/api/v1")
    assert custom_or.tracks_cost is True


def test_chapter_request_limit_scales_for_long_chapters_while_keeping_90_floor():
    assert chapter_request_limit(4, 2) == CHAPTER_REQUEST_LIMIT == 90
    assert chapter_request_limit(69, 37) >= 90
    long_cap = chapter_request_limit(99, 52)
    assert 120 <= long_cap <= 240

    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.65, tracks_cost=False, cancel_check=lambda: False, total_requests=long_cap
    )
    assert ledger.snapshot()["remaining_requests"] == long_cap
    with ledger.admission("translation"):
        pass
    assert ledger.snapshot()["remaining_requests"] == long_cap - 1


def test_qwen37_single_503_does_not_kill_chapter_with_unknown_charge(monkeypatch):
    monkeypatch.delenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", raising=False)
    monkeypatch.setattr(api_proxy.time, "sleep", lambda _: None)
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")

    class _Resp:
        def __init__(self, status, headers, body):
            self.status_code, self.headers, self._body = status, headers, body
            self.ok = 200 <= status < 300
            self.text = str(body)

        def json(self):
            return self._body

        def close(self):
            pass

    # Simulate Benchmark I/J: an uncoded/ambiguous 503 followed by a healthy 200.
    seq = iter([
        _Resp(503, {}, {"error": {"code": "upstream_capacity_exceeded", "message": "busy"}}),
        _Resp(200, {"x-minirouter-cost-usd": "0.0006"}, {"usage": {"prompt_tokens": 200, "completion_tokens": 80}}),
    ])
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.30, tracks_cost=True, cancel_check=lambda: False,
        provider_id="minirouter", model="alibaba/qwen3.7-flash",
    )
    token = active_ledger.set(ledger)
    try:
        resp, _, _ = api_proxy.proxy_post(
            url=provider.chat_url, headers={}, payload={"model": "alibaba/qwen3.7-flash"},
            provider=provider, caller="translation", post_fn=lambda *a, **kw: next(seq), allow_local=True,
        )
    finally:
        active_ledger.reset(token)
    assert resp.status_code == 200
    assert ledger.can_send("primary")
    assert ledger.can_send("recovery")
    assert ledger.stop_reason("primary") is None
    snap = ledger.snapshot()
    assert snap["unbounded_unknown_requests"] == 0
    assert snap["attempts"][0]["billing_state"] == "pending_settlement"
    assert snap["attempts"][0]["reserved_usd"] == pytest.approx(0.01)


def test_minirouter_pre_dispatch_route_503_is_confirmed_free(monkeypatch):
    monkeypatch.delenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", raising=False)
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.30, tracks_cost=True, cancel_check=lambda: False,
        provider_id="minirouter", model="alibaba/qwen3.7-flash",
    )

    class _Resp:
        status_code = 503
        headers = {"x-minirouter-error-code": "no_available_route"}

        def json(self):
            return {"error": {"code": "no_available_route"}}

    with ledger.admission("translation"):
        ledger.record(
            caller="translation", provider_id="minirouter", model="alibaba/qwen3.7-flash",
            attempt=1, elapsed_ms=10, response=_Resp(), trusted_gateway=True,
        )
    snap = ledger.snapshot()
    assert snap["attempts"][0]["billing_state"] == "confirmed_free"
    assert snap["attempts"][0]["cost_usd"] == 0.0
    assert snap["reserved_unknown_usd"] == 0.0
    assert ledger.can_send("primary")


def test_vietnamese_murim_prompt_forbids_invented_han_viet_for_romanized_names():
    for setting in ("murim", "cultivation", None):
        p = prompts.system_prompt("Vietnamese", "vi", setting=setting)
        assert len(p) < 4300
        assert "Hán Việt" in p
        assert "romanized person names" in p
        assert "Cheon Yeo-Un" in p


def test_recovery_targets_prioritizes_story_boxes_and_caps_speculative_proposals():
    objs = [
        {"id": "prop1", "source_role": "text_proposal", "needs_review": True, "safe_to_inpaint": False},
        {"id": "story1", "source_role": "text_segmenter", "safe_to_inpaint": True},
        {"id": "story2", "source_role": "text_segmenter", "safe_to_inpaint": True},
    ]
    assert recovery_targets(objs, {}) == ["story1", "story2", "prop1"]
    # After 1 failed attempt, speculative text_proposal is not retried 3 times.
    assert recovery_targets(objs, {"prop1": 1, "story1": 1, "story2": 1}) == ["story1", "story2"]


def test_chapter_first_skips_intentional_non_story_blanks_during_recovery(monkeypatch):
    from app import editorial_gate, manifest_utils, series_memory
    from app.routers import translation

    class _Runner(ChapterFlowMixin):
        def __init__(self):
            self.settings = SimpleNamespace(
                execution_mode="chapter", url="", story_notes="",
                images_per_request=2, budget_usd=0.30, model="alibaba/qwen3.7-flash", target_lang="vi",
            )
            self.provider = SimpleNamespace(id="minirouter", tracks_cost=False)
            self.job = SimpleNamespace(
                chapter_id="test_blank", request_ledger=RequestLedger(), cancel_requested=False, cost_usd=0.0
            )
            self.report = {"translated": 0, "unreadable": 0, "review_flags": 0, "translate_errors": []}
            self.pages = [{
                "text_objects": [
                    {"id": "wm", "region": {"x1": 0, "y1": 0, "x2": 50, "y2": 20}, "translation": ""},
                    {"id": "story", "region": {"x1": 0, "y1": 30, "x2": 100, "y2": 60}, "translation": ""},
                ]
            }]
            self.restored = []

        def _manifest(self):
            return {"pages": self.pages, "source_lang": "en"}

        def _active_pages(self):
            return [0]

        def _join_stacked_lines(self, indices):
            pass

        async def _create_seam_mirrors(self):
            pass

        def _check_cancel(self):
            pass

        def _progress(self, *args):
            pass

        def _record_translation_stages(self, run):
            pass

        async def _keep_art(self, index, run):
            pass

        def _untranslated(self, index, only, blank):
            return [
                obj for obj in self.pages[index]["text_objects"]
                if not obj["translation"] and str(obj["id"]) not in blank and (only is None or str(obj["id"]) in only)
            ]

        async def _retry_untranslated(self, index, source, only, *, allow_requests):
            self.restored.append((index, only))

        async def _sync_seams(self):
            pass

        def _in_core(self, index, boxes):
            return boxes

    runner = _Runner()
    monkeypatch.setattr(manifest_utils, "get_manifest_lock", lambda cid: nullcontext())
    monkeypatch.setattr(manifest_utils, "load_manifest_raw", lambda cid: runner._manifest())
    monkeypatch.setattr(manifest_utils, "save_manifest_raw", lambda cid, m: None)
    monkeypatch.setattr(series_memory, "load", lambda key: series_memory.empty())
    monkeypatch.setattr(editorial_gate, "editorial_preflight", lambda *a, **kw: {"blockers": []})

    seen_recovery_ids = []

    async def fake_batch(reqs, **kwargs):
        lane = active_lane.get()
        with runner.job.request_ledger.admission("translation"):
            req = reqs[0]
            if lane == "primary":
                # Model intentionally leaves watermark "wm" blank (not in story_blank_ids),
                # while "story" is a story blank that still needs recovery.
                return {0: {"translation_run": {
                    "coverage_complete": True, "translated": 0,
                    "blank_ids": ["wm", "story"], "story_blank_ids": ["story"],
                }}}
            seen_recovery_ids.append(list(req.object_ids or []))
            runner.pages[0]["text_objects"][1]["translation"] = "Xin chào!"
            return {0: {"translation_run": {"coverage_complete": True, "translated": 1}}}

    monkeypatch.setattr(translation, "translate_pages_batch_in_context", fake_batch)
    asyncio.run(runner.chapter_translate())

    # Recovery must ONLY retry "story", never the intentionally blanked watermark "wm".
    assert seen_recovery_ids == [["story"]]
    assert runner.restored == []
    assert runner.report["chapter_recovery_pending"] == []
