from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from app import api_proxy
from app.ai_mode.chapter_flow import chapter_request_limit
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
        # Kimi K3.x is a reasoning model: without this, Reader-First's
        # medium/low effort policy was silently dropped and the gateway
        # default burned ~75% of completion tokens on reasoning
        # (live TokenRouter kimi-k3.2-flash, 2026-12-29).
        "moonshotai/kimi-k3.2-flash",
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
    monkeypatch.delenv("MANGA_TRANSLATION_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("MANGA_TRANSLATION_REASONING_MAX_TOKENS", raising=False)
    assert reasoning_payload_fields("meta/muse-ember", stage="l5_qa", reasoning_effort="low") == {
        "reasoning": {"max_tokens": 256},
    }
    assert reasoning_payload_fields("meta/muse-ember", stage="review", reasoning_effort="minimal") == {
        "reasoning": {"max_tokens": 128},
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


def test_vietnamese_murim_prompt_uses_full_han_viet_for_person_names():
    for setting in ("murim", "cultivation", None):
        p = prompts.system_prompt("Vietnamese", "vi", setting=setting)
        assert len(p) < 4300
        assert "Hán Việt" in p
        assert "person names" in p

