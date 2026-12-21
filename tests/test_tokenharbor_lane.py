"""Weekly free-token budget + TokenHarbor lane wiring tests."""

from __future__ import annotations

import pytest

from app.ai_providers import PROVIDERS, resolve_provider
from app.translation import free_budget
from app.translation.cost import response_cost_usd
from app.translation.lane_routing import LaneCircuitOpen, LaneRoute, LaneRouter


@pytest.fixture(autouse=True)
def _budget_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_FREE_BUDGET_PATH", str(tmp_path / "free_budget.json"))
    free_budget.reset_for_tests()
    yield
    free_budget.reset_for_tests()


def _route(provider_id: str, model: str) -> LaneRoute:
    return LaneRoute(resolve_provider(provider_id, api_base="https://tokenharbor.ai/v1")
                     if provider_id == "tokenharbor" else PROVIDERS[provider_id], model, "k")


def test_tokenharbor_is_builtin_free_lane():
    provider = PROVIDERS["tokenharbor"]
    assert provider.api_base == "https://tokenharbor.ai/v1"
    assert provider.default_translation_model == "deepseek-v4.1-flash:free"
    assert provider.default_qc_model == "deepseek-v4.1-flash:free"
    assert provider.tracks_cost is True
    assert provider.supports_translation and provider.supports_visual_qc


def test_tokenharbor_free_models_cost_zero():
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    assert response_cost_usd(usage, "tokenharbor", "deepseek-v4.1-flash:free", None) == 0.0
    # Paid TokenHarbor models are not silently zeroed.
    assert response_cost_usd(usage, "tokenharbor", "deepseek-v4.1-flash-1214", None) is None


def test_free_budget_records_and_exhausts(monkeypatch):
    monkeypatch.setenv("MANGA_FREE_WEEKLY_TOKENS_TOKENHARBOR", "1000")
    free_budget.record_usage(
        "tokenharbor", "deepseek-v4.1-flash:free",
        {"prompt_tokens": 600, "completion_tokens": 100,
         "prompt_tokens_details": {"cached_tokens": 500}},
        now=1000.0,
    )
    assert free_budget.remaining("tokenharbor", now=1000.0) == 300
    assert free_budget.exhausted("tokenharbor", now=1000.0) is False
    snap = free_budget.snapshot(now=1000.0)["tokenharbor"]
    assert snap["used_tokens"] == 700 and snap["cached_tokens"] == 500
    free_budget.record_usage(
        "tokenharbor", "deepseek-v4.1-flash:free",
        {"prompt_tokens": 300, "completion_tokens": 50}, now=1001.0,
    )
    assert free_budget.exhausted("tokenharbor", now=1001.0) is True
    # Window rolls after 7 days.
    assert free_budget.exhausted("tokenharbor", now=1000.0 + free_budget.WEEK_S + 1) is False


def test_unguarded_provider_never_blocks():
    assert free_budget.remaining("deepseek") is None
    assert free_budget.exhausted("deepseek") is False


def test_budget_exhaustion_engages_fallback():
    primary = _route("tokenharbor", "deepseek-v4.1-flash:free")
    fallback = _route("deepseek", "deepseek-v4-flash")
    router = LaneRouter(
        primary, primary,
        vision_fallback=fallback, text_fallback=fallback,
        budget_guard=lambda route: route.provider_id != "tokenharbor",
    )
    lease = router.acquire("text")
    assert lease.fallback_used is True
    assert lease.provider.id == "deepseek"
    events = [h["event"] for h in router.snapshot()["history"]]
    assert "free_budget_exhausted" in events


def test_budget_exhaustion_without_fallback_fails_as_quota():
    primary = _route("tokenharbor", "deepseek-v4.1-flash:free")
    router = LaneRouter(primary, budget_guard=lambda route: False)
    with pytest.raises(LaneCircuitOpen) as excinfo:
        router.acquire("vision")
    assert excinfo.value.failure_class == "quota"
    assert excinfo.value.wait_worthy is False


def test_broken_budget_guard_never_blocks():
    primary = _route("tokenharbor", "deepseek-v4.1-flash:free")

    def boom(route):
        raise RuntimeError("guard exploded")

    router = LaneRouter(primary, budget_guard=boom)
    lease = router.acquire("text")
    assert lease.fallback_used is False
