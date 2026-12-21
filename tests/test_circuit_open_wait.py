"""Regression: circuit-open with no fallback must not drop the call.

wf_full measurement (2026-12-20): DS vision lane hit 429s, breaker opened
for 120s, and every L1 batch during the window died on LaneCircuitOpen —
72 items never read. With no fallback configured, the transport must wait
out the breaker cooldown (bounded, cancel-aware) and retry instead of
failing the batch outright.
"""

from __future__ import annotations

import pytest
import requests

from app.translation import lane_routing
from app.translation.lane_routing import LaneCircuitOpen, LaneRouter
from app.translation.reader_first import ReaderFirstClient

from tests.test_lane_routing import _install_fake_proxy, _ok_response, _provider, _route


def test_call_waits_out_breaker_cooldown_without_fallback(monkeypatch) -> None:
    # Cooldown must exceed the transient-retry sleeps (1s + 2s) so the third
    # attempt really faces an open breaker.
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 5.0)
    router = LaneRouter(_route("vision-a"))  # no fallback
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    attempts = {"n": 0}

    def handler(model, has_image, payload):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise requests.Timeout("read timed out")
        return _ok_response({"items": []}, model)

    _install_fake_proxy(monkeypatch, handler)
    data, _answer, _usage, _cost = client._call_chat_json(
        [{"role": "user", "content": [
            {"type": "text", "text": "read"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
        ]}],
        stage_tag="l1_read",
    )
    assert data == {"items": []}
    assert attempts["n"] == 3


def test_call_still_fails_after_wait_budget_exhausted(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 30.0)
    # Lane wait knobs parse in one place (lane_routing helpers, read at
    # acquire time), so the budget is set through the env var.
    monkeypatch.setenv("MANGA_LANE_CIRCUIT_WAIT_BUDGET_S", "0.5")
    router = LaneRouter(_route("vision-a"))  # no fallback
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )

    def handler(model, has_image, payload):
        raise requests.Timeout("read timed out")

    _install_fake_proxy(monkeypatch, handler)
    with pytest.raises(LaneCircuitOpen):
        client._call_chat_json(
            [{"role": "user", "content": [
                {"type": "text", "text": "read"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
            ]}],
            stage_tag="l1_read",
        )


def test_wait_worthy_only_for_transient_failure_classes():
    for kind in ("auth", "quota", "other", "permanent", "unreachable"):
        exc = LaneCircuitOpen("text", "p", "m", 0.0, failure_class=kind)
        assert not exc.wait_worthy, kind
    exc = LaneCircuitOpen("text", "p", "m", 0.0, failure_class="transient")
    assert exc.wait_worthy
