"""Hot-swap decisions D1/D2/D3 (user orders 2026-12-21 07:24 +07).

D1: postprocess/audit calls route through LaneRouter (leases, breaker,
fallback, swap-following) instead of hammering a dead primary lane
(wf_kill_vision measurement: 36 attempts vs dead Ember, 36x 502, 0 ok).

D2: waterfall L4 gets a second bounded missing-ID cleanup sweep; IDs still
missing after sweep 2 are blocker-reported, never silently dropped.

D3: the flat 300s circuit wait is replaced by transient-vs-permanent
classification. Transient lanes (429/queueing/timeout/5xx) wait with
periodic probes and resume the moment a probe succeeds; permanent lanes
(401/403 auth, quota) fail fast; a lane that dies permanently mid-wait
(probe flips permanent, or repeated connection refusals) aborts the wait
early instead of burning the whole budget. Probe endpoint-shape answers
(400/404/405/3xx from GET /models) are inconclusive, never permanent: a
gateway without /models must not falsely kill a transient lane (review
fix 2026-12-21); a genuinely wrong route still fails fast at the
physical attempt. Probes are GET /models health checks: they never
consume a physical attempt and never enter the routed-model ledger.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
import requests

from app import api_proxy
from app.ai_providers import PROVIDERS
from app.translation import lane_routing
from app.translation.lane_routing import (
    TEXT,
    VISION,
    LaneCircuitOpen,
    LaneRoute,
    LaneRouter,
    acquire_with_wait,
    classify_probe,
)
from app.translation.reader_first import ReaderFirstClient
from app.translation.waterfall_session import WaterfallItem, WaterfallSessionClient

from tests.test_lane_routing import _install_fake_proxy, _ok_response, _provider, _route
from tests.test_waterfall_session import _dummy_provider


# ---------------------------------------------------------------------------
# D3: classification + acquire_with_wait (fake clock, no real sleeping)
# ---------------------------------------------------------------------------

class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.now += float(seconds)


def _open_breaker(router: LaneRouter, role: str = VISION, error: str = "HTTP 429") -> None:
    for _ in range(2):
        router.record_failure(router.acquire(role), RuntimeError(error))


def test_circuit_open_carries_failure_class() -> None:
    router = LaneRouter(_route("vision-a"))
    _open_breaker(router, error="HTTP 429: slow down")
    with pytest.raises(LaneCircuitOpen) as caught:
        router.acquire(VISION)
    assert caught.value.failure_class == "transient"
    assert caught.value.wait_worthy is True
    assert caught.value.last_status == 429


def test_quota_open_is_not_wait_worthy() -> None:
    router = LaneRouter(_route("vision-a"))
    router.record_failure(router.acquire(VISION), RuntimeError("HTTP 402: quota exhausted"))
    with pytest.raises(LaneCircuitOpen) as caught:
        router.acquire(VISION)
    assert caught.value.failure_class == "quota"
    assert caught.value.wait_worthy is False


def test_classify_probe_outcomes() -> None:
    assert classify_probe(200, None) == "ok"
    assert classify_probe(429, None) == "transient"
    assert classify_probe(503, None) == "transient"
    assert classify_probe(401, None) == "permanent"
    assert classify_probe(402, None) == "permanent"
    assert classify_probe(403, None) == "permanent"
    # Endpoint-shape answers are inconclusive (review fix 2026-12-21):
    # a gateway without /models must not falsely kill a transient lane.
    assert classify_probe(404, None) == "transient"
    assert classify_probe(405, None) == "transient"
    assert classify_probe(400, None) == "transient"
    assert classify_probe(302, None) == "transient"
    assert classify_probe(None, requests.Timeout("read timed out")) == "transient"
    assert classify_probe(None, requests.ConnectionError("Connection refused")) == "unreachable"


def test_wait_resumes_on_probe_success_without_burning_cooldown(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    _open_breaker(router)
    clock = _FakeClock()
    probes = {"n": 0}

    def probe(route):
        probes["n"] += 1
        return "transient" if probes["n"] < 2 else "ok"

    lease, waited = acquire_with_wait(
        router, VISION, budget_s=300.0, probe_fn=probe, probe_interval_s=10.0,
        sleep_fn=clock.sleep, monotonic=clock.monotonic,
    )
    assert lease.model == "vision-a"
    assert probes["n"] == 2
    assert waited <= 25.0  # resumed on probe success, not after the 120s cooldown
    assert router.snapshot()["roles"][VISION]["circuit_open"] is False
    events = [h["event"] for h in router.snapshot()["history"]]
    assert "lane_probe" in events and "circuit_closed" in events


def test_wait_fails_fast_for_permanent_lane(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    router.record_failure(router.acquire(VISION), RuntimeError("HTTP 402: quota exhausted"))
    clock = _FakeClock()
    with pytest.raises(LaneCircuitOpen) as caught:
        acquire_with_wait(
            router, VISION, budget_s=300.0,
            probe_fn=lambda route: "ok",  # must never be consulted
            sleep_fn=clock.sleep, monotonic=clock.monotonic,
        )
    assert caught.value.failure_class == "quota"
    assert clock.sleeps == []  # fail fast: no waiting at all


def test_wait_aborts_when_probe_turns_permanent(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    _open_breaker(router)
    clock = _FakeClock()
    outcomes = iter(["transient", "permanent"])
    with pytest.raises(LaneCircuitOpen) as caught:
        acquire_with_wait(
            router, VISION, budget_s=300.0,
            probe_fn=lambda route: next(outcomes), probe_interval_s=10.0,
            sleep_fn=clock.sleep, monotonic=clock.monotonic,
        )
    assert caught.value.failure_class == "permanent"
    assert clock.now - 1000.0 <= 25.0  # aborted early, not 300s
    assert router.snapshot()["roles"][VISION]["circuit_open"] is True


def test_wait_aborts_after_repeated_connection_refusals(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    _open_breaker(router)
    clock = _FakeClock()
    probes = {"n": 0}

    def probe(route):
        probes["n"] += 1
        return "unreachable"

    with pytest.raises(LaneCircuitOpen) as caught:
        acquire_with_wait(
            router, VISION, budget_s=300.0, probe_fn=probe,
            probe_interval_s=10.0, dead_probe_threshold=3,
            sleep_fn=clock.sleep, monotonic=clock.monotonic,
        )
    assert probes["n"] == 3
    assert caught.value.failure_class == "unreachable"
    assert clock.now - 1000.0 <= 35.0


def test_wait_still_bounded_by_budget_for_transient_lane(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    _open_breaker(router)
    clock = _FakeClock()
    with pytest.raises(LaneCircuitOpen) as caught:
        acquire_with_wait(
            router, VISION, budget_s=25.0,
            probe_fn=lambda route: "transient", probe_interval_s=10.0,
            sleep_fn=clock.sleep, monotonic=clock.monotonic,
        )
    assert caught.value.failure_class == "transient"
    assert clock.now - 1000.0 <= 25.0


def test_wait_is_cancel_aware(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    _open_breaker(router)
    clock = _FakeClock()
    with pytest.raises(RuntimeError, match="cancelled"):
        acquire_with_wait(
            router, VISION, budget_s=300.0,
            cancel_check=lambda: clock.now > 1005.0,
            probe_fn=lambda route: "transient", probe_interval_s=10.0,
            sleep_fn=clock.sleep, monotonic=clock.monotonic,
        )


# ---------------------------------------------------------------------------
# D3: waterfall transport integration (a0a317c13 scenario + permanent lane)
# ---------------------------------------------------------------------------

_SHEET_MSG = [{"role": "user", "content": [
    {"type": "text", "text": "read"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
]}]


def test_transient_burst_recovers_via_probe_zero_lost(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    monkeypatch.setenv("MANGA_LANE_PROBE_INTERVAL_S", "0.05")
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
    probes = {"n": 0}

    def probe(route):
        probes["n"] += 1
        return "ok"

    client._lane_probe_fn = probe
    data, _answer, _usage, _cost = client._call_chat_json(_SHEET_MSG, stage_tag="l1_read")
    assert data == {"items": []}
    assert attempts["n"] == 3  # probes never consume a physical attempt
    assert probes["n"] >= 1


def test_permanent_auth_lane_fails_fast_in_transport(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    attempts = {"n": 0}

    class _Resp:
        status_code = 401
        headers: dict = {}
        text = "bad key"

        def json(self):
            return {"error": "bad key"}

        def close(self):
            pass

    def handler(model, has_image, payload):
        attempts["n"] += 1
        return _Resp()

    _install_fake_proxy(monkeypatch, handler)
    client._lane_probe_fn = lambda route: "ok"
    with pytest.raises(RuntimeError, match="HTTP 401"):
        client._call_chat_json(_SHEET_MSG, stage_tag="l1_read")
    assert attempts["n"] == 1  # auth surfaces immediately; no wait, no retry burn


def test_lane_dying_mid_wait_aborts_transport_call(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    monkeypatch.setenv("MANGA_LANE_PROBE_INTERVAL_S", "0.05")
    router = LaneRouter(_route("vision-a"))
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )

    def handler(model, has_image, payload):
        raise requests.Timeout("read timed out")

    _install_fake_proxy(monkeypatch, handler)
    client._lane_probe_fn = lambda route: "permanent"
    with pytest.raises(LaneCircuitOpen) as caught:
        client._call_chat_json(_SHEET_MSG, stage_tag="l1_read")
    assert caught.value.failure_class == "permanent"


# ---------------------------------------------------------------------------
# D1: postprocess/audit routing
# ---------------------------------------------------------------------------

def test_audit_route_fails_over_and_follows_swaps() -> None:
    from app.ai_mode.postprocess_tools import _audit_turn_route

    router = LaneRouter(_route("vision-a"))
    router.set_route(VISION, _route("vision-a"), fallback=_route("vision-b"))
    provider, model, _key, lease = _audit_turn_route(
        router, _provider(), "vision-a", "test-key", cancel_check=None, probe_fn=None,
    )
    assert model == "vision-a" and lease is not None and not lease.fallback_used
    # Kill the primary: two transient failures open the breaker.
    router.record_failure(lease, RuntimeError("HTTP 502"))
    _p, _m, _k, lease2 = _audit_turn_route(
        router, _provider(), "vision-a", "test-key", cancel_check=None, probe_fn=None,
    )
    router.record_failure(lease2, RuntimeError("HTTP 502"))
    _p, model3, _k, lease3 = _audit_turn_route(
        router, _provider(), "vision-a", "test-key", cancel_check=None, probe_fn=None,
    )
    assert model3 == "vision-b" and lease3.fallback_used is True
    # Mid-job swap: the next audit turn must follow it.
    router.set_route(VISION, _route("vision-c"))
    _p, model4, _k, lease4 = _audit_turn_route(
        router, _provider(), "vision-a", "test-key", cancel_check=None, probe_fn=None,
    )
    assert model4 == "vision-c" and lease4.generation == router.generation(VISION)


def test_audit_route_without_router_keeps_legacy_route() -> None:
    from app.ai_mode.postprocess_tools import _audit_turn_route

    provider, model, key, lease = _audit_turn_route(
        None, _provider(), "vision-a", "test-key", cancel_check=None, probe_fn=None,
    )
    assert model == "vision-a" and key == "test-key" and lease is None


def test_audit_route_permanent_circuit_fails_fast() -> None:
    from app.ai_mode.postprocess_tools import _audit_turn_route

    router = LaneRouter(_route("vision-a"))
    router.record_failure(router.acquire(VISION), RuntimeError("HTTP 402: quota exhausted"))
    with pytest.raises(LaneCircuitOpen):
        _audit_turn_route(
            router, _provider(), "vision-a", "test-key",
            cancel_check=None, probe_fn=lambda route: "ok",
        )


def test_render_repair_passes_lane_router(monkeypatch) -> None:
    from app.ai_mode import postprocess_tools
    from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings

    settings = AIModeSettings(url="https://example.com/c/1", provider="openai", model="vision-a")
    manifest = {"pages": [{"text_objects": [
        {"id": "t1", "translation_input_text": "hello", "translation": "xin chào"},
    ]}]}
    job = AIModeJob(job_id="j", settings=settings, chapter_id="ch-d1", stage="render",
                    stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_active_pages", lambda: [0])
    monkeypatch.setattr(postprocess_tools, "_flagged_repair_pages",
                        lambda m, include_unflagged=False: [{"page_index": 0}])
    captured: dict = {}

    def _repair(*_args, **kwargs):
        captured.update(kwargs)
        return {"status": "completed"}

    monkeypatch.setattr(postprocess_tools, "run_postprocess_repair_for_pages", _repair)
    asyncio.run(runner._run_postprocess_repair())
    assert captured.get("lane_router") is runner.lane_router


def test_vision_json_routes_through_lane_router(monkeypatch) -> None:
    from app.ai_mode import vision_json

    router = LaneRouter(_route("vision-a"))
    router.set_route(VISION, _route("vision-a"), fallback=_route("vision-b"))
    calls: list[str] = []

    class _Resp:
        def __init__(self, status: int, payload: dict):
            self.status_code = status
            self.headers: dict = {}
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

        def close(self):
            pass

    def fake_proxy_post(*, url, headers, payload, provider, **kwargs):
        model = payload.get("model")
        calls.append(model)
        if model == "vision-a":
            return _Resp(502, {"error": "bad gateway"}), payload, {}
        return _Resp(200, {
            "model": model,
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            "choices": [{"finish_reason": "stop",
                         "message": {"content": json.dumps({"ok": True})}}],
        }), payload, {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    img = np.full((40, 40, 3), 255, dtype=np.uint8)
    result = vision_json.request_vision_json(
        _provider(), "vision-a", "test-key", "scan", [("p1", img)],
        lane_router=router,
    )
    assert result.data == {"ok": True}
    assert calls == ["vision-a", "vision-a", "vision-b"]  # 2 transient tries open breaker, then failover
    assert result.model == "vision-b"


# ---------------------------------------------------------------------------
# D2: waterfall L4 second cleanup sweep
# ---------------------------------------------------------------------------

def _l4_client(monkeypatch, l4_handler):
    client = WaterfallSessionClient(
        provider=_dummy_provider(),
        api_key="test-key",
        model="deepseek/deepseek-v4.1-flash-1017",
        target_lang="vi",
    )
    prompts: list[str] = []

    def fake_chat(self, messages, *, reasoning_effort="none", max_tokens=33000,
                  read_timeout_s=180, stage_tag="translate", retries=2):
        if stage_tag == "l1_ocr":
            return {"1": {"t": "LOGOUT COMPLETE.", "k": "ui"},
                    "2": {"t": "UGH...", "k": "speech"}}, "{}", {}, 0.0
        if stage_tag == "l2_grounding":
            return {"1": {"spk": "System", "to": "?", "tone": "", "cue": "", "conf": "high"},
                    "2": {"spk": "Hero", "to": "?", "tone": "", "cue": "", "conf": "high"}}, "{}", {}, 0.0
        if stage_tag == "l3_director":
            return {"setting": "modern", "characters": {}, "address_matrix": {},
                    "glossary": {}, "speaker_map": {}, "inspect_pages": []}, "{}", {}, 0.0
        if stage_tag == "l4_session":
            user_txt = str(messages[-1]["content"])
            prompts.append(user_txt)
            return l4_handler(len(prompts), user_txt)
        return {"fixes": []}, '{"fixes":[]}', {}, 0.0

    monkeypatch.setattr(WaterfallSessionClient, "_call_chat_json", fake_chat)
    return client, prompts


def _l4_items() -> list[WaterfallItem]:
    return [
        WaterfallItem(seq=1, page_index=0, obj_id="o1",
                      region={"x1": 0, "y1": 0, "x2": 100, "y2": 50}, sig="0,0,100,50"),
        WaterfallItem(seq=2, page_index=1, obj_id="o2",
                      region={"x1": 0, "y1": 0, "x2": 100, "y2": 50}, sig="0,0,100,50"),
    ]


def test_l4_second_sweep_recovers_ids_missing_after_first_cleanup(monkeypatch) -> None:
    def l4_handler(call_no, _prompt):
        if call_no == 1:
            return {"1": "ĐĂNG XUẤT HOÀN TẤT."}, '{"1":"ĐĂNG XUẤT HOÀN TẤT."}', {}, 0.0
        if call_no == 2:
            return {}, "{}", {}, 0.0  # sweep 1 still misses #2
        return {"2": "HỰ..."}, '{"2":"HỰ..."}', {}, 0.0  # sweep 2 recovers

    client, prompts = _l4_client(monkeypatch, l4_handler)
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(_l4_items(), image_loader=lambda _pi: img)
    assert len(prompts) == 3
    assert "#2 [speech]: UGH..." in prompts[2]
    assert res.items[1].vi_text == "HỰ..."
    bucket = res.stage_stats["l4_session"]
    assert bucket["cleanup_sweeps"] == 2
    assert bucket["cleanup_recovered"] == [0, 1]
    assert bucket["cleanup_calls"] == 2


def test_l4_second_sweep_is_bounded_and_blocker_reports(monkeypatch) -> None:
    def l4_handler(call_no, _prompt):
        if call_no == 1:
            return {"1": "ĐĂNG XUẤT HOÀN TẤT."}, '{"1":"ĐĂNG XUẤT HOÀN TẤT."}', {}, 0.0
        return {}, "{}", {}, 0.0  # both sweeps miss #2

    client, prompts = _l4_client(monkeypatch, l4_handler)
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(_l4_items(), image_loader=lambda _pi: img)
    assert len(prompts) == 3  # exactly one extra sweep, never a third
    assert res.items[1].vi_text == ""
    assert any("L4 missing translations" in err for err in res.errors)
    bucket = res.stage_stats["l4_session"]
    assert bucket["cleanup_sweeps"] == 2
    assert bucket["cleanup_recovered"] == [0, 0]
