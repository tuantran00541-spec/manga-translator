"""Lane hot-swap Option B: per-pass routes, breaker, fingerprints, ledger."""

from __future__ import annotations

import copy
import json
import threading

import numpy as np
import pytest
import requests

from app import api_proxy
from app.ai_mode.job import AIModeJob, AIModeJobManager, AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS
from app.translation.lane_routing import (
    TEXT,
    VISION,
    LaneCircuitOpen,
    LaneRoute,
    LaneRouter,
    classify_failure,
)
from app.translation.reader_first import PASS2_CHUNK_SIZE, ReaderFirstClient
from app.translation.request_ledger import RequestLedger, active_ledger, route_context
from app.translation.waterfall_session import WaterfallItem


def _provider():
    # Builtin provider: _call_openai_messages skips validate_url for builtins,
    # so the fake-proxy tests never touch DNS.
    return PROVIDERS["openai"]


def _route(model: str, key: str = "test-key") -> LaneRoute:
    return LaneRoute(_provider(), model, key)


# --------------------------------------------------------------------------
# LaneRouter / circuit breaker
# --------------------------------------------------------------------------

def test_classify_failure() -> None:
    assert classify_failure(RuntimeError("MiniRouter HTTP 401: bad key")) == "auth"
    assert classify_failure(RuntimeError("MiniRouter HTTP 403: forbidden")) == "auth"
    assert classify_failure(RuntimeError("MiniRouter HTTP 502: bad gateway")) == "transient"
    assert classify_failure(RuntimeError("MiniRouter HTTP 429: slow down")) == "transient"
    wrapped = RuntimeError("MiniRouter waterfall request failed: ")
    wrapped.__cause__ = requests.Timeout("read timed out")
    assert classify_failure(wrapped) == "transient"
    assert classify_failure(ValueError("bad payload")) == "other"


def test_breaker_opens_after_transient_failures_and_fails_fast() -> None:
    router = LaneRouter(_route("vision-a"))
    lease = router.acquire(VISION)
    assert router.record_failure(lease, RuntimeError("HTTP 502")) == "transient"
    lease = router.acquire(VISION)  # one failure: still closed
    assert router.record_failure(lease, RuntimeError("HTTP 503")) == "transient"
    with pytest.raises(LaneCircuitOpen):
        router.acquire(VISION)
    snap = router.snapshot()
    assert snap["roles"][VISION]["circuit_open"] is True
    assert "test-key" not in json.dumps(snap)


def test_auth_failure_never_trips_breaker() -> None:
    router = LaneRouter(_route("vision-a"))
    for _ in range(5):
        lease = router.acquire(VISION)
        assert router.record_failure(lease, RuntimeError("HTTP 401: bad key")) == "auth"
    lease = router.acquire(VISION)  # still served: auth surfaces, never masked
    assert lease.model == "vision-a"
    assert router.snapshot()["roles"][VISION]["circuit_open"] is False


def test_breaker_fails_over_to_fallback_and_recovers() -> None:
    router = LaneRouter(_route("vision-a"))
    router.set_route(VISION, _route("vision-a"), fallback=_route("vision-b"))
    for _ in range(2):
        lease = router.acquire(VISION)
        router.record_failure(lease, RuntimeError("HTTP 504"))
    lease = router.acquire(VISION)
    assert lease.model == "vision-b"
    assert lease.fallback_used is True
    router.record_success(lease)
    events = [h["event"] for h in router.snapshot()["history"]]
    assert "circuit_open" in events and "fallback_engaged" in events


def test_route_swap_resets_breaker_and_bumps_generation() -> None:
    router = LaneRouter(_route("text-a"))
    for _ in range(2):
        router.record_failure(router.acquire(TEXT), RuntimeError("HTTP 500"))
    with pytest.raises(LaneCircuitOpen):
        router.acquire(TEXT)
    router.set_route(TEXT, _route("text-b"))
    lease = router.acquire(TEXT)
    assert lease.model == "text-b"
    assert lease.generation == 1
    assert router.snapshot()["roles"][TEXT]["circuit_open"] is False


# --------------------------------------------------------------------------
# Reader-First app-path routing (through _call_chat_json -> proxy_post)
# --------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, payload: dict):
        self.status_code = 200
        self.headers: dict = {}
        self._payload = payload

    def json(self):
        return self._payload

    def close(self):
        pass


def _ok_response(content: dict, model: str) -> _FakeResponse:
    return _FakeResponse({
        "model": model,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps(content)},
        }],
    })


def _rf_items(count: int) -> list[WaterfallItem]:
    return [
        WaterfallItem(
            seq=i + 1, page_index=i // 4, obj_id=f"p{i // 4}_b{i % 4}",
            region={"x1": 10, "y1": 10 + (i % 4) * 30, "x2": 80, "y2": 35 + (i % 4) * 30},
            sig=f"s{i}", char_budget=30,
        )
        for i in range(count)
    ]


def _install_fake_proxy(monkeypatch, handler):
    calls: list[dict] = []

    def fake_proxy_post(*, url, headers, payload, provider, **kwargs):
        model = payload.get("model")
        has_image = any(
            isinstance(m.get("content"), list)
            and any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
            for m in payload.get("messages") or []
        )
        calls.append({"model": model, "has_image": has_image, "provider": provider.id})
        return handler(model, has_image, payload), payload, {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    return calls


def _sheet_and_translate_handler(total: int):
    def handler(model, has_image, payload):
        if has_image:
            return _ok_response(
                {"items": [
                    {"id": i, "src": f"S{i}", "kind": "speech", "spk": "A", "to": "B"}
                    for i in range(1, total + 1)
                ]},
                model,
            )
        # Pass 2 runs multi-turn since f2033f794: the current chunk's script
        # is in the LAST user message, earlier chunks ride as history.
        prompt = next(
            m["content"] for m in reversed(payload["messages"])
            if m.get("role") == "user" and "script = " in str(m.get("content"))
        )
        script = json.loads(prompt.split("script = ", 1)[1])
        return _ok_response(
            {"translations": [{"id": row["id"], "text": f"V{row['id']}"} for row in script]},
            model,
        )
    return handler


def test_reader_first_split_lanes_use_per_pass_models(monkeypatch) -> None:
    total = 4
    calls = _install_fake_proxy(monkeypatch, _sheet_and_translate_handler(total))
    router = LaneRouter(_route("vision-model"), _route("text-model"))
    client = ReaderFirstClient(
        _provider(), "vision-model", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(_rf_items(total), image_loader=lambda _pi: img)

    assert not res.errors
    image_calls = [c for c in calls if c["has_image"]]
    text_calls = [c for c in calls if not c["has_image"]]
    assert image_calls and all(c["model"] == "vision-model" for c in image_calls)
    assert text_calls and all(c["model"] == "text-model" for c in text_calls)
    prov = res.route_provenance["1"]
    assert prov["vision"]["model"] == "vision-model"
    assert prov["text"]["model"] == "text-model"
    assert res.stage_stats["reader_first"]["routes"]["roles"][TEXT]["model"] == "text-model"


def test_reader_first_mid_job_text_swap_applies_to_next_chunk(monkeypatch) -> None:
    total = PASS2_CHUNK_SIZE + 5
    router = LaneRouter(_route("vision-model"), _route("text-a"))
    base_handler = _sheet_and_translate_handler(total)
    swapped = {"done": False}

    def handler(model, has_image, payload):
        response = base_handler(model, has_image, payload)
        if not has_image and not swapped["done"]:
            swapped["done"] = True
            router.set_route(TEXT, _route("text-b"))
        return response

    calls = _install_fake_proxy(monkeypatch, handler)
    client = ReaderFirstClient(
        _provider(), "vision-model", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(_rf_items(total), image_loader=lambda _pi: img)

    assert not res.errors
    text_models = [c["model"] for c in calls if not c["has_image"]]
    assert text_models == ["text-a", "text-b"]
    assert res.route_provenance["1"]["text"]["model"] == "text-a"
    assert res.route_provenance[str(total)]["text"]["model"] == "text-b"


def _run_until_chunk2_death(monkeypatch, router, total):
    base_handler = _sheet_and_translate_handler(total)
    state = {"text_calls": 0}

    def handler(model, has_image, payload):
        if not has_image:
            state["text_calls"] += 1
            if state["text_calls"] == 2:
                raise KeyboardInterrupt("simulated VM death")
        return base_handler(model, has_image, payload)

    _install_fake_proxy(monkeypatch, handler)
    saved: list[dict] = []
    client = ReaderFirstClient(
        _provider(), "vision-model", "test-key",
        target_lang="vi", workers=1, lane_router=router,
        checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    with pytest.raises(KeyboardInterrupt):
        client.run_chapter(_rf_items(total), image_loader=lambda _pi: img)
    assert saved and len(saved[-1]["pass2_by_id"]) == PASS2_CHUNK_SIZE
    assert saved[-1]["pass2_script_hashes"]
    return saved[-1]


def test_text_lane_change_resume_keeps_pass1_and_finished_chunks(monkeypatch) -> None:
    total = PASS2_CHUNK_SIZE + 5
    ckpt = _run_until_chunk2_death(
        monkeypatch, LaneRouter(_route("vision-model"), _route("text-a")), total
    )

    calls = _install_fake_proxy(monkeypatch, _sheet_and_translate_handler(total))
    client = ReaderFirstClient(
        _provider(), "vision-model", "test-key",
        target_lang="vi", workers=1,
        lane_router=LaneRouter(_route("vision-model"), _route("text-b")),
    )
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(
        _rf_items(total), image_loader=lambda _pi: img, checkpoint_state=ckpt
    )

    assert not res.errors
    assert [c for c in calls if c["has_image"]] == []  # Pass 1 fully resumed
    text_calls = [c for c in calls if not c["has_image"]]
    assert len(text_calls) == 1 and text_calls[0]["model"] == "text-b"
    assert res.route_provenance["1"]["text"]["model"] == "text-a"
    assert res.route_provenance[str(total)]["text"]["model"] == "text-b"
    assert all(it.vi_text == f"V{it.seq}" for it in res.items)


def test_vision_lane_change_resume_rereads_but_keeps_matching_translations(monkeypatch) -> None:
    total = PASS2_CHUNK_SIZE + 5
    ckpt = _run_until_chunk2_death(
        monkeypatch, LaneRouter(_route("vision-model"), _route("text-a")), total
    )

    calls = _install_fake_proxy(monkeypatch, _sheet_and_translate_handler(total))
    client = ReaderFirstClient(
        _provider(), "vision-model-2", "test-key",
        target_lang="vi", workers=1,
        lane_router=LaneRouter(_route("vision-model-2"), _route("text-a")),
    )
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(
        _rf_items(total), image_loader=lambda _pi: img, checkpoint_state=ckpt
    )

    assert not res.errors
    image_calls = [c for c in calls if c["has_image"]]
    assert image_calls and all(c["model"] == "vision-model-2" for c in image_calls)
    # Script lines unchanged after re-read: chunk 1 translations survive by
    # script hash, only the unfinished chunk is translated.
    text_calls = [c for c in calls if not c["has_image"]]
    assert len(text_calls) == 1
    assert res.route_provenance["1"]["vision"]["model"] == "vision-model-2"
    assert res.route_provenance["1"]["text"]["model"] == "text-a"


def test_vision_breaker_fails_over_within_one_call(monkeypatch) -> None:
    router = LaneRouter(_route("vision-a"))
    router.set_route(VISION, _route("vision-a"), fallback=_route("vision-b"))
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    seen_models: list[str] = []

    def handler(model, has_image, payload):
        seen_models.append(model)
        if model == "vision-a":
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
    assert seen_models == ["vision-a", "vision-a", "vision-b"]


# --------------------------------------------------------------------------
# Ledger routed-model truth + carry-over
# --------------------------------------------------------------------------

class _LedgerResponse:
    status_code = 200
    headers: dict = {}

    def json(self):
        return {
            "model": "upstream/actual-model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [{"finish_reason": "stop"}],
        }

    def close(self):
        pass


def test_ledger_records_routed_model_and_route_aggregate() -> None:
    ledger = RequestLedger()
    with route_context("text", 3):
        ledger.record(
            caller="ai_mode:translate", provider_id="minirouter", model="sent-model",
            attempt=1, elapsed_ms=5, response=_LedgerResponse(),
            provider_base="https://api.minirouter.sh/v1",
        )
    snap = ledger.snapshot()
    row = snap["attempts"][0]
    assert row["model"] == "sent-model"
    assert row["response_model"] == "upstream/actual-model"
    assert row["routed_model"] == "upstream/actual-model"
    assert row["provider_base"] == "https://api.minirouter.sh/v1"
    assert row["route_role"] == "text" and row["route_generation"] == 3
    route = snap["routes"]["text:minirouter:upstream/actual-model"]
    assert route["requests"] == 1 and route["ok_requests"] == 1


def test_ledger_carry_over_survives_resume() -> None:
    first = RequestLedger()
    first.record(
        caller="ai_mode:translate", provider_id="minirouter", model="m",
        attempt=1, elapsed_ms=5, response=_LedgerResponse(),
    )
    snap = first.snapshot()
    assert snap["requests"] == 1

    resumed = RequestLedger()
    assert resumed.seed_from_snapshot(snap) is True
    resumed.configure_chapter(
        budget_usd=1.0, tracks_cost=False, cancel_check=lambda: False,
        provider_id="minirouter", model="m",
    )
    resumed.record(
        caller="ai_mode:translate", provider_id="minirouter", model="m2",
        attempt=1, elapsed_ms=5, response=_LedgerResponse(),
    )
    out = resumed.snapshot()
    assert out["requests"] == 2
    assert out["carried_over_requests"] == 1
    assert out["attempts"][0]["carried_over"] is True
    assert out["attempts"][1]["request_id"] == 2


# --------------------------------------------------------------------------
# Checkpoint atomicity + ledger/routes payload
# --------------------------------------------------------------------------

def test_atomic_write_json_concurrent_writers_never_tear(tmp_path) -> None:
    from app.ai_mode.checkpoint import _atomic_write_json

    path = tmp_path / "ai_mode_job.json"
    payloads = [{"writer": i, "blob": "x" * 5000} for i in range(8)]

    def write(payload):
        for _ in range(10):
            _atomic_write_json(path, payload)

    threads = [threading.Thread(target=write, args=(p,)) for p in payloads]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    final = json.loads(path.read_text(encoding="utf-8"))
    assert final in payloads
    assert not list(tmp_path.glob("*.tmp"))


def test_job_checkpoint_carries_ledger_and_routes(tmp_path, monkeypatch) -> None:
    import app.ai_mode.checkpoint as checkpoint
    import app.config as config

    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    chapter_id = "a1b2c3d5"
    (tmp_path / chapter_id).mkdir(parents=True)
    settings = AIModeSettings(
        url="", provider="minirouter", model="vision-model",
        execution_mode="reader_first", chapter_id=chapter_id,
        translate_provider="minirouter", translate_model="text-model",
    )
    job = AIModeJob(job_id="job-1", settings=settings, chapter_id=chapter_id, status="running")
    job.stages = {"translate": {"status": "running"}}
    job.request_ledger.record(
        caller="ai_mode:translate", provider_id="minirouter", model="text-model",
        attempt=1, elapsed_ms=5, response=_LedgerResponse(),
    )
    runner = AIModeRunner(
        job, _provider(), "test-key",
        translate_provider=_provider(), translate_api_key="test-key",
    )
    job.runner = runner

    saved = checkpoint.save_job_checkpoint(job)
    assert saved is not None
    loaded = checkpoint.load_job_checkpoint(chapter_id)
    assert loaded["request_ledger"]["requests"] == 1
    assert loaded["routes"]["roles"]["text"]["model"] == "text-model"
    assert "test-key" not in json.dumps(loaded)


# --------------------------------------------------------------------------
# Runner route application + snapshot truth
# --------------------------------------------------------------------------

def test_runner_apply_route_updates_settings_and_snapshot() -> None:
    settings = AIModeSettings(
        url="https://example.com/c/1", provider="minirouter", model="vision-a",
        execution_mode="reader_first",
    )
    job = AIModeJob(job_id="job-2", settings=settings)
    runner = AIModeRunner(job, _provider(), "key-a")
    job.runner = runner
    runner.apply_route(
        "text", _provider(), "text-b", "key-b",
        fallback_provider=_provider(), fallback_model="text-c", fallback_api_key="key-c",
    )
    assert runner.settings.translate_provider == "openai"
    assert runner.settings.translate_model == "text-b"
    assert job.settings.translate_model == "text-b"
    routes = runner.routes_snapshot()
    assert routes["roles"]["text"]["model"] == "text-b"
    assert routes["roles"]["text"]["fallback"]["model"] == "text-c"
    assert "key-b" not in json.dumps(routes)

    manager = AIModeJobManager()
    manager._jobs[job.job_id] = job
    job.stages = {key: {"label": key, "status": "pending", "done": 0, "total": 0, "detail": ""}
                  for key in ("download", "clean", "review", "translate", "render", "finish")}
    snap = manager.snapshot(job.job_id)
    assert snap["execution_mode"] == "reader_first"
    assert snap["routes"]["roles"]["text"]["model"] == "text-b"
    assert snap["translate_model"] == "text-b"


def test_route_request_targets_forms() -> None:
    from app.routers.ai_mode import AIModeRouteRequest

    per_pass = AIModeRouteRequest.model_validate({
        "vision": {"provider": "minirouter", "model": "v1"},
        "text": {"provider": "minirouter", "model": "t1",
                 "fallback_provider": "minirouter", "fallback_model": "t2"},
    })
    targets = per_pass.targets()
    assert set(targets) == {"vision", "text"}
    assert targets["text"].fallback_model == "t2"

    single = AIModeRouteRequest.model_validate({
        "pass": "text", "provider": "minirouter", "model": "t9",
    })
    assert single.targets()["text"].model == "t9"


def test_vision_capped_call_disables_proxy_transient_retries(monkeypatch):
    import app.api_proxy as api_proxy
    from app.translation.waterfall_session import WaterfallSessionClient

    seen = {}

    class Resp:
        status_code = 200
        ok = True
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def fake_proxy(**kw):
        seen.update(kw)
        return Resp(), kw["payload"], {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy)
    router = LaneRouter(LaneRoute(_provider(), "vision-model", "k"))
    router.set_route("vision", LaneRoute(_provider(), "vision-model", "k"),
                     fallback=LaneRoute(_provider(), "fallback-model", "k"))
    client = WaterfallSessionClient(_provider(), "vision-model", "k", lane_router=router)
    img = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "text", "text": "read"}]}]
    client._call_chat_json(img, max_tokens=100, read_timeout_s=1800)
    assert seen.get("transient_retries") == 0
    assert seen.get("timeout")[1] == 300


def test_waterfall_lane_invalidation_text_only_swap():
    from app.translation.waterfall_session import _checkpoint_lane_invalidation

    state = {"base_content_fingerprint": "base", "vision_fingerprint": "v1",
             "text_fingerprint": "t1", "content_fingerprint": "v1"}
    assert _checkpoint_lane_invalidation(
        state, base_fingerprint="base", vision_fingerprint="v1",
        text_fingerprint="t2") == (False, True)
    assert _checkpoint_lane_invalidation(
        state, base_fingerprint="base", vision_fingerprint="v2",
        text_fingerprint="t1") == (True, True)
    assert _checkpoint_lane_invalidation(
        state, base_fingerprint="base", vision_fingerprint="v1",
        text_fingerprint="t1") == (False, False)
    assert _checkpoint_lane_invalidation(
        state, base_fingerprint="other", vision_fingerprint="v1",
        text_fingerprint="t1") is None
    legacy = {"content_fingerprint": "v1"}
    assert _checkpoint_lane_invalidation(
        legacy, base_fingerprint="base", vision_fingerprint="v1",
        text_fingerprint="t2") == (False, True)
    assert _checkpoint_lane_invalidation(
        legacy, base_fingerprint="base", vision_fingerprint="v1",
        text_fingerprint="v1") == (False, False)


def test_swap_back_clears_tripped_breaker():
    router = LaneRouter(_route("a"))
    lease = router.acquire("vision")
    router.record_failure(lease, RuntimeError("HTTP 503"))
    router.record_failure(lease, RuntimeError("HTTP 503"))
    with pytest.raises(LaneCircuitOpen):
        router.acquire("vision")
    router.set_route("vision", _route("b"))
    assert router.acquire("vision").model == "b"
    router.set_route("vision", _route("a"))
    assert router.acquire("vision").model == "a"


def test_vision_swap_mirrors_unconfigured_text_lane():
    router = LaneRouter(_route("a"))
    router.set_route("vision", _route("b"))
    assert router.route_for("text").model == "b"
    router.set_route("text", _route("c"))
    router.set_route("vision", _route("d"))
    assert router.route_for("text").model == "c"


def test_classify_quota_and_explicit_status():
    assert classify_failure(RuntimeError("HTTP 402: payment required")) == "quota"
    assert classify_failure(RuntimeError("HTTP 403: quota exceeded")) == "quota"
    assert classify_failure(RuntimeError("HTTP 403: forbidden")) == "auth"
    assert classify_failure(RuntimeError("HTTP 400: invalid connection parameter")) == "other"
    assert classify_failure(RuntimeError("HTTP 404: timeout route missing")) == "other"
    assert classify_failure(RuntimeError("HTTP 503: timeout")) == "transient"


def test_quota_failure_opens_breaker_immediately():
    router = LaneRouter(_route("a"))
    router.set_route("vision", _route("a"), fallback=_route("b"))
    lease = router.acquire("vision")
    assert router.record_failure(lease, RuntimeError("HTTP 402")) == "quota"
    assert router.acquire("vision").model == "b"


def test_blank_route_model_rejected():
    from pydantic import ValidationError

    from app.routers.ai_mode import AIModeRouteRequest, AIModeRouteTarget

    with pytest.raises(ValidationError):
        AIModeRouteTarget(provider="minirouter", model="   ")
    with pytest.raises(ValidationError):
        AIModeRouteRequest(**{"pass": "text", "provider": "minirouter", "model": " "})


def test_seed_from_snapshot_tolerates_malformed_numbers():
    ledger = RequestLedger()
    ok = ledger.seed_from_snapshot({"attempts": [{
        "route_generation": "x", "attempt": None, "elapsed_ms": "zz",
        "status": 200, "model": "m", "cost_usd": 0.01,
    }]})
    assert ok is True
    assert ledger.snapshot()["requests"] == 1


def test_upgrade_cost_tracking_enables_budget():
    ledger = RequestLedger()
    ledger.configure_chapter(
        budget_usd=0.01, tracks_cost=False, cancel_check=lambda: False,
        provider_id="free", model="free-model",
    )
    assert ledger.upgrade_cost_tracking(provider_id="paid", model="claude-opus") is True
    assert ledger.snapshot()["limits"]["tracks_cost"] is True


def test_cloud_job_rejects_local_lane_target():
    from fastapi import HTTPException

    from app.routers.ai_mode import _resolve_lane

    with pytest.raises(HTTPException) as exc:
        _resolve_lane("text", "minirouter", "m", job_provider_id="manga-cloud")
    assert exc.value.status_code == 400


def test_fallback_vision_lease_is_not_timeout_capped(monkeypatch):
    import app.api_proxy as api_proxy
    from app.translation.waterfall_session import WaterfallSessionClient

    seen = {}

    class Resp:
        status_code = 200
        ok = True
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def fake_proxy(**kw):
        seen.update(kw)
        return Resp(), kw["payload"], {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy)
    router = LaneRouter(LaneRoute(_provider(), "vision-model", "k"))
    router.set_route("vision", LaneRoute(_provider(), "vision-model", "k"),
                     fallback=LaneRoute(_provider(), "fallback-model", "k"))
    lease = router.acquire("vision")
    router.record_failure(lease, RuntimeError("HTTP 503"))
    router.record_failure(lease, RuntimeError("HTTP 503"))
    client = WaterfallSessionClient(_provider(), "vision-model", "k", lane_router=router)
    img = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "text", "text": "read"}]}]
    client._call_chat_json(img, max_tokens=100, read_timeout_s=1800)
    assert seen["payload"]["model"] == "fallback-model"
    assert seen.get("transient_retries") is None
    assert seen.get("timeout")[1] == 600  # TRANSLATION_READ_TIMEOUT_SECONDS, uncapped
