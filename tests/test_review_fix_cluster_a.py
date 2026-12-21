"""Cluster A review fixes (2026-12-21): lanes/vision findings 1,2,3,10,15,16,17.

Each test pins the fixed behavior; all fail against the pre-fix code:

1.  request_vision_json must accept cancel_check and honor it during the
    circuit wait and before dispatch (a cancelled job waited up to 300s).
2.  Vision lease accounting must record every dispatch failure, not only
    RuntimeError (unwrapped Timeout / HTTPException bypassed the breaker).
3.  Probe 404/405/3xx/400 from GET /models is inconclusive, not permanent:
    a gateway without /models must not falsely kill a transient lane.
10. Postprocess retry backoff (lease branch + _post_with_retry) must be
    cancel-aware instead of an uninterruptible time.sleep(0.8).
15. lane_routing.py must not define PERMANENT_CLASSES/is_permanent_class twice.
16. Waterfall LaneCircuitOpen handling must reuse the lease it acquired
    instead of discarding it and re-acquiring.
17. mark_lane_dead (really a time-boxed breaker trip) is renamed honestly;
    lane env knobs parse in one place (lane_routing helpers).
"""

from __future__ import annotations

import ast
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import requests
from fastapi import HTTPException

from app import api_proxy
from app.ai_mode import vision_json
from app.translation import lane_routing
from app.translation.lane_routing import (
    VISION,
    LaneCircuitOpen,
    LaneRouter,
    acquire_with_wait,
    classify_probe,
)
from app.translation.reader_first import ReaderFirstClient

from tests.test_lane_routing import _provider, _route


def _img() -> np.ndarray:
    return np.full((40, 40, 3), 255, dtype=np.uint8)


def _open_transient_breaker(router: LaneRouter) -> None:
    for _ in range(2):
        router.record_failure(router.acquire(VISION), RuntimeError("HTTP 429: slow down"))


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.now += float(seconds)


# ---------------------------------------------------------------------------
# Finding 15: no duplicate top-level definitions in lane_routing.py
# ---------------------------------------------------------------------------

def test_lane_routing_has_no_duplicate_definitions() -> None:
    source = Path(lane_routing.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    seen: dict[str, int] = {}
    duplicates: list[str] = []
    for node in tree.body:
        names: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        for name in names:
            if name in seen:
                duplicates.append(f"{name} (lines {seen[name]} and {node.lineno})")
            seen[name] = node.lineno
    assert duplicates == [], f"duplicate top-level definitions: {duplicates}"


# ---------------------------------------------------------------------------
# Finding 3: probe endpoint shape errors are inconclusive, not permanent
# ---------------------------------------------------------------------------

def test_classify_probe_endpoint_shape_errors_are_inconclusive() -> None:
    # A gateway without /models (404), method not allowed (405), redirects
    # (3xx, probe runs with max_redirects=0) and probe-shape 400s say
    # nothing about the chat lane: keep waiting, never mark dead.
    for status in (400, 404, 405, 301, 302, 307, 308):
        assert classify_probe(status, None) == "transient", status
    # Auth-class and quota answers do prove the lane cannot heal by waiting.
    for status in (401, 402, 403):
        assert classify_probe(status, None) == "permanent", status
    assert classify_probe(200, None) == "ok"
    assert classify_probe(429, None) == "transient"
    assert classify_probe(503, None) == "transient"


def test_probe_404_does_not_kill_transient_lane(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    router = LaneRouter(_route("vision-a"))
    _open_transient_breaker(router)  # lane merely 429s
    clock = _FakeClock()
    with pytest.raises(LaneCircuitOpen) as caught:
        acquire_with_wait(
            router, VISION, budget_s=25.0,
            probe_fn=lambda route: classify_probe(404, None),  # gateway has no /models
            probe_interval_s=10.0,
            sleep_fn=clock.sleep, monotonic=clock.monotonic,
        )
    # Budget exhaustion on a still-transient lane, not a false permanent death.
    assert caught.value.failure_class == "transient"
    snap = router.snapshot()["roles"][VISION]
    assert snap["failure_class"] == "transient"
    events = [h["event"] for h in router.snapshot()["history"]]
    assert "lane_dead" not in events and "breaker_tripped_permanent" not in events


# ---------------------------------------------------------------------------
# Finding 17: honest breaker-trip name + single env-parsing source
# ---------------------------------------------------------------------------

def test_trip_breaker_permanent_is_time_boxed(monkeypatch) -> None:
    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 0.05)
    router = LaneRouter(_route("vision-a"))
    assert not hasattr(router, "mark_lane_dead"), "misleading name must be gone"
    router.trip_breaker_permanent(VISION, _route("vision-a"), "permanent", 401)
    with pytest.raises(LaneCircuitOpen) as caught:
        router.acquire(VISION)
    assert caught.value.failure_class == "permanent"
    assert caught.value.wait_worthy is False
    # Time-boxed like any breaker: after BREAKER_OPEN_S the lane is retried
    # (probe-ok / route swap / success also revive it sooner).
    time.sleep(0.07)
    lease = router.acquire(VISION)
    assert lease.model == "vision-a"


def test_lane_env_helpers_single_source(monkeypatch) -> None:
    from app.translation.lane_routing import (
        circuit_wait_budget_s,
        dead_probe_threshold,
        probe_interval_s,
    )

    monkeypatch.setenv("MANGA_LANE_CIRCUIT_WAIT_BUDGET_S", "12.5")
    monkeypatch.setenv("MANGA_LANE_PROBE_INTERVAL_S", "2.5")
    monkeypatch.setenv("MANGA_LANE_DEAD_PROBE_THRESHOLD", "5")
    assert circuit_wait_budget_s() == 12.5
    assert probe_interval_s() == 2.5
    assert dead_probe_threshold() == 5
    # Invalid values fall back to defaults instead of crashing at import.
    monkeypatch.setenv("MANGA_LANE_CIRCUIT_WAIT_BUDGET_S", "not-a-number")
    monkeypatch.setenv("MANGA_LANE_PROBE_INTERVAL_S", "junk")
    monkeypatch.setenv("MANGA_LANE_DEAD_PROBE_THRESHOLD", "junk")
    assert circuit_wait_budget_s() == 300.0
    assert probe_interval_s() == 10.0
    assert dead_probe_threshold() == 3


def test_waterfall_acquire_uses_shared_budget_helper(monkeypatch) -> None:
    import app.translation.waterfall_session as waterfall_session

    monkeypatch.setattr(lane_routing, "BREAKER_OPEN_S", 120.0)
    monkeypatch.setattr(waterfall_session, "circuit_wait_budget_s", lambda: 0.5)
    router = LaneRouter(_route("vision-a"))
    _open_transient_breaker(router)
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    client._lane_probe_fn = lambda route: "transient"
    started = time.monotonic()
    with pytest.raises(LaneCircuitOpen) as caught:
        client._acquire_lane(VISION, 0.0)
    assert caught.value.failure_class == "transient"
    assert time.monotonic() - started < 5.0  # 0.5s budget, not the 300s default


# ---------------------------------------------------------------------------
# Finding 16: waterfall must reuse the lease acquired in the circuit handler
# ---------------------------------------------------------------------------

def test_waterfall_circuit_handler_reuses_acquired_lease(monkeypatch) -> None:
    router = LaneRouter(_route("vision-a"))
    client = ReaderFirstClient(
        _provider(), "vision-a", "test-key",
        target_lang="vi", workers=1, lane_router=router,
    )
    acquires = {"n": 0}
    real_acquire = client._acquire_lane

    def counting_acquire(role, waited_s):
        acquires["n"] += 1
        return real_acquire(role, waited_s)

    monkeypatch.setattr(client, "_acquire_lane", counting_acquire)
    dispatches: list[object] = []

    def fake_openai(messages, **kwargs):
        dispatches.append(kwargs.get("route"))
        if len(dispatches) == 1:
            raise LaneCircuitOpen("text", "openai", "vision-a", 0.0, failure_class="transient")
        return {"items": []}, "{}", {}, 0.0

    monkeypatch.setattr(client, "_call_openai_messages", fake_openai)
    data, _answer, _usage, _cost = client._call_chat_json(
        [{"role": "user", "content": "hi"}], stage_tag="translate",
    )
    assert data == {"items": []}
    assert len(dispatches) == 2
    # Initial acquire + handler acquire = 2. Discarding the handler lease
    # and re-acquiring at the loop top would make 3.
    assert acquires["n"] == 2


# ---------------------------------------------------------------------------
# Finding 1: vision_json cancel awareness
# ---------------------------------------------------------------------------

def test_vision_cancel_during_circuit_wait(monkeypatch) -> None:
    router = LaneRouter(_route("vision-a"))
    _open_transient_breaker(router)
    calls = {"n": 0}

    def fake_proxy_post(**kwargs):
        calls["n"] += 1
        raise AssertionError("cancelled job must not dispatch")

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="cancelled"):
        vision_json.request_vision_json(
            _provider(), "vision-a", "test-key", "scan", [("p1", _img())],
            lane_router=router,
            lane_probe_fn=lambda route: "transient",
            cancel_check=lambda: True,
        )
    assert calls["n"] == 0
    assert time.monotonic() - started < 5.0  # not the 300s circuit budget


def test_vision_cancel_with_closed_breaker_skips_dispatch(monkeypatch) -> None:
    router = LaneRouter(_route("vision-a"))
    calls = {"n": 0}

    def fake_proxy_post(**kwargs):
        calls["n"] += 1
        raise AssertionError("cancelled job must not dispatch")

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    with pytest.raises(RuntimeError, match="cancelled"):
        vision_json.request_vision_json(
            _provider(), "vision-a", "test-key", "scan", [("p1", _img())],
            lane_router=router,
            cancel_check=lambda: True,
        )
    assert calls["n"] == 0


def test_vision_cancel_during_retry_backoff(monkeypatch) -> None:
    router = LaneRouter(_route("vision-a"))
    state = {"cancelled": False, "dispatches": 0}

    def fake_openai(provider, model, api_key, prompt, encoded, **kwargs):
        state["dispatches"] += 1
        state["cancelled"] = True  # job cancelled while attempt 1 was in flight
        raise RuntimeError("HTTP 502: bad gateway")

    monkeypatch.setattr(vision_json, "_openai", fake_openai)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="cancelled"):
        vision_json.request_vision_json(
            _provider(), "vision-a", "test-key", "scan", [("p1", _img())],
            lane_router=router,
            cancel_check=lambda: state["cancelled"],
        )
    assert state["dispatches"] == 1  # backoff aborted; no second dispatch
    assert time.monotonic() - started < 0.5


# ---------------------------------------------------------------------------
# Finding 2: every dispatch failure is accounted to the breaker
# ---------------------------------------------------------------------------

def test_vision_records_unwrapped_timeout_failure(monkeypatch) -> None:
    monkeypatch.setenv("MANGA_LANE_CIRCUIT_WAIT_BUDGET_S", "0")
    router = LaneRouter(_route("vision-a"))
    dispatches = {"n": 0}

    def fake_openai(provider, model, api_key, prompt, encoded, **kwargs):
        dispatches["n"] += 1
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(vision_json, "_openai", fake_openai)
    with pytest.raises(LaneCircuitOpen):
        vision_json.request_vision_json(
            _provider(), "vision-a", "test-key", "scan", [("p1", _img())],
            lane_router=router,
            lane_probe_fn=lambda route: "transient",
        )
    # Two transient failures recorded -> breaker opened -> third attempt
    # faced the (zero-budget) circuit wait instead of dispatching blind.
    assert dispatches["n"] == 2
    snap = router.snapshot()["roles"][VISION]
    assert snap["consecutive_transient_failures"] == 2
    assert snap["circuit_open"] is True


def test_vision_records_http_exception_failure(monkeypatch) -> None:
    router = LaneRouter(_route("vision-a"))
    dispatches = {"n": 0}

    def fake_openai(provider, model, api_key, prompt, encoded, **kwargs):
        dispatches["n"] += 1
        raise HTTPException(400, "URL scheme not allowed")  # validate_url shape

    monkeypatch.setattr(vision_json, "_openai", fake_openai)
    with pytest.raises(HTTPException):
        vision_json.request_vision_json(
            _provider(), "vision-a", "test-key", "scan", [("p1", _img())],
            lane_router=router,
        )
    assert dispatches["n"] == 1  # permanent-class: recorded, not retried
    snap = router.snapshot()["roles"][VISION]
    assert "URL scheme not allowed" in snap["last_error"]


# ---------------------------------------------------------------------------
# Finding 10: cancel-aware retry backoff in postprocess
# ---------------------------------------------------------------------------

def test_cancel_aware_sleep_aborts_promptly() -> None:
    from app.translation.lane_routing import cancel_aware_sleep

    clock = _FakeClock()
    cancelled = cancel_aware_sleep(
        0.8,
        cancel_check=lambda: clock.now > 1000.1,
        sleep_fn=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert cancelled is True
    assert sum(clock.sleeps) < 0.8

    clock2 = _FakeClock()
    assert cancel_aware_sleep(
        0.8, cancel_check=lambda: False,
        sleep_fn=clock2.sleep, monotonic=clock2.monotonic,
    ) is False
    assert sum(clock2.sleeps) == pytest.approx(0.8)


def test_post_with_retry_cancel_during_backoff() -> None:
    from app.ai_mode.postprocess_tools import _post_with_retry

    started = time.monotonic()
    calls = {"n": 0}

    class _Resp:
        status_code = 503

    def fake_proxy_post(**kwargs):
        calls["n"] += 1
        return _Resp(), {}, {}

    with pytest.raises(RuntimeError, match="cancelled"):
        _post_with_retry(
            fake_proxy_post,
            url="https://example.invalid/v1/chat/completions",
            headers={},
            payload={"model": "vision-a"},
            provider=_provider(),
            api_key="test-key",
            cancel_check=lambda: time.monotonic() - started > 0.1,
        )
    assert calls["n"] == 1
    assert time.monotonic() - started < 0.5  # sliced backoff, not a flat 0.8s


def _postprocess_fixture(tmp_path: Path, monkeypatch):
    from app.ai_mode import postprocess_tools as ppt

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "output"
    cid = "deadbeef"
    (raw_dir / cid).mkdir(parents=True)
    (proc_dir / cid).mkdir(parents=True)
    (out_dir / cid).mkdir(parents=True)
    orig_path = raw_dir / cid / "001.png"
    clean_path = proc_dir / cid / "clean_001.png"
    rend_path = proc_dir / cid / "rendered_001.png"
    cv2.imwrite(str(orig_path), np.full((300, 240, 3), (240, 240, 240), dtype=np.uint8))
    cv2.imwrite(str(clean_path), np.full((300, 240, 3), (200, 220, 240), dtype=np.uint8))
    cv2.imwrite(str(rend_path), np.full((300, 240, 3), (180, 240, 200), dtype=np.uint8))
    manifest = {
        "chapter_id": cid,
        "pages": [{
            "original": str(orig_path), "clean": str(clean_path), "rendered": str(rend_path),
            "width": 240, "height": 300, "skipped": False, "clean_revision": 0,
            "boxes": [{"id": "b0", "x1": 20, "y1": 30, "x2": 120, "y2": 90,
                       "confidence": 0.91, "safe_to_inpaint": True}],
            "text_objects": [{
                "id": "t0", "region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90},
                "ocr_text": "こんにちは", "translation": "Xin chào",
            }],
            "preserve_regions": [],
            "residue_regions": [{"x1": 25, "y1": 35, "x2": 80, "y2": 60}],
        }],
    }
    import app.config as app_cfg
    import app.manifest_utils as m_utils

    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(ppt, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(ppt, "BASE_DIR", tmp_path)
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(m_utils, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(m_utils, "get_manifest_lock", lambda c: nullcontext())
    crop_png = tmp_path / "crop.png"
    cv2.imwrite(str(crop_png), np.full((80, 200, 3), (210, 210, 210), dtype=np.uint8))

    def fake_execute(chapter_id, name, args, ai_calls_state=None):
        return {"ok": True, "tool": name, "page_index": 0, "kind": "compare",
                "crop_box": [0, 0, 100, 80], "size": [200, 80],
                "crop_path": "crop.png", "_crop_abs_path": str(crop_png),
                "regions": [], "page_flags": [], "decision": {"required": True}}

    monkeypatch.setattr(ppt, "execute_postprocess_tool", fake_execute)
    return ppt, cid, manifest


def test_postprocess_lease_backoff_is_cancel_aware(tmp_path, monkeypatch) -> None:
    ppt, cid, manifest = _postprocess_fixture(tmp_path, monkeypatch)
    router = LaneRouter(_route("vision-a"))
    state = {"cancelled": False, "calls": 0}

    def fake_proxy_post(**kwargs):
        state["calls"] += 1
        state["cancelled"] = True  # cancelled while the lease attempt was in flight
        raise requests.Timeout("read timed out")

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    flagged = ppt._flagged_repair_pages(manifest, include_unflagged=True)
    started = time.monotonic()
    stats = ppt.run_postprocess_repair_for_pages(
        cid, SimpleNamespace(api_base="https://example.invalid/v1"), "vision-a", "key",
        flagged, max_pages=6,
        cancel_check=lambda: state["cancelled"],
        lane_router=router,
        lane_probe_fn=lambda route: "transient",
    )
    elapsed = time.monotonic() - started
    assert state["calls"] == 1  # no second lease attempt after cancel
    assert stats["stop_reason"] == "cancelled"
    assert elapsed < 0.7  # backoff aborted promptly, not a flat 0.8s sleep (pre-fix: ~1.24s)
    snap = router.snapshot()["roles"][VISION]
    assert snap["consecutive_transient_failures"] == 1  # failure still accounted
