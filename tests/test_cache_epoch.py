"""Prompt-cache epoch logging and sticky route/key affinity (review P0-4/P1-6)."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.translation.cache_epoch import CacheEpochTracker, hash_key, hash_messages, hash_tools


def test_tracker_divergence_names_components_and_first_diff():
    tracker = CacheEpochTracker()
    base = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "turn1"},
    ]
    tools = [{"type": "function", "function": {"name": "inspect_page_comparison"}}]
    e1 = tracker.record(
        "s", stage="l4_session", model="m1", lane="text", key="secret-key-1",
        reasoning_effort="low", tools=tools, messages=base,
        cached_tokens=100, prompt_tokens=500,
    )
    assert e1["epoch"] == 1
    assert e1["divergence"] is None
    assert e1["key_hash"] == hash_key("secret-key-1")
    assert len(e1["key_hash"]) == 16
    assert "secret-key-1" not in json.dumps(e1)
    assert e1["tools_hash"] == hash_tools(tools)
    assert e1["prompt_prefix_hash"] == hash_messages(base)

    appended = base + [
        {"role": "assistant", "content": "[]"},
        {"role": "user", "content": "turn2"},
    ]
    e2 = tracker.record(
        "s", stage="l4_session", model="m1", lane="text", key="secret-key-1",
        reasoning_effort="low", tools=tools, messages=appended,
        cached_tokens=80, prompt_tokens=600,
    )
    assert e2["epoch"] == 1
    assert e2["divergence"]["components"] == ["messages"]
    assert e2["divergence"]["append_only"] is True
    assert e2["divergence"]["first_diff_index"] is None

    mutated = [base[0], {"role": "user", "content": "turn1 MUTATED"}]
    e3 = tracker.record(
        "s", stage="l4_session", model="m1", lane="text", key="secret-key-1",
        reasoning_effort="low", tools=tools + [{"x": 1}], messages=mutated,
        cached_tokens=0, prompt_tokens=700,
    )
    assert e3["epoch"] == 1
    comps = e3["divergence"]["components"]
    assert "messages" in comps and "tools" in comps
    assert e3["divergence"]["first_diff_index"] == 1
    assert e3["divergence"]["append_only"] is False

    e4 = tracker.record(
        "s", stage="l4_session", model="m1", lane="text", key="secret-key-1",
        reasoning_effort="none", tools=tools + [{"x": 1}], messages=mutated,
        cached_tokens=0, prompt_tokens=700,
    )
    assert "reasoning_effort" in e4["divergence"]["components"]


def test_tracker_epoch_increments_on_route_change_and_warns_after_hit(monkeypatch):
    import app.translation.cache_epoch as ce

    infos: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(ce.logger, "info", lambda msg, *a: infos.append(str(a)))
    monkeypatch.setattr(ce.logger, "warning", lambda msg, *a: warnings.append(str(a)))

    tracker = CacheEpochTracker()
    msgs = [{"role": "user", "content": "hi"}]
    e1 = tracker.record(
        "s2", stage="l4_session", model="m1", lane="text", key="k1",
        reasoning_effort="none", tools=None, messages=msgs,
        cached_tokens=50, prompt_tokens=100,
    )
    e2 = tracker.record(
        "s2", stage="l4_session", model="m2", lane="text", key="k1",
        reasoning_effort="none", tools=None, messages=msgs,
        cached_tokens=0, prompt_tokens=100,
    )
    assert e1["epoch"] == 1 and e2["epoch"] == 2
    assert "model" in e2["divergence"]["components"]
    assert infos, "every event must be logged via the app logger"
    assert warnings, "cached==0 after a hit must warn with divergence"


def _provider():
    from tests.test_lane_routing import _provider as p
    return p()


def _route(model="vision-model", key="k1"):
    from app.translation.lane_routing import LaneRoute
    return LaneRoute(_provider(), model, key)


def _patch_pool(monkeypatch, keys):
    import app.secret_store as ss

    monkeypatch.setattr(
        ss, "get_provider_api_keys",
        lambda provider_id, provider_label=None: list(keys),
    )
    rotating = {"i": 0}

    def _rot(provider_id, provider_label=None, rotate=True):
        val = keys[rotating["i"] % len(keys)]
        rotating["i"] += 1
        return val

    monkeypatch.setattr(ss, "get_provider_api_key", _rot)


def _waterfall_client(monkeypatch, router=None, *, logs=None):
    from app.translation.waterfall_session import WaterfallSessionClient

    client = WaterfallSessionClient(
        _provider(), "vision-model", "k1", target_lang="vi", workers=1,
        lane_router=router,
    )
    calls: list[dict] = logs if logs is not None else []

    def fake_openai(self, messages, *, api_key, reasoning_effort, max_tokens,
                    read_timeout_s, stage_tag, reasoning_max_tokens=None,
                    route=None, vision_capped=False):
        calls.append({
            "api_key": api_key,
            "model": route.model if route is not None else "vision-model",
            "generation": route.generation if route is not None else None,
        })
        if getattr(self, "_test_fail", None):
            exc = self._test_fail
            self._test_fail = None
            raise exc
        return {"ok": True}, "{}", {"prompt_tokens": 100, "cached_tokens": 40}, None

    monkeypatch.setattr(WaterfallSessionClient, "_call_openai_messages", fake_openai)
    return client, calls


def test_waterfall_sticky_lease_and_key_reused_across_calls(monkeypatch):
    from app.translation.lane_routing import LaneRouter

    _patch_pool(monkeypatch, ["k1", "k2", "k3"])
    router = LaneRouter(_route("vision-model", "k1"))
    client, calls = _waterfall_client(monkeypatch, router)
    acquires = {"n": 0}
    real_acquire = client._acquire_lane

    def counting(role, waited_s):
        acquires["n"] += 1
        return real_acquire(role, waited_s)

    monkeypatch.setattr(client, "_acquire_lane", counting)
    msgs = [{"role": "user", "content": "hi"}]
    client._call_chat_json(msgs, stage_tag="l1_ocr")
    client._call_chat_json(msgs, stage_tag="l1_ocr")
    assert acquires["n"] == 1, "sticky lease must be reused across calls"
    assert [c["api_key"] for c in calls] == ["k1", "k1"]
    # Prefer route key in pool (not rotating pool per call).
    assert len(client.cache_epoch_events) == 2
    assert client.cache_epoch_events[0]["epoch"] == client.cache_epoch_events[1]["epoch"] == 1


def test_waterfall_rotation_only_on_429_or_auth(monkeypatch):
    from app.translation.lane_routing import LaneRouter
    import app.translation.waterfall_session as ws

    monkeypatch.setattr(ws, "cancel_aware_sleep", lambda seconds, cancel_check=None: False)
    _patch_pool(monkeypatch, ["k1", "k2", "k3"])
    msgs = [{"role": "user", "content": "hi"}]

    # Transient 502 retries on the same key.
    router = LaneRouter(_route("vision-model", "k1"))
    client, calls = _waterfall_client(monkeypatch, router)
    client._test_fail = RuntimeError("HTTP 502: bad gateway")
    client._call_chat_json(msgs, stage_tag="l1_ocr")
    assert [c["api_key"] for c in calls] == ["k1", "k1"]

    # 429 rotates to the next pool key.
    calls.clear()
    router2 = LaneRouter(_route("vision-model", "k1"))
    client2, calls2 = _waterfall_client(monkeypatch, router2, logs=calls)
    client2._test_fail = RuntimeError("HTTP 429: slow down")
    client2._call_chat_json(msgs, stage_tag="l1_ocr")
    assert [c["api_key"] for c in calls2] == ["k1", "k2"]

    # Auth failure rotates the key for the next call.
    calls2.clear()
    router3 = LaneRouter(_route("vision-model", "k1"))
    client3, calls3 = _waterfall_client(monkeypatch, router3, logs=calls2)
    client3._test_fail = RuntimeError("HTTP 401: bad key")
    with pytest.raises(RuntimeError):
        client3._call_chat_json(msgs, stage_tag="l1_ocr")
    client3._call_chat_json(msgs, stage_tag="l1_ocr")
    assert [c["api_key"] for c in calls3] == ["k1", "k2"]


def test_waterfall_epoch_increments_on_route_change(monkeypatch):
    from app.translation.lane_routing import TEXT, LaneRouter

    _patch_pool(monkeypatch, ["k1"])
    router = LaneRouter(_route("vision-model", "k1"), _route("text-m1", "k1"))
    client, calls = _waterfall_client(monkeypatch, router)
    msgs = [{"role": "user", "content": "hi"}]
    client._call_chat_json(msgs, stage_tag="translate")
    router.set_route(TEXT, _route("text-m2", "k1"))
    client._call_chat_json(msgs, stage_tag="translate")
    events = client.cache_epoch_events
    assert [e["model"] for e in events] == ["text-m1", "text-m2"]
    assert [e["epoch"] for e in events] == [1, 2]
    assert "model" in events[1]["divergence"]["components"]


# ---------------------------- postprocess sticky + epoch

class _Resp:
    def __init__(self, msg, status_code=200):
        self._msg = msg
        self.status_code = status_code
        self.text = ""

    def json(self):
        return {"choices": [{"message": self._msg}],
                "usage": {"prompt_tokens": 120, "cached_tokens": 30}}


def _tool_call(name, args=None, cid="c1"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args or {"page_index": 0})}}


def _pp_run(base, monkeypatch, script, *, router=None, fail_429=False):
    from contextlib import nullcontext

    from app.ai_mode import postprocess_tools as ppt
    from tests.test_postprocess_cache_appendonly import _fixture

    cid, manifest = _fixture(base, monkeypatch)
    crop_png = base / "crop.png"
    cv2.imwrite(str(crop_png), np.full((40, 40, 3), 200, dtype=np.uint8))

    def fake_execute(chapter_id, name, args, ai_calls_state=None):
        if name == "inspect_page_comparison":
            return {"ok": True, "tool": name, "page_index": 0, "kind": "compare",
                    "crop_box": [0, 0, 100, 80], "size": [200, 80],
                    "crop_path": "crop.png", "_crop_abs_path": str(crop_png),
                    "regions": [], "page_flags": [], "decision": {"required": True}}
        if name in {"clean_region", "preserve_region", "edit_box", "edit_text_layout"}:
            return {"ok": True, "tool": name, "page_index": 0, "changed": True,
                    "changed_pixels": 10,
                    "_focus_region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90}}
        return {"ok": True, "tool": name, "page_index": 0, "changed_pages": []}

    monkeypatch.setattr(ppt, "execute_postprocess_tool", fake_execute)
    monkeypatch.setattr(ppt, "_rerender_single_page", lambda c, p: {"ok": True})
    monkeypatch.setattr(ppt, "_refresh_resolved_page_flags", lambda c, p, i: 0)
    monkeypatch.setattr(ppt, "cancel_aware_sleep", lambda *a, **k: False)

    import app.api_proxy as api_proxy

    calls: list[dict] = []
    state = {"turn": 0, "first_429_done": False}

    def fake_proxy_post(*, url, headers, payload, provider, api_key, caller=None,
                        timeout=None, allow_tool_strip=None):
        calls.append({"api_key": api_key, "payload": copy.deepcopy(payload)})
        if fail_429 and not state["first_429_done"]:
            state["first_429_done"] = True
            return _Resp({}, status_code=429), payload, {}
        i = min(state["turn"], len(script) - 1)
        state["turn"] += 1
        return _Resp(script[i]), payload, {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    provider = _provider()
    flagged = ppt._flagged_repair_pages(manifest, include_unflagged=True)
    stats = ppt.run_postprocess_repair_for_pages(
        cid, provider, "vision-model", "k1", flagged, max_pages=6,
        lane_router=router,
    )
    return stats, calls


def test_postprocess_sticky_lease_reused_and_epoch_stats(monkeypatch, tmp_path):
    from app.translation.lane_routing import LaneRouter

    router = LaneRouter(_route("vision-model", "k1"))
    acquires = {"n": 0}
    real = router.acquire

    def counting(role):
        acquires["n"] += 1
        return real(role)

    router.acquire = counting
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    stats, calls = _pp_run(tmp_path, monkeypatch, script, router=router)
    assert acquires["n"] == 1
    assert stats["cache_epochs"] == len(calls) == 2
    assert isinstance(stats.get("cache_epoch_divergences"), list)


def test_postprocess_reacquires_and_rotates_key_only_on_429(monkeypatch, tmp_path):
    from app.translation.lane_routing import LaneRouter

    _patch_pool(monkeypatch, ["k1", "k2"])
    router = LaneRouter(_route("vision-model", "k1"))
    acquires = {"n": 0}
    real = router.acquire

    def counting(role):
        acquires["n"] += 1
        return real(role)

    router.acquire = counting
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    stats, calls = _pp_run(tmp_path, monkeypatch, script, router=router, fail_429=True)
    assert [c["api_key"] for c in calls] == ["k1", "k2", "k2"]
    assert acquires["n"] == 2
    assert stats["cache_epochs"] == 2
