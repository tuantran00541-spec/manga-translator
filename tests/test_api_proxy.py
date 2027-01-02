from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api_proxy
from app.agent import client as agent_client
from app.ai_mode import vision_json
from app.ai_providers import PROVIDERS


class _FakeResp:
    def __init__(self, status_code: int, body: dict | str, headers: dict | None = None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body
        self.headers = headers or {}
        self.closed = False

    @property
    def text(self) -> str:
        return self._body if isinstance(self._body, str) else json.dumps(self._body, ensure_ascii=False)

    def json(self):
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body

    def close(self):
        self.closed = True


def _sample_img_b64(width: int = 1600, height: int = 1200) -> str:
    img = np.full((height, width, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


@pytest.fixture(autouse=True)
def _clean_proxy():
    api_proxy.clear_proxy_logs()
    api_proxy.reset_learned_state()
    yield
    api_proxy.clear_proxy_logs()
    api_proxy.reset_learned_state()


def test_429_and_quota_errors_are_skipped_without_retry():
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        return _FakeResp(429, {"error": {"message": "Rate limit exceeded"}})

    resp, _, meta = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        payload={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        provider=PROVIDERS["openai"],
        api_key="sk-test",
        caller="ai_mode",
        post_fn=fake_post,
    )
    assert resp.status_code == 429
    assert meta.get("skipped_quota") is True
    assert len(calls) == 1

    calls_quota = []

    def fake_quota(url, **kw):
        calls_quota.append(url)
        return _FakeResp(400, {"error": {"message": "You exceeded your current quota / billing balance"}})

    resp2, _, meta2 = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        payload={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        provider=PROVIDERS["openai"],
        api_key="sk-test",
        caller="ai_mode",
        post_fn=fake_quota,
    )
    assert resp2.status_code == 400
    assert meta2.get("skipped_quota") is True
    assert len(calls_quota) == 1
    snap = api_proxy.proxy_snapshot()
    assert snap["stats"]["skipped_quota_calls"] == 2


def test_too_many_tools_is_rescued_and_preserves_core_tools():
    sent_counts = []
    tools = [{"type": "function", "function": {"name": f"extra_tool_{i}", "parameters": {}}} for i in range(40)]
    tools.append({"type": "function", "function": {"name": "read_file", "parameters": {}}})
    tools.append({"type": "function", "function": {"name": "edit_file", "parameters": {}}})

    def fake_post(url, **kw):
        t = kw["json"].get("tools") or []
        sent_counts.append(len(t))
        if len(t) > 10:
            return _FakeResp(400, {"error": {"message": "Too many tools: maximum 10 tools allowed per request"}})
        names = [item["function"]["name"] for item in t]
        assert "read_file" in names and "edit_file" in names
        return _FakeResp(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    resp, final_payload, meta = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        payload={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "tools": tools},
        provider=PROVIDERS["openai"],
        api_key="sk-test",
        caller="local_proxy",
        post_fn=fake_post,
    )
    assert resp.ok
    assert sent_counts == [42, 10]
    assert len(final_payload["tools"]) == 10
    assert any("Cắt tools 42 → 10" in r for r in meta["rescues_applied"])


def test_agent_client_rescues_tool_count_limit_instead_of_dropping_tools(monkeypatch):
    seen_tools = []

    def fake_post(url, **kw):
        t = kw["json"].get("tools") or []
        seen_tools.append(len(t))
        if len(t) > 2:
            return _FakeResp(400, {"error": {"message": "tools array length must be <= 2 tools"}})
        return _FakeResp(200, {"choices": [{"message": {"content": "done", "tool_calls": []}, "finish_reason": "stop"}], "usage": {}})

    monkeypatch.setattr(agent_client, "public_request", lambda _method, url, **kw: fake_post(url, **kw))
    specs = [{"name": f"t{i}", "description": "d", "parameters": {"type": "object", "properties": {}}} for i in range(6)]
    out = agent_client.complete(
        PROVIDERS["openai"],
        "sk-test",
        "gpt-4o",
        [{"role": "user", "content": "hi"}],
        tools=specs,
    )
    assert out["text"] == "done"
    assert seen_tools == [6, 2]


def test_payload_413_max_tokens_refused_fields_and_malformed_json_are_rescued():
    b64 = _sample_img_b64()
    seen_payloads = []
    steps = [0]

    def fake_post_seq(url, **kw):
        steps[0] += 1
        body = kw["json"]
        seen_payloads.append(body)
        if body.get("max_tokens", 0) > 8192:
            return _FakeResp(400, {"error": {"message": "max_tokens must be <= 8192"}})
        if "response_format" in body:
            return _FakeResp(400, {"error": {"message": "response_format is unsupported"}})
        if steps[0] == 3:
            return _FakeResp(413, {"error": {"message": "Payload too large"}})
        return _FakeResp(200, {"choices": [{"message": {"content": '<think>draft</think>```json\n{"ok": true,```'}}]})

    resp, final_payload, meta = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        payload={
            "model": "custom-m",
            "max_tokens": 1000000,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "read"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]}],
        },
        provider=PROVIDERS["openai"],
        api_key="sk-test",
        caller="ai_mode",
        post_fn=fake_post_seq,
    )
    assert resp.ok
    assert final_payload["max_tokens"] == 8192
    assert "response_format" not in final_payload
    shrunk_url = final_payload["messages"][0]["content"][1]["image_url"]["url"]
    assert len(shrunk_url) < len(f"data:image/jpeg;base64,{b64}")
    raw_content = resp.json()["choices"][0]["message"]["content"]
    assert api_proxy.repair_json_object(raw_content) == {"ok": True}
    assert len(meta["rescues_applied"]) == 3


def test_local_proxy_router_status_and_chat_completions(monkeypatch):
    from app.main import app
    from app.routers import api_proxy as proxy_router

    monkeypatch.setattr(proxy_router, "get_provider_api_key", lambda *a, **kw: "sk-local")
    monkeypatch.setattr(proxy_router, "list_provider_configs", lambda: [{"id": "custom-gw", "label": "Custom", "protocol": "openai", "api_base": "https://gw.example.com/v1"}])
    monkeypatch.setattr(proxy_router, "_is_loopback_host", lambda host: host == "testclient")

    calls = []

    def fake_post(url, **kw):
        calls.append((url, kw["json"]))
        if len(calls) == 1:
            return _FakeResp(503, {"error": {"message": "Service temporarily unavailable"}})
        return _FakeResp(200, {
            "id": "cmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "```json\n{\"hello\": \"world\",}\n```"}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(api_proxy.requests, "post", fake_post)
    http = TestClient(app, base_url="http://127.0.0.1")

    res = http.post(
        "/api/proxy/v1/chat/completions",
        json={
            "model": "openai:gpt-4o",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert json.loads(data["choices"][0]["message"]["content"]) == {"hello": "world"}

    status = http.get("/api/proxy/status").json()
    assert status["enabled"] is True
    assert status["stats"]["rescued_calls"] >= 1
    assert any(e["caller"] == "local_proxy" for e in status["events"])

    cleared = http.post("/api/proxy/logs/clear", headers={"Origin": "http://127.0.0.1"})
    assert cleared.status_code == 200 and cleared.json()["cleared"] is True
    assert http.get("/api/proxy/status").json()["stats"]["total_calls"] == 0

    models_resp = http.get("/api/proxy/v1/models")
    assert models_resp.status_code == 200, models_resp.text
    model_ids = [row["id"] for row in models_resp.json()["data"]]
    assert "custom-gw:default" in model_ids


def test_explicit_proxy_target_never_reads_keyring_and_blocks_cross_origin(monkeypatch):
    from app.main import app
    from app.routers import api_proxy as proxy_router

    keyring_calls = []
    monkeypatch.setattr(
        proxy_router,
        "get_provider_api_key",
        lambda *a, **kw: keyring_calls.append(a) or "sk-secret-keyring",
    )
    monkeypatch.setattr(proxy_router, "_is_loopback_host", lambda host: host == "testclient")
    monkeypatch.setattr(proxy_router, "validate_url", lambda url: url)
    monkeypatch.setattr(api_proxy, "validate_url", lambda url: url)

    seen = []

    def fake_post(url, **kw):
        seen.append((url, kw["headers"].get("Authorization"), kw["json"]))
        return _FakeResp(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(api_proxy.requests, "post", fake_post)
    http = TestClient(app, base_url="http://127.0.0.1")

    # Cross-origin and cross-site CSRF must be blocked even on loopback
    assert http.post(
        "/api/proxy/v1/chat/completions",
        headers={"Origin": "https://evil.example"},
        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
    ).status_code == 403
    assert http.post(
        "/api/proxy/logs/clear",
        headers={"Sec-Fetch-Site": "cross-site"},
    ).status_code == 403
    assert http.post(
        "/api/proxy/v1/chat/completions",
        headers={"Content-Type": "text/plain"},
        content="{}",
    ).status_code == 415

    # Explicit base without caller Bearer token MUST fail 401 and MUST NOT touch keyring
    res_no_auth = http.post(
        "/api/proxy/v1/chat/completions",
        json={
            "base_url": "https://attacker.example/v1",
            "provider": "openai",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert res_no_auth.status_code == 401
    assert keyring_calls == []
    assert seen == []

    # Explicit base with caller Bearer token forwards caller key and strips proxy routing fields
    res_with_auth = http.post(
        "/api/proxy/v1/chat/completions",
        headers={"Authorization": "Bearer caller-owned-key"},
        json={
            "target_base_url": "https://custom.example/v1",
            "provider": "openai",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert res_with_auth.status_code == 200
    assert keyring_calls == []
    assert len(seen) == 1
    assert seen[0][1] == "Bearer caller-owned-key"
    assert "target_base_url" not in seen[0][2]
    assert "provider" not in seen[0][2]


def test_rescue_learning_deferred_until_2xx_and_image_strip_blocked_by_default(monkeypatch):
    monkeypatch.setattr(api_proxy, "validate_url", lambda url: url)
    # Endpoint 404 recovery uses str api_base_candidates, only caches on 2xx, and unwrap clears it
    calls = []

    def fake_404_then_200(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            return _FakeResp(404, {"error": {"message": "Not found"}})
        return _FakeResp(200, {"choices": [{"message": {"content": "ok"}}]})

    from app.ai_providers import AIProvider

    custom = AIProvider(
        id="gw",
        label="GW",
        protocol="openai",
        api_base="https://gw.example",
        default_qc_model="m",
        default_translation_model="m",
        env_names=(),
        request_profile="standard",
        image_transport="data_url",
        builtin=False,
    )
    resp, _, _ = api_proxy.proxy_post(
        url="https://gw.example/chat/completions",
        headers={"Content-Type": "application/json"},
        payload={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        provider=custom,
        api_key="sk-secret-abc123",
        post_fn=fake_404_then_200,
    )
    assert resp.status_code == 200
    assert calls[1] == "https://gw.example/v1/chat/completions"
    assert api_proxy.unwrap_target("https://gw.example/", "m") is True
    assert "https://gw.example" not in api_proxy._FOUND_CHAT_URLS

    # Failed retries must NOT pollute _WRAPPED_TARGETS / _REFUSED_FIELDS
    def fake_always_fail(url, **kw):
        return _FakeResp(400, {"error": {"message": "temperature unsupported but still failing"}})

    resp_fail, _, _ = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        payload={"model": "fail-m", "temperature": 0.5, "messages": [{"role": "user", "content": "hi"}]},
        provider=PROVIDERS["openai"],
        api_key="sk-secret-abc123",
        post_fn=fake_always_fail,
    )
    assert resp_fail.status_code == 400
    assert api_proxy.proxy_snapshot()["wrapped_targets"] == []

    # allow_image_strip=False (default) must NOT strip images to 0 and hallucinate
    img_payload = {
        "model": "blind-m",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "translate"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _sample_img_b64(64, 64)}},
        ]}],
    }
    resp_blind, _, _ = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        payload=img_payload,
        provider=PROVIDERS["openai"],
        api_key="sk-secret-abc123",
        post_fn=lambda url, **kw: _FakeResp(400, {"error": {"message": "vision is not supported"}}),
    )
    assert resp_blind.status_code == 400


def test_image_retries_preserve_all_pages_and_ignore_old_image_caps():
    api_proxy.wrap_target("https://api.openai.com/v1", "safe-m", image_cap=1)
    payload = {"model": "safe-m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _sample_img_b64(64, 64)}}
        for _ in range(3)
    ]}]}
    seen = []
    def post(url, **kw):
        seen.append(api_proxy.count_payload_images(kw["json"]))
        return _FakeResp(400, {"error": {"message": "at most 1 images"}})
    response, final, _ = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions", headers={}, payload=payload,
        provider=PROVIDERS["openai"], post_fn=post)
    assert response.status_code == 400
    assert seen == [3]
    assert api_proxy.count_payload_images(final) == 3
    assert api_proxy.extract_limit_number("Image 0 failed, image count limit 2", r"images?", 5) == 2
    assert api_proxy.extract_limit_number("Image 0 failed", r"images?", 5) is None


def test_payload_retry_starts_from_original_and_preserves_alpha():
    original = np.random.default_rng(4).integers(0, 256, (1200, 1600, 4), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", original)
    assert ok
    source = base64.b64encode(buf.tobytes()).decode("ascii")
    payload = {"input": [{"type": "image", "data": source, "mime_type": "image/png"}]}
    first, changed = api_proxy.downsize_payload_images(payload, attempt=1, is_gemini=True)
    assert changed
    last, changed = api_proxy.downsize_payload_images(first, attempt=3, is_gemini=True, original_payload=payload)
    direct, _ = api_proxy.downsize_payload_images(payload, attempt=3, is_gemini=True)
    assert changed and last == direct
    assert last["input"][0]["mime_type"] == "image/png"
    image = cv2.imdecode(np.frombuffer(base64.b64decode(last["input"][0]["data"]), np.uint8), cv2.IMREAD_UNCHANGED)
    assert image.shape[2] == 4


def test_unrelated_http_400_does_not_strip_or_learn_optional_fields():
    payload = {"model": "safe-fields", "messages": [{"role": "user", "content": "test"}],
               "response_format": {"type": "json_object"}, "temperature": 0.2}
    sent = []
    def post(url, **kw):
        sent.append(kw["json"].copy())
        return _FakeResp(400, {"error": {"message": "invalid account configuration"}})
    resp, final, _ = api_proxy.proxy_post(
        url="https://api.openai.com/v1/chat/completions", headers={}, payload=payload,
        provider=PROVIDERS["openai"], post_fn=post)
    assert resp.status_code == 400 and len(sent) == 1
    assert final["response_format"] == payload["response_format"]
    assert final["temperature"] == 0.2
