from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.routers.ai_mode as ai_mode_router

CHAPTER_URL = "https://asurascans.com/comics/the-former-supreme-ab39de10/chapter/1"
TRANSLATE_MODEL = "xiaomi/mimo-v2.6-flash"


def _load_ai_cost_run():
    spec = importlib.util.spec_from_file_location("ai_cost_run", ROOT / "scripts" / "ai_cost_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retranslate_is_its_own_gateway_stage(monkeypatch):
    from gateway.app import STAGES, upstream_from_env

    assert "retranslate" in STAGES
    monkeypatch.setenv("GATEWAY_STAGE_MODELS",
                       '[{"stage": "translate", "model": "deepseek/deepseek-v4.1-flash-1017",'
                       ' "price": [0.07875, 0.315, 0.001575]},'
                       ' {"stage": "retranslate", "model": "xiaomi/mimo-v2.6-flash",'
                       ' "price": [0.147, 0.294, 0.00294]}]')
    upstream = upstream_from_env()
    assert [route.model for route in upstream.chain("translate")] == ["deepseek/deepseek-v4.1-flash-1017"]
    assert [route.model for route in upstream.chain("retranslate")] == ["xiaomi/mimo-v2.6-flash"]
    monkeypatch.setenv("GATEWAY_STAGE_MODELS", '[{"stage": "read", "model": "x", "price": [0, 0]}]')
    with pytest.raises(ValueError):
        upstream_from_env()


class _Jobs:
    def __init__(self):
        self.settings = None
        self.translate_provider = None
        self.translate_api_key = ""

    def active_job(self):
        return None

    def start(self, settings, *, provider, api_key, on_finish=None,
              translate_provider=None, translate_api_key="", ledger_carry=None,
              route_updates=None):
        self.settings = settings
        self.translate_provider = translate_provider
        self.translate_api_key = translate_api_key
        return {"job_id": "job-1"}


def _start_cloud(monkeypatch, **overrides):
    jobs = _Jobs()
    monkeypatch.setattr(ai_mode_router, "ai_mode_jobs", jobs)
    monkeypatch.setattr(ai_mode_router, "validate_url", lambda url: None)
    monkeypatch.setattr(ai_mode_router.cloud, "reserve_job",
                        lambda: {"job_token": "tok", "cost_cap_usd": 0.30,
                                 "model": "deepseek/deepseek-v4.1-flash-1017"})
    monkeypatch.setattr(ai_mode_router, "bind_cloud_job", lambda *a: "bound")
    monkeypatch.setattr(ai_mode_router, "unbind_cloud_job", lambda token: None)
    request = ai_mode_router.AIModeStartRequest(
        url=CHAPTER_URL, provider="manga-cloud", **overrides)
    asyncio.run(ai_mode_router.start_ai_mode(request))
    return jobs.settings


def test_cloud_start_carries_the_retranslate_into_job_settings(monkeypatch):
    settings = _start_cloud(monkeypatch, translate_provider="manga-cloud",
                            translate_model=TRANSLATE_MODEL)
    assert settings.translate_provider == "manga-cloud"
    assert settings.translate_model == TRANSLATE_MODEL
    assert settings.model == "deepseek/deepseek-v4.1-flash-1017"


def test_cloud_start_refuses_a_direct_retranslate_provider(monkeypatch):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        _start_cloud(monkeypatch, translate_provider="deepseek",
                     translate_model="deepseek/deepseek-v4.1-flash-1017")
    assert exc.value.status_code == 400


def test_cloud_start_without_retranslate_fields_leaves_them_unset(monkeypatch):
    settings = _start_cloud(monkeypatch)
    assert settings.translate_provider is None and settings.translate_model is None


def test_ai_cost_run_posts_the_retranslate_by_default():
    module = _load_ai_cost_run()
    args = module._parser().parse_args(["https://example.com/chapter/1", "--out", "out"])
    assert args.translate_provider == "manga-cloud"
    assert args.translate_model == TRANSLATE_MODEL
    payload = module._start_payload(args)
    assert payload == {"url": "https://example.com/chapter/1", "provider": "manga-cloud",
                       "polish": False, "translate_provider": "manga-cloud",
                       "translate_model": TRANSLATE_MODEL}
    assert module._start_payload(SimpleNamespace(
        url="https://example.com/chapter/1", polish=True,
        translate_provider="", translate_model="")) == {
        "url": "https://example.com/chapter/1", "provider": "manga-cloud", "polish": True}


def test_gemini_retranslate_uses_minimal_thinking_for_gemma(monkeypatch):
    import app.ai_mode.vision_json as vision_json
    from app.ai_providers import PROVIDERS
    from app.ai_mode.vision_json import request_vision_json

    seen = {}

    class FakeResponse:
        ok = True

        def json(self):
            return {"steps": [{"type": "model_output",
                               "content": [{"type": "text", "text": '{"translations": []}' }]}],
                    "usage": {}}

    def fake_post(url, *, headers, json, timeout, allow_redirects):
        seen.update(url=url, payload=json)
        return FakeResponse()

    monkeypatch.setattr(vision_json.requests, "post", fake_post)
    request_vision_json(PROVIDERS["gemini"], "gemma-4-31b-it", "k", "prompt", [], max_tokens=2048)
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert seen["payload"]["generation_config"]["thinking_level"] == "minimal"
    request_vision_json(PROVIDERS["gemini"], "gemini-3.7-flash", "k", "prompt", [], max_tokens=2048)
    assert seen["payload"]["generation_config"]["thinking_level"] == "low"
