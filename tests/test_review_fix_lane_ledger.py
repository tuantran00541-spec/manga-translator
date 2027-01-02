"""Regression tests for the 2026-12-21 lane-routing review fixes.

F1: an unconfigured text lane must follow a mid-job vision-lane swap
    (AIModeRunner used to pass vision_route as the explicit text route,
    marking the lane "explicit" so swaps left it frozen at the old model).
F2: requests routed through vision_json / postprocess audit must carry
    route_context(role, generation) so the ledger records the route role
    and generation they actually served.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import api_proxy
from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
from app.ai_providers import PROVIDERS, resolve_provider
from app.translation.lane_routing import TEXT, VISION, LaneRoute, LaneRouter
from app.translation.request_ledger import active_route_generation, active_route_role


def _provider():
    return PROVIDERS["openai"]


def _route(model: str, key: str = "test-key") -> LaneRoute:
    return LaneRoute(_provider(), model, key)


# ---------------------------------------------------------------------------
# F1: implicit text lane follows a vision swap (AIModeRunner route path)
# ---------------------------------------------------------------------------

def _runner_without_translate_lane() -> AIModeRunner:
    settings = AIModeSettings(
        url="https://example.com/c/1", provider="openai", model="vision-a",
        execution_mode="reader_first",
    )
    job = AIModeJob(job_id="job-f1", settings=settings)
    runner = AIModeRunner(job, _provider(), "key-a")
    job.runner = runner
    return runner


def test_runner_explicit_text_lane_is_independent() -> None:
    settings = AIModeSettings(
        url="https://example.com/c/1", provider="openai", model="vision-a",
        translate_provider="openai", translate_model="text-a",
    )
    job = AIModeJob(job_id="job-f1-exp", settings=settings)
    runner = AIModeRunner(
        job, _provider(), "key-a",
        translate_provider=_provider(), translate_api_key="key-text",
    )
    assert runner.lane_router.snapshot()["text_explicit"] is True
    assert runner.lane_router.route_for("text").model == "text-a"
    runner.apply_route("vision", _provider(), "vision-b", "key-b")
    assert runner.lane_router.route_for("vision").model == "vision-b"
    assert runner.lane_router.route_for("text").model == "text-a"


# ---------------------------------------------------------------------------
# F2: route_context for vision_json and postprocess audit requests
# ---------------------------------------------------------------------------

class _OkResp:
    status_code = 200
    headers: dict = {}
    text = ""

    def __init__(self, content: dict):
        self._body = {
            "model": "vision-a",
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            "choices": [{"finish_reason": "stop",
                         "message": {"content": json.dumps(content)}}],
        }
        self.text = self._body["choices"][0]["message"]["content"]

    def json(self):
        return self._body

    def close(self):
        pass


def _postprocess_fixture(tmp_path, monkeypatch):
    from app.ai_mode import postprocess_tools as ppt
    from tests.test_review_fix_cluster_a import _postprocess_fixture as fixture

    return fixture(tmp_path, monkeypatch)


