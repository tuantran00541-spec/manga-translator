"""P0 prompt-cache measurement (cache review 2026-12-21, section 3.1 / P0-1).

Reproduces the three measurement defects before the fix:
- report prompt_cache excludes postprocess attempts,
- usage cache aliases are missed by the waterfall extractor / ledger filter,
- Reader-First Pass 1 / Pass 2 cache is not split.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.ai_providers import resolve_provider
from app.translation.reader_first import ReaderFirstClient
from app.translation.request_ledger import RequestLedger
from app.translation.waterfall_session import WaterfallItem, WaterfallSessionClient


class _Response:
    def __init__(self, usage, status_code=200):
        self.status_code = status_code
        self.headers = {}
        self._usage = usage

    def json(self):
        return {"usage": self._usage, "choices": [{"finish_reason": "stop"}]}


def _record(ledger, caller, usage, status=200):
    ledger.record(
        caller=caller,
        provider_id="minirouter",
        model="meta/muse-ember",
        attempt=1,
        elapsed_ms=1,
        response=_Response(usage, status),
    )


# ---------------------------------------------------------------- aliases


def test_waterfall_extract_cache_counts_covers_all_aliases() -> None:
    extract = WaterfallSessionClient._extract_cache_counts
    assert extract({"input_tokens": 800, "input_tokens_details": {"cached_tokens": 500}}) == (800, 500)
    assert extract({"input_tokens": 1000, "cache_read_input_tokens": 700}) == (1000, 700)
    assert extract({"prompt_tokens": 1200, "cached_content_token_count": 900}) == (1200, 900)
    assert extract({"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 256}}) == (500, 256)
    assert extract({"prompt_tokens": 500, "prompt_cache_hit_tokens": 128}) == (500, 128)


def test_shared_extractor_reads_cache_creation_aliases() -> None:
    from app.translation.prompt_cache import extract_usage_cache

    assert extract_usage_cache(
        {"prompt_tokens": 1000, "cache_creation_tokens": 300, "cached_tokens": 100}
    ) == {"prompt_tokens": 1000, "cached_tokens": 100, "cache_creation_tokens": 300}
    assert extract_usage_cache(
        {"input_tokens": 1000, "cache_creation_input_tokens": 250, "cache_read_input_tokens": 600}
    ) == {"prompt_tokens": 1000, "cached_tokens": 600, "cache_creation_tokens": 250}
    assert extract_usage_cache(
        {
            "input_tokens": 900,
            "cache_creation": {"ephemeral_5m_input_tokens": 40, "ephemeral_1h_input_tokens": 60},
        }
    )["cache_creation_tokens"] == 100


def test_ledger_keeps_cache_creation_tokens_in_attempt_usage() -> None:
    ledger = RequestLedger()
    _record(
        ledger,
        "ai_mode:translate",
        {"prompt_tokens": 1000, "cache_creation_tokens": 300, "input_tokens_details": {"cached_tokens": 100}},
    )
    usage = ledger.snapshot()["attempts"][0]["usage"]
    assert usage.get("cache_creation_tokens") == 300
    assert usage.get("input_tokens_details", {}).get("cached_tokens") == 100


# ------------------------------------------------------- ledger aggregation


def test_ledger_snapshot_prompt_cache_200_only_and_includes_postprocess() -> None:
    ledger = RequestLedger()
    _record(ledger, "ai_mode:translate", {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 100}})
    _record(ledger, "ai_mode:translate", {"input_tokens": 500, "cache_read_input_tokens": 0})
    _record(ledger, "ai_mode:postprocess", {"prompt_tokens": 2000, "cached_content_token_count": 500,
                                            "cache_creation_tokens": 200})
    # Non-200 attempts must not count toward cache measurement.
    _record(ledger, "ai_mode:postprocess", {"prompt_tokens": 9999, "cached_tokens": 9999}, status=500)

    pc = ledger.snapshot()["prompt_cache"]
    assert pc["translate"] == {
        "calls": 2, "prompt_tokens": 1500, "cached_tokens": 100,
        "cache_creation_tokens": 0, "hit_pct": 6.7, "calls_with_hit": 1,
    }
    assert pc["postprocess"] == {
        "calls": 1, "prompt_tokens": 2000, "cached_tokens": 500,
        "cache_creation_tokens": 200, "hit_pct": 25.0, "calls_with_hit": 1,
    }
    assert pc["overall"]["calls"] == 3
    assert pc["overall"]["prompt_tokens"] == 3500
    assert pc["overall"]["cached_tokens"] == 600
    assert pc["overall"]["cache_creation_tokens"] == 200
    assert pc["overall"]["hit_pct"] == 17.1
    assert pc["overall"]["calls_with_hit"] == 2
    # Backward-compat top-level mirrors overall.
    assert pc["prompt_tokens"] == 3500
    assert pc["cached_tokens"] == 600
    assert pc["hit_pct"] == 17.1
    # Raw coarse stages are preserved for detail.
    assert pc["stages"]["translate"]["prompt_tokens"] == 1500
    assert pc["stages"]["postprocess"]["cached_tokens"] == 500


def test_report_merge_recomputes_from_ledger_after_postprocess() -> None:
    from app.translation.prompt_cache import merge_prompt_cache_with_ledger

    ledger = RequestLedger()
    _record(ledger, "ai_mode:translate", {"prompt_tokens": 1000, "cached_tokens": 100})
    _record(ledger, "ai_mode:postprocess", {"prompt_tokens": 1000, "cached_tokens": 50})

    # wf_res.prompt_cache only knew about translate when chapter_flow ran.
    wf_prompt_cache = {"prompt_tokens": 1000, "cached_tokens": 100, "hit_pct": 10.0}
    merged = merge_prompt_cache_with_ledger(wf_prompt_cache, ledger.snapshot())
    assert merged["prompt_tokens"] == 2000
    assert merged["cached_tokens"] == 150
    assert merged["hit_pct"] == 7.5
    assert merged["translate"]["prompt_tokens"] == 1000
    assert merged["postprocess"]["prompt_tokens"] == 1000
    assert merged["postprocess"]["cached_tokens"] == 50


def test_report_merge_keeps_reader_first_pass_split() -> None:
    from app.translation.prompt_cache import merge_prompt_cache_with_ledger

    ledger = RequestLedger()
    _record(ledger, "ai_mode:translate", {"prompt_tokens": 3000, "cached_tokens": 1600})
    _record(ledger, "ai_mode:postprocess", {"prompt_tokens": 500, "cached_tokens": 0})

    wf_prompt_cache = {
        "prompt_tokens": 3000,
        "cached_tokens": 1600,
        "hit_pct": 53.3,
        "pass1": {"calls": 1, "prompt_tokens": 1000, "cached_tokens": 100,
                  "cache_creation_tokens": 0, "hit_pct": 10.0, "calls_with_hit": 1},
        "pass2": {"calls": 1, "prompt_tokens": 2000, "cached_tokens": 1500,
                  "cache_creation_tokens": 0, "hit_pct": 75.0, "calls_with_hit": 1},
    }
    merged = merge_prompt_cache_with_ledger(wf_prompt_cache, ledger.snapshot())
    assert merged["pass1"]["cached_tokens"] == 100
    assert merged["pass2"]["cached_tokens"] == 1500
    assert merged["overall"]["prompt_tokens"] == 3500
    assert merged["postprocess"]["calls"] == 1


# ---------------------------------------------------------- Reader-First


def test_reader_first_prompt_cache_splits_pass1_and_pass2(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 130, "y1": 10, "x2": 220, "y2": 80}, sig="s2", char_budget=30),
    ]
    img = np.full((300, 260, 3), 240, dtype=np.uint8)

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "Hello!", "kind": "speech", "spk": "Fern", "to": "Frieren"},
                    {"id": 2, "src": "Let's go.", "kind": "speech", "spk": "Frieren", "to": "Fern"},
                ]},
                "{}",
                {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 100},
                 "cache_creation_tokens": 50},
                0.0,
            )
        return (
            {"translations": [{"id": 1, "vi": "Xin chào!"}, {"id": 2, "vi": "Đi thôi."}]},
            "{}",
            {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 1500}},
            0.0,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert not res.errors

    pc = res.prompt_cache
    assert pc["pass1"]["prompt_tokens"] == 1000
    assert pc["pass1"]["cached_tokens"] == 100
    assert pc["pass1"]["cache_creation_tokens"] == 50
    assert pc["pass1"]["calls"] == 1
    assert pc["pass1"]["calls_with_hit"] == 1
    assert pc["pass2"]["prompt_tokens"] == 2000
    assert pc["pass2"]["cached_tokens"] == 1500
    assert pc["pass2"]["hit_pct"] == 75.0
    # Compat top-level + translate/overall mirror pass1+pass2 before postprocess.
    assert pc["prompt_tokens"] == 3000
    assert pc["cached_tokens"] == 1600
    assert pc["translate"]["prompt_tokens"] == 3000
    assert pc["overall"]["prompt_tokens"] == 3000
    assert pc["postprocess"]["calls"] == 0


# ------------------------------------------------------------------- UI


def test_ai_mode_js_shows_overall_breakdown_and_money_note() -> None:
    from pathlib import Path

    js = Path("app/static/js/ai-mode.js").read_text(encoding="utf-8")
    assert "KV-Cache tổng" in js
    assert "KV-Cache theo giai đoạn" in js
    assert "pc.translate" in js
    assert "pc.postprocess" in js
    assert "pc.pass1" in js
    assert "pc.pass2" in js
    assert "hit% token ≠ % tiền" in js


def test_configured_price_honors_cache_read_discount(monkeypatch):
    """Configured per-model pricing must bill cached prompt tokens at the
    cache-read rate, not the full input rate (MiniRouter DS1017 vision lane:
    input $0.07875/1M, cache_read $0.001575/1M)."""
    import json as _json

    from app.translation.cost import response_cost_usd

    monkeypatch.setenv(
        "MANGA_MODEL_PRICES_JSON",
        _json.dumps(
            {
                "deepseek/deepseek-v4.1-flash-1017": {
                    "input": 0.07875,
                    "output": 0.315,
                    "cache_read": 0.001575,
                }
            }
        ),
    )
    usage = {
        "prompt_tokens": 10707,
        "completion_tokens": 38,
        "prompt_tokens_details": {"cached_tokens": 10496},
    }
    cost = response_cost_usd(
        usage, "minirouter", "deepseek/deepseek-v4.1-flash-1017", None
    )
    expected = (211 * 0.07875 + 10496 * 0.001575 + 38 * 0.315) / 1_000_000
    assert cost == pytest.approx(expected)
    # Without a cache_read entry the old full-rate math is preserved.
    monkeypatch.setenv(
        "MANGA_MODEL_PRICES_JSON",
        _json.dumps(
            {"deepseek/deepseek-v4.1-flash-1017": {"input": 0.07875, "output": 0.315}}
        ),
    )
    cost_full = response_cost_usd(
        usage, "minirouter", "deepseek/deepseek-v4.1-flash-1017", None
    )
    assert cost_full == pytest.approx((10707 * 0.07875 + 38 * 0.315) / 1_000_000)
