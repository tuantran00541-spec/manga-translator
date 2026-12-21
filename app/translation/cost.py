from __future__ import annotations

import json
import math
import os

from app.parameters import (
    DEEPSEEK_INPUT_CACHE_HIT_USD_PER_M as INPUT_CACHE_HIT_USD_PER_M,
    DEEPSEEK_INPUT_CACHE_MISS_USD_PER_M as INPUT_CACHE_MISS_USD_PER_M,
    DEEPSEEK_OUTPUT_USD_PER_M as OUTPUT_USD_PER_M,
)


def language_name(code: str) -> str:
    names = {
        "ja": "Japanese",
        "japan": "Japanese",
        "ch": "Chinese",
        "zh": "Chinese",
        "korean": "Korean",
        "ko": "Korean",
        "en": "English",
        "vi": "Vietnamese",
        "th": "Thai",
        "id": "Indonesian",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "pt": "Portuguese",
    }
    return names.get((code or "").lower(), code or "auto-detected")


_COST_HEADERS = (
    "x-minirouter-cost-usd",
    "x-openrouter-cost-usd",
    "x-cost-usd",
    "x-request-cost-usd",
)
_USAGE_COST_FIELDS = ("cost", "total_cost", "cost_usd")


def has_authoritative_token_pricing(provider_id: str) -> bool:
    """Return True when built-in token pricing matches the provider's direct billing."""
    return str(provider_id or "").strip().lower() == "deepseek"


def usage_cost_usd(usage: dict, provider_id: str = "deepseek") -> float | None:
    if not has_authoritative_token_pricing(provider_id) or not isinstance(usage, dict):
        return None
    if not all(key in usage and usage[key] is not None for key in ("prompt_tokens", "completion_tokens")):
        return None
    prompt = max(0, int(usage.get("prompt_tokens") or 0))
    hit = max(0, int(usage.get("prompt_cache_hit_tokens") or 0))
    miss_raw = usage.get("prompt_cache_miss_tokens")
    miss = max(0, int(miss_raw)) if miss_raw is not None else max(0, prompt - hit)
    completion = max(0, int(usage.get("completion_tokens") or 0))
    return (
        hit * INPUT_CACHE_HIT_USD_PER_M
        + miss * INPUT_CACHE_MISS_USD_PER_M
        + completion * OUTPUT_USD_PER_M
    ) / 1_000_000.0


def _settled_cost(value) -> float | None:
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def _configured_price_usd(usage: dict, model: str) -> float | None:
    try:
        table = json.loads(os.getenv("MANGA_MODEL_PRICES_JSON") or "{}")
    except ValueError:
        return None
    entry = table.get(model) if isinstance(table, dict) else None
    if not isinstance(entry, dict):
        return None
    in_rate = _settled_cost(entry.get("input"))
    out_rate = _settled_cost(entry.get("output"))
    if in_rate is None or out_rate is None:
        return None
    if not all(key in usage and usage[key] is not None for key in ("prompt_tokens", "completion_tokens")):
        return None
    prompt = max(0, int(usage.get("prompt_tokens") or 0))
    completion = max(0, int(usage.get("completion_tokens") or 0))
    # Cache-rewarding lanes (e.g. MiniRouter DeepSeek) bill cached prompt
    # tokens at a steep cache-read discount; pricing them at the full input
    # rate overstates chapter cost by up to ~50x on the cached share.
    cache_rate = _settled_cost(entry.get("cache_read"))
    cached = 0
    if cache_rate is not None:
        details = usage.get("prompt_tokens_details") or {}
        raw_cached = details.get("cached_tokens")
        if raw_cached is None:
            raw_cached = usage.get("prompt_cache_hit_tokens")
        cached = min(prompt, max(0, int(raw_cached or 0)))
    return (
        (prompt - cached) * in_rate
        + cached * (cache_rate or 0.0)
        + completion * out_rate
    ) / 1_000_000.0


def reported_response_cost_usd(usage: dict, headers) -> float | None:
    if headers is not None:
        lowered = {str(k).lower(): v for k, v in headers.items()} if hasattr(headers, "items") else {}
        for header in _COST_HEADERS:
            cost = _settled_cost(lowered.get(header) if lowered else headers.get(header))
            if cost is not None:
                return cost
    if isinstance(usage, dict):
        for field in _USAGE_COST_FIELDS:
            cost = _settled_cost(usage.get(field))
            if cost is not None:
                return cost
    return None


def response_cost_usd(usage: dict, provider_id: str, model: str, headers) -> float | None:
    cost = reported_response_cost_usd(usage, headers)
    if cost is not None:
        return cost
    # TokenHarbor ``:free`` routes are catalog-priced at $0 (verified
    # 2026-12-21); settled usage on them costs nothing, it only draws
    # down the weekly free-token budget (see free_budget).
    if (
        str(provider_id or "").strip().lower() == "tokenharbor"
        and str(model or "").strip().lower().endswith(":free")
        and isinstance(usage, dict)
        and usage.get("prompt_tokens") is not None
        and usage.get("completion_tokens") is not None
    ):
        return 0.0
    cost = usage_cost_usd(usage, provider_id)
    if cost is not None:
        return cost
    return _configured_price_usd(usage or {}, model)
