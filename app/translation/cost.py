from __future__ import annotations

import json
import math
import os

from app.parameters import MODEL_PRICE_TABLE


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


def _builtin_price_entry(provider_id: str, model: str = "") -> dict | None:
    provider = str(provider_id or "").strip().lower()
    name = str(model or "").strip().lower()
    best: tuple[int, dict] | None = None
    for key, entry in MODEL_PRICE_TABLE.items():
        prov, _, needle = key.partition(":")
        if prov != provider:
            continue
        if name:
            if needle and needle not in name:
                continue
        elif needle != provider:
            # No model named: only the provider's family-default entry
            # (needle == provider id) applies.
            continue
        if best is None or len(needle) > best[0]:
            best = (len(needle), entry)
    return best[1] if best else None


def has_authoritative_token_pricing(provider_id: str, model: str = "") -> bool:
    """True when the built-in price table covers this provider/model."""
    return _builtin_price_entry(provider_id, model) is not None


def usage_cost_usd(usage: dict, provider_id: str = "deepseek", model: str = "") -> float | None:
    entry = _builtin_price_entry(provider_id, model)
    if entry is None or not isinstance(usage, dict):
        return None
    if not all(key in usage and usage[key] is not None for key in ("prompt_tokens", "completion_tokens")):
        return None
    prompt = max(0, int(usage.get("prompt_tokens") or 0))
    hit = max(0, int(usage.get("prompt_cache_hit_tokens") or 0))
    if hit == 0:
        from app.translation.prompt_cache import extract_usage_cache

        hit = min(prompt, extract_usage_cache(usage)["cached_tokens"])
    miss_raw = usage.get("prompt_cache_miss_tokens")
    miss = max(0, int(miss_raw)) if miss_raw is not None else max(0, prompt - hit)
    completion = max(0, int(usage.get("completion_tokens") or 0))
    return (
        hit * float(entry.get("cache_read") or entry["input"])
        + miss * float(entry["input"])
        + completion * float(entry["output"])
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
    # Cache-rewarding providers bill cached prompt tokens at a steep
    # cache-read discount; pricing them at the full input rate
    # overstates chapter cost by up to ~50x on the cached share.
    cache_rate = _settled_cost(entry.get("cache_read"))
    cached = 0
    if cache_rate is not None:
        from app.translation.prompt_cache import extract_usage_cache

        cached = min(prompt, extract_usage_cache(usage)["cached_tokens"])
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
    # Operator-configured prices override the built-in table.
    cost = _configured_price_usd(usage or {}, model)
    if cost is not None:
        return cost
    return usage_cost_usd(usage, provider_id, model)
