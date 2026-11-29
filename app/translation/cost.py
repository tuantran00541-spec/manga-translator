from __future__ import annotations

import json
import math
import os

from app.parameters import (
    DEEPSEEK_INPUT_CACHE_HIT_USD_PER_M as INPUT_CACHE_HIT_USD_PER_M,
    DEEPSEEK_INPUT_CACHE_MISS_USD_PER_M as INPUT_CACHE_MISS_USD_PER_M,
    DEEPSEEK_OUTPUT_USD_PER_M as OUTPUT_USD_PER_M,
    TRANSLATION_PREFLIGHT_MIN_TOKENS,
    TRANSLATION_PREFLIGHT_OUTPUT_MULTIPLIER,
    TRANSLATION_PREFLIGHT_PROMPT_OVERHEAD,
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


def usage_cost_usd(usage: dict, provider_id: str = "deepseek") -> float | None:
    if provider_id != "deepseek" or not isinstance(usage, dict) or not any(
        key in usage for key in ("prompt_tokens", "completion_tokens", "prompt_cache_miss_tokens", "prompt_cache_hit_tokens")
    ):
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
    except (TypeError, ValueError, OverflowError):
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def configured_rates(model: str) -> tuple[float, float] | None:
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
    return in_rate, out_rate


def model_rates(provider_id: str, model: str) -> tuple[float, float] | None:
    return configured_rates(model) or ((INPUT_CACHE_MISS_USD_PER_M, OUTPUT_USD_PER_M) if provider_id == "deepseek" else None)


def _configured_price_usd(usage: dict, model: str) -> float | None:
    rates = configured_rates(model)
    if rates is None or not any(k in usage for k in ("prompt_tokens", "completion_tokens", "total_input_tokens", "total_output_tokens", "input_tokens", "output_tokens")):
        return None
    prompt = max(0, int(usage.get("prompt_tokens", usage.get("total_input_tokens", usage.get("input_tokens", 0))) or 0))
    completion = max(0, int(usage.get("completion_tokens", usage.get("total_output_tokens", usage.get("output_tokens", 0))) or 0))
    return (prompt * rates[0] + completion * rates[1]) / 1_000_000.0


def response_cost_usd(usage: dict, provider_id: str, model: str, headers) -> float | None:
    if headers is not None:
        cost = _settled_cost(headers.get("x-minirouter-cost-usd"))
        if cost is not None:
            return cost
    cost = _settled_cost((usage or {}).get("cost"))
    if cost is not None:
        return cost
    return _configured_price_usd(usage or {}, model) if configured_rates(model) is not None else usage_cost_usd(usage or {}, provider_id)


def preflight_cost_usd(items: list[dict]) -> float:
    source_chars = sum(len(str(item.get("text") or "")) for item in items)
    estimated_input_tokens = max(
        TRANSLATION_PREFLIGHT_MIN_TOKENS,
        source_chars + TRANSLATION_PREFLIGHT_PROMPT_OVERHEAD,
    )
    estimated_output_tokens = max(
        TRANSLATION_PREFLIGHT_MIN_TOKENS,
        int(round(source_chars * TRANSLATION_PREFLIGHT_OUTPUT_MULTIPLIER)),
    )
    return (
        estimated_input_tokens * INPUT_CACHE_MISS_USD_PER_M
        + estimated_output_tokens * OUTPUT_USD_PER_M
    ) / 1_000_000.0



def translation_output_cap(items: list[dict]) -> int:
    """Generous adaptive ceiling; OCR may be empty even when the image contains text."""
    chars = sum(len(str(item.get("text") or item.get("source") or item.get("source_text") or "").encode("utf-8")) for item in items)
    return min(65536, max(4096, 2048 + 768 * len(items) + 4 * chars))
