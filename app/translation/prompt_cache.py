"""Shared prompt-cache (KV-cache) usage extraction and aggregation.

One place reads provider ``usage`` cache fields so waterfall, Reader-First
and the request ledger cannot drift apart (cache review 2026-12-21, 3.1/P0-1).

A cache *bucket* is the per-stage measurement unit::

    {"calls", "prompt_tokens", "cached_tokens", "cache_creation_tokens",
     "hit_pct", "calls_with_hit"}

A prompt-cache *report* keeps the legacy top-level ``prompt_tokens`` /
``cached_tokens`` / ``hit_pct`` (mirroring ``overall``) for existing
consumers, and adds ``translate`` / ``postprocess`` / ``overall`` buckets,
raw per-stage buckets under ``stages``, and Reader-First ``pass1``/``pass2``
buckets where the client measured them.

``hit_pct`` is a token ratio, not a money ratio: cached/miss, image,
reasoning and output prices differ per provider.
"""
from __future__ import annotations

from typing import Any, Iterable

POSTPROCESS_STAGE = "postprocess"
PASS_STAGES = ("pass1", "pass2")


def _int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _detail(usage: dict[str, Any], key: str) -> dict[str, Any]:
    value = usage.get(key)
    return value if isinstance(value, dict) else {}


def extract_usage_cache(usage: dict[str, Any] | None) -> dict[str, int]:
    """Extract prompt / cached-read / cache-creation tokens from any usage shape.

    Cached-read aliases (first non-zero wins, mirroring provider reporting):
    ``cached_tokens``, ``prompt_tokens_details.cached_tokens``,
    ``input_tokens_details.cached_tokens``, ``prompt_cache_hit_tokens``
    (DeepSeek), ``cache_read_input_tokens`` (Anthropic),
    ``cached_content_token_count`` (Gemini).

    Cache-creation aliases: ``cache_creation_tokens``,
    ``cache_creation_input_tokens`` (Anthropic), the same fields inside the
    ``*_tokens_details`` dicts, and Anthropic's ``cache_creation``
    ephemeral breakdown.
    """
    usage = usage if isinstance(usage, dict) else {}
    prompt = _int(
        usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("prompt_token_count")
    )
    cached = _int(
        usage.get("cached_tokens")
        or _detail(usage, "prompt_tokens_details").get("cached_tokens")
        or _detail(usage, "input_tokens_details").get("cached_tokens")
        or usage.get("prompt_cache_hit_tokens")
        or usage.get("cache_read_input_tokens")
        or usage.get("cached_content_token_count")
    )
    creation = _int(
        usage.get("cache_creation_tokens")
        or usage.get("cache_creation_input_tokens")
        or _detail(usage, "prompt_tokens_details").get("cache_creation_tokens")
        or _detail(usage, "input_tokens_details").get("cache_creation_tokens")
        or _detail(usage, "prompt_tokens_details").get("cache_creation_input_tokens")
        or _detail(usage, "input_tokens_details").get("cache_creation_input_tokens")
    )
    if not creation:
        breakdown = _detail(usage, "cache_creation")
        creation = _int(breakdown.get("ephemeral_5m_input_tokens")) + _int(
            breakdown.get("ephemeral_1h_input_tokens")
        )
    return {
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cache_creation_tokens": creation,
    }


def extract_cache_counts(usage: dict[str, Any] | None) -> tuple[int, int]:
    """Legacy ``(prompt_tokens, cached_tokens)`` pair used by the clients."""
    counts = extract_usage_cache(usage)
    return counts["prompt_tokens"], counts["cached_tokens"]


def empty_cache_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "cache_creation_tokens": 0,
        "hit_pct": 0.0,
        "calls_with_hit": 0,
    }


def _finalize(bucket: dict[str, Any]) -> dict[str, Any]:
    prompt = _int(bucket.get("prompt_tokens"))
    cached = _int(bucket.get("cached_tokens"))
    bucket["prompt_tokens"] = prompt
    bucket["cached_tokens"] = cached
    bucket["cache_creation_tokens"] = _int(bucket.get("cache_creation_tokens"))
    bucket["calls"] = _int(bucket.get("calls"))
    bucket["calls_with_hit"] = _int(bucket.get("calls_with_hit"))
    bucket["hit_pct"] = round(100.0 * cached / prompt, 1) if prompt > 0 else 0.0
    return bucket


def add_usage_to_bucket(bucket: dict[str, Any], usage: dict[str, Any] | None) -> dict[str, Any]:
    counts = extract_usage_cache(usage)
    bucket["calls"] = _int(bucket.get("calls")) + 1
    bucket["prompt_tokens"] = _int(bucket.get("prompt_tokens")) + counts["prompt_tokens"]
    bucket["cached_tokens"] = _int(bucket.get("cached_tokens")) + counts["cached_tokens"]
    bucket["cache_creation_tokens"] = (
        _int(bucket.get("cache_creation_tokens")) + counts["cache_creation_tokens"]
    )
    if counts["cached_tokens"] > 0:
        bucket["calls_with_hit"] = _int(bucket.get("calls_with_hit")) + 1
    return _finalize(bucket)


def cache_bucket_from_usages(usages: Iterable[dict[str, Any] | None]) -> dict[str, Any]:
    bucket = empty_cache_bucket()
    for usage in usages or []:
        add_usage_to_bucket(bucket, usage)
    return bucket


def _sum_buckets(buckets: Iterable[dict[str, Any]]) -> dict[str, Any]:
    total = empty_cache_bucket()
    for bucket in buckets:
        if not isinstance(bucket, dict):
            continue
        for key in ("calls", "prompt_tokens", "cached_tokens", "cache_creation_tokens", "calls_with_hit"):
            total[key] += _int(bucket.get(key))
    return _finalize(total)


def _normalize_bucket(raw: Any) -> dict[str, Any]:
    bucket = empty_cache_bucket()
    if isinstance(raw, dict):
        for key in bucket:
            if key in raw:
                bucket[key] = raw[key]
    return _finalize(bucket)


def _report_from_stage_buckets(
    stage_buckets: dict[str, dict[str, Any]],
    *,
    pass_buckets: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    stages = {name: _normalize_bucket(bucket) for name, bucket in stage_buckets.items()}
    postprocess = stages.get(POSTPROCESS_STAGE) or empty_cache_bucket()
    translate = _sum_buckets(
        bucket for name, bucket in stages.items() if name != POSTPROCESS_STAGE
    )
    overall = _sum_buckets([translate, postprocess])
    report: dict[str, Any] = {
        # Legacy top-level mirrors overall for existing consumers.
        "prompt_tokens": overall["prompt_tokens"],
        "cached_tokens": overall["cached_tokens"],
        "cache_creation_tokens": overall["cache_creation_tokens"],
        "hit_pct": overall["hit_pct"],
        "calls": overall["calls"],
        "calls_with_hit": overall["calls_with_hit"],
        "translate": translate,
        "postprocess": postprocess,
        "overall": overall,
        "stages": stages,
    }
    for name in PASS_STAGES:
        bucket = (pass_buckets or {}).get(name)
        if bucket is not None:
            report[name] = _normalize_bucket(bucket)
    return report


def prompt_cache_report_from_stage_buckets(
    stage_buckets: dict[str, dict[str, Any]],
    *,
    pass_buckets: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Report from pre-aggregated per-stage buckets (waterfall stage stats)."""
    return _report_from_stage_buckets(stage_buckets or {}, pass_buckets=pass_buckets)


def prompt_cache_report_from_stage_usages(
    stage_usages: dict[str, Iterable[dict[str, Any] | None]],
) -> dict[str, Any]:
    """Client-side report from per-stage usage records (waterfall / Reader-First).

    ``pass1``/``pass2`` stage keys are also exposed as top-level pass buckets.
    """
    stage_buckets = {
        str(name): cache_bucket_from_usages(usages)
        for name, usages in (stage_usages or {}).items()
    }
    pass_buckets = {name: stage_buckets[name] for name in PASS_STAGES if name in stage_buckets}
    return _report_from_stage_buckets(stage_buckets, pass_buckets=pass_buckets)


def prompt_cache_report_from_attempts(
    attempts: Iterable[dict[str, Any]] | None,
    *,
    prior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ledger-side report: HTTP 200 attempts only, grouped by coarse stage.

    ``translate`` is every non-postprocess stage (translate, vision,
    retranslate, ...); the raw stages stay available under ``stages``.
    Reader-First ``pass1``/``pass2`` buckets are carried from ``prior``
    (the client result) because ledger stages do not split the passes.
    """
    stage_buckets: dict[str, dict[str, Any]] = {}
    for attempt in attempts or []:
        if not isinstance(attempt, dict):
            continue
        if attempt.get("status") != 200:
            continue
        stage = str(attempt.get("stage") or "other")[:40] or "other"
        bucket = stage_buckets.setdefault(stage, empty_cache_bucket())
        add_usage_to_bucket(bucket, attempt.get("usage") or {})
    pass_buckets = {}
    if isinstance(prior, dict):
        for name in PASS_STAGES:
            if isinstance(prior.get(name), dict):
                pass_buckets[name] = prior[name]
    return _report_from_stage_buckets(stage_buckets, pass_buckets=pass_buckets)


def normalize_prompt_cache(raw: Any) -> dict[str, Any]:
    """Coerce a legacy or partial prompt-cache dict into the full report shape."""
    if not isinstance(raw, dict) or not raw:
        return _report_from_stage_buckets({})
    if isinstance(raw.get("stages"), dict) and raw["stages"]:
        pass_buckets = {
            name: raw[name] for name in PASS_STAGES if isinstance(raw.get(name), dict)
        }
        return _report_from_stage_buckets(raw["stages"], pass_buckets=pass_buckets)
    # Legacy flat shape {prompt_tokens, cached_tokens, hit_pct}: treat as
    # translate-side measurement (postprocess was never included in it).
    translate = _normalize_bucket(
        {
            "calls": raw.get("calls", 0),
            "prompt_tokens": raw.get("prompt_tokens", 0),
            "cached_tokens": raw.get("cached_tokens", 0),
            "cache_creation_tokens": raw.get("cache_creation_tokens", 0),
            "calls_with_hit": raw.get("calls_with_hit", 0),
        }
    )
    pass_buckets = {
        name: raw[name] for name in PASS_STAGES if isinstance(raw.get(name), dict)
    }
    return _report_from_stage_buckets(
        {"translate": translate}, pass_buckets=pass_buckets
    )


def merge_prompt_cache_with_ledger(
    prior: Any,
    ledger_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    """Recompute the report from the ledger (postprocess included).

    Falls back to the normalized client-side report when the ledger has no
    HTTP 200 attempts to measure (e.g. a fully checkpoint-replayed chapter).
    """
    snapshot = ledger_snapshot if isinstance(ledger_snapshot, dict) else {}
    attempts = snapshot.get("attempts")
    if isinstance(attempts, list) and any(
        isinstance(a, dict) and a.get("status") == 200 for a in attempts
    ):
        prior_dict = prior if isinstance(prior, dict) else None
        return prompt_cache_report_from_attempts(attempts, prior=prior_dict)
    cached = snapshot.get("prompt_cache")
    if isinstance(cached, dict) and cached.get("overall", {}).get("calls"):
        merged = normalize_prompt_cache(cached)
        if isinstance(prior, dict):
            for name in PASS_STAGES:
                if isinstance(prior.get(name), dict):
                    merged[name] = _normalize_bucket(prior[name])
        return merged
    return normalize_prompt_cache(prior)
