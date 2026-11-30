"""Per-job physical HTTP attempt accounting, independent of logical page charges.

No payload, prompt, URL, credentials or response text is retained. Unknown
charges are not zero. Streaming usage is unknown until a stream consumer
can supply final usage; AI-mode translation requests are non-streaming.
"""
from __future__ import annotations

from contextvars import ContextVar
import math
import threading

from app.translation.cost import response_cost_usd


active_ledger: ContextVar[RequestLedger | None] = ContextVar("translation_request_ledger", default=None)
_TOKEN_FIELDS = frozenset({
    "prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens",
    "reasoning_tokens", "thoughts_tokens", "cached_tokens", "cached_content_token_count",
    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "cache_read_input_tokens",
    "cache_creation_input_tokens", "prompt_token_count", "candidates_token_count",
})
_DETAIL_FIELDS = frozenset({"prompt_tokens_details", "completion_tokens_details", "input_tokens_details", "output_tokens_details"})


def _tokens(raw):
    if not isinstance(raw, dict):
        return {}
    result = {}
    for key, value in raw.items():
        if key in _TOKEN_FIELDS and type(value) is int and value >= 0:
            result[key] = value
        elif key in _DETAIL_FIELDS and isinstance(value, dict):
            result[key] = _tokens(value)
    return result


def _add_usage(target, source):
    for key, value in source.items():
        if isinstance(value, dict):
            _add_usage(target.setdefault(key, {}), value)
        else:
            target[key] = target.get(key, 0) + value


class RequestLedger:
    def __init__(self):
        self._lock = threading.Lock()
        self._records = []
        self._known_cost = 0.0

    def record(self, *, caller, provider_id, model, attempt, elapsed_ms, response=None, stream=False):
        status = getattr(response, "status_code", 0)
        status = status if type(status) is int else 0
        body = {}
        if response is not None and not stream:
            try:
                parsed = response.json()
                body = parsed if isinstance(parsed, dict) else {}
            except Exception:
                pass
        raw = body.get("usage")
        if not isinstance(raw, dict):
            raw = body.get("usageMetadata")
        raw = raw if isinstance(raw, dict) else {}
        headers = getattr(response, "headers", None)
        try:
            cost = response_cost_usd(raw, provider_id, model, headers)
        except (ValueError, TypeError, OverflowError, AttributeError):
            cost = None
        if cost is not None and (not math.isfinite(cost) or cost < 0):
            cost = None
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        reason = choice.get("finish_reason")
        if not isinstance(reason, str) or reason not in {"stop", "length", "content_filter", "tool_calls", "function_call"}:
            reason = None
        stage = caller.split(":", 1)[-1] if caller.startswith("ai_mode:") else ("vision" if caller.startswith("translation") else "other")
        # Stage/provider/model are application configuration, never the payload.
        row = {"stage": stage, "provider": provider_id, "model": model,
               "attempt": attempt, "status": status, "elapsed_ms": elapsed_ms,
               "finish_reason": reason, "usage": _tokens(raw), "cost_usd": cost,
               "cost_source": ("provider_reported" if cost is not None and
                               ((headers is not None and headers.get("x-minirouter-cost-usd") is not None)
                                or raw.get("cost") is not None) else
                               "estimated" if cost is not None else "unknown")}
        with self._lock:
            row["request_id"] = len(self._records) + 1
            self._records.append(row)
            if cost is not None:
                self._known_cost += cost

    def known_cost(self):
        with self._lock:
            return self._known_cost

    def snapshot(self):
        with self._lock:
            rows = list(self._records)
            known = self._known_cost
        stages = {}
        for row in rows:
            stage = stages.setdefault(row["stage"], {"requests": 0, "unknown_cost_requests": 0,
                                                    "known_cost_usd": 0.0, "usage": {}})
            stage["requests"] += 1
            if row["cost_usd"] is None:
                stage["unknown_cost_requests"] += 1
            else:
                stage["known_cost_usd"] += row["cost_usd"]
            _add_usage(stage["usage"], row["usage"])
        unknown = sum(row["cost_usd"] is None for row in rows)
        return {"requests": len(rows), "unknown_cost_requests": unknown,
                "known_cost_usd": round(known, 6),
                "total_cost_usd": round(known, 6) if rows and not unknown else None,
                "stages": stages, "attempts": rows}


def observe_attempt(**kwargs):
    ledger = active_ledger.get()
    if ledger is not None:
        # Malformed provider metadata must not break the underlying operation.
        try:
            ledger.record(**kwargs)
        except Exception:
            ledger.record(**{**kwargs, "response": None})
