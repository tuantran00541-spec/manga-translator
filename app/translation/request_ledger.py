"""Per-job physical HTTP attempt accounting, independent of logical page charges.

No payload, prompt, URL, credentials or response text is retained. Unknown
charges are not zero. Streaming usage is unknown until a stream consumer
can supply final usage; AI-mode translation requests are non-streaming.
"""
from __future__ import annotations

from contextvars import ContextVar
from contextlib import contextmanager
import math
import threading
import json
import os
import re

from app.logging_config import logger
from app.translation.provider_faults import fault_metadata, retry_after_seconds

from app.translation.cost import (
    has_authoritative_token_pricing,
    reported_response_cost_usd,
    response_cost_usd,
)


active_ledger: ContextVar[RequestLedger | None] = ContextVar("translation_request_ledger", default=None)
active_lane: ContextVar[str] = ContextVar("chapter_request_lane", default="primary")

# One waterfall budget for all physical sends in a Chapter-first job.
CHAPTER_REQUEST_LIMIT = 90


class RequestLimitReached(RuntimeError):
    """No HTTP request was made: chapter execution policy denied admission."""


@contextmanager
def request_lane(lane: str):
    token = active_lane.set(lane)
    try:
        yield
    finally:
        active_lane.reset(token)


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
        self._cond = threading.Condition(self._lock)
        self._records = []
        self._known_cost = 0.0
        self._send_lock = threading.Lock()
        self._limits = None
        self._sealed = False
        self._closed = False
        self._budget_warned = False
        self._lanes = {"primary": 0, "recovery": 0}
        self._denials = {}
        self._unknown = 0
        self._unbounded_unknown = 0
        self._reserved_unknown = 0.0
        self._reserved_estimated = 0.0
        self._in_flight_reserved = 0.0
        self._attempt_bound_exceeded = False
        try:
            table = json.loads(os.getenv("MANGA_UNCERTAIN_ATTEMPT_MAX_USD_JSON", "{}"))
        except (ValueError, OverflowError):
            table = {}
        self._attempt_bounds = table if isinstance(table, dict) else {}

    def seal_until_plan(self):
        with self._lock:
            self._budget_warned = False
        self._sealed = True

    def close_chapter(self):
        with self._lock:
            self._closed = True

    def configure_chapter(
        self,
        *,
        budget_usd,
        tracks_cost,
        cancel_check,
        provider_id="",
        model="",
        total_requests: int | None = None,
        recovery_requests: int | None = None,
        enforce_budget: bool = True,
    ):
        with self._lock:
            if self._closed or self._records or self._limits is not None:
                raise RuntimeError("Chapter request plan must be configured before sending")
            total = CHAPTER_REQUEST_LIMIT if total_requests is None else max(1, int(total_requests))
            self._limits = {"budget_usd": float(budget_usd), "total": total,
                            "tracks_cost": bool(tracks_cost),
                            "enforce_budget": bool(enforce_budget)}
            if recovery_requests is not None:
                self._limits["recovery_total"] = max(1, int(recovery_requests))
            self._planned_target = (provider_id, model)
            self._cancel_check = cancel_check
            self._sealed = False

    # Provider-agnostic conservative per-attempt bounds by model family so
    # any gateway (MiniRouter, OpenRouter, DeepSeek, DashScope, custom OpenAI)
    # gets fail-safe admission and transient-503 reservation without hardcoding
    # one gateway or exact snapshot date. Unknown/synthetic models still return 0.
    _MODEL_FAMILY_ATTEMPT_BOUNDS = (
        # Ultra-budget / Flash / Nano / Mini tiers (specific patterns BEFORE family catch-alls)
        (re.compile(r"(?:^|/)qwen-?3(?:\.\d+)?-?flash\b", re.I), 0.01),
        (re.compile(r"(?:^|/)gemini-(?:2\.5|3(?:\.\d+)?|4(?:\.\d+)?)-flash\b", re.I), 0.02),
        (re.compile(r"(?:^|/)gemma-?[234]\b", re.I), 0.02),
        (re.compile(r"(?:^|/)gpt-(?:4o|4\.1|5(?:\.\d+)?|6(?:\.\d+)?)-(?:mini|nano)\b", re.I), 0.03),
        (re.compile(r"(?:^|/)o[134]-mini\b", re.I), 0.03),
        (re.compile(r"(?:^|/)deepseek-(?:v[34]|chat|reasoner|r1)", re.I), 0.05),
        (re.compile(r"(?:^|/)claude-haiku", re.I), 0.05),
        (re.compile(r"(?:^|/)(?:glm|kimi|minimax|step|seed|mimo|ling|hy\d+)-.*(?:flash|lite|air|mini|nano)\b", re.I), 0.05),
        (re.compile(r"(?:^|/)(?:ministral|mistral-small|mistral-nemo|nova-(?:micro|lite)|nemotron-.*nano|phi-\d|mercury|lfm)", re.I), 0.05),
        # Ultra-flagship / Pro-tier models (BEFORE general family rules)
        (re.compile(r"(?:^|/)gpt-[56](?:\.\d+)?-pro\b", re.I), 1.00),
        (re.compile(r"(?:^|/)(?:minirouter/fusion|sakana/fugu-ultra|fugu-ultra)", re.I), 0.80),
        (re.compile(r"(?:^|/)claude-(?:opus|fable)", re.I), 0.50),
        (re.compile(r"(?:^|/)(?:moonshotai/kimi|kimi-k\d|moonshot-)", re.I), 0.30),
        # Major US / Global flagship & mid-tier families
        (re.compile(r"(?:^|/)gpt-4(?:\.1|o)\b", re.I), 0.20),
        (re.compile(r"(?:^|/)gpt-[56](?:\b|[-.])", re.I), 0.25),
        (re.compile(r"(?:^|/)o[134](?:\b|-)", re.I), 0.25),
        (re.compile(r"(?:^|/)claude-sonnet", re.I), 0.25),
        (re.compile(r"(?:^|/)gemini-", re.I), 0.25),
        (re.compile(r"(?:^|/)(?:spacexai/|x-ai/)?grok-", re.I), 0.20),
        (re.compile(r"(?:^|/)(?:meta/|meta-llama/)?(?:llama|muse)-", re.I), 0.20),
        # China families (Alibaba Qwen, Z.ai GLM, MiniMax, ByteDance Seed/Doubao, StepFun, Tencent Hunyuan/HY, Xiaomi MiMo, InclusionAI Ling, Meituan LongCat, Yi, InternVL, Baichuan, Ernie)
        (re.compile(r"(?:^|/)(?:alibaba/|qwen/)?qwen", re.I), 0.20),
        (re.compile(r"(?:^|/)(?:zai/|zhipu/)?glm-", re.I), 0.20),
        (re.compile(r"(?:^|/)(?:minimax/|bytedance/|stepfun/|tencent/|xiaomi/|inclusionai/|meituan/)?(?:minimax|seed|doubao|step|hunyuan|hy[34]|mimo|ling|longcat|yi-|internvl|baichuan|ernie)", re.I), 0.15),
        # France / EU families (Mistral, Pixtral, Codestral, Mixtral)
        (re.compile(r"(?:^|/)(?:mistral/|mistralai/)?(?:mistral|pixtral|codestral|mixtral)", re.I), 0.15),
        # Other global model providers (NVIDIA, Amazon, Cohere, Perplexity, Sakana, ThinkingMachines, Fireworks, Microsoft, Morph)
        (re.compile(r"(?:^|/)(?:nvidia/|amazon/|cohere/|perplexity/|sakana/|thinkingmachines/|fireworks/|microsoft/|morph/)?(?:nemotron|nova-|command-|sonar|pplx-|namazu|inkling|ember-|mai-|morph-)", re.I), 0.15),
    )

    def _attempt_bound(self, provider_id, model):
        key = f"{provider_id}:{model}"
        value = self._attempt_bounds.get(key)
        if value is None:
            value = self._attempt_bounds.get(str(model))
        if value is None:
            value = self._attempt_bounds.get(f"{provider_id}:*")
        if value is None and has_authoritative_token_pricing(provider_id):
            return 0.02
        if value is None:
            model_name = str(model or "").strip()
            for pattern, family_bound in self._MODEL_FAMILY_ATTEMPT_BOUNDS:
                if pattern.search(model_name):
                    return family_bound
            return 0.0
        if type(value) not in (int, float) or value <= 0:
            return 0.0
        try:
            parsed = float(value)
        except OverflowError:
            return 0.0
        return parsed if math.isfinite(parsed) else 0.0

    def _denial(self, caller, lane, target=None):
        if self._closed:
            return "chapter_closed"
        if self._sealed:
            return "chapter_plan_not_ready"
        if self._limits is None:
            return None
        if self._cancel_check():
            return "cancelled"
        if caller not in {
            "translation",
            "translation:gemini",
            "ai_mode:translate",
            "ai_mode:retranslate",
            "ai_mode:setting",
            "ai_mode:postprocess",
        }:
            return "task_not_in_chapter_plan"
        if caller in {"ai_mode:retranslate", "ai_mode:postprocess"} and lane != "recovery":
            return "secondary_requires_recovery"
        if lane not in self._lanes:
            return "unknown_request_lane"
        if self._attempt_bound_exceeded:
            return "attempt_cost_bound_exceeded"
        # When recovery_total is configured, recovery (postprocess/retranslate) has
        # its own bounded pool so primary translation never starves visual repair.
        recovery_total = self._limits.get("recovery_total")
        if recovery_total is not None:
            lane_cap = recovery_total if lane == "recovery" else self._limits["total"]
            if self._lanes[lane] >= lane_cap:
                return "chapter_request_limit"
        elif sum(self._lanes.values()) >= self._limits["total"]:
            return "chapter_request_limit"
        if self._limits["tracks_cost"]:
            if self._unbounded_unknown:
                return "unknown_charge"
            bound = self._attempt_bound(*(target or self._planned_target))
            if not bound:
                return "missing_attempt_cost_bound"
            committed = self._known_cost + self._reserved_unknown + self._reserved_estimated + self._in_flight_reserved
            effective_budget = self._limits["budget_usd"]
            if lane == "primary" and caller == "ai_mode:translate" and effective_budget >= 0.20:
                effective_budget = effective_budget * 0.85
            if committed + bound > effective_budget + 1e-12:
                if self._limits.get("enforce_budget", True):
                    return "budget_exhausted"
                if not self._budget_warned:
                    self._budget_warned = True
                    logger.warning(
                        "Chapter budget_usd exceeded (committed=${:.4f}, budget=${:.4f}); continuing with warning only",
                        committed,
                        effective_budget,
                    )
        return None

    def can_send(self, lane="primary"):
        with self._lock:
            return self._denial("translation", lane) is None

    def stop_reason(self, lane="primary"):
        with self._lock:
            return self._denial("translation", lane)

    @contextmanager
    def admission(self, caller, *, provider_id=None, model=None):
        if self._limits is None and not self._sealed and not self._closed:
            yield
            return
        # Atomically check limits and reserve an in-flight bound under _lock,
        # then release _lock during network I/O so parallel workers run concurrently.
        lane = active_lane.get()
        in_flight_bound = 0.0
        with self._cond:
            target = (provider_id, model) if provider_id is not None and model is not None else None
            while True:
                denied = self._denial(caller, lane, target)
                if (
                    denied == "budget_exhausted"
                    and self._in_flight_reserved > 0.0
                    and not self._closed
                    and not self._cancel_check()
                ):
                    # Real budget may still be available once an in-flight sibling settles; wait instead of dropping the batch.
                    if not self._cond.wait(timeout=30.0):
                        denied = self._denial(caller, lane, target)
                        break
                    continue
                break
            if denied:
                self._denials[denied] = self._denials.get(denied, 0) + 1
                raise RequestLimitReached("Chapter request stopped: " + denied)
            self._lanes[lane] += 1
            if self._limits["tracks_cost"]:
                in_flight_bound = self._attempt_bound(*(target or self._planned_target))
                self._in_flight_reserved += in_flight_bound
        try:
            yield
        finally:
            if in_flight_bound:
                with self._cond:
                    self._in_flight_reserved = max(0.0, self._in_flight_reserved - in_flight_bound)
                    self._cond.notify_all()

    def record(self, *, caller, provider_id, model, attempt, elapsed_ms, response=None, stream=False, trusted_gateway=False):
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
            reported = reported_response_cost_usd(raw, headers)
            cost = reported if reported is not None else response_cost_usd(raw, provider_id, model, None)
        except (ValueError, TypeError, OverflowError, AttributeError):
            reported = None
            cost = None
        if cost is not None and (not math.isfinite(cost) or cost < 0):
            cost = None
        error_code, confirmed_free, retryable = fault_metadata(
            status, body, headers, trusted=trusted_gateway and not stream)
        # Explicit cost (including nonzero cost on an error) always wins.
        # Never infer free from HTTP status or missing usage.
        if cost is None and confirmed_free and not raw and not body.get("choices"):
            cost = 0.0
            source = "confirmed_free"
        else:
            source = ("provider_reported" if cost is not None and reported is not None else
                      "estimated" if cost is not None else "unknown")
        bounded_chapter = self._limits is not None and self._limits["tracks_cost"]
        bound = self._attempt_bound(provider_id, model)
        reserved = bound if cost is None and (bounded_chapter
                    or (trusted_gateway and not stream and status in (502, 503, 504))) else 0.0
        if bounded_chapter and source == "estimated" and not has_authoritative_token_pricing(provider_id):
            reserved = max(0.0, bound - cost)
        billing_state = ("confirmed_free" if source == "confirmed_free" else
                         "settled" if source == "provider_reported" else
                         "estimated" if cost is not None else
                         "pending_settlement" if reserved else "unbounded_unknown")
        gateway_id = None
        if trusted_gateway and headers:
            for hdr in ("x-minirouter-request-id", "x-openrouter-request-id", "x-request-id"):
                cand = headers.get(hdr)
                if isinstance(cand, str) and re.fullmatch(r"[A-Za-z0-9_-]{6,100}", cand):
                    gateway_id = cand
                    break
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        reason = choice.get("finish_reason")
        if not isinstance(reason, str) or reason not in {"stop", "length", "content_filter", "tool_calls", "function_call"}:
            reason = None
        stage = caller.split(":", 1)[-1] if caller.startswith("ai_mode:") else ("vision" if caller.startswith("translation") else "other")
        # Stage/provider/model are application configuration, never the payload.
        row = {"stage": stage, "lane": active_lane.get(), "provider": provider_id, "model": model,
               "attempt": attempt, "status": status, "elapsed_ms": elapsed_ms,
               "finish_reason": reason, "usage": _tokens(raw), "cost_usd": cost,
               "cost_source": source, "billing_state": billing_state,
               "reserved_usd": reserved, "provider_error_code": error_code,
               "provider_request_id": gateway_id, "retryable": retryable,
               "retry_after_s": retry_after_seconds(headers) if status >= 400 else None}
        with self._lock:
            row["request_id"] = len(self._records) + 1
            self._records.append(row)
            if cost is not None:
                self._known_cost += cost
                self._reserved_estimated += reserved
                if bounded_chapter and cost > bound + 1e-12:
                    self._attempt_bound_exceeded = True
            else:
                self._unknown += 1
                self._reserved_unknown += reserved
                if not reserved:
                    self._unbounded_unknown += 1

    def budget_spent(self):
        with self._lock:
            return self._known_cost + self._reserved_unknown + self._reserved_estimated

    def known_cost(self):
        with self._lock:
            return self._known_cost

    def snapshot(self):
        with self._lock:
            rows = list(self._records)
            known = self._known_cost
            reserved = self._reserved_unknown
            estimated_reserve = self._reserved_estimated
            unbounded = self._unbounded_unknown
            limits = dict(self._limits) if self._limits else None
            lanes = dict(self._lanes)
            governed = limits is not None or self._sealed or self._closed
            closed = self._closed
            denials = dict(self._denials)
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
        total_limit = limits["total"] if limits else CHAPTER_REQUEST_LIMIT
        recovery_limit = limits.get("recovery_total") if limits else None
        remaining = (
            (max(0, total_limit - lanes["primary"]) if recovery_limit is not None else max(0, total_limit - sum(lanes.values())))
            if governed
            else None
        )
        return {"requests": len(rows), "unknown_cost_requests": unknown,
                "known_cost_usd": round(known, 6),
                "reserved_unknown_usd": round(reserved, 6),
                "reserved_estimated_usd": round(estimated_reserve, 6),
                "unbounded_unknown_requests": unbounded,
                "budget_committed_usd": round(known + reserved + estimated_reserve, 6),
                "budget_exceeded": bool(
                    limits and limits.get("tracks_cost")
                    and (known + reserved + estimated_reserve) > float(limits.get("budget_usd") or 0.0) + 1e-12
                ),
                "total_cost_usd": round(known, 6) if rows and not unknown else None,
                "stages": stages, "attempts": rows, "limits": limits,
                "lane_requests": lanes, "denied_requests": denials,
                "admitted_requests": sum(lanes.values()) if governed else None,
                "remaining_requests": remaining,
                "remaining_recovery_requests": (
                    max(0, recovery_limit - lanes["recovery"]) if (governed and recovery_limit is not None) else None
                ),
                "closed": closed}


def observe_attempt(**kwargs):
    ledger = active_ledger.get()
    if ledger is not None:
        # Malformed provider metadata must not break the underlying operation.
        try:
            ledger.record(**kwargs)
        except Exception:
            ledger.record(**{**kwargs, "response": None})



@contextmanager
def request_admission(caller, *, provider_id, model):
    ledger = active_ledger.get()
    if ledger is None:
        yield
    else:
        with ledger.admission(caller, provider_id=provider_id, model=model):
            yield
