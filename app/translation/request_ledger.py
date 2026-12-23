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

from app.translation.provider_faults import fault_metadata, retry_after_seconds

from app.translation.cost import (
    has_authoritative_token_pricing,
    reported_response_cost_usd,
    response_cost_usd,
)
from app.translation.prompt_cache import prompt_cache_report_from_attempts


active_ledger: ContextVar[RequestLedger | None] = ContextVar("translation_request_ledger", default=None)
active_lane: ContextVar[str] = ContextVar("chapter_request_lane", default="primary")
active_route_role: ContextVar[str] = ContextVar("chapter_route_role", default="")
active_route_generation: ContextVar[int] = ContextVar("chapter_route_generation", default=0)


@contextmanager
def route_context(role: str, generation: int = 0):
    role_token = active_route_role.set(str(role or ""))
    gen_token = active_route_generation.set(int(generation or 0))
    try:
        yield
    finally:
        active_route_generation.reset(gen_token)
        active_route_role.reset(role_token)

# One waterfall budget for all physical sends in a Chapter-first job.
CHAPTER_REQUEST_LIMIT = 90

# Stages allowed to send before configure_chapter() freezes the plan
# (review 3 P2.4): one named set instead of a magic string repeated in
# _denial()/configure_chapter(), with a hard per-chapter cap so a
# retry loop before the plan exists cannot send unbounded requests.
PREPLAN_STAGES = frozenset({"format_classifier"})
PREPLAN_REQUEST_LIMIT = 3


def _caller_stage(caller) -> str:
    caller = str(caller or "")
    return caller.split(":", 1)[-1] if caller.startswith("ai_mode:") else ""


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
    "cache_creation_input_tokens", "cache_creation_tokens",
    "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens",
    "prompt_token_count", "candidates_token_count",
})
_DETAIL_FIELDS = frozenset({"prompt_tokens_details", "completion_tokens_details", "input_tokens_details", "output_tokens_details", "cache_creation"})


def _safe_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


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
        self._seeded_carry = False
        self._preplan_requests = 0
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

    def seed_from_snapshot(self, snapshot) -> bool:
        """Restore a prior run's ledger rows so resume keeps cost accounting.

        Rows are re-validated field by field (the ledger never stores payloads
        or credentials); counters are recomputed from the rows rather than
        trusted from the snapshot totals.
        """
        if not isinstance(snapshot, dict):
            return False
        attempts = snapshot.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            return False
        rows = []
        for raw in attempts:
            if not isinstance(raw, dict):
                continue
            cost = raw.get("cost_usd")
            if cost is not None:
                try:
                    cost = float(cost)
                except (TypeError, ValueError, OverflowError):
                    cost = None
                if cost is not None and (not math.isfinite(cost) or cost < 0):
                    cost = None
            reserved = raw.get("reserved_usd")
            try:
                reserved = float(reserved or 0.0)
            except (TypeError, ValueError, OverflowError):
                reserved = 0.0
            if not math.isfinite(reserved) or reserved < 0:
                reserved = 0.0
            status = raw.get("status")
            rows.append({
                "stage": str(raw.get("stage") or "other")[:40],
                "lane": str(raw.get("lane") or "primary")[:40],
                "route_role": str(raw.get("route_role") or "")[:20],
                "route_generation": _safe_int(raw.get("route_generation"), 0),
                "provider": str(raw.get("provider") or "")[:120],
                "provider_base": str(raw.get("provider_base") or "")[:300],
                "model": str(raw.get("model") or "")[:200],
                "routed_provider": str(raw.get("routed_provider") or raw.get("provider") or "")[:120],
                "routed_model": str(raw.get("routed_model") or raw.get("model") or "")[:200],
                "response_model": str(raw.get("response_model") or "")[:200],
                "attempt": _safe_int(raw.get("attempt"), 1),
                "status": status if type(status) is int else 0,
                "elapsed_ms": _safe_int(raw.get("elapsed_ms"), 0),
                "finish_reason": raw.get("finish_reason") if raw.get("finish_reason") in {
                    "stop", "length", "content_filter", "tool_calls", "function_call"} else None,
                "usage": _tokens(raw.get("usage") or {}),
                "cost_usd": cost,
                "cost_source": str(raw.get("cost_source") or "unknown")[:40],
                "billing_state": str(raw.get("billing_state") or "unknown")[:40],
                "reserved_usd": reserved,
                "provider_error_code": str(raw.get("provider_error_code") or "")[:120] or None,
                "provider_request_id": None,
                "retryable": bool(raw.get("retryable")),
                "retry_after_s": None,
                "carried_over": True,
            })
        if not rows:
            return False
        with self._lock:
            if self._records or self._limits is not None or self._closed:
                return False
            for idx, row in enumerate(rows, start=1):
                row["request_id"] = idx
            self._records = rows
            self._known_cost = sum(r["cost_usd"] for r in rows if r["cost_usd"] is not None)
            self._unknown = sum(1 for r in rows if r["cost_usd"] is None)
            self._reserved_unknown = sum(
                r["reserved_usd"] for r in rows if r["cost_usd"] is None)
            self._reserved_estimated = sum(
                r["reserved_usd"] for r in rows if r["cost_usd"] is not None)
            self._unbounded_unknown = sum(
                1 for r in rows if r["cost_usd"] is None and not r["reserved_usd"])
            lanes = snapshot.get("lane_requests")
            if isinstance(lanes, dict):
                for lane in ("primary", "recovery"):
                    try:
                        self._lanes[lane] = max(0, int(lanes.get(lane) or 0))
                    except (TypeError, ValueError):
                        pass
            denials = snapshot.get("denied_requests")
            if isinstance(denials, dict):
                self._denials = {
                    str(k)[:80]: max(0, int(v)) for k, v in denials.items()
                    if isinstance(v, int) and not isinstance(v, bool)
                }
            self._seeded_carry = True
        return True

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
            has_non_preplan_records = any(r.get("stage") not in PREPLAN_STAGES for r in self._records)
            if self._closed or self._limits is not None or (has_non_preplan_records and not self._seeded_carry):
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

    def upgrade_cost_tracking(self, *, provider_id: str = "", model: str = "") -> bool:
        """Enable budget enforcement after a mid-job swap to a paid lane.

        ``configure_chapter`` froze ``tracks_cost`` from the lanes present
        at chapter start; without this upgrade a swap from a free/cloud
        lane to a paid provider would spend outside the budget cap.
        Returns True when enforcement was newly enabled.
        """
        with self._lock:
            if self._limits is None or self._closed:
                return False
            changed = not self._limits.get("tracks_cost")
            self._limits["tracks_cost"] = True
            if provider_id or model:
                self._planned_target = (provider_id, model)
            return bool(changed)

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
        if value is None and has_authoritative_token_pricing(provider_id, model):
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
        if _caller_stage(caller) in PREPLAN_STAGES:
            if self._preplan_requests >= PREPLAN_REQUEST_LIMIT:
                return "preplan_request_limit"
            cancel_fn = getattr(self, "_cancel_check", None)
            return "cancelled" if callable(cancel_fn) and cancel_fn() else None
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
            if self._limits.get("enforce_budget", True):
                committed = self._known_cost + self._reserved_unknown + self._reserved_estimated + self._in_flight_reserved
                effective_budget = self._limits["budget_usd"]
                if lane == "primary" and caller == "ai_mode:translate" and effective_budget >= 0.20:
                    effective_budget = effective_budget * 0.85
                if committed + bound > effective_budget + 1e-12:
                    return "budget_exhausted"
        return None

    def can_send(self, lane="primary"):
        with self._lock:
            return self._denial("translation", lane) is None

    def stop_reason(self, lane="primary"):
        with self._lock:
            return self._denial("translation", lane)

    @contextmanager
    def admission(self, caller, *, provider_id=None, model=None):
        if (
            self._limits is None
            and not self._sealed
            and not self._closed
            and _caller_stage(caller) not in PREPLAN_STAGES
        ):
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
            if _caller_stage(caller) in PREPLAN_STAGES:
                self._preplan_requests += 1
            self._lanes[lane] += 1
            if self._limits and self._limits.get("tracks_cost"):
                in_flight_bound = self._attempt_bound(*(target or self._planned_target))
                self._in_flight_reserved += in_flight_bound
        try:
            yield
        finally:
            if in_flight_bound:
                with self._cond:
                    self._in_flight_reserved = max(0.0, self._in_flight_reserved - in_flight_bound)
                    self._cond.notify_all()

    def record(self, *, caller, provider_id, model, attempt, elapsed_ms, response=None, stream=False, trusted_gateway=False, provider_base=""):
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
        if bounded_chapter and source == "estimated" and not has_authoritative_token_pricing(provider_id, model):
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
        # The model the upstream reports back is the closest app-side evidence
        # of what actually ran; keep it beside the model we sent.
        response_model = body.get("model")
        if not isinstance(response_model, str) or len(response_model) > 200 or any(
            ch.isspace() or ord(ch) < 32 for ch in response_model
        ):
            response_model = ""
        # Stage/provider/model are application configuration, never the payload.
        row = {"stage": stage, "lane": active_lane.get(),
               "route_role": active_route_role.get(),
               "route_generation": active_route_generation.get(),
               "provider": provider_id, "provider_base": str(provider_base or "")[:300],
               "model": model,
               "routed_provider": provider_id,
               "routed_model": response_model or model,
               "response_model": response_model,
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
        routes = {}
        for row in rows:
            stage = stages.setdefault(row["stage"], {"requests": 0, "unknown_cost_requests": 0,
                                                    "known_cost_usd": 0.0, "usage": {}})
            stage["requests"] += 1
            if row["cost_usd"] is None:
                stage["unknown_cost_requests"] += 1
            else:
                stage["known_cost_usd"] += row["cost_usd"]
            _add_usage(stage["usage"], row["usage"])
            route_key = ":".join((
                str(row.get("route_role") or ""), str(row.get("provider") or ""),
                str(row.get("routed_model") or row.get("model") or ""),
            ))
            route = routes.setdefault(route_key, {
                "route_role": row.get("route_role") or "",
                "provider": row.get("provider") or "",
                "provider_base": row.get("provider_base") or "",
                "model": row.get("model") or "",
                "routed_model": row.get("routed_model") or row.get("model") or "",
                "requests": 0, "ok_requests": 0, "known_cost_usd": 0.0, "usage": {},
            })
            route["requests"] += 1
            if 200 <= int(row.get("status") or 0) < 300:
                route["ok_requests"] += 1
            if row["cost_usd"] is not None:
                route["known_cost_usd"] += row["cost_usd"]
            _add_usage(route["usage"], row["usage"])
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
                    and limits.get("enforce_budget", True)
                    and (known + reserved + estimated_reserve) > float(limits.get("budget_usd") or 0.0) + 1e-12
                ),
                "total_cost_usd": round(known, 6) if rows and not unknown else None,
                "prompt_cache": prompt_cache_report_from_attempts(rows),
                "stages": stages, "routes": routes, "attempts": rows, "limits": limits,
                "carried_over_requests": sum(1 for r in rows if r.get("carried_over")),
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
