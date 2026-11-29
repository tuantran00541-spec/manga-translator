"""Per-job accounting at the actual HTTP send boundary (including proxy retries).

Reservations are estimates, not provider-guaranteed limits: image tokenization and
billing can differ. Unknown-price providers are metered but not blocked.
"""
from __future__ import annotations

import base64
import io
import json
import math
import threading
from contextvars import ContextVar

from PIL import Image

from app.translation.cost import model_rates, response_cost_usd


def estimate_payload(payload: dict, provider: str, model: str) -> float | None:
    rates = model_rates(provider, model)
    if rates is None:
        return None
    image_tokens = 0

    def trim(value):
        nonlocal image_tokens
        if isinstance(value, dict):
            return {key: trim(item) for key, item in value.items()}
        if isinstance(value, list):
            return [trim(item) for item in value]
        if isinstance(value, str) and (value.startswith("data:image/") or len(value) > 2048):
            encoded = value.split(",", 1)[-1]
            try:
                with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as im:
                    w, h = im.size
                image_tokens += 256 + 512 * math.ceil(w / 512) * math.ceil(h / 512)
                return "[image]"
            except (ValueError, OSError):
                pass
        return value

    # UTF-8 bytes conservatively approximate text tokens; visual tokens are heuristic.
    text_tokens = len(json.dumps(trim(payload), ensure_ascii=False).encode("utf-8"))
    cap = payload.get("max_tokens") or payload.get("max_completion_tokens") or (payload.get("generation_config") or {}).get("max_output_tokens")
    if not isinstance(cap, int) or cap <= 0:
        return None
    return ((text_tokens + image_tokens) * rates[0] + cap * rates[1]) / 1_000_000


class RequestLedger:
    def __init__(self, budget: float, *, enforce: bool):
        self.budget = float(budget)
        self.enforce = enforce
        self._lock = threading.Lock()
        self._known = self._reserved = self._uncertain = 0.0
        self._denied = 0
        self._stages: dict[str, dict] = {}

    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self.budget - self._known - self._reserved - self._uncertain)

    def reserve(self, stage: str, estimate: float | None) -> None:
        with self._lock:
            if (self.enforce or estimate is not None) and (
                estimate is None or self._known + self._uncertain + self._reserved + estimate > self.budget
            ):
                self._denied += 1
                raise RuntimeError("AI request budget exhausted or request cost cannot be bounded")
            self._reserved += estimate or 0.0
            row = self._stages.setdefault(stage, {"requests": 0, "known_cost_usd": 0.0, "unknown": 0,
                                                  "failed": 0, "input_tokens": 0, "output_tokens": 0,
                                                  "cached_tokens": 0, "reasoning_tokens": 0})
            row["requests"] += 1

    def settle(self, stage: str, estimate: float | None, cost: float | None, usage: dict, *, failed: bool) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - (estimate or 0.0))
            row = self._stages[stage]
            row["failed"] += int(failed)
            if cost is None:
                row["unknown"] += 1
                self._uncertain += estimate or 0.0
            else:
                self._known += cost
                row["known_cost_usd"] += cost
            for field, keys in (("input_tokens", ("prompt_tokens", "total_input_tokens", "input_tokens")),
                                ("output_tokens", ("completion_tokens", "total_output_tokens", "output_tokens"))):
                value = next((usage[key] for key in keys if key in usage), 0)
                if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                    row[field] += int(value)
            for field, details_key, usage_key, subkey in (("cached_tokens", "prompt_tokens_details", "prompt_cache_hit_tokens", "cached_tokens"),
                                                          ("reasoning_tokens", "completion_tokens_details", "reasoning_tokens", "reasoning_tokens")):
                details = usage.get(details_key)
                value = usage.get(usage_key, details.get(subkey, 0) if isinstance(details, dict) else 0)
                if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                    row[field] += int(value)

    def snapshot(self) -> dict:
        with self._lock:
            return {"known_cost_usd": round(self._known, 9), "reserved_estimate_usd": round(self._reserved, 9),
                    "uncertain_estimate_usd": round(self._uncertain, 9), "denied": self._denied,
                    "stages": {key: dict(value) for key, value in self._stages.items()}}


ACTIVE_LEDGER: ContextVar[RequestLedger | None] = ContextVar("ai_request_ledger", default=None)


def budgeted_send(sender, url, kwargs, provider, model, caller, stream):
    ledger = ACTIVE_LEDGER.get()
    if ledger is None:
        return sender(url, **kwargs)
    # Do not double-account or retain response payloads/secrets in the ledger.
    estimate = estimate_payload(kwargs["json"], provider, model)
    headers = kwargs.get("headers") or {}
    stage = (str(headers.get("X-MT-Stage") or headers.get("x-mt-stage") or caller) + ":" + model)
    ledger.reserve(stage, estimate)
    cost = None
    usage = {}
    failed = True
    try:
        response = sender(url, **kwargs)
        failed = not 200 <= int(getattr(response, "status_code", 0) or 0) < 300
        if not stream:
            try:
                body = response.json()
                if isinstance(body, dict) and isinstance(body.get("usage"), dict):
                    usage = body["usage"]
            except (ValueError, TypeError, AttributeError):
                pass
        try:
            cost = response_cost_usd(usage, provider, model, getattr(response, "headers", None))
        except (ValueError, TypeError, OverflowError):
            pass
        return response
    finally:
        ledger.settle(stage, estimate, cost, usage, failed=failed)
