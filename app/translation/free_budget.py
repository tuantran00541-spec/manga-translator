"""Weekly free-tier token budgets for zero-cost lanes.

Some gateways meter their free routes by tokens per week instead of
dollars (TokenHarbor: 2M tokens/week on ``:free`` models).  A chapter job
must never die because the free budget ran out mid-run: usage is recorded
per provider+model, and once the weekly budget is exhausted the lane
router treats the route as quota-open so the configured paid fallback
engages instead.

Counting is deliberately conservative: prompt + completion tokens count in
full (cached tokens included) until a provider proves it discounts them.
The window is a rolling 7 days anchored at first use; an operator can
override any budget with ``MANGA_FREE_WEEKLY_TOKENS_<PROVIDER>`` (0
disables the guard for that provider).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

WEEK_S = 7 * 24 * 3600

# Built-in weekly token budgets for free routes (provider id -> tokens).
# TokenHarbor free routes: 2M tokens/week (user-confirmed 2026-12-21).
DEFAULT_WEEKLY_BUDGETS: dict[str, int] = {
    "tokenharbor": 2_000_000,
}

_LOCK = threading.Lock()
_STATE: dict[str, Any] | None = None


def _budget_path() -> Path:
    override = os.getenv("MANGA_FREE_BUDGET_PATH", "").strip()
    if override:
        return Path(override)
    from app.config import CACHE_DIR

    return Path(CACHE_DIR) / "free_budget.json"


def weekly_budget(provider_id: str) -> int:
    """Configured weekly token budget for a provider (0 = unguarded)."""
    pid = str(provider_id or "").strip().lower()
    env = os.getenv(f"MANGA_FREE_WEEKLY_TOKENS_{pid.upper()}", "").strip()
    if env:
        try:
            return max(0, int(env))
        except ValueError:
            return 0
    return int(DEFAULT_WEEKLY_BUDGETS.get(pid, 0))


def _load() -> dict[str, Any]:
    global _STATE
    if _STATE is not None:
        return _STATE
    state: dict[str, Any] = {}
    try:
        raw = json.loads(_budget_path().read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            state = raw
    except Exception:
        state = {}
    _STATE = state
    return state


def _save() -> None:
    try:
        path = _budget_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_STATE or {}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass  # budget tracking must never break a request path


def _entry(state: dict[str, Any], provider_id: str, now: float) -> dict[str, Any]:
    entry = state.get(provider_id)
    if not isinstance(entry, dict):
        entry = {"window_start": now, "tokens": 0, "cached_tokens": 0, "requests": 0}
        state[provider_id] = entry
    if now - float(entry.get("window_start") or now) >= WEEK_S:
        entry["window_start"] = now
        entry["tokens"] = 0
        entry["cached_tokens"] = 0
        entry["requests"] = 0
    return entry


def record_usage(
    provider_id: str,
    model: str,
    usage: dict[str, Any] | None,
    *,
    now: float | None = None,
) -> None:
    """Record one settled response's tokens against the weekly budget."""
    pid = str(provider_id or "").strip().lower()
    if not pid or weekly_budget(pid) <= 0 or not isinstance(usage, dict):
        return
    prompt = max(0, int(usage.get("prompt_tokens") or 0))
    completion = max(0, int(usage.get("completion_tokens") or 0))
    if prompt <= 0 and completion <= 0:
        return
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = usage.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
    cached = min(prompt, max(0, int(cached or 0)))
    stamp = time.time() if now is None else float(now)
    with _LOCK:
        state = _load()
        entry = _entry(state, pid, stamp)
        entry["tokens"] = int(entry.get("tokens") or 0) + prompt + completion
        entry["cached_tokens"] = int(entry.get("cached_tokens") or 0) + cached
        entry["requests"] = int(entry.get("requests") or 0) + 1
        entry["last_model"] = str(model or "")
        _save()


def remaining(provider_id: str, *, now: float | None = None) -> int | None:
    """Tokens left this week, or None when the provider is unguarded."""
    pid = str(provider_id or "").strip().lower()
    budget = weekly_budget(pid)
    if budget <= 0:
        return None
    stamp = time.time() if now is None else float(now)
    with _LOCK:
        state = _load()
        entry = _entry(state, pid, stamp)
        return max(0, budget - int(entry.get("tokens") or 0))


def exhausted(provider_id: str, *, now: float | None = None) -> bool:
    left = remaining(provider_id, now=now)
    return left is not None and left <= 0


def snapshot(*, now: float | None = None) -> dict[str, Any]:
    """Per-provider budget state for job reports."""
    stamp = time.time() if now is None else float(now)
    out: dict[str, Any] = {}
    providers = set(DEFAULT_WEEKLY_BUDGETS)
    with _LOCK:
        state = _load()
        providers.update(state.keys())
        for pid in sorted(providers):
            budget = weekly_budget(pid)
            if budget <= 0:
                continue
            entry = _entry(state, pid, stamp)
            used = int(entry.get("tokens") or 0)
            out[pid] = {
                "weekly_budget_tokens": budget,
                "used_tokens": used,
                "cached_tokens": int(entry.get("cached_tokens") or 0),
                "requests": int(entry.get("requests") or 0),
                "remaining_tokens": max(0, budget - used),
                "window_start": float(entry.get("window_start") or stamp),
                "window_resets_at": float(entry.get("window_start") or stamp) + WEEK_S,
            }
    return out


def reset_for_tests() -> None:
    global _STATE
    with _LOCK:
        _STATE = None
