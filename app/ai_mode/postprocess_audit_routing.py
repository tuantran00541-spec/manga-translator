"""Postprocess audit-call routing helpers.

Extracted from postprocess_tools (deslop long-file ratchet): the retry
wrapper plus the sticky vision-lease/key resolution used by the
postprocess repair loop.
"""

from __future__ import annotations

from typing import Any

from app.translation.lane_routing import cancel_aware_sleep

from app.parameters import POSTPROCESS_READ_TIMEOUT_S as DEFAULT_POSTPROCESS_READ_TIMEOUT_S


def _post_with_retry(
    proxy_post_fn,
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider,
    api_key: str,
    cancel_check=None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    last_exc: Exception | None = None
    last_resp = None
    for attempt in range(2):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("cancelled")
        try:
            resp, final_payload, meta = proxy_post_fn(
                url=url,
                headers=headers,
                payload=payload,
                provider=provider,
                api_key=api_key,
                caller="ai_mode:postprocess",
                timeout=(15, DEFAULT_POSTPROCESS_READ_TIMEOUT_S),
                allow_tool_strip=False,
            )
            code = getattr(resp, "status_code", 0) if resp is not None else 0
            if code in {429, 502, 503, 504} and attempt == 0:
                last_resp = resp
                # Cancel-aware backoff: a cancelled job must not sit out
                # the full 0.8s; the loop-top check raises on abort.
                cancel_aware_sleep(0.8, cancel_check)
                continue
            return resp, final_payload, meta
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and not (cancel_check is not None and cancel_check()):
                if cancel_aware_sleep(0.8, cancel_check):
                    raise RuntimeError("cancelled") from exc
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return last_resp, payload, {}


def _route_circuit_open(lane_router, role: str, route) -> bool:
    checker = getattr(lane_router, "is_circuit_open", None)
    if callable(checker):
        try:
            return bool(checker(role, route))
        except Exception:
            pass
    try:
        return bool((((lane_router.snapshot() or {}).get("roles") or {}).get(role) or {}).get("circuit_open"))
    except Exception:
        return False


def _resolve_audit_key(lease, fallback_key: str, sticky: dict[str, Any] | None, *, force_rotate: bool) -> str:
    route = lease.route
    provider = route.provider
    route_key = str(route.api_key or fallback_key or "")
    if str(getattr(provider, "id", "")) not in ("", "manga-cloud") and route_key:
        try:
            from app.secret_store import get_provider_api_keys

            pool = get_provider_api_keys(provider.id, provider_label=getattr(provider, "label", None))
            if pool:
                prev_key = str((sticky or {}).get("key") or "").strip()
                if force_rotate:
                    base = prev_key if prev_key in pool else (route_key if route_key in pool else pool[0])
                    if len(pool) > 1 and base in pool:
                        base = pool[(pool.index(base) + 1) % len(pool)]
                    chosen = base
                elif prev_key and prev_key in pool:
                    chosen = prev_key
                else:
                    chosen = route_key if route_key in pool else pool[0]
                return str(chosen).strip()
        except Exception:
            pass
    return route_key


def _audit_turn_route(
    lane_router, provider, model: str, api_key: str, *,
    cancel_check=None, probe_fn=None, sticky: dict[str, Any] | None = None,
):
    """Resolve the route for one postprocess audit turn.

    With a LaneRouter and a per-page ``sticky`` dict the vision lease/key is
    reused across turns and reacquired only on generation change, an open
    breaker, or a 429/quota/auth failure.  Without ``sticky`` each call
    acquires a fresh lease (legacy behavior).
    """
    if lane_router is None:
        return provider, model, api_key, None
    from app.translation.lane_routing import VISION, acquire_with_wait, circuit_wait_budget_s, default_lane_probe

    probe = probe_fn or (lambda route: default_lane_probe(route, route.api_key or api_key))
    lease = None
    rotate_key = False
    if sticky is not None:
        prev_lease = sticky.get("lease")
        force = bool(sticky.get("force_reacquire"))
        rotate_key = bool(sticky.get("rotate_key"))
        reusable = (
            prev_lease is not None
            and not force
            and prev_lease.generation == lane_router.generation(VISION)
            and not _route_circuit_open(lane_router, VISION, prev_lease.route)
        )
        if reusable:
            lease = prev_lease
    if lease is None:
        lease, _waited = acquire_with_wait(
            lane_router,
            VISION,
            budget_s=circuit_wait_budget_s(),
            cancel_check=cancel_check,
            probe_fn=probe,
        )
        if sticky is not None:
            sticky["lease"] = lease
            sticky["force_reacquire"] = False
            sticky["rotate_key"] = False
    if sticky is not None:
        key = _resolve_audit_key(lease, api_key, sticky, force_rotate=rotate_key)
        sticky["key"] = key
    else:
        key = lease.api_key or api_key
    return lease.provider, lease.model, key, lease


