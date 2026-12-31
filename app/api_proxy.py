from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import random
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

from app.ai_providers import AIProvider, api_base_candidates
from app.downloader.http import public_request
from app.logging_config import logger
from app.security import validate_url

MAX_LOG_EVENTS = 300
MAX_RESCUES_PER_CALL = 5
MAX_LEARNED_ENTRIES = 256
# Learned rescue rules expire: caps/refused-fields only ever tightened and
# never healed, so a provider fix or a rotated key stayed broken forever
# (forensic audit 2026-12-12, step 6). Rules are also scoped per API key
# (fingerprint only, never the raw key): one key's limits must not throttle
# another key on the same base+model.
LEARNED_TTL_SECONDS = 24 * 3600
TRANSIENT_STATUS_CODES = frozenset({408, 409, 500, 502, 503, 504})
_ORIGINAL_REQUESTS_POST = requests.post
_KEY_PARAM_RE = re.compile(r"([?&](?:api_key|key|access_token|token)=)[^&\s\"']+", re.I)
_BEARER_RE = re.compile(r"(\bBearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.I)

from app.api_proxy_payload import (
    CONTEXT_OVERFLOW_RE,
    CORE_TOOL_ORDER,
    IMAGE_LIMIT_RE,
    OPTIONAL_FIELDS,
    PAYLOAD_LARGE_RE,
    QUOTA_RE,
    REPAIR_TOOL_ORDER,
    SYSTEM_ROLE_RE,
    TOKEN_CAP_RE,
    TOOLS_UNSUPPORTED_RE,
    TOOL_LIMIT_RE,
    _append_json_hint,
    _image_parts,
    _inject_system_or_folded_note,
    _note_dropped_repair_tools,
    _shrink_b64_image_with_mime,
    _tool_name,
    adjust_token_limit,
    classify_http_error,
    compact_payload_context,
    count_payload_images,
    downsize_payload_images,
    dropped_repair_tools,
    extract_limit_number,
    fold_system_messages,
    is_quota_or_rate_limit,
    is_tools_limit_error,
    parse_dimension_caps,
    repair_json_object,
    repair_json_text,
    rescue_payload_images_limit,
    strip_rejected_fields,
    strip_tools_fallback,
    trim_openai_tools,
)

_LOCK = threading.Lock()
_EVENTS: deque[dict] = deque(maxlen=MAX_LOG_EVENTS)
_STATS: dict[str, int] = {
    "total_calls": 0,
    "ok_calls": 0,
    "rescued_calls": 0,
    "skipped_quota_calls": 0,
    "failed_calls": 0,
}
_RESCUE_COUNTS: dict[str, int] = {}
# Learned state, keyed by (api_base, model, key_fingerprint); every entry
# carries an expiry and is purged lazily on read/write.
_REFUSED_FIELDS: dict[tuple[str, str, str], dict] = {}
_FOUND_CHAT_URLS: dict[str, tuple[str, float]] = {}
_WRAPPED_TARGETS: dict[tuple[str, str, str], dict] = {}


def is_success_response(response) -> bool:
    """Return True strictly for 2xx HTTP status codes, falling back to `ok is True` for statusless mocks."""
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return 200 <= status < 300
    return getattr(response, "ok", None) is True


def redact_secret(text: str, api_key: str = "") -> str:
    cleaned = str(text or "")
    secret = str(api_key or "").strip()
    if secret and len(secret) >= 4:
        cleaned = cleaned.replace(secret, "[redacted]")
    cleaned = _KEY_PARAM_RE.sub(r"\1[redacted]", cleaned)
    cleaned = _BEARER_RE.sub(r"\1[redacted]", cleaned)
    return cleaned


def _bound_dict(mapping: dict, key: Any, limit: int = MAX_LEARNED_ENTRIES) -> None:
    if key not in mapping:
        while len(mapping) >= limit:
            mapping.pop(next(iter(mapping)))


def _public_post(url: str, **kwargs) -> requests.Response:
    return public_request("POST", url, **kwargs)


def _cancel_requested(cancel_check: Callable[[], bool] | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:
        return False


def _sleep_with_cancel(delay: float, cancel_check: Callable[[], bool] | None) -> bool:
    wait = max(0.0, float(delay))
    if _cancel_requested(cancel_check):
        return True
    if cancel_check is None:
        time.sleep(wait)
        return False
    done = threading.Event()

    def sleeper() -> None:
        try:
            time.sleep(wait)
        finally:
            done.set()

    threading.Thread(target=sleeper, daemon=True, name="api-proxy-sleep").start()
    while not done.wait(0.05):
        if _cancel_requested(cancel_check):
            return True
    return _cancel_requested(cancel_check)


def _safe_close_response(response: Any) -> None:
    if response is not None and hasattr(response, "close"):
        try:
            response.close()
        except Exception:
            pass


def _call_with_cancel(sender: Callable, url: str, cancel_check: Callable[[], bool] | None, **kwargs) -> Any:
    if cancel_check is None:
        return sender(url, **kwargs)
    if _cancel_requested(cancel_check):
        raise RuntimeError("cancelled")
    outcome: dict[str, Any] = {}
    done = threading.Event()
    abandoned = threading.Event()

    def run() -> None:
        try:
            response = sender(url, **kwargs)
        except BaseException as exc:
            outcome["error"] = exc
        else:
            if abandoned.is_set():
                _safe_close_response(response)
            else:
                outcome["response"] = response
        finally:
            done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while not done.wait(0.05):
        if _cancel_requested(cancel_check):
            abandoned.set()
            _safe_close_response(outcome.get("response"))
            raise RuntimeError("cancelled")
    if "error" in outcome:
        raise outcome["error"]
    response = outcome.get("response")
    if _cancel_requested(cancel_check):
        abandoned.set()
        _safe_close_response(response)
        raise RuntimeError("cancelled")
    return response


def _mask_secret(api_key: str) -> str:
    cleaned = str(api_key or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return f"{cleaned[:2]}…{cleaned[-1:]}" if len(cleaned) >= 4 else "[đã bọc]"
    return f"{cleaned[:5]}…{cleaned[-4:]}"


def _base_key(api_base: str, url: str = "") -> str:
    raw = str(api_base or "").strip().rstrip("/")
    if raw:
        return raw
    if not url:
        return ""
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/") if parsed.scheme and parsed.netloc else url


def _key_fingerprint(api_key: str = "") -> str:
    """Scope learned rules to one API key without ever storing the raw key."""
    secret = str(api_key or "").strip()
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16] if secret else ""


def _purge_expired_locked(now: float | None = None) -> None:
    """Drop expired learned rules. Caller must hold _LOCK."""
    moment = time.time() if now is None else now
    for key in [k for k, e in _WRAPPED_TARGETS.items() if float(e.get("expires_at") or 0) <= moment]:
        _WRAPPED_TARGETS.pop(key, None)
    for key in [k for k, e in _REFUSED_FIELDS.items() if float(e.get("expires_at") or 0) <= moment]:
        _REFUSED_FIELDS.pop(key, None)
    for base in [b for b, (_, exp) in _FOUND_CHAT_URLS.items() if exp <= moment]:
        _FOUND_CHAT_URLS.pop(base, None)


def _lookup_learned_locked(mapping: dict, base: str, model_key: str, fingerprint: str):
    """Exact (base, model, key) entry; caller must hold _LOCK.

    A caller that supplies no key (legacy call sites) only inherits learned
    rules when exactly one key has rules for the pair — with several keys
    learned, guessing would re-apply one key's limits to another.
    """
    entry = mapping.get((base, model_key, fingerprint))
    if entry is not None or fingerprint:
        return entry
    matches = [e for (b, m, _), e in mapping.items() if b == base and m == model_key]
    return matches[0] if len(matches) == 1 else None


def _store_refused_locked(base: str, model_key: str, fingerprint: str, fields) -> None:
    """Caller must hold _LOCK."""
    key = (base, model_key, fingerprint)
    _bound_dict(_REFUSED_FIELDS, key)
    entry = _REFUSED_FIELDS.setdefault(key, {"fields": set(), "expires_at": 0.0})
    entry["fields"].update(fields)
    entry["expires_at"] = time.time() + LEARNED_TTL_SECONDS


def _format_wrap_rules(entry: dict) -> list[str]:
    rules: list[str] = []
    if entry.get("tool_cap"):
        rules.append(f"Tools ≤ {entry['tool_cap']}")
    if entry.get("image_cap") is not None:
        rules.append(f"Ảnh ≤ {entry['image_cap']}")
    if entry.get("token_cap"):
        rules.append(f"Max tokens ≤ {entry['token_cap']}")
    if entry.get("force_non_stream"):
        rules.append("Non-stream")
    if entry.get("fold_system"):
        rules.append("Gộp system → user")
    if entry.get("refused_fields"):
        rules.append(f"Bỏ: {', '.join(sorted(entry['refused_fields']))}")
    if entry.get("chat_url"):
        rules.append(f"Endpoint: {entry['chat_url']}")
    return rules


def wrap_target(
    api_base: str,
    model: str,
    *,
    url: str = "",
    provider_id: str = "",
    provider_label: str = "",
    api_key: str = "",
    chat_url: str = "",
    refused_fields: list[str] | None = None,
    tool_cap: int | None = None,
    image_cap: int | None = None,
    token_cap: int | None = None,
    force_non_stream: bool | None = None,
    fold_system: bool | None = None,
    error_detail: str = "",
    rescue_note: str = "",
) -> dict | None:
    """Register or update auto-wrapped rules for one (base_url, model, api_key)."""
    base = _base_key(api_base, url)
    model_key = str(model or "").strip()
    if not base or not model_key:
        return None
    key = (base, model_key, _key_fingerprint(api_key))
    with _LOCK:
        _purge_expired_locked()
        entry = _WRAPPED_TARGETS.get(key)
        if entry is None:
            entry = {
                "api_base": base,
                "model": model_key,
                "provider_id": provider_id or "",
                "provider": provider_label or provider_id or base,
                "key_hint": _mask_secret(api_key),
                "chat_url": "",
                "refused_fields": set(),
                "tool_cap": None,
                "image_cap": None,
                "token_cap": None,
                "force_non_stream": False,
                "fold_system": False,
                "wrapped_at": round(time.time(), 3),
                "expires_at": time.time() + LEARNED_TTL_SECONDS,
                "rescued_count": 0,
                "last_error": "",
                "last_rescue": "",
            }
            _bound_dict(_WRAPPED_TARGETS, key)
            _WRAPPED_TARGETS[key] = entry
        if api_key and not entry.get("key_hint"):
            entry["key_hint"] = _mask_secret(api_key)
        if provider_label:
            entry["provider"] = provider_label
        if provider_id:
            entry["provider_id"] = provider_id
        if chat_url:
            entry["chat_url"] = chat_url
        if refused_fields:
            entry["refused_fields"].update(refused_fields)
            _store_refused_locked(base, model_key, key[2], refused_fields)
        if tool_cap is not None and tool_cap >= 1:
            prev = entry.get("tool_cap")
            entry["tool_cap"] = min(prev, int(tool_cap)) if prev else int(tool_cap)
        if image_cap is not None and image_cap >= 0:
            prev = entry.get("image_cap")
            entry["image_cap"] = min(prev, int(image_cap)) if prev is not None else int(image_cap)
        if token_cap is not None and token_cap >= 128:
            prev = entry.get("token_cap")
            entry["token_cap"] = min(prev, int(token_cap)) if prev else int(token_cap)
        if force_non_stream is True:
            entry["force_non_stream"] = True
        if fold_system is True:
            entry["fold_system"] = True
        entry["expires_at"] = time.time() + LEARNED_TTL_SECONDS
        entry["rescued_count"] = int(entry.get("rescued_count") or 0) + 1
        if error_detail:
            entry["last_error"] = redact_secret(error_detail, api_key)[:220]
        if rescue_note:
            entry["last_rescue"] = redact_secret(rescue_note, api_key)[:220]
        return dict(entry)


def get_wrapped_image_cap(api_base: str, model: str, api_key: str = "") -> int | None:
    """Return learned image-count cap for (api_base, model, api_key), if any."""
    base = str(api_base or "").strip().rstrip("/")
    model_key = str(model or "").strip()
    if not base or not model_key:
        return None
    with _LOCK:
        _purge_expired_locked()
        entry = _lookup_learned_locked(_WRAPPED_TARGETS, base, model_key, _key_fingerprint(api_key))
        cap = entry.get("image_cap") if entry else None
        return int(cap) if isinstance(cap, int) and cap >= 1 else None


def unwrap_target(api_base: str, model: str, api_key: str = "") -> bool:
    """Remove learned rules for (api_base, model); with api_key, only that key's.

    Without a key (monitor UI) every key's rules for the pair are removed.
    """
    base = _base_key(api_base)
    model_key = str(model or "").strip()
    fingerprint = _key_fingerprint(api_key)
    with _LOCK:
        _purge_expired_locked()
        removed = refused_removed = False
        for mapping in (_WRAPPED_TARGETS, _REFUSED_FIELDS):
            for key in [k for k in mapping
                        if k[0] == base and k[1] == model_key and (not fingerprint or k[2] == fingerprint)]:
                mapping.pop(key, None)
                if mapping is _WRAPPED_TARGETS:
                    removed = True
                else:
                    refused_removed = True
        url_removed = False
        if base and not any(k[0] == base for k in _WRAPPED_TARGETS):
            url_removed = _FOUND_CHAT_URLS.pop(base, None) is not None
        return removed or refused_removed or url_removed


def apply_wrapped_rules(
    payload: dict,
    *,
    api_base: str,
    model: str,
    stream: bool = False,
    is_gemini: bool = False,
    apply_image_cap: bool = True,
    allow_image_strip: bool = False,
    api_key: str = "",
) -> tuple[dict, bool, list[str], str | None]:
    """Pre-apply learned auto-wrap fixes so wrapped models skip repeating past errors.

    Rules are scoped to ``api_key`` and expire after LEARNED_TTL_SECONDS.
    """
    base = _base_key(api_base)
    model_key = str(model or "").strip()
    fingerprint = _key_fingerprint(api_key)
    with _LOCK:
        _purge_expired_locked()
        found = _lookup_learned_locked(_WRAPPED_TARGETS, base, model_key, fingerprint) if base and model_key else None
        entry = copy.deepcopy(found) if found else None
        refused = _lookup_learned_locked(_REFUSED_FIELDS, base, model_key, fingerprint) if base and model_key else None
        learned_fields = set(refused["fields"]) if refused else set()

    if entry and entry.get("refused_fields"):
        learned_fields.update(entry["refused_fields"])

    updated = copy.deepcopy(payload)
    current_stream = bool(stream)
    applied: list[str] = []
    chat_override = entry.get("chat_url") if (entry and entry.get("chat_url") and not is_gemini) else None

    if learned_fields and not is_gemini:
        stripped = []
        for field in sorted(learned_fields):
            if field in updated:
                updated.pop(field, None)
                stripped.append(field)
                if field == "response_format":
                    _append_json_hint(updated, is_gemini=False)
        if stripped:
            applied.append(f"Bọc sẵn — bỏ trường: {', '.join(stripped)}")

    if entry:
        if entry.get("force_non_stream") and current_stream:
            current_stream = False
            if not is_gemini:
                updated["stream"] = False
                updated.pop("stream_options", None)
            applied.append("Bọc sẵn — chạy non-stream")
        tool_cap = entry.get("tool_cap")
        if tool_cap and isinstance(updated.get("tools"), list) and len(updated["tools"]) > tool_cap:
            before_tools = updated["tools"]
            trimmed, _ = trim_openai_tools(before_tools, f"max {tool_cap} tools")
            updated["tools"] = trimmed
            dropped = dropped_repair_tools(before_tools, trimmed)
            if dropped:
                _note_dropped_repair_tools(updated, dropped)
            applied.append(
                f"Bọc sẵn — tools {len(before_tools)} -> {len(trimmed)}"
                + (f" (mất tool sửa chữa: {', '.join(dropped)})" if dropped else "")
            )
        if entry.get("fold_system") and not is_gemini:
            updated, did = fold_system_messages(updated)
            if did:
                applied.append("Bọc sẵn — gộp system prompt")
        token_cap = entry.get("token_cap")
        if token_cap and not is_gemini:
            for k in ("max_tokens", "max_completion_tokens"):
                if isinstance(updated.get(k), int) and updated[k] > token_cap:
                    updated[k] = token_cap
                    applied.append(f"Bọc sẵn — {k} <= {token_cap}")
        img_cap = entry.get("image_cap")
        if (
            apply_image_cap
            and allow_image_strip
            and img_cap is not None
            and (img_cap >= 1 or allow_image_strip)
            and count_payload_images(updated, is_gemini=is_gemini) > img_cap
        ):
            res = rescue_payload_images_limit(
                updated,
                f"at most {img_cap} images",
                is_gemini=is_gemini,
                allow_strip_all=allow_image_strip,
            )
            if res is not None:
                updated, desc = res
                applied.append(f"Bọc sẵn — {desc}")

    return updated, current_stream, applied, chat_override


class ImageLimitExceeded(RuntimeError):
    """Raised internally when a multi-image call needs chunk splitting by caller."""

    def __init__(self, limit: int | None, count: int, detail: str):
        super().__init__(detail)
        self.limit = limit
        self.count = count
        self.detail = detail


def _safe_error_detail(response: requests.Response, api_key: str = "") -> str:
    try:
        text = str(getattr(response, "text", "") or "")
    except Exception:
        text = ""
    if not text:
        try:
            body = response.json()
            text = json.dumps(body, ensure_ascii=False)
        except Exception:
            text = ""
    cleaned = redact_secret(text, api_key).strip()[:600]
    return cleaned or f"HTTP {getattr(response, 'status_code', '?')}"


def _record_rescue_types(categories: list[str]) -> None:
    for cat in categories:
        _RESCUE_COUNTS[cat] = _RESCUE_COUNTS.get(cat, 0) + 1


def record_event(
    *,
    caller: str,
    provider: str,
    model: str,
    status: str,
    attempts: int = 1,
    latency_ms: int = 0,
    errors_seen: list[dict] | None = None,
    rescues_applied: list[str] | None = None,
    rescue_types: list[str] | None = None,
    detail: str = "",
) -> dict:
    """Record one model API call and any errors/rescues into the proxy monitor."""
    entry = {
        "id": uuid.uuid4().hex[:10],
        "time": round(time.time(), 3),
        "caller": caller or "app",
        "provider": provider or "",
        "model": model or "",
        "status": status,
        "attempts": max(1, int(attempts)),
        "latency_ms": max(0, int(latency_ms)),
        "errors_seen": list(errors_seen or []),
        "rescues_applied": list(rescues_applied or []),
        "detail": (detail or "")[:280],
    }
    with _LOCK:
        _EVENTS.appendleft(entry)
        _STATS["total_calls"] += 1
        if status == "ok":
            _STATS["ok_calls"] += 1
        elif status == "rescued":
            _STATS["rescued_calls"] += 1
        elif status == "skipped_quota":
            _STATS["skipped_quota_calls"] += 1
        else:
            _STATS["failed_calls"] += 1
        if status == "rescued" and rescue_types:
            _record_rescue_types(rescue_types)
    return entry


def record_external_rescue(
    *,
    caller: str,
    provider: str,
    model: str,
    status: str,
    error_detail: str = "",
    error_category: str = "",
    rescue_action: str = "",
    rescue_type: str = "",
    latency_ms: int = 0,
) -> dict:
    """Helper for callers that perform custom post-processing rescues (e.g. JSON repair)."""
    return record_event(
        caller=caller,
        provider=provider,
        model=model,
        status=status,
        attempts=1,
        latency_ms=latency_ms,
        errors_seen=([{"category": error_category or "error", "detail": error_detail[:240]}] if error_detail else []),
        rescues_applied=([rescue_action] if rescue_action else []),
        rescue_types=([rescue_type] if rescue_type else []),
        detail=error_detail,
    )


def proxy_snapshot(limit: int = 100) -> dict:
    """Return proxy statistics and recent captured error/rescue events for monitoring UI."""
    with _LOCK:
        _purge_expired_locked()
        wrapped = [
            {
                "api_base": row["api_base"],
                "model": row["model"],
                "provider_id": row["provider_id"],
                "provider": row["provider"],
                "key_hint": row["key_hint"],
                "rules": _format_wrap_rules(row),
                "wrapped_at": row["wrapped_at"],
                "expires_at": row.get("expires_at"),
                "rescued_count": row["rescued_count"],
                "last_error": row["last_error"],
                "last_rescue": row["last_rescue"],
            }
            for row in sorted(_WRAPPED_TARGETS.values(), key=lambda r: r.get("wrapped_at", 0), reverse=True)
        ]
        return {
            "enabled": True,
            "mode": "auto",
            "stats": dict(_STATS),
            "rescue_counts": dict(_RESCUE_COUNTS),
            "learned_refused_fields": len(_REFUSED_FIELDS),
            "learned_endpoints": len(_FOUND_CHAT_URLS),
            "wrapped_targets": wrapped,
            "events": list(_EVENTS)[: max(1, min(limit, MAX_LOG_EVENTS))],
        }


def clear_proxy_logs(include_learned: bool = False) -> None:
    """Clear recorded proxy events and counters."""
    with _LOCK:
        _EVENTS.clear()
        for key in _STATS:
            _STATS[key] = 0
        _RESCUE_COUNTS.clear()
    if include_learned:
        reset_learned_state()


def reset_learned_state() -> None:
    """Clear learned refused fields, wrapped targets, and discovered endpoint paths."""
    with _LOCK:
        _REFUSED_FIELDS.clear()
        _FOUND_CHAT_URLS.clear()
        _WRAPPED_TARGETS.clear()





def _next_chat_url(provider: AIProvider | None, tried_urls: set[str], *, allow_local: bool = False) -> str | None:
    if provider is None or provider.protocol != "openai":
        return None
    base = str(provider.api_base or "").rstrip("/")
    if not base:
        return None
    raw_candidates = [
        *(f"{b.rstrip('/')}/chat/completions" for b in api_base_candidates(base)),
        f"{base}/chat/completions",
        f"{base}/v1/chat/completions",
    ]
    seen: set[str] = set()
    for candidate in raw_candidates:
        if not candidate or candidate in seen or candidate in tried_urls:
            continue
        seen.add(candidate)
        if not allow_local:
            try:
                validate_url(candidate)
            except Exception:
                continue
        return candidate
    return None


def proxy_post(
    *,
    url: str,
    headers: dict,
    payload: dict,
    provider: AIProvider | None = None,
    api_key: str = "",
    caller: str = "app",
    timeout=(15, 180),
    stream: bool = False,
    is_gemini: bool = False,
    allow_tool_strip: bool = True,
    raise_on_image_split: bool = False,
    allow_image_strip: bool = False,
    post_fn: Callable | None = None,
    allow_local: bool = False,
    transient_retries: int | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[requests.Response, dict, dict]:
    """Send a model API request with full error listening, 429/quota skipping, and auto-rescue.

    Returns ``(response, final_payload, meta)`` where ``meta`` holds latency, errors seen, and rescues.
    """
    if _cancel_requested(cancel_check):
        raise RuntimeError("cancelled")
    if not allow_local:
        validate_url(url)
    sender = post_fn or (
        requests.post
        if (allow_local or requests.post is not _ORIGINAL_REQUESTS_POST)
        else _public_post
    )
    started = time.monotonic()
    provider_id = provider.id if provider else ""
    provider_label = provider.label if provider else (provider_id or urlparse(url).netloc or url)
    api_base = _base_key(str(provider.api_base or "") if provider else "", url)
    model_name = str(payload.get("model") or "")

    current_payload, current_stream, pre_applied, wrapped_chat = apply_wrapped_rules(
        payload,
        api_base=api_base,
        model=model_name,
        stream=stream,
        is_gemini=is_gemini,
        apply_image_cap=not raise_on_image_split,
        allow_image_strip=allow_image_strip,
        api_key=api_key,
    )
    cached_url = None
    if not wrapped_chat and api_base and not is_gemini:
        with _LOCK:
            _purge_expired_locked()
            found_url = _FOUND_CHAT_URLS.get(api_base)
            candidate = found_url[0] if found_url else None
        if candidate:
            if allow_local:
                cached_url = candidate
            else:
                try:
                    validate_url(candidate)
                    cached_url = candidate
                except Exception:
                    cached_url = None
    current_url = wrapped_chat or cached_url or url

    errors_seen: list[dict] = []
    rescues_applied: list[str] = list(pre_applied)
    rescue_types: list[str] = ["auto_wrapped"] if pre_applied else []

    tried_urls = {current_url}
    downsize_attempts = 0
    transient_attempts = 0
    pending_wraps: list[dict] = []
    pending_refused: set[str] = set()
    pending_found_url: str | None = None

    from app.translation.request_ledger import observe_attempt, request_admission, active_ledger, RequestLimitReached
    from app.translation.provider_faults import trusted_gateway, fault_metadata, retry_after_seconds

    if cancel_check is None:
        active = active_ledger.get()
        if active is not None:
            cancel_check = getattr(active, "_cancel_check", None)

    for attempt in range(1, MAX_RESCUES_PER_CALL + 3):
        if _cancel_requested(cancel_check):
            raise RuntimeError("cancelled")
        response = None
        attempt_started = time.monotonic()
        try:
            post_kwargs = {
                "headers": headers,
                "json": current_payload,
                "timeout": timeout,
                "allow_redirects": False,
            }
            if current_stream:
                post_kwargs["stream"] = True
            attempt_model = str(current_payload.get("model") or model_name)
            with request_admission(caller, provider_id=provider_id, model=attempt_model):
                attempt_started = time.monotonic()
                try:
                    response = _call_with_cancel(sender, current_url, cancel_check, **post_kwargs)
                except BaseException as error:
                    observe_attempt(caller=caller, provider_id=provider_id, model=attempt_model,
                                    attempt=attempt, elapsed_ms=round((time.monotonic() - attempt_started) * 1000),
                                    response=getattr(error, "response", None), stream=current_stream,
                                    trusted_gateway=trusted_gateway(provider_id, current_url, api_base),
                                    provider_base=api_base)
                    raise
                observe_attempt(caller=caller, provider_id=provider_id, model=attempt_model,
                                attempt=attempt, elapsed_ms=round((time.monotonic() - attempt_started) * 1000),
                                response=response, stream=current_stream,
                                trusted_gateway=trusted_gateway(provider_id, current_url, api_base),
                                provider_base=api_base)
        except requests.RequestException as exc:
            detail = f"{provider_label} {type(exc).__name__}: {redact_secret(str(exc), api_key)[:180]}"
            errors_seen.append({"attempt": attempt, "status": 0, "category": "network_error", "detail": detail})
            if attempt <= MAX_RESCUES_PER_CALL and transient_attempts < (
                2 if transient_retries is None else max(0, int(transient_retries))
            ):
                transient_attempts += 1
                if current_stream:
                    current_stream = False
                    if not is_gemini:
                        current_payload["stream"] = False
                        current_payload.pop("stream_options", None)
                    rescues_applied.append("Tắt stream và thử lại sau lỗi kết nối")
                else:
                    rescues_applied.append(f"Thử lại lần {transient_attempts} sau {type(exc).__name__}")
                rescue_types.append("transient_network")
                if _sleep_with_cancel(min(2.0, 0.6 * transient_attempts), cancel_check):
                    raise RuntimeError("cancelled")
                continue
            record_event(
                caller=caller, provider=provider_label, model=model_name,
                status="failed", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
            )
            raise

        raw_status = getattr(response, "status_code", None)
        status_code = raw_status if (isinstance(raw_status, int) and not isinstance(raw_status, bool)) else 0
        if 300 <= status_code < 400:
            detail = f"{provider_label} redirected HTTP {status_code}"
            errors_seen.append({"attempt": attempt, "status": status_code, "category": "redirect", "detail": detail})
            record_event(
                caller=caller, provider=provider_label, model=model_name,
                status="failed", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
            )
            return response, current_payload, {"errors_seen": errors_seen, "rescues_applied": rescues_applied}

        if is_success_response(response):
            for wkw in pending_wraps:
                err_det = wkw.pop("_error_detail", "")
                res_note = wkw.pop("_rescue_note", "")
                wrap_target(
                    api_base,
                    model_name,
                    url=current_url,
                    provider_id=provider_id,
                    provider_label=provider_label,
                    api_key=api_key,
                    error_detail=err_det,
                    rescue_note=res_note,
                    **wkw,
                )
            if pending_refused and api_base and model_name:
                with _LOCK:
                    _store_refused_locked(api_base, model_name, _key_fingerprint(api_key), pending_refused)
            if pending_found_url and api_base and not is_gemini:
                ok_url = allow_local
                if not ok_url:
                    try:
                        validate_url(pending_found_url)
                        ok_url = True
                    except Exception:
                        ok_url = False
                if ok_url:
                    with _LOCK:
                        _bound_dict(_FOUND_CHAT_URLS, api_base)
                        _FOUND_CHAT_URLS[api_base] = (pending_found_url, time.time() + LEARNED_TTL_SECONDS)
            if _cancel_requested(cancel_check):
                _safe_close_response(response)
                raise RuntimeError("cancelled")
            final_status = "rescued" if (rescues_applied and len(errors_seen) > 0) or pre_applied else "ok"
            meta = {"errors_seen": errors_seen, "rescues_applied": rescues_applied, "attempts": attempt}
            record_event(
                caller=caller, provider=provider_label, model=model_name,
                status=final_status, attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types,
            )
            return response, current_payload, meta

        detail = _safe_error_detail(response, api_key)
        category = classify_http_error(status_code, detail, current_payload, is_gemini=is_gemini)
        trusted = trusted_gateway(provider_id, current_url, api_base)
        error_body = {}
        if trusted and not current_stream:
            try:
                parsed = response.json()
                error_body = parsed if isinstance(parsed, dict) else {}
            except Exception:
                pass
        _, _, gateway_retryable = fault_metadata(
            status_code, error_body, getattr(response, "headers", None), trusted=trusted)
        if gateway_retryable:
            category = "transient_5xx"
        errors_seen.append({"attempt": attempt, "status": status_code, "category": category, "detail": detail[:240]})

        if category == "quota_or_limit":
            rescues_applied.append("Bỏ qua 429 / hết quota")
            record_event(
                caller=caller, provider=provider_label, model=model_name,
                status="skipped_quota", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                errors_seen=errors_seen, rescues_applied=rescues_applied, detail=detail,
            )
            return response, current_payload, {"errors_seen": errors_seen, "rescues_applied": rescues_applied, "skipped_quota": True}

        # Bug5: a 413 gets one final decision attempt past the rescue cap
        # so the rung walk can end in a split instead of a bare failure.
        if (attempt > MAX_RESCUES_PER_CALL
                and not (category == "payload_too_large" and attempt == MAX_RESCUES_PER_CALL + 1)) \
                or category == "auth":
            record_event(
                caller=caller, provider=provider_label, model=model_name,
                status="failed", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
            )
            return response, current_payload, {"errors_seen": errors_seen, "rescues_applied": rescues_applied}

        rescued_desc = ""
        wrap_kwargs: dict = {}
        fold_active = (
            "system_role_unsupported" in rescue_types
            or any("gộp system prompt" in str(a) for a in rescues_applied)
        )
        if category == "too_many_tools" and isinstance(current_payload.get("tools"), list) and len(current_payload["tools"]) > 1:
            before_tools = current_payload["tools"]
            trimmed, target = trim_openai_tools(before_tools, detail)
            current_payload["tools"] = trimmed
            dropped = dropped_repair_tools(before_tools, trimmed)
            if dropped:
                _note_dropped_repair_tools(current_payload, dropped, fold_system=fold_active)
            rescued_desc = (
                f"Cắt tools {len(before_tools)} → {target}"
                + (f" (mất tool sửa chữa: {', '.join(dropped)})" if dropped else "")
            )
            rescue_types.append("too_many_tools")
            wrap_kwargs["tool_cap"] = target
        elif category == "tools_unsupported" and allow_tool_strip:
            before = len(current_payload.get("tools") or [])
            current_payload, did = strip_tools_fallback(current_payload, fold_system=fold_active)
            if did:
                rescued_desc = f"Chuyển {before} tools sang mô tả văn bản"
                rescue_types.append("tools_unsupported")
        elif category == "too_many_images":
            img_count = count_payload_images(current_payload, is_gemini=is_gemini)
            cap = extract_limit_number(detail, r"images?", img_count)
            effective_cap = cap if cap is not None and 0 <= cap < img_count else max(1, img_count // 2)
            if allow_image_strip:
                wrap_kwargs["image_cap"] = effective_cap
            if raise_on_image_split and img_count > 1 and (cap is None or cap >= 1):
                if hasattr(response, "close"):
                    response.close()
                note = f"Chia nhỏ batch {img_count} ảnh (cap={cap or 'nửa'})"
                if cap is not None:
                    wrap_target(
                        api_base, model_name, url=current_url, provider_id=provider_id,
                        provider_label=provider_label, api_key=api_key, image_cap=cap,
                        error_detail=detail, rescue_note=note,
                    )
                rescues_applied.append(note)
                rescue_types.append("too_many_images")
                record_event(
                    caller=caller, provider=provider_label, model=model_name,
                    status="rescued", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                    errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
                )
                raise ImageLimitExceeded(cap, img_count, detail)
            res = rescue_payload_images_limit(
                current_payload,
                detail,
                is_gemini=is_gemini,
                allow_strip_all=True,
            ) if allow_image_strip else None
            if res is not None:
                current_payload, rescued_desc = res
                rescue_types.append("too_many_images")
        elif category == "payload_too_large":
            downsize_attempts += 1
            img_count = count_payload_images(current_payload, is_gemini=is_gemini)
            # Bug5 rung walk + split: walk downsize rungs first; split when
            # the caller asked for it after 2 rungs, or unconditionally
            # once rungs are exhausted / shrinking changes nothing (the old
            # code re-encoded at the capped rung until attempts ran out and
            # returned the 413, and a no-change shrink failed immediately).
            _rungs_exhausted = downsize_attempts > 5
            if not _rungs_exhausted and img_count > 1 and downsize_attempts == 1:
                # Already at/below the smallest rung and no byte cap named:
                # quality-only re-encodes cannot fix this 413; split now.
                _caps0 = parse_dimension_caps(detail)
                _max_side0 = 0
                for _part in _image_parts(current_payload, is_gemini):
                    _b64 = str(_part.get("data") or "") if is_gemini else str(
                        (_part.get("image_url") or {}).get("url") or "").partition(";base64,")[2]
                    try:
                        _arr = cv2.imdecode(np.frombuffer(base64.b64decode(_b64), np.uint8),
                                            cv2.IMREAD_UNCHANGED)
                        if _arr is not None:
                            _max_side0 = max(_max_side0, _arr.shape[0], _arr.shape[1])
                    except Exception:
                        pass
                if 0 < _max_side0 <= 512 and not _caps0["max_bytes"]:
                    _rungs_exhausted = True
            if img_count > 1 and ((raise_on_image_split and downsize_attempts > 2)
                                  or _rungs_exhausted):
                if hasattr(response, "close"):
                    response.close()
                note = f"Chia batch {img_count} ảnh do lỗi dung lượng 413"
                split_cap = max(1, img_count // 2)
                rescues_applied.append(note)
                rescue_types.append("payload_too_large")
                record_event(
                    caller=caller, provider=provider_label, model=model_name,
                    status="rescued", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                    errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
                )
                raise ImageLimitExceeded(split_cap, img_count, detail)
            new_payload, did = downsize_payload_images(current_payload, attempt=downsize_attempts, is_gemini=is_gemini,
                                                      original_payload=payload, detail=detail)
            if did:
                def _img_bytes(pl: dict) -> int:
                    total = 0
                    for part in _image_parts(pl, is_gemini):
                        if is_gemini:
                            total += len(str(part.get("data") or ""))
                        else:
                            total += len(str((part.get("image_url") or {}).get("url") or ""))
                    return total
                if _img_bytes(new_payload) >= _img_bytes(current_payload):
                    did = False  # no real progress vs current payload
            if did and not _rungs_exhausted:
                current_payload = new_payload
                rescued_desc = f"Provider giới hạn ảnh: thu nhỏ lần {downsize_attempts} (HTTP {status_code}): {detail[:160]}"
                rescue_types.append("payload_too_large")
            elif img_count > 1:
                # Shrink cannot help (already small / text-heavy): split.
                if hasattr(response, "close"):
                    response.close()
                split_cap = max(1, img_count // 2)
                note = f"Chia batch {img_count} ảnh do lỗi dung lượng 413 (thu nhỏ không còn tác dụng)"
                rescues_applied.append(note)
                rescue_types.append("payload_too_large")
                record_event(
                    caller=caller, provider=provider_label, model=model_name,
                    status="rescued", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
                    errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
                )
                raise ImageLimitExceeded(split_cap, img_count, detail)
            else:
                # Single/no image 413: compact context as the last rung.
                new_payload, did = compact_payload_context(current_payload, is_gemini=is_gemini)
                if did:
                    current_payload = new_payload
                    rescued_desc = "Nén ngữ cảnh do lỗi dung lượng 413"
                    rescue_types.append("payload_too_large")
        elif category == "stream_unsupported" and current_stream:
            current_stream = False
            if not is_gemini:
                current_payload["stream"] = False
                current_payload.pop("stream_options", None)
            rescued_desc = "Chuyển stream -> non-stream"
            rescue_types.append("stream_unsupported")
            wrap_kwargs["force_non_stream"] = True
        elif category == "system_role_unsupported" and not is_gemini:
            new_payload, did = fold_system_messages(current_payload)
            if did:
                current_payload = new_payload
                rescued_desc = "Gộp system prompt vào user message"
                rescue_types.append("system_role_unsupported")
                wrap_kwargs["fold_system"] = True
        elif category == "token_or_context_limit":
            is_overflow = bool(CONTEXT_OVERFLOW_RE.search(detail))
            tok_fix = None if is_overflow else adjust_token_limit(current_payload, detail, is_gemini=is_gemini)
            if tok_fix is not None:
                current_payload, rescued_desc = tok_fix
                rescue_types.append("token_limit")
                cap_val = current_payload.get("max_tokens") or current_payload.get("max_completion_tokens")
                if isinstance(cap_val, int):
                    wrap_kwargs["token_cap"] = cap_val
            else:
                # Translation/AI-mode requests contain atomic policy and structured inputs, not disposable chat history.
                # A partial prompt can silently lose output contracts or safety rules.
                if caller.startswith(("translation", "ai_mode")):
                    new_payload, did = current_payload, False
                else:
                    new_payload, did = compact_payload_context(current_payload, is_gemini=is_gemini)
                if did:
                    current_payload = new_payload
                    rescued_desc = "Nén lịch sử ngữ cảnh vượt giới hạn"
                    rescue_types.append("context_overflow")
        elif category == "unsupported_field":
            new_payload, removed = strip_rejected_fields(
                current_payload, detail, api_base=api_base, model=model_name, is_gemini=is_gemini,
                persist=False, api_key=api_key,
            )
            if removed:
                current_payload = new_payload
                rescued_desc = f"Gỡ trường bị từ chối: {', '.join(removed)}"
                rescue_types.append("unsupported_field")
                wrap_kwargs["refused_fields"] = removed
                pending_refused.update(removed)
        elif category == "endpoint_404_405" and not is_gemini:
            next_url = _next_chat_url(provider, tried_urls, allow_local=allow_local)
            if next_url:
                tried_urls.add(next_url)
                current_url = next_url
                pending_found_url = next_url
                rescued_desc = f"Đổi endpoint chat -> {next_url}"
                rescue_types.append("endpoint_404_405")
                wrap_kwargs["chat_url"] = next_url
        elif category == "model_not_found" and str(current_payload.get("model") or "").startswith("models/"):
            current_payload["model"] = str(current_payload["model"])[7:]
            rescued_desc = "Chuẩn hóa tên model (bỏ tiền tố models/)"
            rescue_types.append("model_not_found")
        elif category == "transient_5xx" and transient_attempts < (2 if transient_retries is None else max(0, int(transient_retries))):
            delay = retry_after_seconds(getattr(response, "headers", None))
            # Do not retry earlier than requested; leave long cooldowns for
            # later chapter recovery rather than sleeping indefinitely.
            if delay is None or delay <= 60:
                transient_attempts += 1
                delay = max(delay or 0.0, min(8.0, 0.7 * 2 ** (transient_attempts - 1)))
                delay += random.uniform(0.0, 0.25)
                ledger = active_ledger.get()
                if ledger is not None and not ledger.can_send():
                    raise RequestLimitReached("Chapter request stopped: " + str(ledger.stop_reason()))
                # Check admission again at the actual send boundary.
                if _sleep_with_cancel(delay, cancel_check):
                    raise RuntimeError("cancelled")
                rescued_desc = f"Thử lại lỗi HTTP {status_code} (lần {transient_attempts})"
                rescue_types.append("transient_5xx")
        if rescued_desc:
            rescues_applied.append(rescued_desc)
            if wrap_kwargs:
                pending_wraps.append({
                    "_error_detail": detail,
                    "_rescue_note": rescued_desc,
                    **wrap_kwargs,
                })
            logger.info("API Proxy rescue [{} {}]: {} -> {}", provider_label, model_name, detail[:120], rescued_desc)
            if hasattr(response, "close"):
                response.close()
            continue

        # No applicable rescue remained for this response.
        record_event(
            caller=caller, provider=provider_label, model=model_name,
            status="failed", attempts=attempt, latency_ms=round((time.monotonic() - started) * 1000),
            errors_seen=errors_seen, rescues_applied=rescues_applied, rescue_types=rescue_types, detail=detail,
        )
        return response, current_payload, {"errors_seen": errors_seen, "rescues_applied": rescues_applied}

    raise RuntimeError("Proxy rescue loop exhausted unexpectedly")
