"""Conservative gateway fault classification; no raw error text is retained.

The no-charge fault codes below are MiniRouter's published contract
(https://minirouter.sh/docs/errors): pre-dispatch / route-selection
failures ran no upstream model inference. They are applied only when the
provider's configured api_base carries that contract (see
AIProvider.fault_contract) and the request URL actually went to that host.
"""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
from urllib.parse import urlparse

# https://minirouter.sh/docs/errors explicitly documents no charge for these
# pre-dispatch / route-selection failures (no upstream model inference ran).
_FREE = {
    "overloaded": 503,
    "upstream_capacity_unavailable": 503,
    "admission_unconfirmed": 502,
    "no_available_route": 503,
    "model_unavailable": 503,
    "model_alias_unavailable": 503,
    "auto_unresolvable": 503,
}
_RETRYABLE = {**_FREE, "no_available_route": 503, "upstream_capacity_exceeded": 503,
              "upstream_rate_limited": 503, "model_unavailable": 503,
              "model_alias_unavailable": 503, "upstream_response_invalid": 503,
              "auto_unresolvable": 503, "upstream_error": 502, "request_timeout": 504}
_OTHER = {"insufficient_credits", "spend_limit_exceeded", "usage_limit_exceeded",
          "rate_limited", "invalid_api_key", "invalid_request", "unknown_model",
          "account_suspended", "trial_temporarily_unavailable", "free_quota_exceeded"}


def trusted_gateway(provider_id, url, api_base=None):
    """True only when the provider's configured api_base host carries a
    documented no-charge fault contract and the request URL went to that
    same host (https, default port, no userinfo). The configured api_base
    is the authority, not the provider id string."""
    try:
        from app.ai_providers import fault_contract_for_host

        base_host = (urlparse(api_base or "").hostname or "").lower()
        if not base_host or not fault_contract_for_host(base_host):
            return False
        u = urlparse(url)
        return (
            u.scheme == "https"
            and (u.hostname or "").lower() == base_host
            and u.port in (None, 443)
            and not u.username
            and not u.password
        )
    except Exception:
        return False


def retry_after_seconds(headers):
    value = (headers or {}).get("Retry-After")
    if value is None:
        value = (headers or {}).get("retry-after")
    if value is None:
        return None
    try:
        delay = float(value)
    except (ValueError, TypeError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            delay = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, delay) if math.isfinite(delay) else None


def fault_metadata(status, body, headers, *, trusted=False):
    if not trusted or status < 400:
        return None, False, False
    error = body.get("error")
    raw = error.get("code") if isinstance(error, dict) else None
    header = (headers or {}).get("x-minirouter-error-code")
    allowed = set(_RETRYABLE) | _OTHER
    # Contradictory structured codes cannot prove an attempt was free.
    if raw is not None and header is not None and raw != header:
        return None, False, False
    code = raw if raw is not None else header
    if not isinstance(code, str) or code not in allowed:
        return None, False, False
    return code, _FREE.get(code) == status, _RETRYABLE.get(code) == status
