"""Per-pass model lane routing for chapter translation jobs.

A job owns one :class:`LaneRouter`.  The *vision* lane serves image-bearing
requests (Reader-First Pass 1 sheets and rescues, waterfall L1/L2/peek); the
*text* lane serves text-only requests (Reader-First Pass 2 chunks, waterfall
director/translation/QA).  Routes can be replaced while the job runs: a swap
applies to the next physical request, while a request already in flight keeps
the route it started with.

Each lane key (role + provider + model + base) carries a small circuit
breaker.  Consecutive transient failures (HTTP 408/429/5xx, timeouts and
network errors) open the breaker; while it is open the router either serves
the lane's configured fallback route or fails fast with
:class:`LaneCircuitOpen` instead of eating another long upstream timeout.
Authentication failures never trip the breaker and never fall back: a bad key
must surface immediately, not be masked by silently switching models.

API keys live only in memory on :class:`LaneRoute` objects.  Snapshots and
history records expose provider/model/base metadata only.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

VISION = "vision"
TEXT = "text"
ROLES = (VISION, TEXT)

TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
AUTH_STATUSES = frozenset({401, 403})

_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b")
_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "remote end closed",
    "temporarily unavailable",
    "overloaded",
    "rate limit",
    "too many requests",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "network",
    "eof occurred",
    "broken pipe",
    "connection reset",
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except (TypeError, ValueError):
        return default


BREAKER_THRESHOLD = max(1, _env_int("MANGA_LANE_BREAKER_THRESHOLD", 2))
BREAKER_OPEN_S = max(1.0, _env_float("MANGA_LANE_BREAKER_OPEN_S", 120.0))
# Vision-lane read timeout cap (finding F2): a hung vision upstream is the
# dominant rescue latency.  The cap only bites when the lane can fail over
# (fallback configured) or fail fast (breaker open); a lone lane keeps the
# caller's timeout so slow-but-working sheets are not cut off.
VISION_READ_TIMEOUT_S = max(30, _env_int("MANGA_VISION_READ_TIMEOUT_S", 300))


class LaneCircuitOpen(RuntimeError):
    """The lane's circuit breaker is open and no fallback route is available."""

    def __init__(self, role: str, provider_id: str, model: str, retry_in_s: float):
        self.role = role
        self.provider_id = provider_id
        self.model = model
        self.retry_in_s = retry_in_s
        super().__init__(
            f"{role} lane circuit open for {provider_id}:{model}; "
            f"retry in {retry_in_s:.0f}s or POST a new route"
        )


@dataclass(frozen=True)
class LaneRoute:
    provider: Any
    model: str
    api_key: str = field(default="", repr=False)

    @property
    def provider_id(self) -> str:
        return str(getattr(self.provider, "id", "") or "")

    @property
    def provider_base(self) -> str:
        return str(getattr(self.provider, "api_base", "") or "")

    @property
    def label(self) -> str:
        return str(getattr(self.provider, "label", "") or self.provider_id)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.provider_id, self.provider_base, self.model)

    def public(self) -> dict[str, Any]:
        return {
            "provider": self.provider_id,
            "provider_label": self.label,
            "provider_base": self.provider_base,
            "model": self.model,
        }


@dataclass(frozen=True)
class RouteLease:
    """One physical request's route snapshot (immune to later swaps)."""

    role: str
    route: LaneRoute
    generation: int
    fallback_used: bool = False

    @property
    def provider(self) -> Any:
        return self.route.provider

    @property
    def model(self) -> str:
        return self.route.model

    @property
    def api_key(self) -> str:
        return self.route.api_key

    def public(self) -> dict[str, Any]:
        return {
            "role": self.role,
            **self.route.public(),
            "generation": self.generation,
            "fallback_used": self.fallback_used,
        }


@dataclass
class _LaneState:
    route: LaneRoute
    fallback: LaneRoute | None = None
    generation: int = 0
    consecutive_transient_failures: int = 0
    open_until: float = 0.0
    fallback_active: bool = False
    last_status: int | None = None
    last_error: str = ""


_QUOTA_MARKERS = ("quota", "insufficient", "credit", "balance", "payment required",
                  "billing", "out of funds", "exceeded your current")


def classify_failure(exc: BaseException | None, status: int | None = None) -> str:
    """Classify a failed attempt: ``auth``, ``quota``, ``transient`` or ``other``.

    An explicit HTTP status decides on its own: a 400/404 whose body merely
    mentions "connection" or "timeout" is a permanent client error, not a
    transient lane failure.  Quota exhaustion (402, or 403 with quota
    wording) is its own class: it must fail over, never retry the dead lane,
    and never be mistaken for a bad key.
    """
    code = status
    if code is None and exc is not None:
        match = _HTTP_STATUS_RE.search(str(exc))
        if match:
            code = int(match.group(1))
    text = str(exc or "").lower()
    if code == 402 or (code == 403 and any(m in text for m in _QUOTA_MARKERS)):
        return "quota"
    if code in AUTH_STATUSES:
        return "auth"
    if code in TRANSIENT_STATUSES:
        return "transient"
    if code is not None:
        return "other"
    if exc is not None:
        # Walk the cause chain: transport errors arrive wrapped in
        # RuntimeError("... waterfall request failed: ...") from the
        # original requests exception.
        seen: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            name = type(current).__name__.lower()
            text = str(current).lower()
            if "timeout" in name or "connection" in name:
                return "transient"
            if any(marker in text for marker in _TRANSIENT_MARKERS):
                return "transient"
            current = current.__cause__ or current.__context__
    return "other"


def failure_status(exc: BaseException | None) -> int | None:
    if exc is None:
        return None
    match = _HTTP_STATUS_RE.search(str(exc))
    return int(match.group(1)) if match else None


class LaneRouter:
    """Thread-safe per-pass route table with circuit breakers."""

    def __init__(self, vision: LaneRoute, text: LaneRoute | None = None):
        self._lock = threading.Lock()
        self._text_explicit = text is not None
        self._lanes: dict[str, _LaneState] = {
            VISION: _LaneState(route=vision),
            TEXT: _LaneState(route=text or vision),
        }
        self._breakers: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._history: list[dict[str, Any]] = []

    # -- route management -------------------------------------------------
    def set_route(
        self,
        role: str,
        route: LaneRoute,
        *,
        fallback: LaneRoute | None = None,
        clear_fallback: bool = False,
        source: str = "route_endpoint",
    ) -> dict[str, Any]:
        role = self._role(role)
        with self._lock:
            lane = self._lanes[role]
            old = lane.route.public()
            # A deliberate swap starts the target route with a clean
            # breaker; otherwise swapping back to a previously tripped
            # route stays circuit-open despite the operator's action.
            for stale in (lane.route, route):
                self._breakers.pop((role, *stale.key), None)
            lane.route = route
            if role == TEXT:
                self._text_explicit = True
            elif role == VISION and not self._text_explicit:
                # Text lane was never configured separately: it follows the
                # vision route, in-run and (via saved settings) on resume.
                text_lane = self._lanes[TEXT]
                self._breakers.pop((TEXT, *text_lane.route.key), None)
                self._breakers.pop((TEXT, *route.key), None)
                text_lane.route = route
                text_lane.consecutive_transient_failures = 0
                text_lane.open_until = 0.0
                text_lane.fallback_active = False
            if clear_fallback:
                lane.fallback = None
            elif fallback is not None:
                lane.fallback = fallback
            lane.generation += 1
            lane.consecutive_transient_failures = 0
            lane.open_until = 0.0
            lane.fallback_active = False
            lane.last_status = None
            lane.last_error = ""
            event = {
                "ts": time.time(),
                "event": "route_set",
                "role": role,
                "from": old,
                "to": route.public(),
                "fallback": lane.fallback.public() if lane.fallback else None,
                "generation": lane.generation,
                "source": source,
            }
            self._history.append(event)
            return dict(event)

    def route_for(self, role: str) -> LaneRoute:
        with self._lock:
            return self._lanes[self._role(role)].route

    def fallback_for(self, role: str) -> LaneRoute | None:
        with self._lock:
            return self._lanes[self._role(role)].fallback

    def has_fallback(self, role: str) -> bool:
        return self.fallback_for(role) is not None

    def generation(self, role: str) -> int:
        with self._lock:
            return self._lanes[self._role(role)].generation

    # -- request lifecycle --------------------------------------------------
    def acquire(self, role: str) -> RouteLease:
        """Return the route for the next physical request on ``role``.

        Raises :class:`LaneCircuitOpen` when the primary lane's breaker is
        open and no usable fallback exists.
        """
        role = self._role(role)
        now = time.monotonic()
        with self._lock:
            lane = self._lanes[role]
            primary_open = self._breaker_open(role, lane.route, now)
            if not primary_open:
                if lane.fallback_active:
                    lane.fallback_active = False
                    self._history.append({
                        "ts": time.time(), "event": "fallback_recovered", "role": role,
                        "to": lane.route.public(), "generation": lane.generation,
                    })
                return RouteLease(role=role, route=lane.route, generation=lane.generation)
            if lane.fallback is not None and not self._breaker_open(role, lane.fallback, now):
                if not lane.fallback_active:
                    lane.fallback_active = True
                    self._history.append({
                        "ts": time.time(), "event": "fallback_engaged", "role": role,
                        "from": lane.route.public(), "to": lane.fallback.public(),
                        "generation": lane.generation,
                    })
                return RouteLease(
                    role=role, route=lane.fallback, generation=lane.generation,
                    fallback_used=True,
                )
            retry_in = self._breaker_retry_in(role, lane.route, now)
            raise LaneCircuitOpen(role, lane.route.provider_id, lane.route.model, retry_in)

    def record_success(self, lease: RouteLease) -> None:
        with self._lock:
            breaker = self._breaker(lease.role, lease.route)
            breaker["failures"] = 0
            breaker["open_until"] = 0.0
            lane = self._lanes[lease.role]
            if lease.route.key == lane.route.key:
                lane.consecutive_transient_failures = 0
                lane.open_until = 0.0
                lane.last_status = 200
                lane.last_error = ""

    def record_failure(
        self,
        lease: RouteLease,
        exc: BaseException | None,
        *,
        status: int | None = None,
    ) -> str:
        """Record a failed attempt; returns the failure classification."""
        kind = classify_failure(exc, status)
        code = status if status is not None else failure_status(exc)
        with self._lock:
            lane = self._lanes[lease.role]
            if lease.route.key == lane.route.key:
                lane.last_status = code
                lane.last_error = str(exc or "")[:180]
            if kind not in ("transient", "quota"):
                return kind
            breaker = self._breaker(lease.role, lease.route)
            breaker["failures"] = int(breaker.get("failures") or 0) + 1
            if kind == "quota":
                # Quota exhaustion does not heal by retrying: open now.
                breaker["failures"] = max(breaker["failures"], BREAKER_THRESHOLD)
            if lease.route.key == lane.route.key:
                lane.consecutive_transient_failures = breaker["failures"]
            if breaker["failures"] >= BREAKER_THRESHOLD:
                breaker["open_until"] = time.monotonic() + BREAKER_OPEN_S
                if lease.route.key == lane.route.key:
                    lane.open_until = breaker["open_until"]
                self._history.append({
                    "ts": time.time(), "event": "circuit_open", "role": lease.role,
                    "route": lease.route.public(), "failures": breaker["failures"],
                    "open_s": BREAKER_OPEN_S, "status": code,
                    "generation": lane.generation,
                })
            return kind

    # -- reporting ------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            roles: dict[str, Any] = {}
            for role, lane in self._lanes.items():
                roles[role] = {
                    **lane.route.public(),
                    "generation": lane.generation,
                    "fallback": lane.fallback.public() if lane.fallback else None,
                    "fallback_active": lane.fallback_active,
                    "circuit_open": self._breaker_open(role, lane.route, now),
                    "circuit_retry_in_s": round(self._breaker_retry_in(role, lane.route, now), 1),
                    "consecutive_transient_failures": lane.consecutive_transient_failures,
                    "last_status": lane.last_status,
                    "last_error": lane.last_error,
                }
            return {"roles": roles, "text_explicit": self._text_explicit,
                    "history": [dict(h) for h in self._history[-50:]]}

    # -- internals --------------------------------------------------------------
    @staticmethod
    def _role(role: str) -> str:
        normalized = str(role or "").strip().lower()
        if normalized in (VISION, "pass1", "pass_1", "primary"):
            return VISION
        if normalized in (TEXT, "pass2", "pass_2", "translate", "translation"):
            return TEXT
        raise ValueError(f"Unknown lane role: {role}")

    def _breaker(self, role: str, route: LaneRoute) -> dict[str, Any]:
        key = (role, *route.key)
        return self._breakers.setdefault(key, {"failures": 0, "open_until": 0.0})

    def _breaker_open(self, role: str, route: LaneRoute, now: float) -> bool:
        breaker = self._breakers.get((role, *route.key))
        return bool(breaker and float(breaker.get("open_until") or 0.0) > now)

    def _breaker_retry_in(self, role: str, route: LaneRoute, now: float) -> float:
        breaker = self._breakers.get((role, *route.key))
        if not breaker:
            return 0.0
        return max(0.0, float(breaker.get("open_until") or 0.0) - now)


def messages_have_images(messages: list[dict[str, Any]]) -> bool:
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                    return True
    return False


def role_for_messages(messages: list[dict[str, Any]], stage_tag: str = "") -> str:
    """Vision lane for image-bearing requests, text lane otherwise."""
    if messages_have_images(messages):
        return VISION
    tag = str(stage_tag or "").strip().lower()
    if tag in ("l1_read", "l1", "l1_ocr", "l2", "l2_grounding", "peek", "peek_page", "vision", "qc"):
        return VISION
    return TEXT
