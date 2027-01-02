"""Unified LLM transport, lane routing, cache monitoring, and checkpoint fingerprints."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable

import requests
from fastapi import HTTPException

from app import api_proxy
from app.ai_mode.checkpoint import state_fingerprint
from app.ai_mode.vision_json import parse_json_object
from app.ai_providers import (
    PROVIDERS,
    AIProvider,
    auth_headers,
    is_reasoning_model,
    reasoning_payload_fields,
)
from app.logging_config import logger
from app.parameters import TRANSLATION_CONNECT_TIMEOUT_SECONDS, TRANSLATION_READ_TIMEOUT_SECONDS
from app.security import validate_url
from app.translation import prompts
from app.translation.cache_epoch import CacheEpochTracker
from app.translation.cost import language_name, response_cost_usd
from app.translation.lane_routing import (
    TEXT,
    VISION,
    VISION_READ_TIMEOUT_S,
    LaneCircuitOpen,
    LaneRoute,
    LaneRouter,
    RouteLease,
    acquire_with_wait,
    cancel_aware_sleep,
    circuit_wait_budget_s,
    dead_probe_threshold,
    default_lane_probe,
    failure_status,
    probe_interval_s,
    role_for_messages,
)
from app.translation.prompt_cache import extract_cache_counts
from app.translation.request_ledger import RequestLedger, active_ledger, route_context
from app.translation.token_budget import BillableResponseError, ContextOverflow, OutputTruncated
from app.translation.types import (
    WATERFALL_CHECKPOINT_VERSION,
    WATERFALL_PROMPT_VERSION,
    WaterfallItem,
)
from app.visual_qc.deepseek_region_client import _extract_output_text, _safe_error_detail
from app.visual_qc.gemini_interactions import (
    GEMINI_INTERACTIONS_URL,
    extract_output_text as gemini_output_text,
    safe_error_detail as gemini_safe_error,
)

PROXY_SAFE_READ_TIMEOUT_S = 1800
PROXY_SAFE_DIRECTOR_TIMEOUT_S = 600
_REJECTED_NONE_EFFORT_MODELS: set[tuple[str, str]] = set()
NO_CACHE_MISS_STREAK = max(1, int(os.getenv("MANGA_NO_CACHE_MISS_STREAK", "3") or 3))
# Most providers require >=1024 tokens (~4k chars) before KV-cache activates;
# probing below 5000 chars falsely flipped text lanes (e.g. Monster Pass 2) to no_cache.
NO_CACHE_MIN_PREFIX_CHARS = 5_000

def compute_waterfall_fingerprint(
    *,
    items: list[WaterfallItem],
    provider_id: str,
    model: str,
    target_lang: str,
    story_notes: str = "",
    existing_setting: str | None = None,
    series_characters: dict[str, str] | None = None,
    series_glossary: list[dict[str, str]] | None = None,
    provider_base: str = "",
    image_digests: dict[str, str] | None = None,
    genre: str | None = None,
    comic_format: str | None = None,
    extra_prompts: list[str] | None = None,
    session_mode: Any = None,
    rulebook_include_ingest_rules: bool = True,
) -> str:
    """Hash everything that must invalidate a waterfall checkpoint.

    Content (items + sampled page-image digests), provider/model, prompt
    text/version, story notes, setting, series characters/glossary and
    target language. Changing any of them expires prior stage state
    instead of replaying results produced under the old inputs.
    """
    payload: dict[str, Any] = {
        "checkpoint_version": WATERFALL_CHECKPOINT_VERSION,
        "prompt_version": WATERFALL_PROMPT_VERSION,
        "prompts": state_fingerprint([
            prompts.shared_rulebook(
                target_lang, existing_setting, genre=genre, comic_format=comic_format,
                include_ingest_rules=rulebook_include_ingest_rules,
            ),
            *(extra_prompts or []),
        ]),
        "genre": str(genre or ""),
        "comic_format": str(comic_format or ""),
        "provider_id": str(provider_id or ""),
        "provider_base": str(provider_base or ""),
        "model": str(model or ""),
        "target_lang": str(target_lang or ""),
        "story_notes": str(story_notes or "").strip(),
        "existing_setting": str(existing_setting or ""),
        "series_characters": series_characters or {},
        "series_glossary": series_glossary or [],
        "items": [
            [it.seq, it.page_index, it.obj_id, it.sig,
             bool(it.verified_balloon), it.container_hint]
            for it in items
        ],
        "image_digests": image_digests or {},
    }
    if session_mode is not None:
        payload["session_mode"] = bool(session_mode)
    if not rulebook_include_ingest_rules:
        payload["rulebook_include_ingest_rules"] = False
    return state_fingerprint(payload)



def compute_content_fingerprint(
    *,
    items: list[WaterfallItem],
    provider_id: str,
    model: str,
    target_lang: str,
    story_notes: str = "",
    provider_base: str = "",
    image_digests: dict[str, str] | None = None,
    genre: str | None = None,
    comic_format: str | None = None,
    extra_prompts: list[str] | None = None,
    session_mode: Any = None,
    rulebook_include_ingest_rules: bool = True,
) -> str:
    """Fingerprint of checkpoint inputs that must never drift on resume.

    Excludes existing_setting and series characters/glossary: those are
    enriched by the chapter's own translate/render phases (inferred
    setting written to the manifest, series memory learned at finish),
    so including them makes a checkpoint invalidate itself after a
    render-stage crash. Read caches (L1/L2, Reader-First Pass 1) do not
    depend on setting/series, and translation caches replay their own
    stored director context, so tolerating setting/series drift on
    resume is safe; content/model/prompt/notes changes still discard.
    """
    return compute_waterfall_fingerprint(
        items=items,
        provider_id=provider_id,
        model=model,
        target_lang=target_lang,
        story_notes=story_notes,
        existing_setting=None,
        series_characters=None,
        series_glossary=None,
        provider_base=provider_base,
        image_digests=image_digests,
        genre=genre,
        comic_format=comic_format,
        extra_prompts=extra_prompts,
        session_mode=session_mode,
        rulebook_include_ingest_rules=rulebook_include_ingest_rules,
    )



def compute_base_content_fingerprint(
    *,
    items: list[WaterfallItem],
    target_lang: str,
    story_notes: str = "",
    image_digests: dict[str, str] | None = None,
    genre: str | None = None,
    comic_format: str | None = None,
    extra_prompts: list[str] | None = None,
    session_mode: Any = None,
    rulebook_include_ingest_rules: bool = True,
) -> str:
    """Route-less content fingerprint: what must match for any cache replay.

    Per-pass fingerprints (``compute_content_fingerprint`` with a lane's
    provider/model/base) decide which pass caches survive a lane swap; this
    base fingerprint decides whether the checkpoint belongs to this chapter
    content at all.
    """
    return compute_content_fingerprint(
        items=items,
        provider_id="",
        model="",
        target_lang=target_lang,
        story_notes=story_notes,
        provider_base="",
        image_digests=image_digests,
        genre=genre,
        comic_format=comic_format,
        extra_prompts=extra_prompts,
        session_mode=session_mode,
        rulebook_include_ingest_rules=rulebook_include_ingest_rules,
    )



def route_content_fingerprint(
    *,
    items: list[WaterfallItem],
    route: LaneRoute,
    target_lang: str,
    story_notes: str = "",
    image_digests: dict[str, str] | None = None,
    genre: str | None = None,
    comic_format: str | None = None,
    extra_prompts: list[str] | None = None,
    session_mode: Any = None,
    rulebook_include_ingest_rules: bool = True,
) -> str:
    """Content fingerprint bound to one lane route (per-pass cache validity)."""
    return compute_content_fingerprint(
        items=items,
        provider_id=route.provider_id,
        model=route.model,
        target_lang=target_lang,
        story_notes=story_notes,
        provider_base=route.provider_base,
        image_digests=image_digests,
        genre=genre,
        comic_format=comic_format,
        extra_prompts=extra_prompts,
        session_mode=session_mode,
        rulebook_include_ingest_rules=rulebook_include_ingest_rules,
    )



def setting_drift_acceptable(state: dict[str, Any], existing_setting: str | None) -> bool:
    """True when the current setting is the checkpoint's own setting.

    Resume may tolerate setting drift only when the drift is
    self-inflicted: the current setting equals the setting the
    checkpoint started with (input_setting) or the one it inferred
    itself (emitted/L3/Pass-2 setting, later written to the manifest).
    An explicitly different user setting still invalidates.
    """
    if not isinstance(state, dict):
        return True
    cur = str(existing_setting or "").strip().lower()
    prior_input = str(state.get("input_setting") or "").strip().lower()
    emitted = str(
        state.get("emitted_setting")
        or ((state.get("l3") or {}).get("parsed") or {}).get("setting")
        or state.get("pass2_setting")
        or ""
    ).strip().lower()
    return cur == prior_input or (bool(emitted) and cur == emitted)


def genre_drift_acceptable(state: dict[str, Any], genre: str | None) -> bool:
    """True when the current genre matches the checkpoint's input or self-inferred genre.

    Like setting drift, chapter_flow persists Pass 2's inferred genre into
    manifest["genre"]; resuming after a clean/render crash must not discard
    Pass 1/2 checkpoints just because the chapter wrote its own genre.
    An explicit different user genre still invalidates.
    """
    if not isinstance(state, dict):
        return True
    cur = str(genre or "").strip().lower()
    if cur == "generic-webtoon":
        cur = ""
    prior_input = str(state.get("input_genre") or "").strip().lower()
    if prior_input == "generic-webtoon":
        prior_input = ""
    emitted = str(state.get("pass2_genre") or "").strip().lower()
    if emitted == "generic-webtoon":
        emitted = ""
    if not cur:
        return True
    return cur == prior_input or (bool(emitted) and cur == emitted)



_STAGE_CACHE_MODE_LOCK = threading.Lock()
_STAGE_CACHE_MODE_TTL_S = 7 * 24 * 3600.0


def _stage_cache_mode_path():
    from app.config import cache_dir
    return cache_dir() / "stage_cache_modes.json"


def _load_persisted_cache_mode(cache_key: str) -> str:
    if not cache_key:
        return ""
    try:
        path = _stage_cache_mode_path()
        if not path.is_file():
            return ""
        with _STAGE_CACHE_MODE_LOCK:
            data = json.loads(path.read_text(encoding="utf-8"))
        entry = data.get(cache_key) if isinstance(data, dict) else None
        if not isinstance(entry, dict):
            return ""
        if time.time() - float(entry.get("ts") or 0.0) > _STAGE_CACHE_MODE_TTL_S:
            return ""
        mode = str(entry.get("mode") or "")
        return mode if mode in ("cached", "no_cache") else ""
    except Exception:
        return ""


def _save_persisted_cache_mode(cache_key: str, mode: str) -> None:
    if not cache_key or mode not in ("cached", "no_cache"):
        return
    try:
        path = _stage_cache_mode_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _STAGE_CACHE_MODE_LOCK:
            data = {}
            if path.is_file():
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:
                    data = {}
            prev = data.get(cache_key)
            if isinstance(prev, dict) and prev.get("mode") == mode and time.time() - float(prev.get("ts") or 0.0) < 3600.0:
                return
            data[cache_key] = {"mode": mode, "ts": time.time()}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(path)
    except Exception:
        pass


class _StageCacheMonitor:
    """Detects whether the active provider honours prefix KV-cache for a stage
    and persists the detected mode per (provider, model, stage).
    """

    def __init__(self, stage: str, *, cache_key: str = "") -> None:
        self.stage = stage
        self._cache_key = str(cache_key or "").strip()
        override = os.getenv("MANGA_CACHE_MODE", os.getenv("MANGA_PROMPT_CACHE_MODE", "auto")).strip().lower()
        self._override = override if override in ("cached", "no_cache") else ""
        self.hits = 0
        self.miss_streak = 0
        self.calls = 0
        persisted = _load_persisted_cache_mode(self._cache_key) if not self._override else ""
        self.mode = self._override or persisted or "unknown"

    @property
    def is_no_cache(self) -> bool:
        return self.mode == "no_cache"

    def record(self, usage: dict[str, Any] | None, *, prefix_chars: int) -> None:
        if self._override:
            self.mode = self._override
            return
        self.calls += 1
        prompt_tok, cached_tok = extract_cache_counts(usage)
        if cached_tok > 0:
            self.hits += 1
            self.miss_streak = 0
            self.mode = "cached"
            _save_persisted_cache_mode(self._cache_key, "cached")
            return
        # Call #1 of a stage is always a cold write (populating KV cache),
        # so cached_tok == 0 on call #1 must not count toward miss_streak.
        if self.calls <= 1:
            return
        if prompt_tok > 0 and prefix_chars >= NO_CACHE_MIN_PREFIX_CHARS:
            self.miss_streak += 1
            if self.hits == 0 and self.miss_streak >= NO_CACHE_MISS_STREAK:
                if self.mode != "no_cache":
                    logger.info(
                        "Reader-First {} detected no-cache provider (0 cached tokens across {} warm calls); switching to compact rolling history",
                        self.stage,
                        self.miss_streak,
                    )
                self.mode = "no_cache"
                _save_persisted_cache_mode(self._cache_key, "no_cache")



StageCacheMonitor = _StageCacheMonitor


def checkpoint_discard_reason(
    checkpoint_state: Any,
    *,
    state_fresh: bool,
    pass1_ok: bool,
    full_fp_match: bool,
    pass2_route_ok: bool,
    base_ok: bool,
    setting_ok: bool,
    genre_ok: bool = True,
) -> dict[str, Any] | None:
    """Why saved Pass 1 rows are about to be thrown away, or None if kept.

    Discarding pass1_by_seq forces a full re-read (re-prefill) of the
    chapter, so it must never happen silently: the caller logs this dict
    at warning level with every fingerprint flag that decided it.
    """
    saved = (
        checkpoint_state.get("pass1_by_seq")
        if isinstance(checkpoint_state, dict) else None
    )
    rows = len(saved) if isinstance(saved, dict) else 0
    # Same content (base fingerprint matches) keeps rows even when only
    # the vision lane changed: mid-job fallback already accepts
    # mixed-model rows without re-reading earlier turns, so a lane swap
    # at a resume boundary must not force a full chapter re-read
    # (Grand Duke ch1 replay: provider store change discarded 39 turns).
    if rows == 0 or (state_fresh and (pass1_ok or base_ok)):
        return None
    return {
        "pass1_rows_discarded": rows,
        "state_fresh": bool(state_fresh),
        "pass1_ok": bool(pass1_ok),
        "full_fp_match": bool(full_fp_match),
        "pass2_route_ok": bool(pass2_route_ok),
        "base_ok": bool(base_ok),
        "setting_ok": bool(setting_ok),
        "genre_ok": bool(genre_ok),
        "completed": bool(
            isinstance(checkpoint_state, dict)
            and checkpoint_state.get("completed")
        ),
        "version_ok": bool(
            isinstance(checkpoint_state, dict)
            and checkpoint_state.get("version") == WATERFALL_CHECKPOINT_VERSION
        ),
    }



class LLMTransport:
    """Multi-tier Waterfall V2.5 + Hybrid Agent Session engine over any AIProvider."""

    def __init__(
        self,
        provider: AIProvider,
        model: str,
        api_key: str,
        *,
        target_lang: str = "vi",
        workers: int = 4,
        cancel_check: Callable[[], bool] | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        checkpoint_save_cb: Callable[[dict[str, Any]], None] | None = None,
        checkpoint_clear_cb: Callable[[], None] | None = None,
        mask_l1_siblings: bool = False,
        lane_router: LaneRouter | None = None,
    ) -> None:
        self.provider = provider
        self.model = str(model or provider.default_qc_model or "").strip()
        self.api_key = str(api_key or "").strip()
        # Per-pass lanes: vision = primary provider/model, text = translate_*
        # route when configured.  A shared LaneRouter lets the job swap lanes
        # mid-run; without one the client behaves exactly as the single-model
        # client did.
        self.lane_router = lane_router or LaneRouter(
            LaneRoute(provider, self.model, self.api_key)
        )
        # Injectable lane health probe for circuit waits (tests substitute
        # a fake); None means the default GET /models probe.
        self._lane_probe_fn = None
        self._route_local = threading.local()
        self._sticky_lock = threading.Lock()
        self._route_stickies: dict[tuple[str, str], dict[str, Any]] = {}
        self._key_stickies: dict[tuple[str, str], str] = {}
        self._cache_epoch_tracker = CacheEpochTracker()
        self.cache_epoch_events: list[dict[str, Any]] = []
        self.target_lang = str(target_lang or "vi").strip().lower()
        self.target_lang_name = language_name(self.target_lang)
        self.workers = max(1, min(6, int(workers or 4)))
        self.cancel_check = cancel_check or (lambda: False)
        self.progress_cb = progress_cb
        self.checkpoint_save_cb = checkpoint_save_cb
        # Called only after a fully clean run (no stage errors) so finished
        # state expires instead of replaying; failed runs keep state for
        # resume, with failed stages not marked done.
        self.checkpoint_clear_cb = checkpoint_clear_cb
        self.mask_l1_siblings = bool(mask_l1_siblings)

    def _check_cancel(self) -> None:
        if self.cancel_check():
            raise RuntimeError("Waterfall job cancelled")

    def _emit_progress(self, done: int, total: int, detail: str) -> None:
        if self.progress_cb is not None:
            try:
                self.progress_cb(done, total, detail)
            except Exception:
                pass

    def _save_state(self, state: dict[str, Any]) -> None:
        if self.checkpoint_save_cb is not None:
            try:
                self.checkpoint_save_cb(state)
            except Exception as exc:
                logger.warning("Waterfall checkpoint save skipped: {}", str(exc)[:120])

    def _expire_state_after_success(self, errors: list[str]) -> None:
        if errors or self.checkpoint_clear_cb is None:
            return
        try:
            self.checkpoint_clear_cb()
        except Exception as exc:
            logger.warning("Waterfall checkpoint clear skipped: {}", str(exc)[:120])

    def _resolve_api_key(
        self,
        route: LaneRoute | None = None,
        *,
        session_id: str | None = None,
        force_rotate: bool = False,
    ) -> str:
        provider = route.provider if route is not None else self.provider
        key = route.api_key if route is not None else self.api_key
        if key:
            try:
                from app.secret_store import get_provider_api_keys

                pool = get_provider_api_keys(provider.id, provider_label=provider.label)
                if pool:
                    cache_key = (
                        str(provider.id),
                        str(session_id or (route.key if route is not None else provider.id)),
                    )
                    with self._sticky_lock:
                        sticky_key = self._key_stickies.get(cache_key)
                    if force_rotate:
                        base = (
                            sticky_key if sticky_key in pool
                            else (key if key in pool else pool[0])
                        )
                        if len(pool) > 1 and base in pool:
                            base = pool[(pool.index(base) + 1) % len(pool)]
                        chosen = base
                    elif sticky_key and sticky_key in pool:
                        chosen = sticky_key
                    else:
                        chosen = key if key in pool else pool[0]
                    chosen = str(chosen).strip()
                    with self._sticky_lock:
                        self._key_stickies[cache_key] = chosen
                    return chosen
            except Exception:
                pass
        return key

    @staticmethod
    def _cache_session_id(stage_tag: str) -> str:
        tag = str(stage_tag or "translate").strip()
        if tag in ("l3_director", "l3_speaker_fill", "peek_page", "l4_session") or tag.startswith(("l3_", "l4_")):
            return "waterfall-session"
        return tag or "translate"

    def _sticky_lease_usable(self, role: str, lease: RouteLease | None) -> bool:
        if lease is None:
            return False
        try:
            if lease.generation != self.lane_router.generation(role):
                return False
            # A lease for a route the lane no longer points at is stale
            # even if generations coincidentally match. Fallback leases
            # legitimately point at the lane's fallback route.
            current = self.lane_router.route_for(role)
            fallback = self.lane_router.fallback_for(role)
            if lease.route.key != current.key and not (
                lease.fallback_used and fallback is not None and lease.route.key == fallback.key
            ):
                return False
        except Exception:
            return False
        checker = getattr(self.lane_router, "is_circuit_open", None)
        if callable(checker):
            try:
                if checker(role, lease.route):
                    return False
            except Exception:
                pass
        return True

    def _record_cache_epoch(
        self,
        session_id: str,
        stage_tag: str,
        lease: RouteLease,
        key: str,
        reasoning_effort: str,
        messages: list[dict[str, Any]],
        result: tuple[dict[str, Any], str, dict[str, Any], float | None],
    ) -> None:
        usage = result[2] if len(result) > 2 and isinstance(result[2], dict) else {}
        prompt_tokens, cached_tokens = self._extract_cache_counts(usage)
        event = self._cache_epoch_tracker.record(
            session_id,
            stage=stage_tag,
            model=lease.model,
            lane=lease.role,
            key=key,
            reasoning_effort=reasoning_effort,
            tools=None,
            messages=messages,
            cached_tokens=cached_tokens,
            prompt_tokens=prompt_tokens,
        )
        self.cache_epoch_events.append(event)

    def _last_route_info(self) -> dict[str, Any] | None:
        lease = getattr(self._route_local, "lease", None)
        return lease.public() if isinstance(lease, RouteLease) else None

    def _text_route_model_id(self) -> str:
        """``provider/model`` identity of the current text route.

        Semantic-cache keys include this so a translation produced by one
        model is never served as another model's output.
        """
        try:
            route = self.lane_router.route_for(TEXT)
            return f"{route.provider_id}/{route.model}"
        except Exception:
            return str(self.model or "")

    def _produced_model_id(self) -> str:
        """Model identity that produced the most recent call's output."""
        info = self._last_route_info()
        if info and info.get("model"):
            return f"{info.get('provider') or ''}/{info['model']}"
        return self._text_route_model_id()

    def _probe_lane(self, route: LaneRoute) -> str:
        """Health-probe a lane during a circuit wait (GET /models).

        Probes bypass proxy_post: they consume no physical attempt and
        never enter the routed-model ledger.
        """
        return default_lane_probe(route, self._resolve_api_key(route))

    def _acquire_lane(self, role: str, waited_s: float) -> tuple[RouteLease, float]:
        """Acquire a lease, waiting only while the lane looks transient.

        Permanent lanes fail fast; transient lanes are probed periodically
        and resume on the first successful probe (D3 redesign).
        """
        lease, waited = acquire_with_wait(
            self.lane_router,
            role,
            budget_s=max(0.0, circuit_wait_budget_s() - waited_s),
            cancel_check=self.cancel_check,
            probe_fn=self._lane_probe_fn or self._probe_lane,
            probe_interval_s=probe_interval_s(),
            dead_probe_threshold=dead_probe_threshold(),
        )
        return lease, waited_s + waited

    def _call_chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "none",
        max_tokens: int = 65536,
        reasoning_max_tokens: int | None = None,
        read_timeout_s: int = PROXY_SAFE_READ_TIMEOUT_S,
        stage_tag: str = "translate",
        retries: int = 2,
        json_mode: bool = True,
        parse_fn: Any = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any], float | None]:
        """Send multi-turn messages via api_proxy.proxy_post so RequestLedger tracks everything.

        Each physical attempt acquires a fresh route lease for its lane
        (vision for image-bearing requests, text otherwise), so a mid-job
        route swap applies to the next attempt while an in-flight request
        keeps the route it started with.  Transient failures feed the lane
        circuit breaker; once it opens, later attempts use the lane's
        fallback route, or — with no fallback — wait within
        circuit_wait_budget_s() while the lane still shows transient signs
        (probed periodically, resumed on recovery; permanent lanes fail
        fast) instead of dropping the call.
        """
        if not messages or messages[-1].get("role") == "assistant":
            raise ValueError("Waterfall transport forbids trailing assistant prefill")
        role = role_for_messages(messages, stage_tag)
        session_id = self._cache_session_id(stage_tag)
        sticky_slot = (role, session_id)

        last_exc: Exception | None = None
        circuit_waited_s = 0.0
        attempt = 0
        pending_lease: RouteLease | None = None
        while attempt <= retries:
            self._check_cancel()
            # No usable fallback: wait only while the lane looks transient
            # (probed, cancel-aware, budget-bounded); permanent lanes raise
            # LaneCircuitOpen at once.  Waiting never consumes an attempt.
            # A lease acquired by the LaneCircuitOpen handler below is
            # reused here instead of discarded and re-acquired.
            lease: RouteLease | None = None
            rotate_key = False
            if pending_lease is not None:
                lease, pending_lease = pending_lease, None
                with self._sticky_lock:
                    st = self._route_stickies.setdefault(sticky_slot, {})
                    st["lease"] = lease
                    st["force_reacquire"] = False
                    st["rotate_key"] = False
            else:
                with self._sticky_lock:
                    sticky = self._route_stickies.get(sticky_slot) or {}
                    sticky_lease = sticky.get("lease")
                    force_reacquire = bool(sticky.get("force_reacquire"))
                    rotate_key = bool(sticky.get("rotate_key"))
                if not force_reacquire and self._sticky_lease_usable(role, sticky_lease):
                    lease = sticky_lease
                else:
                    lease, circuit_waited_s = self._acquire_lane(role, circuit_waited_s)
                    with self._sticky_lock:
                        st = self._route_stickies.setdefault(sticky_slot, {})
                        st["lease"] = lease
                        st["force_reacquire"] = False
                        st["rotate_key"] = False
            key = self._resolve_api_key(
                lease.route, session_id=session_id, force_rotate=rotate_key,
            )
            if not key:
                raise ValueError(f"{lease.route.label} API key is not configured")
            effective_timeout = int(read_timeout_s)
            vision_capped = False
            if role == VISION and not lease.fallback_used and self.lane_router.has_fallback(role):
                # F2: with a failover path available, a hung vision upstream
                # should surface in ~300s, not after the 1800s proxy ceiling.
                # The fallback lease itself is NOT capped: it is the last
                # resort, and cutting a slow-but-working fallback loses the
                # sheet outright (kill_p1 measurement, 2026-12-20).
                effective_timeout = min(effective_timeout, VISION_READ_TIMEOUT_S)
                vision_capped = effective_timeout == VISION_READ_TIMEOUT_S
            try:
                with route_context(role, lease.generation):
                    if lease.provider.protocol == "gemini":
                        result = self._call_gemini_messages(
                            messages,
                            api_key=key,
                            max_tokens=max_tokens,
                            read_timeout_s=effective_timeout,
                            route=lease,
                            vision_capped=vision_capped,
                            json_mode=json_mode,
                            parse_fn=parse_fn,
                        )
                    else:
                        result = self._call_openai_messages(
                            messages,
                            api_key=key,
                            reasoning_effort=reasoning_effort,
                            max_tokens=max_tokens,
                            reasoning_max_tokens=reasoning_max_tokens,
                            read_timeout_s=effective_timeout,
                            stage_tag=stage_tag,
                            route=lease,
                            vision_capped=vision_capped,
                            json_mode=json_mode,
                            parse_fn=parse_fn,
                        )
                self.lane_router.record_success(lease)
                self._route_local.lease = lease
                with self._sticky_lock:
                    st = self._route_stickies.setdefault(sticky_slot, {})
                    st["lease"] = lease
                    st["force_reacquire"] = False
                    st["rotate_key"] = False
                self._record_cache_epoch(
                    session_id, stage_tag, lease, key, reasoning_effort, messages, result,
                )
                return result
            except (ContextOverflow, OutputTruncated):
                # The lane answered; truncation/overflow is a payload problem,
                # not lane ill-health.
                self.lane_router.record_success(lease)
                self._route_local.lease = lease
                raise
            except api_proxy.ImageLimitExceeded:
                # Caller-side image split request; not a lane failure.
                self.lane_router.record_success(lease)
                self._route_local.lease = lease
                raise
            except LaneCircuitOpen:
                # Same transient-only wait as the acquire path above; the
                # re-acquire does not consume a physical attempt.  Permanent
                # lanes re-raise from _acquire_lane immediately.  The
                # acquired lease is handed to the next loop iteration
                # (pending_lease) rather than discarded: RouteLease is a
                # stateless snapshot, so discarding leaked nothing, but
                # re-acquiring repeated the router's fallback/history side
                # effects and opened a needless swap race window.
                pending_lease, circuit_waited_s = self._acquire_lane(role, circuit_waited_s)
                with self._sticky_lock:
                    st = self._route_stickies.setdefault(sticky_slot, {})
                    st["lease"] = pending_lease
                    st["force_reacquire"] = False
                    st["rotate_key"] = False
                continue
            except (RuntimeError, ValueError, OSError, HTTPException, requests.RequestException) as exc:
                last_exc = exc
                if self.cancel_check():
                    self._check_cancel()
                if isinstance(exc, BillableResponseError):
                    self.lane_router.record_success(lease)
                    kind = "transient"
                else:
                    kind = self.lane_router.record_failure(lease, exc)
                self._route_local.lease = lease
                status = failure_status(exc)
                if kind in ("quota", "auth") or status == 429 or "429" in str(exc):
                    with self._sticky_lock:
                        st = self._route_stickies.setdefault(sticky_slot, {})
                        st["force_reacquire"] = True
                        st["rotate_key"] = True
                # Retry policy follows the failure class: transient failures
                # retry; quota failures move to the next attempt so acquire()
                # can fail over (the breaker is already open); auth and other
                # permanent failures surface immediately instead of burning
                # retries against a bad key or a malformed request.
                if kind in ("transient", "quota") and attempt < retries and not self.cancel_check():
                    if kind == "transient":
                        if cancel_aware_sleep(min(3.0, 1.0 * (attempt + 1)), self.cancel_check):
                            self._check_cancel()
                    attempt += 1
                    continue
                raise
        raise last_exc or RuntimeError("Waterfall LLM call failed")

    def _call_openai_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        api_key: str,
        reasoning_effort: str,
        max_tokens: int,
        read_timeout_s: int,
        stage_tag: str,
        reasoning_max_tokens: int | None = None,
        route: RouteLease | None = None,
        vision_capped: bool = False,
        json_mode: bool = True,
        parse_fn: Any = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any], float | None]:
        provider = route.provider if route is not None else self.provider
        model = route.model if route is not None else self.model
        url = str(provider.chat_url or "")
        if not url:
            raise ValueError("Provider does not have chat completions")
        if not provider.builtin:
            validate_url(url)

        _ = max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "messages": messages,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(provider.chat_completion_extras(model))
        if is_reasoning_model(model):
            model_key = (str(provider.id or ""), str(model or ""))
            if reasoning_effort == "none" and model_key in _REJECTED_NONE_EFFORT_MODELS:
                payload.pop("thinking", None)
                payload.pop("reasoning", None)
                payload.pop("reasoning_effort", None)
            else:
                fields = reasoning_payload_fields(
                    model, stage=stage_tag, reasoning_effort=reasoning_effort,
                    reasoning_max_tokens=reasoning_max_tokens, provider_id=provider.id,
                )
                if not fields:
                    fields = {"reasoning_effort": reasoning_effort}
                # Explicit waterfall reasoning policy always wins over default provider extras.
                payload.pop("thinking", None)
                payload.pop("reasoning", None)
                payload.update(fields)
                if reasoning_effort == "none":
                    payload["reasoning_effort"] = "none"

        sent_none_effort = payload.get("reasoning_effort") == "none"
        image_count = sum(
            1
            for m in messages
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == "image_url"
        )
        has_images = image_count > 0
        timeout_read = min(int(TRANSLATION_READ_TIMEOUT_SECONDS), int(read_timeout_s))
        response = None
        try:
            try:
                response, final_payload, _ = api_proxy.proxy_post(
                    url=url,
                    headers={
                        **auth_headers(provider, api_key),
                        "Content-Type": "application/json",
                    },
                    payload=payload,
                    provider=provider,
                    api_key=api_key,
                    caller="ai_mode:translate",
                    timeout=(TRANSLATION_CONNECT_TIMEOUT_SECONDS, timeout_read),
                    stream=False,
                    is_gemini=False,
                    raise_on_image_split=image_count > 1,
                    allow_image_strip=not has_images,
                    allow_local=provider.builtin,
                    # A capped vision call must surface its timeout to the
                    # lane breaker at once; proxy-level network retries
                    # would multiply the cap (300s x 3) before failover.
                    transient_retries=0 if vision_capped else None,
                    cancel_check=self.cancel_check,
                )
                if (
                    sent_none_effort
                    and api_proxy.is_success_response(response)
                    and isinstance(final_payload, dict)
                    and final_payload.get("reasoning_effort") != "none"
                ):
                    _REJECTED_NONE_EFFORT_MODELS.add((str(provider.id or ""), str(model or "")))
            except (requests.RequestException, HTTPException) as exc:
                raise RuntimeError(f"{provider.label} waterfall request failed: {exc}") from exc

            status = int(getattr(response, "status_code", 0) or 0)
            if 300 <= status < 400:
                raise RuntimeError(f"{provider.label} redirected waterfall request")
            if not api_proxy.is_success_response(response):
                detail = _safe_error_detail(response, api_key)
                if api_proxy.CONTEXT_OVERFLOW_RE.search(detail):
                    raise ContextOverflow(f"{provider.label} context overflow", {}, None)
                raise RuntimeError(f"{provider.label} HTTP {status}: {detail}")

            body = response.json()
            usage = body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}
            cost = (
                response_cost_usd(usage, provider.id, model, getattr(response, "headers", None))
                if provider.tracks_cost
                else None
            )
            choices = body.get("choices") if isinstance(body, dict) else None
            first = choices[0] if isinstance(choices, list) and choices else {}
            try:
                answer = _extract_output_text(body)
            except (TypeError, KeyError, ValueError) as exc:
                if isinstance(first, dict) and first.get("finish_reason") == "length":
                    raise OutputTruncated(f"{provider.label} finish_reason=length", usage, cost) from exc
                raise BillableResponseError(f"{provider.label} returned no text", usage, cost) from exc
            is_truncated = isinstance(first, dict) and first.get("finish_reason") == "length"
            if parse_fn is not None:
                try:
                    parsed = parse_fn(answer, truncated=is_truncated)
                except (RuntimeError, ValueError) as exc:
                    if is_truncated:
                        raise OutputTruncated(f"{provider.label} finish_reason=length", usage, cost) from exc
                    raise BillableResponseError(str(exc), usage, cost) from exc
                return parsed, answer, usage, cost
            if is_truncated:
                raise OutputTruncated(f"{provider.label} finish_reason=length", usage, cost)
            try:
                parsed = parse_json_object(answer)
            except (RuntimeError, ValueError) as exc:
                raise BillableResponseError(str(exc), usage, cost) from exc
            return parsed, answer, usage, cost
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()

    def _call_gemini_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        api_key: str,
        max_tokens: int,
        read_timeout_s: int,
        route: RouteLease | None = None,
        vision_capped: bool = False,
        json_mode: bool = True,
        parse_fn: Any = None,
    ) -> tuple[dict[str, Any], str, dict[str, Any], float | None]:
        """Flatten multi-turn messages cleanly for Gemini Interactions API."""
        model = route.model if route is not None else self.model
        inputs: list[dict[str, Any]] = []
        image_count = 0
        for msg in messages:
            role = str(msg.get("role") or "user").upper()
            content = msg.get("content")
            if isinstance(content, str):
                inputs.append({"type": "text", "text": f"[{role}]\n{content}"})
            elif isinstance(content, list):
                inputs.append({"type": "text", "text": f"[{role}]"})
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        inputs.append({"type": "text", "text": str(part.get("text") or "")})
                    elif part.get("type") == "image_url":
                        url_str = str((part.get("image_url") or {}).get("url") or "")
                        if ";base64," in url_str:
                            b64_data = url_str.split(";base64,", 1)[1]
                            image_count += 1
                            inputs.append({"type": "image", "data": b64_data, "mime_type": "image/jpeg"})
        _ = max_tokens
        payload = {
            "model": model,
            "store": False,
            "input": inputs,
            "generation_config": {"thinking_level": "low"},
        }
        if json_mode:
            payload["response_format"] = {"type": "text", "mime_type": "application/json"}
        timeout_read = min(int(TRANSLATION_READ_TIMEOUT_SECONDS), int(read_timeout_s))
        response = None
        try:
            response, _, _ = api_proxy.proxy_post(
                url=GEMINI_INTERACTIONS_URL,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key, "Api-Revision": "2026-05-20"},
                payload=payload,
                provider=PROVIDERS["gemini"],
                api_key=api_key,
                caller="ai_mode:translate",
                timeout=(TRANSLATION_CONNECT_TIMEOUT_SECONDS, timeout_read),
                stream=False,
                is_gemini=True,
                raise_on_image_split=image_count > 1,
                allow_image_strip=False,
                allow_local=True,
                transient_retries=0 if vision_capped else None,
                cancel_check=self.cancel_check,
            )
            status = int(getattr(response, "status_code", 0) or 0)
            if not api_proxy.is_success_response(response):
                raise RuntimeError(f"Gemini HTTP {status}: {gemini_safe_error(response, api_key)}")
            body = response.json()
            answer = gemini_output_text(body)
            usage = body.get("usage") if isinstance(body, dict) and isinstance(body.get("usage"), dict) else {}
            if parse_fn is not None:
                return parse_fn(answer, truncated=False), answer, usage, None
            return parse_json_object(answer), answer, usage, None
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()

    @staticmethod
    def _extract_cache_counts(usage: dict[str, Any]) -> tuple[int, int]:
        return extract_cache_counts(usage)



WaterfallSessionClient = LLMTransport


def post_single_completion(
    provider: AIProvider,
    model: str,
    api_key: str,
    *,
    messages: list[dict[str, Any]] | None = None,
    gemini_input: list[dict[str, Any]] | None = None,
    caller: str = "ai_mode:translate",
    temperature: float = 0.0,
    max_tokens: int | None = None,
    json_object: bool = False,
    reasoning_stage: str = "scan",
    reasoning_effort: str | None = None,
    timeout: tuple[int, int] = (TRANSLATION_CONNECT_TIMEOUT_SECONDS, 180),
    cancel_check: Callable[[], bool] | None = None,
    use_fresh_ledger_if_closed: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Shared one-shot OpenAI/Gemini completion through api_proxy.proxy_post.

    Used by Project Mode chapter summarization and other one-shot callers so
    callers do not duplicate auth/reasoning/proxy_post/ledger boilerplate.
    Returns ``(output_text, meta)``.
    """
    if not api_key:
        raise ValueError(f"{caller} requires an API key")

    is_gemini = getattr(provider, "protocol", "openai") == "gemini"
    if is_gemini:
        url = GEMINI_INTERACTIONS_URL
        headers = {"Content-Type": "application/json", **auth_headers(provider, api_key)}
        payload: dict[str, Any] = {
            "model": model,
            "input": list(gemini_input or []),
            "generation_config": {"temperature": float(temperature)},
        }
    else:
        url = str(getattr(provider, "chat_url", "") or "")
        if not url:
            raise ValueError(f"{caller} provider has no chat completions URL")
        if not getattr(provider, "builtin", True):
            validate_url(url)
        headers = {"Content-Type": "application/json", **auth_headers(provider, api_key)}
        payload = {
            "model": model,
            "temperature": float(temperature),
            "stream": False,
            "messages": list(messages or []),
        }
        _ = max_tokens
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        if hasattr(provider, "chat_completion_extras"):
            payload.update(provider.chat_completion_extras(model))
        if is_reasoning_model(model):
            r_kw: dict[str, Any] = {"stage": reasoning_stage, "provider_id": provider.id}
            if reasoning_effort is not None:
                r_kw["reasoning_effort"] = reasoning_effort
            fields = reasoning_payload_fields(model, **r_kw)
            if fields:
                payload.pop("thinking", None)
                payload.pop("reasoning", None)
                payload.update(fields)

    ledger = active_ledger.get()
    own_ledger = False
    token = None
    if use_fresh_ledger_if_closed:
        if ledger is not None:
            snap = ledger.snapshot()
            if snap.get("closed") or snap.get("limits") is not None:
                ledger = None
        if ledger is None:
            ledger = RequestLedger()
            token = active_ledger.set(ledger)
            own_ledger = True

    try:
        resp, _final_payload, proxy_meta = api_proxy.proxy_post(
            url=url,
            headers=headers,
            payload=payload,
            provider=provider,
            api_key=api_key,
            caller=caller,
            timeout=timeout,
            stream=False,
            is_gemini=is_gemini,
            allow_local=bool(getattr(provider, "builtin", False)),
            cancel_check=cancel_check,
        )
    finally:
        if own_ledger and token is not None:
            active_ledger.reset(token)

    meta: dict[str, Any] = {"proxy": proxy_meta}
    if ledger is not None:
        meta["ledger"] = ledger.snapshot()
    try:
        status = int(getattr(resp, "status_code", 0) or 0)
        if status >= 400 or not api_proxy.is_success_response(resp):
            detail = (
                gemini_safe_error(resp, api_key)
                if is_gemini
                else _safe_error_detail(resp, api_key)
            )
            raise RuntimeError(f"{caller} HTTP {status}: {detail}")
        body = resp.json()
        raw_text = gemini_output_text(body) if is_gemini else _extract_output_text(body)
    finally:
        if hasattr(resp, "close"):
            resp.close()
    return raw_text, meta
