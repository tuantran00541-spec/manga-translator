"""Waterfall V2.5 + Hybrid Agent Session translation pipeline.

Architecture validated empirically on live chapters (MiniRouter / DeepSeek V4.1 Flash):
  Phase 0 (L0 · Local CV, 0 tokens):
    - Drops out-of-core overlap duplicates via `stitch_core`, excludes preserve/seam
      mirrors, deduplicates overlapping boxes in-page (IoU >= 0.70, preferring
      verified_balloon), and assigns immutable global `#seq` IDs in reading order.
  Phase 1 (Stateless Parallel Vision Workers · images discarded afterwards):
    - L1 (Micro-Vision OCR & Classifier, reasoning=none): 8-crop grid tagged with
      global `[#seq]` + `[BALLOON]`. Reads verbatim text, classifies `kind`, merges
      soft line breaks for speech/narration (keeping real `\\n` for UI/title),
      filters short standalone katakana/hangul SFX & scanlator watermarks, and runs
      a bounded single retry for any missing ID or falsely-skipped `[BALLOON]`.
    - L2 (Adaptive Scene Grounding, 2-3 pages/call, 512px): identifies visual
      `{spk, to, tone, cue, conf}`. Uses `reasoning=low` + T1 recency budget steer
      (<120 words) ONLY on batches with multi-bubble dialogue; pure UI/narration/
      single-bubble batches run at `reasoning=none` to slash output cost.
  Phase 2 (Stateful Text Agent Session · 1 growing conversation, KV-cache 85-95%):
    - Turn 1 (L3 Director, 1 call, reasoning=low + T1 <200 words): reads the full
      text script + series memory and locks `CHAPTER_BIBLE` (setting, characters,
      address_matrix with strict impersonal System/UI rule, glossary, 100%
      speaker_map) plus up to 4 ambiguous `inspect_pages`.
    - Turn 1.5 (On-Demand Tool `peek_page`, reasoning=low + T1 <100 words): feeds
      crisp 768px annotated pages ONLY for `inspect_pages`, applies speaker/address
      updates, and immediately compacts the image payload out of session history.
    - Turn 2..K (L4 Sequential Growing Session, reasoning=none, 24-28 IDs/turn):
      sends only ID lists (no re-sending source text). Each turn inherits the full
      chapter script + bible + prior translated turns through KV-cache for seamless
      cross-batch dialogue flow. Auto-compacts old L4 turns on huge chapters (>300).
    - Fork (L5 Parallel QA, ~30 lines/chunk, reasoning=low + Few-Shot
      `reasoning_content`): warms a shared prefix with CHAPTER_BIBLE and a 1-line
      `reasoning_content` anchor, then audits chunks in parallel with near-zero
      false positives and strict code guardrails.

Important protocol guardrail:
  - NEVER uses trailing `assistant` prefill (closes EOS on MiniRouter/DeepSeek-1017).
  - Every HTTP call passes through `api_proxy.proxy_post(caller="ai_mode:translate")`
    so RequestLedger accounting, budget enforcement, cancel checks, and live UI
    progress telemetry work seamlessly.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
import copy
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import hashlib
import json
import math
import re
import threading
from typing import Any, Callable

import cv2
import numpy as np
from fastapi import HTTPException
import requests

from app import api_proxy
from app.bubble_evidence import derive_container_hint, has_bubble_evidence, item_has_bubble_evidence
from app.ai_mode.checkpoint import is_state_fresh, state_fingerprint
from app.ai_mode.vision_json import parse_json_object, sum_usage_dicts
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
from app.translation.cost import language_name, response_cost_usd
from app.translation.cache_epoch import CacheEpochTracker
from app.translation.prompt_cache import (
    add_usage_to_bucket,
    empty_cache_bucket,
    extract_cache_counts,
    prompt_cache_report_from_stage_buckets,
)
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
from app.translation.request_ledger import route_context
from app.translation.token_budget import BillableResponseError, ContextOverflow, OutputTruncated
from app.translation.translation_cache import (
    context_digest as _semantic_context_digest,
    get_translation_cache,
    translation_cache_key,
)
from app.visual_qc.deepseek_region_client import _extract_output_text, _safe_error_detail
from app.visual_qc.gemini_interactions import (
    GEMINI_INTERACTIONS_URL,
    extract_output_text as gemini_output_text,
    safe_error_detail as gemini_safe_error,
)

# v2: checkpoint state carries a content/model/prompt/notes fingerprint and
# is discarded on mismatch. v1 state (version+target_lang only) is expired.
WATERFALL_CHECKPOINT_VERSION = 2
# Bump whenever any inline L3/peek/L4/L5 prompt template changes; the L1/L2
# prompt constants are hashed directly into the fingerprint.
WATERFALL_PROMPT_VERSION = "2026-12-12-forensic-2"
# Concrete examples with out-of-band IDs: a placeholder shape like
# {"id":"translation"} teaches weak models to echo it verbatim (observed
# 2/2 live), so never show placeholder keys/values in L4 instructions.
# Rescue uses a deliberately different shape so a model stuck echoing the
# main format gets a fresh pattern instead of the same trap.
_PLACEHOLDER_TRANSLATIONS: frozenset[str] = frozenset({
    "translation", "<translation>", "translated text", "<translated text>",
    "bản dịch", "<bản dịch>", "text", "<text>", "vi", "<vi>",
})
# 40 turns x ~26 items x ~30 tokens/item ≈ 31k source + ~31k JSON output,
# plus the L3 script (~10-20k): ~70-80k tokens, well under a 256k context.
PROXY_SAFE_READ_TIMEOUT_S = 1800

# When a lane's breaker is open and no fallback exists, wait out the
# cooldown (bounded) instead of failing the call outright: fail-fast here
# dropped whole L1 batches during a 120s DS 429 window (wf_full
# measurement, 2026-12-20 — 72 items never read).  The budget covers two
# full 120s cooldowns plus slack; cancel checks run during the wait.
# D3 redesign (2026-12-21): the budget is only a ceiling for lanes still
# showing transient signs — permanent lanes fail fast, and periodic
# health probes resume the call the moment a transient lane recovers.
# Lane wait knobs (budget / probe interval / dead-probe threshold) parse
# in exactly one place — lane_routing.circuit_wait_budget_s() /
# probe_interval_s() / dead_probe_threshold() — read at acquire time so
# every lane consumer sees the same values and invalid env input falls
# back to defaults instead of crashing this module's import.
PROXY_SAFE_DIRECTOR_TIMEOUT_S = 600
_REJECTED_NONE_EFFORT_MODELS: set[tuple[str, str]] = set()

VALID_L1_KINDS: frozenset[str] = frozenset({
    "speech", "thought", "shout", "narration", "ui", "title", "sfx", "skip",
})
KIND_TO_TYPOGRAPHY_ROLE: dict[str, str] = {
    "speech": "dialogue",
    "thought": "thought",
    "shout": "shout",
    "narration": "narration",
    "ui": "system_ui",
    "title": "title",
    "sfx": "sfx",
    "skip": "sfx",
}

_PURE_NUMBER_RE = re.compile(r"^[\d\s.,:%/\-+]+$")
_URL_ONLY_RE = re.compile(r"(?:https?://\S+|discord\.gg/\S+)", re.I)
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
def normalize_speaker_pair(value: Any) -> str:
    """Normalize 'Speaker -> Listener' keys for resilient address_matrix lookup."""
    s = " ".join(str(value or "").strip().lower().split())
    return re.sub(r"\s*(?:->|→|=>)\s*", " -> ", s)


def is_verbatim_non_translatable(raw_text: str) -> bool:
    """True for pure numbers or standalone URLs/Discord links that never need LLM translation."""
    s = " ".join(str(raw_text or "").split())
    if not s:
        return False
    if _PURE_NUMBER_RE.match(s) and re.search(r"\d", s):
        return True
    if _URL_ONLY_RE.search(s):
        rest_words = [w.upper() for w in _LATIN_WORD_RE.findall(_URL_ONLY_RE.sub("", s))]
        if all(w in {"DISCORD", "HTTP", "HTTPS"} for w in rest_words):
            return True
    return False


def compute_layout_char_budget(
    region: dict[str, Any] | None,
    *,
    bubble_mask: dict[str, Any] | None = None,
    source_cap_px: float | int | None = None,
    container_hint: str = "box",
) -> int | None:
    """Estimate conservative max Vietnamese characters that fit inside a text region at readable size."""
    if not isinstance(region, dict):
        return None
    try:
        x1, y1 = int(region.get("x1", 0)), int(region.get("y1", 0))
        x2, y2 = int(region.get("x2", 0)), int(region.get("y2", 0))
    except (TypeError, ValueError):
        return None
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    usable_w = float(w) * (0.76 if container_hint in ("bubble", "spiky") else 0.86)
    usable_h = float(h) * (0.78 if container_hint in ("bubble", "spiky") else 0.88)
    if isinstance(bubble_mask, dict) and isinstance(bubble_mask.get("rows"), list) and bubble_mask["rows"]:
        widths: list[int] = []
        for row in bubble_mask["rows"]:
            if isinstance(row, list) and row:
                row_span = sum(max(0, int(seg[1]) - int(seg[0])) for seg in row if isinstance(seg, (list, tuple)) and len(seg) >= 2)
                if row_span > 0:
                    widths.append(row_span)
        if widths:
            avg_span = sum(widths) / len(widths)
            if avg_span > 0:
                usable_w = min(usable_w, avg_span * 0.84)
    # Derive target font size directly from Kiuyha box geometry rather than
    # noisy connected-component source_cap_px measurements.
    cap = max(14.0, min(28.0, min(w, h) * 0.22))
    lines = max(1, int(usable_h / (cap * 1.45)))
    chars_per_line = max(4, int(usable_w / (cap * 0.56)))
    return max(6, lines * chars_per_line)


def effective_char_budget(char_budget: int | None, raw_text: str) -> int:
    """Floor a layout budget at 90% of source length, capped at 2.5x capacity."""
    budget = int(char_budget or 60)
    src_len = len(str(raw_text or "").strip())
    src_floor = int(math.ceil(src_len * 0.9))
    max_cap = max(budget, int(math.ceil(budget * 2.5)))
    return max(budget, min(src_floor, max_cap))


@dataclass
class WaterfallItem:
    seq: int
    page_index: int
    obj_id: str
    region: dict[str, int]
    sig: str
    verified_balloon: bool = False
    container_hint: str = "box"
    ocr_text: str = ""
    char_budget: int | None = None
    raw_text: str = ""
    kind: str = "skip"
    spk: str = "?"
    to: str = "?"
    tone: str = ""
    cue: str = ""
    conf: str = "high"
    vi_before_qa: str = ""
    vi_text: str = ""
    qa_reason: str = ""
    l1_done: bool = False


@dataclass
class WaterfallResult:
    setting: str
    director: dict[str, Any]
    peek_pages: list[int]
    items: list[WaterfallItem]
    applied_fixes: dict[str, dict[str, str]]
    dropped_by_page: dict[int, list[str]]
    stage_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    prompt_cache: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    # Per-seq route provenance: {"<seq>": {"vision": {...}, "text": {...}}}
    # naming the provider/model that actually read and translated the line.
    route_provenance: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Stage errors are blockers, not footnotes: a job whose translate stage
    # errored must not report plain "completed". Callers merge this into
    # their blocker accounting (same content as errors today).
    blockers: list[str] = field(default_factory=list)
    # Resolved genre key (e.g. "murim", "hunter-gate", "manga") so chapter_flow
    # persists the real classified genre instead of falling back to generic-webtoon.
    genre: str = ""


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


def page_image_digest(image: Any) -> str:
    """Cheap sampled digest of a page image for checkpoint invalidation."""
    if image is None:
        return "no-image"
    try:
        arr = np.asarray(image)
        sample = arr[::8, ::8] if arr.ndim >= 2 else arr[::64]
        digest = hashlib.sha256()
        digest.update(f"{arr.shape}|{arr.dtype}|".encode("utf-8"))
        digest.update(np.ascontiguousarray(sample).tobytes())
        return digest.hexdigest()
    except Exception:
        return f"unhashable:{type(image).__name__}"


def is_placeholder_translation(value: Any) -> bool:
    """True for echoed format placeholders, which count as missing."""
    if not isinstance(value, str):
        return True
    text = value.strip()
    if not text:
        return True
    if text.lower() in _PLACEHOLDER_TRANSLATIONS:
        return True
    m = re.fullmatch(r"<([^<>]*)>|\{([^{}]*)\}", text)
    if m:
        inner = (m.group(1) if m.group(1) is not None else (m.group(2) or "")).strip().lower()
        return (
            not inner
            or inner in _PLACEHOLDER_TRANSLATIONS
            or inner in {"...", "…", "text", "vi", "tr", "translated_text", "bản dịch", "dịch", "nội dung", "placeholder"}
        )
    return False


def region_signature(reg: dict[str, Any]) -> str:
    return f"{int(reg['x1'])},{int(reg['y1'])},{int(reg['x2'])},{int(reg['y2'])}"


def overlap_share(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def dedup_chapter_items(
    pages: list[dict[str, Any]],
    indices: list[int],
    *,
    seam_mirrors_by_page: dict[int, set[str]] | None = None,
    reading_order: str | None = None,
) -> tuple[list[WaterfallItem], dict[int, list[str]], dict[str, int]]:
    """Phase 0 (L0): Local CV + stitch_core + in-page IoU deduplication (0 AI tokens)."""
    items: list[WaterfallItem] = []
    dropped_by_page: dict[int, list[str]] = {}
    stats = {"raw_objects": 0, "core_dropped": 0, "iou_dropped": 0, "speck_dropped": 0}
    mirrors_map = seam_mirrors_by_page or {}

    for pi in indices:
        if pi < 0 or pi >= len(pages):
            continue
        page = pages[pi]
        if not isinstance(page, dict) or page.get("skipped") or not page.get("original"):
            continue
        sc = page.get("stitch_core") if isinstance(page.get("stitch_core"), dict) else {}
        pg_h = int(page.get("height") or 0)
        core_y1 = int(sc["core_y1"]) if sc.get("core_y1") is not None else 0
        core_y2 = int(sc["core_y2"]) if sc.get("core_y2") is not None else (pg_h or 10**9)
        mirrors = mirrors_map.get(pi) or set()

        raw_objs = [
            o for o in (page.get("text_objects") or [])
            if isinstance(o, dict) and o.get("id") and isinstance(o.get("region"), dict)
            and not o.get("joined_into")
            and not o.get("overlap_dropped")
            and not o.get("removed")
            and str(o.get("id")) not in mirrors
        ]
        stats["raw_objects"] += len(raw_objs)
        if reading_order == "rtl_ttb":
            from app.translation.reading_order import rtl_z_order

            sorted_objs = rtl_z_order(raw_objs)
        else:
            sorted_objs = sorted(
                raw_objs,
                key=lambda o: (int(o["region"]["y1"]) // 40, int(o["region"]["x1"])),
            )
        kept_on_page: list[WaterfallItem] = []
        for obj in sorted_objs:
            reg = obj["region"]
            try:
                x1, y1, x2, y2 = int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            oid = str(obj["id"])
            vb = bool(obj.get("verified_balloon"))
            hint = derive_container_hint(obj)
            cy = (y1 + y2) * 0.5
            # Drop out-of-core overlap duplicates cleanly using slice stitch_core.
            if sc:
                if core_y1 > 0 and cy < core_y1:
                    stats["core_dropped"] += 1
                    continue
                if pg_h > 0 and core_y2 < pg_h and cy >= core_y2:
                    stats["core_dropped"] += 1
                    continue
            # Filter tiny unverified detector specks (<12px side).
            if not has_bubble_evidence(obj) and ((x2 - x1) < 12 or (y2 - y1) < 12):
                stats["speck_dropped"] += 1
                dropped_by_page.setdefault(pi, []).append(oid)
                continue
            rect = (x1, y1, x2, y2)
            dup_idx = next(
                (
                    i for i, k in enumerate(kept_on_page)
                    if overlap_share(
                        rect,
                        (k.region["x1"], k.region["y1"], k.region["x2"], k.region["y2"]),
                    ) >= 0.70
                ),
                None,
            )
            if obj.get("source_missing"):
                # Marked duplicate by a previous run's dedup. Never kept as
                # an item, but its verified-balloon flag must still donate
                # to the kept sibling exactly as it did in that run, or the
                # resumed item set (and checkpoint fingerprint) drifts.
                if dup_idx is not None and vb and not kept_on_page[dup_idx].verified_balloon:
                    kept_on_page[dup_idx].verified_balloon = True
                if dup_idx is not None and hint in ("bubble", "spiky"):
                    kept_on_page[dup_idx].container_hint = hint
                continue
            if dup_idx is not None:
                if vb and not kept_on_page[dup_idx].verified_balloon:
                    kept_on_page[dup_idx].verified_balloon = True
                if hint in ("bubble", "spiky"):
                    kept_on_page[dup_idx].container_hint = hint
                stats["iou_dropped"] += 1
                dropped_by_page.setdefault(pi, []).append(oid)
                continue
            item = WaterfallItem(
                seq=len(items) + 1,
                page_index=pi,
                obj_id=oid,
                region={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                sig=region_signature({"x1": x1, "y1": y1, "x2": x2, "y2": y2}),
                verified_balloon=vb,
                container_hint=hint,
                ocr_text=str(obj.get("ocr_text") or "").strip(),
                char_budget=compute_layout_char_budget(
                    {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    bubble_mask=obj.get("bubble_mask") if isinstance(obj.get("bubble_mask"), dict) else None,
                    source_cap_px=obj.get("source_cap_px"),
                    container_hint=hint,
                ),
            )
            kept_on_page.append(item)
            items.append(item)

    stats["kept"] = len(items)
    return items, dropped_by_page, stats


_L5_SUBSTANTIVE_REASON_RE = re.compile(
    r"(?:pronoun|address(?:ing)?|register|gender|speaker|listener|impersonal|system|ui|glossary|term|typo|spelling|"
    r"calque|leak|untranslated|mistranslat\w*|meaning|src|source|xưng hô|đại từ|vô nhân xưng|hệ thống|thuật ngữ|"
    r"chính tả|dịch sót|dịch sai|sai nghĩa|tiếng anh|gọi|tự xưng|nam|nữ)",
    re.I,
)
_DIGIT_TOKEN_RE = re.compile(r"\d+(?:[.,:/-]\d+)*")
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _is_all_caps_alpha(text: str) -> bool:
    cased = [ch for ch in text if ch.isalpha() and ch.lower() != ch.upper()]
    return len(cased) >= 4 and all(ch == ch.upper() for ch in cased)


class WaterfallSessionClient:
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
        max_tokens: int = 33000,
        reasoning_max_tokens: int | None = None,
        read_timeout_s: int = PROXY_SAFE_READ_TIMEOUT_S,
        stage_tag: str = "translate",
        retries: int = 2,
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
    ) -> tuple[dict[str, Any], str, dict[str, Any], float | None]:
        provider = route.provider if route is not None else self.provider
        model = route.model if route is not None else self.model
        url = str(provider.chat_url or "")
        if not url:
            raise ValueError("Provider does not have chat completions")
        if not provider.builtin:
            validate_url(url)

        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        # Only request json_object when not using few-shot reasoning_content on strict gateways,
        # or always safe on OpenAI-compatible gateways.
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
            if isinstance(first, dict) and first.get("finish_reason") == "length":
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
        payload = {
            "model": model,
            "store": False,
            "input": inputs,
            "response_format": {"type": "text", "mime_type": "application/json"},
            "generation_config": {"thinking_level": "low", "max_output_tokens": max_tokens},
        }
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
            return parse_json_object(answer), answer, usage, None
        finally:
            if response is not None and hasattr(response, "close"):
                response.close()

    @staticmethod
    def _extract_cache_counts(usage: dict[str, Any]) -> tuple[int, int]:
        return extract_cache_counts(usage)

