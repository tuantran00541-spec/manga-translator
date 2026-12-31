"""Compatibility facade re-exporting unified translation types and LLMTransport.

The legacy L1-L5 WaterfallSessionClient.run_chapter engine was retired; all live
translation flows run through ``app.translation.reader_first.ReaderFirstClient``
composing ``LLMTransport`` (``app.translation.session_cache``) and canonical
types (``app.translation.types``).
"""
from __future__ import annotations

from app.ai_mode.checkpoint import is_state_fresh, state_fingerprint
from app.translation.lane_routing import (
    circuit_wait_budget_s,
    dead_probe_threshold,
    probe_interval_s,
)
from app.translation.session_cache import (
    PROXY_SAFE_DIRECTOR_TIMEOUT_S,
    PROXY_SAFE_READ_TIMEOUT_S,
    LLMTransport,
    StageCacheMonitor,
    WaterfallSessionClient,
    _REJECTED_NONE_EFFORT_MODELS,
    checkpoint_discard_reason,
    compute_base_content_fingerprint,
    compute_content_fingerprint,
    compute_waterfall_fingerprint,
    post_single_completion,
    route_content_fingerprint,
    setting_drift_acceptable,
)
from app.translation.token_budget import BillableResponseError, ContextOverflow, OutputTruncated
from app.translation.types import (
    KIND_TO_TYPOGRAPHY_ROLE,
    VALID_L1_KINDS,
    WATERFALL_CHECKPOINT_VERSION,
    WATERFALL_PROMPT_VERSION,
    WaterfallItem,
    WaterfallResult,
    _PLACEHOLDER_TRANSLATIONS,
    _is_all_caps_alpha,
    compute_layout_char_budget,
    dedup_chapter_items,
    effective_char_budget,
    is_placeholder_translation,
    is_verbatim_non_translatable,
    normalize_speaker_pair,
    overlap_share,
    page_image_digest,
    region_signature,
)

__all__ = [
    "BillableResponseError",
    "ContextOverflow",
    "KIND_TO_TYPOGRAPHY_ROLE",
    "LLMTransport",
    "OutputTruncated",
    "PROXY_SAFE_DIRECTOR_TIMEOUT_S",
    "PROXY_SAFE_READ_TIMEOUT_S",
    "StageCacheMonitor",
    "VALID_L1_KINDS",
    "WATERFALL_CHECKPOINT_VERSION",
    "WATERFALL_PROMPT_VERSION",
    "WaterfallItem",
    "WaterfallResult",
    "WaterfallSessionClient",
    "checkpoint_discard_reason",
    "circuit_wait_budget_s",
    "compute_base_content_fingerprint",
    "compute_content_fingerprint",
    "compute_layout_char_budget",
    "compute_waterfall_fingerprint",
    "dead_probe_threshold",
    "dedup_chapter_items",
    "effective_char_budget",
    "is_placeholder_translation",
    "is_state_fresh",
    "is_verbatim_non_translatable",
    "normalize_speaker_pair",
    "overlap_share",
    "page_image_digest",
    "post_single_completion",
    "probe_interval_s",
    "region_signature",
    "route_content_fingerprint",
    "setting_drift_acceptable",
    "state_fingerprint",
]
