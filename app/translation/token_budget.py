"""Conservative output limits and cache-friendly request layout.

Output limits are not billed token counts. Both experiments are opt-in until
a real-image A/B benchmark proves recall, quality and total cost parity.
"""
from __future__ import annotations

import math
import os
import unicodedata


def adaptive_enabled() -> bool:
    return os.getenv("MANGA_TRANSLATION_ADAPTIVE_BUDGET", "").strip().lower() in {"1", "true", "yes"}


def context_retrieval_enabled() -> bool:
    return os.getenv("MANGA_TRANSLATION_CONTEXT_RETRIEVAL", "").strip().lower() in {"1", "true", "yes"}


def stable_prefix_enabled() -> bool:
    return os.getenv("MANGA_TRANSLATION_STABLE_PREFIX", "").strip().lower() in {"1", "true", "yes"}


def _source_units(text: str) -> int:
    # Conservative heuristic, not a provider tokenizer. CJK and accented
    # letters can require more than one token per character.
    return sum(3 if unicodedata.east_asian_width(ch) in {"W", "F"} else 2 if ord(ch) > 127 else 1
               for ch in text)


def output_budget(objects: list[dict], *, legacy_limit: int, vision: bool,
                  images: int = 0, reasoning: bool = True) -> int:
    """Never lower an explicit small cap; retain legacy capacity on weak OCR."""
    if not adaptive_enabled() or not objects or legacy_limit <= 0:
        return legacy_limit
    if vision and (images != 1 or len(objects) > 12):
        return legacy_limit
    units = 0
    for obj in objects:
        if not isinstance(obj, dict):
            return legacy_limit
        text = str(obj.get("source_text") or obj.get("source") or obj.get("text") or "")
        if not any(ch.isalpha() for ch in text):
            return legacy_limit
        units += _source_units(text)
        if vision and obj.get("verified_balloon"):
            # OCR might be just one fragment of a merged lettering block.
            return legacy_limit
    per_item = 128 if vision else 72
    overhead = 1800 if vision else 384
    reserve = 2048 if reasoning else 512
    # Source echo, target translation, JSON, character/address and missed-box
    # metadata. Never use renderer max_chars as a hard output limit.
    estimate = overhead + reserve + per_item * len(objects) + units * (4 if vision else 3)
    floor = 4096 if vision else 2048
    rounded = int(math.ceil(max(floor, estimate) / 512)) * 512
    return min(legacy_limit, rounded)


class BillableResponseError(RuntimeError):
    """Failed provider response with known usage (cost may be unknown)."""
    def __init__(self, message: str, usage: dict, cost: float | None):
        super().__init__(message)
        self.usage = usage
        self.cost = cost


class OutputTruncated(BillableResponseError):
    """Explicit provider length termination."""


class ContextOverflow(BillableResponseError):
    """Explicit provider context-window rejection."""
