"""Single source of truth for "this text lives in a speech bubble".

Before this module every stage re-derived bubble-ness differently:
some checked ``verified_balloon`` only, some ``container`` in
(bubble, spiky), some ``container_hint == "bubble"`` (missing spiky),
and none counted a stored ``bubble_mask`` outline. An object whose
only evidence was its outline (kind="bubble" with row spans) was
therefore dialogue in one stage and preservable art / skippable ink
in the next. All gates must go through here.
"""
from __future__ import annotations

BUBBLE_CONTAINERS = ("bubble", "spiky")
SOURCE_STROKE_COV_MIN = 0.02


def bubble_mask_evidence(mask) -> bool:
    """True for a real bubble outline: kind="bubble" with non-empty row spans.

    A rect mask, an empty-rows bubble, or a malformed value is not
    evidence — those are fallbacks written when no outline was found.
    """
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return False
    rows = mask.get("rows")
    if not isinstance(rows, (list, tuple)) or not rows:
        return False
    return any(
        isinstance(row, (list, tuple)) and any(
            isinstance(seg, (list, tuple)) and len(seg) >= 2
            and isinstance(seg[0], (int, float)) and isinstance(seg[1], (int, float))
            and seg[1] > seg[0]
            for seg in row
        )
        for row in rows
    )


def has_bubble_evidence(obj=None, *, verified_balloon=None, container=None,
                        container_hint=None, bubble_mask=None) -> bool:
    """Bubble evidence from a manifest object dict and/or explicit fields."""
    if isinstance(obj, dict):
        if verified_balloon is None:
            verified_balloon = obj.get("verified_balloon")
        if container is None:
            container = obj.get("container")
        if bubble_mask is None:
            bubble_mask = obj.get("bubble_mask")
    if verified_balloon:
        return True
    for value in (container, container_hint):
        if str(value or "").strip().lower() in BUBBLE_CONTAINERS:
            return True
    return bubble_mask_evidence(bubble_mask)


def item_has_bubble_evidence(item) -> bool:
    """Bubble evidence for a WaterfallItem-like object (attributes, not dict)."""
    return has_bubble_evidence(
        verified_balloon=getattr(item, "verified_balloon", False),
        container_hint=getattr(item, "container_hint", ""),
        bubble_mask=getattr(item, "bubble_mask", None),
    )


def derive_container_hint(obj, default: str = "box") -> str:
    """Container hint carrying ALL bubble evidence downstream.

    ``container_hint`` is the only bubble signal a WaterfallItem keeps,
    so an outline-only bubble must surface here as "bubble" or every
    later gate (Pass 2 inclusion, OCR promotion, clean preservation)
    treats it as a plain box. An explicit bubble/spiky container is
    preserved verbatim; other explicit containers lose to outline
    evidence, since the outline is measured geometry.
    """
    container = str((obj or {}).get("container") or "").strip().lower()
    if container in BUBBLE_CONTAINERS:
        return container
    if has_bubble_evidence(obj):
        return "bubble"
    return container or default


def has_source_ink(obj, raw_text: str = "") -> bool:
    """Real source glyphs on the box, including the Pass-1 read itself.

    ``raw_text`` counts: a skip verdict on text Pass 1 actually read
    is ink that clean would erase, even when stroke/cap measurements
    and the (not yet written) ``source_read`` are all absent.
    """
    if str(raw_text or "").strip():
        return True
    if not isinstance(obj, dict):
        return False
    try:
        stroke_cov = float(obj.get("source_stroke_cov") or 0.0)
    except (TypeError, ValueError):
        stroke_cov = 0.0
    return bool(
        stroke_cov > SOURCE_STROKE_COV_MIN
        or obj.get("source_cap_px") is not None
        or str(obj.get("source_read") or "").strip()
    )
