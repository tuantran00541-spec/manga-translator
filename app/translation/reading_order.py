"""Deterministic Z order for text regions, not glyphs within regions.

Anchor rows to their first centre so a chain of staggered boxes cannot
pull a whole column into one row. Ordering never drops or merges regions.
"""
from __future__ import annotations

import math


def _rect(item):
    if not isinstance(item, dict):
        return None
    mask = item.get("bubble_mask")
    source = item.get("source_region")
    if not source and item.get("verified_balloon") and isinstance(mask, dict) and mask.get("kind") == "bubble":
        source = item.get("letter_bounds")
    raw = source or item.get("region") or item.get("bbox_xyxy")
    if isinstance(raw, dict):
        raw = [raw.get(k) for k in ("x1", "y1", "x2", "y2")]
    try:
        x1, y1, x2, y2 = (float(value) for value in raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _order_rows(items: list[dict], *, right_to_left: bool) -> list[dict]:
    valid, unplaced = [], []
    for index, item in enumerate(items):
        rect = _rect(item)
        if rect is None:
            unplaced.append(item)
            continue
        x1, y1, x2, y2 = rect
        valid.append((index, item, x1, y1, x2, y2, (y1 + y2) / 2))
    if right_to_left:
        valid.sort(key=lambda x: (x[6], -x[4], x[3], x[0]))
    else:
        valid.sort(key=lambda x: (x[6], x[2], x[3], x[0]))
    rows = []
    for entry in valid:
        if rows:
            anchor = rows[-1][0]
            height = min(entry[5] - entry[3], anchor[5] - anchor[3])
            overlap = min(entry[5], anchor[5]) - max(entry[3], anchor[3])
            if overlap >= height * 0.5 and entry[6] - anchor[6] <= height * 0.5:
                rows[-1].append(entry)
                continue
        rows.append([entry])
    if right_to_left:
        return [
            entry[1] for row in rows
            for entry in sorted(row, key=lambda x: (-x[4], x[6], x[3], x[0]))
        ] + unplaced
    return [
        entry[1] for row in rows
        for entry in sorted(row, key=lambda x: (x[2], x[6], x[3], x[0]))
    ] + unplaced


def z_order(items: list[dict]) -> list[dict]:
    """Top-to-bottom rows, left-to-right inside each row.

    Prefer source lettering geometry to expanded renderer geometry.
    Keep malformed/unplaced regions last instead of discarding them.
    """
    return _order_rows(items, right_to_left=False)


def rtl_z_order(items: list[dict]) -> list[dict]:
    """Manga reading order: top-to-bottom rows, right-to-left inside each row."""
    return _order_rows(items, right_to_left=True)


def ordered_translation_items(
    items: list[dict],
    *,
    reading_order: str | None = None,
) -> list[dict]:
    """Preserve router ranks through filtering and retry splitting.

    Defaults to Manhwa ``ltr_ttb`` (``z_order``) when no format overrides it.
    """
    ranks = [item.get("_reading_rank") if isinstance(item, dict) else None for item in items]
    if all(type(rank) is int and rank >= 0 for rank in ranks) and len(set(ranks)) == len(ranks):
        return sorted(items, key=lambda item: item["_reading_rank"])
    if reading_order == "rtl_ttb":
        return rtl_z_order(items)
    return z_order(items)
