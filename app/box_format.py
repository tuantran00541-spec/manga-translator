from __future__ import annotations

import math
import re

BOX_RULE = ('Each box names its corners, normalised to 0-1000 on the image: "x1","y1" top-left and "x2","y2" '
            "bottom-right, x across the width and y down the height. ")
BOX_KEYS = ("x1", "y1", "x2", "y2")

_BOX_SPLIT = re.compile(r"[\s,;]+")


def _corner_values(raw) -> list | None:
    """Extract [x1, y1, x2, y2] from every shape models actually emit.

    Canonical: {"x1": .., "y1": .., "x2": .., "y2": ..}. Also accepted, because
    live runs showed models reporting missed text this way and the old parser
    silently dropped it: {"box": [x1, y1, x2, y2]}, {"box": "x1,y1,x2,y2"},
    and a bare [x1, y1, x2, y2] list / "x1,y1,x2,y2" string as the entry itself.
    """
    if isinstance(raw, dict):
        if all(key in raw for key in BOX_KEYS):
            return [raw[key] for key in BOX_KEYS]
        if "box" in raw:
            return _corner_values(raw["box"])
        return None
    if isinstance(raw, (list, tuple)):
        return list(raw) if len(raw) == 4 else None
    if isinstance(raw, str):
        parts = [p for p in _BOX_SPLIT.split(raw.strip().strip("[]()")) if p]
        return parts if len(parts) == 4 else None
    return None


def scaled_box(raw, width: int, height: int) -> tuple[float, float, float, float] | None:
    values = _corner_values(raw)
    if values is None:
        return None
    # bool is an int subclass: float(True) == 1.0 would invent a corner.
    if any(isinstance(v, bool) for v in values):
        return None
    try:
        corners = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in corners):
        return None
    x1, y1, x2, y2 = (max(0.0, min(1000.0, v)) for v in corners)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000
