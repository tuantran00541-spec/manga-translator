"""Zero-Font spline resampling and default stroke style parameters."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.render import zero_font_native as _zfn


def _catmull_rom(pts: list[tuple[float, float]], samples_per_seg: int = 8) -> np.ndarray:
    rs_out = _zfn.catmull_rom_rs(pts, samples_per_seg)
    if rs_out is not None:
        return rs_out
    arr = np.array(pts, dtype=np.float32)
    if len(arr) < 3:
        return arr
    ext = np.vstack([2 * arr[0] - arr[1], arr, 2 * arr[-1] - arr[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(arr[-1])
    return np.array(out, dtype=np.float32)


def _resample_linear(pts: list[tuple[float, float]], step: float = 0.05) -> np.ndarray:
    rs_out = _zfn.resample_linear_rs(pts, step)
    if rs_out is not None:
        return rs_out
    if len(pts) < 2:
        return np.array(pts, dtype=np.float32)
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return np.array(out, dtype=np.float32)


_SERIF_FEET: dict[str, list[tuple[float, float]]] = {
    "A": [(0.06, 1.0), (0.94, 1.0)],
    "E": [(0.16, 0.0), (0.16, 1.0)],
    "F": [(0.16, 0.0), (0.16, 1.0)],
    "H": [(0.16, 0.0), (0.16, 1.0), (0.84, 0.0), (0.84, 1.0)],
    "I": [(0.50, 0.0), (0.50, 1.0)],
    "K": [(0.16, 0.0), (0.16, 1.0), (0.86, 1.0)],
    "L": [(0.18, 0.0), (0.18, 1.0)],
    "M": [(0.08, 1.0), (0.92, 1.0)],
    "N": [(0.16, 1.0), (0.84, 0.0)],
    "P": [(0.16, 0.0), (0.16, 1.0)],
    "R": [(0.16, 0.0), (0.16, 1.0), (0.86, 1.0)],
    "T": [(0.50, 1.0)],
    "Y": [(0.50, 1.0)],
}


# ---------------------------------------------------------------------------
# 4. 12-Axis MetaFont Style DNA & Source Extractor
# ---------------------------------------------------------------------------
def _default_style() -> dict[str, Any]:
    return {
        "aspect": 0.64,
        "thickness": 0.068,
        "variation": 2.0,
        "slant": 0.0,
        "nib_contrast": 1.0,
        "nib_angle": 0.0,
        "taper": 0.0,
        "superellipse": 0.0,
        "terminal": "round",  # "round" | "flat" | "serif"
        "x_height": 0.66,     # lowercase x-height ratio [0.56..0.76]
        "jitter": 0.0,
        "c_top": [18.0, 18.0, 18.0],
        "c_bot": [18.0, 18.0, 18.0],
        "outline_color": None,
        "shadow": False,
        "shadow_vertical": False,
    }



