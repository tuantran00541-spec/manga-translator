"""Native Zero-Font spline & AA stroke rasterizer (Rust `zerofont_rs`) with Python fallback.

Kill switch: ``MANGA_ZEROFONT_RS=0`` disables the native lane cleanly (used for
A/B benchmarks and parity tests).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

ZEROFONT_RS_ENV = "MANGA_ZEROFONT_RS"

try:
    import zerofont_rs as _rs  # type: ignore[import-not-found]
    HAVE_RS = True
except Exception:  # pragma: no cover - optional native accelerator
    _rs = None
    HAVE_RS = False


def use_rs() -> bool:
    if not HAVE_RS:
        return False
    val = os.environ.get(ZEROFONT_RS_ENV, "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


def catmull_rom_rs(pts: list[tuple[float, float]], samples_per_seg: int = 8) -> np.ndarray | None:
    if not use_rs():
        return None
    raw = _rs.catmull_rom(pts, int(samples_per_seg))
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def resample_linear_rs(pts: list[tuple[float, float]], step: float = 0.05) -> np.ndarray | None:
    if not use_rs():
        return None
    raw = _rs.resample_linear(pts, float(step))
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def rasterize_line_rs(
    h_px: int,
    w_px: int,
    ss: int,
    cap_h: float,
    dna: dict[str, Any],
    strokes: list[tuple[bytes, float, float, float, float, int]],
    extra_lines: list[tuple[float, float, float, float, float]],
    *,
    downsample: bool = True,
) -> np.ndarray | None:
    if not use_rs():
        return None
    raw = _rs.rasterize_line(
        int(h_px),
        int(w_px),
        int(ss),
        float(cap_h),
        float(dna.get("slant", 0.0)),
        float(dna.get("nib_contrast", 1.0)),
        float(dna.get("nib_angle", 0.0)),
        float(dna.get("taper", 0.0)),
        float(dna.get("superellipse", 0.0)),
        float(dna.get("x_height", 0.66)),
        str(dna.get("terminal", "round")) == "flat",
        strokes,
        extra_lines,
        bool(downsample),
    )
    out_h = h_px if (downsample and ss > 1) else h_px * max(1, ss)
    out_w = w_px if (downsample and ss > 1) else w_px * max(1, ss)
    return np.frombuffer(raw, dtype=np.uint8).reshape(out_h, out_w).copy()


def rasterize_line_tight_rs(
    h_px: int,
    w_px: int,
    ss: int,
    cap_h: float,
    dna: dict[str, Any],
    strokes: list[tuple[bytes, float, float, float, float, int]],
    extra_lines: list[tuple[float, float, float, float, float]],
    stroke_width: int = 0,
) -> tuple[np.ndarray, int, int, int, int] | None:
    if not use_rs() or not hasattr(_rs, "rasterize_line_tight"):
        return None
    raw, x0, y0, x1, y1 = _rs.rasterize_line_tight(
        int(h_px),
        int(w_px),
        int(ss),
        float(cap_h),
        float(dna.get("slant", 0.0)),
        float(dna.get("nib_contrast", 1.0)),
        float(dna.get("nib_angle", 0.0)),
        float(dna.get("taper", 0.0)),
        float(dna.get("superellipse", 0.0)),
        float(dna.get("x_height", 0.66)),
        str(dna.get("terminal", "round")) == "flat",
        strokes,
        extra_lines,
        max(0, int(stroke_width or 0)),
    )
    if x1 <= x0 or y1 <= y0 or not raw:
        return np.zeros((1, 1), dtype=np.uint8), 0, 0, 0, 0
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(y1 - y0, x1 - x0).copy()
    return arr, int(x0), int(y0), int(x1), int(y1)


def extract_typography_geometry_rs(
    gray_f32: np.ndarray,
    raw_ink: np.ndarray,
    bg_lum: float,
    dark_text: bool,
    is_sfx: bool,
    *,
    return_core_ink: bool = False,
) -> tuple[float, float, float, float, float, bool, np.ndarray | None] | None:
    if not use_rs() or not hasattr(_rs, "extract_typography_geometry"):
        return None
    if gray_f32.ndim != 2 or raw_ink.ndim != 2 or gray_f32.shape != raw_ink.shape:
        return None
    h, w = raw_ink.shape
    g_bytes = np.ascontiguousarray(gray_f32, dtype=np.float32).tobytes()
    ink_bytes = np.ascontiguousarray(raw_ink, dtype=np.uint8).tobytes()
    try:
        thickness, variation, slant, nib_contrast, aspect, is_serif, core_raw = _rs.extract_typography_geometry(
            g_bytes,
            ink_bytes,
            int(w),
            int(h),
            float(bg_lum),
            bool(dark_text),
            bool(is_sfx),
            bool(return_core_ink),
        )
    except Exception:
        return None
    core_arr = None
    if return_core_ink and core_raw:
        core_arr = np.frombuffer(core_raw, dtype=np.uint8).reshape(h, w).copy()
    return float(thickness), float(variation), float(slant), float(nib_contrast), float(aspect), bool(is_serif), core_arr
