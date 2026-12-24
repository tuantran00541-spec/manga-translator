"""Native Rust inpaint CPU kernels (via `ctd_rs`) with Python fallback.

Kill switch: ``MANGA_INPAINT_RS=0`` disables the native lane cleanly for
A/B parity tests and benchmarks.
"""
from __future__ import annotations

import os

import numpy as np

INPAINT_RS_ENV = "MANGA_INPAINT_RS"

try:
    import ctd_rs as _rs  # type: ignore[import-not-found]
    HAVE_RS = hasattr(_rs, "screentone_low_chroma_spread")
except Exception:  # pragma: no cover - optional native accelerator
    _rs = None
    HAVE_RS = False


def use_rs() -> bool:
    if not HAVE_RS:
        return False
    val = os.environ.get(INPAINT_RS_ENV, "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


def screentone_low_chroma_spread_rs(
    crop: np.ndarray,
    mask: np.ndarray,
    max_spread: int = 28,
) -> tuple[bool, bool] | None:
    if not use_rs():
        return None
    bgr_c = np.ascontiguousarray(crop, dtype=np.uint8)
    mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
    return _rs.screentone_low_chroma_spread(bgr_c, mask_u8, int(max_spread))


def screentone_score_lattice_shifts_rs(
    gray_f: np.ndarray,
    context: np.ndarray,
    raw_shifts: list[tuple[int, int]],
    ncc_min: float,
) -> list[tuple[float, tuple[int, int]]] | None:
    if not use_rs():
        return None
    h, w = gray_f.shape[:2]
    g_c = np.ascontiguousarray(gray_f, dtype=np.float32)
    c_u8 = np.ascontiguousarray(context, dtype=np.uint8)
    scored = _rs.screentone_score_lattice_shifts(
        g_c, c_u8, int(h), int(w), [(int(dx), int(dy)) for dx, dy in raw_shifts], float(ncc_min)
    )
    return [(float(s), (int(dx), int(dy))) for s, dx, dy in scored]


def cleanup_retained_stats_rs(
    before: np.ndarray,
    after: np.ndarray,
    fg: np.ndarray,
) -> tuple[int, int, float] | None:
    if not use_rs():
        return None
    b_c = np.ascontiguousarray(before, dtype=np.uint8)
    a_c = np.ascontiguousarray(after, dtype=np.uint8)
    f_u8 = np.ascontiguousarray(fg, dtype=np.uint8)
    ink_cnt, ret_cnt, mean_diff = _rs.cleanup_retained_stats(b_c, a_c, f_u8)
    return int(ink_cnt), int(ret_cnt), float(mean_diff)


def cleanup_residual_mask_rs(
    before: np.ndarray,
    after: np.ndarray,
    fg_raw: np.ndarray,
    fg_clean: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    if not use_rs():
        return None
    h, w = fg_raw.shape[:2]
    b_c = np.ascontiguousarray(before, dtype=np.uint8)
    a_c = np.ascontiguousarray(after, dtype=np.uint8)
    fr_u8 = np.ascontiguousarray(fg_raw, dtype=np.uint8)
    fc_u8 = np.ascontiguousarray(fg_clean, dtype=np.uint8)
    raw_bytes, cnt = _rs.cleanup_residual_mask(b_c, a_c, fr_u8, fc_u8, int(h), int(w))
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(h, w).astype(bool)
    return arr, int(cnt)


def smart_fill_surface_native(
    crop: np.ndarray,
    local_mask: np.ndarray,
    ring: np.ndarray,
    fill_color: np.ndarray,
    seed_tol: float,
    residual_max: float,
    min_range: float,
    min_ring_px: int,
) -> tuple[int, np.ndarray | None]:
    """Returns (status, surface_u8_or_None). status: 0=ok, 1=rejected, 2=fallback_python."""
    if not use_rs():
        return 2, None
    h, w = crop.shape[:2]
    c_u8 = np.ascontiguousarray(crop, dtype=np.uint8)
    m_u8 = np.ascontiguousarray(local_mask, dtype=np.uint8)
    r_u8 = np.ascontiguousarray(ring, dtype=np.uint8)
    status, raw = _rs.smart_fill_surface_rs(
        c_u8,
        m_u8,
        r_u8,
        float(fill_color[0]),
        float(fill_color[1]),
        float(fill_color[2]),
        int(h),
        int(w),
        float(seed_tol),
        float(residual_max),
        float(min_range),
        int(min_ring_px),
    )
    if status == 0:
        return 0, np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).copy()
    return int(status), None


def smart_fill_gradient_native(
    crop: np.ndarray,
    local_mask: np.ndarray,
    ring: np.ndarray,
    residual_max: float,
    min_range: float,
) -> tuple[int, np.ndarray | None]:
    """Returns (status, surface_u8_or_None). status: 0=ok, 1=rejected, 2=fallback_python."""
    if not use_rs():
        return 2, None
    h, w = crop.shape[:2]
    c_u8 = np.ascontiguousarray(crop, dtype=np.uint8)
    m_u8 = np.ascontiguousarray(local_mask, dtype=np.uint8)
    r_u8 = np.ascontiguousarray(ring, dtype=np.uint8)
    status, raw = _rs.smart_fill_gradient_rs(
        c_u8,
        m_u8,
        r_u8,
        int(h),
        int(w),
        float(residual_max),
        float(min_range),
    )
    if status == 0:
        return 0, np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).copy()
    return int(status), None


def slicer_row_std_and_transitions_rs(
    gray: np.ndarray,
    threshold: int = 28,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not use_rs() or not hasattr(_rs, "slicer_row_std_and_transitions"):
        return None
    h, w = gray.shape[:2]
    g_u8 = np.ascontiguousarray(gray, dtype=np.uint8)
    s_bytes, t_bytes = _rs.slicer_row_std_and_transitions(g_u8, int(h), int(w), int(threshold))
    stds = np.frombuffer(s_bytes, dtype=np.float32).copy()
    trans = np.frombuffer(t_bytes, dtype=np.float32).copy()
    return stds, trans
