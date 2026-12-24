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


def _as_u8_mask(mask: np.ndarray) -> np.ndarray | None:
    if mask.ndim != 2:
        return None
    if mask.dtype == np.bool_:
        if mask.flags.c_contiguous:
            return mask.view(np.uint8)
        return np.ascontiguousarray(mask).view(np.uint8)
    if mask.dtype == np.uint8:
        return mask if mask.flags.c_contiguous else np.ascontiguousarray(mask)
    return None


def _as_u8_bgr(img: np.ndarray) -> np.ndarray | None:
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        return None
    return img if img.flags.c_contiguous else np.ascontiguousarray(img)


def screentone_low_chroma_spread_rs(
    crop: np.ndarray,
    mask: np.ndarray,
    max_spread: int = 28,
) -> tuple[bool, bool] | None:
    if not use_rs() or not (0 <= int(max_spread) <= 255):
        return None
    bgr_c = _as_u8_bgr(crop)
    mask_u8 = _as_u8_mask(mask)
    if bgr_c is None or mask_u8 is None or bgr_c.shape[:2] != mask_u8.shape:
        return None
    try:
        return _rs.screentone_low_chroma_spread(bgr_c, mask_u8, int(max_spread))
    except Exception:
        return None


def screentone_score_lattice_shifts_rs(
    gray_f: np.ndarray,
    context: np.ndarray,
    raw_shifts: list[tuple[int, int]],
    ncc_min: float,
) -> list[tuple[float, tuple[int, int]]] | None:
    if not use_rs() or gray_f.ndim != 2 or gray_f.dtype != np.float32:
        return None
    c_u8 = _as_u8_mask(context)
    if c_u8 is None or gray_f.shape != c_u8.shape:
        return None
    h, w = gray_f.shape
    g_c = gray_f if gray_f.flags.c_contiguous else np.ascontiguousarray(gray_f)
    try:
        scored = _rs.screentone_score_lattice_shifts(
            g_c, c_u8, int(h), int(w), [(int(dx), int(dy)) for dx, dy in raw_shifts], float(ncc_min)
        )
        return [(float(s), (int(dx), int(dy))) for s, dx, dy in scored]
    except Exception:
        return None


def cleanup_retained_stats_rs(
    before: np.ndarray,
    after: np.ndarray,
    fg: np.ndarray,
) -> tuple[int, int, float] | None:
    if not use_rs():
        return None
    b_c = _as_u8_bgr(before)
    a_c = _as_u8_bgr(after)
    f_u8 = _as_u8_mask(fg)
    if b_c is None or a_c is None or f_u8 is None:
        return None
    if b_c.shape != a_c.shape or b_c.shape[:2] != f_u8.shape:
        return None
    try:
        ink_cnt, ret_cnt, mean_diff = _rs.cleanup_retained_stats(b_c, a_c, f_u8)
        return int(ink_cnt), int(ret_cnt), float(mean_diff)
    except Exception:
        return None


def cleanup_residual_mask_rs(
    before: np.ndarray,
    after: np.ndarray,
    fg_raw: np.ndarray,
    fg_clean: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    if not use_rs():
        return None
    b_c = _as_u8_bgr(before)
    a_c = _as_u8_bgr(after)
    fr_u8 = _as_u8_mask(fg_raw)
    fc_u8 = _as_u8_mask(fg_clean)
    if b_c is None or a_c is None or fr_u8 is None or fc_u8 is None:
        return None
    if b_c.shape != a_c.shape or fr_u8.shape != fc_u8.shape or b_c.shape[:2] != fr_u8.shape:
        return None
    h, w = fr_u8.shape
    try:
        raw_bytes, cnt = _rs.cleanup_residual_mask(b_c, a_c, fr_u8, fc_u8, int(h), int(w))
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(h, w).astype(bool)
        return arr, int(cnt)
    except Exception:
        return None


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
    c_u8 = _as_u8_bgr(crop)
    m_u8 = _as_u8_mask(local_mask)
    r_u8 = _as_u8_mask(ring)
    if c_u8 is None or m_u8 is None or r_u8 is None:
        return 2, None
    if c_u8.shape[:2] != m_u8.shape or m_u8.shape != r_u8.shape or len(fill_color) < 3:
        return 2, None
    h, w = c_u8.shape[:2]
    try:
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
    except Exception:
        return 2, None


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
    c_u8 = _as_u8_bgr(crop)
    m_u8 = _as_u8_mask(local_mask)
    r_u8 = _as_u8_mask(ring)
    if c_u8 is None or m_u8 is None or r_u8 is None:
        return 2, None
    if c_u8.shape[:2] != m_u8.shape or m_u8.shape != r_u8.shape:
        return 2, None
    h, w = c_u8.shape[:2]
    try:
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
    except Exception:
        return 2, None


def slicer_row_std_and_transitions_rs(
    gray: np.ndarray,
    threshold: int = 28,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not use_rs() or not hasattr(_rs, "slicer_row_std_and_transitions"):
        return None
    if gray.ndim != 2 or gray.dtype != np.uint8:
        return None
    thr = int(threshold)
    if not (0 <= thr <= 255):
        return None
    h, w = gray.shape
    g_u8 = gray if gray.flags.c_contiguous else np.ascontiguousarray(gray)
    try:
        s_bytes, t_bytes = _rs.slicer_row_std_and_transitions(g_u8, int(h), int(w), thr)
        stds = np.frombuffer(s_bytes, dtype=np.float32).copy()
        trans = np.frombuffer(t_bytes, dtype=np.float32).copy()
        return stds, trans
    except Exception:
        return None
