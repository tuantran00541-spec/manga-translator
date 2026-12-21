"""Native CTD/blob/PNG kernels (Rust `ctd_rs`) with Python fallback.

The Rust crate in ``rust/ctd-rs`` ports the hot loops around the CTD letter
mask (``app.detector.ctd_mask``), the shared BGR->RGB NCHW blob pack used by
every ONNX session, and PNG encoding (``app.image_io``). Python stays the
source of truth: every helper here returns ``None`` when the native module
is absent, disabled, handed an input it cannot prove equivalent, or raises,
and the caller then runs the original Python implementation.

Kill switches (same style as ``MANGA_HARVEST_RS``):
``MANGA_CTD_RS=0`` turns every native kernel off;
``MANGA_CTD_RS_POST=0`` turns only the fused ``ctd_post`` chain off while
the bit-exact kernels (blob, merge, distance, PNG) stay on.

Parity (2026-12-21, recorded Witch Hat ch.1 inputs, 14 post cases):
``distance_min_into`` and ``merge_coarse_prob_into`` are bit-identical to
the numpy originals, ``blob_pack_into`` is bit-exact, ``png_encode``
(Fast compression, adaptive filter) decodes pixel-exact, and the fused
``ctd_post`` matches the Python chain's seed exactly (IoU 1.0) with grown
IoU 0.9577-0.9901 at 2.31x total speed. See
``~/workspace/shape-a-20261221/parity/``.
"""
from __future__ import annotations

import os
import threading

import numpy as np

CTD_RS_ENV = "MANGA_CTD_RS"
CTD_RS_POST_ENV = "MANGA_CTD_RS_POST"

# Fused ctd_post default. The e2e gate verdicts this: if the gate fails,
# the coordinator flips this one constant to False and the pipeline keeps
# the bit-exact kernels while letter_mask returns to the Python chain.
# An explicit MANGA_CTD_RS_POST env value overrides the default either way.
POST_DEFAULT_ON = True

try:
    import ctd_rs as _rs

    HAVE_RS = True
except Exception:  # native wheel not installed: Python path everywhere
    _rs = None
    HAVE_RS = False

_OFF = {"0", "false", "no", "off"}

_local = threading.local()


def enabled() -> bool:
    """Native lane on by default when importable; MANGA_CTD_RS=0 kills it."""
    if not HAVE_RS:
        return False
    return str(os.environ.get(CTD_RS_ENV, "1")).strip().lower() not in _OFF


def post_enabled() -> bool:
    """Fused ctd_post on unless killed; MANGA_CTD_RS_POST overrides the default."""
    if not enabled():
        return False
    raw = os.environ.get(CTD_RS_POST_ENV)
    if raw is None:
        return POST_DEFAULT_ON
    return str(raw).strip().lower() not in _OFF


def _session():
    sess = getattr(_local, "session", None)
    if sess is None:
        sess = _rs.CtdPostSession()
        _local.session = sess
    return sess


def blob_pack(bgr: np.ndarray) -> np.ndarray | None:
    """Native BGR HWC u8 -> (1, 3, h, w) f32 RGB/255 blob (bit-exact), or None."""
    if not enabled():
        return None
    try:
        img = np.asarray(bgr)
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            return None
        h, w = int(img.shape[0]), int(img.shape[1])
        if h <= 0 or w <= 0:
            return None
        out = np.zeros(3 * h * w, dtype=np.float32)
        if _rs.blob_pack_into(np.ascontiguousarray(img), out, h, w) != 0:
            return None
        return out.reshape(1, 3, h, w)
    except Exception:
        return None


def merge_coarse(sharp: np.ndarray, coarse: np.ndarray, threshold: float,
                 min_coarse: float) -> np.ndarray | None:
    """Native _merge_coarse_prob (bit-identical), or None to fall back."""
    if not enabled():
        return None
    try:
        s = np.asarray(sharp)
        c = np.asarray(coarse)
        if s.dtype != np.float32 or c.dtype != np.float32 or s.shape != c.shape:
            return None
        out = np.zeros(s.shape, dtype=np.float32)
        rc = _rs.merge_coarse_prob_into(
            np.ascontiguousarray(s), np.ascontiguousarray(c), out,
            float(threshold), float(min_coarse))
        return out if rc == 0 else None
    except Exception:
        return None


def distance(a: np.ndarray, centers: np.ndarray) -> np.ndarray | None:
    """Native _distance (bit-identical): sqrt(min squared LAB distance), or None.

    ``a`` is (..., 3) float32; the result has shape ``a.shape[:-1]``.
    """
    if not enabled():
        return None
    try:
        arr = np.asarray(a)
        cen = np.asarray(centers)
        if arr.dtype != np.float32 or cen.dtype != np.float32:
            return None
        if arr.ndim < 1 or arr.shape[-1] != 3 or cen.ndim != 2 or cen.shape[1] != 3:
            return None
        if cen.shape[0] < 1:
            return None
        flat = np.ascontiguousarray(arr.reshape(-1, 3))
        out = np.zeros(flat.shape[0], dtype=np.float32)
        if _rs.distance_min_into(flat, np.ascontiguousarray(cen), out) != 0:
            return None
        return out.reshape(arr.shape[:-1])
    except Exception:
        return None


def png_bytes(img: np.ndarray) -> bytes | None:
    """Native PNG encode (Fast + adaptive; decodes pixel-exact), or None.

    Accepts 2D gray u8 and HxWx3 BGR u8 only; anything else falls back.
    """
    if not enabled():
        return None
    try:
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            return None
        if arr.ndim == 2:
            channels = 1
        elif arr.ndim == 3 and arr.shape[2] == 3:
            channels = 3
        else:
            return None
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h <= 0 or w <= 0:
            return None
        return _rs.png_encode(np.ascontiguousarray(arr), h, w, channels)
    except Exception:
        return None


def post(image: np.ndarray, rect: tuple[int, int, int, int], prob: np.ndarray, *,
         threshold: float, ring: int, reach_k: float, outline: float,
         edge: float, chain: float, fringe_k: float, fringe_near: float,
         fringe_fade: float, fringe_tol: float, fringe_flat_share: float,
         fringe_ink_share: float) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Fused native letter_mask post chain: (grown, seed, size), or None.

    ``image`` is the full page (BGR u8), ``rect`` the padded crop box in
    page coordinates, ``prob`` the (crop_h, crop_w) f32 CTD probability.
    Seed matches the Python chain exactly; grown is tolerance parity.
    """
    if not post_enabled():
        return None
    try:
        img = np.asarray(image)
        p = np.asarray(prob)
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            return None
        if p.dtype != np.float32 or p.ndim != 2:
            return None
        page_h, page_w = int(img.shape[0]), int(img.shape[1])
        bx1, by1, bx2, by2 = (int(v) for v in rect)
        if not (0 <= bx1 < bx2 <= page_w and 0 <= by1 < by2 <= page_h):
            return None
        hh, ww = by2 - by1, bx2 - bx1
        if p.shape != (hh, ww):
            return None
        gb, sb, size = _session().post(
            np.ascontiguousarray(img), page_w, page_h, bx1, by1, bx2, by2,
            np.ascontiguousarray(p),
            float(threshold), int(ring), float(reach_k), float(outline),
            float(edge), float(chain), float(fringe_k), float(fringe_near),
            float(fringe_fade), float(fringe_tol), float(fringe_flat_share),
            float(fringe_ink_share))
        if len(gb) != hh * ww or len(sb) != hh * ww:
            return None
        grown = np.frombuffer(gb, dtype=np.uint8).reshape(hh, ww).astype(bool)
        seed = np.frombuffer(sb, dtype=np.uint8).reshape(hh, ww).astype(bool)
        return grown, seed, int(size)
    except Exception:
        _local.session = None  # drop a possibly poisoned session; recreate next call
        return None
