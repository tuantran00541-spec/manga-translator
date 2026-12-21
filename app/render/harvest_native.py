"""Native harvest/render kernels (Rust `harvest_rs`) with Python fallback.

The Rust crate in ``rust/harvest-rs`` ports the hot loops of
``app.render.harvest_font``. Python stays the source of truth: every helper
here returns ``None`` when the native module is absent, disabled, or raises,
and the caller then runs the original Python implementation.

Kill switch: ``MANGA_HARVEST_RS=0`` (same style as ``MANGA_HARVEST_FONT``).
``_merged_strokes`` uses the sorted (deterministic) start order by default:
the 2026-12-21 visual gate found it equal-or-better than CPython set-order
pairing on the fidelity glyphs it changes (one glyph clearly repaired, none
visibly degraded), and it removes the CPython-version sensitivity of
set-order replication. ``MANGA_HARVEST_RS_SORTED=0`` restores set-order
replication, which is bit-identical to the Python original.

Parity (speed scan 2026-12-21, recorded Witch Hat ch.1 inputs): trace,
merged (set-order), ellipse and split-DP ports are bit-identical; the stamp
kernel is tolerance parity (cv2 LINE_AA template fit; radii > 64 fall back
to Python). See ``rust/harvest-rs/README.md``.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

HARVEST_RS_ENV = "MANGA_HARVEST_RS"
HARVEST_RS_SORTED_ENV = "MANGA_HARVEST_RS_SORTED"

try:
    import harvest_rs as _rs

    HAVE_RS = True
except Exception:  # native wheel not installed: Python path everywhere
    _rs = None
    HAVE_RS = False


def enabled() -> bool:
    """Native lane on by default when importable; MANGA_HARVEST_RS=0 kills it."""
    if not HAVE_RS:
        return False
    return str(os.environ.get(HARVEST_RS_ENV, "1")).strip().lower() not in {
        "0", "false", "no", "off"}


def merged_sorted() -> bool:
    """Sorted (deterministic) _merged_strokes starts; on unless switched off."""
    return str(os.environ.get(HARVEST_RS_SORTED_ENV, "1")).strip().lower() not in {
        "0", "false", "no", "off"}


def _as_u8(skel: np.ndarray) -> np.ndarray:
    sk = np.asarray(skel)
    if sk.dtype != np.uint8:
        sk = (sk > 0).astype(np.uint8)
    return np.ascontiguousarray(sk)


def _unpack_xy(fb: bytes, ob: bytes) -> list[np.ndarray]:
    flat = np.frombuffer(fb, dtype=np.float64)
    offs = np.frombuffer(ob, dtype=np.int64)
    return [flat[2 * offs[i]:2 * offs[i + 1]].reshape(-1, 2).copy()
            for i in range(len(offs) - 1)]


def trace_skeleton(skel: np.ndarray) -> list[np.ndarray] | None:
    """Native _trace_skeleton (bit-identical), or None to fall back."""
    if not enabled():
        return None
    try:
        sk = _as_u8(skel)
        fb, ob = _rs.trace_skeleton(sk, int(sk.shape[0]), int(sk.shape[1]))
        return _unpack_xy(fb, ob)
    except Exception:
        return None


def merged_strokes(skel: np.ndarray) -> list[np.ndarray] | None:
    """Native _merged_strokes (bit-identical in set-order mode), or None."""
    if not enabled():
        return None
    try:
        sk = _as_u8(skel)
        fb, ob = _rs.merged_strokes(sk, int(sk.shape[0]), int(sk.shape[1]),
                                    bool(merged_sorted()))
        return _unpack_xy(fb, ob)
    except Exception:
        return None


def split_dp_cuts(mask_u8: np.ndarray, n_chars: int) -> list[int] | None:
    """Native DP cut positions (bit-identical), or None to fall back.

    ``None`` also means "no valid split" natively; the caller falls through
    to the Python DP, which returns the same verdict.
    """
    if not enabled():
        return None
    try:
        m = np.ascontiguousarray(mask_u8, dtype=np.uint8)
        cuts = _rs.split_dp_cuts(m, int(m.shape[0]), int(m.shape[1]), int(n_chars))
        return None if cuts is None else [int(c) for c in cuts]
    except Exception:
        return None


def stamp_alpha(glyph, target_h: int, ss: int, alpha_floor: int):
    """Native default-lane render_glyph_alpha: (alpha, pad) or None.

    Tolerance parity with the cv2.circle Python lane; radii above the
    template range raise in Rust and fall back to Python here.
    """
    if not enabled():
        return None
    if any(st.left is not None for st in glyph.strokes):
        return None  # fidelity strokes: Python _pad_for uses left/right radii
    try:
        strokes = [(np.ascontiguousarray(st.pts, dtype=np.float64),
                    np.ascontiguousarray(st.widths, dtype=np.float64))
                   for st in glyph.strokes]
        raw, pad, h, w = _rs.stamp_canvas2(strokes, int(target_h), int(glyph.h),
                                           int(glyph.w), int(ss))
        canvas = np.frombuffer(raw, dtype=np.uint8).reshape(h * ss, w * ss).copy()
        small = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
        alpha = small.copy()
        alpha[alpha < alpha_floor] = 0
        return alpha, int(pad)
    except Exception:
        return None


def stroke_alpha(strokes, h: int, w: int, ss: int, alpha_floor: int):
    """Native _stroke_alpha (tolerance parity), or None to fall back."""
    if not enabled():
        return None
    try:
        pts_list, starts, widths = [], [0], []
        for pts, width in strokes:
            p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            pts_list.append(p)
            starts.append(starts[-1] + len(p))
            widths.append(float(width))
        pts = np.concatenate(pts_list) if pts_list else np.zeros((0, 2))
        raw = _rs.stroke_canvas(np.ascontiguousarray(pts),
                                np.array(starts, np.int64),
                                np.array(widths, np.float64),
                                int(h), int(w), int(ss))
        canvas = np.frombuffer(raw, dtype=np.uint8).reshape(h * ss, w * ss).copy()
        small = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
        small[small < alpha_floor] = 0
        return small
    except Exception:
        return None


def ellipse_alpha(glyph, target_h: int, ss: int, darkness: bool, pad: int):
    """Native _render_ellipse (bit-identical): (alpha, pad) or None.

    Densify/seed/field run in Rust; the cv2 distance transform and the final
    resize stay in Python, exactly as in the original.
    """
    if not enabled():
        return None
    try:
        scale = target_h / max(1, glyph.h)
        w0 = max(4, int(round(glyph.w * scale)))
        w, h = w0 + 2 * pad, target_h + 2 * pad
        hs, ws = h * ss, w * ss
        strokes = []
        for st in glyph.strokes:
            if st.left is None:
                continue
            strokes.append((
                np.ascontiguousarray(st.pts, dtype=np.float64),
                np.ascontiguousarray(st.left, dtype=np.float64),
                np.ascontiguousarray(st.right, dtype=np.float64),
                np.ascontiguousarray(st.normals, dtype=np.float64),
                np.ascontiguousarray(st.r0, dtype=np.float64)
                if st.r0 is not None else np.zeros(0),
                np.ascontiguousarray(st.darkness, dtype=np.float64)
                if st.darkness is not None else np.zeros(0),
            ))
        if not strokes:
            return np.zeros((h, w), np.uint8), int(pad)
        idb, cb, nb, ob, ab, bbb, db = _rs.ellipse_seed(
            strokes, float(scale), int(pad), int(ss), int(hs), int(ws))
        idmap = np.frombuffer(idb, dtype=np.int32).reshape(hs, ws)
        if not (idmap >= 0).any():
            return np.zeros((h, w), np.uint8), int(pad)
        seed = (idmap < 0).astype(np.uint8)
        _, labels = cv2.distanceTransformWithLabels(
            seed, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        out = _rs.ellipse_field(
            np.ascontiguousarray(idmap),
            np.ascontiguousarray(labels.astype(np.int32)),
            np.frombuffer(cb, dtype=np.float64), np.frombuffer(nb, dtype=np.float64),
            np.frombuffer(ob, dtype=np.float64), np.frombuffer(ab, dtype=np.float64),
            np.frombuffer(bbb, dtype=np.float64), np.frombuffer(db, dtype=np.float64),
            int(hs), int(ws), bool(darkness))
        if darkness:
            alpha = np.frombuffer(out, dtype=np.float32).reshape(hs, ws).copy()
            small = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
            return np.clip(small, 0, 255).astype(np.uint8), int(pad)
        inside = np.frombuffer(out, dtype=np.uint8).reshape(hs, ws).copy()
        small = cv2.resize(inside, (w, h), interpolation=cv2.INTER_AREA)
        return (small >= 0.45).astype(np.uint8) * 255, int(pad)
    except Exception:
        return None
