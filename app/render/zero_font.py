"""Pure-code Zero-Font deterministic typography renderer (0 .ttf, 0 AI)."""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageFont

from app.render import zero_font_native as _zfn

from app.render.zero_font_dna import (
    _SERIF_FEET,
    _catmull_rom,
    _default_style,
    _resample_linear,
    extract_source_typography_style,
)
from app.render.zero_font_glyphs import (
    ZERO_FONT_ENV,
    ZERO_FONT_ID,
    ZERO_FONT_SFX_ID,
    _is_arabic_char,
    _is_cjk_char,
    _visual_line_order,
    decompose_vi_char,
    get_glyph_strokes,
    is_zero_font_id,
    supports_zero_font_text,
    zero_font_env_enabled,
)
from app.render.zero_font_raster import (
    _ASCENT_RATIO,
    _CAP_H_RATIO,
    _CAP_TOP_RATIO,
    _DESCENT_RATIO,
    _build_rs_line_inputs,
    _cached_glyph_splines,
    _cached_glyph_stroke_bytes,
    _char_advance_and_base,
    _draw_styled_stroke,
    _line_units,
    _mark_geometry,
    _rasterize_line_mask,
    _stroke_radius,
    _wrap_text,
)

__all__ = [
    "ZERO_FONT_ENV",
    "ZERO_FONT_ID",
    "ZERO_FONT_SFX_ID",
    "ZeroFontFace",
    "clear_zero_font_face_cache",
    "decompose_vi_char",
    "extract_source_typography_style",
    "get_active_zero_font_dna",
    "get_glyph_strokes",
    "get_zero_font_face_for_context",
    "is_zero_font_id",
    "supports_zero_font_text",
    "zero_font_env_enabled",
    "zero_font_style_context",
]



class ZeroFontFace(ImageFont.FreeTypeFont):
    """Pillow-compatible font face backed by Zero-Font pure-code strokes (0 .ttf)."""

    family = "ZeroFont"
    style = "Regular"

    _MASK_CACHE_MAX_ENTRIES = 256
    _MASK_CACHE_MAX_BYTES = 16 * 1024 * 1024

    def __init__(self, size: int, style_dna: dict[str, Any] | None = None) -> None:
        self.size = max(1, int(size))
        self.path = ZERO_FONT_ID
        self.font_bytes = None
        self.index = 0
        self.encoding = "unic"
        self.layout_engine = 0
        self._dna = {**_default_style(), **(style_dna or {})}
        self._cap_h = max(4.0, self.size * _CAP_H_RATIO)
        self._base_rad = _stroke_radius(self._cap_h, self._dna, min_rad=0.85)
        self._mark_geom = _mark_geometry(self._cap_h, self._dna, ss=2)
        self._slant_pad = abs(float(self._dna.get("slant", 0.0))) * self._cap_h * 0.5
        self._aspect_cap = self._cap_h * float(self._dna["aspect"])
        self._cap_top = int(round(self.size * _CAP_TOP_RATIO))
        self._ascent = max(1, int(round(self.size * _ASCENT_RATIO)))
        self._descent = max(1, int(round(self.size * _DESCENT_RATIO)))
        self._mask_cache: OrderedDict[tuple[str, int], tuple[np.ndarray, tuple[int, int, int, int]]] = OrderedDict()
        self._mask_cache_bytes = 0
        self._cache_lock = threading.RLock()
        # getbbox is a pure function of (text, stroke_width, anchor) for a
        # fixed size/dna face; layout DP calls it per word-span per size.
        self._bbox_cache: OrderedDict[tuple, tuple[int, int, int, int]] = OrderedDict()

    def getname(self) -> tuple[str, str]:
        return (self.family, self.style)

    def get_variation_axes(self) -> list[Any]:
        return []

    def get_variation_names(self) -> list[str]:
        return []

    def getmetrics(self) -> tuple[int, int]:
        return self._ascent, self._descent

    def getlength(self, text: str, mode: str = "", direction: str | None = None, features: Any = None, language: str | None = None) -> float:
        s = str(text or "")
        if "\n" in s:
            raise ValueError("can't measure length of multiline text")
        if not s:
            return 0.0
        return float(_line_units(s) * self._aspect_cap)

    def _render_cached(self, text: str, stroke_width: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        sw = max(0, int(stroke_width or 0))
        key = (text, sw)
        with self._cache_lock:
            hit = self._mask_cache.get(key)
            if hit is not None:
                self._mask_cache.move_to_end(key)
                return hit
        res: tuple[np.ndarray, tuple[int, int, int, int]] | None = None
        if _zfn.use_rs():
            vis_ln = _visual_line_order(str(text or ""))
            if not vis_ln.strip():
                w_est = max(0, int(round(self.getlength(text))))
                res = (np.zeros((1, 1), dtype=np.uint8), (0, 0, w_est, 0))
            else:
                h_px, w_px, pad_x, pad_top, rs_strokes, extra_lines = _build_rs_line_inputs(
                    vis_ln, self._cap_h, self._dna, ss=2, stroke_width=sw
                )
                tight_out = _zfn.rasterize_line_tight_rs(
                    h_px, w_px, 2, self._cap_h, self._dna, rs_strokes, extra_lines, stroke_width=sw
                )
                if tight_out is not None:
                    tight, x0, y0, x1, y1 = tight_out
                    if x1 <= x0 or y1 <= y0:
                        w_est = max(0, int(round(self.getlength(text))))
                        res = (np.zeros((1, 1), dtype=np.uint8), (0, 0, w_est, 0))
                    else:
                        top_shift = self._cap_top - pad_top
                        res = (tight, (x0 - pad_x, y0 + top_shift, x1 - pad_x, y1 + top_shift))
        if res is None:
            alpha, pad_x, pad_top = _rasterize_line_mask(text, self._cap_h, self._dna, stroke_width=sw)
            if sw > 0 and alpha.max() > 0:
                k = 2 * sw + 1
                alpha = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            ys, xs = np.nonzero(alpha > 12)
            if len(xs) == 0:
                w_est = max(0, int(round(self.getlength(text))))
                res = (np.zeros((1, 1), dtype=np.uint8), (0, 0, w_est, 0))
            else:
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                tight = np.ascontiguousarray(alpha[y0:y1, x0:x1])
                top_shift = self._cap_top - pad_top
                bbox = (x0 - pad_x, y0 + top_shift, x1 - pad_x, y1 + top_shift)
                res = (tight, bbox)
        with self._cache_lock:
            if key not in self._mask_cache:
                self._mask_cache[key] = res
                self._mask_cache_bytes += int(res[0].nbytes)
                while (
                    len(self._mask_cache) > self._MASK_CACHE_MAX_ENTRIES
                    or (self._mask_cache_bytes > self._MASK_CACHE_MAX_BYTES and len(self._mask_cache) > 1)
                ):
                    _, evicted = self._mask_cache.popitem(last=False)
                    self._mask_cache_bytes = max(0, self._mask_cache_bytes - int(evicted[0].nbytes))
            else:
                self._mask_cache.move_to_end(key)
        return res

    def _anchor_offset(self, anchor: str | None, width: float) -> tuple[int, int]:
        anc = (anchor or "la").lower()
        dx = 0
        if len(anc) >= 2:
            if anc[0] == "m":
                dx = -int(round(width * 0.5))
            elif anc[0] == "r":
                dx = -int(round(width))
            v = anc[1]
            if v == "s":
                ascent, _ = self.getmetrics()
                return dx, -ascent
            if v == "m":
                ascent, descent = self.getmetrics()
                return dx, -int(round((ascent + descent) * 0.5))
            if v in ("b", "d"):
                ascent, descent = self.getmetrics()
                return dx, -(ascent + descent)
        return dx, 0

    def getbbox(
        self,
        text: str,
        mode: str = "",
        direction: str | None = None,
        features: Any = None,
        language: str | None = None,
        stroke_width: int = 0,
        anchor: str | None = None,
    ) -> tuple[int, int, int, int]:
        # font_cascade passes OpenType features/language through; only
        # cache the plain calls whose full input set is in the key.
        if features is not None or language is not None:
            return self._getbbox_compute(text, mode, direction, features, language, stroke_width, anchor)
        key = (text, mode, direction, stroke_width, anchor)
        with self._cache_lock:
            hit = self._bbox_cache.get(key)
            if hit is not None:
                self._bbox_cache.move_to_end(key)
                return hit
        result = self._getbbox_compute(text, mode, direction, features, language, stroke_width, anchor)
        with self._cache_lock:
            self._bbox_cache[key] = result
            self._bbox_cache.move_to_end(key)
            while len(self._bbox_cache) > 8192:
                self._bbox_cache.popitem(last=False)
        return result

    def _getbbox_compute(
        self,
        text: str,
        mode: str = "",
        direction: str | None = None,
        features: Any = None,
        language: str | None = None,
        stroke_width: int = 0,
        anchor: str | None = None,
    ) -> tuple[int, int, int, int]:
        s = str(text or "")
        sw = max(0, int(stroke_width or 0))
        lines = s.split("\n") if "\n" in s else [s]
        if not s.strip():
            w_est = max(0, int(round(self.getlength(lines[0]))))
            dx, dy = self._anchor_offset(anchor, float(w_est))
            return (dx, dy, w_est + dx, dy)
        rad = self._base_rad
        mark_geom = self._mark_geom
        slant_pad = self._slant_pad
        if len(lines) == 1:
            w_est = float(_line_units(lines[0]) * self._aspect_cap) if lines[0] else 0.0
        else:
            w_est = max((float(_line_units(ln) * self._aspect_cap) if ln else 0.0) for ln in lines)
        # Account for overhanging Vietnamese horn/bar glyphs (Ơ/Ư/ơ/ư/đ reach x=1.04..1.06).
        has_overhang = any(ch in ("Ơ", "Ư", "ơ", "ư", "đ") for ch in s)
        overhang_pad = 0.08 * self._aspect_cap if has_overhang else 0.0
        x0 = -int(math.ceil(rad + slant_pad + sw))
        x1 = int(math.ceil(w_est + rad + slant_pad + overhang_pad + sw))
        y_min_n, y_max_n = 1.0, 0.0
        for ch in set(s):
            if ch not in (" ", "\n", "\r"):
                _, _, _, _, cmin, cmax, _ = _cached_glyph_splines(ch, mark_geom)
                if cmin < y_min_n:
                    y_min_n = cmin
                if cmax > y_max_n:
                    y_max_n = cmax
        if y_min_n > y_max_n:
            y_min_n, y_max_n = 0.0, 1.0
        cap_top = self._cap_top
        y0 = cap_top + int(math.floor(y_min_n * self._cap_h - rad - sw))
        line_step = self._ascent + self._descent
        y1 = cap_top + (len(lines) - 1) * line_step + int(math.ceil(y_max_n * self._cap_h + rad + sw))
        dx, dy = self._anchor_offset(anchor, w_est)
        return (x0 + dx, y0 + dy, x1 + dx, y1 + dy)

    def getmask2(
        self,
        text: str,
        mode: str = "",
        direction: str | None = None,
        features: Any = None,
        language: str | None = None,
        stroke_width: int = 0,
        anchor: str | None = None,
        ink: int = 0,
        start: Any = None,
        *args: Any,
        **kwargs: Any,
    ):
        s = str(text or "")
        tight, (x0, y0, x1, y1) = self._render_cached(s, int(stroke_width or 0))
        dx, dy = self._anchor_offset(anchor, float(x1 - x0))
        im = Image.fromarray(tight, mode="L")
        return im.im, (x0 + dx, y0 + dy)

    def getmask(self, text: str, mode: str = "", *args: Any, **kwargs: Any):
        return self.getmask2(text, mode, *args, **kwargs)[0]


_ACTIVE_ZERO_FONT_DNA: ContextVar[dict[str, Any] | None] = ContextVar("active_zero_font_dna", default=None)


@contextmanager
def zero_font_style_context(style_dna: dict[str, Any] | None):
    if style_dna is None:
        yield
        return
    token = _ACTIVE_ZERO_FONT_DNA.set(style_dna)
    try:
        yield
    finally:
        _ACTIVE_ZERO_FONT_DNA.reset(token)


def get_active_zero_font_dna() -> dict[str, Any] | None:
    return _ACTIVE_ZERO_FONT_DNA.get()


@lru_cache(maxsize=256)
def _cached_zero_font_face_keyed(
    size: int,
    thickness: float,
    aspect: float,
    slant: float,
    nib_contrast: float,
    nib_angle: float,
    taper: float,
    superellipse: float,
    x_height: float,
    jitter: float,
    terminal: str,
) -> ZeroFontFace:
    return ZeroFontFace(
        size,
        style_dna={
            "thickness": thickness,
            "aspect": aspect,
            "slant": slant,
            "nib_contrast": nib_contrast,
            "nib_angle": nib_angle,
            "taper": taper,
            "superellipse": superellipse,
            "x_height": x_height,
            "jitter": jitter,
            "terminal": terminal,
        },
    )


def clear_zero_font_face_cache() -> None:
    _cached_zero_font_face_keyed.cache_clear()


def get_zero_font_face_for_context(size: int) -> ZeroFontFace:
    dna = _ACTIVE_ZERO_FONT_DNA.get()
    if dna is None:
        return ZeroFontFace(size)
    return _cached_zero_font_face_keyed(
        max(1, int(size)),
        round(float(dna.get("thickness", 0.068)), 3),
        round(float(dna.get("aspect", 0.66)), 3),
        round(float(dna.get("slant", 0.0)), 2),
        round(float(dna.get("nib_contrast", 1.0)), 2),
        round(float(dna.get("nib_angle", 0.0)), 1),
        round(float(dna.get("taper", 0.0)), 2),
        round(float(dna.get("superellipse", 0.0)), 2),
        round(float(dna.get("x_height", 0.66)), 2),
        round(float(dna.get("jitter", 0.0)), 2),
        str(dna.get("terminal", "round")),
    )

