"""Parity tests between the native zerofont_rs kernels and the Python originals."""
from __future__ import annotations

import os

import numpy as np
import pytest

from app.render import zero_font as zf
from app.render import zero_font_native as zfn


def test_zerofont_rs_kill_switch(monkeypatch):
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "0")
    assert zfn.use_rs() is False
    assert zfn.catmull_rom_rs([(0.0, 0.0), (0.5, 0.5), (1.0, 0.0)], 6) is None
    assert zfn.resample_linear_rs([(0.0, 0.0), (1.0, 1.0)], 0.1) is None


@pytest.mark.skipif(not zfn.HAVE_RS, reason="zerofont_rs native wheel not installed")
def test_catmull_rom_and_resample_parity(monkeypatch):
    pts = [(0.14, 0.50), (0.28, 0.12), (0.64, 0.08), (0.86, 0.48), (0.72, 0.92), (0.30, 0.96)]
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "0")
    cr_py = zf._catmull_rom(pts, 6)
    rl_py = zf._resample_linear(pts, 0.06)

    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1")
    cr_rs = zf._catmull_rom(pts, 6)
    rl_rs = zf._resample_linear(pts, 0.06)

    assert cr_py.shape == cr_rs.shape
    assert np.allclose(cr_py, cr_rs, atol=1e-5)
    assert rl_py.shape == rl_rs.shape
    assert np.allclose(rl_py, rl_rs, atol=1e-5)


@pytest.mark.skipif(not zfn.HAVE_RS, reason="zerofont_rs native wheel not installed")
@pytest.mark.parametrize(
    "text,dna",
    [
        ("Đừng đi đâu cả! Đứng yên đó!", {"aspect": 0.68, "slant": 0.0, "thickness": 0.072, "nib_contrast": 1.0, "terminal": "round"}),
        ("Tôi chỉ cần đọc nó...", {"aspect": 0.64, "slant": 0.18, "thickness": 0.080, "nib_contrast": 1.4, "nib_angle": 30.0, "taper": 0.25, "terminal": "round"}),
        ("VẬY THÌ RÚT ĐI!", {"aspect": 0.70, "slant": 0.0, "thickness": 0.085, "nib_contrast": 1.0, "terminal": "serif"}),
    ],
)
def test_rasterize_line_parity(monkeypatch, text, dna):
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "0")
    zf._cached_glyph_splines.cache_clear()
    m_py, px_py, py_py = zf._rasterize_line_mask(text, 30.0, dna)

    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1")
    zf._cached_glyph_splines.cache_clear()
    zf._cached_glyph_stroke_bytes.cache_clear()
    m_rs, px_rs, py_rs = zf._rasterize_line_mask(text, 30.0, dna)

    assert (px_py, py_py) == (px_rs, py_rs)
    assert m_py.shape == m_rs.shape
    b_py = m_py > 64
    b_rs = m_rs > 64
    iou = float((b_py & b_rs).sum()) / max(1, int((b_py | b_rs).sum()))
    assert iou >= 0.80, f"Low Py/Rust raster IoU={iou:.4f} for {text!r}"
