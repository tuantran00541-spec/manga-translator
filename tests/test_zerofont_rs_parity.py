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
    assert zfn.rasterize_line_rs(16, 16, 2, 12.0, {}, [], []) is None
    assert zfn.rasterize_line_tight_rs(16, 16, 2, 12.0, {}, [], []) is None
    assert zfn.extract_typography_geometry_rs(np.zeros((8, 8), np.float32), np.zeros((8, 8), np.uint8), 250.0, True, False) is None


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


@pytest.mark.skipif(
    not (zfn.HAVE_RS and hasattr(zfn._rs, "rasterize_line_tight")),
    reason="zerofont_rs.rasterize_line_tight not installed",
)
@pytest.mark.parametrize("stroke_width", [0, 1, 2, 4, 6])
def test_rasterize_line_tight_bit_exact_with_cv2_dilate(monkeypatch, stroke_width):
    import cv2

    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1")
    face = zf.ZeroFontFace(28)
    text = "Không thể từ chối là xong đâu!"
    vis = zf._visual_line_order(text)
    h_px, w_px, _pad_x, _pad_top, strokes, extra = zf._build_rs_line_inputs(vis, face._cap_h, face._dna, ss=2)

    alpha_raw = zfn.rasterize_line_rs(h_px, w_px, 2, face._cap_h, face._dna, strokes, extra, downsample=True)
    assert alpha_raw is not None
    ref = alpha_raw.copy()
    if stroke_width > 0:
        k = 2 * stroke_width + 1
        ref = cv2.dilate(ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ys, xs = np.nonzero(ref > 12)
    rx0, ry0, rx1, ry1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    ref_tight = ref[ry0:ry1, rx0:rx1]

    tight_out = zfn.rasterize_line_tight_rs(h_px, w_px, 2, face._cap_h, face._dna, strokes, extra, stroke_width=stroke_width)
    assert tight_out is not None
    rs_tight, x0, y0, x1, y1 = tight_out
    assert (x0, y0, x1, y1) == (rx0, ry0, rx1, ry1)
    assert np.array_equal(rs_tight, ref_tight)


@pytest.mark.skipif(
    not (zfn.HAVE_RS and hasattr(zfn._rs, "extract_typography_geometry")),
    reason="zerofont_rs.extract_typography_geometry not installed",
)
def test_extract_typography_geometry_parity(monkeypatch):
    import cv2

    canvas = np.full((180, 320, 3), 248, dtype=np.uint8)
    cv2.putText(canvas, "HELLO WORLD", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (18, 18, 18), 3, cv2.LINE_AA)
    cv2.putText(canvas, "TEST PARITY", (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (18, 18, 18), 3, cv2.LINE_AA)
    box = (16, 30, 304, 152)

    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "0")
    py_st = zf.extract_source_typography_style(canvas, box, is_sfx=False, include_color=False)

    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1")
    rs_st = zf.extract_source_typography_style(canvas, box, is_sfx=False, include_color=False)

    for key in ("thickness", "variation", "slant", "nib_contrast", "aspect"):
        assert abs(float(py_st[key]) - float(rs_st[key])) < 1e-4, f"Mismatch on {key}: {py_st[key]} vs {rs_st[key]}"
    assert py_st["terminal"] == rs_st["terminal"]

    # Also verify return_core_ink=True and dark_text=False and is_sfx=True paths
    py_col = zf.extract_source_typography_style(canvas, box, is_sfx=True, include_color=True)
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "0")
    py_col0 = zf.extract_source_typography_style(canvas, box, is_sfx=True, include_color=True)
    for key in ("thickness", "variation", "slant", "nib_contrast", "aspect"):
        assert abs(float(py_col0[key]) - float(py_col[key])) < 1e-4


@pytest.mark.skipif(
    not (zfn.HAVE_RS and hasattr(zfn._rs, "rasterize_line_tight")),
    reason="zerofont_rs.rasterize_line_tight not installed",
)
def test_dilate_ellipse_tight_handles_sw_larger_than_height(monkeypatch):
    """Regression for P0-1: sw > rh used to wrap rh_i - dy < 0 to usize::MAX and panic OOB."""
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1")
    face = zf.ZeroFontFace(12)
    tight, bbox = face._render_cached(".", stroke_width=24)
    assert tight.size > 0 and bbox[2] > bbox[0] and bbox[3] > bbox[1]


@pytest.mark.skipif(not zfn.HAVE_RS, reason="zerofont_rs native wheel not installed")
@pytest.mark.parametrize(
    "dna",
    [
        {"aspect": 0.66, "slant": 0.0, "thickness": 0.072, "superellipse": 0.8, "x_height": 0.66},
        {"aspect": 0.66, "slant": 0.0, "thickness": 0.072, "superellipse": 0.0, "x_height": 0.76},
        {"aspect": 0.66, "slant": 0.0, "thickness": 0.072, "superellipse": 0.6, "x_height": 0.56},
    ],
)
def test_morph_point_parity_superellipse_and_xheight(monkeypatch, dna):
    """Regression for P1-7: Rust morph_point must match Python _morph_stroke_pts."""
    text = "bghdo OQ"
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "0")
    m_py, _, _ = zf._rasterize_line_mask(text, 36.0, dna)
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1")
    m_rs, _, _ = zf._rasterize_line_mask(text, 36.0, dna)
    b_py = m_py > 64
    b_rs = m_rs > 64
    iou = float((b_py & b_rs).sum()) / max(1, int((b_py | b_rs).sum()))
    assert iou >= 0.85, f"Morph drift IoU={iou:.4f} for dna={dna}"


def test_zero_font_vi_stacked_marks_and_thick_strokes_never_clip(monkeypatch):
    """Regression for P1-5: all 16 uppercase stacked VI chars and thick strokes stay unclipped."""
    monkeypatch.setenv(zfn.ZEROFONT_RS_ENV, "1" if zfn.HAVE_RS else "0")
    stacked = "ẰẮẲẴẦẤẨẪỀẾỂỄỒỐỔỖ"
    for size, sw in ((24, 0), (32, 0), (48, 0), (32, 3)):
        face = zf.ZeroFontFace(size)
        for ch in stacked:
            alpha, _pad_x, _pad_top = zf._rasterize_line_mask(ch, face._cap_h, face._dna, stroke_width=sw)
            if sw > 0:
                import cv2
                k = 2 * sw + 1
                alpha = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            assert int(alpha[0, :].max()) == 0, f"Top clipped for {ch} at size={size}, sw={sw}"
    for ch in ("A", "W"):
        alpha, _, _ = zf._rasterize_line_mask(ch, zf.ZeroFontFace(24)._cap_h, zf.ZeroFontFace(24)._dna, stroke_width=5)
        import cv2
        alpha = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        assert int(alpha[:, 0].max()) == 0 and int(alpha[:, -1].max()) == 0


def test_zero_font_overhang_and_bbox_cache_lru():
    """Regression for P1-10 & P2 overhang: _bbox_cache evicts LRU and covers Ơ/Ư/đ."""
    face = zf.ZeroFontFace(32)
    for ch in ("Ơ", "Ư", "ơ", "ư", "đ"):
        tight, rb = face._render_cached(ch, stroke_width=0)
        bb = face.getbbox(ch, stroke_width=0, anchor="la")
        assert rb[2] <= bb[2], f"Right overhang clipped for {ch}: raster x1={rb[2]} > getbbox x1={bb[2]}"
    # Verify LRU eviction keeps cache bounded at 8192
    face._bbox_cache.clear()
    for i in range(8205):
        face._bbox_cache[(f"k{i}", "", None, 0, None)] = (0, 0, 1, 1)
    face.getbbox("NEW", stroke_width=0, anchor="la")
    assert len(face._bbox_cache) <= 8192


@pytest.mark.skipif(
    not (zfn.HAVE_RS and hasattr(zfn._rs, "extract_typography_geometry")),
    reason="zerofont_rs.extract_typography_geometry not installed",
)
def test_extract_typography_geometry_rejects_bad_buffer_lengths():
    with pytest.raises(ValueError):
        zfn._rs.extract_typography_geometry(b"\x00" * 4, b"\x00" * 4, 4, 4, 250.0, True, False, False)
    assert zfn.extract_typography_geometry_rs(np.zeros((4, 4), np.float32), np.zeros((3, 4), np.uint8), 250.0, True, False) is None
