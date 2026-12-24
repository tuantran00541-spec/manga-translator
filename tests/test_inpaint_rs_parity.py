"""Bit-exact parity tests between Rust inpaint_ops kernels (ctd_rs) and Python fallbacks."""
from __future__ import annotations

import numpy as np
import pytest

from app.inpaint import inpaint_native as rs_mod
from app.inpaint.cleanup_verification import residual_ink_mask, retained_source_ink_stats
from app.inpaint.screentone import _best_lattice_vectors, _is_low_chroma
from app.inpaint.smart_fill import smart_fill_gradient_surface, smart_fill_surface


def test_inpaint_rs_kill_switch(monkeypatch):
    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "0")
    assert rs_mod.use_rs() is False
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    gray = np.zeros((16, 16), dtype=np.uint8)
    gray_f = np.zeros((16, 16), dtype=np.float32)
    mask = np.ones((16, 16), dtype=bool)
    assert rs_mod.screentone_low_chroma_spread_rs(img, mask) is None
    assert rs_mod.screentone_score_lattice_shifts_rs(gray_f, mask, [(4, 0)], 0.7) is None
    assert rs_mod.cleanup_retained_stats_rs(img, img, mask) is None
    assert rs_mod.cleanup_residual_mask_rs(img, img, mask, mask) is None
    assert rs_mod.smart_fill_surface_native(img, gray, mask, np.array([0, 0, 0]), 20.0, 4.0, 2.0, 16) == (2, None)
    assert rs_mod.smart_fill_gradient_native(img, gray, mask, 4.0, 2.0) == (2, None)
    assert rs_mod.slicer_row_std_and_transitions_rs(gray, 28) is None


@pytest.mark.skipif(not rs_mod.HAVE_RS, reason="ctd_rs inpaint kernels not installed")
def test_screentone_low_chroma_and_lattice_parity(monkeypatch):
    rng = np.random.default_rng(42)
    h, w = 96, 96
    yy, xx = np.mgrid[:h, :w]
    # Periodic dot screentone with period (8, 8)
    pattern = (((xx % 8) < 3) & ((yy % 8) < 3)).astype(np.uint8) * 180 + 40
    gray = pattern.astype(np.uint8)
    crop_gray = np.stack([gray, gray, gray], axis=2)
    crop_color = crop_gray.copy()
    crop_color[:, :, 2] = np.clip(crop_color[:, :, 2].astype(np.int16) + 90, 0, 255).astype(np.uint8)
    ctx = np.ones((h, w), dtype=bool)
    ctx[32:64, 32:64] = False

    for crop in (crop_gray, crop_color):
        monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "0")
        py_lc = _is_low_chroma(crop, ctx)
        monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
        rs_lc = _is_low_chroma(crop, ctx)
        assert py_lc == rs_lc

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "0")
    py_vecs = _best_lattice_vectors(gray, ctx)
    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
    rs_vecs = _best_lattice_vectors(gray, ctx)
    assert py_vecs == rs_vecs


@pytest.mark.skipif(not rs_mod.HAVE_RS, reason="ctd_rs inpaint kernels not installed")
def test_cleanup_verification_parity(monkeypatch):
    h, w = 80, 120
    raw = np.full((h, w, 3), 245, dtype=np.uint8)
    # Draw two dark text strokes
    raw[20:45, 25:35] = 20
    raw[20:45, 55:75] = 25
    clean = raw.copy()
    # Clean first stroke completely, leave second partially retained
    clean[20:45, 25:35] = 245
    clean[20:45, 55:65] = 28
    rect = (10, 10, 110, 70)

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "0")
    py_ret = retained_source_ink_stats(raw, clean, rect)
    py_res = residual_ink_mask(raw, clean, rect)

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
    rs_ret = retained_source_ink_stats(raw, clean, rect)
    rs_res = residual_ink_mask(raw, clean, rect)

    assert py_ret is not None and rs_ret is not None
    assert py_ret[0] == rs_ret[0]
    assert py_ret[2] == rs_ret[2]
    assert py_ret[3] == rs_ret[3]
    assert abs(py_ret[4] - rs_ret[4]) < 1e-5
    assert np.array_equal(py_ret[1], rs_ret[1])

    assert py_res is not None and rs_res is not None
    assert py_res[0] == rs_res[0]
    assert py_res[2] == rs_res[2]
    assert py_res[3] == rs_res[3]
    assert np.array_equal(py_res[1], rs_res[1])


@pytest.mark.skipif(not rs_mod.HAVE_RS, reason="ctd_rs inpaint kernels not installed")
def test_smart_fill_surface_and_gradient_parity(monkeypatch):
    h, w = 96, 128
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    b = np.clip(180.0 + 0.35 * xx + 0.20 * yy, 0, 255)
    g = np.clip(160.0 + 0.25 * xx + 0.30 * yy, 0, 255)
    r = np.clip(150.0 + 0.15 * xx + 0.40 * yy, 0, 255)
    crop = np.stack([b, g, r], axis=2).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[32:64, 40:88] = 255
    fill_color = np.median(crop[mask == 0], axis=0).astype(np.uint8)

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "0")
    py_surf = smart_fill_surface(crop, mask, fill_color)
    py_grad = smart_fill_gradient_surface(crop, mask)

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
    rs_surf = smart_fill_surface(crop, mask, fill_color)
    rs_grad = smart_fill_gradient_surface(crop, mask)

    assert py_surf is not None and rs_surf is not None
    assert py_surf.shape == rs_surf.shape
    assert int(np.max(np.abs(py_surf.astype(np.int16) - rs_surf.astype(np.int16)))) <= 1

    assert py_grad is not None and rs_grad is not None
    assert py_grad.shape == rs_grad.shape
    assert int(np.max(np.abs(py_grad.astype(np.int16) - rs_grad.astype(np.int16)))) <= 1


@pytest.mark.skipif(
    not (rs_mod.HAVE_RS and hasattr(rs_mod._rs, "slicer_row_std_and_transitions")),
    reason="ctd_rs slicer kernel not installed",
)
def test_slicer_row_std_and_transitions_parity(monkeypatch):
    from app.downloader.slicer import _get_row_scores, _row_std, _row_transitions

    rng = np.random.default_rng(7)
    gray = rng.integers(0, 256, (512, 900), dtype=np.uint8)
    gray[100:140, :] = 250  # flat white gutter
    gray[250:260, ::4] = 10  # high-contrast text-like band

    py_std = _row_std(gray)
    py_tr = _row_transitions(gray, threshold=28)

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
    pair = rs_mod.slicer_row_std_and_transitions_rs(gray, threshold=28)
    assert pair is not None
    rs_std, rs_tr = pair
    assert np.allclose(py_std, rs_std, atol=1e-5)
    assert np.array_equal(py_tr, rs_tr)

    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "0")
    s_py = _get_row_scores(gray)
    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
    s_rs = _get_row_scores(gray)
    assert np.allclose(s_py, s_rs, atol=1e-4)


@pytest.mark.skipif(not rs_mod.HAVE_RS, reason="ctd_rs inpaint kernels not installed")
def test_inpaint_native_rejects_bgra_and_bad_inputs(monkeypatch):
    """Regression for P0-3 / P1-9: 4-channel BGRA, 1-channel, float, and bad threshold must fall back safely."""
    monkeypatch.setenv(rs_mod.INPAINT_RS_ENV, "1")
    bgra = np.full((32, 32, 4), 200, dtype=np.uint8)
    one_ch = np.full((32, 32, 1), 200, dtype=np.uint8)
    mask = np.ones((32, 32), dtype=bool)
    gray_u8 = np.zeros((32, 32), dtype=np.uint8)
    assert rs_mod.screentone_low_chroma_spread_rs(bgra, mask) is None
    assert rs_mod.screentone_low_chroma_spread_rs(one_ch, mask) is None
    assert rs_mod.cleanup_retained_stats_rs(bgra, bgra, mask) is None
    assert rs_mod.cleanup_residual_mask_rs(bgra, bgra, mask, mask) is None
    assert rs_mod.smart_fill_surface_native(bgra, gray_u8, mask, np.array([0, 0, 0]), 20.0, 4.0, 2.0, 16) == (2, None)
    assert rs_mod.smart_fill_gradient_native(bgra, gray_u8, mask, 4.0, 2.0) == (2, None)
    assert rs_mod.slicer_row_std_and_transitions_rs(gray_u8, -1) is None
    assert rs_mod.slicer_row_std_and_transitions_rs(gray_u8, 300) is None
    assert rs_mod.slicer_row_std_and_transitions_rs(np.zeros((16,), dtype=np.uint8), 28) is None
    # screentone _is_low_chroma on BGRA crop with high spread must not crash reshape(-1, 1, 3)
    bgra_col = bgra.copy()
    bgra_col[:, :, 2] = 250
    bgra_col[:, :, 0] = 10
    assert _is_low_chroma(bgra_col, mask) is True or _is_low_chroma(bgra_col, mask) is False
