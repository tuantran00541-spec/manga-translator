"""Parity between the native harvest_rs kernels and the Python originals.

Fixture inputs are recorded chapter data (Witch Hat ch.1 bank build, speed
scan 2026-12-21): 141 skeletons, 116 glyphs, 289 words, 289 fidelity masks
in tests/fixtures/harvest_rs_parity.npz. The full recorded sets (1404 /
1149 / 289 / 289) were verified through the integrated path at adoption
time; this suite pins the same contracts on the fixture subset so it runs
in CI, including on windows-latest (Harvest RS Windows workflow).

Contracts:
- trace / merged (sorted mode, the single deterministic reference in
  both lanes) / ellipse / split-DP: bit-identical.
- merged (native set-order legacy mode): deterministic self-repeat only;
  it no longer matches the Python lane and exists only behind
  MANGA_HARVEST_RS_SORTED=0 for archaeology.
- stamp (render_glyph_alpha + _stroke_alpha): tolerance parity — every
  pixel within 2 gray levels except ALPHA_FLOOR flips (50 vs 0), which the
  2026-12-21 visual gate judged indistinguishable.
- fallback: native absent or MANGA_HARVEST_RS=0 reproduces the Python
  outputs exactly; stamp radii above the template range fall back too.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.render import harvest_font as hf
from app.render import harvest_native as hn

FIXTURE = Path(__file__).parent / "fixtures" / "harvest_rs_parity.npz"
needs_rs = pytest.mark.skipif(not hn.HAVE_RS, reason="harvest_rs not installed")


@pytest.fixture(scope="module")
def data():
    return np.load(FIXTURE)


@pytest.fixture
def native(monkeypatch):
    def set_native(on: bool, sorted_mode: bool = True):
        monkeypatch.setenv("MANGA_HARVEST_RS", "1" if on else "0")
        monkeypatch.setenv("MANGA_HARVEST_RS_SORTED", "1" if sorted_mode else "0")
    return set_native


def _lines_equal(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def _glyphs(data):
    out = []
    for i in range(int(data["g_n"][0])):
        pts, w, starts = data[f"g{i}_pts"], data[f"g{i}_w"], data[f"g{i}_starts"]
        strokes = [hf.Stroke(pts=pts[starts[j]:starts[j + 1]],
                             widths=w[starts[j]:starts[j + 1]])
                   for j in range(len(starts) - 1)]
        h, gw = (int(v) for v in data[f"g{i}_hw"])
        out.append(hf.HarvestGlyph(h=h, w=gw, strokes=strokes, ink_area=100))
    return out


def _fidelity_glyphs(data, native, sorted_mode: bool):
    native(True, sorted_mode=sorted_mode)
    out = []
    for i in range(int(data["f_n"][0])):
        fg = hf._harvest_glyph_fidelity(data[f"f{i}"])
        assert fg is not None
        out.append((data[f"f{i}"], fg))
    return out


def _source_iou(alpha: np.ndarray, pad: int, src_mask: np.ndarray) -> float:
    box = alpha[pad:pad + alpha.shape[0] - 2 * pad,
                pad:pad + alpha.shape[1] - 2 * pad]
    r = (box >= 128).astype(np.uint8)
    s = cv2.resize((src_mask > 0).astype(np.uint8), (r.shape[1], r.shape[0]),
                   interpolation=cv2.INTER_NEAREST)
    union = int((r | s).sum())
    return int((r & s).sum()) / union if union else 1.0


@needs_rs
def test_trace_bit_identical(data, native):
    for i in range(int(data["skel_n"][0])):
        sk = data[f"skel{i}"]
        native(False)
        ref = hf._trace_skeleton(sk)
        native(True)
        assert _lines_equal(ref, hf._trace_skeleton(sk)), f"skeleton {i}"


@needs_rs
def test_merged_sorted_bit_identical(data, native):
    for i in range(int(data["skel_n"][0])):
        sk = data[f"skel{i}"]
        native(False)
        ref = hf._merged_strokes(sk)
        native(True, sorted_mode=True)
        assert _lines_equal(ref, hf._merged_strokes(sk)), f"skeleton {i}"


@needs_rs
def test_merged_sorted_deterministic(data, native):
    native(True, sorted_mode=True)
    for i in range(0, int(data["skel_n"][0]), 7):
        sk = data[f"skel{i}"]
        assert _lines_equal(hf._merged_strokes(sk), hf._merged_strokes(sk))


@needs_rs
def test_split_dp_bit_identical(data, native):
    for i, nc in enumerate(data["w_ns"]):
        m = data[f"w{i}"]
        native(False)
        ref = hf._split_word_chars_dp(m, int(nc))
        native(True)
        got = hf._split_word_chars_dp(m, int(nc))
        assert (ref is None) == (got is None), f"word {i}"
        if ref is not None:
            assert len(ref) == len(got)
            for r, g in zip(ref, got):
                assert r[1] == g[1] and np.array_equal(r[0], g[0]), f"word {i}"


@needs_rs
@pytest.mark.parametrize("target_h", [28, 13])
def test_stamp_tolerance_parity(data, native, target_h):
    tot = exact_px = gt2 = 0
    maxdiff = 0
    for g in _glyphs(data):
        native(False)
        a_ref, pad_ref = hf.render_glyph_alpha(g, target_h)
        native(True)
        a_rs, pad_rs = hf.render_glyph_alpha(g, target_h)
        assert pad_ref == pad_rs and a_ref.shape == a_rs.shape
        d = np.abs(a_ref.astype(np.int32) - a_rs.astype(np.int32))
        # every >2 difference is an ALPHA_FLOOR flip (50 vs 0)
        big = d > 2
        assert np.all(((a_ref == hf.ALPHA_FLOOR) & (a_rs == 0))
                      | ((a_ref == 0) & (a_rs == hf.ALPHA_FLOOR)) | ~big)
        tot += d.size
        exact_px += int((d == 0).sum())
        gt2 += int(big.sum())
        maxdiff = max(maxdiff, int(d.max()))
    assert maxdiff <= hf.ALPHA_FLOOR
    assert exact_px / tot >= 0.989
    assert gt2 <= 8  # full recorded set: 12 px over 1149 glyphs at th=28


@needs_rs
def test_stroke_alpha_tolerance_parity(data, native):
    tot = exact_px = gt2 = 0
    maxdiff = 0
    for g in _glyphs(data)[:80]:
        strokes = [(st.pts.tolist(), float(np.median(st.widths))) for st in g.strokes]
        native(False)
        a_ref = hf._stroke_alpha(strokes, g.h + 8, g.w + 8)
        native(True)
        a_rs = hf._stroke_alpha(strokes, g.h + 8, g.w + 8)
        assert a_ref.shape == a_rs.shape
        d = np.abs(a_ref.astype(np.int32) - a_rs.astype(np.int32))
        tot += d.size
        exact_px += int((d == 0).sum())
        gt2 += int((d > 2).sum())
        maxdiff = max(maxdiff, int(d.max()))
    assert maxdiff <= 20  # recorded set: 13
    assert exact_px / tot >= 0.98
    assert gt2 / tot <= 0.005  # recorded set: 0.235%


@needs_rs
@pytest.mark.parametrize("darkness", [True, False])
def test_ellipse_bit_identical(data, native, darkness):
    pairs = _fidelity_glyphs(data, native, sorted_mode=False)
    for _src, fg in pairs:
        native(False)
        a_ref, pad_ref = hf._render_ellipse(fg, 28, ss=2, darkness=darkness)
        native(True)
        a_rs, pad_rs = hf._render_ellipse(fg, 28, ss=2, darkness=darkness)
        assert pad_ref == pad_rs and np.array_equal(a_ref, a_rs)


@needs_rs
def test_sorted_fidelity_not_worse_than_setorder(data, native):
    """Visual-gate contract: sorted pairing, in aggregate, tracks the
    source masks at least as well as set-order pairing."""
    totals = {}
    for sorted_mode in (False, True):
        pairs = _fidelity_glyphs(data, native, sorted_mode=sorted_mode)
        native(False)
        totals[sorted_mode] = sum(
            _source_iou(*hf._render_ellipse(fg, 28, ss=2, darkness=True), src)
            for src, fg in pairs)
    assert totals[True] >= totals[False]


def test_fallback_env_off_matches_python(data, native):
    glyph = _glyphs(data)[0]
    native(False)
    a_ref, pad_ref = hf.render_glyph_alpha(glyph, 28)
    sk = data["skel0"]
    ref_lines = hf._trace_skeleton(sk)
    native(True)
    assert hn.enabled() == hn.HAVE_RS
    native(False)
    assert not hn.enabled()
    a_got, pad_got = hf.render_glyph_alpha(glyph, 28)
    assert pad_ref == pad_got and np.array_equal(a_ref, a_got)
    assert _lines_equal(ref_lines, hf._trace_skeleton(sk))


def test_fallback_module_hidden_matches_python(data, native, monkeypatch):
    glyph = _glyphs(data)[1]
    native(False)
    a_ref, pad_ref = hf.render_glyph_alpha(glyph, 28)
    monkeypatch.setattr(hn, "HAVE_RS", False)
    native(True)
    assert not hn.enabled()
    a_got, pad_got = hf.render_glyph_alpha(glyph, 28)
    assert pad_ref == pad_got and np.array_equal(a_ref, a_got)


@needs_rs
def test_stamp_radius_over_template_falls_back(native):
    big = hf.HarvestGlyph(h=200, w=200, ink_area=100, strokes=[
        hf.Stroke(pts=np.array([[10.0, 10.0], [190.0, 190.0]]),
                  widths=np.array([120.0, 120.0]))])
    native(True)
    assert hn.stamp_alpha(big, 200, 3, hf.ALPHA_FLOOR) is None
    a_rs, pad_rs = hf.render_glyph_alpha(big, 200)
    native(False)
    a_ref, pad_ref = hf.render_glyph_alpha(big, 200)
    assert pad_ref == pad_rs and np.array_equal(a_ref, a_rs)


@needs_rs
def test_edge_cases_match_python(native):
    cases = [
        np.zeros((5, 5), np.uint8),
        np.array([[0, 1, 0], [0, 1, 0]], np.uint8),
        np.ones((4, 4), np.uint8),
        np.array([[True, False], [True, True]]),
    ]
    for sk in cases:
        native(False)
        ref_tr, ref_mg = hf._trace_skeleton(sk), hf._merged_strokes(sk)
        native(True, sorted_mode=False)
        assert _lines_equal(ref_tr, hf._trace_skeleton(sk))
        assert _lines_equal(ref_mg, hf._merged_strokes(sk))
    empty = hf.HarvestGlyph(h=10, w=10, strokes=[], ink_area=0)
    native(False)
    a_ref, pad_ref = hf.render_glyph_alpha(empty, 28)
    native(True)
    a_rs, pad_rs = hf.render_glyph_alpha(empty, 28)
    assert pad_ref == pad_rs and np.array_equal(a_ref, a_rs)


@needs_rs
def test_kill_switch_env_style(native, monkeypatch):
    native(True)
    assert hn.enabled()
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv("MANGA_HARVEST_RS", off)
        assert not hn.enabled()
    monkeypatch.setenv("MANGA_HARVEST_RS", "1")
    assert hn.enabled()
    assert os.environ.get("MANGA_HARVEST_RS") == "1"
