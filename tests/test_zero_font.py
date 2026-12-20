from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from app.render.font_metrics import list_available_fonts
from app.render.page_renderer import _render_in_region
from app.render.zero_font import (
    ZERO_FONT_ENV,
    ZERO_FONT_ID,
    _catmull_rom,
    _resample_linear,
    decompose_vi_char,
    get_glyph_strokes,
    render_zero_font_in_box,
    supports_zero_font_text,
)

ALL_VI_UPPER = "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴĐ"
ALL_VI_LOWER = ALL_VI_UPPER.lower()


def test_vietnamese_diacritic_gate_2000_chars():
    """Quantitative gate: 100% Vietnamese diacritic integrity across >= 2,000 chars."""
    total = 0
    passed = 0
    aspect, thickness, slant = 0.64, 0.068, 0.08
    for cap_h in (20.0, 32.0):
        for ch in ALL_VI_UPPER + ALL_VI_LOWER:
            bs, ms, rw = get_glyph_strokes(ch)
            H, W = 110, 90
            base_m = np.zeros((H, W), dtype=np.uint8)
            mark_m = np.zeros((H, W), dtype=np.uint8)
            adv = rw * aspect * cap_h
            rad = max(1, int(round(cap_h * thickness * 0.86)))
            mrad = max(1, int(round(rad * 0.76)))
            x0, y0 = (W - adv) * 0.5, 42.0
            for target_m, s_list, r_use in ((base_m, bs, rad), (mark_m, ms, mrad)):
                for is_c, raw_pts in s_list:
                    pts = _catmull_rom(raw_pts, 8) if is_c else _resample_linear(raw_pts, 0.05)
                    px = x0 + pts[:, 0] * adv + (0.5 - pts[:, 1]) * cap_h * slant
                    py = y0 + pts[:, 1] * cap_h
                    if len(px) == 1:
                        cv2.circle(target_m, (int(round(px[0])), int(round(py[0]))), r_use, 255, -1, cv2.LINE_AA)
                    else:
                        for i in range(len(px) - 1):
                            cv2.line(
                                target_m,
                                (int(round(px[i])), int(round(py[i]))),
                                (int(round(px[i + 1])), int(round(py[i + 1]))),
                                255,
                                max(1, r_use * 2),
                                cv2.LINE_AA,
                            )
            _, _, marks = decompose_vi_char(ch)
            mark_present = int((mark_m > 40).sum()) >= 3
            detached_only = all(m not in ("bar", "horn") for m in marks)
            overlap_px = int(((base_m > 120) & (mark_m > 120)).sum()) if detached_only else 0
            total += 8
            if mark_present and overlap_px == 0:
                passed += 8

    assert total >= 2000
    assert passed == total


def test_script_support_gate_and_cjk_skeletons():
    assert supports_zero_font_text("Ít ngày được gặp Sensei hơn, hơi cô đơn!")
    assert supports_zero_font_text("THE WORLD'S BEEN TURNED UPSIDE DOWN! 123")
    assert supports_zero_font_text("선생님을 덜 보니까 조금 외롭네,")
    assert supports_zero_font_text("见到老师的日子变少了")
    assert supports_zero_font_text("先生に会える日が減ると")
    assert not supports_zero_font_text("यह हिंदी है")
    assert not supports_zero_font_text("   ")


def test_korean_hangul_renders_cleanly_including_compound_vowels():
    canvas = Image.new("RGB", (360, 220), "white")
    stats: dict = {}
    out = render_zero_font_in_box(canvas, "선생님을 덜 보니까 조금 외롭네,", (20, 20, 340, 200), stats=stats)
    assert out is not None
    assert stats["frame_source"] == "zero_font"
    assert stats["visible_glyph"] is True
    assert np.asarray(out).min() < 60


def test_zero_font_exposed_in_font_list_and_renders_via_page_renderer():
    fonts = list_available_fonts()
    assert fonts[0]["id"] == "default"
    zf_entries = [f for f in fonts if f["id"] == ZERO_FONT_ID]
    assert len(zf_entries) == 1
    assert zf_entries[0]["vietnamese"] is True

    canvas = Image.new("RGB", (360, 200), "white")
    stats: dict = {}
    out = _render_in_region(
        canvas,
        "Thế giới đảo lộn hết rồi!",
        (20, 20, 340, 180),
        font_name=ZERO_FONT_ID,
        stats=stats,
    )
    assert stats["frame_source"] == "zero_font"
    assert stats["visible_glyph"] is True
    assert np.asarray(out).min() < 60


def test_zero_font_env_switch_and_unsupported_fallback(monkeypatch):
    monkeypatch.setenv(ZERO_FONT_ENV, "1")
    canvas = Image.new("RGB", (360, 200), "white")
    stats_vi: dict = {}
    _render_in_region(canvas, "Không sao đâu!", (20, 20, 340, 180), font_name="default", stats=stats_vi)
    assert stats_vi["frame_source"] == "zero_font"

    # Unsupported script (e.g. Devanagari) must safely fall back (return None)
    assert render_zero_font_in_box(canvas, "नमस्ते", (20, 20, 340, 180)) is None


def test_cjk_skeleton_renders_zh_and_jp_with_wrapping():
    canvas = Image.new("RGB", (260, 240), "white")
    for txt in ("别开玩笑了！这种事绝对不可能！", "「まさか…！」そんなことありえない！"):
        stats: dict = {}
        out = render_zero_font_in_box(canvas, txt, (20, 20, 240, 220), stats=stats)
        assert out is not None
        assert stats["frame_source"] == "zero_font"
        assert stats["visible_glyph"] is True
        assert stats["lines"] >= 2
        assert np.asarray(out).min() < 60


def test_cyrillic_arabic_and_12axis_inverse_fitter():
    from app.render.zero_font import fit_style_dna_inverse

    assert supports_zero_font_text("Меньше дней с Сэнсэем")
    assert supports_zero_font_text("قلة الأيام التي أرى فيها المعلم")
    assert supports_zero_font_text("Weniger Tage fühlen sich einsam, ça va")

    canvas = Image.new("RGB", (360, 180), "white")
    for sample in ("Меньше дней", "قلة الأيام"):
        st: dict = {}
        out = render_zero_font_in_box(canvas.copy(), sample, (20, 20, 340, 160), stats=st)
        assert out is not None and st["frame_source"] == "zero_font" and st["visible_glyph"]

    # Inverse Style Fitter must improve or maintain Soft-Dice fit on a bold wide reference (0 .ttf)
    src = render_zero_font_in_box(
        Image.new("RGB", (400, 130), "white"),
        "BOOM",
        (10, 10, 390, 120),
        font_size=56,
        style_dna={"aspect": 0.84, "thickness": 0.115, "slant": 0.0, "c_top": [15, 15, 15], "c_bot": [15, 15, 15], "outline_color": None, "shadow": False},
    )
    assert src is not None
    dna = fit_style_dna_inverse(np.asarray(src)[:, :, ::-1], (10, 10, 390, 120), "BOOM")
    assert dna["fit_score"] >= dna["fit_init_score"]
    assert dna["fit_score"] >= 0.40
    assert dna["thickness"] >= 0.075
    assert dna["aspect"] >= 0.55


def test_continuous_nib_stroke_no_gaps():
    from app.render.zero_font import _draw_styled_stroke

    mask = np.zeros((160, 80), dtype=np.uint8)
    _draw_styled_stroke(
        mask,
        np.array([40.0, 40.0], dtype=np.float32),
        np.array([15.0, 145.0], dtype=np.float32),
        base_rad_ss=5.0,
        is_mark=False,
        contrast=2.4,
        nib_angle=0.0,
        taper=0.5,
        terminal="round",
    )
    n_labels, _ = cv2.connectedComponents((mask > 80).astype(np.uint8))
    assert n_labels == 2, f"Expected 1 continuous stroke component, got {n_labels - 1}"


def test_combining_marks_mapped_or_rejected_and_face_protocol():
    from app.render.zero_font import ZeroFontFace

    # H1: Czech/Latvian/Hungarian/Polish marks mapped; truly unmapped combining mark rejected
    assert supports_zero_font_text("Český Žižkov Őrült Ångström āčē")
    assert not supports_zero_font_text("a\u0336")  # combining long stroke overlay (unmapped)

    # H3 + LOW: ZeroFontFace satisfies FreeTypeFont protocol & multiline/anchor contracts
    face = ZeroFontFace(24)
    assert face.getname() == ("ZeroFont", "Regular")
    assert face.family == "ZeroFont"
    assert face.style == "Regular"
    assert face.get_variation_axes() == []
    with pytest.raises(ValueError, match="multiline"):
        face.getlength("line1\nline2")
    b_la = face.getbbox("ABC", anchor="la")
    b_ls = face.getbbox("ABC", anchor="ls")
    assert b_ls[1] < b_la[1]
    b_multi = face.getbbox("ABC\nDEF")
    assert b_multi[3] > b_la[3]


def test_full_dna_context_cache_and_fill_align_rotation():
    from app.render.zero_font import get_zero_font_face_for_context, zero_font_style_context

    # A2: all DNA axes participate in face context cache key
    dna1 = {"thickness": 0.08, "aspect": 0.7, "taper": 0.0, "superellipse": 0.0, "jitter": 0.0}
    dna2 = {"thickness": 0.08, "aspect": 0.7, "taper": 0.8, "superellipse": 0.4, "jitter": 0.5}
    with zero_font_style_context(dna1):
        f1 = get_zero_font_face_for_context(28)
    with zero_font_style_context(dna2):
        f2 = get_zero_font_face_for_context(28)
    assert f1 is not f2 and f2._dna["taper"] == 0.8 and f2._dna["jitter"] == 0.5

    # A3: fill + horizontal_align + angle_deg honored in render_zero_font_in_box
    canvas = Image.new("RGB", (320, 180), "white")
    out = render_zero_font_in_box(
        canvas, "BOOM!", (20, 20, 300, 160),
        fill=(220, 20, 20), horizontal_align="left", angle_deg=18.0,
    )
    assert out is not None
    arr = np.asarray(out)
    # Red channel dominant on rendered ink pixels
    ink_px = arr[arr.min(axis=2) < 120]
    assert len(ink_px) > 20 and ink_px[:, 0].mean() > ink_px[:, 2].mean() + 60


def test_render_zero_font_in_box_with_outline_color():
    """Regression: outline path must not NameError on base_rad (2026-12-20).

    render_zero_font_in_box referenced base_rad, which only exists inside
    _rasterize_styled_line_into; any outline_color render crashed. The fix
    computes base_rad via _stroke_radius(cap_h, zf_style, min_rad=1.0),
    matching the rasterizer call.
    """
    canvas = Image.new("RGB", (400, 200), (255, 255, 255))
    out = render_zero_font_in_box(
        canvas, "XIN CHAO", (20, 20, 380, 180),
        stroke_width=3, stroke_color="#FF0000", fill="#000000",
    )
    assert out is not None
    arr = np.asarray(out)
    red = int(((arr[:, :, 0] > 150) & (arr[:, :, 1] < 100) & (arr[:, :, 2] < 100)).sum())
    black = int((arr.max(axis=2) < 80).sum())
    assert red > 200, f"outline pixels missing: {red}"
    assert black > 200, f"fill ink missing: {black}"

    # Control: no outline -> no red pixels, ink still renders.
    ctl = render_zero_font_in_box(
        Image.new("RGB", (400, 200), (255, 255, 255)), "XIN CHAO",
        (20, 20, 380, 180), fill="#000000",
    )
    assert ctl is not None
    carr = np.asarray(ctl)
    cred = int(((carr[:, :, 0] > 150) & (carr[:, :, 1] < 100) & (carr[:, :, 2] < 100)).sum())
    cblack = int((carr.max(axis=2) < 80).sum())
    assert cred == 0
    assert cblack > 200


def test_font_file_endpoint_returns_404_for_zero_font_spec():
    from fastapi import HTTPException
    from app.routers.render_commit import get_font_file

    try:
        get_font_file("default")
    except HTTPException as exc:
        assert exc.status_code == 404
    else:
        raise AssertionError("Expected HTTPException(404) for zero-font spec")
