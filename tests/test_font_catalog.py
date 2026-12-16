import pytest


def test_zero_font_catalog_has_no_bundled_ttf_and_exposes_zero_font():
    from app.render.font_catalog import load_font_catalog
    from app.render.font_metrics import list_available_fonts
    from app.render.zero_font import ZERO_FONT_ID, ZERO_FONT_SFX_ID

    catalog = load_font_catalog()
    assert catalog.records == ()
    assert not list(catalog.root.glob("**/*.ttf"))
    assert not list(catalog.root.glob("**/*.otf"))

    ids = {item["id"] for item in list_available_fonts()}
    assert {"default", ZERO_FONT_ID, ZERO_FONT_SFX_ID} <= ids


def test_unknown_font_id_is_rejected():
    from app.render.font_catalog import FontNotFoundError, resolve_font_id

    with pytest.raises(FontNotFoundError):
        resolve_font_id("does-not-exist")


def test_zero_font_draws_vietnamese_and_punctuation_without_ttf():
    from PIL import Image

    from app.render.font_catalog import ZERO_FONT_SPEC, resolve_font_id
    from app.render.text_renderer import drawable, font_draws_text, render_text_in_box

    font_spec = resolve_font_id("default")
    assert font_spec == ZERO_FONT_SPEC
    for text in (
        "Không thể kết thúc được",
        "tạo ra cả một thế giới —",
        "Nhà cậu là ⟨Ảo Thụ⟩.",
    ):
        assert font_draws_text(font_spec, text)
        face, content = drawable(font_spec, text)
        assert face == ZERO_FONT_SPEC
        assert content == text
        stats: dict = {}
        drawn = render_text_in_box(Image.new("RGB", (360, 120), "white"), text, (0, 0, 360, 120), stats=stats)
        assert stats["visible_glyph"] and drawn.getextrema()[0][0] < 255


def test_missing_ttf_is_not_treated_as_zero_font_and_unsupported_script_raises(tmp_path):
    from app.render.font_metrics import get_font_object
    from app.render.text_renderer import drawable

    missing = tmp_path / "does_not_exist.ttf"
    with pytest.raises(FileNotFoundError):
        get_font_object(str(missing), 24)

    with pytest.raises(ValueError, match="Zero-Font does not cover"):
        drawable("zero-font://auto", "สวัสดี")
