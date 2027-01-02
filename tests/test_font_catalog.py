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


def test_missing_ttf_is_not_treated_as_zero_font_and_unsupported_script_raises(tmp_path):
    from app.render.font_metrics import get_font_object
    from app.render.text_renderer import drawable

    missing = tmp_path / "does_not_exist.ttf"
    with pytest.raises(FileNotFoundError):
        get_font_object(str(missing), 24)

    with pytest.raises(ValueError, match="Zero-Font does not cover"):
        drawable("zero-font://auto", "สวัสดี")
