from pathlib import Path

import pytest


def test_catalog_contains_comic_categories_and_real_font_files():
    from app.render.font_catalog import load_font_catalog

    catalog = load_font_catalog()
    assert 30 <= len(catalog.records) <= 80
    categories = {record.category for record in catalog.records}
    assert {"dialogue", "emphasis", "thought", "narration", "skill", "sfx", "horror", "romance"} <= categories
    for record in catalog.records:
        assert record.path.is_file(), record.path
        assert record.license_file
        assert (catalog.root / record.license_file).is_file()


def test_font_ids_are_stable_and_legacy_default_resolves():
    from app.render.font_catalog import load_font_catalog, resolve_font_id

    catalog = load_font_catalog()
    ids = [record.id for record in catalog.records]
    assert len(ids) == len(set(ids))
    assert resolve_font_id("default").is_file()
    assert not str(catalog.records[0].as_dict(catalog.root)["path"]).startswith("/")


def test_unknown_font_id_is_rejected():
    from app.render.font_catalog import FontNotFoundError, resolve_font_id

    with pytest.raises(FontNotFoundError):
        resolve_font_id("does-not-exist")


def test_vietnamese_flag_matches_each_fonts_character_map():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_font_catalog import validate

    from app.render.font_catalog import load_font_catalog

    root = load_font_catalog().root
    errors = [error for error in validate(root, root / "font_catalog.json") if "vietnamese" in error]
    assert errors == []


def test_missing_graphemes_use_fallback_without_changing_the_primary_face():
    from PIL import Image

    from app.config import DEFAULT_FONT
    from app.render.text_renderer import font_draws_text, get_font_path, render_text_in_box

    display = get_font_path("thought.comic-neue")
    text = "Không thể kết thúc được"
    assert not font_draws_text(display, text)
    assert font_draws_text(display, "Game over")
    assert font_draws_text(DEFAULT_FONT, text)

    box = (0, 0, 320, 120)
    stats = {}
    drawn = render_text_in_box(Image.new("RGB", (320, 120), "white"), text, box, font_path=display, stats=stats)
    plan = stats["layout_plan"]
    assert plan.font.startswith("@font-cascade:")
    from app.render.font_metrics import get_font_object
    assert get_font_object(plan.font,plan.size).paths[0] == str(display)
    assert font_draws_text(plan.font,text)
    assert "".join("".join(line.split()) for _,_,line in plan.lines) == "".join(text.split())
    assert stats["visible_glyph"] and drawn.getextrema()[0][0] < 255


def test_missing_punctuation_uses_exact_grapheme_when_available():
    from PIL import Image

    from app.render.text_renderer import font_draws_text, get_font_path, render_text_in_box

    narration = get_font_path("narration.mac-dinh-2")
    text = "tạo ra cả một thế giới —"
    assert not font_draws_text(narration, text), "this UTM font draws a notice banner for a missing em dash"
    box = (0, 0, 420, 90)
    stats = {}
    render_text_in_box(Image.new("RGB", (420, 90), "white"), text, box, font_path=narration, stats=stats)
    plan = stats["layout_plan"]
    from app.render.font_metrics import get_font_object
    assert get_font_object(plan.font,plan.size).paths[0] == str(narration)
    assert font_draws_text(plan.font,text)
    assert any("—" in line for _,_,line in plan.lines) and stats["visible_glyph"]


def test_name_brackets_use_fallback_without_losing_original_punctuation():
    from app.render.text_renderer import drawable, font_draws_text, get_font_path

    dialogue = get_font_path("dialogue.mac-dinh-3")
    text = "Nhà cậu là ⟨Ảo Thụ⟩."
    assert not font_draws_text(dialogue, text)
    face, content = drawable(dialogue,text)
    assert content == text
    from app.render.font_metrics import get_font_object
    assert get_font_object(str(face),20).paths[0] == str(dialogue)
    assert font_draws_text(face,text)
