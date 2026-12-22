"""Genre-menu selection, injection, and budget tests (2026-12-21).

Measured evidence (prototype): murim terse D2 1.0 vs T-menu 3.5 (BB ch.2),
manga terse D2 1.0 vs 5.5 (WHA ch.2). New genre menus ship UNMEASURED;
these tests pin selection plumbing, menu content law, and the
replacement (not append) prompt budget.
"""
from app.translation import genre_menus, prompts
from app.translation.genre_menus import (
    CORE_MENU, GENRE_MENUS, MANGA_MENU, MURIM_MENU, TICK_SPEC,
    menu_block, parse_genre, select_genre,
)
from app.translation.waterfall_session import WaterfallItem, parse_l4_translations


def test_manga_always_gets_universal_menu():
    for setting in (None, "murim", "game", "modern"):
        assert select_genre(setting, None, "manga") == "manga"
    assert select_genre("murim", "hunter-gate", "manga") == "manga"
    assert MANGA_MENU.count("[MG") == 3


def test_series_genre_override_beats_setting():
    assert select_genre("modern", "regression", "manhwa") == "regression"
    assert select_genre("game", "sports-game", "manhwa") == "sports-game"
    assert select_genre("murim", "hunter", "manhwa") == "hunter-gate"


def test_setting_mapping_covers_every_setting():
    for setting, genre in genre_menus.SETTING_TO_GENRE.items():
        assert genre in GENRE_MENUS, setting
        assert select_genre(setting, None, "manhwa") == genre
    assert set(genre_menus.SETTING_TO_GENRE) == set(prompts.SETTING_REGISTERS)


def test_unknown_falls_back_to_generic_webtoon():
    assert select_genre(None, None, "manhwa") == "generic-webtoon"
    assert select_genre("nonsense", "nonsense", "manhwa") == "generic-webtoon"
    assert parse_genre("nonsense") is None
    assert parse_genre(" Hunter_Gate ") == "hunter-gate"


def test_every_genre_menu_is_terse_bullets_with_lock():
    for key, menu in GENRE_MENUS.items():
        lines = [ln for ln in menu.splitlines() if ln.startswith("[")]
        assert 3 <= len(lines) <= 7, key
        for ln in lines:
            assert "☐" in ln, (key, ln)
            assert len(ln) <= 140, (key, ln)
    for key in ("murim", "hunter-gate", "regression", "royal-romance",
                "modern-action", "apocalypse", "sports-game"):
        assert "zero flips" in GENRE_MENUS[key], key


def test_murim_menu_keeps_measured_bans():
    for word in ("tớ", "cậu", "bạn", "mình", "tôi"):
        assert word in MURIM_MENU
    assert "sư phụ never thầy" in MURIM_MENU
    assert "person name" in MURIM_MENU and "Latin/HV" in MURIM_MENU


def test_tick_spec_has_no_hardcoded_manga_ids():
    assert "(MG2)" not in TICK_SPEC
    assert "(MG3)" not in TICK_SPEC


def test_rulebook_replaces_register_with_menu():
    book = prompts.shared_rulebook("vi", "murim")
    assert "GENRE MENU (murim)" in book
    assert MURIM_MENU in book
    assert CORE_MENU in book
    assert TICK_SPEC in book
    assert prompts.setting_register("murim") not in book
    assert prompts.HAN_VIET_NAME_RULE in book


def test_rulebook_manga_format_gets_manga_menu():
    book = prompts.shared_rulebook("vi", "murim", comic_format="manga")
    assert MANGA_MENU in book
    assert MURIM_MENU not in book


def test_rulebook_series_genre_and_tick_off():
    book = prompts.shared_rulebook("vi", "modern", genre="regression")
    assert "GENRE MENU (regression)" in book
    qa = prompts.shared_rulebook("vi", "modern", genre="regression", tick=False)
    assert "GENRE MENU (regression)" in qa
    assert TICK_SPEC not in qa


def test_rulebook_non_vietnamese_has_no_menu():
    book = prompts.shared_rulebook("en", "murim")
    assert "GENRE MENU" not in book
    assert MURIM_MENU not in book


def test_menu_replacement_stays_within_budget():
    # Menu replaces the REGISTER line; the whole vi rulebook must stay
    # within the plain rulebook + one terse menu block (no append bloat).
    for genre in GENRE_MENUS:
        block = menu_block(genre)
        assert len(block) <= 1400, genre
    plain = prompts.shared_rulebook("en", "murim")
    vi = prompts.shared_rulebook("vi", "murim")
    assert len(vi) - len(plain) <= len(prompts.HAN_VIET_NAME_RULE) + 1500


def test_l4_parser_tolerates_menu_tick_key():
    chunk = [WaterfallItem(seq=901, page_index=0, obj_id="a",
                           region={"x1": 0, "y1": 0, "x2": 10, "y2": 10},
                           sig="s", raw_text="RUN!", kind="speech")]
    res = {"901": "CHẠY ĐI!", "menu": [{"id": "C1", "done": True, "evidence": [901]}]}
    assert parse_l4_translations(res, chunk) == {"901": "CHẠY ĐI!"}
