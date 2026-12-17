import pytest
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.render.font_catalog import load_font_catalog
from app.render.visual_font_matcher import ink_profile, match_font, similar_profiles, source_ink


def _source(record, text):
    font = ImageFont.truetype(str(record.path), 48)
    image = Image.new('RGB', (650, 120), 'white')
    ImageDraw.Draw(image).text((20, 20), text, font=font, fill='black')
    return np.asarray(image)[:, :, ::-1].copy(), {'region': {'x1': 5, 'y1': 5, 'x2': 620, 'y2': 110}, 'ocr_text': text}


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_source_match_abstains_without_ocr_and_on_noise():
    record = next(r for r in load_font_catalog().records if r.id == 'emphasis.anton')
    raw, obj = _source(record, 'HELLO WORLD')
    assert source_ink(raw, obj) is not None
    assert ink_profile(source_ink(raw, obj)) is not None
    obj['ocr_text'] = ''
    assert match_font(raw, obj, 'Xin chào') is None
    assert match_font(np.zeros_like(raw), {**obj, 'ocr_text': 'HELLO'}, 'Chào') is None


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_source_match_recognises_distinct_font_from_raw():
    record = next(r for r in load_font_catalog().records if r.id == 'emphasis.anton')
    raw, obj = _source(record, 'ULTIMATE SWORD')
    result = match_font(raw, obj, 'THANH KIẾM')
    assert result is not None and result[0] == record.id


def test_group_similarity_rejects_distinct_ink():
    assert similar_profiles((.6, .4, .06), (.65, .45, .07))
    assert not similar_profiles((.6, .4, .06), (.9, .4, .06))
    assert not similar_profiles(None, (.6, .4, .06))


def test_group_respects_manual_and_different_source(monkeypatch):
    from app.render import typography_groups as groups
    monkeypatch.setattr(groups, 'balloon_chambers', lambda mask: (1, 2))
    monkeypatch.setattr(groups, 'owning_chamber', lambda chambers, box: 0 if box[1] < 100 else 1)
    monkeypatch.setattr(groups, 'source_ink', lambda raw, obj: obj['ink'])
    monkeypatch.setattr(groups, 'ink_profile', lambda ink: ink)
    mask = {'kind': 'bubble', 'bbox': [0, 0, 200, 250], 'rows': [[[0, 100]]]}
    def obj(oid, y, ink):
        return {'id': oid, 'region': {'x1': 10, 'y1': y, 'x2': 90, 'y2': y+40},
                'bubble_mask': mask, 'ink': ink}
    a, b = obj('a', 10, (.6, .4, .06)), obj('b', 130, (.65, .43, .07))
    result = {'a': {'font': 'font-a', 'font_selection_mode': 'auto', 'font_match': {}},
              'b': {'font': 'font-b', 'font_selection_mode': 'auto', 'font_match': {}}}
    groups.resolve_groups([a,b], result, np.zeros((1,1,3)))
    assert result['b']['font'] == 'font-a'
    assert result['a']['font_match']['typography_group'] == result['b']['font_match']['typography_group']
    result['b'].update(font='manual', font_selection_mode='user')
    groups.resolve_groups([a,b], result, np.zeros((1,1,3)))
    assert result['b']['font'] == 'manual'


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_snapshot_does_not_override_user_font(monkeypatch):
    from app.routers.render_commit import _resolve_snapshot_fonts
    from app.render import visual_font_matcher
    monkeypatch.setattr(visual_font_matcher, 'match_font', lambda *_: ('emphasis.anton', {'reason': 'source_glyph_match'}))
    page = {'text_objects': [{'id': 'manual', 'style': {'font': 'dialogue.mac-dinh-3'},
                              'font_selection_mode': 'user', 'translation': 'Chào'},
                             {'id': 'auto', 'style': {'font': 'auto'},
                              'font_selection_mode': 'auto', 'translation': 'Chào'}]}
    styles = {'fonts': {}}
    _resolve_snapshot_fonts(page, styles, lambda: np.zeros((10,10,3), dtype=np.uint8))
    assert styles['fonts']['manual'] == 'dialogue.mac-dinh-3'
    assert styles['fonts']['auto'] == 'emphasis.anton'
    assert styles['resolved_fonts']['auto']['font_match']['requested_font'] != 'emphasis.anton'


def test_fallback_faces_rank_by_measured_style(monkeypatch):
    from app.render import visual_font_matcher
    profiles = {'primary': (.6, .4, .05), 'similar': (.61, .41, .05), 'other': (.9, .6, .1)}
    monkeypatch.setattr(visual_font_matcher, 'font_profile', lambda path: profiles[path])
    assert visual_font_matcher.rank_fallbacks('primary', ['other', 'similar']) == ['similar', 'other']


def test_distinct_chamber_outlines_require_verified_common_balloon(monkeypatch):
    from app.render import typography_groups as groups
    mask_a = {'kind': 'bubble', 'bbox': [0, 0, 100, 100], 'rows': [[[0, 100]]]}
    mask_b = {'kind': 'bubble', 'bbox': [100, 0, 200, 100], 'rows': [[[0, 100]]]}
    common = {'kind': 'bubble', 'bbox': [0, 0, 200, 100], 'rows': [[[0, 200]]]}
    a = {'id': 'a', 'region': {'x1': 10, 'y1': 10, 'x2': 80, 'y2': 80}, 'bubble_mask': mask_a}
    b = {'id': 'b', 'region': {'x1': 120, 'y1': 10, 'x2': 180, 'y2': 80}, 'bubble_mask': mask_b}
    def results():
        return {key: {'font': font, 'font_selection_mode': 'auto', 'font_match': {}}
                for key, font in [('a', 'font-a'), ('b', 'font-b')]}
    monkeypatch.setattr(groups, 'balloon_chambers', lambda mask: (1, 2))
    monkeypatch.setattr(groups, 'owning_chamber', lambda chambers, box: 0 if box[0] < 100 else 1)
    monkeypatch.setattr(groups, 'source_ink', lambda *_: None)
    monkeypatch.setattr(groups, 'ink_profile', lambda _: (.6, .4, .06))
    monkeypatch.setattr(groups, 'verified_outline', lambda *args: None)
    resolved = results()
    groups.resolve_groups([a, b], resolved, np.zeros((1,1,3)), clean=object())
    assert resolved['b']['font'] == 'font-b'
    monkeypatch.setattr(groups, 'verified_outline', lambda *args: common)
    resolved = results()
    groups.resolve_groups([a, b], resolved, np.zeros((1,1,3)), clean=object())
    assert resolved['b']['font'] == 'font-a'


def test_multichamber_group_uses_one_font_even_if_model_roles_differ(monkeypatch):
    from app.render import typography_groups as groups
    mask = {"kind": "bubble", "bbox": [0, 0, 200, 300], "rows": [[[0, 100]]]}
    monkeypatch.setattr(groups, "balloon_chambers", lambda _: (1, 2, 3))
    monkeypatch.setattr(groups, "owning_chamber", lambda _, bounds: bounds[1] // 100)
    monkeypatch.setattr(groups, "source_ink", lambda raw, obj: obj["ink"])
    monkeypatch.setattr(groups, "ink_profile", lambda ink: ink)
    objs = [{"id": str(i), "region": {"x1": 10, "y1": i*100, "x2": 90, "y2": i*100+40},
             "bubble_mask": mask, "ink": (.6, .4, .06), "typography_role": role}
            for i, role in enumerate(("dialogue", "shout", "thought"))]
    resolved = {str(i): {"font": f"font-{i}", "font_selection_mode": "auto", "font_match": {}}
                for i in range(3)}
    groups.resolve_groups(objs, resolved, np.zeros((1, 1, 3)))
    assert {item["font"] for item in resolved.values()} == {"font-0"}


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_non_latin_source_uses_style_match_when_no_exact_glyph_match(monkeypatch):
    from app.render import visual_font_matcher as matcher
    raw = np.zeros((100, 100, 3), dtype=np.uint8)
    ink = np.ones((20, 30), dtype=np.uint8)
    monkeypatch.setattr(matcher, "source_ink", lambda *_: ink)
    monkeypatch.setattr(matcher, "ink_profile", lambda _: (.5, .5, .06, 1.5, 0.))
    monkeypatch.setattr(matcher, "font_draws_text", lambda path, text: text == "Chào bạn")
    monkeypatch.setattr(matcher, "_style_match", lambda profile, obj, text: ("dialogue.mac-dinh-3", {"reason": "source_style_match"}))
    obj = {"ocr_text": "안녕하세요", "region": {"x1": 0, "y1": 0, "x2": 100, "y2": 100}}
    assert matcher.match_font(raw, obj, "Chào bạn")[1]["reason"] == "source_style_match"


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_series_prior_requires_matching_local_style_and_target_glyphs(monkeypatch):
    from app.render import visual_font_matcher as matcher
    profile = (.6, .4, .06, 1.5, .01)
    prior = {"vi:dialogue:bubble": {"font": "emphasis.anton", "profile": list(profile), "samples": 4}}
    monkeypatch.setattr(matcher, "source_ink", lambda *_: None)
    monkeypatch.setattr(matcher, "ink_profile", lambda _: profile)
    monkeypatch.setattr(matcher, "font_draws_text", lambda *_: True)
    assert matcher.match_series_prior(None, {}, "Chào", prior)[0] == "emphasis.anton"
    assert matcher.match_series_prior(None, {"typography_role": "shout"}, "Chào", prior) is None
    monkeypatch.setattr(matcher, "ink_profile", lambda _: (.9, .4, .06, 1.5, .01))
    assert matcher.match_series_prior(None, {}, "Chào", prior) is None
    monkeypatch.setattr(matcher, "ink_profile", lambda _: profile)
    monkeypatch.setattr(matcher, "font_draws_text", lambda *_: False)
    assert matcher.match_series_prior(None, {}, "Chào", prior) is None


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_multiline_bubble_crawls_and_matches_exact_core_font():
    from app.render.visual_font_matcher import CORE_AUTO_MATCH_FONTS, match_font

    catalog = {r.id: r for r in load_font_catalog().records}
    for fid in ("dialogue.mac-dinh-3", "emphasis.anton", "sfx.baloo-2", "skill.playfair-display-sc"):
        font = ImageFont.truetype(str(catalog[fid].path), 40)
        image = Image.new("RGB", (460, 220), "white")
        draw = ImageDraw.Draw(image)
        lines = ["YOU'VE ONLY", "GOT THREE", "POINTS?!"]
        for idx, ln in enumerate(lines):
            draw.text((24, 18 + idx * 58), ln, font=font, fill="black")
        raw = np.asarray(image)[:, :, ::-1].copy()
        obj = {
            "region": {"x1": 10, "y1": 10, "x2": 450, "y2": 210},
            "source_read": "YOU'VE ONLY GOT THREE POINTS?!",
        }
        result = match_font(raw, obj, "Cậu chỉ còn ba điểm thôi sao?!")
        assert result is not None, f"expected match for {fid}"
        winner, meta = result
        assert winner in CORE_AUTO_MATCH_FONTS
        assert winner == fid, f"expected {fid}, got {winner} ({meta})"
        assert meta["reason"] == "source_glyph_match"
        assert meta["score"] >= 0.75
        assert meta["crawled_words"] >= 2


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_saturated_blue_ui_panel_matches_anton_and_never_picks_pruned_fonts():
    from app.render.visual_font_matcher import CORE_AUTO_MATCH_FONTS, match_font

    record = next(r for r in load_font_catalog().records if r.id == "emphasis.anton")
    font = ImageFont.truetype(str(record.path), 44)
    # Bright blue UI panel with white text (failed flat_background_ink in legacy matcher)
    image = Image.new("RGB", (520, 170), (24, 132, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle([12, 12, 508, 158], outline=(255, 255, 255), width=3)
    draw.text((34, 30), "CASH EXCHANGES", font=font, fill=(255, 255, 255))
    draw.text((34, 92), "REGISTERED", font=font, fill=(255, 255, 255))
    raw = np.asarray(image)[:, :, ::-1].copy()
    obj = {
        "region": {"x1": 10, "y1": 10, "x2": 510, "y2": 160},
        "source_read": "CASH EXCHANGES REGISTERED",
    }
    result = match_font(raw, obj, "Điểm trao đổi đã đăng ký")
    assert result is not None
    winner, meta = result
    assert winner == "emphasis.anton"
    assert winner in CORE_AUTO_MATCH_FONTS
    assert meta["reason"] == "source_glyph_match"


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_italicized_dialogue_sets_source_italic_without_bangers_hijack():
    from app.render.visual_font_matcher import CORE_AUTO_MATCH_FONTS, match_font

    record = next(r for r in load_font_catalog().records if r.id == "dialogue.mac-dinh-3")
    font = ImageFont.truetype(str(record.path), 42)
    image = Image.new("RGB", (540, 170), "white")
    draw = ImageDraw.Draw(image)
    draw.text((55, 24), "PREPARED", font=font, fill="black")
    draw.text((55, 88), "CONTROVERSY", font=font, fill="black")
    # Shear right (~12 deg italic slant) just like italic comic lettering
    slanted = image.transform(image.size, Image.Transform.AFFINE, (1.0, 0.22, -16.0, 0.0, 1.0, 0.0), fillcolor="white")
    raw = np.asarray(slanted)[:, :, ::-1].copy()
    obj = {
        "region": {"x1": 10, "y1": 10, "x2": 530, "y2": 160},
        "source_read": "PREPARED CONTROVERSY",
    }
    result = match_font(raw, obj, "Tranh cãi đã chuẩn bị sẵn")
    assert result is not None
    winner, meta = result
    assert winner == "dialogue.mac-dinh-3"
    assert winner in CORE_AUTO_MATCH_FONTS
    assert meta["source_italic"] is True
    assert meta["source_shear"] >= 0.12


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_mismatched_ocr_text_abstains_cleanly():
    from app.render.visual_font_matcher import match_font

    record = next(r for r in load_font_catalog().records if r.id == "emphasis.anton")
    raw, obj = _source(record, "ULTIMATE SWORD")
    # Short / grossly mismatched OCR text for the rendered pixels -> must abstain instead of guessing
    obj["source_read"] = "XYZ"
    obj["ocr_text"] = ""
    assert match_font(raw, obj, "Xin chào") is None
    obj["source_read"] = "SUPERLONGCOMPLETELYWRONGTEXTSTRING"
    assert match_font(raw, obj, "Xin chào") is None
    # Non-text geometric bars with plausible OCR text -> must abstain instead of guessing
    bars = np.full((120, 420, 3), 255, dtype=np.uint8)
    for x in range(30, 390, 45):
        bars[25:95, x:x + 14] = 0
    assert match_font(bars, {"region": {"x1": 5, "y1": 5, "x2": 415, "y2": 115}, "source_read": "HELLO WORLD"}, "Xin chào") is None


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_mixed_script_source_routes_to_style_match(monkeypatch):
    from app.render import visual_font_matcher as matcher

    raw = np.zeros((100, 100, 3), dtype=np.uint8)
    ink = np.ones((20, 30), dtype=np.uint8)
    monkeypatch.setattr(matcher, "source_ink", lambda *_: ink)
    monkeypatch.setattr(matcher, "ink_profile", lambda _: (0.5, 0.5, 0.06, 1.5, 0.0))
    monkeypatch.setattr(matcher, "_style_match", lambda profile, obj, text: ("narration.mac-dinh-2", {"reason": "source_style_match"}))
    # Mixed Korean + English ("SKILL: 파이어볼" has 5 Latin chars out of 9 alpha chars -> not Latin-dominant)
    obj = {"source_read": "SKILL: 파이어볼", "region": {"x1": 0, "y1": 0, "x2": 100, "y2": 100}}
    result = matcher.match_font(raw, obj, "Kỹ năng cầu lửa")
    assert result is not None and result[1]["reason"] == "source_style_match"


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_glyph_cache_stores_only_thread_safe_primitives():
    from app.render.font_catalog import font_file_revision
    from app.render.glyph_crawler import _calibrated_font_metrics

    record = next(r for r in load_font_catalog().records if r.id == "emphasis.anton")
    metrics = _calibrated_font_metrics(str(record.path), font_file_revision(record.path))
    assert len(metrics) == 3
    assert isinstance(metrics[0], int) and isinstance(metrics[1], int) and isinstance(metrics[2], float)


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_source_ink_handles_bgra_four_channel_ui_panel():
    from app.render.visual_font_matcher import match_font

    record = next(r for r in load_font_catalog().records if r.id == "emphasis.anton")
    font = ImageFont.truetype(str(record.path), 44)
    image = Image.new("RGBA", (420, 120), (24, 132, 232, 255))
    ImageDraw.Draw(image).text((24, 28), "REGISTERED", font=font, fill=(255, 255, 255, 255))
    bgra = np.asarray(image)[:, :, [2, 1, 0, 3]].copy()
    obj = {"region": {"x1": 8, "y1": 8, "x2": 412, "y2": 112}, "source_read": "REGISTERED"}
    result = match_font(bgra, obj, "Đã đăng ký")
    assert result is not None and result[0] == "emphasis.anton"


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_page_stabilizer_unifies_soft_dialogue_bubbles_preferring_mac_dinh_3():
    from app.routers.render_commit import _stabilize_dialogue_bubble_fonts

    objs = [
        {"id": "b1", "container": "bubble", "typography_role": "dialogue", "translation": "Xin chào."},
        {"id": "b2", "container": "bubble", "typography_role": "dialogue", "translation": "Đi thôi."},
        {"id": "b3", "container": "bubble", "typography_role": "dialogue", "translation": "Cẩn thận đấy!"},
        {"id": "b4", "container": "bubble", "typography_role": "dialogue", "translation": "Tôi chọn tay."},
    ]
    resolved = {
        "b1": {"font": "dialogue.mac-dinh-3", "font_selection_mode": "auto",
               "font_match": {"reason": "source_glyph_match", "margin": 0.14}},
        # Low-margin noisy guess -> should stabilize to dominant mac-dinh-3
        "b2": {"font": "emphasis.anton", "font_selection_mode": "auto",
               "font_match": {"reason": "source_glyph_match", "margin": 0.015}},
        # High-margin decisive match (genuinely different raw font) -> preserved!
        "b3": {"font": "narration.lora", "font_selection_mode": "auto",
               "font_match": {"reason": "source_glyph_match", "margin": 0.12}},
        # Explicit user selection -> never touched!
        "b4": {"font": "emphasis.bangers", "font_selection_mode": "user",
               "font_match": {"reason": "explicit_user_selection"}},
    }
    _stabilize_dialogue_bubble_fonts(objs, resolved)
    assert resolved["b1"]["font"] == "dialogue.mac-dinh-3"
    assert resolved["b2"]["font"] == "dialogue.mac-dinh-3"
    assert resolved["b2"]["font_match"]["reason"] == "page_dialogue_consistency"
    assert resolved["b3"]["font"] == "narration.lora"
    assert resolved["b4"]["font"] == "emphasis.bangers"



