from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.config import DEFAULT_FONT
from app.render.font_metrics import get_font_object, MAX_RASTER_FONT_PX
from app.render.page_renderer import _rank_renders, _ink_inside_placement, _object_translation
from app.render.text_fitting import _fits
from app.render.text_renderer import render_text_in_box
from app.routers.export import _normalized_core_range, _validate_stitch_group
from app.render.identity import render_input_signature
from fastapi import HTTPException


def test_rank_preserves_uncorrected_alternative():
    a = (1, 0, None, {"attempt_box": (0, 0, 10, 10), "fit_box": (0, 0, 10, 10)})
    b = (1, 1, None, {"attempt_box": (0, 0, 10, 10), "fit_box": (0, 0, 20, 10)})
    assert _rank_renders([a, b]) == [b, a]


def test_empty_diff_is_not_contained_ink():
    assert not _ink_inside_placement(np.zeros((10, 10), dtype=bool), None, (0, 0, 10, 10), None)


def test_white_on_white_is_not_visible_glyph():
    image = Image.new("RGB", (300, 150), "white")
    stats = {}
    render_text_in_box(image, "Hello", (10, 10, 290, 140), font_path=DEFAULT_FONT,
                       font_size=24, fill="#ffffff", stroke_width=0, adapt_contrast=False, stats=stats)
    assert stats["visible_glyph"] is False


def test_font_allocation_has_hard_limit():
    with pytest.raises(ValueError, match="raster limit"):
        get_font_object(str(DEFAULT_FONT), MAX_RASTER_FONT_PX + 1)


def test_long_token_can_wrap_without_losing_characters():
    draw = ImageDraw.Draw(Image.new("RGB", (300, 300)))
    source = "INTERNATIONALORGANIZATION"
    fits, lines = _fits(draw, source, 110, 260, str(DEFAULT_FONT), 20, 0)
    assert fits and len(lines) > 1
    assert "".join(lines) == source


def test_explicit_empty_translation_overrides_old_text():
    assert _object_translation(SimpleNamespace(translations={"a": ""}), {"id": "a", "translation": "Old"}) == ""


def test_stitch_offset_must_match_even_when_lengths_match():
    item = {"slice_index": 0, "page_index": 0, "source_height": 100, "source_core_range": (0, 100),
            "source_y1": 0, "core_range": (1, 101)}
    with pytest.raises(HTTPException, match=""):
        _validate_stitch_group(0, [item])
    with pytest.raises(ValueError, match="outside"):
        _normalized_core_range(100, (0, 101))


def test_physical_core_invalidates_cache(tmp_path):
    base = tmp_path / "base.png"
    Image.new("RGB", (10, 20)).save(base)
    page = {"original": str(base), "stitch_core": {"source_y1": 0, "core_y1": 0, "core_y2": 20}}
    manifest = {"pages": [page]}
    signature = render_input_signature(manifest, 0)
    page["stitch_core"]["core_y1"] = 1
    assert render_input_signature(manifest, 0) != signature


def test_tiny_mask_overlap_is_not_a_valid_frame():
    from app.render.text_renderer import _mask_frame_coherent
    mask = {"kind": "bubble", "bbox": [0, 0, 100, 100]}
    assert _mask_frame_coherent(mask, (99, 99, 199, 199), (200, 200)) is None
    assert _mask_frame_coherent(mask, (20, 20, 80, 80), (200, 200)) == (0, 0, 100, 100)


def test_inscribed_rectangle_can_use_the_narrower_persistent_interval():
    from app.detector.bubble_mask import mask_inscribed_rect
    rows = [[[0, 50], [60, 90]] if i % 2 else [[60, 90], [100, 155]] for i in range(24)]
    assert mask_inscribed_rect({"bbox": [0, 0, 160, 240], "rows": rows}) == (60, 0, 90, 240)
    assert mask_inscribed_rect({"bbox": [0, 0, 160, 240], "rows": [[] for _ in range(24)]}) == (0, 0, 0, 0)


def test_projection_rejects_extreme_anisotropy():
    from app.render.lettering_plane import projection_is_readable
    assert projection_is_readable(np.eye(3), (100, 100))
    assert not projection_is_readable(np.diag([10., 1., 1.]), (100, 100))


def test_glyph_mask_can_measure_isoluminant_letters():
    from app.render.source_size import source_cap_from_mask
    mask = np.zeros((50, 100), dtype=np.uint8)
    for x in (10, 35, 60):
        mask[10:30, x:x+8] = 255
    assert source_cap_from_mask(mask) == 20


def test_ink_patch_roundtrips_pixels_without_retaining_a_whole_page():
    from app.render.page_renderer import InkPatch
    base = Image.new("RGB", (100, 100), "white")
    candidate = base.copy()
    candidate.putpixel((10, 15), (0, 0, 0))
    patch = InkPatch.capture(base, candidate, {})
    assert patch.pixels.size == (1, 1)
    recovered, mask, box = patch.materialize(base)
    assert np.array_equal(np.asarray(recovered), np.asarray(candidate))
    assert mask.sum() == 1 and box == (10, 15, 11, 16)


def test_alpha_footprint_is_retained_even_when_colour_matches_background():
    from app.render.page_renderer import _candidate_footprint
    base = Image.new("RGB", (20, 20), "white")
    candidate = base.copy()
    candidate.putpixel((3, 3), (0, 0, 0))
    mask, box = _candidate_footprint(base, candidate, {"raster_footprint": ((2, 2, 5, 5), np.ones((3, 3), dtype=bool))})
    assert box == (2, 2, 5, 5) and mask.sum() == 9


def test_free_text_surface_does_not_expand_across_artwork():
    from app.render.placement import free_text_surface
    image = Image.new("RGB", (180, 100), "white")
    ImageDraw.Draw(image).rectangle((100, 0, 179, 99), fill="black")
    _, safe = free_text_surface(image, (0, 0, 180, 100), (25, 30, 65, 70))
    assert safe[50, 85] and not safe[50, 140]


def test_raster_interior_respects_pixel_spans_not_just_coarse_bands():
    from app.render.composition import _interior
    mask = {"kind": "bubble", "bbox": [0, 0, 24, 24],
            "rows": [[[0, 24]] for _ in range(24)],
            "pixel_spans": [[0, 11, [[0,24]]], [11,12,[[0,8],[16,24]]], [12,24,[[0,24]]]]}
    interior = _interior((0,0,24,24), mask, False)
    assert interior[10,12] and not interior[11,12] and interior[12,12]


def test_successful_candidate_clears_previous_invisible_candidate_review(monkeypatch):
    from app.render import page_renderer
    from app.schemas import RenderRequest

    original_rank = page_renderer._rank_renders

    def with_invisible_first(rendered):
        ranked = list(original_rank(rendered))
        first = ranked[0]
        rejected = (*first[:3], {**first[3], "visible_glyph": False})
        return [rejected, *ranked]

    monkeypatch.setattr(page_renderer, "_rank_renders", with_invisible_first)
    image = Image.new("RGB", (400, 200), "white")
    obj = {"id": "a", "region": {"x1": 20, "y1": 20, "x2": 380, "y2": 180},
           "translation": "Xin chào!", "style": {"color": "#000000"}}
    req = RenderRequest(chapter_id="review", page_index=0, translations={"a": obj["translation"]})
    verdicts = []
    count = page_renderer.render_text_objects(image, req, [obj], *({} for _ in range(10)), verdicts=verdicts)

    assert count == 1
    assert verdicts[0]["guard"] == "clear"
    assert not verdicts[0].get("review")
