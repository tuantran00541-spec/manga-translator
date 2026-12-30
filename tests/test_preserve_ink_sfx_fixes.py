"""Grand Duke ch2 p15 + ch4 p49 root fixes (2026-12-30).

Preserve regions protect glyph ink, not the rect; SFX without a container
is free lettering with polarity-checked colour and no dialogue size
ceiling; a merged source box defers instead of painting on the wrong
surface; stacked fallback never squeezes text into a side strip.
"""
import numpy as np
from PIL import Image

from app.image_io import encode_mask
from app.preserve_ink import (
    attach_preserve_ink,
    clear_preserve_from_mask,
    preserve_ink_mask,
    restore_preserve_region,
)
from app.region_policy import subtract_regions_from_mask
from app.render._page_renderer_helpers import _protected_boxes, _seed_protected_mask
from app.render.display_lettering import _source_frame
from app.render.page_renderer import render_text_objects
from app.schemas import RenderRequest


def _region_with_ink():
    region = {"x1": 10, "y1": 10, "x2": 110, "y2": 60}
    letters = np.zeros((50, 100), np.uint8)
    letters[10:40, 10:30] = 255  # preserved glyph
    letters[10:40, 60:90] = 255  # neighbouring dialogue inside the rect
    claimed = [((60, 10, 110, 60), np.full((50, 50), 255, np.uint8))]
    assert attach_preserve_ink(region, letters, (10, 10, 110, 60), claimed)
    return region


def test_preserve_ink_excludes_claimed_dialogue():
    region = _region_with_ink()
    ink = preserve_ink_mask(region)
    assert ink is not None
    assert ink[20, 20]  # glyph kept
    assert not ink[20, 70]  # claimed dialogue dropped


def test_restore_pastes_ink_only_not_rect():
    region = _region_with_ink()
    original = np.full((100, 200, 3), 255, np.uint8)
    clean = np.zeros((100, 200, 3), np.uint8)
    restore_preserve_region(clean, original, region)
    assert clean[30, 30].tolist() == [255, 255, 255]  # glyph restored
    assert clean[30, 80].tolist() == [0, 0, 0]  # dialogue not revived
    assert clean[15, 15].tolist() == [0, 0, 0]  # rect background untouched


def test_subtract_and_seed_use_ink_not_rect():
    region = _region_with_ink()
    mask = np.full((100, 200), 255, np.uint8)
    out = subtract_regions_from_mask(mask, [region])
    assert out[30, 30] == 0  # glyph protected from inpaint
    assert out[30, 80] == 255  # dialogue inside rect still erased
    seeded, rect_seeded = _seed_protected_mask((100, 200), [region])
    assert seeded[30, 30] and not seeded[30, 80]
    assert not rect_seeded.any()
    boxes = list(_protected_boxes([region], 200, 100))
    assert boxes == [(20, 20, 40, 50)]  # tight ink bbox, not the rect
    cleared = clear_preserve_from_mask(np.ones((50, 100), bool), 10, 10, [region])
    assert not cleared[20, 20] and cleared[20, 70]


def test_legacy_region_without_ink_still_rect():
    region = {"x1": 0, "y1": 0, "x2": 10, "y2": 10}
    original = np.full((20, 20, 3), 200, np.uint8)
    clean = np.zeros((20, 20, 3), np.uint8)
    restore_preserve_region(clean, original, region)
    assert clean[5, 5].tolist() == [200, 200, 200]


def test_polarity_frame_splits_single_blob():
    letters = np.zeros((200, 300), np.uint8)
    letters[20:180, 20:280] = 255  # one blob: glyph + art
    raw = np.zeros((200, 300, 3), np.uint8)
    raw[60:140, 80:110] = 245  # bright glyph strokes inside dark art
    raw[60:90, 80:220] = 245
    raw[110:140, 190:220] = 245
    frame = _source_frame(letters, raw)
    assert frame is not None
    assert frame.size == (140, 80)


def _obj(oid, role, region, translation, **extra):
    obj = {
        "id": oid, "typography_role": role, "region": region,
        "auto_geometry": dict(region), "auto_generated": True,
        "auto_translation": translation, "translation": translation,
        "origin": "detector", "style": {"color": "auto", "fontSize": "auto"},
    }
    obj.update(extra)
    return obj


def test_sfx_without_container_renders_free_with_resampled_colour():
    # White SFX glyph on dark art, saved palette inverted to near-black
    # by a contaminated letters blob (ch4 p49 xèo).
    raw = Image.new("RGB", (500, 400), (10, 10, 30))
    px = raw.load()
    for x0 in range(100, 400, 60):  # bright glyph strokes on dark art
        for x in range(x0, x0 + 18):
            for y in range(140, 260):
                px[x, y] = (240, 247, 253)
    clean = Image.new("RGB", (500, 400), (10, 10, 30))
    letters = np.zeros((300, 460), np.uint8)
    letters[70:230, 60:400] = 255
    obj = _obj(
        "sfx1", "sfx", {"x1": 20, "y1": 50, "x2": 480, "y2": 350}, "xèo",
        container=None, letter_bounds={"x1": 80, "y1": 120, "x2": 420, "y2": 280},
        letters_mask=encode_mask(letters),
        ocr_color_profile={"source": "raw", "fill": "#020204", "sample_pixels": 1000},
    )
    img = clean.copy()
    verdicts = []
    n = render_text_objects(
        img, RenderRequest(chapter_id="t", page_index=0,
                           translations={"sfx1": "xèo"}),
        [obj], *({} for _ in range(10)), verdicts=verdicts,
        source_image_loader=lambda: raw,
    )
    assert n == 1
    ink = np.abs(np.asarray(img).astype(int) - np.asarray(clean).astype(int)).max(axis=2) > 24
    assert ink.sum() > 500
    # Painted ink is bright (resampled), not the saved near-black.
    assert np.median(np.asarray(img)[ink]) > 150


def test_merged_source_box_defers_to_review():
    # Anchor cluster plus a far secondary cluster of glyph-sized
    # components: two objects in one box (ch4 p49 SFX blob + PLEASE).
    letters = np.zeros((1000, 800), np.uint8)
    letters[50:400, 50:500] = 255  # anchor blob
    for i in range(5):  # far dialogue glyphs
        letters[800:880, 100 + i * 60:140 + i * 60] = 255
    obj = _obj(
        "shout1", "shout", {"x1": 0, "y1": 0, "x2": 800, "y2": 1000},
        "Xin hãy buông ra!", container=None,
        letter_bounds={"x1": 50, "y1": 50, "x2": 500, "y2": 400},
        letters_mask=encode_mask(letters),
    )
    img = Image.new("RGB", (800, 1000), "white")
    verdicts = []
    n = render_text_objects(
        img, RenderRequest(chapter_id="t", page_index=0,
                           translations={"shout1": "Xin hãy buông ra!"}),
        [obj], *({} for _ in range(10)), verdicts=verdicts,
        source_image_loader=lambda: Image.new("RGB", (800, 1000), "white"),
    )
    assert n == 0
    assert verdicts and verdicts[0]["guard"] == "merged_source_box"
    assert verdicts[0]["review"] is True
