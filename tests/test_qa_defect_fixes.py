from __future__ import annotations

import pytest
import cv2
import numpy as np

from app.detector.boxes import BubbleBox
from app.detector.bubble_mask import derive_bubble_mask
from app.detector.kiuyha_detector import _attach_bubble_masks, _attach_solo_obbs
from app.detector.mask_builder import (
    HARNESS_BUBBLE_RIM_GUARD_ENV,
    bubble_rim_guard_enabled,
    build_mask,
)
from app.render.visual_font_matcher import (
    PLAIN_NARRATION_EXCLUDED_FONTS,
    _excluded_fonts_for_object,
)
from app.routers.render_commit import _stabilize_narration_box_fonts


def _make_large_bubble_with_tail():
    img = np.full((420, 480, 3), 180, dtype=np.uint8)
    cv2.ellipse(img, (240, 190), (160, 130), 0, 0, 360, (255, 255, 255), -1)
    pts = np.array([[210, 305], [260, 310], [220, 380]], np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255))
    cv2.ellipse(img, (240, 190), (160, 130), 0, 0, 360, (15, 15, 15), 5)
    cv2.polylines(img, [pts], False, (15, 15, 15), 5)
    cv2.fillPoly(img, [np.array([[216, 295], [254, 300], [235, 340]], np.int32)], (255, 255, 255))
    rim_mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 60
    cv2.putText(img, "WAIT A", (120, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    cv2.putText(img, "SECOND!", (125, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    text_mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 60) & ~rim_mask
    return img, rim_mask, text_mask


def test_harness_rim_guard_env_ablation_switch(monkeypatch):
    monkeypatch.delenv(HARNESS_BUBBLE_RIM_GUARD_ENV, raising=False)
    assert bubble_rim_guard_enabled(False) is False
    assert bubble_rim_guard_enabled(True) is True

    monkeypatch.setenv(HARNESS_BUBBLE_RIM_GUARD_ENV, "1")
    assert bubble_rim_guard_enabled(False) is True

    monkeypatch.setenv(HARNESS_BUBBLE_RIM_GUARD_ENV, "0")
    assert bubble_rim_guard_enabled(True) is False


def test_large_bubble_rim_barrier_blocks_rim_erosion_and_preserves_core(monkeypatch):
    monkeypatch.delenv(HARNESS_BUBBLE_RIM_GUARD_ENV, raising=False)
    img, rim_mask, text_mask = _make_large_bubble_with_tail()
    bx1, by1, bx2, by2 = 75, 55, 405, 345
    ctd_mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    ctd_mask[text_mask[by1:by2, bx1:bx2]] = 255
    ctd_mask = cv2.dilate(ctd_mask, np.ones((75, 75), np.uint8))
    letters = text_mask[by1:by2, bx1:bx2].astype(np.uint8) * 255

    box = BubbleBox(bx1, by1, bx2, by2, 0.95, ctd_mask, safe_to_inpaint=True, letters=letters)
    _attach_bubble_masks(img, [box])
    assert box.bubble_mask["kind"] == "bubble"

    mask_off = build_mask(img.shape[:2], [box], img, clamp_compact_bubbles=False)
    mask_on = build_mask(img.shape[:2], [box], img, clamp_compact_bubbles=True)

    rim_hit_off = int(np.count_nonzero((mask_off > 127) & rim_mask))
    rim_hit_on = int(np.count_nonzero((mask_on > 127) & rim_mask))
    core_on = float(np.count_nonzero((mask_on > 127) & text_mask)) / float(np.count_nonzero(text_mask))

    assert rim_hit_off == 0  # rim barrier decoupled from clamp 2026-12-28
    assert rim_hit_on == 0
    assert core_on == 1.0


def test_rim_barrier_aborts_when_letters_core_exceeds_bubble_mask(monkeypatch):
    monkeypatch.delenv(HARNESS_BUBBLE_RIM_GUARD_ENV, raising=False)
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    # Bubble covers [50..150, 50..150], but letters span [100..220, 80..120] -> <85% inside
    bmask = {
        "bbox": [50, 50, 150, 150],
        "cx": 100,
        "cy": 100,
        "rows": [[[4, 96]] for _ in range(24)],
        "kind": "bubble",
    }
    mask = np.zeros((60, 160), dtype=np.uint8)
    mask[10:50, 10:150] = 255
    letters = np.zeros((60, 160), dtype=np.uint8)
    letters[20:40, 20:140] = 255  # 70px outside bubble_mask
    box = BubbleBox(80, 70, 240, 130, 0.95, mask, safe_to_inpaint=True, letters=letters, bubble_mask=bmask)

    built = build_mask(img.shape[:2], [box], img, clamp_compact_bubbles=True)
    # Must not truncate the letters outside x=150
    assert np.all(built[90:110, 160:215] > 127)


def test_closed_bubble_exempt_from_solo_obb_while_slanted_free_text_kept():
    img, _, text_mask = _make_large_bubble_with_tail()
    bx1, by1, bx2, by2 = 75, 55, 405, 345
    letters = text_mask[by1:by2, bx1:bx2].astype(np.uint8) * 255
    box = BubbleBox(bx1, by1, bx2, by2, 0.95, letters.copy(), safe_to_inpaint=True, letters=letters)
    _attach_bubble_masks(img, [box])
    _attach_solo_obbs([box])
    assert box.bubble_mask["kind"] == "bubble"
    assert box.obb is None

    free_img = np.full((300, 400, 3), 255, dtype=np.uint8)
    slanted_letters = np.zeros((160, 220), dtype=np.uint8)
    for i in range(6):
        cv2.rectangle(slanted_letters, (20 + i * 26, 15 + i * 18), (36 + i * 26, 35 + i * 18), 255, -1)
    sbox = BubbleBox(80, 70, 300, 230, 0.9, slanted_letters, safe_to_inpaint=True, letters=slanted_letters)
    _attach_bubble_masks(free_img, [sbox])
    _attach_solo_obbs([sbox])
    assert sbox.bubble_mask["kind"] == "rect"
    assert sbox.obb is not None


def test_short_text_closed_bubble_derives_bubble_mask_without_white_page_flood_leak():
    short_img = np.full((600, 600, 3), 240, dtype=np.uint8)
    cv2.ellipse(short_img, (300, 300), (110, 90), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(short_img, (300, 300), (110, 90), 0, 0, 360, (10, 10, 10), 3)
    cv2.putText(short_img, "OK!", (275, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    bm_short = derive_bubble_mask(short_img, (272, 286, 328, 314))
    assert bm_short["kind"] == "bubble"
    assert bm_short["bbox"][0] <= 200 and bm_short["bbox"][2] >= 400

    free_img = np.full((600, 600, 3), 255, dtype=np.uint8)
    cv2.putText(free_img, "OK!", (275, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    bm_free = derive_bubble_mask(free_img, (272, 286, 328, 314))
    assert bm_free["kind"] == "rect"


def test_plain_narration_pool_excludes_shout_and_sfx_display_fonts():
    assert _excluded_fonts_for_object({"typography_role": "narration", "container": "box"}) == PLAIN_NARRATION_EXCLUDED_FONTS
    assert _excluded_fonts_for_object({"typography_role": "caption", "container": "free"}) == PLAIN_NARRATION_EXCLUDED_FONTS
    assert _excluded_fonts_for_object({"typography_role": "", "container": "box"}) == PLAIN_NARRATION_EXCLUDED_FONTS
    assert _excluded_fonts_for_object({"typography_role": "shout", "container": "spiky"}) == frozenset()
    assert _excluded_fonts_for_object({"typography_role": "sfx", "container": "free"}) == frozenset()


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_stabilize_narration_box_fonts_unifies_page_narration_boxes():
    active = [
        {"id": "n1", "container": "box", "typography_role": "narration", "translation": "Một ngày nọ,"},
        {"id": "n2", "container": "box", "typography_role": "narration", "translation": "gió thổi qua."},
        {"id": "n3", "container": "box", "typography_role": "narration", "translation": "Trời tối dần."},
        {"id": "n4", "container": "box", "typography_role": "narration", "translation": "Giữ nguyên."},
    ]
    resolved = {
        "n1": {"font": "narration.lora", "font_selection_mode": "auto", "font_match": {"reason": "source_glyph_match", "margin": 0.12}},
        "n2": {"font": "narration.lora", "font_selection_mode": "auto", "font_match": {"reason": "auto_guide"}},
        "n3": {"font": "dialogue.be-vietnam-pro", "font_selection_mode": "auto", "font_match": {"reason": "source_style_match"}},
        "n4": {"font": "emphasis.anton", "font_selection_mode": "user", "font_match": {"reason": "user_override"}},
    }
    _stabilize_narration_box_fonts(active, resolved)
    assert resolved["n1"]["font"] == "narration.lora"
    assert resolved["n2"]["font"] == "narration.lora"
    assert resolved["n3"]["font"] == "narration.lora"
    assert resolved["n3"]["font_match"]["reason"] == "page_narration_consistency"
    assert resolved["n4"]["font"] == "emphasis.anton"


def test_agent_layout_edit_preserves_bubble_mask_containment(tmp_path, monkeypatch):
    from app.pipeline import ChapterPipeline
    import app.pipeline_editing as pe

    bm = {
        "bbox": [100, 100, 300, 260],
        "cx": 200,
        "cy": 180,
        "rows": [[[4, 196]] for _ in range(24)],
        "kind": "bubble",
    }
    manifest = {
        "pages": [{
            "width": 500,
            "height": 500,
            "text_objects": [{
                "id": "obj_1",
                "region": {"x1": 150, "y1": 150, "x2": 250, "y2": 210},
                "bubble_mask": bm,
                "verified_balloon": True,
                "translation": "CÓ!",
            }],
        }],
    }
    saved = {}

    monkeypatch.setattr(pe, "load_manifest_raw", lambda cid: manifest)
    monkeypatch.setattr(pe, "save_manifest_raw", lambda cid, m: saved.setdefault("manifest", m))

    pipe = ChapterPipeline()
    # Agent edit staying inside bubble keeps bubble_mask + verified_balloon
    pipe.update_text_object(
        "ch_test", 0, "obj_1",
        {"region": {"x1": 140, "y1": 145, "x2": 260, "y2": 215}, "_preserve_bubble_containment": True},
    )
    obj = manifest["pages"][0]["text_objects"][0]
    assert obj["bubble_mask"] == bm
    assert obj["verified_balloon"] is True
    assert obj["agent_bubble_contained"] is True

    # Manual user edit (no _preserve_bubble_containment flag) still clears bubble_mask
    pipe.update_text_object(
        "ch_test", 0, "obj_1",
        {"region": {"x1": 145, "y1": 145, "x2": 265, "y2": 215}},
    )
    obj = manifest["pages"][0]["text_objects"][0]
    assert "bubble_mask" not in obj
    assert "agent_bubble_contained" not in obj
