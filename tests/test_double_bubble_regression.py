"""Regression locks for Asura ch4 p60 / ch1 p22 (2026-12-27).

Three user-visible defects returned despite earlier fixes:
1. Lost dialogue: second lobe of a stepped double box was dropped as
   skipped_collision because its verified chamber mask covered only
   0.646 of the detector anchor (< 0.72 gate), so render fell back to
   the overlapping detector region at frame-height font size.
2. Ant text: double-lobe bubble dialogue capped at DEFAULT_BODY (38px)
   despite source_match 60, centred on the waist, lower lobe empty.
3. Glossary diacritics: Shaolin = Thiếu Lâm rendered THIÊU LÂM;
   Reader-First had no deterministic glossary enforcement and no
   leak/truncation repair (waterfall L5 QA does not run there).
"""
from PIL import Image, ImageDraw

from app.detector.bubble_mask import derive_bubble_mask
from app.render._page_renderer_helpers import _placement_outline
from app.render.page_renderer import RenderRequest, render_text_objects
from app.translation.reader_first import (
    _translation_needs_repair,
    enforce_glossary_diacritics,
)
import cv2
import numpy as np


def _stepped_page():
    clean = Image.new("RGB", (900, 1200), "white")
    draw = ImageDraw.Draw(clean)
    draw.rectangle((73, 328, 585, 757), outline="black", width=4)
    draw.rectangle((397, 697, 801, 1019), outline="black", width=4)
    draw.rectangle((397, 697, 585, 757), fill="white")
    bgr = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    upper = derive_bubble_mask(bgr, (98, 413, 558, 700))
    lower = derive_bubble_mask(bgr, (450, 760, 750, 950))
    return clean, upper, lower


def test_verified_chamber_mask_below_072_coverage_is_kept():
    clean, _upper, lower = _stepped_page()
    assert lower is not None
    # Detector anchor spills left/up into the neighbouring lobe,
    # exactly like Asura ch4 p60 (coverage 0.646).
    anchor = (351, 644, 757, 929)
    outline = _placement_outline(
        clean, (anchor,), lower, lambda: clean, True, None, (0, clean.height))
    assert outline is not None
    assert outline["bbox"] == lower["bbox"]


def test_stepped_double_box_both_lobes_render_no_lost_dialogue():
    clean, upper, lower = _stepped_page()
    objects = [
        {"id": "a", "region": {"x1": 34, "y1": 311, "x2": 610, "y2": 811},
         "letter_bounds": {"x1": 98, "y1": 413, "x2": 558, "y2": 757},
         "translation": "TA ĐÃ DÀN DỌN CẢNH NÀY ĐỂ GIẤU ĐẤU KHÍ CỦA THIÊN SÁT TINH...",
         "auto_translation": "TA ĐÃ DÀN DỌN CẢNH NÀY ĐỂ GIẤU ĐẤU KHÍ CỦA THIÊN SÁT TINH...",
         "container": "box", "verified_balloon": True, "bubble_mask": upper,
         "source_cap_px": 53, "typography_role": "thought", "origin": "detector",
         "auto_generated": True, "style": {"horizontalAlign": "center", "verticalAlign": "middle"}},
        {"id": "b", "region": {"x1": 351, "y1": 644, "x2": 828, "y2": 1050},
         "letter_bounds": {"x1": 397, "y1": 697, "x2": 757, "y2": 929},
         "translation": "NHƯ VẬY LIỆU CÓ ĐỦ CHƯA?",
         "auto_translation": "NHƯ VẬY LIỆU CÓ ĐỦ CHƯA?",
         "container": "box", "verified_balloon": True, "bubble_mask": lower,
         "source_cap_px": 56, "typography_role": "thought", "origin": "detector",
         "auto_generated": True, "style": {"horizontalAlign": "center", "verticalAlign": "middle"}},
    ]
    out = clean.copy()
    verdicts = []
    count = render_text_objects(
        out, RenderRequest(chapter_id="t", page_index=0,
                           translations={o["id"]: o["translation"] for o in objects}),
        objects, *({} for _ in range(10)), verdicts=verdicts,
        source_image_loader=lambda: clean)
    assert count == 2
    assert not any(v.get("guard") == "skipped_collision" for v in verdicts)


def test_glossary_diacritics_restored_preserving_case():
    glossary = {"Shaolin": "Thiếu Lâm"}
    assert enforce_glossary_diacritics(
        "VÕ CÔNG THIÊU LÂM VÔ ĐỊCH", "SHAOLIN'S MARTIAL ARTS", glossary
    ) == "VÕ CÔNG THIẾU LÂM VÔ ĐỊCH"
    assert enforce_glossary_diacritics(
        "của Thieu Lam", "of Shaolin", glossary) == "của Thiếu Lâm"
    # Source term absent: untouched.
    assert enforce_glossary_diacritics(
        "THIÊU LÂM", "something else", glossary) == "THIÊU LÂM"


def test_leak_and_truncation_need_repair():
    src = ("I'VE KILLED PEOPLE. I MIGHT BE PUT ON TRIAL, AND IN THE "
           "WORST CASE, I COULD BE IMPRISONED OR EVEN EXECUTED...")
    assert _translation_needs_repair(
        "TA ĐÃ GÂY RA MẠNG NGƯỜI. COULD BE PUT ON TRIAL...", src)
    assert not _translation_needs_repair(
        "TA ĐÃ GÂY RA MẠNG NGƯỜI. TA CÓ THỂ BỊ ĐƯA RA XÉT XỬ, VÀ TRONG "
        "TRƯỜNG HỢP TỆ NHẤT, TA CÓ THỂ BỊ GIAM HOẶC BỊ XỬ TỬ...", src)
    assert not _translation_needs_repair("CHẠY ĐI!", "RUN!")
