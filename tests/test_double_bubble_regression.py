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

from app.detector.bubble_mask import derive_bubble_mask, merge_bubble_masks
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


def test_double_lobe_paragraphs_anchor_to_lobes_not_kiuyha_union_centre():
    """Asura ch4 p60: union-anchor compose stuck paragraphs at the waist."""
    from app.config import DEFAULT_FONT
    from app.render.balloon_layout import balloon_chambers
    from app.render.composition import compose_text
    from app.render.font_metrics import get_font_object

    clean = Image.new("RGB", (900, 900), "white")
    draw = ImageDraw.Draw(clean)
    draw.ellipse((70, 60, 620, 490), outline="black", width=5)
    draw.ellipse((310, 390, 830, 800), outline="black", width=5)
    bgr = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = merge_bubble_masks([
        derive_bubble_mask(bgr, (180, 160, 520, 380)),
        derive_bubble_mask(bgr, (430, 500, 720, 700)),
    ])
    assert mask is not None
    chambers = balloon_chambers(mask)
    assert len(chambers) >= 2, chambers

    text = ("Ta đã gây ra mạng người. Có lẽ ta sẽ bị đem ra công đường xét xử,\n\n"
            "mà nếu họa đến cực điểm, ta có thể bị giam cầm, hoặc thậm chí bị hành hình...")
    plan = compose_text(clean, text, tuple(mask["bbox"]), str(DEFAULT_FONT),
                        preferred=49, floor=24, stroke=0, bold=False,
                        mask=mask, verified_balloon=True)
    assert plan is not None and plan.size >= 36
    font = get_font_object(str(DEFAULT_FONT), plan.size)
    centres = []
    for x, y, line in plan.lines:
        left, top, right, bottom = draw.textbbox((x, y), line, font=font)
        centres.append(((left + right) / 2, (top + bottom) / 2, line))
    gaps = [centres[i + 1][1] - centres[i][1] for i in range(len(centres) - 1)]
    split = int(np.argmax(gaps)) + 1
    first, second = centres[:split], centres[split:]
    assert first and second
    lobe1_cx = (chambers[0]["bbox"][0] + chambers[0]["bbox"][2]) / 2
    lobe2_cx = (chambers[-1]["bbox"][0] + chambers[-1]["bbox"][2]) / 2
    union_cx = (mask["bbox"][0] + mask["bbox"][2]) / 2
    assert abs(np.mean([c[0] for c in first]) - lobe1_cx) < 45
    assert abs(np.mean([c[0] for c in second]) - lobe2_cx) < 45
    assert abs(np.mean([c[0] for c in first]) - union_cx) > 60
    # Paragraphs must not stick together across the neck.
    assert min(c[1] for c in second) - max(c[1] for c in first) > plan.size


def _double_lobe_mask(clean):
    from app.detector.bubble_mask import derive_bubble_mask, merge_bubble_masks
    from app.render.balloon_layout import balloon_chambers
    draw = ImageDraw.Draw(clean)
    draw.ellipse((70, 60, 620, 490), outline="black", width=5)
    draw.ellipse((310, 390, 830, 800), outline="black", width=5)
    bgr = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = merge_bubble_masks([
        derive_bubble_mask(bgr, (180, 160, 520, 380)),
        derive_bubble_mask(bgr, (430, 500, 720, 700)),
    ])
    assert mask is not None
    chambers = balloon_chambers(mask)
    assert len(chambers) >= 2
    return mask, chambers


def _line_centres(clean, plan):
    from app.config import DEFAULT_FONT
    from app.render.font_metrics import get_font_object
    draw = ImageDraw.Draw(clean)
    font = get_font_object(str(DEFAULT_FONT), plan.size)
    centres = []
    for x, y, line in plan.lines:
        left, top, right, bottom = draw.textbbox((x, y), line, font=font)
        centres.append(((left + right) / 2, (top + bottom) / 2, line))
    return centres


def test_short_two_paragraph_double_bubble_splits_lobes():
    """<8 words with authored paragraphs: one paragraph per lobe.

    Before: guard >=8 words fell through to union compose, both
    paragraphs glued in the upper lobe (centres y 239/288), lower empty.
    """
    from app.config import DEFAULT_FONT
    from app.render.composition import compose_text
    clean = Image.new("RGB", (900, 900), "white")
    mask, chambers = _double_lobe_mask(clean)
    plan = compose_text(clean, "Chạy đi ngay!\n\nĐừng quay lại!",
                        tuple(mask["bbox"]), str(DEFAULT_FONT),
                        preferred=49, floor=24, stroke=0, bold=False,
                        mask=mask, verified_balloon=True,
                        anchor=(65, 60, 835, 805))
    assert plan is not None and plan.size >= 36
    centres = _line_centres(clean, plan)
    assert len(centres) == 2
    lobe_cy = [(c["bbox"][1] + c["bbox"][3]) / 2 for c in chambers]
    assert abs(centres[0][1] - lobe_cy[0]) < 60
    assert abs(centres[1][1] - lobe_cy[-1]) < 60
    assert centres[1][1] - centres[0][1] > 4 * plan.size


def test_short_single_double_bubble_letters_in_one_lobe_not_waist():
    """<8 words single utterance: whole in one lobe, never union centre.

    Before: a source box spanning both lobes centred the block at the
    waist (403,328); lobe centres are (345,275) and (570,595).
    """
    from app.config import DEFAULT_FONT
    from app.render.composition import compose_text
    clean = Image.new("RGB", (900, 900), "white")
    mask, chambers = _double_lobe_mask(clean)
    for anchor, lobe in (((65, 60, 835, 805), 0), ((430, 500, 720, 700), -1)):
        plan = compose_text(clean, "Đừng quay lại nữa!",
                            tuple(mask["bbox"]), str(DEFAULT_FONT),
                            preferred=49, floor=24, stroke=0, bold=False,
                            mask=mask, verified_balloon=True, anchor=anchor)
        assert plan is not None and plan.size >= 36
        centres = _line_centres(clean, plan)
        cx = (chambers[lobe]["bbox"][0] + chambers[lobe]["bbox"][2]) / 2
        cy = (chambers[lobe]["bbox"][1] + chambers[lobe]["bbox"][3]) / 2
        assert all(abs(x - cx) < 60 and abs(y - cy) < 60
                   for x, y, _ in centres)


def test_collided_lower_lobe_falls_back_per_lobe_not_lost():
    """Reserved/collided lower lobe: dialogue survives in the free lobe.

    Before: segment for the reserved lobe failed the whole chamber
    plan, dropping back to union compose.
    """
    from app.config import DEFAULT_FONT
    from app.render.composition import compose_text
    clean = Image.new("RGB", (900, 900), "white")
    mask, chambers = _double_lobe_mask(clean)
    text = ("Ta đã gây ra mạng người. Có lẽ ta sẽ bị đem ra công đường "
            "xét xử,\n\nmà nếu họa đến cực điểm, ta có thể bị giam cầm, "
            "hoặc thậm chí bị hành hình...")
    plan = compose_text(clean, text, tuple(mask["bbox"]), str(DEFAULT_FONT),
                        preferred=49, floor=24, stroke=0, bold=False,
                        mask=mask, verified_balloon=True,
                        reserved_boxes=((310, 390, 830, 800),))
    assert plan is not None and plan.size >= 24
    rendered = " ".join(line for _, _, line in plan.lines)
    for word in ("mạng", "xét", "giam", "hành", "hình..."):
        assert word in rendered
    centres = _line_centres(clean, plan)
    upper_cy = (chambers[0]["bbox"][1] + chambers[0]["bbox"][3]) / 2
    assert all(y < upper_cy + 150 for _, y, _ in centres)
