from __future__ import annotations

import cv2
import numpy as np

from app.ai_mode.chapter_flow import _hallucination_or_watermark_reason, _is_scanlator_watermark
from app.ai_mode.seams import drop_overlapping_letters
from app.detector.kiuyha_detector import _separated_by_border_wall


def test_c1a_separated_by_border_wall_catches_recessed_curved_bubble_rim():
    # s11 geometry: vgap=9 white space between SFX ra and bubble rb, while black curved rim sits 6px inside rb
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    ra = (40, 30, 220, 110)
    rb = (40, 119, 220, 240)
    # Recessed curved bubble outline inside top of rb (y=124..132)
    cv2.ellipse(img, (130, 185), (95, 62), 0, 200, 340, (20, 20, 20), 4)
    assert _separated_by_border_wall(img, ra, rb) is True

    # Two text lines inside a plain white bubble (no wide dark border contour in the boundary band) still merge
    plain = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.putText(plain, "HELLO", (55, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(plain, "WORLD", (55, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    assert _separated_by_border_wall(plain, ra, rb) is False


def test_c1b_and_c2_dedupe_short_high_iou_s79_and_ghost_long_s36():
    # 1. s79: Two overlapping boxes on same scream ("Hả?!" + "Hả...") with IoU ~ 0.76
    p_s79 = {
        "text_objects": [
            {"id": "big", "region": {"x1": 100, "y1": 100, "x2": 210, "y2": 200}, "translation": "Hả?!"},
            {"id": "dup", "region": {"x1": 108, "y1": 108, "x2": 202, "y2": 195}, "translation": "Hả..."},
        ]
    }
    assert drop_overlapping_letters({"pages": [p_s79]}) == [(0, "dup")]
    assert p_s79["text_objects"][0]["translation"] == "Hả?!"
    assert p_s79["text_objects"][1]["translation"] == ""

    # 2. s36: Disjoint ghost box with empty ocr_text gets identical >=5-word title copied onto window grid
    long_title = "SỞ CẢNH SÁT ĐÔ THỊ SEOUL — ĐỘI ĐẶC NHIỆM THỨC TỈNH"
    p_s36 = {
        "text_objects": [
            {
                "id": "real_box",
                "container": "box",
                "ocr_text": "서울특별시경찰청",
                "region": {"x1": 100, "y1": 50, "x2": 500, "y2": 180},
                "translation": long_title,
            },
            {
                "id": "ghost_window",
                "ocr_text": "",
                "region": {"x1": 120, "y1": 350, "x2": 320, "y2": 430},
                "translation": long_title,
            },
        ]
    }
    assert drop_overlapping_letters({"pages": [p_s36]}) == [(0, "ghost_window")]
    assert p_s36["text_objects"][0]["translation"] == long_title
    assert p_s36["text_objects"][1]["translation"] == ""


def test_c3_watermark_and_no_glyph_hallucination_guard(tmp_path, monkeypatch):
    import app.config as app_cfg

    cid = "cafe1234"
    raw_dir = tmp_path / "raw"
    (raw_dir / cid).mkdir(parents=True)
    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)

    # Blank smooth texture (window/fabric) vs real sign text
    img = np.full((240, 320, 3), 230, dtype=np.uint8)
    cv2.putText(img, "E MART", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 4)
    orig_p = raw_dir / cid / "000.png"
    cv2.imwrite(str(orig_p), img)

    assert _is_scanlator_watermark("ASURASCANS.COM") is True
    assert _is_scanlator_watermark("Asura Scans") is True
    assert _is_scanlator_watermark("Tôi là cảnh sát") is False

    page = {
        "original": str(orig_p),
        "boxes": [
            {"id": "b_blank", "x1": 10, "y1": 10, "x2": 200, "y2": 90, "safe_to_inpaint": False, "deferred_reason": "missing_glyph_mask"},
            {"id": "b_real", "x1": 15, "y1": 140, "x2": 240, "y2": 215, "safe_to_inpaint": False, "deferred_reason": "missing_glyph_mask"},
        ],
    }

    # 1. Watermark blocked
    wm_obj = {"id": "o_wm", "verified_balloon": False, "region": {"x1": 10, "y1": 10, "x2": 200, "y2": 60}}
    assert _hallucination_or_watermark_reason(cid, 0, wm_obj, page, "ASURASCANS.COM", "ASURASCANS.COM", {}) == "watermark"

    # 2. Blank cloth/window hallucination blocked (no ocr_text, deferred box, no glyph components)
    blank_obj = {
        "id": "o_blank",
        "ocr_text": "",
        "verified_balloon": False,
        "source_boxes": ["b_blank"],
        "region": {"x1": 10, "y1": 10, "x2": 200, "y2": 90},
    }
    assert _hallucination_or_watermark_reason(cid, 0, blank_obj, page, "Where are we?", "Chúng ta đang ở đâu?", {}) == "no_glyph_hallucination"

    # 3. Deferred box WITH genuine text letters ("E MART") is NOT falsely blocked!
    real_obj = {
        "id": "o_real",
        "ocr_text": "",
        "verified_balloon": False,
        "source_boxes": ["b_real"],
        "region": {"x1": 15, "y1": 140, "x2": 240, "y2": 215},
    }
    assert _hallucination_or_watermark_reason(cid, 0, real_obj, page, "E MART STORE", "Siêu thị E Mart", {}) is None
