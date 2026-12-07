from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from app.detector import kiuyha_detector as kd
from app.detector.boxes import BubbleBox
from app.render.text_renderer import render_text_in_box
from app.text_objects import ensure_page_text_objects


def _ink_pca_angle_deg(before: Image.Image, after: Image.Image) -> float:
    diff = np.abs(np.asarray(after, dtype=np.int16) - np.asarray(before, dtype=np.int16)).max(axis=2)
    ys, xs = np.nonzero(diff > 25)
    assert xs.size >= 30, "expected visible rendered ink"
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    centered = pts - pts.mean(axis=0)
    _, eigvecs = np.linalg.eigh(np.cov(centered.T))
    vx, vy = eigvecs[:, 1]
    deg = math.degrees(math.atan2(float(vy), float(vx)))
    return ((deg + 90.0) % 180.0) - 90.0


def test_solo_tilted_box_gets_obb_and_angle_while_upright_stays_zero():
    img = np.full((320, 360, 3), 245, np.uint8)

    # Single slanted ~35-deg line of letters
    tilted = np.zeros((160, 220), bool)
    cv2.line(tilted.view(np.uint8), (20, 25), (195, 135), 1, 18)
    b_tilted = BubbleBox(40, 60, 260, 220, 0.9, tilted.astype(np.uint8) * 255, letters=tilted, mask_source="text_segmenter")
    res_tilted = kd._join_grown([b_tilted], image=img)
    assert len(res_tilted) == 1
    assert res_tilted[0].obb is not None and len(res_tilted[0].obb) == 4
    assert 20.0 <= res_tilted[0].angle_deg <= 45.0

    # Single upright horizontal box stays 0.0 / None
    upright = np.zeros((60, 200), bool)
    upright[15:45, 15:185] = True
    b_up = BubbleBox(40, 60, 240, 120, 0.9, upright.astype(np.uint8) * 255, letters=upright, mask_source="text_segmenter")
    res_up = kd._join_grown([b_up], image=img)
    assert len(res_up) == 1
    assert res_up[0].angle_deg == 0.0
    assert res_up[0].obb is None

    # Chunky upright block (e.g. big digits "199" with slightly asymmetric ink) must NOT get false tilt
    chunky = np.zeros((130, 190), bool)
    chunky[10:120, 15:65] = True
    chunky[15:115, 75:125] = True
    chunky[25:125, 135:180] = True
    b_chunky = BubbleBox(40, 60, 230, 190, 0.9, chunky.astype(np.uint8) * 255, letters=chunky, mask_source="text_segmenter")
    res_chunky = kd._join_grown([b_chunky], image=img)
    assert len(res_chunky) == 1
    assert res_chunky[0].angle_deg == 0.0
    assert res_chunky[0].obb is None


def test_text_objects_propagate_angle_and_obb_from_boxes():
    obb = [[50, 70], [230, 175], [215, 205], [35, 100]]
    page = {
        "boxes": [
            {
                "id": "box_1",
                "x1": 35,
                "y1": 70,
                "x2": 230,
                "y2": 205,
                "ocr_text": "SLASH!",
                "ocr_eligible": True,
                "angle_deg": 30.5,
                "obb": obb,
            }
        ],
        "text_objects": [],
    }
    created, changed = ensure_page_text_objects(page)
    assert created == 1 and changed is True
    obj = page["text_objects"][0]
    assert obj["angle_deg"] == 30.5
    assert obj["obb"] == obb

    # When box loses tilt on re-scan, stale angle_deg/obb are cleared
    page["boxes"][0].pop("angle_deg")
    page["boxes"][0].pop("obb")
    _, changed2 = ensure_page_text_objects(page)
    assert changed2 is True
    assert "angle_deg" not in obj
    assert "obb" not in obj


def test_render_text_in_box_rotates_positive_and_negative_angles_accurately():
    for target_angle in (32.0, -30.0):
        base = Image.new("RGB", (400, 320), (250, 250, 250))
        canvas = base.copy()
        stats: dict = {}
        out = render_text_in_box(
            canvas,
            "CHÉM NGANG!",
            (40, 40, 360, 280),
            fill="#111111",
            font_size=26,
            stroke_width=0,
            angle_deg=target_angle,
            stats=stats,
        )
        assert stats.get("visible_glyph") is True
        assert abs(stats.get("angle_deg", 0.0) - target_angle) <= 0.2
        measured = _ink_pca_angle_deg(base, out)
        assert abs(measured - target_angle) <= 6.0, f"expected ~{target_angle}, got {measured:.1f}"
        # Every painted pixel stays inside the target box
        ix1, iy1, ix2, iy2 = stats["ink_box"]
        assert ix1 >= 40 and iy1 >= 40 and ix2 <= 360 and iy2 <= 280


def test_render_text_in_box_uses_detector_obb_end_to_end():
    img = np.full((340, 380, 3), 245, np.uint8)
    tilted = np.zeros((180, 260), bool)
    cv2.line(tilted.view(np.uint8), (20, 155), (240, 25), 1, 22)
    b = BubbleBox(50, 60, 310, 240, 0.92, tilted.astype(np.uint8) * 255, letters=tilted, mask_source="text_segmenter")
    joined = kd._join_grown([b], image=img)
    assert len(joined) == 1
    det = joined[0]
    assert det.obb is not None and det.angle_deg < -20.0

    base = Image.new("RGB", (380, 340), (245, 245, 245))
    stats: dict = {}
    out = render_text_in_box(
        base.copy(),
        "VÙT QUA!",
        (det.x1, det.y1, det.x2, det.y2),
        fill="#151515",
        font_size=24,
        stroke_width=0,
        angle_deg=det.angle_deg,
        obb=det.obb,
        stats=stats,
    )
    assert stats.get("visible_glyph") is True
    measured = _ink_pca_angle_deg(base, out)
    assert abs(measured - det.angle_deg) <= 7.0, f"expected ~{det.angle_deg:.1f}, got {measured:.1f}"
    assert stats.get("layout_plan") is not None
