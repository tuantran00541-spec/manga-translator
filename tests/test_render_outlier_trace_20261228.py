"""Outlier trace 2026-12-28: region_no_frame spill + region-centre anchor.

Gate 693 after4: outside-bubble >5% = 62 objects, region_no_frame = 43
objects but 95% of outside pixels. Worst genius4 p36: verified bubble,
frame=region_no_frame, ink painted above bubble (50,375px outside).
"""
from app.render._page_renderer_helpers import _frame_anchor_center, _stored_containment_mask


def test_anchor_center_uses_letter_centre_inside_tall_detector_region():
    # genius4 p36 geometry: detector region includes art above the bubble;
    # source letters sit in the lower half. Region centre y=787.5 is above
    # the bubble; letter centre y=1024 is inside it.
    region = (79, 159, 897, 1416)
    letter = (160, 786, 830, 1262)
    assert _frame_anchor_center(region, letter, True) == (495.0, 1024.0)


def test_anchor_center_keeps_region_centre_when_letter_is_region():
    region = (100, 100, 500, 400)
    assert _frame_anchor_center(region, region, True) == (300.0, 250.0)


def test_stored_spiky_mask_kept_as_containment_when_coherent_with_letters():
    mask = {"kind": "bubble", "bbox": [83, 786, 830, 1520], "rows": []}
    letter = (160, 786, 830, 1262)
    assert _stored_containment_mask(mask, letter) is mask


def test_panel_sized_mask_not_kept_as_containment():
    mask = {"kind": "bubble", "bbox": [0, 0, 900, 1244], "rows": []}
    letter = (300, 500, 600, 700)
    assert _stored_containment_mask(mask, letter) is None


def test_anchored_floor_spill_is_flagged_not_silent():
    from PIL import Image
    from app.render.composition import compose_text
    from app.render.font_metrics import get_font_path
    # Tall narrow oval: long text cannot fit interior even at floor.
    bbox = (100, 100, 220, 500)
    spans = []
    cx, cy = 160, 300
    for y in range(bbox[1], bbox[3]):
        half = 60 * max(0.0, 1 - ((y + 0.5 - cy) / 200) ** 2) ** 0.5
        spans.append([y - bbox[1], y - bbox[1] + 1, [[int(cx - half) - bbox[0], int(cx + half) - bbox[0]]]])
    mask = {"kind": "bubble", "bbox": bbox, "rows": [], "pixel_spans": spans}
    plan = compose_text(
        Image.new("RGB", (400, 700), "white"),
        "Đây là một câu thoại rất dài không thể vừa trong bong bóng hẹp này được đâu nhé bạn ơi",
        bbox, get_font_path("default"), preferred=40, floor=32, stroke=0, bold=False,
        mask=mask, frame_anchored=True, anchor_center=(160, 300), wrap_width=110,
    )
    assert plan is not None
    assert plan.contained is False
