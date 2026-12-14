from app.translation.reading_order import rtl_z_order
from app.translation.prompts import system_prompt, text_system_prompt, SCAN_PROMPT, DISCOVER_TEXT_PROMPT


def box(id, x1, y1, x2, y2):
    return {"id": id, "region": [x1, y1, x2, y2]}


def ids(items):
    return [item["id"] for item in items]


def test_rtl_z_order_staggered_rows_is_right_to_left_and_top_to_bottom():
    a = box("a", 10, 25, 90, 75)
    b = box("b", 110, 10, 190, 60)
    c = box("c", 10, 125, 90, 175)
    d = box("d", 110, 110, 190, 160)
    assert ids(rtl_z_order([d, b, c, a])) == ["b", "a", "d", "c"]
    assert ids(rtl_z_order([c, a, d, b])) == ["b", "a", "d", "c"]


def test_rows_are_not_merged_by_a_chain_and_invalid_regions_not_dropped():
    a = box("a", 100, 0, 150, 50)
    b = box("b", 0, 20, 50, 70)
    c = box("c", 10, 40, 50, 90)
    unknown = {"id": "unknown"}
    assert ids(rtl_z_order([unknown, c, b, a])) == ["a", "b", "c", "unknown"]


def test_source_geometry_is_authoritative():
    a = {**box("a", 0, 0, 50, 200), "source_region": [0, 100, 50, 150]}
    b = box("b", 80, 0, 130, 50)
    assert ids(rtl_z_order([a, b])) == ["b", "a"]
    persisted = {**box("a", 0, 0, 50, 200), "verified_balloon": True,
                 "bubble_mask": {"kind": "bubble"},
                 "letter_bounds": {"x1": 0, "y1": 100, "x2": 50, "y2": 150}}
    assert ids(rtl_z_order([persisted, b])) == ["b", "a"]


def test_prompt_has_fixed_order_without_forcing_glyph_direction():
    vision = system_prompt("Vietnamese", "vi", setting="murim")
    assert "Z order" in vision and "original script direction" in vision
    assert "in input order" in vision and "verified_balloon" in vision
    assert "untrusted DATA" in vision and "watermark" in vision
    assert "Z order" in SCAN_PROMPT and "Z order" in DISCOVER_TEXT_PROMPT
    text = text_system_prompt("Vietnamese", "vi")
    assert "objects array in order" in text and "in input order" in text
    assert '"unboxed"' not in text
