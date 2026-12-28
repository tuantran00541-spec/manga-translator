import numpy as np
from PIL import Image, ImageDraw

from app.render.font_catalog import resolve_font_id
from app.render.source_size import matching_font_px
from app.render.text_renderer import FRAME_MATCH_SLACK, render_text_in_box


def _matched(cap: int) -> int:
    return int(round(matching_font_px(str(resolve_font_id("default")), cap) * FRAME_MATCH_SLACK))


def _ink(image, base):
    return np.abs(np.asarray(image).astype(int) - np.asarray(base).astype(int)).max(axis=2) > 0


def _ink_bbox(image, base):
    ys, xs = np.nonzero(_ink(image, base))
    assert xs.size, "expected visible lettering"
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def test_frame_derived_size_is_a_ceiling_and_shrinks_for_overflow():
    base = Image.new("RGB", (600, 400), "white")
    box = (220, 160, 340, 220)
    stats: dict = {}
    out = render_text_in_box(
        base.copy(),
        "To hơn khung này",
        box,
        fill="#000000",
        font_name="default",
        source_cap_px=60,
        container="free",
        compose_layout=True,
        anchor_center=(280, 190),
        stats=stats,
    )
    assert stats["preferred_size"] == (box[3] - box[1]) - 20
    assert stats["size"] <= stats["preferred_size"]
    ink = _ink_bbox(out, base)
    assert ink[3] - ink[1] <= box[3] - box[1], "glyph block should shrink to stay inside the frame"
    assert ink[2] - ink[0] <= box[2] - box[0], "glyph block should shrink to stay inside the frame"


def test_frame_anchor_center_holds_when_text_is_shrunk_to_fit_the_frame():
    base = Image.new("RGB", (700, 800), "white")
    box = (260, 350, 440, 430)
    center = (350, 390)
    out = render_text_in_box(
        base.copy(),
        "Một khối chữ dài hơn khung nguồn rất nhiều để kiểm tra vị trí neo",
        box,
        fill="#000000",
        font_name="default",
        source_cap_px=36,
        container="free",
        compose_layout=True,
        anchor_center=center,
        stats={},
    )
    x1, y1, x2, y2 = _ink_bbox(out, base)
    assert abs((x1 + x2) / 2.0 - center[0]) <= 2.5
    assert abs((y1 + y2) / 2.0 - center[1]) <= 2.5
    assert box[0] <= x1 and x2 <= box[2]
    assert box[1] <= y1 and y2 <= box[3]


def test_short_exclamation_is_not_inflated_by_the_box_floor():
    base = Image.new("RGB", (600, 400), "white")
    box = (180, 120, 420, 300)
    stats: dict = {}
    out = render_text_in_box(
        base.copy(),
        "HẢ?",
        box,
        fill="#000000",
        font_name="default",
        source_cap_px=12,
        container="bubble",
        compose_layout=True,
        anchor_center=(300, 210),
        stats=stats,
    )
    ink = _ink_bbox(out, base)
    assert stats["size"] > 40, "noisy tiny source_cap_px must not shrink Kiuyha-anchored text to ant-size"
    assert box[0] <= ink[0] and ink[2] <= box[2]
    assert box[1] <= ink[1] and ink[3] <= box[3]


def test_zero_font_notes_punctuation_never_drops_lettering():
    from app.render.zero_font import supports_zero_font_text

    text = "Rét quá... Giá mà sàn nhà được sưởi kiểu ondol*..."
    assert supports_zero_font_text(text)
    assert supports_zero_font_text("*[]&|@=")
    base = Image.new("RGB", (420, 220), "white")
    out = render_text_in_box(
        base.copy(),
        text,
        (40, 40, 380, 180),
        fill="#000000",
        font_name="default",
        source_cap_px=24,
        container="bubble",
        compose_layout=True,
        anchor_center=(210, 110),
        stats={},
    )
    assert _ink(out, base).sum() > 40


def test_frame_anchor_center_is_used_via_page_renderer():
    from app.render.page_renderer import render_text_objects
    from app.schemas import RenderRequest

    base = Image.new("RGB", (500, 360), "white")
    region = {"x1": 150, "y1": 110, "x2": 330, "y2": 210}
    obj = {
        "id": "one",
        "region": region,
        "auto_geometry": dict(region),
        "auto_generated": True,
        "translation": "Chữ tràn khung nhưng vẫn neo đúng tâm.",
        "auto_translation": "Chữ tràn khung nhưng vẫn neo đúng tâm.",
        "container": "bubble",
        "typography_role": "dialogue",
        "source_cap_px": 34,
        "style": {"fontSize": "auto", "strokeWidth": 0},
    }
    req = RenderRequest(chapter_id="sample", page_index=0, translations={})
    out = base.copy()
    verdicts: list = []
    from app.routers import render_commit

    count = render_text_objects(out, req, [obj], *render_commit._request_style_maps(req).values(),
                                verdicts=verdicts)
    assert count == 1
    x1, y1, x2, y2 = _ink_bbox(out, base)
    rx = (region["x1"] + region["x2"]) / 2.0
    ry = (region["y1"] + region["y2"]) / 2.0
    assert abs((x1 + x2) / 2.0 - rx) <= 3.0
    assert abs((y1 + y2) / 2.0 - ry) <= 3.0


def test_anchor_shift_is_capped_at_anchor_shift_cap():
    from app.render.text_renderer import ANCHOR_SHIFT_CAP

    base = Image.new("RGB", (600, 500), "white")
    stats: dict = {}
    # A huge reserved box covering the entire anchored frame would force >64px shift if uncapped.
    render_text_in_box(
        base.copy(),
        "Xin chào",
        (200, 200, 380, 280),
        fill="#000000",
        font_name="default",
        source_cap_px=24,
        container="bubble",
        compose_layout=True,
        anchor_center=(290, 240),
        reserved_boxes=((50, 50, 550, 450),),
        stats=stats,
    )
    shift_x, shift_y = stats.get("anchor_shift_px") or (0, 0)
    assert abs(shift_x) <= ANCHOR_SHIFT_CAP
    assert abs(shift_y) <= ANCHOR_SHIFT_CAP
    assert stats.get("anchor_shift_capped") is True


def _centroid_render(cx, cy):
    base = Image.new("RGB", (600, 500), "white")
    mask = {"kind": "bubble", "bbox": (100, 100, 400, 300), "cx": cx, "cy": cy, "rows": []}
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "Xin chào bạn", (100, 100, 400, 300),
        fill="#000000", font_name="default", source_cap_px=30,
        container="bubble", compose_layout=True, anchor_center=(250, 200),
        source_letter_box=(300, 150, 390, 250), bubble_mask=mask,
        verified_balloon=True, stats=stats,
    )
    return _ink_bbox(out, base), stats


def test_verified_bubble_anchors_to_kiuyha_frame_not_mask_centroid():
    # Single-chamber mask geometry (centroid / bbox incl. tail) must not
    # move dialogue off the Kiuyha frame anchor.
    ink, _stats = _centroid_render(180, 200)
    assert abs((ink[0] + ink[2]) / 2.0 - 250) <= 4.0
    assert abs((ink[1] + ink[3]) / 2.0 - 200) <= 4.0


def test_centroid_at_frame_edge_stays_inside_frame_and_letter_sized():
    ink, stats = _centroid_render(108, 108)
    assert ink[0] >= 100 and ink[1] >= 100 and ink[2] <= 400 and ink[3] <= 300
    assert stats["size"] <= 60


def test_mask_tail_bbox_does_not_drag_or_shrink_dialogue():
    # Genius Professor ch2 p20 geometry: Kiuyha 714x686, source letter
    # block 569x156, bubble-mask bbox 644x811 including the tail.
    # The deleted mask-bbox anchor rendered size 67 centred 87px below
    # the Kiuyha/letter centre with a 450x126 block.
    base = Image.new("RGB", (900, 1250), "white")
    mask = {"kind": "bubble", "bbox": (139, 366, 783, 1177),
            "cx": 461, "cy": 771, "rows": []}
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "Ta sẽ vào học viện và trở thành giáo sư.",
        (97, 342, 811, 1028),
        fill="#000000", font_name="default", source_cap_px=40,
        container="bubble", compose_layout=True,
        anchor_center=(454, 685),
        source_letter_box=(177, 606, 746, 762),
        bubble_mask=mask, verified_balloon=True, stats=stats,
    )
    ink = _ink_bbox(out, base)
    assert abs((ink[0] + ink[2]) / 2.0 - 454) <= 4.0
    assert abs((ink[1] + ink[3]) / 2.0 - 685) <= 4.0
    assert stats["size"] > 67
    assert ink[2] - ink[0] >= 500
    assert ink[3] - ink[1] >= 130


def test_punctuation_source_match_explosion_is_capped():
    # Murim ch1 p78: "..." with source_cap 75 makes punct source_match
    # 565 (dots sized by glyph height). The uncapped letter-block base
    # left preferred=565, compose returned an oversize plan that
    # validation rejected, and the object fell to the mask-band
    # fallback at size 48 skipped_collision.
    base = Image.new("RGB", (900, 1398), "white")
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "...", (716, 472, 895, 759),
        fill="#000000", font_name="default", source_cap_px=75,
        container="bubble", compose_layout=True,
        anchor_center=(805.5, 615.5),
        source_letter_box=(731, 480, 889, 753),
        letter_block=(731, 480, 889, 753),
        verified_balloon=True, stats=stats,
    )
    ink = _ink_bbox(out, base)
    assert stats["preferred_size"] <= 200
    assert stats["size"] >= 100
    assert abs((ink[0] + ink[2]) / 2.0 - 805.5) <= 30.0
    assert abs((ink[1] + ink[3]) / 2.0 - 615.5) <= 30.0
