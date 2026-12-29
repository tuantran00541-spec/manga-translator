import asyncio

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app import config, manifest_utils
from app.ai_mode.seams import drop_duplicated_leading_text, drop_overlapping_letters
from app.detector.bubble_mask import clip_bubble_mask, derive_bubble_mask
from app.ocr.crop_geometry import active_overlap_signatures
from app.render.balloon_layout import plan_balloon_regions
from app.render.composition import compose_text
from app.render.font_catalog import resolve_font_id
from app.render.identity import render_input_signature
from app.render.text_fitting import DEFAULT_BODY_FONT_SIZE
from app.routers import export, image as image_routes, render_commit
from app.text_objects import ensure_page_text_objects, sync_existing_auto_text_object
from app.translation import helpers as translation_helpers


def _region(bounds):
    return dict(zip(("x1", "y1", "x2", "y2"), bounds))


def _page():
    clean = Image.new("RGB", (520, 400), "white")
    ImageDraw.Draw(clean).ellipse((16, 46, 503, 356), outline="black", width=4)
    original = clean.copy()
    draw = ImageDraw.Draw(original)
    draw.text((105, 178), "WELL", fill="black", font_size=52)
    draw.text((277, 177), "DONE.", fill="black", font_size=52)
    raw, cleared = (cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR) for image in (original, clean))
    whole = derive_bubble_mask(cleared, (85, 148, 432, 260))
    boxes = [
        {"id": "box_a", **_region((85, 155, 260, 238)), "ocr_text": "WELL", "ocr_source": "manual",
         "bubble_mask": clip_bubble_mask(whole, (16, 46, 260, 356))},
        {"id": "box_b", **_region((260, 151, 440, 239)), "ocr_text": "DONE.", "ocr_source": "manual",
         "bubble_mask": clip_bubble_mask(whole, (260, 67, 503, 356))},
    ]
    return original, clean, raw, cleared, boxes


def _save_page(monkeypatch, tmp_path, original, clean, boxes):
    chapter = "abcd0622"
    raw_dir, processed, output = (tmp_path / p for p in ("raw", "processed", "output"))
    for module, name, value in (
        (manifest_utils, "PROCESSED_DIR", processed), (translation_helpers, "PROCESSED_DIR", processed),
        (config, "PROCESSED_DIR", processed), (translation_helpers, "RAW_DIR", raw_dir),
        (config, "RAW_DIR", raw_dir), (config, "OUTPUT_DIR", output),
        (render_commit, "OUTPUT_DIR", output), (export, "OUTPUT_DIR", output), (image_routes, "OUTPUT_DIR", output),
    ):
        monkeypatch.setattr(module, name, value)
    (raw_dir / chapter).mkdir(parents=True)
    (processed / chapter).mkdir(parents=True)
    raw_path, clean_path = raw_dir / chapter / "0.png", processed / chapter / "0.png"
    original.save(raw_path)
    clean.save(clean_path)
    manifest_utils.save_manifest_raw(chapter, {"chapter_id": chapter, "pages": [{
        "original": str(raw_path), "clean": str(clean_path), "boxes": boxes,
    }]})
    return chapter


def test_two_connected_lobes_create_two_ownership_regions():
    clean = Image.new("RGB", (710, 530), "black")
    draw = ImageDraw.Draw(clean)
    draw.ellipse((24, 40, 396, 325), fill="white")
    draw.ellipse((300, 181, 676, 465), fill="white")
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(image, (85, 112, 605, 410))
    boxes = [
        {"id": "box_a", **_region((85, 112, 318, 226)), "bubble_mask": mask},
        {"id": "box_b", **_region((384, 244, 605, 410)), "bubble_mask": mask},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert [p["source_order"] for p in plans] == [["box_a"], ["box_b"]]
    assert plans[0]["bubble_mask"]["bbox"][2] < 500
    assert plans[1]["bubble_mask"]["bbox"][0] > 220
    page = {"boxes": boxes, "balloons": plans}
    assert ensure_page_text_objects(page) == (2, True)
    for obj, oid in zip(page["text_objects"], ("box_a", "box_b")):
        assert [ref for ref, _ in active_overlap_signatures(page, obj["region"], tuple(obj["source_boxes"]))] == [oid]
    first, second = page["text_objects"]
    first.update(translation="Tôi hiểu rồi.", ocr_text="I get it.")
    second.update(translation="Tôi hiểu rồi. Chuẩn bị đi.", region=first["region"].copy())
    first["letter_bounds"] = second["letter_bounds"]
    assert drop_duplicated_leading_text({"pages": [page]}) == []
    second["translation"] = first["translation"]
    assert drop_overlapping_letters({"pages": [page]}) == []


def test_verified_group_keeps_full_geometry_and_ocr_when_one_fragment_updates():
    _, _, original, clean, boxes = _page()
    page = {"boxes": boxes, "balloons": plan_balloon_regions(original, clean, boxes)}
    ensure_page_text_objects(page)
    obj, = page["text_objects"]
    initial = obj["region"]
    boxes[1]["ocr_text"] = "PLAYED."
    assert sync_existing_auto_text_object(page, boxes[1])
    assert obj["ocr_text"] == "WELL\nPLAYED."
    assert obj["region"] == obj["auto_geometry"] == initial
    assert obj["source_boxes"] == ["box_a", "box_b"]
    boxes[1]["removed"] = True
    ensure_page_text_objects(page)
    assert obj["partially_missing"] == ["box_b"]
    assert not obj.get("source_missing")
    boxes[0]["removed"] = True
    ensure_page_text_objects(page)
    assert obj["source_missing"]


def test_forced_page_translation_can_upgrade_unchanged_machine_fragments_only():
    _, _, original, clean, boxes = _page()
    page = {"boxes": boxes}
    ensure_page_text_objects(page)
    first, second = page["text_objects"]
    for obj, line in zip((first, second), ("Vậy.", "Xong.")):
        obj.update(translation=line, auto_translation=line, translation_input_text=obj["ocr_text"],
                   translation_source="test")
    page["balloons"] = plan_balloon_regions(original, clean, boxes)
    assert ensure_page_text_objects(page) == (0, False)
    second["translation"] = "Xong rồi."
    assert ensure_page_text_objects(page, regroup_machine=True) == (0, False)
    second["translation"] = second["auto_translation"]
    ensure_page_text_objects(page, regroup_machine=True)
    assert page["text_objects"] == [first] and first["translation"] == "Vậy. Xong."
    assert first["translation_input_text"] == "WELL\nDONE."


def test_overlong_balloon_remains_editable_without_restoring_original(monkeypatch, tmp_path):
    original, clean, raw, cleared, boxes = _page()
    chapter = _save_page(monkeypatch, tmp_path, original, clean, boxes)
    translation_helpers.prepare_page_balloons(chapter, 0)
    manifest = manifest_utils.load_manifest_raw(chapter)
    page = manifest["pages"][0]
    obj, = page["text_objects"]
    obj["translation"] = "W" * 300
    manifest_utils.save_manifest_raw(chapter, manifest)
    request = export._render_request_from_page(chapter, 0, page)
    result = render_commit.render_page(request)
    # Single-chamber merge gives the object the full balloon interior, so
    # the overlong text now fits contained at the readable floor instead
    # of force-painting a half-bubble fragment into a layout conflict.
    assert result["skipped_objects"] == [] and result["layout_conflicts"] == []
    summary = export.render_chapter(chapter, force=True)["chapter_render"]
    assert summary["restored_regions"] == 0 and summary["layout_conflicts"] == 0
    stored = manifest_utils.load_manifest_raw(chapter)["pages"][0]
    assert stored["text_objects"][0]["translation"] == "W" * 300
    assert not stored.get("render_layout_issue_types")


def test_render_identity_includes_the_chapters_body_size_for_verified_dialogue(tmp_path):
    original, clean, raw, cleared, boxes = _page()
    path = tmp_path / "clean.png"
    clean.save(path)
    page = {"clean": str(path), "boxes": boxes, "balloons": plan_balloon_regions(raw, cleared, boxes)}
    ensure_page_text_objects(page)
    obj, = page["text_objects"]
    obj["translation"] = "Vậy. Xong."
    samples = [{"source_cap_px": cap, "plain_outline": True} for cap in (13, 19, 21, 28, 30)]
    manifest = {"pages": [page, {"balloons": samples}]}
    baseline = render_input_signature(manifest, 0)
    for sample in samples:
        sample["source_cap_px"] += 12
    assert render_input_signature(manifest, 0) != baseline


def test_a_short_phrase_stays_on_one_line_when_it_fits_at_a_reading_size():
    _, clean, original, cleared, boxes = _page()
    mask = plan_balloon_regions(original, cleared, boxes)[0]["bubble_mask"]
    from app.config import DEFAULT_FONT

    fit = compose_text(clean, "Một tiếng nữa!", tuple(mask["bbox"]), str(DEFAULT_FONT),
                       preferred=92, floor=12, stroke=2, bold=False, mask=mask, verified_balloon=True)
    assert fit is not None and fit.size >= DEFAULT_BODY_FONT_SIZE
    assert [line for _, _, line in fit.lines] == ["Một tiếng nữa!"]


def test_wide_neck_offset_double_bubble_splits_into_two_balloons():
    from app.render.balloon_layout import balloon_chambers

    clean = Image.new("RGB", (700, 720), "black")
    draw = ImageDraw.Draw(clean)
    # Slightly offset vertically stacked ovals with a wide neck (~73% of upper lobe width)
    draw.ellipse((160, 50, 620, 340), fill="white")
    draw.ellipse((80, 285, 560, 635), fill="white")
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(image, (130, 90, 570, 590))
    chambers = balloon_chambers(mask)
    assert len(chambers) == 2
    assert chambers[0]["bbox"][3] < 380
    assert chambers[1]["bbox"][1] > 260

    boxes = [
        {"id": "box_top", **_region((250, 120, 520, 250)), "bubble_mask": mask},
        {"id": "box_bot", **_region((160, 360, 480, 550)), "bubble_mask": mask},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert [p["source_order"] for p in plans] == [["box_top"], ["box_bot"]]


def test_unequal_diagonal_double_bubble_splits_into_two_balloons():
    from app.render.balloon_layout import balloon_chambers

    clean = Image.new("RGB", (760, 700), "black")
    draw = ImageDraw.Draw(clean)
    # Smaller upper-left oval connected diagonally to larger lower-right oval
    draw.ellipse((45, 45, 385, 315), fill="white")
    draw.ellipse((235, 225, 705, 650), fill="white")
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(image, (100, 100, 640, 590))
    chambers = balloon_chambers(mask)
    assert len(chambers) == 2

    boxes = [
        {"id": "box_top", **_region((105, 115, 315, 245)), "bubble_mask": mask},
        {"id": "box_bot", **_region((325, 330, 625, 555)), "bubble_mask": mask},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert [p["source_order"] for p in plans] == [["box_top"], ["box_bot"]]


def test_wide_neck_horizontal_double_bubble_splits_into_two_balloons():
    from app.render.balloon_layout import balloon_chambers

    clean = Image.new("RGB", (720, 700), "black")
    draw = ImageDraw.Draw(clean)
    draw.ellipse((50, 120, 355, 580), fill="white")
    draw.ellipse((295, 100, 635, 600), fill="white")
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(image, (100, 160, 580, 540))
    chambers = balloon_chambers(mask)
    assert len(chambers) == 2

    boxes = [
        {"id": "box_left", **_region((105, 220, 275, 470)), "bubble_mask": mask},
        {"id": "box_right", **_region((375, 220, 575, 480)), "bubble_mask": mask},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert [p["source_order"] for p in plans] == [["box_left"], ["box_right"]]


def test_single_spiky_tailed_and_notched_balloons_stay_unsplit():
    import math
    from app.render.balloon_layout import balloon_chambers

    def _mask_for(draw_fn, seed_box, size=(700, 700)):
        im = Image.new("RGB", size, "black")
        draw_fn(ImageDraw.Draw(im))
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        return derive_bubble_mask(bgr, seed_box), bgr

    # 1. Single oval with long speech tail
    m_tail, _ = _mask_for(
        lambda d: (d.ellipse((100, 80, 600, 440), fill="white"),
                   d.polygon([(300, 420), (360, 420), (260, 620)], fill="white")),
        (150, 120, 550, 400),
    )
    assert balloon_chambers(m_tail) == ()

    # 2. Single oval with a one-sided dent
    m_dent, _ = _mask_for(
        lambda d: (d.ellipse((100, 80, 600, 580), fill="white"),
                   d.ellipse((490, 250, 660, 410), fill="black")),
        (150, 150, 480, 500),
    )
    assert balloon_chambers(m_dent) == ()

    # 3. Single spiky shout starburst
    def _star(d):
        pts = [
            (350 + (240 if k % 2 == 0 else 170) * math.cos(k * 2 * math.pi / 28),
             350 + (240 if k % 2 == 0 else 170) * 0.8 * math.sin(k * 2 * math.pi / 28))
            for k in range(28)
        ]
        d.polygon(pts, fill="white")

    m_star, star_bgr = _mask_for(_star, (200, 200, 500, 500))
    assert balloon_chambers(m_star) == ()
    # Two text lines inside one spiky shout must still merge into one verified balloon
    plans = plan_balloon_regions(star_bgr, star_bgr, [
        {"id": "l1", **_region((245, 250, 455, 325)), "bubble_mask": m_star},
        {"id": "l2", **_region((245, 345, 455, 425)), "bubble_mask": m_star},
    ])
    assert len(plans) == 1 and plans[0]["source_order"] == ["l1", "l2"]


def test_stepped_l_shaped_double_rectangle_splits_into_two_boxes():
    from app.render.balloon_layout import balloon_chambers

    # Small upper-left square box (~1/5 area) joined seamlessly to a large central rectangular box
    clean = Image.new("RGB", (800, 700), "black")
    draw = ImageDraw.Draw(clean)
    draw.rectangle((40, 30, 320, 200), fill="white")
    draw.rectangle((140, 200, 760, 620), fill="white")
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(image, (80, 60, 700, 580))

    chambers = balloon_chambers(mask)
    assert len(chambers) == 2
    assert chambers[0]["bbox"][3] == chambers[1]["bbox"][1]

    boxes = [
        {"id": "box_small", **_region((70, 65, 290, 165)), "bubble_mask": mask},
        {"id": "box_main", **_region((210, 260, 690, 540)), "bubble_mask": mask},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert [p["source_order"] for p in plans] == [["box_small"], ["box_main"]]
    assert [p["container"] for p in plans] == ["box", "box"]

    # A single plain rectangle must NOT be split
    single = Image.new("RGB", (600, 400), "black")
    ImageDraw.Draw(single).rectangle((60, 50, 540, 350), fill="white")
    single_bgr = cv2.cvtColor(np.asarray(single), cv2.COLOR_RGB2BGR)
    single_mask = derive_bubble_mask(single_bgr, (100, 90, 500, 310))
    assert balloon_chambers(single_mask) == ()


def test_triple_stacked_stepped_rectangles_and_triple_bubbles_split_into_three():
    from app.render.balloon_layout import balloon_chambers

    # 1. Three overlapping stepped rectangular boxes (staircase of 3)
    clean_rect = Image.new("RGB", (900, 900), "black")
    draw_r = ImageDraw.Draw(clean_rect)
    draw_r.rectangle((40, 30, 340, 220), fill="white")
    draw_r.rectangle((180, 220, 620, 520), fill="white")
    draw_r.rectangle((380, 520, 840, 820), fill="white")
    bgr_r = cv2.cvtColor(np.asarray(clean_rect), cv2.COLOR_RGB2BGR)
    mask_r = derive_bubble_mask(bgr_r, (80, 60, 800, 780))
    chambers_r = balloon_chambers(mask_r)
    assert len(chambers_r) == 3

    plans_r = plan_balloon_regions(bgr_r, bgr_r, [
        {"id": "r1", **_region((80, 70, 290, 180)), "bubble_mask": mask_r},
        {"id": "r2", **_region((230, 270, 560, 470)), "bubble_mask": mask_r},
        {"id": "r3", **_region((430, 570, 780, 770)), "bubble_mask": mask_r},
    ])
    assert [p["source_order"] for p in plans_r] == [["r1"], ["r2"], ["r3"]]

    # 2. Three overlapping round speech bubbles in a chain
    clean_ov = Image.new("RGB", (900, 900), "black")
    draw_o = ImageDraw.Draw(clean_ov)
    draw_o.ellipse((40, 40, 380, 340), fill="white")
    draw_o.ellipse((240, 250, 640, 590), fill="white")
    draw_o.ellipse((460, 500, 860, 850), fill="white")
    bgr_o = cv2.cvtColor(np.asarray(clean_ov), cv2.COLOR_RGB2BGR)
    mask_o = derive_bubble_mask(bgr_o, (100, 100, 800, 790))
    chambers_o = balloon_chambers(mask_o)
    assert len(chambers_o) == 3

    plans_o = plan_balloon_regions(bgr_o, bgr_o, [
        {"id": "o1", **_region((100, 110, 310, 260)), "bubble_mask": mask_o},
        {"id": "o2", **_region((310, 330, 560, 510)), "bubble_mask": mask_o},
        {"id": "o3", **_region((530, 580, 780, 760)), "bubble_mask": mask_o},
    ])
    assert [p["source_order"] for p in plans_o] == [["o1"], ["o2"], ["o3"]]


def test_overlapping_diagonal_double_bubble_splits_symmetrically_without_starving_second_lobe():
    """Two diagonally offset lobes whose Kiuyha bboxes overlap must both get verified disjoint masks."""
    clean = Image.new("RGB", (800, 800), "black")
    draw = ImageDraw.Draw(clean)
    draw.ellipse((80, 60, 520, 500), fill="white")
    draw.ellipse((280, 290, 700, 720), fill="white")
    bgr = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(bgr, (150, 150, 600, 600))

    # Diagonally overlapping Kiuyha boxes (mirrors P005/P017/P022/P077)
    plans = plan_balloon_regions(bgr, bgr, [
        {"id": "lobe_top", **_region((120, 120, 520, 520)), "bubble_mask": mask},
        {"id": "lobe_bot", **_region((280, 280, 660, 660)), "bubble_mask": mask},
    ])
    assert [p["source_order"] for p in plans] == [["lobe_top"], ["lobe_bot"]]
    assert plans[0]["bubble_mask"]["kind"] == "bubble"
    assert plans[1]["bubble_mask"]["kind"] == "bubble"
    top_bm, bot_bm = plans[0]["bubble_mask"]["bbox"], plans[1]["bubble_mask"]["bbox"]
    assert top_bm[2] < bot_bm[2] and top_bm[3] < bot_bm[3]
    assert bot_bm[0] > top_bm[0] and bot_bm[1] > top_bm[1]
    from app.render.composition import _interior
    m_top = _interior((0, 0, 800, 800), plans[0]["bubble_mask"], False) > 0
    m_bot = _interior((0, 0, 800, 800), plans[1]["bubble_mask"], False) > 0
    assert int((m_top & m_bot).sum()) == 0
