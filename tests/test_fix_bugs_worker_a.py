"""Worker A root fixes: shared bubble evidence, force_painted removal,
letter=letter_block, single-chamber merge, OCR promotion before Pass 2."""
import inspect
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.ai_mode.chapter_flow import _collect_pass1_skip_and_preserve, _promote_skipped_bubble_ocr
from app.bubble_evidence import (
    bubble_mask_evidence,
    derive_container_hint,
    has_bubble_evidence,
    has_source_ink,
)
from app.detector.bubble_mask import derive_bubble_mask
from app.render.balloon_layout import plan_balloon_regions
from app.translation.waterfall_session import dedup_chapter_items

ROWS = [[[10, 90]]] * 8


def _region(box):
    return dict(zip(("x1", "y1", "x2", "y2"), box))


# --- bug1: shared bubble evidence -------------------------------------------

def test_bubble_mask_rows_are_evidence_rect_and_empty_are_not():
    assert bubble_mask_evidence({"kind": "bubble", "rows": ROWS})
    assert not bubble_mask_evidence({"kind": "rect", "rows": ROWS})
    assert not bubble_mask_evidence({"kind": "bubble", "rows": []})
    assert not bubble_mask_evidence({"kind": "bubble", "rows": [[], []]})
    assert not bubble_mask_evidence(None)


def test_outline_only_bubble_counts_everywhere():
    obj = {"container": "free", "bubble_mask": {"kind": "bubble", "rows": ROWS}}
    assert has_bubble_evidence(obj)
    assert derive_container_hint(obj) == "bubble"
    assert derive_container_hint({"container": "spiky"}) == "spiky"
    assert derive_container_hint({"container": "box"}) == "box"
    assert derive_container_hint({}) == "box"


def test_dedup_container_hint_carries_outline_evidence():
    page = {"original": "x.png", "height": 400, "text_objects": [
        {"id": "a", "region": _region((10, 10, 160, 110)), "container": "free",
         "bubble_mask": {"kind": "bubble", "bbox": [0, 0, 200, 140], "rows": ROWS}},
        {"id": "b", "region": _region((10, 200, 160, 300)), "container": "free",
         "bubble_mask": {"kind": "rect", "bbox": [0, 190, 200, 320]}},
    ]}
    items, _, _ = dedup_chapter_items([page], [0])
    assert [it.container_hint for it in items] == ["bubble", "free"]


def test_has_ink_counts_raw_text():
    assert has_source_ink({}, "Wait...")
    assert not has_source_ink({}, "  ")
    assert has_source_ink({"source_cap_px": 20}, "")


def test_pass1_skip_with_read_text_is_not_preserved_or_skip_cleaned():
    item = SimpleNamespace(page_index=0, obj_id="a", l1_done=True, kind="skip",
                           raw_text="I will not leave you behind.")
    obj = {"id": "a", "region": _region((10, 10, 200, 90)), "vision_kind": ""}
    skip_ids, preserve = _collect_pass1_skip_and_preserve([item], {0: {"a": obj}}, {0})
    assert skip_ids == {} and preserve == {}


# --- bug7: OCR promotion before Pass 2 ---------------------------------------

def _item(**kw):
    base = dict(raw_text="", ocr_text="", kind="skip", verified_balloon=False,
                container_hint="box")
    return SimpleNamespace(**{**base, **kw})


def test_promote_ocr_fills_empty_bubble_before_pass2():
    spiky = _item(container_hint="spiky")
    plain = _item()
    have_ocr = _item(verified_balloon=True, ocr_text="Already read.")
    read = _item(container_hint="bubble", raw_text="Pass one read.", kind="speech")
    calls = []
    promoted = _promote_skipped_bubble_ocr(
        [spiky, plain, have_ocr, read],
        lambda it: calls.append(it) or "Recovered line.",
    )
    assert promoted == 2
    assert (spiky.raw_text, spiky.kind) == ("Recovered line.", "speech")
    assert (have_ocr.raw_text, have_ocr.kind) == ("Already read.", "speech")
    assert plain.raw_text == "" and read.raw_text == "Pass one read."
    assert calls == [spiky]


# --- bug9: single-chamber merge ----------------------------------------------

def test_single_chamber_fragments_merge_into_one_plan():
    clean = Image.new("RGB", (520, 400), "white")
    ImageDraw.Draw(clean).ellipse((16, 46, 503, 356), outline="black", width=4)
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    whole = derive_bubble_mask(image, (85, 148, 432, 260))
    boxes = [
        {"id": "box_a", **_region((85, 155, 260, 238)), "bubble_mask": whole},
        {"id": "box_b", **_region((260, 151, 440, 239)), "bubble_mask": whole},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert len(plans) == 1
    assert plans[0]["source_order"] == ["box_a", "box_b"]


def test_single_rectangle_fragments_merge_as_box():
    clean = Image.new("RGB", (600, 400), "black")
    ImageDraw.Draw(clean).rectangle((60, 50, 540, 350), fill="white")
    image = cv2.cvtColor(np.asarray(clean), cv2.COLOR_RGB2BGR)
    mask = derive_bubble_mask(image, (100, 90, 500, 310))
    boxes = [
        {"id": "l1", **_region((110, 110, 490, 190)), "bubble_mask": mask},
        {"id": "l2", **_region((110, 210, 490, 290)), "bubble_mask": mask},
    ]
    plans = plan_balloon_regions(image, image, boxes)
    assert len(plans) == 1 and plans[0]["container"] == "box"
    assert plans[0]["source_order"] == ["l1", "l2"]


# --- bug2 + bug8: no backdoors ------------------------------------------------

def test_force_painted_backdoor_is_gone():
    from app.render import page_renderer

    assert "force_painted" not in inspect.getsource(page_renderer)


def test_unresolvable_collision_is_skipped_not_force_painted():
    from app.render.page_renderer import render_text_objects
    from app.routers import render_commit
    from app.schemas import RenderRequest

    def obj(oid, text):
        region = _region((15, 10, 125, 43))
        return {"id": oid, "region": region, "auto_geometry": dict(region),
                "auto_generated": False, "origin": "manual", "translation": text,
                "auto_translation": text, "container": "free",
                "style": {"fontSize": 23, "strokeWidth": 0}}

    image = Image.new("RGB", (140, 54), "white")
    req = RenderRequest(chapter_id="sample", page_index=0, translations={})
    styles = render_commit._request_style_maps(req)
    verdicts = []
    count = render_text_objects(
        image, req, [obj("a", "MMMMMM"), obj("b", "WWWWWWWW")],
        *styles.values(), verdicts=verdicts)
    by_id = {v["id"]: v for v in verdicts}
    assert count == 1
    assert by_id["b"]["guard"] == "skipped_collision" and by_id["b"]["review"]


def test_letter_is_letter_block_only():
    from app.render import text_renderer

    src = inspect.getsource(text_renderer.auto_fit)
    assert "letter = letter_block\n" in src
    assert "letter_block or source_letter_box" not in src
