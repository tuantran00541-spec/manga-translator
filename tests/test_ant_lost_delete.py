"""Deletion locks (2026-12-28): ant-text + lost-dialogue mechanisms removed.

1. Letters-mask cap must not override the raw source cap (Genius ch2 p20:
   raw/manifest cap 40, letters-mask cap 18 -> size 38 ant text in a
   714x686 bubble; after deletion size 66, 2 lines).
2. Preserve regions must not lock objects out of Pass 1 on rerun
   (117 NV-empty objects in ch1 core sat in preserve regions).
3. A skip verdict must not delete the text Pass 1 read (119/119 skip
   objects had source_read erased).
4. Thought/shout empty objects must surface as finish blockers
   (ch1 thought p6/p11 escaped I-T3 entirely).
"""
import base64
import io

import cv2
import numpy as np
from PIL import Image

import app.render.page_renderer as pr
from app.manifest_utils import page_finish_blockers
from app.schemas import RenderRequest
from app.translation.waterfall_session import dedup_chapter_items, sanitize_l1_item


def test_letters_mask_cap_does_not_override_raw_cap():
    # Source: cap~40 letters. Letters mask: speck pieces cap ~18.
    src = np.full((800, 900, 3), 255, np.uint8)
    for i, line in enumerate(["I WILL ENTER THE", "ACADEMY AND BECOME", "A PROFESSOR."]):
        cv2.putText(src, line, (180, 300 + i * 55), cv2.FONT_HERSHEY_SIMPLEX, 1.55, (0, 0, 0), 4)
    src_pil = Image.fromarray(src)
    clean = Image.new("RGB", (900, 800), "white")
    mask = np.zeros((686, 714), dtype=np.uint8)
    for y in range(50, 600, 60):
        for x in range(50, 650, 60):
            mask[y:y + 18, x:x + 12] = 255
    buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buf, format="PNG")
    obj = {
        "id": "ant1", "container": "bubble", "typography_role": "thought",
        "region": {"x1": 97, "y1": 60, "x2": 811, "y2": 746},
        "letter_bounds": {"x1": 177, "y1": 250, "x2": 746, "y2": 406},
        "letters_mask": base64.b64encode(buf.getvalue()).decode("ascii"),
        "source_cap_px": 40,
        "translation": "Ta sẽ vào học viện và trở thành giáo sư.",
        "auto_translation": "Ta sẽ vào học viện và trở thành giáo sư.",
        "auto_generated": True, "origin": "detector",
        "style": {"horizontalAlign": "center", "verticalAlign": "middle"},
    }
    captured = []
    real = pr.render_text_in_box

    def spy(*a, **k):
        captured.append(k.get("source_cap_px"))
        return real(*a, **k)

    pr.render_text_in_box = spy
    try:
        verdicts = []
        pr.render_text_objects(
            clean.copy(), RenderRequest(chapter_id="t", page_index=0, translations={}),
            [obj], *({} for _ in range(10)), verdicts=verdicts,
            source_image_loader=lambda: src_pil)
    finally:
        pr.render_text_in_box = real
    assert captured and captured[0] >= 35, captured
    assert verdicts and verdicts[0]["size"] >= 55, verdicts


def test_preserve_region_does_not_lock_object_out_of_pass1():
    page = {"original": "x.png", "height": 1000,
            "preserve_regions": [{"x1": 0, "y1": 0, "x2": 500, "y2": 500}],
            "text_objects": [
                {"id": "a", "region": {"x1": 10, "y1": 10, "x2": 300, "y2": 200}},
                {"id": "b", "region": {"x1": 10, "y1": 600, "x2": 300, "y2": 800}},
            ]}
    items, _, _ = dedup_chapter_items([page], [0])
    assert [i.obj_id for i in items] == ["a", "b"]


def test_skip_verdict_keeps_read_text():
    assert sanitize_l1_item("HOW DID IT COME TO THIS?", "skip", False) == (
        "HOW DID IT COME TO THIS?", "skip")
    assert sanitize_l1_item("", "skip", False) == ("", "skip")


def test_thought_and_shout_empty_surface_as_blockers():
    for kind in ("thought", "shout"):
        page = {"text_objects": [{
            "id": "t1", "vision_kind": kind, "container": None,
            "source_read": "HOW DID IT COME TO THIS?", "translation": "",
        }]}
        kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
        assert "dialogue_missing_translation" in kinds, (kind, kinds)


def test_pass2_chunk_524_splits_to_per_line():
    """Provider 524 on a multi-line chunk must not drop the chunk:
    resilient translation splits to single lines (Genius ch1/ch3)."""
    from app.translation.reader_first import ReaderFirstClient

    client = object.__new__(ReaderFirstClient)

    def fake(chunk, history=None, **kwargs):
        if len(chunk) > 1:
            raise RuntimeError("HTTP 524")
        return {"translations": [{"id": chunk[0]["id"], "text": "x"}]}, []

    client._translate_script_chunk = fake
    res, _ = client._translate_chunk_resilient(
        [{"id": i} for i in range(4)], history=[])
    assert [t["id"] for t in res["translations"]] == [0, 1, 2, 3]
