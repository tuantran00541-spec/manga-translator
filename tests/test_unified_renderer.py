"""Tests for the unified deterministic Kiuyha-box renderer (after legacy stack removal)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from app.render.page_renderer import render_boxes_legacy, render_text_objects
from app.schemas import RenderRequest


def _ink_count(img: Image.Image) -> int:
    arr = np.asarray(img.convert("L"))
    return int(np.count_nonzero(arr < 245))


def test_unified_renderer_draws_dialogue_inside_kiuyha_box():
    img = Image.new("RGB", (500, 300), (255, 255, 255))
    obj = {
        "id": "o1",
        "translation": "Ta sẽ không bao giờ lùi bước!",
        "region": {"x1": 60, "y1": 50, "x2": 440, "y2": 220},
        "container": "bubble",
    }
    verdicts: list[dict] = []
    req = RenderRequest(chapter_id="c1", page_index=0, translations={"o1": obj["translation"]})
    count = render_text_objects(img, req, [obj], {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, verdicts=verdicts)
    assert count == 1
    assert verdicts and verdicts[0]["guard"] == "clear"
    assert _ink_count(img) > 100


def test_unified_renderer_supports_manual_rotation():
    img_flat = Image.new("RGB", (400, 300), (255, 255, 255))
    img_rot = Image.new("RGB", (400, 300), (255, 255, 255))
    obj_flat = {"id": "r1", "translation": "Xin chào!", "region": {"x1": 60, "y1": 80, "x2": 340, "y2": 180}, "rotation": 0.0}
    obj_rot = {"id": "r1", "translation": "Xin chào!", "region": {"x1": 60, "y1": 80, "x2": 340, "y2": 180}, "rotation": 25.0}
    req = RenderRequest(chapter_id="c1", page_index=0, translations={"r1": "Xin chào!"})
    render_text_objects(img_flat, req, [obj_flat], {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
    render_text_objects(img_rot, req, [obj_rot], {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
    assert _ink_count(img_rot) > 50
    assert not np.array_equal(np.asarray(img_flat), np.asarray(img_rot))


def test_unified_renderer_partitions_double_bubbles_cleanly():
    img = Image.new("RGB", (400, 500), (255, 255, 255))
    objs = [
        {"id": "top", "translation": "Câu trên đây!", "region": {"x1": 60, "y1": 40, "x2": 340, "y2": 260}},
        {"id": "bot", "translation": "Câu dưới đây!", "region": {"x1": 60, "y1": 180, "x2": 340, "y2": 420}},
    ]
    verdicts: list[dict] = []
    req = RenderRequest(chapter_id="c1", page_index=0, translations={"top": "Câu trên đây!", "bot": "Câu dưới đây!"})
    count = render_text_objects(img, req, objs, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, verdicts=verdicts)
    assert count == 2
    by_id = {v["id"]: v["frame"] for v in verdicts}
    assert by_id["top"][3] <= by_id["bot"][1] + 40


def test_unified_renderer_strips_llm_emoji_without_crashing():
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    obj = {"id": "e1", "translation": "Tuyệt vời quá 🔥✨!", "region": {"x1": 40, "y1": 40, "x2": 360, "y2": 160}}
    req = RenderRequest(chapter_id="c1", page_index=0, translations={"e1": obj["translation"]})
    count = render_text_objects(img, req, [obj], {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
    assert count == 1
    assert _ink_count(img) > 40


def test_legacy_boxes_adapter_delegates_to_unified_renderer():
    img = Image.new("RGB", (400, 260), (255, 255, 255))
    page = {"boxes": [{"x1": 50, "y1": 50, "x2": 350, "y2": 190}]}
    req = RenderRequest(chapter_id="c1", page_index=0, translations={"0": "Chế độ thủ công vẫn chạy!"})
    count = render_boxes_legacy(img, req, page, {}, {}, {}, {}, {}, {}, {}, {}, {})
    assert count == 1
    assert _ink_count(img) > 80
