"""Forensic fixes 2026-12-12, steps 2+3: unboxed parser, tool schema
contract, soft-skip. Each test pins a failure observed in live runs:
- missed text reported as {"box": [...]} / {"box": "x1,y1,x2,y2"} was dropped
- inspect_region region corners optional -> model omitted x2 and looped
- skip_pages destroyed boxes/clean with no backup; bool("false") skipped
"""
from __future__ import annotations

import copy
import json
from contextlib import nullcontext

import pytest

from app.agent import app_bridge
from app.agent.tools import ToolError
from app.ai_mode import postprocess_tools as ppt
from app.box_format import scaled_box

CID = "deadbeef"


# --- 1. unboxed parser -----------------------------------------------------

def test_scaled_box_accepts_every_shape_models_emit():
    assert scaled_box({"x1": 0, "y1": 0, "x2": 500, "y2": 500}, 800, 600) == (0.0, 0.0, 400.0, 300.0)
    # Live-run shapes that used to be silently dropped
    assert scaled_box({"slice": 1, "box": [555, 750, 795, 805]}, 1000, 1000) == (555.0, 750.0, 795.0, 805.0)
    assert scaled_box({"box": "65,130,905,265", "slice": 1}, 1000, 1000) == (65.0, 130.0, 905.0, 265.0)
    assert scaled_box([0, 0, 500, 500], 800, 600) == (0.0, 0.0, 400.0, 300.0)
    assert scaled_box("0 0 500 500", 800, 600) == (0.0, 0.0, 400.0, 300.0)
    assert scaled_box({"box": "[0, 0, 500, 500]"}, 800, 600) == (0.0, 0.0, 400.0, 300.0)
    assert scaled_box({"box": [-5, 0, 1200, 500]}, 800, 600) == (0.0, 0.0, 800.0, 300.0)


def test_scaled_box_rejects_malformed_boxes():
    for bad in (
        {"box": [1, 2, 3]},
        {"box": [1, 2, 3, 4, 5]},
        {"box": "1,2,3"},
        {"box": "a,b,c,d"},
        {"box": [True, 0, 500, 500]},
        {"x1": True, "y1": 0, "x2": 500, "y2": 500},
        {"box": [float("nan"), 0, 500, 500]},
        {"box": [500, 500, 100, 100]},
        {"slice": 1},
        None, 42, "hello",
    ):
        assert scaled_box(bad, 800, 600) is None, bad


def test_unboxed_box_forms_survive_vision_parser():
    from app.translation.vision import _TRANSLATIONS_SCHEMA, _safe_unboxed_box

    assert _safe_unboxed_box({"slice": 1, "box": [555, 750, 795, 805]}, 1000, 1000) is not None
    assert _safe_unboxed_box({"box": "65,130,905,265", "slice": 1}, 1000, 1000) is not None
    assert _safe_unboxed_box({"x1": 65, "y1": 130, "x2": 905, "y2": 265}, 1000, 1000) is not None
    unboxed_items = _TRANSLATIONS_SCHEMA["properties"]["unboxed"]["items"]
    assert unboxed_items["required"] == ["x1", "y1", "x2", "y2"]


# --- 2. tool schema contract ----------------------------------------------

def _walk_objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            yield node
        for value in node.values():
            yield from _walk_objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_objects(value)


def test_postprocess_schemas_are_closed_and_region_corners_required():
    by_name = {t["function"]["name"]: t["function"] for t in ppt.POSTPROCESS_TOOL_SCHEMAS}
    assert set(by_name) == {
        "inspect_region", "clean_region", "preserve_region",
        "edit_box", "edit_text_layout", "skip_pages",
    }
    for name, fn in by_name.items():
        for obj in _walk_objects(fn["parameters"]):
            assert obj.get("additionalProperties") is False, (name, obj)
        for prop in ("region", "regions"):
            schema = fn["parameters"]["properties"].get(prop)
            if schema is None:
                continue
            item = schema["items"] if prop == "regions" else schema
            assert item["required"] == ["x1", "y1", "x2", "y2"], (name, prop)
    assert by_name["inspect_region"]["parameters"]["required"] == ["page_index"]
    assert by_name["clean_region"]["parameters"]["required"] == ["page_index", "mode"]
    assert by_name["preserve_region"]["parameters"]["required"] == ["page_index", "action"]
    assert by_name["edit_box"]["parameters"]["required"] == ["page_index", "action"]
    assert by_name["edit_text_layout"]["parameters"]["required"] == ["page_index", "action"]
    assert by_name["skip_pages"]["parameters"]["required"] == ["page_indices", "skipped"]
    assert "region" in by_name["clean_region"]["parameters"]["properties"]
    assert "region" in by_name["preserve_region"]["parameters"]["properties"]
    assert "regions" in by_name["edit_text_layout"]["parameters"]["properties"]
    style = by_name["edit_text_layout"]["parameters"]["properties"]["style"]
    assert "additionalProperties" not in style


class _FakeRegistry:
    def __init__(self):
        self.tools = {}
        self.reserved = set()
        self.meta = {}

    def tool(self, spec, handler, *, kind="read", group="app", always_ask=False):
        self.tools[spec["name"]] = handler
        self.meta[spec["name"]] = spec


def test_bridge_schemas_are_closed_and_skip_requires_skipped():
    reg = _FakeRegistry()
    app_bridge.register(reg)
    assert reg.meta, "no bridge tools registered"
    for name, spec in reg.meta.items():
        for obj in _walk_objects(spec["parameters"]):
            assert obj.get("additionalProperties") is False, (name, obj)
    skip = reg.meta["app_skip_pages"]["parameters"]
    assert skip["required"] == ["chapter_id", "page_indices", "skipped"]
    for tool in ("app_crop_inspect", "app_edit_boxes", "app_edit_text_object"):
        region = reg.meta[tool]["parameters"]["properties"]["region"]
        assert region["required"] == ["x1", "y1", "x2", "y2"], tool
    style = reg.meta["app_edit_text_object"]["parameters"]["properties"]["style"]
    assert "additionalProperties" not in style


def test_region_missing_corner_error_names_the_field():
    with pytest.raises(ValueError, match="missing required field.*x2"):
        ppt._normalize_regions(None, {"x1": 1, "y1": 2, "y2": 4})


def test_parse_strict_bool():
    assert ppt.parse_strict_bool(True, "skipped") is True
    assert ppt.parse_strict_bool("false", "skipped") is False
    assert ppt.parse_strict_bool(" True ", "skipped") is True
    for bad in ("yes", "1", "", 1, 0, None, [], {}):
        with pytest.raises(ValueError):
            ppt.parse_strict_bool(bad, "skipped")


# --- 3. soft-skip ----------------------------------------------------------

def _make_manifest():
    return {
        "chapter_id": CID,
        "pages": [
            {
                "original": "raw/001.png", "clean": "proc/clean_001.png",
                "skipped": False, "process_required": False,
                "boxes": [{"id": "b0", "x1": 20, "y1": 30, "x2": 120, "y2": 90}],
                "balloons": [{"id": "bal0"}],
                "text_objects": [{"id": "t0", "translation": "Xin chao"}],
            },
            {
                "original": "raw/002.png", "clean": "proc/clean_002.png",
                "skipped": False, "process_required": False,
                "boxes": [{"id": "b1", "x1": 1, "y1": 2, "x2": 3, "y2": 4}],
                "text_objects": [],
            },
        ],
    }


@pytest.fixture()
def soft_skip_env(monkeypatch):
    """In-memory manifest + fake pipeline whose mark_skipped destroys
    boxes/clean exactly like the real one (pipeline.py)."""
    manifest = _make_manifest()
    calls = []

    class _DestructivePipeline:
        def mark_skipped(self, chapter_id, indices, *, skipped=True):
            calls.append((list(indices), skipped))
            for idx in indices:
                page = manifest["pages"][idx]
                page["skipped"] = skipped
                if skipped:
                    page["clean"] = None
                    page["boxes"] = []
                    page.pop("balloons", None)
                    page["process_required"] = False
                else:
                    page["process_required"] = True
            return manifest

    import app.dependencies as deps
    import app.manifest_utils as m_utils

    monkeypatch.setattr(deps, "pipeline", _DestructivePipeline())
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(m_utils, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(m_utils, "get_manifest_lock", lambda c: nullcontext())
    return manifest, calls


def test_skip_preserves_boxes_clean_and_unskip_restores(soft_skip_env):
    manifest, calls = soft_skip_env
    res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": [0], "skipped": True})
    assert res["ok"] is True and res["changed_pages"] == [0] and res["backup_pages"] == [0]
    page = manifest["pages"][0]
    assert page["skipped"] is True
    assert page["clean"] == "proc/clean_001.png"
    assert [b["id"] for b in page["boxes"]] == ["b0"]
    assert page["balloons"] == [{"id": "bal0"}]
    assert page["skip_backup"]["boxes"][0]["id"] == "b0"
    assert calls == [([0], True)]

    res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": [0], "skipped": False})
    assert res["ok"] is True and res["changed_pages"] == [0]
    page = manifest["pages"][0]
    assert page["skipped"] is False
    assert page["clean"] == "proc/clean_001.png"
    assert [b["id"] for b in page["boxes"]] == ["b0"]
    assert page["process_required"] is False
    assert "skip_backup" not in page


def test_unskip_restores_from_backup_after_legacy_destructive_skip(soft_skip_env):
    manifest, _ = soft_skip_env
    page = manifest["pages"][0]
    page["skip_backup"] = {
        "clean": page["clean"], "boxes": copy.deepcopy(page["boxes"]),
        "balloons": copy.deepcopy(page["balloons"]), "process_required": False,
    }
    page.update({"skipped": True, "clean": None, "boxes": [], "process_required": False})
    page.pop("balloons")

    res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": [0], "skipped": False})
    assert res["ok"] is True and res["restored_pages"] == [0]
    assert page["skipped"] is False
    assert page["clean"] == "proc/clean_001.png"
    assert [b["id"] for b in page["boxes"]] == ["b0"]
    assert page["balloons"] == [{"id": "bal0"}]
    assert "skip_backup" not in page


def test_skip_string_false_does_not_skip_and_bad_bool_errors(soft_skip_env):
    manifest, calls = soft_skip_env
    res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": [0], "skipped": "false"})
    assert res["ok"] is True and res["skipped"] is False and res["changed"] is False
    assert manifest["pages"][0]["skipped"] is False
    for bad in ("yes", 1, None):
        res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": [0], "skipped": bad})
        assert res["ok"] is False, bad
    res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": [0]})
    assert res["ok"] is False and res["error"] == "missing_skipped"
    assert manifest["pages"][0]["skipped"] is False


def test_skip_indices_strict_deduped_and_echoed_honestly(soft_skip_env):
    manifest, _ = soft_skip_env
    res = ppt.execute_postprocess_tool(
        CID, "skip_pages", {"page_indices": [1, 1, 99], "skipped": True})
    assert res["ok"] is True
    assert res["page_indices"] == [1]
    assert res["valid_indices"] == [1]
    assert res["out_of_range_indices"] == [99]
    assert res["requested_indices"] == [1, 99]   
    assert manifest["pages"][1]["skipped"] is True
    for bad in ([True], [1.5], ["1"], "1", []):
        res = ppt.execute_postprocess_tool(CID, "skip_pages", {"page_indices": bad, "skipped": True})
        assert res["ok"] is False, bad


def test_bridge_skip_requires_skipped_and_echoes_applied_only(soft_skip_env):
    manifest, _ = soft_skip_env
    with pytest.raises(ToolError, match="skipped.*required"):
        app_bridge._skip_pages(None, {"chapter_id": CID, "page_indices": [0]})
    assert manifest["pages"][0]["skipped"] is False

    out = json.loads(app_bridge._skip_pages(
        None, {"chapter_id": CID, "page_indices": [0, 99], "skipped": True}))
    assert out["page_indices"] == [0] and out["out_of_range_indices"] == [99]
    assert out["skipped"] is True and manifest["pages"][0]["skipped"] is True
    assert [b["id"] for b in manifest["pages"][0]["boxes"]] == ["b0"]

    out = json.loads(app_bridge._skip_pages(
        None, {"chapter_id": CID, "page_indices": [0], "skipped": "false"}))
    assert out["skipped"] is False and manifest["pages"][0]["skipped"] is False

    with pytest.raises(ToolError):
        app_bridge._skip_pages(None, {"chapter_id": CID, "page_indices": [0], "skipped": "yes"})


def test_edit_text_layout_update_accepts_regions_array(monkeypatch):
    manifest = _make_manifest()
    recorded: list[tuple[int, str, dict]] = []

    class _Pipeline:
        def update_text_object(self, chapter_id, page_index, obj_id, changes):
            recorded.append((page_index, obj_id, copy.deepcopy(changes)))
            for obj in manifest["pages"][page_index]["text_objects"]:
                if obj["id"] == obj_id:
                    obj.update(changes)
            return manifest

    import app.dependencies as deps
    import app.manifest_utils as m_utils

    monkeypatch.setattr(deps, "pipeline", _Pipeline())
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)

    res = ppt.execute_postprocess_tool(
        CID,
        "edit_text_layout",
        {
            "page_index": 0,
            "action": "update",
            "obj_id": "t0",
            "regions": [{"x1": 10, "y1": 20, "x2": 110, "y2": 80}],
        },
    )
    assert res["ok"] is True and res["changed"] is True
    assert recorded == [(0, "t0", {"region": {"x1": 10, "y1": 20, "x2": 110, "y2": 80}})]
    assert manifest["pages"][0]["text_objects"][0]["region"] == {"x1": 10, "y1": 20, "x2": 110, "y2": 80}
