from __future__ import annotations

import copy
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.agent import app_bridge
from app.agent.tools import ToolError
from app.ai_mode import postprocess_tools as ppt


class _FakeRegistry:
    def __init__(self):
        self.tools = {}
        self.reserved = set()
        self.meta = {}

    def tool(self, spec, handler, *, kind="read", group="app", always_ask=False):
        name = spec["name"]
        self.tools[name] = handler
        self.meta[name] = {"spec": spec, "kind": kind, "group": group, "always_ask": always_ask}


def _make_chapter_fixture(tmp_path: Path, monkeypatch):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    cid = "deadbeef"
    (raw_dir / cid).mkdir(parents=True)
    (proc_dir / cid).mkdir(parents=True)

    orig_path = raw_dir / cid / "001.png"
    clean_path = proc_dir / cid / "clean_001.png"
    rend_path = proc_dir / cid / "rendered_001.png"
    img_orig = np.full((300, 240, 3), (240, 240, 240), dtype=np.uint8)
    img_clean = np.full((300, 240, 3), (200, 220, 240), dtype=np.uint8)
    img_rend = np.full((300, 240, 3), (180, 240, 200), dtype=np.uint8)
    cv2.imwrite(str(orig_path), img_orig)
    cv2.imwrite(str(clean_path), img_clean)
    cv2.imwrite(str(rend_path), img_rend)

    manifest = {
        "chapter_id": cid,
        "pages": [
            {
                "original": str(orig_path),
                "clean": str(clean_path),
                "rendered": str(rend_path),
                "width": 240,
                "height": 300,
                "skipped": False,
                "boxes": [
                    {"id": "b0", "x1": 20, "y1": 30, "x2": 120, "y2": 90, "confidence": 0.91},
                ],
                "text_objects": [
                    {
                        "id": "t0",
                        "region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90},
                        "translation": "Xin chào",
                    }
                ],
                "preserve_regions": [{"x1": 10, "y1": 200, "x2": 60, "y2": 260}],
                "residue_regions": [{"x1": 25, "y1": 35, "x2": 80, "y2": 60}],
            }
        ],
    }

    import app.config as app_cfg
    import app.manifest_utils as m_utils

    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(ppt, "RAW_DIR", raw_dir)
    monkeypatch.setattr(ppt, "BASE_DIR", tmp_path)
    monkeypatch.setattr(app_bridge, "BASE_DIR", tmp_path)
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(m_utils, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(m_utils, "get_manifest_lock", lambda c: nullcontext())
    return cid, manifest, raw_dir, proc_dir


def test_inspect_page_comparison_handles_boolean_rendered_flag_from_output_dir(tmp_path, monkeypatch):
    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    out_dir = tmp_path / "output"
    (out_dir / cid).mkdir(parents=True)
    rend_img = np.full((300, 240, 3), (120, 200, 250), dtype=np.uint8)
    cv2.imwrite(str(out_dir / cid / "page_000.png"), rend_img)
    manifest["pages"][0]["rendered"] = True  # real manifest stores bool True
    import app.config as app_cfg
    monkeypatch.setattr(app_cfg, "OUTPUT_DIR", out_dir)

    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {
        "page_index": 0, "region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90}, "pad": 10,
    })
    assert res["ok"] is True
    # panels upscaled to readable width: 3*420 + 2*4 separators; height 80*420/120 + 24 header
    assert res["size"] == [1268, 304]


def test_app_bridge_registers_all_post_processing_tools():
    reg = _FakeRegistry()
    app_bridge.register(reg)
    expected = {
        "app_crop_inspect",
        "app_repaint_region",
        "app_restore_region",
        "app_reset_manual_clean",
        "app_edit_boxes",
        "app_edit_text_object",
    }
    assert expected.issubset(reg.tools.keys())
    assert reg.meta["app_crop_inspect"]["kind"] == "read"
    for name in expected - {"app_crop_inspect"}:
        assert reg.meta[name]["kind"] == "edit"


def test_app_page_exposes_clean_path_boxes_and_residue(tmp_path, monkeypatch):
    cid, _manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    out = json.loads(app_bridge._page(None, {"chapter_id": cid, "page_index": 0}))
    assert out["cleaned_path"].endswith("clean_001.png")
    assert len(out["boxes"]) == 1
    assert out["boxes"][0]["index"] == 0
    assert out["boxes"][0]["id"] == "b0"
    assert len(out["preserve_regions"]) == 1
    assert len(out["residue_regions"]) == 1


def test_inspect_page_comparison_supports_obj_id_and_3panel_compare(tmp_path, monkeypatch):
    cid, _manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    out = json.loads(
        app_bridge._crop_inspect(
            None,
            {
                "chapter_id": cid,
                "page_index": 0,
                "obj_id": "t0",
                "pad": 10,
            },
        )
    )
    assert out["kind"] == "compare"
    assert out["crop_box"] == [10, 20, 130, 100]
    assert out["regions"][0]["objects"][0]["translation"] == "Xin chào"
    crop_file = tmp_path / out["crop_path"]
    assert crop_file.is_file()
    im = cv2.imread(str(crop_file))
    # panels upscaled to 420px readable width: 3*420 + two 4px separators = 1268px;
    # height = 80 * (420/120) + 24px header = 304px
    assert im.shape[:2] == (304, 1268)


def test_hybrid_clean_gate_blocks_ai_mode_when_disabled_and_allows_when_enabled(tmp_path, monkeypatch):
    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    import app.dependencies as deps
    import app.inpaint.api_inpaint as api_inp

    ai_calls = []

    class _FakePipeline:
        def repaint_mask_ai(self, c, pi, mask, *, provider_id=None, model=None, quality=None):
            ai_calls.append((c, pi, model))
            return manifest

    monkeypatch.setattr(deps, "pipeline", _FakePipeline())

    # 1. Disabled -> structured notice returned (not crashing, never calls repaint_mask_ai)
    monkeypatch.setattr(api_inp, "load_inpaint_settings", lambda: {"enabled": False, "hybrid_auto": False, "max_api_calls_per_chapter": 3})
    blocked = json.loads(app_bridge._repaint_region(None, {
        "chapter_id": cid, "page_index": 0, "mode": "ai",
        "regions": [{"x1": 10, "y1": 10, "x2": 50, "y2": 50}],
    }))
    assert blocked["ok"] is False
    assert blocked["reason"] == "hybrid_clean_disabled"
    assert len(ai_calls) == 0

    # 2. Enabled + hybrid_auto=True -> allowed up to max_api_calls_per_chapter=1
    monkeypatch.setattr(api_inp, "load_inpaint_settings", lambda: {"enabled": True, "hybrid_auto": True, "max_api_calls_per_chapter": 1})
    state = {"used": 0}
    ok_res = ppt.execute_postprocess_tool(cid, "clean_region", {
        "page_index": 0, "mode": "ai", "model": "img-1",
        "regions": [{"x1": 10, "y1": 10, "x2": 50, "y2": 50}],
    }, ai_calls_state=state)
    assert ok_res["ok"] is True
    assert state["used"] == 1
    assert len(ai_calls) == 1

    # 3. Second call hits quota -> blocked cleanly
    quota_res = ppt.execute_postprocess_tool(cid, "clean_region", {
        "page_index": 0, "mode": "ai",
        "regions": [{"x1": 10, "y1": 10, "x2": 50, "y2": 50}],
    }, ai_calls_state=state)
    assert quota_res["ok"] is False
    assert quota_res["reason"] == "hybrid_clean_quota_reached"
    assert len(ai_calls) == 1


def test_app_repaint_restore_preserve_remove_and_box_text_tools(tmp_path, monkeypatch):
    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    calls = []

    class _FakePipeline:
        def repaint_mask(self, c, pi, mask, *, force_lama=False):
            calls.append(("repaint_mask", c, pi, int(mask.sum() > 0), force_lama))
            return manifest

        def preserve_and_reinpaint(self, c, pi, regions):
            calls.append(("preserve_and_reinpaint", c, pi, len(regions)))
            return manifest

        def restore_mask(self, c, pi, mask):
            calls.append(("restore_mask", c, pi, int(mask.sum() > 0)))
            return manifest

        def reset_manual_mask(self, c, pi):
            calls.append(("reset_manual_mask", c, pi))
            return manifest

        def add_manual_boxes(self, c, pi, rects):
            calls.append(("add_manual_boxes", c, pi, rects))
            return manifest

        def update_box(self, c, pi, bi, x1, y1, x2, y2):
            calls.append(("update_box", c, pi, bi, (x1, y1, x2, y2)))
            return manifest

        def remove_box(self, c, pi, bi):
            calls.append(("remove_box", c, pi, bi))
            return manifest

        def create_text_object(self, c, pi, shape, region):
            calls.append(("create_text_object", c, pi, shape, region))
            manifest["pages"][pi]["text_objects"].append({"id": "t_new", "region": region})
            return manifest

        def update_text_object(self, c, pi, oid, changes):
            calls.append(("update_text_object", c, pi, oid, changes))
            return manifest

        def delete_text_object(self, c, pi, oid):
            calls.append(("delete_text_object", c, pi, oid))
            return manifest

        def mark_skipped(self, c, indices, *, skipped=True):
            calls.append(("mark_skipped", c, indices, skipped))

    import app.dependencies as deps

    monkeypatch.setattr(deps, "pipeline", _FakePipeline())

    # Empty args must fail cleanly (never silently succeed if a tool call is truncated)
    bad = ppt.execute_postprocess_tool(cid, "edit_box", {})
    assert bad["ok"] is False

    r1 = json.loads(app_bridge._repaint_region(None, {
        "chapter_id": cid, "page_index": 0, "mode": "lama",
        "regions": [{"x1": 10, "y1": 10, "x2": 50, "y2": 50}],
    }))
    assert r1["mode"] == "lama"

    json.loads(app_bridge._restore_region(None, {
        "chapter_id": cid, "page_index": 0, "preserve": True,
        "regions": [{"x1": 5, "y1": 5, "x2": 40, "y2": 40}],
    }))
    json.loads(app_bridge._restore_region(None, {
        "chapter_id": cid, "page_index": 0, "preserve": False,
        "regions": [{"x1": 5, "y1": 5, "x2": 40, "y2": 40}],
    }))
    # Remove mistaken preserve_region
    rem_res = ppt.execute_postprocess_tool(cid, "preserve_region", {
        "page_index": 0, "action": "remove",
        "regions": [{"x1": 10, "y1": 200, "x2": 60, "y2": 260}],
    })
    assert rem_res["ok"] is True and rem_res["removed_count"] == 1
    assert manifest["pages"][0]["preserve_regions"] == []

    # skip_pages
    sk_res = ppt.execute_postprocess_tool(cid, "skip_pages", {"page_indices": [0], "skipped": True})
    assert sk_res["ok"] is True

    json.loads(app_bridge._reset_manual_clean(None, {"chapter_id": cid, "page_index": 0}))

    json.loads(app_bridge._edit_boxes(None, {
        "chapter_id": cid, "page_index": 0, "action": "add",
        "regions": [{"x1": 10, "y1": 10, "x2": 90, "y2": 70}],
    }))
    json.loads(app_bridge._edit_boxes(None, {
        "chapter_id": cid, "page_index": 0, "action": "update", "box_index": 0,
        "region": {"x1": 15, "y1": 15, "x2": 95, "y2": 75},
    }))
    json.loads(app_bridge._edit_boxes(None, {
        "chapter_id": cid, "page_index": 0, "action": "remove", "box_index": 0,
    }))

    c_res = json.loads(app_bridge._edit_text_object(None, {
        "chapter_id": cid, "page_index": 0, "action": "create", "shape": "ellipse",
        "region": {"x1": 20, "y1": 20, "x2": 120, "y2": 80},
        "translation": "Ồ, xin lỗi.", "style": {"font_size": 24},
    }))
    assert c_res["id"] == "t_new"
    json.loads(app_bridge._edit_text_object(None, {
        "chapter_id": cid, "page_index": 0, "action": "update", "id": "t_new",
        "style": {"horizontal_align": "left"},
    }))
    json.loads(app_bridge._edit_text_object(None, {
        "chapter_id": cid, "page_index": 0, "action": "delete", "id": "t_new",
    }))

    with pytest.raises(ToolError, match="API keys"):
        app_bridge._edit_text_object(None, {
            "chapter_id": cid, "page_index": 0, "action": "update", "id": "t0",
            "translation": "sk-proj-1234567890abcdefghijklmnop",
        })

    assert [c[0] for c in calls] == [
        "repaint_mask",
        "preserve_and_reinpaint",
        "restore_mask",
        "mark_skipped",
        "reset_manual_mask",
        "add_manual_boxes",
        "update_box",
        "remove_box",
        "create_text_object",
        "update_text_object",
        "update_text_object",
        "delete_text_object",
    ]






def test_flagged_pages_severity_sorting_and_style_preserve_and_remove_box_sync(tmp_path, monkeypatch):
    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    # Build 3 pages: p0 art-only detection_issue (lowest severity), p1 render_failure_restores, p2 skipped object (highest)
    p0 = dict(manifest["pages"][0])
    p0["boxes"] = []
    p0["text_objects"] = []
    p0["residue_regions"] = []
    p0["detection_issues"] = [{"reason": "textless_warning"}]
    p1 = copy.deepcopy(manifest["pages"][0])
    p1["residue_regions"] = []
    p1["auto_restore_reviews"] = [{"region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90}, "reason": "render_failure"}]
    p2 = copy.deepcopy(manifest["pages"][0])
    p2["render_skipped_objects"] = ["t0"]
    manifest["pages"] = [p0, p1, p2]

    flagged = ppt._flagged_repair_pages(manifest)
    assert [f["page_index"] for f in flagged] == [2, 1, 0]
    assert all(f["focus_region"] is not None for f in flagged)

    # Real ChapterPipeline (PipelineEditingMixin): style merge preserves prior keys + remove_box updates source_missing
    from app.pipeline import ChapterPipeline
    import app.pipeline_editing as pe

    m_file = copy.deepcopy(manifest["pages"][1])
    m_file["text_objects"] = [{
        "id": "obj1",
        "auto_generated": True,
        "source_boxes": ["b0"],
        "region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90},
        "style": {"color": "#FF0000", "fontSize": 32, "horizontalAlign": "center"},
    }]
    test_manifest = {"chapter_id": cid, "pages": [m_file]}
    monkeypatch.setattr(pe, "load_manifest_raw", lambda c: test_manifest)
    monkeypatch.setattr(pe, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(pe, "invalidate_page_render", lambda m, i: None)
    monkeypatch.setattr(pe, "PROCESSED_DIR", Path(tmp_path / "processed"))

    pipe = ChapterPipeline()
    pipe.update_text_object(cid, 0, "obj1", {"style": ppt._normalize_style_dict({"horizontal_align": "left"})})
    updated_style = test_manifest["pages"][0]["text_objects"][0]["style"]
    assert updated_style["color"] == "#FF0000"
    assert updated_style["fontSize"] == 32
    assert updated_style["horizontalAlign"] == "left"

    # Real remove_box reconciles source_missing via ensure_page_text_objects
    monkeypatch.setattr(pe, "get_page_lock", lambda c, i: nullcontext())
    monkeypatch.setattr(pe, "get_manifest_lock", lambda c: nullcontext())
    monkeypatch.setattr(pe, "read_image", lambda p: np.zeros((300, 240, 3), dtype=np.uint8))
    monkeypatch.setattr(pipe, "_page_artifact_transaction", lambda *a, **kw: nullcontext(SimpleNamespace(mark_manifest_commit=lambda p: None, commit=lambda: None)))
    monkeypatch.setattr(pipe, "_do_reinpaint", lambda *a, **kw: str(manifest["pages"][0]["clean"]))
    monkeypatch.setattr(pipe, "_sync_output_dir", lambda *a, **kw: None)
    pipe.remove_box(cid, 0, 0)
    assert test_manifest["pages"][0]["boxes"][0]["removed"] is True
    assert test_manifest["pages"][0]["text_objects"][0].get("source_missing") is True






def test_app_page_then_app_update_text_and_delete_auto_ensure_unmaterialized_objects(tmp_path, monkeypatch):
    """Regression: app_page synthesizes text_objects; app_update_text / delete_text_object must not fail on unmaterialized pages."""
    import app.dependencies as deps
    import app.manifest_utils as mu
    import app.pipeline_editing as pe
    import app.routers.editor as editor_router
    from app.pipeline import ChapterPipeline

    cid = "ee001122"
    raw_dir = tmp_path / "raw" / cid
    proc_dir = tmp_path / "processed" / cid
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    def _box(bid, txt):
        return {
            "id": bid, "x1": 10, "y1": 10, "x2": 100, "y2": 60,
            "confidence": 0.9, "ocr_text": txt, "safe_to_inpaint": True,
        }

    manifest = {
        "chapter_id": cid,
        "pages": [
            {"original": str(raw_dir / "000.png"), "clean": str(proc_dir / "000.png"), "width": 200, "height": 200, "boxes": [_box("box_p0", "Hello")], "text_objects": []},
            {"original": str(raw_dir / "001.png"), "clean": str(proc_dir / "001.png"), "width": 200, "height": 200, "boxes": [_box("box_p1", "す")], "text_objects": []},
            {"original": str(raw_dir / "002.png"), "clean": str(proc_dir / "002.png"), "width": 200, "height": 200, "boxes": [_box("box_p2", "Drop me")], "text_objects": []},
        ],
    }

    monkeypatch.setattr(app_bridge, "BASE_DIR", tmp_path)
    monkeypatch.setattr(mu, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(mu, "load_manifest_raw", lambda _c: manifest)
    monkeypatch.setattr(mu, "save_manifest_raw", lambda _c, _m: None)
    monkeypatch.setattr(mu, "get_manifest_lock", lambda _c: nullcontext())
    monkeypatch.setattr(pe, "load_manifest_raw", lambda _c: manifest)
    monkeypatch.setattr(pe, "save_manifest_raw", lambda _c, _m: None)
    monkeypatch.setattr(pe, "get_manifest_lock", lambda _c: nullcontext())
    monkeypatch.setattr(pe, "invalidate_page_render", lambda _m, _i: None)
    monkeypatch.setattr(editor_router, "load_manifest_raw", lambda _c: manifest)
    monkeypatch.setattr(editor_router, "save_manifest_raw", lambda _c, _m: None)
    monkeypatch.setattr(editor_router, "get_manifest_lock", lambda _c: nullcontext())
    monkeypatch.setattr(editor_router, "invalidate_page_render", lambda _m, _i: None)

    pipe = ChapterPipeline()
    monkeypatch.setattr(pipe, "_sync_output_dir", lambda *a, **kw: None)
    monkeypatch.setattr(deps, "pipeline", pipe)
    monkeypatch.setattr(editor_router, "pipeline", pipe)

    reg = _FakeRegistry()
    app_bridge.register(reg)
    assert "app_ensure_text_objects" in reg.tools

    # 1) app_page synthesizes IDs on page 0 while manifest still has text_objects=[]
    p0_view = json.loads(app_bridge._page(None, {"chapter_id": cid, "page_index": 0}))
    oid0 = p0_view["text_objects"][0]["id"]
    assert oid0 == "text_p0"

    # 2) app_update_text translation succeeds immediately without prior ensure call
    upd0 = json.loads(app_bridge._update_text(None, {
        "chapter_id": cid,
        "updates": [{"page_index": 0, "id": oid0, "translation": "Xin chào"}],
    }))
    assert upd0["updated"] == 1
    assert manifest["pages"][0]["text_objects"][0]["translation"] == "Xin chào"

    # 3) app_update_text editorial_disposition on unmaterialized page 1 succeeds
    p1_view = json.loads(app_bridge._page(None, {"chapter_id": cid, "page_index": 1}))
    oid1 = p1_view["text_objects"][0]["id"]
    upd1 = json.loads(app_bridge._update_text(None, {
        "chapter_id": cid,
        "updates": [{"page_index": 1, "id": oid1, "editorial_disposition": "noise", "editorial_reviewed": True}],
    }))
    assert upd1["updated"] == 1
    assert manifest["pages"][1]["text_objects"][0]["editorial_disposition"] == "noise"

    # 4) delete_text_object on unmaterialized page 2 auto-ensures and deletes cleanly
    pipe.delete_text_object(cid, 2, "text_p2")
    assert manifest["pages"][2]["text_objects"] == []

    # 5) Explicit app_ensure_text_objects tool works cleanly
    ens = json.loads(app_bridge._ensure_text_objects(None, {"chapter_id": cid}))
    assert ens["chapter_id"] == cid
    assert "auto_text_objects" in ens


def test_postprocess_prune_compacts_bulky_old_tool_json_messages():
    bulky = json.dumps({
        "ok": True, "tool": "inspect_page_comparison", "page_index": 0, "changed": False,
        "boxes_brief": [{"id": f"b{i}", "x1": i} for i in range(25)],
    })
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u0"}]
    for i in range(6):
        msgs.append({"role": "assistant", "content": f"a{i}"})
        msgs.append({"role": "tool", "content": bulky})
    ppt._prune_old_verify_images(msgs, keep_latest=1)
    tool_msgs = [m["content"] for m in msgs if m["role"] == "tool"]
    # Older tool messages compacted (no boxes_brief), latest 4 kept intact
    assert "boxes_brief" not in tool_msgs[0]
    assert '"ok":true' in tool_msgs[0]
    assert "boxes_brief" in tool_msgs[-1]


def test_postprocess_includes_all_active_pages_and_excludes_skipped():
    manifest = {
        "pages": [
            {"original": "p0.png", "skipped": False, "text_objects": []},
            {"original": "p1.png", "skipped": True, "residue_regions": [{"x1": 1, "y1": 1, "x2": 10, "y2": 10}]},
            {"original": "p2.png", "skipped": False, "residue_regions": [{"x1": 2, "y1": 2, "x2": 20, "y2": 20}]},
        ]
    }
    only_flagged = ppt._flagged_repair_pages(manifest)
    assert [p["page_index"] for p in only_flagged] == [2]

    all_active = ppt._flagged_repair_pages(manifest, include_unflagged=True)
    # Flagged page comes first, unflagged active page is also audited, skipped page is excluded.
    assert [p["page_index"] for p in all_active] == [2, 0]
    assert all_active[1]["reasons"] == ["visual_audit"]









def test_app_render_page_returns_rendered_file_path(monkeypatch):
    # render_page returns {"output": "/api/image/..."}; the bridge used to
    # read res["rendered"] and always return rendered_path "" (2026-12-28).
    import app.manifest_utils as mu
    import app.routers.export as export_router
    import app.routers.render_commit as rc
    monkeypatch.setattr(mu, "load_manifest_raw",
                        lambda cid: {"pages": [{"skipped": False}]})
    monkeypatch.setattr(export_router, "_render_request_from_page",
                        lambda cid, idx, page: object())
    monkeypatch.setattr(rc, "render_page",
                        lambda req: {"output": "/api/image/deadbeef/0/rendered",
                                     "skipped_objects": []})
    out = json.loads(app_bridge._render_page(None, {"chapter_id": "deadbeef", "page_index": 0}))
    assert out["results"][0]["rendered_path"].endswith("data/output/deadbeef/page_000.png")
