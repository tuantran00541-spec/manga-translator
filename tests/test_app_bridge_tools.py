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
    monkeypatch.setattr(ppt, "PROCESSED_DIR", proc_dir)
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
    monkeypatch.setattr(ppt, "OUTPUT_DIR", out_dir)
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


def test_run_postprocess_repair_uses_8k_max_tokens_and_handles_hybrid_fallback(tmp_path, monkeypatch):
    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    import app.api_proxy as ap
    import app.dependencies as deps
    import app.inpaint.api_inpaint as api_inp

    monkeypatch.setattr(api_inp, "load_inpaint_settings", lambda: {"enabled": False, "hybrid_auto": False, "max_api_calls_per_chapter": 3})

    lama_calls = []

    class _FakePipeline:
        def repaint_mask(self, c, pi, mask, *, force_lama=False):
            lama_calls.append((pi, force_lama))
            clean_p = Path(manifest["pages"][pi]["clean"])
            im = cv2.imread(str(clean_p))
            im[mask > 0] = (255, 255, 255)
            cv2.imwrite(str(clean_p), im)
            return manifest

    monkeypatch.setattr(deps, "pipeline", _FakePipeline())
    monkeypatch.setattr(ppt, "_rerender_single_page", lambda c, pi: {"ok": True, "rendered_path": "ok"})

    sent_max_tokens = []
    turn_idx = {"n": 0}

    def _fake_proxy_post(*, url, headers, payload, **kwargs):
        sent_max_tokens.append(payload.get("max_tokens"))
        assert kwargs.get("allow_tool_strip") is False
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            # Verify Turn 1 always carries an initial compare image
            user_parts = payload["messages"][1]["content"]
            assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in user_parts)
            body = {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [{
                    "id": "tc1", "type": "function",
                    "function": {"name": "clean_region", "arguments": json.dumps({
                        "page_index": 0, "mode": "ai",
                        "regions": [{"x1": 25, "y1": 35, "x2": 80, "y2": 60}],
                    })},
                }],
            }}]}
        elif turn_idx["n"] == 2:
            body = {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [{
                    "id": "tc2", "type": "function",
                    "function": {"name": "clean_region", "arguments": json.dumps({
                        "page_index": 0, "mode": "lama",
                        "regions": [{"x1": 25, "y1": 35, "x2": 80, "y2": 60}],
                    })},
                }],
            }}]}
        else:
            # Auto-verification compare crop was attached automatically after clean_region changed pixels
            last_msg = payload["messages"][-1]
            assert last_msg["role"] == "user"
            assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in last_msg["content"])
            assert any(isinstance(p, dict) and "Sau khi chạy clean_region" in str(p.get("text") or "") for p in last_msg["content"])
            body = {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}
        return SimpleNamespace(status_code=200, json=lambda b=body: b), payload, {}

    monkeypatch.setattr(ap, "proxy_post", _fake_proxy_post)

    from app.ai_providers import resolve_provider

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    flagged = ppt._flagged_repair_pages(manifest)
    assert len(flagged) == 1
    stats = ppt.run_postprocess_repair_for_pages(
        cid, provider, "deepseek/deepseek-v4.1-flash-1017", "k", flagged,
    )
    # Decision-turn budget (repair turns); inspect-only turns are free but
    # bounded separately so looking never eats the repair budget.
    assert ppt.DEFAULT_POSTPROCESS_MAX_TURNS == 3
    assert ppt.DEFAULT_POSTPROCESS_MAX_INSPECT_TURNS == 2
    # 3 model turns: ai-clean (blocked) -> lama-clean -> verify verdict.
    # The decision budget (3) lets the model see the auto-verification
    # compare and stop cleanly instead of being turn-capped after turn 2.
    assert sent_max_tokens == [8192, 8192, 8192]
    assert stats["hybrid_clean_blocked"] == 1
    assert stats["tool_calls"] == 2
    assert stats["tool_breakdown"] == {"clean_region": 2}
    assert stats["repaired_pages"] == [1]
    assert stats["clean_changed_pixels"] > 0
    assert stats["resolved_flags"] == 1
    assert manifest["pages"][0]["residue_regions"] == []
    assert lama_calls == [(0, True)]


def test_postprocess_noop_detection_unique_crops_and_no_ghost_repairs(tmp_path, monkeypatch):
    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    # Add a second box already removed and a second page to test skip_pages isolation
    manifest["pages"][0]["boxes"].append({"id": "b_rem", "x1": 10, "y1": 10, "x2": 50, "y2": 50, "removed": True})
    manifest["pages"].append({
        "original": manifest["pages"][0]["original"],
        "clean": manifest["pages"][0]["clean"],
        "rendered": manifest["pages"][0]["rendered"],
        "width": 240, "height": 300, "skipped": False,
        "boxes": [], "text_objects": [],
    })

    import app.dependencies as deps
    reinpaint_sync_calls = []

    class _FakePipeline:
        def reset_manual_mask(self, c, pi):
            return manifest

        def add_manual_boxes(self, c, pi, rects):
            return manifest  # simulates clipped/no box added

        def remove_box(self, c, pi, bi):
            raise AssertionError("already_removed box must short-circuit without LaMa call")

        def reinpaint_page_clean(self, c, pi):
            reinpaint_sync_calls.append(pi)
            return manifest

        def mark_skipped(self, c, indices, *, skipped=True):
            for idx in indices:
                manifest["pages"][idx]["skipped"] = skipped

    monkeypatch.setattr(deps, "pipeline", _FakePipeline())

    # 1. Repeated inspect_page_comparison crops do not overwrite prior crop file
    c1 = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0, "region": {"x1": 20, "y1": 30, "x2": 80, "y2": 80}})
    c2 = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0, "region": {"x1": 20, "y1": 30, "x2": 80, "y2": 80}})
    assert c1["crop_path"] != c2["crop_path"]
    assert (tmp_path / c1["crop_path"]).is_file() and (tmp_path / c2["crop_path"]).is_file()

    # 2. All no-op paths report changed=False accurately
    assert ppt.execute_postprocess_tool(cid, "clean_region", {"page_index": 0, "mode": "reset"})["changed"] is False
    assert ppt.execute_postprocess_tool(cid, "edit_box", {"page_index": 0, "action": "add", "region": {"x1": 10, "y1": 10, "x2": 50, "y2": 50}})["changed"] is False
    assert ppt.execute_postprocess_tool(cid, "edit_box", {"page_index": 0, "action": "remove", "box_index": 1})["changed"] is False
    assert ppt.execute_postprocess_tool(cid, "preserve_region", {"page_index": 0, "action": "remove", "region": {"x1": 150, "y1": 10, "x2": 200, "y2": 40}})["changed"] is False
    sk_oob = ppt.execute_postprocess_tool(cid, "skip_pages", {"page_indices": [99], "skipped": True})
    assert sk_oob["changed"] is False and sk_oob["out_of_range_indices"] == [99]

    # 3. Real preserve_region(remove) triggers reinpaint_page_clean
    rem_ok = ppt.execute_postprocess_tool(cid, "preserve_region", {
        "page_index": 0, "action": "remove", "region": {"x1": 10, "y1": 200, "x2": 60, "y2": 260},
    })
    assert rem_ok["changed"] is True and reinpaint_sync_calls == [0]

    # 4. In loop: 0-pixel clean + skip_pages on page 1 must NOT add page 1 to repaired_pages (goes to noop_pages / skipped_pages_updated)
    import app.api_proxy as ap
    from app.ai_providers import resolve_provider

    class _NoopRepaintPipeline(_FakePipeline):
        def repaint_mask(self, c, pi, mask, *, force_lama=False):
            return manifest  # deliberately 0 pixel change

    monkeypatch.setattr(deps, "pipeline", _NoopRepaintPipeline())
    monkeypatch.setattr(ppt, "_rerender_single_page", lambda c, pi: {"ok": True, "rendered_path": "ok"})
    turn = {"n": 0}

    def _proxy(*, url, headers, payload, **kwargs):
        turn["n"] += 1
        if turn["n"] == 1:
            body = {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "clean_region", "arguments": json.dumps({"page_index": 0, "mode": "lama", "regions": [{"x1": 25, "y1": 35, "x2": 80, "y2": 60}]})}},
                    {"id": "b", "type": "function", "function": {"name": "skip_pages", "arguments": json.dumps({"page_indices": [1], "skipped": True})}},
                ],
            }}]}
        else:
            body = {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}
        return SimpleNamespace(status_code=200, json=lambda b=body: b), payload, {}

    monkeypatch.setattr(ap, "proxy_post", _proxy)
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    flagged = ppt._flagged_repair_pages(manifest)
    stats = ppt.run_postprocess_repair_for_pages(cid, provider, "m", "k", flagged)
    assert stats["repaired_pages"] == []
    assert stats["noop_pages"] == [1]
    assert stats["skipped_pages_updated"] == [2]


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


def test_job_rendering_skip_sets_structured_postprocess_status(monkeypatch):
    import asyncio
    from app.ai_mode.job_rendering import AIModeRenderingMixin

    class _Dummy(AIModeRenderingMixin):
        def __init__(self):
            self.job = SimpleNamespace(chapter_id="deadbeef", cancel_requested=False, request_ledger=None)
            self.settings = SimpleNamespace(model="m")
            self.provider = None
            self.api_key = "k"
            self.report = {}

        def _manifest(self):
            return {"pages": []}

        def _remaining_budget(self):
            return 1.0

    d = _Dummy()
    asyncio.run(d._run_postprocess_repair())
    assert d.report["postprocess_tools"]["status"] == "skipped"
    assert d.report["postprocess_tools"]["stop_reason"] == "no_flagged_pages"


def test_repair_loop_persists_checkpoint_uses_600s_timeout_and_emits_turn_progress(tmp_path, monkeypatch):
    import app.api_proxy as ap
    import app.ai_mode.checkpoint as ckpt
    from app.ai_providers import resolve_provider

    cid, manifest, _, _ = _make_chapter_fixture(tmp_path, monkeypatch)
    flagged = ppt._flagged_repair_pages(manifest)
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")

    timeouts: list = []
    progress_updates: list[str] = []
    call_count = 0
    cancel_after_one = [False]

    def _proxy(**kwargs):
        nonlocal call_count
        timeouts.append(kwargs.get("timeout"))
        call_count += 1
        # Turn 1 performs inspect_page_comparison tool call, then simulate VM interruption before Turn 2!
        if call_count == 1:
            cancel_after_one[0] = True
            body = {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "inspect_page_comparison",
                                "arguments": json.dumps({
                                    "page_index": 0,
                                    "region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90},
                                }),
                            },
                        }],
                    }
                }]
            }
        else:
            body = {"choices": [{"message": {"role": "assistant", "content": "Đã xong."}}]}
        return SimpleNamespace(status_code=200, json=lambda b=body: b), kwargs.get("payload"), {}

    monkeypatch.setattr(ap, "proxy_post", _proxy)

    # Run 1: runs Turn 1 (timeout=600, emits progress), then stops on simulated cancel -> saves active_page(turns_done=1)
    stats1 = ppt.run_postprocess_repair_for_pages(
        cid, provider, "m", "k", flagged,
        max_turns_per_page=3,
        cancel_check=lambda: cancel_after_one[0],
        progress_cb=lambda _d, _t, detail: progress_updates.append(detail),
    )
    assert stats1["stop_reason"] == "cancelled"
    assert timeouts == [(15, 600)]
    assert any("lượt 1/3" in msg for msg in progress_updates)
    saved_ckpt = ckpt.load_repair_state(cid)
    assert saved_ckpt is not None
    assert saved_ckpt["active_page"]["turns_done"] == 1
    assert "0" not in saved_ckpt["completed_pages"]

    # Run 2 (resume): resumes from turn 2/3, finishes cleanly, promotes page 0 to completed_pages
    progress_updates.clear()
    stats2 = ppt.run_postprocess_repair_for_pages(
        cid, provider, "m", "k", flagged,
        max_turns_per_page=3,
        progress_cb=lambda _d, _t, detail: progress_updates.append(detail),
    )
    assert stats2["visited_pages"] == [1]
    assert any("lượt 2/3" in msg for msg in progress_updates)
    assert not any("lượt 1/3" in msg for msg in progress_updates)
    saved_after = ckpt.load_repair_state(cid)
    assert "0" in saved_after["completed_pages"]
    assert saved_after["active_page"] is None

    # Run 3 (another resume while page 0 unchanged): 0 extra LLM calls for already-completed page 0!
    calls_before = call_count
    stats3 = ppt.run_postprocess_repair_for_pages(cid, provider, "m", "k", flagged, max_turns_per_page=3)
    assert call_count == calls_before
    assert stats3["visited_pages"] == [1]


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


def test_postprocess_nudges_model_when_flagged_page_gets_no_tool_calls(tmp_path, monkeypatch):
    import app.config as cfg
    import app.manifest_utils as mu
    import app.ai_mode.checkpoint as ckpt
    from app.ai_providers import PROVIDERS

    cid = "ee001133"
    proc_dir = tmp_path / "processed" / cid
    proc_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(cfg, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(mu, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(ppt, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(ckpt.config, "PROCESSED_DIR", tmp_path / "processed")

    manifest = {
        "chapter_id": cid,
        "pages": [
            {
                "original": str(tmp_path / "p0.png"),
                "clean": str(tmp_path / "c0.png"),
                "process_required": False,
                "width": 200,
                "height": 200,
                "render_skipped_objects": ["obj1"],
                "text_objects": [{"id": "obj1", "region": {"x1": 10, "y1": 10, "x2": 60, "y2": 40}}],
            }
        ],
    }
    mu.save_manifest_raw(cid, manifest)
    flagged = ppt._flagged_repair_pages(manifest)
    calls = []

    def _fake_post(**kwargs):
        from types import SimpleNamespace
        calls.append(len(calls) + 1)
        body = (
            {"choices": [{"message": {"role": "assistant", "content": "Looks fine."}}]}
            if len(calls) == 1
            else {"choices": [{"message": {"role": "assistant", "content": "NO_DEFECTS_VERIFIED"}}]}
        )
        return SimpleNamespace(status_code=200, json=lambda b=body: b), kwargs.get("payload"), {}

    monkeypatch.setattr("app.api_proxy.proxy_post", _fake_post)
    monkeypatch.setattr(ppt, "execute_postprocess_tool", lambda *_a, **_k: {"ok": False})
    stats = ppt.run_postprocess_repair_for_pages(
        cid, PROVIDERS["openai"], "m", "k", flagged, max_turns_per_page=3,
    )
    assert len(calls) == 2, stats
    assert stats["visited_pages"] == [1]






