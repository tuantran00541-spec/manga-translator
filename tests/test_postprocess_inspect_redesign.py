"""Inspect redesign (2026-12-21): one comparison look must suffice.

Covers: inspect_page_comparison response shape (composite + translation +
flags + decision), readable panel scale, unknown-tool error listing valid
tools, turn-budget accounting (inspect-only turns free, per-turn inspect
cap), and repair-or-clear enforcement on concrete-defect pages.
"""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app.ai_mode import postprocess_tools as ppt


def _fixture(tmp_path: Path, monkeypatch, *, residue=True):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "output"
    cid = "deadbeef"
    (raw_dir / cid).mkdir(parents=True)
    (proc_dir / cid).mkdir(parents=True)
    (out_dir / cid).mkdir(parents=True)
    orig_path = raw_dir / cid / "001.png"
    clean_path = proc_dir / cid / "clean_001.png"
    rend_path = proc_dir / cid / "rendered_001.png"
    cv2.imwrite(str(orig_path), np.full((300, 240, 3), (240, 240, 240), dtype=np.uint8))
    cv2.imwrite(str(clean_path), np.full((300, 240, 3), (200, 220, 240), dtype=np.uint8))
    cv2.imwrite(str(rend_path), np.full((300, 240, 3), (180, 240, 200), dtype=np.uint8))
    manifest = {
        "chapter_id": cid,
        "pages": [{
            "original": str(orig_path), "clean": str(clean_path), "rendered": str(rend_path),
            "width": 240, "height": 300, "skipped": False, "clean_revision": 0,
            "boxes": [{"id": "b0", "x1": 20, "y1": 30, "x2": 120, "y2": 90,
                       "confidence": 0.91, "safe_to_inpaint": True}],
            "text_objects": [{
                "id": "t0", "region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90},
                "ocr_text": "こんにちは", "translation": "Xin chào",
            }],
            "preserve_regions": [],
            "residue_regions": [{"x1": 25, "y1": 35, "x2": 80, "y2": 60}] if residue else [],
        }],
    }
    import app.config as app_cfg
    import app.manifest_utils as m_utils

    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(ppt, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(ppt, "BASE_DIR", tmp_path)
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(m_utils, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(m_utils, "get_manifest_lock", lambda c: nullcontext())
    monkeypatch.setattr(ppt, "load_manifest_raw", lambda c: manifest, raising=False)
    return cid, manifest


def test_inspect_page_comparison_returns_decision_context(tmp_path, monkeypatch):
    cid, _m = _fixture(tmp_path, monkeypatch)
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    assert res["tool"] == "inspect_page_comparison"
    # composite file exists and panels are readable scale (min panel width)
    crop_file = tmp_path / res["crop_path"]
    assert crop_file.is_file()
    im = cv2.imread(str(crop_file))
    assert im is not None
    # 3 panels, each >= 420px wide after upscale + separators
    assert im.shape[1] >= 3 * ppt.COMPARE_MIN_PANEL_W
    # structured decision context: flags + translation ride along
    assert any("residue" in f for f in res["page_flags"])
    assert res["decision"]["required"] is True
    regions = res["regions"]
    assert regions, "comparison must describe the inspected regions"
    objs = [o for r in regions for o in r["objects"]]
    assert any(o["id"] == "t0" and o["translation"] == "Xin chào" for o in objs)
    assert any("residue" in fl for r in regions for fl in r["flags"])


def test_inspect_page_comparison_focus_by_obj_id(tmp_path, monkeypatch):
    cid, _m = _fixture(tmp_path, monkeypatch)
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison",
                                      {"page_index": 0, "obj_id": "t0"})
    assert res["ok"] is True
    assert len(res["regions"]) == 1
    assert res["regions"][0]["region"] == {"x1": 20, "y1": 30, "x2": 120, "y2": 90}


def test_unknown_tool_error_lists_valid_tools(tmp_path, monkeypatch):
    cid, _m = _fixture(tmp_path, monkeypatch)
    res = ppt.execute_postprocess_tool(cid, "read", {"page_index": 0})
    assert res["ok"] is False
    assert res["error"] == "unknown_tool"
    for name in ("inspect_page_comparison", "clean_region", "preserve_region",
                 "edit_box", "edit_text_layout", "skip_pages"):
        assert name in res["message"]
    # unknown tool without page_index must still get the unknown-tool error,
    # not a misleading missing_page_index
    res2 = ppt.execute_postprocess_tool(cid, "read", {})
    assert res2["error"] == "unknown_tool"


def test_inspect_region_is_replaced(tmp_path, monkeypatch):
    cid, _m = _fixture(tmp_path, monkeypatch)
    res = ppt.execute_postprocess_tool(cid, "inspect_region", {"page_index": 0})
    assert res["ok"] is False
    assert res["error"] == "unknown_tool"
    names = [s["function"]["name"] for s in ppt.POSTPROCESS_TOOL_SCHEMAS]
    assert "inspect_page_comparison" in names
    assert "inspect_region" not in names


# ---------------------------------------------------------------- loop tests

class _Resp:
    status_code = 200

    def __init__(self, msg):
        self._msg = msg

    def json(self):
        return {"choices": [{"message": self._msg}]}


def _tool_call(name, args=None, cid="c1"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args or {"page_index": 0})}}


def _run_loop(tmp_path, monkeypatch, script, *, residue=True):
    """Script = list of assistant messages returned per model turn."""
    cid, manifest = _fixture(tmp_path, monkeypatch, residue=residue)
    crop_png = tmp_path / "crop.png"
    cv2.imwrite(str(crop_png), np.full((80, 200, 3), (210, 210, 210), dtype=np.uint8))

    executed: list[str] = []

    def fake_execute(chapter_id, name, args, ai_calls_state=None):
        executed.append(name)
        if name == "inspect_page_comparison":
            return {"ok": True, "tool": name, "page_index": 0, "kind": "compare",
                    "crop_box": [0, 0, 100, 80], "size": [200, 80],
                    "crop_path": "crop.png", "_crop_abs_path": str(crop_png),
                    "regions": [], "page_flags": [], "decision": {"required": True}}
        if name in {"clean_region", "preserve_region", "edit_box", "edit_text_layout"}:
            return {"ok": True, "tool": name, "page_index": 0, "changed": True,
                    "changed_pixels": 500, "_focus_region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90}}
        if name == "skip_pages":
            return {"ok": True, "tool": name, "changed_pages": []}
        return {"ok": False, "error": "unknown_tool",
                "message": f"Unknown tool {name!r}. Valid tools: inspect_page_comparison, clean_region."}

    monkeypatch.setattr(ppt, "execute_postprocess_tool", fake_execute)
    monkeypatch.setattr(ppt, "_rerender_single_page", lambda c, p: {"ok": True})
    monkeypatch.setattr(ppt, "_refresh_resolved_page_flags", lambda c, p, i: 0)

    seen_tools: list[list[str]] = []
    turn_idx = {"i": 0}

    def fake_proxy_post(*, url, headers, payload, provider, api_key, caller=None,
                        timeout=None, allow_tool_strip=None):
        seen_tools.append([t["function"]["name"] for t in payload.get("tools") or []])
        i = min(turn_idx["i"], len(script) - 1)
        turn_idx["i"] += 1
        return _Resp(script[i]), payload, {}

    import app.api_proxy as api_proxy
    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)

    provider = SimpleNamespace(api_base="https://example.invalid/v1")
    flagged = ppt._flagged_repair_pages(manifest, include_unflagged=True)
    stats = ppt.run_postprocess_repair_for_pages(
        cid, provider, "test-model", "key", flagged, max_pages=6,
    )
    return stats, executed, seen_tools


def test_inspect_turns_do_not_consume_repair_budget(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(tmp_path, monkeypatch, script)
    assert stats["turn_capped_pages"] == []
    assert stats.get("undecided_pages", []) == []
    # 2 model inspects + initial + verify crop = 4 inspect executions, 1 repair
    assert executed.count("clean_region") == 1


def test_inspect_budget_exhaustion_forces_decision_turn(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, seen_tools = _run_loop(tmp_path, monkeypatch, script)
    # after 2 free inspect turns the next turn must exclude the inspect tool
    forced = [t for t in seen_tools if "inspect_page_comparison" not in t]
    assert forced, f"no forced-decision turn seen; tools per turn: {seen_tools}"
    assert "clean_region" in forced[0]
    assert stats["turn_capped_pages"] == []


def test_per_turn_inspect_cap(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid=f"c{i}") for i in range(4)]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(tmp_path, monkeypatch, script)
    # initial crop + 2 executed inspects in the model's turn + 1 verify crop
    assert executed.count("inspect_page_comparison") == 4
    assert stats["tool_breakdown"].get("inspect_page_comparison", 0) == 4  # calls still counted


def test_concrete_defect_text_only_ends_undecided(tmp_path, monkeypatch):
    script = [
        {"content": "looks fine to me", "tool_calls": []},
        {"content": "still fine", "tool_calls": []},
        {"content": "nope", "tool_calls": []},
    ]
    stats, _executed, _seen = _run_loop(tmp_path, monkeypatch, script)
    assert stats["undecided_pages"] == [1]
    assert stats["repaired_pages"] == []


def test_no_defects_verified_clears_concrete_page(tmp_path, monkeypatch):
    script = [
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    stats, _executed, _seen = _run_loop(tmp_path, monkeypatch, script)
    assert stats["undecided_pages"] == []
    assert stats["turn_capped_pages"] == []


def test_unknown_tool_turn_is_free_and_self_corrects(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("read")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(tmp_path, monkeypatch, script)
    assert stats["turn_capped_pages"] == []
    assert executed.count("clean_region") == 1


# --------------------------------------- panel readability floor (review D8)
# The 1600px encode cap must never shrink a panel below the 420px floor the
# fidelity probe chose: stacking tall regions (or one long whole-page slice)
# into a single composite made the cap scale the whole image down past
# readability. The builder must split into multiple composites instead.

def _big_fixture(tmp_path: Path, monkeypatch, *, w: int, h: int, residue_regions):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "output"
    cid = "deadbeef"
    (raw_dir / cid).mkdir(parents=True)
    (proc_dir / cid).mkdir(parents=True)
    (out_dir / cid).mkdir(parents=True)
    orig_path = raw_dir / cid / "001.png"
    clean_path = proc_dir / cid / "clean_001.png"
    rend_path = proc_dir / cid / "rendered_001.png"
    cv2.imwrite(str(orig_path), np.full((h, w, 3), (240, 240, 240), dtype=np.uint8))
    cv2.imwrite(str(clean_path), np.full((h, w, 3), (200, 220, 240), dtype=np.uint8))
    cv2.imwrite(str(rend_path), np.full((h, w, 3), (180, 240, 200), dtype=np.uint8))
    manifest = {
        "chapter_id": cid,
        "pages": [{
            "original": str(orig_path), "clean": str(clean_path), "rendered": str(rend_path),
            "width": w, "height": h, "skipped": False, "clean_revision": 0,
            "boxes": [], "text_objects": [], "preserve_regions": [],
            "residue_regions": residue_regions,
        }],
    }
    import app.config as app_cfg
    import app.manifest_utils as m_utils

    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(ppt, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(ppt, "BASE_DIR", tmp_path)
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(m_utils, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(m_utils, "get_manifest_lock", lambda c: nullcontext())
    monkeypatch.setattr(ppt, "load_manifest_raw", lambda c: manifest, raising=False)
    return cid, manifest


def _encoded_panel_widths(res) -> list[float]:
    """Panel width the model actually sees, per composite, after encoding."""
    import base64

    abs_paths = res.get("_crop_abs_paths") or [res["_crop_abs_path"]]
    panel_ws = res.get("_panel_ws") or [None] * len(abs_paths)
    widths: list[float] = []
    for path, panel_w in zip(abs_paths, panel_ws):
        raw = cv2.imread(str(path))
        assert raw is not None
        w0 = raw.shape[1]
        pw0 = float(panel_w) if panel_w else (w0 - 8) / 3  # 3 panels + 2x4px separators
        durl = ppt._file_to_data_url(Path(path))
        assert durl
        buf = np.frombuffer(base64.b64decode(durl.split(",", 1)[1]), dtype=np.uint8)
        enc = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        assert enc is not None
        widths.append(pw0 * enc.shape[1] / w0)
    return widths


def test_three_stacked_regions_keep_panels_readable_after_encoding(tmp_path, monkeypatch):
    regions = [
        {"x1": 50, "y1": 50, "x2": 250, "y2": 450},
        {"x1": 50, "y1": 550, "x2": 250, "y2": 950},
        {"x1": 50, "y1": 1050, "x2": 250, "y2": 1450},
    ]
    cid, _m = _big_fixture(tmp_path, monkeypatch, w=600, h=1500, residue_regions=regions)
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    widths = _encoded_panel_widths(res)
    assert widths, "no composite encoded"
    assert min(widths) >= ppt.COMPARE_MIN_PANEL_W, (
        f"encode cap shrank panels below the readability floor: {widths}"
    )
    # stacking three tall rows in one image cannot satisfy the floor, so the
    # comparison must arrive as multiple composites covering all 3 regions
    assert len(widths) >= 2
    seen = sorted({r for c in res.get("composites", []) for r in c["regions"]})
    assert seen == [1, 2, 3]


def test_whole_page_long_slice_keeps_panels_readable_after_encoding(tmp_path, monkeypatch):
    cid, _m = _big_fixture(tmp_path, monkeypatch, w=800, h=6000, residue_regions=[])
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    widths = _encoded_panel_widths(res)
    assert widths, "no composite encoded"
    assert min(widths) >= ppt.COMPARE_MIN_PANEL_W, (
        f"encode cap shrank long-slice panels below the readability floor: {widths}"
    )
    assert len(widths) >= 2, "a 6000px slice cannot fit one readable composite"
    # tiles together cover the full slice height without gaps
    boxes = [c["crop_box"] for c in res.get("composites", [])]
    assert boxes
    assert min(b[1] for b in boxes) == 0
    assert max(b[3] for b in boxes) == 6000
    spans = sorted((b[1], b[3]) for b in boxes)
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start <= prev_end, f"gap between tiles: {spans}"


def test_encoder_never_downscales_below_panel_floor(tmp_path):
    # Defense in depth: even a hand-fed tall composite must not be encoded
    # below the floor when its panel width is known.
    import base64

    tall = tmp_path / "tall.png"
    cv2.imwrite(str(tall), np.full((2600, 1268, 3), (210, 210, 210), dtype=np.uint8))
    durl = ppt._file_to_data_url(tall, panel_w=420)
    assert durl
    buf = np.frombuffer(base64.b64decode(durl.split(",", 1)[1]), dtype=np.uint8)
    enc = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert enc is not None
    panel_after = 420 * enc.shape[1] / 1268
    assert panel_after >= ppt.COMPARE_MIN_PANEL_W, f"panel shrank to {panel_after}"
