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


def _run_loop(tmp_path, monkeypatch, script, *, residue=True,
              seed_repair_state=None, saved_states=None):
    """Script = list of assistant messages returned per model turn."""
    cid, manifest = _fixture(tmp_path, monkeypatch, residue=residue)
    if seed_repair_state is not None or saved_states is not None:
        import copy

        import app.ai_mode.checkpoint as ckpt

        monkeypatch.setattr(ckpt, "load_repair_state", lambda c: seed_repair_state)

        def _save(chapter_id, state):
            if saved_states is not None:
                saved_states.append(copy.deepcopy(state))
            return None

        monkeypatch.setattr(ckpt, "save_repair_state", _save)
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
        if name == "clean_region" and (args or {}).get("mode") not in (None, "standard", "lama", "ai", "reset"):
            return {"ok": False, "tool": name, "error": "invalid_mode",
                    "message": f"Invalid clean_region mode {(args or {}).get('mode')!r}"}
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
    # tools stay constant across turns; forced turns reject inspect in-handler
    assert all(t == seen_tools[0] for t in seen_tools)
    assert "inspect_page_comparison" in seen_tools[0]
    assert executed.count("clean_region") == 1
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


# --------------------------- review 2026-12-21 P2-7/8/9: turn state machine

def test_inspect_cap_absolute_after_successful_edit(tmp_path, monkeypatch):
    # P2-7A: one successful repair must not unbound later inspect turns.
    script = [
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
    ]
    stats, executed, seen_tools = _run_loop(tmp_path, monkeypatch, script)
    assert executed.count("clean_region") == 1
    assert len(seen_tools) <= 5, f"inspect loop ran {len(seen_tools)} LLM turns"
    assert stats["turn_capped_pages"] == []
    assert stats["undecided_pages"] == [1] or stats["repaired_pages"] == [1]


def test_inspect_cap_absolute_visual_audit_page(tmp_path, monkeypatch):
    # P2-7B: a visual_audit-only page gets the same absolute inspect cap.
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
    ]
    stats, _executed, seen_tools = _run_loop(tmp_path, monkeypatch, script, residue=False)
    assert len(seen_tools) <= 4, f"visual_audit inspect loop ran {len(seen_tools)} LLM turns"
    assert stats["turn_capped_pages"] == []
    assert stats["undecided_pages"] == [1]


def test_visual_audit_page_executed_inspect_cap_forces_decision(tmp_path, monkeypatch):
    # Night6 #8: budget counted turns, not looks — 2 free turns x 2 calls +
    # uncounted composite = 5 looks on visual_audit-only pages (census 3.67
    # looks/page vs 2.33 concrete). Cap executed model inspects at 2/page;
    # reaching it forces a decision turn next.
    saved: list = []
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid="a"),
                                       _tool_call("inspect_page_comparison", cid="b")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid="c")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(
        tmp_path, monkeypatch, script, residue=False, saved_states=saved)
    # initial composite + exactly 2 executed model inspects; turn-2 inspect
    # was rejected on the forced decision turn, not executed
    assert executed.count("inspect_page_comparison") == 3
    assert stats["undecided_pages"] == []
    assert stats["turn_capped_pages"] == []
    # executed count persisted in the repair-state active record
    counts = [s["active_page"]["executed_inspect_calls"] for s in saved
              if isinstance(s.get("active_page"), dict)]
    assert counts and max(counts) == 2


def test_concrete_page_inspect_looks_unchanged_by_cap(tmp_path, monkeypatch):
    # Concrete-defect pages keep the turn budget: 2 inspects in turn 1 plus
    # another in turn 2 all execute before the repair.
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid="a"),
                                       _tool_call("inspect_page_comparison", cid="b")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid="c")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(tmp_path, monkeypatch, script, residue=True)
    # initial + 3 model inspects + verify crop after repair
    assert executed.count("inspect_page_comparison") == 5
    assert executed.count("clean_region") == 1
    assert stats["undecided_pages"] == []


def test_visual_audit_mixed_turn_inspects_count_toward_cap(tmp_path, monkeypatch):
    # Inspect+repair mixed turns consumed decision budget, not free budget,
    # so looks accumulated unbounded; they count toward the executed cap.
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid="a"),
                                       _tool_call("inspect_page_comparison", cid="b"),
                                       _tool_call("clean_region", {"page_index": 0, "mode": "lama"}, cid="c")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison", cid="d")]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(tmp_path, monkeypatch, script, residue=False)
    # initial + 2 model inspects + verify crop; turn-2 inspect rejected
    assert executed.count("inspect_page_comparison") == 4
    assert executed.count("clean_region") == 1
    assert stats["undecided_pages"] == []


def test_resume_preserves_executed_inspect_count(tmp_path, monkeypatch):
    # A checkpoint at the cap resumes forced even with free turns unspent:
    # resume must not re-offer looks the page already spent.
    seed = {
        "version": 1, "model": "test-model", "completed_pages": {},
        "active_page": {
            "page_index": 0, "clean_revision": 0, "turns_done": 1,
            "decision_turns_done": 0, "free_turns_done": 1,
            "executed_inspect_calls": 2,
            "forced_used": False, "forced_next": False,
            "any_edit_attempted": False,
            "pending_rerender": False, "pi_skipped_changed": False,
        },
    }
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    stats, executed, _seen = _run_loop(
        tmp_path, monkeypatch, script, residue=False, seed_repair_state=seed)
    # only the initial composite executed; resumed turn was forced
    assert executed.count("inspect_page_comparison") == 1
    assert stats["undecided_pages"] == []
    assert stats["turn_capped_pages"] == []


def test_resume_restores_forced_decision(tmp_path, monkeypatch):
    # P2-8: checkpoint with free budget spent + forced_used must resume forced.
    seed = {
        "version": 1, "model": "test-model", "completed_pages": {},
        "active_page": {
            "page_index": 0, "clean_revision": 0, "turns_done": 2,
            "decision_turns_done": 0, "free_turns_done": 2,
            "forced_used": True, "any_edit_attempted": False,
            "pending_rerender": False, "pi_skipped_changed": False,
        },
    }
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, seen_tools = _run_loop(
        tmp_path, monkeypatch, script, seed_repair_state=seed)
    assert all(t == seen_tools[0] for t in seen_tools)
    # resumed forced turn rejected model inspect (only direct crops executed)
    assert executed.count("inspect_page_comparison") == 2
    assert executed.count("clean_region") == 1
    assert stats["turn_capped_pages"] == []
    assert stats["undecided_pages"] == []


def test_text_only_nudge_persists_repair_state(tmp_path, monkeypatch):
    # P2-8: the text-only decision nudge must checkpoint forced state.
    saved: list = []
    script = [
        {"content": "looks fine to me", "tool_calls": []},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    stats, _executed, _seen = _run_loop(tmp_path, monkeypatch, script, saved_states=saved)
    assert stats["undecided_pages"] == []
    forced_saves = [
        s for s in saved
        if isinstance(s.get("active_page"), dict) and s["active_page"].get("forced_next")
    ]
    assert forced_saves, f"nudge turn never persisted forced_next; saves: {saved}"
    assert forced_saves[0]["active_page"]["free_turns_done"] >= 1


def test_failed_mutating_call_keeps_forced_state(tmp_path, monkeypatch):
    # P2-9: a forced turn whose repair call fails (ok:false) must not count
    # as a decision nor silently re-offer inspect; the model gets a re-forced
    # turn to land a valid repair.
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "bogus"})]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "done", "tool_calls": []},
    ]
    stats, executed, seen_tools = _run_loop(tmp_path, monkeypatch, script)
    assert all(t == seen_tools[0] for t in seen_tools)
    assert executed.count("clean_region") == 2
    assert stats["undecided_pages"] == []
    assert stats["turn_capped_pages"] == []


def test_repeated_failed_mutating_calls_end_undecided(tmp_path, monkeypatch):
    # P2-9: forced turns that only produce failed mutating calls (bad mode,
    # then malformed JSON args) end undecided, never silently decided.
    bad_json = {"id": "c9", "type": "function",
                "function": {"name": "clean_region", "arguments": "{not json"}}
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "bogus"})]},
        {"content": "", "tool_calls": [bad_json]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
    ]
    stats, _executed, seen_tools = _run_loop(tmp_path, monkeypatch, script)
    assert len(seen_tools) <= 4, f"failed-repair loop ran {len(seen_tools)} LLM turns"
    assert stats["undecided_pages"] == [1]
    assert stats["turn_capped_pages"] == []
    assert stats["repaired_pages"] == []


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


# --------------------------------------- review 2026-12-21 P1-2 / P2-10
# P1-2: _comparison_regions silently capped at 3 (residue first), dropping
# render-skipped/render-failure regions while the prompt claimed every
# flagged region was shown. P2-10: multi-part comparisons were capped at 6
# oldest parts on inspect turns (text said "newest") but uncapped on turn 1.

def _flags_fixture(tmp_path: Path, monkeypatch, *, residue_regions, skipped_ids=(),
                   failure_regions=(), w=800, h=1200):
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
            "boxes": [],
            "text_objects": [{
                "id": "t0", "region": {"x1": 500, "y1": 100, "x2": 700, "y2": 200},
                "ocr_text": "source", "translation": "",
            }],
            "preserve_regions": [],
            "residue_regions": residue_regions,
            "render_skipped_objects": list(skipped_ids),
            "auto_restore_reviews": [
                {"reason": "render_failure", "region": dict(r)} for r in failure_regions
            ],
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


_THREE_RESIDUE = [
    {"x1": 10, "y1": 10, "x2": 100, "y2": 60},
    {"x1": 10, "y1": 300, "x2": 100, "y2": 360},
    {"x1": 10, "y1": 600, "x2": 100, "y2": 660},
]


def test_skipped_object_prioritized_over_residue_cap(tmp_path, monkeypatch):
    cid, _m = _flags_fixture(tmp_path, monkeypatch,
                             residue_regions=list(_THREE_RESIDUE), skipped_ids=["t0"])
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    shown = [r["region"] for r in res["regions"]]
    # the render-skipped object (ranked 4th under the old residue-first order)
    # must be shown; one residue region is omitted instead
    assert {"x1": 500, "y1": 100, "x2": 700, "y2": 200} in shown
    assert res["total_regions"] == 4
    assert res["omitted_regions"] == 1
    assert len(res["omitted_region_list"]) == 1
    assert res["omitted_region_list"][0] in _THREE_RESIDUE
    instruction = res["decision"]["instruction"]
    assert "shows every flagged region" not in instruction
    assert "omitted" in instruction


def test_render_failure_prioritized_over_residue_cap(tmp_path, monkeypatch):
    failure = {"x1": 500, "y1": 800, "x2": 700, "y2": 900}
    cid, _m = _flags_fixture(tmp_path, monkeypatch,
                             residue_regions=list(_THREE_RESIDUE), failure_regions=[failure])
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    shown = [r["region"] for r in res["regions"]]
    assert failure in shown
    assert res["total_regions"] == 4
    assert res["omitted_regions"] == 1
    assert "shows every flagged region" not in res["decision"]["instruction"]


def test_omitted_count_when_residue_exceeds_cap(tmp_path, monkeypatch):
    five = [{"x1": 10, "y1": y, "x2": 100, "y2": y + 50} for y in (10, 200, 400, 600, 800)]
    cid, _m = _flags_fixture(tmp_path, monkeypatch, residue_regions=five)
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    assert [r["region"] for r in res["regions"]] == five[:3]
    assert res["total_regions"] == 5
    assert res["omitted_regions"] == 2
    assert res["omitted_region_list"] == five[3:]
    assert "shows every flagged region" not in res["decision"]["instruction"]


def test_uncapped_comparison_unchanged_and_claim_allowed(tmp_path, monkeypatch):
    cid, _m = _flags_fixture(tmp_path, monkeypatch,
                             residue_regions=list(_THREE_RESIDUE[:2]), skipped_ids=["t0"])
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    shown = [r["region"] for r in res["regions"]]
    assert {"x1": 500, "y1": 100, "x2": 700, "y2": 200} in shown
    for r in _THREE_RESIDUE[:2]:
        assert r in shown
    assert res["total_regions"] == 3
    assert res["omitted_regions"] == 0
    assert res["omitted_region_list"] == []
    # uncapped: the every-region claim is true and stays
    assert "shows every flagged region" in res["decision"]["instruction"]


def test_comparison_regions_reports_total_and_omitted(tmp_path, monkeypatch):
    cid, manifest = _flags_fixture(tmp_path, monkeypatch,
                                   residue_regions=list(_THREE_RESIDUE), skipped_ids=["t0"])
    page = manifest["pages"][0]
    item = ppt._page_flag_item(page)
    shown, total, omitted = ppt._comparison_regions(page, item, {})
    assert total == 4
    assert len(shown) == ppt.COMPARE_MAX_REGIONS
    assert len(omitted) == 1
    assert shown[0] == {"x1": 500, "y1": 100, "x2": 700, "y2": 200}  # skipped first
    # focused calls are never capped and report no omission
    f_shown, f_total, f_omitted = ppt._comparison_regions(
        page, item, {"region": {"x1": 1, "y1": 2, "x2": 30, "y2": 40}})
    assert f_shown == [{"x1": 1, "y1": 2, "x2": 30, "y2": 40}]
    assert f_total == 1
    assert f_omitted == []


def _textured_image(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    for y in range(60, h - 40, 90):
        cv2.putText(img, "Sample dialogue text 123", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def _tall_fixture(tmp_path: Path, monkeypatch, *, residue_regions, w=400, h=4096):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "output"
    cid = "deadbeef"
    (raw_dir / cid).mkdir(parents=True)
    (proc_dir / cid).mkdir(parents=True)
    (out_dir / cid).mkdir(parents=True)
    # JPEG inputs: textured PNGs are ~5MB each and blow small tmpfs quotas;
    # the builder's PNG composites dominate disk use either way.
    orig_path = raw_dir / cid / "001.jpg"
    clean_path = proc_dir / cid / "clean_001.jpg"
    rend_path = proc_dir / cid / "rendered_001.jpg"
    for path, seed in ((orig_path, 1), (clean_path, 2), (rend_path, 3)):
        cv2.imwrite(str(path), _textured_image(w, h, seed),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 90])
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


def _run_loop_real_execute(tmp_path, monkeypatch, cid, manifest, script):
    """Loop with the real tool executor; capture every request payload."""
    import copy as _copy

    monkeypatch.setattr(ppt, "_rerender_single_page", lambda c, p: {"ok": True})
    monkeypatch.setattr(ppt, "_refresh_resolved_page_flags", lambda c, p, i: 0)
    payloads: list[dict] = []
    turn_idx = {"i": 0}

    def fake_proxy_post(*, url, headers, payload, provider, api_key, caller=None,
                        timeout=None, allow_tool_strip=None):
        payloads.append(_copy.deepcopy(payload))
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
    return stats, payloads


def _image_count(message) -> int:
    content = message.get("content")
    if not isinstance(content, list):
        return 0
    return sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")


def _text_of(message) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return ""


def _tool_result(payload, tool_name="inspect_page_comparison") -> dict:
    for m in payload["messages"]:
        if m.get("role") == "tool":
            parsed = json.loads(str(m.get("content") or "{}"))
            if parsed.get("tool") == tool_name:
                return parsed
    raise AssertionError(f"no {tool_name} tool result in payload")


_TALL_RESIDUE = [{"x1": 100, "y1": 50, "x2": 130, "y2": 4046}]


def test_multipart_payload_sends_all_parts_turn1_and_inspect(tmp_path, monkeypatch):
    cid, manifest = _tall_fixture(tmp_path, monkeypatch, residue_regions=list(_TALL_RESIDUE))
    # Huge image payloads would trip the postprocess context guard; this test
    # isolates multi-part batching/append history.
    monkeypatch.setattr(ppt, "_POSTPROCESS_CONTEXT_CHAR_BUDGET", 10**9)
    ref = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert ref["ok"] is True
    n_parts = len(ref["crop_paths"])
    assert n_parts >= 7, f"fixture must be multi-part, got {n_parts}"
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    _stats, payloads = _run_loop_real_execute(tmp_path, monkeypatch, cid, manifest, script)
    # turn 1: every part attached
    assert _image_count(payloads[0]["messages"][1]) == n_parts
    # inspect turn: tool result reports all parts sent, image message carries them all
    res = _tool_result(payloads[1])
    assert len(res["crop_paths"]) == n_parts
    assert res["image_parts_sent"] == n_parts
    assert res["image_parts_partial"] is False
    assert res["unsent_crop_paths"] == []
    image_msgs = [m for m in payloads[1]["messages"]
                  if m.get("role") == "user" and _image_count(m) > 0]
    assert _image_count(image_msgs[-1]) == n_parts


def test_multipart_over_cap_partial_names_unsent_both_turns(tmp_path, monkeypatch):
    three_tall = [
        {"x1": 40, "y1": 50, "x2": 70, "y2": 4046},
        {"x1": 160, "y1": 50, "x2": 190, "y2": 4046},
        {"x1": 280, "y1": 50, "x2": 310, "y2": 4046},
    ]
    cid, manifest = _tall_fixture(tmp_path, monkeypatch, residue_regions=three_tall)
    monkeypatch.setattr(ppt, "_POSTPROCESS_CONTEXT_CHAR_BUDGET", 10**9)
    ref = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert ref["ok"] is True
    n_parts = len(ref["crop_paths"])
    cap = ppt._MAX_IMAGES_PER_TURN
    assert n_parts > cap, f"fixture must exceed the cap, got {n_parts} parts vs cap {cap}"
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    _stats, payloads = _run_loop_real_execute(tmp_path, monkeypatch, cid, manifest, script)
    # turn 1: capped, partial notice names unsent parts, no "newest" lie
    turn1 = payloads[0]["messages"][1]
    assert _image_count(turn1) == cap
    turn1_text = _text_of(turn1)
    assert f"part {cap + 1}/{n_parts}" in turn1_text
    assert f"part {n_parts}/{n_parts}" in turn1_text
    assert "mới nhất" not in turn1_text and "newest" not in turn1_text.lower()
    # inspect turn: same cap, tool result flags partial + names unsent crop paths
    res = _tool_result(payloads[1])
    assert len(res["crop_paths"]) == n_parts
    assert res["image_parts_sent"] == cap
    assert res["image_parts_partial"] is True
    assert res["unsent_crop_paths"] == res["crop_paths"][cap:]
    assert len(res["unsent_image_parts"]) == n_parts - cap
    image_msgs = [m for m in payloads[1]["messages"]
                  if m.get("role") == "user" and _image_count(m) > 0]
    last = image_msgs[-1]
    assert _image_count(last) == cap
    last_text = _text_of(last)
    assert f"part {n_parts}/{n_parts}" in last_text
    assert "mới nhất" not in last_text and "newest" not in last_text.lower()


def test_multipart_payload_size_within_provider_budget(tmp_path, monkeypatch):
    # Payload justification for send-all-up-to-cap: measured on textured
    # (photo-like) content, one 1268x~1591 JPEG part is ~290KB, so a full
    # 20-part batch stays far below the 32MB provider body limit.
    import base64 as _b64

    cid, _m = _tall_fixture(tmp_path, monkeypatch, residue_regions=list(_TALL_RESIDUE))
    res = ppt.execute_postprocess_tool(cid, "inspect_page_comparison", {"page_index": 0})
    assert res["ok"] is True
    parts = ppt._comparison_image_parts(res, "[inspect]")
    assert len(parts) == len(res["crop_paths"]) >= 7
    sizes = [len(_b64.b64decode(durl.split(",", 1)[1])) for _label, durl, _idx in parts]
    avg = sum(sizes) / len(sizes)
    assert avg < 600_000, f"avg part {avg:.0f}B too large for send-all policy"
    projected_20_b64 = avg * ppt._MAX_IMAGES_PER_TURN * 4 / 3
    assert projected_20_b64 < 16_000_000, (
        f"20-part batch projects to {projected_20_b64 / 1e6:.1f}MB base64"
    )


def test_turn1_notice_and_prompts_report_omitted_regions(tmp_path, monkeypatch):
    cid, manifest = _flags_fixture(tmp_path, monkeypatch,
                                   residue_regions=list(_THREE_RESIDUE), skipped_ids=["t0"])
    script = [{"content": "NO_DEFECTS_VERIFIED", "tool_calls": []}]
    _stats, payloads = _run_loop_real_execute(tmp_path, monkeypatch, cid, manifest, script)
    sys_text = _text_of(payloads[0]["messages"][0])
    assert "already shows every flagged region" not in sys_text
    assert "omitted" in sys_text
    turn1_text = _text_of(payloads[0]["messages"][1])
    assert "omitted" in turn1_text
    assert "500" in turn1_text  # skipped object region/coords surfaced on turn 1
    doc = ppt.POSTPROCESS_TOOL_DOCS["inspect_page_comparison"]
    assert "omitted_regions" in doc
