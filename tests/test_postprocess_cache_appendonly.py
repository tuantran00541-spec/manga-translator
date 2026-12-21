"""Postprocess prompt-cache append-only guarantees (review P0-2).

Covers: initial turn stays byte-identical across turns/images, tools schema
stays identical on forced turns, resume note is a new trailing user message,
and the context guard rebuilds a fresh session instead of mutating history.
"""
from __future__ import annotations

import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import cv2
import numpy as np

from app.ai_mode import postprocess_tools as ppt


def _fixture(base, monkeypatch, *, residue=True):
    raw_dir = base / "raw"
    proc_dir = base / "processed"
    out_dir = base / "output"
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
    monkeypatch.setattr(ppt, "BASE_DIR", base)
    monkeypatch.setattr(m_utils, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(m_utils, "save_manifest_raw", lambda c, m: None)
    monkeypatch.setattr(m_utils, "get_manifest_lock", lambda c: nullcontext())
    monkeypatch.setattr(ppt, "load_manifest_raw", lambda c: manifest, raising=False)
    return cid, manifest


class _Resp:
    status_code = 200

    def __init__(self, msg):
        self._msg = msg

    def json(self):
        return {"choices": [{"message": self._msg}]}


def _tool_call(name, args=None, cid="c1"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args or {"page_index": 0})}}


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _text_of(message) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return ""


def _run_loop(base, monkeypatch, script, *, seed_repair_state=None):
    cid, manifest = _fixture(base, monkeypatch)
    if seed_repair_state is not None:
        import app.ai_mode.checkpoint as ckpt

        monkeypatch.setattr(ckpt, "load_repair_state", lambda c: seed_repair_state)
        monkeypatch.setattr(ckpt, "save_repair_state", lambda c, s: None)
    rng = np.random.default_rng(7)
    crop_png = base / "crop.png"
    cv2.imwrite(str(crop_png), rng.integers(0, 255, (120, 120, 3), dtype=np.uint8))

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
                    "changed_pixels": 500,
                    "_focus_region": {"x1": 20, "y1": 30, "x2": 120, "y2": 90}}
        if name == "skip_pages":
            return {"ok": True, "tool": name, "changed_pages": []}
        return {"ok": False, "error": "unknown_tool", "message": f"Unknown tool {name!r}."}

    monkeypatch.setattr(ppt, "execute_postprocess_tool", fake_execute)
    monkeypatch.setattr(ppt, "_rerender_single_page", lambda c, p: {"ok": True})
    monkeypatch.setattr(ppt, "_refresh_resolved_page_flags", lambda c, p, i: 0)

    payloads: list[dict] = []
    turn_idx = {"i": 0}

    def fake_proxy_post(*, url, headers, payload, provider, api_key, caller=None,
                        timeout=None, allow_tool_strip=None):
        payloads.append(copy.deepcopy(payload))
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
    return stats, payloads, executed


def test_initial_user_message_byte_identical_across_turns_and_images(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    _stats, payloads, executed = _run_loop(tmp_path, monkeypatch, script)
    assert executed.count("inspect_page_comparison") >= 2
    ref = _canon(payloads[0]["messages"][1])
    for idx, payload in enumerate(payloads):
        assert _canon(payload["messages"][1]) == ref, f"turn-1 user message mutated at call {idx}"
        # No prune replacement text ever appears in history.
        assert "[Ảnh kiểm chứng lượt trước đã thu gọn" not in _canon(payload["messages"])
    # Image-bearing history actually grew (inspect turns appended images).
    assert any(isinstance(p.get("content"), list) and
               any(part.get("type") == "image_url" for part in p["content"])
               for p in payloads[-1]["messages"][2:])


def test_tools_payload_identical_on_forced_and_normal_turns(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "", "tool_calls": [_tool_call("clean_region", {"page_index": 0, "mode": "lama"})]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    _stats, payloads, _executed = _run_loop(tmp_path, monkeypatch, script)
    assert len(payloads) >= 3
    tools_ref = _canon(payloads[0]["tools"])
    forced_seen = False
    for payload in payloads:
        assert _canon(payload["tools"]) == tools_ref
        names = [t["function"]["name"] for t in payload["tools"]]
        assert "inspect_page_comparison" in names
        if "Decision required:" in _text_of(payload["messages"][-1]):
            forced_seen = True
    assert forced_seen, "expected a forced decision turn in payload history"


def test_resume_note_is_trailing_user_message_not_turn1(tmp_path, monkeypatch):
    seed = {
        "version": 1, "model": "test-model", "completed_pages": {},
        "active_page": {
            "page_index": 0, "clean_revision": 0, "turns_done": 1,
            "decision_turns_done": 0, "free_turns_done": 1,
            "forced_used": False, "any_edit_attempted": False,
            "pending_rerender": False, "pi_skipped_changed": False,
        },
    }
    fresh_stats, fresh_payloads, _ = _run_loop(
        tmp_path / "fresh", monkeypatch, [{"content": "NO_DEFECTS_VERIFIED", "tool_calls": []}])
    stats, payloads, _ = _run_loop(
        tmp_path / "resume", monkeypatch, [{"content": "NO_DEFECTS_VERIFIED", "tool_calls": []}],
        seed_repair_state=seed)
    assert fresh_payloads and payloads
    # turn 1 user message identical to a fresh run
    assert _canon(payloads[0]["messages"][1]) == _canon(fresh_payloads[0]["messages"][1])
    assert "Khôi phục sau gián đoạn" not in _text_of(payloads[0]["messages"][1])
    last = payloads[0]["messages"][-1]
    assert last["role"] == "user"
    assert "Khôi phục sau gián đoạn" in _text_of(last)
    assert stats.get("status") == fresh_stats.get("status")


def test_context_guard_rebuilds_session_instead_of_mutating(tmp_path, monkeypatch):
    script = [
        {"content": "", "tool_calls": [_tool_call("inspect_page_comparison")]},
        {"content": "NO_DEFECTS_VERIFIED", "tool_calls": []},
    ]
    base_stats, base_payloads, _ = _run_loop(tmp_path / "base", monkeypatch, script)
    base_total = len(_canon(base_payloads[0]["messages"]))
    # Budget just above the initial session: adding one image turn pushes
    # serialized messages over the guard.
    monkeypatch.setattr(ppt, "_POSTPROCESS_CONTEXT_CHAR_BUDGET", base_total + 500)
    stats, payloads, _ = _run_loop(tmp_path / "guard", monkeypatch, script)
    assert stats["cache_cold_starts"] == 1
    rebuilt = payloads[1]["messages"]
    assert len(rebuilt) == 3
    assert rebuilt[0]["role"] == "system"
    assert _canon(rebuilt[1]) == _canon(base_payloads[0]["messages"][1])
    assert rebuilt[2]["role"] == "user"
    summary = _text_of(rebuilt[2])
    assert "page" in summary.lower() and "Flags:" in summary
    assert "Repairs landed" in summary
    # Old turn-0 tool/image history is gone from the rebuilt session.
    assert not any(m.get("role") == "tool" for m in rebuilt)
    assert base_stats.get("cache_cold_starts", 0) == 0
