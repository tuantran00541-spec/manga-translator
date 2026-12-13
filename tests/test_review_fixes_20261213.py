from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from app import api_proxy
from app.detector import ctd_mask
from app.translation import prompts, vision, waterfall_session


def test_bracketed_manhwa_translations_are_not_treated_as_placeholders():
    for valid in ("<Thông báo>", "<Kỹ năng mới>", "<Cảnh báo>", "{Bảng trạng thái}"):
        assert not waterfall_session.is_placeholder_translation(valid), valid
    for ph in ("<translation>", "<text>", "<bản dịch>", "<...>", "{translation}", "{}", "<>", "translation"):
        assert waterfall_session.is_placeholder_translation(ph), ph


def test_parse_l4_translations_keeps_dict_when_lines_empty_and_accepts_translation_key():
    chunk = [
        waterfall_session.WaterfallItem(seq=1, page_index=0, obj_id="o1", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s1", kind="system_ui"),
        waterfall_session.WaterfallItem(seq=2, page_index=0, obj_id="o2", region={"x1": 0, "y1": 0, "x2": 10, "y2": 10}, sig="s2", kind="dialogue"),
    ]
    parsed = waterfall_session.parse_l4_translations(
        {"lines": [], "1": "<Thông báo>", "2": {"translation": "Chạy ngay đi!"}},
        chunk,
    )
    assert parsed == {"1": "<Thông báo>", "2": "Chạy ngay đi!"}


def test_single_word_english_cries_flagged_without_vietnamese_false_positives():
    for cry in ("NOOOO!!", "UGH!", "GAH...!", "ACK!!", "HUFF—", "ARGH!", "HMPH"):
        assert vision._is_untranslated_english_cry(cry), cry
    for ok in ("Không!!", "Hộc...", "Á...!", "Khự!", "OK", "A..."):
        assert not vision._is_untranslated_english_cry(ok), ok
    res = vision.VisionTranslationResult({"a": "NOOOO!!", "b": "Không!!"}, "m", {}, None)
    flagged, data = vision._flag_untranslated_lines(
        res, {"translations": [{"id": "a", "translated_text": "NOOOO!!"}, {"id": "b", "translated_text": "Không!!"}]}
    )
    assert "a" in flagged.review_ids and "b" not in flagged.review_ids
    assert data["translations"][0].get("review") is True


def test_api_proxy_fold_system_plus_tool_cap_never_reinjects_system_role():
    api_proxy.reset_learned_state()
    try:
        api_proxy.wrap_target("https://gw.example/v1", "m1", api_key="secret-xyz-123", fold_system=True, tool_cap=2, error_detail="bad key secret-xyz-123")
        snap = api_proxy.proxy_snapshot()
        assert "secret-xyz-123" not in str(snap)

        tools = [
            {"type": "function", "function": {"name": name, "parameters": {}}}
            for name in ("read_file", "app_edit_boxes", "app_crop_inspect", "inspect_region", "edit_box", "skip_pages")
        ]
        payload = {
            "model": "m1",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Fix page 1"},
            ],
            "tools": tools,
        }
        updated, _, applied, _ = api_proxy.apply_wrapped_rules(
            payload, api_base="https://gw.example/v1", model="m1", api_key="secret-xyz-123"
        )
        assert len(updated["tools"]) == 2
        assert all(m.get("role") != "system" for m in updated["messages"])
        assert any("skip_pages" in str(m.get("content")) for m in updated["messages"])
        assert applied
    finally:
        api_proxy.reset_learned_state()


def test_soft_skip_pages_noop_never_calls_mark_skipped(monkeypatch):
    from app.ai_mode import postprocess_tools as pt
    from app import dependencies as deps
    from app import manifest_utils

    manifest = {
        "pages": [
            {"skipped": False, "rendered": True, "process_required": False, "clean": "c0.png", "boxes": [{"id": "b1"}]},
        ]
    }
    calls = []

    class _Pipe:
        def mark_skipped(self, chapter_id, indices, skipped=True):
            calls.append((chapter_id, list(indices), skipped))

    monkeypatch.setattr(deps, "pipeline", _Pipe())
    monkeypatch.setattr(manifest_utils, "get_manifest_lock", lambda *_: nullcontext())
    monkeypatch.setattr(manifest_utils, "load_manifest_raw", lambda *_: manifest)
    monkeypatch.setattr(manifest_utils, "save_manifest_raw", lambda *_: None)

    res = pt.soft_skip_pages("a1b2c3d4", [0], skipped=False)
    assert res["changed"] is False
    assert res["reason"] == "already_in_requested_state"
    assert calls == []
    assert manifest["pages"][0]["rendered"] is True
    assert manifest["pages"][0]["process_required"] is False


def test_ctd_v6_mid_large_crop_still_fuses_coarse_scales(monkeypatch):
    shapes = []

    class _FakeSess:
        def run(self, _out, feeds):
            arr = feeds["images"]
            shapes.append(arr.shape)
            h, w = arr.shape[2], arr.shape[3]
            out = np.zeros((1, 1, h, w), dtype=np.float32)
            # 3% core pixels at 1.0x (> V6_CLEAR_CORE_SHARE)
            out[0, 0, : max(1, int(h * 0.2)), : max(1, int(w * 0.2))] = 0.95
            return [out]

    monkeypatch.setattr(ctd_mask, "_get_session", lambda: _FakeSess())
    # Mid-large crop (400x600): must NOT skip 0.5x + 0.25x fusion.
    img = np.full((400, 600, 3), 240, dtype=np.uint8)
    ctd_mask.probability(img)
    assert len(shapes) == 3

    # Normal speech bubble (160x320): 1.0x is clear -> 1 forward only.
    shapes.clear()
    ctd_mask.probability(img[:160, :320])
    assert len(shapes) == 1
