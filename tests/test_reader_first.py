from __future__ import annotations

import numpy as np
import pytest

from app.ai_providers import resolve_provider
from app.routers.ai_mode import AIModeStartRequest
from app.translation.reader_first import (
    PASS2_CHUNK_SIZE,
    ReaderFirstClient,
    _compose_sheet,
    _parse_translations,
)
from app.translation.waterfall_session import WaterfallItem


def test_ai_mode_request_accepts_reader_first() -> None:
    req = AIModeStartRequest(url="https://example.com/ch1", execution_mode="reader_first")
    assert req.execution_mode == "reader_first"
    req_alias = AIModeStartRequest(url="https://example.com/ch1", execution_mode="reader-first")
    assert req_alias.execution_mode == "reader_first"


def test_reader_first_compose_sheet_rtl_and_ltr() -> None:
    tiles = [np.zeros((100, 80, 3), dtype=np.uint8) for _ in range(4)]
    rtl_sheet = _compose_sheet(tiles, rtl=True)
    assert rtl_sheet.shape[0] == 208
    assert rtl_sheet.shape[1] == 168

    ltr_sheet = _compose_sheet(tiles, rtl=False)
    assert ltr_sheet.shape[0] == 100
    assert ltr_sheet.shape[1] == 80 * 4 + 8 * 3


def test_reader_first_client_run_chapter_with_rescue(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)

    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 130, "y1": 10, "x2": 220, "y2": 80}, sig="s2", char_budget=30),
        WaterfallItem(seq=3, page_index=1, obj_id="p1_b0", region={"x1": 20, "y1": 20, "x2": 150, "y2": 90}, sig="s3", char_budget=40),
        WaterfallItem(seq=4, page_index=1, obj_id="p1_b1", region={"x1": 20, "y1": 100, "x2": 150, "y2": 150}, sig="s4", ocr_text="123", char_budget=20),
    ]

    calls: list[str] = []

    def fake_call_chat_json(messages, **kwargs):
        stage_tag = kwargs.get("stage_tag", "")
        calls.append(stage_tag)
        if stage_tag == "l1_read" and len([c for c in calls if c == "l1_read"]) == 1:
            # Miss seq=3 on purpose to exercise bounded rescue
            return (
                {
                    "items": [
                        {"id": 1, "src": "Chapter 2", "kind": "title", "spk": "Narrator", "to": "Reader"},
                        {"id": 2, "src": "Hello!", "kind": "speech", "spk": "Fern", "to": "Frieren"},
                    ]
                },
                "{}",
                {"prompt_tokens": 100, "completion_tokens": 50},
                0.001,
            )
        if stage_tag == "l1_read":
            return (
                {"items": [{"id": 3, "src": "Let's go.", "kind": "speech", "spk": "Frieren", "to": "Fern"}]},
                "{}",
                {"prompt_tokens": 50, "completion_tokens": 20},
                0.0005,
            )
        return (
            {
                "setting": "Quiet forest",
                "characters": {"Fern": "young mage", "Frieren": "elf mage"},
                "address_matrix": {"Fern -> Frieren": "em/cô"},
                "glossary": {"mage": "pháp sư"},
                "translations": [
                    {"id": 2, "vi": "Xin chào!"},
                    {"id": 3, "vi": "Đi thôi."},
                ],
            },
            "{}",
            {"prompt_tokens": 80, "completion_tokens": 40},
            0.0005,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    cleared = []
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    client.checkpoint_clear_cb = lambda: cleared.append(True)

    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert not res.errors
    assert cleared == [True]
    assert items[0].kind == "title"
    assert items[0].vi_text == ""
    assert items[1].vi_text == "Xin chào!"
    assert items[2].vi_text == "Đi thôi."
    assert items[3].vi_text == "123"
    assert res.director["characters"]["Fern"] == "young mage"
    assert res.director["address_matrix"]["fern -> frieren"] == "em/cô"
    assert res.director["speaker_map"]["2"] == "Fern"
    assert res.stage_stats["reader_first"]["sheets"] == 1
    assert res.stage_stats["reader_first"]["translated"] == 2
    assert calls == ["l1_read", "l1_read", "l4_translate"]


def test_reader_first_chunks_long_pass2(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)

    total = PASS2_CHUNK_SIZE + 5
    items = [
        WaterfallItem(seq=i + 1, page_index=0, obj_id=f"b{i}", region={"x1": 10, "y1": 10, "x2": 60, "y2": 40}, sig=f"s{i}", char_budget=30)
        for i in range(total)
    ]

    translate_chunks: list[int] = []

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [{"id": it.seq, "src": f"Line {it.seq}", "kind": "speech", "spk": "A", "to": "B"} for it in items]},
                "{}",
                {},
                0.0,
            )
        translate_chunks.append(1)
        # Return translations for whichever IDs are in the prompt
        import json as _json
        prompt_text = messages[0]["content"]
        script_part = _json.loads(prompt_text.split("script = ", 1)[1])
        return (
            {
                "characters": {"A": "speaker"},
                "translations": [{"id": row["id"], "vi": f"Dịch {row['id']}"} for row in script_part],
            },
            "{}",
            {},
            0.0,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert not res.errors
    assert len(translate_chunks) == 2
    assert all(it.vi_text == f"Dịch {it.seq}" for it in items)


def test_parse_translations_accepts_list_and_dict_shapes() -> None:
    assert _parse_translations({"translations": [{"id": 1, "text": "A"}, {"id": 2, "vi": "B"}]}) == {1: "A", 2: "B"}
    assert _parse_translations({"translations": {"3": "C", "4": ""}}) == {3: "C"}


def test_reader_first_partial_pass1_resume_skips_completed_sheets(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    items = [
        WaterfallItem(seq=i + 1, page_index=i, obj_id=f"p{i}_b0", region={"x1": 10, "y1": 10, "x2": 80, "y2": 50}, sig=f"s{i}", char_budget=30)
        for i in range(5)  # 2 sheets: pages 0..3 (seqs 1..4) and page 4 (seq 5)
    ]
    saved_states: list[dict] = []
    img = np.full((120, 120, 3), 240, dtype=np.uint8)

    # First run: sheet 1 succeeds, sheet 2 raises network error
    c1 = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved_states.append(dict(st)),
    )
    sheet_calls_run1 = 0

    def fail_second_sheet(messages, **kwargs):
        nonlocal sheet_calls_run1
        if kwargs.get("stage_tag") == "l1_read":
            sheet_calls_run1 += 1
            if sheet_calls_run1 == 1:
                return (
                    {"items": [{"id": i, "src": f"S{i}", "kind": "speech", "spk": "A", "to": "B"} for i in range(1, 5)]},
                    "{}", {}, 0.0,
                )
            raise RuntimeError("transient 503")
        return ({"translations": {str(i): f"V{i}" for i in range(1, 5)}}, "{}", {}, 0.0)

    monkeypatch.setattr(c1, "_call_chat_json", fail_second_sheet)
    res1 = c1.run_chapter(items, image_loader=lambda _pi: img)
    assert res1.errors
    assert saved_states and saved_states[-1]["pass1_done"] is False
    assert set(saved_states[-1]["pass1_by_seq"].keys()) == {"1", "2", "3", "4"}

    # Second run (resume): should call l1_read ONLY ONCE (for sheet 2 / seq 5)
    c2 = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    l1_calls_run2 = 0

    def resume_calls(messages, **kwargs):
        nonlocal l1_calls_run2
        if kwargs.get("stage_tag") == "l1_read":
            l1_calls_run2 += 1
            return ({"items": [{"id": 5, "src": "S5", "kind": "speech", "spk": "A", "to": "B"}]}, "{}", {}, 0.0)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in range(1, 6)]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", resume_calls)
    res2 = c2.run_chapter(items, image_loader=lambda _pi: img, checkpoint_state=saved_states[-1])
    assert not res2.errors
    assert l1_calls_run2 == 1
    assert all(it.vi_text == f"V{it.seq}" for it in items)
