from __future__ import annotations

import json

import numpy as np
import pytest

from app.ai_providers import resolve_provider
from app.routers.ai_mode import AIModeStartRequest
from app.translation.reader_first import (
    PASS2_CHUNK_SIZE,
    ReaderFirstClient,
    _compose_sheet,
    _draw_annotated_tile,
    _parse_translations,
    _sheet_tile_interpolation,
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


def test_reader_first_compose_sheet_z_layout_places_page0_top_left() -> None:
    tiles = [np.full((100, 80, 3), 40 + i * 40, dtype=np.uint8) for i in range(4)]
    rtl_sheet = _compose_sheet(tiles, rtl=True)
    z_sheet = _compose_sheet(tiles, rtl=True, z_layout=True)
    assert z_sheet.shape == rtl_sheet.shape
    # Page 0 (value 40): top-right in RTL grid, top-left in Z grid.
    assert rtl_sheet[0, 0, 0] == 80
    assert rtl_sheet[0, 88, 0] == 40
    assert z_sheet[0, 0, 0] == 40
    assert z_sheet[0, 88, 0] == 80
    # Page 2 (value 120): bottom-right in RTL grid, bottom-left in Z grid.
    assert rtl_sheet[108, 88, 0] == 120
    assert z_sheet[108, 0, 0] == 120


def test_sheet_tile_interpolation_env_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    monkeypatch.delenv("MANGA_SHEET_RESIZE", raising=False)
    assert _sheet_tile_interpolation() == cv2.INTER_LINEAR
    monkeypatch.setenv("MANGA_SHEET_RESIZE", "area")
    assert _sheet_tile_interpolation() == cv2.INTER_AREA
    monkeypatch.setenv("MANGA_SHEET_RESIZE", "AREA")
    assert _sheet_tile_interpolation() == cv2.INTER_AREA
    monkeypatch.setenv("MANGA_SHEET_RESIZE", "linear")
    assert _sheet_tile_interpolation() == cv2.INTER_LINEAR


def test_sheet_tile_resize_modes_share_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    page = rng.integers(0, 256, size=(2000, 1400, 3), dtype=np.uint8)
    item = WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 100, "y1": 100, "x2": 400, "y2": 300}, sig="s1", char_budget=30)
    monkeypatch.setenv("MANGA_SHEET_RESIZE", "area")
    area_tile = _draw_annotated_tile(page, [item], 1)
    monkeypatch.setenv("MANGA_SHEET_RESIZE", "linear")
    linear_tile = _draw_annotated_tile(page, [item], 1)
    # Same geometry/layout: only resampling differs, annotations identical.
    assert area_tile.shape == linear_tile.shape
    assert not np.array_equal(area_tile, linear_tile)


def test_reader_first_reading_guidance_matches_layout() -> None:
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    rtl_client = ReaderFirstClient(provider, "m", "k", reading_order="rtl_ttb")
    z_client = ReaderFirstClient(provider, "m", "k", reading_order="rtl_ttb", sheet_layout="z")
    webtoon_client = ReaderFirstClient(provider, "m", "k", reading_order="ltr_ttb", sheet_layout="z")
    assert "mirrored-Z" in rtl_client._reading_guidance()
    assert "top-left page first" in z_client._reading_guidance()
    assert "right-to-left" in z_client._reading_guidance()
    assert "webtoon order" in webtoon_client._reading_guidance()
    assert "mirrored-Z" not in webtoon_client._reading_guidance()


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
        prompt_text = messages[-1]["content"]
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


def _rf_items(count: int, per_page: int = 4) -> list[WaterfallItem]:
    return [
        WaterfallItem(
            seq=i + 1, page_index=i // per_page, obj_id=f"p{i // per_page}_b{i % per_page}",
            region={"x1": 10, "y1": 10 + (i % per_page) * 30, "x2": 80, "y2": 35 + (i % per_page) * 30},
            sig=f"s{i}", char_budget=30,
        )
        for i in range(count)
    ]


def _rf_sheet_rows(ids) -> dict:
    return {"items": [{"id": i, "src": f"S{i}", "kind": "speech", "spk": "A", "to": "B"} for i in ids]}


def test_reader_first_pass1_process_death_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """Server death (not a caught sheet error) mid-Pass-1 keeps read sheets."""
    import copy as _copy

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    items = _rf_items(5, per_page=1)  # 2 sheets: seqs 1..4, then seq 5
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    saved_states: list[dict] = []

    c1 = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved_states.append(_copy.deepcopy(st)),
    )
    calls = {"l1": 0}

    def die_on_second_sheet(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            calls["l1"] += 1
            if calls["l1"] == 1:
                return (_rf_sheet_rows(range(1, 5)), "{}", {}, 0.0)
            raise KeyboardInterrupt("simulated VM death")
        return ({"translations": []}, "{}", {}, 0.0)

    monkeypatch.setattr(c1, "_call_chat_json", die_on_second_sheet)
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(items, image_loader=lambda _pi: img)

    # Sheet 1 must already be on disk even though the process "died".
    assert saved_states, "no checkpoint saved before death"
    assert set(saved_states[-1]["pass1_by_seq"].keys()) == {"1", "2", "3", "4"}
    assert saved_states[-1]["pass1_done"] is False

    c2 = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    l1_run2 = {"n": 0}

    def resume_calls(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            l1_run2["n"] += 1
            return (_rf_sheet_rows([5]), "{}", {}, 0.0)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in range(1, 6)]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", resume_calls)
    res2 = c2.run_chapter(items, image_loader=lambda _pi: img, checkpoint_state=saved_states[-1])
    assert not res2.errors
    assert l1_run2["n"] == 1  # only the unread sheet is re-read
    assert all(it.vi_text == f"V{it.seq}" for it in items)


def test_reader_first_pass2_process_death_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    """Death mid-Pass-2 keeps finished chunks; resume sends only the rest."""
    import copy as _copy
    import json as _json
    import re as _re

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    total = PASS2_CHUNK_SIZE + 5
    items = _rf_items(total, per_page=4)
    img = np.full((200, 200, 3), 240, dtype=np.uint8)
    saved_states: list[dict] = []

    def script_ids(messages) -> list[int]:
        text = messages[-1]["content"]
        m = _re.search(r"script = (\[.*\])", text, _re.S)
        return [int(row["id"]) for row in _json.loads(m.group(1))] if m else []

    c1 = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved_states.append(_copy.deepcopy(st)),
    )
    state = {"l1": 0, "l4": 0}
    sheet_id_groups = [list(range(1, 17)), list(range(17, 33)), list(range(33, total + 1))]

    def die_on_second_chunk(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            group = sheet_id_groups[state["l1"]]
            state["l1"] += 1
            return (_rf_sheet_rows(group), "{}", {}, 0.0)
        state["l4"] += 1
        if state["l4"] == 1:
            ids = script_ids(messages)
            return (
                {"setting": "fantasy", "translations": [{"id": i, "text": f"V{i}"} for i in ids]},
                "{}", {}, 0.0,
            )
        raise KeyboardInterrupt("simulated VM death")

    monkeypatch.setattr(c1, "_call_chat_json", die_on_second_chunk)
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(items, image_loader=lambda _pi: img)

    assert saved_states[-1]["pass1_done"] is True
    assert len(saved_states[-1]["pass2_by_id"]) == PASS2_CHUNK_SIZE
    assert saved_states[-1]["pass2_setting"] == "fantasy"

    c2 = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    run2 = {"l1": 0, "l4_ids": []}

    def resume_calls(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            run2["l1"] += 1
            return (_rf_sheet_rows([]), "{}", {}, 0.0)
        ids = script_ids(messages)
        run2["l4_ids"].extend(ids)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", resume_calls)
    # Resume sees the manifest setting written by run 1's translate phase.
    res2 = c2.run_chapter(
        items, image_loader=lambda _pi: img,
        existing_setting="fantasy", checkpoint_state=saved_states[-1],
    )
    assert not res2.errors
    assert run2["l1"] == 0  # Pass 1 fully resumed, no re-reads
    assert sorted(run2["l4_ids"]) == list(range(PASS2_CHUNK_SIZE + 1, total + 1))
    assert all(it.vi_text == f"V{it.seq}" for it in items)


def test_reader_first_checkpoint_survives_inferred_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render-stage crash: inferred manifest setting must not discard state.

    An explicitly different user setting still invalidates.
    """
    import copy as _copy

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    items = _rf_items(4, per_page=4)
    img = np.full((200, 200, 3), 240, dtype=np.uint8)
    saved_states: list[dict] = []

    def full_calls(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (_rf_sheet_rows(range(1, 5)), "{}", {}, 0.0)
        return (
            {"setting": "fantasy", "translations": [{"id": i, "text": f"V{i}"} for i in range(1, 5)]},
            "{}", {}, 0.0,
        )

    c1 = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved_states.append(_copy.deepcopy(st)),
    )
    monkeypatch.setattr(c1, "_call_chat_json", full_calls)
    res1 = c1.run_chapter(items, image_loader=lambda _pi: img, existing_setting=None)
    assert res1.setting == "fantasy"
    ckpt = saved_states[-1]
    assert ckpt["pass2_setting"] == "fantasy"

    # Crash after translate: manifest now carries setting="fantasy".
    c2 = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    calls2 = {"n": 0}

    def counting_calls(messages, **kwargs):
        calls2["n"] += 1
        return full_calls(messages, **kwargs)

    monkeypatch.setattr(c2, "_call_chat_json", counting_calls)
    res2 = c2.run_chapter(items, image_loader=lambda _pi: img, existing_setting="fantasy", checkpoint_state=ckpt)
    assert calls2["n"] == 0  # fully replayed from checkpoint
    assert all(it.vi_text == f"V{it.seq}" for it in items)

    # Explicit different setting invalidates cleanly.
    calls2["n"] = 0
    res3 = c2.run_chapter(items, image_loader=lambda _pi: img, existing_setting="historical", checkpoint_state=ckpt)
    assert calls2["n"] > 0
    assert res3.setting == "historical"


def test_reader_first_pass1_puts_static_instructions_before_sheet_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass 1 keeps static instructions in messages[0] (byte-identical) so KV-caches hit."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1, session_mode=False,
    )
    items = _rf_items(8, per_page=1)  # 2 sheets: seqs 1..4 and 5..8
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    l1_calls: list[tuple[list[dict], dict]] = []
    l4_kwargs: list[dict] = []

    def capture(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            l1_calls.append((messages, kwargs))
            idx = len(l1_calls)
            ids = range(1, 5) if idx == 1 else range(5, 9)
            return (_rf_sheet_rows(ids), "{}", {}, 0.0)
        l4_kwargs.append(kwargs)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in range(1, 9)]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", capture)
    monkeypatch.delenv("MANGA_READER_FIRST_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("MANGA_TRANSLATION_REASONING_EFFORT", raising=False)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert not res.errors
    assert len(l1_calls) == 2
    m0, kw0 = l1_calls[0]
    m1, kw1 = l1_calls[1]
    assert m0[0]["role"] == "system" and m1[0]["role"] == "system"
    assert m0[0]["content"] == m1[0]["content"] and len(m0[0]["content"]) > 200
    marker = "Expected box IDs in this sheet:"
    u0 = m0[1]["content"][0]["text"]
    u1 = m1[1]["content"][0]["text"]
    assert marker in u0 and marker in u1 and u0 != u1
    # Pass 1 (l1_read) defaults to 'medium'; scan/l4_translate stay at 'low'.
    assert kw0["reasoning_effort"] == "medium" and kw0["reasoning_max_tokens"] is None
    assert kw1["reasoning_effort"] == "medium" and kw1["max_tokens"] == 256000
    assert l4_kwargs and l4_kwargs[0]["reasoning_effort"] == "low"
    assert l4_kwargs[0]["reasoning_max_tokens"] is None

    monkeypatch.setenv("MANGA_READER_FIRST_REASONING_EFFORT", "high")
    assert client._reasoning_effort_for_stage("l1_read") == "high"
    monkeypatch.setenv("MANGA_READER_FIRST_L1_REASONING_EFFORT", "low")
    assert client._reasoning_effort_for_stage("l1_read") == "low"


def test_reader_first_pass1_includes_detector_hints_in_user_message_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detector container hints go into user_text so messages[0] stays cache-identical."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    items = _rf_items(2, per_page=1)
    items[0].container_hint = "spiky"
    items[1].verified_balloon = True
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    seen: list[list[dict]] = []

    def capture(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            seen.append(messages)
            return (_rf_sheet_rows([1, 2]), "{}", {}, 0.0)
        return ({"translations": [{"id": 1, "text": "V1"}, {"id": 2, "text": "V2"}]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", capture)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert not res.errors and len(seen) == 1
    sys_txt = seen[0][0]["content"]
    user_txt = seen[0][1]["content"][0]["text"]
    assert "Detector container hints:" not in sys_txt
    assert "Detector container hints: 1:spiky, 2:bubble." in user_txt


def test_reader_first_archived_image_session_reads_3_per_turn_and_translates_in_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session mode sends 3 images/turn, archives finished images, and hands context to Pass 2."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    saved_states: list[dict] = []
    client = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2,
        checkpoint_save_cb=lambda s: saved_states.append(dict(s)),
    )
    assert client.session_mode is True
    monkeypatch.setenv("MANGA_READER_FIRST_SESSION", "0")
    assert ReaderFirstClient(provider, "meta/muse-ember", "test-key").session_mode is False
    monkeypatch.delenv("MANGA_READER_FIRST_SESSION", raising=False)
    items = _rf_items(6, per_page=1)  # 6 pages -> 2 turns x 3 images
    items[0].verified_balloon = True
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    l1_calls: list[list[dict]] = []
    l4_calls: list[list[dict]] = []

    def capture(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            l1_calls.append(messages)
            ids = [1, 2, 3] if len(l1_calls) == 1 else [4, 5, 6]
            payload = _rf_sheet_rows(ids)
            return (payload, json.dumps(payload), {}, 0.0)
        l4_calls.append(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in range(1, 7)]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", capture)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manga")
    assert not res.errors
    assert len(l1_calls) == 2
    # Turn 1: system + 1 user message containing 1 text part + 3 page images
    assert len(l1_calls[0]) == 2 and l1_calls[0][0]["role"] == "system"
    assert sum(1 for p in l1_calls[0][1]["content"] if p.get("type") == "image_url") == 3
    assert "1:bubble" in l1_calls[0][1]["content"][0]["text"]
    # Turn 2: Turn 1 images ARCHIVED (text only!), Turn 1 JSON transcript kept, Turn 2 has 3 fresh images
    assert len(l1_calls[1]) == 4
    assert isinstance(l1_calls[1][1]["content"], str) and "archived" in l1_calls[1][1]["content"]
    assert l1_calls[1][2]["role"] == "assistant"
    assert sum(1 for p in l1_calls[1][3]["content"] if p.get("type") == "image_url") == 3
    # Pass 2 runs INSIDE the same conversation with BOTH archived reading turns + full rulebook
    assert len(l4_calls) == 1 and len(l4_calls[0]) == 6
    assert "<rulebook>" in l4_calls[0][-1]["content"]
    assert "data:image" not in str(l4_calls[0])
    # Checkpoint persisted archived turns without base64
    assert saved_states and len(saved_states[-1]["pass1_session_turns"]) == 2
    assert res.stage_stats["reader_first"]["session_mode"] is True
    assert res.stage_stats["reader_first"]["sheets"] == 2
    assert all(it.vi_text == f"V{it.seq}" for it in res.items)


def test_reader_first_webtoon_classifies_genre_before_pass2_chunk1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Manhwa chapters without preset genre/setting classify genre before Pass-2 chunk 1."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    items = _rf_items(2, per_page=1)
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    seen_stages: list[str] = []
    l4_prompts: list[str] = []

    def capture(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        seen_stages.append(str(tag))
        if tag == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "SENIOR BROTHER, THE MOUNT HUA SECT!", "kind": "speech", "spk": "Disciple", "to": "Senior"},
                    {"id": 2, "src": "JO GEOL AND YUN JONG ARE TRAINING.", "kind": "speech", "spk": "Senior", "to": "Disciple"},
                ]},
                "{}", {}, 0.0,
            )
        if tag == "scan":
            return ({"genre": "murim"}, "{}", {"prompt_tokens": 100}, 0.0)
        l4_prompts.append(messages[-1]["content"])
        return (
            {
                "menu": [{"id": "C1", "done": True, "evidence": [1, 2]}, {"id": "MU6", "done": False, "evidence": []}],
                "translations": [{"id": 1, "text": "Sư huynh, phái Hoa Sơn!"}, {"id": 2, "text": "Triệu Kiệt và Doãn Chung đang luyện."}],
            },
            "{}", {}, 0.0,
        )

    monkeypatch.setattr(client, "_call_chat_json", capture)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manhwa")
    assert not res.errors
    assert seen_stages == ["l1_read", "scan", "l4_translate"]
    assert len(l4_prompts) == 1
    assert "GENRE MENU (murim)" in l4_prompts[0]
    assert "GENERIC" not in l4_prompts[0]


def test_reader_first_pass2_multiturn_prefix_and_overflow_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass 2 accumulates multi-turn history for KV-cache hits and falls back on ContextOverflow."""
    import json as _json
    from app.translation.token_budget import ContextOverflow

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(
        provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1, session_mode=False,
    )
    total = PASS2_CHUNK_SIZE * 2 + 2  # 3 chunks
    items = _rf_items(total, per_page=4)
    img = np.full((120, 120, 3), 240, dtype=np.uint8)

    l4_calls: list[list[dict]] = []
    overflow_triggered = {"done": False}

    def fake_chat(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (_rf_sheet_rows(range(1, total + 1)), "{}", {}, 0.0)
        l4_calls.append(list(messages))
        last_text = messages[-1]["content"]
        chunk = _json.loads(last_text.split("script = ", 1)[1])
        # Simulate ContextOverflow on first attempt of chunk 3 (len(messages) == 5)
        if len(messages) == 5 and not overflow_triggered["done"]:
            overflow_triggered["done"] = True
            raise ContextOverflow("context too long", usage={}, cost=0.0)
        payload = {
            "setting": "murim",
            "characters": {"A": "hero"},
            "translations": [{"id": r["id"], "text": f"V{r['id']}"} for r in chunk],
        }
        return (payload, _json.dumps(payload, ensure_ascii=False), {"prompt_tokens": 2000, "cache_read_input_tokens": 1500 if len(messages) > 1 else 0}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake_chat)
    res = client.run_chapter(items, image_loader=lambda _pi: img)
    assert not res.errors
    assert len(l4_calls) == 4  # chunk 1, chunk 2 (3 msgs), chunk 3 overflow (5 msgs), chunk 3 fallback (1 msg)
    assert len(l4_calls[0]) == 1
    assert "<rulebook>" in l4_calls[0][0]["content"]
    # Chunk 2 carries exact [user1, assistant1] prefix for KV-cache hit
    assert len(l4_calls[1]) == 3
    assert l4_calls[1][0] == l4_calls[0][0]
    assert l4_calls[1][1]["role"] == "assistant"
    # Chunk 3 retried single-turn cleanly with learned setting in chapter_updates
    assert len(l4_calls[3]) == 1
    assert 'chapter_updates = ' in l4_calls[3][0]["content"]
    assert '"setting": "murim"' in l4_calls[3][0]["content"]
    assert res.prompt_cache["cached_tokens"] == 1500
    assert all(it.vi_text == f"V{it.seq}" for it in items)


def test_extract_cache_counts_supports_anthropic_gemini_and_responses_fields() -> None:
    assert ReaderFirstClient._extract_cache_counts({"input_tokens": 1000, "cache_read_input_tokens": 700}) == (1000, 700)
    assert ReaderFirstClient._extract_cache_counts({"prompt_tokens": 1200, "cached_content_token_count": 900}) == (1200, 900)
    assert ReaderFirstClient._extract_cache_counts({"input_tokens": 800, "input_tokens_details": {"cached_tokens": 500}}) == (800, 500)


def test_reader_first_pass2_rescue_exhaustion_surfaces_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A speech line the model leaves empty in both Pass 2 and the bounded
    rescue must surface as a named error (finish blocker), not a silently
    blank bubble."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 130, "y1": 10, "x2": 220, "y2": 80}, sig="s2", char_budget=30),
    ]

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "Hello!", "kind": "speech", "spk": "Fern", "to": "Frieren"},
                    {"id": 2, "src": "Let's go.", "kind": "speech", "spk": "Frieren", "to": "Fern"},
                ]},
                "{}", {"prompt_tokens": 100, "completion_tokens": 50}, 0.001,
            )
        # Pass 2 and rescue both leave seq=2 empty.
        return (
            {"setting": "Quiet forest", "translations": [{"id": 1, "vi": "Xin chào!"}, {"id": 2, "vi": "  "}]},
            "{}", {"prompt_tokens": 80, "completion_tokens": 40}, 0.0005,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert items[0].vi_text == "Xin chào!"
    assert items[1].vi_text == ""
    assert any("untranslated after rescue" in e and "2" in e for e in res.errors), res.errors
    assert res.stage_stats["reader_first"]["pass2_missing_after_rescue"] == 1


def test_parse_translations_accepts_rulebook_schema_variants() -> None:
    assert _parse_translations(
        {"translations": [{"id": "#2", "translated_text": "Đi thôi."}]}
    ) == {2: "Đi thôi."}
    assert _parse_translations(
        {"lines": [{"id": "3", "text": "Xin chào"}]}
    ) == {3: "Xin chào"}
    assert _parse_translations(
        {"items": [{"id": 4, "vi": "Ừ"}]}
    ) == {4: "Ừ"}
    # Placeholders render blank downstream; the parser must drop them so
    # the line reaches the rescue instead of being stored as translated.
    assert _parse_translations(
        {"translations": [{"id": 1, "text": "<translation>"}, {"id": 2, "text": "Chào"}]}
    ) == {2: "Chào"}


def test_reader_first_split_keeps_successful_half(monkeypatch: pytest.MonkeyPatch) -> None:
    """OutputTruncated split: a successful half's paid output must not be
    discarded when the other half fails."""
    from app.translation.waterfall_session import OutputTruncated

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 130, "y1": 10, "x2": 220, "y2": 80}, sig="s2", char_budget=30),
    ]
    pass2_calls = {"n": 0}

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "Hello!", "kind": "speech", "spk": "Fern", "to": "Frieren"},
                    {"id": 2, "src": "Let's go.", "kind": "speech", "spk": "Frieren", "to": "Fern"},
                ]},
                "{}", {"prompt_tokens": 100, "completion_tokens": 50}, 0.001,
            )
        pass2_calls["n"] += 1
        prompt = str(messages)
        if pass2_calls["n"] == 1:
            raise OutputTruncated("truncated")
        if "Hello!" in prompt and "Let's go." not in prompt:
            return (
                {"setting": "Quiet forest", "translations": [{"id": 1, "text": "Xin chào!"}]},
                "{}", {"prompt_tokens": 40, "completion_tokens": 20}, 0.0003,
            )
        raise RuntimeError("lane down")

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert items[0].vi_text == "Xin chào!"
    assert items[1].vi_text == ""
    assert any("untranslated after rescue" in e for e in res.errors)


def test_reader_first_punctuation_only_read_is_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass-1 punctuation-only reads enter Pass 2 as speech even when the
    model labels them sfx (waterfall sanitize_l1_item parity)."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30),
    ]

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [{"id": 1, "src": "...", "kind": "sfx", "spk": "?", "to": "?"}]},
                "{}", {"prompt_tokens": 50, "completion_tokens": 20}, 0.0005,
            )
        return (
            {"setting": "Quiet forest", "translations": [{"id": 1, "text": "..."}]},
            "{}", {"prompt_tokens": 40, "completion_tokens": 20}, 0.0003,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert items[0].kind == "speech"
    assert items[0].vi_text == "..."
    assert not res.errors


def test_reader_first_bubble_skip_and_title_join_pass2_unless_watermark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Group 2b: non-watermark text inside a bubble must still reach Pass 2
    even when Pass 1 tags it skip/title, preventing blank cleaned bubbles."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30, verified_balloon=True, container_hint="bubble"),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 130, "y1": 10, "x2": 220, "y2": 80}, sig="s2", char_budget=30, verified_balloon=True, container_hint="bubble"),
    ]

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "BOOM ksshhh", "kind": "skip", "spk": "?", "to": "?"},
                    {"id": 2, "src": "asurascans.com", "kind": "skip", "spk": "?", "to": "?"},
                ]},
                "{}", {"prompt_tokens": 50, "completion_tokens": 20}, 0.0005,
            )
        return (
            {"setting": "Modern", "translations": [{"id": 1, "text": "Đoàng xèo"}]},
            "{}", {"prompt_tokens": 40, "completion_tokens": 20}, 0.0003,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert items[0].vi_text == "Đoàng xèo"
    assert items[1].vi_text == ""
    assert not res.errors


def test_reader_first_bg_ocr_crosscheck_and_series_title_genre(monkeypatch: pytest.MonkeyPatch) -> None:
    """Group 3: background OCR populates ocr_text, attaches mismatched `ocr` to
    Pass 2 script items, and series_title reaches the webtoon genre classifier."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 180, "y2": 80}, sig="s1", char_budget=80, verified_balloon=True, container_hint="bubble"),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 10, "y1": 100, "x2": 180, "y2": 170}, sig="s2", char_budget=40, verified_balloon=True, container_hint="bubble"),
    ]
    seen_prompts: dict[str, list[str]] = {"scan": [], "l4": []}

    def fake_ocr(it: WaterfallItem) -> str:
        return "HAS IT BEEN AROUND SIX YEARS?" if it.seq == 1 else "WHO ARE YOU?"

    def fake_call_chat_json(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "HAS IT BEEN SEVEN YEARS?", "kind": "speech", "spk": "Lady", "to": "Hajin"},
                    {"id": 2, "src": "Who are you?", "kind": "speech", "spk": "Villain", "to": "Hero"},
                ]},
                "{}", {"prompt_tokens": 50, "completion_tokens": 20}, 0.0005,
            )
        if tag == "scan":
            seen_prompts["scan"].append(str(messages))
            return {"genre": "murim"}, "{}", {"prompt_tokens": 20, "completion_tokens": 10}, 0.0001
        seen_prompts["l4"].append(str(messages))
        return (
            {"setting": "murim", "translations": [{"id": 1, "text": "Đã sáu năm rồi nhỉ?"}, {"id": 2, "text": "Ngươi là ai?"}]},
            "{}", {"prompt_tokens": 60, "completion_tokens": 30}, 0.0004,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(
        items,
        image_loader=lambda _pi: img,
        comic_format="manhwa",
        series_title="Chronicles of the Demon Faction",
        ocr_fn=fake_ocr,
    )

    assert not res.errors
    assert items[0].ocr_text == "HAS IT BEEN AROUND SIX YEARS?"
    assert seen_prompts["scan"] and "Chronicles of the Demon Faction" in seen_prompts["scan"][0]
    assert seen_prompts["l4"]
    # Mismatched seq=1 gets "ocr" cross-check; matching seq=2 omits redundant "ocr".
    assert '"ocr": "HAS IT BEEN AROUND SIX YEARS?"' in seen_prompts["l4"][0]
    assert '"ocr": "WHO ARE YOU?"' not in seen_prompts["l4"][0]
    assert "MENU — MURIM" in seen_prompts["l4"][0]


def test_reader_first_chunk2_receives_locked_chapter_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Group 3: chunk 2+ receives incremental Locked chapter_updates from chunk 1
    without mutating prior history turns (preserves KV-cache prefix)."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=2)
    total = PASS2_CHUNK_SIZE + 2
    items = [
        WaterfallItem(seq=i, page_index=0, obj_id=f"p0_b{i}", region={"x1": 10, "y1": i * 2, "x2": 140, "y2": i * 2 + 20}, sig=f"s{i}", char_budget=40)
        for i in range(1, total + 1)
    ]
    l4_calls: list[list[dict]] = []

    def fake_call_chat_json(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            return (
                {"items": [{"id": it.seq, "src": f"Chun Hajin line {it.seq}", "kind": "speech", "spk": "A", "to": "B"} for it in items]},
                "{}", {"prompt_tokens": 50, "completion_tokens": 20}, 0.0005,
            )
        l4_calls.append([dict(m) for m in messages])
        if len(l4_calls) == 1:
            return (
                {
                    "setting": "murim",
                    "characters": {"Chun Hajin": "male assassin"},
                    "glossary": {"Chun Hajin": "Xuân Hạ Tín"},
                    "translations": [{"id": i, "text": f"Dòng {i}"} for i in range(1, PASS2_CHUNK_SIZE + 1)],
                },
                json.dumps({"setting": "murim", "glossary": {"Chun Hajin": "Xuân Hạ Tín"}, "translations": [{"id": i, "text": f"Dòng {i}"} for i in range(1, PASS2_CHUNK_SIZE + 1)]}, ensure_ascii=False),
                {"prompt_tokens": 60, "completion_tokens": 30},
                0.0004,
            )
        return (
            {"setting": "murim", "translations": [{"id": i, "text": f"Dòng {i}"} for i in range(PASS2_CHUNK_SIZE + 1, total + 1)]},
            "{}", {"prompt_tokens": 40, "completion_tokens": 20}, 0.0003,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manhwa", genre="murim")

    assert not res.errors
    assert len(l4_calls) == 2
    chunk2_last_user = str(l4_calls[1][-1]["content"])
    assert "Locked chapter_updates" in chunk2_last_user
    assert "Xuân Hạ Tín" in chunk2_last_user
    # Prior turns from chunk 1 stay byte-identical in chunk 2 messages prefix.
    assert l4_calls[1][:len(l4_calls[0])] == l4_calls[0]


def test_pass2_unrepaired_leak_is_dropped_for_rescue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mieruko-chan ch2 id 81: CJK word survived the repair call too and
    the leaking original rendered as-is. Unrepaired bad ids must be
    dropped so the missing-translation rescue retries them."""
    provider = resolve_provider("fpt")
    client = ReaderFirstClient(provider, "Qwen4-35B-A3B", "k", target_lang="vi", workers=1)
    leak = {"translations": [{"id": 81, "text": "Rồi lúc họ放松 quay lại, sẽ có quái vật ngay sau lưng họ."}]}
    replies = [dict(leak), dict(leak)]
    monkeypatch.setattr(client, "_call_chat_json",
                        lambda messages, **kw: (replies.pop(0), "{}", {}, None))
    chunk = [{"id": 81, "kind": "speech",
              "src": "THEN WHEN THEY RELAX AND TURN AROUND, THERE'S A MONSTER RIGHT BEHIND THEM."}]
    out, _ = client._translate_script_chunk(
        chunk, story_notes="", existing_setting=None,
        known_characters={}, known_address={}, known_glossary={})
    assert 81 not in _parse_translations(out)
