from __future__ import annotations

import copy
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from app import api_proxy
from app.ai_providers import PROVIDERS, resolve_provider
from app.translation.lane_routing import LaneRoute, LaneRouter
from app.translation.reader_first import (
    PASS2_CHUNK_SIZE,
    ReaderFirstClient,
)
from app.translation.waterfall_session import WaterfallItem


def _provider():
    return resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")


def _items(count: int, per_page: int = 1) -> list[WaterfallItem]:
    return [
        WaterfallItem(
            seq=i + 1,
            page_index=i // per_page,
            obj_id=f"p{i // per_page}_b{i % per_page}",
            region={"x1": 10, "y1": 10, "x2": 80, "y2": 50},
            sig=f"s{i}",
            char_budget=30,
        )
        for i in range(count)
    ]


def _rows(ids, prefix: str = "S") -> dict:
    return {
        "items": [
            {"id": i, "src": f"{prefix}{i}", "kind": "speech", "spk": "A", "to": "B"}
            for i in ids
        ]
    }


def _count_images(messages) -> int:
    content = messages[-1].get("content")
    if not isinstance(content, list):
        return 0
    return sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")


def _expected_ids(messages) -> list[int]:
    content = messages[-1].get("content")
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = next((str(p.get("text") or "") for p in content if p.get("type") == "text"), "")
    m = re.search(r"Expected box IDs[^:]*:\s*(\[.*?\])", text)
    return [int(x) for x in json.loads(m.group(1))] if m else []


def _script_ids_from_l4(messages) -> list[int]:
    text = messages[-1]["content"]
    m = re.search(r"script = (\[.*\])", text, re.S)
    return [int(row["id"]) for row in json.loads(m.group(1))] if m else []


def _img() -> np.ndarray:
    return np.full((120, 120, 3), 240, dtype=np.uint8)


def test_f1_pass2_session_seed_is_translation_prompt_not_reading_prompt(monkeypatch):
    client = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1
    )
    assert client.session_mode is True
    items = _items(6, per_page=1)
    l4_calls: list[list[dict]] = []

    def fake(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (_rows(_expected_ids(messages)), json.dumps(_rows(_expected_ids(messages))), {}, 0.0)
        l4_calls.append(messages)
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    res = client.run_chapter(items, image_loader=lambda _pi: _img(), comic_format="manga")
    assert not res.errors
    assert l4_calls, "Pass 2 was not called"
    first_system = next((m for m in l4_calls[0] if m.get("role") == "system"), None)
    assert first_system is not None
    assert "Act as a comic reader" not in first_system["content"]
    assert '{"items"' not in first_system["content"]
    assert "translator" in first_system["content"].lower()


def test_f2_session_pass1_prompt_describes_separate_pages_not_4_page_sheet():
    manga_z = ReaderFirstClient(
        _provider(), "m", "k", reading_order="rtl_ttb", sheet_layout="z",
        session_mode=True,
    )
    session_prompt = manga_z._build_pass1_system_prompt(session=True)
    stateless_prompt = manga_z._build_pass1_system_prompt(session=False)
    assert "4 manga pages" not in session_prompt
    assert "sheet holds" not in session_prompt.lower()
    assert "top-left page first" not in session_prompt
    assert "separate" in session_prompt.lower()
    assert "This sheet holds 4 manga pages" in stateless_prompt

    webtoon = ReaderFirstClient(
        _provider(), "m", "k", reading_order="ltr_ttb", sheet_layout="z",
        session_mode=True,
    )
    webtoon_prompt = webtoon._build_pass1_system_prompt(session=True)
    assert "sheet holds" not in webtoon_prompt.lower()
    assert "separate" in webtoon_prompt.lower()


def _session_checkpoint(monkeypatch, total: int = 6):
    saved: list[dict] = []
    client = ReaderFirstClient(
        _provider(), "vision-model", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )
    assert client.session_mode is True

    def fake_old(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            payload = _rows(_expected_ids(messages), prefix="OLD")
            return (payload, json.dumps(payload), {}, 0.0)
        raise KeyboardInterrupt("death in Pass 2")

    monkeypatch.setattr(client, "_call_chat_json", fake_old)
    with pytest.raises(KeyboardInterrupt):
        client.run_chapter(_items(total, per_page=1), image_loader=lambda _pi: _img())
    ckpt = saved[-1]
    assert ckpt["pass1_done"] is True
    assert len(ckpt["pass1_session_turns"]) == 2
    return ckpt


def test_f3_vision_lane_change_same_content_keeps_pass1(monkeypatch):
    # Semantics changed 2026-12-30 (Grand Duke replay): identical content
    # + vision-lane swap keeps Pass1 rows/turns, no image re-read.  Mid-job
    # fallback already mixes models per row; wiping here replayed chapters.
    ckpt = _session_checkpoint(monkeypatch, total=6)
    l1_calls: list[list[dict]] = []
    saved: list[dict] = []
    client = ReaderFirstClient(
        _provider(), "vision-model-2", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )

    def fake_new(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            l1_calls.append(messages)
            payload = _rows(_expected_ids(messages), prefix="NEW")
            return (payload, json.dumps(payload), {}, 0.0)
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake_new)
    res = client.run_chapter(
        _items(6, per_page=1), image_loader=lambda _pi: _img(), checkpoint_state=ckpt,
    )
    assert not res.errors
    assert l1_calls == []  # Pass 1 fully resumed, zero re-reads
    assert saved
    turns = saved[-1]["pass1_session_turns"]
    assert len(turns) == 2
    assert all("OLD" in json.dumps(t) for t in turns)


def test_f11_partial_turn_resume_replaces_stale_transcript(monkeypatch):
    saved: list[dict] = []
    c1 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )
    l1_count = {"n": 0}

    def fake1(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            l1_count["n"] += 1
            if l1_count["n"] == 1:
                partial = {"items": [{"id": 1, "src": "PARTIAL", "kind": "speech", "spk": "A", "to": "B"}]}
                return (partial, json.dumps(partial), {}, 0.0)
            raise KeyboardInterrupt("death before turn 2 completes")
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(c1, "_call_chat_json", fake1)
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(_items(6, per_page=1), image_loader=lambda _pi: _img())
    ckpt = saved[-1]
    assert len(ckpt["pass1_session_turns"]) == 1
    assert set(ckpt["pass1_by_seq"].keys()) == {"1"}

    l1_calls: list[list[dict]] = []
    saved2: list[dict] = []
    c2 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        checkpoint_save_cb=lambda st: saved2.append(copy.deepcopy(st)),
    )

    def fake2(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            l1_calls.append(messages)
            payload = _rows(_expected_ids(messages), prefix="NEW")
            return (payload, json.dumps(payload), {}, 0.0)
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", fake2)
    res = c2.run_chapter(
        _items(6, per_page=1), image_loader=lambda _pi: _img(), checkpoint_state=ckpt,
    )
    assert not res.errors
    assert len(l1_calls) == 2
    assert "PARTIAL" not in json.dumps(l1_calls[0])
    turns = saved2[-1]["pass1_session_turns"]
    assert len(turns) == 2
    assert len({t["user"] for t in turns}) == 2
    assert all("PARTIAL" not in json.dumps(t) for t in turns)


def test_f4_session_turn_splits_on_image_cap(monkeypatch):
    client = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
    )
    image_counts: list[int] = []
    saved: list[dict] = []

    def fake(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            count = _count_images(messages)
            image_counts.append(count)
            if count > 2:
                raise api_proxy.ImageLimitExceeded(2, count, "at most 2 images per request")
            ids = _expected_ids(messages)
            payload = _rows(ids)
            return (payload, json.dumps(payload), {}, 0.0)
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    client.checkpoint_save_cb = lambda st: saved.append(copy.deepcopy(st))
    monkeypatch.setattr(client, "_call_chat_json", fake)
    res = client.run_chapter(_items(6, per_page=1), image_loader=lambda _pi: _img(), comic_format="manga")
    assert not res.errors
    assert image_counts[0] == 3
    assert image_counts[1:] and max(image_counts[1:]) <= 2
    assert all(it.vi_text == f"V{it.seq}" for it in res.items)
    assert len(saved[-1]["pass1_session_turns"]) == 2


def test_f5_session_mode_change_invalidates_checkpoint(monkeypatch):
    saved: list[dict] = []
    c1 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=False, checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )

    def fake1(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (_rows([1, 2, 3, 4]), "{}", {}, 0.0)
        raise KeyboardInterrupt("death in Pass 2")

    monkeypatch.setattr(c1, "_call_chat_json", fake1)
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(_items(4, per_page=1), image_loader=lambda _pi: _img())
    ckpt = saved[-1]
    assert ckpt["pass1_done"] is True

    l1_calls = 0
    c2 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=True,
    )

    def fake2(messages, **kwargs):
        nonlocal l1_calls
        if kwargs.get("stage_tag") == "l1_read":
            l1_calls += 1
            payload = _rows(_expected_ids(messages))
            return (payload, json.dumps(payload), {}, 0.0)
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", fake2)
    res = c2.run_chapter(_items(4, per_page=1), image_loader=lambda _pi: _img(), checkpoint_state=ckpt)
    assert not res.errors
    assert l1_calls >= 1


def test_f5_prompt_change_invalidates_checkpoint(monkeypatch):
    saved: list[dict] = []
    c1 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=True, checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )

    def fake1(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            payload = _rows(_expected_ids(messages))
            return (payload, json.dumps(payload), {}, 0.0)
        raise KeyboardInterrupt("death in Pass 2")

    monkeypatch.setattr(c1, "_call_chat_json", fake1)
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(_items(3, per_page=1), image_loader=lambda _pi: _img())
    ckpt = saved[-1]

    l1_calls = 0
    c2 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=True,
    )
    orig_prompt = c2._build_pass1_system_prompt
    c2._build_pass1_system_prompt = lambda *, session=False: orig_prompt(session=session) + "\nEXTRA_PROMPT_CHANGE"

    def fake2(messages, **kwargs):
        nonlocal l1_calls
        if kwargs.get("stage_tag") == "l1_read":
            l1_calls += 1
            payload = _rows(_expected_ids(messages))
            return (payload, json.dumps(payload), {}, 0.0)
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", fake2)
    res = c2.run_chapter(_items(3, per_page=1), image_loader=lambda _pi: _img(), checkpoint_state=ckpt)
    assert not res.errors
    assert l1_calls >= 1


def test_f5_reader_first_fingerprint_rulebook_omits_ingest_rules(monkeypatch):
    import app.translation.prompts as prompts_mod
    import app.translation.reader_first as rf_mod

    calls: list[bool] = []
    real = prompts_mod.shared_rulebook

    def spy(*args, **kwargs):
        calls.append(bool(kwargs.get("include_ingest_rules", True)))
        return real(*args, **kwargs)

    monkeypatch.setattr(prompts_mod, "shared_rulebook", spy)
    monkeypatch.setattr(rf_mod, "shared_rulebook", spy)
    client = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=False,
    )

    def fake(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (_rows([1]), "{}", {}, 0.0)
        return ({"translations": [{"id": 1, "text": "V1"}]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    res = client.run_chapter(_items(1, per_page=1), image_loader=lambda _pi: _img())
    assert not res.errors
    assert calls and all(v is False for v in calls), calls


def test_f6_webtoon_saved_genre_restored_on_pass2_resume(monkeypatch):
    total = PASS2_CHUNK_SIZE + 2
    items = _items(total, per_page=4)
    saved: list[dict] = []
    c1 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=False, checkpoint_save_cb=lambda st: saved.append(copy.deepcopy(st)),
    )
    l4_calls = {"n": 0}

    def fake1(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            payload = _rows([it.seq for it in items])
            return (payload, json.dumps(payload), {}, 0.0)
        if tag == "scan":
            return ({"genre": "sports-game"}, "{}", {}, 0.0)
        l4_calls["n"] += 1
        if l4_calls["n"] == 1:
            ids = _script_ids_from_l4(messages)
            return (
                {"setting": "modern", "translations": [{"id": i, "text": f"V{i}"} for i in ids]},
                "{}", {}, 0.0,
            )
        raise KeyboardInterrupt("death before chunk 2")

    monkeypatch.setattr(c1, "_call_chat_json", fake1)
    with pytest.raises(KeyboardInterrupt):
        c1.run_chapter(items, image_loader=lambda _pi: _img(), comic_format="manhwa")
    ckpt = saved[-1]
    assert ckpt["pass2_setting"] == "modern"
    assert ckpt["pass2_genre"] == "sports-game"

    prompts_seen: list[str] = []
    c2 = ReaderFirstClient(
        _provider(), "meta/muse-ember", "test-key", target_lang="vi", workers=1,
        session_mode=False,
    )

    def fake2(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "scan":
            raise AssertionError("saved genre should be restored without reclassification")
        if tag == "l1_read":
            payload = _rows([it.seq for it in items])
            return (payload, json.dumps(payload), {}, 0.0)
        prompts_seen.append("\n".join(str(m.get("content") or "") for m in messages))
        ids = _script_ids_from_l4(messages)
        return ({"translations": [{"id": i, "text": f"V{i}"} for i in ids]}, "{}", {}, 0.0)

    monkeypatch.setattr(c2, "_call_chat_json", fake2)
    res = c2.run_chapter(
        items, image_loader=lambda _pi: _img(), comic_format="manhwa",
        checkpoint_state=ckpt,
    )
    assert not res.errors
    assert prompts_seen
    assert "GENRE MENU (sports-game)" in prompts_seen[0]
    assert "GENRE MENU (modern-action)" not in prompts_seen[0]


def test_f7_gemini_format_classifier_uses_interactions_api(tmp_path, monkeypatch):
    import app.ai_mode.format_classifier as fmt
    from app.visual_qc.gemini_interactions import GEMINI_INTERACTIONS_URL

    paths = _tiny_images(tmp_path, 4)
    provider = PROVIDERS["gemini"]
    captured: dict = {}

    def fake_proxy_post(**kwargs):
        captured.update(kwargs)
        resp = SimpleNamespace(
            status_code=200,
            headers={},
            text="",
            json=lambda: {
                "steps": [
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": '{"format": "manga"}'}],
                    }
                ]
            },
            close=lambda: None,
        )
        return resp, kwargs.get("payload"), {}

    monkeypatch.setattr(
        fmt, "api_proxy",
        SimpleNamespace(proxy_post=fake_proxy_post, is_success_response=api_proxy.is_success_response),
    )
    assert fmt.classify_comic_format_with_vision(paths, provider, "gemini-3.7-flash", "k-gem") == "manga"
    assert captured["url"] == GEMINI_INTERACTIONS_URL
    assert captured["is_gemini"] is True
    assert captured["headers"]["Api-Revision"] == "2026-05-20"
    assert captured["headers"]["x-goog-api-key"] == "k-gem"
    payload = captured["payload"]
    assert payload["model"] == "gemini-3.7-flash"
    assert payload["store"] is False
    assert payload["input"][0]["type"] == "text"
    assert payload["input"][1]["type"] == "image"
    assert payload["input"][1]["mime_type"] == "image/jpeg"
    assert payload["response_format"]["mime_type"] == "application/json"


def test_f8_format_classifier_routes_through_proxy_post(tmp_path, monkeypatch):
    import app.ai_mode.format_classifier as fmt

    paths = _tiny_images(tmp_path, 4)
    provider = resolve_provider(
        "custom-gw", label="Custom", protocol="openai", api_base="https://gateway.example/v1"
    )
    captured: dict = {}

    def fake_proxy_post(**kwargs):
        captured.update(kwargs)
        resp = SimpleNamespace(
            status_code=200,
            headers={},
            text="",
            json=lambda: {"choices": [{"message": {"content": '{"format": "manhwa"}'}}]},
            close=lambda: None,
        )
        return resp, kwargs.get("payload"), {}

    monkeypatch.setattr(
        fmt, "api_proxy",
        SimpleNamespace(proxy_post=fake_proxy_post, is_success_response=api_proxy.is_success_response),
    )
    assert fmt.classify_comic_format_with_vision(paths, provider, "gpt-x", "k") == "manhwa"
    assert captured["url"] == provider.chat_url
    assert captured["provider"] is provider
    assert captured["allow_local"] is False
    assert captured.get("raise_on_image_split") is False
    assert captured.get("allow_image_strip") is False


def _tiny_images(tmp_path, count):
    from PIL import Image

    out = []
    for i in range(count):
        p = tmp_path / f"{i:03d}.png"
        Image.new("RGB", (60, 80), (40 + i * 10, 90, 140)).save(p)
        out.append(p)
    return out
