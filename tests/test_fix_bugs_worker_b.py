"""Worker B root fixes: bug3/4/5/6/12, S2, L3, L6."""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest

from app import api_proxy
from app.ai_providers import resolve_provider
from app.translation.prompts import compact_translation_menu
from app.translation.reader_first import RESCUE_STRIP_MAX_H, ReaderFirstClient
from app.translation.translation_cache import translation_cache_key
from app.translation.waterfall_session import WaterfallItem


def _client(**kw):
    provider = resolve_provider("minirouter", protocol="openai",
                                api_base="https://api.minirouter.sh/v1")
    return ReaderFirstClient(provider, "meta/muse-ember", "test-key",
                             target_lang="vi", workers=1, session_mode=False, **kw)


def _chunk(ids=(1,)):
    return [{"id": i, "src": f"Hello {i}", "kind": "speech", "spk": "A",
             "to": "B", "max_chars": 40} for i in ids]


def _translate(client, history=None, **kw):
    return client._translate_script_chunk(
        _chunk(), story_notes="", existing_setting="murim",
        known_characters={}, known_address={}, known_glossary={},
        history=history, genre="murim", comic_format="manhwa", **kw)


# bug3: genre menu reaches Pass 2 + prompt version bumped / genre-sensitive
def test_bug3_compact_menu_carries_genre_menu():
    murim = compact_translation_menu("vi", genre="murim", comic_format="manhwa")
    assert "GENRE MENU (murim)" in murim and "[MU2]" in murim
    assert "TICK:" not in murim  # no tick-output spec (weak-model nesting)
    manga = compact_translation_menu("vi", genre="murim", comic_format="manga")
    assert "GENRE MENU (manga)" in manga
    assert "GENRE MENU" not in compact_translation_menu("en", "English", genre="murim")


def test_bug3_prompt_version_v4_and_genre_sensitive():
    client = _client()
    v_murim = client._pass2_prompt_version("murim", "manhwa")
    assert v_murim.startswith("rf-pass2-v4:")
    assert v_murim != client._pass2_prompt_version("hunter-gate", "manhwa")
    assert v_murim != client._pass2_prompt_version("murim", "manga")


def test_bug3_pass2_prompt_contains_genre_menu(monkeypatch):
    client = _client()
    seen = {}

    def fake(messages, **kw):
        seen["prompt"] = messages[-1]["content"]
        return ({"translations": [{"id": 1, "text": "Xin chào"}]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    _translate(client)
    assert "GENRE MENU (murim)" in seen["prompt"]


# bug4 + L3 usage: clean history, no append on empty, usage accumulates
def test_bug4_history_clean_and_usage_accumulates(monkeypatch):
    client = _client()
    calls = {"n": 0}

    def fake(messages, **kw):
        calls["n"] += 1
        if calls["n"] == 1:  # echo / no translations -> retry
            return ({"menu": [{"id": "C1", "done": True}]},
                    'echo script [code 1]', {"prompt_tokens": 100}, 0.0)
        return ({"translations": [{"id": 1, "text": "Xin chào"}],
                 "glossary": {"hello": "xin chào"}},
                'raw junk [code 1]', {"prompt_tokens": 50}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    history: list = []
    out, usages = _translate(client, history=history)
    assert out["translations"] == [{"id": 1, "text": "Xin chào"}]
    assert usages[0]["prompt_tokens"] == 150  # L3 accumulate, not overwrite
    assert len(history) == 2
    assistant = json.loads(history[1]["content"])
    assert assistant["translations"][0]["text"] == "Xin chào"
    assert "[code 1]" not in history[1]["content"]
    assert "menu" not in assistant


def test_bug4_empty_result_appends_nothing(monkeypatch):
    client = _client()
    monkeypatch.setattr(client, "_call_chat_json",
                        lambda m, **kw: ({}, "nope", {"prompt_tokens": 5}, 0.0))
    history: list = []
    out, _ = _translate(client, history=history)
    assert out["translations"] == []
    assert history == []


# L3 overflow retains system
def test_l3_overflow_retains_system(monkeypatch):
    from app.translation.token_budget import ContextOverflow

    client = _client()
    history = [{"role": "system", "content": "SYS"},
               {"role": "user", "content": "old"},
               {"role": "assistant", "content": "old"}]
    seen = {}

    def fake(messages, **kw):
        seen.setdefault("calls", []).append(list(messages))
        if len(seen["calls"]) == 1:
            raise ContextOverflow("too long", usage={}, cost=0.0)
        return ({"translations": [{"id": 1, "text": "Xin chào"}]}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    out, _ = client._translate_chunk_resilient(
        _chunk(), history=history, story_notes="", existing_setting="murim",
        known_characters={}, known_address={}, known_glossary={},
        genre="murim", comic_format="manhwa")
    assert out["translations"]
    assert history[0] == {"role": "system", "content": "SYS"}
    assert all(m["content"] != "old" for m in history)


def test_l3_compact_retains_system():
    payload = {"messages": [
        {"role": "system", "content": "S" * 5000},
        {"role": "developer", "content": "D" * 5000},
        {"role": "user", "content": "U" * 5000},
    ]}
    out, changed = api_proxy.compact_payload_context(payload)
    assert changed
    assert out["messages"][0]["content"] == "S" * 5000
    assert out["messages"][1]["content"] == "D" * 5000
    assert len(out["messages"][2]["content"]) < 5000


# bug6 rescue strip height cap
def test_bug6_rescue_strip_height_capped(monkeypatch):
    client = _client()
    img = np.full((12000, 400, 3), 240, dtype=np.uint8)
    items = [WaterfallItem(seq=i + 1, page_index=0, obj_id=f"p0_b{i}",
                           region={"x1": 10, "y1": i * 2800, "x2": 200,
                                   "y2": i * 2800 + 2600},
                           sig=f"s{i}", char_budget=30) for i in range(4)]
    heights = []

    def fake(messages, **kw):
        url = messages[1]["content"][1]["image_url"]["url"]
        raw = base64.b64decode(url.split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        heights.append(decoded.shape[0])
        return ({"items": [{"id": it.seq, "src": "x", "kind": "speech",
                            "spk": "?", "to": "?"} for it in items]},
                "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    out, _, _ = client._rescue_missed_items(items, lambda _pi: img)
    assert heights and all(h <= RESCUE_STRIP_MAX_H for h in heights)
    assert len(heights) > 1  # split into capped strips, not one tall strip
    assert out


# S2 shrink narrow-tall + dimension parse
def _b64_img(h, w):
    img = np.random.default_rng(1).integers(0, 255, (h, w, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


def _dims(b64):
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8),
                       cv2.IMREAD_UNCHANGED)
    return img.shape[:2]


def test_s2_shrink_narrow_tall():
    shrunk = api_proxy._shrink_b64_image_with_mime(_b64_img(8000, 200), 2048, 90)
    assert shrunk is not None
    h, w = _dims(shrunk[0])
    assert h <= 2048 and w >= 1


def test_s2_dimension_parse_ignores_actual_size():
    caps = api_proxy.parse_dimension_caps("image is 4000px, maximum is 2048px")
    assert caps["max_side"] == 2048
    caps = api_proxy.parse_dimension_caps("dimensions exceed 1024x768")
    assert (caps["max_w"], caps["max_h"]) == (1024, 768)
    caps = api_proxy.parse_dimension_caps("max width 800, height limit 600")
    assert (caps["max_w"], caps["max_h"]) == (800, 600)
    caps = api_proxy.parse_dimension_caps("payload exceeds 2 MB limit")
    assert caps["max_bytes"] == 2 * 1024 * 1024


def test_s2_downsize_honours_height_cap():
    payload = {"messages": [{"role": "user", "content": [
        {"type": "image_url",
         "image_url": {"url": f"data:image/png;base64,{_b64_img(3000, 300)}"}}]}]}
    out, changed = api_proxy.downsize_payload_images(
        payload, attempt=1, detail="maximum height 1000px")
    assert changed
    url = out["messages"][0]["content"][0]["image_url"]["url"]
    h, _w = _dims(url.split(",", 1)[1])
    assert h <= 1000


# bug5 413 rung walk + split
class _Resp:
    def __init__(self, status, text=""):
        self.status_code = status
        self.text = text
        self.headers = {}

    def json(self):
        return {}

    def close(self):
        pass


def _img_payload(n=3, h=3000, w=2000):
    return {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url",
         "image_url": {"url": f"data:image/png;base64,{_b64_img(h, w)}"}}
        for _ in range(n)]}]}


def test_bug5_413_walks_rungs_then_splits(monkeypatch):
    monkeypatch.setattr(api_proxy, "validate_url", lambda u: u)
    sides = []

    def fake_post(url, **kw):
        sides.append(max(
            max(_dims(part["image_url"]["url"].split(",", 1)[1]))
            for part in kw["json"]["messages"][0]["content"]))
        return _Resp(413, "payload too large")

    with pytest.raises(api_proxy.ImageLimitExceeded):
        api_proxy.proxy_post(url="https://gw.example/v1/chat/completions",
                             headers={}, payload=_img_payload(3),
                             post_fn=fake_post, raise_on_image_split=True)
    # initial + rung1 (2048) + rung2 (1536), then split raise
    assert sides[:3] == [3000, 2048, 1536]


def test_bug5_413_no_shrink_possible_splits_without_flag(monkeypatch):
    monkeypatch.setattr(api_proxy, "validate_url", lambda u: u)
    calls = {"n": 0}

    def fake_post(url, **kw):
        calls["n"] += 1
        return _Resp(413, "payload too large")

    # tiny images: shrink changes nothing -> split instead of bare 413
    with pytest.raises(api_proxy.ImageLimitExceeded):
        api_proxy.proxy_post(url="https://gw.example/v1/chat/completions",
                             headers={}, payload=_img_payload(2, h=40, w=40),
                             post_fn=fake_post, raise_on_image_split=False)
    assert calls["n"] <= 3


# bug12 cache key source_lang/menu hash + re-store after glossary enforce
def test_bug12_cache_key_source_lang_and_menu_hash():
    base = dict(target_lang="vi", source_text="Hello", kind="speech", spk="A",
                to="B", context_digest="d", max_chars=40,
                prompt_version="rf-pass2-v4:x", model="m")
    k1 = translation_cache_key(**base, source_lang="en", menu_hash="aaa")
    assert k1 != translation_cache_key(**base, source_lang="ja", menu_hash="aaa")
    assert k1 != translation_cache_key(**base, source_lang="en", menu_hash="bbb")
    assert k1 == translation_cache_key(**base, source_lang="EN", menu_hash="aaa")


def test_bug12_restores_after_glossary_enforce(monkeypatch):
    client = _client()
    stored = []

    class FakeCache:
        def get(self, key):
            return None

        def put(self, key, text, route=None):
            stored.append(text)
            return True

        def get_chunk_context(self, key):
            return None

        def put_chunk_context(self, key, updates):
            return True

    monkeypatch.setattr("app.translation.reader_first.get_translation_cache",
                        lambda: FakeCache())
    img = np.full((200, 300, 3), 240, dtype=np.uint8)
    items = [WaterfallItem(seq=1, page_index=0, obj_id="p0_b0",
                           region={"x1": 10, "y1": 10, "x2": 150, "y2": 80},
                           sig="s1", char_budget=60)]

    def fake(messages, **kw):
        if kw.get("stage_tag") == "l1_read":
            return ({"items": [{"id": 1, "src": "Shaolin is strong",
                                "kind": "speech", "spk": "A", "to": "B"}]},
                    "{}", {}, 0.0)
        return ({"translations": [{"id": 1, "text": "THIÊU LÂM rất mạnh"}],
                 "glossary": {"Shaolin": "Thiếu Lâm"}}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    res = client.run_chapter(items, image_loader=lambda _pi: img,
                             comic_format="manhwa", genre="murim")
    assert not res.errors
    assert items[0].vi_text == "THIẾU LÂM rất mạnh"
    # last store is the enforced spelling, not the pre-enforce one
    assert stored and stored[-1] == "THIẾU LÂM rất mạnh"


# L6 pass15 fail-loud
def test_l6_pass15_fail_loud():
    from app.translation.pass15_save import Pass15ParseError, parse_save

    assert parse_save('{"save": [1, 3]}', 5) == [1, 3]
    assert parse_save('{"save": []}', 3) == []
    with pytest.raises(Pass15ParseError):
        parse_save("no json here", 3)
    with pytest.raises(Pass15ParseError):
        parse_save("", 2)
    with pytest.raises(Pass15ParseError):
        parse_save('{"save": [9]}', 5)
    with pytest.raises(Pass15ParseError):
        parse_save('{"save": "all"}', 5)
