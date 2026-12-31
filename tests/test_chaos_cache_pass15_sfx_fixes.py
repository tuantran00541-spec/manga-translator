"""Tests for Chaos 3-slot cache-aware Reader-First, Pass 1.5 live wiring,
and root CTD SFX mask improvements."""
from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.ai_providers import resolve_provider
from app.detector import ctd_mask
from app.detector.boxes import BubbleBox
from app.detector.kiuyha_detector import KiuyhaTextDetector, _is_fragment_letters_mask, _is_severe_sfx_fragment
from app.translation import pass15_save, reader_first as rf
from app.translation.waterfall_session import WaterfallItem


def _items(count: int, per_page: int = 1) -> list[WaterfallItem]:
    return [
        WaterfallItem(
            seq=i + 1,
            page_index=i // per_page,
            obj_id=f"p{i // per_page}_b{i}",
            region={"x1": 10, "y1": 10, "x2": 110, "y2": 80},
            sig=f"s{i + 1}",
            char_budget=30,
        )
        for i in range(count)
    ]


def test_chaos_3slot_pass1_and_pass2_strict_prefix_invariance_on_cached_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """River-style provider (cached_tokens > 0): Slot 0 is frozen and Slot 1 is
    strictly byte-identical append-only across consecutive turns and chunks."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = rf.ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    # 12 small pages -> 4 Pass-1 turns (3 pages/turn); 4 Pass-2 chunks at chunk_size=3.
    monkeypatch.setattr(rf, "PASS2_CHUNK_SIZE", 3)
    items = _items(12, per_page=1)
    img = np.full((120, 120, 3), 240, dtype=np.uint8)

    l1_calls: list[list[dict]] = []
    l4_calls: list[list[dict]] = []

    def fake_chat(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            l1_calls.append(list(messages))
            t = len(l1_calls)
            ids = list(range((t - 1) * 3 + 1, t * 3 + 1))
            payload = {"items": [
                {"id": i, "src": f"LINE {i}", "kind": "speech", "spk": "Hero", "to": "Rival"}
                for i in ids
            ]}
            usage = {"prompt_tokens": 5000, "cached_tokens": 4200 if t > 1 else 0}
            return payload, json.dumps(payload), usage, 0.0
        l4_calls.append(list(messages))
        last_txt = str(messages[-1]["content"])
        if "script = " in last_txt:
            ids_l4 = [r["id"] for r in json.loads(last_txt.split("script = ", 1)[1])]
        else:
            import re as _re
            ids_l4 = [int(m) for m in _re.findall(r"^#(\d+)\s+\[", last_txt.split("script:\n", 1)[1], _re.M)]
        payload = {
            "setting": "murim",
            "translations": [{"id": i, "text": f"Dịch {i}"} for i in ids_l4],
        }
        usage = {"prompt_tokens": 4000, "cached_tokens": 3500 if len(l4_calls) > 1 else 0}
        return payload, json.dumps(payload, ensure_ascii=False), usage, 0.0

    monkeypatch.setattr(client, "_call_chat_json", fake_chat)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manga")
    assert not res.errors
    assert len(l1_calls) == 4
    assert len(l4_calls) == 4

    # Pass 1: Slot 0 frozen, Slot 1 strictly append-only across Turns 2 -> 3 -> 4.
    for call in l1_calls[1:]:
        assert call[0] == l1_calls[0][0]
        assert len(call) == 3
        assert "data:image" not in call[1]["content"]
    assert l1_calls[2][1]["content"].startswith(l1_calls[1][1]["content"])
    assert l1_calls[3][1]["content"].startswith(l1_calls[2][1]["content"])

    # Pass 2: Slot 0 frozen, Slot 1 strictly append-only across Chunks 2 -> 3 -> 4.
    for call in l4_calls[1:]:
        assert call[0] == l4_calls[0][0]
        assert len(call) == 3
    assert l4_calls[2][1]["content"].startswith(l4_calls[1][1]["content"])
    assert l4_calls[3][1]["content"].startswith(l4_calls[2][1]["content"])

    assert res.stage_stats["reader_first"]["pass1_cache_mode"] == "cached"
    assert res.stage_stats["reader_first"]["pass2_cache_mode"] == "cached"


def test_nocache_provider_auto_contracts_history_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Luna-style provider (cached_tokens == 0 across calls): both Pass 1 and
    Pass 2 detect no-cache and contract Slot 1 to a tiny rolling window."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = rf.ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    monkeypatch.setattr(rf, "PASS2_CHUNK_SIZE", 3)
    items = _items(15, per_page=1)  # 5 Pass-1 turns, 5 Pass-2 chunks
    img = np.full((120, 120, 3), 240, dtype=np.uint8)

    l1_calls: list[list[dict]] = []
    l4_calls: list[list[dict]] = []

    def fake_chat(messages, **kwargs):
        tag = kwargs.get("stage_tag")
        if tag == "l1_read":
            l1_calls.append(list(messages))
            t = len(l1_calls)
            ids = list(range((t - 1) * 3 + 1, t * 3 + 1))
            payload = {"items": [
                {"id": i, "src": f"SPEECH TEXT FOR BOX {i} " + ("x" * 120), "kind": "speech", "spk": "LunaHero", "to": "Boss"}
                for i in ids
            ]}
            # Zero cached tokens every turn (Luna behaviour)
            return payload, json.dumps(payload), {"prompt_tokens": 5000, "cached_tokens": 0}, 0.0
        l4_calls.append(list(messages))
        last_txt = str(messages[-1]["content"])
        if "script = " in last_txt:
            ids_l4 = [r["id"] for r in json.loads(last_txt.split("script = ", 1)[1])]
        else:
            import re as _re
            ids_l4 = [int(m) for m in _re.findall(r"^#(\d+)\s+\[", last_txt.split("script:\n", 1)[1], _re.M)]
        payload = {
            "setting": "modern",
            "characters": {"LunaHero": "protagonist"},
            "translations": [{"id": i, "text": f"Bản dịch {i}"} for i in ids_l4],
        }
        return payload, json.dumps(payload, ensure_ascii=False), {"prompt_tokens": 4000, "cached_tokens": 0}, 0.0

    monkeypatch.setattr(client, "_call_chat_json", fake_chat)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manga")
    assert not res.errors
    assert res.stage_stats["reader_first"]["pass1_cache_mode"] == "no_cache"
    assert res.stage_stats["reader_first"]["pass2_cache_mode"] == "no_cache"

    # Turn 5 must only keep NO_CACHE_KEEP_TURNS=1 turn (<turn n="4">), NOT turn 1..3.
    t5_slot1 = l1_calls[4][1]["content"]
    assert '<turn n="4">' in t5_slot1
    assert '<turn n="1">' not in t5_slot1
    assert "LunaHero" in t5_slot1  # cast registry preserved

    # Chunk 5 must only keep NO_CACHE_KEEP_CHUNKS=1 chunk (<chunk n="4">), NOT chunk 1..2.
    c5_slot1 = l4_calls[4][1]["content"]
    assert '<chunk n="4">' in c5_slot1
    assert '<chunk n="1">' not in c5_slot1
    assert "locked_context =" in c5_slot1


def test_pass1_pixel_budget_splits_large_webtoon_pages() -> None:
    """High-res webtoon slices (e.g. 800x4000 = 3.2MP each) pack 1 per turn
    instead of stacking 3 images (9.6MP -> 48k tokens)."""
    items = _items(3, per_page=1)
    pages_map = {it.page_index: [it] for it in items}
    big_slice = np.zeros((4000, 800, 3), dtype=np.uint8)
    groups = rf._pack_pass1_turn_groups(
        [0, 1, 2],
        pages_map,
        {},
        lambda _pi: big_slice,
        max_pages=3,
        max_pixels=3_600_000,
    )
    assert [g[0] for g in groups] == [[0], [1], [2]]

    small_page = np.zeros((120, 120, 3), dtype=np.uint8)
    small_groups = rf._pack_pass1_turn_groups(
        [0, 1, 2],
        pages_map,
        {},
        lambda _pi: small_page,
        max_pages=3,
        max_pixels=3_600_000,
    )
    assert [g[0] for g in small_groups] == [[0, 1, 2]]


def test_pass1_and_pass2_proactive_char_threshold_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Proactive char compaction triggers well before 700k chars on both passes."""
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    client = rf.ReaderFirstClient(provider, "meta/muse-ember", "test-key", target_lang="vi", workers=1)
    monkeypatch.setattr(rf, "PASS2_CHUNK_SIZE", 2)
    monkeypatch.setattr(rf, "PASS1_COMPACT_CHARS", 500)
    monkeypatch.setattr(rf, "PASS2_COMPACT_CHARS", 600)
    monkeypatch.setenv("MANGA_CACHE_MODE", "cached")
    items = _items(12, per_page=1)
    img = np.full((120, 120, 3), 240, dtype=np.uint8)

    call_idx = {"l1": 0}

    def fake_chat(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            call_idx["l1"] += 1
            t = call_idx["l1"]
            ids = list(range((t - 1) * 3 + 1, t * 3 + 1))
            payload = {"items": [
                {"id": i, "src": f"LONG SPEECH {i} " + ("word " * 30), "kind": "speech", "spk": "Hero", "to": "Rival"}
                for i in ids
            ]}
            return payload, json.dumps(payload), {"prompt_tokens": 2000, "cached_tokens": 1500}, 0.0
        last_txt = str(messages[-1]["content"])
        if "script = " in last_txt:
            ids_l4 = [r["id"] for r in json.loads(last_txt.split("script = ", 1)[1])]
        else:
            import re as _re
            ids_l4 = [int(m) for m in _re.findall(r"^#(\d+)\s+\[", last_txt.split("script:\n", 1)[1], _re.M)]
        payload = {
            "setting": "murim",
            "translations": [{"id": i, "text": f"Bản dịch dài {i} " + ("từ " * 40)} for i in ids_l4],
        }
        return payload, json.dumps(payload, ensure_ascii=False), {"prompt_tokens": 2000, "cached_tokens": 1500}, 0.0

    monkeypatch.setattr(client, "_call_chat_json", fake_chat)
    res = client.run_chapter(items, image_loader=lambda _pi: img, comic_format="manga")
    assert not res.errors
    assert res.stage_stats["reader_first"]["pass1_compactions"] >= 1
    assert res.stage_stats["reader_first"]["pass2_compactions"] >= 1


def test_pass15_live_filter_skips_pass1_dropped_and_maps_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass 1.5 live filter omits already-skipped boxes, calls proxy_post, and
    maps candidate indices back to original 1-based positions."""
    from app import api_proxy

    captured: list[dict] = []

    class FakeResp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": '{"save": [2]}'}}]}

    def fake_proxy_post(*, url, **kwargs):
        captured.append({"url": url, **kwargs})
        return FakeResp(), kwargs.get("payload") or {}, {}

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    stats: dict = {}
    flt = pass15_save.build_pass15_save_filter(provider, "meta/muse-ember", "test-key", stats=stats)

    img = np.full((300, 300, 3), 240, dtype=np.uint8)
    boxes = [
        {"x1": 10, "y1": 10, "x2": 80, "y2": 60, "pass1_skip_clean": True},  # idx 1: already skipped
        {"x1": 10, "y1": 80, "x2": 90, "y2": 140},                           # idx 2 -> cand 1 (dropped)
        {"x1": 10, "y1": 160, "x2": 120, "y2": 220},                         # idx 3 -> cand 2 (saved!)
    ]
    saved = flt(img, boxes)
    assert saved == [3]
    assert len(captured) == 1
    assert captured[0]["caller"] == "ai_mode:pass15_save"
    assert captured[0]["provider"] is provider
    assert "Total numbered boxes: 2" in str(captured[0]["payload"]["messages"][1]["content"][0]["text"])
    assert stats["calls"] == 1 and stats["kept"] == 1 and stats["dropped"] == 1

    kept, dropped = pass15_save.apply_save(boxes, saved)
    assert (kept, dropped) == (1, 2)
    assert boxes[1]["pass1_skip_clean"] is True and boxes[1]["pass15_dropped"] is True
    assert "pass1_skip_clean" not in boxes[2]


def test_ctd_probability_fuses_coarse_scale_on_fragment_sfx_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    """When 1.0x CTD only sees a tiny corner fragment of a mid-large SFX crop,
    probability() must fuse 0.5x instead of short-circuiting at 1.0x."""
    calls: list[float] = []

    def fake_prob(img: np.ndarray, scale: float) -> np.ndarray:
        calls.append(scale)
        h, w = img.shape[:2]
        out = np.zeros((h, w), dtype=np.float32)
        if scale == 1.0:
            # 2% corner fragment (> V6_CLEAR_CORE_SHARE=0.015, span < 35%)
            out[:36, :45] = 0.95
        else:
            # 0.5x sees the full drawn SFX across the crop
            out[20:h - 20, 20:w - 20] = 0.85
        return out

    monkeypatch.setattr(ctd_mask, "_prob", fake_prob)
    crop = np.full((220, 320, 3), 240, dtype=np.uint8)
    prob = ctd_mask.probability(crop)
    assert calls == [1.0, 0.5]
    assert float((prob >= ctd_mask.THRESHOLD).mean()) > 0.40


def test_kiuyha_segment_boxes_defers_severe_unrescued_sfx_fragment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A large SFX box where CTD + rescues still cover only a tiny corner while
    strong unmasked lettering spans the box must defer with fragment_glyph_mask
    instead of claiming safe_to_inpaint=True."""
    import app.detector.kiuyha_detector as kd

    rng = np.random.default_rng(7)
    # Textured artwork background (so closed_flat_island_fill does not short-circuit)
    img = rng.integers(80, 190, (300, 300, 3), dtype=np.uint8)
    # Draw large multi-stroke SFX across (40, 40, 240, 220)
    cv2.putText(img, "BOOM!", (50, 120), cv2.FONT_HERSHEY_DUPLEX, 1.8, (255, 255, 255), 9)
    cv2.putText(img, "BOOM!", (50, 120), cv2.FONT_HERSHEY_DUPLEX, 1.8, (15, 15, 15), 4)
    cv2.putText(img, "CRASH", (50, 195), cv2.FONT_HERSHEY_DUPLEX, 1.7, (255, 255, 255), 9)
    cv2.putText(img, "CRASH", (50, 195), cv2.FONT_HERSHEY_DUPLEX, 1.7, (15, 15, 15), 4)

    core = (40, 40, 240, 220)
    tiny_mask = np.zeros((180, 200), dtype=np.uint8)
    tiny_letters = np.zeros((180, 200), dtype=bool)
    tiny_mask[5:25, 5:25] = 255
    tiny_letters[5:25, 5:25] = True

    assert _is_fragment_letters_mask(tiny_letters, core, core) is True
    assert _is_severe_sfx_fragment(img, core, core, tiny_mask, tiny_letters) is True

    det = KiuyhaTextDetector.__new__(KiuyhaTextDetector)
    det.source_model = "kiuyha"
    det.conf_threshold = 0.25
    det._metrics = SimpleNamespace(value={})
    monkeypatch.setattr(det, "_ctd_segment_core", lambda *a, **kw: (core, tiny_mask.copy(), tiny_letters.copy()))
    monkeypatch.setattr(kd, "_enhanced_letter_mask", lambda *a, **kw: None)
    monkeypatch.setattr(kd, "_opponent_letter_mask", lambda *a, **kw: None)
    monkeypatch.setattr(kd, "flat_background_ink", lambda *a, **kw: None)

    out = det.segment_boxes(img, [BubbleBox(*core, 0.9, None)])
    assert len(out) == 1 and len(out[0]) == 1
    box = out[0][0]
    assert box.safe_to_inpaint is False
    assert box.deferred_reason == "fragment_glyph_mask"
    assert box.needs_review is True
