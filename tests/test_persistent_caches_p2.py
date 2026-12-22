"""P2 persistent caches (cache review 2026-12-21 §3.5/§4 items 9-10).

(9) Content-addressed disk cache for postprocess compare composites +
    memoized _file_to_data_url.
(10) Semantic translation result cache, separate from checkpoints,
     integrated at ReaderFirst Pass 2 and waterfall L4 item level.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest


# ---------------------------------------------------------------- store


def test_store_roundtrip_atomic_and_corruption(tmp_path):
    from app.persistent_cache import ContentAddressedStore

    store = ContentAddressedStore(tmp_path / "s", max_bytes=10_000, ttl_s=3600)
    store.put("a" * 64, b"hello", {"kind": "x"})
    assert store.get("a" * 64) == b"hello"
    # Single-file entry: magic + meta header + payload (one inode).
    entry_path = tmp_path / "s" / "aa" / ("a" * 64 + ".bin")
    raw = entry_path.read_bytes()
    assert raw.startswith(b"MGCA1")
    meta_len = int.from_bytes(raw[5:9], "big")
    meta = json.loads(raw[9:9 + meta_len])
    assert meta["size"] == 5 and meta["kind"] == "x"
    assert not (tmp_path / "s" / "aa" / ("a" * 64 + ".json")).exists()
    # tampered payload must not be served
    entry_path.write_bytes(raw[:-1] + b"X")
    assert store.get("a" * 64) is None


def test_store_lru_eviction_and_ttl(tmp_path):
    from app.persistent_cache import ContentAddressedStore

    store = ContentAddressedStore(tmp_path / "s", max_bytes=250, ttl_s=3600)
    store.put("a" * 64, b"x" * 100)
    store.put("b" * 64, b"y" * 100)
    assert store.get("a" * 64) is not None  # touch a -> b is now LRU
    store.put("c" * 64, b"z" * 100)  # 300 > 250 -> evict b
    assert store.get("b" * 64) is None
    assert store.get("a" * 64) is not None
    assert store.get("c" * 64) is not None

    short = ContentAddressedStore(tmp_path / "t", max_bytes=10_000, ttl_s=0.05)
    short.put("d" * 64, b"data")
    assert short.get("d" * 64) == b"data"
    time.sleep(0.07)
    assert short.get("d" * 64) is None


# ---------------------------------------------------------------- compare key


def _compare_key_parts(**over):
    from app.ai_mode.postprocess_compare import build_compare_cache_key

    parts = dict(
        original_sha256="1" * 64,
        clean_sha256="2" * 64,
        rendered_sha256="3" * 64,
        clean_revision=4,
        render_revision=5,
        rendered_clean_revision=4,
        regions=[{"x1": 10, "y1": 10, "x2": 110, "y2": 90}],
        pad=32,
    )
    parts.update(over)
    return build_compare_cache_key(**parts)


def test_compare_key_includes_content_revisions_region_pad_layout():
    base, meta = _compare_key_parts()
    assert meta["cache_version"] and meta["code_version"]
    assert meta["layout"]["COMPARE_MIN_PANEL_W"] > 0
    assert meta["encoder"]["jpeg_quality"] > 0
    for over in (
        {"original_sha256": "9" * 64},
        {"clean_sha256": "9" * 64},
        {"rendered_sha256": "9" * 64},
        {"clean_revision": 5},
        {"render_revision": 6},
        {"regions": [{"x1": 11, "y1": 10, "x2": 110, "y2": 90}]},
        {"pad": 16},
    ):
        other, _ = _compare_key_parts(**over)
        assert other != base, over
    again, _ = _compare_key_parts()
    assert again == base  # deterministic


# ---------------------------------------------------------------- compare integration


def _compare_fixture(tmp_path, monkeypatch, *, rendered_value=180):
    import app.config as app_cfg

    raw_dir, proc_dir, out_dir = tmp_path / "raw", tmp_path / "processed", tmp_path / "output"
    cid = "cafef00d"
    for d in (raw_dir / cid, proc_dir / cid, out_dir / cid):
        d.mkdir(parents=True)
    orig = raw_dir / cid / "001.png"
    clean = proc_dir / cid / "clean_001.png"
    rend = proc_dir / cid / "rendered_001.png"
    cv2.imwrite(str(orig), np.full((300, 400, 3), (240, 240, 240), dtype=np.uint8))
    cv2.imwrite(str(clean), np.full((300, 400, 3), (200, 220, 240), dtype=np.uint8))
    cv2.imwrite(str(rend), np.full((300, 400, 3), (rendered_value, 240, 200), dtype=np.uint8))
    page = {
        "original": str(orig), "clean": str(clean), "rendered": str(rend),
        "width": 400, "height": 300, "clean_revision": 2, "render_revision": 3,
        "rendered_clean_revision": 2, "boxes": [], "text_objects": [],
    }
    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(app_cfg, "OUTPUT_DIR", out_dir)
    return cid, page, rend


def test_compare_cache_hit_skips_rebuild_and_survives_job_prune(tmp_path, monkeypatch):
    import app.image_io as image_io
    from app.ai_mode import postprocess_compare as pc

    cid, page, _rend = _compare_fixture(tmp_path, monkeypatch)
    regions = [{"x1": 50, "y1": 50, "x2": 200, "y2": 150}]

    writes = {"n": 0}
    real_write = image_io.write_image

    def counting_write(path, img, *a, **k):
        writes["n"] += 1
        return real_write(path, img, *a, **k)

    monkeypatch.setattr(image_io, "write_image", counting_write)

    comps1, box1 = pc._build_page_comparison(cid, 0, page, regions, pad=32)
    assert writes["n"] >= 1
    bytes1 = [Path(c["path"]).read_bytes() for c in comps1]
    writes["n"] = 0

    comps2, box2 = pc._build_page_comparison(cid, 0, page, regions, pad=32)
    assert writes["n"] == 0, "second build must come from the content-addressed cache"
    assert [Path(c["path"]).read_bytes() for c in comps2] == bytes1
    assert box2 == box1

    # job completion prunes temp crops only; shared cache must survive
    pc.prune_agent_crops(cid, keep_latest=0)
    writes["n"] = 0
    comps3, _ = pc._build_page_comparison(cid, 0, page, regions, pad=32)
    assert writes["n"] == 0, "cache must survive prune_agent_crops(keep_latest=0)"
    assert [Path(c["path"]).read_bytes() for c in comps3] == bytes1


def test_compare_cache_misses_when_rendered_content_changes(tmp_path, monkeypatch):
    import app.image_io as image_io
    from app.ai_mode import postprocess_compare as pc

    cid, page, rend = _compare_fixture(tmp_path, monkeypatch)
    regions = [{"x1": 50, "y1": 50, "x2": 200, "y2": 150}]
    comps1, _ = pc._build_page_comparison(cid, 0, page, regions, pad=32)
    bytes1 = Path(comps1[0]["path"]).read_bytes()

    cv2.imwrite(str(rend), np.full((300, 400, 3), (30, 30, 220), dtype=np.uint8))
    writes = {"n": 0}
    real_write = image_io.write_image
    monkeypatch.setattr(image_io, "write_image", lambda p, i, *a, **k: (writes.__setitem__("n", writes["n"] + 1), real_write(p, i, *a, **k))[1])
    comps2, _ = pc._build_page_comparison(cid, 0, page, regions, pad=32)
    assert writes["n"] >= 1, "changed rendered bytes must miss the cache"
    assert Path(comps2[0]["path"]).read_bytes() != bytes1


# ---------------------------------------------------------------- data-url memo


def test_file_to_data_url_memoized_deterministic_and_bounded(tmp_path, monkeypatch):
    from app.ai_mode import postprocess_compare as pc

    with pc._data_url_memo_lock:
        pc._data_url_memo.clear()
        pc._data_url_memo_chars = 0
    img = tmp_path / "c.png"
    cv2.imwrite(str(img), np.full((500, 700, 3), (210, 210, 210), dtype=np.uint8))

    encodes = {"n": 0}
    real_imencode = cv2.imencode

    def counting_imencode(*a, **k):
        encodes["n"] += 1
        return real_imencode(*a, **k)

    monkeypatch.setattr(pc.cv2, "imencode", counting_imencode)

    u1 = pc._file_to_data_url(img, panel_w=420)
    assert u1 and encodes["n"] == 1
    u2 = pc._file_to_data_url(img, panel_w=420)
    assert u2 == u1, "memoized data URL must be byte-identical"
    assert encodes["n"] == 1, "second call must not re-encode"

    u3 = pc._file_to_data_url(img, panel_w=421)
    assert encodes["n"] == 2, "panel_w is part of the memo key"

    cv2.imwrite(str(img), np.full((500, 700, 3), (10, 200, 10), dtype=np.uint8))
    u4 = pc._file_to_data_url(img, panel_w=420)
    assert u4 != u1 and encodes["n"] == 3, "changed file content must miss the memo"

    # bounded: many distinct contents cannot grow the memo past its cap
    for i in range(pc._DATA_URL_MEMO_MAX_ENTRIES + 10):
        p = tmp_path / f"m{i}.png"
        cv2.imwrite(str(p), np.full((60, 60, 3), (i % 250, 100, 100), dtype=np.uint8))
        assert pc._file_to_data_url(p)
    assert len(pc._data_url_memo) <= pc._DATA_URL_MEMO_MAX_ENTRIES


# ---------------------------------------------------------------- translation cache


def _tkey(**over):
    from app.translation.translation_cache import translation_cache_key

    kw = dict(
        target_lang="vi",
        source_text="Hello   world!",
        kind="speech",
        spk="Fern",
        to="Frieren",
        context_digest="c" * 64,
        max_chars=42,
        prompt_version="rf-pass2-v1:abc",
        model="minirouter/meta/muse-ember",
    )
    kw.update(over)
    return translation_cache_key(**kw)


def test_translation_key_sensitivity_and_normalization():
    base = _tkey()
    assert _tkey(source_text="Hello world!") == base  # whitespace-normalized
    assert _tkey(source_text="  Hello world!  ") == base
    for over in (
        {"target_lang": "en"},
        {"source_text": "Hello world?"},
        {"kind": "thought"},
        {"spk": "Frieren"},
        {"to": "Fern"},
        {"context_digest": "d" * 64},  # glossary/series context change
        {"max_chars": 43},
        {"prompt_version": "rf-pass2-v2:abc"},
        {"model": "other/model"},
    ):
        assert _tkey(**over) != base, over


def test_translation_cache_roundtrip_and_context_digest(tmp_path):
    from app.translation.translation_cache import (
        TranslationCache,
        context_digest,
    )

    cache = TranslationCache(tmp_path / "tc", max_bytes=100_000, ttl_s=3600)
    digest_a = context_digest({"glossary": {"mage": "pháp sư"}, "setting": "forest"})
    digest_b = context_digest({"glossary": {"mage": "pháp sư", "elf": "tiên"}, "setting": "forest"})
    assert digest_a != digest_b
    assert context_digest({"setting": "forest", "glossary": {"mage": "pháp sư"}}) == digest_a

    key = _tkey(context_digest=digest_a)
    assert cache.get(key) is None
    cache.put(key, "Xin chào!", route={"model": "meta/muse-ember"})
    hit = cache.get(key)
    assert hit is not None and hit["translation"] == "Xin chào!"
    assert hit["route"]["model"] == "meta/muse-ember"
    # same line under a different context digest must miss
    assert cache.get(_tkey(context_digest=digest_b)) is None


# ---------------------------------------------------------------- ReaderFirst integration


def _rf_client_and_items():
    from app.ai_providers import resolve_provider
    from app.translation.reader_first import ReaderFirstClient
    from app.translation.waterfall_session import WaterfallItem

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    items = [
        WaterfallItem(seq=1, page_index=0, obj_id="p0_b0", region={"x1": 10, "y1": 10, "x2": 120, "y2": 80}, sig="s1", char_budget=30),
        WaterfallItem(seq=2, page_index=0, obj_id="p0_b1", region={"x1": 130, "y1": 10, "x2": 220, "y2": 80}, sig="s2", char_budget=30),
    ]
    return provider, ReaderFirstClient, items


def _rf_fake(calls, *, glossary_word="pháp sư"):
    def fake(messages, **kwargs):
        tag = kwargs.get("stage_tag", "")
        calls.append(tag)
        if tag == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "Hello!", "kind": "speech", "spk": "Fern", "to": "Frieren"},
                    {"id": 2, "src": "Let's go.", "kind": "speech", "spk": "Frieren", "to": "Fern"},
                ]},
                "{}", {"prompt_tokens": 10}, 0.0,
            )
        return (
            {
                "setting": "Quiet forest",
                "characters": {"Fern": "young mage"},
                "address_matrix": {"Fern -> Frieren": "em/cô"},
                "glossary": {"mage": glossary_word},
                "translations": [{"id": 1, "vi": "Xin chào!"}, {"id": 2, "vi": "Đi thôi."}],
            },
            "{}", {"prompt_tokens": 10}, 0.0,
        )

    return fake


def test_readerfirst_rerun_skips_pass2_via_semantic_cache(monkeypatch):
    provider, Client, items = _rf_client_and_items()
    img = np.full((300, 260, 3), 240, dtype=np.uint8)

    calls1: list[str] = []
    c1 = Client(provider, "meta/muse-ember", "k", target_lang="vi", workers=1)
    monkeypatch.setattr(c1, "_call_chat_json", _rf_fake(calls1))
    res1 = c1.run_chapter(items, image_loader=lambda _pi: img)
    assert calls1.count("l4_translate") == 1
    assert [it.vi_text for it in items] == ["Xin chào!", "Đi thôi."]
    assert res1.director["glossary"].get("mage") == "pháp sư"

    # fresh run, no checkpoint: Pass 1 re-reads, Pass 2 must be fully cached
    for it in items:
        it.vi_text = ""
        it.vi_before_qa = ""
    calls2: list[str] = []
    c2 = Client(provider, "meta/muse-ember", "k", target_lang="vi", workers=1)
    monkeypatch.setattr(c2, "_call_chat_json", _rf_fake(calls2))
    res2 = c2.run_chapter(items, image_loader=lambda _pi: img)
    assert calls2.count("l4_translate") == 0, f"rerun re-translated: {calls2}"
    assert [it.vi_text for it in items] == ["Xin chào!", "Đi thôi."]
    # learned chunk context is restored from cache, not lost
    assert res2.director["glossary"].get("mage") == "pháp sư"


def test_waterfall_l4_rerun_skips_calls_via_semantic_cache(monkeypatch):
    from app.ai_providers import resolve_provider
    from app.translation.waterfall_session import WaterfallItem, WaterfallSessionClient

    provider = resolve_provider("minirouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    img = np.full((200, 200, 3), 255, dtype=np.uint8)

    def fresh_items():
        return [
            WaterfallItem(seq=1, page_index=0, obj_id="o1", region={"x1": 0, "y1": 0, "x2": 100, "y2": 50}, sig="0,0,100,50"),
            WaterfallItem(seq=2, page_index=1, obj_id="o2", region={"x1": 0, "y1": 0, "x2": 100, "y2": 50}, sig="0,0,100,50"),
        ]

    def make_fake(calls, *, glossary=None):
        def fake(self, messages, *, reasoning_effort="none", max_tokens=33000, read_timeout_s=180, stage_tag="translate", retries=2):
            calls.append(stage_tag)
            if stage_tag == "l1_ocr":
                return {"1": {"t": "LOGOUT COMPLETE.", "k": "ui"}, "2": {"t": "UGH...", "k": "speech"}}, "{}", {}, 0.0
            if stage_tag == "l2_grounding":
                return {"1": {"spk": "System", "to": "?", "tone": "", "cue": "", "conf": "high"}, "2": {"spk": "Hero", "to": "?", "tone": "", "cue": "", "conf": "high"}}, "{}", {}, 0.0
            if stage_tag == "l3_director":
                return {"setting": "modern", "characters": {}, "address_matrix": {}, "glossary": glossary or {}, "speaker_map": {}, "inspect_pages": []}, "{}", {}, 0.0
            if stage_tag == "l4_session":
                return {"1": "ĐĂNG XUẤT HOÀN TẤT.", "2": "HỰ..."}, '{"1":"ĐĂNG XUẤT HOÀN TẤT.","2":"HỰ..."}', {}, 0.0
            return {"fixes": []}, '{"fixes":[]}', {}, 0.0

        return fake

    calls1: list[str] = []
    monkeypatch.setattr(WaterfallSessionClient, "_call_chat_json", make_fake(calls1))
    c1 = WaterfallSessionClient(provider, "meta/muse-ember", "k", target_lang="vi")
    items1 = fresh_items()
    res1 = c1.run_chapter(items1, image_loader=lambda _pi: img)
    assert calls1.count("l4_session") == 1
    assert [it.vi_text for it in res1.items] == ["ĐĂNG XUẤT HOÀN TẤT.", "HỰ..."]

    # rerun without checkpoint: L4 must be served by the semantic cache
    calls2: list[str] = []
    monkeypatch.setattr(WaterfallSessionClient, "_call_chat_json", make_fake(calls2))
    c2 = WaterfallSessionClient(provider, "meta/muse-ember", "k", target_lang="vi")
    items2 = fresh_items()
    res2 = c2.run_chapter(items2, image_loader=lambda _pi: img)
    assert calls2.count("l4_session") == 0, f"L4 re-translated on rerun: {calls2}"
    assert [it.vi_text for it in res2.items] == ["ĐĂNG XUẤT HOÀN TẤT.", "HỰ..."]

    # director glossary change -> different context digest -> L4 runs again
    calls3: list[str] = []
    monkeypatch.setattr(
        WaterfallSessionClient, "_call_chat_json",
        make_fake(calls3, glossary={"logout": "đăng xuất"}),
    )
    c3 = WaterfallSessionClient(provider, "meta/muse-ember", "k", target_lang="vi")
    res3 = c3.run_chapter(fresh_items(), image_loader=lambda _pi: img)
    assert calls3.count("l4_session") == 1, "glossary change must miss the L4 semantic cache"
    assert [it.vi_text for it in res3.items] == ["ĐĂNG XUẤT HOÀN TẤT.", "HỰ..."]


def test_readerfirst_context_or_model_change_misses_cache(monkeypatch):
    provider, Client, items = _rf_client_and_items()
    img = np.full((300, 260, 3), 240, dtype=np.uint8)

    calls1: list[str] = []
    c1 = Client(provider, "meta/muse-ember", "k", target_lang="vi", workers=1)
    monkeypatch.setattr(c1, "_call_chat_json", _rf_fake(calls1))
    c1.run_chapter(items, image_loader=lambda _pi: img)
    assert calls1.count("l4_translate") == 1

    # different series glossary -> different context digest -> must re-translate
    for it in items:
        it.vi_text = ""
    calls2: list[str] = []
    c2 = Client(provider, "meta/muse-ember", "k", target_lang="vi", workers=1)
    monkeypatch.setattr(c2, "_call_chat_json", _rf_fake(calls2, glossary_word="ma pháp sư"))
    c2.run_chapter(
        items, image_loader=lambda _pi: img,
        series_glossary=[{"source": "mage", "target": "ma pháp sư"}],
    )
    assert calls2.count("l4_translate") == 1, "glossary change must miss the semantic cache"

    # different model -> must re-translate
    for it in items:
        it.vi_text = ""
    calls3: list[str] = []
    c3 = Client(provider, "other/model-x", "k", target_lang="vi", workers=1)
    monkeypatch.setattr(c3, "_call_chat_json", _rf_fake(calls3))
    c3.run_chapter(items, image_loader=lambda _pi: img)
    assert calls3.count("l4_translate") == 1, "model change must miss the semantic cache"


# ------------------------------------------------------- access journal
# Touching last_access must not rewrite the whole single-file entry
# (header + payload): a 500KB compare entry cost a 512KB rewrite per
# touch flush, 2561x the old ~200-byte sidecar. Touches append to an
# access journal instead; index load replays it.


def test_touch_flush_appends_journal_without_rewriting_payload(tmp_path):
    from app.persistent_cache import ContentAddressedStore

    store = ContentAddressedStore(tmp_path / "s", max_bytes=10_000_000, ttl_s=3600)
    payload = b"x" * 200_000
    store.put("a" * 64, payload)
    entry_path = tmp_path / "s" / "aa" / ("a" * 64 + ".bin")
    before = entry_path.read_bytes()
    before_mtime = entry_path.stat().st_mtime_ns
    assert store.get("a" * 64) == payload  # touch
    store.put("b" * 64, b"y")  # put flushes dirty touches
    assert entry_path.read_bytes() == before, "touch flush rewrote the entry"
    assert entry_path.stat().st_mtime_ns == before_mtime
    journal = tmp_path / "s" / "access.journal"
    assert journal.is_file() and ("a" * 64) in journal.read_text()
    assert journal.stat().st_size < 1000, "journal line must stay tiny vs payload"


def test_journal_replay_restores_lru_order_across_restart(tmp_path):
    from app.persistent_cache import ContentAddressedStore

    store = ContentAddressedStore(tmp_path / "s", max_bytes=250, ttl_s=3600)
    store.put("a" * 64, b"x" * 100)
    store.put("b" * 64, b"y" * 100)
    assert store.get("a" * 64) is not None  # a touched after b
    store.put("c" * 64, b"z" * 10)  # flush journal; 210 <= 250, no evict
    # Fresh instance = process restart: LRU order must come from journal.
    reopened = ContentAddressedStore(tmp_path / "s", max_bytes=250, ttl_s=3600)
    reopened.put("d" * 64, b"w" * 100)  # 310 > 250 -> evict LRU (b)
    assert reopened.get("b" * 64) is None
    assert reopened.get("a" * 64) is not None
    assert reopened.get("d" * 64) is not None


def test_journal_torn_tail_is_ignored_on_replay(tmp_path):
    from app.persistent_cache import ContentAddressedStore

    store = ContentAddressedStore(tmp_path / "s", max_bytes=250, ttl_s=3600)
    store.put("a" * 64, b"x" * 100)
    store.put("b" * 64, b"y" * 100)
    assert store.get("a" * 64) is not None
    store.put("c" * 64, b"z" * 10)
    journal = tmp_path / "s" / "access.journal"
    # Crash mid-append: partial line, no newline, garbage fields.
    with open(journal, "ab") as fh:
        fh.write(b"deadbeef not-a-float\npartial-key-without")
    reopened = ContentAddressedStore(tmp_path / "s", max_bytes=250, ttl_s=3600)
    reopened.put("d" * 64, b"w" * 100)  # evicts b if replay kept a's touch
    assert reopened.get("b" * 64) is None
    assert reopened.get("a" * 64) is not None
