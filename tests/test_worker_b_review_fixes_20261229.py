"""Worker B review fixes 2026-12-29: store corrupt-encoding quarantine,
rescue-strip group id alignment, memory_chapter truncation priority +
corrupt encoding, background-OCR merge before on_pass1_complete."""
from __future__ import annotations

import threading

import numpy as np

from app.ai_providers import resolve_provider
from app.translation.reader_first import ReaderFirstClient
from app.translation.waterfall_session import WaterfallItem


def _client():
    provider = resolve_provider("minirouter", protocol="openai",
                                api_base="https://api.minirouter.sh/v1")
    return ReaderFirstClient(provider, "m", "k", target_lang="vi",
                             workers=1, session_mode=False)


# --- Finding 2: corrupt encoding must quarantine, not 500 -----------------

def test_store_corrupt_encoding_quarantined(tmp_path, monkeypatch):
    store_file = tmp_path / "projects.json"
    store_file.write_bytes(b'{"projects": [{"name": "\xff\xfe"}]}')
    monkeypatch.setenv("MANGA_PROJECT_MODE_STORE", str(store_file))
    from app.project_mode import store

    assert store.list_projects() == []
    assert not store_file.exists()
    quarantined = list(tmp_path.glob("projects.json.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == b'{"projects": [{"name": "\xff\xfe"}]}'
    # Next save starts clean instead of crashing / erasing evidence.
    created = store.create_project({"name": "Murim"})
    assert store.get_project(created["id"])["name"] == "Murim"
    assert len(list(tmp_path.glob("projects.json.corrupt-*"))) == 1


# --- Finding 3: rescue strip groups carry only their own ids --------------

def _tall_items(n=4):
    return [WaterfallItem(seq=i + 1, page_index=0, obj_id=f"p0_b{i}",
                          region={"x1": 10, "y1": i * 2800, "x2": 200,
                                  "y2": i * 2800 + 2600},
                          sig=f"s{i}", char_budget=30) for i in range(n)]


def test_rescue_strip_group_ids_and_no_fabricated_overwrite(monkeypatch):
    client = _client()
    img = np.full((12000, 400, 3), 240, dtype=np.uint8)
    items = _tall_items(4)  # tall crops force >1 strip group
    prompts: list[str] = []
    calls = {"n": 0}

    def fake(messages, **kw):
        calls["n"] += 1
        prompts.append(messages[1]["content"][0]["text"])
        if calls["n"] == 1:
            # Real row for this group's first id + fabricated rows for an
            # id owned by a later group and an id that does not exist.
            rows = [{"id": 1, "src": "REAL1", "kind": "speech"},
                    {"id": 4, "src": "FABRICATED4", "kind": "speech"},
                    {"id": 99, "src": "GHOST", "kind": "speech"}]
        else:
            # Later group: real row for its own id, fabricated overwrite
            # attempt for id 1 which an earlier group already read.
            rows = [{"id": 4, "src": "REAL4", "kind": "speech"},
                    {"id": 1, "src": "FABRICATED1", "kind": "speech"}]
        return ({"items": rows}, "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    out, _, _ = client._rescue_missed_items(items, lambda _pi: img)

    assert calls["n"] > 1  # split into capped strips
    # No strip prompt may advertise the whole batch's ids.
    assert all(p != "Expected box IDs: [1, 2, 3, 4]." for p in prompts)
    assert {k: v["src"] for k, v in out.items()} == {1: "REAL1", 4: "REAL4"}


def test_rescue_strip_missing_page_image_excluded_from_ids(monkeypatch):
    client = _client()
    img = np.full((600, 400, 3), 240, dtype=np.uint8)
    items = [WaterfallItem(seq=i + 1, page_index=i, obj_id=f"p{i}_b0",
                           region={"x1": 10, "y1": 10, "x2": 200, "y2": 200},
                           sig=f"s{i}", char_budget=30) for i in range(2)]
    prompts: list[str] = []

    def fake(messages, **kw):
        prompts.append(messages[1]["content"][0]["text"])
        return ({"items": [{"id": 2, "src": "REAL2", "kind": "speech"},
                           {"id": 1, "src": "FABRICATED1", "kind": "speech"}]},
                "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake)
    # Page 0 image unavailable: seq 1 has no crop in the strip, so it must
    # not be advertised or accepted.
    out, _, _ = client._rescue_missed_items(
        items, lambda pi: None if pi == 0 else img)
    assert prompts == ["Expected box IDs: [2]."]
    assert {k: v["src"] for k, v in out.items()} == {2: "REAL2"}


# --- Minor: memory_chapter keeps latest summary + newest rules ------------

def test_memory_story_notes_keeps_summary_and_newest_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PROJECT_MEMORY_DIR", str(tmp_path))
    from app.project_mode import memory_chapter as mc

    rules = [f"rule-{i} " + "x" * 80 for i in range(20)]
    mc.update_after_chapter("p1", "P", "Chapter 9", {"Alice": 1}, rules,
                            "SUMMARY_MARKER the hero escapes at dawn.")
    notes = mc.story_notes_context("p1", "base " * 100, limit=600)
    assert len(notes) <= 600
    assert "SUMMARY_MARKER" in notes
    assert "rule-19" in notes       # newest rule survives
    assert "rule-0 " not in notes   # oldest rules truncated first


def test_memory_corrupt_encoding_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_PROJECT_MEMORY_DIR", str(tmp_path))
    from app.project_mode import memory_chapter as mc

    mc.update_after_chapter("p1", "P", "Chapter 1", {"Alice": 1},
                            ["rule"], "Alice runs.")
    mc.memory_path("p1").write_bytes(b"\xff\xfe corrupt")
    assert mc.HEAD_CHARACTERS in mc.read("p1", "P")
    assert mc.story_notes_context("p1", "base note") == "base note"
    # Update quarantines the corrupt bytes instead of erasing them.
    text = mc.update_after_chapter("p1", "P", "Chapter 2", {"Alice": 2},
                                   ["rule2"], "Alice returns.")
    assert "Alice returns." in text
    quarantined = list(mc.memory_path("p1").parent.glob("memory_chapter.md.corrupt-*"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == b"\xff\xfe corrupt"


# --- Minor: bg OCR merged before on_pass1_complete (no duplicate sync OCR) -

def test_bg_ocr_merged_before_pass1_callback(monkeypatch):
    client = _client()
    items = [WaterfallItem(seq=1, page_index=0, obj_id="p0_b0",
                           region={"x1": 10, "y1": 10, "x2": 180, "y2": 80},
                           sig="s1", char_budget=80,
                           verified_balloon=True, container_hint="bubble")]
    ocr_calls: list[int] = []
    ocr_done = threading.Event()

    def fake_ocr(it):
        ocr_calls.append(it.seq)
        ocr_done.set()
        return "HELLO THERE FRIEND"

    def fake_call(messages, **kw):
        if kw.get("stage_tag") == "l1_read":
            # Background OCR has finished by the time Pass 1 returns.
            assert ocr_done.wait(timeout=5)
            return ({"items": [{"id": 1, "src": "", "kind": "skip",
                                "spk": "?", "to": "?"}]}, "{}", {}, 0.0)
        return ({"translations": [{"id": 1, "text": "Xin chào bạn"}]},
                "{}", {}, 0.0)

    monkeypatch.setattr(client, "_call_chat_json", fake_call)
    seen_at_callback: list[str] = []

    def on_pass1_complete(p1_items):
        # Mimics chapter_flow OCR promotion: sync-OCR only if ocr_text
        # is still empty when the callback runs.
        for it in p1_items:
            seen_at_callback.append(it.ocr_text or "")
            if not (it.ocr_text or "").strip():
                it.ocr_text = fake_ocr(it)
            it.raw_text = it.ocr_text
            it.kind = "speech"

    img = np.full((300, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img,
                             comic_format="manhwa", genre="murim",
                             ocr_fn=fake_ocr,
                             on_pass1_complete=on_pass1_complete)
    assert seen_at_callback == ["HELLO THERE FRIEND"]
    assert ocr_calls == [1]  # background once; no duplicate sync OCR
    assert items[0].vi_text == "Xin chào bạn"
    assert not res.errors
