from app.translation.context import ChapterMemory, DeferredChapterMemory
from app.translation.prompts import vision_user_prompt
from app.translation.retrieval import protected_glossary_sources, select_context


def _large_glossary():
    return {"names": [{"source": "Merlin", "target": "Merlin"},
                      {"source": "Arthur", "target": "Arthur"},
                      {"source": "Lancelot", "target": "Lancelot"},
                      {"source": "Locked", "target": "Khóa"},
                      {"source": "Chapter", "target": "Chương"}]
                     + [{"source": f"AncientName{i:03d}", "target": f"Name{i:03d}"} for i in range(100)],
            "terms": [], "address": [{"from": "Arthur", "to": "Lancelot", "self": "ta", "other": "khanh"}]}


def test_retrieval_protects_current_chapter_manual_address_and_fuzzy_matches():
    glossary = _large_glossary()
    locks = protected_glossary_sources({"names": [{"source": "Chapter"}]}, {"names": ["locked"]})
    settled = {"glossary": glossary, "story_notes": "Keep all notes"}
    result, _ = select_context(settled, {}, [{"source_text": "Merlin Arthur Lancelo"}], protected=locks)
    names = {entry["source"] for entry in result["glossary"]["names"]}
    assert {"Merlin", "Arthur", "Lancelot", "Locked", "Chapter"} <= names
    assert len(names) < 20
    assert len(glossary["names"]) == 105
    assert result["story_notes"] == settled["story_notes"]
    assert result["glossary"]["address"] == glossary["address"]


def test_full_context_for_noisy_ocr_or_targeted_retry():
    settled = {"glossary": _large_glossary()}
    for objects in ([{"source_text": ""}], [{"source_text": "Merlin"}],
                    [{"source_text": "Merlin Arthur"}, {"source_text": "..."}]):
        assert select_context(settled, {}, objects)[0] == settled
    assert select_context(settled, {}, [{"source_text": "Merlin Arthur"}], full=True)[0] == settled


def test_fuzzy_and_short_cjk_names_survive():
    glossary = _large_glossary()
    glossary["names"] += [{"source": "天魔神君", "target": "Thiên Ma Thần Quân"},
                           {"source": "小白", "target": "Tiểu Bạch"}]
    result, _ = select_context({"glossary": glossary}, {},
                               [{"source_text": "Merlin Arthur 天魔神軍"}])
    assert {"天魔神君", "小白"} <= {entry["source"] for entry in result["glossary"]["names"]}


def test_temporal_snapshot_excludes_future_and_preserves_older_address():
    memory = ChapterMemory()
    memory.characters["A"] = "series prior"
    memory.update(5, {"speakers": {"b": "B"}, "characters": [{"name": "A", "note": "enemy"},
                                                               {"name": "B", "note": "new"}],
                      "address": [{"from": "A", "to": "B", "self": "ta", "other": "ngươi"}]},
                  {"b": "future"}, ["b"])
    memory.update(1, {"speakers": {"a": "A"}, "characters": [{"name": "A", "note": "friend"}],
                      "address": [{"from": "A", "to": "B", "self": "tôi", "other": "cậu"}]},
                  {"a": "past"}, ["a"])
    _, before = memory.snapshot_for(2, [])
    assert before["characters"] == [{"name": "A", "note": "friend"}]
    assert before["address"] == [{"from": "A", "to": "B", "self": "tôi", "other": "cậu"}]
    assert [line["text"] for line in before["recent_lines"]] == ["past"]
    _, later = memory.snapshot_for(6, [])
    assert later["address"][0]["other"] == "ngươi"
    assert memory.snapshot()["characters"][0]["note"] == "enemy"


def test_batch_uses_earliest_slice_and_retry_keeps_full_glossary():
    memory = ChapterMemory(glossary=_large_glossary())
    memory.update(3, {}, {"x": "FUTURE LINE"}, ["x"])
    objects = [{"id": "1", "source_text": "Merlin Arthur"}]
    prompt = vision_user_prompt(memory, "English", objects, slice_numbers=[2, 4], slice_dimensions={})
    assert "FUTURE LINE" not in prompt and "AncientName099" not in prompt
    retry = DeferredChapterMemory(memory, full_context=True)
    prompt = vision_user_prompt(retry, "English", objects, slice_number=2)
    assert "AncientName099" in prompt and "FUTURE LINE" not in prompt


def test_no_retrieval_flag_keeps_full_settled_context(monkeypatch):
    from app.translation.prompts import memory_context
    memory = ChapterMemory(glossary=_large_glossary())
    objects = [{"source_text": "Merlin Arthur Lancelo"}]
    settled, _ = memory_context(memory, 1, objects)
    assert len({entry["source"] for entry in settled["glossary"]["names"]}) < 20
    monkeypatch.setenv("MANGA_TRANSLATION_NO_RETRIEVAL", "1")
    settled, _ = memory_context(memory, 1, objects)
    assert len(settled["glossary"]["names"]) == 105
    monkeypatch.delenv("MANGA_TRANSLATION_NO_RETRIEVAL")
    settled, _ = memory_context(memory, 1, objects)
    assert len({entry["source"] for entry in settled["glossary"]["names"]}) < 20
