from app import series_memory
from app.ai_providers import PROVIDERS
from app.translation.context import ChapterMemory
from app.translation.prompts import vision_user_prompt
from app.translation.vision import VisionPageTranslator, VisionTranslationResult
from app.translation.token_budget import OutputTruncated


def test_vision_never_filters_names_based_on_unverified_ocr():
    names = [{"source": f"historical{i}", "target": f"Name{i}"} for i in range(100)]
    names += [{"source": "Merlin", "target": "Merlin"}, {"source": "Arthur", "target": "Arthur"}]
    memory = ChapterMemory(glossary={"names": names})
    prompt = vision_user_prompt(memory, "English", [{"source_text": "Merlin Arthur misread"}], slice_number=2)
    assert "historical99" in prompt


def test_current_names_survive_full_series_and_keep_canonical_spelling():
    prior = {"names": [{"source": f"old{i}", "target": f"Old{i}"} for i in range(200)],
             "manual_keys": {"names": ["old199"]}}
    chapter = {"names": [{"source": "new", "target": "New"},
                         {"source": "old198", "target": "Wrong"}]}
    merged = {e["source"]: e["target"] for e in series_memory.settled_glossary(prior, chapter)["names"]}
    assert merged["old198"] == "Old198" and merged["new"] == "New" and "old199" in merged


def test_early_retry_keeps_history_and_retries_do_not_duplicate():
    memory = ChapterMemory()
    for i in range(1, 150):
        memory.update(i, {}, {"id": str(i)}, ["id"])
    memory.update(2, {}, {"id": "corrected"}, ["id"])
    _, recent = memory.snapshot_for(3, [])
    assert [line["text"] for line in recent["recent_lines"]] == ["1", "corrected"]


def test_salvage_survives_failed_replay(monkeypatch):
    monkeypatch.setenv("MANGA_TRANSLATION_ADAPTIVE_BUDGET", "1")
    translator = VisionPageTranslator(PROVIDERS["openai"], "fake")
    calls = []

    def request(*args, **kwargs):
        calls.append(kwargs["max_tokens"])
        if len(calls) == 1:
            data = {"translations": [{"id": "1", "translated_text": "Xin chào"}]}
            return VisionTranslationResult({"1": "Xin chào", "2": ""}, "fake",
                                           {"completion_tokens": 10}, .01, truncated=True), data
        raise OutputTruncated("finish_reason=length", {"completion_tokens": 20}, .02)

    monkeypatch.setattr(translator, "_openai", request)
    result, data = translator._request_with_budget("sys", "user", [("raw", "image")],
                                                    [{"source_text": "Hi"}, {"source_text": "Bye"}],
                                                    api_key="fake", ids={"1", "2"}, max_tokens=8192)
    assert calls[0] < calls[1]
    assert result.translations["1"] == "Xin chào" and data["translations"][0]["id"] == "1"
    assert result.usage["completion_tokens"] == 30
    assert result.estimated_cost_usd == .03



def test_retry_inserted_line_uses_original_rank():
    memory = ChapterMemory()
    memory.update(1, {"_reading_ranks": {"b": 1, "c": 2}}, {"b": "B", "c": "C"}, ["b", "c"])
    memory.update(1, {"_reading_ranks": {"a": 0}}, {"a": "A"}, ["a"])
    assert [line["text"] for line in memory.snapshot_for(2, [])[1]["recent_lines"]] == ["A", "B", "C"]


def test_exact_geometry_ties_keep_original_ids():
    from app.translation.reading_order import z_order

    items = [{"id": oid, "region": [0, 0, 20, 20]} for oid in ("t1", "mark", "lost")]
    assert [item["id"] for item in z_order(items)] == ["t1", "mark", "lost"]



def test_context_overflow_compacts_only_recent_lines():
    from app.translation.prompts import compact_vision_prompt, append_vision_prompt

    memory = ChapterMemory("keep notes", {"names": [{"source": "Merlin", "target": "Mai Lâm"}]})
    memory.update(1, {"characters": [{"name": "Merlin", "note": "mage"}]},
                  {"a": "prior line"}, ["a"])
    prompt = vision_user_prompt(memory, "English", [{"id": "1", "source_text": "new line"}], slice_number=2)
    compact = compact_vision_prompt(append_vision_prompt(prompt, "\nstrip rule"))
    assert "prior line" not in compact
    assert all(value in compact for value in ("keep notes", "Mai Lâm", "mage", "new line", "strip rule"))
