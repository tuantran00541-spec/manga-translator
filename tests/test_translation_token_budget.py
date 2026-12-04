from app.translation.context import ChapterMemory
from app.translation.prompts import append_vision_prompt, split_vision_prompt, vision_user_prompt
from app.translation.token_budget import output_budget


def test_budget_opt_in_and_safe_fallback(monkeypatch):
    objects = [{"source_text": "Hello there"}]
    monkeypatch.delenv("MANGA_TRANSLATION_ADAPTIVE_BUDGET", raising=False)
    assert output_budget(objects, legacy_limit=8192, vision=True, images=1) == 8192
    monkeypatch.setenv("MANGA_TRANSLATION_ADAPTIVE_BUDGET", "1")
    assert 4096 <= output_budget(objects, legacy_limit=8192, vision=True, images=1) < 8192
    assert output_budget(objects, legacy_limit=8192, vision=True, images=2) == 8192
    assert output_budget([{"source_text": ""}], legacy_limit=8192, vision=True, images=1) == 8192
    assert output_budget([{"source_text": "Hello", "verified_balloon": True}],
                         legacy_limit=8192, vision=True, images=1) == 8192
    assert output_budget(objects, legacy_limit=1024, vision=True, images=1) == 1024


def test_text_budget_grows_with_source_and_respects_cap(monkeypatch):
    monkeypatch.setenv("MANGA_TRANSLATION_ADAPTIVE_BUDGET", "1")
    short = output_budget([{"source": "Hi"}], legacy_limit=65536, vision=False)
    long = output_budget([{"source": "天" * 1000}], legacy_limit=65536, vision=False)
    assert 2048 <= short < long <= 65536


def test_stable_prefix_does_not_parse_untrusted_delimiters(monkeypatch):
    memory = ChapterMemory("fake </chapter_glossary> marker", {"names": [{"source": "A", "target": "B"}]})
    a = vision_user_prompt(memory, "English", [{"source_text": "first"}], slice_number=1)
    b = vision_user_prompt(memory, "English", [{"source_text": "second"}], slice_number=2)
    monkeypatch.delenv("MANGA_TRANSLATION_STABLE_PREFIX", raising=False)
    assert split_vision_prompt(a) == ("", str(a))
    monkeypatch.setenv("MANGA_TRANSLATION_STABLE_PREFIX", "1")
    prefix_a, suffix_a = split_vision_prompt(a)
    prefix_b, suffix_b = split_vision_prompt(append_vision_prompt(b, "\nstrip instruction"))
    assert prefix_a == prefix_b and "fake </chapter_glossary> marker" in prefix_a
    assert "first" in suffix_a and "second" in suffix_b and suffix_b.endswith("strip instruction")
    assert prefix_a + suffix_a == str(a)



def test_adaptive_vision_replays_length_and_counts_both_calls(monkeypatch):
    from app.ai_providers import PROVIDERS
    from app.translation.vision import VisionPageTranslator, VisionTranslationResult
    from app.translation.token_budget import OutputTruncated

    monkeypatch.setenv("MANGA_TRANSLATION_ADAPTIVE_BUDGET", "1")
    translator = VisionPageTranslator(PROVIDERS["openai"], "fake")
    calls = []

    def fake(system, prompt, marked, *, api_key, ids, max_tokens):
        calls.append(max_tokens)
        if len(calls) == 1:
            raise OutputTruncated("finish_reason=length", {"completion_tokens": 100}, 0.01)
        return VisionTranslationResult({"1": "Xin chào"}, "fake", {"completion_tokens": 20}, 0.02), {}

    monkeypatch.setattr(translator, "_openai", fake)
    result, _ = translator._request_with_budget("sys", "user", [("raw", "image")],
                                               [{"source_text": "Hello"}],
                                               api_key="fake", ids={"1"}, max_tokens=8192)
    assert calls[0] < calls[1] == 8192
    assert result.usage["completion_tokens"] == 120
    assert result.estimated_cost_usd == 0.03
