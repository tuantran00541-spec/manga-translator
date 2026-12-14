from __future__ import annotations

import asyncio
import copy
import json

import cv2
import numpy as np
import pytest
from PIL import Image

import app.config as config
import app.manifest_utils as manifests
import app.routers.render_commit as render_commit
from app.ai_providers import PROVIDERS
from app.translation.vision import (
    VisionPageTranslator, VisionTranslationResult, collapse_repeated_lines,
    parse_vision_translation,
)

CHAPTER = "a1b2c3d4"


def test_vision_parser_rejects_unknown_duplicate_and_omitted_ids():
    assert parse_vision_translation(
        '{"translations":[{"id":"a","translated_text":"Xin chào"},'
        '{"id":"b","translated_text":""}]}', {"a", "b"}
    ) == {"a": "Xin chào", "b": ""}
    bad = [
        '{"translations":[{"id":"a","translated_text":"x"},{"id":"a","translated_text":"y"}]}',
        '{"translations":[{"id":"unknown","translated_text":"x"}]}',
        '{"translations":[{"id":"a","translated_text":"x"}]}',
        '{"translations":[{"id":"a","translated_text":42},{"id":"b","translated_text":"x"}]}',
    ]
    for raw in bad:
        with pytest.raises(RuntimeError):
            parse_vision_translation(raw, {"a", "b"})


def test_vision_client_sends_original_and_clean_with_short_ids(tmp_path, monkeypatch):
    original = tmp_path / "original.png"
    clean = tmp_path / "clean.png"
    Image.new("RGB", (160, 120), "white").save(original)
    Image.new("RGB", (160, 120), "gray").save(clean)
    sent = []

    class Response:
        status_code = 200
        ok = True

        def json(self):
            return {
                "model": "vision-test",
                "choices": [{"message": {"content": (
                    '{"translations":[{"id":"1","translated_text":"Tôi hiểu rồi"}]}'
                )}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            }

    def post(url, **kwargs):
        sent.append((url, kwargs))
        return Response()

    monkeypatch.setattr("app.translation.vision.requests.post", post)
    translator = VisionPageTranslator(PROVIDERS["openai"], "vision-test")
    answer = translator.translate_page(
        original, clean, [{"id": "text_1", "text": "I see", "region": [10, 20, 50, 40]}],
        api_key="fake-test-key", source_lang="en", target_lang="vi",
    )
    assert answer.translations == {"text_1": "Tôi hiểu rồi"}
    assert len(sent) == 1
    payload = sent[0][1]["json"]
    system = payload["messages"][0]
    assert system["role"] == "system"
    assert "<task>" in system["content"] and "<vietnamese>" in system["content"]
    assert "font_choices" not in system["content"] and "emphasis.anton" not in system["content"], "fonts are not the model's"
    assert answer.font_choices == {"text_1": {"font_id": "dialogue.mac-dinh-3", "font_mode": "ai"}}, "no role: base font"
    content = payload["messages"][-1]["content"]
    images = [item for item in content if item.get("type") == "image_url"]
    assert len(images) == 1, "only the raw slice with its boxes drawn on"
    assert content[0]["text"] == "RAW SLICE WITH TEXT BOXES"
    assert all(item["image_url"]["url"].startswith("data:image/jpeg;base64,") for item in images)
    prompt = content[-1]["text"]
    assert '"id":"1"' in prompt and "text_1" not in prompt
    assert '"bbox_xyxy":[10,20,50,40]' in prompt
    assert "fontSize" not in prompt and "strokeColor" not in prompt








def test_chapter_memory_carries_characters_address_and_recent_lines_to_the_next_slice(tmp_path, monkeypatch):
    from app.translation.context import ChapterMemory

    original = tmp_path / "original.png"
    clean = tmp_path / "clean.png"
    Image.new("RGB", (160, 120), "white").save(original)
    Image.new("RGB", (160, 120), "gray").save(clean)
    answers = iter([
        '{"translations":[{"id":"1","translated_text":"Thầy ơi, em đến rồi."},{"id":"2","translated_text":"Vào đi."}],'
        '"speakers":{"1":"Ian","2":"Baldur"},'
        '"characters":[{"name":"Ian","note":"student, 17"},{"name":"Baldur","note":"Ian\'s teacher"}],'
        '"address":[{"from":"Ian","to":"Baldur","self":"em","other":"thầy"}]}',
        '{"translations":[{"id":"1","translated_text":"Em hiểu\\nrồi.","role":"dialogue"},'
        '{"id":"2","translated_text":"RẦM","role":"sfx","review":true},{"id":"9","translated_text":"x","role":"bogus"}]}',
    ])
    prompts = []

    class Response:
        status_code, ok = 200, True

        def __init__(self, content):
            self.content = content

        def json(self):
            return {"choices": [{"message": {"content": self.content}}], "usage": {}}

    def post(url, **kwargs):
        prompts.append(kwargs["json"]["messages"][-1]["content"][-1]["text"])
        systems.append(kwargs["json"]["messages"][0]["content"])
        return Response(next(answers))

    systems = []
    monkeypatch.setattr("app.translation.vision.requests.post", post)
    memory = ChapterMemory("Academy regression story")
    translator = VisionPageTranslator(PROVIDERS["openai"], "vision-test")
    item = lambda item_id: {"id": item_id, "text": "", "region": [1, 2, 30, 40]}
    translator.translate_page(original, clean, [item("a"), item("b")], api_key="k", source_lang="ko",
                              target_lang="vi", memory=memory, slice_number=1, slice_total=2)
    second = translator.translate_page(original, clean, [item("c"), item("d"), item("f")], api_key="k", source_lang="ko",
                                       target_lang="vi", memory=memory, slice_number=2, slice_total=2)

    assert "SLICE 1 of 2" in prompts[0] and "Academy regression story" in prompts[0]
    assert systems[0] == systems[1] and "Academy regression story" not in systems[0], "untrusted chapter notes stay out of system prompt while system prefix remains cacheable"
    carried = prompts[1]
    assert '"self":"em","other":"thầy"' in carried
    assert '"name":"Baldur"' in carried
    assert '"speaker":"Ian","text":"Thầy ơi, em đến rồi."' in carried
    assert second.translations == {"c": "Em hiểu\nrồi.", "d": "RẦM", "f": ""}, "a missing id is left empty"
    assert second.roles == {"c": "dialogue", "d": "sfx"} and second.review_ids == {"d"}


def test_chapter_memory_is_bounded_and_ignores_malformed_entries():
    from app.translation.context import MAX_CHARACTERS, RECENT_LINES, ChapterMemory

    memory = ChapterMemory("x" * 5000)
    memory.update(1, {"characters": [{"name": f"N{i}", "note": "n"} for i in range(MAX_CHARACTERS + 10)] + ["bad", {"note": "no name"}],
                      "address": [{"from": "A", "to": ""}, "bad", {"from": "A", "to": "B", "self": "tôi"}]},
                  {f"t{i}": "line " + "y" * 500 for i in range(RECENT_LINES + 5)}, [f"t{i}" for i in range(RECENT_LINES + 5)])
    sheet = memory.snapshot()
    assert len(sheet["story_notes"]) == 1500
    assert len(sheet["characters"]) == MAX_CHARACTERS
    assert sheet["address"] == [{"from": "A", "to": "B", "self": "tôi"}]
    assert len(sheet["recent_lines"]) == RECENT_LINES and len(sheet["recent_lines"][0]["text"]) == 160


def test_vision_parser_accepts_a_translations_map_and_integer_ids():
    assert parse_vision_translation('{"translations":{"1":"A","2":"B"}}', {"1", "2"}) == {"1": "A", "2": "B"}
    assert parse_vision_translation('{"translations":[{"id":1,"translated_text":"A"}]}', {"1"}) == {"1": "A"}


def test_repeated_lines_collapse_to_one_and_differing_lines_stand():
    assert collapse_repeated_lines("NGUYÊN TỐ\nNGUYÊN TỐ") == "NGUYÊN TỐ"
    assert collapse_repeated_lines("NGUYÊN TỐ\nNGUYÊN TỐ\nNGUYÊN TỐ") == "NGUYÊN TỐ"
    assert collapse_repeated_lines("NGUYÊN TỐ") == "NGUYÊN TỐ"
    assert collapse_repeated_lines("NGUYÊN TỐ\nKHÁC") == "NGUYÊN TỐ\nKHÁC"
    assert collapse_repeated_lines("NGUYÊN TỐ NGUYÊN TỐ") == "NGUYÊN TỐ NGUYÊN TỐ"




def test_vision_reply_tells_unanswered_from_deliberately_blank_objects(tmp_path, monkeypatch):
    original = tmp_path / "original.png"
    clean = tmp_path / "clean.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "gray").save(clean)

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "translations": [{"id": "1", "translated_text": "Chào"}, {"id": "2", "translated_text": ""}],
            })}}], "usage": {}}

    sent = []
    monkeypatch.setattr("app.translation.vision.requests.post", lambda url, **kwargs: sent.append(kwargs) or Response())
    translator = VisionPageTranslator(PROVIDERS["openai"], "vision-test")
    item = lambda item_id: {"id": item_id, "text": "", "region": [1, 2, 30, 40]}
    result = translator.translate_page(original, clean, [item("t1"), item("mark"), item("lost")],
                                       api_key="k", source_lang="en", target_lang="vi")
    assert result.translations == {"t1": "Chào", "mark": "", "lost": ""}
    assert result.missing_ids == {"lost"}, "answered-empty differs from not answered"
    assert '"keep"' not in sent[0]["json"]["messages"][0]["content"], "checkpoint 3 owns kept and missed text"



def test_vietnamese_line_with_cjk_letters_is_flagged_and_kept_out_of_memory(tmp_path, monkeypatch):
    original = tmp_path / "original.png"
    clean = tmp_path / "clean.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "gray").save(clean)

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "translations": [{"id": "1", "translated_text": "Chào"},
                                 {"id": "2", "translated_text": "Tôi 发现自己 kẹt rồi"}],
                "characters": [{"name": "Frondier", "note": "hoảng loạn khi 发现自己 kẹt"},
                               {"name": "Angper", "note": "cha của Frondier"}],
            })}}], "usage": {}}

    monkeypatch.setattr("app.translation.vision.requests.post", lambda url, **kwargs: Response())
    from app.translation.context import ChapterMemory

    memory = ChapterMemory("")
    item = lambda item_id: {"id": item_id, "text": "", "region": [1, 2, 30, 40]}
    result = VisionPageTranslator(PROVIDERS["openai"], "vision-test").translate_page(
        original, clean, [item("a"), item("b")], api_key="k", source_lang="en", target_lang="vi", memory=memory)
    assert result.translations == {"a": "Chào", "b": "Tôi 发现自己 kẹt rồi"}
    assert "b" in result.review_ids
    assert [c["name"] for c in memory.snapshot()["characters"]] == ["Angper"]


def test_english_left_as_the_translation_is_treated_as_untranslated():
    from app.translation.vision import _untranslated_english

    assert _untranslated_english("WITH ITS LIFELIKE AI,\nVAST OPEN WORLD,")
    assert _untranslated_english("Were you talking to me?")
    assert not _untranslated_english("GAME OVER") and not _untranslated_english("FRONDIER DE ROAH!")
    assert not _untranslated_english("Level của ngươi là bao nhiêu?")


def test_rerun3_english_returns_are_caught_even_with_confusable_punctuation():
    from app.translation.vision import _untranslated_english

    assert _untranslated_english("IS THERE A PROBLEM WITH THAT?")
    assert _untranslated_english("OF COURSE NOT HE'S STILL A SKILLED SO THE SCHOOL ENDB SUSPENSION.")
    assert _untranslated_english(
        "SHAANXI MAY BE FAR, BUT IT WOULDN'T TAKE LONG TO GET THERE IF I SET MY MIND TO IT...")
    assert _untranslated_english("SENIOR BROTHER!")
    assert _untranslated_english("IS THERE A PROBLEM WITH THAT?\u00a0")
    assert _untranslated_english("IS THERE A PROBLEM WITH THAT?\u200b")
    assert _untranslated_english("OF COURSE NOT HE\u2019S STILL A SKILLED SO THE SCHOOL ENDB SUSPENSION.")
    assert _untranslated_english(
        "SHAANXI MAY BE FAR, BUT IT WOULDN\u2019T TAKE LONG TO GET THERE IF I SET MY MIND TO IT\u2026")
    assert _untranslated_english("SENIOR BROTHER!\u2009")
    assert _untranslated_english("SENIOR BROTHER!\u2007")
    assert _untranslated_english("SENIOR BROTHER!\u202f")
    assert _untranslated_english("SENIOR BROTHER!\u3000")
    assert _untranslated_english("SENIOR BROTHER\uff01")
    assert _untranslated_english("SENIOR BROTHER!\u00ad")
    assert _untranslated_english("SENIOR BROTHER!\u200e")
    assert _untranslated_english("\uff33\uff25\uff2e\uff29\uff2f\uff32 \uff22\uff32\uff2f\uff34\uff28\uff25\uff32\uff01")
    assert not _untranslated_english("HELMUT...?")
    assert not _untranslated_english("GAME OVER") and not _untranslated_english("FRONDIER DE ROAH!")
    assert not _untranslated_english("HELMUT VỪA RỒI PHÒNG 301...?")
    assert not _untranslated_english("MM!")


def test_vietnamese_written_without_diacritics_is_treated_as_untranslated():
    from app.translation.vision import _missing_diacritics

    assert _missing_diacritics("Hậu quả do năng lực\ndang tro thanh mot van de xoi hoi moi")
    assert _missing_diacritics("Toi khong the lam nhu vay")
    assert _missing_diacritics("Toi khong the lam nhu vay\uff01")
    assert _missing_diacritics("Toi khong the lam nhu vay\u2009")
    assert not _missing_diacritics("Bọn tôi không thể!") and not _missing_diacritics("Level Up! Dungeon Break")


def test_a_vision_misread_of_korean_sfx_as_latin_noise_is_treated_as_untranslated():
    from app.translation.vision import _latin_noise

    assert _latin_noise("1/10")
    assert _latin_noise("N/O/Z/N")
    assert not _latin_noise("KYA AH AH!")
    assert not _latin_noise("HUFF")
    assert not _latin_noise("PHÙ...")
    assert not _latin_noise("*THỞ DÀI*")
    assert not _latin_noise("MM!")
    assert not _latin_noise("...")
    assert not _latin_noise("12")


def test_a_hangul_sfx_misread_as_latin_consonants_is_treated_as_untranslated():
    from app.translation.vision import _hangul_misread

    assert _hangul_misread("푸르륵", "FFR")
    assert not _hangul_misread("푸르륵", "BÙM")
    assert not _hangul_misread("푸르륵", "RẦM")
    assert not _hangul_misread("푸르륵", "PHÙ...")
    assert not _hangul_misread("HELLO", "FFR")
    assert not _hangul_misread("푸르륵", "Chuyện đó có vấn đề gì không?")


def test_mixed_vietnamese_and_english_splits_instead_of_passing():
    from app.translation.vision import _drop_foreign_script, _untranslated_english

    assert _untranslated_english("Anh ơi SENIOR BROTHER")
    assert _untranslated_english("Đúng vậy\nSENIOR BROTHER!")
    assert not _untranslated_english("Tôi to lắm")
    assert not _untranslated_english("Quả me to")

    def filtered(value):
        result = VisionTranslationResult({"a": value}, "m", {}, None)
        data = {"translations": [{"id": "a", "translated_text": value}]}
        kept, kept_data = _drop_foreign_script(result, data)
        entry = kept_data["translations"][0] if kept_data["translations"] else None
        return kept.translations["a"], entry["translated_text"] if entry else None

    assert filtered("Anh ơi SENIOR BROTHER") == ("Anh ơi", "Anh ơi")
    assert filtered("Đúng vậy\nSENIOR BROTHER!") == ("Đúng vậy", "Đúng vậy")
    assert filtered("SENIOR BROTHER!") == ("", None)
    assert filtered("IS THE / A PROBI / WITH TH") == ("", None)
    assert filtered("OF COURSE NOT / … ENDB / SUSPENSION.") == ("", None)
    assert filtered("WITH ITS LIFELIKE AI,\nVAST OPEN WORLD,") == ("", None)
    assert filtered("Tôi to lắm") == ("Tôi to lắm", "Tôi to lắm")
    assert filtered("NGỦ") == ("NGỦ", "NGỦ")
    assert filtered("MM!") == ("MM!", "MM!")
    assert filtered("ENDB") == ("ENDB", "ENDB")
    assert filtered("GAME OVER") == ("GAME OVER", "GAME OVER")
    assert filtered("ÁÁÁÁ!!!") == ("ÁÁÁÁ!!!", "ÁÁÁÁ!!!")
    assert filtered("ỨỨỨ!") == ("ỨỨỨ!", "ỨỨỨ!")
    assert filtered("Đúng vậy\nGAME OVER") == ("Đúng vậy\nGAME OVER", "Đúng vậy\nGAME OVER")


def test_a_diacritic_scream_beside_a_vietnamese_line_is_preserved():
    from app.translation.vision import _drop_foreign_script

    def filtered(value):
        result = VisionTranslationResult({"a": value}, "m", {}, None)
        data = {"translations": [{"id": "a", "translated_text": value}]}
        kept, kept_data = _drop_foreign_script(result, data)
        entry = kept_data["translations"][0] if kept_data["translations"] else None
        return kept.translations["a"], entry["translated_text"] if entry else None

    assert filtered("Đúng vậy\nÁÁÁÁ!!!") == ("Đúng vậy\nÁÁÁÁ!!!", "Đúng vậy\nÁÁÁÁ!!!")
    assert filtered("ỨỨỨ!\nĐi thôi") == ("ỨỨỨ!\nĐi thôi", "ỨỨỨ!\nĐi thôi")
    assert filtered("KUAAAAAAAH") == ("KUAAAAAAAH", "KUAAAAAAAH")
    assert filtered("UGHH!") == ("UGHH!", "UGHH!")
    assert filtered("UM...") == ("UM...", "UM...")
    assert filtered("AAAAA!!!") == ("AAAAA!!!", "AAAAA!!!")
    assert filtered("Đúng vậy\nAAAAA!!!") == ("Đúng vậy\nAAAAA!!!", "Đúng vậy\nAAAAA!!!")


def test_english_pronouns_are_dropped_from_memory_while_descriptors_stay(tmp_path, monkeypatch):
    from app.translation.vision import _drop_foreign_script

    result = VisionTranslationResult({"a": "Chào"}, "m", {}, None)
    data = {"translations": [{"id": "a", "translated_text": "Chào"}],
            "characters": [{"name": "Senior Brother", "note": "sư huynh áo đen"},
                           {"name": "Old Father", "note": "cha già"},
                           {"name": "Minh", "note": "y"},
                           {"name": "김철수", "note": "korean leak"}],
            "address": [{"from": "Senior Brother", "to": "Little Sister", "self": "I", "other": "You"},
                        {"from": "Senior Brother", "to": "Old Father", "self": "con", "other": "cha"},
                        {"from": "Minh", "to": "Lan", "self": "em", "other": "anh"}]}
    _kept, kept_data = _drop_foreign_script(result, data)
    assert [entry["name"] for entry in kept_data["characters"]] == ["Senior Brother", "Old Father", "Minh"]
    assert [(entry["from"], entry["to"]) for entry in kept_data["address"]] == [
        ("Senior Brother", "Old Father"),
        ("Minh", "Lan"),
    ]


def test_gemini_translation_sends_system_instruction_top_level(monkeypatch):
    seen = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {
                "steps": [{"type": "model_output", "content": [
                    {"type": "text", "text": '{"translations":[{"id":"1","translated_text":"Xin chào"}]}'}
                ]}],
                "usage": {},
            }

        def close(self):
            pass

    def fake_proxy_post(**kwargs):
        seen["payload"] = kwargs["payload"]
        return FakeResp(), False, None

    monkeypatch.setattr("app.translation.vision.api_proxy.proxy_post", fake_proxy_post)
    translator = VisionPageTranslator(PROVIDERS["gemini"], "gemini-3.7-flash")
    result, _data = translator._gemini("SYS_RULES", "USER_PROMPT", "AAAA", api_key="key", ids={"1"}, max_tokens=2048)
    assert result.translations == {"1": "Xin chào"}
    assert seen["payload"]["system_instruction"] == "SYS_RULES"
    assert all(part.get("text") != "SYS_RULES" for part in seen["payload"]["input"])


def test_oversized_merged_unboxed_box_is_dropped_while_shout_boxes_stay():
    from app.translation.vision import _safe_unboxed_box

    # Normal / large individual shout bubbles on 900x2435 slice pass
    assert _safe_unboxed_box({"x1": 43, "y1": 144, "x2": 956, "y2": 357}, 900, 2435) is not None
    assert _safe_unboxed_box({"x1": 21, "y1": 719, "x2": 978, "y2": 986}, 900, 2435) is not None
    # Giant merged box spanning 2 distant bubbles + character face between them (47% area / 63% height) is blocked
    assert _safe_unboxed_box({"x1": 90, "y1": 230, "x2": 841, "y2": 860}, 900, 2435) is None


def test_deepseek_v41_uses_low_reasoning_effort_on_openai_and_direct_deepseek(monkeypatch):
    from app.ai_mode import vision_json
    from app.ai_providers import PROVIDERS, resolve_provider
    import numpy as np

    assert PROVIDERS["deepseek"].chat_completion_extras("deepseek-v4.1-flash-1017") == {"reasoning_effort": "low"}
    assert PROVIDERS["deepseek"].chat_completion_extras("deepseek-v4-flash") == {"thinking": {"type": "disabled"}}

    seen = []

    class FakeResp:
        status_code = 200
        text = ""
        headers = {}

        def json(self):
            return {
                "choices": [{"message": {"content": '{"translations":[{"id":"1","translated_text":"Xin chào"}],"setting":"murim"}'}}],
                "usage": {},
            }

        def close(self):
            pass

    def fake_proxy_post(**kwargs):
        seen.append(kwargs["payload"])
        return FakeResp(), False, None

    monkeypatch.setattr("app.translation.vision.api_proxy.proxy_post", fake_proxy_post)
    monkeypatch.setattr("app.ai_mode.vision_json.api_proxy.proxy_post", fake_proxy_post)

    router_prov = resolve_provider("minirouter", label="MiniRouter", protocol="openai", api_base="https://api.minirouter.sh/v1")
    translator = VisionPageTranslator(router_prov, "deepseek/deepseek-v4.1-flash-1017")
    translator._openai("SYS", "USR", "AAAA", api_key="k", ids={"1"}, max_tokens=2048)
    vision_json.request_vision_json(
        router_prov, "deepseek/deepseek-v4.1-flash-1017", "k", "classify",
        [("page", np.zeros((16, 16, 3), dtype=np.uint8))], reasoning_effort="low", stage="setting",
    )
    assert seen[0]["reasoning_effort"] == "low"
    assert seen[1]["reasoning_effort"] == "low"


def test_other_gates_also_judge_per_line_not_per_value():
    from app.translation.vision import _drop_foreign_script, _hangul_misread, _latin_noise

    assert _latin_noise("Chào\n1/10")
    assert _hangul_misread("푸르륵", "BÙM\nFFR")
    assert not _latin_noise("Chào\nPHÙ...")
    assert not _hangul_misread("푸르륵", "BÙM\nRẦM")

    def filtered(value, source=""):
        result = VisionTranslationResult({"a": value}, "m", {}, None)
        data = {"translations": [{"id": "a", "source": source, "translated_text": value}]}
        kept, _data = _drop_foreign_script(result, data)
        return kept.translations["a"]

    assert filtered("Chào\n1/10") == "Chào"
    assert filtered("Chào\nAAAAA!!!") == "Chào\nAAAAA!!!"
    assert filtered("BÙM\nFFR", "푸르륵") == "BÙM"
    assert filtered("FFR", "푸르륵") == ""
    assert filtered("FFR") == "FFR"


def test_translate_page_preserves_and_flags_mixed_language_return(tmp_path, monkeypatch):
    original = tmp_path / "original.png"
    clean = tmp_path / "clean.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "gray").save(clean)

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "translations": [{"id": "1", "translated_text": "Đúng vậy\nSENIOR BROTHER!"},
                                 {"id": "2", "translated_text": "Anh ơi SENIOR BROTHER"}],
            })}}], "usage": {}}

    monkeypatch.setattr("app.translation.vision.requests.post", lambda url, **kwargs: Response())
    item = lambda item_id: {"id": item_id, "text": "", "region": [1, 2, 30, 40]}
    result = VisionPageTranslator(PROVIDERS["openai"], "vision-test").translate_page(
        original, clean, [item("a"), item("b")], api_key="k", source_lang="en", target_lang="vi")
    assert result.translations == {"a": "Đúng vậy\nSENIOR BROTHER!", "b": "Anh ơi SENIOR BROTHER"}
    assert result.review_ids == {"a", "b"}
    assert result.missing_ids == set()


def test_recent_lines_keep_the_source_so_a_sentence_can_run_into_the_next_slice():
    from app.translation.context import ChapterMemory

    memory = ChapterMemory("")
    memory.update(3, {"translations": [{"id": "a", "source": "THEY CONQUERED THE WORLD IN THE"}], "speakers": {"a": "narration"}},
                  {"a": "Họ chinh phục thế giới"}, ["a"])
    assert memory.snapshot()["recent_lines"] == [
        {"slice": 3, "speaker": "narration", "source": "THEY CONQUERED THE WORLD IN THE", "text": "Họ chinh phục thế giới"}]


def test_the_font_follows_role_and_container_not_the_model():
    from app.render.font_guide import font_for

    assert font_for("dialogue", "bubble") == font_for("shout", "bubble") == "dialogue.mac-dinh-3"
    assert font_for("narration", "box") == "dialogue.mac-dinh-3", "Mặc Định 2 is handwriting, not a caption face"
    assert font_for("thought", "free") == "narration.mac-dinh-2"
    assert font_for("narration", "free") == font_for("title", "free") == "emphasis.anton", "bold captions on the art"
    assert font_for("shout", "spiky") == "emphasis.bangers" and font_for("system_ui", "bubble") == "skill.exo-2"
    assert font_for(None, None) == "dialogue.mac-dinh-3"
    assert font_for("dialogue", "bubble", "es") == "thought.comic-neue", "the base font has no ñ, ç or ß"
    assert font_for("narration", "free", "de") == "emphasis.anton"
    assert parse_vision_translation('{"translations":[{"id":"a","translated_text":"Thì…"}]}', {"a"}) == {"a": "Thì..."}
















def test_a_translated_page_letters_each_kind_of_text_in_its_one_font(tmp_path, monkeypatch):
    original, clean = tmp_path / "original.png", tmp_path / "clean.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "gray").save(clean)

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "translations": [{"id": "1", "translated_text": "Khi ấy", "role": "narration", "container": "free"},
                                 {"id": "2", "translated_text": "Chạy!", "role": "shout", "container": "spiky"},
                                 {"id": "3", "translated_text": "Ừ", "role": "dialogue", "container": "bubble"}],
                "font_choices": {"1": "narration.lora", "2": "thought.itim", "3": "emphasis.anton"},
            })}}], "usage": {}}

    monkeypatch.setattr("app.translation.vision.requests.post", lambda url, **kwargs: Response())
    items = [{"id": item_id, "text": "", "region": [1, 2, 30, 40]} for item_id in ("a", "b", "c")]
    result = VisionPageTranslator(PROVIDERS["openai"], "vision-test").translate_page(
        original, clean, items, api_key="k", source_lang="en", target_lang="vi")
    assert {key: value["font_id"] for key, value in result.font_choices.items()} == {
        "a": "emphasis.anton", "b": "emphasis.bangers", "c": "dialogue.mac-dinh-3"}, "a model's font pick is ignored"






def test_text_lettered_by_the_next_slice_is_shown_but_kept_out_of_every_translation(tmp_path, monkeypatch):
    import base64

    from app.translation.vision import ELSEWHERE_COLOR

    original, clean = tmp_path / "o.png", tmp_path / "c.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "white").save(clean)
    sent = []

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": '{"translations":[{"id":"1","translated_text":"Chào"}]}'}}],
                    "usage": {}}

    monkeypatch.setattr("app.translation.vision.requests.post", lambda url, **kwargs: sent.append(kwargs["json"]) or Response())
    VisionPageTranslator(PROVIDERS["openai"], "vision-test").translate_page(
        original, clean, [{"id": "top", "text": "", "region": [20, 20, 200, 120]}], api_key="k",
        source_lang="en", target_lang="vi", elsewhere=[[20, 400, 380, 560]])
    parts = sent[0]["messages"][-1]["content"]
    prompt = next(part["text"] for part in parts if part["type"] == "text" and "objects" in part["text"])
    assert '"lettered_elsewhere":[[20,400,380,560]]' in prompt and "never fold its words" in prompt
    marked = cv2.imdecode(np.frombuffer(base64.b64decode(parts[-2]["image_url"]["url"].split(",", 1)[1]), np.uint8),
                          cv2.IMREAD_COLOR)
    assert np.abs(marked[480, 16].astype(int) - ELSEWHERE_COLOR).max() < 40, "the grey box is drawn on the slice"
    assert marked[480, 22].min() > 200, "outlined just outside the box, never over its letters"


def test_lines_outside_every_box_come_back_as_pixel_boxes(tmp_path, monkeypatch):
    original, clean = tmp_path / "o.png", tmp_path / "c.png"
    Image.new("RGB", (400, 600), "white").save(original)
    Image.new("RGB", (400, 600), "white").save(clean)

    class Response:
        status_code, ok = 200, True

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({
                "translations": [{"id": "1", "translated_text": "Chào"}], "speakers": {"1": "Sunny", "9": "x"},
                "unboxed": [{"x1": 100, "y1": 500, "x2": 900, "y2": 600}, {"x1": 9, "y1": 9, "x2": 1, "y2": 1}]})}}],
                "usage": {}}

    monkeypatch.setattr("app.translation.vision.requests.post", lambda url, **kwargs: Response())
    result = VisionPageTranslator(PROVIDERS["openai"], "vision-test").translate_page(
        original, clean, [{"id": "top", "text": "", "region": [20, 20, 200, 120]}], api_key="k",
        source_lang="en", target_lang="vi")
    assert result.unboxed == ((40, 300, 361, 361),)
    assert result.speakers == {"top": "Sunny"}, "speakers come back under the real ids"


def test_translate_prompt_lists_map_labels_and_place_signs_as_unboxed():
    from app.translation.context import system_prompt

    prompt = system_prompt("Vietnamese", "vi")
    assert "labels on a map or diagram" in prompt
    assert "legible place signs" in prompt
    assert "scenery only if illegible/decorative" in prompt








def test_long_source_images_are_split_into_readable_overlapping_strips():
    import base64
    import re

    import cv2
    import numpy as np

    from app.visual_qc.gemini import encode_image_strips

    image = np.full((12188, 900, 3), 255, np.uint8)
    parts = encode_image_strips(image, "RAW SLICE 7")
    assert len(parts) > 1
    offsets = []
    for label, encoded in parts:
        start, end = map(int, re.search(r"original y=(\d+)\.\.(\d+)", label).groups())
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape[1] == 900
        assert decoded.shape[0] == end - start
        offsets.append((start, end))
    assert offsets[0][0] == 0 and offsets[-1][1] == image.shape[0]
    assert all(a[1] > b[0] for a, b in zip(offsets, offsets[1:]))




def test_translation_filter_flags_instead_of_removing_mixed_language_text():
    from app.translation.vision import _flag_untranslated_lines

    original = "Sư phụ!\nSenior Brother!"
    result = VisionTranslationResult({"a": original}, "model", {}, None)
    data = {"translations": [{"id": "a", "source": "Master! Senior Brother!", "translated_text": original}]}
    flagged, metadata = _flag_untranslated_lines(result, data)
    assert flagged.translations["a"] == original
    assert flagged.review_ids == frozenset({"a"})
    assert metadata["translations"][0]["translated_text"] == original
    assert metadata["translations"][0]["review"] is True


def test_translation_filter_keeps_short_vietnamese_reaction():
    from app.translation.vision import _flag_untranslated_lines

    result = VisionTranslationResult({"a": "A!"}, "model", {}, None)
    flagged, data = _flag_untranslated_lines(
        result, {"translations": [{"id": "a", "source": "Ah!", "translated_text": "A!"}]}
    )
    assert flagged.translations["a"] == "A!"
    assert data["translations"][0]["translated_text"] == "A!"






def test_omitted_or_oversized_unboxed_keeps_coverage_complete(monkeypatch, tmp_path):
    from app.translation.vision import _TRANSLATIONS_SCHEMA

    assert "unboxed" in _TRANSLATIONS_SCHEMA["required"]
    translator = VisionPageTranslator(PROVIDERS["openai"], "deepseek/deepseek-v4.1-flash-1017-free")
    img_path = tmp_path / "slice.png"
    Image.new("RGB", (300, 400), "white").save(img_path)

    # 1. Single-page response omitting "unboxed" (common with OpenAI json_object mode)
    data_omitted = {
        "translations": [{"id": "1", "translated_text": "Xin chào", "speaker": "A"}],
        "characters": [], "address": [],
    }
    monkeypatch.setattr(
        translator, "_request_with_budget",
        lambda *a, **kw: (VisionTranslationResult({"1": "Xin chào"}, translator.model, {}, None), data_omitted),
    )
    res = translator.translate_page(
        img_path, img_path,
        [{"id": "t1", "text": "Hello", "region": [20, 20, 180, 80]}],
        api_key="k", source_lang="en", target_lang="vi",
    )
    assert res.coverage_complete is True
    assert res.unboxed == ()

    # 2. Batch response with one oversized unboxed box + omitted unboxed on another slice
    data_batch = {
        "translations": [
            {"id": "s1_1", "translated_text": "Một", "speaker": "A"},
            {"id": "s2_1", "translated_text": "Hai", "speaker": "A"},
        ],
        "unboxed": [{"slice": 1, "x1": 0, "y1": 0, "x2": 1000, "y2": 1000}],
        "characters": [], "address": [],
    }
    monkeypatch.setattr(
        translator, "_request_with_budget",
        lambda *a, **kw: (VisionTranslationResult({"s1_1": "Một", "s2_1": "Hai"}, translator.model, {}, None), data_batch),
    )
    out = translator.translate_pages_batch(
        [
            {"page_index": 0, "slice_number": 1, "original_path": img_path, "cleaned_path": img_path,
             "items": [{"id": "t1", "text": "One", "region": [20, 20, 180, 80]}]},
            {"page_index": 1, "slice_number": 2, "original_path": img_path, "cleaned_path": img_path,
             "items": [{"id": "t1", "text": "Two", "region": [20, 20, 180, 80]}]},
        ],
        api_key="k", source_lang="en", target_lang="vi",
    )
    assert out[0].coverage_complete is True
    assert out[1].coverage_complete is True
    assert out[0].unboxed == ()
