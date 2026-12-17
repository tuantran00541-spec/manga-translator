from __future__ import annotations

import pytest
import base64
import re

import cv2
import numpy as np

from app.render.font_guide import font_for
from app.translation.context import MAX_CHARACTERS, RECENT_LINES, ChapterMemory, system_prompt
from app.translation.vision import (
    _filter_foreign_lines,
    _hangul_misread,
    _latin_noise,
    _missing_diacritics,
    _untranslated_english,
    collapse_repeated_lines,
)
from app.visual_qc.gemini import encode_image_strips


def test_chapter_memory_is_bounded_and_ignores_malformed_entries():
    memory = ChapterMemory("x" * 5000)
    memory.update(1, {"characters": [{"name": f"N{i}", "note": "n"} for i in range(MAX_CHARACTERS + 10)] + ["bad", {"note": "no name"}],
                      "address": [{"from": "A", "to": ""}, "bad", {"from": "A", "to": "B", "self": "tôi"}]},
                  {f"t{i}": "line " + "y" * 500 for i in range(RECENT_LINES + 5)}, [f"t{i}" for i in range(RECENT_LINES + 5)])
    sheet = memory.snapshot()
    assert len(sheet["story_notes"]) == 1500
    assert len(sheet["characters"]) == MAX_CHARACTERS
    assert sheet["address"] == [{"from": "A", "to": "B", "self": "tôi"}]
    assert len(sheet["recent_lines"]) == RECENT_LINES and len(sheet["recent_lines"][0]["text"]) == 160


def test_repeated_lines_collapse_to_one_and_differing_lines_stand():
    assert collapse_repeated_lines("NGUYÊN TỐ\nNGUYÊN TỐ") == "NGUYÊN TỐ"
    assert collapse_repeated_lines("NGUYÊN TỐ\nNGUYÊN TỐ\nNGUYÊN TỐ") == "NGUYÊN TỐ"
    assert collapse_repeated_lines("NGUYÊN TỐ") == "NGUYÊN TỐ"
    assert collapse_repeated_lines("NGUYÊN TỐ\nKHÁC") == "NGUYÊN TỐ\nKHÁC"
    assert collapse_repeated_lines("NGUYÊN TỐ NGUYÊN TỐ") == "NGUYÊN TỐ NGUYÊN TỐ"


def test_english_left_as_the_translation_is_treated_as_untranslated():
    assert _untranslated_english("WITH ITS LIFELIKE AI,\nVAST OPEN WORLD,")
    assert _untranslated_english("Were you talking to me?")
    assert not _untranslated_english("GAME OVER") and not _untranslated_english("FRONDIER DE ROAH!")
    assert not _untranslated_english("Level của ngươi là bao nhiêu?")


def test_rerun3_english_returns_are_caught_even_with_confusable_punctuation():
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
    assert _missing_diacritics("Hậu quả do năng lực\ndang tro thanh mot van de xoi hoi moi")
    assert _missing_diacritics("Toi khong the lam nhu vay")
    assert _missing_diacritics("Toi khong the lam nhu vay\uff01")
    assert _missing_diacritics("Toi khong the lam nhu vay\u2009")
    assert not _missing_diacritics("Bọn tôi không thể!") and not _missing_diacritics("Level Up! Dungeon Break")


def test_a_vision_misread_of_korean_sfx_as_latin_noise_is_treated_as_untranslated():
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
    assert _hangul_misread("푸르륵", "FFR")
    assert not _hangul_misread("푸르륵", "BÙM")
    assert not _hangul_misread("푸르륵", "RẦM")
    assert not _hangul_misread("푸르륵", "PHÙ...")
    assert not _hangul_misread("HELLO", "FFR")
    assert not _hangul_misread("푸르륵", "Chuyện đó có vấn đề gì không?")


def test_filter_foreign_lines_strips_mixed_english_and_cjk_while_keeping_vietnamese():
    assert _filter_foreign_lines("Đúng vậy\nSENIOR BROTHER!", "Yes senior brother") == "Đúng vậy"
    assert _filter_foreign_lines("Anh ơi SENIOR BROTHER!", "Hey senior brother") == "Anh ơi"
    assert _filter_foreign_lines("Chào bạn\n发现自己", "Hello") == "Chào bạn"
    assert _filter_foreign_lines("Chạy ngay đi!\nÁÁÁÁÁ!", "Run!") == "Chạy ngay đi!\nÁÁÁÁÁ!"
    assert _filter_foreign_lines("Chuyện gì vậy?\nFFR", "푸르륵") == "Chuyện gì vậy?"


def test_recent_lines_keep_the_source_so_a_sentence_can_run_into_the_next_slice():
    memory = ChapterMemory("")
    memory.update(3, {"translations": [{"id": "a", "source": "THEY CONQUERED THE WORLD IN THE"}], "speakers": {"a": "narration"}},
                  {"a": "Họ chinh phục thế giới"}, ["a"])
    assert memory.snapshot()["recent_lines"] == [
        {"slice": 3, "speaker": "narration", "source": "THEY CONQUERED THE WORLD IN THE", "text": "Họ chinh phục thế giới"}]


@pytest.mark.skip(reason="Legacy TTF font catalog/metric removed in 20c5456 (Zero-Font default)")
def test_the_font_follows_role_and_container_not_the_model():
    assert font_for("dialogue", "bubble") == font_for("shout", "bubble") == "dialogue.mac-dinh-3"
    assert font_for("narration", "box") == "dialogue.mac-dinh-3", "Mặc Định 2 is handwriting, not a caption face"
    assert font_for("thought", "free") == "narration.mac-dinh-2"
    assert font_for("narration", "free") == font_for("title", "free") == "emphasis.anton", "bold captions on the art"
    assert font_for("shout", "spiky") == "emphasis.bangers" and font_for("system_ui", "bubble") == "skill.exo-2"
    assert font_for(None, None) == "dialogue.mac-dinh-3"
    assert font_for("dialogue", "bubble", "es") == "thought.comic-neue", "the base font has no ñ, ç or ß"
    assert font_for("narration", "free", "de") == "emphasis.anton"


def test_translate_prompt_lists_map_labels_and_place_signs_as_unboxed():
    prompt = system_prompt("Vietnamese", "vi")
    assert "labels on a map or diagram" in prompt
    assert "legible place signs" in prompt
    assert "scenery only if illegible/decorative" in prompt


def test_long_source_images_are_split_into_readable_overlapping_strips():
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
