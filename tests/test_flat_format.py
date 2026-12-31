"""Unit tests for Gói 5 flat line-based LLM output formats & dual parsers."""
from __future__ import annotations

import pytest

from app.translation.flat_format import (
    format_pass2_script_lines,
    parse_pass15_flat,
    parse_pass1_flat_lines,
    parse_pass2_flat_lines,
)
from app.translation.pass15_save import Pass15ParseError, parse_save


def test_pass1_flat_lines_parses_quotes_pipes_code1_and_truncation():
    raw = (
        "1 | speech | Guard -> Lin | He said \"Stop | right there!\"\n"
        "2 | sfx | - -> - | WHOOSH\n"
        "3 | ui | System -> Reader | Level Up!\\nHP +50\n"
        "4 | speech | Lin -> Guard | Cut off mid-sent"
    )
    res = parse_pass1_flat_lines(raw, allowed_ids={1, 2, 3, 4}, truncated=True)
    items = res["items"]
    assert [it["id"] for it in items] == [1, 2, 3]
    assert items[0]["src"] == 'He said "Stop | right there!"'
    assert items[1]["spk"] == "?" and items[1]["to"] == "?"
    assert items[2]["src"] == "Level Up!\nHP +50"


def test_pass1_flat_lines_json_fallback():
    raw = '{"items": [{"id": 5, "src": "Hi", "kind": "speech", "spk": "A", "to": "B"}]}'
    res = parse_pass1_flat_lines(raw)
    assert res["items"][0]["id"] == 5


def test_pass2_flat_lines_parses_meta_quotes_colons_truncation_and_filters_ids():
    raw = (
        "@setting: murim\n"
        "@char: Chun = trưởng lão phái\n"
        "@addr: Chun -> Lin = ta/ngươi\n"
        "@term: sect = môn phái\n"
        "#10: Hắn nói: \"Dừng lại!\"\n"
        "#11: Thông báo: HP 100\\nMP 50\n"
        "#99: Out-of-chunk hallucinated id\n"
        "#12: Dòng bị cắt giữa chừ"
    )
    res = parse_pass2_flat_lines(raw, expected_ids={10, 11, 12}, truncated=True)
    assert res["setting"] == "murim"
    assert res["characters"] == {"Chun": "trưởng lão phái"}
    assert res["address_matrix"] == {"Chun -> Lin": "ta/ngươi"}
    assert res["glossary"] == {"sect": "môn phái"}
    tr_map = {e["id"]: e["text"] for e in res["translations"]}
    assert tr_map == {
        10: 'Hắn nói: "Dừng lại!"',
        11: "Thông báo: HP 100\nMP 50",
    }


def test_pass2_flat_lines_json_fallback():
    raw = '{"translations": [{"id": 1, "text": "Xin chào"}], "setting": "modern"}'
    res = parse_pass2_flat_lines(raw, expected_ids={1})
    assert res["translations"] == [{"id": 1, "text": "Xin chào"}]
    assert res["setting"] == "modern"


def test_pass15_flat_and_json_dual_parse():
    assert parse_save("1, 3, 7", 10) == [1, 3, 7]
    assert parse_save("NONE", 10) == []
    assert parse_save('{"save": [2, 5]}', 10) == [2, 5]
    with pytest.raises(Pass15ParseError):
        parse_save("1, 99", 10)
    assert parse_pass15_flat("just prose here", 5) is None


def test_format_pass2_script_lines_compact():
    out = format_pass2_script_lines([
        {"id": 1, "kind": "speech", "max_chars": 30, "spk": "A", "to": "B", "src": "Hello", "ocr": "Helo"},
    ])
    assert out == "#1 [speech, <=30] A -> B: Hello [ocr: Helo]"
