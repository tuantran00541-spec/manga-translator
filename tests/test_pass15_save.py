import pytest

from app.translation.pass15_save import Pass15ParseError, apply_save, parse_save

def test_parse_save_strict_and_tolerant():
    assert parse_save('{"save": [1, 3]}', 5) == [1, 3]
    assert parse_save('```json\n{"save":[2,2]}\n```', 5) == [2]
    assert parse_save('{"save": []}', 3) == []

def test_parse_save_fail_loud():
    # L6: unparseable output raises instead of silently keeping all boxes.
    with pytest.raises(Pass15ParseError):
        parse_save('no json here', 3)
    with pytest.raises(Pass15ParseError):
        parse_save('', 2)
    with pytest.raises(Pass15ParseError):
        parse_save('{"save":[9]}', 5)

def test_apply_save_marks_dropped():
    boxes = [{}, {}, {}]
    kept, dropped = apply_save(boxes, [2])
    assert (kept, dropped) == (1, 2)
    assert boxes[0]["pass1_skip_clean"] and boxes[2]["pass15_dropped"]
    assert "pass1_skip_clean" not in boxes[1]
