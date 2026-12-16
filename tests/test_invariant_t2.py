"""I-T2: no duplicate text on overlapping boxes (IoU > 0 or same bubble)."""
from __future__ import annotations

from app.ai_mode.seams import enforce_overlap_text_invariant


def _obj(oid, x1, y1, x2, y2, text, **extra):
    obj = {"id": oid, "region": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
           "translation": text}
    obj.update(extra)
    return obj


def _bubble(x1, y1, x2, y2):
    return {"bbox": [x1, y1, x2, y2], "cx": (x1 + x2) // 2, "cy": (y1 + y2) // 2,
            "rows": [[[4, max(5, x2 - x1 - 4)]] for _ in range(24)], "kind": "bubble"}


def test_t2_mlr_style_exact_duplicate_with_small_overlap_drops():
    # Two boxes overlap only slightly (share < 0.5, IoU > 0): the legacy
    # share>=0.5 gate kept both copies of the same line.
    text = "Ta sẽ không tha cho ngươi đâu, đồ khốn kiếp."
    keeper = _obj("keeper", 100, 100, 420, 220, text)
    dup = _obj("dup", 380, 180, 700, 300, text)
    manifest = {"pages": [{"text_objects": [keeper, dup]}]}
    dropped = enforce_overlap_text_invariant(manifest)
    assert dropped == [(0, "dup")]
    assert dup["translation"] == ""
    assert dup["overlap_dropped"] is True
    assert dup["overlap_disposition"] == "i_t2_exact_duplicate"
    assert dup["overlap_keeper_id"] == "keeper"
    assert dup["overlap_dropped_translation"] == text
    assert keeper["translation"] == text


def test_t2_star_hahaha_split_tail_duplicate_drops():
    bubble = _bubble(90, 90, 430, 260)
    laugh = _obj("laugh", 150, 110, 330, 160, "HAHAHAHA!",
                 bubble_mask=dict(bubble), verified_balloon=True)
    line = _obj("line", 120, 150, 400, 230, "Ngươi cười cái gì vậy HAHAHAHA",
                bubble_mask=dict(bubble), verified_balloon=True)
    manifest = {"pages": [{"text_objects": [laugh, line]}]}
    dropped = enforce_overlap_text_invariant(manifest)
    assert dropped == [(0, "laugh")]
    assert laugh["overlap_disposition"] == "i_t2_tail_duplicate"
    assert line["translation"] == "Ngươi cười cái gì vậy HAHAHAHA"


def test_t2_same_bubble_long_exact_duplicate_drops_without_letter_overlap():
    bubble = _bubble(90, 90, 430, 320)
    text = "Chúng ta phải rời khỏi đây ngay lập tức."
    upper = _obj("upper", 130, 110, 390, 170, text,
                 bubble_mask=dict(bubble), verified_balloon=True)
    lower = _obj("lower", 130, 220, 390, 280, text,
                 bubble_mask=dict(bubble), verified_balloon=True)
    manifest = {"pages": [{"text_objects": [upper, lower]}]}
    dropped = enforce_overlap_text_invariant(manifest)
    assert len(dropped) == 1
    kept = [o for o in (upper, lower) if o["translation"]]
    assert len(kept) == 1 and kept[0]["translation"] == text


def test_t2_different_text_on_overlapping_boxes_both_stay():
    a = _obj("a", 100, 100, 420, 220, "Sống chung với kẻ nóng nảy đó, cậu sắp khổ dài dài rồi.")
    b = _obj("b", 300, 180, 620, 300, "Dù sao đi nữa, tôi vẫn sẽ đi.")
    manifest = {"pages": [{"text_objects": [a, b]}]}
    assert enforce_overlap_text_invariant(manifest) == []
    assert a["translation"] and b["translation"]


def test_t2_separate_lobes_are_never_dropped(monkeypatch):
    from app.ai_mode import seams

    monkeypatch.setattr(seams, "_separate_lobes", lambda a, b: True)
    text = "Ta sẽ không tha cho ngươi đâu, đồ khốn kiếp."
    a = _obj("a", 100, 100, 420, 220, text)
    b = _obj("b", 300, 180, 620, 300, text)
    manifest = {"pages": [{"text_objects": [a, b]}]}
    assert enforce_overlap_text_invariant(manifest) == []


def test_t2_seam_mirror_is_never_dropped():
    text = "Chào bạn, chúng ta đi thôi nào."
    mirror = _obj("mirror", 100, 100, 420, 220, text, seam_owner={"page": 1, "id": "b"})
    owner = _obj("owner", 300, 180, 620, 300, text)
    manifest = {"pages": [{"text_objects": [mirror, owner]}]}
    assert enforce_overlap_text_invariant(manifest) == []


def test_t2_keeper_absorbs_geometry_of_same_bubble_duplicate():
    bubble = _bubble(90, 90, 430, 260)
    text = "Chúng ta phải rời khỏi đây ngay lập tức."
    keeper = _obj("keeper", 120, 110, 400, 180, text,
                  bubble_mask=dict(bubble), verified_balloon=True)
    dup = _obj("dup", 140, 160, 420, 240, text,
               bubble_mask=dict(bubble), verified_balloon=True)
    manifest = {"pages": [{"text_objects": [keeper, dup]}]}
    assert enforce_overlap_text_invariant(manifest) == [(0, "dup")]
    assert keeper["region"] == {"x1": 120, "y1": 110, "x2": 420, "y2": 240}
    assert keeper.get("overlap_merged") is True


def test_join_stacked_lines_never_merges_dialogue_with_sfx_or_free():
    from app.ai_mode.seams import join_stacked_lines

    manifest = {
        "pages": [
            {
                "text_objects": [
                    {
                        "id": "dlg_1",
                        "container": "bubble",
                        "typography_role": "dialogue",
                        "region": {"x1": 100, "y1": 100, "x2": 220, "y2": 140},
                    },
                    {
                        "id": "sfx_1",
                        "container": "free",
                        "typography_role": "sfx",
                        "region": {"x1": 105, "y1": 145, "x2": 215, "y2": 185},
                    },
                ]
            }
        ]
    }
    assert join_stacked_lines(manifest, [0]) == 0
    objs = manifest["pages"][0]["text_objects"]
    assert not objs[0].get("joined_lines")
    assert not objs[1].get("joined_into")
