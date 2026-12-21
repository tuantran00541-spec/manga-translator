import numpy as np

from app.detector.boxes import BubbleBox, apply_final_nms
from app.page_processing import _fold_nested


def _separate(a, b):
    from app.detector.boxes import bubble_masks_are_separate_lobes

    return bubble_masks_are_separate_lobes(a, b)


def _lobe_mask(bbox, lo, hi, kind="bubble"):
    return {"bbox": list(bbox), "cx": (bbox[0] + bbox[2]) // 2,
            "cy": (bbox[1] + bbox[3]) // 2,
            "rows": [[[lo, hi]] for _ in range(24)], "kind": kind}


def _box(x1, y1, x2, y2, mask, letters_rows=(), letters_cols=(0, 1), conf=0.9,
         model="kiuyha", role="text_segmenter", sem="text_segmenter"):
    letters = np.zeros((y2 - y1, x2 - x1), bool)
    for r0, r1 in letters_rows:
        letters[r0:r1, letters_cols[0]:letters_cols[1]] = True
    return BubbleBox(x1, y1, x2, y2, conf, mask=np.full((y2 - y1, x2 - x1), 255, np.uint8),
                     letters=letters, bubble_mask=mask, core=(x1, y1, x2, y2),
                     source_model=model, source_role=role, semantic_type=sem)



def test_separate_lobes_side_by_side():
    a = _lobe_mask((0, 0, 100, 200), 10, 90)
    b = _lobe_mask((100, 0, 200, 200), 10, 90)
    assert _separate(a, b)


def test_separate_lobes_stacked():
    a = _lobe_mask((111, 55, 428, 241), 5, 312)
    b = _lobe_mask((38, 264, 592, 614), 5, 549)
    assert _separate(a, b)


def test_same_mask_twice_is_not_separate():
    a = _lobe_mask((0, 0, 100, 200), 10, 90)
    assert not _separate(a, a)
    assert not _separate(a, _lobe_mask((0, 0, 100, 200), 10, 90))


def test_overlapping_masks_of_one_bubble_are_not_separate():
    a = _lobe_mask((0, 0, 200, 200), 10, 190)
    b = _lobe_mask((100, 0, 300, 200), 10, 190)
    assert not _separate(a, b)


def test_small_overlap_below_threshold_is_separate_above_is_not():
    a = _lobe_mask((0, 0, 100, 200), 10, 90)
    assert _separate(a, _lobe_mask((85, 0, 185, 200), 0, 80))
    assert not _separate(a, _lobe_mask((78, 0, 178, 200), 0, 80))


def test_multi_interval_rows_count_only_real_overlap():
    a = {"bbox": [0, 0, 100, 200], "cx": 50, "cy": 100,
         "rows": [[[10, 40], [60, 90]] for _ in range(24)], "kind": "bubble"}
    b = _lobe_mask((0, 0, 100, 200), 45, 55)
    assert _separate(a, b)


def test_rect_masks_and_missing_masks_never_veto():
    a = _lobe_mask((0, 0, 100, 200), 10, 90, kind="rect")
    b = _lobe_mask((100, 0, 200, 200), 10, 90, kind="rect")
    assert not _separate(a, b)
    assert not _separate(a, None)
    assert not _separate(None, b)
    empty = _lobe_mask((0, 0, 100, 200), 10, 90)
    empty["rows"] = [[] for _ in range(24)]
    assert not _separate(empty, b)



def test_fold_refuses_a_box_whose_mask_is_the_other_lobe():
    head = _box(0, 0, 200, 200, _lobe_mask((0, 0, 100, 200), 10, 90),
                letters_rows=[(50, 60)], letters_cols=(20, 180))
    small = _box(100, 40, 190, 70, _lobe_mask((100, 0, 200, 200), 10, 90),
                 letters_rows=[(10, 20)], letters_cols=(10, 80))
    assert len(_fold_nested([head, small])) == 2


def test_fold_still_merges_a_fragment_of_the_same_bubble():
    head = _box(0, 0, 200, 200, _lobe_mask((0, 0, 100, 200), 10, 90),
                letters_rows=[(50, 60)], letters_cols=(20, 180))
    small = _box(100, 40, 190, 70, _lobe_mask((0, 0, 100, 200), 10, 90),
                 letters_rows=[(10, 20)], letters_cols=(10, 80))
    assert len(_fold_nested([head, small])) == 1



def test_nms_keeps_a_second_lobe_instead_of_bucketing_it():
    a = _box(0, 0, 100, 100, _lobe_mask((0, 0, 60, 100), 5, 55))
    b = _box(40, 0, 140, 100, _lobe_mask((80, 0, 140, 100), 5, 55), conf=0.85)
    assert len(apply_final_nms([a, b])) == 2


def test_nms_still_merges_the_same_detection_twice():
    a = _box(0, 0, 100, 100, _lobe_mask((0, 0, 60, 100), 5, 55))
    b = _box(40, 0, 140, 100, _lobe_mask((0, 0, 60, 100), 5, 55), conf=0.85)
    merged = apply_final_nms([a, b])
    assert len(merged) == 1
    assert (merged[0].x1, merged[0].x2) == (0, 140)










def _dup_objects(separate=True):
    keeper_mask = _lobe_mask((0, 0, 200, 100), 5, 195)
    small_mask = _lobe_mask((200, 0, 400, 100), 5, 195) if separate else keeper_mask
    text = "Tôi không muốn đi về nhà"
    page = {"text_objects": [
        {"id": "text_keeper", "region": {"x1": 0, "y1": 0, "x2": 200, "y2": 100},
         "letter_bounds": {"x1": 0, "y1": 0, "x2": 200, "y2": 100},
         "translation": text, "bubble_mask": keeper_mask},
        {"id": "text_small", "region": {"x1": 100, "y1": 0, "x2": 250, "y2": 100},
         "letter_bounds": {"x1": 100, "y1": 0, "x2": 250, "y2": 100},
         "translation": text, "bubble_mask": small_mask},
    ]}
    return {"pages": [page]}, page


def test_drop_keeps_the_lobe_region_out_of_the_keeper():
    from app.ai_mode.seams import drop_overlapping_letters

    manifest, page = _dup_objects(separate=True)
    dropped = drop_overlapping_letters(manifest)
    assert dropped == [(0, "text_small")]
    assert page["text_objects"][0]["region"] == {"x1": 0, "y1": 0, "x2": 200, "y2": 100}
    assert page["text_objects"][0]["letter_bounds"] == {"x1": 0, "y1": 0, "x2": 200, "y2": 100}


def test_drop_still_absorbs_a_half_of_the_same_bubble():
    from app.ai_mode.seams import drop_overlapping_letters

    manifest, page = _dup_objects(separate=False)
    assert drop_overlapping_letters(manifest) == [(0, "text_small")]
    assert page["text_objects"][0]["region"] == {"x1": 0, "y1": 0, "x2": 250, "y2": 100}



def _ch111_pieces():
    left = _box(46, 81, 319, 338, _lobe_mask((50, 83, 319, 322), 5, 264),
                letters_rows=[(42, 60), (90, 108), (140, 158)], letters_cols=(40, 220))
    right = _box(319, 187, 560, 338, _lobe_mask((319, 117, 565, 357), 5, 241),
                 letters_rows=[(60, 78), (100, 118)], letters_cols=(10, 200))
    return [left, right]




