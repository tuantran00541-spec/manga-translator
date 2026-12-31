"""Seam geometry helpers and compatibility facade for seam mirrors & overlap deduplication."""
from __future__ import annotations

import copy
import re
import unicodedata

from app.ai_mode.seam_mirrors import (
    LETTERING_KEYS,
    OWNER_SHARE,
    _core,
    _dup_stacked,
    _global_bubble,
    _neighbor_candidates,
    _norm_words,
    _owner,
    _rect,
    _separate_lobes,
    _shifted,
    _shifted_letters,
    _source_texts_agree,
    _source_words,
    _trim_leading_words,
    create_seam_mirrors,
    drop_duplicated_leading_text,
    seam_mirror_ids,
    sync_seam_mirrors,
)
from app.ai_mode.seam_overlap import (
    _area,
    _bubble_bboxes_overlap,
    _fold_words,
    _is_repeated_token,
    _letter_rect,
    _rect_iou,
    _regions_touch,
    _same_bubble,
    _shared,
    _text_duplicate_kind_words,
    _translations_duplicate,
    _union_rect,
    drop_overlapping_letters,
    enforce_overlap_text_invariant,
)

__all__ = ["set_letter_bounds"]


def _top_letter_group(letters: np.ndarray, x1: int, y1: int) -> tuple[int, int, int, int] | None:
    import numpy as np

    from app.knobs import knob

    rows = letters.any(axis=1)
    if not rows.any():
        return None
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
    runs = [(int(start), int(end)) for start, end in zip(edges[::2], edges[1::2])]
    if len(runs) < 2:
        return None
    height = float(np.median([end - start for start, end in runs]))
    if height <= 0:
        return None
    groups = [[runs[0]]]
    for run in runs[1:]:
        if run[0] - groups[-1][-1][1] >= knob("detect.block_gap") * height:
            groups.append([run])
        else:
            groups[-1].append(run)
    if len(groups) < 2:
        return None
    top_y1, top_y2 = groups[0][0][0], groups[0][-1][1]
    cols = np.flatnonzero(letters[top_y1:top_y2].any(axis=0))
    if len(cols) == 0:
        return None
    return (x1 + int(cols[0]), y1 + top_y1, x1 + int(cols[-1]) + 1, y1 + top_y2)


def _bubble_mask_fits_region(bmask: object, region: dict | None) -> bool:
    if not isinstance(bmask, dict) or not isinstance(region, dict):
        return False
    bbox = bmask.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return False
    try:
        mx1, my1, mx2, my2 = (int(v) for v in bbox)
        rx1, ry1, rx2, ry2 = (int(region[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return False
    rw, rh = rx2 - rx1, ry2 - ry1
    mw, mh = mx2 - mx1, my2 - my1
    return rw > 0 and rh > 0 and mw >= 0.7 * rw and mh >= 0.7 * rh


def _merge_letters_masks(old_items: list[tuple[object, object]], merged_region: dict | None):
    if not isinstance(merged_region, dict):
        return None
    try:
        rx1, ry1, rx2, ry2 = (int(merged_region[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    import numpy as np

    from app.image_io import encode_mask
    from app.mask_store import decode_mask_value

    union = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
    usable = False
    for rect_obj, mask_val in old_items:
        if isinstance(rect_obj, dict):
            try:
                x1, y1, x2, y2 = (int(rect_obj[k]) for k in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(rect_obj, (tuple, list)) and len(rect_obj) == 4:
            try:
                x1, y1, x2, y2 = (int(v) for v in rect_obj)
            except (TypeError, ValueError):
                continue
        else:
            continue
        letters = decode_mask_value(mask_val)
        if letters is None or letters.shape != (y2 - y1, x2 - x1) or not letters.any():
            continue
        r0, r1 = max(0, y1 - ry1), min(ry2 - ry1, y2 - ry1)
        c0, c1 = max(0, x1 - rx1), min(rx2 - rx1, x2 - rx1)
        if r1 <= r0 or c1 <= c0:
            continue
        ar0, ac0 = r0 - (y1 - ry1), c0 - (x1 - rx1)
        union[r0:r1, c0:c1] |= letters[
            ar0:ar0 + (r1 - r0), ac0:ac0 + (c1 - c0)].astype(np.uint8)
        usable = True
    return encode_mask(union) if usable else None


def _apply_merged_masks(
    target: dict,
    members: list[dict],
    letter_items: list[tuple[object, object]],
    merged_region: dict | None,
    *,
    pop_missing_letters: bool = True,
) -> None:
    merged_letters = _merge_letters_masks(letter_items, merged_region)
    if merged_letters is not None:
        target["letters_mask"] = merged_letters
    elif pop_missing_letters:
        target.pop("letters_mask", None)

    from app.detector.bubble_mask import merge_bubble_masks

    masks = [m["bubble_mask"] for m in members if isinstance(m.get("bubble_mask"), dict)]
    merged_bubble = merge_bubble_masks(masks) if masks else None
    if merged_bubble is not None and (
        len(masks) >= len(members) or _bubble_mask_fits_region(merged_bubble, merged_region)
    ):
        target["bubble_mask"] = merged_bubble
    else:
        target.pop("bubble_mask", None)


def set_letter_bounds(page: dict) -> None:
    from app.detector.bubble_mask import find_waist
    from app.mask_store import decode_mask_value
    from app.render.placement import ink_cluster_bounds
    from app.text_objects import source_box_ids

    boxes = {str(box.get("id")): box for box in page.get("boxes") or [] if isinstance(box, dict)}
    objs_by_id = {
        str(o.get("id")): o
        for o in page.get("text_objects") or []
        if isinstance(o, dict) and o.get("id")
    }
    for obj in page.get("text_objects") or []:
        if not isinstance(obj, dict) or obj.get("verified_balloon"):
            continue
        refs = list(source_box_ids(obj))
        for joined_id in obj.get("joined_lines") or []:
            joined_obj = objs_by_id.get(str(joined_id))
            if joined_obj is not None:
                for ref in source_box_ids(joined_obj):
                    if ref not in refs:
                        refs.append(ref)
        rects = []
        box_rects = []
        ref_boxes = []
        for ref in refs:
            box = boxes.get(ref)
            if not box:
                continue
            ref_boxes.append(box)
            try:
                x1, y1, x2, y2 = (int(box[k]) for k in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            letters = decode_mask_value(box.get("letters_mask"))
            top = None
            bmask = box.get("bubble_mask")
            if (
                letters is not None
                and letters.shape == (y2 - y1, x2 - x1)
                and letters.any()
                and isinstance(bmask, dict)
                and bmask.get("kind") == "bubble"
            ):
                waist = find_waist(bmask)
                if waist and waist.get("orientation") == "horizontal":
                    cut_y = int(waist["cut_y"])
                    candidate = _top_letter_group(letters, x1, y1)
                    rel_cut = max(0, min(letters.shape[0], cut_y - y1))
                    if candidate is not None and candidate[3] <= cut_y and letters[rel_cut:].any():
                        top = candidate
            if top is not None:
                rects.append(top)
            elif letters is not None and letters.shape == (y2 - y1, x2 - x1) and letters.any():
                # Dominant letter cluster, not every mask pixel: the box
                # also contains neighbour ink (SFX, outline, next balloon).
                bounds = ink_cluster_bounds(letters, (x1, y1))
                if bounds is not None:
                    rects.append(bounds)
                else:
                    box_rects.append((x1, y1, x2, y2))
            else:
                mask = decode_mask_value(box.get("mask"))
                bounds = (ink_cluster_bounds(mask, (x1, y1))
                          if mask is not None and mask.shape == (y2 - y1, x2 - x1) and mask.any()
                          else None)
                if bounds is not None:
                    rects.append(bounds)
                else:
                    box_rects.append((x1, y1, x2, y2))
        use = rects or box_rects
        if use:
            obj["letter_bounds"] = {"x1": min(r[0] for r in use), "y1": min(r[1] for r in use),
                                    "x2": max(r[2] for r in use), "y2": max(r[3] for r in use)}
        region = obj.get("region")
        letter_items = [(box, box.get("letters_mask")) for box in ref_boxes]
        _apply_merged_masks(obj, ref_boxes, letter_items, region, pop_missing_letters=False)

