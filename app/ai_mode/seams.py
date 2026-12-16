from __future__ import annotations

import copy
import re
import unicodedata

__all__ = ["join_stacked_lines"]

OWNER_SHARE = 0.5
LETTERING_KEYS = (
    "translation", "auto_translation", "translation_source", "translation_model", "translation_input_text",
    "typography_role", "container", "lettering_color", "enlarge", "source_cap_px", "font_ai_id",
    "font_selection_mode", "font_match", "style", "needs_review", "ocr_text_color", "ocr_color_profile", "ocr_font_size",
)


def _shifted(rect: dict, shift: int) -> dict:
    return {key: int(rect[key]) + (shift if key in ("y1", "y2") else 0) for key in ("x1", "y1", "x2", "y2")}


def _shifted_letters(value, shift: int):
    # letters_mask is stored in box-local coordinates matching obj["region"],
    # which already carries the slice y-offset; shifting rows by a page offset
    # would zero out the mask. Return a validated local copy instead.
    from app.image_io import encode_mask
    from app.mask_store import decode_mask_value

    arr = decode_mask_value(value)
    if arr is None:
        return None
    return encode_mask(arr.copy())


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
                ys, xs = letters.nonzero()
                rects.append((x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1))
            else:
                mask = decode_mask_value(box.get("mask"))
                if mask is not None and mask.shape == (y2 - y1, x2 - x1) and mask.any():
                    ys, xs = mask.nonzero()
                    rects.append((x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1))
                else:
                    box_rects.append((x1, y1, x2, y2))
        use = rects or box_rects
        if use:
            obj["letter_bounds"] = {"x1": min(r[0] for r in use), "y1": min(r[1] for r in use),
                                    "x2": max(r[2] for r in use), "y2": max(r[3] for r in use)}
        region = obj.get("region")
        letter_items = [(box, box.get("letters_mask")) for box in ref_boxes]
        _apply_merged_masks(obj, ref_boxes, letter_items, region, pop_missing_letters=False)


def _core(page: dict) -> tuple[int, int, int] | None:
    core = page.get("stitch_core")
    if not isinstance(core, dict):
        return None
    try:
        return int(core["source_y1"]), int(core["core_source_y1"]), int(core["core_source_y2"])
    except (KeyError, TypeError, ValueError):
        return None


def _rect(obj: dict, offset: int) -> tuple[int, int, int, int] | None:
    region = obj.get("region")
    if not isinstance(region, dict):
        return None
    try:
        x1, y1 = int(region["x1"]), int(region["y1"]) + offset
        x2, y2 = int(region["x2"]), int(region["y2"]) + offset
    except (KeyError, TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _source_words(obj: dict) -> list[str]:
    for key in ("source_read", "ocr_text", "auto_ocr_text"):
        words = _fold_words(obj.get(key))
        if words:
            return words
    return []


def _source_texts_agree(a: dict, b: dict) -> bool:
    words_a = _source_words(a)
    words_b = _source_words(b)
    if not words_a or not words_b:
        return True
    return bool(set(words_a) & set(words_b))


def _separate_lobes(a: dict, b: dict) -> bool:
    from app.detector.boxes import bubble_masks_are_separate_lobes

    return bubble_masks_are_separate_lobes(a.get("bubble_mask"), b.get("bubble_mask"))


def _global_bubble(obj: dict, offset: int) -> dict:
    mask = obj.get("bubble_mask")
    if not isinstance(mask, dict) or not isinstance(mask.get("bbox"), (list, tuple)) or len(mask["bbox"]) != 4:
        return obj
    x1, y1, x2, y2 = mask["bbox"]
    return {**obj, "bubble_mask": {**mask, "bbox": [x1, y1 + offset, x2, y2 + offset]}}


def _owner(pages: list, page_index: int, obj: dict, *, skip_mirrors: bool = False):
    page = pages[page_index]
    core = _core(page)
    rect = _rect(obj, core[0]) if core else None
    if rect is None:
        return None
    for other_index in (page_index - 1, page_index + 1):
        if not 0 <= other_index < len(pages):
            continue
        other = pages[other_index]
        other_core = _core(other)
        if other.get("skipped") or other_core is None or other.get("source_page") != page.get("source_page"):
            continue
        best = max(((candidate, other_rect) for candidate in other.get("text_objects") or []
                    if isinstance(candidate, dict) and not candidate.get("joined_into")
                    and not candidate.get("overlap_dropped")
                    and not (skip_mirrors and candidate.get("seam_owner"))
                    and (other_rect := _rect(candidate, other_core[0]))),
                   key=lambda item: _shared(rect, item[1]), default=None)
        if best is None or _shared(rect, best[1]) < OWNER_SHARE:
            continue
        if not _source_texts_agree(obj, best[0]):
            continue
        if _separate_lobes(_global_bubble(obj, core[0]), _global_bubble(best[0], other_core[0])):
            continue
        center = (min(rect[1], best[1][1]) + max(rect[3], best[1][3])) / 2
        if other_core[1] <= center < other_core[2]:
            return other_index, best[0]
    return None


def create_seam_mirrors(manifest: dict) -> list[tuple[int, str]]:
    from app.region_policy import text_object_in_preserve_region
    from app.text_objects import DEFAULT_TEXT_OBJECT_STYLE, auto_object_id, source_box_ids

    pages = manifest.get("pages") or []
    created: list[tuple[int, str]] = []
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        covered = {ref for obj in page.get("text_objects") or [] if isinstance(obj, dict)
                   for ref in source_box_ids(obj)}
        by_owner: dict[tuple[int, str], tuple[dict, dict, dict]] = {}
        for box in page.get("boxes") or []:
            if not isinstance(box, dict) or not box.get("overlap_context_only") or box.get("removed"):
                continue
            box_id = str(box.get("id") or "")
            if not box_id or box_id in covered:
                continue
            try:
                region = {"x1": int(box["x1"]), "y1": int(box["y1"]),
                          "x2": int(box["x2"]), "y2": int(box["y2"])}
            except (KeyError, TypeError, ValueError):
                continue
            if region["x2"] <= region["x1"] or region["y2"] <= region["y1"]:
                continue
            found = _owner(
                pages,
                page_index,
                {
                    "region": region,
                    "ocr_text": str(box.get("ocr_text") or ""),
                    "bubble_mask": box.get("bubble_mask"),
                },
                skip_mirrors=True,
            )
            if found is None:
                continue
            owner_page, owner = found
            if owner.get("source_missing") or text_object_in_preserve_region(pages[owner_page], owner):
                continue
            key = (owner_page, str(owner.get("id")))
            if key in by_owner:
                prev_region = by_owner[key][2]
                if _area((region["x1"], region["y1"], region["x2"], region["y2"])) <= _area(
                    (prev_region["x1"], prev_region["y1"], prev_region["x2"], prev_region["y2"])
                ):
                    continue
            by_owner[key] = (box, owner, region)
        for (owner_page, owner_id), (box, owner, region) in by_owner.items():
            box_id = str(box.get("id"))
            ocr_text = str(box.get("ocr_text") or "")
            mirror = {
                "id": auto_object_id(box_id),
                "shape": "rectangle",
                "region": copy.deepcopy(region),
                "source_boxes": [box_id],
                "ocr_text": ocr_text,
                "translation": "",
                "style": dict(DEFAULT_TEXT_OBJECT_STYLE),
                "font_selection_mode": "auto",
                "font_match": None,
                "font_ai_id": None,
                "origin": "detector",
                "auto_generated": True,
                "auto_geometry": copy.deepcopy(region),
                "auto_ocr_text": ocr_text,
                "seam_owner": {"page": owner_page, "id": owner_id},
            }
            for color_key in ("ocr_text_color", "ocr_color_profile"):
                if box.get(color_key):
                    mirror[color_key] = copy.deepcopy(box[color_key])
            page.setdefault("text_objects", []).append(mirror)
            created.append((page_index, auto_object_id(box_id)))
    return created


_WORD_SEPARATORS = ".,;:!?\"'“”‘’…()[]{}—–-"
_WORD_SEP_TABLE = str.maketrans({c: " " for c in _WORD_SEPARATORS})
_WORD_TOKEN_RE = re.compile(r"[^\s" + re.escape(_WORD_SEPARATORS) + r"]+")
_LEADING_STRIP_CHARS = " \t\r\n" + _WORD_SEPARATORS


def _norm_words(text: str) -> list[str]:
    lowered = " ".join(str(text or "").split()).lower()
    return lowered.translate(_WORD_SEP_TABLE).split()


def _trim_leading_words(text: str, count: int) -> str:
    if count <= 0:
        return text
    matches = list(_WORD_TOKEN_RE.finditer(text))
    if len(matches) <= count:
        return ""
    rest = text[matches[count - 1].end():].lstrip(_LEADING_STRIP_CHARS)
    for i, ch in enumerate(rest):
        if ch.isalpha():
            return rest[:i] + ch.upper() + rest[i + 1:]
    return rest


def _dup_stacked(upper_rect, lower_rect) -> bool:
    h = min(upper_rect[3] - upper_rect[1], lower_rect[3] - lower_rect[1])
    min_w = min(upper_rect[2] - upper_rect[0], lower_rect[2] - lower_rect[0])
    if h <= 0 or min_w <= 0:
        return False
    gap = lower_rect[1] - upper_rect[3]
    across = min(upper_rect[2], lower_rect[2]) - max(upper_rect[0], lower_rect[0])
    return -STACK_TUCK * h <= gap <= STACK_GAP * h and across >= STACK_OVERLAP * min_w


def drop_duplicated_leading_text(manifest: dict) -> list[int]:
    pages = manifest.get("pages") or []
    changed: list[int] = []
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        objs = [obj for obj in page.get("text_objects") or []
                if isinstance(obj, dict) and not obj.get("joined_into")
                and not obj.get("overlap_dropped") and not obj.get("source_missing")
                and str(obj.get("translation") or "").strip()
                and _rect(obj, 0) is not None]
        objs.sort(key=lambda obj: (_rect(obj, 0)[1], _rect(obj, 0)[0]))
        for lower_index, lower in enumerate(objs):
            lower_words = _norm_words(lower.get("translation"))
            if len(lower_words) < 4:
                continue
            lower_rect = _rect(lower, 0)
            lower_speaker = str(lower.get("speaker") or "").strip().lower()
            lower_verified = bool(lower.get("verified_balloon"))
            for upper in objs[:lower_index]:
                upper_speaker = str(upper.get("speaker") or "").strip().lower()
                if lower_speaker and upper_speaker and lower_speaker != upper_speaker:
                    continue
                upper_words = _norm_words(upper.get("translation"))
                if len(upper_words) < 3:
                    continue
                upper_rect = _rect(upper, 0)
                stacked = _dup_stacked(upper_rect, lower_rect)
                if not stacked:
                    # Allow adjacent/diagonal double-lobe bubbles within tight proximity.
                    dx = max(0, max(upper_rect[0], lower_rect[0]) - min(upper_rect[2], lower_rect[2]))
                    dy = max(0, max(upper_rect[1], lower_rect[1]) - min(upper_rect[3], lower_rect[3]))
                    if max(dx, dy) > (20 if lower_verified else 48):
                        continue
                if lower_verified:
                    u_bmask = upper.get("bubble_mask")
                    l_bmask = lower.get("bubble_mask")
                    if (
                        isinstance(u_bmask, dict) and u_bmask.get("kind") == "bubble"
                        and isinstance(l_bmask, dict) and l_bmask.get("kind") == "bubble"
                        and isinstance(u_bmask.get("bbox"), (list, tuple)) and len(u_bmask["bbox"]) == 4
                        and isinstance(l_bmask.get("bbox"), (list, tuple)) and len(l_bmask["bbox"]) == 4
                    ):
                        ux1, uy1, ux2, uy2 = (int(v) for v in u_bmask["bbox"])
                        lx1, ly1, lx2, ly2 = (int(v) for v in l_bmask["bbox"])
                        bdx = max(0, max(ux1, lx1) - min(ux2, lx2))
                        bdy = max(0, max(uy1, ly1) - min(uy2, ly2))
                        if max(bdx, bdy) > 16:
                            continue
                # Match either full prefix of upper or longest suffix-prefix overlap.
                # For verified_balloon lobes, require >= 5 repeated words so legitimate short
                # repeated sentences (e.g. "Tôi hiểu rồi.") across separate lobes stay intact.
                min_overlap = 5 if lower_verified else 3
                overlap_n = 0
                if len(upper_words) < len(lower_words) and lower_words[:len(upper_words)] == upper_words:
                    overlap_n = len(upper_words)
                else:
                    max_k = min(len(upper_words), len(lower_words) - 1)
                    for k in range(max_k, min_overlap - 1, -1):
                        if upper_words[-k:] == lower_words[:k]:
                            overlap_n = k
                            break
                if overlap_n < min_overlap:
                    continue
                trimmed = _trim_leading_words(str(lower.get("translation")), overlap_n)
                if not trimmed or _norm_words(trimmed) == lower_words:
                    continue
                old = str(lower.get("translation") or "")
                lower["translation"] = trimmed
                if str(lower.get("auto_translation") or "") == old:
                    lower["auto_translation"] = trimmed
                lower_words = _norm_words(trimmed)
                if page_index not in changed:
                    changed.append(page_index)
                if len(lower_words) < 4:
                    break
    return changed


def seam_mirror_ids(manifest: dict, page_index: int) -> set[str]:
    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
        return set()
    return {str(obj["id"]) for obj in pages[page_index].get("text_objects") or []
            if isinstance(obj, dict) and obj.get("id") and not obj.get("joined_into")
            and _owner(pages, page_index, obj) is not None}


def sync_seam_mirrors(manifest: dict) -> list[int]:
    from app.detector.bubble_mask import shift_bubble_mask

    pages = manifest.get("pages") or []
    changed: list[int] = []
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        core = _core(page)
        for obj in page.get("text_objects") or []:
            if not isinstance(obj, dict) or obj.get("joined_into") or obj.get("overlap_dropped"):
                continue
            found = _owner(pages, page_index, obj)
            if found is None or not str(found[1].get("translation") or "").strip():
                continue
            owner_page, owner = found
            shift = _core(pages[owner_page])[0] - core[0]
            region = _shifted(owner["region"], shift)
            # Mirror the owner's lettering verbatim. A synchronisation pass must
            # not re-filter content: the translation stage already gated the
            # owner's text, and rewriting it here can drop names, terms or
            # manually edited lines without any language gate applying.
            update = {key: copy.deepcopy(owner[key]) for key in LETTERING_KEYS if key in owner}
            if isinstance(owner.get("letter_bounds"), dict):
                try:
                    update["letter_bounds"] = _shifted(owner["letter_bounds"], shift)
                except (KeyError, TypeError, ValueError):
                    pass
            if isinstance(owner.get("bubble_mask"), dict):
                shifted_bmask = shift_bubble_mask(owner["bubble_mask"], 0, shift)
                if shifted_bmask is not None:
                    update["bubble_mask"] = shifted_bmask
            if owner.get("letters_mask"):
                shifted_letters = _shifted_letters(owner["letters_mask"], shift)
                if shifted_letters is not None:
                    update["letters_mask"] = shifted_letters
            stale = [key for key in LETTERING_KEYS + ("letter_bounds", "bubble_mask", "letters_mask") if key in obj and key not in update]
            if all(obj.get(key) == value for key, value in update.items()) and not stale and obj.get("region") == region:
                continue
            obj.update(update)
            for key in stale:
                obj.pop(key)
            obj["region"] = region
            obj.pop("ocr_text_region", None)
            obj["seam_owner"] = {"page": owner_page, "id": str(owner.get("id"))}
            if page_index not in changed:
                changed.append(page_index)
    return changed


OVERLAP_KEEP = 0.5


def _letter_rect(obj: dict) -> tuple[int, int, int, int] | None:
    bounds = obj.get("letter_bounds")
    if isinstance(bounds, dict):
        try:
            rect = (int(bounds["x1"]), int(bounds["y1"]), int(bounds["x2"]), int(bounds["y2"]))
        except (KeyError, TypeError, ValueError):
            rect = None
        if rect is not None and rect[2] > rect[0] and rect[3] > rect[1]:
            return rect
    return _rect(obj, 0)


def _fold_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", str(text or "")).lower()
    folded = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in folded)
    return folded.split()


def _translations_duplicate(a: str, b: str) -> bool:
    words_a, words_b = _fold_words(a), _fold_words(b)
    if not words_a or not words_b:
        return False
    short, long = sorted((words_a, words_b), key=len)
    n = len(short)
    if short == long:
        return n >= 3
    # Only a contiguous containment proves a repeated line. A subsequence match
    # can drop a negation ("sẽ không tha" vs "sẽ tha") and delete a sentence
    # whose meaning is the opposite of the keeper's.
    if n >= 4 and any(long[i:i + n] == short for i in range(len(long) - n + 1)):
        return True
    return False


def _union_rect(a: dict | None, b: dict | None) -> dict | None:
    if not isinstance(a, dict):
        return dict(b) if isinstance(b, dict) else None
    if not isinstance(b, dict):
        return dict(a)
    try:
        return {"x1": min(int(a["x1"]), int(b["x1"])), "y1": min(int(a["y1"]), int(b["y1"])),
                "x2": max(int(a["x2"]), int(b["x2"])), "y2": max(int(a["y2"]), int(b["y2"]))}
    except (KeyError, TypeError, ValueError):
        return dict(a)


def _regions_touch(a: dict | None, b: dict | None, gap_px: int = 8) -> bool:
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    try:
        ax1, ay1, ax2, ay2 = (int(a[k]) for k in ("x1", "y1", "x2", "y2"))
        bx1, by1, bx2, by2 = (int(b[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return False
    gap_x = max(bx1 - ax2, ax1 - bx2)
    gap_y = max(by1 - ay2, ay1 - by2)
    return gap_x <= gap_px and gap_y <= gap_px


def drop_overlapping_letters(manifest: dict) -> list[tuple[int, str]]:
    dropped = []
    for page_index, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        objects = [obj for obj in page.get("text_objects") or [] if isinstance(obj, dict)
                   and str(obj.get("translation") or "").strip() and _letter_rect(obj) is not None
                   and not obj.get("seam_owner")]
        objects.sort(key=lambda obj: (not obj.get("verified_balloon"), -_area(_letter_rect(obj))))
        kept: list[dict] = []
        for obj in objects:
            rect = _letter_rect(obj)
            if obj.get("verified_balloon"):
                # Drop exact duplicates occupying the same spot on the same bubble (not separate lobes).
                exact_dup = next(
                    (other for other in kept
                     if _shared(rect, _letter_rect(other)) >= 0.75
                     and not _separate_lobes(obj, other)
                     and _norm_words(obj.get("translation")) == _norm_words(other.get("translation"))),
                    None,
                )
                if exact_dup is not None:
                    obj["overlap_dropped_translation"] = obj["translation"]
                    obj["overlap_keeper_id"] = str(exact_dup["id"])
                    obj["translation"] = ""
                    obj["overlap_dropped"] = True
                    dropped.append((page_index, str(obj.get("id"))))
                else:
                    kept.append(obj)
                continue
            overlapped = [other for other in kept
                          if _shared(rect, _letter_rect(other)) >= OVERLAP_KEEP]
            obj_words = _norm_words(obj.get("translation"))
            dup_of = next((other for other in overlapped
                           if _translations_duplicate(str(obj.get("translation") or ""),
                                                      str(other.get("translation") or ""))
                           or (
                               bool(obj_words)
                               and _rect_iou(rect, _letter_rect(other)) >= 0.55
                               and not _separate_lobes(obj, other)
                               and obj_words == _norm_words(other.get("translation"))
                           )), None)
            if dup_of is None:
                # Drop tiny non-balloon stray boxes sitting within 32px of a much larger verified bubble
                # with exact matching text (or >= 3-word exact phrase containment).
                obj_area = _area(rect)
                if obj_words:
                    for other in kept:
                        if not other.get("verified_balloon"):
                            continue
                        o_rect = _letter_rect(other)
                        if _area(o_rect) < 4 * obj_area:
                            continue
                        dx = max(0, max(rect[0], o_rect[0]) - min(rect[2], o_rect[2]))
                        dy = max(0, max(rect[1], o_rect[1]) - min(rect[3], o_rect[3]))
                        if max(dx, dy) > 32:
                            continue
                        other_words = _norm_words(other.get("translation"))
                        if obj_words == other_words or (
                            len(obj_words) >= 3 and len(obj_words) <= len(other_words)
                            and any(other_words[i:i + len(obj_words)] == obj_words
                                    for i in range(len(other_words) - len(obj_words) + 1))
                        ):
                            dup_of = other
                            break
            has_source_text = bool(
                str(obj.get("ocr_text") or "").strip()
                or str(obj.get("source_read") or "").strip()
            )
            if dup_of is None and len(obj_words) >= 5 and not has_source_text:
                # Guard against D2 ghost duplicates where a long (>=5-word) translation is copied onto
                # a disjoint false-positive box with no OCR/Vision source text inside the same slice.
                for other in kept:
                    if _norm_words(other.get("translation")) != obj_words:
                        continue
                    keeper_has_evidence = (
                        bool(other.get("verified_balloon"))
                        or bool(str(other.get("ocr_text") or "").strip())
                        or bool(str(other.get("source_read") or "").strip())
                        or str(other.get("container") or "").lower() in ("box", "bubble", "screen")
                        or _area(_letter_rect(other)) >= 1.5 * _area(rect)
                    )
                    if keeper_has_evidence:
                        dup_of = other
                        break
            if dup_of is not None:
                obj["overlap_dropped_translation"] = obj["translation"]
                obj["overlap_keeper_id"] = str(dup_of["id"])
                obj["translation"] = ""
                obj["overlap_dropped"] = True
                dropped.append((page_index, str(obj.get("id"))))
                if (not dup_of.get("verified_balloon") and _regions_touch(dup_of.get("region"), obj.get("region"))
                        and not _separate_lobes(dup_of, obj)):
                    letter_items = [
                        (dup_of.get("region"), dup_of.get("letters_mask")),
                        (obj.get("region"), obj.get("letters_mask")),
                    ]
                    merged_region = _union_rect(dup_of.get("region"), obj.get("region"))
                    if merged_region is not None:
                        dup_of["region"] = merged_region
                        if dup_of.get("auto_generated") and not dup_of.get("geometry_overridden"):
                            dup_of["auto_geometry"] = dict(merged_region)
                    merged_bounds = _union_rect(dup_of.get("letter_bounds"), obj.get("letter_bounds"))
                    if merged_bounds is not None:
                        dup_of["letter_bounds"] = merged_bounds
                    else:
                        dup_of.pop("letter_bounds", None)
                    dup_of.pop("ocr_text_region", None)
                    dup_of["overlap_merged"] = True
                    _apply_merged_masks(dup_of, [dup_of, obj], letter_items, merged_region)
            else:
                kept.append(obj)
    return dropped


def _same_bubble(a: dict, b: dict) -> bool:
    """True when both objects claim the same verified bubble (not separate lobes)."""
    if _separate_lobes(a, b):
        return False
    ma, mb = a.get("bubble_mask"), b.get("bubble_mask")
    if not (isinstance(ma, dict) and isinstance(mb, dict)):
        return False
    if ma.get("kind") != "bubble" or mb.get("kind") != "bubble":
        return False
    ba, bb = ma.get("bbox"), mb.get("bbox")
    if not (isinstance(ba, (list, tuple)) and isinstance(bb, (list, tuple))
            and len(ba) == 4 and len(bb) == 4):
        return False
    try:
        ra = tuple(int(v) for v in ba)
        rb = tuple(int(v) for v in bb)
    except (TypeError, ValueError):
        return False
    return _shared(ra, rb) >= 0.5


_REPEATED_TOKEN_RE = re.compile(r"^(.{1,3})\1{2,}$")


def _is_repeated_token(word: str) -> bool:
    """Laughter/SFX tokens built from a repeated syllable (hahaha, hehehe)."""
    return len(word) >= 6 and bool(_REPEATED_TOKEN_RE.match(word))


def _text_duplicate_kind(a_text: str, b_text: str) -> str | None:
    """I-T2 text match: exact duplicate or long-tail duplicate.

    Returns ``"exact"``, ``"tail"`` or None. A tail duplicate means the
    shorter text is the suffix of the longer one (>= 3 words, or a single
    repeated laughter token such as HAHAHAHA split across two objects, or
    a >= 8-char suffix) — the Star HAHAHAHA split shape.
    """
    words_a, words_b = _norm_words(a_text), _norm_words(b_text)
    if not words_a or not words_b:
        return None
    if words_a == words_b:
        return "exact"
    short, long = sorted((words_a, words_b), key=len)
    if len(short) >= 3 and long[-len(short):] == short:
        return "tail"
    if len(short) == 1 and _is_repeated_token(short[0]):
        last = long[-1]
        if last == short[0] or last.startswith(short[0]) or (short[0].startswith(last) and _is_repeated_token(last)):
            return "tail"
    joined_short = " ".join(short)
    joined_long = " ".join(long)
    if len(joined_short) >= 8 and joined_long.endswith(joined_short):
        return "tail"
    return None


def enforce_overlap_text_invariant(manifest: dict) -> list[tuple[int, str]]:
    """I-T2: no duplicate text on overlapping boxes.

    Two objects on one page whose letter rects overlap (IoU > 0) or that
    share one bubble must not carry the same text twice (exact duplicate
    or long-tail duplicate). The keeper is chosen by bubble ownership
    (verified balloon first, then larger letter area); the loser is
    dropped with an explicit disposition and lends its geometry to the
    keeper when they share a bubble or touch. Seam mirrors, joined lines
    and separate lobes of a double bubble are never dropped here.
    """
    dropped: list[tuple[int, str]] = []
    for page_index, page in enumerate(manifest.get("pages") or []):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        objects = [
            obj for obj in page.get("text_objects") or []
            if isinstance(obj, dict)
            and str(obj.get("translation") or "").strip()
            and not obj.get("joined_into")
            and not obj.get("overlap_dropped")
            and not obj.get("source_missing")
            and not obj.get("seam_owner")
            and _letter_rect(obj) is not None
        ]
        # Keeper: bubble owner first (verified balloon), then reading
        # order — the first lettering of a bubble owns its text.
        objects.sort(key=lambda obj: (
            not obj.get("verified_balloon"),
            _letter_rect(obj)[1],
            _letter_rect(obj)[0],
            -_area(_letter_rect(obj)),
            str(obj.get("id") or ""),
        ))
        kept: list[dict] = []
        for obj in objects:
            rect = _letter_rect(obj)
            dup_of = None
            dup_kind = None
            for other in kept:
                other_rect = _letter_rect(other)
                if _separate_lobes(obj, other):
                    continue
                overlaps = _rect_iou(rect, other_rect) > 0
                same_bubble = _same_bubble(obj, other)
                if not overlaps and not same_bubble:
                    continue
                kind = _text_duplicate_kind(
                    str(obj.get("translation") or ""),
                    str(other.get("translation") or ""),
                )
                if kind is None:
                    continue
                # Exact duplicates with disjoint letters need a shared
                # bubble plus a non-trivial text (>= 3 words): two lobes
                # the mask failed to separate can legitimately repeat a
                # short interjection.
                if kind == "exact" and not overlaps:
                    if not same_bubble or len(_norm_words(obj.get("translation"))) < 3:
                        continue
                dup_of, dup_kind = other, kind
                break
            if dup_of is None:
                kept.append(obj)
                continue
            if dup_kind == "tail" and len(_norm_words(obj.get("translation"))) > len(
                _norm_words(dup_of.get("translation"))
            ):
                # The complete line owns the bubble; the earlier fragment
                # (e.g. a split HAHAHAHA) is the duplicate.
                kept.remove(dup_of)
                dup_of, obj = obj, dup_of
                kept.append(dup_of)
            obj["overlap_dropped_translation"] = obj["translation"]
            obj["overlap_keeper_id"] = str(dup_of.get("id") or "")
            obj["overlap_disposition"] = f"i_t2_{dup_kind}_duplicate"
            obj["translation"] = ""
            obj["overlap_dropped"] = True
            dropped.append((page_index, str(obj.get("id") or "")))
            if _same_bubble(dup_of, obj) or _regions_touch(dup_of.get("region"), obj.get("region")):
                letter_items = [
                    (dup_of.get("region"), dup_of.get("letters_mask")),
                    (obj.get("region"), obj.get("letters_mask")),
                ]
                merged_region = _union_rect(dup_of.get("region"), obj.get("region"))
                if merged_region is not None:
                    dup_of["region"] = merged_region
                    if dup_of.get("auto_generated") and not dup_of.get("geometry_overridden"):
                        dup_of["auto_geometry"] = dict(merged_region)
                merged_bounds = _union_rect(dup_of.get("letter_bounds"), obj.get("letter_bounds"))
                if merged_bounds is not None:
                    dup_of["letter_bounds"] = merged_bounds
                dup_of.pop("ocr_text_region", None)
                dup_of["overlap_merged"] = True
                _apply_merged_masks(dup_of, [dup_of, obj], letter_items, merged_region)
    return dropped


def _area(rect) -> int:
    return max(1, max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1]))


def _shared(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / min(_area(a), _area(b))


def _rect_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = _area(a) + _area(b) - inter
    return inter / max(1, union)


STACK_GAP = 0.2
STACK_TUCK = 0.5
STACK_OVERLAP = 0.5
STACK_CENTRE = 0.15
STACK_LETTER_GAP = 0.75


def _letters_continue(upper: dict, lower: dict) -> bool:
    a, b = upper.get("letter_bounds"), lower.get("letter_bounds")
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return True
    try:
        gap = int(b["y1"]) - int(a["y2"])
        shorter = min(int(a["y2"]) - int(a["y1"]), int(b["y2"]) - int(b["y1"]))
    except (KeyError, TypeError, ValueError):
        return True
    return shorter <= 0 or gap <= STACK_LETTER_GAP * shorter


def _stacked(upper, lower) -> bool:
    h = min(upper[3] - upper[1], lower[3] - lower[1])
    min_w = min(upper[2] - upper[0], lower[2] - lower[0])
    if h <= 0 or min_w <= 0:
        return False
    gap = lower[1] - upper[3]
    across = min(upper[2], lower[2]) - max(upper[0], lower[0])
    wider = max(upper[2] - upper[0], lower[2] - lower[0])
    offset = abs((upper[0] + upper[2]) - (lower[0] + lower[2])) / 2
    return (-STACK_TUCK * h <= gap <= STACK_GAP * h and offset <= STACK_CENTRE * wider
            and across >= STACK_OVERLAP * min_w)


def join_stacked_lines(manifest: dict, page_indices: list[int]) -> int:
    pages = manifest.get("pages") or []
    joined = 0
    for page_index in page_indices:
        if not 0 <= page_index < len(pages):
            continue
        page = pages[page_index]
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        lines = sorted((obj for obj in page.get("text_objects") or []
                        if isinstance(obj, dict) and obj.get("id") and not obj.get("source_missing")
                        and not obj.get("verified_balloon")
                        and str(obj.get("typography_role") or "").lower() != "sfx"
                        and str(obj.get("vision_kind") or "").lower() not in ("sfx", "fragment")
                        and not obj.get("joined_into") and not str(obj.get("translation") or "").strip()
                        and _rect(obj, 0) is not None),
                       key=lambda obj: (_rect(obj, 0)[1], _rect(obj, 0)[0]))
        group = list(range(len(lines)))

        def root(i: int) -> int:
            while group[i] != i:
                group[i] = group[group[i]]
                i = group[i]
            return i

        for i, upper in enumerate(lines):
            for j in range(i + 1, len(lines)):
                a, b = _rect(upper, 0), _rect(lines[j], 0)
                pair = sorted(((a, upper), (b, lines[j])), key=lambda item: item[0][1])
                ca = str(pair[0][1].get("container") or "").lower()
                cb = str(pair[1][1].get("container") or "").lower()
                if ca != cb and ("free" in (ca, cb) or "bubble" in (ca, cb)):
                    continue
                if (_stacked(pair[0][0], pair[1][0]) and _letters_continue(pair[0][1], pair[1][1])
                        and not _separate_lobes(pair[0][1], pair[1][1])):
                    group[root(j)] = root(i)
        blocks: dict[int, list[dict]] = {}
        for i, obj in enumerate(lines):
            blocks.setdefault(root(i), []).append(obj)
        for block in blocks.values():
            if len(block) < 2:
                continue
            rects = [_rect(obj, 0) for obj in block]
            top = block[0]
            letter_items = [(obj.get("region"), obj.get("letters_mask")) for obj in block]
            merged_region = {"x1": min(r[0] for r in rects), "y1": min(r[1] for r in rects),
                             "x2": max(r[2] for r in rects), "y2": max(r[3] for r in rects)}
            top["region"] = merged_region
            top["auto_geometry"] = dict(merged_region)
            existing_joined = [str(j_id) for j_id in (top.get("joined_lines") or []) if j_id is not None]
            top["joined_lines"] = list(dict.fromkeys(
                existing_joined + [str(obj["id"]) for obj in block[1:]]
            ))
            merged_sources = list(dict.fromkeys(
                str(ref) for obj in block for ref in (obj.get("source_boxes") or []) if ref is not None
            ))
            if merged_sources:
                top["source_boxes"] = merged_sources
            ocr_parts = [str(obj.get("ocr_text") or "").strip() for obj in block if str(obj.get("ocr_text") or "").strip()]
            if ocr_parts:
                top["ocr_text"] = "\n".join(ocr_parts)
            auto_ocr_parts = [str(obj.get("auto_ocr_text") or "").strip() for obj in block if str(obj.get("auto_ocr_text") or "").strip()]
            if auto_ocr_parts:
                top["auto_ocr_text"] = "\n".join(auto_ocr_parts)
            caps = [
                float(obj["source_cap_px"])
                for obj in block
                if isinstance(obj.get("source_cap_px"), (int, float)) and float(obj["source_cap_px"]) > 0
            ]
            if caps:
                caps_sorted = sorted(caps)
                top["source_cap_px"] = int(round(caps_sorted[len(caps_sorted) // 2]))
            top.pop("ocr_text_region", None)
            _apply_merged_masks(top, block, letter_items, merged_region)
            bounds = [obj.get("letter_bounds") for obj in block]
            if all(isinstance(b, dict) for b in bounds):
                try:
                    parsed = [
                        (int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"]))
                        for b in bounds
                    ]
                except (KeyError, TypeError, ValueError):
                    top.pop("letter_bounds", None)
                else:
                    top["letter_bounds"] = {
                        "x1": min(b[0] for b in parsed),
                        "y1": min(b[1] for b in parsed),
                        "x2": max(b[2] for b in parsed),
                        "y2": max(b[3] for b in parsed),
                    }
            else:
                top.pop("letter_bounds", None)
            for obj in block[1:]:
                obj["joined_into"] = str(top["id"])
                obj["translation"] = ""
            joined += len(block) - 1
    return joined
