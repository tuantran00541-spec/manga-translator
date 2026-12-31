"""Cross-slice seam mirror creation, sync, and duplicated-leading-text cleanup."""
from __future__ import annotations

import copy
import re
import unicodedata

from app.ai_mode.seam_overlap import _area, _fold_words, _rect_iou, _shared

OWNER_SHARE = 0.5
STACK_GAP = 0.2
STACK_TUCK = 0.5
STACK_OVERLAP = 0.5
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


def _neighbor_candidates(pages: list, page_index: int, other_index: int,
                         *, skip_mirrors: bool = False):
    """(candidate, rect) pairs on a neighbor page eligible as seam owner."""
    page = pages[page_index]
    other = pages[other_index]
    other_core = _core(other)
    if other.get("skipped") or other_core is None or other.get("source_page") != page.get("source_page"):
        return None
    pairs = []
    for candidate in other.get("text_objects") or []:
        if not isinstance(candidate, dict) or candidate.get("joined_into") \
                or candidate.get("overlap_dropped") \
                or (skip_mirrors and candidate.get("seam_owner")):
            continue
        other_rect = _rect(candidate, other_core[0])
        if other_rect is not None:
            pairs.append((candidate, other_rect))
    return other_core, pairs


def _owner(pages: list, page_index: int, obj: dict, *, skip_mirrors: bool = False,
           candidates_cache: dict | None = None):
    page = pages[page_index]
    core = _core(page)
    rect = _rect(obj, core[0]) if core else None
    if rect is None:
        return None
    for other_index in (page_index - 1, page_index + 1):
        if not 0 <= other_index < len(pages):
            continue
        cache_key = (page_index, other_index, skip_mirrors)
        if candidates_cache is not None and cache_key in candidates_cache:
            found_candidates = candidates_cache[cache_key]
        else:
            found_candidates = _neighbor_candidates(
                pages, page_index, other_index, skip_mirrors=skip_mirrors)
            if candidates_cache is not None:
                candidates_cache[cache_key] = found_candidates
        if found_candidates is None:
            continue
        other_core, pairs = found_candidates
        best = max(pairs, key=lambda item: _shared(rect, item[1]), default=None)
        if best is None or _shared(rect, best[1]) < OWNER_SHARE:
            continue
        if not _source_texts_agree(obj, best[0]):
            continue
        # When both objects lack OCR/source_read (e.g. pre-Pass-1 fast-detect),
        # require tighter geometry agreement so distinct adjacent bubbles near
        # a seam are never falsely paired as mirror/owner.
        if not _source_words(obj) and not _source_words(best[0]):
            if _shared(rect, best[1]) < 0.75 or _rect_iou(rect, best[1]) < 0.55:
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
        # Precompute rect/words/speaker once per object; the pair loop
        # must not recompute normalized words in its inner iterations.
        records = [
            {
                "obj": obj,
                "rect": _rect(obj, 0),
                "words": _norm_words(obj.get("translation")),
                "speaker": str(obj.get("speaker") or "").strip().lower(),
            }
            for obj in objs
        ]
        records.sort(key=lambda rec: (rec["rect"][1], rec["rect"][0]))
        for lower_index, lower_rec in enumerate(records):
            lower = lower_rec["obj"]
            lower_words = lower_rec["words"]
            if len(lower_words) < 4:
                continue
            lower_rect = lower_rec["rect"]
            lower_speaker = lower_rec["speaker"]
            lower_verified = bool(lower.get("verified_balloon"))
            for upper_rec in records[:lower_index]:
                upper = upper_rec["obj"]
                upper_speaker = upper_rec["speaker"]
                if lower_speaker and upper_speaker and lower_speaker != upper_speaker:
                    continue
                upper_words = upper_rec["words"]
                if len(upper_words) < 3:
                    continue
                upper_rect = upper_rec["rect"]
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
                lower_rec["words"] = lower_words
                if page_index not in changed:
                    changed.append(page_index)
                if len(lower_words) < 4:
                    break
    return changed


def seam_mirror_ids(manifest: dict, page_index: int) -> set[str]:
    pages = manifest.get("pages") or []
    if not 0 <= page_index < len(pages) or not isinstance(pages[page_index], dict):
        return set()
    cache: dict = {}
    return {str(obj["id"]) for obj in pages[page_index].get("text_objects") or []
            if isinstance(obj, dict) and obj.get("id") and not obj.get("joined_into")
            and _owner(pages, page_index, obj, candidates_cache=cache) is not None}


def sync_seam_mirrors(manifest: dict) -> list[int]:
    from app.detector.bubble_mask import shift_bubble_mask

    pages = manifest.get("pages") or []
    changed: list[int] = []
    candidates_cache: dict = {}
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        core = _core(page)
        for obj in page.get("text_objects") or []:
            if not isinstance(obj, dict) or obj.get("joined_into") or obj.get("overlap_dropped"):
                continue
            found = _owner(pages, page_index, obj, candidates_cache=candidates_cache)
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

