"""Post-translate overlap deduplication and overlap-text invariant enforcement."""
from __future__ import annotations

import re
import unicodedata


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


def _separate_lobes(a: dict, b: dict) -> bool:
    ma, mb = a.get("bubble_mask"), b.get("bubble_mask")
    if not (isinstance(ma, dict) and isinstance(mb, dict)):
        return False
    return ma.get("kind") == "bubble" and mb.get("kind") == "bubble" and ma.get("bbox") != mb.get("bbox")


def _norm_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", str(text or "")).lower())
    return [w for w in cleaned.split() if w]


def _apply_merged_masks(*args, **kwargs):
    from app.ai_mode.seams import _apply_merged_masks as _fn
    return _fn(*args, **kwargs)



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


def _bubble_bboxes_overlap(a: dict, b: dict) -> bool:
    """True when both objects carry bubble-mask bboxes that intersect.

    A shared bubble (``_same_bubble``) requires bbox overlap >= 0.5, so
    disjoint or missing bboxes rule it out without the full check.
    """
    ma, mb = a.get("bubble_mask"), b.get("bubble_mask")
    if not isinstance(ma, dict) or not isinstance(mb, dict):
        return False
    ba, bb = ma.get("bbox"), mb.get("bbox")
    if not (isinstance(ba, (list, tuple)) and isinstance(bb, (list, tuple))
            and len(ba) == 4 and len(bb) == 4):
        return False
    try:
        ax1, ay1, ax2, ay2 = (int(v) for v in ba)
        bx1, by1, bx2, by2 = (int(v) for v in bb)
    except (TypeError, ValueError):
        return False
    return min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)



def _text_duplicate_kind_words(words_a: list[str], words_b: list[str]) -> str | None:
    """I-T2 text match on precomputed normalized words: exact or
    long-tail duplicate (shorter is the suffix of the longer, >= 3
    words, a repeated laughter token, or a >= 8-char suffix)."""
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
        # Rects/words are precomputed once per object; the pair loop
        # must not recompute them per comparison.
        records = [
            {"obj": obj, "rect": _letter_rect(obj),
             "words": _norm_words(obj.get("translation"))}
            for obj in objects
        ]
        records.sort(key=lambda rec: (
            not rec["obj"].get("verified_balloon"),
            rec["rect"][1],
            rec["rect"][0],
            -_area(rec["rect"]),
            str(rec["obj"].get("id") or ""),
        ))
        kept: list[dict] = []
        for rec in records:
            obj = rec["obj"]
            rect = rec["rect"]
            words = rec["words"]
            dup_rec = None
            dup_kind = None
            for other_rec in kept:
                other = other_rec["obj"]
                other_rect = other_rec["rect"]
                overlaps = _rect_iou(rect, other_rect) > 0
                if not overlaps:
                    # Cheap prefilter: disjoint letters can only match
                    # via a shared bubble, which needs overlapping
                    # bubble-mask bboxes.
                    if not _bubble_bboxes_overlap(obj, other):
                        continue
                if _separate_lobes(obj, other):
                    continue
                same_bubble = _same_bubble(obj, other)
                if not overlaps and not same_bubble:
                    continue
                kind = _text_duplicate_kind_words(words, other_rec["words"])
                if kind is None:
                    continue
                # Exact duplicates with disjoint letters need a shared
                # bubble plus a non-trivial text (>= 3 words): two lobes
                # the mask failed to separate can legitimately repeat a
                # short interjection.
                if kind == "exact" and not overlaps:
                    if not same_bubble or len(words) < 3:
                        continue
                dup_rec, dup_kind = other_rec, kind
                break
            if dup_rec is None:
                kept.append(rec)
                continue
            dup_of = dup_rec["obj"]
            if dup_kind == "tail" and len(words) > len(dup_rec["words"]):
                # The complete line owns the bubble; the earlier fragment
                # (e.g. a split HAHAHAHA) is the duplicate.
                kept.remove(dup_rec)
                dup_of, obj = obj, dup_of
                kept.append(rec)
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







