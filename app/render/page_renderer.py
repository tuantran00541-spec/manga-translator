import re
import time
import math
from collections import defaultdict, deque

import numpy as np
from PIL import Image
from fastapi import HTTPException

from app.logging_config import logger
from app.detector.bubble_mask import clip_bubble_mask
from app.render.balloon_layout import anchor_coverage, balloon_chambers, box_bounds, verified_outline
from app.render.font_metrics import MinimumReadableLayoutError, parse_color
from app.render.placement import (
    anchor_union, covers_source_ink, detector_anchors, detector_position,
    ink_window, user_position, free_text_surface,
)
from app.render.size_bands import preferred_dialogue_cap, uses_dialogue_size
from app.ocr.visual_metadata import has_manual_color_profile, has_raw_color_profile
from app.render.source_size import source_cap_px, source_ink_hex
from app.render.text_fitting import _derived_mask
from app.render.text_renderer import render_text_in_box
from app.schemas import RenderRequest
from app.text_objects import source_box_ids
from app.translation.vision import PLACEHOLDER_TRANSLATIONS, collapse_repeated_lines


from app.render._page_renderer_helpers import (
    _RETRY_TIME_BUDGET_S,
    style_get,
    _is_auto_style,
    _frame_anchor_center,
    _resolve_ocr_style,
    _valid_region,
    _protected_boxes,
    _seed_protected_mask,
    _rank_renders,
    _ink_mask,
    _mask_bbox,
    _render_diff,
    _candidate_footprint,
    InkPatch,
    _paste_ink,
    _median_render_contrast,
    _boxes_overlap,
    _bubble_outline,
    _placement_outline,
    _stored_containment_mask,
    _ink_inside_placement,
    INK_GAP,
    INK_SHIFT_CAP,
    _fit_around_ink,
    _clearing_shift,
    _rerender_non_colliding,
    _stats_verdict_fields,
    _frame_iou,
    _render_region_for_text_object,
    _uses_auto_geometry,
    _reflow_dialogue,
    _object_translation,
    _default_color,
    _plan_balloon_lettering,
    letter_box,
    fit_attempts,
    _render_in_region,
    _render_source_display,
    cleanup_tmp,
    render_boxes_legacy,
)

# Names re-exported for routers/tests and monkeypatch points resolved through
# this module (see _page_renderer_helpers._get_render_text_in_box).
__all__ = [
    "RenderRequest",
    "render_text_objects",
    "render_text_in_box",
    "balloon_chambers",
    "style_get",
    "_ink_mask",
    "_mask_bbox",
    "_render_diff",
    "_candidate_footprint",
    "letter_box",
    "cleanup_tmp",
    "render_boxes_legacy",
]


def render_text_objects(
    image: Image.Image,
    req: RenderRequest,
    text_objects: list[dict],
    colors_dict: dict,
    fonts_dict: dict,
    font_sizes_dict: dict,
    bolds_dict: dict,
    stroke_w_dict: dict,
    stroke_c_dict: dict,
    bg_colors_dict: dict,
    radii_dict: dict,
    horizontal_aligns_dict: dict,
    vertical_aligns_dict: dict,
    core_y1: int | None = None,
    core_y2: int | None = None,
    verdicts: list | None = None,
    size_bands: dict | None = None,
    source_image_loader=None,
    protected_regions=(),
    source_boxes: dict | None = None,
    _priority: frozenset = frozenset(),
    allow_multi_box_merge: bool = False,
    patterned_bg_halo: bool = False,
    compact_word_floor: bool = False,
) -> int:
    local_verdicts = verdicts if verdicts is not None else []
    verdicts = local_verdicts
    verdict_start = len(verdicts)
    started = time.monotonic()
    rendered_count = 0
    img_w, img_h = image.size
    seen_keys = set()
    placed_mask = np.zeros((img_h, img_w), dtype=bool)
    # Preserve ink guards paint through the exact seed mask only.  Putting
    # its bbox in placed/reserved geometry re-created the rect collision
    # the ink mask was meant to remove (bbox overlap -> stacked strip).
    placed_boxes = []
    # Legacy rect regions still reserve their rect in layout (no ink mask
    # to route around); ink regions route by exact pixels only.
    legacy_reserved = tuple(
        _protected_boxes(protected_regions, img_w, img_h, legacy_only=True)
    )
    protected_mask, protected_rect_mask = _seed_protected_mask(
        (img_h, img_w), protected_regions
    )
    placed_frames: list[tuple] = []
    def _order_key(obj):
        region = _render_region_for_text_object(obj)
        framed = 0 if obj.get("verified_balloon") else (
            1 if str(obj.get("container") or "").lower() in ("bubble", "spiky", "box", "screen") else 2)
        try:
            return (framed, obj.get("id") not in _priority, int(region["y1"]), int(region["x1"]))
        except (KeyError, TypeError, ValueError):
            return (framed, obj.get("id") not in _priority, 0, 0)

    objects = sorted(text_objects, key=_order_key)
    clean = image.copy() if len(objects) > 1 else image
    _raw_bgr_cache: list[np.ndarray | None] = [None]
    _clean_bgr_cache: list[np.ndarray | None] = [None]
    _scratch_clean: list[Image.Image | None] = [None]
    _scratch_img: list[Image.Image | None] = [None]

    def _get_raw_bgr() -> np.ndarray | None:
        if _raw_bgr_cache[0] is None and source_image_loader is not None:
            raw_pil = source_image_loader()
            if raw_pil is not None:
                rgb_pil = raw_pil if raw_pil.mode == "RGB" else raw_pil.convert("RGB")
                _raw_bgr_cache[0] = np.asarray(rgb_pil)[:, :, ::-1]
        return _raw_bgr_cache[0]

    def _get_clean_bgr() -> np.ndarray:
        if _clean_bgr_cache[0] is None:
            rgb_pil = clean if clean.mode == "RGB" else clean.convert("RGB")
            _clean_bgr_cache[0] = np.asarray(rgb_pil)[:, :, ::-1]
        return _clean_bgr_cache[0]

    def _borrow_scratch(base: Image.Image) -> Image.Image:
        slot = _scratch_clean if base is clean else _scratch_img
        if slot[0] is None:
            slot[0] = base.copy()
        return slot[0]

    def _restore_scratch(base: Image.Image, *boxes: tuple[int, int, int, int] | None) -> None:
        slot = _scratch_clean if base is clean else _scratch_img
        canvas = slot[0]
        if canvas is None:
            return
        valid = [b for b in boxes if b is not None]
        if not valid:
            slot[0] = None
            return
        dx1 = max(0, min(b[0] for b in valid))
        dy1 = max(0, min(b[1] for b in valid))
        dx2 = min(img_w, max(b[2] for b in valid))
        dy2 = min(img_h, max(b[3] for b in valid))
        if dx1 < dx2 and dy1 < dy2:
            rect = (dx1, dy1, dx2, dy2)
            canvas.paste(base.crop(rect), rect)

    def _invalidate_img_scratch() -> None:
        _scratch_img[0] = None
        if clean is image:
            _scratch_clean[0] = None
    style_maps = (colors_dict, fonts_dict, font_sizes_dict, bolds_dict, stroke_w_dict, stroke_c_dict,
                  bg_colors_dict, radii_dict, horizontal_aligns_dict, vertical_aligns_dict)
    core = (core_y1 if core_y1 is not None else 0, core_y2 if core_y2 is not None else img_h)
    anchors_by_id = None
    if source_boxes is not None:
        anchors_by_id = {}
        supported = []
        owners = defaultdict(list)
        for obj in objects:
            oid = obj.get("id")
            text = (_object_translation(req, obj) or "").strip()
            if oid and text and text.lower() not in PLACEHOLDER_TRANSLATIONS and detector_position(obj, source_boxes):
                raw = source_image_loader() if source_image_loader is not None else None
                anchors = detector_anchors(obj, source_boxes, raw, clean)
                region = box_bounds(obj.get("region"))
                if not anchors or region is None or not all(covers_source_ink(region, anchor) for anchor in anchors):
                    if verdicts is not None:
                        verdicts.append({"id": oid, "guard": "placement_unverified", "review": True})
                    continue
                anchors_by_id[oid] = anchors
                for ref in source_box_ids(obj):
                    owners[ref].append(oid)
            supported.append(obj)
        ambiguous = {oid for ids in owners.values() if len(ids) > 1 for oid in ids}
        if verdicts is not None:
            verdicts.extend({"id": oid, "guard": "placement_ambiguous", "review": True} for oid in sorted(ambiguous))
        for oid in ambiguous:
            anchors_by_id.pop(oid, None)
        objects = [obj for obj in supported if obj.get("id") not in ambiguous]
    groups, chambers = _plan_balloon_lettering(
        clean, req, objects, style_maps, source_image_loader, core, anchors_by_id,
        allow_multi_box_merge=allow_multi_box_merge,
    )
    consumed = set()
    # If two overlapping regions on the same page carry the exact same translation,
    # keep the larger region and drop the smaller sliver before rendering.
    _seen_by_area = []
    for _o in objects:
        _tr = str(_object_translation(req, _o) or "").strip()
        _r = _o.get("region")
        if not _tr or not isinstance(_r, dict) or not _o.get("id"):
            continue
        try:
            _rx1, _ry1, _rx2, _ry2 = int(_r["x1"]), int(_r["y1"]), int(_r["x2"]), int(_r["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        _area = max(0, _rx2 - _rx1) * max(0, _ry2 - _ry1)
        _seen_by_area.append((_area, _o["id"], _tr, (_rx1, _ry1, _rx2, _ry2)))
    _seen_by_area.sort(key=lambda item: item[0], reverse=True)
    _kept_same_text: list[tuple[str, str, tuple[int, int, int, int]]] = []

    def _norm_words(value: str) -> str:
        return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))

    for _area, _oid, _tr, _rect in _seen_by_area:
        _norm = _norm_words(_tr)
        if any(
            (
                _ktr == _tr
                and max(_rect[0], _kr[0]) < min(_rect[2], _kr[2])
                and max(_rect[1], _kr[1]) <= min(_rect[3], _kr[3]) + 24
            )
            or (
                # Stray fragment split off a larger object ("CAN" ->
                # "NHÌN" painted over art, 2026-12-28 manga audit): the
                # fragment region sits inside the larger region and its
                # words are already part of the larger translation.
                # Contained dialogue with different words is kept.
                _norm
                and len(_norm) >= 2
                and _norm != _norm_words(_ktr)
                and f" {_norm} " in f" {_norm_words(_ktr)} "
                and _area > 0
                and (max(0, min(_rect[2], _kr[2]) - max(_rect[0], _kr[0]))
                     * max(0, min(_rect[3], _kr[3]) - max(_rect[1], _kr[1])))
                >= 0.9 * _area
            )
            for _koid, _ktr, _kr in _kept_same_text
        ):
            consumed.add(_oid)
            if verdicts is not None:
                verdicts.append({"id": _oid, "guard": "dedup_frame", "review": True})
        else:
            _kept_same_text.append((_oid, _tr, _rect))
    pending = deque(objects)
    while pending:
        original = obj = pending.popleft()
        oid = obj.get("id")
        if not oid or oid in consumed:
            continue
        pair = groups.pop(oid, None)
        if pair:
            obj, joined_ids = pair
            translation = obj["translation"]
        else:
            translation = _object_translation(req, obj)
        auto_text = bool(obj.get("auto_translation") and translation == obj["auto_translation"]
                         and not obj.get("manual") and obj.get("origin") != "manual")
        if auto_text:
            translation = collapse_repeated_lines(translation)
        if not (translation or "").strip() or str(translation).strip().lower() in PLACEHOLDER_TRANSLATIONS:
            # Half-erased strict non-story credit (Academy ch5 p000/p086 logo:
            # seed retained share 0.16/0.43 vs <=0.06 cleanly erased)
            # ships as an unreadable smear. Restore the raw credit onto the
            # output canvas only (never mutate `clean` in-memory, which would
            # poison priority retries), and only for verified credit text.
            from app.region_policy import object_non_story_credit_text

            if (str(obj.get("editorial_disposition") or "").lower() == "non_story"
                    and object_non_story_credit_text(obj)
                    and source_image_loader is not None
                    and _valid_region(obj.get("region"))):
                _reg = obj["region"]
                _rx1 = max(0, min(img_w, int(_reg["x1"])))
                _ry1 = max(0, min(img_h, int(_reg["y1"])))
                _rx2 = max(0, min(img_w, int(_reg["x2"])))
                _ry2 = max(0, min(img_h, int(_reg["y2"])))
                _orig_rect = (_rx1, _ry1, _rx2, _ry2)
                # Transitive union over overlapping non-story credit fragments.
                _merged_ids: set[int] = {id(obj)}
                _changed = True
                while _changed:
                    _changed = False
                    for _other in objects:
                        if id(_other) in _merged_ids or not _valid_region(_other.get("region")):
                            continue
                        if str(_other.get("editorial_disposition") or "").lower() != "non_story":
                            continue
                        if str(_object_translation(req, _other) or "").strip():
                            continue
                        _or = _other["region"]
                        _ox1, _oy1 = int(_or["x1"]), int(_or["y1"])
                        _ox2, _oy2 = int(_or["x2"]), int(_or["y2"])
                        if _rx1 < _ox2 and _ox1 < _rx2 and _ry1 < _oy2 and _oy1 < _ry2:
                            _rx1, _ry1 = min(_rx1, _ox1), min(_ry1, _oy1)
                            _rx2, _ry2 = max(_rx2, _ox2), max(_ry2, _oy2)
                            _merged_ids.add(id(_other))
                            _changed = True
                _rx1 = max(0, min(img_w, _rx1))
                _ry1 = max(0, min(img_h, _ry1))
                _rx2 = max(0, min(img_w, _rx2))
                _ry2 = max(0, min(img_h, _ry2))
                _overlaps_placed = any(
                    _rx1 < px2 and px1 < _rx2 and _ry1 < py2 and py1 < _ry2
                    for px1, py1, px2, py2 in placed_boxes
                )
                if _rx1 < _rx2 and _ry1 < _ry2 and not _overlaps_placed:
                    from app.inpaint.cleanup_verification import seed_retained_share
                    from app.mask_store import decode_mask_value as _decode_mask

                    _seed = _decode_mask(obj.get("letters_mask"))
                    _raw_bgr = _get_raw_bgr()
                    _share = (
                        seed_retained_share(
                            _raw_bgr, _get_clean_bgr(), _orig_rect, _seed)
                        if _raw_bgr is not None else None
                    )
                    if _share is not None and _share >= 0.12:
                        _raw_src = source_image_loader()
                        if _raw_src is not None and _raw_src.size == image.size:
                            _raw_rgb = (
                                _raw_src if _raw_src.mode == image.mode
                                else _raw_src.convert(image.mode))
                            _patch = _raw_rgb.crop((_rx1, _ry1, _rx2, _ry2))
                            image.paste(_patch, (_rx1, _ry1))
                            _scratch_img[0] = None
                            if verdicts is not None:
                                verdicts.append({
                                    "id": oid,
                                    "guard": "non_story_smear_preserved",
                                    "seed_retained_share": round(_share, 3),
                                })
            continue
        # Tiny auto-generated non-dialogue skip/fragment sliver split off
        # title art (Academy ch5 p000 "Học viện" 46x34). Never drop manual
        # boxes, verified balloons, or dialogue/narration/UI roles.
        _vk_low = str(obj.get("vision_kind") or "").lower()
        _role_low = str(obj.get("typography_role") or "").lower()
        _is_protected_dialogue = (
            bool(obj.get("manual"))
            or obj.get("origin") == "manual"
            or bool(obj.get("verified_balloon"))
            or str(obj.get("container") or "").strip().lower() in ("bubble", "spiky")
            or bool(obj.get("i_t3_skipped_bubble"))
            or bool(obj.get("i_t3_skipped_ink"))
            or _role_low in ("dialogue", "speech", "thought", "shout", "narration", "system_ui")
        )
        if _vk_low in ("skip", "fragment") and not _is_protected_dialogue \
                and _valid_region(obj.get("region")):
            _reg = obj["region"]
            if (int(_reg["x2"]) - int(_reg["x1"]) <= 72
                    and int(_reg["y2"]) - int(_reg["y1"]) <= 56):
                if verdicts is not None:
                    verdicts.append({"id": oid, "guard": "tiny_fragment_skipped"})
                continue

        region = obj.get("region") if anchors_by_id is not None else _render_region_for_text_object(obj)
        try:
            coords_raw = (
                int(region["x1"]), int(region["y1"]),
                int(region["x2"]), int(region["y2"]),
            )
        except (KeyError, TypeError, ValueError):
            logger.warning(
                "Chapter {} page {} object {} has malformed region, skipping",
                req.chapter_id, req.page_index, oid,
            )
            if verdicts is not None:
                verdicts.append({"id": oid, "guard": "invalid_geometry", "review": True})
            continue

        x1 = max(0, min(img_w, coords_raw[0]))
        y1 = max(0, min(img_h, coords_raw[1]))
        x2 = max(0, min(img_w, coords_raw[2]))
        y2 = max(0, min(img_h, coords_raw[3]))
        if x2 <= x1 or y2 <= y1:
            logger.warning(
                "Chapter {} page {} object {} invalid coordinates ({},{},{},{}) for image size ({},{}), skipping",
                req.chapter_id, req.page_index, oid,
                x1, y1, x2, y2, img_w, img_h,
            )
            if verdicts is not None:
                verdicts.append({"id": oid, "guard": "invalid_geometry", "review": True})
            continue
        dup_key = (coords_raw, translation.strip())
        if dup_key in seen_keys:
            if verdicts is not None:
                verdicts.append({"id": oid, "guard": "dedup_exact"})
            continue
        seen_keys.add(dup_key)
        clamp_top = core_y1 is None or core_y1 <= 0
        clamp_bottom = core_y2 is None or core_y2 >= img_h
        coords = (
            x1,
            y1 if clamp_top else coords_raw[1],
            x2,
            y2 if clamp_bottom else coords_raw[3],
        )
        if (obj.get("container") == "screen" and core_y1 is not None and core_y2 is not None):
            clipped_y1 = max(coords_raw[1], core_y1)
            clipped_y2 = min(coords_raw[3], core_y2)
            if clipped_y2 - clipped_y1 < 0.5 * (coords_raw[3] - coords_raw[1]):
                if verdicts is not None:
                    verdicts.append({"id": oid, "guard": "screen_sliver_skipped", "review": True})
                continue
            coords = (x1, clipped_y1, x2, clipped_y2)

        obj_style = obj.get("style") or {}
        requested_color = style_get(colors_dict, oid)
        stored_color = obj_style.get("color", "auto")
        user_color_auto = _is_auto_style(
            requested_color if requested_color is not None else stored_color
        )
        raw_color_profile = obj.get("ocr_color_profile")
        saved_palette = has_raw_color_profile(raw_color_profile) or has_manual_color_profile(raw_color_profile)
        lettering_c = obj.get("lettering_color")
        box_color = _resolve_ocr_style(
            requested_color,
            stored_color,
            _default_color(obj, raw_color_profile if isinstance(raw_color_profile, dict) else {}),
            "auto",
        )
        active_color_profile = (
            raw_color_profile
            if user_color_auto and isinstance(raw_color_profile, dict)
            else None
        )
        box_font = style_get(fonts_dict, oid)
        if box_font is None:
            box_font = obj_style.get("font", "default")
        container = str(obj.get("container") or "").lower()
        verified_balloon = bool(obj.get("verified_balloon") and _uses_auto_geometry(obj))
        effective_source_cap = obj.get("source_cap_px")
        try:
            manifest_cap = (float(effective_source_cap)
                            if effective_source_cap is not None and math.isfinite(float(effective_source_cap))
                            and float(effective_source_cap) > 0 else None)
        except (TypeError, ValueError):
            manifest_cap = None
        band_cap_applied = False
        role_key = str(obj.get("typography_role") or "").lower()
        if role_key == "sfx" and not container and not verified_balloon:
            # SFX lettering on art is free by definition; container=None
            # (vision never assigned one) killed the display-SFX path and
            # the colour resample, leaving generic black-on-art renders
            # (ch4 p49 xèo).
            container = "free"
        if (auto_text and role_key in ("dialogue", "shout", "thought", "narration")
                and not verified_balloon
                and container not in ("bubble", "spiky", "box", "screen")
                and obj.get("letters_mask") and _valid_region(obj.get("letter_bounds"))):
            # Merged source box: the letters hold the anchor cluster plus a
            # far secondary cluster of glyph-sized components (another
            # object's lettering, e.g. ch4 p49 SFX blob + PLEASE bubble).
            # The translation belongs to one of them and the anchor picked
            # the wrong surface; painting either way is a guess, so defer
            # to review instead of painting on the blob.
            from app.mask_store import decode_mask_value
            import cv2 as _cv2

            _letters = decode_mask_value(obj.get("letters_mask"))
            _lb = obj["letter_bounds"]
            if (_letters is not None
                    and _letters.shape == (coords_raw[3] - coords_raw[1],
                                           coords_raw[2] - coords_raw[0])):
                _n, _lab, _stats, _cent = _cv2.connectedComponentsWithStats(
                    (_letters > 0).astype(np.uint8), connectivity=8
                )
                _secondary = 0
                _secondary_area = 0
                for _s in _stats[1:]:
                    if _s[4] < 400:
                        continue
                    _bx1, _by1 = coords_raw[0] + int(_s[0]), coords_raw[1] + int(_s[1])
                    _bx2, _by2 = _bx1 + int(_s[2]), _by1 + int(_s[3])
                    # Far, not just outside: other dialogue lines of the
                    # same bubble sit within a line gap of the anchor
                    # cluster; a merged second object is separated by a
                    # wide empty band (p49 PLEASE gap 233px).
                    if (_bx2 < int(_lb["x1"]) - 96 or _bx1 > int(_lb["x2"]) + 96
                            or _by2 < int(_lb["y1"]) - 96 or _by1 > int(_lb["y2"]) + 96):
                        _secondary += 1
                        _secondary_area += int(_s[4])
                if _secondary >= 3 and _secondary_area >= 2000:
                    if verdicts is not None:
                        verdicts.append({
                            "id": oid, "guard": "merged_source_box", "review": True,
                        })
                    continue
        requested_size = style_get(font_sizes_dict, oid, obj_style.get("fontSize", "auto"))
        # Crossing a core boundary must not use a chapter preference on only the owner.
        crosses_core = bool(obj.get("seam_owner") or coords[1] < core[0] or coords[3] > core[1])
        frame_cap_measured = manifest_cap is not None
        cap_suppressed = False
        if (auto_text and _uses_auto_geometry(obj) and _is_auto_style(requested_size)
                and not crosses_core and source_image_loader is not None):
            source = source_image_loader()
            if source is not None:
                lb = obj.get("letter_bounds")
                region_bounds = box_bounds(obj.get("region"))
                rect = coords_raw
                if _valid_region(lb) and region_bounds is not None:
                    lb_box = tuple(int(lb[k]) for k in ("x1", "y1", "x2", "y2"))
                    if _boxes_overlap(lb_box, region_bounds):
                        rect = lb_box
                sx1, sy1 = max(0, min(source.width, rect[0])), max(0, min(source.height, rect[1]))
                sx2, sy2 = max(0, min(source.width, rect[2])), max(0, min(source.height, rect[3]))
                raw_cap = None
                if sx2 > sx1 and sy2 > sy1:
                    bgr = np.asarray(source.crop((sx1, sy1, sx2, sy2)).convert("RGB"))[:, :, ::-1]
                    ocr_compact = "".join(str(obj.get("ocr_text") or "").split())
                    short_text = len("".join(translation.split())) <= 2 or (0 < len(ocr_compact) <= 3)
                    raw_cap = source_cap_px(
                        bgr, (0, 0, sx2 - sx1, sy2 - sy1),
                        min_pieces=1 if short_text else 3,
                    )
                    if raw_cap is None and not short_text:
                        raw_cap = source_cap_px(bgr, (0, 0, sx2 - sx1, sy2 - sy1), min_pieces=1)
                if raw_cap is not None:
                    if (raw_cap >= 100
                            and raw_cap > 0.5 * min(coords_raw[2] - coords_raw[0],
                                                    coords_raw[3] - coords_raw[1])):
                        # Giant SFX contamination: preserve healthy manifest_cap if present,
                        # otherwise let the band/default cap supply a sane size.
                        if manifest_cap is not None:
                            effective_source_cap = manifest_cap
                            frame_cap_measured = True
                        else:
                            effective_source_cap = None
                            frame_cap_measured = False
                            cap_suppressed = True
                    else:
                        effective_source_cap = raw_cap
                        frame_cap_measured = True
        if (not frame_cap_measured and not crosses_core and _is_auto_style(requested_size) and uses_dialogue_size(obj)
                and isinstance(size_bands, dict) and "dialogue" in size_bands):
            effective_source_cap = preferred_dialogue_cap(size_bands["dialogue"])
            band_cap_applied = True
        elif not crosses_core and effective_source_cap is None and isinstance(size_bands, dict):
            # Source measurement failed: fall back to the chapter size band
            # (role band, else the dialogue band) instead of box-fill sizing.
            band = size_bands.get(role_key) or size_bands.get("dialogue")
            if isinstance(band, (list, tuple)) and len(band) == 2:
                effective_source_cap = preferred_dialogue_cap(band)
        if (effective_source_cap is None and container == "free" and auto_text
                and _uses_auto_geometry(obj) and _is_auto_style(requested_size)
                and source_image_loader is not None):
            source = source_image_loader()
            if source is not None:
                bgr = np.asarray(source.crop((x1, y1, x2, y2)).convert("RGB"))[:, :, ::-1]
                effective_source_cap = source_cap_px(
                    bgr, (0, 0, x2 - x1, y2 - y1),
                    min_pieces=1 if len("".join(translation.split())) <= 2 else 3,
                )
        ocr_size_default = None if effective_source_cap is not None else obj.get("ocr_font_size")
        box_size = _resolve_ocr_style(
            style_get(font_sizes_dict, oid),
            obj_style.get("fontSize", "auto"),
            ocr_size_default,
            "auto",
        )
        compose_layout = bool((original.get("auto_generated") or original.get("origin") == "manual" or auto_text)
                              and _is_auto_style(requested_size) and not original.get("seam_owner"))
        bold_val = style_get(bolds_dict, oid)
        if bold_val is None:
            bold_val = obj_style.get("bold", False)
        box_bold = bool(bold_val) if bold_val is not None else False
        stroke_w = style_get(stroke_w_dict, oid)
        if stroke_w is None:
            stroke_w = obj_style.get("strokeWidth", "auto")
        stroke_c = style_get(stroke_c_dict, oid)
        if stroke_c is None:
            stroke_c = obj_style.get("strokeColor", "auto")
        bg_c = style_get(bg_colors_dict, oid)
        if bg_c is None:
            bg_c = obj_style.get("bgColor", "transparent")
        r_raw = style_get(radii_dict, oid)
        if r_raw is None:
            r_raw = obj_style.get("cornerRadius", 0)
        try:
            r_val = int(r_raw or 0)
        except (TypeError, ValueError):
            r_val = 0

        h_align = style_get(horizontal_aligns_dict, oid)
        if h_align is None:
            h_align = obj_style.get("horizontalAlign", "center")
        v_align = style_get(vertical_aligns_dict, oid)
        if v_align is None:
            v_align = obj_style.get("verticalAlign", "middle")

        obj_shape = str(obj.get("shape") or "rectangle").lower()
        if obj_shape not in ("rectangle", "ellipse"):
            obj_shape = "rectangle"

        style = dict(
            fill=box_color,
            font_size=box_size,
            is_bold=box_bold,
            font_name=box_font,
            stroke_width=stroke_w,
            stroke_color=stroke_c,
            bg_color=bg_c,
            corner_radius=r_val,
            shape=obj_shape,
            horizontal_align=h_align,
            vertical_align=v_align,
            source_cap_px=effective_source_cap,
            container=container or obj.get("container"),
            typography_role=role_key if auto_text and _uses_auto_geometry(original) else None,
            enlarge=bool(obj.get("enlarge")),
            bubble_mask=obj.get("bubble_mask"),
            color_profile=active_color_profile,
            adapt_contrast=user_color_auto,
            patterned_bg_halo=patterned_bg_halo,
            compact_word_floor=compact_word_floor,
            keep_compounds=(auto_text or pair is not None) and container in ("bubble", "spiky"),
            optical_size_hint=ocr_size_default,
            verified_balloon=verified_balloon,
            reserved_boxes=legacy_reserved,
            # letter_block is explicit: true letter_bounds below, else
            # the detector region. The placement anchor union written
            # into source_letter_box later must never size text.
            letter_block=coords_raw,
            angle_deg=float(obj.get("angle_deg") or 0.0),
            obb=obj.get("obb"),
        )
        bounds = obj.get("letter_bounds")
        if _valid_region(bounds):
            anchor = tuple(int(bounds[k]) for k in ("x1", "y1", "x2", "y2"))
            if _boxes_overlap(anchor, coords_raw):
                style["source_letter_box"] = anchor
                style["letter_block"] = anchor
        if (user_color_auto and _is_auto_style(lettering_c) and auto_text
                and _uses_auto_geometry(original) and source_image_loader is not None
                and not (active_color_profile or {}).get("gradient")
                and (not saved_palette or (container == "free" and role_key == "sfx"))):
            colour = parse_color(box_color, default=None)
            neutral_hint = colour is not None and max(colour) - min(colour) <= 12 and 35 <= max(colour) <= 175
            if ((neutral_hint and container in ("bubble", "spiky", "box"))
                    or (container == "free" and role_key == "sfx")):
                source = source_image_loader()
                ax1, ay1, ax2, ay2 = style.get("source_letter_box") or (x1, y1, x2, y2)
                if source is not None and 0 <= ax1 < ax2 <= source.width and 0 <= ay1 < ay2 <= source.height:
                    crop = np.asarray(source.crop((ax1, ay1, ax2, ay2)).convert("RGB"))
                    ink = source_ink_hex(crop[:, :, ::-1], (0, 0, crop.shape[1], crop.shape[0]))
                    if ink:
                        if saved_palette:
                            # A saved palette sampled from a contaminated
                            # letters blob (art + glyph) can invert the
                            # polarity: white SFX saved as near-black
                            # (ch4 p49 xèo #020204 vs measured #f0f7fd).
                            # Trust the resample only on a polarity flip;
                            # same-polarity saved palettes stay authoritative.
                            saved_fill = parse_color(
                                (active_color_profile or {}).get("fill") or box_color,
                                default=None,
                            )
                            ink_rgb = parse_color(ink, default=None)
                            def _lum(rgb):
                                return None if rgb is None else (
                                    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                                )
                            saved_lum, ink_lum = _lum(saved_fill), _lum(ink_rgb)
                            if (saved_lum is not None and ink_lum is not None
                                    and (saved_lum < 80) != (ink_lum < 80)
                                    and abs(saved_lum - ink_lum) >= 100):
                                style["fill"] = ink
                                style["color_profile"] = None
                        else:
                            style["fill"] = ink
        if obj.get("letters_mask"):
            from app.mask_store import decode_mask_value

            decoded_letters = decode_mask_value(obj.get("letters_mask"))
            if decoded_letters is not None:
                style["letters"] = decoded_letters
                reg = obj.get("region")
                if _valid_region(reg) and decoded_letters.shape == (
                    int(reg["y2"]) - int(reg["y1"]),
                    int(reg["x2"]) - int(reg["x1"]),
                ):
                    style["letters_box"] = (
                        int(reg["x1"]),
                        int(reg["y1"]),
                        int(reg["x2"]),
                        int(reg["y2"]),
                    )
                else:
                    style["letters_box"] = coords_raw
                # Tilted sign/panel (Academy ch5 p024, 14.7 deg): the
                # detector OBB attach is blocked by a bubble outline on
                # the sign, so angle_deg stayed 0 and axis-aligned text
                # spilled off the panel. Recover the angle from the
                # letters-mask PCA for ui/system signs only (dialogue
                # bubbles never rotate); eig ratio + wide letter_bounds
                # keep stacked two-line signs (PCA-diagonal false) out.
                if (not style.get("angle_deg")
                        and (role_key == "system_ui"
                             or str(obj.get("vision_kind") or "").lower()
                             in ("ui", "system"))
                        and _valid_region(obj.get("letter_bounds"))):
                    _lb = obj["letter_bounds"]
                    _lb_w = int(_lb["x2"]) - int(_lb["x1"])
                    _lb_h = max(1, int(_lb["y2"]) - int(_lb["y1"]))
                    _ys, _xs = np.nonzero(decoded_letters > 0)
                    if _lb_w >= 1.6 * _lb_h and len(_xs) >= 500:
                        _pts = np.column_stack([_xs, _ys]).astype(float)
                        _cov = np.cov((_pts - _pts.mean(axis=0)).T)
                        _vals, _vecs = np.linalg.eigh(_cov)
                        if _vals[1] >= 4.0 * max(_vals[0], 1e-9):
                            _ang = math.degrees(math.atan2(
                                float(_vecs[1, 1]), float(_vecs[0, 1])))
                            _ang = ((_ang + 90.0) % 180.0) - 90.0
                            if 8.0 <= abs(_ang) <= 35.0:
                                style["angle_deg"] = round(_ang, 1)
        if (not band_cap_applied and not frame_cap_measured and not cap_suppressed and auto_text
                and _uses_auto_geometry(obj) and _is_auto_style(requested_size)
                and not crosses_core and source_image_loader is not None):
            current_cap = style.get("source_cap_px")
            if current_cap is None or float(current_cap) < 48:
                source = source_image_loader()
                if source is not None:
                    sx1, sy1, sx2, sy2 = style.get("source_letter_box") or (x1, y1, x2, y2)
                    sx1 = max(0, min(source.width, int(sx1)))
                    sy1 = max(0, min(source.height, int(sy1)))
                    sx2 = max(0, min(source.width, int(sx2)))
                    sy2 = max(0, min(source.height, int(sy2)))
                    if sx2 > sx1 and sy2 > sy1:
                        bgr = np.asarray(source.crop((sx1, sy1, sx2, sy2)).convert("RGB"))[:, :, ::-1]
                        ocr_compact = "".join(str(obj.get("ocr_text") or "").split())
                        short_text = len("".join(translation.split())) <= 2 or (0 < len(ocr_compact) <= 3)
                        raw_cap = source_cap_px(
                            bgr, (0, 0, sx2 - sx1, sy2 - sy1),
                            min_pieces=1 if short_text else 3,
                        )
                        if raw_cap is None and not short_text:
                            raw_cap = source_cap_px(bgr, (0, 0, sx2 - sx1, sy2 - sy1), min_pieces=1)
                        if raw_cap is not None and (
                            current_cap is None or raw_cap >= max(20, 1.65 * float(current_cap))
                        ):
                            style["source_cap_px"] = raw_cap
        moved_by_user = user_position(original)
        agent_contained = (
            bool(original.get("agent_bubble_contained"))
            and isinstance(style.get("bubble_mask"), dict)
            and style["bubble_mask"].get("kind") == "bubble"
        )
        if moved_by_user and not agent_contained:
            style.update(bubble_mask=None, container=None, source_letter_box=None, letter_block=None,
                         letters=None, letters_box=None, obb=None)
        elif agent_contained:
            style.update(source_letter_box=None, letter_block=None, letters=None, letters_box=None, obb=None)
        if oid in chambers and not moved_by_user:
            style.update(bubble_mask=chambers[oid], letters=None, letters_box=None, obb=None)
        mask = style["bubble_mask"]
        outline_box = _bubble_outline(mask, coords_raw)
        stale_outline = (isinstance(mask, dict) and mask.get("kind") == "bubble" and outline_box is None
                         and not original.get("seam_owner"))
        authorized = None
        anchors = ()
        if anchors_by_id is not None:
            anchors = anchors_by_id.get(oid, ())
            if pair:
                anchors += tuple(spot for item in joined_ids for spot in anchors_by_id[item])
        if anchors:
            anchor = anchor_union(anchors)
            seam = bool(original.get("seam_owner") or coords[1] < core[0] or coords[3] > core[1])
            outline_limits = (min(0, coords[1]), max(img_h, coords[3])) if seam else core
            mask = _placement_outline(clean, anchors, style["bubble_mask"], source_image_loader,
                                      verified_balloon or bool(pair) or oid in chambers,
                                      coords if not seam and container in ("bubble", "spiky") else None,
                                      outline_limits)
            group_ids = {oid, *joined_ids} if pair else {oid}
            if mask is not None and any(
                    other_id not in group_ids and any(anchor_coverage(mask, spot) >= .72 for spot in spots)
                    for other_id, spots in anchors_by_id.items()):
                mask = clip_bubble_mask(mask, ink_window(anchor, coords))
            if mask is None:
                anchor_area = max(1, (anchor[2] - anchor[0]) * (anchor[3] - anchor[1]))
                coords_area = max(1, (coords[2] - coords[0]) * (coords[3] - coords[1]))
                if not (
                    (seam and _boxes_overlap(coords, anchor))
                    or container in ("box", "screen", "bubble", "spiky")
                    or anchor_area < 0.50 * coords_area
                ):
                    coords = ink_window(anchor, coords)
            if coords[0] >= coords[2] or coords[1] >= coords[3]:
                if verdicts is not None:
                    verdicts.append({"id": oid, "guard": "placement_unverified", "review": True})
                continue
            outline_verified = mask is not None
            if mask is None:
                # Outline rejected (spiky/shout masks fail the clean gate):
                # keep a coherent stored mask as containment surface instead
                # of painting in the raw detector region with no bubble
                # containment (region_no_frame spill, gate 693).
                _lb = style.get("letter_block")
                mask = _stored_containment_mask(
                    style["bubble_mask"], _lb if _lb and _lb != coords_raw else anchor)
            style.update(source_letter_box=anchor, verified_balloon=outline_verified, bubble_mask=mask, lock_frame=True)
            if container == "free" and mask is None and not seam and not moved_by_user:
                surface = free_text_surface(clean, coords, anchor)
                if surface is not None:
                    style["safe_surface"] = surface
            has_outline = mask is not None
            authorized = tuple(mask["bbox"]) if has_outline else coords
        else:
            if stale_outline:
                style["bubble_mask"] = mask = {"kind": "rect", "bbox": list(coords)}
            has_outline = isinstance(mask, dict) and mask.get("kind") == "bubble"
            anchor = style.get("source_letter_box") or coords
            if (container in ("bubble", "spiky") and _uses_auto_geometry(obj)
                    and core[0] <= anchor[1] < anchor[3] <= core[1]
                    and (not has_outline or (not verified_balloon and oid not in chambers
                                              and anchor_coverage(mask, anchor) < .75))):
                expected = (mask,) if has_outline else ()
                recovered = verified_outline(clean, (anchor,), expected, source_image_loader)
                if recovered is not None and core[0] <= recovered["bbox"][1] < recovered["bbox"][3] <= core[1]:
                    style["bubble_mask"] = mask = recovered
                    has_outline = True
                elif not has_outline:
                    style["bubble_mask"] = {"kind": "rect", "bbox": list(coords)}
            elif mask is None and style["container"] in ("bubble", "spiky"):
                shared = _derived_mask(clean, coords, style.get("source_letter_box"))
                if isinstance(shared, dict) and shared.get("kind") == "bubble":
                    style["bubble_mask"] = shared
                    has_outline = True
        outline_box = style["bubble_mask"]["bbox"] if has_outline else coords
        fit_y1, fit_y2 = min(coords[1], outline_box[1]), max(coords[3], outline_box[3])
        style["compose_layout"] = (compose_layout and h_align == "center" and v_align == "middle"
                                   and (core_y1 or 0) <= fit_y1 < fit_y2 <= (core_y2 or img_h))
        if style["compose_layout"]:
            # Centre may follow the anchor union; sizing may not (letter_block).
            _anchor_letter = style.get("letter_block")
            if _anchor_letter == coords_raw:
                _anchor_letter = style.get("source_letter_box")
            style["anchor_center"] = _frame_anchor_center(
                coords_raw, _anchor_letter, bool(style.get("lock_frame")))
            # No wrap_width pinned to the region: the region is the source
            # letter column in manga, and compose must wrap in the bubble
            # frame/outline (auto_fit derives anchored_wrap from it).
        render_base = clean if style["compose_layout"] else image
        source_display = bool(anchors and not has_outline and not original.get("seam_owner")
                              and container == "free" and role_key == "sfx" and style["compose_layout"]
                              and not style["enlarge"]
                              and "letters_box" in style and source_image_loader is not None
                              and str(obj.get("font_selection_mode") or "").lower() not in ("user", "legacy")
                              and user_color_auto and not has_manual_color_profile(active_color_profile)
                              and _is_auto_style(stroke_w) and _is_auto_style(stroke_c)
                              and str(bg_c or "").lower() in ("", "none", "transparent"))
        anchored_layout = style.get("anchor_center") is not None
        # Anchored dialogue letters in the Kiuyha frame only. The tight
        # letter-box / half attempts shrink the fit frame around the
        # Kiuyha anchor and the lines-first rank then prefers a
        # one-line ant-sized attempt over the full-frame size
        # (Genius ch2 p5: size 30 tight vs 60 Kiuyha frame).
        attempts = [coords] if authorized is not None or has_outline or moved_by_user or anchored_layout else fit_attempts(obj, coords)
        render_text = translation.strip()
        if auto_text and container in ("bubble", "spiky"):
            render_text = _reflow_dialogue(render_text)
        if (auto_text and container == "free"
                and "\n" in render_text and obj.get("source_cap_px")
                and not (isinstance(box_size, (int, float)) and box_size > 0)
                and not (isinstance(box_size, str) and box_size.isdigit()
                         and int(box_size) > 0)):
            joined = " ".join(render_text.split())
            probe_stats: dict = {}
            try:
                _render_in_region(_borrow_scratch(render_base), joined, attempts[-1],
                                  stats=probe_stats, **style)
            except ValueError:
                probe_stats = {}
            finally:
                probe_plan = probe_stats.get("layout_plan")
                probe_bg_box = None
                if probe_plan is not None:
                    fp_bg = probe_plan.footprint(background=True)
                    if fp_bg is not None:
                        probe_bg_box = fp_bg[0]
                _restore_scratch(render_base, probe_stats.get("draw_box"), probe_bg_box)
            if probe_stats.get("lines", 0) and probe_stats["lines"] < len(render_text.splitlines()):
                render_text = joined
        try:
            if (
                auto_text
                and source_boxes is not None
                and source_image_loader is not None
            ):
                src_ids = source_box_ids(obj)
                has_deferred_box = any(
                    isinstance(source_boxes.get(sid), dict)
                    and (source_boxes[sid].get("deferred_reason") or source_boxes[sid].get("safe_to_inpaint") is False)
                    for sid in src_ids
                )
                # SFX on art (Academy ch5 p059/p048/p071): the CTD letters
                # mask can cover only a fragment of the Kiuyha box, so
                # clean leaves the source glyphs essentially untouched
                # while the box stays safe_to_inpaint=True — the deferred
                # gate never fired and Vietnamese was drawn over Korean.
                # Judge SFX over the whole box (letter_bounds is the
                # fragment) with a looser mean-diff bound: clean that
                # actually erased glyphs moves the mean far more
                # (ch5 cleaned SFX mean_diff 16.9-28.4 vs uncleaned
                # 0.1-8.1 at retained ratio >= 0.75).
                is_sfx_role = role_key == "sfx"
                if has_deferred_box or is_sfx_role:
                    raw_src = source_image_loader()
                    if raw_src is not None and raw_src.size == clean.size:
                        from app.inpaint.cleanup_verification import retained_source_ink_stats

                        check_rect = coords if is_sfx_role else (
                            style.get("source_letter_box") or coords)
                        raw_bgr = _get_raw_bgr()
                        clean_bgr = _get_clean_bgr()
                        ink_stats = retained_source_ink_stats(
                            raw_bgr,
                            clean_bgr,
                            tuple(int(v) for v in check_rect),
                            preserve_regions=protected_regions,
                            # A false bubble outline on SFX art (ch5 p071)
                            # restricts ink to its interior and hides the
                            # retained glyphs outside it.
                            bubble_mask=None if is_sfx_role else obj.get("bubble_mask"),
                        )
                        if ink_stats is not None:
                            clamped_rect, fg_mask, ink_cnt, ret_cnt, mean_diff = ink_stats
                            if is_sfx_role and fg_mask is not None and ink_cnt > 0:
                                _cx1, _cy1, _cx2, _cy2 = clamped_rect
                                _ink_diff = float(np.mean(np.abs(
                                    raw_bgr[_cy1:_cy2, _cx1:_cx2][fg_mask].astype(np.float32)
                                    - clean_bgr[_cy1:_cy2, _cx1:_cx2][fg_mask].astype(np.float32)
                                )))
                            else:
                                _ink_diff = mean_diff
                            mean_limit = 10.0 if is_sfx_role else 2.5
                            if ink_cnt >= 24 and ret_cnt / ink_cnt >= 0.75 and _ink_diff < mean_limit:
                                if is_sfx_role:
                                    # Restore raw SFX onto the output canvas only;
                                    # never mutate `clean` in-memory (breaks retries).
                                    rx1 = max(0, min(img_w, int(coords[0])))
                                    ry1 = max(0, min(img_h, int(coords[1])))
                                    rx2 = max(0, min(img_w, int(coords[2])))
                                    ry2 = max(0, min(img_h, int(coords[3])))
                                    overlaps_placed = any(
                                        rx1 < px2 and px1 < rx2
                                        and ry1 < py2 and py1 < ry2
                                        for px1, py1, px2, py2 in placed_boxes
                                    )
                                    if rx1 < rx2 and ry1 < ry2 and not overlaps_placed:
                                        raw_rgb = raw_src if raw_src.mode == image.mode else raw_src.convert(image.mode)
                                        patch = raw_rgb.crop((rx1, ry1, rx2, ry2))
                                        image.paste(patch, (rx1, ry1))
                                        _scratch_img[0] = None
                                if verdicts is not None:
                                    verdicts.append({"id": oid, "guard": "uncleaned_source_box", "review": True})
                                continue
            rendered = []
            last_error = None
            from app.config import DEFAULT_FONT
            from app.render.zero_font import (
                extract_source_typography_style,
                is_zero_font_id,
                zero_font_env_enabled,
            )

            zf_extra: dict = {}
            if source_image_loader is not None and (
                is_zero_font_id(style.get("font_name")) or zero_font_env_enabled() or not DEFAULT_FONT.is_file()
            ):
                src_bgr = _get_raw_bgr()
                if src_bgr is not None:
                    src_b = style.get("source_letter_box") or attempts[0]
                    is_sfx_role = str(obj.get("typography_role") or "").lower() == "sfx"
                    zf_extra["zero_font_dna"] = extract_source_typography_style(
                        src_bgr, tuple(int(v) for v in src_b), is_sfx=is_sfx_role, include_color=False
                    )
            effective_style = {**style, **zf_extra} if zf_extra else style

            floor_only = True
            for attempt, box in enumerate(attempts):
                attempt_stats: dict = {"attempt_box": box}
                used_scratch = False
                try:
                    candidate = (_render_source_display(render_base, source_image_loader(), render_text, box,
                                                        obj, effective_style, placed_mask | protected_mask, attempt_stats) if source_display else None)
                    if candidate is None:
                        used_scratch = True
                        scratch = _borrow_scratch(render_base)
                        candidate = _render_in_region(scratch, render_text, box,
                                                      stats=attempt_stats, **effective_style)
                        if candidate is not scratch:
                            used_scratch = False
                except ValueError as exc:
                    if used_scratch:
                        _restore_scratch(render_base, attempt_stats.get("draw_box"))
                    if not isinstance(exc, MinimumReadableLayoutError):
                        floor_only = False
                    last_error = exc
                    continue
                letter_spot = style.get("source_letter_box")
                ink_box = attempt_stats.get("ink_box")
                spills = False
                if (attempt_stats.get("frame_source") != "mask"
                        and letter_spot is not None and ink_box is not None):
                    ix1, iy1, ix2, iy2 = ink_box
                    ox1, oy1 = max(letter_spot[0], ix1), max(letter_spot[1], iy1)
                    ox2, oy2 = min(letter_spot[2], ix2), min(letter_spot[3], iy2)
                    overlap = max(0, ox2 - ox1) * max(0, oy2 - oy1)
                    spills = overlap * 2 < (ix2 - ix1) * (iy2 - iy1)
                attempt_stats["spills_letter_box"] = spills
                patch = InkPatch.capture(render_base, candidate, attempt_stats)
                if used_scratch:
                    _restore_scratch(render_base, attempt_stats.get("draw_box"), patch.box)
                attempt_stats.pop("raster_footprint", None)
                plan = attempt_stats.pop("layout_plan", None)
                if plan is not None:
                    from app.render.font_metrics import font_face_ids
                    attempt_stats["font_faces"] = font_face_ids(plan.font)
                rendered.append((attempt_stats.get("lines", 0), attempt, patch, attempt_stats))
                del candidate
            # Bubble/spiky dialogue never retries rotated: a tall letter
            # column is not vertical lettering (2026-12-28 manga audit).
            if (not rendered and not source_display and not effective_style.get("angle_deg")
                    and not has_outline and attempts
                    and container not in ("bubble", "spiky")):
                vx1, vy1, vx2, vy2 = attempts[-1]
                vw, vh = vx2 - vx1, vy2 - vy1
                if vw > 0 and vh >= vw * 1.8 and vw < 90:
                    rot_stats: dict = {"attempt_box": attempts[-1], "vertical_rotated": True}
                    rot_scratch = _borrow_scratch(render_base)
                    rot_used_scratch = True
                    try:
                        rot_cand = _render_in_region(
                            rot_scratch,
                            render_text,
                            attempts[-1],
                            stats=rot_stats,
                            **{**effective_style, "angle_deg": -90.0},
                        )
                        if rot_cand is not rot_scratch:
                            rot_used_scratch = False
                        rot_patch = InkPatch.capture(render_base, rot_cand, rot_stats)
                        if rot_used_scratch:
                            _restore_scratch(render_base, rot_stats.get("draw_box"), rot_patch.box)
                        rot_stats.pop("raster_footprint", None)
                        rot_plan = rot_stats.pop("layout_plan", None)
                        if rot_plan is not None:
                            from app.render.font_metrics import font_face_ids
                            rot_stats["font_faces"] = font_face_ids(rot_plan.font)
                        rendered.append((rot_stats.get("lines", 0), len(attempts) - 1, rot_patch, rot_stats))
                        del rot_cand
                    except ValueError:
                        if rot_used_scratch:
                            _restore_scratch(render_base, rot_stats.get("draw_box"))
            if not rendered:
                if pair:
                    seen_keys.discard(dup_key)
                    pending.appendleft(original)
                    continue
                if (floor_only or anchored_layout) and last_error is not None:
                    logger.warning(
                        "Chapter {} page {} object {} below readable floor, left for review",
                        req.chapter_id, req.page_index, oid)
                    if verdicts is not None:
                        guard = "below_readable_floor"
                        if not floor_only:
                            # Overset relabel only for genuine placement failures;
                            # pure floor failures stay below_readable_floor so
                            # I-R3 records a fit blocker (render_commit keys
                            # skipped_objects on the floor guards).
                            if anchors:
                                guard = "balloon_overset" if has_outline else "placement_overset"
                            elif verified_balloon:
                                guard = "balloon_overset"
                        verdicts.append({"id": oid, "guard": guard,
                                         "review": True})
                    # Paint at the readable floor (never shrinking below readable to ant-sized
                    # 6px text) inside the widest attempt when collision-free so clean bubbles
                    # are never left invisibly blank while I-R3 still flags review.
                    if not source_display and render_text.strip() and attempts:
                        fb_box = attempts[-1]
                        fb_stats: dict = {"attempt_box": fb_box, "floor_fallback": True}
                        try:
                            fb_scratch = _borrow_scratch(render_base)
                            fb_used = True
                            fb_cand = _render_in_region(
                                fb_scratch,
                                render_text,
                                fb_box,
                                stats=fb_stats,
                                **{**effective_style, "allow_below_readable_fallback": True, "padding": 2},
                            )
                            if fb_cand is not fb_scratch:
                                fb_used = False
                            fb_patch = InkPatch.capture(render_base, fb_cand, fb_stats)
                            if fb_used:
                                _restore_scratch(render_base, fb_stats.get("draw_box"), fb_patch.box)
                            c_im, c_mask, c_box = fb_patch.patch_view()
                            fb_obstacles = (
                                (placed_mask[c_box[1]:c_box[3], c_box[0]:c_box[2]]
                                 | protected_mask[c_box[1]:c_box[3], c_box[0]:c_box[2]])
                                if c_box is not None else None
                            )
                            fb_collides = bool(
                                fb_obstacles is not None
                                and c_mask is not None
                                and fb_obstacles.shape == c_mask.shape
                                and np.any(c_mask & fb_obstacles)
                            )
                            if (
                                c_box is not None
                                and fb_stats.get("visible_glyph") is not False
                                and not fb_collides
                            ):
                                _paste_ink(image, c_im, c_mask, c_box)
                                _invalidate_img_scratch()
                                placed_boxes.append(c_box)
                                placed_mask[c_box[1]:c_box[3], c_box[0]:c_box[2]] |= c_mask
                                rendered_count += 1
                        except ValueError:
                            _restore_scratch(render_base, fb_stats.get("draw_box"))
                    continue
                if last_error is not None and not anchored_layout:
                    raise last_error
            else:
                painted = False
                painted_stats = None
                best = None
                verdict: dict = {"id": oid}
                auto_contrast_scope = user_color_auto and not (
                    container in ("bubble", "spiky") or verified_balloon)
                low_contrast_painted = False
                if render_text != translation.strip():
                    verdict["reflowed" if container in ("bubble", "spiky") else "joined_free"] = True
                for item in _rank_renders(rendered):
                    candidate, mask, box = item[2].patch_view()
                    item_stats = item[3] if len(item) > 3 and isinstance(item[3], dict) else {}
                    if box is None or item_stats.get("visible_glyph") is False:
                        verdict.update(guard="no_visible_ink", review=True)
                        continue
                    item_low_contrast = False
                    if container in ("bubble", "spiky") or verified_balloon:
                        median_contrast = _median_render_contrast(render_base, candidate, mask, box)
                        if median_contrast is not None and median_contrast < 45.0:
                            verdict.update(guard="low_render_contrast", review=True)
                            continue
                    elif auto_contrast_scope:
                        median_contrast = _median_render_contrast(render_base, candidate, mask, box)
                        item_low_contrast = median_contrast is not None and median_contrast < 45.0
                    if style.get("safe_surface") is not None and style.get("anchor_center") is None:
                        surface_frame, surface_mask = style["safe_surface"]
                        ax, ay, bx, by = surface_frame
                        if (
                            not (ax <= box[0] < box[2] <= bx and ay <= box[1] < box[3] <= by)
                            or np.any(mask & ~surface_mask[box[1] - ay:box[3] - ay, box[0] - ax:box[2] - ax])
                        ):
                            verdict.update(guard="placement_outside_bounds", review=True)
                            continue
                    if (authorized is not None and style.get("anchor_center") is None
                            and not _ink_inside_placement(mask, box, authorized, style["bubble_mask"])):
                        verdict.update(guard="placement_outside_bounds", review=True)
                        continue
                    overlap = 0
                    if box is not None:
                        for px1, py1, px2, py2 in placed_boxes:
                            overlap += (max(0, min(box[2], px2) - max(box[0], px1))
                                        * max(0, min(box[3], py2) - max(box[1], py1)))
                    collision = int((mask & placed_mask[box[1]:box[3], box[0]:box[2]]).sum()) if box is not None else 0
                    protected_collision = int(
                        (mask & protected_mask[box[1]:box[3], box[0]:box[2]]).sum()
                    ) if box is not None else 0
                    # A few px of overlap with preserved glyph strokes is
                    # not a collision: source dialogue already overlapped
                    # them (ch2 p15 candidate overlaps 16px).  Substantial
                    # overlap still blocks and falls back / reviews.
                    if collision == 0 and protected_collision <= max(
                        24, int(0.005 * max(1, int(mask.sum())))
                    ):
                        protected_collision = 0
                    rect_collision = int(
                        (mask & protected_rect_mask[box[1]:box[3], box[0]:box[2]]).sum()
                    ) if box is not None else 0
                    # Legacy rect seed: most of the rect is empty space.
                    # Only a candidate substantially inside it (painting
                    # over the preserved lettering) is blocked.
                    if collision == 0 and rect_collision <= max(
                        24, int(0.10 * max(1, int(mask.sum())))
                    ):
                        rect_collision = 0
                    collision += protected_collision + rect_collision
                    cand_frame = item_stats.get("frame")
                    dedup_frame = False
                    shared_frame = False
                    for placed_frame, placed_words in placed_frames:
                        if _frame_iou(cand_frame, placed_frame) >= 0.9:
                            if placed_words == translation.strip():
                                dedup_frame = True
                            else:
                                shared_frame = True
                        elif (
                            collision > 0
                            and placed_words == translation.strip()
                            and cand_frame is not None
                            and placed_frame is not None
                        ):
                            # Same overlap-dedup rule as the pre-render
                            # pass above: identical text must not paint twice.
                            dx_ok = max(cand_frame[0], placed_frame[0]) < min(cand_frame[2], placed_frame[2])
                            dy_ok = max(cand_frame[1], placed_frame[1]) <= min(cand_frame[3], placed_frame[3]) + 24
                            if dx_ok and dy_ok:
                                dedup_frame = True
                    if dedup_frame:
                        verdict["guard"] = "dedup_frame"
                        continue
                    if shared_frame:
                        verdict["shared_frame"] = True
                    guard = "clear"
                    if item_stats.get("layout_score") is not None and overlap:
                        reflow = _fit_around_ink(render_base, render_text, attempts[item[1]],
                                                 effective_style, placed_boxes, placed_mask | protected_mask)
                        if reflow is not None and (style.get("anchor_center") is not None or authorized is None or _ink_inside_placement(
                                reflow[1], reflow[2], authorized, effective_style["bubble_mask"])):
                            candidate, mask, box, item_stats = reflow
                            cand_frame = item_stats.get("frame")
                            collision = overlap = 0
                            guard = "recomposed"
                        else:
                            collision = max(collision, overlap)
                    box_area = max(1, (box[2] - box[0]) * (box[3] - box[1])) if box is not None else 1
                    free_bbox_blocked = authorized is None and box is not None and overlap >= max(64, int(0.05 * box_area))
                    if collision == 0 and not free_bbox_blocked:
                        if auto_contrast_scope:
                            if guard == "recomposed":
                                median_contrast = _median_render_contrast(render_base, candidate, mask, box)
                                low_contrast_painted = median_contrast is not None and median_contrast < 45.0
                            else:
                                low_contrast_painted = item_low_contrast
                        _paste_ink(image, candidate, mask, box)
                        _invalidate_img_scratch()
                        if box is not None:
                            placed_boxes.append(box)
                            if mask.shape == (box[3] - box[1], box[2] - box[0]):
                                placed_mask[box[1]:box[3], box[0]:box[2]] |= mask
                            else:
                                placed_mask |= mask
                        else:
                            placed_mask |= mask
                        if cand_frame is not None:
                            placed_frames.append((cand_frame, translation.strip()))
                        verdict.update(guard=guard, bbox_overlap=overlap)
                        verdict.update(_stats_verdict_fields(item_stats, cand_frame, item[1]))
                        if (anchored_layout and authorized is not None
                                and not _ink_inside_placement(mask, box, authorized, style["bubble_mask"])):
                            verdict["mask_overflow"] = True
                        painted = True
                        painted_stats = item_stats
                        break
                    key = (collision, overlap)
                    if best is None or key < best[0]:
                        best = (key, None, None, box, item_stats, item[1])
                if not painted and best is not None:
                    # Collision fallback for every object, including
                    # authorized-chamber and compose-layout ones: the old
                    # gate (layout_score None + authorized None) meant a
                    # double-bubble lobe that collided was dropped as
                    # skipped_collision with no shift/stack attempt
                    # (Asura ch4 p60 lost dialogue). Ink-inside-authorized
                    # checks below still guard placement.
                    _, _, _, box, item_stats, best_attempt = best
                    cand_frame = item_stats.get("frame") or authorized
                    cand_fit = item_stats.get("fit_box") or cand_frame
                    dy = None
                    if box is not None:
                        dy = _clearing_shift(
                            box, placed_boxes, img_h, frame=cand_frame,
                            anchor_box=cand_fit,
                            placed_tops=[b[1] for b in placed_boxes],
                            cand_top=box[1])
                    if box is not None and dy and abs(dy) <= INK_SHIFT_CAP:
                        base_box = item_stats.get("attempt_box") or cand_fit or cand_frame or box
                        shift_box = (base_box[0], base_box[1] + dy,
                                     base_box[2], base_box[3] + dy)
                        shifted_res = _rerender_non_colliding(
                            image, render_text, shift_box, effective_style, placed_mask | protected_mask,
                            frame_bound=cand_frame)
                        if shifted_res is not None:
                            scandidate, smask, sbox_ink, sstats = shifted_res
                            b_outline = style.get("bubble_mask")
                            if b_outline is None or _ink_inside_placement(
                                smask, sbox_ink, authorized or cand_frame or (0, 0, img_w, img_h), b_outline
                            ):
                                if auto_contrast_scope:
                                    median_contrast = _median_render_contrast(image, scandidate, smask, sbox_ink)
                                    low_contrast_painted = median_contrast is not None and median_contrast < 45.0
                                _paste_ink(image, scandidate, smask, sbox_ink)
                                _invalidate_img_scratch()
                                placed_boxes.append(sbox_ink)
                                placed_mask |= smask
                                sframe = sstats.get("frame") or cand_frame
                                if sframe is not None:
                                    placed_frames.append((sframe, translation.strip()))
                                verdict.update({"guard": "shifted", "shift_dy": dy})
                                verdict.update(_stats_verdict_fields(sstats, sframe, best_attempt))
                                painted = True
                                painted_stats = sstats
                    if not painted:
                        stacked = None
                        if cand_frame is not None and cand_fit is not None:
                            blockers = [b for b in (*placed_boxes, *legacy_reserved)
                                        if b[0] < cand_fit[2] and cand_fit[0] < b[2]
                                        and b[1] < cand_fit[3] and cand_fit[1] < b[3]]
                            if blockers:
                                below_top = max(b[3] for b in blockers) + INK_GAP
                                above_bottom = min(b[1] for b in blockers) - INK_GAP
                                tries = []
                                if below_top < cand_frame[3]:
                                    tries.append((cand_frame[0], below_top,
                                                  cand_frame[2], cand_frame[3]))
                                if cand_frame[1] < above_bottom:
                                    tries.append((cand_frame[0], cand_frame[1],
                                                  cand_frame[2], above_bottom))
                                frame_mid = (cand_frame[1] + cand_frame[3]) // 2
                                block_mid = (min(b[1] for b in blockers)
                                             + max(b[3] for b in blockers)) // 2
                                if frame_mid < block_mid:
                                    tries.reverse()
                                # No left/right strip tries: squeezing the
                                # text into the strip beside a blocker
                                # paints it off-anchor, often white on
                                # white (ch2 p15).  Above/below inside the
                                # frame, else skipped_collision + review.
                                for sbox in tries:
                                    res = _rerender_non_colliding(
                                        image, render_text, sbox, effective_style,
                                        placed_mask | protected_mask, frame_bound=cand_frame)
                                    if res is not None:
                                        b_outline = style.get("bubble_mask")
                                        if b_outline is None or _ink_inside_placement(
                                            res[1], res[2], authorized or cand_frame or (0, 0, img_w, img_h), b_outline
                                        ):
                                            stacked = res
                                            break
                        if stacked is not None:
                            scandidate, smask, sbox_ink, sstats = stacked
                            if auto_contrast_scope:
                                median_contrast = _median_render_contrast(image, scandidate, smask, sbox_ink)
                                low_contrast_painted = median_contrast is not None and median_contrast < 45.0
                            _paste_ink(image, scandidate, smask, sbox_ink)
                            _invalidate_img_scratch()
                            placed_boxes.append(sbox_ink)
                            placed_mask |= smask
                            sframe = sstats.get("frame") or cand_frame
                            placed_frames.append((sframe, translation.strip()))
                            verdict.update({"guard": "stacked"})
                            verdict.update(_stats_verdict_fields(sstats, sframe, best_attempt))
                            painted = True
                            painted_stats = sstats
                        else:
                            logger.warning(
                                "Chapter {} page {} object {} skipped due to unresolvable collision",
                                req.chapter_id, req.page_index, oid)
                            verdict.update({
                                "guard": "skipped_collision",
                                "review": True,
                            })
                            verdict.update(_stats_verdict_fields(item_stats, cand_frame, best_attempt))
                            verdict["fallbacks"] = (
                                list(verdict.get("fallbacks") or []) + ["skipped_collision"]
                            )
                if not painted and best is not None and (authorized is not None or best[4].get("layout_score") is not None):
                    verdict.update(guard="skipped_collision", review=True)
                    verdict.update(_stats_verdict_fields(best[4], best[4].get("frame"), best[5]))
                if painted:
                    verdict.pop("review", None)
                    if style.get("anchor_center") is not None and painted_stats is not None:
                        if painted_stats.get("anchor_shift_capped"):
                            verdict["anchor_shift_capped"] = True
                            verdict["review"] = True
                        if authorized is None and painted_stats.get("spills_letter_box"):
                            verdict["art_overlap"] = True
                            verdict["review"] = True
                        fp = painted_stats.get("raster_footprint")
                        ext = fp[0] if isinstance(fp, tuple) and len(fp) == 2 else (
                            painted_stats.get("draw_box") or painted_stats.get("ink_box"))
                        if (isinstance(ext, (tuple, list)) and len(ext) == 4
                                and (ext[0] < 0 or ext[1] < 0 or ext[2] > img_w or ext[3] > img_h)):
                            verdict["guard"] = "balloon_overset"
                            verdict["page_overflow"] = True
                    if verdict.get("mask_overflow"):
                        verdict["review"] = True
                        # Guard must not say clear for ink outside the
                        # authorized outline (worst-12 manga p5).
                        if verdict.get("guard") in (None, "clear"):
                            verdict["guard"] = "mask_overflow"
                    if verdict.get("ant_text"):
                        verdict["review"] = True
                        if verdict.get("guard") in (None, "clear"):
                            verdict["guard"] = "ant_text"
                    if low_contrast_painted:
                        verdict.update(guard="low_render_contrast", review=True)
                if stale_outline:
                    verdict["stale_outline"] = True
                if oid in chambers:
                    verdict["owned_chamber"] = True
                if not painted:
                    seen_keys.discard(dup_key)
                if not painted and pair:
                    seen_keys.discard(dup_key)
                    pending.appendleft(original)
                    continue
                if not painted and verdict.get("guard") not in ("dedup_frame",):
                    verdict.setdefault("guard", "no_visible_ink")
                    verdict["review"] = True
                if verdicts is not None:
                    verdicts.append(verdict)
                if painted:
                    rendered_count += 1
                    if pair:
                        consumed.update(joined_ids)
                        rendered_count += len(joined_ids)
                        if verdicts is not None:
                            verdicts.extend({"id": other_id, "guard": "joined_in_bubble", "with": oid}
                                            for other_id in joined_ids)
                continue
        except Exception as e:
            logger.opt(exception=True).error(
                "Chapter {} page {} object {} operation 'render_text_in_box' failed: {}",
                req.chapter_id, req.page_index, oid, e,
            )
            raise HTTPException(
                500,
                f"Chèn chữ thất bại (vùng {oid})",
                headers={"X-Failed-Object-Id": str(oid)},
            ) from e

    # Try deterministic priority orders without displacing already rendered
    # objects (fixed iteration cap, never wall-clock gated so output is reproducible).
    if not _priority and 2 <= len(text_objects) <= 40:
        new_verdicts = verdicts[verdict_start:]
        failed = {v["id"] for v in new_verdicts if v.get("guard") == "skipped_collision"}
        regions = {obj["id"]: box_bounds(_render_region_for_text_object(obj)) for obj in text_objects if obj.get("id")}
        component = set(failed)
        for _ in range(8):
            neighbours = {oid for oid, region in regions.items() if region is not None
                          and any(regions.get(member) is not None and _boxes_overlap(region, regions[member])
                                  for member in component)}
            if neighbours <= component:
                break
            component |= neighbours
            if len(component) > 8:
                break
        if failed and 2 <= len(component) <= 8:
            priorities = [frozenset(failed)]
            for oid in sorted(failed, key=lambda key: (
                    (regions[key][2] - regions[key][0]) * (regions[key][3] - regions[key][1])
                    if regions.get(key) else 0, str(key))):
                single = frozenset((oid,))
                if single not in priorities:
                    priorities.append(single)
                if len(priorities) == 3:
                    break
            passed = {v["id"] for v in new_verdicts if not v.get("review")}
            for priority in priorities:
                alternative = clean.copy()
                alternate_verdicts = []
                alternate_count = render_text_objects(
                    alternative, req, text_objects, colors_dict, fonts_dict, font_sizes_dict,
                    bolds_dict, stroke_w_dict, stroke_c_dict, bg_colors_dict, radii_dict,
                    horizontal_aligns_dict, vertical_aligns_dict, core_y1, core_y2,
                    alternate_verdicts, size_bands, source_image_loader, protected_regions,
                    source_boxes, _priority=priority,
                    allow_multi_box_merge=allow_multi_box_merge,
                    patterned_bg_halo=patterned_bg_halo,
                    compact_word_floor=compact_word_floor)
                alternate_passed = {v["id"] for v in alternate_verdicts if not v.get("review")}
                if alternate_count > rendered_count and passed <= alternate_passed:
                    image.paste(alternative)
                    verdicts[verdict_start:] = alternate_verdicts
                    rendered_count = alternate_count
                    passed = alternate_passed
                    if not any(v.get("guard") == "skipped_collision" for v in alternate_verdicts):
                        break
    return rendered_count
