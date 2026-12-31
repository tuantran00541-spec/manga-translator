"""Modular 1-way render stages extracted from page_renderer.render_text_objects.

Stages:
  - Stage 0 (Prepare): ``dedup_render_objects``, ``is_merged_source_box``,
    ``restore_non_story_smear``, ``resolve_source_cap_px``, ``recover_pca_angle_deg``
  - Stage 1 (Pre-fit gate): ``check_uncleaned_source_box``
  - Stage 2 (Place / Collision recovery): ``resolve_collision_fallback``
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
from PIL import Image

from app.logging_config import logger
from app.mask_store import decode_mask_value
from app.render._page_renderer_helpers import (
    INK_GAP,
    INK_SHIFT_CAP,
    _boxes_overlap,
    _clearing_shift,
    _ink_inside_placement,
    _is_auto_style,
    _median_render_contrast,
    _object_translation,
    _paste_ink,
    _rerender_non_colliding,
    _stats_verdict_fields,
    _uses_auto_geometry,
    _valid_region,
)
from app.render.placement import box_bounds, source_box_ids
from app.render.size_bands import preferred_dialogue_cap, uses_dialogue_size
from app.render.source_size import source_cap_px


def dedup_render_objects(objects: list[dict], req, verdicts: list | None) -> set:
    """Drop smaller overlapping regions that duplicate an existing translation."""
    consumed: set = set()
    seen_by_area: list[tuple[int, object, str, tuple[int, int, int, int]]] = []
    for obj in objects:
        tr = str(_object_translation(req, obj) or "").strip()
        reg = obj.get("region")
        if not tr or not isinstance(reg, dict) or not obj.get("id"):
            continue
        try:
            rx1, ry1, rx2, ry2 = int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"])
        except (KeyError, TypeError, ValueError):
            continue
        area = max(0, rx2 - rx1) * max(0, ry2 - ry1)
        seen_by_area.append((area, obj["id"], tr, (rx1, ry1, rx2, ry2)))
    seen_by_area.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[object, str, tuple[int, int, int, int]]] = []

    def _norm_words(value: str) -> str:
        return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))

    for area, oid, tr, rect in seen_by_area:
        norm = _norm_words(tr)
        if any(
            (
                ktr == tr
                and max(rect[0], kr[0]) < min(rect[2], kr[2])
                and max(rect[1], kr[1]) <= min(rect[3], kr[3]) + 24
            )
            or (
                norm
                and len(norm) >= 2
                and norm != _norm_words(ktr)
                and f" {norm} " in f" {_norm_words(ktr)} "
                and area > 0
                and (
                    max(0, min(rect[2], kr[2]) - max(rect[0], kr[0]))
                    * max(0, min(rect[3], kr[3]) - max(rect[1], kr[1]))
                )
                >= 0.9 * area
            )
            for _koid, ktr, kr in kept
        ):
            consumed.add(oid)
            if verdicts is not None:
                verdicts.append({"id": oid, "guard": "dedup_frame", "review": True})
        else:
            kept.append((oid, tr, rect))
    return consumed


def restore_non_story_smear(
    obj: dict,
    oid,
    objects: list[dict],
    req,
    image: Image.Image,
    placed_boxes: list[tuple[int, int, int, int]],
    source_image_loader,
    get_raw_bgr,
    get_clean_bgr,
    invalidate_scratch,
    verdicts: list | None,
) -> None:
    """Restore raw pixels onto output canvas for half-erased verified credit smears."""
    from app.inpaint.cleanup_verification import seed_retained_share
    from app.region_policy import object_non_story_credit_text

    if (
        str(obj.get("editorial_disposition") or "").lower() != "non_story"
        or not object_non_story_credit_text(obj)
        or source_image_loader is None
        or not _valid_region(obj.get("region"))
    ):
        return

    img_w, img_h = image.size
    reg = obj["region"]
    rx1 = max(0, min(img_w, int(reg["x1"])))
    ry1 = max(0, min(img_h, int(reg["y1"])))
    rx2 = max(0, min(img_w, int(reg["x2"])))
    ry2 = max(0, min(img_h, int(reg["y2"])))
    orig_rect = (rx1, ry1, rx2, ry2)

    merged_ids: set[int] = {id(obj)}
    changed = True
    while changed:
        changed = False
        for other in objects:
            if id(other) in merged_ids or not _valid_region(other.get("region")):
                continue
            if str(other.get("editorial_disposition") or "").lower() != "non_story":
                continue
            if str(_object_translation(req, other) or "").strip():
                continue
            oreg = other["region"]
            ox1, oy1, ox2, oy2 = int(oreg["x1"]), int(oreg["y1"]), int(oreg["x2"]), int(oreg["y2"])
            if rx1 < ox2 and ox1 < rx2 and ry1 < oy2 and oy1 < ry2:
                rx1, ry1 = min(rx1, ox1), min(ry1, oy1)
                rx2, ry2 = max(rx2, ox2), max(ry2, oy2)
                merged_ids.add(id(other))
                changed = True

    rx1, ry1 = max(0, min(img_w, rx1)), max(0, min(img_h, ry1))
    rx2, ry2 = max(0, min(img_w, rx2)), max(0, min(img_h, ry2))
    if rx1 >= rx2 or ry1 >= ry2:
        return
    if any(rx1 < px2 and px1 < rx2 and ry1 < py2 and py1 < ry2 for px1, py1, px2, py2 in placed_boxes):
        return

    seed = decode_mask_value(obj.get("letters_mask"))
    raw_bgr = get_raw_bgr()
    share = seed_retained_share(raw_bgr, get_clean_bgr(), orig_rect, seed) if raw_bgr is not None else None
    if share is not None and share >= 0.12:
        raw_src = source_image_loader()
        if raw_src is not None and raw_src.size == image.size:
            raw_rgb = raw_src if raw_src.mode == image.mode else raw_src.convert(image.mode)
            image.paste(raw_rgb.crop((rx1, ry1, rx2, ry2)), (rx1, ry1))
            invalidate_scratch()
            if verdicts is not None:
                verdicts.append({
                    "id": oid,
                    "guard": "non_story_smear_preserved",
                    "seed_retained_share": round(share, 3),
                })


def is_merged_source_box(obj: dict, coords_raw: tuple[int, int, int, int]) -> bool:
    """True when letters_mask holds the anchor cluster plus a far secondary glyph cluster."""
    letters = decode_mask_value(obj.get("letters_mask"))
    lb = obj.get("letter_bounds")
    if (
        letters is None
        or not isinstance(lb, dict)
        or letters.shape != (coords_raw[3] - coords_raw[1], coords_raw[2] - coords_raw[0])
    ):
        return False
    _n, _lab, stats, _cent = cv2.connectedComponentsWithStats((letters > 0).astype(np.uint8), connectivity=8)
    secondary = 0
    secondary_area = 0
    for st in stats[1:]:
        if st[4] < 400:
            continue
        bx1, by1 = coords_raw[0] + int(st[0]), coords_raw[1] + int(st[1])
        bx2, by2 = bx1 + int(st[2]), by1 + int(st[3])
        if (
            bx2 < int(lb["x1"]) - 96
            or bx1 > int(lb["x2"]) + 96
            or by2 < int(lb["y1"]) - 96
            or by1 > int(lb["y2"]) + 96
        ):
            secondary += 1
            secondary_area += int(st[4])
    return secondary >= 3 and secondary_area >= 2000


def resolve_source_cap_px(
    obj: dict,
    translation: str,
    coords_raw: tuple[int, int, int, int],
    clamped_coords: tuple[int, int, int, int],
    *,
    requested_size,
    crosses_core: bool,
    auto_text: bool,
    container: str | None,
    role_key: str,
    manifest_cap,
    size_bands: dict | None,
    source_image_loader,
) -> float | int | None:
    """Single canonical source-cap resolver (replaces 3 duplicate measurement passes)."""
    effective_cap = manifest_cap
    frame_cap_measured = manifest_cap is not None
    cap_suppressed = False
    band_cap_applied = False

    def _measure_crop(source: Image.Image, rect: tuple[int, int, int, int]) -> float | int | None:
        sx1, sy1 = max(0, min(source.width, int(rect[0]))), max(0, min(source.height, int(rect[1])))
        sx2, sy2 = max(0, min(source.width, int(rect[2]))), max(0, min(source.height, int(rect[3])))
        if sx2 <= sx1 or sy2 <= sy1:
            return None
        bgr = np.asarray(source.crop((sx1, sy1, sx2, sy2)).convert("RGB"))[:, :, ::-1]
        ocr_compact = "".join(str(obj.get("ocr_text") or "").split())
        short_text = len("".join(translation.split())) <= 2 or (0 < len(ocr_compact) <= 3)
        cap = source_cap_px(bgr, (0, 0, sx2 - sx1, sy2 - sy1), min_pieces=1 if short_text else 3)
        if cap is None and not short_text:
            cap = source_cap_px(bgr, (0, 0, sx2 - sx1, sy2 - sy1), min_pieces=1)
        return cap

    can_measure = (
        auto_text
        and _uses_auto_geometry(obj)
        and _is_auto_style(requested_size)
        and source_image_loader is not None
    )
    if can_measure and not crosses_core:
        source = source_image_loader()
        if source is not None:
            lb = obj.get("letter_bounds")
            region_bounds = box_bounds(obj.get("region"))
            rect = coords_raw
            if _valid_region(lb) and region_bounds is not None:
                lb_box = tuple(int(lb[k]) for k in ("x1", "y1", "x2", "y2"))
                if _boxes_overlap(lb_box, region_bounds):
                    rect = lb_box
            raw_cap = _measure_crop(source, rect)
            if raw_cap is not None:
                if raw_cap >= 100 and raw_cap > 0.5 * min(
                    coords_raw[2] - coords_raw[0], coords_raw[3] - coords_raw[1]
                ):
                    if manifest_cap is not None:
                        effective_cap = manifest_cap
                        frame_cap_measured = True
                    else:
                        effective_cap = None
                        frame_cap_measured = False
                        cap_suppressed = True
                else:
                    effective_cap = raw_cap
                    frame_cap_measured = True

    if (
        not frame_cap_measured
        and not crosses_core
        and _is_auto_style(requested_size)
        and uses_dialogue_size(obj)
        and isinstance(size_bands, dict)
        and "dialogue" in size_bands
    ):
        effective_cap = preferred_dialogue_cap(size_bands["dialogue"])
        band_cap_applied = True
    elif not crosses_core and effective_cap is None and isinstance(size_bands, dict):
        band = size_bands.get(role_key) or size_bands.get("dialogue")
        if isinstance(band, (list, tuple)) and len(band) == 2:
            effective_cap = preferred_dialogue_cap(band)

    if effective_cap is None and container == "free" and can_measure:
        source = source_image_loader()
        if source is not None:
            effective_cap = _measure_crop(source, clamped_coords)

    # Single fallback when band/frame didn't measure (e.g. manifest_cap was None and
    # initial crop missed or returned tiny cap).
    if (
        not band_cap_applied
        and not frame_cap_measured
        and not cap_suppressed
        and can_measure
        and not crosses_core
        and (effective_cap is None or float(effective_cap) < 48)
    ):
        source = source_image_loader()
        if source is not None:
            raw_cap = _measure_crop(source, clamped_coords)
            if raw_cap is not None and (
                effective_cap is None or raw_cap >= max(20, 1.65 * float(effective_cap))
            ):
                effective_cap = raw_cap

    return effective_cap


def recover_pca_angle_deg(obj: dict, decoded_letters: np.ndarray, role_key: str) -> float | None:
    """Estimate slant angle (8..35 deg) from wide single-line system/UI letters_mask."""
    if not (role_key == "system_ui" or str(obj.get("vision_kind") or "").lower() in ("ui", "system")):
        return None
    if not _valid_region(obj.get("letter_bounds")):
        return None
    lb = obj["letter_bounds"]
    lb_w = int(lb["x2"]) - int(lb["x1"])
    lb_h = max(1, int(lb["y2"]) - int(lb["y1"]))
    ys, xs = np.nonzero(decoded_letters > 0)
    if lb_w < 1.6 * lb_h or len(xs) < 500:
        return None
    pts = np.column_stack([xs, ys]).astype(float)
    cov = np.cov((pts - pts.mean(axis=0)).T)
    vals, vecs = np.linalg.eigh(cov)
    if vals[1] < 4.0 * max(vals[0], 1e-9):
        return None
    ang = math.degrees(math.atan2(float(vecs[1, 1]), float(vecs[0, 1])))
    ang = ((ang + 90.0) % 180.0) - 90.0
    if 8.0 <= abs(ang) <= 35.0:
        return round(ang, 1)
    return None


def check_uncleaned_source_box(
    obj: dict,
    oid,
    coords: tuple[int, int, int, int],
    style: dict,
    role_key: str,
    *,
    auto_text: bool,
    source_boxes: dict | None,
    source_image_loader,
    clean: Image.Image,
    image: Image.Image,
    protected_regions,
    placed_boxes: list[tuple[int, int, int, int]],
    get_raw_bgr,
    get_clean_bgr,
    invalidate_scratch,
    verdicts: list | None,
) -> bool:
    """Return True if the box still carries uncleaned source ink and must skip drawing."""
    if not (auto_text and source_boxes is not None and source_image_loader is not None):
        return False
    src_ids = source_box_ids(obj)
    has_deferred_box = any(
        isinstance(source_boxes.get(sid), dict)
        and (source_boxes[sid].get("deferred_reason") or source_boxes[sid].get("safe_to_inpaint") is False)
        for sid in src_ids
    )
    is_sfx_role = role_key == "sfx"
    is_ui_role = role_key in ("system_ui", "ui")
    if not (has_deferred_box or is_sfx_role or is_ui_role):
        return False
    raw_src = source_image_loader()
    if raw_src is None or raw_src.size != clean.size:
        return False

    from app.inpaint.cleanup_verification import retained_source_ink_stats

    check_rect = coords if is_sfx_role else (style.get("source_letter_box") or coords)
    raw_bgr = get_raw_bgr()
    clean_bgr = get_clean_bgr()
    ink_stats = retained_source_ink_stats(
        raw_bgr,
        clean_bgr,
        tuple(int(v) for v in check_rect),
        preserve_regions=protected_regions,
        bubble_mask=None if is_sfx_role else obj.get("bubble_mask"),
    )
    if ink_stats is None:
        return False
    clamped_rect, fg_mask, ink_cnt, ret_cnt, mean_diff = ink_stats
    if is_sfx_role and fg_mask is not None and ink_cnt > 0:
        cx1, cy1, cx2, cy2 = clamped_rect
        ink_diff = float(np.mean(np.abs(
            raw_bgr[cy1:cy2, cx1:cx2][fg_mask].astype(np.float32)
            - clean_bgr[cy1:cy2, cx1:cx2][fg_mask].astype(np.float32)
        )))
    else:
        ink_diff = mean_diff
    mean_limit = 10.0 if is_sfx_role else 2.5
    if not (ink_cnt >= 24 and ret_cnt / ink_cnt >= 0.75 and ink_diff < mean_limit):
        return False

    if is_sfx_role:
        img_w, img_h = image.size
        rx1, ry1 = max(0, min(img_w, int(coords[0]))), max(0, min(img_h, int(coords[1])))
        rx2, ry2 = max(0, min(img_w, int(coords[2]))), max(0, min(img_h, int(coords[3])))
        overlaps_placed = any(
            rx1 < px2 and px1 < rx2 and ry1 < py2 and py1 < ry2
            for px1, py1, px2, py2 in placed_boxes
        )
        if rx1 < rx2 and ry1 < ry2 and not overlaps_placed:
            raw_rgb = raw_src if raw_src.mode == image.mode else raw_src.convert(image.mode)
            image.paste(raw_rgb.crop((rx1, ry1, rx2, ry2)), (rx1, ry1))
            invalidate_scratch()
    if verdicts is not None:
        verdicts.append({"id": oid, "guard": "uncleaned_source_box", "review": True})
    return True


def resolve_collision_fallback(
    image: Image.Image,
    render_text: str,
    translation: str,
    effective_style: dict,
    style: dict,
    best: tuple,
    authorized,
    placed_boxes: list[tuple[int, int, int, int]],
    placed_mask: np.ndarray,
    protected_mask: np.ndarray,
    placed_frames: list,
    legacy_reserved: list,
    verdict: dict,
    *,
    auto_contrast_scope: bool,
    req,
    oid,
    invalidate_scratch,
) -> tuple[bool, dict | None, bool]:
    """Bounded Stage-2 collision recovery: clearing shift -> vertical stack -> skip."""
    img_w, img_h = image.size
    _, _, _, box, item_stats, best_attempt = best
    cand_frame = item_stats.get("frame") or authorized
    cand_fit = item_stats.get("fit_box") or cand_frame
    low_contrast_painted = False

    dy = None
    if box is not None:
        dy = _clearing_shift(
            box, placed_boxes, img_h, frame=cand_frame,
            anchor_box=cand_fit,
            placed_tops=[b[1] for b in placed_boxes],
            cand_top=box[1],
        )
    if box is not None and dy and abs(dy) <= INK_SHIFT_CAP:
        base_box = item_stats.get("attempt_box") or cand_fit or cand_frame or box
        shift_box = (base_box[0], base_box[1] + dy, base_box[2], base_box[3] + dy)
        shifted_res = _rerender_non_colliding(
            image, render_text, shift_box, effective_style, placed_mask | protected_mask,
            frame_bound=cand_frame,
        )
        if shifted_res is not None:
            scandidate, smask, sbox_ink, sstats = shifted_res
            b_outline = style.get("bubble_mask")
            if b_outline is None or _ink_inside_placement(
                smask, sbox_ink, authorized or cand_frame or (0, 0, img_w, img_h), b_outline
            ):
                if auto_contrast_scope:
                    mc = _median_render_contrast(image, scandidate, smask, sbox_ink)
                    low_contrast_painted = mc is not None and mc < 45.0
                _paste_ink(image, scandidate, smask, sbox_ink)
                invalidate_scratch()
                placed_boxes.append(sbox_ink)
                placed_mask |= smask
                sframe = sstats.get("frame") or cand_frame
                if sframe is not None:
                    placed_frames.append((sframe, translation.strip()))
                verdict.update({"guard": "shifted", "shift_dy": dy})
                verdict.update(_stats_verdict_fields(sstats, sframe, best_attempt))
                return True, sstats, low_contrast_painted

    stacked = None
    if cand_frame is not None and cand_fit is not None:
        blockers = [
            b for b in (*placed_boxes, *legacy_reserved)
            if b[0] < cand_fit[2] and cand_fit[0] < b[2]
            and b[1] < cand_fit[3] and cand_fit[1] < b[3]
        ]
        if blockers:
            below_top = max(b[3] for b in blockers) + INK_GAP
            above_bottom = min(b[1] for b in blockers) - INK_GAP
            tries = []
            if below_top < cand_frame[3]:
                tries.append((cand_frame[0], below_top, cand_frame[2], cand_frame[3]))
            if cand_frame[1] < above_bottom:
                tries.append((cand_frame[0], cand_frame[1], cand_frame[2], above_bottom))
            frame_mid = (cand_frame[1] + cand_frame[3]) // 2
            block_mid = (min(b[1] for b in blockers) + max(b[3] for b in blockers)) // 2
            if frame_mid < block_mid:
                tries.reverse()
            for sbox in tries:
                res = _rerender_non_colliding(
                    image, render_text, sbox, effective_style,
                    placed_mask | protected_mask, frame_bound=cand_frame,
                )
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
            mc = _median_render_contrast(image, scandidate, smask, sbox_ink)
            low_contrast_painted = mc is not None and mc < 45.0
        _paste_ink(image, scandidate, smask, sbox_ink)
        invalidate_scratch()
        placed_boxes.append(sbox_ink)
        placed_mask |= smask
        sframe = sstats.get("frame") or cand_frame
        placed_frames.append((sframe, translation.strip()))
        verdict.update({"guard": "stacked"})
        verdict.update(_stats_verdict_fields(sstats, sframe, best_attempt))
        return True, sstats, low_contrast_painted

    logger.warning(
        "Chapter {} page {} object {} skipped due to unresolvable collision",
        req.chapter_id, req.page_index, oid,
    )
    verdict.update({"guard": "skipped_collision", "review": True})
    verdict.update(_stats_verdict_fields(item_stats, cand_frame, best_attempt))
    verdict["fallbacks"] = list(verdict.get("fallbacks") or []) + ["skipped_collision"]
    return False, None, False
