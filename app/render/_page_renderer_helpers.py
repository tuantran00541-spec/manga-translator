"""Shared helper functions for page_renderer and render routers."""
from __future__ import annotations

import re
import sys as _sys
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

from app.logging_config import logger
from app.ocr.visual_metadata import has_manual_color_profile, has_raw_color_profile
from app.region_policy import page_preserve_regions
from app.render.font_metrics import MinimumReadableLayoutError
from app.render.placement import detector_position, ink_window, source_ink_bounds
from app.render.text_renderer import render_text_in_box
from app.schemas import RenderRequest
from app.translation.vision import collapse_repeated_lines

LETTER_MARGIN = 0.15


def _get_render_text_in_box():
    mod = _sys.modules.get("app.render.page_renderer")
    return getattr(mod, "render_text_in_box", render_text_in_box) if mod is not None else render_text_in_box


def style_get(d: dict, idx: int, default=None):
    if not d:
        return default
    if idx in d:
        return d[idx]
    s = str(idx)
    if s in d:
        return d[s]
    return default


def _is_auto_style(value) -> bool:
    return value is None or value == "" or (
        isinstance(value, str) and value.strip().lower() == "auto"
    )


def _valid_region(region: object) -> bool:
    if not isinstance(region, dict):
        return False
    try:
        return (
            int(region["x1"]) < int(region["x2"])
            and int(region["y1"]) < int(region["y2"])
        )
    except (KeyError, TypeError, ValueError):
        return False


def _protected_boxes(regions, width, height, legacy_only=False):
    from app.preserve_ink import preserve_ink_mask

    for region in regions:
        if _valid_region(region):
            x1, y1, x2, y2 = (int(region[key]) for key in ("x1", "y1", "x2", "y2"))
            ink = preserve_ink_mask(region)
            if legacy_only and ink is not None:
                continue
            if ink is not None:
                ys, xs = np.nonzero(ink)
                x1, y1 = x1 + int(xs.min()), y1 + int(ys.min())
                x2, y2 = x1 + int(xs.max()) - int(xs.min()) + 1, y1 + int(ys.max()) - int(ys.min()) + 1
            box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
            if box[0] < box[2] and box[1] < box[3]:
                yield box


def _ink_mask(base: Image.Image, candidate: Image.Image):
    return np.any(np.asarray(candidate) != np.asarray(base), axis=2)


def _mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _render_diff(base, candidate, stats):
    extent = stats.get("draw_box")
    if extent is None:
        ink = _ink_mask(base, candidate)
        return ink, _mask_bbox(ink)
    x1, y1, x2, y2 = extent
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(base.width, x2), min(base.height, y2)
    mask = np.zeros((base.height, base.width), dtype=bool)
    if x1 >= x2 or y1 >= y2:
        return mask, None
    bounds = (x1, y1, x2, y2)
    diff = _ink_mask(base.crop(bounds), candidate.crop(bounds))
    mask[y1:y2, x1:x2] = diff
    box = _mask_bbox(diff)
    return mask, (x1 + box[0], y1 + box[1], x1 + box[2], y1 + box[3]) if box is not None else None


def _candidate_footprint(base, candidate, stats):
    changed, box = _render_diff(base, candidate, stats)
    plan = stats.get("layout_plan")
    footprint = plan.footprint(background=True) if plan is not None else stats.get("raster_footprint")
    if footprint is not None:
        (x1, y1, x2, y2), alpha = footprint
        a, b, c, d = max(0, x1), max(0, y1), min(base.width, x2), min(base.height, y2)
        if a < c and b < d:
            changed[b:d, a:c] |= alpha[b - y1:d - y1, a - x1:c - x1]
            ux1 = min(box[0], a) if box is not None else a
            uy1 = min(box[1], b) if box is not None else b
            ux2 = max(box[2], c) if box is not None else c
            uy2 = max(box[3], d) if box is not None else d
            sub = _mask_bbox(changed[uy1:uy2, ux1:ux2])
            box = (ux1 + sub[0], uy1 + sub[1], ux1 + sub[2], uy1 + sub[3]) if sub is not None else None
        elif box is None:
            box = None
    return changed, box


def _ink_inside_placement(changed, ink, coords, outline):
    if ink is None:
        return False
    return (
        ink[0] >= coords[0] - 2
        and ink[1] >= coords[1] - 2
        and ink[2] <= coords[2] + 2
        and ink[3] <= coords[3] + 2
    )


def _render_region_for_text_object(obj: dict) -> dict:
    region = obj.get("region") or {}
    ocr_region = obj.get("ocr_text_region")
    if (
        obj.get("auto_generated")
        and region == obj.get("auto_geometry")
        and _valid_region(ocr_region)
        and not _valid_region(obj.get("letter_bounds"))
        and not isinstance(obj.get("bubble_mask"), dict)
        and not obj.get("container")
        and obj.get("source_cap_px") is None
    ):
        return ocr_region
    return region


def _reflow_dialogue(text: str) -> str:
    paragraphs = re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n"))
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs if paragraph.strip())


def _object_translation(req, obj):
    return style_get(req.translations, obj.get("id"), obj.get("translation", ""))


def _default_color(obj: dict, profile: dict):
    if has_raw_color_profile(profile) or has_manual_color_profile(profile):
        return profile.get("fill")
    lettering = obj.get("lettering_color")
    if not _is_auto_style(lettering):
        return lettering
    return obj.get("ocr_text_color") or profile.get("fill")


def letter_box(obj: dict, region: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    bounds = obj.get("letter_bounds")
    if not _valid_region(bounds):
        return None
    x1, y1, x2, y2 = (int(bounds[k]) for k in ("x1", "y1", "x2", "y2"))
    margin = max(8, int(LETTER_MARGIN * min(x2 - x1, y2 - y1)))
    box = (
        max(region[0], x1 - margin),
        max(region[1], y1 - margin),
        min(region[2], x2 + margin),
        min(region[3], y2 + margin),
    )
    return box if box[0] < box[2] and box[1] < box[3] and box != tuple(region) else None


def cleanup_tmp(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def render_boxes_legacy(
    image: Image.Image,
    req: RenderRequest,
    page: dict,
    drafts: dict,
    colors_dict: dict,
    fonts_dict: dict,
    font_sizes_dict: dict,
    bolds_dict: dict,
    stroke_w_dict: dict,
    stroke_c_dict: dict,
    bg_colors_dict: dict,
    radii_dict: dict,
    *,
    source_image_loader=None,
    verdicts=None,
) -> int:
    rendered_count = 0
    protected = tuple(_protected_boxes(page_preserve_regions(page), *image.size))
    clean = image.copy() if source_image_loader is not None else image
    box_indices = set()
    for box_key in req.translations.keys():
        try:
            box_indices.add(int(box_key))
        except (TypeError, ValueError):
            continue

    for draft_key, d_val in drafts.items():
        parts = str(draft_key).split("_")
        if len(parts) == 2 and parts[0] == str(req.page_index):
            try:
                b_idx = int(parts[1])
                if isinstance(d_val, dict) and d_val.get("text"):
                    box_indices.add(b_idx)
            except ValueError:
                pass

    for box_idx in sorted(box_indices):
        if box_idx < 0 or box_idx >= len(page["boxes"]):
            continue
        box = page["boxes"][box_idx]
        if not isinstance(box, dict) or box.get("removed"):
            continue

        draft_key = f"{req.page_index}_{box_idx}"
        draft_item = drafts.get(draft_key, {})

        translation = style_get(req.translations, box_idx)
        if translation is None:
            translation = draft_item.get("text", "")
        translation = collapse_repeated_lines(translation)
        if not (translation or "").strip():
            continue

        img_w, img_h = image.size
        x1 = max(0, min(img_w, int(box["x1"])))
        y1 = max(0, min(img_h, int(box["y1"])))
        x2 = max(0, min(img_w, int(box["x2"])))
        y2 = max(0, min(img_h, int(box["y2"])))
        if x2 <= x1 or y2 <= y1:
            logger.warning(
                "Chapter {} page {} box {} invalid coordinates ({},{},{},{}) for image size ({},{}), skipping",
                req.chapter_id, req.page_index, box_idx, x1, y1, x2, y2, img_w, img_h,
            )
            continue
        coords = (x1, y1, x2, y2)
        locked = source_image_loader is not None and detector_position(box, {})
        if locked:
            anchor = source_ink_bounds(box, source_image_loader(), clean)
            if anchor is None:
                if verdicts is not None:
                    verdicts.append({"id": str(box_idx), "guard": "placement_unverified", "review": True})
                continue
            coords = ink_window(anchor, coords)

        box_color = style_get(colors_dict, box_idx)
        if box_color is None:
            box_color = draft_item.get("color", "auto")
        box_font = style_get(fonts_dict, box_idx)
        if box_font is None:
            box_font = draft_item.get("font", "default")
        box_size = style_get(font_sizes_dict, box_idx)
        if box_size is None:
            box_size = draft_item.get("fontSize", "auto")
        bold_val = style_get(bolds_dict, box_idx)
        if bold_val is None:
            bold_val = draft_item.get("bold", False)
        box_bold = bool(bold_val) if bold_val is not None else False
        stroke_w = style_get(stroke_w_dict, box_idx)
        if stroke_w is None:
            stroke_w = draft_item.get("strokeWidth", "auto")
        stroke_c = style_get(stroke_c_dict, box_idx)
        if stroke_c is None:
            stroke_c = draft_item.get("strokeColor", "auto")
        bg_c = style_get(bg_colors_dict, box_idx)
        if bg_c is None:
            bg_c = draft_item.get("bgColor", "transparent")
        r_raw = style_get(radii_dict, box_idx)
        if r_raw is None:
            r_raw = draft_item.get("cornerRadius", 0)
        stats = {"attempt_box": coords}
        try:
            r_val = int(r_raw or 0)
        except (TypeError, ValueError):
            r_val = 0

        try:
            legacy_profile = (
                box.get("ocr_color_profile")
                if _is_auto_style(box_color) and isinstance(box.get("ocr_color_profile"), dict)
                else None
            )
            candidate = _get_render_text_in_box()(
                image.copy(),
                translation.strip(),
                coords,
                fill=box_color,
                font_size=box_size,
                is_bold=box_bold,
                font_name=box_font or "default",
                stroke_width=stroke_w,
                stroke_color=stroke_c,
                bg_color=bg_c,
                corner_radius=r_val,
                color_profile=legacy_profile,
                adapt_contrast=_is_auto_style(box_color),
                lock_frame=locked,
                stats=stats,
            )
            if protected and any(_ink_mask(image.crop(area), candidate.crop(area)).any() for area in protected):
                if verdicts is not None:
                    verdicts.append({"id": str(box_idx), "guard": "skipped_collision", "review": True})
                continue
            changed, ink = _render_diff(image, candidate, stats)
            if ink is None or stats.get("visible_glyph") is False:
                if verdicts is not None:
                    verdicts.append({"id": str(box_idx), "guard": "no_visible_ink", "review": True})
                continue
            if locked and not _ink_inside_placement(changed, ink, coords, None):
                if verdicts is not None:
                    verdicts.append({"id": str(box_idx), "guard": "placement_outside_bounds", "review": True})
                continue
            image.paste(candidate)
            rendered_count += 1
        except Exception as e:
            if isinstance(e, MinimumReadableLayoutError):
                if verdicts is not None:
                    verdicts.append({"id": str(box_idx), "guard": "placement_overset", "review": True})
                continue
            logger.opt(exception=True).error(
                "Chapter {} page {} box {} operation 'render_text_in_box' failed: {}",
                req.chapter_id, req.page_index, box_idx, e,
            )
            raise HTTPException(500, f"Chèn chữ thất bại (ô {box_idx})") from e

    return rendered_count
