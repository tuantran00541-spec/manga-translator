import re
import math
from dataclasses import dataclass
from app.render.layout_plan import LayoutPlan
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from fastapi import HTTPException

from app.logging_config import logger
from app.detector.bubble_mask import clip_bubble_mask, shift_bubble_mask
from app.render.balloon_layout import anchor_coverage, balloon_chambers, owning_chamber, verified_outline
from app.render.composition import _interior
from app.render.display_lettering import render_source_sfx
from app.render.font_metrics import MinimumReadableLayoutError, parse_color
from app.render.placement import (
    anchor_union, bubble_mask_is_clean, detector_position,
    ink_window, source_ink_bounds,
)
from app.ocr.visual_metadata import has_manual_color_profile, has_raw_color_profile
from app.render.text_renderer import render_text_in_box
from app.region_policy import page_preserve_regions
from app.schemas import RenderRequest
from app.translation.vision import PLACEHOLDER_TRANSLATIONS, collapse_repeated_lines


# Wall-clock budget for the collision-retry optimization at the bottom of
# render_text_objects: a first pass that already spent this much time must not
# trigger up to four additional full-page re-renders of the same objects.
_RETRY_TIME_BUDGET_S = 12.0


import sys as _sys


def _get_render_text_in_box():
    mod = _sys.modules.get("app.render.page_renderer")
    return getattr(mod, "render_text_in_box", render_text_in_box) if mod is not None else render_text_in_box


def _get_balloon_chambers():
    mod = _sys.modules.get("app.render.page_renderer")
    return getattr(mod, "balloon_chambers", balloon_chambers) if mod is not None else balloon_chambers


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


def _frame_anchor_center(region, letter_box, locked: bool):
    """Anchor on the source letters when they sit inside the detector region.

    The old rule returned the letter centre only when it was within ~9px of
    the region centre -- i.e. only when it barely mattered. Webtoon detector
    regions routinely include art/spikes far beyond the bubble (gate 693:
    region/letter area >2 in 510/1094), so region-centre anchoring painted
    dialogue above the bubble (genius4 p36: region centre y=787, letter
    centre y=1024, 50,375px ink outside). Source letters are where the
    original text was; centre there when the letter box is coherent.
    """
    rx1, ry1, rx2, ry2 = (float(v) for v in region)
    cx, cy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
    if locked and isinstance(letter_box, (tuple, list)) and len(letter_box) == 4:
        lx1, ly1, lx2, ly2 = (float(v) for v in letter_box)
        if lx2 > lx1 and ly2 > ly1 and rx1 <= lx1 and ry1 <= ly1 \
                and lx2 <= rx2 and ly2 <= ry2:
            return ((lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0)
    return (cx, cy)


def _stored_containment_mask(mask, anchor):
    """Keep a stored bubble mask as containment surface when coherent.

    _placement_outline rejects spiky/shout masks (fill<0.42, edge density,
    centre shift) and the fallback then painted in the raw detector region
    with no bubble containment at all (region_no_frame = 95% of outside
    pixels on gate 693). A stored mask that covers the source letters and
    is not panel-sized is still the best-known bubble outline: keep it for
    fit/containment even when it is not trusted as a verified frame.
    """
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return None
    bbox = mask.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4 and anchor):
        return None
    bx1, by1, bx2, by2 = (float(v) for v in bbox)
    ax1, ay1, ax2, ay2 = (float(v) for v in anchor)
    anchor_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    bbox_area = max(0.0, (bx2 - bx1) * (by2 - by1))
    overlap = max(0.0, min(bx2, ax2) - max(bx1, ax1)) * max(0.0, min(by2, ay2) - max(by1, ay1))
    if overlap < 0.8 * anchor_area or bbox_area > 4.5 * anchor_area:
        return None
    return mask


def _resolve_ocr_style(requested, stored, ocr_value, fallback):
    value = requested if requested is not None else stored
    if _is_auto_style(value) and ocr_value not in (None, ""):
        return ocr_value
    return fallback if value is None else value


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
    """Tight ink bbox per preserve region (rect only for legacy regions).

    The rect is the detector proposal, not the protected surface: seeding
    collision/reserved geometry with it made correct candidates collide
    with empty space inside the rect (ch2 p15).
    """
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


def _seed_protected_mask(shape, regions):
    """Seed collision masks with preserve ink, not solid rects.

    Returns ``(ink_mask, rect_mask)``: regions carrying a real ink mask
    seed the first; legacy regions without one seed the second, where
    the caller applies a looser overlap tolerance because most of the
    rect is empty space, not glyph.
    """
    from app.preserve_ink import preserve_ink_mask, region_rect

    height, width = shape[:2]
    ink_mask = np.zeros((height, width), dtype=bool)
    rect_mask = np.zeros((height, width), dtype=bool)
    for region in regions or ():
        rect = region_rect(region)
        if rect is None:
            continue
        x1, y1 = max(0, rect[0]), max(0, rect[1])
        x2, y2 = min(width, rect[2]), min(height, rect[3])
        if x2 <= x1 or y2 <= y1:
            continue
        ink = preserve_ink_mask(region)
        if ink is None:
            rect_mask[y1:y2, x1:x2] = True
        else:
            ink_mask[y1:y2, x1:x2] |= ink[
                y1 - rect[1]:y2 - rect[1], x1 - rect[0]:x2 - rect[0]
            ]
    return ink_mask, rect_mask


def _rank_renders(rendered: list) -> list:
    def stats_of(item):
        return item[3] if len(item) > 3 and isinstance(item[3], dict) else {}

    def is_corrected(item):
        return (stats_of(item).get("fit_box") != stats_of(item).get("attempt_box")
                and stats_of(item).get("fit_box") is not None)

    # Prefer corrected geometry, but never discard an alternative before validation.
    return sorted(rendered, key=lambda item: (
        bool(stats_of(item).get("spills_letter_box")), bool(stats_of(item).get("below_share")),
        not is_corrected(item), stats_of(item).get("layout_score", float("inf")),
        item[0], -(stats_of(item).get("size") or 0), item[1]))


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
            changed[b:d, a:c] |= alpha[b-y1:d-y1, a-x1:c-x1]
            # Restrict bbox scan to the union of prior diff box and footprint (avoids scanning 20M+ full-tile pixels)
            ux1 = min(box[0], a) if box is not None else a
            uy1 = min(box[1], b) if box is not None else b
            ux2 = max(box[2], c) if box is not None else c
            uy2 = max(box[3], d) if box is not None else d
            sub = _mask_bbox(changed[uy1:uy2, ux1:ux2])
            box = (ux1 + sub[0], uy1 + sub[1], ux1 + sub[2], uy1 + sub[3]) if sub is not None else None
        elif box is None:
            box = None
    return changed, box


def _candidate_footprint_roi(base, candidate, stats):
    """ROI-only version of _candidate_footprint: returns (local_bool_mask, tight_box)."""
    extent = stats.get("draw_box")
    plan = stats.get("layout_plan")
    footprint = plan.footprint(background=True) if plan is not None else stats.get("raster_footprint")
    if extent is None:
        changed, box = _candidate_footprint(base, candidate, stats)
        if box is None:
            return None, None
        x1, y1, x2, y2 = box
        return changed[y1:y2, x1:x2].copy(), box

    w, h = base.width, base.height
    ex1, ey1 = max(0, extent[0]), max(0, extent[1])
    ex2, ey2 = min(w, extent[2]), min(h, extent[3])
    has_ext = ex1 < ex2 and ey1 < ey2

    has_fp = False
    fx1 = fy1 = fx2 = fy2 = 0
    fa = fb = fc = fd = 0
    fp_alpha = None
    if footprint is not None:
        (fx1, fy1, fx2, fy2), fp_alpha = footprint
        fa, fb, fc, fd = max(0, fx1), max(0, fy1), min(w, fx2), min(h, fy2)
        has_fp = fa < fc and fb < fd

    if not has_ext and not has_fp:
        return None, None

    if has_ext and has_fp:
        ux1, uy1 = min(ex1, fa), min(ey1, fb)
        ux2, uy2 = max(ex2, fc), max(ey2, fd)
    elif has_ext:
        ux1, uy1, ux2, uy2 = ex1, ey1, ex2, ey2
    else:
        ux1, uy1, ux2, uy2 = fa, fb, fc, fd

    roi = np.zeros((uy2 - uy1, ux2 - ux1), dtype=bool)
    if has_ext:
        bounds = (ex1, ey1, ex2, ey2)
        diff = _ink_mask(base.crop(bounds), candidate.crop(bounds))
        roi[ey1 - uy1:ey2 - uy1, ex1 - ux1:ex2 - ux1] = diff
    if has_fp:
        roi[fb - uy1:fd - uy1, fa - ux1:fc - ux1] |= fp_alpha[fb - fy1:fd - fy1, fa - fx1:fc - fx1]

    sub = _mask_bbox(roi)
    if sub is None:
        return None, None
    sx1, sy1, sx2, sy2 = sub
    local = roi[sy1:sy2, sx1:sx2].copy()
    return local, (ux1 + sx1, uy1 + sy1, ux1 + sx2, uy1 + sy2)


@dataclass(frozen=True)
class InkPatch:
    """Immutable candidate footprint; retain only changed pixels between attempts."""
    box: tuple[int, int, int, int] | None
    pixels: Image.Image | None
    changed: np.ndarray | None
    plan: LayoutPlan | None = None

    @classmethod
    def capture(cls, base, candidate, stats):
        local, box = _candidate_footprint_roi(base, candidate, stats)
        if box is None or local is None:
            return cls(None, None, None)
        local.setflags(write=False)
        return cls(box, candidate.crop(box), local, stats.get("layout_plan"))

    def patch_view(self):
        """Return (cropped_pixels, local_changed_mask, box) with zero full-page copy."""
        if self.box is None:
            return None, None, None
        return self.pixels, self.changed, self.box

    def materialize(self, base):
        mask = np.zeros((base.height, base.width), dtype=bool)
        if self.box is None:
            return base, mask, None
        x1, y1, x2, y2 = self.box
        mask[y1:y2, x1:x2] = self.changed
        candidate = base.copy()
        if self.plan is not None:
            self.plan.paint(candidate)
        else:
            candidate.paste(self.pixels, self.box, Image.fromarray(self.changed))
        return candidate, mask, self.box


def _paste_ink(image, candidate, mask, box):
    if box is not None:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        patch_img = candidate if candidate.size == (bw, bh) else candidate.crop(box)
        local_mask = mask if mask.shape == (bh, bw) else mask[y1:y2, x1:x2]
        image.paste(patch_img, box, Image.fromarray(local_mask))


def _median_render_contrast(
    base: Image.Image,
    candidate: Image.Image,
    mask: np.ndarray,
    box: tuple[int, int, int, int],
) -> float | None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    local_mask = mask if mask.shape == (bh, bw) else mask[y1:y2, x1:x2]
    if not np.any(local_mask):
        return None
    b_crop = base.crop(box)
    if b_crop.mode != "RGB":
        b_crop = b_crop.convert("RGB")
    c_crop = candidate if candidate.size == (bw, bh) else candidate.crop(box)
    if c_crop.mode != "RGB":
        c_crop = c_crop.convert("RGB")
    b_arr = np.asarray(b_crop, dtype=np.int16)
    c_arr = np.asarray(c_crop, dtype=np.int16)
    diffs = np.abs(c_arr - b_arr).max(axis=2)[local_mask]
    if not diffs.size:
        return None
    # Footprint includes halo/stroke pixels identical to the background (e.g. white
    # stroke on white paper); judge contrast on pixels the render actually changed.
    visible = diffs[diffs > 0]
    if not visible.size:
        return 0.0
    return float(np.median(visible))


def _boxes_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _bubble_outline(mask, region):
    if not isinstance(mask, dict) or mask.get("kind") != "bubble":
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in mask["bbox"])
    except (KeyError, TypeError, ValueError):
        return None
    if _boxes_overlap((x1, y1, x2, y2), region):
        return (x1, y1, x2, y2)
    return None


def _placement_outline(clean, anchors, mask, source_loader, verified, search_region, core):
    anchor = anchor_union(anchors)
    # A verified chamber mask from plan_balloon_regions may cover only
    # ~0.45-0.70 of the detector anchor when the Kiuyha box spills into
    # the neighbouring lobe of a double/stepped bubble (Asura ch4 p60:
    # coverage 0.646). Rejecting it at 0.72 dropped the chamber, fell
    # back to the overlapping detector region, and the collision guard
    # then swallowed the dialogue. 0.45 matches the partition proposal
    # threshold in plan_balloon_regions.
    min_coverage = .45 if verified else .72
    if _bubble_outline(mask, anchor) and all(anchor_coverage(mask, spot) >= min_coverage for spot in anchors):
        outline = mask
    elif search_region is not None:
        outline = verified_outline(clean, anchors, (), source_loader, search_region=search_region)
        verified = False
    else:
        return None
    bounds = _bubble_outline(outline, anchor)
    if bounds is None or not (core[0] <= bounds[1] < bounds[3] <= core[1]):
        return None
    raw_img = source_loader() if source_loader is not None else None
    if not bubble_mask_is_clean(outline, anchor, raw_img):
        return None
    chambers = _get_balloon_chambers()(outline)
    if not chambers:
        return outline
    owner = owning_chamber(chambers, anchor)
    if owner is not None and all(anchor_coverage(chambers[owner], spot) >= .72 for spot in anchors):
        return chambers[owner]
    # A verified outline whose anchor spans both lobes of a double
    # bubble is still the correct placement surface: returning None
    # centred the text on the raw detector region and left one lobe
    # empty (Asura ch4 p60 lower bubble). Keep the union outline so
    # composition sees both chambers.
    return outline if verified and all(anchor_coverage(outline, spot) >= min_coverage for spot in anchors) else None


def _ink_inside_placement(changed, box, bounds, outline):
    if box is None:
        return False
    x1, y1, x2, y2 = box
    left, top, right, bottom = bounds
    if x1 < left or y1 < top or x2 > right or y2 > bottom:
        return False
    local = changed if changed.shape == (y2 - y1, x2 - x1) else changed[y1:y2, x1:x2]
    return outline is None or not np.any(local & (_interior(box, outline, False) == 0))


INK_GAP = 4
INK_SHIFT_CAP = 64


def _fit_around_ink(base, text, box, style, placed_boxes, placed_mask):
    if str(style["bg_color"] or "").lower() not in ("", "none", "transparent"):
        return None
    reserved = tuple((x1 - INK_GAP, y1 - INK_GAP, x2 + INK_GAP, y2 + INK_GAP)
                     for x1, y1, x2, y2 in placed_boxes)
    stats = {"attempt_box": box}
    try:
        candidate = _render_in_region(base.copy(), text, box, stats=stats,
                                      **(style | {"reserved_boxes": reserved}))
    except ValueError:
        return None
    mask, ink = _candidate_footprint(base, candidate, stats)
    if ink is None or stats.get("visible_glyph") is False or np.any(mask & placed_mask):
        return None
    return candidate, mask, ink, stats


def _clearing_shift(cand_box, placed_boxes, height: int, frame=None, anchor_box=None,
                    placed_tops=None, cand_top=None):
    def clears(box):
        return not any(px1 < box[2] and box[0] < px2 and py1 < box[3] and box[1] < py2
                       for px1, py1, px2, py2 in placed_boxes)

    def allowed(dy):
        moved = (cand_box[0], cand_box[1] + dy, cand_box[2], cand_box[3] + dy)
        if moved[1] < 0 or moved[3] > height:
            return False
        if not clears(moved):
            return False
        if frame is not None:
            if moved[1] < frame[1] or moved[3] > frame[3]:
                return False
            anchor = anchor_box if anchor_box is not None else cand_box
            if anchor[1] + dy < frame[1] or anchor[3] + dy > frame[3]:
                return False
        if placed_tops is not None and cand_top is not None:
            new_top = cand_top + dy
            for pt in placed_tops:
                if (cand_top - pt) * (new_top - pt) < 0:
                    return False
        return True

    if clears(cand_box):
        return 0
    ups = [py1 - INK_GAP - cand_box[3] for px1, py1, px2, py2 in placed_boxes
           if px1 < cand_box[2] and cand_box[0] < px2 and py1 < cand_box[3] and cand_box[1] < py2]
    downs = [py2 + INK_GAP - cand_box[1] for px1, py1, px2, py2 in placed_boxes
             if px1 < cand_box[2] and cand_box[0] < px2 and py1 < cand_box[3] and cand_box[1] < py2]
    options = []
    if ups:
        dy = min(ups)
        if dy < 0 and allowed(dy):
            options.append(dy)
    if downs:
        dy = max(downs)
        if dy > 0 and allowed(dy):
            options.append(dy)
    if not options:
        return None
    return min(options, key=abs)


def _rerender_non_colliding(
    image: Image.Image,
    text: str,
    sbox: tuple[int, int, int, int],
    style: dict,
    placed_mask,
    frame_bound=None,
):
    if sbox[2] - sbox[0] < 16 or sbox[3] - sbox[1] < 16:
        return None
    sstats: dict = {"attempt_box": sbox}
    sub_mask = None
    if isinstance(style.get("bubble_mask"), dict):
        sub_mask = clip_bubble_mask(style["bubble_mask"], sbox)
        if style["bubble_mask"].get("kind") == "bubble" and sub_mask is None:
            return None
    # Keep the anchor when the retry box still contains it: stripping it
    # let the retry reflow anywhere in the strip, off the source lettering.
    anchor_center = style.get("anchor_center")
    keep_anchor = (
        isinstance(anchor_center, (tuple, list)) and len(anchor_center) == 2
        and sbox[0] <= anchor_center[0] <= sbox[2]
        and sbox[1] <= anchor_center[1] <= sbox[3]
    )
    sub_style = {**style, "bubble_mask": sub_mask, "letters": None,
                 "letters_box": None,
                 "source_letter_box": style.get("source_letter_box") if keep_anchor else None,
                 "anchor_center": anchor_center if keep_anchor else None,
                 "letter_block": None}
    try:
        scandidate = _render_in_region(image.copy(), text, sbox, stats=sstats, **sub_style)
    except ValueError:
        return None
    smask, sbox_ink = _candidate_footprint(image, scandidate, sstats)
    if sbox_ink is None or sstats.get("visible_glyph") is False or int((smask & placed_mask).sum()) != 0:
        return None
    if frame_bound is not None and not (
        frame_bound[0] <= sbox_ink[0]
        and frame_bound[1] <= sbox_ink[1]
        and sbox_ink[2] <= frame_bound[2]
        and sbox_ink[3] <= frame_bound[3]
    ):
        return None
    return (scandidate, smask, sbox_ink, sstats)


def _stats_verdict_fields(stats: dict, frame, attempt: int) -> dict:
    fields = {
        "attempt": attempt,
        "size": stats.get("size"),
        "lines": stats.get("lines"),
        "frame": frame,
        "frame_source": stats.get("frame_source"),
        "lobe": stats.get("lobe"),
        "fallbacks": stats.get("fallbacks", []),
        "stages_skipped": stats.get("stages_skipped", []),
        "band_narrowing": stats.get("band_narrowing", {}),
        "below_share": bool(stats.get("below_share")),
        "spills_letter_box": bool(stats.get("spills_letter_box")),
        "fill_fallback": stats.get("fill_fallback"),
        "edge_clearance": stats.get("edge_clearance"),
        "layout_score": stats.get("layout_score"),
        "preferred_size": stats.get("preferred_size"),
        "contained": stats.get("contained", True),
        "font_faces": stats.get("font_faces"),
    }
    if fields["font_faces"] is None and stats.get("layout_plan") is not None:
        from app.render.font_metrics import font_face_ids
        fields["font_faces"] = font_face_ids(stats["layout_plan"].font)
    if "sfx_angle" in stats:
        fields.update(sfx_angle=stats["sfx_angle"], sfx_tapered=stats["sfx_tapered"], sfx_font=stats["sfx_font"])
    if "sfx_depth_ratio" in stats:
        fields.update(sfx_depth_ratio=stats["sfx_depth_ratio"])
    if fields["contained"] is False:
        fields["mask_overflow"] = True
        fields["review"] = True
    # Worst-12 trace: ant text (size far below the preferred/band size,
    # e.g. 15 vs 68 in a sliver region) painted with guard=clear and no
    # review flag. Paint still happens; the verdict must say so.
    _size = fields.get("size")
    _preferred = fields.get("preferred_size")
    if (
        isinstance(_size, (int, float)) and isinstance(_preferred, (int, float))
        and _preferred > 0 and _size < 0.5 * _preferred
    ):
        fields["ant_text"] = True
        fields["review"] = True
    return fields


def _frame_iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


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


def _uses_auto_geometry(obj: dict) -> bool:
    return bool(obj.get("auto_generated") and obj.get("region") == obj.get("auto_geometry")
                and not obj.get("seam_owner"))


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


def _same_lettering_style(obj, other, style_maps):
    fields = ("style", "speaker", "enlarge")
    if ((obj.get("typography_role") or "dialogue") != (other.get("typography_role") or "dialogue")
            or any(obj.get(field) != other.get(field) for field in fields)
            or any(style_get(m, obj["id"]) != style_get(m, other["id"]) for m in style_maps)):
        return False
    profiles = (obj.get("ocr_color_profile"), other.get("ocr_color_profile"))
    a, b = [profile if isinstance(profile, dict) else {} for profile in profiles]
    if any(a.get(key) != b.get(key) for key in ("gradient", "stroke_color", "glow_color")):
        return False
    ac = parse_color(_default_color(obj, a), default=None)
    bc = parse_color(_default_color(other, b), default=None)
    if ac is None or bc is None or max(abs(x - y) for x, y in zip(ac, bc)) <= 24:
        return True
    return all(max(c) - min(c) <= 12 and max(c) <= 140 for c in (ac, bc))


def _nearby_balloon_anchors(a, b, am, bm):
    if am is not None and (_boxes_overlap(am["bbox"], b) or
                           (bm is not None and _boxes_overlap(am["bbox"], bm["bbox"]))):
        return True
    if bm is not None and _boxes_overlap(bm["bbox"], a):
        return True
    min_h = min(a[3] - a[1], b[3] - b[1])
    max_h = max(a[3] - a[1], b[3] - b[1])
    return (max(a[0], b[0]) - min(a[2], b[2]) <= min_h
            and max(a[1], b[1]) - min(a[3], b[3]) <= max_h)


def _plan_balloon_lettering(
    image,
    req,
    objects,
    style_maps,
    source_image_loader,
    core,
    source_anchors=None,
    *,
    allow_multi_box_merge: bool = False,
):
    candidates = []
    for obj in objects:
        oid = obj.get("id")
        mask = obj.get("bubble_mask")
        translation = _object_translation(req, obj)
        region = obj.get("letter_bounds")
        if not _valid_region(region):
            region = obj.get("region")
        if (not oid or obj.get("verified_balloon") or not _uses_auto_geometry(obj) or not _valid_region(region)
                or str(obj.get("container") or "").lower() not in ("bubble", "spiky")
                or not translation
                or translation.strip().lower() in PLACEHOLDER_TRANSLATIONS):
            continue
        text = _reflow_dialogue(translation)
        if source_anchors is not None:
            if oid not in source_anchors:
                continue
            bounds = anchor_union(source_anchors[oid])
        else:
            bounds = tuple(int(region[key]) for key in ("x1", "y1", "x2", "y2"))
        if not (0 <= bounds[0] < bounds[2] <= image.width and core[0] <= bounds[1] < bounds[3] <= core[1]):
            continue
        can_join = (allow_multi_box_merge
                    and translation == obj.get("auto_translation") and obj.get("font_selection_mode") != "user"
                    and obj.get("typography_role") in (None, "", "dialogue", "thought", "whisper", "shout", "dark_threat")
                    and obj.get("ocr_orientation") != "vertical"
                    and "\n" not in text and len(text) <= 150)
        candidates.append((obj, bounds, mask if _bubble_outline(mask, bounds) else None, text, can_join))

    available = {}
    outlines = {}
    adjacent = {}
    shared_groups: dict[tuple[int, int, int, int], tuple[dict, list[tuple[str, tuple[int, int, int, int]]]]] = {}
    for i, (obj, a, am, text, can_join) in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            other, b, bm, other_text, other_can_join = candidates[j]
            if (am is None and bm is None) or not _nearby_balloon_anchors(a, b, am, bm):
                continue
            common = verified_outline(image, (a, b), (am, bm), source_image_loader)
            if common is None or not (core[0] <= common["bbox"][1] < common["bbox"][3] <= core[1]):
                continue
            key = tuple(common["bbox"])
            if key not in available:
                available[key] = _get_balloon_chambers()(common)
            pieces = available[key]
            if pieces:
                first, second = owning_chamber(pieces, a), owning_chamber(pieces, b)
                if first is not None and second is not None and first != second:
                    outlines[obj["id"]] = pieces[first]
                    outlines[other["id"]] = pieces[second]
                    continue
            entry = shared_groups.setdefault(key, (common, []))
            member_ids = {mid for mid, _ in entry[1]}
            if obj["id"] not in member_ids:
                entry[1].append((obj["id"], a))
            if other["id"] not in member_ids:
                entry[1].append((other["id"], b))
    if shared_groups:
        from app.render.balloon_layout import _partition_mask_by_anchors

        for common, members in shared_groups.values():
            if len(members) < 2:
                continue
            split = _partition_mask_by_anchors(common, [bounds for _, bounds in members])
            if (
                len(split) == len(members)
                and all(
                    part is not None and anchor_coverage(part, bounds) >= 0.45
                    for part, (_, bounds) in zip(split, members)
                )
            ):
                for (mid, _), part in zip(members, split):
                    outlines[mid] = part

    groups = {}
    joined = set()
    for i, (obj, _, _, _, _) in enumerate(candidates):
        if i in joined or obj["id"] in outlines or i not in adjacent:
            continue
        _, common, direction = adjacent[i][0]
        group = [i]
        for member in group:
            for neighbour, mask, order in adjacent[member]:
                if (order != direction or neighbour in group or neighbour in joined
                        or candidates[neighbour][0]["id"] in outlines
                        or _frame_iou(mask["bbox"], common["bbox"]) < 0.9
                        or not _same_lettering_style(obj, candidates[neighbour][0], style_maps)
                        or anchor_coverage(common, candidates[neighbour][1]) < 0.72):
                    continue
                group.append(neighbour)
        if len(group) < 2:
            continue
        axis = 0 if direction == "row" else 1
        items = [candidates[j] for j in sorted(group, key=lambda j: candidates[j][1][axis])]
        words = " ".join(item[3] for item in items)
        if len(words) > 350:
            continue
        union = tuple((min if k < 2 else max)(item[1][k] for item in items) for k in range(4))
        region = dict(zip(("x1", "y1", "x2", "y2"), union))
        caps = [item[0]["source_cap_px"] for item in items
                if isinstance(item[0].get("source_cap_px"), (int, float)) and item[0]["source_cap_px"] > 0]
        merged = {**obj, "region": region, "letter_bounds": region, "letters_mask": None,
                  "bubble_mask": common, "translation": words, "auto_translation": words}
        if caps:
            merged["source_cap_px"] = round(median(caps))
        groups[obj["id"]] = (merged, tuple(candidates[j][0]["id"] for j in group if j != i))
        joined.update(group)
    return groups, outlines


LETTER_MARGIN = 0.15
FIT_INSET = 0.04


def letter_box(obj: dict, region: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    bounds = obj.get("letter_bounds")
    if not _valid_region(bounds):
        return None
    x1, y1, x2, y2 = (int(bounds[k]) for k in ("x1", "y1", "x2", "y2"))
    margin = max(8, int(LETTER_MARGIN * min(x2 - x1, y2 - y1)))
    box = (max(region[0], x1 - margin), max(region[1], y1 - margin),
           min(region[2], x2 + margin), min(region[3], y2 + margin))
    return box if box[0] < box[2] and box[1] < box[3] and box != tuple(region) else None


def fit_attempts(obj: dict, coords: tuple[int, int, int, int]) -> list:
    tight = letter_box(obj, coords)
    if not tight:
        return [coords]
    half = tuple((a + b) // 2 for a, b in zip(tight, coords))
    attempts = [tight, half, coords] if half != tight else [tight, coords]
    if str(obj.get("container") or "").lower() == "bubble":
        tall = (tight[0], coords[1], tight[2], coords[3])
        if tall not in attempts:
            attempts.insert(1, tall)
    bounds = obj.get("letter_bounds")
    pull = 0
    if _valid_region(bounds):
        pull = max(6, int(FIT_INSET * (int(bounds["x2"]) - int(bounds["x1"]))))
    if pull:
        attempts = [box if box[0] == tight[0] or box[2] - box[0] <= 2 * pull
                    else (box[0] + pull, box[1], box[2] - pull, box[3]) for box in attempts]
    return attempts


def _render_in_region(image: Image.Image, text: str, box: tuple[int, int, int, int], **style) -> Image.Image:
    zero_font_raw = style.pop("zero_font_raw", None)
    zero_font_dna = style.pop("zero_font_dna", None)
    width, height = image.size
    x1, x2 = max(0, box[0]), min(width, box[2])
    top, bottom = max(0, -box[1]), max(0, box[3] - height)
    if top + bottom > height:
        raise MinimumReadableLayoutError("minimum readable layout: seam padding exceeds slice height")

    from app.render.zero_font import (
        extract_source_typography_style,
        is_zero_font_id,
        zero_font_env_enabled,
        zero_font_style_context,
    )

    if zero_font_dna is None and zero_font_raw is not None:
        src_b = tuple(int(v) for v in (style.get("source_letter_box") or box))
        # Crop first: zero_font_raw may be the whole global canvas;
        # converting it per object stalls long-chapter render.
        if hasattr(zero_font_raw, "crop"):
            iw, ih = zero_font_raw.size
            pad = 16
            crop_box = (max(0, src_b[0] - pad), max(0, src_b[1] - pad),
                        min(iw, src_b[2] + pad), min(ih, src_b[3] + pad))
            src_bgr = np.asarray(zero_font_raw.crop(crop_box).convert("RGB"))[:, :, ::-1]
            src_b = (src_b[0] - crop_box[0], src_b[1] - crop_box[1],
                     src_b[2] - crop_box[0], src_b[3] - crop_box[1])
        else:
            src_bgr = np.asarray(zero_font_raw.convert("RGB"))[:, :, ::-1]
        is_sfx_role = str(style.get("role") or style.get("typography_role") or "").lower() == "sfx"
        zero_font_dna = extract_source_typography_style(
            src_bgr, src_b, is_sfx=is_sfx_role, include_color=False
        )

    if not (top or bottom):
        with zero_font_style_context(zero_font_dna):
            out = _get_render_text_in_box()(image, text, (x1, box[1], x2, box[3]), **style)
        stats = style.get("stats")
        if (
            isinstance(stats, dict)
            and stats.get("visible_glyph")
            and stats.get("frame_source") in (None, "region_no_frame")
            and (is_zero_font_id(style.get("font_name")) or zero_font_env_enabled())
        ):
            stats["frame_source"] = "zero_font"
        return out
    pixels = np.asarray(image)
    pad = ((top, bottom), (0, 0)) + (((0, 0),) if pixels.ndim == 3 else ())
    canvas = Image.fromarray(np.pad(pixels, pad, mode="edge"), mode=image.mode)
    padded_style = style
    if top and isinstance(style.get("bubble_mask"), dict):
        padded_style = {**padded_style, "bubble_mask": shift_bubble_mask(style["bubble_mask"], dy=top)}
    if top and isinstance(style.get("letters_box"), tuple):
        padded_style = {**padded_style,
                        "letters_box": (style["letters_box"][0], style["letters_box"][1] + top,
                                        style["letters_box"][2], style["letters_box"][3] + top)}
    if top and isinstance(style.get("source_letter_box"), tuple):
        sb = style["source_letter_box"]
        padded_style = {**padded_style,
                        "source_letter_box": (sb[0], sb[1] + top, sb[2], sb[3] + top)}
    if top and isinstance(style.get("letter_block"), tuple):
        lb = style["letter_block"]
        padded_style = {**padded_style,
                        "letter_block": (lb[0], lb[1] + top, lb[2], lb[3] + top)}
    if top and style.get("reserved_boxes"):
        padded_style = {**padded_style, "reserved_boxes":
                        tuple((a, b + top, c, d + top) for a, b, c, d in style["reserved_boxes"])}
    if top and style.get("obb"):
        padded_style = {**padded_style, "obb":
                        [(int(p[0]), int(p[1]) + top) for p in style["obb"]]}
    if top and isinstance(style.get("anchor_center"), (tuple, list)) and len(style["anchor_center"]) == 2:
        acx, acy = style["anchor_center"]
        padded_style = {**padded_style, "anchor_center": (acx, acy + top)}
    if top and isinstance(style.get("safe_surface"), tuple) and len(style["safe_surface"]) == 2:
        sf_frame, sf_mask = style["safe_surface"]
        if isinstance(sf_frame, (tuple, list)) and len(sf_frame) == 4:
            padded_style = {
                **padded_style,
                "safe_surface": ((int(sf_frame[0]), int(sf_frame[1]) + top, int(sf_frame[2]), int(sf_frame[3]) + top), sf_mask),
            }
    from app.render.zero_font import zero_font_style_context

    with zero_font_style_context(zero_font_dna):
        canvas = _get_render_text_in_box()(canvas, text, (x1, box[1] + top, x2, box[3] + top), **padded_style)
    stats = style.get("stats")
    if (
        isinstance(stats, dict)
        and stats.get("visible_glyph")
        and stats.get("frame_source") in (None, "region_no_frame")
        and (is_zero_font_id(style.get("font_name")) or zero_font_env_enabled())
    ):
        stats["frame_source"] = "zero_font"
    if isinstance(stats, dict):
        if stats.get("layout_plan") is not None:
            stats["layout_plan"] = stats["layout_plan"].shifted(0, -top)
        if stats.get("raster_footprint") is not None:
            (ax, ay, bx, by), alpha = stats["raster_footprint"]
            stats["raster_footprint"] = ((ax, ay-top, bx, by-top), alpha)
        for key in ("ink_box", "draw_box"):
            if stats.get(key) is None:
                continue
            ix1, iy1, ix2, iy2 = stats[key]
            ix1, iy1 = max(ix1, 0), max(iy1, top)
            ix2, iy2 = min(ix2, width), min(iy2, top + height)
            stats[key] = (ix1, iy1 - top, ix2, iy2 - top) if ix2 > ix1 and iy2 > iy1 else None
        if top:
            for key in ("frame", "fit_box"):
                if stats.get(key) is None:
                    continue
                fx1, fy1, fx2, fy2 = stats[key]
                stats[key] = (fx1, fy1 - top, fx2, fy2 - top)
    return canvas.crop((0, top, width, top + height))


def _render_source_display(base, raw, text, box, obj, style, placed_mask, stats):
    x1, y1, x2, y2 = box
    lx1, ly1, lx2, ly2 = style["letters_box"]
    letters = style["letters"]
    if (raw is None or letters.shape != (ly2 - ly1, lx2 - lx1)
            or not (lx1 <= x1 < x2 <= lx2 and ly1 <= y1 < y2 <= ly2)):
        return None
    result = render_source_sfx(
        raw.crop(box), base.crop(box), letters[y1 - ly1:y2 - ly1, x1 - lx1:x2 - lx1], text,
        source=str(obj.get("source_read") or obj.get("ocr_text") or ""), font=style["font_name"],
        color_profile=style["color_profile"], blocked=placed_mask[y1:y2, x1:x2], bold=style["is_bold"],
    )
    if result is None:
        return None
    patch, metrics = result
    left, top, right, bottom = metrics["ink_box"]
    ink = (x1 + left, y1 + top, x1 + right, y1 + bottom)
    stats.update(metrics, ink_box=ink, draw_box=ink, fit_box=box, frame=box, frame_source="source_sfx")
    if stats.get("layout_plan") is not None:
        stats["layout_plan"] = stats["layout_plan"].shifted(x1,y1)
    if stats.get("raster_footprint") is not None:
        (ax, ay, bx, by), alpha = stats["raster_footprint"]
        stats["raster_footprint"] = ((ax+x1, ay+y1, bx+x1, by+y1), alpha)
    canvas = base.copy()
    canvas.paste(patch, box[:2])
    return canvas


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

        coords_raw = (
            int(box["x1"]),
            int(box["y1"]),
            int(box["x2"]),
            int(box["y2"]),
        )
        img_w, img_h = image.size
        x1 = max(0, min(img_w, coords_raw[0]))
        y1 = max(0, min(img_h, coords_raw[1]))
        x2 = max(0, min(img_w, coords_raw[2]))
        y2 = max(0, min(img_h, coords_raw[3]))
        if x2 <= x1 or y2 <= y1:
            logger.warning(
                "Chapter {} page {} box {} invalid coordinates ({},{},{},{}) for image size ({},{}), skipping",
                req.chapter_id,
                req.page_index,
                box_idx,
                x1, y1, x2, y2,
                img_w, img_h,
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
            if locked:
                if not _ink_inside_placement(changed, ink, coords, None):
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
                req.chapter_id,
                req.page_index,
                box_idx,
                e,
            )
            raise HTTPException(
                500,
                f"Chèn chữ thất bại (ô {box_idx})",
            ) from e

    return rendered_count
