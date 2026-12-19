import re
import time
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from app.render.layout_plan import LayoutPlan
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from fastapi import HTTPException

from app.logging_config import logger
from app.detector.bubble_mask import clip_bubble_mask, shift_bubble_mask
from app.render.balloon_layout import _edge_distances, anchor_coverage, balloon_chambers, box_bounds, owning_chamber, verified_outline
from app.render.composition import _interior
from app.render.display_lettering import render_source_sfx
from app.render.font_metrics import MinimumReadableLayoutError, parse_color
from app.render.placement import (
    anchor_union, bubble_mask_is_clean, covers_source_ink, detector_anchors, detector_position,
    ink_window, source_ink_bounds, user_position, free_text_surface,
)
from app.render.size_bands import preferred_dialogue_cap, uses_dialogue_size
from app.ocr.visual_metadata import has_manual_color_profile, has_raw_color_profile
from app.render.source_size import source_cap_px, source_ink_hex
from app.render.text_fitting import _derived_mask
from app.render.text_renderer import render_text_in_box
from app.region_policy import page_preserve_regions
from app.schemas import RenderRequest
from app.text_objects import source_box_ids
from app.translation.vision import PLACEHOLDER_TRANSLATIONS, collapse_repeated_lines


# Wall-clock budget for the collision-retry optimization at the bottom of
# render_text_objects: a first pass that already spent this much time must not
# trigger up to four additional full-page re-renders of the same objects.
_RETRY_TIME_BUDGET_S = 12.0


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
    """Return the Kiuyha frame centre, honouring a matching locked source letter box."""
    rx1, ry1, rx2, ry2 = (float(v) for v in region)
    cx, cy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
    if locked and isinstance(letter_box, (tuple, list)) and len(letter_box) == 4:
        lx1, ly1, lx2, ly2 = (float(v) for v in letter_box)
        lcx, lcy = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
        tolerance = min(9.0, max(3.0, 0.03 * min(rx2 - rx1, ry2 - ry1)))
        if math.hypot(lcx - cx, lcy - cy) <= tolerance:
            return (lcx, lcy)
    return (cx, cy)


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


def _protected_boxes(regions, width, height):
    for region in regions:
        if _valid_region(region):
            x1, y1, x2, y2 = (int(region[key]) for key in ("x1", "y1", "x2", "y2"))
            box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
            if box[0] < box[2] and box[1] < box[3]:
                yield box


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


@dataclass(frozen=True)
class InkPatch:
    """Immutable candidate footprint; retain only changed pixels between attempts."""
    box: tuple[int, int, int, int] | None
    pixels: Image.Image | None
    changed: np.ndarray | None
    plan: LayoutPlan | None = None

    @classmethod
    def capture(cls, base, candidate, stats):
        mask, box = _candidate_footprint(base, candidate, stats)
        if box is None:
            return cls(None, None, None)
        x1, y1, x2, y2 = box
        local = mask[y1:y2, x1:x2].copy()
        local.setflags(write=False)
        return cls(box, candidate.crop(box), local, stats.get("layout_plan"))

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
        image.paste(candidate.crop(box), box, Image.fromarray(mask[y1:y2, x1:x2]))


def _median_render_contrast(
    base: Image.Image,
    candidate: Image.Image,
    mask: np.ndarray,
    box: tuple[int, int, int, int],
) -> float | None:
    x1, y1, x2, y2 = box
    local_mask = mask[y1:y2, x1:x2]
    if not np.any(local_mask):
        return None
    b_arr = np.asarray(base.crop(box).convert("RGB"), dtype=np.int16)
    c_arr = np.asarray(candidate.crop(box).convert("RGB"), dtype=np.int16)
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
    if _bubble_outline(mask, anchor) and all(anchor_coverage(mask, spot) >= .72 for spot in anchors):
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
    chambers = balloon_chambers(outline)
    if not chambers:
        return outline
    owner = owning_chamber(chambers, anchor)
    if owner is not None and all(anchor_coverage(chambers[owner], spot) >= .72 for spot in anchors):
        return chambers[owner]
    # A verified outline is not evidence that a single chamber owns every fragment.
    return outline if verified and len(anchors) > 1 and all(anchor_coverage(outline, spot) >= .72 for spot in anchors) else None


def _ink_inside_placement(changed, box, bounds, outline):
    if box is None:
        return False
    x1, y1, x2, y2 = box
    left, top, right, bottom = bounds
    if x1 < left or y1 < top or x2 > right or y2 > bottom:
        return False
    return outline is None or not np.any(changed[y1:y2, x1:x2] & (_interior(box, outline, False) == 0))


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
    sub_style = {**style, "bubble_mask": sub_mask, "letters": None,
                 "letters_box": None, "source_letter_box": None}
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
        "font_faces": stats.get("font_faces"),
    }
    if fields["font_faces"] is None and stats.get("layout_plan") is not None:
        from app.render.font_metrics import font_face_ids
        fields["font_faces"] = font_face_ids(stats["layout_plan"].font)
    if "sfx_angle" in stats:
        fields.update(sfx_angle=stats["sfx_angle"], sfx_tapered=stats["sfx_tapered"], sfx_font=stats["sfx_font"])
    if "sfx_depth_ratio" in stats:
        fields.update(sfx_depth_ratio=stats["sfx_depth_ratio"])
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


def _fragment_direction(a, b, text, other_text, frame):
    min_w = min(a[2] - a[0], b[2] - b[0])
    min_h = min(a[3] - a[1], b[3] - b[1])
    left, right = sorted((a, b))
    y_overlap = min(a[3], b[3]) - max(a[1], b[1])
    if (y_overlap >= 0.62 * min_h and -0.18 * min_w <= right[0] - left[2] <= min_h
            and max(len(text.split()), len(other_text.split())) <= 5):
        return "row"
    top, bottom = sorted((a, b), key=lambda box: box[1])
    overlap_x = min(a[2], b[2]) - max(a[0], b[0])
    if overlap_x < 0.55 * min_w or bottom[1] - top[3] < -0.22 * min_h:
        return None
    upper = text if top == a else other_text
    limit = (0.22 if upper.endswith((".", "!", "?", "…")) else 0.35) * (frame[3] - frame[1])
    return "stack" if bottom[1] - top[3] <= max(0.5 * min_h, limit) else None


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


def _has_neck_between_anchors(mask: dict, a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Return True when the outline pinches between two anchors (double-bubble neck)."""
    frame = mask.get("bbox")
    if not frame or len(frame) != 4:
        return False
    fx1, fy1, fx2, fy2 = (int(v) for v in frame)
    interior = _interior((fx1, fy1, fx2, fy2), mask, False)
    if interior is None or interior.size == 0:
        return False
    dist = _edge_distances(interior)
    h, w = dist.shape[:2]
    ax = int(np.clip(((a[0] + a[2]) // 2) - fx1, 0, w - 1))
    ay = int(np.clip(((a[1] + a[3]) // 2) - fy1, 0, h - 1))
    bx = int(np.clip(((b[0] + b[2]) // 2) - fx1, 0, w - 1))
    by = int(np.clip(((b[1] + b[3]) // 2) - fy1, 0, h - 1))
    end_min = min(float(dist[ay, ax]), float(dist[by, bx]))
    if end_min < 8.0:
        return False
    steps = max(8, int(max(abs(bx - ax), abs(by - ay))))
    xs = np.rint(np.linspace(ax, bx, steps)).astype(int)
    ys = np.rint(np.linspace(ay, by, steps)).astype(int)
    line_min = float(np.min(dist[ys, xs]))
    return line_min < 0.55 * end_min


def _plan_balloon_lettering(
    image,
    req,
    objects,
    style_maps,
    source_image_loader,
    core,
    source_anchors=None,
    *,
    allow_multi_box_merge: bool = True,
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
                available[key] = balloon_chambers(common)
            pieces = available[key]
            if pieces:
                first, second = owning_chamber(pieces, a), owning_chamber(pieces, b)
                if first is not None and second is not None and first != second:
                    outlines[obj["id"]] = pieces[first]
                    outlines[other["id"]] = pieces[second]
                continue
            if not allow_multi_box_merge or _has_neck_between_anchors(common, a, b):
                from app.render.balloon_layout import _partition_mask_by_anchors

                split = _partition_mask_by_anchors(common, [a, b])
                if len(split) == 2 and split[0] is not None and split[1] is not None:
                    outlines[obj["id"]] = split[0]
                    outlines[other["id"]] = split[1]
                continue
            direction = _fragment_direction(a, b, text, other_text, key)
            if (not direction or not (can_join and other_can_join) or text == other_text
                    or not _same_lettering_style(obj, other, style_maps)):
                continue
            adjacent.setdefault(i, []).append((j, common, direction))
            adjacent.setdefault(j, []).append((i, common, direction))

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
    harvest_ctx = style.pop("harvest_ctx", None)
    harvest_verdict = style.pop("harvest_verdict", None)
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
        src_bgr = np.asarray(zero_font_raw.convert("RGB"))[:, :, ::-1]
        src_b = style.get("source_letter_box") or box
        is_sfx_role = str(style.get("role") or style.get("typography_role") or "").lower() == "sfx"
        zero_font_dna = extract_source_typography_style(
            src_bgr, tuple(int(v) for v in src_b), is_sfx=is_sfx_role
        )

    if not (top or bottom):
        from app.render.harvest_font import harvest_style_context

        with zero_font_style_context(zero_font_dna), harvest_style_context(harvest_ctx):
            out = render_text_in_box(image, text, (x1, box[1], x2, box[3]), **style)
        stats = style.get("stats")
        if isinstance(stats, dict) and harvest_verdict is not None:
            stats["harvest"] = harvest_verdict
        if (
            isinstance(stats, dict)
            and stats.get("visible_glyph")
            and stats.get("frame_source") in (None, "region_no_frame")
            and (is_zero_font_id(style.get("font_name")) or zero_font_env_enabled())
        ):
            stats["frame_source"] = "harvest_font" if harvest_ctx is not None else "zero_font"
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
    from app.render.harvest_font import harvest_style_context

    with zero_font_style_context(zero_font_dna), harvest_style_context(harvest_ctx):
        canvas = render_text_in_box(canvas, text, (x1, box[1] + top, x2, box[3] + top), **padded_style)
    stats = style.get("stats")
    if isinstance(stats, dict) and harvest_verdict is not None:
        stats["harvest"] = harvest_verdict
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
            candidate = render_text_in_box(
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
    allow_multi_box_merge: bool = True,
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
    protected_boxes = tuple(_protected_boxes(protected_regions, img_w, img_h))
    placed_boxes = list(protected_boxes)
    for x1, y1, x2, y2 in protected_boxes:
        placed_mask[y1:y2, x1:x2] = True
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
    _page_bank_state: dict = {"done": False, "bank": None}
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
    for _area, _oid, _tr, _rect in _seen_by_area:
        if any(
            _ktr == _tr
            and max(_rect[0], _kr[0]) < min(_rect[2], _kr[2])
            and max(_rect[1], _kr[1]) <= min(_rect[3], _kr[3]) + 24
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
                mask_cap = None
                if obj.get("letters_mask") and raw_cap is not None:
                    from app.mask_store import decode_mask_value
                    from app.render.source_size import source_cap_from_mask
                    decoded = decode_mask_value(obj.get("letters_mask"))
                    if decoded is not None:
                        min_p = 1 if len("".join(translation.split())) <= 2 else 3
                        mask_cap = (source_cap_from_mask(decoded, min_pieces=min_p)
                                    or source_cap_from_mask(decoded, min_pieces=1))
                if raw_cap is not None:
                    # A mask cap far below raw usually means raw is contaminated
                    # (merged art/SFX masses), so the letters-mask cap wins --
                    # unless the mask cap itself is speck-sized (<16px dots left
                    # after a giant blob was filtered out), where raw wins.
                    if mask_cap is not None and 16 <= mask_cap < 0.5 * raw_cap:
                        raw_cap = mask_cap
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
            container=obj.get("container"),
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
            reserved_boxes=protected_boxes,
            angle_deg=float(obj.get("angle_deg") or 0.0),
            obb=obj.get("obb"),
        )
        bounds = obj.get("letter_bounds")
        if _valid_region(bounds):
            anchor = tuple(int(bounds[k]) for k in ("x1", "y1", "x2", "y2"))
            if _boxes_overlap(anchor, coords_raw):
                style["source_letter_box"] = anchor
        if (user_color_auto and not saved_palette and _is_auto_style(lettering_c) and auto_text
                and _uses_auto_geometry(original) and source_image_loader is not None
                and not (active_color_profile or {}).get("gradient")):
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
                if not band_cap_applied and not frame_cap_measured and not cap_suppressed and _is_auto_style(requested_size) and not crosses_core and decoded_letters.shape == (coords_raw[3]-coords_raw[1], coords_raw[2]-coords_raw[0]):
                    from app.render.source_size import source_cap_from_mask
                    min_p = 1 if len("".join(translation.split())) <= 2 else 3
                    cap = source_cap_from_mask(decoded_letters, min_pieces=min_p) or source_cap_from_mask(decoded_letters, min_pieces=1)
                    if cap is not None and effective_source_cap is None:
                        style["source_cap_px"] = cap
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
            style.update(bubble_mask=None, container=None, source_letter_box=None,
                         letters=None, letters_box=None, obb=None)
        elif agent_contained:
            style.update(source_letter_box=None, letters=None, letters_box=None, obb=None)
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
            style.update(source_letter_box=anchor, verified_balloon=mask is not None, bubble_mask=mask, lock_frame=True)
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
            style["anchor_center"] = _frame_anchor_center(
                coords_raw, style.get("source_letter_box"), bool(style.get("lock_frame")))
            style["wrap_width"] = max(1, coords_raw[2] - coords_raw[0])
        render_base = clean if style["compose_layout"] else image
        source_display = bool(anchors and not has_outline and not original.get("seam_owner")
                              and container == "free" and role_key == "sfx" and style["compose_layout"]
                              and not style["enlarge"]
                              and "letters_box" in style and source_image_loader is not None
                              and str(obj.get("font_selection_mode") or "").lower() not in ("user", "legacy")
                              and user_color_auto and not has_manual_color_profile(active_color_profile)
                              and _is_auto_style(stroke_w) and _is_auto_style(stroke_c)
                              and str(bg_c or "").lower() in ("", "none", "transparent"))
        attempts = [coords] if authorized is not None or has_outline or moved_by_user else fit_attempts(obj, coords)
        anchored_layout = style.get("anchor_center") is not None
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
                _render_in_region(render_base.copy(), joined, attempts[-1],
                                  stats=probe_stats, **style)
            except ValueError:
                probe_stats = {}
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
                if has_deferred_box:
                    raw_src = source_image_loader()
                    if raw_src is not None and raw_src.size == clean.size:
                        from app.inpaint.cleanup_verification import retained_source_ink_stats

                        check_rect = style.get("source_letter_box") or coords
                        raw_bgr = np.asarray(raw_src.convert("RGB"))[:, :, ::-1]
                        clean_bgr = np.asarray(clean.convert("RGB"))[:, :, ::-1]
                        ink_stats = retained_source_ink_stats(
                            raw_bgr,
                            clean_bgr,
                            tuple(int(v) for v in check_rect),
                            preserve_regions=protected_regions,
                            bubble_mask=obj.get("bubble_mask"),
                        )
                        if ink_stats is not None:
                            _, _, ink_cnt, ret_cnt, mean_diff = ink_stats
                            if ink_cnt >= 24 and ret_cnt / ink_cnt >= 0.75 and mean_diff < 2.5:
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
                src_pil = source_image_loader()
                if src_pil is not None:
                    src_bgr = np.asarray(src_pil.convert("RGB"))[:, :, ::-1]
                    src_b = style.get("source_letter_box") or attempts[0]
                    is_sfx_role = str(obj.get("typography_role") or "").lower() == "sfx"
                    zf_extra["zero_font_dna"] = extract_source_typography_style(
                        src_bgr, tuple(int(v) for v in src_b), is_sfx=is_sfx_role
                    )
                    try:
                        from app.render.harvest_font import (
                            FIDELITY_KINDS,
                            HarvestContext,
                            build_page_bank,
                            decide_harvest,
                            get_chapter_bank_cached,
                            harvest_env_enabled,
                        )

                        if harvest_env_enabled():
                            chapter_id = req.get("chapter_id") if isinstance(req, dict) else getattr(req, "chapter_id", "")
                            bank = get_chapter_bank_cached(str(chapter_id or ""))
                            if bank is None:
                                if not _page_bank_state["done"]:
                                    _page_bank_state["done"] = True
                                    page_bank = build_page_bank(src_bgr, list(text_objects))
                                    _page_bank_state["bank"] = (
                                        page_bank if page_bank.instance_count() >= 40 else None
                                    )
                                bank = _page_bank_state["bank"]
                            if bank is not None:
                                kind = str(obj.get("vision_kind") or obj.get("kind") or "").lower()
                                src_text = str(obj.get("source_read") or obj.get("ocr_text") or "")
                                verdict = decide_harvest(
                                    src_bgr, tuple(int(v) for v in src_b), src_text,
                                    render_text, zf_extra["zero_font_dna"], bank, kind=kind,
                                )
                                zf_extra["harvest_verdict"] = verdict
                                if verdict.get("use"):
                                    zf_extra["harvest_ctx"] = HarvestContext(
                                        bank=bank, fidelity=kind in FIDELITY_KINDS
                                    )
                    except Exception:
                        pass
            effective_style = {**style, **zf_extra} if zf_extra else style

            floor_only = True
            for attempt, box in enumerate(attempts):
                attempt_stats: dict = {"attempt_box": box}
                try:
                    candidate = (_render_source_display(render_base, source_image_loader(), render_text, box,
                                                        obj, effective_style, placed_mask, attempt_stats) if source_display else None)
                    if candidate is None:
                        candidate = _render_in_region(render_base.copy(), render_text, box,
                                                      stats=attempt_stats, **effective_style)
                except ValueError as exc:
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
                attempt_stats.pop("raster_footprint", None)
                plan = attempt_stats.pop("layout_plan", None)
                if plan is not None:
                    from app.render.font_metrics import font_face_ids
                    attempt_stats["font_faces"] = font_face_ids(plan.font)
                rendered.append((attempt_stats.get("lines", 0), attempt, patch, attempt_stats))
                del candidate
            if not rendered and not source_display and not effective_style.get("angle_deg") and not has_outline and attempts:
                vx1, vy1, vx2, vy2 = attempts[-1]
                vw, vh = vx2 - vx1, vy2 - vy1
                if vw > 0 and vh >= vw * 1.8 and vw < 90:
                    rot_stats: dict = {"attempt_box": attempts[-1], "vertical_rotated": True}
                    try:
                        rot_cand = _render_in_region(
                            render_base.copy(),
                            render_text,
                            attempts[-1],
                            stats=rot_stats,
                            **{**effective_style, "angle_deg": -90.0},
                        )
                        rot_patch = InkPatch.capture(render_base, rot_cand, rot_stats)
                        rot_stats.pop("raster_footprint", None)
                        rot_plan = rot_stats.pop("layout_plan", None)
                        if rot_plan is not None:
                            from app.render.font_metrics import font_face_ids
                            rot_stats["font_faces"] = font_face_ids(rot_plan.font)
                        rendered.append((rot_stats.get("lines", 0), len(attempts) - 1, rot_patch, rot_stats))
                        del rot_cand
                    except ValueError:
                        pass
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
                    # Paint at auto_fit minimum floor (down to MIN_FONT_SIZE=8) inside widest attempt when safe
                    # so clean bubbles are never left invisibly blank while I-R3 still flags review.
                    if not source_display and render_text.strip() and attempts:
                        fb_box = attempts[-1]
                        fb_stats: dict = {"attempt_box": fb_box, "floor_fallback": True}
                        try:
                            fb_cand = _render_in_region(
                                render_base.copy(),
                                render_text,
                                fb_box,
                                stats=fb_stats,
                                **{**effective_style, "allow_below_readable_fallback": True, "padding": 2},
                            )
                            fb_patch = InkPatch.capture(render_base, fb_cand, fb_stats)
                            c_im, c_mask, c_box = fb_patch.materialize(render_base)
                            if (
                                c_box is not None
                                and fb_stats.get("visible_glyph") is not False
                                and (anchored_layout or authorized is None or _ink_inside_placement(c_mask, c_box, authorized, style["bubble_mask"]))
                                and not int((c_mask & placed_mask).sum())
                            ):
                                _paste_ink(image, c_im, c_mask, c_box)
                                placed_boxes.append(c_box)
                                placed_mask |= c_mask
                                rendered_count += 1
                        except ValueError:
                            pass
                    continue
                if last_error is not None and not anchored_layout:
                    raise last_error
            else:
                painted = False
                painted_stats = None
                best = None
                verdict: dict = {"id": oid}
                if render_text != translation.strip():
                    verdict["reflowed" if container in ("bubble", "spiky") else "joined_free"] = True
                for item in _rank_renders(rendered):
                    candidate, mask, box = item[2].materialize(render_base)
                    item_stats = item[3] if len(item) > 3 and isinstance(item[3], dict) else {}
                    if box is None or item_stats.get("visible_glyph") is False:
                        verdict.update(guard="no_visible_ink", review=True)
                        continue
                    if container in ("bubble", "spiky") or verified_balloon:
                        median_contrast = _median_render_contrast(render_base, candidate, mask, box)
                        if median_contrast is not None and median_contrast < 45.0:
                            verdict.update(guard="low_render_contrast", review=True)
                            continue
                    if style.get("safe_surface") is not None and style.get("anchor_center") is None:
                        surface_frame, surface_mask = style["safe_surface"]
                        ax, ay, bx, by = surface_frame
                        if not (ax <= box[0] < box[2] <= bx and ay <= box[1] < box[3] <= by) or np.any(mask[ay:by, ax:bx] & ~surface_mask):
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
                    collision = int((mask & placed_mask).sum()) if box is not None else 0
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
                            # Two overlapping objects on the same page carrying identical
                            # translated text must not paint on top of each other.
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
                                                 effective_style, placed_boxes, placed_mask)
                        if reflow is not None and (style.get("anchor_center") is not None or authorized is None or _ink_inside_placement(
                                reflow[1], reflow[2], authorized, effective_style["bubble_mask"])):
                            candidate, mask, box, item_stats = reflow
                            cand_frame = item_stats.get("frame")
                            collision = overlap = 0
                            guard = "recomposed"
                        else:
                            collision = max(collision, overlap)
                    if collision == 0:
                        _paste_ink(image, candidate, mask, box)
                        if box is not None:
                            placed_boxes.append(box)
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
                if not painted and best is not None and best[4].get("layout_score") is None and authorized is None:
                    _, _, _, box, item_stats, best_attempt = best
                    cand_frame = item_stats.get("frame")
                    cand_fit = item_stats.get("fit_box")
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
                            image, render_text, shift_box, effective_style, placed_mask,
                            frame_bound=cand_frame)
                        if shifted_res is not None:
                            scandidate, smask, sbox_ink, sstats = shifted_res
                            b_outline = style.get("bubble_mask")
                            if b_outline is None or _ink_inside_placement(
                                smask, sbox_ink, cand_frame or (0, 0, img_w, img_h), b_outline
                            ):
                                image.paste(scandidate)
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
                            blockers = [b for b in placed_boxes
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
                                left_end = min(b[0] for b in blockers) - INK_GAP
                                right_start = max(b[2] for b in blockers) + INK_GAP
                                if cand_frame[0] < left_end:
                                    tries.append((cand_frame[0], cand_frame[1],
                                                  left_end, cand_frame[3]))
                                if right_start < cand_frame[2]:
                                    tries.append((right_start, cand_frame[1],
                                                  cand_frame[2], cand_frame[3]))
                                for sbox in tries:
                                    res = _rerender_non_colliding(
                                        image, render_text, sbox, effective_style,
                                        placed_mask, frame_bound=cand_frame)
                                    if res is not None:
                                        b_outline = style.get("bubble_mask")
                                        if b_outline is None or _ink_inside_placement(
                                            res[1], res[2], cand_frame or (0, 0, img_w, img_h), b_outline
                                        ):
                                            stacked = res
                                            break
                        if stacked is not None:
                            scandidate, smask, sbox_ink, sstats = stacked
                            image.paste(scandidate)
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
                force_painted = False
                if not painted and anchored_layout and rendered and verdict.get("guard") != "dedup_frame":
                    item = _rank_renders(rendered)[0]
                    candidate, mask, box = item[2].materialize(render_base)
                    item_stats = item[3] if len(item) > 3 and isinstance(item[3], dict) else {}
                    if box is not None and item_stats.get("visible_glyph") is not False:
                        actual_collision = int((mask & placed_mask).sum())
                        _paste_ink(image, candidate, mask, box)
                        placed_boxes.append(box)
                        placed_mask |= mask
                        sframe = item_stats.get("frame")
                        if sframe is not None:
                            placed_frames.append((sframe, translation.strip()))
                        verdict.update(guard="skipped_collision", bbox_overlap=actual_collision, review=True)
                        if authorized is not None and not _ink_inside_placement(mask, box, authorized, style["bubble_mask"]):
                            verdict["mask_overflow"] = True
                        verdict.update(_stats_verdict_fields(item_stats, sframe, item[1]))
                        painted = True
                        force_painted = True
                        painted_stats = item_stats
                if painted:
                    if not force_painted:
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

    # Try several priority orders without displacing already rendered objects.
    # The optimization is bounded by a wall-clock budget: a first pass that already
    # consumed the budget must not trigger up to four more full-page renders.
    if (not _priority and 2 <= len(text_objects) <= 40
            and time.monotonic() - started < _RETRY_TIME_BUDGET_S):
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
                if len(priorities) == 4:
                    break
            passed = {v["id"] for v in new_verdicts if not v.get("review")}
            for priority in priorities:
                if time.monotonic() - started > _RETRY_TIME_BUDGET_S:
                    break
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
