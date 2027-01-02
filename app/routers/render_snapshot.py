"""Render snapshot preparation, dialogue/narration font stabilization, and layout review extraction."""
from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
from fastapi import HTTPException
from PIL import Image

import app.config as _app_config
from app.security import validate_managed_path
from app.ocr.visual_metadata import refresh_page_source_colors
from app.pipelines import PipelineProfile
from app.region_policy import geometry_in_preserve_regions, page_preserve_regions, text_object_in_preserve_region
from app.render.font_selection import resolve_object_font
from app.render.page_renderer import render_boxes_legacy, render_text_objects, style_get
from app.schemas import RenderRequest

_LAYOUT_REASONS = {
    "skipped_collision": "Vùng chữ chồng với vùng khác, cần chỉnh bố cục.",
    "unanchored_glyph": "Ký tự đứng riêng trong vùng ảnh gốc trống, cần kiểm tra bản dịch.",
    "balloon_overset": "Lời thoại dài hơn phần lòng ô có thể dàn ở cỡ đọc được.",
    "placement_unverified": "Chưa tìm thấy vị trí chữ có bằng chứng trên ảnh gốc.",
    "placement_ambiguous": "Nhiều bản dịch cùng trỏ vào một vùng chữ gốc.",
    "placement_outside_bounds": "Nét chữ vượt vùng đã xác nhận, cần chỉnh bố cục.",
    "placement_overset": "Bản dịch dài hơn vùng chữ gốc có thể dàn ở cỡ đọc được.",
    "no_visible_ink": "Không có nét chữ hiển thị, cần kiểm tra màu, font hoặc vị trí.",
    "low_render_contrast": "Chữ kết xuất có độ tương phản quá thấp so với nền, cần kiểm tra màu chữ hoặc nền.",
    "invalid_geometry": "Vùng chữ không hợp lệ.",
    "screen_sliver_skipped": "Phần chữ ở đường nối lát chưa được kết xuất.",
    "below_readable_floor": "Không thể kết xuất chữ ở kích thước đọc được.",
    "below_source_floor": "Không thể kết xuất chữ ở kích thước phù hợp với nguồn.",
    "uncleaned_source_box": "Vùng chữ gốc chưa được tẩy sạch nên tạm bỏ qua kết xuất đè, cần tẩy lại hoặc giữ ảnh gốc.",
}


def layout_conflict_reviews(manifest: dict) -> list[dict]:
    return [
        {"page": index + 1, "id": str(oid),
         "issue_type": (page.get("render_layout_issue_types") or {}).get(str(oid))
                       or "skipped_collision",
         "reason": _LAYOUT_REASONS.get((page.get("render_layout_issue_types") or {}).get(str(oid)),
                                       _LAYOUT_REASONS["skipped_collision"])}
        for index, page in enumerate(manifest.get("pages", []))
        if isinstance(page, dict) and page.get("rendered") and not page.get("skipped")
        for oid in page.get("render_layout_conflicts") or []
    ]


def _request_style_maps(req: RenderRequest) -> dict[str, dict]:
    return {
        "colors": req.colors or {},
        "fonts": req.fonts or {},
        "font_sizes": req.font_sizes or {},
        "bolds": req.bolds or {},
        "stroke_widths": req.stroke_widths or {},
        "stroke_colors": req.stroke_colors or {},
        "bg_colors": req.bg_colors or {},
        "corner_radii": req.corner_radii or {},
        "horizontal_aligns": req.horizontal_aligns or {},
        "vertical_aligns": req.vertical_aligns or {},
    }


def _resolve_snapshot_fonts(page: dict, styles: dict[str, dict], load_raw_bgr=None, clean=None, translations=None) -> None:
    from app.render.font_catalog import load_font_catalog, ZERO_FONT_SPEC
    from app.render.visual_font_matcher import match_font, match_series_prior
    from app.render.typography_groups import resolve_groups

    resolved = styles.setdefault("resolved_fonts", {})
    has_catalog_fonts = bool(load_font_catalog().records)
    if not has_catalog_fonts:
        # Fast path when no TTF/OTF files exist in font_catalog: every object
        # resolves to ZeroFont without decoding raw images or running font-group matching.
        for obj in page.get("text_objects") or []:
            if (not isinstance(obj, dict) or not obj.get("id") or obj.get("source_missing")
                    or text_object_in_preserve_region(page, obj)):
                continue
            oid = str(obj["id"])
            requested = style_get(styles.get("fonts", {}), oid)
            if requested is not None:
                obj.setdefault("style", {})["font"] = str(requested)
                obj["font_selection_mode"] = "auto" if str(requested).lower() == "auto" else "user"
            font_id = ZERO_FONT_SPEC
            mode = str(obj.get("font_selection_mode") or "auto")
            resolved[oid] = {
                "font": font_id,
                "font_selection_mode": mode,
                "font_match": {"reason": "zero_font_only_catalog", "requested_font": font_id, "requested_mode": mode},
            }
            styles.setdefault("fonts", {})[oid] = font_id
        return

    raw_loaded = False
    raw = None

    def _get_raw():
        nonlocal raw_loaded, raw
        if not raw_loaded:
            raw_loaded = True
            raw = load_raw_bgr() if load_raw_bgr is not None else None
        return raw

    for obj in page.get("text_objects") or []:
        if (not isinstance(obj, dict) or not obj.get("id") or obj.get("source_missing")
                or text_object_in_preserve_region(page, obj)):
            continue
        oid = str(obj["id"])
        requested = style_get(styles.get("fonts", {}), oid)
        if requested is not None:
            obj.setdefault("style", {})["font"] = str(requested)
            obj["font_selection_mode"] = "auto" if str(requested).lower() == "auto" else "user"
        font_id, mode, metadata = resolve_object_font(
            obj,
            ai_font_id=obj.get("font_ai_id"),
            ai_font_mode="ai" if obj.get("font_ai_id") else None,
        )
        original_font, original_mode = font_id, mode
        container_key = str(obj.get("container") or "").strip().lower()
        role_key = str(obj.get("typography_role") or "").strip().lower()
        is_bubble_obj = (
            container_key in ("bubble", "spiky")
            or bool(obj.get("verified_balloon"))
            or (isinstance(obj.get("bubble_mask"), dict) and obj["bubble_mask"].get("kind") == "bubble")
        )
        ordinary_speech = is_bubble_obj and role_key in ("", "dialogue", "thought", "whisper")
        has_raw_style = metadata.get("reason") == "raw_font_style"
        if mode in ("auto", "ai") and not ordinary_speech and not has_raw_style:
            raw_img = _get_raw()
            if raw_img is not None:
                target = style_get(translations or {}, oid, obj.get("translation", ""))
                match = match_font(raw_img, obj, str(target or ""))
                if match is None and page.get("typography_prior"):
                    match = match_series_prior(raw_img, obj, str(target or ""), page["typography_prior"])
                if match is not None:
                    font_id, metadata = match
                    mode = "auto"
        metadata = {**metadata, "requested_font": original_font, "requested_mode": original_mode}
        resolved[oid] = {"font": font_id, "font_selection_mode": mode, "font_match": metadata}
    active = [obj for obj in page.get("text_objects") or []
              if isinstance(obj, dict) and str(obj.get("id") or "") in resolved]
    resolve_groups(active, resolved, _get_raw(), clean, translations)
    _stabilize_dialogue_bubble_fonts(active, resolved, translations)
    _stabilize_narration_box_fonts(active, resolved, translations)
    for oid, item in resolved.items():
        styles.setdefault("fonts", {})[oid] = item["font"]


def _stabilize_dialogue_bubble_fonts(active: list[dict], resolved: dict[str, dict], translations=None) -> None:
    """Keep ordinary speech bubbles on a page visually unified without overriding decisive visual matches."""
    from collections import Counter
    from app.render.font_catalog import resolve_font_id
    from app.render.font_guide import DEFAULT_LETTERING_FONT
    from app.render.font_metrics import font_draws_text

    ordinary_roles = {"", "dialogue", "whisper", "thought"}
    bubble_objs = [
        obj for obj in active
        if (
            str(obj.get("container") or "").strip().lower() in ("bubble", "spiky")
            or bool(obj.get("verified_balloon"))
            or (isinstance(obj.get("bubble_mask"), dict) and obj["bubble_mask"].get("kind") == "bubble")
        )
        and str(obj.get("typography_role") or "").strip().lower() in ordinary_roles
        and resolved.get(str(obj.get("id") or ""), {}).get("font_selection_mode") in ("auto", "ai")
    ]
    if len(bubble_objs) < 2:
        return
    matched_counts: Counter[str] = Counter()
    all_counts: Counter[str] = Counter()
    for obj in bubble_objs:
        item = resolved[str(obj["id"])]
        fid = str(item.get("font") or "")
        if not fid:
            continue
        all_counts[fid] += 1
        meta = item.get("font_match") or {}
        if meta.get("reason") in ("source_glyph_match", "series_typography_prior") or meta.get("typography_group"):
            matched_counts[fid] += 1
    if not all_counts:
        return
    # Use page majority across all dialogue bubbles; break ties by visual match count then DEFAULT_LETTERING_FONT.
    dominant = max(all_counts, key=lambda fid: (all_counts[fid], matched_counts[fid], fid == DEFAULT_LETTERING_FONT))
    try:
        dominant_path = resolve_font_id(dominant)
    except (ValueError, OSError):
        return
    soft_reasons = {"auto_guide", "ai_selection", "source_style_match"}
    for obj in bubble_objs:
        oid = str(obj["id"])
        item = resolved[oid]
        if item.get("font") == dominant:
            continue
        meta = item.get("font_match") or {}
        if meta.get("typography_group"):
            continue
        reason = meta.get("reason")
        # Keep decisive high-margin glyph matches and explicit series priors; unify soft fallbacks / razor-thin ties.
        if reason == "series_typography_prior":
            continue
        if reason == "source_glyph_match" and float(meta.get("margin") or 0.0) >= 0.04:
            continue
        if reason not in soft_reasons and reason != "source_glyph_match":
            continue
        text = str(style_get(translations or {}, oid, obj.get("translation", "")) or "")
        if text and not font_draws_text(dominant_path, text.replace("\u2026", "...")):
            continue
        previous = item.get("font")
        item["font"] = dominant
        item["font_selection_mode"] = "auto"
        item["font_match"] = {**meta, "stabilized_from": previous, "reason": "page_dialogue_consistency"}


def _stabilize_narration_box_fonts(active: list[dict], resolved: dict[str, dict], translations=None) -> None:
    """Keep narration / caption boxes with the same container + role visually unified on a page."""
    from collections import Counter
    from app.render.font_catalog import resolve_font_id
    from app.render.font_metrics import font_draws_text

    narration_roles = {"narration", "caption"}
    buckets: dict[tuple[str, str], list[dict]] = {}
    for obj in active:
        oid = str(obj.get("id") or "")
        if resolved.get(oid, {}).get("font_selection_mode") not in ("auto", "ai"):
            continue
        container = str(obj.get("container") or "").strip().lower()
        role = str(obj.get("typography_role") or "").strip().lower()
        is_bubble_obj = (
            container in ("bubble", "spiky")
            or bool(obj.get("verified_balloon"))
            or (isinstance(obj.get("bubble_mask"), dict) and obj["bubble_mask"].get("kind") == "bubble")
        )
        if is_bubble_obj:
            continue
        if role in narration_roles and container in ("", "box", "free"):
            c_key = "box" if container == "box" else "free"
            buckets.setdefault((c_key, role), []).append(obj)
        elif container == "box" and role == "":
            buckets.setdefault(("box", "narration"), []).append(obj)

    soft_reasons = {"auto_guide", "ai_selection", "source_style_match"}
    for objs in buckets.values():
        if len(objs) < 2:
            continue
        matched_counts: Counter[str] = Counter()
        all_counts: Counter[str] = Counter()
        for obj in objs:
            item = resolved[str(obj["id"])]
            fid = str(item.get("font") or "")
            if not fid:
                continue
            all_counts[fid] += 1
            meta = item.get("font_match") or {}
            if meta.get("reason") in ("source_glyph_match", "series_typography_prior") or meta.get("typography_group"):
                matched_counts[fid] += 1
        if not all_counts:
            continue
        dominant = max(all_counts, key=lambda fid: (all_counts[fid], matched_counts[fid], fid == "narration.lora"))
        try:
            dominant_path = resolve_font_id(dominant)
        except (ValueError, OSError):
            continue
        for obj in objs:
            oid = str(obj["id"])
            item = resolved[oid]
            if item.get("font") == dominant:
                continue
            meta = item.get("font_match") or {}
            if meta.get("typography_group"):
                continue
            reason = meta.get("reason")
            if reason == "series_typography_prior":
                continue
            if reason == "source_glyph_match" and float(meta.get("margin") or 0.0) >= 0.06:
                continue
            if reason not in soft_reasons and reason != "source_glyph_match":
                continue
            text = str(style_get(translations or {}, oid, obj.get("translation", "")) or "")
            if text and not font_draws_text(dominant_path, text.replace("\u2026", "...")):
                continue
            previous = item.get("font")
            item["font"] = dominant
            item["font_selection_mode"] = "auto"
            item["font_match"] = {**meta, "stabilized_from": previous, "reason": "page_narration_consistency"}


def _render_snapshot(
    image: Image.Image,
    req: RenderRequest,
    page: dict,
    drafts: dict,
    styles: dict[str, dict],
    size_bands: dict | None = None,
    layout_conflicts: list[str] | None = None,
    layout_issue_types: dict[str, str] | None = None,
    source_override=None,
    all_verdicts: list | None = None,
    profile: PipelineProfile | None = None,
) -> tuple[int, list[str]]:
    verdicts: list[dict] = []

    @lru_cache(maxsize=1)
    def load_source_image():
        if source_override is not None:
            return source_override
        if not page.get("original"):
            return None
        try:
            source_path = validate_managed_path(page["original"], _app_config.RAW_DIR / req.chapter_id)
            with Image.open(source_path) as original:
                return original.convert("RGB") if original.size == image.size else None
        except (HTTPException, OSError):
            return None

    @lru_cache(maxsize=1)
    def load_raw_bgr():
        raw = load_source_image()
        return np.asarray(raw)[:, :, ::-1] if raw is not None else None

    styles["source_colors"] = refresh_page_source_colors(page, load_raw_bgr)
    text_objects = page.get("text_objects") or []
    if text_objects:
        _resolve_snapshot_fonts(page, styles, load_raw_bgr, image, req.translations)
        active_text_objects = [
            obj
            for obj in text_objects
            if (
                isinstance(obj, dict)
                and not obj.get("source_missing")
                and not text_object_in_preserve_region(page, obj)
            )
        ]
        if not active_text_objects:
            return 0, []
        core = page.get("stitch_core") if isinstance(page.get("stitch_core"), dict) else {}
        sy1 = int(core.get("source_y1") or 0)
        core_y1 = int(core["core_source_y1"]) - sy1 if "core_source_y1" in core else 0
        core_y2 = int(core["core_source_y2"]) - sy1 if "core_source_y2" in core else image.height
        if not (0 <= core_y1 < core_y2 <= image.height) or any(
            key in core and int(core[key]) != expected
            for key, expected in (("core_y1", core_y1), ("core_y2", core_y2))
        ):
            raise HTTPException(409, "Inconsistent stitch core geometry")

        has_clean = bool(page.get("clean"))
        source_boxes = (
            {str(box["id"]): box for box in page.get("boxes") or []
             if isinstance(box, dict) and box.get("id")}
            if has_clean else None
        )
        rendered_count = render_text_objects(
            image,
            req,
            active_text_objects,
            styles["colors"],
            styles["fonts"],
            styles["font_sizes"],
            styles["bolds"],
            styles["stroke_widths"],
            styles["stroke_colors"],
            styles["bg_colors"],
            styles["corner_radii"],
            styles["horizontal_aligns"],
            styles["vertical_aligns"],
            size_bands=size_bands,
            verdicts=verdicts,
            core_y1=core_y1,
            core_y2=core_y2,
            source_image_loader=load_source_image,
            protected_regions=page_preserve_regions(page),
            source_boxes=source_boxes,
            **(profile.render_kwargs() if profile is not None else {}),
        )
    else:
        legacy_page = copy.deepcopy(page)
        for box in legacy_page.get("boxes") or []:
            if isinstance(box, dict) and geometry_in_preserve_regions(page, box):
                box["removed"] = True
        rendered_count = render_boxes_legacy(
            image,
            req,
            legacy_page,
            drafts,
            styles["colors"],
            styles["fonts"],
            styles["font_sizes"],
            styles["bolds"],
            styles["stroke_widths"],
            styles["stroke_colors"],
            styles["bg_colors"],
            styles["corner_radii"],
            source_image_loader=load_source_image,
            verdicts=verdicts,
        )
    for verdict in verdicts:
        item = (styles.get("resolved_fonts") or {}).get(str(verdict.get("id")))
        faces = verdict.get("font_faces")
        if item and not verdict.get("review") and faces:
            item["font_match"]["actual_fonts"] = faces
        if item and not verdict.get("review") and verdict.get("sfx_font"):
            item["font_match"]["actual_fonts"] = [verdict["sfx_font"]]
    skipped = [
        str(v["id"])
        for v in verdicts
        if v.get("review") and v.get("guard") in ("below_readable_floor", "below_source_floor")
    ]
    issues = {str(v["id"]): v["guard"] for v in verdicts if v.get("guard") in _LAYOUT_REASONS}
    if layout_conflicts is not None:
        layout_conflicts.extend(issues)
    if layout_issue_types is not None:
        layout_issue_types.update(issues)
    if all_verdicts is not None:
        all_verdicts.extend(verdicts)
    return rendered_count, skipped


def _set_style_value(style: dict, field: str, value, *, stringify: bool = False) -> None:
    if value is None:
        return
    style[field] = str(value) if stringify else value

