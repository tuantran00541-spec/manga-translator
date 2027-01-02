from __future__ import annotations

import copy
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image

import app.config as _app_config
from app.config import OUTPUT_DIR
from app.logging_config import logger
from app.manifest_utils import (
    clear_render_fit_blockers, get_manifest_lock, load_manifest_raw,
    normalize_manifest_schema, publish_then_commit, publish_group_then_commit,
    record_render_fit_blockers, save_manifest_raw, stamp_render_revision,
)
from app.ocr.visual_metadata import set_source_color
from app.pipelines import resolve_pipeline_profile
from app.render.font_catalog import FontNotFoundError, load_font_catalog
from app.render.identity import _font_files_revision, render_input_signature, stamp_render_artifact
from app.render.global_seam import (
    cache_global_raster, group_indices, group_key, mirror_style_changed, render_global_once,
)
from app.render.page_renderer import cleanup_tmp, style_get
from app.render.size_bands import chapter_size_bands
from app.render.font_metrics import list_available_fonts
from app.schemas import RenderRequest
from app.security import validate_chapter_id, validate_managed_path
from app.region_policy import text_object_in_preserve_region
from app.text_objects import clear_resolved_untranslated

router = APIRouter(prefix="/api", tags=["render"])

from app.routers.render_snapshot import (  # noqa: F401
    _render_snapshot,
    _request_style_maps,
    _resolve_snapshot_fonts,
    _set_style_value,
    _stabilize_dialogue_bubble_fonts,
    _stabilize_narration_box_fonts,
    layout_conflict_reviews,
)


def _persist_text_object_state(page: dict, req: RenderRequest, styles: dict[str, dict]) -> None:
    for obj in page.get("text_objects") or []:
        if (
            not isinstance(obj, dict)
            or obj.get("source_missing")
            or text_object_in_preserve_region(page, obj)
        ):
            continue
        oid = obj.get("id")
        if not oid:
            continue
        translation = style_get(req.translations, oid)
        if translation is not None:
            obj["translation"] = str(translation).strip()
            clear_resolved_untranslated(obj)

        style = obj.setdefault("style", {})
        _set_style_value(style, "color", style_get(styles["colors"], oid))
        _set_style_value(style, "font", style_get(styles["fonts"], oid))
        _set_style_value(style, "fontSize", style_get(styles["font_sizes"], oid), stringify=True)
        _set_style_value(style, "bold", style_get(styles["bolds"], oid))
        _set_style_value(style, "strokeWidth", style_get(styles["stroke_widths"], oid), stringify=True)
        _set_style_value(style, "strokeColor", style_get(styles["stroke_colors"], oid))
        _set_style_value(style, "bgColor", style_get(styles["bg_colors"], oid))
        _set_style_value(style, "cornerRadius", style_get(styles["corner_radii"], oid), stringify=True)
        _set_style_value(style, "horizontalAlign", style_get(styles["horizontal_aligns"], oid))
        _set_style_value(style, "verticalAlign", style_get(styles["vertical_aligns"], oid))
        if styles.get("global_render") and style_get(styles.get("fonts",{}),oid) is not None and not obj.get("seam_owner"):
            obj["font_selection_mode"] = "auto" if str(style["font"]).lower()=="auto" else "user"
        resolved = (styles.get("resolved_fonts") or {}).get(str(oid))
        if resolved:
            style["font"] = resolved["font"]
            obj["font_selection_mode"] = resolved["font_selection_mode"]
            obj["font_match"] = resolved["font_match"]


def _persist_legacy_drafts(manifest: dict, req: RenderRequest, styles: dict[str, dict]) -> None:
    drafts = manifest.setdefault("drafts", {})
    for box_key, translation in req.translations.items():
        if translation is None:
            continue
        draft = drafts.setdefault(f"{req.page_index}_{box_key}", {})
        draft["text"] = translation.strip()
        mappings = (
            ("color", styles["colors"]),
            ("font", styles["fonts"]),
            ("fontSize", styles["font_sizes"]),
            ("bold", styles["bolds"]),
            ("strokeWidth", styles["stroke_widths"]),
            ("strokeColor", styles["stroke_colors"]),
            ("bgColor", styles["bg_colors"]),
            ("cornerRadius", styles["corner_radii"]),
        )
        for field, values in mappings:
            value = style_get(values, box_key)
            if value is not None:
                draft[field] = bool(value) if field == "bold" else value


def _attach_global_metadata(styles: dict, metadata: dict, page_index: int, aliases) -> None:
    """Map canonical global-seam ids ("<slice>:<id>") back to this page's ids.

    The global render resolves fonts and upgrades source colours on synthetic
    objects keyed by canonical ids; without this mapping the commit would persist
    neither the resolved font selection nor the upgraded source colour for the
    page being rendered, unlike the per-page render path.
    """
    resolved_fonts = metadata.get("resolved_fonts") or {}
    if resolved_fonts:
        mapped_fonts = {
            str(oid): resolved_fonts[canonical]
            for (index, oid), canonical in aliases
            if index == page_index and canonical in resolved_fonts
        }
        if mapped_fonts:
            styles["resolved_fonts"] = {**(styles.get("resolved_fonts") or {}), **mapped_fonts}
    prefix = f"{page_index}:"
    mapped_colors: dict[str, dict] = {}
    for collection, profiles in (metadata.get("source_colors") or {}).items():
        if not isinstance(profiles, dict):
            continue
        local = {
            str(key)[len(prefix):]: profile
            for key, profile in profiles.items()
            if str(key).startswith(prefix)
        }
        # Mirror objects share the canonical owner's colour profile.
        for (index, oid), canonical in aliases:
            if index == page_index and canonical in profiles:
                local.setdefault(str(oid), profiles[canonical])
        if local:
            mapped_colors[str(collection)] = local
    if mapped_colors:
        styles["source_colors"] = {**(styles.get("source_colors") or {}), **mapped_colors}


def _load_render_snapshot(req: RenderRequest) -> tuple[dict, dict, str, dict]:
    with get_manifest_lock(req.chapter_id):
        manifest = load_manifest_raw(req.chapter_id)
        pages = manifest.get("pages", [])
        if req.page_index < 0 or req.page_index >= len(pages):
            raise HTTPException(400, f"Invalid page_index: {req.page_index}")
        page = copy.deepcopy(pages[req.page_index])
        if page.get("skipped"):
            raise HTTPException(409, "Cannot render a skipped page; unskip it first")
        if page.get("process_required"):
            raise HTTPException(409, "Cannot render this page before processing")
        drafts = copy.deepcopy(manifest.get("drafts", {}))
        original_bands = chapter_size_bands(pages)
        profile = resolve_pipeline_profile(manifest)
        orig_group = (
            group_indices(pages, req.page_index)
            if profile.use_global_seam
            else ()
        )
        orig_group_key = (
            group_key([(i, pages[i]) for i in orig_group], original_bands)
            if orig_group
            else ""
        )
        try:
            signature = render_input_signature(
                manifest,
                req.page_index,
                size_bands=original_bands,
                precomputed_group_key=orig_group_key,
            )
        except FileNotFoundError as exc:
            raise HTTPException(404, "Base image not found. Hãy chạy xử lý trang trước khi kết xuất.") from exc
        # Scoped copy: only deep-copy the active page (and its seam group if any)
        # instead of deep-copying all 60-114 pages under the manifest lock.
        projected = list(pages)
        projected[req.page_index] = copy.deepcopy(pages[req.page_index])
        _persist_text_object_state(projected[req.page_index], req, _request_style_maps(req))
        group = (
            group_indices(projected, req.page_index)
            if profile.use_global_seam
            else ()
        )
        if group:
            original_objects = {str(obj.get("id")):obj for obj in page.get("text_objects") or [] if isinstance(obj,dict)}
            for obj in projected[req.page_index].get("text_objects") or []:
                if not isinstance(obj,dict):
                    continue
                if obj.get("seam_owner"):
                    prior = original_objects.get(str(obj.get("id")), {})
                    if (str(obj.get("translation") or "") != str(prior.get("translation") or "")
                            or mirror_style_changed(prior,obj)):
                        raise HTTPException(409,"Edit the seam owner instead of its mirror")
                else:
                    font = style_get(req.fonts,str(obj.get("id")))
                    if font is not None:
                        obj["font_selection_mode"] = "auto" if str(font).lower()=="auto" else "user"
            for i in group:
                if i != req.page_index:
                    projected[i] = copy.deepcopy(pages[i])
            page["_global_group"] = [(i, projected[i]) for i in group]
            page["_global_snapshot_key"] = (
                orig_group_key
                if group == orig_group
                else group_key([(i, pages[i]) for i in group], original_bands)
            )
        size_bands = chapter_size_bands(projected)
    return page, drafts, signature, size_bands, profile


def _sync_render_fit_blockers(
    page: dict,
    page_index: int,
    skipped_objects,
    layout_issue_types,
) -> None:
    """I-R3: a fit failure becomes a recorded blocker, never a source restore.

    Skipped objects and layout/fit failures are recorded as render blockers
    on the page; objects that fitted cleanly have any earlier blocker cleared.
    """
    from app.manifest_utils import collect_render_fit_blockers

    blockers = collect_render_fit_blockers(skipped_objects, layout_issue_types)
    blocked_ids = {b["object_id"] for b in blockers}
    fitted_ids = [
        str(obj.get("id"))
        for obj in page.get("text_objects") or []
        if isinstance(obj, dict) and obj.get("id") and str(obj.get("id")) not in blocked_ids
    ]
    if "_page_render_cap" not in blocked_ids:
        fitted_ids.append("_page_render_cap")
    if fitted_ids:
        clear_render_fit_blockers(page, fitted_ids)
    if blockers:
        record_render_fit_blockers(page, blockers, page_index=page_index)


def _commit_render(
    req: RenderRequest,
    styles: dict[str, dict],
    snapshot_signature: str,
    tmp_path: Path,
    final_path: Path,
    skipped_objects: list[str] | None = None,
    layout_conflicts: list[str] | None = None,
    layout_issue_types: dict[str, str] | None = None,
) -> tuple[bool, int | None]:
    with get_manifest_lock(req.chapter_id):
        manifest = load_manifest_raw(req.chapter_id)
        try:
            current_signature = render_input_signature(manifest, req.page_index)
        except (IndexError, OSError):
            return False, None
        if current_signature != snapshot_signature:
            return False, None

        page = manifest["pages"][req.page_index]
        for collection, profiles in (styles.get("source_colors") or {}).items():
            for record in page.get(collection) or []:
                if isinstance(record, dict) and (profile := profiles.get(str(record.get("id")))) is not None:
                    set_source_color(record, profile)
        if page.get("text_objects"):
            _persist_text_object_state(page, req, styles)
        else:
            _persist_legacy_drafts(manifest, req, styles)

        target_render_revision = max(
            int(page.get("render_revision") or 0) + 1,
            int(page.get("clean_revision") or 0),
        )
        def commit_manifest() -> None:
            render_revision = stamp_render_revision(page)
            if render_revision != target_render_revision:
                raise RuntimeError("Page render revision changed during commit")
            if skipped_objects:
                page["render_skipped_objects"] = [str(oid) for oid in skipped_objects]
            else:
                page.pop("render_skipped_objects", None)
            if layout_conflicts:
                page["render_layout_conflicts"] = list(layout_conflicts)
            else:
                page.pop("render_layout_conflicts", None)
            if layout_issue_types:
                page["render_layout_issue_types"] = dict(layout_issue_types)
            else:
                page.pop("render_layout_issue_types", None)
            _sync_render_fit_blockers(
                page, req.page_index, skipped_objects, layout_issue_types
            )
            # Single atomic manifest save inside publish_then_commit so a
            # failed commit rolls back cleanly without leaving half-written
            # manifest state on disk.
            normalize_manifest_schema(manifest)
            final_signature = render_input_signature(manifest, req.page_index)
            stamp_render_artifact(
                manifest["pages"][req.page_index],
                input_signature=final_signature,
                output_path=final_path,
            )
            save_manifest_raw(req.chapter_id, manifest, dirty_page_indices=())
        publish_then_commit(tmp_path, final_path, commit_manifest)
        return True, target_render_revision


def _global_page_result(raster, index):
    issues = dict(raster.issues)
    conflicts, skipped, issue_types = [], [], {}
    count = 0
    for (page_index, oid), canonical in raster.aliases:
        if page_index != index:
            continue
        if canonical in issues:
            conflicts.append(oid)
            issue_types[oid] = issues[canonical]
        if canonical in raster.skipped:
            skipped.append(oid)
        if canonical in raster.accepted:
            count += 1
    return count, skipped, conflicts, issue_types


def _commit_global_render(req, raster, metadata, group, snapshot_signature, snapshot_group_key):
    group_indices = tuple(index for index, _ in group)
    indices = tuple(index for index, page in group if not page.get("skipped"))
    output_dir = OUTPUT_DIR / req.chapter_id
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex
    pairs = [(output_dir / f"page_{index:03d}.rendering.{generation}.tmp",
              output_dir / f"page_{index:03d}.png") for index in indices]
    try:
        # No manifest mutation or publication until every slice was staged.
        # Stage PNGs using tile-grouped I/O (opens each tile once) + fast zlib level 1.
        stage_items = [(idx, tp) for idx, (tp, _) in zip(indices, pairs)]
        if hasattr(raster, "stage_slices"):
            raster.stage_slices(stage_items, compress_level=1)
        else:
            for idx, tp in stage_items:
                raster.slice(idx).save(tp, format="PNG", compress_level=1)
        with get_manifest_lock(req.chapter_id):
            manifest = load_manifest_raw(req.chapter_id)
            pages = manifest.get("pages", [])
            try:
                cur_bands = chapter_size_bands(pages)
                cur_gkey = group_key([(index, pages[index]) for index in group_indices], cur_bands)
                if (cur_gkey != snapshot_group_key
                        or render_input_signature(
                            manifest,
                            req.page_index,
                            size_bands=cur_bands,
                            precomputed_group_key=cur_gkey,
                        ) != snapshot_signature):
                    return False, None
            except (IndexError, OSError, ValueError):
                return False, None
            # Apply the renderer's metadata for every slice before computing
            # any signature. The sibling cannot invalidate an earlier commit.
            for index in indices:
                page = pages[index]
                local_req = req if index == req.page_index else RenderRequest(
                    chapter_id=req.chapter_id, page_index=index, translations={})
                styles = _request_style_maps(local_req)
                styles["global_render"] = True
                _attach_global_metadata(styles, metadata, index, raster.aliases)
                for collection, profiles in (styles.get("source_colors") or {}).items():
                    for record in page.get(collection) or []:
                        if isinstance(record, dict) and (profile := profiles.get(str(record.get("id")))) is not None:
                            set_source_color(record, profile)
                _persist_text_object_state(page, local_req, styles)
                _, skipped, conflicts, issue_types = _global_page_result(raster, index)
                for key, value in (("render_skipped_objects", skipped),
                                   ("render_layout_conflicts", conflicts),
                                   ("render_layout_issue_types", issue_types)):
                    if value:
                        page[key] = value
                    else:
                        page.pop(key, None)
                page["render_global_generation"] = generation
            expected_revs: dict[int, int] = {}
            def commit_manifest():
                for index in indices:
                    page = pages[index]
                    expected_revs[index] = stamp_render_revision(page)
                    _, skipped, _conflicts, issue_types = _global_page_result(raster, index)
                    _sync_render_fit_blockers(page, index, skipped, issue_types)
                # Single atomic manifest save inside publish_group_then_commit.
                normalize_manifest_schema(manifest)
                target_pages = manifest.get("pages") or []
                bands = chapter_size_bands(target_pages)
                shared_gkey = group_key([(index, target_pages[index]) for index in group_indices], bands)
                shared_frev = _font_files_revision()
                for index, (_, final_path) in zip(indices, pairs):
                    sig = render_input_signature(
                        manifest,
                        index,
                        size_bands=bands,
                        precomputed_group_key=shared_gkey,
                        precomputed_fonts_rev=shared_frev,
                    )
                    stamp_render_artifact(target_pages[index], input_signature=sig, output_path=final_path)
                save_manifest_raw(req.chapter_id, manifest, dirty_page_indices=())
                cache_global_raster(shared_gkey, raster)

            publish_group_then_commit(pairs, commit_manifest)
            return True, expected_revs.get(req.page_index)
    finally:
        for temp_path, _ in pairs:
            cleanup_tmp(temp_path)


def _drop_stale_render_output(chapter_id: str, page_index: int, final_path: Path) -> None:
    try:
        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            pages = manifest.get("pages", [])
            if 0 <= page_index < len(pages) and pages[page_index].get("rendered"):
                return
            final_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning(
            "Chapter {} page {} could not verify render state; keeping output {}: {}",
            chapter_id,
            page_index,
            final_path,
            exc,
        )
        return


@router.post(
    "/render",
    responses={
        400: {"description": "Invalid render request"},
        404: {"description": "Base image missing"},
        409: {"description": "Page changed while render was running"},
        500: {"description": "Render failed"},
    },
)
def render_page(req: RenderRequest) -> dict:
    validate_chapter_id(req.chapter_id)
    snapshot = _load_render_snapshot(req)
    page, drafts, snapshot_signature, size_bands = snapshot[:4]
    profile = snapshot[4] if len(snapshot) > 4 else None
    clean_value = page.get("clean")
    orig_value = page.get("original")
    if clean_value:
        base_path = validate_managed_path(clean_value, _app_config.PROCESSED_DIR / req.chapter_id)
    elif orig_value:
        base_path = validate_managed_path(orig_value, _app_config.RAW_DIR / req.chapter_id)
    else:
        raise HTTPException(400, "Page has no image to render onto")

    try:
        image = Image.open(base_path).convert("RGB")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Base image not found") from exc
    except Exception as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} cannot open render base: {}",
            req.chapter_id,
            req.page_index,
            exc,
        )
        raise HTTPException(500, "Cannot open base image") from exc

    styles = _request_style_maps(req)
    layout_conflicts: list[str] = []
    layout_issue_types: dict[str, str] = {}
    group = page.get("_global_group")
    if group:
        styles["global_render"] = True
        global_metadata: dict = {}
        def open_slice(value, raw):
            root = _app_config.RAW_DIR if raw else _app_config.PROCESSED_DIR
            path = validate_managed_path(value, root / req.chapter_id)
            with Image.open(path) as source:
                return source.convert("RGB")
        def draw_global(clean, raw, synthetic):
            global_req = RenderRequest(chapter_id=req.chapter_id,page_index=0,translations={})
            issues, conflicts, verdicts = {}, [], []
            global_styles = _request_style_maps(global_req)
            _, skipped = _render_snapshot(clean,global_req,synthetic,{},global_styles,
                                           size_bands=size_bands,layout_conflicts=conflicts,
                                           layout_issue_types=issues,source_override=raw,all_verdicts=verdicts,
                                           profile=profile)
            # Keep the resolved fonts and upgraded source colours so the commit
            # can persist them for this page, as the per-page render path does.
            global_metadata["resolved_fonts"] = dict(global_styles.get("resolved_fonts") or {})
            global_metadata["source_colors"] = {
                str(collection): dict(profiles)
                for collection, profiles in (global_styles.get("source_colors") or {}).items()
                if isinstance(profiles, dict)
            }
            accepted = {str(v["id"]) for v in verdicts if not v.get("review")}
            return issues,skipped,accepted
        try:
            raster = render_global_once(group_key(group,size_bands),group,open_slice,draw_global,
                                        metadata_sink=global_metadata)
        except (KeyError,TypeError,ValueError,OSError) as exc:
            logger.warning(
                "Chapter {} page {} global seam render unavailable ({}); falling back to single-page render",
                req.chapter_id,
                req.page_index,
                exc,
            )
            raster = None
        if raster is not None:
            rendered_count, skipped_objects, layout_conflicts, layout_issue_types = _global_page_result(raster, req.page_index)
            try:
                for _attempt in range(2):
                    try:
                        committed, render_revision = _commit_global_render(
                            req, raster, global_metadata, group, snapshot_signature, page["_global_snapshot_key"])
                        break
                    except RuntimeError as exc:
                        if "Manifest lock timeout" in str(exc) and _attempt == 0:
                            continue
                        raise
            except (OSError, ValueError, RuntimeError) as exc:
                logger.opt(exception=True).error("Global render group commit failed: {}", exc)
                raise HTTPException(500, "Cannot save global seam render generation") from exc
            if not committed:
                raise HTTPException(409, "Dữ liệu nhóm ảnh đã thay đổi trong lúc kết xuất. Vui lòng kết xuất lại.")
            result = {
                "output": f"/api/image/{req.chapter_id}/{req.page_index}/rendered",
                "committed": True, "render_revision": render_revision,
                "skipped_objects": skipped_objects, "layout_conflicts": layout_conflicts,
                "layout_issue_types": layout_issue_types,
            }
            if layout_conflicts:
                result["warning"] = f"Còn {len(layout_conflicts)} vùng chữ cần xem lại bố cục hoặc ảnh gốc."
            return result
        # Fallback to single-page render when global seam raster cannot be built
        # (e.g. a neighbor slice failed clean or choppy slices exceeded raster budget).
        styles.pop("global_render", None)
        rendered_count, skipped_objects = _render_snapshot(
            image, req, page, drafts, styles, size_bands=size_bands,
            layout_conflicts=layout_conflicts, layout_issue_types=layout_issue_types,
            profile=profile)
    else:
        rendered_count, skipped_objects = _render_snapshot(
            image, req, page, drafts, styles, size_bands=size_bands,
            layout_conflicts=layout_conflicts, layout_issue_types=layout_issue_types,
            profile=profile)

    out_dir = OUTPUT_DIR / req.chapter_id
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / f"page_{req.page_index:03d}.png"
    tmp_path = out_dir / f"page_{req.page_index:03d}.rendering.{uuid.uuid4().hex[:12]}.tmp"
    try:
        image.save(tmp_path, format="PNG", compress_level=1)
        committed, render_revision = _commit_render(
            req,
            styles,
            snapshot_signature,
            tmp_path,
            final_path,
            skipped_objects=skipped_objects,
            layout_conflicts=layout_conflicts,
            layout_issue_types=layout_issue_types,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.opt(exception=True).error(
            "Chapter {} page {} render commit failed: {}",
            req.chapter_id,
            req.page_index,
            exc,
        )
        raise HTTPException(500, "Cannot save rendered image") from exc
    finally:
        cleanup_tmp(tmp_path)

    if not committed:
        logger.warning(
            "Chapter {} page {} changed during render; stale output discarded",
            req.chapter_id,
            req.page_index,
        )
        _drop_stale_render_output(req.chapter_id, req.page_index, final_path)
        raise HTTPException(
            409,
            "Dữ liệu trang đã thay đổi trong lúc kết xuất. Vui lòng kết xuất lại.",
        )

    logger.info(
        "Chapter {} page {} rendered {} object(s) at revision {}",
        req.chapter_id,
        req.page_index,
        rendered_count,
        render_revision,
    )
    result = {
        "output": f"/api/image/{req.chapter_id}/{req.page_index}/rendered",
        "committed": True,
        "render_revision": render_revision,
        "skipped_objects": skipped_objects,
        "layout_conflicts": layout_conflicts,
        "layout_issue_types": layout_issue_types,
    }
    if layout_conflicts:
        result["warning"] = f"Còn {len(layout_conflicts)} vùng chữ cần xem lại bố cục hoặc ảnh gốc."
    return result


_FONT_MEDIA_TYPES = {
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}


@router.get("/fonts")
def get_available_fonts() -> list[dict]:
    return list_available_fonts()


@router.get("/fonts/{font_id}/file")
def get_font_file(font_id: str) -> FileResponse:
    try:
        resolved = load_font_catalog().resolve(font_id)
    except FontNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not isinstance(resolved, Path) or not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"Font file not found: {font_id}")
    path = resolved
    media_type = _FONT_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400"},
    )

