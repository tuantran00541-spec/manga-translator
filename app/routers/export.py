from __future__ import annotations

import copy
import uuid
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from PIL import Image

from app.config import OUTPUT_DIR, PROCESSED_DIR
from app.editorial_gate import editorial_preflight
from app.export_pages import (
    EXPORT_MAX_STRIP_HEIGHT,
    FORMATS,
    MAX_IMAGE_PIXELS,
    ExportOptions,
    ExportTooLargeError,
    finish_page,
)
from app.logging_config import logger
from app.manifest_utils import atomic_replace, get_manifest_lock, load_manifest_raw, save_manifest_raw, urlify_manifest
from app.routers.image import _current_rendered_path, _fallback_page_path


def _sig_ctx(manifest: dict):
    try:
        from app.render.identity import _signature_context_full
        return _signature_context_full(manifest)
    except Exception:
        return None, None, {}
from app.routers.render_commit import layout_conflict_reviews, render_page
from app.schemas import RenderRequest
from app.security import validate_chapter_id, validate_image_size, validate_managed_path
from app.text_objects import ensure_page_text_objects
from app.region_policy import text_object_in_preserve_region


router = APIRouter(prefix="/api", tags=["export"])


def _render_group_workers(use_global_seam: bool, groups: list[list[int]]) -> int:
    # A global-seam group commits every member page to the manifest at once.
    # Rendering a singleton group beside it makes one commit stale the
    # other's snapshot, so the whole chapter render dies with 409 even
    # though nothing changed outside the render itself. The global group
    # dominates the work, so serializing groups costs ~nothing.
    if use_global_seam and any(len(group) > 1 for group in groups):
        return 1
    return min(4, max(1, len(groups)))


BLOCKER_LABELS = {
    "untranslated_story_object": "chưa dịch",
    "story_object_missing_ocr": "chưa có chữ gốc",
    "unaccounted_story_candidate": "chữ chưa có vùng",
    "chapter_coverage_unchecked": "chưa rà chữ sót",
    "chapter_discovered_text": "phát hiện thêm chữ chưa xử lý",
    "content_heavy_zero_box": "không phát hiện được vùng chữ",
}


def _editorial_gate_or_409(
    manifest: dict,
    *,
    require_final_approval: bool = False,
    force: bool = False,
) -> dict:
    preflight = editorial_preflight(
        manifest,
        require_final_approval=require_final_approval,
    )
    if preflight["ok"] or force:
        return preflight
    counts: dict[str, int] = {}
    for blocker in preflight["blockers"]:
        label = BLOCKER_LABELS.get(blocker["kind"], "cần xem lại")
        counts[label] = counts.get(label, 0) + 1
    parts = ", ".join(f"{n} vùng {label}" for label, n in counts.items())
    raise HTTPException(
        409,
        {
            "code": "editorial_preflight",
            "blocker_count": preflight["blocker_count"],
            "counts": counts,
            "message": f"Chương còn {parts}.",
        },
    )


def _preflight_copy(
    manifest: dict,
    *,
    require_final_approval: bool = True,
) -> dict:
    working = copy.deepcopy(manifest)
    for page in working.get("pages", []):
        if isinstance(page, dict) and not page.get("skipped"):
            ensure_page_text_objects(page)
    return editorial_preflight(
        working,
        require_final_approval=require_final_approval,
    )


def _safe_int(value, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(fallback)


def _export_source_page(page: dict, page_index: int) -> int:
    value = page.get("source_page")
    if isinstance(value, bool):
        value = None
    try:
        return int(value) if value is not None else -(page_index + 1)
    except (TypeError, ValueError):
        return -(page_index + 1)


def _file_revision(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns)


def _render_request_from_page(chapter_id: str, page_index: int, page: dict) -> RenderRequest:
    translations: dict[str, str] = {}
    colors: dict[str, str] = {}
    fonts: dict[str, str] = {}
    font_sizes: dict[str, int | str] = {}
    bolds: dict[str, bool] = {}
    stroke_widths: dict[str, int | str] = {}
    stroke_colors: dict[str, str] = {}
    bg_colors: dict[str, str] = {}
    corner_radii: dict[str, int] = {}
    horizontal_aligns: dict[str, str] = {}
    vertical_aligns: dict[str, str] = {}

    for obj in page.get("text_objects") or []:
        if (
            not isinstance(obj, dict)
            or not obj.get("id")
            or obj.get("source_missing")
            or text_object_in_preserve_region(page, obj)
        ):
            continue
        oid = str(obj["id"])
        translations[oid] = str(obj.get("translation") or "")
        style = obj.get("style") or {}
        colors[oid] = str(style.get("color") or "auto")
        mode = obj.get("font_selection_mode")
        font = style.get("font")
        if mode == "auto":
            fonts[oid] = "auto"
        elif mode == "user":
            fonts[oid] = str(font or "default")
        elif not obj.get("font_ai_id") and font and str(font) != "default":
            fonts[oid] = str(font)
        font_sizes[oid] = style.get("fontSize", "auto")
        bolds[oid] = bool(style.get("bold", False))
        stroke_widths[oid] = style.get("strokeWidth", "auto")
        stroke_colors[oid] = str(style.get("strokeColor") or "auto")
        bg_colors[oid] = str(style.get("bgColor") or "transparent")
        corner_radii[oid] = _safe_int(style.get("cornerRadius"), 0)
        h_align = str(style.get("horizontalAlign") or "center")
        v_align = str(style.get("verticalAlign") or "middle")
        horizontal_aligns[oid] = h_align if h_align in {"left", "center", "right"} else "center"
        vertical_aligns[oid] = v_align if v_align in {"top", "middle", "bottom"} else "middle"

    return RenderRequest(
        chapter_id=chapter_id,
        page_index=page_index,
        translations=translations,
        colors=colors,
        fonts=fonts,
        font_sizes=font_sizes,
        bolds=bolds,
        stroke_widths=stroke_widths,
        stroke_colors=stroke_colors,
        bg_colors=bg_colors,
        corner_radii=corner_radii,
        horizontal_aligns=horizontal_aligns,
        vertical_aligns=vertical_aligns,
    )


def _normalized_core_range(height: int, core: tuple[int, int] | None) -> tuple[int, int]:
    if core is None:
        return 0, height
    y1, y2 = core
    y1, y2 = int(y1), int(y2)
    if not 0 <= y1 < y2 <= height:
        raise ValueError("Physical stitch core is outside the image")
    return y1, y2


def _stitch_png_to_file(
    paths: list[Path],
    output_path: Path,
    core_ranges: list[tuple[int, int] | None] | None = None,
) -> None:
    if not paths:
        raise ValueError("No images to stitch")
    if core_ranges is not None and len(core_ranges) != len(paths):
        raise ValueError("Core range count does not match image count")

    metadata: list[tuple[int, int, int]] = []
    for index, path in enumerate(paths):
        core = core_ranges[index] if core_ranges is not None else None
        with Image.open(path) as image:
            width, height = image.size
        y1, y2 = _normalized_core_range(height, core)
        metadata.append((width, y1, y2))

    widths = {width for width, _, _ in metadata}
    if len(widths) != 1:
        raise ValueError("Slice widths do not match")

    if len(paths) == 1:
        width, y1, y2 = metadata[0]
        if y1 == 0 and y2 == metadata[0][2] and paths[0].suffix.lower() == ".png":
            with Image.open(paths[0]) as source:
                full_h = source.height
            if y1 == 0 and y2 == full_h:
                import shutil
                shutil.copyfile(paths[0], output_path)
                return
        with Image.open(paths[0]) as source:
            image = source.convert("RGB")
            try:
                if y1 == 0 and y2 == image.height:
                    image.save(output_path, format="PNG", compress_level=1)
                else:
                    cropped = image.crop((0, y1, width, y2))
                    try:
                        cropped.save(output_path, format="PNG", compress_level=1)
                    finally:
                        cropped.close()
            finally:
                image.close()
        return

    width = metadata[0][0]
    total_height = sum(y2 - y1 for _, y1, y2 in metadata)
    canvas = Image.new("RGB", (width, total_height), "white")
    try:
        target_y = 0
        for path, (_, y1, y2) in zip(paths, metadata):
            with Image.open(path) as source:
                image = source.convert("RGB")
                try:
                    if y1 == 0 and y2 == image.height:
                        canvas.paste(image, (0, target_y))
                    else:
                        cropped = image.crop((0, y1, width, y2))
                        try:
                            canvas.paste(cropped, (0, target_y))
                        finally:
                            cropped.close()
                finally:
                    image.close()
            target_y += y2 - y1
        canvas.save(output_path, format="PNG", compress_level=1)
    finally:
        canvas.close()


def _export_path_for_page(
    chapter_id: str,
    page_index: int,
    page: dict,
    manifest: dict,
    *,
    size_bands=None,
    precomputed_fonts_rev=None,
    precomputed_group_key: str | None = None,
) -> Path:
    if page.get("skipped"):
        path = _fallback_page_path(chapter_id, page)
    else:
        path = _current_rendered_path(
            chapter_id,
            page_index,
            manifest,
            size_bands=size_bands,
            precomputed_fonts_rev=precomputed_fonts_rev,
            precomputed_group_key=precomputed_group_key,
        )
        if path is None:
            raise HTTPException(
                409,
                f"Page {page_index + 1} is not currently rendered. Render the chapter again before export.",
            )
    if path is None or not path.is_file():
        raise HTTPException(404, f"Page {page_index + 1} image is unavailable")
    return path


def _core_range(page: dict) -> tuple[int, int] | None:
    core = page.get("stitch_core") if isinstance(page.get("stitch_core"), dict) else None
    if core is None:
        return None
    try:
        return int(core.get("core_y1", 0)), int(core.get("core_y2", 0))
    except (TypeError, ValueError):
        return None


def _source_core_metadata(page: dict) -> tuple[tuple[int, int] | None, int | None]:
    core = page.get("stitch_core") if isinstance(page.get("stitch_core"), dict) else None
    if core is None:
        return None, None
    try:
        source_range = (
            int(core["core_source_y1"]),
            int(core["core_source_y2"]),
        )
        source_height = int(core["source_height"])
    except (KeyError, TypeError, ValueError):
        return None, None
    return source_range, source_height


def _validate_stitch_group(source_page: int, items: list[dict]) -> None:
    if not items:
        raise HTTPException(409, f"Source page {source_page + 1} has no export slices")

    slice_indices = [int(item["slice_index"]) for item in items]
    expected_indices = list(range(len(items)))
    if slice_indices != expected_indices:
        raise HTTPException(
            409,
            f"Source page {source_page + 1} has invalid slice ordering/coverage: "
            f"expected {expected_indices}, got {slice_indices}.",
        )

    source_metadata = [item.get("source_core_range") for item in items]
    source_heights = [item.get("source_height") for item in items]

    if len(items) == 1 and source_metadata[0] is None and source_heights[0] is None:
        if items[0].get("stitch_malformed"):
            raise HTTPException(
                409,
                f"Source page {source_page + 1} has malformed stitch metadata (slice {int(items[0]['page_index']) + 1}).",
            )
        return
    if any(value is None for value in source_metadata) or any(value is None for value in source_heights):
        bad = [int(item["page_index"]) + 1 for item, meta, height in zip(items, source_metadata, source_heights)
               if meta is None or height is None]
        raise HTTPException(
            409,
            f"Source page {source_page + 1} is missing stitch ownership metadata (slices {bad}).",
        )

    heights = {int(value) for value in source_heights}
    if len(heights) != 1:
        raise HTTPException(
            409,
            f"Source page {source_page + 1} has inconsistent source heights across slices "
            f"{[int(item['page_index']) + 1 for item in items]}.",
        )
    source_height = heights.pop()
    if source_height <= 0:
        raise HTTPException(409, f"Source page {source_page + 1} has invalid source height "
                                 f"(slices {[int(item['page_index']) + 1 for item in items]})")

    expected_source_y = 0
    for item in items:
        source_y1, source_y2 = item["source_core_range"]
        if source_y1 != expected_source_y or source_y2 <= source_y1:
            relation = "gap" if source_y1 > expected_source_y else "overlap"
            raise HTTPException(
                409,
                f"Source page {source_page + 1} stitch ownership has a {relation} at "
                f"y={expected_source_y}: next core is [{source_y1}, {source_y2}) "
                f"(slice {int(item['page_index']) + 1}).",
            )

        physical_core = item.get("core_range")
        if physical_core is None:
            raise HTTPException(
                409,
                f"Source page {source_page + 1} is missing physical core metadata "
                f"(slice {int(item['page_index']) + 1}).",
            )
        core_y1, core_y2 = physical_core
        if core_y2 <= core_y1 or (core_y2 - core_y1) != (source_y2 - source_y1):
            raise HTTPException(
                409,
                f"Source page {source_page + 1} has inconsistent physical/source core lengths "
                f"(slice {int(item['page_index']) + 1}).",
            )
        offset = item.get("source_y1")
        if offset is not None and (core_y1, core_y2) != (source_y1 - offset, source_y2 - offset):
            raise HTTPException(409, f"Source page {source_page + 1} has inconsistent stitch core offsets")
        expected_source_y = source_y2

    if expected_source_y != source_height:
        raise HTTPException(
            409,
            f"Source page {source_page + 1} stitch ownership ends at y={expected_source_y}, "
            f"expected source height {source_height} "
            f"(slices {[int(item['page_index']) + 1 for item in items]}).",
        )


def _snapshot_export_inputs(chapter_id: str, force: bool = False) -> list[dict]:
    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        for page in manifest.get("pages", []):
            if not isinstance(page, dict) or page.get("skipped"):
                continue
            ensure_page_text_objects(page)
        _editorial_gate_or_409(manifest, require_final_approval=True, force=force)
        conflicts = layout_conflict_reviews(manifest)
        if conflicts and not force:
            raise HTTPException(409, {"code": "render_incomplete", "blocker_count": len(conflicts), "reviews": conflicts[:20]})
        # I-J1/I-R3: stale renders and recorded fit blockers forbid export.
        # Policy-only items (title_policy_pending) stay visible in reports
        # without blocking export (aligned with blocker_ledger).
        from app.blocker_ledger import _POLICY_KINDS
        from app.manifest_utils import finish_blockers as _finish_blockers

        gate_blockers = [
            b for b in _finish_blockers(manifest)
            if not (isinstance(b, dict) and str(b.get("kind") or "") in _POLICY_KINDS)
        ]
        if gate_blockers and not force:
            raise HTTPException(409, {
                "code": "finish_blocked",
                "blocker_count": len(gate_blockers),
                "blockers": gate_blockers[:20],
            })
        snapshot: list[dict] = []
        _b, _f, _gkeys = _sig_ctx(manifest)
        for page_index, page in enumerate(manifest.get("pages", [])):
            path = _export_path_for_page(
                chapter_id, page_index, page, manifest,
                size_bands=_b, precomputed_fonts_rev=_f,
                precomputed_group_key=_gkeys.get(page_index),
            )
            try:
                revision = _file_revision(path)
            except OSError as exc:
                raise HTTPException(409, f"Page {page_index + 1} changed before export started") from exc
            source_core_range, source_height = _source_core_metadata(page)
            source_page = _export_source_page(page, page_index)
            if source_page < 0:
                logger.warning("Chapter {} page {} has no usable source_page; exporting it on its own",
                               chapter_id, page_index + 1)
            snapshot.append(
                {
                    "page_index": page_index,
                    "source_page": source_page,
                    "slice_index": _safe_int(page.get("slice_index"), 0),
                    "path": path,
                    "revision": revision,
                    "core_range": _core_range(page),
                    "source_core_range": source_core_range,
                    "source_y1": _safe_int((page.get("stitch_core") or {}).get("source_y1"), 0) if isinstance(page.get("stitch_core"), dict) and "source_y1" in page["stitch_core"] else None,
                    "source_height": source_height,
                    "stitch_malformed": ("stitch_core" in page
                                         and source_core_range is None and source_height is None),
                }
            )
        return snapshot


def _export_snapshot_is_current(chapter_id: str, snapshot: list[dict]) -> bool:
    manifest = load_manifest_raw(chapter_id)
    pages = manifest.get("pages", [])
    if len(snapshot) != len(pages):
        return False
    _b, _f, _gkeys = _sig_ctx(manifest)
    for item in snapshot:
        page_index = int(item["page_index"])
        if page_index < 0 or page_index >= len(pages):
            return False
        page = pages[page_index]
        source_core_range, source_height = _source_core_metadata(page)
        if (
            _export_source_page(page, page_index) != int(item["source_page"])
            or _safe_int(page.get("slice_index"), 0) != int(item["slice_index"])
            or _core_range(page) != item["core_range"]
            or source_core_range != item["source_core_range"]
            or (_safe_int((page.get("stitch_core") or {}).get("source_y1"), 0) if isinstance(page.get("stitch_core"), dict) and "source_y1" in page["stitch_core"] else None) != item.get("source_y1")
            or source_height != item["source_height"]
        ):
            return False
        try:
            path = _export_path_for_page(
                chapter_id, page_index, page, manifest,
                size_bands=_b, precomputed_fonts_rev=_f,
                precomputed_group_key=_gkeys.get(page_index),
            )
            revision = _file_revision(path)
        except (HTTPException, OSError):
            return False
        if path != item["path"] or revision != item["revision"]:
            return False
    return True


@router.get("/export/{chapter_id}/preflight")
def export_preflight(chapter_id: str) -> dict:
    validate_chapter_id(chapter_id)
    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        return _preflight_copy(manifest)


def _record_fit_blockers(
    chapter_id: str, page_index: int, skipped: list[str], issue_types=None
) -> list[dict]:
    """I-R3: a placement failure after the final fit round is a blocker.

    The clean image stays as rendered (no source pixels restored); the
    failure is recorded on the page with slice, object and reason.
    """
    from app.manifest_utils import record_render_fit_blockers

    issues = issue_types or {}
    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        page = manifest["pages"][page_index]
        recorded = record_render_fit_blockers(
            page,
            [
                {
                    "object_id": str(oid),
                    "reason": str(issues.get(str(oid)) or "render_fit_failed"),
                }
                for oid in skipped
            ],
            page_index=page_index,
        )
        if recorded:
            save_manifest_raw(chapter_id, manifest)
    return [
        {
            "page": page_index + 1,
            "id": entry["object_id"],
            "reason": entry["reason"],
            "kind": "render_fit",
        }
        for entry in recorded
    ]


@router.post("/render/chapter")
def render_chapter(chapter_id: str, force: bool = False) -> dict:
    validate_chapter_id(chapter_id)
    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        changed = False
        for page in manifest.get("pages", []):
            if page.get("skipped"):
                continue
            _, page_changed = ensure_page_text_objects(page)
            changed = changed or page_changed
        if changed:
            save_manifest_raw(chapter_id, manifest)
        preflight = _editorial_gate_or_409(manifest, force=force)
        total = len(manifest.get("pages", []))

    from concurrent.futures import ThreadPoolExecutor
    from app.pipelines import resolve_pipeline_profile
    from app.render.global_seam import group_indices

    profile = resolve_pipeline_profile(manifest)
    pages_list = manifest.get("pages", [])
    if profile.use_global_seam and total > 1:
        groups = []
        grouped: set[int] = set()
        for index in range(total):
            if index in grouped:
                continue
            group = group_indices(pages_list, index)
            if group:
                groups.append(list(group))
                grouped.update(group)
            else:
                groups.append([index])
                grouped.add(index)
    else:
        groups = [[i] for i in range(total)]

    def _render_group(group: list[int]) -> tuple[int, int, int, list[dict], list[dict]]:
        g_rendered = g_reused = g_skipped = 0
        g_failures: list[dict] = []
        g_reviews: list[dict] = []
        for page_index in group:
            with get_manifest_lock(chapter_id):
                latest_page_manifest = load_manifest_raw(chapter_id)
                pages = latest_page_manifest.get("pages", [])
                if page_index >= len(pages):
                    raise HTTPException(409, "Chapter page list changed while rendering")
                page = pages[page_index]
                if page.get("skipped"):
                    g_skipped += 1
                    continue
                if _current_rendered_path(
                    chapter_id,
                    page_index,
                    latest_page_manifest,
                ) is not None:
                    g_reused += 1
                    continue
                request = _render_request_from_page(chapter_id, page_index, page)
            result = render_page(request)
            g_rendered += 1
            skipped_ids = [str(oid) for oid in (result.get("skipped_objects") or [])]
            if skipped_ids:
                # I-R3: record blockers; never restore source pixels.
                blockers = _record_fit_blockers(
                    chapter_id, page_index, skipped_ids,
                    result.get("layout_issue_types"),
                )
                g_failures.extend(blockers)
                for blocker in blockers:
                    g_reviews.append({
                        "page": blocker["page"], "id": blocker["id"],
                        "reason": (
                            f"Bản dịch không vừa vùng chữ ({blocker['reason']}); "
                            "đã ghi blocker kết xuất, không giữ ảnh gốc"
                        ),
                    })
        return g_rendered, g_reused, g_skipped, g_failures, g_reviews

    rendered = 0
    reused = 0
    skipped = 0
    restore_failures: list[dict] = []
    review_list: list[dict] = []
    max_workers = _render_group_workers(profile.use_global_seam, groups)
    if max_workers <= 1:
        group_results = [_render_group(g) for g in groups]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            group_results = list(pool.map(_render_group, groups))
    for g_ren, g_reu, g_sk, g_fail, g_rev in group_results:
        rendered += g_ren
        reused += g_reu
        skipped += g_sk
        restore_failures.extend(g_fail)
        review_list.extend(g_rev)

    latest = load_manifest_raw(chapter_id)
    layout_reviews = layout_conflict_reviews(latest)
    review_list.extend(layout_reviews)
    preflight = _preflight_copy(latest, require_final_approval=False)
    from app.manifest_utils import finish_blockers as _finish_blockers

    gate_blockers = _finish_blockers(latest)
    result = urlify_manifest(latest)
    result["chapter_render"] = {
        "rendered": rendered,
        "reused": reused,
        "skipped": skipped,
        "total": len(latest.get("pages", [])),
        # I-R3: fit failures are blockers now; nothing is restored.
        "restored_regions": 0,
        "restore_failures": [],
        "fit_blockers": restore_failures,
        # I-J1: stale pages / fit blockers that forbid a clean finish.
        "finish_blockers": gate_blockers,
        "finish_blocked": bool(gate_blockers),
        "review_list": review_list,
        "layout_conflicts": len(layout_reviews),
        "download_url": f"/api/export/{chapter_id}.zip" + ("?force=true" if force else ""),
        "editorial_preflight": preflight,
    }
    return result


@router.get(
    "/export/{chapter_id}.zip",
    responses={409: {"description": "At least one rendered page is stale or unavailable"}},
)
def export_chapter(chapter_id: str, force: bool = False, format: str = "png", quality: int = 90, width: int = 0,
                   split: int = 0, prefix: str = "page_", archive: str = "zip"):
    validate_chapter_id(chapter_id)
    try:
        options = ExportOptions.parse(format, quality, width, split, prefix, archive)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    final_archive = write_chapter_archive(chapter_id, force, options)
    return FileResponse(
        final_archive,
        filename=f"manga-translator-{chapter_id}.{options.archive}",
        media_type="application/vnd.comicbook+zip" if options.archive == "cbz" else "application/zip",
    )


def _item_export_height(item: dict) -> int:
    core = item.get("core_range")
    if isinstance(core, tuple) and len(core) == 2:
        try:
            span = int(core[1]) - int(core[0])
            if span > 0:
                return span
        except (TypeError, ValueError):
            pass
    try:
        with Image.open(item["path"]) as im:
            return max(1, int(im.height))
    except OSError:
        return 1


def _item_export_width(item: dict) -> int:
    try:
        width = int(item.get("width") or 0)
        if width > 0:
            return width
    except (TypeError, ValueError):
        pass
    try:
        with Image.open(item["path"]) as im:
            return max(0, int(im.width))
    except (KeyError, OSError):
        return 0


def _partition_stitch_items(
    items: list[dict],
    max_height: int = EXPORT_MAX_STRIP_HEIGHT,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> list[list[dict]]:
    """Split contiguous stitch slices into chunks within height/pixel budgets.

    A single slice over budget stays its own chunk; finish_page cuts it.
    Unknown width (0) disables the pixel check for that chunk.
    """
    if len(items) <= 1 or max_height <= 0:
        return [items] if items else []
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    cur_h = 0
    cur_w = 0
    for item in items:
        h = _item_export_height(item)
        w = _item_export_width(item)
        new_h = cur_h + h
        new_w = max(cur_w, w)
        if cur and (new_h > max_height or (max_pixels > 0 and new_w * new_h > max_pixels)):
            chunks.append(cur)
            cur = [item]
            cur_h = h
            cur_w = w
        else:
            cur.append(item)
            cur_h = new_h
            cur_w = new_w
    if cur:
        chunks.append(cur)
    return chunks


def _refresh_stale_export_renders(chapter_id: str) -> None:
    """B11: refresh renderable pages whose render signature is stale before export."""
    stale: list[int] = []
    with get_manifest_lock(chapter_id):
        manifest = load_manifest_raw(chapter_id)
        if manifest.get("intermediates_pruned"):
            return
        _b, _f, _gkeys = _sig_ctx(manifest)
        for page_index, page in enumerate(manifest.get("pages") or []):
            if not isinstance(page, dict) or page.get("skipped") or page.get("process_required"):
                continue
            clean_rel = str(page.get("clean") or "").strip()
            if not clean_rel:
                continue
            if _current_rendered_path(chapter_id, page_index, manifest,
                                      size_bands=_b, precomputed_fonts_rev=_f,
                                      precomputed_group_key=_gkeys.get(page_index)) is not None:
                continue
            try:
                clean_path = validate_managed_path(clean_rel, PROCESSED_DIR / chapter_id)
                if clean_path.is_file():
                    stale.append(page_index)
            except (HTTPException, ValueError, OSError):
                continue
    for page_index in stale:
        try:
            with get_manifest_lock(chapter_id):
                latest = load_manifest_raw(chapter_id)
                pages = latest.get("pages") or []
                if page_index >= len(pages):
                    continue
                page = pages[page_index]
                _b2, _f2, _gkeys2 = _sig_ctx(latest)
                if _current_rendered_path(chapter_id, page_index, latest,
                                          size_bands=_b2, precomputed_fonts_rev=_f2,
                                          precomputed_group_key=_gkeys2.get(page_index)) is not None:
                    continue
                req = _render_request_from_page(chapter_id, page_index, page)
            render_page(req)
        except Exception as exc:
            logger.warning(
                "B11 export auto-rerender failed for chapter {} page {}: {}",
                chapter_id,
                page_index + 1,
                exc,
            )


def write_chapter_archive(chapter_id: str, force: bool = False, options: ExportOptions = ExportOptions()) -> Path:
    out_dir = OUTPUT_DIR / chapter_id
    out_dir.mkdir(parents=True, exist_ok=True)
    final_archive = out_dir / (f"chapter_{chapter_id}.zip" if options.default
                               else f"chapter_{chapter_id}.{options.key}.{options.archive}")
    tmp_archive = out_dir / f"chapter_{chapter_id}.export.{uuid.uuid4().hex[:12]}.tmp"

    _refresh_stale_export_renders(chapter_id)
    manifest_path = PROCESSED_DIR / chapter_id / "manifest.json"
    try:
        st_before = manifest_path.stat()
        manifest_rev_before = (st_before.st_mtime_ns, st_before.st_size)
    except OSError:
        manifest_rev_before = None
    snapshot = _snapshot_export_inputs(chapter_id, force)
    groups: dict[int, list[dict]] = {}
    for item in snapshot:
        path = item["path"]
        validate_image_size(path)
        groups.setdefault(int(item["source_page"]), []).append(item)

    try:
        with zipfile.ZipFile(tmp_archive, "w", compression=zipfile.ZIP_STORED) as archive:
            written = 0
            png_index = 0
            for source_page in sorted(groups):
                items = sorted(
                    groups[source_page],
                    key=lambda item: (int(item["slice_index"]), int(item["page_index"])),
                )
                _validate_stitch_group(source_page, items)
                for chunk in _partition_stitch_items(items):
                    page_tmp = out_dir / (
                        f"page_{png_index + 1:03d}.export.{uuid.uuid4().hex[:12]}.png"
                    )
                    try:
                        try:
                            _stitch_png_to_file(
                                [item["path"] for item in chunk],
                                page_tmp,
                                [item["core_range"] for item in chunk],
                            )
                        except ValueError as exc:
                            # Physical cores are validated against the real image here, after
                            # _validate_stitch_group checked manifest self-consistency; a
                            # mismatch means stale geometry and must surface as a clean 409.
                            raise HTTPException(
                                409,
                                f"Source page {source_page + 1} could not be stitched: {exc}",
                            ) from exc
                        try:
                            with Image.open(page_tmp) as stitched:
                                stitched_w, stitched_h = stitched.size
                                # Default fast-path only while the stitched strip
                                # is inside the height/pixel caps; taller strips
                                # go through finish_page and split (dig-5 P0).
                                if (
                                    options.default
                                    and stitched_h <= EXPORT_MAX_STRIP_HEIGHT
                                    and stitched_w * stitched_h <= MAX_IMAGE_PIXELS
                                ):
                                    files = None
                                else:
                                    files = finish_page(stitched, options)
                        except ExportTooLargeError as exc:
                            raise HTTPException(
                                413,
                                f"Source page {source_page + 1} ({options.fmt}) is too large to export: {exc}",
                            ) from exc
                        except Image.DecompressionBombError as exc:
                            raise HTTPException(
                                413,
                                f"Source page {source_page + 1} ({options.fmt}) exceeds the pixel budget: {exc}",
                            ) from exc
                        except ValueError as exc:
                            raise HTTPException(
                                409,
                                f"Source page {source_page + 1} could not be exported as {options.fmt}: {exc}",
                            ) from exc
                        if files is None:
                            png_index += 1
                            archive.write(page_tmp, arcname=f"page_{png_index:03d}.png")
                        elif options.default:
                            for data in files:
                                png_index += 1
                                archive.writestr(f"page_{png_index:03d}.png", data)
                        else:
                            for data in files:
                                written += 1
                                archive.writestr(f"{options.prefix}{written:03d}.{FORMATS[options.fmt][1]}", data)
                    finally:
                        if page_tmp.exists():
                            try:
                                page_tmp.unlink()
                            except OSError:
                                pass

        with get_manifest_lock(chapter_id):
            manifest_unchanged = False
            if manifest_rev_before is not None:
                try:
                    st_after = manifest_path.stat()
                    if (st_after.st_mtime_ns, st_after.st_size) == manifest_rev_before:
                        manifest_unchanged = all(
                            item["path"].is_file() and _file_revision(item["path"]) == item["revision"]
                            for item in snapshot
                        )
                except OSError:
                    manifest_unchanged = False
            if not manifest_unchanged:
                if not _export_snapshot_is_current(chapter_id, snapshot):
                    raise HTTPException(
                        409,
                        "Chapter changed while export was running. Export again to include the latest edits.",
                    )
                current_manifest = load_manifest_raw(chapter_id)
                _editorial_gate_or_409(current_manifest, require_final_approval=True, force=force)
                conflicts = layout_conflict_reviews(current_manifest)
                if conflicts and not force:
                    raise HTTPException(409, {"code": "render_incomplete", "blocker_count": len(conflicts), "reviews": conflicts[:20]})
            atomic_replace(tmp_archive, final_archive)
    finally:
        if tmp_archive.exists():
            try:
                tmp_archive.unlink()
            except OSError:
                pass
    return final_archive
