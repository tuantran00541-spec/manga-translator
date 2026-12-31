import copy
import shutil
import threading
import time
from dataclasses import replace
from contextlib import ExitStack
from pathlib import Path
from typing import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from fastapi import HTTPException
from app.downloader.registry import download_chapter as fetch_chapter_images
from app.pipelines import (
    COMIC_FORMAT_AUTO,
    COMIC_FORMAT_MANGA,
    COMIC_FORMAT_MANHWA,
    DetectorProfile,
    MangaTextDetector,
    detect_comic_format_from_images,
    ingest_manga_pages,
    normalize_comic_format,
    resolve_manga_model_path,
    resolve_pipeline_profile,
)
from app.pipelines.manhwa import (
    collect_shared_seam_detections,
    ingest_webtoon_pages,
    map_seam_detection_to_page,
)
from app.detector.boxes import BubbleBox
from app.detector.bubble_mask import shift_bubble_mask
from app.detector.kiuyha_detector import KiuyhaTextDetector
from app.inpaint.lama_inpainter import Inpainter
from app.inpaint.mask_geometry import geometry_dict, remap_local_mask_page_space
from app.image_io import encode_mask as _encode_mask, read_image
from app.page_processing import PageProcessingMixin
from app.pipeline_editing import PipelineEditingMixin
from app.config import KIUYHA_TEXT_MODEL, RAW_DIR, PROCESSED_DIR
from app.logging_config import logger
from app.mask_store import decode_mask_value
from app.parameters import MANGA_MAX_PAGE_WIDTH, PIPELINE_DEFAULT_WORKERS
from app.manifest_utils import (
    assign_stable_detector_box_ids,
    atomic_replace,
    bump_page_revision,
    capture_processing_state,
    get_manifest_lock,
    get_page_lock,
    invalidate_page_render,
    is_processing_state_current,
    load_manifest_raw,
    PageArtifactTransaction,
    save_manifest_raw,
)
from app.security import (
    MAX_UPLOAD_FILE_BYTES,
    MAX_UPLOAD_FILES,
    MAX_UPLOAD_TOTAL_BYTES,
    validate_managed_path,
    validate_upload_image,
)


class StaleProcessingStateError(RuntimeError):
    pass


class ChapterPipeline(PageProcessingMixin, PipelineEditingMixin):
    def __init__(self):
        self._detector = None
        self._detectors: dict[str, KiuyhaTextDetector] = {}
        self._inpainter = None
        self._detector_init_lock = threading.Lock()
        self._inpainter_init_lock = threading.Lock()

    @property
    def detector(self):
        if self._detector is None:
            with self._detector_init_lock:
                if self._detector is None:
                    self._detector = KiuyhaTextDetector(KIUYHA_TEXT_MODEL)
        return self._detector

    def detector_for_profile(self, profile: DetectorProfile | None = None):
        """Return an isolated detector instance for the requested format profile.

        Manhwa keeps using ``self.detector`` / ``self._detector`` directly so
        existing callers and monkeypatched tests behave identically.
        """
        if profile is None or profile.key == COMIC_FORMAT_MANHWA:
            return self.detector
        if profile.key == COMIC_FORMAT_MANGA:
            model_path = resolve_manga_model_path(profile.model_path)
            cache_key = f"{profile.key}:{model_path}"
            detectors = self.__dict__.setdefault("_detectors", {})
            cached = detectors.get(cache_key)
            if cached is None:
                with self._detector_init_lock:
                    cached = detectors.get(cache_key)
                    if cached is None:
                        kwargs = {}
                        if profile.conf_threshold is not None:
                            kwargs["conf_threshold"] = profile.conf_threshold
                        cached = MangaTextDetector(model_path, **kwargs)
                        detectors[cache_key] = cached
            return cached
        model_path = profile.model_path or KIUYHA_TEXT_MODEL
        cache_key = f"{profile.key}:{model_path}"
        detectors = self.__dict__.setdefault("_detectors", {})
        cached = detectors.get(cache_key)
        if cached is None:
            with self._detector_init_lock:
                cached = detectors.get(cache_key)
                if cached is None:
                    kwargs = {"profile": profile}
                    if profile.conf_threshold is not None:
                        kwargs["conf_threshold"] = profile.conf_threshold
                    cached = KiuyhaTextDetector(model_path, **kwargs)
                    detectors[cache_key] = cached
        return cached

    @property
    def inpainter(self):
        if self._inpainter is None:
            with self._inpainter_init_lock:
                if self._inpainter is None:
                    self._inpainter = Inpainter()
        return self._inpainter

    @staticmethod
    def _apply_box_geometry(box: dict, new_geometry: dict[str, int]) -> None:
        source_geometry = geometry_dict(box)
        source_mask = decode_mask_value(box.get("mask"))
        source_letters = decode_mask_value(box.get("letters_mask"))
        detector_origin = box.get("origin") == "detector" and not box.get("manual")

        if detector_origin:
            if not box.get("geometry_overridden"):
                box["detector_anchor"] = copy.deepcopy(source_geometry)
            box["geometry_overridden"] = True

        remapped = (
            remap_local_mask_page_space(source_mask, source_geometry, new_geometry)
            if source_mask is not None
            else None
        )

        box.update(new_geometry)
        if source_geometry != new_geometry:
            box.pop("bubble_mask", None)
        if source_letters is not None:
            letters = remap_local_mask_page_space(source_letters, source_geometry, new_geometry)
            box["letters_mask"] = _encode_mask(letters) if letters is not None and np.any(letters) else None
        if remapped is None or not np.any(remapped > 127):
            box["mask"] = None
        else:
            box["mask"] = _encode_mask(remapped)

    def download_chapter(
        self,
        chapter_url: str,
        chapter_id: str,
        workers: int = PIPELINE_DEFAULT_WORKERS,
        comic_format: str | None = None,
        *,
        format_classifier: Callable[[list[Path]], str | None] | None = None,
    ) -> dict:
        raw_dir = RAW_DIR / chapter_id
        raw_paths = fetch_chapter_images(chapter_url, raw_dir, comic_format=comic_format)
        logger.info(f"Chapter {chapter_id}: downloaded {len(raw_paths)} raw images")
        build_kwargs: dict = {
            "source_url": chapter_url,
            "workers": workers,
            "comic_format": comic_format,
        }
        if format_classifier is not None:
            build_kwargs["format_classifier"] = format_classifier
        manifest = self._build_chapter_from_raw_paths(chapter_id, raw_paths, **build_kwargs)
        # The manifest now exists; the partial-download state has served
        # its purpose. It is removed only here, after a successful build,
        # so an ingest failure keeps raw pages resumable (4A).
        (raw_dir / "download_state.json").unlink(missing_ok=True)
        return manifest

    def resume_download_chapter(
        self,
        chapter_id: str,
        workers: int = PIPELINE_DEFAULT_WORKERS,
        comic_format: str | None = None,
        *,
        format_classifier: Callable[[list[Path]], str | None] | None = None,
    ) -> dict:
        """Finish a partial download, fetching only missing URLs (4A)."""
        import json as _json

        from app.downloader.registry import resume_download_chapter as resume_fetch

        raw_dir = RAW_DIR / chapter_id
        state_path = raw_dir / "download_state.json"
        try:
            state = _json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Chapter {chapter_id}: no resumable download state"
            ) from exc
        if not isinstance(state, dict) or not state.get("image_urls"):
            raise ValueError(f"Chapter {chapter_id}: no resumable download state")
        raw_paths = resume_fetch(raw_dir)
        logger.info(
            f"Chapter {chapter_id}: resumed download complete ({len(raw_paths)} raw images)"
        )
        build_kwargs: dict = {
            "source_url": str(state.get("source_url") or "") or None,
            "workers": workers,
            "comic_format": comic_format or state.get("comic_format"),
        }
        if format_classifier is not None:
            build_kwargs["format_classifier"] = format_classifier
        manifest = self._build_chapter_from_raw_paths(chapter_id, raw_paths, **build_kwargs)
        state_path.unlink(missing_ok=True)
        return manifest

    def create_chapter_from_uploads(
        self,
        chapter_id: str,
        uploads: list[tuple[str, "bytes | Path"]],
        workers: int = PIPELINE_DEFAULT_WORKERS,
        comic_format: str | None = None,
    ) -> dict:
        import io
        import re
        import zipfile

        def natural_sort_key(s: str):
            return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)]

        raw_dir = RAW_DIR / chapter_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        ext_map = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}
        raw_paths: list[Path] = []
        taken = 0
        total_bytes = 0

        def keep(filename: str, data: bytes, from_zip: bool) -> None:
            nonlocal taken, total_bytes
            try:
                fmt = validate_upload_image(data, filename)
            except HTTPException as exc:
                if not from_zip:
                    raise
                logger.warning("Skip {} in the archive: {}", filename, exc.detail)
                return
            # Quota counts accepted images only: rejected archive
            # entries must not consume the file/byte limits and starve
            # valid images later in the archive.
            taken += 1
            total_bytes += len(data)
            out_path = raw_dir / f"{len(raw_paths):03d}{ext_map.get(fmt, '.png')}"
            out_path.write_bytes(data)
            raw_paths.append(out_path)

        for filename, payload in uploads:
            if taken >= MAX_UPLOAD_FILES or total_bytes >= MAX_UPLOAD_TOTAL_BYTES:
                if total_bytes >= MAX_UPLOAD_TOTAL_BYTES:
                    logger.warning(f"Vượt quá giới hạn tổng dung lượng {MAX_UPLOAD_TOTAL_BYTES // (1024*1024)}MB")
                else:
                    logger.warning(f"Vượt quá giới hạn {MAX_UPLOAD_FILES} files")
                break
            # Payloads may be on-disk temp files (streamed uploads):
            # only one file's bytes are held in RAM at a time, and
            # archives are opened in place instead of via BytesIO.
            payload_path = payload if isinstance(payload, Path) else None
            payload_size = payload_path.stat().st_size if payload_path is not None else len(payload)
            is_zip = filename.lower().endswith((".zip", ".cbz")) or zipfile.is_zipfile(
                payload_path if payload_path is not None else io.BytesIO(payload))
            if not is_zip:
                if total_bytes + payload_size > MAX_UPLOAD_TOTAL_BYTES:
                    logger.warning(f"Skip {filename}: tổng dung lượng vượt {MAX_UPLOAD_TOTAL_BYTES // (1024*1024)}MB")
                    break
                data = payload_path.read_bytes() if payload_path is not None else payload
                keep(filename, data, False)
                continue
            try:
                zip_source = payload_path if payload_path is not None else io.BytesIO(payload)
                with zipfile.ZipFile(zip_source) as z:
                    for name in sorted(z.namelist(), key=natural_sort_key):
                        if taken >= MAX_UPLOAD_FILES:
                            logger.warning(f"Đã đạt giới hạn {MAX_UPLOAD_FILES} ảnh từ ZIP")
                            break
                        if total_bytes >= MAX_UPLOAD_TOTAL_BYTES:
                            logger.warning(f"Đã đạt giới hạn tổng dung lượng {MAX_UPLOAD_TOTAL_BYTES // (1024*1024)}MB từ ZIP")
                            break
                        clean_name = Path(name.replace("\\", "/")).name
                        if name.startswith("__MACOSX/") or not clean_name or clean_name.startswith("."):
                            continue
                        if not clean_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                            continue
                        info = z.getinfo(name)
                        if info.file_size > MAX_UPLOAD_FILE_BYTES:
                            logger.warning(
                                f"Skip {name}: giải nén vượt {MAX_UPLOAD_FILE_BYTES // (1024*1024)}MB"
                            )
                            continue
                        remaining_total = MAX_UPLOAD_TOTAL_BYTES - total_bytes
                        if info.file_size > remaining_total:
                            logger.warning(
                                f"Skip {name}: tổng dung lượng vượt {MAX_UPLOAD_TOTAL_BYTES // (1024*1024)}MB"
                            )
                            break
                        entry_limit = min(MAX_UPLOAD_FILE_BYTES, remaining_total)
                        chunks = []
                        read_size = 0
                        oversized = False
                        with z.open(info, "r") as zf_handle:
                            while True:
                                chunk = zf_handle.read(65536)
                                if not chunk:
                                    break
                                read_size += len(chunk)
                                if read_size > entry_limit:
                                    oversized = True
                                    break
                                chunks.append(chunk)
                        if oversized:
                            logger.warning(f"Skip {name}: dữ liệu giải nén thực tế vượt giới hạn cho phép")
                            continue
                        img_bytes = b"".join(chunks)
                        if img_bytes:
                            keep(clean_name, img_bytes, True)
            except Exception as e:
                logger.warning(f"Failed to extract zip file {filename}: {e}")

        if not taken:
            raise ValueError("Không tìm thấy file ảnh hợp lệ nào trong dữ liệu tải lên")
        if not raw_paths:
            raise ValueError("Không có ảnh hợp lệ nào trong dữ liệu tải lên")

        logger.info(f"Chapter {chapter_id}: saved {len(raw_paths)} uploaded images")
        return self._build_chapter_from_raw_paths(
            chapter_id,
            raw_paths,
            source_url=None,
            workers=workers,
            comic_format=comic_format,
        )

    def _build_chapter_from_raw_paths(
        self,
        chapter_id: str,
        raw_paths: list[Path],
        source_url: str | None,
        workers: int = PIPELINE_DEFAULT_WORKERS,
        comic_format: str | None = None,
        *,
        format_classifier: Callable[[list[Path]], str | None] | None = None,
    ) -> dict:
        sliced_dir = RAW_DIR / chapter_id / "sliced"
        processed_dir = PROCESSED_DIR / chapter_id
        sliced_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        requested_format = normalize_comic_format(comic_format)
        if requested_format != COMIC_FORMAT_AUTO:
            resolved_format = requested_format
            format_source = "user"
        else:
            vision_verdict: str | None = None
            if format_classifier is not None:
                try:
                    raw_verdict = format_classifier(raw_paths)
                except Exception as exc:
                    logger.warning("Auto comic_format classifier raised ({}); falling back to heuristic", exc)
                    raw_verdict = None
                if raw_verdict in (COMIC_FORMAT_MANHWA, COMIC_FORMAT_MANGA):
                    vision_verdict = raw_verdict
            if vision_verdict is not None:
                resolved_format = vision_verdict
                format_source = "vision_auto"
            else:
                resolved_format = detect_comic_format_from_images(raw_paths)
                format_source = "heuristic_fallback"
        profile = resolve_pipeline_profile(resolved_format)

        if profile.slice_mode == "page":
            pages = ingest_manga_pages(
                raw_paths,
                sliced_dir,
                max_page_width=profile.detector.max_detect_width or MANGA_MAX_PAGE_WIDTH,
            )
        else:
            model_for_slicer = profile.detector.model_path or KIUYHA_TEXT_MODEL
            text_detector = None
            if model_for_slicer.is_file():
                try:
                    text_detector = self.detector_for_profile(profile.detector)
                except (OSError, RuntimeError, ValueError) as exc:
                    logger.warning("Kiuyha slicer guard unavailable: {}", exc)
            pages = ingest_webtoon_pages(
                raw_paths,
                sliced_dir,
                text_detector=text_detector,
            )

        manifest = {
            "chapter_id": chapter_id,
            "source_url": source_url,
            "comic_format": resolved_format,
            "requested_comic_format": requested_format,
            "comic_format_source": format_source,
            "pages": pages,
            "workflow": {"stage": "preview", "page_index": 0},
        }
        with get_manifest_lock(chapter_id):
            save_manifest_raw(chapter_id, manifest)
        return manifest

    @staticmethod
    def _map_seam_detection_to_page(
        box: BubbleBox,
        *,
        seam_source_y1: int,
        page_source_y1: int,
        page_height: int,
    ) -> BubbleBox | None:
        return map_seam_detection_to_page(
            box,
            seam_source_y1=seam_source_y1,
            page_source_y1=page_source_y1,
            page_height=page_height,
        )

    @staticmethod
    def _shift_detection_y(box: BubbleBox, offset_y: int) -> BubbleBox:
        core = getattr(box, "core", None)
        if core is not None:
            core = (core[0], core[1] + offset_y, core[2], core[3] + offset_y)
        obb = getattr(box, "obb", None)
        shifted_obb = (
            [[int(pt[0]), int(pt[1]) + offset_y] for pt in obb]
            if isinstance(obb, (list, tuple)) and len(obb) == 4
            else obb
        )
        return replace(box, y1=box.y1 + offset_y, y2=box.y2 + offset_y, core=core,
                       obb=shifted_obb,
                       bubble_mask=shift_bubble_mask(getattr(box, "bubble_mask", None), 0, offset_y))

    def _shared_seam_detections(
        self,
        chapter_id: str,
        work_items: list[tuple],
        *,
        max_workers: int = 1,
        detector: KiuyhaTextDetector | None = None,
    ) -> tuple[dict[int, list[BubbleBox]], set[int], dict[str, float | int]]:
        return collect_shared_seam_detections(
            detector if detector is not None else self.detector,
            chapter_id,
            work_items,
            max_workers=max_workers,
        )

    def _commit_processed_page(
        self,
        chapter_id: str,
        processed_dir: Path,
        page_index: int,
        page_data: dict,
        snapshot: dict | None,
    ) -> bool:
        tmp_clean_value = page_data.get("tmp_clean")
        tmp_clean_path = Path(tmp_clean_value) if tmp_clean_value else None
        tmp_auto_clean_value = page_data.get("tmp_auto_clean")
        tmp_auto_clean_path = Path(tmp_auto_clean_value) if tmp_auto_clean_value else None

        try:
            with get_page_lock(chapter_id, page_index), get_manifest_lock(chapter_id):
                manifest = load_manifest_raw(chapter_id)
                pages = manifest.get("pages", [])
                if not (
                    0 <= page_index < len(pages)
                    and is_processing_state_current(
                        manifest, page_index, snapshot, processed_dir
                    )
                ):
                    logger.warning(
                        "Chapter {} page {}: page state changed during processing, discarding stale output",
                        chapter_id,
                        page_index,
                    )
                    return False

                target_page = pages[page_index]
                orig_path = validate_managed_path(target_page["original"], RAW_DIR / chapter_id)
                final_clean_path = processed_dir / f"clean_{orig_path.name}"
                auto_clean_path = self._auto_clean_path(processed_dir, orig_path)
                target_clean_revision = int(target_page.get("clean_revision") or 0) + 1
                with PageArtifactTransaction(
                    processed_dir,
                    page_index,
                    [final_clean_path, auto_clean_path],
                    target_clean_revision,
                ) as artifact_tx:
                    if tmp_clean_path and tmp_clean_path.exists():
                        atomic_replace(tmp_clean_path, final_clean_path)
                        target_page["clean"] = final_clean_path.as_posix()

                    if tmp_auto_clean_path and tmp_auto_clean_path.exists():
                        atomic_replace(tmp_auto_clean_path, auto_clean_path)

                    existing_boxes = target_page.get("boxes", [])
                    detected_boxes = assign_stable_detector_box_ids(
                        page_data["boxes"], existing_boxes
                    )
                    manual_boxes = [b for b in existing_boxes if b.get("manual")]
                    committed_boxes = detected_boxes + manual_boxes
                    target_page["boxes"] = committed_boxes
                    if page_data.get("balloons") or not target_page.get("balloons"):
                        target_page["balloons"] = page_data.get("balloons", [])
                    if page_data.get("preserve_regions") is not None:
                        # Persist ink_mask attached during clean so render/verify
                        # and re-edits never regress to full-rect preserve restores.
                        target_page["preserve_regions"] = list(page_data["preserve_regions"])
                    target_page["detection_state"] = page_data.get(
                        "detection_state", "verified"
                    )
                    target_page["detection_issues"] = list(
                        page_data.get("detection_issues") or []
                    )
                    target_page["unverified_regions"] = list(
                        page_data.get("unverified_regions") or []
                    )
                    target_page["deferred_regions"] = list(
                        page_data.get("deferred_regions") or []
                    )
                    target_page["residue_regions"] = list(
                        page_data.get("residue_regions") or []
                    )
                    target_page["residue_checked"] = bool(
                        page_data.get("residue_checked", False)
                    )
                    target_page["cleanup_verified"] = bool(
                        page_data.get("cleanup_verified", False)
                    )
                    target_page["needs_review"] = bool(page_data.get("needs_review"))
                    target_page["processing_metrics"] = dict(
                        page_data.get("processing_metrics") or {}
                    )
                    target_page["process_required"] = False
                    if page_data.get("detect_fast_done") is False:
                        # A kept box got no glyph mask (seg is None): clear
                        # fast-detect and require reprocess so resume
                        # re-detects/re-segments instead of skipping the
                        # uncleaned box forever (review 3 P2.6).
                        target_page["detect_fast_done"] = False
                        target_page["process_required"] = True
                    # Persist the clean fingerprint so stale-clean detection
                    # (stale_clean_by_fingerprint) can see what produced this
                    # page; it was computed but dropped on commit (4A).
                    target_page["clean_pipeline_fingerprint"] = page_data.get(
                        "clean_pipeline_fingerprint"
                    )
                    bump_page_revision(target_page, "process_revision")
                    clean_revision = bump_page_revision(
                        target_page, "clean_revision"
                    )
                    if clean_revision != target_clean_revision:
                        raise RuntimeError("Page clean revision changed during commit")

                    for mask_field in ("manual_mask", "manual_lama_mask"):
                        if mask_field in page_data:
                            target_page[mask_field] = page_data[mask_field]
                        else:
                            target_page.pop(mask_field, None)

                    invalidate_page_render(manifest, page_index)
                    artifact_tx.mark_manifest_commit(target_page)
                    save_manifest_raw(chapter_id, manifest, dirty_page_indices={page_index})
                    artifact_tx.commit()
                    self._sync_output_dir(chapter_id, manifest, [page_index])
                    return True
        finally:
            self._discard_page_temporaries(page_data)

    def detect_pages(
        self,
        chapter_id: str,
        page_indices: list[int],
        workers: int = PIPELINE_DEFAULT_WORKERS,
        progress_callback: Callable[[int], None] | None = None,
        cancel_check=None,
    ) -> dict:
        """Fast Kiuyha-only detection pass (0 CTD, 0 LaMa) prior to Reader-First Pass 1."""
        unique_indices = list(dict.fromkeys(page_indices))
        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            manifest_pages = manifest.get("pages", [])
            work_items = []
            for idx in unique_indices:
                if 0 <= idx < len(manifest_pages):
                    page = manifest_pages[idx]
                    if page.get("skipped", False):
                        continue
                    stitch_core = copy.deepcopy(page.get("stitch_core"))
                    if isinstance(stitch_core, dict):
                        stitch_core["_source_page"] = int(page.get("source_page", -1))
                    work_items.append(
                        (
                            idx,
                            validate_managed_path(page["original"], RAW_DIR / chapter_id),
                            copy.deepcopy(page.get("boxes", [])),
                            stitch_core,
                        )
                    )

        if not work_items:
            return manifest

        profile = resolve_pipeline_profile(manifest)
        active_detector = self.detector_for_profile(profile.detector)
        max_workers = max(1, min(int(workers or PIPELINE_DEFAULT_WORKERS), 8, len(work_items)))

        if profile.use_shared_seam:
            class _FastSeamDetectorProxy:
                def __init__(self, inner):
                    self._inner = inner

                def detect(self, image):
                    fast = getattr(self._inner, "detect_fast_boxes", None)
                    return fast(image) if callable(fast) else self._inner.detect(image)

                def last_metrics(self):
                    return self._inner.last_metrics()

            seam_work_items = [
                (idx, img_path, [], existing_boxes, stitch_core, None)
                for idx, img_path, existing_boxes, stitch_core in work_items
            ]
            shared_seam_detections, seam_context_unavailable, _ = self._shared_seam_detections(
                chapter_id,
                seam_work_items,
                max_workers=max_workers,
                detector=_FastSeamDetectorProxy(active_detector),
            )
        else:
            shared_seam_detections, seam_context_unavailable = {}, set()

        def _detect_one(item) -> tuple[int, dict]:
            if cancel_check is not None and cancel_check():
                return item[0], {}
            idx, img_path, existing_boxes, stitch_core = item
            return (
                idx,
                self._detect_page_fast(
                    img_path,
                    existing_boxes=existing_boxes,
                    stitch_core=stitch_core,
                    supplemental_detections=shared_seam_detections.get(idx),
                    seam_context_unavailable=idx in seam_context_unavailable,
                    detector=active_detector if active_detector is not self.detector else None,
                ),
            )

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="page-detect") as pool:
            futures = {pool.submit(_detect_one, item): item[0] for item in work_items}
            for future in as_completed(futures):
                idx = futures[future]
                page_idx, data = future.result()
                if cancel_check is not None and cancel_check():
                    continue
                if not data:
                    continue
                with get_page_lock(chapter_id, page_idx), get_manifest_lock(chapter_id):
                    latest = load_manifest_raw(chapter_id)
                    pages = latest.get("pages", [])
                    if 0 <= page_idx < len(pages):
                        target_page = pages[page_idx]
                        target_page["boxes"] = data["boxes"]
                        target_page["detect_fast_done"] = True
                        target_page["detect_pipeline_fingerprint"] = data.get("detect_pipeline_fingerprint")
                        target_page["process_required"] = True
                        save_manifest_raw(chapter_id, latest, dirty_page_indices={page_idx})
                if progress_callback is not None:
                    progress_callback(idx)

        with get_manifest_lock(chapter_id):
            return load_manifest_raw(chapter_id)

    def process_pages(
        self,
        chapter_id: str,
        page_indices: list[int],
        workers: int = PIPELINE_DEFAULT_WORKERS,
        progress_callback: Callable[[int], None] | None = None,
        screen=None,
        cancel_check=None,
        pass15_save_filter=None,
    ) -> dict:
        run_started_at = time.perf_counter()
        processed_dir = PROCESSED_DIR / chapter_id
        unique_indices = list(dict.fromkeys(page_indices))

        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            manifest_pages = manifest.get("pages", [])
            work_items = []
            pre_detected_indices: set[int] = set()
            for idx in unique_indices:
                if 0 <= idx < len(manifest_pages):
                    page = manifest_pages[idx]
                    if page.get("skipped", False):
                        continue
                    state_snapshot = capture_processing_state(
                        manifest, idx, processed_dir
                    )
                    stitch_core = copy.deepcopy(page.get("stitch_core"))
                    if isinstance(stitch_core, dict):
                        stitch_core["_source_page"] = int(
                            page.get("source_page", -1)
                        )
                    if page.get("detect_fast_done"):
                        pre_detected_indices.add(idx)
                    work_items.append(
                        (
                            idx,
                            validate_managed_path(page["original"], RAW_DIR / chapter_id),
                            copy.deepcopy(page.get("preserve_regions", [])),
                            copy.deepcopy(page.get("boxes", [])),
                            stitch_core,
                            state_snapshot,
                        )
                    )

        if not work_items:
            return manifest

        profile = resolve_pipeline_profile(manifest)
        active_detector = self.detector_for_profile(profile.detector)
        _ = active_detector
        _ = self.inpainter

        max_workers = max(
            1,
            min(
                int(workers or PIPELINE_DEFAULT_WORKERS),
                8,
                len(work_items),
            ),
        )
        all_pre_detected = bool(work_items) and all(item[0] in pre_detected_indices for item in work_items)
        if profile.use_shared_seam and not all_pre_detected:
            shared_seam_detections, seam_context_unavailable, shared_seam_metrics = (
                self._shared_seam_detections(
                    chapter_id,
                    work_items,
                    max_workers=max_workers,
                    detector=active_detector,
                )
            )
        else:
            shared_seam_detections, seam_context_unavailable, shared_seam_metrics = (
                {},
                set(),
                {"attempts": 0, "failures": 0, "wall_ms": 0.0, "text_model_ms": 0.0},
            )
        from app.inpaint.api_inpaint import load_inpaint_settings

        api_cfg = load_inpaint_settings()
        chapter_hybrid_batch = bool(
            api_cfg.get("enabled")
            and api_cfg.get("hybrid_auto")
            and len(work_items) > 1
        )
        committed_indices: list[int] = []
        discarded_stale_indices: list[int] = []
        errors: list[tuple[int, Exception]] = []
        pending_ai_pages: list[tuple[int, dict, dict | None]] = []

        def _process_one(item) -> tuple[int, dict, dict | None]:
            if cancel_check is not None and cancel_check():
                return item[0], {}, item[5]
            (
                idx,
                img_path,
                preserve_regions,
                existing_boxes,
                stitch_core,
                snapshot,
            ) = item
            kwargs = {
                "preserve_regions": preserve_regions,
                "existing_boxes": existing_boxes,
                "stitch_core": stitch_core,
                "supplemental_detections": shared_seam_detections.get(idx),
                "seam_context_unavailable": idx in seam_context_unavailable,
                "screen": screen,
                "pre_detected": idx in pre_detected_indices,
            }
            if active_detector is not self.detector:
                kwargs["detector"] = active_detector
            # Always pass the profile: manhwa is no longer "all defaults"
            # (it enables the bubble rim guard), so omitting it silently
            # disabled border protection in production page processing.
            kwargs["pipeline_profile"] = profile
            if chapter_hybrid_batch:
                kwargs["defer_chapter_ai"] = True
            if pass15_save_filter is not None:
                kwargs["pass15_save_filter"] = pass15_save_filter
            return (
                idx,
                self._process_page(
                    img_path,
                    processed_dir,
                    **kwargs,
                ),
                snapshot,
            )

        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="page-process"
        ) as pool:
            futures = {
                pool.submit(_process_one, item): item[0] for item in work_items
            }
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    page_idx, page_data, snapshot = future.result()
                    if cancel_check is not None and cancel_check():
                        self._discard_page_temporaries(page_data)
                        continue
                    if chapter_hybrid_batch and page_data.get("_deferred_ai"):
                        pending_ai_pages.append((page_idx, page_data, snapshot))
                        on_staged = getattr(progress_callback, "on_staged", None)
                        if callable(on_staged):
                            on_staged(idx)
                    elif self._commit_processed_page(
                        chapter_id,
                        processed_dir,
                        page_idx,
                        page_data,
                        snapshot,
                    ):
                        committed_indices.append(page_idx)
                        # Progress means committed work only: a failed or
                        # stale-discarded page must never count as done (4A).
                        if progress_callback is not None:
                            progress_callback(idx)
                    else:
                        discarded_stale_indices.append(page_idx)
                except Exception as exc:
                    logger.opt(exception=True).error(
                        "Chapter {} page {} operation 'process_page' failed: {}",
                        chapter_id,
                        idx,
                        exc,
                    )
                    errors.append((idx, exc))

        if cancel_check is not None and cancel_check():
            for _, data, _ in pending_ai_pages:
                self._discard_page_temporaries(data)
            return load_manifest_raw(chapter_id)
        if pending_ai_pages:
            self._finalize_chapter_ai_batch(
                chapter_id,
                processed_dir,
                pending_ai_pages,
                api_cfg,
                committed_indices,
                discarded_stale_indices,
                errors,
                progress_callback,
                **({"cancel_check": cancel_check} if cancel_check is not None else {}),
            )
        if cancel_check is not None and cancel_check():
            return load_manifest_raw(chapter_id)

        failed_indices = [item[0] for item in errors]
        discarded_stale_indices = sorted(set(discarded_stale_indices))
        if errors:
            processing_outcome = "partial_failed" if committed_indices else "failed"
        elif discarded_stale_indices:
            processing_outcome = "partial_stale" if committed_indices else "stale_only"
        else:
            processing_outcome = "completed"

        with get_manifest_lock(chapter_id):
            manifest = load_manifest_raw(chapter_id)
            if committed_indices:
                manifest["workflow"] = {
                    "stage": "review",
                    "page_index": min(committed_indices),
                }
            inpaint_metric_names = (
                "lama_model_runs",
                "lama_model_ms",
                "session_lock_wait_ms",
                "ort_global_lock_wait_ms",
                "smart_fill_regions",
                "telea_fast_regions",
                "api_inpaint_regions",
            )
            inpaint_totals = {name: 0 for name in inpaint_metric_names}
            for page_index in committed_indices:
                if not 0 <= page_index < len(manifest.get("pages", [])):
                    continue
                page_metrics = manifest["pages"][page_index].get(
                    "processing_metrics", {}
                )
                for section in ("auto_inpaint", "manual_inpaint"):
                    section_metrics = page_metrics.get(section, {})
                    if not isinstance(section_metrics, dict):
                        continue
                    for name in inpaint_metric_names:
                        inpaint_totals[name] += int(section_metrics.get(name, 0) or 0)
            inpainter = self.inpainter
            session_loaded = bool(getattr(inpainter, "session_loaded", False))
            selected_dynamic = bool(
                getattr(inpainter, "dynamic_lama", False)
                if session_loaded
                else getattr(inpainter, "_prefer_dynamic", False)
            )
            serialized_inference = bool(
                getattr(inpainter, "serialized_inference", not selected_dynamic)
            )
            manifest["last_processing_run"] = {
                "requested_page_indices": [item[0] for item in work_items],
                "committed_page_indices": sorted(committed_indices),
                "failed_page_indices": failed_indices,
                "failed_pages": [
                    {
                        "page_index": page_index,
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:200],
                    }
                    for page_index, exc in errors
                ],
                "discarded_stale_page_indices": discarded_stale_indices,
                "discarded_stale_pages": [
                    {"page_index": page_index, "reason": "processing_state_changed"}
                    for page_index in discarded_stale_indices
                ],
                "outcome": processing_outcome,
                "workers": max_workers,
                "wall_ms": round((time.perf_counter() - run_started_at) * 1000.0, 3),
                "shared_seam": {
                    name: round(float(value), 3)
                    if name.endswith("_ms")
                    else int(value)
                    for name, value in shared_seam_metrics.items()
                },
                "inpaint": {
                    "model": Path(getattr(inpainter, "lama_model_path", "")).name
                    or None,
                    "dynamic": selected_dynamic,
                    "serialized_inference": serialized_inference,
                    "serialization_scope": (
                        "global" if serialized_inference else None
                    ),
                    **inpaint_totals,
                },
            }
            final_save_exc: Exception | None = None
            try:
                save_manifest_raw(chapter_id, manifest)
            except Exception as exc:
                # Per-page commits are already durable; a failed final
                # save (e.g. Errno 122 on the manifest temp file) must not
                # discard them. Record it as a stage-level partial error
                # on the returned manifest instead (4A).
                final_save_exc = exc
                logger.opt(exception=True).error(
                    "Chapter {} final manifest save after processing failed: {}",
                    chapter_id,
                    exc,
                )
                manifest["last_processing_run"]["final_save_error"] = {
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:200],
                }

        if final_save_exc is not None and not committed_indices and not errors:
            raise final_save_exc

        if errors:
            first_exc = errors[0][1]
            if not committed_indices:
                raise RuntimeError(
                    f"Chapter {chapter_id}: All requested pages failed to process. "
                    f"First error (page {failed_indices[0]}): {first_exc}"
                ) from first_exc
            # Partial outcome: committed pages stay committed and the
            # failed pages stay process_required for a later resume;
            # callers read last_processing_run.failed_pages (4A).
            logger.warning(
                "Chapter {}: {} page(s) failed to process (indices: {}); "
                "{} committed page(s) kept. First error: {}",
                chapter_id,
                len(errors),
                failed_indices,
                len(committed_indices),
                first_exc,
            )

        if discarded_stale_indices and not committed_indices:
            raise StaleProcessingStateError(
                f"Chapter {chapter_id}: all requested processing output became stale "
                f"before commit (indices: {discarded_stale_indices})"
            )

        return manifest

    def _finalize_chapter_ai_batch(
        self,
        chapter_id: str,
        processed_dir: Path,
        pending_ai_pages: list[tuple[int, dict, dict | None]],
        api_cfg: dict,
        committed_indices: list[int],
        discarded_stale_indices: list[int],
        errors: list[tuple[int, Exception]],
        progress_callback: Callable[[int], None] | None,
        cancel_check=None,
    ) -> None:
        from app.inpaint.api_inpaint import composite_api_region, inpaint_regions_via_api, is_unedited_ai_echo

        # Pool complex clusters across EVERY pending page in the chapter and prioritize highest complexity.
        global_entries: list[dict] = []
        for slot_idx, (page_idx, page_data, _snapshot) in enumerate(pending_ai_pages):
            for item_idx, item in enumerate(page_data.get("_deferred_ai") or []):
                global_entries.append({
                    "slot_idx": slot_idx,
                    "page_idx": page_idx,
                    "item_idx": item_idx,
                    "score": float(item.get("score") or 0.0),
                    "item": item,
                })

        global_entries.sort(key=lambda e: e["score"], reverse=True)
        pack_atlas = bool(api_cfg.get("pack_atlas", True))
        max_calls = max(1, int(api_cfg.get("max_api_calls_per_chapter", 3)))

        api_outputs: list[np.ndarray | None] | None = None
        if global_entries and not (cancel_check is not None and cancel_check()):
            try:
                regions_payload = [
                    {"crop": e["item"]["crop"], "mask": e["item"]["local_mask"]}
                    for e in global_entries
                ]
                api_outputs = inpaint_regions_via_api(
                    regions_payload,
                    provider_id=api_cfg.get("provider_id") or None,
                    model=api_cfg.get("model") or None,
                    quality=api_cfg.get("quality") or None,
                    pack_atlas=pack_atlas,
                    max_calls=max_calls,
                )
            except Exception as exc:
                logger.warning(
                    "Chapter {} cross-page Hybrid AI batch failed; falling back to local LaMa: {}",
                    chapter_id,
                    exc,
                )
                api_outputs = None

        resolved_by_key: dict[tuple[int, int], np.ndarray | None] = {}
        for g_idx, entry in enumerate(global_entries):
            ai_crop = api_outputs[g_idx] if api_outputs is not None and g_idx < len(api_outputs) else None
            resolved_by_key[(entry["slot_idx"], entry["item_idx"])] = ai_crop

        for slot_idx, (page_idx, page_data, snapshot) in enumerate(pending_ai_pages):
            if cancel_check is not None and cancel_check():
                self._discard_page_temporaries(page_data)
                continue
            deferred_items = page_data.pop("_deferred_ai", None) or []
            img_path_str = page_data.pop("_img_path", None)
            preserve_regions = page_data.pop("_preserve_regions", None) or []
            try:
                tmp_clean_val = page_data.get("tmp_clean")
                if not tmp_clean_val:
                    raise RuntimeError("Missing temporary clean image for deferred AI page")
                tmp_clean_path = Path(tmp_clean_val)
                clean_image = read_image(tmp_clean_path)

                api_applied = 0
                for item_idx, item in enumerate(deferred_items):
                    ai_crop = resolved_by_key.get((slot_idx, item_idx))
                    if ai_crop is not None and is_unedited_ai_echo(item.get("crop"), ai_crop, item["local_mask"]):
                        logger.warning(
                            "Chapter {} page {} rejecting AI inpaint crop at {}: near-identical unedited source",
                            chapter_id,
                            page_idx,
                            item["crop_box"],
                        )
                        ai_crop = None
                    if ai_crop is not None:
                        x1,y1,x2,y2 = item["crop_box"]
                        previous = clean_image[y1:y2,x1:x2].copy()
                        clean_image = composite_api_region(
                            clean_image,
                            ai_crop,
                            item["local_mask"],
                            item["crop_box"],
                            feather=True,
                        )
                        if not np.array_equal(clean_image[y1:y2,x1:x2], previous):
                            api_applied += 1
                            continue
                    if not item.get("already_local"):
                        fb_kw = dict(item.get("fallback_kwargs") or {})
                        clean_image = self.inpainter._smart_paint_region(
                            clean_image,
                            item["local_mask"],
                            item["crop_box"],
                            hole=item.get("hole"),
                            **fb_kw,
                        )
                logger.info(
                    "Chapter {} page {} Hybrid AI batch: {} candidates -> {} applied, {} fallback",
                    chapter_id,
                    page_idx,
                    len(deferred_items),
                    api_applied,
                    len(deferred_items) - api_applied,
                )

                if not img_path_str:
                    raise RuntimeError("Missing original image path for deferred AI page")
                img_path = Path(img_path_str)
                self._write_page_cleanup(
                    page_data, None, clean_image, img_path, processed_dir, preserve_regions,
                )

                auto_metrics = page_data.setdefault("processing_metrics", {}).setdefault("auto_inpaint", {})
                auto_metrics["api_inpaint_regions"] = int(auto_metrics.get("api_inpaint_regions", 0)) + api_applied

                if cancel_check is not None and cancel_check():
                    continue
                if self._commit_processed_page(
                    chapter_id,
                    processed_dir,
                    page_idx,
                    page_data,
                    snapshot,
                ):
                    committed_indices.append(page_idx)
                    if progress_callback is not None:
                        progress_callback(page_idx)
                else:
                    discarded_stale_indices.append(page_idx)
            except Exception as exc:
                logger.opt(exception=True).error(
                    "Chapter {} page {} operation 'finalize_chapter_ai_batch' failed: {}",
                    chapter_id,
                    page_idx,
                    exc,
                )
                errors.append((page_idx, exc))
            finally:
                self._discard_page_temporaries(page_data)

    def mark_skipped(self, chapter_id: str, page_indices: list[int], skipped: bool) -> dict:
        indices = sorted({int(idx) for idx in page_indices if int(idx) >= 0})
        with ExitStack() as stack:
            for idx in indices:
                stack.enter_context(get_page_lock(chapter_id, idx))
            stack.enter_context(get_manifest_lock(chapter_id))
            manifest = load_manifest_raw(chapter_id)
            for idx in indices:
                if 0 <= idx < len(manifest["pages"]):
                    page = manifest["pages"][idx]
                    changed = bool(page.get("skipped", False)) != bool(skipped)
                    page["skipped"] = skipped
                    if skipped:
                        if page.get("clean") is not None or page.get("boxes"):
                            changed = True
                        page["clean"] = None
                        page["boxes"] = []
                        page.pop("balloons", None)
                        page["process_required"] = False
                    elif changed:
                        page["process_required"] = True
                    if changed:
                        bump_page_revision(page, "clean_revision")
                    invalidate_page_render(manifest, idx)
            save_manifest_raw(chapter_id, manifest)
            self._sync_output_dir(chapter_id, manifest, indices)
        return manifest

    @staticmethod
    def _sync_output_dir(chapter_id: str, manifest: dict, page_indices: list[int] | None = None) -> None:
        from app.config import OUTPUT_DIR
        from app.routers.image import _fallback_page_path

        out_dir = OUTPUT_DIR / chapter_id
        out_dir.mkdir(parents=True, exist_ok=True)

        indices = page_indices if page_indices is not None else range(len(manifest["pages"]))

        for i in indices:
            if i < 0 or i >= len(manifest["pages"]):
                continue
            page = manifest["pages"][i]
            if page.get("rendered"):
                continue

            target_path = out_dir / f"page_{i:03d}.png"
            if page.get("skipped"):
                try:
                    source = _fallback_page_path(chapter_id, page)
                except Exception as exc:
                    logger.warning("Could not resolve fallback image for skipped page {}: {}", i, exc)
                    source = None
                if source is not None and source.exists():
                    try:
                        shutil.copyfile(source, target_path)
                    except OSError as exc:
                        logger.warning("Could not write fallback output {}: {}", target_path, exc)
                else:
                    try:
                        if target_path.exists():
                            target_path.unlink()
                    except OSError as exc:
                        logger.warning("Could not remove stale output {}: {}", target_path, exc)
                continue

            try:
                if target_path.exists():
                    target_path.unlink()
            except OSError as exc:
                logger.warning("Could not remove stale output {}: {}", target_path, exc)
