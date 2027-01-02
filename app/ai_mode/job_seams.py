from __future__ import annotations

import asyncio

from fastapi import HTTPException

from app.ai_mode.job_compat import _j
from app.ai_mode.job_utils import append_capped, detail
from app.manifest_utils import (
    get_manifest_lock,
    invalidate_page_render,
    load_manifest_raw,
    save_manifest_raw,
)


class AIModeSeamsMixin:
    """Seam mirror synchronization, balloon preparation, and blank settlement for AIModeRunner."""

    async def _create_seam_mirrors(self) -> list[tuple[int, str]]:
        """Create seam mirrors and queue their source-ink repaint.

        The repaint erases duplicated seam ink from the CLEAN image, but
        mirrors are created during translate, before the clean stage
        exists. Calling apply_review_fixes here was guaranteed to fail
        ("Page must be active and processed before review fixes") on
        every fresh chapter and poisoned translate_errors permanently
        (Academy ch1: 10/11 errors). Queue the rects in the manifest
        instead; _apply_pending_seam_repaints runs them at review start,
        after clean. Legacy mirrors (created by the old code, no pending
        marker, repaint never landed) are queued once here too.
        """
        from app.ai_mode.seams import create_seam_mirrors

        def create() -> list[tuple[int, str]]:
            with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
                manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
                created = create_seam_mirrors(manifest)
                changed = bool(created)
                for page in manifest.get("pages") or []:
                    if not isinstance(page, dict) or page.get("skipped"):
                        continue
                    pending = page.setdefault("seam_mirror_repaint_pending", [])
                    for obj in page.get("text_objects") or []:
                        if not isinstance(obj, dict) or not obj.get("seam_owner"):
                            continue
                        if obj.get("seam_repaint_done") or obj.get("seam_repaint_pending"):
                            continue
                        # Queue EVERY overlap source box rect (where duplicated
                        # ink sits), falling back to the mirror region only when
                        # no matching source_box exists.
                        boxes_by_id = {
                            str(b.get("id")): b for b in page.get("boxes") or []
                            if isinstance(b, dict) and b.get("id")
                        }
                        source_boxes = obj.get("source_boxes") or []
                        targets = [
                            boxes_by_id[str(sb)]
                            for sb in source_boxes
                            if str(sb) in boxes_by_id
                        ]
                        if not targets and isinstance(obj.get("region"), dict):
                            targets = [obj["region"]]
                        queued_any = False
                        for region in targets:
                            if not isinstance(region, dict):
                                continue
                            try:
                                rect = [int(region[k]) for k in ("x1", "y1", "x2", "y2")]
                            except (KeyError, TypeError, ValueError):
                                continue
                            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                                continue
                            if rect not in pending:
                                pending.append(rect)
                            queued_any = True
                        if queued_any:
                            obj["seam_repaint_pending"] = True
                            changed = True
                    if not pending:
                        page.pop("seam_mirror_repaint_pending", None)
                if changed:
                    _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)
                return created

        created = await asyncio.to_thread(create)
        if created:
            self.report["seam_mirrors_created"] = self.report.get("seam_mirrors_created", 0) + len(created)
        return created

    async def _apply_pending_seam_repaints(self) -> list[int]:
        """Erase queued seam-mirror ink now that clean images exist.

        Called at review start (clean stage always precedes review).
        Pages still not clean keep their queue silently -- process_
        required already blocks them; a repaint failure on a clean page
        is a real QC error and keeps the queue for the next run.
        """
        def collect() -> dict[int, list[tuple[int, int, int, int]]]:
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            queued: dict[int, list[tuple[int, int, int, int]]] = {}
            for page_index, page in enumerate(manifest.get("pages") or []):
                if not isinstance(page, dict) or page.get("skipped"):
                    continue
                if page.get("process_required") or not page.get("clean"):
                    continue
                rects = []
                for rect in page.get("seam_mirror_repaint_pending") or []:
                    try:
                        rects.append(tuple(int(v) for v in rect[:4]))
                    except (TypeError, ValueError):
                        continue
                if rects:
                    queued[page_index] = rects
            return queued

        queued = await asyncio.to_thread(collect)
        if not queued:
            return []
        applied: list[int] = []
        # Item 27: parallelize independent per-slice seam repaints within a bounded gate.
        sem = asyncio.Semaphore(min(2, max(1, int(getattr(self.settings, "workers", 2) or 2))))

        async def _repaint_one(page_index: int, page_rects: list[tuple[int, int, int, int]]) -> None:
            async with sem:
                try:
                    await asyncio.to_thread(
                        _j("pipeline_fix"), self.job.chapter_id, page_index, page_rects)
                except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                    append_capped(
                        self.report.setdefault("qc_errors", []),
                        f"Lát {page_index + 1}: xóa chữ chờ ghép thất bại: {detail(exc)[:150]}",
                    )
                    return
                applied.append(page_index)

                def clear(page_index=page_index, page_rects=page_rects) -> None:
                    with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
                        manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
                        page = manifest["pages"][page_index]
                        done = {tuple(rect) for rect in page_rects}
                        page["seam_mirror_repaint_pending"] = [
                            rect for rect in page.get("seam_mirror_repaint_pending") or []
                            if tuple(rect) not in done
                        ]
                        if not page["seam_mirror_repaint_pending"]:
                            page.pop("seam_mirror_repaint_pending", None)
                        boxes_by_id = {
                            str(b.get("id")): b for b in page.get("boxes") or []
                            if isinstance(b, dict) and b.get("id")
                        }
                        for obj in page.get("text_objects") or []:
                            if not isinstance(obj, dict) or not obj.get("seam_repaint_pending"):
                                continue
                            candidates = [obj.get("region") or {}]
                            for ref in obj.get("source_boxes") or []:
                                if str(ref) in boxes_by_id:
                                    candidates.append(boxes_by_id[str(ref)])
                            rects = {
                                tuple(int(c.get(k) or 0) for k in ("x1", "y1", "x2", "y2"))
                                for c in candidates
                            }
                            if rects & done:
                                obj.pop("seam_repaint_pending", None)
                                obj["seam_repaint_done"] = True
                        _j("save_manifest_raw", save_manifest_raw)(
                            self.job.chapter_id, manifest, dirty_page_indices=(page_index,)
                        )

                await asyncio.to_thread(clear)

        await asyncio.gather(*(_repaint_one(pi, rects) for pi, rects in sorted(queued.items())))
        applied.sort()
        if applied:
            self.report["seam_repaints_applied"] = (
                self.report.get("seam_repaints_applied", 0) + len(applied))
        return applied

    async def _sync_seams(self) -> list[int]:
        from app.ai_mode.seams import (
            drop_duplicated_leading_text,
            drop_overlapping_letters,
            enforce_overlap_text_invariant,
            sync_seam_mirrors,
        )

        def sync() -> list[int]:
            with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
                manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
                dropped = drop_overlapping_letters(manifest)
                self.report["overlaps_dropped"] = self.report.get("overlaps_dropped", 0) + len(dropped)
                # I-T2: after the legacy overlap drop, enforce the invariant
                # for any-overlap (IoU > 0) / same-bubble exact and
                # long-tail duplicates the share>=0.5 gate let through.
                i_t2_dropped = enforce_overlap_text_invariant(manifest)
                if i_t2_dropped:
                    self.report["i_t2_dropped"] = self.report.get("i_t2_dropped", 0) + len(i_t2_dropped)
                    dropped = dropped + i_t2_dropped
                changed = sorted(set(sync_seam_mirrors(manifest)) | {page_index for page_index, _ in dropped})
                trimmed = drop_duplicated_leading_text(manifest)
                if trimmed:
                    self.report["duplicated_leading_trimmed"] = self.report.get(
                        "duplicated_leading_trimmed", 0
                    ) + len(trimmed)
                changed = sorted(set(changed) | set(trimmed))
                for page_index in changed:
                    invalidate_page_render(manifest, page_index)
                if changed:
                    _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)
                    from app.dependencies import pipeline

                    pipeline._sync_output_dir(self.job.chapter_id, manifest, changed)
                return changed

        changed = await asyncio.to_thread(sync)
        self.report["seam_copies"] = self.report.get("seam_copies", 0) + len(changed)
        return changed

    def _prepare_balloons_and_bounds(self, indices: list[int]) -> None:
        from app.ai_mode.seams import set_letter_bounds
        from app.text_objects import ensure_page_text_objects
        from app.translation.helpers import prepare_page_balloons

        manifest = self._manifest()
        unprepared = [index for index in indices if "balloons" not in manifest["pages"][index]]
        merged = sum(prepare_page_balloons(self.job.chapter_id, index) for index in unprepared)
        with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            for page_index in indices:
                ensure_page_text_objects(manifest["pages"][page_index])
                set_letter_bounds(manifest["pages"][page_index])
            self.report["balloon_objects_merged"] = merged
            _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)

    def _ensure_objects(self, page_index: int) -> None:
        from app.text_objects import ensure_page_text_objects

        with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
            _, changed = ensure_page_text_objects(manifest["pages"][page_index])
            if changed:
                _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)

    def _settle_blanks(self) -> int:
        from app.editorial_gate import UNTRANSLATED_DISPOSITION
        from app.region_policy import (
            object_non_story_credit_text,
            text_object_in_preserve_region,
        )

        chapter_id = self.job.chapter_id
        settled = 0
        with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
            manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
            for page in manifest.get("pages") or []:
                if not isinstance(page, dict) or page.get("skipped"):
                    continue
                for obj in page.get("text_objects") or []:
                    if (
                        not isinstance(obj, dict)
                        or obj.get("source_missing")
                        or obj.get("joined_into")
                        or obj.get("overlap_dropped")
                        or obj.get("editorial_reviewed")
                        or obj.get("seam_owner")
                        or str(obj.get("translation") or "").strip()
                        or text_object_in_preserve_region(page, obj)
                    ):
                        continue
                    # Non-story blanks settle as non_story, not as
                    # untranslated dialogue (Academy ch1: watermark and
                    # staff credits stamped untranslated here became 17
                    # fake editorial blockers). A plain fragment is NOT
                    # settled here: misclassified dialogue fragments must
                    # stay visible to I-T3.
                    if object_non_story_credit_text(obj):
                        obj["editorial_disposition"] = "non_story"
                        obj["editorial_reviewed"] = True
                        settled += 1
                        continue
                    obj["editorial_disposition"] = UNTRANSLATED_DISPOSITION
                    obj["needs_review"] = True
                    settled += 1
            if settled:
                _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest)
        return settled
