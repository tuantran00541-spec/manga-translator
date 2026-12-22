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
        from app.ai_mode.seams import create_seam_mirrors

        def create() -> tuple[list[tuple[int, str]], dict[int, list[tuple[int, int, int, int]]]]:
            with _j("get_manifest_lock", get_manifest_lock)(self.job.chapter_id):
                manifest = _j("load_manifest_raw", load_manifest_raw)(self.job.chapter_id)
                created = create_seam_mirrors(manifest)
                rects: dict[int, list[tuple[int, int, int, int]]] = {}
                for page_index, obj_id in created:
                    obj = next(
                        (
                            o for o in manifest["pages"][page_index].get("text_objects") or []
                            if isinstance(o, dict) and str(o.get("id")) == obj_id
                        ),
                        None,
                    )
                    if obj is None or not isinstance(obj.get("region"), dict):
                        continue
                    region = obj["region"]
                    rects.setdefault(page_index, []).append(
                        (int(region["x1"]), int(region["y1"]), int(region["x2"]), int(region["y2"]))
                    )
                if created:
                    _j("save_manifest_raw", save_manifest_raw)(self.job.chapter_id, manifest)
                return created, rects

        created, rects = await asyncio.to_thread(create)
        for page_index, page_rects in sorted(rects.items()):
            try:
                await asyncio.to_thread(_j("pipeline_fix"), self.job.chapter_id, page_index, page_rects)
            except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                append_capped(
                    self.report["translate_errors"],
                    f"Lát {page_index + 1}: xóa chữ chờ ghép thất bại: {detail(exc)[:150]}",
                )
        if created:
            self.report["seam_mirrors_created"] = self.report.get("seam_mirrors_created", 0) + len(created)
        return created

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
        from app.region_policy import text_object_in_preserve_region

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
                    obj["editorial_disposition"] = UNTRANSLATED_DISPOSITION
                    obj["needs_review"] = True
                    settled += 1
            if settled:
                _j("save_manifest_raw", save_manifest_raw)(chapter_id, manifest)
        return settled
