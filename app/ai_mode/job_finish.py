"""Chapter finalization mixin (coverage, blocker ledger, series memory, report)."""
from __future__ import annotations

import asyncio
import json

from app import series_memory
from app.ai_mode.job_compat import _j
from app.config import OUTPUT_DIR, PROCESSED_DIR, RAW_DIR
from app.manifest_utils import (
    get_manifest_lock,
    load_manifest_raw,
    save_manifest_raw,
)
from app.render.identity import _signature_context, _signature_context_full


def missing_rendered_output_pages(chapter_id: str) -> tuple[int, list[int]]:
    """Return ``(expected_active_count, missing_1_indexed_pages)`` on disk.

    Returns ``(0, [])`` when the chapter has no manifest on disk (e.g. mocked
    unit-test runners) or has no active pages. Otherwise verifies that every
    non-skipped page in ``manifest.json`` has a real non-empty ``page_XXX.png``
    under ``OUTPUT_DIR/<chapter_id>/``.
    """
    cid = str(chapter_id or "").strip()
    if not cid:
        return 0, []
    proc_dir = _j("PROCESSED_DIR", PROCESSED_DIR)
    manifest_path = proc_dir / cid / "manifest.json"
    if not manifest_path.is_file():
        return 0, []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        try:
            manifest = _j("load_manifest_raw", load_manifest_raw)(cid)
        except Exception:
            return 0, []
    pages = manifest.get("pages") or []
    out_dir = _j("OUTPUT_DIR", OUTPUT_DIR) / cid
    expected = 0
    missing: list[int] = []
    for idx, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        expected += 1
        out_file = out_dir / f"page_{idx:03d}.png"
        try:
            ok = out_file.is_file() and out_file.stat().st_size > 0
        except OSError:
            ok = False
        if not ok:
            missing.append(idx + 1)
    return expected, missing


def _prune_completed_chapter_intermediates(chapter_id: str, manifest: dict) -> int:
    """After a chapter finishes rendering every active page, remove intermediate
    sliced raw PNGs and processed clean/mask files while preserving default raw
    images (RAW_DIR/<cid>/*), rendered dialogue outputs (OUTPUT_DIR/<cid>/page_*.png),
    and chapter metadata (manifest.json, ai_mode_report.json, checkpoints).
    """
    import shutil

    pages = manifest.get("pages") or []
    if not pages:
        return 0
    out_dir = _j("OUTPUT_DIR", OUTPUT_DIR) / chapter_id
    for idx, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("skipped"):
            continue
        if not page.get("rendered") or not (out_dir / f"page_{idx:03d}.png").is_file():
            return 0

    removed = 0
    # 1. Remove sliced raw intermediates (keep default downloaded raw files at RAW_DIR/<cid>/*).
    sliced_dir = RAW_DIR / chapter_id / "sliced"
    if sliced_dir.is_dir():
        try:
            removed += sum(1 for f in sliced_dir.rglob("*") if f.is_file())
            shutil.rmtree(sliced_dir, ignore_errors=True)
        except OSError:
            pass
    # 2. Remove processed clean/auto_clean PNGs and externalized mask sidecars.
    proc_dir = PROCESSED_DIR / chapter_id
    if proc_dir.is_dir():
        for pattern in ("clean_*.png", "auto_clean_*.png", "manual_mask_*.png", "manual_lama_mask_*.png"):
            for fp in proc_dir.glob(pattern):
                if fp.is_file():
                    try:
                        fp.unlink()
                        removed += 1
                    except OSError:
                        pass
        masks_dir = proc_dir / "masks"
        if masks_dir.is_dir():
            try:
                removed += sum(1 for f in masks_dir.rglob("*") if f.is_file())
                shutil.rmtree(masks_dir, ignore_errors=True)
            except OSError:
                pass
    return removed


class AIModeFinishMixin:
    """Runs final chapter verification, blocker ledger, and series memory learning."""

    async def finish(self) -> None:
        from app.editorial_gate import record_chapter_coverage
        from app.manifest_utils import enforce_finish_gate, finish_blockers
        from app.routers.export import _preflight_copy, _render_request_from_page
        from app.routers.image import _current_rendered_path
        from app.routers.render_commit import layout_conflict_reviews, render_page

        chapter_id = self.job.chapter_id

        # I-J1: finish is forbidden while any page is stale
        # (clean_revision > render_revision / rendered=false / stale signature)
        # or carries a fit blocker. Stale pages get one re-render round (plus a
        # single-page clean recovery if a slice was left unprocessed after restart).
        # Never abort remaining stale pages when one individual page fails.
        _rerendered_pages: list[int] = []

        def _rerender_stale(page_index: int) -> None:
            manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
            page = manifest["pages"][page_index]
            clean_name = page.get("clean")
            clean_missing = not clean_name or not (_j("PROCESSED_DIR", PROCESSED_DIR) / chapter_id / str(clean_name)).is_file()
            if page.get("process_required") or clean_missing:
                try:
                    from app.dependencies import get_pipeline
                    get_pipeline().process_pages(chapter_id, [page_index], workers=1)
                    manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
                    page = manifest["pages"][page_index]
                except Exception:
                    return
                if page.get("process_required") or not page.get("clean"):
                    return
            render_page(_render_request_from_page(chapter_id, page_index, page))
            _rerendered_pages.append(page_index)

        def _rendered_current_in(cur_manifest: dict):
            _b, _f, _gkeys = _signature_context_full(cur_manifest)
            return lambda pi, _p, _m=cur_manifest, _b=_b, _f=_f, _g=_gkeys: _current_rendered_path(
                chapter_id, pi, _m, size_bands=_b, precomputed_fonts_rev=_f,
                precomputed_group_key=_g.get(pi)) is not None

        def _run_finish_gate_and_save() -> tuple[dict, list[dict]]:
            manifest_cur = self._manifest()
            render_stage = (self.job.stages or {}).get("render") or {}
            stage_total = int(render_stage.get("total") or 0) or None
            first_blockers = enforce_finish_gate(
                manifest_cur,
                rerender=_rerender_stale,
                expected_page_count=stage_total,
                rendered_current=_rendered_current_in(manifest_cur),
            )
            if _rerendered_pages:
                manifest_cur = self._manifest()
                blockers = finish_blockers(
                    manifest_cur,
                    expected_page_count=stage_total,
                    rendered_current=_rendered_current_in(manifest_cur),
                )
            else:
                # Item 4: no pages were re-rendered, so pass-1 blockers are already exact.
                blockers = first_blockers
            self.report["finish_blockers"] = blockers
            self.report["finish_blocked"] = bool(blockers)
            fit_blockers = [b for b in blockers if b.get("kind") == "render_fit"]
            # Finish gate is authoritative (S3): the render-stage counter
            # only accumulates, so it goes stale both ways (fixed blockers
            # stay counted; newly found ones are missed).
            self.report["render_fit_blockers"] = len(fit_blockers)
            with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
                latest_manifest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
                if blockers:
                    latest_manifest["finish_blockers"] = blockers
                else:
                    latest_manifest.pop("finish_blockers", None)
                latest_manifest["workflow"] = {"stage": "review", "page_index": 0}
                record_chapter_coverage(latest_manifest, self.report)
                _j("save_manifest_raw", save_manifest_raw)(chapter_id, latest_manifest, dirty_page_indices=())
            return latest_manifest, layout_conflict_reviews(latest_manifest)

        manifest, layout_reviews = await asyncio.to_thread(_run_finish_gate_and_save)
        self.report["render_layout_blockers"] = len(layout_reviews)
        for review in layout_reviews:
            self._append_page_capped(self.report["review_list"], review)

        def _finalize_reports_and_memory() -> None:
            preflight = _preflight_copy(manifest, require_final_approval=False)
            self.report["editorial_blockers"] = int(preflight.get("blocker_count") or 0)
            blockers = preflight.get("blockers") or []
            self.report["blocker_samples"] = [
                {"kind": item.get("kind"), "page": int(item.get("page_index", 0)) + 1, "reason": item.get("reason")}
                for item in blockers[:10]
            ]
            # Keep exact actionable IDs and geometry instead of losing everything
            # after the tenth sample. Never auto-approve an unresolved region.
            self.report["editorial_blocker_details"] = blockers
            self.report["render_layout_details"] = layout_reviews
            # One ledger over every gate view: counters above overlap
            # (fit subset of finish/layout, editorial residue = finish
            # retained ink, coverage = zero-box). Unique counts are the
            # only numbers safe to sum or print as a chapter total.
            from app.blocker_ledger import build_blocker_ledger

            ledger = build_blocker_ledger(self.report)
            self.report["blocker_ledger"] = ledger["entries"]
            self.report["unique_blocker_count"] = ledger["unique_blocker_count"]
            self.report["policy_pending_count"] = ledger["policy_pending_count"]
            self.report["qc_queue_count"] = ledger["queue_count"]
            self.report["blockers_by_root_kind"] = ledger["by_root_kind"]
            self.job.request_ledger.close_chapter()
            self.report["request_ledger"] = self.job.request_ledger.snapshot()
            # Final cache measurement: recompute from the closed ledger so
            # postprocess attempts (which ran after chapter_flow) count.
            from app.translation.prompt_cache import merge_prompt_cache_with_ledger

            self.report["prompt_cache"] = merge_prompt_cache_with_ledger(
                self.report.get("prompt_cache"), self.report["request_ledger"]
            )
            key = series_memory.resolve_key(getattr(self.settings, "series_key", ""), self.settings.url)
            # A chapter that failed the editorial preflight must not teach the series:
            # its translations can be blank, dropped or still unresolved, and memory
            # learned from an unapproved chapter propagates to every later chapter.
            self.report["qc_error_count"] = len(self.report.get("qc_errors") or [])
            self.report["render_error_count"] = len(self.report.get("render_errors") or [])
            # Budget warning alone does not defer memory (bug10a, warning-only);
            # qc/render errors do (S3).
            if (self.report.get("editorial_blockers") or self.report.get("finish_blockers") or layout_reviews
                    or self.report.get("qc_errors") or self.report.get("render_errors")
                    or self.report.get("waterfall_blockers") or self.report.get("translate_errors")
                    or self.report.get("clean_errors")
                    or self.report.get("chapter_unchecked_slices") or self.report.get("chapter_recovery_pending")
                    or self.report.get("chapter_billing_blocker") or self.report.get("chapter_local_qc_pending")):
                self.report["series_memory_deferred"] = (
                    f"Chưa học bộ nhớ truyện: {int(self.report['editorial_blockers'])} blocker "
                    f"editorial và {len(layout_reviews)} lỗi layout; "
                    f"{len(self.report.get('chapter_unchecked_slices') or [])} lát chưa kiểm tra coverage, "
                    f"{len(self.report.get('chapter_recovery_pending') or [])} lát chưa phục hồi xong."
                )
                # Item 54: still settle low-risk genre & setting even when blockers defer
                # high-risk glossary/characters/address learning.
                if key and (manifest.get("genre") or manifest.get("setting")):
                    _g_val = str(manifest.get("genre") or "").strip()
                    _s_val = str(manifest.get("setting") or "").strip()
                    try:
                        def _learn_meta(current: dict) -> dict:
                            out = dict(current)
                            if _g_val and not out.get("genre"):
                                out["genre"] = _g_val
                            if _s_val and not out.get("setting"):
                                out["setting"] = _s_val
                            return out
                        series_memory.update(key, _learn_meta)
                    except Exception:
                        pass
            elif key and self._memory is not None:
                snapshot = self._memory.snapshot(settled=False)
                glossary = self.report.get("glossary") or {}

                def learn_current(current: dict) -> dict:
                    learned = series_memory.learn(
                        current, glossary, snapshot["characters"], snapshot["address"],
                        self.settings.url, self.settings.story_notes,
                        genre=str(manifest.get("genre") or ""),
                        setting=str(manifest.get("setting") or ""),
                    )
                    return series_memory.learn_typography(learned, manifest.get("pages", []), self.settings.target_lang)

                series_memory.update(key, learn_current)
            output_dir = _j("OUTPUT_DIR", OUTPUT_DIR)
            report_path = output_dir / chapter_id / "ai_mode_report.json"
            self.report["manifest"] = f"data/processed/{chapter_id}/manifest.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(self.report, ensure_ascii=False, indent=1), encoding="utf-8")
            from app.ai_mode.postprocess_tools import prune_agent_crops

            # Temp crops only: the shared content-addressed compare cache
            # and semantic translation cache live under the cache dir and
            # must survive job completion for reruns (P2-9/10).
            prune_agent_crops(chapter_id, keep_latest=0)
            # Prune intermediate sliced/clean/mask files after chapter finishes rendering
            # all active pages, keeping default raw images + rendered dialogue outputs.
            if not self.report.get("render_errors") and not any(
                b.get("kind") == "render_stale" for b in (self.report.get("finish_blockers") or [])
            ):
                pruned = _prune_completed_chapter_intermediates(chapter_id, manifest)
                if pruned > 0:
                    self.report["intermediates_pruned_files"] = pruned
                    try:
                        with _j("get_manifest_lock", get_manifest_lock)(chapter_id):
                            latest = _j("load_manifest_raw", load_manifest_raw)(chapter_id)
                            latest["intermediates_pruned"] = True
                            _j("save_manifest_raw", save_manifest_raw)(chapter_id, latest, dirty_page_indices=())
                    except Exception:
                        pass
                    report_path.write_text(json.dumps(self.report, ensure_ascii=False, indent=1), encoding="utf-8")

        await asyncio.to_thread(_finalize_reports_and_memory)
        self._progress(1, 1, "Xong")

