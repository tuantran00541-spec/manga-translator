"""Chapter-first orchestration: one ordered translation pass, then bounded recovery.

No AI scan, per-box judge, sheet judge, glossary probe, setting probe or
unconditional second translation. Keep established mask/manifest authority.
"""
from __future__ import annotations

import asyncio
import math
import time

from fastapi import HTTPException

from app.translation.request_ledger import CHAPTER_REQUEST_LIMIT, request_lane

MAX_CHAPTER_REQUEST_LIMIT = 240


def chapter_request_limit(slice_count: int, planned_batches: int) -> int:
    """Scale shared chapter request cap for long chapters with 90 as the floor."""
    scaled = int(planned_batches) + max(45, int(math.ceil(max(0, int(slice_count)) * 0.85)))
    return min(MAX_CHAPTER_REQUEST_LIMIT, max(CHAPTER_REQUEST_LIMIT, scaled))


def plan_batches(items, *, max_pages=3, max_boxes=16):
    """Preserve slice order, including slices with zero detector candidates."""
    batches, batch, count = [], [], 0
    for page_index, boxes in items:
        if batch and (len(batch) >= max_pages or count + boxes > max_boxes):
            batches.append(batch)
            batch, count = [], 0
        batch.append(page_index)
        count += boxes
    if batch:
        batches.append(batch)
    return batches


def covers_region(rect, region):
    try:
        x1, y1, x2, y2 = map(int, rect)
        a, b, c, d = (int(region[k]) for k in ("x1", "y1", "x2", "y2")) if isinstance(region, dict) else map(int, region)
    except (TypeError, ValueError, KeyError):
        return False
    return max(0, min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b)) >= .8*max(1,(x2-x1)*(y2-y1))


def _is_speculative_proposal(obj: dict) -> bool:
    return (
        str(obj.get("source_role") or "").strip().lower() == "text_proposal"
        or (bool(obj.get("needs_review")) and obj.get("safe_to_inpaint") is False)
    )


def recovery_targets(objects, attempts, *, max_attempts=3, max_objects=16):
    """Prefer real story objects and fewer prior attempts; preserve reading order on ties."""
    eligible = []
    for rank, obj in enumerate(objects):
        oid = str(obj["id"])
        speculative = _is_speculative_proposal(obj)
        limit = min(max_attempts, 1) if speculative else max_attempts
        if attempts.get(oid, 0) < limit:
            eligible.append((attempts.get(oid, 0), 1 if speculative else 0, rank, oid))
    eligible.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in eligible[:max_objects]]


class ChapterFlowMixin:
    @property
    def chapter_first(self):
        return getattr(getattr(self, "settings", None), "execution_mode", "legacy") == "chapter"

    async def chapter_local_review(self):
        from app.ai_mode.job import _append, _detail

        indices = self._active_pages()
        self.report["review_strategy"] = "local_mask_and_ctd"
        self.report["review_sheets"] = 0
        self.report["chapter_local_qc_pending"] = []
        for done, index in enumerate(indices, 1):
            self._check_cancel()
            try:
                boxes = self._in_core(index, self._page_boxes(index, for_repaint=True))
                if boxes:
                    # Existing verifier records remaining residue, and may
                    # repaint only existing authorized regions using local CTD.
                    await self._verify_repaint(index, list(boxes))
            except (HTTPException, RuntimeError, ValueError, OSError, KeyError) as exc:
                _append(self.report["qc_errors"], f"Lát {index + 1}: {_detail(exc)[:160]}")
                self.report["chapter_local_qc_pending"].append(index + 1)
            self._progress(done, len(indices), "Kiểm tra nền cục bộ")

    async def chapter_translate(self):
        from app import series_memory
        from app.ai_mode.job import _append, _detail
        from app.ocr.language_detect import site_language_hint
        from app.routers.translation import TranslateVisionPageRequest, translate_pages_batch_in_context
        from app.translation.context import ChapterMemory
        from app.translation.retrieval import protected_glossary_sources
        from app.editorial_gate import editorial_preflight, record_chapter_coverage
        from app.manifest_utils import get_manifest_lock, load_manifest_raw, save_manifest_raw

        manifest = self._manifest()
        source = manifest.get("source_lang") or site_language_hint(manifest.get("source_url")) or "auto"
        self.report["source_lang"] = source
        self.report["execution_mode"] = "chapter"
        self.report["secondary_translation_policy"] = "disabled_in_first_pass_and_recovery"
        self.report["polish_policy"] = "no_unconditional_polish"
        indices = self._active_pages()
        key = series_memory.series_key(self.settings.url)
        series = self._series = series_memory.load(key)
        memory = self._memory = ChapterMemory(self.settings.story_notes or series["notes"],
            series_memory.settled_glossary(series, {}),
            protected_sources=protected_glossary_sources({}, series.get("manual_keys")))
        for entry in series["characters"]:
            memory.characters[entry["name"]] = entry["note"]
        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            record_chapter_coverage(latest, {"chapter_unchecked_slices": [i+1 for i in indices]})
            for index in indices:
                latest["pages"][index].pop("chapter_coverage_approved_render_revision", None)
            if series.get("typography") or any(page.get("typography_prior") for page in manifest.get("pages", [])):
                for page in latest.get("pages", []):
                    if series.get("typography"):
                        page["typography_prior"] = series["typography"]
                    else:
                        page.pop("typography_prior", None)
            save_manifest_raw(self.job.chapter_id, latest)
        self._slice_total = len(manifest.get("pages") or [])
        await asyncio.to_thread(self._join_stacked_lines, indices)
        await self._create_seam_mirrors()
        pages = self._manifest().get("pages") or []
        # The transport may encode several strips per slice; the proxy still
        # governs every actual send, including overflow retries.
        counts = [(i, sum(1 for o in pages[i].get("text_objects") or []
                          if isinstance(o, dict) and not o.get("source_missing") and not o.get("joined_into")))
                  for i in indices]
        batches = plan_batches(counts, max_pages=max(1, min(3, int(self.settings.images_per_request or 2))))
        request_limit = chapter_request_limit(len(indices), len(batches))
        ledger = self.job.request_ledger
        ledger.configure_chapter(budget_usd=self.settings.budget_usd, tracks_cost=self.provider.tracks_cost,
                                 cancel_check=lambda: self.job.cancel_requested, provider_id=self.provider.id,
                                 model=self.settings.model, total_requests=request_limit)
        self.report["chapter_plan"] = {"batches": len(batches), "planned_batches": batches,
                                       "request_limit": request_limit, "request_policy": "shared_waterfall",
                                       "slices": len(indices)}
        unchecked = set(indices)
        missed = {}
        intentional_blank: dict[int, set[str]] = {}
        done = 0
        phase_key = None
        phase_started = 0.0
        phase_timings = {}
        phase_labels = {
            "primary": "Dịch chính", "recovery_coverage": "Phục hồi coverage",
            "recovery_discovery": "Tìm vùng chữ còn thiếu",
            "recovery_register": "Đăng ký vùng chữ mới",
            "recovery_plan": "Lập kế hoạch phục hồi",
            "recovery_translate": "Dịch lại vùng còn thiếu",
            "restore_raw": "Khôi phục vùng raw chưa dịch",
            "sync_seams": "Đồng bộ seam", "finalize": "Tổng hợp kết quả dịch",
            "done": "Hoàn tất xử lý dịch",
        }

        def phase(key, completed=0, total=0, *, sweep=None):
            nonlocal phase_key, phase_started
            now = time.monotonic()
            if key != phase_key:
                if phase_key is not None:
                    phase_timings[phase_key] = phase_timings.get(phase_key, 0.0) + now - phase_started
                phase_key, phase_started = key, now
            timings = dict(phase_timings)
            if key != "done":
                timings[key] = timings.get(key, 0.0) + now - phase_started
            detail = phase_labels[key]
            if sweep is not None:
                detail += f" · vòng {sweep}"
            if total:
                detail += f" · {completed}/{total}"
            if key == "done":
                detail += f" · {self.report['translated']} vùng đã dịch"
            self.report["chapter_progress"] = {
                "phase": key, "label": detail, "done": completed, "total": total,
                "sweep": sweep, "primary_done": done, "primary_total": len(indices),
                "unchecked_slices": len(unchecked),
                "elapsed_by_phase_s": {k: round(v, 3) for k, v in timings.items()},
                "sampled_at": time.time(),
            }
            # Preserve the original primary counters for clients; show actual
            # sub-phase progress in detail and the structured live report.
            self._progress(done, len(indices), detail)

        phase("primary", 0, len(indices))

        def request(index, budget):
            return TranslateVisionPageRequest(chapter_id=self.job.chapter_id, page_index=index,
                provider=self.provider.id, model=self.settings.model, source_lang=source,
                target_lang=self.settings.target_lang, budget_usd=max(.001, min(.25, budget)))

        async def consume(index, run, *, full_coverage=True):
            self._record_translation_stages(run)
            await self._keep_art(index, run)
            self.report["translated"] += int(run.get("translated") or 0)
            self.report["unreadable"] += max(0, int(run.get("unreadable") or 0) - len(run.get("blank_ids") or []))
            self.report["review_flags"] += int(run.get("review") or 0)
            if not run.get("stale"):
                blanks = {str(oid) for oid in (run.get("blank_ids") or []) if oid}
                story_blanks = {str(oid) for oid in (run.get("story_blank_ids") or []) if oid}
                settled_blanks = blanks - story_blanks
                if settled_blanks:
                    intentional_blank.setdefault(index, set()).update(settled_blanks)
            if full_coverage and run.get("coverage_complete") and not run.get("stale"):
                unchecked.discard(index)
            if run.get("unboxed") and not run.get("stale"):
                missed.setdefault(index, []).extend(run["unboxed"])


        # Serial batches: causal memory, defer controller-level recovery
        # until the first coverage pass has visited all planned batches.
        for batch in batches:
            self._check_cancel()
            if not ledger.can_send("primary"):
                break
            remaining = self.settings.budget_usd - ledger.budget_spent() if self.provider.tracks_cost else self.settings.budget_usd
            try:
                with request_lane("primary"):
                    results = await translate_pages_batch_in_context(
                        [request(i, remaining) for i in batch], memory=memory, slice_total=self._slice_total,
                        skip_seam_mirrors=True, discover_empty=True, render_after=False)
                for index in batch:
                    run = (results.get(index) or {}).get("translation_run")
                    if run is not None:
                        await consume(index, run)
            except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                _append(self.report["translate_errors"], f"Lát {batch[0]+1}: {_detail(exc)[:160]}")
            done += len(batch)
            phase("primary", done, len(indices))
        # Retry unchecked slices before targeted object recovery. All
        # remaining requests roll over automatically; no recovery sub-cap.
        self.report["chapter_requests_after_primary"] = ledger.snapshot()["admitted_requests"]
        primary_stop = ledger.stop_reason("primary")
        self.report["chapter_stop_reasons"] = {"primary": primary_stop, "recovery": None}
        with request_lane("recovery"):
            coverage_plan = sorted(unchecked)
            phase("recovery_coverage", 0, len(coverage_plan))
            for coverage_done, index in enumerate(coverage_plan, 1):
                self._check_cancel()
                if not ledger.can_send("recovery"):
                    break
                remaining = self.settings.budget_usd - ledger.budget_spent() if self.provider.tracks_cost else self.settings.budget_usd
                try:
                    result = await translate_pages_batch_in_context(
                        [request(index, remaining)], memory=memory, slice_total=self._slice_total,
                        skip_seam_mirrors=True, discover_empty=True, render_after=False)
                    run = (result.get(index) or {}).get("translation_run")
                    if run is not None:
                        await consume(index, run)
                except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                    _append(self.report["translate_errors"], f"Lát {index+1} phục hồi coverage: {_detail(exc)[:160]}")
                phase("recovery_coverage", coverage_done, len(coverage_plan))
            phase("recovery_discovery")
            # Existing detector candidates without live objects must remain
            # visible to recovery. Never treat missing objects as watermarks.
            for blocker in editorial_preflight(self._manifest(), require_final_approval=False).get("blockers") or []:
                if blocker.get("kind") not in {"unaccounted_story_candidate", "implicit_drop_without_disposition", "promote_missing_object"}:
                    continue
                try:
                    rect = [int(blocker["region"][k]) for k in ("x1", "y1", "x2", "y2")]
                    index = int(blocker["page_index"])
                except (KeyError, TypeError, ValueError):
                    continue
                missed.setdefault(index, []).append(rect)
            # Recover all known candidates fairly before restoring any raw
            # regions. A failed early page must not monopolize the pool.
            attempted = {}
            registered = {}
            recovery_batches = 0
            sweep = 0
            while ledger.can_send("recovery"):
                self._check_cancel()
                sweep += 1
                before_sweep = ledger.snapshot()["admitted_requests"]
                register_plan = sorted(missed.items())
                phase("recovery_register", 0, len(register_plan), sweep=sweep)
                for register_done, (index, boxes) in enumerate(register_plan, 1):
                    if not ledger.can_send("recovery"):
                        break
                    seen = registered.setdefault(index, set())
                    fresh = [box for box in dict.fromkeys(tuple(b) for b in boxes) if box not in seen]
                    if fresh:
                        await self._add_unboxed(index, fresh, source, retry=False)
                        seen.update(fresh)
                    phase("recovery_register", register_done, len(register_plan), sweep=sweep)
                phase("recovery_plan", 0, len(indices), sweep=sweep)
                targets = {}
                for plan_done, index in enumerate(indices, 1):
                    counts = attempted.setdefault(index, {})
                    selected = recovery_targets(
                        self._untranslated(index, None, intentional_blank.get(index, set())),
                        counts,
                    )
                    if selected:
                        targets[index] = selected
                    phase("recovery_plan", plan_done, len(indices), sweep=sweep)
                if not targets:
                    break
                recovery_plan = plan_batches([(i, len(ids)) for i, ids in targets.items()],
                    max_pages=max(1, min(3, int(self.settings.images_per_request or 2))))
                phase("recovery_translate", 0, len(recovery_plan), sweep=sweep)
                for batch_done, batch in enumerate(recovery_plan, 1):
                    self._check_cancel()
                    if not ledger.can_send("recovery"):
                        break
                    remaining = self.settings.budget_usd - ledger.budget_spent() if self.provider.tracks_cost else self.settings.budget_usd
                    reqs = []
                    for index in batch:
                        ids = targets[index]
                        for oid in ids:
                            attempted[index][oid] = attempted[index].get(oid, 0) + 1
                        reqs.append(request(index, remaining).model_copy(update={"object_ids": ids}))
                    try:
                        results = await translate_pages_batch_in_context(reqs, memory=memory,
                            slice_total=self._slice_total, skip_seam_mirrors=True,
                            discover_empty=False, render_after=False)
                        for index in batch:
                            run = (results.get(index) or {}).get("translation_run")
                            if run is not None:
                                await consume(index, run, full_coverage=False)
                    except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                        _append(self.report["translate_errors"], f"Phục hồi lát {batch[0]+1}: {_detail(exc)[:160]}")
                    recovery_batches += 1
                    self.report["chapter_recovery_batches"] = recovery_batches
                    phase("recovery_translate", batch_done, len(recovery_plan), sweep=sweep)
                if ledger.snapshot()["admitted_requests"] == before_sweep:
                    # No physical progress (e.g. local preflight denied all
                    # batches). Don't spin or spend the rest on futile retries.
                    break
            self.report["chapter_recovery_batches"] = recovery_batches
        # Preserve raw pixels for unfinished detected regions, even if no
        # paid calls were admitted. Do not launch further requests here.
        unresolved = set()
        phase("restore_raw", 0, len(indices))
        for restore_done, index in enumerate(indices, 1):
            self._check_cancel()
            remaining_untranslated = self._untranslated(index, None, intentional_blank.get(index, set()))
            if remaining_untranslated:
                unresolved.add(index)
                only_ids = (
                    {str(o["id"]) for o in remaining_untranslated if isinstance(o, dict) and o.get("id")}
                    if intentional_blank.get(index) else None
                )
                await self._retry_untranslated(index, source, only_ids, allow_requests=False)
            phase("restore_raw", restore_done, len(indices))
        phase("sync_seams")
        await self._sync_seams()
        phase("finalize")
        final_pages = self._manifest().get("pages") or []
        unmatched = {}
        for index, boxes in missed.items():
            live = [obj for obj in final_pages[index].get("text_objects") or []
                    if isinstance(obj, dict) and not obj.get("source_missing")
                    and not obj.get("joined_into") and not obj.get("overlap_dropped")
                    and str(obj.get("translation") or "").strip()]
            core = self._in_core(index, list(dict.fromkeys(tuple(b) for b in boxes)))
            left = [list(box) for box in core if not any(covers_region(box, obj.get("source_region") or obj.get("region")) for obj in live)]
            if left:
                unmatched[str(index+1)] = left
                unresolved.add(index)
        self.report["chapter_unchecked_slices"] = sorted(i+1 for i in unchecked)
        self.report["chapter_recovery_pending"] = sorted(i+1 for i in unresolved)
        self.report["chapter_unresolved_discovery"] = unmatched
        self.report["chapter_discovered_regions"] = {str(i+1): len(set(map(tuple, b))) for i,b in missed.items()}
        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            record_chapter_coverage(latest, self.report)
            save_manifest_raw(self.job.chapter_id, latest)
        self.report["chapter_stop_reasons"] = {"primary": primary_stop, "recovery": ledger.stop_reason("recovery")}
        self.report["glossary"] = memory.learned_glossary()
        snapshot = memory.snapshot(settled=False)
        self.report["characters"] = snapshot["characters"]
        self.report["address"] = snapshot["address"]
        summary = ledger.snapshot()
        self.report["chapter_requests_used"] = summary["admitted_requests"]
        self.report["chapter_requests_remaining"] = summary["remaining_requests"]
        self.job.cost_usd = summary["total_cost_usd"] if summary["requests"] else 0.0
        if self.provider.tracks_cost:
            self.report["chapter_budget_exceeded"] = ledger.known_cost() > self.settings.budget_usd + 1e-12
            billing_stop = self.report["chapter_stop_reasons"]["recovery"]
            if billing_stop in {"missing_attempt_cost_bound", "attempt_cost_bound_exceeded", "unknown_charge"}:
                self.report["chapter_billing_blocker"] = billing_stop
            if (unchecked or unresolved) and billing_stop in {"budget_exhausted", "unknown_charge"}:
                self.report["translate_out_of_budget"] = True
        phase("done")
