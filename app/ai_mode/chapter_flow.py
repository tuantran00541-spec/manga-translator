"""Chapter-first orchestration: one ordered translation pass, bounded recovery,
and a single lightweight chapter-wide consistency diff for pronouns & terms.
"""
from __future__ import annotations

import asyncio
import math
import re
import time
from typing import Any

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


_SCANLATOR_WATERMARK_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?(?:"
    r"(?:asura|reaper|flame|luminous|void|omega|astral|leviatan|zero|kunmanga|toonily|manhuaplus|newtoki|thunder|vortex|rizz|demonic|night|hive)[a-z0-9-]*"
    r"(?:scans?|comics?|toons?)?(?:\.[a-z]{2,6})?"
    r"|[a-z0-9-]+(?:scans?|comics?|toons?)\.[a-z]{2,6}"
    r")(?:/\S*)?$",
    re.IGNORECASE,
)


def _is_scanlator_watermark(text: str) -> bool:
    compact = re.sub(r"\s+", "", str(text or "").strip())
    if not compact or len(compact) > 64:
        return False
    return bool(_SCANLATOR_WATERMARK_RE.match(compact))


def _hallucination_or_watermark_reason(
    chapter_id: str,
    pi: int,
    obj: dict,
    page: dict,
    raw_src: str,
    vi_text: str,
    raw_cache: dict[int, object],
) -> str | None:
    if obj.get("verified_balloon"):
        return None
    if _is_scanlator_watermark(raw_src) or _is_scanlator_watermark(vi_text):
        return "watermark"
    if str(obj.get("ocr_text") or "").strip():
        return None
    if len(str(vi_text or "").split()) < 3 and len(str(raw_src or "").split()) < 3:
        return None
    refs = [str(x) for x in (obj.get("source_boxes") or []) if x]
    if not refs:
        return None
    boxes_by_id = {
        str(b.get("id")): b for b in (page.get("boxes") or [])
        if isinstance(b, dict) and b.get("id")
    }
    linked = [boxes_by_id[r] for r in refs if r in boxes_by_id]
    if not linked or any(b.get("manual") or b.get("origin") == "manual" for b in linked):
        return None
    if not all(
        b.get("deferred_reason") or b.get("safe_to_inpaint") is False or float(b.get("confidence", 1.0)) < 0.72
        for b in linked
    ):
        return None
    if obj.get("letters_mask"):
        from app.mask_store import decode_mask_value
        decoded = decode_mask_value(obj.get("letters_mask"))
        if decoded is not None and int(decoded.astype(bool).sum()) >= 12:
            return None
    reg = obj.get("region")
    if not isinstance(reg, dict):
        return None
    try:
        rect = (int(reg["x1"]), int(reg["y1"]), int(reg["x2"]), int(reg["y2"]))
    except (KeyError, TypeError, ValueError):
        return None
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None

    if pi not in raw_cache:
        orig_im = None
        orig_p = page.get("original")
        if isinstance(orig_p, str) and orig_p.strip():
            try:
                from app.config import RAW_DIR
                from app.image_io import read_image
                from app.security import validate_managed_path

                mp = validate_managed_path(orig_p, RAW_DIR / chapter_id)
                if mp.is_file():
                    orig_im = read_image(mp)
            except Exception:
                orig_im = None
        raw_cache[pi] = orig_im
    raw_im = raw_cache.get(pi)
    if raw_im is None:
        return None
    from app.render.source_size import source_cap_px
    if source_cap_px(raw_im, rect, min_pieces=2) is None:
        return "no_glyph_hallucination"
    return None


def _region_overlaps_any(reg: dict, others: list[dict]) -> bool:
    try:
        ax1, ay1, ax2, ay2 = (int(reg[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return True
    for o in others:
        try:
            bx1, by1, bx2, by2 = (int(o[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        if ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2:
            return True
    return False


def _fast_paste_preserve_page(chapter_id: str, pi: int, regions: list[dict]) -> None:
    from app.config import PROCESSED_DIR, RAW_DIR
    from app.image_io import read_image, write_image
    from app.manifest_utils import get_manifest_lock, invalidate_page_render, load_manifest_raw, save_manifest_raw
    from app.security import validate_managed_path

    with get_manifest_lock(chapter_id):
        cur = load_manifest_raw(chapter_id)
        page = cur["pages"][pi]
        if not page.get("original") or not page.get("clean"):
            return
        orig_p = validate_managed_path(page["original"], RAW_DIR / chapter_id)
        clean_p = validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id)
        orig_im = read_image(orig_p)
        clean_im = read_image(clean_p)
        if orig_im is None or clean_im is None or orig_im.shape != clean_im.shape:
            return
        h_im, w_im = clean_im.shape[:2]
        preserves = page.setdefault("preserve_regions", [])
        for reg in regions:
            x1 = max(0, min(w_im, int(reg["x1"])))
            y1 = max(0, min(h_im, int(reg["y1"])))
            x2 = max(0, min(w_im, int(reg["x2"])))
            y2 = max(0, min(h_im, int(reg["y2"])))
            if x2 > x1 and y2 > y1:
                clean_im[y1:y2, x1:x2] = orig_im[y1:y2, x1:x2]
                preserves.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        write_image(clean_p, clean_im)
        invalidate_page_render(cur, pi)
        save_manifest_raw(chapter_id, cur)


def _inpaint_proposal_regions(chapter_id: str, pi: int, proposal_rects: list[dict], pipeline) -> None:
    from app.config import PROCESSED_DIR
    from app.detector.boxes import BubbleBox
    from app.image_io import read_image, write_image
    from app.manifest_utils import get_manifest_lock, invalidate_page_render, load_manifest_raw, save_manifest_raw
    from app.security import validate_managed_path

    with get_manifest_lock(chapter_id):
        cur = load_manifest_raw(chapter_id)
        page = cur["pages"][pi]
        if not page.get("clean"):
            return
        clean_p = validate_managed_path(page["clean"], PROCESSED_DIR / chapter_id)
        clean_im = read_image(clean_p)
        if clean_im is None:
            return
        h_im, w_im = clean_im.shape[:2]
        dedup_ids: set[str] = set()
        inpaint_boxes: list[BubbleBox] = []
        for item in proposal_rects:
            bid = str(item.get("id") or "")
            if bid and bid in dedup_ids:
                continue
            try:
                x1 = max(0, min(w_im, int(item["x1"])))
                y1 = max(0, min(h_im, int(item["y1"])))
                x2 = max(0, min(w_im, int(item["x2"])))
                y2 = max(0, min(h_im, int(item["y2"])))
            except (KeyError, TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            if bid:
                dedup_ids.add(bid)
            inpaint_boxes.append(
                BubbleBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=0.8, safe_to_inpaint=True)
            )
        if not inpaint_boxes:
            return
        updated = pipeline.inpainter.inpaint(
            clean_im,
            inpaint_boxes,
            protected_regions=page.get("preserve_regions") or None,
        )
        write_image(clean_p, updated)
        for b in page.get("boxes") or []:
            if isinstance(b, dict) and str(b.get("id") or "") in dedup_ids:
                b["safe_to_inpaint"] = True
        invalidate_page_render(cur, pi)
        save_manifest_raw(chapter_id, cur)


def covers_region(rect, region):
    try:
        x1, y1, x2, y2 = map(int, rect)
        a, b, c, d = (int(region[k]) for k in ("x1", "y1", "x2", "y2")) if isinstance(region, dict) else map(int, region)
    except (TypeError, ValueError, KeyError):
        return False
    return max(0, min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b)) >= .8*max(1,(x2-x1)*(y2-y1))


def glossary_names_from_cast(cast_chars, learned_terms=None) -> list[dict[str, str]]:
    """Build report/series_memory glossary.names entries from cast_bible characters."""
    gloss_lookup: dict[str, str] = {}
    for item in learned_terms or []:
        if isinstance(item, dict):
            s = str(item.get("source") or "").strip()
            t = str(item.get("target") or "").strip()
            if s and t:
                gloss_lookup[s.lower()] = t
    names: list[dict[str, str]] = []
    seen: set[str] = set()
    if isinstance(cast_chars, dict):
        items = [(k, v) for k, v in cast_chars.items()]
    elif isinstance(cast_chars, list):
        items = [
            (
                entry.get("name") or entry.get("source"),
                entry.get("note") or entry.get("role") or entry.get("description") or "",
            )
            for entry in cast_chars
            if isinstance(entry, dict)
        ]
    else:
        items = []
    for raw_name, raw_note in items:
        src = str(raw_name or "").strip()
        if not src or src.lower() in seen:
            continue
        seen.add(src.lower())
        names.append({
            "source": src,
            "target": gloss_lookup.get(src.lower()) or src,
            "note": str(raw_note or "").strip(),
        })
    return names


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
        return getattr(getattr(self, "settings", None), "execution_mode", "legacy") in (
            "waterfall",
            "chapter",
            "contact_sheet",
        )

    @property
    def contact_sheet_mode(self):
        return getattr(getattr(self, "settings", None), "execution_mode", "legacy") == "contact_sheet"

    @property
    def waterfall_mode(self):
        return getattr(getattr(self, "settings", None), "execution_mode", "legacy") == "waterfall"

    async def _ensure_chapter_setting(self, indices: list[int], pages: list[dict], ledger) -> str | None:
        """Detect and persist the chapter's primary setting once (1 cheap request) if unset."""
        from contextvars import copy_context
        from app.config import RAW_DIR
        from app.logging_config import logger
        from app.manifest_utils import get_manifest_lock, load_manifest_raw, save_manifest_raw
        from app.security import validate_managed_path
        from app.translation.prompts import parse_setting
        from app.translation.vision import VisionPageTranslator

        manifest = self._manifest()
        # An unparseable stored setting must not lock the register forever.
        existing = parse_setting(manifest.get("setting"))
        if existing:
            self.report["setting"] = existing
            return existing
        api_key = getattr(self, "api_key", None)
        if not indices or not api_key or not ledger.can_send("primary"):
            return None
        with_text = [
            idx for idx in indices
            if idx < len(pages) and pages[idx].get("original")
            and (pages[idx].get("text_objects") or pages[idx].get("boxes"))
        ]
        pool = with_text or [idx for idx in indices if idx < len(pages) and pages[idx].get("original")]
        if not pool:
            return None
        if len(pool) <= 3:
            sample_indices = pool
        else:
            picks = [pool[0], pool[min(2, max(1, len(pool) // 3))], pool[len(pool) // 2]]
            sample_indices = list(dict.fromkeys(picks))[:3]
        try:
            originals = [
                validate_managed_path(pages[idx]["original"], RAW_DIR / self.job.chapter_id)
                for idx in sample_indices
            ]
            probe = VisionPageTranslator(self.provider, self.settings.model)
            with request_lane("primary"):
                ctx = copy_context()
                setting = await asyncio.to_thread(
                    ctx.run, probe.detect_setting, originals, api_key, max_attempts=1,
                )
            if setting:
                with get_manifest_lock(self.job.chapter_id):
                    stored = load_manifest_raw(self.job.chapter_id)
                    if parse_setting(stored.get("setting")) is None:
                        stored["setting"] = setting
                        save_manifest_raw(self.job.chapter_id, stored)
                self.report["setting"] = setting
                return setting
        except Exception as exc:
            logger.warning("Chapter setting detection skipped; falling back to general register: {}", str(exc)[:150])
        return None

    async def _run_chapter_consistency_pass(
        self,
        indices: list[int],
        memory,
        ledger,
        setting: str | None,
    ) -> int:
        """One text-only consistency diff across all translated chapter lines (pronouns + terms)."""
        from contextvars import copy_context
        from app.ai_mode.job import _append, _detail
        from app.ai_mode.seams import seam_mirror_ids
        from app.manifest_utils import (
            get_manifest_lock,
            invalidate_page_render,
            load_manifest_raw,
            save_manifest_raw,
        )
        from app.translation.contact_sheet import ContactSheetTranslator
        from app.translation.prompts import parse_setting

        api_key = getattr(self, "api_key", None)
        if not api_key or not ledger.can_send("recovery"):
            return 0
        manifest = self._manifest()
        pages = manifest.get("pages") or []
        entries: list[dict] = []
        id_map: dict[str, tuple[int, str]] = {}
        for pi in indices:
            if pi >= len(pages):
                continue
            page = pages[pi]
            if page.get("skipped"):
                continue
            mirrors = seam_mirror_ids(manifest, pi)
            for obj in page.get("text_objects") or []:
                if (
                    not isinstance(obj, dict) or not obj.get("id")
                    or obj.get("source_missing") or obj.get("joined_into") or obj.get("overlap_dropped")
                    or str(obj.get("id")) in mirrors
                ):
                    continue
                vi = str(obj.get("translation") or "").strip()
                if not vi:
                    continue
                oid = str(obj["id"])
                cid = f"{pi}:{oid}"
                id_map[cid] = (pi, oid)
                entries.append({
                    "id": cid,
                    "page": pi + 1,
                    "kind": str(obj.get("typography_role") or "dialogue"),
                    "speaker": str(obj.get("speaker") or "").strip(),
                    "src": str(obj.get("source_read") or obj.get("ocr_text") or "").strip(),
                    "vi": vi,
                })
        if len(entries) < 2:
            return 0
        mem_snap = memory.snapshot(settled=False) if memory is not None else {}
        translator = ContactSheetTranslator(self.provider, self.settings.model)
        try:
            with request_lane("recovery"):
                ctx = copy_context()
                cons = await asyncio.to_thread(
                    ctx.run,
                    translator.polish_chapter_consistency,
                    entries,
                    api_key=api_key,
                    target_lang=self.settings.target_lang,
                    setting=setting or manifest.get("setting"),
                    story_notes=self.settings.story_notes or (self._series["notes"] if self._series else ""),
                    characters=mem_snap.get("characters") or None,
                    address=mem_snap.get("address") or None,
                )
        except (HTTPException, RuntimeError, ValueError, OSError) as exc:
            _append(self.report["translate_errors"], f"Đồng bộ xưng hô/thuật ngữ: {_detail(exc)[:160]}")
            return 0

        applied = 0
        touched_pages: set[int] = set()
        detected = parse_setting(cons.setting)
        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            if detected and parse_setting(latest.get("setting")) is None:
                latest["setting"] = detected
                self.report["setting"] = detected
            for cid, new_vi in cons.fixes.items():
                loc = id_map.get(cid)
                if loc is None:
                    continue
                pi, oid = loc
                if pi >= len(latest.get("pages") or []):
                    continue
                obj = next(
                    (o for o in (latest["pages"][pi].get("text_objects") or [])
                     if isinstance(o, dict) and str(o.get("id")) == oid),
                    None,
                )
                if obj is None or not new_vi.strip():
                    continue
                clean_vi = new_vi.strip()
                if str(obj.get("translation") or "").strip() == clean_vi:
                    continue
                obj["translation"] = clean_vi
                obj["auto_translation"] = clean_vi
                touched_pages.add(pi)
                applied += 1
            for pi in touched_pages:
                invalidate_page_render(latest, pi)
            if applied or (detected and latest.get("setting") == detected):
                save_manifest_raw(self.job.chapter_id, latest)
        self.report["consistency_fixes_applied"] = applied
        self.report["pronoun_map"] = list(cons.pronoun_map)
        self._consistency_names = list(cons.person_names_verbatim)
        self._consistency_glossary = list(cons.glossary)
        if applied:
            await self._sync_seams()
        return applied

    async def chapter_local_review(self):
        from app.ai_mode.job import _append, _detail

        indices = self._active_pages()
        self.report["review_strategy"] = "local_mask_and_ctd"
        self.report["review_sheets"] = 0
        self.report["chapter_local_qc_pending"] = []
        manifest = self._manifest()
        pages = manifest.get("pages") or []
        for done, index in enumerate(indices, 1):
            self._check_cancel()
            page = pages[index] if 0 <= index < len(pages) else {}
            if page.get("cleanup_verified") is True:
                self._progress(done, len(indices), "Kiểm tra nền cục bộ")
                continue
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
        if self.waterfall_mode:
            await self.chapter_waterfall_translate()
            return
        if self.contact_sheet_mode:
            await self.chapter_contact_sheet_translate()
            return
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
        self.report["polish_policy"] = "post_translation_consistency_diff"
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
        chapter_setting = await self._ensure_chapter_setting(indices, pages, ledger)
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
            "sync_seams": "Đồng bộ seam", "consistency": "Đồng bộ xưng hô và thuật ngữ",
            "finalize": "Tổng hợp kết quả dịch",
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
            if run.get("hallucinations_blocked"):
                self.report["hallucinations_blocked"] = (
                    int(self.report.get("hallucinations_blocked") or 0) + int(run["hallucinations_blocked"])
                )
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
        if getattr(self, "api_key", None):
            phase("consistency")
            await self._run_chapter_consistency_pass(indices, memory, ledger, chapter_setting)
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
        snapshot = memory.snapshot(settled=False)
        glossary = memory.learned_glossary()
        cons_names = getattr(self, "_consistency_names", None) or []
        cons_terms = getattr(self, "_consistency_glossary", None) or []
        merged_terms = list(glossary.get("terms") or [])
        seen_terms = {
            str(t.get("source") or "").strip().lower()
            for t in merged_terms if isinstance(t, dict)
        }
        for entry in cons_terms:
            if not isinstance(entry, dict):
                continue
            src_key = str(entry.get("source") or "").strip().lower()
            if src_key and src_key not in seen_terms:
                seen_terms.add(src_key)
                merged_terms.append(dict(entry))
        cast_inputs = list(snapshot.get("characters") or []) + [
            {"name": str(name).strip(), "note": ""}
            for name in cons_names if str(name).strip()
        ]
        existing_names = list(glossary.get("names") or [])
        seen_names = {
            str(n.get("source") or "").strip().lower()
            for n in existing_names if isinstance(n, dict)
        }
        for derived in glossary_names_from_cast(cast_inputs, merged_terms):
            if derived["source"].lower() not in seen_names:
                seen_names.add(derived["source"].lower())
                existing_names.append(derived)
        self.report["glossary"] = {"names": existing_names, "terms": merged_terms}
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

    async def chapter_contact_sheet_translate(self):
        """End-to-end 2-Stage Contact-Sheet Pipeline: Vision Read-Only (cached) -> Full-Script Translate."""
        from contextvars import copy_context
        from app import series_memory
        from app.ai_mode.job import _append, _detail
        from app.ai_mode.seams import seam_mirror_ids
        from app.config import RAW_DIR
        from app.dependencies import pipeline
        from app.editorial_gate import record_chapter_coverage
        from app.image_io import read_image
        from app.manifest_utils import (
            get_manifest_lock,
            invalidate_page_render,
            load_manifest_raw,
            save_manifest_raw,
        )
        from app.ocr.language_detect import site_language_hint
        from app.region_policy import text_object_in_preserve_region
        from app.security import validate_managed_path
        from app.text_objects import clear_resolved_untranslated, ensure_page_text_objects
        from app.translation.contact_sheet import (
            BLANK_KINDS,
            DEFAULT_BOXES_PER_SHEET,
            KIND_TO_ROLE,
            RAW_FONT_STYLE_TO_FONT,
            VALID_KINDS,
            ContactSheetReadItem,
            ContactSheetTranslator,
            ScriptTranslateResult,
            build_contact_sheet,
            build_overview_sheet,
            cast_bible_is_fresh,
            contact_cache_fingerprint,
            contact_stage2_skip_allowed,
            crop_bubble_with_context,
            filter_geometry_fragments,
            stamp_cast_bible,
        )
        from app.translation.prompts import parse_setting
        from app.translation.context import ChapterMemory
        from app.translation.retrieval import protected_glossary_sources

        def _region_sig(reg: dict) -> str:
            return f"{int(reg['x1'])},{int(reg['y1'])},{int(reg['x2'])},{int(reg['y2'])}"

        manifest = self._manifest()
        source = manifest.get("source_lang") or site_language_hint(manifest.get("source_url")) or "auto"
        self.report["source_lang"] = source
        self.report["execution_mode"] = "contact_sheet"
        self.report["secondary_translation_policy"] = "two_stage_script_translate"
        self.report["polish_policy"] = "full_script_single_sweep"
        indices = self._active_pages()
        key = series_memory.series_key(self.settings.url)
        series = self._series = series_memory.load(key)
        self._memory = ChapterMemory(
            self.settings.story_notes or series["notes"],
            series_memory.settled_glossary(series, {}),
            protected_sources=protected_glossary_sources({}, series.get("manual_keys")),
        )
        for entry in series["characters"]:
            self._memory.characters[entry["name"]] = entry["note"]

        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            record_chapter_coverage(latest, {"chapter_unchecked_slices": [i + 1 for i in indices]})
            for index in indices:
                latest["pages"][index].pop("chapter_coverage_approved_render_revision", None)
                ensure_page_text_objects(latest["pages"][index])
            if series.get("typography"):
                for page in latest.get("pages", []):
                    page["typography_prior"] = series["typography"]
            save_manifest_raw(self.job.chapter_id, latest)

        self._slice_total = len(manifest.get("pages") or [])
        await asyncio.to_thread(self._join_stacked_lines, indices)
        await self._create_seam_mirrors()

        # Stage 1: Deterministic geometry pre-filter + Stage 1 script cache lookup + bubble cropping.
        def _prepare_sheets() -> tuple[list[dict], dict[int, list[str]], list[dict], dict[str, ContactSheetReadItem]]:
            cur = self._manifest()
            pages = cur.get("pages") or []
            all_items: list[dict] = []
            uncached_crops: list[dict] = []
            cached_reads: dict[str, ContactSheetReadItem] = {}
            dropped_by_page: dict[int, list[str]] = {}
            gid = 1
            for pi in indices:
                page = pages[pi]
                if page.get("skipped") or not page.get("original"):
                    continue
                mirrors = seam_mirror_ids(cur, pi)
                raw_objs = [
                    o for o in (page.get("text_objects") or [])
                    if isinstance(o, dict) and o.get("id")
                    and not o.get("source_missing")
                    and not o.get("joined_into")
                    and not o.get("overlap_dropped")
                    and str(o.get("id")) not in mirrors
                    and not text_object_in_preserve_region(page, o)
                ]
                if not raw_objs:
                    continue
                kept_objs, dropped_objs = filter_geometry_fragments(raw_objs)
                if dropped_objs:
                    dropped_by_page[pi] = [str(o["id"]) for o in dropped_objs]
                if not kept_objs:
                    continue
                img = None
                for obj in kept_objs:
                    reg = obj.get("region")
                    if not isinstance(reg, dict):
                        continue
                    aid = str(gid)
                    gid += 1
                    sig = _region_sig(reg)
                    meta = {
                        "aid": aid,
                        "page_index": pi,
                        "obj_id": str(obj["id"]),
                        "region": dict(reg),
                        "sig": sig,
                    }
                    all_items.append(meta)
                    ckind = str(obj.get("vision_kind") or "").strip().lower()
                    csrc = str(obj.get("source_read") or "").strip()
                    if obj.get("script_cache_sig") == sig and ckind in VALID_KINDS and (ckind in BLANK_KINDS or csrc):
                        cached_reads[aid] = ContactSheetReadItem(
                            item_id=aid,
                            kind=ckind,
                            font_style=str(obj.get("raw_font_style") or "").strip().lower(),
                            cue=str(obj.get("vision_cue") or "").strip(),
                            src=csrc,
                            role=KIND_TO_ROLE.get(ckind, "dialogue"),
                        )
                        continue
                    if img is None:
                        orig_path = validate_managed_path(page["original"], RAW_DIR / self.job.chapter_id)
                        img = read_image(orig_path)
                        if img is None:
                            all_items.pop()
                            continue
                    uncached_crops.append({
                        **meta,
                        "crop": crop_bubble_with_context(img, reg, f"#{aid} (S{pi + 1})"),
                    })
            built: list[dict] = []
            for start in range(0, len(uncached_crops), DEFAULT_BOXES_PER_SHEET):
                chunk = uncached_crops[start : start + DEFAULT_BOXES_PER_SHEET]
                jpg = build_contact_sheet([c["crop"] for c in chunk])
                built.append({
                    "sheet_num": len(built) + 1,
                    "items": [{k: v for k, v in c.items() if k != "crop"} for c in chunk],
                    "jpg": jpg,
                })
            return built, dropped_by_page, all_items, cached_reads

        sheets, dropped_by_page, all_meta, read_results = await asyncio.to_thread(_prepare_sheets)
        total_boxes = len(all_meta)
        meta_by_aid = {it["aid"]: it for it in all_meta}
        dropped_count = sum(len(v) for v in dropped_by_page.values())
        self.report["geometry_fragments_dropped"] = dropped_count
        self.report["contact_sheets_total"] = len(sheets)
        self.report["script_cache_hits"] = len(read_results)

        # Mark geometry speck fragments dropped & preserved in manifest before translation.
        if dropped_by_page:
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                for pi, drop_ids in dropped_by_page.items():
                    drop_set = set(drop_ids)
                    page = latest["pages"][pi]
                    preserves = page.setdefault("preserve_regions", [])
                    for obj in page.get("text_objects") or []:
                        if isinstance(obj, dict) and str(obj.get("id") or "") in drop_set:
                            obj["translation"] = ""
                            obj["translation_attempted"] = True
                            if isinstance(obj.get("region"), dict):
                                preserves.append(dict(obj["region"]))
                save_manifest_raw(self.job.chapter_id, latest)

        request_limit = chapter_request_limit(len(indices), max(1, len(sheets) + 3))
        ledger = self.job.request_ledger
        ledger.configure_chapter(
            budget_usd=self.settings.budget_usd,
            tracks_cost=self.provider.tracks_cost,
            cancel_check=lambda: self.job.cancel_requested,
            provider_id=self.provider.id,
            model=self.settings.model,
            total_requests=request_limit,
        )
        self.report["chapter_plan"] = {
            "batches": len(sheets),
            "sheets": len(sheets),
            "active_boxes": total_boxes,
            "cached_boxes": len(read_results),
            "request_limit": request_limit,
            "request_policy": "two_stage_contact_sheet",
            "slices": len(indices),
        }

        translator = ContactSheetTranslator(self.provider, self.settings.model)
        # Stage 1 Phase A: Parallel Vision Read-Only on uncached Contact Sheets.
        worker_limit = min(5, max(2, int(getattr(self.settings, "workers", 4) or 4)))
        gate = asyncio.Semaphore(worker_limit)
        failed_sheets: list[int] = []
        completed_sheets = 0
        retry_completed = 0
        stage1_prompt_tokens = 0
        stage1_cached_tokens = 0
        if sheets:
            self._progress(0, max(1, len(sheets)), "Đọc kịch bản Contact Sheet song song")

        def _persist_stage1_reads(chunk_items: dict[str, Any]) -> None:
            if not chunk_items:
                return
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                changed = False
                for aid, parsed_read in chunk_items.items():
                    meta = meta_by_aid.get(aid)
                    if meta is None or parsed_read is None:
                        continue
                    page = latest["pages"][meta["page_index"]]
                    obj = next(
                        (o for o in (page.get("text_objects") or []) if isinstance(o, dict) and str(o.get("id")) == meta["obj_id"]),
                        None,
                    )
                    if obj is None:
                        continue
                    if not obj.get("verified_balloon") and _is_scanlator_watermark(parsed_read.src):
                        obj["vision_kind"] = "skip"
                        obj["hallucination_blocked"] = "watermark"
                        changed = True
                        continue
                    obj["source_read"] = parsed_read.src
                    obj["vision_cue"] = parsed_read.cue
                    obj["vision_kind"] = parsed_read.kind
                    obj["typography_role"] = parsed_read.role
                    obj["script_cache_sig"] = meta["sig"]
                    if parsed_read.font_style and parsed_read.font_style in RAW_FONT_STYLE_TO_FONT:
                        obj["raw_font_style"] = parsed_read.font_style
                        if str(obj.get("font_selection_mode") or "").lower() != "user":
                            obj["font_ai_id"] = RAW_FONT_STYLE_TO_FONT[parsed_read.font_style]
                    changed = True
                if changed:
                    save_manifest_raw(self.job.chapter_id, latest)

        async def _run_read_sheet(sheet: dict, *, is_retry: bool = False, retry_total: int = 0) -> None:
            nonlocal completed_sheets, retry_completed, stage1_prompt_tokens, stage1_cached_tokens
            async with gate:
                self._check_cancel()
                if not ledger.can_send("primary"):
                    failed_sheets.append(sheet["sheet_num"])
                    return
                ids = [it["aid"] for it in sheet["items"]]
                try:
                    with request_lane("primary"):
                        ctx = copy_context()
                        res = await asyncio.to_thread(
                            ctx.run,
                            translator.read_sheet,
                            sheet["jpg"],
                            sheet_num=sheet["sheet_num"],
                            item_ids=ids,
                            api_key=self.api_key,
                        )
                    read_results.update(res.items)
                    await asyncio.to_thread(_persist_stage1_reads, res.items)
                    if isinstance(res.usage, dict):
                        stage1_prompt_tokens += int(res.usage.get("prompt_tokens") or 0)
                        stage1_cached_tokens += int(res.usage.get("cached_tokens") or 0)
                except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                    failed_sheets.append(sheet["sheet_num"])
                    _append(self.report["translate_errors"], f"Sheet {sheet['sheet_num']}: {_detail(exc)[:160]}")
                finally:
                    if is_retry:
                        retry_completed += 1
                        total = max(1, retry_total)
                        self._progress(retry_completed, total, f"Retry Contact Sheet {retry_completed}/{total}")
                    else:
                        completed_sheets += 1
                        total = max(1, len(sheets))
                        self._progress(completed_sheets, total, f"Contact Sheet {completed_sheets}/{total}")

        if sheets:
            await asyncio.gather(*(_run_read_sheet(sh) for sh in sheets))

        # Run 1 compact retry round for any missing/failed IDs from Stage 1.
        missing_meta = [it for it in all_meta if it["aid"] not in read_results]
        if missing_meta and ledger.can_send("primary"):
            def _build_retry_sheets() -> list[dict]:
                cur = self._manifest()
                cur_pages = cur.get("pages") or []
                img_cache: dict[int, Any] = {}
                retry_crops: list[dict] = []
                for it in missing_meta:
                    pi = it["page_index"]
                    if pi not in img_cache:
                        try:
                            p = validate_managed_path(cur_pages[pi]["original"], RAW_DIR / self.job.chapter_id)
                            img_cache[pi] = read_image(p)
                        except (ValueError, OSError, IndexError, KeyError):
                            img_cache[pi] = None
                    im = img_cache[pi]
                    if im is None:
                        continue
                    retry_crops.append({
                        **it,
                        "crop": crop_bubble_with_context(im, it["region"], f"#{it['aid']} (S{pi + 1})"),
                    })
                out: list[dict] = []
                for start in range(0, len(retry_crops), 8):
                    chunk = retry_crops[start : start + 8]
                    out.append({
                        "sheet_num": len(sheets) + len(out) + 1,
                        "items": [{k: v for k, v in c.items() if k != "crop"} for c in chunk],
                        "jpg": build_contact_sheet([c["crop"] for c in chunk]),
                    })
                return out

            retry_sheets = await asyncio.to_thread(_build_retry_sheets)
            if retry_sheets:
                await asyncio.gather(*(
                    _run_read_sheet(sh, is_retry=True, retry_total=len(retry_sheets))
                    for sh in retry_sheets
                ))

        # Stage 1 reads were persisted incrementally after each sheet above.

        # Stage 1.5: Pre-translation Visual Cast & Pronoun Bible. Cached bible
        # is reused only while fresh for the current content/model/prompt/
        # notes fingerprint; a stale/legacy bible is re-extracted, never
        # locked in forever.
        manifest_snapshot = self._manifest()
        manifest_pages = manifest_snapshot.get("pages") or []
        existing_setting = parse_setting(manifest_snapshot.get("setting"))
        settled_glossary = [
            {"source": str(g.get("source") or ""), "target": str(g.get("target") or "")}
            for g in (series_memory.settled_glossary(series, {}).get("terms") or [])
            if isinstance(g, dict) and g.get("source") and g.get("target")
        ]
        script_entries: list[dict[str, Any]] = []
        for it in all_meta:
            parsed_read = read_results.get(it["aid"])
            if parsed_read is None:
                continue
            script_entries.append({
                "id": it["aid"],
                "page": it["page_index"] + 1,
                "kind": parsed_read.kind,
                "cue": parsed_read.cue,
                "src": parsed_read.src,
            })

        def _bible_fingerprint(setting_value: str | None) -> str:
            # Bible fingerprint excludes the bible itself (and glossary, which
            # extract_cast_bible never sees); Stage-2 fingerprint below is the
            # full one translate_script computes, bible included.
            return contact_cache_fingerprint(
                entries=script_entries,
                model=self.settings.model,
                target_lang=self.settings.target_lang,
                setting=setting_value,
                story_notes=self.settings.story_notes or series["notes"],
                cast_bible=None,
                glossary=None,
                provider_id=self.provider.id,
            )

        cached_bible = manifest_snapshot.get("cast_bible")
        cast_bible: dict[str, Any] = {}
        if cast_bible_is_fresh(cached_bible, _bible_fingerprint(existing_setting)):
            cast_bible = dict(cached_bible)
        elif (
            existing_setting is None
            and isinstance(cached_bible, dict)
            and cast_bible_is_fresh(cached_bible, _bible_fingerprint(parse_setting(cached_bible.get("setting"))))
        ):
            # Manifest setting lost but bible stamped under its own setting.
            cast_bible = dict(cached_bible)
            existing_setting = parse_setting(cached_bible.get("setting"))
        if not cast_bible and indices and ledger.can_send("primary"):
            def _build_overview() -> bytes | None:
                valid = [pi for pi in indices if 0 <= pi < len(manifest_pages)
                         and not manifest_pages[pi].get("skipped") and manifest_pages[pi].get("original")]
                if not valid:
                    return None
                n_sample = min(8, len(valid))
                sample_idxs = [valid[int(round(i * (len(valid) - 1) / max(1, n_sample - 1)))] for i in range(n_sample)]
                page_imgs = []
                for pi in dict.fromkeys(sample_idxs):
                    try:
                        p = validate_managed_path(manifest_pages[pi]["original"], RAW_DIR / self.job.chapter_id)
                        im = read_image(p)
                        if im is not None:
                            page_imgs.append((pi + 1, im))
                    except (ValueError, OSError):
                        continue
                return build_overview_sheet(page_imgs) if page_imgs else None

            try:
                overview_jpg = await asyncio.to_thread(_build_overview)
                if overview_jpg:
                    with request_lane("primary"):
                        ctx = copy_context()
                        cast_bible = await asyncio.to_thread(
                            ctx.run,
                            translator.extract_cast_bible,
                            overview_jpg,
                            api_key=self.api_key,
                            target_lang=self.settings.target_lang,
                            story_notes=self.settings.story_notes or series["notes"],
                            existing_setting=existing_setting,
                        )
                    if cast_bible:
                        # Stamp under the setting the next run will see, so a
                        # first-run bible (existing_setting=None) stays fresh
                        # once its detected setting is persisted.
                        cast_bible = stamp_cast_bible(
                            cast_bible,
                            _bible_fingerprint(existing_setting or parse_setting(cast_bible.get("setting"))),
                        )
                    if parse_setting(cast_bible.get("setting")) and not existing_setting:
                        existing_setting = parse_setting(cast_bible.get("setting"))
                    if cast_bible:
                        with get_manifest_lock(self.job.chapter_id):
                            latest = load_manifest_raw(self.job.chapter_id)
                            latest["cast_bible"] = cast_bible
                            save_manifest_raw(self.job.chapter_id, latest)
            except (HTTPException, RuntimeError, ValueError, OSError):
                cast_bible = {}
        if cast_bible:
            self.report["cast_bible"] = cast_bible
        if not existing_setting:
            existing_setting = await self._ensure_chapter_setting(
                indices, manifest_pages, ledger,
            )
        # Stage 2: Text-Only Full-Script Translation in one coherent chapter sweep.
        detected_setting = existing_setting
        script_res = ScriptTranslateResult(
            setting=existing_setting or "modern",
            person_names_verbatim=(),
            cast=(),
            pairs=(),
            glossary=tuple(settled_glossary),
            translations={},
            speakers={},
            missing_ids=frozenset(),
        )
        # Skip Stage 2 only if every non-blank entry already has a persisted
        # translation cached under the exact current fingerprint (content/
        # model/prompt/notes/setting/bible/glossary). Legacy cache without a
        # fingerprint never skips. This must mirror translate_script's inputs.
        current_cache_fingerprint = contact_cache_fingerprint(
            entries=script_entries,
            model=self.settings.model,
            target_lang=self.settings.target_lang,
            setting=existing_setting,
            story_notes=self.settings.story_notes or series["notes"],
            cast_bible=cast_bible or None,
            glossary=settled_glossary or None,
            provider_id=self.provider.id,
        )
        existing_translations: dict[str, str] = {}
        stored_target_lang = str(manifest_snapshot.get("translation_target_lang") or "").strip().lower()
        target_lang_matches = (not stored_target_lang) or (stored_target_lang == str(self.settings.target_lang or "").strip().lower())
        all_already_translated = bool(script_entries) and target_lang_matches
        if all_already_translated:
            for entry in script_entries:
                if str(entry.get("kind") or "").lower() in BLANK_KINDS:
                    continue
                meta = meta_by_aid.get(entry["id"])
                if meta is None:
                    all_already_translated = False
                    break
                page = manifest_pages[meta["page_index"]]
                obj = next(
                    (o for o in (page.get("text_objects") or []) if isinstance(o, dict) and str(o.get("id")) == meta["obj_id"]),
                    None,
                )
                tr = str((obj or {}).get("translation") or "").strip()
                if not tr:
                    all_already_translated = False
                    break
                existing_translations[entry["id"]] = tr

        if contact_stage2_skip_allowed(
            manifest_snapshot.get("contact_cache_fingerprint"),
            current_cache_fingerprint,
            all_translated=all_already_translated,
        ):
            self.report["stage2_skipped_cached"] = True
            self.report["contact_cache_fingerprint"] = current_cache_fingerprint
            self.report["translated"] = len(existing_translations)
            self.report["chapter_unchecked_slices"] = []
            self.report["chapter_recovery_pending"] = []
            self._progress(max(1, len(sheets)), max(1, len(sheets)), "Đã có sẵn bản dịch toàn chapter (bỏ qua dịch lại)")
            return
        elif script_entries and ledger.can_send("primary"):
            self._progress(max(1, len(sheets)), max(1, len(sheets)), "Dịch trọn mạch kịch bản toàn chapter")
            series_scope = str(series.get("id") or self.job.chapter_id).strip()
            series_cache_key = f"manga:s2:{series_scope}:{self.settings.target_lang}"
            try:
                with request_lane("primary"):
                    ctx = copy_context()
                    script_res = await asyncio.to_thread(
                        ctx.run,
                        translator.translate_script,
                        script_entries,
                        api_key=self.api_key,
                        target_lang=self.settings.target_lang,
                        setting=existing_setting,
                        story_notes=self.settings.story_notes or series["notes"],
                        cast_bible=cast_bible or None,
                        glossary=settled_glossary or None,
                        series_cache_key=series_cache_key,
                    )
                if not detected_setting and script_res.setting:
                    detected_setting = script_res.setting
                self.report["person_names_verbatim"] = list(script_res.person_names_verbatim)
                self.report["pronoun_map"] = list(script_res.cast)
                self.report["script_pairs"] = list(script_res.pairs)
            except (HTTPException, RuntimeError, ValueError, OSError) as exc:
                _append(self.report["translate_errors"], f"Dịch kịch bản: {_detail(exc)[:160]}")
        stage2_prompt_tokens = int((script_res.usage or {}).get("prompt_tokens") or 0)
        stage2_cached_tokens = int((script_res.usage or {}).get("cached_tokens") or 0)
        total_pt = stage1_prompt_tokens + stage2_prompt_tokens
        total_cached = stage1_cached_tokens + stage2_cached_tokens
        self.report["prompt_cache"] = {
            "stage1_prompt_tokens": stage1_prompt_tokens,
            "stage1_cached_tokens": stage1_cached_tokens,
            "stage2_prompt_tokens": stage2_prompt_tokens,
            "stage2_cached_tokens": stage2_cached_tokens,
            "prompt_tokens": total_pt,
            "cached_tokens": total_cached,
            "hit_pct": round((total_cached / total_pt) * 100.0, 1) if total_pt > 0 else 0.0,
        }
        learned_glossary = list(script_res.glossary)

        # Commit translations + roles + preserve raw art for blanked SFX/ads/fragments.
        art_preserve_by_page: dict[int, list[dict]] = {}
        translated_regions_by_page: dict[int, list[dict]] = {}
        uncleaned_proposals_by_page: dict[int, list[dict]] = {}
        translated_count = 0
        blank_count = 0
        touched_pages: set[int] = set()
        unchecked_aids: set[str] = set()
        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            if detected_setting and parse_setting(latest.get("setting")) is None:
                latest["setting"] = detected_setting
            if script_res.translations:
                latest["translation_target_lang"] = self.settings.target_lang
                if not script_res.missing_ids:
                    final_setting = parse_setting(latest.get("setting")) or existing_setting
                    final_fp = contact_cache_fingerprint(
                        entries=script_entries,
                        model=self.settings.model,
                        target_lang=self.settings.target_lang,
                        setting=final_setting,
                        story_notes=self.settings.story_notes or series["notes"],
                        cast_bible=cast_bible or None,
                        glossary=settled_glossary or None,
                        provider_id=self.provider.id,
                    )
                    latest["contact_cache_fingerprint"] = final_fp
                    self.report["contact_cache_fingerprint"] = final_fp
            raw_cache_cs: dict[int, object] = {}
            for aid, meta in meta_by_aid.items():
                pi = meta["page_index"]
                page = latest["pages"][pi]
                obj = next(
                    (o for o in (page.get("text_objects") or []) if isinstance(o, dict) and str(o.get("id")) == meta["obj_id"]),
                    None,
                )
                if obj is None:
                    continue
                parsed_read = read_results.get(aid)
                if parsed_read is None:
                    unchecked_aids.add(aid)
                    continue
                final_vi = str(script_res.translations.get(aid) or "").strip()
                hall_reason = _hallucination_or_watermark_reason(
                    self.job.chapter_id, pi, obj, page, parsed_read.src, final_vi, raw_cache_cs,
                )
                if parsed_read.kind in BLANK_KINDS or hall_reason:
                    obj["translation"] = ""
                    obj["translation_attempted"] = True
                    obj["typography_role"] = parsed_read.role
                    if hall_reason:
                        obj["hallucination_blocked"] = hall_reason
                        self.report["hallucinations_blocked"] = int(self.report.get("hallucinations_blocked") or 0) + 1
                    elif parsed_read.src:
                        obj["source_read"] = parsed_read.src
                    blank_count += 1
                    # Never paste raw foreign dialogue back into a verified speech bubble if misclassified as fragment.
                    if isinstance(obj.get("region"), dict) and not (
                        obj.get("verified_balloon") and parsed_read.kind == "fragment"
                    ):
                        art_preserve_by_page.setdefault(pi, []).append(dict(obj["region"]))
                    continue
                if aid not in script_res.translations:
                    unchecked_aids.add(aid)
                    continue
                if not final_vi:
                    obj["translation"] = ""
                    obj["translation_attempted"] = True
                    obj["typography_role"] = parsed_read.role
                    blank_count += 1
                    if isinstance(obj.get("region"), dict) and not obj.get("verified_balloon"):
                        art_preserve_by_page.setdefault(pi, []).append(dict(obj["region"]))
                    continue
                obj["translation"] = final_vi
                obj["auto_translation"] = final_vi
                clear_resolved_untranslated(obj)
                obj["translation_source"] = self.provider.id
                obj["translation_model"] = self.settings.model
                if parsed_read.src:
                    obj["source_read"] = parsed_read.src
                obj["translation_input_text"] = str(obj.get("source_read") or obj.get("ocr_text") or "").strip()
                sp = script_res.speakers.get(aid) or ""
                if sp:
                    obj["speaker"] = sp
                obj["typography_role"] = parsed_read.role
                if parsed_read.font_style and parsed_read.font_style in RAW_FONT_STYLE_TO_FONT:
                    obj["raw_font_style"] = parsed_read.font_style
                    if str(obj.get("font_selection_mode") or "").lower() != "user":
                        obj["font_ai_id"] = RAW_FONT_STYLE_TO_FONT[parsed_read.font_style]
                translated_count += 1
                touched_pages.add(pi)
                if isinstance(obj.get("region"), dict):
                    translated_regions_by_page.setdefault(pi, []).append(dict(obj["region"]))
                # Sync clean <-> render: if any source_box was a text_proposal skipped at clean
                # (safe_to_inpaint is False) but LLM confirmed and translated it, queue targeted inpaint.
                page_boxes_by_id = {
                    str(b.get("id")): b for b in (page.get("boxes") or [])
                    if isinstance(b, dict) and b.get("id")
                }
                for ref in (obj.get("source_boxes") or []):
                    sb = page_boxes_by_id.get(str(ref))
                    if sb is not None and sb.get("safe_to_inpaint") is False and not sb.get("removed"):
                        uncleaned_proposals_by_page.setdefault(pi, []).append({
                            "id": str(ref),
                            "x1": sb["x1"], "y1": sb["y1"], "x2": sb["x2"], "y2": sb["y2"],
                        })
            for pi in touched_pages:
                invalidate_page_render(latest, pi)
            self.report["translated"] = translated_count
            self.report["intentional_blanks"] = blank_count
            self.report["chapter_unchecked_slices"] = sorted({
                meta_by_aid[aid]["page_index"] + 1
                for aid in unchecked_aids
                if aid in meta_by_aid
            })
            self.report["chapter_recovery_pending"] = []
            record_chapter_coverage(latest, self.report)
            save_manifest_raw(self.job.chapter_id, latest)

        for pi, proposal_rects in uncleaned_proposals_by_page.items():
            try:
                await asyncio.to_thread(_inpaint_proposal_regions, self.job.chapter_id, pi, proposal_rects, pipeline)
            except (ValueError, RuntimeError, OSError):
                pass

        for pi, regions in art_preserve_by_page.items():
            active_regs = translated_regions_by_page.get(pi) or []
            overlapping = [r for r in regions if _region_overlaps_any(r, active_regs)]
            isolated = [r for r in regions if not _region_overlaps_any(r, active_regs)]
            if isolated:
                try:
                    await asyncio.to_thread(_fast_paste_preserve_page, self.job.chapter_id, pi, isolated)
                except (ValueError, RuntimeError, OSError):
                    overlapping.extend(isolated)
            if overlapping:
                try:
                    await asyncio.to_thread(pipeline.preserve_and_reinpaint, self.job.chapter_id, pi, overlapping)
                except (ValueError, RuntimeError, OSError):
                    pass

        await self._sync_seams()
        raw_cast_chars = (cast_bible or {}).get("characters") if isinstance(cast_bible, dict) else None
        learned_names = glossary_names_from_cast(raw_cast_chars, learned_glossary)
        self.report["glossary"] = {"names": learned_names, "terms": learned_glossary}
        summary = ledger.snapshot()
        self.report["chapter_requests_used"] = summary["admitted_requests"]
        self.report["chapter_requests_remaining"] = summary["remaining_requests"]
        self.job.cost_usd = summary["total_cost_usd"] if summary["requests"] else 0.0
        self._progress(len(indices), max(1, len(indices)), f"Hoàn tất Contact Sheet · {translated_count} vùng đã dịch")

    async def chapter_waterfall_translate(self):
        """Waterfall V2.5 + Hybrid Agent Session (L0->L5) chapter translation."""
        import threading
        from contextvars import copy_context
        from app import series_memory
        from app.ai_mode.checkpoint import expire_waterfall_state, load_waterfall_state, save_waterfall_state
        from app.ai_mode.job import _append, _detail
        from app.ai_mode.seams import seam_mirror_ids
        from app.config import PROCESSED_DIR, RAW_DIR
        from app.dependencies import pipeline
        from app.detector.boxes import BubbleBox
        from app.editorial_gate import record_chapter_coverage
        from app.image_io import read_image, write_image
        from app.manifest_utils import (
            get_manifest_lock,
            invalidate_page_render,
            load_manifest_raw,
            save_manifest_raw,
        )
        from app.ocr.language_detect import site_language_hint
        from app.security import validate_managed_path
        from app.text_objects import clear_resolved_untranslated, ensure_page_text_objects
        from app.translation.context import ChapterMemory
        from app.translation.retrieval import protected_glossary_sources
        from app.translation.prompts import parse_setting
        from app.translation.waterfall_session import (
            KIND_TO_TYPOGRAPHY_ROLE,
            L1_GRID_BATCH_SIZE,
            L2_MAX_PAGES_PER_CALL,
            L4_TURN_SIZE,
            L5_CHUNK_SIZE,
            WaterfallSessionClient,
            dedup_chapter_items,
        )

        manifest = self._manifest()
        source = manifest.get("source_lang") or site_language_hint(manifest.get("source_url")) or "auto"
        self.report["source_lang"] = source
        self.report["execution_mode"] = "waterfall"
        self.report["secondary_translation_policy"] = "waterfall_v2_5_hybrid_agent"
        self.report["polish_policy"] = "l5_fewshot_qa_fork"
        indices = self._active_pages()

        key = series_memory.series_key(self.settings.url)
        series = self._series = series_memory.load(key)
        self._memory = ChapterMemory(
            self.settings.story_notes or series["notes"],
            series_memory.settled_glossary(series, {}),
            protected_sources=protected_glossary_sources({}, series.get("manual_keys")),
        )
        for entry in series["characters"]:
            self._memory.characters[entry["name"]] = entry["note"]

        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            record_chapter_coverage(latest, {"chapter_unchecked_slices": [i + 1 for i in indices]})
            for index in indices:
                latest["pages"][index].pop("chapter_coverage_approved_render_revision", None)
                ensure_page_text_objects(latest["pages"][index])
            if series.get("typography"):
                for page in latest.get("pages", []):
                    page["typography_prior"] = series["typography"]
            save_manifest_raw(self.job.chapter_id, latest)

        from app.pipelines import resolve_pipeline_profile

        profile = resolve_pipeline_profile(manifest)
        self._slice_total = len(manifest.get("pages") or [])
        await asyncio.to_thread(self._join_stacked_lines, indices)
        if profile.use_shared_seam:
            await self._create_seam_mirrors()

        # Phase 0 (L0): Local CV + stitch_core + IoU deduplication (0 AI tokens)
        cur_manifest = self._manifest()
        cur_pages = cur_manifest.get("pages") or []
        seam_mirrors_by_page = (
            {pi: seam_mirror_ids(cur_manifest, pi) for pi in indices}
            if profile.use_shared_seam
            else {}
        )
        items, dropped_by_page, l0_stats = await asyncio.to_thread(
            dedup_chapter_items,
            cur_pages,
            indices,
            seam_mirrors_by_page=seam_mirrors_by_page,
            reading_order=profile.reading_order,
        )
        self.report["waterfall_l0"] = l0_stats
        self.report["geometry_fragments_dropped"] = sum(len(v) for v in dropped_by_page.values())

        if dropped_by_page:
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                for pi, oids in dropped_by_page.items():
                    oid_set = set(oids)
                    for obj in latest["pages"][pi].get("text_objects") or []:
                        if isinstance(obj, dict) and str(obj.get("id")) in oid_set:
                            obj["translation"] = ""
                            obj["translation_attempted"] = True
                            obj["vision_kind"] = "fragment"
                            obj["typography_role"] = "sfx"
                save_manifest_raw(self.job.chapter_id, latest)

        # Configure shared RequestLedger with enough headroom for Waterfall micro-calls.
        ledger = self.job.request_ledger
        est_l1 = max(1, math.ceil(len(items) / L1_GRID_BATCH_SIZE))
        est_l2 = max(1, math.ceil(len(indices) / L2_MAX_PAGES_PER_CALL))
        est_l4 = max(1, math.ceil(len(items) / L4_TURN_SIZE))
        est_l5 = max(1, math.ceil(len(items) / L5_CHUNK_SIZE))
        planned_calls = est_l1 + est_l2 + est_l4 + est_l5 + 10
        if ledger._limits is None:
            ledger.configure_chapter(
                budget_usd=self.settings.budget_usd,
                tracks_cost=self.provider.tracks_cost,
                cancel_check=lambda: self.job.cancel_requested,
                provider_id=self.provider.id,
                model=self.settings.model,
                total_requests=chapter_request_limit(len(indices), planned_calls),
            )

        if not items:
            with get_manifest_lock(self.job.chapter_id):
                latest = load_manifest_raw(self.job.chapter_id)
                self.report["translated"] = 0
                self.report["chapter_unchecked_slices"] = []
                self.report["chapter_recovery_pending"] = []
                record_chapter_coverage(latest, self.report)
                save_manifest_raw(self.job.chapter_id, latest)
            self._progress(len(indices), max(1, len(indices)), "Không có vùng chữ cần dịch")
            return

        # Thread-safe lazy image loader for L1/L2/peek_page
        img_lock = threading.Lock()
        img_cache: dict[int, Any] = {}

        def _load_page_image(pi: int):
            with img_lock:
                if pi in img_cache:
                    return img_cache[pi]
            try:
                orig_rel = cur_pages[pi].get("original")
                if not orig_rel:
                    return None
                orig_path = validate_managed_path(orig_rel, RAW_DIR / self.job.chapter_id)
                im = read_image(orig_path)
            except (ValueError, OSError, IndexError, KeyError):
                im = None
            with img_lock:
                img_cache[pi] = im
            return im

        settled_glossary = [
            {"source": str(g.get("source") or ""), "target": str(g.get("target") or "")}
            for g in (series_memory.settled_glossary(series, {}).get("terms") or [])
            if isinstance(g, dict) and g.get("source") and g.get("target")
        ]
        existing_setting = parse_setting(cur_manifest.get("setting"))
        saved_state = await asyncio.to_thread(load_waterfall_state, self.job.chapter_id)

        client = WaterfallSessionClient(
            self.provider,
            self.settings.model,
            self.api_key,
            target_lang=self.settings.target_lang,
            workers=max(1, min(6, int(self.settings.workers or 4))),
            cancel_check=lambda: self.job.cancel_requested,
            progress_cb=lambda done, total, detail: self._progress(done, total, detail),
            checkpoint_save_cb=lambda st: save_waterfall_state(self.job.chapter_id, st),
            # Checkpoint expiry runs strictly AFTER save_manifest_raw commits below
            # so a crash during manifest save never loses paid L1-L5 work.
            checkpoint_clear_cb=None,
            mask_l1_siblings=profile.mask_l1_sibling_regions,
        )

        with request_lane("primary"):
            ctx = copy_context()
            wf_res = await asyncio.to_thread(
                ctx.run,
                client.run_chapter,
                items,
                image_loader=_load_page_image,
                dropped_by_page=dropped_by_page,
                story_notes=self.settings.story_notes or series["notes"],
                existing_setting=existing_setting,
                series_characters=dict(self._memory.characters) or None,
                series_glossary=settled_glossary or None,
                checkpoint_state=saved_state,
            )

        for err_msg in wf_res.errors:
            _append(self.report["translate_errors"], err_msg)
        self.report["waterfall_blockers"] = list(wf_res.blockers)

        # Commit Waterfall translations, roles, speakers, and skip dispositions to manifest.
        spk_map = (wf_res.director.get("speaker_map") or {}) if isinstance(wf_res.director, dict) else {}
        art_preserve_by_page: dict[int, list[dict]] = {}
        translated_regions_by_page: dict[int, list[dict]] = {}
        uncleaned_proposals_by_page: dict[int, list[dict]] = {}
        translated_count = 0
        blank_count = 0
        touched_pages: set[int] = set()
        unchecked_pages: set[int] = set()

        with get_manifest_lock(self.job.chapter_id):
            latest = load_manifest_raw(self.job.chapter_id)
            if parse_setting(wf_res.setting) and parse_setting(latest.get("setting")) is None:
                latest["setting"] = parse_setting(wf_res.setting)
            if wf_res.director:
                latest["cast_bible"] = {
                    k: wf_res.director[k]
                    for k in ("setting", "characters", "address_matrix", "glossary")
                    if k in wf_res.director
                }
            latest["translation_target_lang"] = self.settings.target_lang

            raw_cache_wf: dict[int, object] = {}
            for it in wf_res.items:
                pi = it.page_index
                page = latest["pages"][pi]
                obj = next(
                    (o for o in (page.get("text_objects") or []) if isinstance(o, dict) and str(o.get("id")) == it.obj_id),
                    None,
                )
                if obj is None:
                    continue
                role = KIND_TO_TYPOGRAPHY_ROLE.get(it.kind, "dialogue")
                hall_reason = _hallucination_or_watermark_reason(
                    self.job.chapter_id, pi, obj, page, it.raw_text, it.vi_text, raw_cache_wf,
                )
                if it.kind == "skip" or not it.raw_text or hall_reason:
                    if not it.l1_done and not hall_reason:
                        unchecked_pages.add(pi + 1)
                        continue
                    obj["translation"] = ""
                    obj["translation_attempted"] = True
                    obj["vision_kind"] = "fragment" if obj.get("verified_balloon") else "sfx"
                    obj["typography_role"] = "sfx"
                    if hall_reason:
                        obj["hallucination_blocked"] = hall_reason
                        self.report["hallucinations_blocked"] = int(self.report.get("hallucinations_blocked") or 0) + 1
                    blank_count += 1
                    if isinstance(obj.get("region"), dict) and not obj.get("verified_balloon"):
                        art_preserve_by_page.setdefault(pi, []).append(dict(obj["region"]))
                    continue
                if not it.vi_text:
                    unchecked_pages.add(pi + 1)
                    continue
                obj["translation"] = it.vi_text
                obj["auto_translation"] = it.vi_text
                clear_resolved_untranslated(obj)
                obj["translation_source"] = self.provider.id
                obj["translation_model"] = self.settings.model
                obj["source_read"] = it.raw_text
                obj["translation_input_text"] = str(it.raw_text or obj.get("ocr_text") or "").strip()
                obj["vision_kind"] = it.kind
                obj["typography_role"] = role
                if str(obj.get("font_selection_mode") or "").lower() != "user":
                    obj["font_selection_mode"] = "auto"
                    obj.pop("font_ai_id", None)
                sp = str(spk_map.get(str(it.seq)) or it.spk or "").strip()
                if sp and sp != "?":
                    obj["speaker"] = sp
                translated_count += 1
                touched_pages.add(pi)
                if isinstance(obj.get("region"), dict):
                    translated_regions_by_page.setdefault(pi, []).append(dict(obj["region"]))
                page_boxes_by_id = {
                    str(b.get("id")): b for b in (page.get("boxes") or [])
                    if isinstance(b, dict) and b.get("id")
                }
                for ref in (obj.get("source_boxes") or []):
                    sb = page_boxes_by_id.get(str(ref))
                    if sb is not None and sb.get("safe_to_inpaint") is False and not sb.get("removed"):
                        uncleaned_proposals_by_page.setdefault(pi, []).append({
                            "id": str(ref),
                            "x1": sb["x1"], "y1": sb["y1"], "x2": sb["x2"], "y2": sb["y2"],
                        })

            for pi in touched_pages:
                invalidate_page_render(latest, pi)
            self.report["setting"] = wf_res.setting
            self.report["translated"] = translated_count
            self.report["intentional_blanks"] = blank_count
            self.report["chapter_unchecked_slices"] = sorted(unchecked_pages)
            self.report["chapter_recovery_pending"] = []
            record_chapter_coverage(latest, self.report)
            save_manifest_raw(self.job.chapter_id, latest)

        if not wf_res.errors and not self.job.cancel_requested:
            await asyncio.to_thread(expire_waterfall_state, self.job.chapter_id)

        for pi, proposal_rects in uncleaned_proposals_by_page.items():
            try:
                await asyncio.to_thread(_inpaint_proposal_regions, self.job.chapter_id, pi, proposal_rects, pipeline)
            except (ValueError, RuntimeError, OSError):
                pass

        for pi, regions in art_preserve_by_page.items():
            active_regs = translated_regions_by_page.get(pi) or []
            overlapping = [r for r in regions if _region_overlaps_any(r, active_regs)]
            isolated = [r for r in regions if not _region_overlaps_any(r, active_regs)]
            if isolated:
                try:
                    await asyncio.to_thread(_fast_paste_preserve_page, self.job.chapter_id, pi, isolated)
                except (ValueError, RuntimeError, OSError):
                    overlapping.extend(isolated)
            if overlapping:
                try:
                    await asyncio.to_thread(pipeline.preserve_and_reinpaint, self.job.chapter_id, pi, overlapping)
                except (ValueError, RuntimeError, OSError):
                    pass

        await self._sync_seams()

        # Sync learned cast/glossary/addressing back into ChapterMemory & report.
        director = wf_res.director if isinstance(wf_res.director, dict) else {}
        dir_chars = director.get("characters") if isinstance(director.get("characters"), dict) else {}
        dir_addr = director.get("address_matrix") if isinstance(director.get("address_matrix"), dict) else {}
        dir_gloss = director.get("glossary") if isinstance(director.get("glossary"), dict) else {}
        if self._memory is not None:
            for cname, cnote in dir_chars.items():
                if str(cname).strip() and str(cnote).strip():
                    self._memory.characters[str(cname).strip()] = str(cnote).strip()
        learned_terms = [
            {"source": str(k).strip(), "target": str(v).strip()}
            for k, v in dir_gloss.items()
            if str(k).strip() and str(v).strip()
        ]
        learned_names = glossary_names_from_cast(dir_chars, learned_terms)
        self.report["glossary"] = {"names": learned_names, "terms": learned_terms}
        self.report["characters"] = [{"name": str(k), "note": str(v)} for k, v in dir_chars.items()]
        self.report["address"] = [{"pair": str(k), "pronouns": str(v)} for k, v in dir_addr.items()]
        self.report["prompt_cache"] = wf_res.prompt_cache
        self.report["waterfall"] = {
            "blockers": list(wf_res.blockers),
            "peek_pages": [p + 1 for p in wf_res.peek_pages],
            "l5_fixes": len(wf_res.applied_fixes),
            "l5_fix_samples": list(wf_res.applied_fixes.items())[:10],
            "stages": wf_res.stage_stats,
        }
        summary = ledger.snapshot()
        self.report["chapter_requests_used"] = summary["admitted_requests"]
        self.report["chapter_requests_remaining"] = summary["remaining_requests"]
        self.job.cost_usd = summary["total_cost_usd"] if summary["requests"] else 0.0
        if self.provider.tracks_cost:
            self.report["chapter_budget_exceeded"] = ledger.known_cost() > self.settings.budget_usd + 1e-12
        self._progress(
            len(indices),
            max(1, len(indices)),
            f"Hoàn tất Thác nước V2.5 · {translated_count} vùng đã dịch · {len(wf_res.applied_fixes)} sửa lỗi L5",
        )
