"""Academy Veteran ch1 system-trace fixes (2026-12-30).

Four root mechanisms from worker-a/b/c trace:
1. Seam-mirror repaint called apply_review_fixes during translate, before
   the clean stage exists -> 10 guaranteed-fail translate_errors.
2. No blocker ledger: retained_ink duplicates, fit subset of finish/layout,
   coverage+zero_box double count, waterfall error copied into 3 keys.
3. Non-story credits/watermark/title generated fake untranslated/missing.
4. Residue blockers carried confidence=0.0/semantic=null while the reason
   claimed "high-confidence" (annulus regions never join their box).
"""
import asyncio
import contextlib

import pytest


# ---------------------------------------------------------------- seam defer
def _seam_manifest():
    top = {
        "source_page": 0,
        "stitch_core": {"source_y1": 0, "core_source_y1": 0, "core_source_y2": 2103,
                        "core_y1": 0, "core_y2": 2103},
        "boxes": [{"id": "box_89", "x1": 89, "y1": 2698, "x2": 779, "y2": 2871,
                   "overlap_context_only": True}],
        "text_objects": [],
        # Fresh chapter: clean stage has not run yet.
        "clean": None,
        "process_required": True,
    }
    bottom = {
        "source_page": 0,
        "stitch_core": {"source_y1": 1335, "core_source_y1": 2103, "core_source_y2": 6083,
                        "core_y1": 768, "core_y2": 4748},
        "boxes": [],
        "text_objects": [{
            "id": "text_ca3c",
            "region": {"x1": 26, "y1": 1310, "x2": 809, "y2": 1803},
            "translation": "Trọng tâm của sức mạnh Võ Lâm Minh.",
            "ocr_text": "owner",
        }],
        "clean": None,
        "process_required": True,
    }
    return {"pages": [top, bottom]}


def _runner(monkeypatch, manifest):
    import app.ai_mode.job as jobmod

    @contextlib.contextmanager
    def fake_lock(chapter_id):
        yield

    monkeypatch.setattr(jobmod, "get_manifest_lock", fake_lock)
    monkeypatch.setattr(jobmod, "load_manifest_raw", lambda chapter_id: manifest)
    monkeypatch.setattr(jobmod, "save_manifest_raw", lambda chapter_id, m: None)
    runner = jobmod.AIModeRunner.__new__(jobmod.AIModeRunner)

    class FakeJob:
        chapter_id = "seam-chapter"

    runner.job = FakeJob()
    runner.report = {"translate_errors": [], "qc_errors": [], "seam_mirrors_created": 0}
    return runner


def test_seam_mirror_creation_before_clean_records_pending_not_error(monkeypatch):
    import app.ai_mode.job as jobmod

    manifest = _seam_manifest()
    runner = _runner(monkeypatch, manifest)
    calls = []
    monkeypatch.setattr(jobmod, "pipeline_fix",
                        lambda *a: calls.append(a) or (_ for _ in ()).throw(
                            ValueError("Page must be active and processed before review fixes")))
    created = asyncio.run(runner._create_seam_mirrors())
    assert created == [(0, "text_89")]
    assert calls == [], "repaint must not run before the clean stage"
    assert runner.report["translate_errors"] == []
    page = manifest["pages"][0]
    assert page.get("seam_mirror_repaint_pending") == [[89, 2698, 779, 2871]]
    mirror = page["text_objects"][0]
    assert mirror.get("seam_repaint_pending") is True


def test_pending_seam_repaint_applies_after_clean_and_clears(monkeypatch):
    import app.ai_mode.job as jobmod

    manifest = _seam_manifest()
    runner = _runner(monkeypatch, manifest)
    asyncio.run(runner._create_seam_mirrors())
    # Clean stage finishes.
    manifest["pages"][0]["clean"] = "clean_000.png"
    manifest["pages"][0]["process_required"] = False
    calls = []
    monkeypatch.setattr(jobmod, "pipeline_fix",
                        lambda cid, pi, rects: calls.append((cid, pi, rects)))
    applied = asyncio.run(runner._apply_pending_seam_repaints())
    assert applied == [0]
    assert calls == [("seam-chapter", 0, [(89, 2698, 779, 2871)])]
    page = manifest["pages"][0]
    assert not page.get("seam_mirror_repaint_pending")
    mirror = page["text_objects"][0]
    assert mirror.get("seam_repaint_done") is True
    assert not mirror.get("seam_repaint_pending")
    assert runner.report["qc_errors"] == []


def test_pending_seam_repaint_waits_when_page_still_not_clean(monkeypatch):
    import app.ai_mode.job as jobmod

    manifest = _seam_manifest()
    runner = _runner(monkeypatch, manifest)
    asyncio.run(runner._create_seam_mirrors())
    calls = []
    monkeypatch.setattr(jobmod, "pipeline_fix", lambda *a: calls.append(a))
    applied = asyncio.run(runner._apply_pending_seam_repaints())
    assert applied == []
    assert calls == []
    assert manifest["pages"][0].get("seam_mirror_repaint_pending")
    assert runner.report["qc_errors"] == [], "not-yet-clean is not an error"


def test_legacy_seam_mirror_without_pending_marker_is_queued_once(monkeypatch):
    # ch1 mirrors were created by the old code: no pending field, repaint
    # guaranteed-failed. A rerun must queue them instead of losing the erase.
    manifest = _seam_manifest()
    manifest["pages"][0]["text_objects"] = [{
        "id": "text_89", "region": {"x1": 89, "y1": 2698, "x2": 779, "y2": 2871},
        "source_boxes": ["box_89"], "translation": "", "auto_generated": True,
        "seam_owner": {"page": 1, "id": "text_ca3c"},
    }]
    runner = _runner(monkeypatch, manifest)
    asyncio.run(runner._create_seam_mirrors())
    assert manifest["pages"][0].get("seam_mirror_repaint_pending") == [[89, 2698, 779, 2871]]
    assert runner.report["translate_errors"] == []


# ------------------------------------------------------------------- ledger
def _finish_page(objects, **kw):
    page = {"rendered": True, "clean_revision": 1, "render_revision": 1,
            "rendered_clean_revision": 1, "text_objects": objects}
    page.update(kw)
    return page


def test_finish_retained_ink_deduped_per_object():
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "text_a", "translation": "Xin chào", "region": {"x1": 0, "y1": 0, "x2": 9, "y2": 9}}
    page = _finish_page([obj], residue_regions=[
        {"x1": 0, "y1": 0, "x2": 9, "y2": 9, "box_id": "box_a", "reason": "retained_source_ink"},
        {"x1": 0, "y1": 9, "x2": 9, "y2": 12, "box_id": "box_a",
         "reason": "retained_source_ink_outside_box", "retained_pixels": 40, "edge": "bottom"},
        {"x1": 0, "y1": 0, "x2": 9, "y2": 9, "box_id": "box_a", "reason": "retained_source_ink"},
    ])
    retained = [b for b in page_finish_blockers(page, 0) if b["kind"] == "retained_source_ink"]
    assert len(retained) == 1
    assert retained[0]["residue_entries"] == 3
    assert set(retained[0]["residue_reasons"]) == {
        "retained_source_ink", "retained_source_ink_outside_box"}


def test_coverage_zero_box_counts_once():
    from app.editorial_gate import editorial_preflight, record_chapter_coverage

    page = {"boxes": [], "text_objects": [], "detection_issues": ["content_heavy_zero_box"],
            "rendered": True, "render_revision": 1}
    manifest = {"pages": [page]}
    record_chapter_coverage(manifest, {"chapter_unchecked_slices": []})
    kinds = [b["kind"] for b in editorial_preflight(manifest)["blockers"]]
    assert kinds == ["content_heavy_zero_box"]


def test_blocker_ledger_dedups_across_systems():
    from app.blocker_ledger import build_blocker_ledger

    report = {
        "editorial_blocker_details": [
            {"kind": "untranslated_object", "page_index": 0, "object_id": "text_a"},
            {"kind": "post_inpaint_text_residue", "page_index": 0, "object_id": "text_b",
             "box_id": "box_b"},
            {"kind": "chapter_coverage_unchecked", "page_index": 2},
            {"kind": "content_heavy_zero_box", "page_index": 2},
        ],
        "finish_blockers": [
            {"kind": "dialogue_missing_translation", "page_index": 0, "object_id": "text_a"},
            {"kind": "retained_source_ink", "page_index": 0, "object_id": "text_b"},
            {"kind": "render_fit", "page_index": 1, "object_id": "text_c", "reason": "balloon_overset"},
            {"kind": "process_required", "page_index": 3, "reason": "page_not_processed"},
            {"kind": "title_policy_pending", "page_index": 4, "object_id": "text_t"},
        ],
        "render_layout_details": [
            {"page": 2, "id": "text_c", "issue_type": "balloon_overset", "reason": "overset"},
            {"page": 4, "id": "text_d", "issue_type": "uncleaned_source_box", "reason": "uncleaned"},
        ],
        "render_fit_blockers": 1,
        "translate_errors": ["stage error"],
        "waterfall_blockers": ["Pass 1: 1 box unreadable (seq 189)"],
        "chapter_unchecked_slices": [3],
        "chapter_local_qc_pending": [1, 2, 3],
    }
    ledger = build_blocker_ledger(report)
    # unique blockers: missing a, retained b, fit c, uncleaned d (render_fit),
    # coverage p2, process p3, translate stage error, waterfall error = 8.
    # Title is policy-pending, qc pending is a queue, neither inflates count.
    assert ledger["unique_blocker_count"] == 8
    assert ledger["policy_pending_count"] == 1
    assert ledger["queue_count"] == 3
    by_root = ledger["by_root_kind"]
    assert by_root["missing_translation"] == 1
    assert by_root["retained_ink"] == 1
    assert by_root["render_fit"] == 2
    assert by_root["coverage_unchecked"] == 1
    assert by_root["page_not_processed"] == 1
    entry = next(e for e in ledger["entries"] if e["root_kind"] == "missing_translation")
    assert set(entry["sources"]) == {"editorial", "finish"}


def test_waterfall_error_lives_in_one_report_key():
    # Source-level: chapter_flow must not copy wf errors into translate_errors
    # and waterfall.blockers as well as waterfall_blockers.
    import inspect

    from app.ai_mode import chapter_flow

    src = inspect.getsource(chapter_flow.ChapterFlowMixin.chapter_waterfall_translate)
    assert 'append_capped(self.report["translate_errors"], err_msg)' not in src
    assert '"blockers": list(wf_res.blockers)' not in src


# ---------------------------------------------------------------- non-story
@pytest.mark.parametrize("text", [
    "ASURASCANS.COM", "asurascans.com", "Asura Scans", "reaperscans.com",
    "mangadex.org", "Join Our Discord Asura.gg/discord", "discord.gg/asura",
])
def test_strict_watermark_texts(text):
    from app.region_policy import is_non_story_credit_text

    assert is_non_story_credit_text(text) is True


@pytest.mark.parametrize("text", [
    "Zero!", "Night falls over the city", "Void", "Thunder Breathing, First Form",
    "Read at the library", "TL;DR he left", "Episode 1", "I'LL KILL YOU ALL!!",
])
def test_story_texts_are_not_non_story(text):
    from app.region_policy import is_non_story_credit_text

    assert is_non_story_credit_text(text) is False


@pytest.mark.parametrize("text", ["TL | SHOUNEN", "PR | RAION", "RD | LUNE", "TS | LUNE",
                                  "Read at", "Read at ASURA for the fastest releases"])
def test_credit_texts(text):
    from app.region_policy import is_non_story_credit_text

    assert is_non_story_credit_text(text) is True


def test_watermark_inside_bubble_geometry_is_non_story_not_missing():
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "text_wm", "vision_kind": "speech", "container": "bubble",
           "verified_balloon": True, "translation": "",
           "source_read": "ASURASCANS.COM", "ocr_text": "ASURASCANS.COM",
           "editorial_disposition": "untranslated"}
    kinds = [b["kind"] for b in page_finish_blockers(_finish_page([obj]), 0)]
    assert "dialogue_missing_translation" not in kinds


def test_bubble_dialogue_without_watermark_text_still_blocks():
    # Worst-12 guard must survive: a stamped bubble with no strict
    # watermark/credit read is still missing dialogue.
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "text_lobe", "verified_balloon": True, "container": "bubble",
           "vision_kind": "skip", "translation": "", "source_cap_px": 45,
           "hallucination_blocked": "watermark", "editorial_disposition": "non_story",
           "editorial_reviewed": True}
    kinds = [b["kind"] for b in page_finish_blockers(_finish_page([obj]), 0)]
    assert "dialogue_missing_translation" in kinds


def test_fragment_credits_in_preserve_region_not_missing_or_conflict():
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "text_cred", "vision_kind": "fragment", "translation": "",
           "source_read": "JHS STUDIO", "translation_attempted": True,
           "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 60}}
    page = _finish_page([obj], preserve_regions=[{"x1": 0, "y1": 0, "x2": 200, "y2": 100}])
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "dialogue_missing_translation" not in kinds
    assert "preserve_conflict" not in kinds


def test_fragment_skipped_ink_still_blocks():
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "text_ink", "vision_kind": "fragment", "translation": "",
           "source_read": "...", "i_t3_skipped_ink": True, "needs_review": True}
    kinds = [b["kind"] for b in page_finish_blockers(_finish_page([obj]), 0)]
    assert "dialogue_missing_translation" in kinds


def test_title_is_policy_pending_not_dialogue_missing():
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "t1", "vision_kind": "title", "container": "free",
           "verified_balloon": False, "translation": "",
           "source_read": "Episode 1", "title_untranslated": True, "needs_review": True}
    blockers = page_finish_blockers(_finish_page([obj]), 0)
    kinds = [b["kind"] for b in blockers]
    assert "dialogue_missing_translation" not in kinds
    assert "title_policy_pending" in kinds
    # Human preserve disposition still clears it (B3a exit unchanged).
    obj2 = dict(obj, editorial_disposition="preserve", editorial_reviewed=True)
    kinds2 = [b["kind"] for b in page_finish_blockers(_finish_page([obj2]), 0)]
    assert "title_policy_pending" not in kinds2


def test_editorial_untranslated_skips_watermark_and_credits():
    from app.editorial_gate import editorial_preflight

    def box(bid, x):
        return {"id": bid, "x1": x, "y1": 0, "x2": x + 90, "y2": 40,
                "confidence": 0.95, "semantic_type": "free_text"}

    def obj(oid, bid, x, text, kind):
        return {"id": oid, "source_boxes": [bid], "ocr_text": text, "source_read": text,
                "translation": "", "vision_kind": kind,
                "editorial_disposition": "untranslated",
                "region": {"x1": x, "y1": 0, "x2": x + 90, "y2": 40}}

    manifest = {"pages": [{
        "boxes": [box("box_wm", 0), box("box_tl", 100), box("box_real", 200)],
        "text_objects": [
            obj("text_wm", "box_wm", 0, "ASURASCANS.COM", "speech"),
            obj("text_tl", "box_tl", 100, "TL | SHOUNEN", "fragment"),
            obj("text_real", "box_real", 200, "I'LL KILL YOU ALL!!", "speech"),
        ],
    }]}
    blockers = editorial_preflight(manifest)["blockers"]
    untranslated = {b.get("object_id") for b in blockers if b["kind"] == "untranslated_object"}
    assert untranslated == {"text_real"}


# ------------------------------------------------------------------- residue
def test_editorial_residue_joins_box_by_id_with_real_confidence():
    from app.editorial_gate import editorial_preflight

    manifest = {"pages": [{
        "boxes": [{"id": "box_a", "x1": 100, "y1": 100, "x2": 300, "y2": 200,
                   "confidence": 0.87, "semantic_type": "free_text"}],
        "text_objects": [{
            "id": "text_a", "source_boxes": ["box_a"], "ocr_text": "hello",
            "translation": "xin chào",
            "region": {"x1": 100, "y1": 100, "x2": 300, "y2": 200},
        }],
        # Annulus region sits OUTSIDE the box: overlap join can never match.
        "residue_regions": [
            {"x1": 100, "y1": 200, "x2": 300, "y2": 230, "box_id": "box_a",
             "reason": "retained_source_ink_outside_box", "retained_pixels": 90, "edge": "bottom"},
            {"x1": 100, "y1": 100, "x2": 300, "y2": 200, "box_id": "box_a",
             "reason": "retained_source_ink"},
        ],
    }]}
    residue = [b for b in editorial_preflight(manifest)["blockers"]
               if b["kind"] == "post_inpaint_text_residue"]
    assert len(residue) == 1, "in-box + annulus of one box is one blocker"
    entry = residue[0]
    assert entry["box_id"] == "box_a"
    assert entry["object_id"] == "text_a"
    assert entry["confidence"] == 0.87
    assert entry["semantic_type"] == "free_text"
    assert "high-confidence" not in entry["reason"]


def test_editorial_residue_without_box_reports_unknown_confidence():
    from app.editorial_gate import editorial_preflight

    manifest = {"pages": [{
        "boxes": [], "text_objects": [],
        "residue_regions": [{"x1": 0, "y1": 0, "x2": 50, "y2": 20,
                             "reason": "post_repaint_residue"}],
    }]}
    residue = [b for b in editorial_preflight(manifest)["blockers"]
               if b["kind"] == "post_inpaint_text_residue"]
    assert len(residue) == 1
    assert residue[0]["confidence"] is None
    assert "high-confidence" not in residue[0]["reason"]


def test_preserved_credit_fragment_with_skipped_ink_not_blocked():
    # Academy ch1 slice 96: staff-credit fragments inside preserve
    # regions, stamped i_t3_skipped_ink by the skip verdict. Pixels are
    # preserved and visible -- no missing, no preserve conflict.
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "text_cred", "vision_kind": "fragment", "translation": "",
           "source_read": "JHS STUDIO", "translation_attempted": True,
           "i_t3_skipped_ink": True, "needs_review": True,
           "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 60}}
    page = _finish_page([obj], preserve_regions=[{"x1": 0, "y1": 0, "x2": 200, "y2": 100}])
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "dialogue_missing_translation" not in kinds
    assert "preserve_conflict" not in kinds


def test_translated_promo_fragment_in_preserve_not_conflict():
    from app.manifest_utils import page_finish_blockers
    from app.region_policy import is_non_story_credit_text

    assert is_non_story_credit_text("for the fastest releases") is True
    obj = {"id": "text_promo", "vision_kind": "skip",
           "translation": "Bản dịch nhanh nhất",
           "source_read": "for the fastest releases",
           "region": {"x1": 10, "y1": 10, "x2": 110, "y2": 60}}
    page = _finish_page([obj], preserve_regions=[{"x1": 0, "y1": 0, "x2": 200, "y2": 100}])
    kinds = [b["kind"] for b in page_finish_blockers(page, 0)]
    assert "preserve_conflict" not in kinds


def test_misclassified_fragment_outside_preserve_still_blocks():
    # I-T3+ guard: a non-bubble fragment with source text and no
    # preserve/credit evidence is potential dialogue loss.
    from app.manifest_utils import page_finish_blockers

    obj = {"id": "frag1", "container": "box", "vision_kind": "fragment",
           "ocr_text": "Hey", "translation": ""}
    kinds = [b["kind"] for b in page_finish_blockers(_finish_page([obj]), 0)]
    assert "dialogue_missing_translation" in kinds
