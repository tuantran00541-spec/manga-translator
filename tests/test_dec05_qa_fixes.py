"""Regression tests for Dec 5, 2026 4-chapter QA fixes:
1. Font consistency on ordinary speech bubbles & narrow box/spiky layout anchoring.
2. Tight white-ring paper fill, 2-lobe clause dedup, and verified_balloon exact dedup.
3. Contact-sheet Cast & Pronoun Bible, complete SETTING_GUIDES, and OCR name unification guardrail.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from app.ai_providers import AIProvider


def test_ordinary_speech_bubbles_keep_mac_dinh_3_without_visual_override(monkeypatch):
    from app.routers.render_commit import _resolve_snapshot_fonts
    from app.render import visual_font_matcher

    # Even if visual matcher would aggressively pick a mixed-case serif/condensed font,
    # ordinary speech bubbles (bubble/spiky dialogue/thought/whisper) stay locked to mac-dinh-3.
    monkeypatch.setattr(
        visual_font_matcher,
        "match_font",
        lambda *_: ("emphasis.anton", {"reason": "source_glyph_match", "margin": 0.12}),
    )
    page = {
        "text_objects": [
            {
                "id": "b1",
                "container": "bubble",
                "typography_role": "dialogue",
                "style": {"font": "auto"},
                "font_selection_mode": "auto",
                "translation": "Xin chào cậu.",
            },
            {
                "id": "b2",
                "container": "spiky",
                "typography_role": "thought",
                "style": {"font": "auto"},
                "font_selection_mode": "auto",
                "translation": "Không thể nào!",
            },
            {
                "id": "title1",
                "container": "box",
                "typography_role": "title",
                "style": {"font": "auto"},
                "font_selection_mode": "auto",
                "translation": "CHƯƠNG 1",
            },
        ]
    }
    styles = {"fonts": {}}
    _resolve_snapshot_fonts(page, styles, lambda: np.zeros((20, 20, 3), dtype=np.uint8))
    assert styles["fonts"]["b1"] == "dialogue.mac-dinh-3"
    assert styles["fonts"]["b2"] == "dialogue.mac-dinh-3"
    assert styles["fonts"]["title1"] == "emphasis.anton"


def test_source_chamber_keeps_both_lobes_when_anchor_spans_both():
    from app.render.composition import _source_chamber

    safe = np.zeros((120, 120), dtype=bool)
    safe[10:45, 70:110] = True   # upper-right lobe
    safe[70:110, 10:50] = True   # lower-left lobe
    anchor = (15, 15, 105, 105)
    result = _source_chamber(safe, (0, 0, 120, 120), anchor, (90, 25))
    assert result[25, 90]
    assert result[90, 30]


def test_narrow_vertical_box_frame_shrinks_inside_black_borders():
    from app.render.text_fitting import _box_frame

    im = Image.new("RGB", (160, 220), "white")
    draw = ImageDraw.Draw(im)
    # Narrow 34px-wide vertical manga narration box at x=50..84
    draw.rectangle((50, 20, 84, 200), outline="black", width=2)
    measured = _box_frame(im, (42, 16, 92, 204))
    assert measured is not None
    fx1, fy1, fx2, fy2 = measured
    assert 50 <= fx1 <= 53
    assert 81 <= fx2 <= 84


def test_lama_inpainter_tight_white_ring_bypasses_lama_when_neighbor_hole_present(monkeypatch):
    from app.inpaint.lama_inpainter import Inpainter

    inpainter = Inpainter()
    called = {"lama": False}
    monkeypatch.setattr(
        inpainter,
        "_lama_fill",
        lambda *a, **kw: (called.__setitem__("lama", True) or a[0]),
    )
    # White bubble surrounded by dark hair outside the crop edges, with a neighbor hole nearby
    img = np.full((120, 120, 3), 252, dtype=np.uint8)
    img[:, :12] = 20  # dark hair at left edge
    img[:, -12:] = 20  # dark hair at right edge
    img[40:70, 40:70] = 15  # black text inside white bubble
    local_mask = np.zeros((120, 120), dtype=np.uint8)
    local_mask[40:70, 40:70] = 255
    hole = local_mask.copy()
    hole[80:95, 40:70] = 255  # nearby neighbor hole

    out = inpainter._smart_paint_region(img.copy(), local_mask, (0, 0, 120, 120), hole=hole)
    assert called["lama"] is False
    assert float(out[40:70, 40:70].mean()) >= 245.0


def test_seams_dedup_trims_long_double_lobe_clause_and_drops_exact_verified_dup():
    from app.ai_mode.seams import drop_duplicated_leading_text, drop_overlapping_letters

    page = {
        "text_objects": [
            {
                "id": "lobe1",
                "verified_balloon": True,
                "region": {"x1": 100, "y1": 100, "x2": 240, "y2": 200},
                "translation": "Có lẽ đó là điều cô đã nói. Nhưng dù cháu có biết giá trị của nó hay không,",
            },
            {
                "id": "lobe2",
                "verified_balloon": True,
                "region": {"x1": 110, "y1": 210, "x2": 250, "y2": 320},
                "translation": "Nhưng dù cháu có biết giá trị của nó hay không, chúng sẽ dần biến mất thôi.",
            },
        ]
    }
    changed = drop_duplicated_leading_text({"pages": [page]})
    assert changed == [0]
    assert page["text_objects"][1]["translation"] == "Chúng sẽ dần biến mất thôi."

    # Exact duplicate on overlapping verified_balloon (e.g. over-split starburst bubble)
    page2 = {
        "text_objects": [
            {
                "id": "sb1",
                "verified_balloon": True,
                "region": {"x1": 50, "y1": 50, "x2": 180, "y2": 140},
                "translation": "NHƯ THẾ... SAO?",
            },
            {
                "id": "sb2",
                "verified_balloon": True,
                "region": {"x1": 52, "y1": 52, "x2": 178, "y2": 138},
                "translation": "NHƯ THẾ... SAO?",
            },
        ]
    }
    dropped = drop_overlapping_letters({"pages": [page2]})
    assert len(dropped) == 1
    assert page2["text_objects"][1]["translation"] == ""


def test_contact_sheet_setting_guides_complete_and_overview_sheet_builds():
    from app.translation.contact_sheet import SETTING_GUIDES, build_overview_sheet

    for key in ("murim", "cultivation", "court", "western", "modern", "game", "scifi", "military", "horror", "family"):
        assert key in SETTING_GUIDES
    imgs = [(i + 1, np.full((300, 200, 3), 240, dtype=np.uint8)) for i in range(6)]
    jpg = build_overview_sheet(imgs)
    assert isinstance(jpg, bytes) and jpg[:2] == b"\xff\xd8"


def test_consistency_guardrail_allows_ocr_name_unification_but_blocks_erasure(monkeypatch):
    from app.ai_providers import resolve_provider
    from app.translation.contact_sheet import ContactSheetTranslator

    provider = resolve_provider("openai")
    translator = ContactSheetTranslator(provider, "test-model")

    fake_response = {
        "setting": "family",
        "person_names_verbatim": ["Kudou", "Kildoi", "Eiyu"],
        "pronoun_map": [],
        "glossary": [],
        "fixes": [
            # Valid OCR name unification: Kildoi -> Kudou (both in name_tokens) -> MUST be kept!
            {"id": "1", "vi": "Kudou-san phụ trách ở đó."},
            # Invalid name erasure: Eiyu deleted without replacement -> MUST be rejected!
            {"id": "2", "vi": "Ơi!"},
        ],
    }
    monkeypatch.setattr(translator, "_post_openai_json", lambda **kw: (fake_response, {}, 0.0))

    res = translator.polish_chapter_consistency(
        [
            {"id": "1", "page": 7, "kind": "dialogue", "src": "KILDOI-SAN IS IN CHARGE THERE.", "vi": "Kildoi-san phụ trách ở đó."},
            {"id": "2", "page": 8, "kind": "dialogue", "src": "Eiyu!", "vi": "Eiyu!"},
        ],
        api_key="dummy",
        setting="family",
    )
    assert res.fixes.get("1") == "Kudou-san phụ trách ở đó."
    assert "2" not in res.fixes


def test_consistency_guardrail_blocks_multi_name_drop_even_when_another_name_added(monkeypatch):
    from app.ai_providers import resolve_provider
    from app.translation.contact_sheet import ContactSheetTranslator

    provider = resolve_provider("openai")
    translator = ContactSheetTranslator(provider, "test-model")

    fake_response = {
        "setting": "modern",
        "person_names_verbatim": ["Eiyu", "Kildoi", "Kudou"],
        "pronoun_map": [],
        "glossary": [],
        "fixes": [
            # Invalid: deletes BOTH 'Eiyu' and 'Kildoi' while only adding 1 replacement ('Kudou').
            {"id": "1", "vi": "Kudou gặp."},
            # Valid 1-to-1 replacement: 'Kildoi' -> 'Kudou'.
            {"id": "2", "vi": "Kudou đến rồi."},
        ],
    }
    monkeypatch.setattr(translator, "_post_openai_json", lambda **kw: (fake_response, {}, 0.0))

    res = translator.polish_chapter_consistency(
        [
            {"id": "1", "page": 1, "kind": "dialogue", "src": "Eiyu meets Kildoi.", "vi": "Eiyu gặp Kildoi."},
            {"id": "2", "page": 2, "kind": "dialogue", "src": "Kildoi arrived.", "vi": "Kildoi đến rồi."},
        ],
        api_key="dummy",
        setting="modern",
    )
    assert "1" not in res.fixes
    assert res.fixes.get("2") == "Kudou đến rồi."


def test_seams_dedup_preserves_intentional_repeat_across_distinct_bubbles():
    from app.ai_mode.seams import drop_duplicated_leading_text

    # Case A: Two close verified balloons with DIFFERENT speakers intentionally repeating a phrase.
    page_diff_speaker = {
        "text_objects": [
            {
                "id": "sp1",
                "verified_balloon": True,
                "speaker": "Akira",
                "region": {"x1": 100, "y1": 100, "x2": 260, "y2": 180},
                "translation": "Đây là câu chuyện của tôi. Tôi sẽ nhớ mãi.",
            },
            {
                "id": "sp2",
                "verified_balloon": True,
                "speaker": "Kudo",
                "region": {"x1": 105, "y1": 190, "x2": 265, "y2": 270},
                "translation": "Đây là câu chuyện của tôi. Còn cậu thì sao?",
            },
        ]
    }
    assert drop_duplicated_leading_text({"pages": [page_diff_speaker]}) == []
    assert page_diff_speaker["text_objects"][1]["translation"] == "Đây là câu chuyện của tôi. Còn cậu thì sao?"

    # Case B: Two separate verified balloons (>20px apart, non-stacked, or separate bubble_masks >16px apart).
    page_separate_bubbles = {
        "text_objects": [
            {
                "id": "b1",
                "verified_balloon": True,
                "region": {"x1": 40, "y1": 100, "x2": 180, "y2": 180},
                "bubble_mask": {"kind": "bubble", "bbox": [40, 100, 180, 180]},
                "translation": "Đây là câu chuyện của tôi. Tôi sẽ nhớ mãi.",
            },
            {
                "id": "b2",
                "verified_balloon": True,
                "region": {"x1": 220, "y1": 105, "x2": 360, "y2": 185},
                "bubble_mask": {"kind": "bubble", "bbox": [220, 105, 360, 185]},
                "translation": "Đây là câu chuyện của tôi. Còn cậu thì sao?",
            },
        ]
    }
    assert drop_duplicated_leading_text({"pages": [page_separate_bubbles]}) == []
    assert page_separate_bubbles["text_objects"][1]["translation"] == "Đây là câu chuyện của tôi. Còn cậu thì sao?"


def _run_contact_sheet_flow(monkeypatch, tmp_path, translate_sheet_fn):
    import asyncio
    from contextlib import nullcontext
    from types import SimpleNamespace
    from app.ai_mode import chapter_flow
    from app.ai_providers import resolve_provider
    from app.translation.request_ledger import RequestLedger
    from app.translation import contact_sheet

    raw_dir = tmp_path / "raw" / "ch-test"
    raw_dir.mkdir(parents=True)
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    for idx in range(1, 3):
        Image.fromarray(img).save(raw_dir / f"p{idx}.png")

    manifest_state = {
        "setting": "modern",
        "pages": [
            {
                "original": str(raw_dir / "p1.png"),
                "text_objects": [
                    {"id": "o1", "region": {"x1": 20, "y1": 20, "x2": 120, "y2": 80}, "translation": ""},
                ],
            },
            {
                "original": str(raw_dir / "p2.png"),
                "text_objects": [
                    {"id": "o2", "region": {"x1": 20, "y1": 20, "x2": 120, "y2": 80}, "translation": ""},
                ],
            },
        ],
    }

    monkeypatch.setattr("app.config.RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr("app.manifest_utils.get_manifest_lock", lambda cid: nullcontext())
    monkeypatch.setattr("app.manifest_utils.load_manifest_raw", lambda cid: manifest_state)
    monkeypatch.setattr("app.manifest_utils.save_manifest_raw", lambda cid, m: None)
    monkeypatch.setattr("app.manifest_utils.invalidate_page_render", lambda m, pi: None)
    monkeypatch.setattr("app.editorial_gate.record_chapter_coverage", lambda m, r: None)
    monkeypatch.setattr(
        "app.series_memory.load",
        lambda key: {"notes": "", "glossary": [], "characters": {}, "address": {}},
    )
    monkeypatch.setattr("app.series_memory.settled_glossary", lambda s, m: {"terms": []})

    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "extract_cast_bible", lambda *a, **kw: {})
    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "translate_sheet", translate_sheet_fn)
    monkeypatch.setattr(
        contact_sheet.ContactSheetTranslator,
        "polish_chapter_consistency",
        lambda self, entries, **kw: contact_sheet.ConsistencyResult(
            setting="modern", person_names_verbatim=(), glossary=(), fixes={}, pronoun_map=()
        ),
    )

    progress_log = []

    class _Runner(chapter_flow.ChapterFlowMixin):
        def __init__(self):
            self.job = SimpleNamespace(
                chapter_id="ch-test",
                cancel_requested=False,
                request_ledger=RequestLedger(),
                detail="",
            )
            self.provider = resolve_provider("openai")
            self.settings = SimpleNamespace(
                url="",
                model="test-model",
                target_lang="vi",
                story_notes="",
                budget_usd=1.0,
            )
            self.api_key = "dummy"
            self.report = {"translate_errors": []}

        def _manifest(self):
            return manifest_state

        def _active_pages(self):
            return [0, 1]

        def _check_cancel(self):
            return None

        def _progress(self, done, total, detail):
            progress_log.append((done, total, detail))

        async def _sync_seams(self):
            return None

        async def _create_seam_mirrors(self):
            return None

        async def _ensure_chapter_setting(self, *a, **kw):
            return "modern"

        def _join_stacked_lines(self, indices):
            return None

    runner = _Runner()
    asyncio.run(runner.chapter_contact_sheet_translate())
    return runner.report, progress_log, manifest_state


def test_contact_sheet_retry_success_clears_unchecked_and_keeps_progress_bounded(monkeypatch, tmp_path):
    from app.translation.contact_sheet import ContactSheetItem, ContactSheetResult

    calls = {"n": 0}

    def fake_translate_sheet(self, jpg, *, sheet_num, item_ids, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient sheet error")
        return ContactSheetResult(
            items={
                aid: ContactSheetItem(
                    item_id=aid, kind="dialogue", src="hi", verbatim_names=(), translation="Xin chào", role="dialogue"
                )
                for aid in item_ids
            },
            model="test-model",
            usage={},
            cost_usd=0.0,
        )

    report, progress_log, _ = _run_contact_sheet_flow(monkeypatch, tmp_path, fake_translate_sheet)
    assert calls["n"] == 2
    assert report["chapter_unchecked_slices"] == []
    assert all(done <= total for done, total, _ in progress_log)
    assert any("Retry Contact Sheet 1/1" in detail for _, _, detail in progress_log)


def test_contact_sheet_missing_id_after_retry_marks_unchecked_slice(monkeypatch, tmp_path):
    from app.translation.contact_sheet import ContactSheetItem, ContactSheetResult

    def fake_translate_sheet(self, jpg, *, sheet_num, item_ids, **kw):
        # Never throws, but consistently omits item #2 (on page 2)
        kept = [aid for aid in item_ids if aid == item_ids[0]] if len(item_ids) > 1 else []
        return ContactSheetResult(
            items={
                aid: ContactSheetItem(
                    item_id=aid, kind="dialogue", src="hi", verbatim_names=(), translation="Xin chào", role="dialogue"
                )
                for aid in kept
            },
            model="test-model",
            usage={},
            cost_usd=0.0,
        )

    report, progress_log, _ = _run_contact_sheet_flow(monkeypatch, tmp_path, fake_translate_sheet)
    assert report["chapter_unchecked_slices"] == [2]
    assert all(done <= total for done, total, _ in progress_log)
