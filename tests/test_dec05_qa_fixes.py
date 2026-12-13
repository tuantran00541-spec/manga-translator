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


def _run_contact_sheet_flow(monkeypatch, tmp_path, read_sheet_fn, translate_script_fn=None):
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
    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "read_sheet", read_sheet_fn)
    if translate_script_fn is None:
        translate_script_fn = lambda self, entries, **kw: contact_sheet.ScriptTranslateResult(
            setting="modern",
            person_names_verbatim=(),
            cast=(),
            pairs=(),
            glossary=(),
            translations={str(e["id"]): "Xin chào" for e in entries},
            speakers={},
            missing_ids=frozenset(),
        )
    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "translate_script", translate_script_fn)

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
    from app.translation.contact_sheet import ContactSheetReadItem, ContactSheetReadResult

    calls = {"n": 0}

    def fake_read_sheet(self, jpg, *, sheet_num, item_ids, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient sheet error")
        return ContactSheetReadResult(
            items={
                aid: ContactSheetReadItem(
                    item_id=aid, kind="dialogue", font_style="comic", cue="person | calm", src="hi", role="dialogue"
                )
                for aid in item_ids
            },
            model="test-model",
            usage={},
            cost_usd=0.0,
        )

    report, progress_log, manifest_state = _run_contact_sheet_flow(monkeypatch, tmp_path, fake_read_sheet)
    assert calls["n"] == 2
    assert report["chapter_unchecked_slices"] == []
    assert all(done <= total for done, total, _ in progress_log)
    assert any("Retry Contact Sheet 1/1" in detail for _, _, detail in progress_log)
    assert manifest_state["pages"][0]["text_objects"][0]["script_cache_sig"] == "20,20,120,80"


def test_contact_sheet_missing_id_after_retry_marks_unchecked_slice(monkeypatch, tmp_path):
    from app.translation.contact_sheet import ContactSheetReadItem, ContactSheetReadResult

    def fake_read_sheet(self, jpg, *, sheet_num, item_ids, **kw):
        # Never throws, but consistently omits item #2 (on page 2)
        kept = [aid for aid in item_ids if aid == item_ids[0]] if len(item_ids) > 1 else []
        return ContactSheetReadResult(
            items={
                aid: ContactSheetReadItem(
                    item_id=aid, kind="dialogue", font_style="comic", cue="person | calm", src="hi", role="dialogue"
                )
                for aid in kept
            },
            model="test-model",
            usage={},
            cost_usd=0.0,
        )

    report, progress_log, _ = _run_contact_sheet_flow(monkeypatch, tmp_path, fake_read_sheet)
    assert report["chapter_unchecked_slices"] == [2]
    assert all(done <= total for done, total, _ in progress_log)


def test_two_stage_read_sheet_and_script_translate_chunk_carryover(monkeypatch):
    import json as _json
    from app.ai_providers import PROVIDERS
    from app.translation.contact_sheet import ContactSheetTranslator, build_contact_sheet, crop_bubble_with_context

    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    jpg = build_contact_sheet([crop_bubble_with_context(img, {"x1": 40, "y1": 40, "x2": 180, "y2": 100}, "#1")])
    translator = ContactSheetTranslator(PROVIDERS["deepseek"], "deepseek/deepseek-v4.1-flash-1017")

    monkeypatch.setattr(
        translator,
        "_post_openai_json",
        lambda **_kw: (
            {
                "items": [
                    {"id": "1", "kind": "dialogue", "font_style": "comic", "cue": "man | calm", "src": "HELLO\nTHERE"},
                    {"id": "2", "kind": "sfx", "font_style": "brush", "cue": "sfx", "src": "BOOM"},
                ]
            },
            {"prompt_tokens": 500, "completion_tokens": 80},
            0.0002,
        ),
    )
    read_res = translator.read_sheet(jpg, sheet_num=1, item_ids=["1", "2"], api_key="test-key")
    assert read_res.items["1"].src == "HELLO THERE"
    assert read_res.items["1"].font_style == "comic"
    assert read_res.items["2"].kind == "sfx"

    captured_msgs = []

    def fake_script_post(**kw):
        msgs = list(kw["messages"])
        captured_msgs.append(msgs)
        last_text = msgs[-1]["content"]
        body = _json.loads(last_text.splitlines()[-1])
        chunk_ids = [r["id"] for r in body["lines"]]
        return (
            {
                "setting": "modern",
                "person_names_verbatim": ["Koki"],
                "cast": [{"name": "Koki", "gender": "nam", "self": "tớ"}],
                "pairs": [{"from": "Eiyu", "to": "Koki", "self": "tớ", "other": "cậu"}],
                "glossary": [{"source": "Reset", "target": "Tái lập"}],
                "translations": [
                    {
                        "id": cid,
                        "sp": "Koki",
                        "vi": "Dòng 1 / Dòng 2" if cid == "3" else f"Chào\nnhé {cid}",
                    }
                    for cid in chunk_ids
                ],
            },
            {"prompt_tokens": 300, "completion_tokens": 90, "cached_tokens": 128},
            0.0001,
        )

    monkeypatch.setattr(translator, "_post_openai_json", fake_script_post)
    res = translator.translate_script(
        [
            {"id": "1", "page": 1, "kind": "dialogue", "cue": "man", "src": "Hi"},
            {"id": "2", "page": 1, "kind": "sfx", "cue": "sfx", "src": "BAM"},
            {"id": "3", "page": 2, "kind": "system_ui", "cue": "window", "src": "L1\nL2"},
            {"id": "4", "page": 3, "kind": "dialogue", "cue": "man", "src": "Bye"},
        ],
        api_key="test-key",
        chunk_size=2,
    )
    assert len(captured_msgs) == 2
    # Turn 1: [system, user(chunk1)]; Turn 2: [system, user(chunk1), assistant(resp1), user(chunk2)]
    assert len(captured_msgs[0]) == 2
    assert len(captured_msgs[1]) == 4
    assert captured_msgs[1][0] == captured_msgs[0][0]
    assert captured_msgs[1][1] == captured_msgs[0][1]
    assert captured_msgs[1][2]["role"] == "assistant"
    assert '"cast":[{"name":"Koki"' in captured_msgs[1][2]["content"]
    assert res.usage["cached_tokens"] == 256
    assert res.translations["1"] == "Chào nhé 1"
    assert res.translations["2"] == ""
    assert res.translations["3"] == "Dòng 1\nDòng 2"
    assert res.translations["4"] == "Chào nhé 4"
    assert res.speakers["1"] == "Koki"


def test_contact_sheet_uses_stage1_script_cache_and_skips_vision_calls(monkeypatch, tmp_path):
    import asyncio
    from contextlib import nullcontext
    from types import SimpleNamespace
    from app.ai_mode import chapter_flow
    from app.ai_providers import resolve_provider
    from app.translation import contact_sheet
    from app.translation.contact_sheet import ScriptTranslateResult
    from app.translation.request_ledger import RequestLedger

    raw_dir = tmp_path / "raw" / "ch-cache"
    raw_dir.mkdir(parents=True)
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    Image.fromarray(img).save(raw_dir / "p1.png")

    manifest_state = {
        "setting": "modern",
        "cast_bible": {"setting": "modern", "characters": [{"name": "A", "gender": "nam"}], "pairs": []},
        "pages": [
            {
                "original": str(raw_dir / "p1.png"),
                "text_objects": [
                    {
                        "id": "o1",
                        "region": {"x1": 20, "y1": 20, "x2": 140, "y2": 90},
                        "script_cache_sig": "20,20,140,90",
                        "vision_kind": "dialogue",
                        "vision_cue": "young man | calm",
                        "raw_font_style": "comic",
                        "source_read": "HELLO WORLD",
                        "translation": "",
                    }
                ],
            }
        ],
    }

    read_calls = {"n": 0}
    monkeypatch.setattr("app.config.RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr("app.manifest_utils.get_manifest_lock", lambda cid: nullcontext())
    monkeypatch.setattr("app.manifest_utils.load_manifest_raw", lambda cid: manifest_state)
    monkeypatch.setattr("app.manifest_utils.save_manifest_raw", lambda cid, m: None)
    monkeypatch.setattr("app.manifest_utils.invalidate_page_render", lambda m, pi: None)
    monkeypatch.setattr("app.editorial_gate.record_chapter_coverage", lambda m, r: None)
    monkeypatch.setattr("app.series_memory.load", lambda key: {"notes": "", "glossary": [], "characters": {}, "address": {}})
    monkeypatch.setattr("app.series_memory.settled_glossary", lambda s, m: {"terms": []})

    def fail_if_read(*a, **kw):
        read_calls["n"] += 1
        raise AssertionError("read_sheet should not be called when Stage 1 cache hits")

    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "read_sheet", fail_if_read)
    monkeypatch.setattr(
        contact_sheet.ContactSheetTranslator,
        "translate_script",
        lambda self, entries, **kw: ScriptTranslateResult(
            setting="modern", person_names_verbatim=(), cast=(), pairs=(), glossary=(),
            translations={entries[0]["id"]: "Chào thế giới"}, speakers={entries[0]["id"]: "A"},
        ),
    )

    class _Runner(chapter_flow.ChapterFlowMixin):
        def __init__(self):
            self.job = SimpleNamespace(chapter_id="ch-cache", cancel_requested=False, request_ledger=RequestLedger(), detail="")
            self.provider = resolve_provider("openai")
            self.settings = SimpleNamespace(url="", model="test-model", target_lang="vi", story_notes="", budget_usd=1.0)
            self.api_key = "dummy"
            self.report = {"translate_errors": []}
        def _manifest(self): return manifest_state
        def _active_pages(self): return [0]
        def _check_cancel(self): return None
        def _progress(self, done, total, detail): return None
        async def _sync_seams(self): return None
        async def _create_seam_mirrors(self): return None
        def _join_stacked_lines(self, indices): return None

    runner = _Runner()
    asyncio.run(runner.chapter_contact_sheet_translate())
    assert read_calls["n"] == 0
    assert runner.report["script_cache_hits"] == 1
    assert manifest_state["pages"][0]["text_objects"][0]["translation"] == "Chào thế giới"


def test_contact_sheet_unknown_model_adapts_on_http_400_and_bisects_on_truncation(monkeypatch):
    import json as _json
    from app import api_proxy
    from app.ai_providers import resolve_provider
    from app.translation.contact_sheet import ContactSheetTranslator

    provider = resolve_provider("custom", protocol="openai", api_base="https://example.com/v1")
    translator = ContactSheetTranslator(provider, "brand-new-unknown-model-x")

    seen_payloads = []

    class _FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.headers = {}
            self.text = _json.dumps(body)

        def json(self):
            return self._body

    def fake_proxy_post(**kw):
        p = dict(kw["payload"])
        seen_payloads.append(p)
        if "temperature" in p:
            return _FakeResp(400, {"error": {"message": "Unsupported parameter: temperature"}}), None, None
        return _FakeResp(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"translations":[{"id":"1","sp":"A","vi":"Xin chào"}]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        ), None, None

    monkeypatch.setattr(api_proxy, "proxy_post", fake_proxy_post)
    monkeypatch.setattr(api_proxy, "is_success_response", lambda r: r.status_code == 200)

    res = translator.translate_script(
        [{"id": "1", "page": 1, "kind": "dialogue", "cue": "man", "src": "Hello"}],
        api_key="dummy",
    )
    assert len(seen_payloads) == 2
    assert "reasoning_effort" not in seen_payloads[0] and "thinking" not in seen_payloads[0]
    assert "temperature" in seen_payloads[0] and "temperature" not in seen_payloads[1]
    assert res.translations["1"] == "Xin chào"

    # Also verify automatic bisection when an unknown model hits response truncation
    chunk_calls = []

    def bisect_post(**kw):
        body = _json.loads(kw["messages"][-1]["content"].splitlines()[-1])
        ids = [r["id"] for r in body["lines"]]
        chunk_calls.append(ids)
        if len(ids) >= 4:
            raise ValueError("Structured response was truncated")
        return (
            {"translations": [{"id": i, "sp": "A", "vi": f"Dịch {i}"} for i in ids]},
            {"prompt_tokens": 10, "completion_tokens": 10},
            0.0,
        )

    monkeypatch.setattr(translator, "_post_openai_json", bisect_post)
    res2 = translator.translate_script(
        [{"id": str(i), "page": 1, "kind": "dialogue", "cue": "", "src": f"Line {i}"} for i in range(1, 5)],
        api_key="dummy",
    )
    assert chunk_calls == [["1", "2", "3", "4"], ["1", "2"], ["3", "4"]]
    assert [res2.translations[str(i)] for i in range(1, 5)] == ["Dịch 1", "Dịch 2", "Dịch 3", "Dịch 4"]


def test_prompt_cache_image_first_series_prefix_and_telemetry(monkeypatch):
    from app.ai_providers import PROVIDERS
    from app.translation.contact_sheet import (
        ContactSheetTranslator,
        _extract_cached_tokens,
        _strip_rejected_openai_params,
        build_contact_sheet,
        crop_bubble_with_context,
    )

    # 1. Normalized cached_tokens extraction across all providers
    assert _extract_cached_tokens({"prompt_cache_hit_tokens": 512}) == 512
    assert _extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 1024}}) == 1024
    assert _extract_cached_tokens({"cache_read_input_tokens": 768}) == 768
    assert _extract_cached_tokens({"cachedContentTokenCount": 2048}) == 2048
    assert _extract_cached_tokens({}) == 0

    # 2. Adaptive stripping of prompt_cache_key when an unknown gateway rejects it with HTTP 400
    payload = {"model": "x", "prompt_cache_key": "manga:s2:series-1", "temperature": 0.4}
    assert _strip_rejected_openai_params(payload, "Unknown parameter: prompt_cache_key") is True
    assert "prompt_cache_key" not in payload and "temperature" in payload

    # 3. Stage 1 read_sheet places image BEFORE variable IDs (Image-First prefix)
    img = np.full((240, 240, 3), 255, dtype=np.uint8)
    jpg = build_contact_sheet([crop_bubble_with_context(img, {"x1": 20, "y1": 20, "x2": 120, "y2": 80}, "#1")])
    translator = ContactSheetTranslator(PROVIDERS["deepseek"], "deepseek/deepseek-v4.1-flash-1017")
    seen_vision = []

    def fake_vision_post(**kw):
        seen_vision.append(kw)
        return {"items": [{"id": "1", "kind": "dialogue", "font_style": "comic", "cue": "man", "src": "Hi"}]}, {"prompt_tokens": 1600, "cached_tokens": 512}, 0.001

    monkeypatch.setattr(translator, "_post_openai_json", fake_vision_post)
    translator.read_sheet(jpg, sheet_num=7, item_ids=["1"], api_key="k")
    user_parts = seen_vision[0]["messages"][1]["content"]
    assert user_parts[0]["type"] == "image_url"
    assert user_parts[1]["type"] == "text"
    assert "CONTACT SHEET #7" not in user_parts[1]["text"]

    # 4. Stage 2 keeps setting inside system prompt while moving story_notes + cast_bible + glossary to canonical SERIES CONTEXT
    seen_s2 = []

    def fake_s2_post(**kw):
        seen_s2.append(kw)
        return {"translations": [{"id": "1", "sp": "Ma Tôn", "vi": "Chào"}]}, {"prompt_tokens": 1200, "cached_tokens": 896}, 0.001

    monkeypatch.setattr(translator, "_post_openai_json", fake_s2_post)
    translator.translate_script(
        [{"id": "1", "page": 1, "kind": "dialogue", "cue": "man", "src": "Hello"}],
        api_key="k",
        setting="murim",
        story_notes="Demon Sovereign returns.",
        glossary=[{"source": "Z", "target": "Z_vi"}, {"source": "A", "target": "A_vi"}],
        series_cache_key="manga:s2:murim-series-9",
    )
    sys_msg = seen_s2[0]["messages"][0]["content"]
    user_msg = seen_s2[0]["messages"][1]["content"]
    assert "Hán Việt" in sys_msg
    assert "Demon Sovereign returns." not in sys_msg
    assert user_msg.startswith("SERIES CONTEXT (IMMUTABLE):\n")
    assert '"story_notes":"Demon Sovereign returns."' in user_msg
    assert user_msg.index('"source":"A"') < user_msg.index('"source":"Z"')
    assert seen_s2[0]["prompt_cache_key"].startswith("manga:s2:murim-series-9:")


