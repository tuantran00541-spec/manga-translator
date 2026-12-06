"""Regression tests for trusting saved Kiuyha detector coordinates (Rules 1 & 2 + clean sync):
1. Rule 1: Trust verified detector boxes (text_proposal / sliver / high-diff-ratio) when original has visible ink,
   while still rejecting blank white regions with no source ink.
2. Rule 2: Accept bubble_mask only when clean and non-leaked; fall back to Kiuyha box on leaked/artwork-heavy masks.
3. Adaptive readable floor anchored to source_cap_px on wide pages so small boxes don't fail render_failure.
4. Clean <-> Render sync: targeted inpaint of translated safe_to_inpaint=False text_proposal boxes.
"""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from app.render.placement import bubble_mask_is_clean, source_ink_bounds


def test_rule1_trusts_detector_proposal_and_sliver_with_visible_ink_but_rejects_blank():
    # Blurred text_proposal (letters_mask=None, clean==original because clean skipped safe_to_inpaint=False)
    orig = Image.new("RGB", (300, 200), (200, 200, 200))
    ImageDraw.Draw(orig).text((60, 60), "EIYU.", fill=(40, 40, 40), font_size=24)
    clean = orig.copy()
    proposal = {
        "x1": 50, "y1": 50, "x2": 160, "y2": 100,
        "source_role": "text_proposal", "source_model": "kiuyha",
    }
    assert source_ink_bounds(proposal, orig, clean) == (50, 50, 160, 100)

    # Sliver box (33x7) with real ink on original
    orig_sliver = Image.new("RGB", (200, 100), (255, 255, 255))
    ImageDraw.Draw(orig_sliver).rectangle((45, 22, 65, 26), fill=(10, 10, 10))
    clean_sliver = Image.new("RGB", (200, 100), (255, 255, 255))
    sliver = {
        "x1": 40, "y1": 20, "x2": 73, "y2": 27,
        "source_role": "text_segmenter", "source_model": "kiuyha",
    }
    assert source_ink_bounds(sliver, orig_sliver, clean_sliver) == (40, 20, 73, 27)

    # Completely blank region (no visible contrast on original) -> STILL rejected!
    blank_orig = Image.new("RGB", (300, 200), (255, 255, 255))
    blank_clean = blank_orig.copy()
    blank_box = {
        "x1": 50, "y1": 50, "x2": 160, "y2": 100,
        "source_role": "text_proposal", "source_model": "kiuyha",
    }
    assert source_ink_bounds(blank_box, blank_orig, blank_clean) is None


def test_rule2_bubble_mask_is_clean_filters_leaks_and_keeps_clean_ovals():
    # Clean tall oval around a single short line ("Chào mừng.")
    clean_img = Image.new("RGB", (500, 500), (255, 255, 255))
    ImageDraw.Draw(clean_img).ellipse((100, 50, 360, 420), fill=(255, 255, 255), outline=(0, 0, 0), width=3)
    kbox_short = (140, 200, 320, 260)
    bmask_clean = {"kind": "bubble", "bbox": [100, 50, 360, 420]}
    assert bubble_mask_is_clean(bmask_clean, kbox_short, clean_img) is True

    # Tiny 1-2 char box ("!?") inside a normal oval -> still clean
    kbox_tiny = (200, 200, 260, 260)
    assert bubble_mask_is_clean(bmask_clean, kbox_tiny, clean_img) is True

    # Wide horizontal panel leak (bw = 3.4x kw) -> rejected
    bmask_wide = {"kind": "bubble", "bbox": [50, 100, 800, 350]}
    kbox_right = (550, 120, 770, 320)
    assert bubble_mask_is_clean(bmask_wide, kbox_right, clean_img) is False

    # Artwork edge leak (dense lines/hatching inside expanded area outside kbox) -> rejected
    art_img = Image.new("RGB", (500, 500), (255, 255, 255))
    draw = ImageDraw.Draw(art_img)
    for y in range(60, 400, 6):
        draw.line((110, y, 350, y), fill=(15, 15, 15), width=2)
    draw.rectangle(kbox_short, fill=(255, 255, 255))
    assert bubble_mask_is_clean(bmask_clean, kbox_short, art_img) is False


def test_readable_floor_respects_small_source_cap_px_on_wide_pages():
    from pathlib import Path
    from app.render.text_renderer import render_text_in_box

    font_path = str(Path(__file__).resolve().parents[1] / "app" / "static" / "fonts" / "Mac-dinh-3.ttf")
    # 1600px wide page -> default scaled readable floor is 24px, but source_cap_px is 11px
    wide_img = Image.new("RGB", (1600, 1000), (255, 255, 255))
    out = render_text_in_box(
        wide_img,
        "Ồ, tôi lấy nó luôn!",
        (100, 100, 200, 155),
        font_path=font_path,
        fill="#000000",
        source_cap_px=11,
        container="box",
        compose_layout=True,
        lock_frame=True,
    )
    assert out is not None
    # Verify actual dark ink pixels were drawn inside the small box
    crop = np.asarray(out.crop((100, 100, 200, 155)))
    assert int((crop.min(axis=2) < 120).sum()) > 20


def test_contact_sheet_inpaints_uncleaned_text_proposal_when_translated(monkeypatch, tmp_path):
    from app.ai_mode import chapter_flow
    from app.ai_providers import resolve_provider
    from app.translation import contact_sheet
    from app.translation.contact_sheet import (
        ContactSheetReadItem,
        ContactSheetReadResult,
        ScriptTranslateResult,
    )
    from app.translation.request_ledger import RequestLedger

    raw_dir = tmp_path / "raw" / "ch-prop"
    proc_dir = tmp_path / "processed" / "ch-prop"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    orig_img = np.full((300, 300, 3), 240, dtype=np.uint8)
    orig_img[60:110, 60:180] = 40  # blurred original text still present on clean
    Image.fromarray(orig_img).save(raw_dir / "p1.png")
    Image.fromarray(orig_img).save(proc_dir / "clean_p1.png")

    manifest_state = {
        "setting": "modern",
        "pages": [
            {
                "original": str(raw_dir / "p1.png"),
                "clean": str(proc_dir / "clean_p1.png"),
                "boxes": [
                    {
                        "id": "b1", "x1": 55, "y1": 55, "x2": 185, "y2": 115,
                        "source_role": "text_proposal", "safe_to_inpaint": False,
                    }
                ],
                "text_objects": [
                    {
                        "id": "o1",
                        "source_boxes": ["b1"],
                        "region": {"x1": 55, "y1": 55, "x2": 185, "y2": 115},
                        "translation": "",
                    }
                ],
            }
        ],
    }

    inpainted_calls = []

    def fake_inpaint(image, boxes, **kw):
        inpainted_calls.append([(b.x1, b.y1, b.x2, b.y2) for b in boxes])
        out = image.copy()
        for b in boxes:
            out[b.y1:b.y2, b.x1:b.x2] = 240
        return out

    monkeypatch.setattr("app.config.RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr("app.config.PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr("app.manifest_utils.get_manifest_lock", lambda cid: nullcontext())
    monkeypatch.setattr("app.manifest_utils.load_manifest_raw", lambda cid: manifest_state)
    monkeypatch.setattr("app.manifest_utils.save_manifest_raw", lambda cid, m: None)
    monkeypatch.setattr("app.manifest_utils.invalidate_page_render", lambda m, pi: None)
    monkeypatch.setattr("app.editorial_gate.record_chapter_coverage", lambda m, r: None)
    monkeypatch.setattr("app.series_memory.load", lambda key: {"notes": "", "glossary": [], "characters": {}, "address": {}})
    monkeypatch.setattr("app.series_memory.settled_glossary", lambda s, m: {"terms": []})
    monkeypatch.setattr("app.dependencies.pipeline.inpainter.inpaint", fake_inpaint)
    monkeypatch.setattr(contact_sheet.ContactSheetTranslator, "extract_cast_bible", lambda *a, **kw: {})
    monkeypatch.setattr(
        contact_sheet.ContactSheetTranslator,
        "read_sheet",
        lambda self, jpg, *, sheet_num, item_ids, **kw: ContactSheetReadResult(
            items={
                aid: ContactSheetReadItem(
                    item_id=aid, kind="dialogue", font_style="comic", cue="off-screen", src="EIYU.", role="dialogue"
                )
                for aid in item_ids
            },
            model="test-model", usage={}, cost_usd=0.0,
        ),
    )
    monkeypatch.setattr(
        contact_sheet.ContactSheetTranslator,
        "translate_script",
        lambda self, entries, **kw: ScriptTranslateResult(
            setting="modern",
            person_names_verbatim=("Eiyu",),
            cast=(),
            pairs=(),
            glossary=(),
            translations={str(e["id"]): "Eiyu!" for e in entries},
            speakers={},
            missing_ids=frozenset(),
        ),
    )

    class _Runner(chapter_flow.ChapterFlowMixin):
        def __init__(self):
            self.job = SimpleNamespace(chapter_id="ch-prop", cancel_requested=False, request_ledger=RequestLedger(), detail="")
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
        async def _ensure_chapter_setting(self, *a, **kw): return "modern"
        def _join_stacked_lines(self, indices): return None

    asyncio.run(_Runner().chapter_contact_sheet_translate())
    assert inpainted_calls == [[(55, 55, 185, 115)]]
    assert manifest_state["pages"][0]["boxes"][0]["safe_to_inpaint"] is True
    updated_clean = np.asarray(Image.open(proc_dir / "clean_p1.png"))
    assert float(updated_clean[60:110, 60:180].mean()) >= 235.0


def test_raw_font_style_maps_cleanly_and_skips_pixel_matcher(monkeypatch):
    from app.render import visual_font_matcher
    from app.routers.render_commit import _resolve_snapshot_fonts

    # Pixel matcher must NOT override Vision-classified raw_font_style or container=None verified balloons.
    monkeypatch.setattr(
        visual_font_matcher,
        "match_font",
        lambda *_: ("emphasis.bangers", {"reason": "source_glyph_match", "margin": 0.15}),
    )
    page = {
        "text_objects": [
            {
                "id": "t1",
                "raw_font_style": "brush",
                "typography_role": "title",
                "style": {"font": "auto"},
                "font_selection_mode": "auto",
                "translation": "Biên Niên Sử Ma Giáo",
            },
            {
                "id": "t2",
                "raw_font_style": "tech",
                "typography_role": "system_ui",
                "style": {"font": "auto"},
                "font_selection_mode": "auto",
                "translation": "Kiểm phiếu đã hoàn tất.",
            },
            {
                "id": "t3",
                "container": None,
                "verified_balloon": True,
                "typography_role": "dialogue",
                "style": {"font": "auto"},
                "font_selection_mode": "auto",
                "translation": "Nỗi đau này… không dễ nguôi.",
            },
            {
                "id": "t4",
                "raw_font_style": "brush",
                "style": {"font": "narration.lora"},
                "font_selection_mode": "user",
                "translation": "Người dùng tự chọn font",
            },
        ]
    }
    styles = {"fonts": {}}
    _resolve_snapshot_fonts(page, styles, lambda: np.zeros((20, 20, 3), dtype=np.uint8))
    assert styles["fonts"]["t1"] == "skill.protest-revolution"
    assert styles["fonts"]["t2"] == "skill.chakra-petch"
    assert styles["fonts"]["t3"] == "dialogue.mac-dinh-3"
    # Explicit user choice still wins over raw_font_style
    assert styles["fonts"]["t4"] == "narration.lora"

    # Also ensure U+2026 ellipsis no longer disqualifies dialogue.mac-dinh-3 in visual_font_matcher
    ids = [r.id for r in visual_font_matcher._candidate_records("Nỗi đau này…")]
    assert "dialogue.mac-dinh-3" in ids
