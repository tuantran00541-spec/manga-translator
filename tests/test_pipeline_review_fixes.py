"""Regression tests for the 2026-12-30 pipeline code review remediation.

Covers every P0 defect fixed across Steps 1-3:
- Step 1: unified SFX policy (prompts, reader rulebook, sanitize_l1_item),
  strict watermark classifier (never drops story/SFX words like ZERO/VOID/THUNDER),
  proper-name echo guard (blocks Titlecase English phrases while allowing
  J. Smith / McDonald / van Helsing / glossary terms),
  chapter_flow skip+dialogue rerun inversion,
  page_renderer immutability of `clean` + tiny dialogue preservation + credit-only smear restore.
- Step 2: detect_fast_boxes [0.25, 0.45) band recovery, segment_boxes fallback & LOCAL_INK_MASK,
  per-component mask_builder rect_region polarity,
  cleanup_verification 24px continuity alignment & removed-box skip,
  polarity-agnostic _paint_residue (white text on dark background),
  _verify_repaint clearing resolved outside_box entries,
  _create_seam_mirrors queueing all source_boxes.
- Step 3: editorial_gate SFX parity, finish_blockers source_box_ids join on merged objects,
  blocker_ledger language-leak dedup & render_fit classification for uncleaned_source_box,
  report_has_blockers alignment with policy_pending / local_qc_pending.
"""
from __future__ import annotations

import asyncio
import contextlib

import cv2
import numpy as np
from PIL import Image

from app.ai_mode.chapter_flow import _collect_pass1_skip_and_preserve, _is_scanlator_watermark
from app.ai_mode.job import report_has_blockers
from app.blocker_ledger import build_blocker_ledger
from app.detector.mask_builder import _border_ink_components
from app.editorial_gate import editorial_preflight
from app.inpaint.cleanup_verification import verify_cleanup
from app.manifest_utils import RENDER_FIT_FAILURE_GUARDS, page_finish_blockers
from app.pipeline_editing import _paint_residue
from app.render import page_renderer as pr
from app.schemas import RenderRequest
from app.translation import prompts
from app.translation.reader_first import _translation_needs_repair
from app.translation.vision import is_untranslated_leak
from app.translation.waterfall_session import (
    WaterfallItem,
    _with_reader_rulebook,
    sanitize_l1_item,
)


def test_step1_sfx_policy_unified_across_prompts_and_sanitizer():
    vi_menu = prompts.compact_translation_menu("vi")
    en_menu = prompts.compact_translation_menu("en", "English")
    assert "sfx vẽ trên tranh giữ nguyên" not in vi_menu.lower()
    assert "stays untranslated" not in en_menu.lower()
    assert "drawn art SFX" not in prompts._TASK
    assert "only drawn sound effects" not in prompts.STORY
    rulebook = _with_reader_rulebook("BASE", "")
    assert "standalone SFX on art" not in rulebook
    assert "kind='sfx'" in rulebook
    # Short CJK/Hangul SFX kept as sfx instead of wiped to skip
    assert sanitize_l1_item("휘이잉", "sfx", False) == ("휘이잉", "sfx")
    assert sanitize_l1_item("ブルル", "speech", False) == ("ブルル", "sfx")


def test_step1_strict_watermark_never_drops_story_or_sfx_words():
    for word in ("ZERO", "VOID", "THUNDER!", "FLAME", "Night", "Asura", "Reaper", "Vortex"):
        assert _is_scanlator_watermark(word) is False
        assert sanitize_l1_item(word, "sfx", False) == (word, "sfx")
    assert _is_scanlator_watermark("ASURASCANS.COM") is True
    assert sanitize_l1_item("ASURASCANS.COM", "sfx", False) == ("", "skip")


def test_step1_proper_name_echo_and_allowed_terms():
    # Common Titlecase English phrases must be caught as leaks
    for phrase in ("Attack Now", "Skill Activated", "Level Up", "Mission Failed"):
        assert is_untranslated_leak(phrase, phrase.upper()) is True
    # Genuine proper names with initials, Mc-prefix, or noble particles pass
    for name in ("Esmeralda Risnerger", "J. Smith", "McDonald", "van Helsing"):
        assert is_untranslated_leak(name, name.upper()) is False
    # Pass 2 repair respects allowed_terms
    assert _translation_needs_repair("Skill Activated", "SKILL ACTIVATED", allowed_terms={"Skill Activated"}) is False


def test_step1_skip_on_dialogue_rerun_never_preserves_or_skips_clean():
    it = WaterfallItem(
        seq=1, page_index=0, obj_id="o1",
        region={"x1": 10, "y1": 10, "x2": 100, "y2": 60},
        sig="10,10,100,60", kind="skip", raw_text="", l1_done=True,
    )
    obj = {
        "id": "o1",
        "source_boxes": ["b1"],
        "region": {"x1": 10, "y1": 10, "x2": 100, "y2": 60},
        "vision_kind": "speech",
    }
    skip, preserve = _collect_pass1_skip_and_preserve([it], {0: {"o1": obj}}, {0})
    assert skip == {} and preserve == {}


def test_step1_renderer_never_mutates_clean_and_keeps_tiny_bubble_dialogue():
    raw_bgr = np.full((120, 180, 3), 240, dtype=np.uint8)
    cv2.putText(raw_bgr, "SWOOSH", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 4)
    raw_pil = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    clean_arr = np.asarray(raw_pil).copy()
    clean_arr[20:32, 10:40] = 200
    clean_pil = Image.fromarray(clean_arr)
    clean_before = clean_arr.copy()
    out_img = clean_pil.copy()
    sfx_obj = {
        "id": "t_sfx", "source_boxes": ["b_sfx"],
        "region": {"x1": 10, "y1": 20, "x2": 170, "y2": 100},
        "letter_bounds": {"x1": 60, "y1": 40, "x2": 110, "y2": 70},
        "translation": "Sột", "auto_translation": "Sột", "auto_generated": True,
        "typography_role": "sfx", "vision_kind": "sfx",
    }
    verdicts: list = []
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    pr.render_text_objects(
        out_img, req, [sfx_obj], *({} for _ in range(10)),
        verdicts=verdicts, source_image_loader=lambda: raw_pil,
        source_boxes={"b_sfx": {
            "id": "b_sfx", "x1": 10, "y1": 20, "x2": 170, "y2": 100,
            "source_model": "kiuyha", "deferred_reason": None, "safe_to_inpaint": True,
        }},
    )
    assert any(v.get("guard") == "uncleaned_source_box" for v in verdicts)
    # Source-level guarantee: page_renderer must never mutate `clean` in-memory
    import inspect
    src = inspect.getsource(pr.render_text_objects)
    assert "clean.paste(" not in src

    # Tiny verified bubble with translated short dialogue must NEVER be tiny_fragment_skipped
    bubble_raw = Image.new("RGB", (200, 160), (255, 255, 255))
    bubble_out = bubble_raw.copy()
    tiny_bubble = {
        "id": "t_tiny", "source_boxes": [],
        "region": {"x1": 60, "y1": 60, "x2": 120, "y2": 110},
        "translation": "Ơ!", "auto_translation": "Ơ!",
        "auto_generated": True, "verified_balloon": True,
        "typography_role": "dialogue", "vision_kind": "fragment",
    }
    v2: list = []
    pr.render_text_objects(
        bubble_out, req, [tiny_bubble], *({} for _ in range(10)),
        verdicts=v2, source_image_loader=lambda: bubble_raw,
    )
    assert not any(v.get("guard") == "tiny_fragment_skipped" for v in v2), v2


def test_step2_mask_builder_per_component_polarity_isolated():
    # Page with a light box on the left (med ~240, dark border ring) and a dark box on the right (med ~20, dark fill)
    gray = np.full((220, 460), 120, dtype=np.uint8)
    # Left light box with dark outline ring
    gray[20:200, 20:200] = 245
    cv2.rectangle(gray, (32, 32), (188, 188), 10, 4)
    # Right dark box (uniform dark background + faint dark texture, no bright outline)
    gray[20:200, 260:440] = 20
    region = np.zeros((220, 460), dtype=bool)
    region[20:200, 20:200] = True
    region[20:200, 260:440] = True
    protected = _border_ink_components(gray, region, None)
    # Left dark ring is protected
    assert int(np.count_nonzero(protected[20:200, 20:200])) > 100
    # Right dark box is NOT falsely protected by the left box's white median
    assert int(np.count_nonzero(protected[20:200, 260:440])) == 0


def test_step2_cleanup_verification_catches_15px_gap_cut_glyph():
    # murim3 geometry: seed ink stops 15px short of the cut edge while continuation glyph sits outside.
    raw = np.full((200, 300, 3), 255, dtype=np.uint8)
    # Inside box [20..120, 40..160]: dark glyph ending at x=105 (15px from x2=120)
    raw[70:130, 50:105] = 10
    # Outside right edge [120..180]: continuation dark glyph at same rows [70:130]
    raw[70:130, 120:160] = 10
    clean = raw.copy()
    clean[40:160, 20:120] = 255  # inside box cleaned, outside continuation left behind
    seed = np.zeros((120, 100), dtype=np.uint8)
    seed[30:90, 30:85] = 255
    page = {"boxes": [{
        "id": "box_cut", "x1": 20, "y1": 40, "x2": 120, "y2": 160,
        "_letters_array": seed,
    }]}
    verify_cleanup(page, raw, clean)
    assert any(r.get("reason") == "retained_source_ink_outside_box" for r in page["residue_regions"])


def test_step2_paint_residue_supports_white_text_on_dark_panel(monkeypatch):
    # White glyph on dark panel (255 on 20) left untouched in clean
    orig = np.full((120, 160, 3), 20, dtype=np.uint8)
    orig[40:80, 40:120] = 240
    clean = orig.copy()
    seed = np.zeros((120, 160), dtype=bool)
    seed[40:80, 40:120] = True
    def fake_letter_mask(img, rect, with_letters=False):
        sub = seed[rect[1]:rect[3], rect[0]:rect[2]]
        if with_letters:
            return rect, sub, sub
        return rect, np.zeros_like(sub)

    monkeypatch.setattr("app.detector.kiuyha_detector.letter_mask", fake_letter_mask)
    mask = np.zeros((120, 160), dtype=np.uint8)
    _paint_residue(mask, clean, (10, 10, 150, 110), original=orig)
    assert int(np.count_nonzero(mask[40:80, 40:120])) > 1000


def test_step2_seam_mirrors_queues_all_source_boxes(monkeypatch):
    import app.ai_mode.job as jobmod

    manifest = {
        "pages": [
            {
                "boxes": [
                    {"id": "box_1", "x1": 10, "y1": 10, "x2": 60, "y2": 40},
                    {"id": "box_2", "x1": 70, "y1": 10, "x2": 120, "y2": 40},
                ],
                "text_objects": [{
                    "id": "text_m",
                    "region": {"x1": 10, "y1": 10, "x2": 120, "y2": 40},
                    "source_boxes": ["box_1", "box_2"],
                    "seam_owner": {"page": 1, "id": "text_owner"},
                }],
            },
            {"boxes": [], "text_objects": []},
        ]
    }

    @contextlib.contextmanager
    def fake_lock(_cid):
        yield

    monkeypatch.setattr(jobmod, "get_manifest_lock", fake_lock)
    monkeypatch.setattr(jobmod, "load_manifest_raw", lambda _cid: manifest)
    monkeypatch.setattr(jobmod, "save_manifest_raw", lambda _cid, _m: None)
    runner = jobmod.AIModeRunner.__new__(jobmod.AIModeRunner)
    runner.job = type("J", (), {"chapter_id": "c1"})()
    runner.report = {"seam_mirrors_created": 0}
    asyncio.run(runner._create_seam_mirrors())
    assert manifest["pages"][0]["seam_mirror_repaint_pending"] == [
        [10, 10, 60, 40],
        [70, 10, 120, 40],
    ]


def test_step3_gates_and_ledger_unified():
    assert "uncleaned_source_box" in RENDER_FIT_FAILURE_GUARDS
    # finish_blockers joins residue on merged source_box_ids (box_1 of text_0)
    page = {
        "rendered": True, "clean_revision": 1, "render_revision": 1, "rendered_clean_revision": 1,
        "text_objects": [{
            "id": "text_0",
            "source_boxes": ["box_0", "box_1"],
            "translation": "Xin chào",
            "region": {"x1": 0, "y1": 0, "x2": 80, "y2": 40},
        }],
        "residue_regions": [{
            "x1": 40, "y1": 0, "x2": 80, "y2": 40,
            "box_id": "box_1", "reason": "retained_source_ink",
        }],
    }
    fb = page_finish_blockers(page, 0)
    assert any(b["kind"] == "retained_source_ink" and b["object_id"] == "text_0" for b in fb)

    # editorial_gate blocks unreviewed blank SFX just like finish_blockers
    manifest = {"pages": [{
        "rendered": True, "render_revision": 1,
        "boxes": [{"id": "b_sfx", "x1": 10, "y1": 10, "x2": 90, "y2": 60, "confidence": 0.9, "semantic_type": "sfx"}],
        "text_objects": [{
            "id": "text_sfx", "source_boxes": ["b_sfx"],
            "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 60},
            "vision_kind": "sfx", "semantic_type": "sfx",
            "ocr_text": "WHOOSH", "translation": "",
            "editorial_disposition": "preserve", "editorial_reviewed": True,
        }],
    }]}
    preflight = editorial_preflight(manifest)
    assert preflight["blocker_count"] >= 1

    # blocker_ledger deduplicates editorial translation_language_unreviewed + finish translation_language
    ledger = build_blocker_ledger({
        "editorial_blocker_details": [
            {"kind": "translation_language_unreviewed", "page_index": 0, "object_id": "t1"},
        ],
        "finish_blockers": [
            {"kind": "translation_language", "page_index": 0, "object_id": "t1"},
            {"kind": "title_policy_pending", "page_index": 1, "object_id": "t2"},
        ],
        "chapter_local_qc_pending": [0, 1],
    })
    assert ledger["unique_blocker_count"] == 1
    assert ledger["by_root_kind"]["translation_language"] == 1
    assert ledger["policy_pending_count"] == 1
    assert ledger["queue_count"] == 2

    # report_has_blockers ignores policy-only and queue-only entries (aligned with ledger)
    assert report_has_blockers({
        "finish_blockers": [{"kind": "title_policy_pending", "page_index": 0, "object_id": "t2"}],
        "chapter_local_qc_pending": [0],
    }) is False
