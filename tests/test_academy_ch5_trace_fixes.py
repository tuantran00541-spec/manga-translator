"""Academy Veteran ch5 forensic trace fixes (2026-12-30).

1. p020#0 lost dialogue: Pass 2 returned '"Esmeralda Risnerger."' for
   source '"ESMERALDA RISNERGER."' — a proper-name-only line whose correct
   Vietnamese rendering is the name verbatim.  The source-echo leak guard
   flagged it, leak repair returned the same name, the id was dropped,
   rescue retries looped on the same verdict, and the cleaned bubble
   rendered empty (translated 158/159, errors=1).

2. p059#0 / p048#3 / p071#0 SFX double-text: CTD letters mask covered
   only a fragment of the Kiuyha SFX box, clean left the Korean glyphs
   essentially untouched (retained ink 0.42-0.75 forensic), yet render
   drew the Vietnamese SFX on top.  The uncleaned-source guard only ran
   for deferred boxes; these boxes were safe_to_inpaint=True.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

import app.render.page_renderer as pr
from app.schemas import RenderRequest
from app.translation.reader_first import _translation_needs_repair
from app.translation.vision import is_untranslated_leak


def test_proper_name_only_echo_is_not_a_leak():
    assert is_untranslated_leak(
        '"Esmeralda Risnerger."', '"ESMERALDA RISNERGER."') is False
    assert _translation_needs_repair(
        '"Esmeralda Risnerger."', '"ESMERALDA RISNERGER."') is False
    # English echoes stay leaks, including all-caps sign text the model
    # failed to translate (no Titlecase name shape).
    assert is_untranslated_leak("YOU FOOL", "YOU FOOL") is True
    assert is_untranslated_leak(
        "NORTHERN EUROPEAN RUINS RECORDS ROOM",
        "NORTHERN EUROPEAN RUINS RECORDS ROOM") is True
    assert is_untranslated_leak("HONESTLY,", "HONESTLY,") is True


def _sfx_obj():
    return {
        "id": "t_sfx",
        "source_boxes": ["b_sfx"],
        "region": {"x1": 10, "y1": 20, "x2": 170, "y2": 100},
        "letter_bounds": {"x1": 60, "y1": 40, "x2": 110, "y2": 70},
        "translation": "Sột",
        "auto_translation": "Sột",
        "auto_generated": True,
        "typography_role": "sfx",
        "vision_kind": "sfx",
    }


def _source_boxes():
    return {"b_sfx": {
        "id": "b_sfx", "x1": 10, "y1": 20, "x2": 170, "y2": 100,
        "source_model": "kiuyha", "deferred_reason": None,
        "safe_to_inpaint": True,
    }}


def test_uncleaned_sfx_is_preserved_not_drawn_over():
    raw_bgr = np.full((120, 180, 3), 240, dtype=np.uint8)
    cv2.putText(raw_bgr, "SWOOSH", (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 4)
    raw_pil = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    # Clean barely touched the glyphs (smear on a corner only).
    clean_pil = raw_pil.copy()
    clean_arr = np.asarray(clean_pil).copy()
    clean_arr[20:32, 10:40] = 200
    clean_pil = Image.fromarray(clean_arr)
    verdicts: list = []
    out_img = clean_pil.copy()
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    pr.render_text_objects(
        out_img, req, [_sfx_obj()], *({} for _ in range(10)),
        verdicts=verdicts, source_image_loader=lambda: raw_pil,
        source_boxes=_source_boxes(),
    )
    assert any(v.get("guard") == "uncleaned_source_box" for v in verdicts), verdicts
    # Raw SFX repainted (smear undone), no Vietnamese drawn over it.
    assert np.array_equal(np.asarray(out_img), np.asarray(raw_pil))


def test_cleaned_sfx_still_renders():
    raw_bgr = np.full((120, 180, 3), 240, dtype=np.uint8)
    cv2.putText(raw_bgr, "SWOOSH", (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 4)
    raw_pil = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    clean_pil = Image.new("RGB", (180, 120), (240, 240, 240))
    verdicts: list = []
    out_img = clean_pil.copy()
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    pr.render_text_objects(
        out_img, req, [_sfx_obj()], *({} for _ in range(10)),
        verdicts=verdicts, source_image_loader=lambda: raw_pil,
        source_boxes=_source_boxes(),
    )
    assert not any(v.get("guard") == "uncleaned_source_box" for v in verdicts), verdicts
    assert not np.array_equal(np.asarray(out_img), np.asarray(clean_pil))
