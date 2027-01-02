"""Academy Veteran ch5 OPEN fixes (2026-12-30, second pass).

1. Retained-ink blockers 82: verify_cleanup's delta branch measured
   unchanged pixels over the whole grown letters seed (which includes
   bubble interior background), so clean white bubbles scored ~0.61
   unchanged > 0.55 threshold. 51/174 ch5 boxes flagged by that branch
   alone; forensic retained (ink-restricted) median was 0.
2. p024 tilted sign: detector OBB attach is blocked by a (fake) bubble
   outline, so angle_deg stayed 0 and axis-aligned text spilled off the
   14.7-degree sign. Letters-mask PCA recovers the angle for ui signs.
3. p000/p086 credit smear: non_story logo half-erased (seed retained
   share 0.16/0.43 vs <=0.06 for cleanly erased credits) left
   "A...NS...M" smear. Preserve the raw credit instead of the smear.
4. p000 tiny skip fragment ("Học viện", 46x34, part of title art)
   below readable floor painted ant text + render_fit blocker.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

import app.render.page_renderer as pr
from app.inpaint.cleanup_verification import verify_cleanup
from app.image_io import encode_mask
from app.schemas import RenderRequest


def test_verify_cleanup_clean_bubble_grown_seed_not_retained():
    raw = np.full((240, 240, 3), 255, np.uint8)
    # Glyph strokes inside a white bubble.
    for x in range(50, 190, 28):
        raw[80:160, x:x + 14] = 0
    clean = np.full_like(raw, 255)
    # Grown letters seed: covers glyphs + interior background between them.
    seed = np.zeros((200, 200), np.uint8)
    seed[20:180, 20:180] = 255
    page = {"boxes": [{
        "id": "box_bubble", "x1": 20, "y1": 20, "x2": 220, "y2": 220,
        "_letters_array": seed,
    }]}
    verify_cleanup(page, raw, clean)
    assert page["residue_regions"] == [], page["residue_regions"]


def test_verify_cleanup_still_flags_uncleaned_glyphs():
    raw = np.full((240, 240, 3), 255, np.uint8)
    for x in range(50, 190, 28):
        raw[80:160, x:x + 14] = 0
    clean = raw.copy()  # nothing erased
    seed = np.zeros((200, 200), np.uint8)
    seed[20:180, 20:180] = 255
    page = {"boxes": [{
        "id": "box_bubble", "x1": 20, "y1": 20, "x2": 220, "y2": 220,
        "_letters_array": seed,
    }]}
    verify_cleanup(page, raw, clean)
    assert any(r["reason"] == "retained_source_ink"
               for r in page["residue_regions"])


def _render(objects, raw_pil, clean_pil):
    verdicts: list = []
    out = clean_pil.copy()
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    pr.render_text_objects(
        out, req, objects, *({} for _ in range(10)),
        verdicts=verdicts, source_image_loader=lambda: raw_pil,
    )
    return out, verdicts


