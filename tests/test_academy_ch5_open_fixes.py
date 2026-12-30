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


def test_tilted_ui_sign_renders_rotated():
    # Diagonal letters band (+15 deg) on a dark sign panel.
    h, w = 420, 760
    raw = np.full((h, w, 3), 40, np.uint8)
    seed = np.zeros((300, 640), np.uint8)
    for i, x in enumerate(range(40, 600, 56)):
        y = int(60 + (x - 40) * 0.268)  # tan(15 deg)
        seed[y:y + 90, x:x + 34] = 255
        raw[60 + y:150 + y, 60 + x:94 + x] = 220
    raw_pil = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    clean_pil = Image.new("RGB", (w, h), (40, 40, 40))
    obj = {
        "id": "t_sign", "source_boxes": [],
        "region": {"x1": 60, "y1": 60, "x2": 700, "y2": 360},
        "letter_bounds": {"x1": 100, "y1": 110, "x2": 680, "y2": 330},
        "letters_mask": encode_mask(seed),
        "translation": "PHÒNG HỒ SƠ DI TÍCH BẮC ÂU",
        "auto_translation": "PHÒNG HỒ SƠ DI TÍCH BẮC ÂU",
        "auto_generated": True,
        "typography_role": "system_ui", "vision_kind": "ui",
    }
    out, verdicts = _render([obj], raw_pil, clean_pil)
    changed = np.max(
        np.abs(np.asarray(out).astype(int) - 40), axis=2) > 30
    ys, xs = np.nonzero(changed)
    assert len(xs) > 500, verdicts
    left = ys[xs < np.median(xs)].mean()
    right = ys[xs >= np.median(xs)].mean()
    # Rotated with the sign: right half sits lower than left half.
    assert right - left > 25, (left, right, verdicts)


def test_non_story_smear_preserves_raw_credit():
    h, w = 200, 520
    raw = np.full((h, w, 3), 30, np.uint8)
    cv2.putText(raw, "ASURASCANS.COM", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (230, 230, 230), 4)
    seed = (cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) > 120).astype(np.uint8) * 255
    seed = seed[40:160, 10:510]
    # Half-erased clean: right half smeared away, left glyphs remain.
    clean = raw.copy()
    clean[:, 200:430] = 30  # middle erased, edge glyphs remain (smear)
    raw_pil = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    clean_pil = Image.fromarray(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
    obj = {
        "id": "t_credit", "source_boxes": [],
        "region": {"x1": 10, "y1": 40, "x2": 510, "y2": 160},
        "letter_bounds": {"x1": 20, "y1": 70, "x2": 500, "y2": 130},
        "letters_mask": encode_mask(seed),
        "translation": "", "auto_translation": "",
        "auto_generated": True,
        "typography_role": "sfx", "vision_kind": "skip",
        "editorial_disposition": "non_story",
        "source_read": "ASURASCANS.COM",
    }
    out, verdicts = _render([obj], raw_pil, clean_pil)
    # Raw credit restored in the region instead of the smear.
    region_out = np.asarray(out)[40:160, 10:510]
    region_raw = np.asarray(raw_pil)[40:160, 10:510]
    assert np.array_equal(region_out, region_raw), verdicts


def test_tiny_skip_fragment_below_floor_not_painted_or_blocked():
    raw_pil = Image.new("RGB", (200, 160), (240, 240, 240))
    clean_pil = raw_pil.copy()
    obj = {
        "id": "t_frag", "source_boxes": [],
        "region": {"x1": 60, "y1": 60, "x2": 106, "y2": 94},
        "letter_bounds": {"x1": 72, "y1": 65, "x2": 89, "y2": 85},
        "translation": "Học viện", "auto_translation": "Học viện",
        "auto_generated": True,
        "typography_role": "sfx", "vision_kind": "skip",
    }
    out, verdicts = _render([obj], raw_pil, clean_pil)
    assert not any(v.get("guard") == "below_readable_floor"
                   for v in verdicts), verdicts
    assert np.array_equal(np.asarray(out), np.asarray(clean_pil)), verdicts
