from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from app.ai_mode.job import AIModeJob, AIModeSettings
from app.ai_mode.job_rendering import AIModeRenderingMixin, _page_needs_render
from app.ai_providers import PROVIDERS
from app.inpaint.cleanup_verification import verify_cleanup
from app.image_io import encode_mask
import app.render.page_renderer as pr
from app.render.source_size import source_cap_from_mask, source_cap_px
from app.render.text_renderer import render_text_in_box
from app.schemas import RenderRequest


def test_d5_source_cap_survives_giant_edge_glyphs_and_tiny_specks():
    # s87 / s84 pattern: giant glyph touching edge + >0.9*h inside tight letter_bounds + 2 small 39px fragments
    ink = np.zeros((225, 280), dtype=np.uint8)
    ink[5:210, 0:95] = 255  # 205px tall glyph touching x=0 (>0.9*225=202.5)
    ink[5:210, 120:215] = 255  # 205px tall second glyph
    ink[160:199, 235:255] = 255  # 39px fragment
    ink[160:199, 258:275] = 255  # 39px fragment
    cap = source_cap_from_mask(ink, min_pieces=1)
    assert cap is not None and cap >= 180, cap

    # s29 / s95 pattern: real glyph (125px / 39px) alongside 3 tiny 6-10px punctuation specks
    dots_ink = np.zeros((180, 180), dtype=np.uint8)
    dots_ink[20:145, 70:115] = 255  # 125px main glyph
    for dx in (20, 40, 60):
        dots_ink[155:163, dx:dx + 8] = 255  # three 8x8 dots
    cap_dots = source_cap_from_mask(dots_ink, min_pieces=3)
    assert cap_dots is not None and cap_dots >= 100, cap_dots


def test_d5_page_renderer_overrides_baked_tiny_manifest_source_cap(monkeypatch):
    orig_bgr = np.full((260, 260, 3), 245, dtype=np.uint8)
    cv2.putText(orig_bgr, "CHAEBOL", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10), 8)
    orig_pil = Image.fromarray(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))
    clean_pil = Image.new("RGB", (260, 260), (245, 245, 245))

    captured: list[int | None] = []
    real_draw = pr.render_text_in_box

    def _spy_draw(*args, **kwargs):
        captured.append(kwargs.get("source_cap_px"))
        return real_draw(*args, **kwargs)

    monkeypatch.setattr(pr, "render_text_in_box", _spy_draw)

    obj = {
        "id": "baked_tiny",
        "shape": "rectangle",
        "region": {"x1": 10, "y1": 40, "x2": 250, "y2": 210},
        "letter_bounds": {"x1": 10, "y1": 40, "x2": 250, "y2": 210},
        "source_cap_px": 13,  # already baked tiny cap in manifest!
        "ocr_text": "재벌",
        "translation": "Chaebol",
        "auto_translation": "Chaebol",
        "auto_generated": True,
        "origin": "detector",
        "auto_geometry": {"x1": 10, "y1": 40, "x2": 250, "y2": 210},
        "style": {"color": "auto", "font": "emphasis.anton", "fontSize": "auto"},
        "typography_role": "shout",
    }
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    pr.render_text_objects(clean_pil, req, [obj], *({} for _ in range(10)), source_image_loader=lambda: orig_pil)
    assert captured and captured[0] is not None and captured[0] >= 35, captured


def test_d5_dot_only_bubble_does_not_collapse_to_1px_dots():
    img = Image.new("RGB", (90, 70), "white")
    stats: dict = {}
    out = render_text_in_box(
        img.copy(),
        "...",
        (10, 10, 80, 60),
        font_name="dialogue.mac-dinh-3",
        container="bubble",
        source_cap_px=6,
        compose_layout=True,
        stats=stats,
    )
    assert stats.get("size", 0) >= 12, stats
    arr = np.asarray(out.convert("L"))
    assert int(np.count_nonzero(arr < 200)) >= 12


def test_d4_verify_cleanup_catches_partial_ghost_residue():
    raw = np.full((80, 120, 3), 240, dtype=np.uint8)
    raw[20:60, 20:95] = 20  # large ink block
    seed = np.zeros((80, 120), dtype=np.uint8)
    seed[20:60, 20:95] = 255
    clean = raw.copy()
    # Erase only 35% of ink -> 65% retained ghost (previously passed <75% threshold!)
    clean[20:34, 20:95] = 240
    page = {"boxes": [{"id": "b1", "x1": 0, "y1": 0, "x2": 120, "y2": 80, "safe_to_inpaint": True, "letters_mask": encode_mask(seed)}]}
    verify_cleanup(page, raw, clean)
    assert not page["cleanup_verified"]
    assert page["residue_regions"] and page["residue_regions"][0]["box_id"] == "b1"


def test_d4_b3_overset_triggers_render_and_b1_skips_uncleaned_deferred_box():
    # B3: _page_needs_render returns True when translate-time recorded balloon_overset on already-rendered PNG
    manifest = {
        "pages": [
            {
                "skipped": False,
                "render_skipped_objects": [],
                "render_layout_issue_types": {"t1": "balloon_overset"},
                "text_objects": [{
                    "id": "t1",
                    "auto_generated": True,
                    "translation": "Quá dài",
                    "auto_translation": "Quá dài",
                    "region": {"x1": 10, "y1": 10, "x2": 90, "y2": 60},
                }],
            }
        ]
    }
    assert _page_needs_render("deadbeef", 0, manifest) is True

    # B1: deferred box with untouched raw ink triggers uncleaned_source_box instead of drawing on raw ink
    raw_bgr = np.full((120, 180, 3), 240, dtype=np.uint8)
    cv2.putText(raw_bgr, "E MART", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 4)
    raw_pil = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    clean_pil = raw_pil.copy()  # uncleaned!
    verdicts: list = []
    obj = {
        "id": "t_def",
        "source_boxes": ["b_def"],
        "region": {"x1": 10, "y1": 20, "x2": 170, "y2": 100},
        "letter_bounds": {"x1": 10, "y1": 20, "x2": 170, "y2": 100},
        "translation": "Siêu thị E",
        "auto_translation": "Siêu thị E",
        "auto_generated": True,
    }
    source_boxes = {"b_def": {"id": "b_def", "x1": 10, "y1": 20, "x2": 170, "y2": 100, "source_model": "kiuyha", "deferred_reason": "missing_glyph_mask", "safe_to_inpaint": False}}
    req = RenderRequest(chapter_id="test", page_index=0, translations={})
    out_img = clean_pil.copy()
    pr.render_text_objects(
        out_img, req, [obj], *({} for _ in range(10)),
        verdicts=verdicts, source_image_loader=lambda: raw_pil, source_boxes=source_boxes,
    )
    assert any(v.get("guard") == "uncleaned_source_box" for v in verdicts), verdicts
    assert np.array_equal(np.asarray(out_img), np.asarray(clean_pil))


def test_d4_prerender_rescue_uses_hybrid_api_when_enabled_else_falls_back_to_lama(tmp_path, monkeypatch):
    import app.config as app_cfg
    import app.dependencies as deps
    import app.inpaint.api_inpaint as api_inp
    import app.ai_mode.job_rendering as jr
    import app.manifest_utils as mu

    cid = "a1b2c3d4"
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / cid).mkdir(parents=True)
    (proc_dir / cid).mkdir(parents=True)

    raw_bgr = np.full((140, 220, 3), 240, dtype=np.uint8)
    cv2.putText(raw_bgr, "FINAL", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 5)
    orig_p = raw_dir / cid / "000.png"
    clean_p = proc_dir / cid / "clean_000.png"
    cv2.imwrite(str(orig_p), raw_bgr)
    cv2.imwrite(str(clean_p), raw_bgr)  # deferred -> clean identical to raw

    manifest = {
        "chapter_id": cid,
        "pages": [{
            "original": str(orig_p),
            "clean": str(clean_p),
            "boxes": [{"id": "b1", "x1": 10, "y1": 20, "x2": 200, "y2": 110, "deferred_reason": "missing_glyph_mask", "safe_to_inpaint": False}],
            "text_objects": [{
                "id": "t1", "source_boxes": ["b1"], "region": {"x1": 10, "y1": 20, "x2": 200, "y2": 110},
                "translation": "Cuối cùng", "auto_translation": "Cuối cùng", "auto_generated": True,
            }],
        }],
    }

    monkeypatch.setattr(app_cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(app_cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(mu, "get_manifest_lock", lambda c: nullcontext())
    monkeypatch.setattr(mu, "load_manifest_raw", lambda c: manifest)
    monkeypatch.setattr(mu, "save_manifest_raw", lambda c, m: None)

    calls: list[str] = []

    class _FakePipe:
        def repaint_mask_ai(self, c, pi, mask, **kw):
            calls.append("ai")
            cv2.imwrite(str(clean_p), np.full_like(raw_bgr, 240))
            return manifest

        def repaint_mask(self, c, pi, mask, *, force_lama=False):
            calls.append(f"lama:{force_lama}")
            cv2.imwrite(str(clean_p), np.full_like(raw_bgr, 240))
            return manifest

    monkeypatch.setattr(deps, "pipeline", _FakePipe())

    class _Runner(AIModeRenderingMixin):
        def __init__(self):
            self.job = SimpleNamespace(chapter_id=cid, cancel_requested=False)
            self.report = {}

        def _manifest(self):
            return manifest

    # Case 1: Hybrid Clean enabled -> uses repaint_mask_ai
    monkeypatch.setattr(api_inp, "load_inpaint_settings", lambda: {"enabled": True, "hybrid_auto": True, "max_api_calls_per_chapter": 3})
    r1 = _Runner()
    r1._recover_uncleaned_translated_regions(0)
    assert calls == ["ai"]
    assert r1.report.get("clean_rescue_ai") == 1

    # Case 2: Reset uncleaned image & disable Hybrid Clean -> falls back automatically to force_lama=True
    calls.clear()
    cv2.imwrite(str(clean_p), raw_bgr)
    monkeypatch.setattr(api_inp, "load_inpaint_settings", lambda: {"enabled": False, "hybrid_auto": False, "max_api_calls_per_chapter": 3})
    r2 = _Runner()
    r2._recover_uncleaned_translated_regions(0)
    assert calls == ["lama:True"]
    assert r2.report.get("clean_rescue_lama") == 1

    # Case 3: Repeated rescue call on identical clean bytes is skipped by 1-shot digest guard
    calls.clear()
    cv2.imwrite(str(clean_p), raw_bgr)
    manifest["pages"][0].pop("rescue_attempted", None)
    manifest["pages"][0].pop("rescue_clean_digest", None)
    r3 = _Runner()
    # Stub repaint as no-op so clean bytes don't change -> digest stays same, must NOT refire
    monkeypatch.setattr(deps.pipeline, "repaint_mask", lambda *a, **kw: manifest)
    r3._recover_uncleaned_translated_regions(0)
    assert r3.report.get("clean_rescue_lama") == 1
    r3._recover_uncleaned_translated_regions(0)
    assert r3.report.get("clean_rescue_lama") == 1

    # Case 4: Spotless clean + static deferred/residue metadata does NOT trigger rescue
    manifest["pages"][0].pop("rescue_attempted", None)
    manifest["pages"][0].pop("rescue_clean_digest", None)
    manifest["pages"][0]["residue_regions"] = [{"x1": 10, "y1": 20, "x2": 200, "y2": 110}]
    cv2.imwrite(str(clean_p), np.full_like(raw_bgr, 240))
    r4 = _Runner()
    r4._recover_uncleaned_translated_regions(0)
    assert r4.report.get("clean_rescue_lama") is None

