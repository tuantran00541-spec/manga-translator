from __future__ import annotations

import asyncio
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

import app.ai_mode.job as ai_job
from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
from app.ai_mode.seams import (
    drop_overlapping_letters,
    set_letter_bounds,
    sync_seam_mirrors,
)
from app.ai_providers import PROVIDERS
from app.detector.bubble_mask import MASK_ROWS, derive_bubble_mask
from app.image_io import encode_mask
from app.mask_store import decode_mask_value
from app.render.page_renderer import RenderRequest, _ink_mask, render_text_objects
from app.render.source_size import source_ink_hex
from app.render.text_renderer import render_text_in_box
from app.text_objects import ensure_page_text_objects
from app.translation.vision import _line_is_english

FONT = "dialogue.mac-dinh-3"


def _mask_from_widths(widths: list[int], bbox: tuple[int, int, int, int], kind: str = "bubble") -> dict:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    rows = []
    half = (x2 - x1) // 2
    for w in widths:
        lo = max(0, half - w // 2)
        hi = min(x2 - x1, lo + w)
        rows.append([[lo, hi]] if hi > lo else [])
    return {"bbox": [x1, y1, x2, y2], "cx": cx, "cy": cy, "rows": rows, "kind": kind}


def test_render_one_records_blocker_and_keeps_translation(monkeypatch):
    from app.dependencies import pipeline
    import app.routers.export as export_router
    import app.routers.render_commit as render_commit

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {
        "pages": [
            {
                "text_objects": [
                    {
                        "id": "text_ok",
                        "region": region,
                        "translation": "Được",
                        "auto_translation": "Được",
                    },
                    {
                        "id": "text_long",
                        "region": region,
                        "translation": "Rất dài",
                        "auto_translation": "Rất dài",
                    },
                ]
            }
        ]
    }
    calls, preserved = [], []

    def render(req):
        calls.append(len(calls) + 1)
        return {"skipped_objects": ["text_long"]}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export_router, "_render_request_from_page", lambda chapter_id, index, page: (index, page))
    monkeypatch.setattr(
        pipeline,
        "preserve_and_reinpaint",
        lambda chapter_id, index, regions, **_kwargs: preserved.append((index, regions)),
        raising=False,
    )

    job = AIModeJob(
        job_id="j1",
        settings=AIModeSettings(url="https://example.com", provider="openai", model="m"),
        chapter_id="a1b2c3d6",
        stage="render",
        stages={"render": {"done": 0, "total": 0, "detail": ""}},
    )
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda index: None)

    asyncio.run(runner._render_one(0))

    # I-R3: one render, one recorded blocker, source pixels never restored.
    assert preserved == []
    assert len(calls) == 1
    assert runner.report["restored_regions"] == 0
    assert runner.report["render_fit_blockers"] == 1
    blockers = manifest["pages"][0]["render_blockers"]
    assert [b["object_id"] for b in blockers] == ["text_long"]
    restored_obj = manifest["pages"][0]["text_objects"][1]
    assert restored_obj["translation"] == "Rất dài"
    assert restored_obj["auto_translation"] == "Rất dài"
    assert restored_obj["render_blocker"]


def test_export_records_fit_blocker_and_keeps_translation(monkeypatch, tmp_path):
    import app.config as config
    import app.dependencies as deps
    import app.manifest_utils as manifests
    import app.routers.export as export_router

    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", tmp_path)
    chapter_id = "e1f2a3b4"
    chap_dir = tmp_path / chapter_id
    chap_dir.mkdir(parents=True)
    manifest = {
        "pages": [
            {
                "text_objects": [
                    {
                        "id": "text_long",
                        "region": {"x1": 10, "y1": 10, "x2": 50, "y2": 50},
                        "translation": "Dài",
                        "auto_translation": "Dài",
                    }
                ]
            }
        ]
    }
    (chap_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    preserved, rerender_calls = [], []

    monkeypatch.setattr(
        deps.pipeline,
        "preserve_and_reinpaint",
        lambda cid, idx, regs, **_kwargs: preserved.append((idx, regs)),
        raising=False,
    )

    def fake_render(req):
        rerender_calls.append(req.translations)
        if len(rerender_calls) == 1:
            return {"skipped_objects": ["text_long"]}
        return {"skipped_objects": []}

    monkeypatch.setattr(export_router, "render_page", fake_render)
    # I-R3: the fit failure becomes a blocker; no restore, no re-render loop.
    blockers = export_router._record_fit_blockers(chapter_id, 0, ["text_long"])
    assert preserved == []
    assert rerender_calls == []
    assert len(blockers) == 1
    assert blockers[0]["id"] == "text_long"
    assert blockers[0]["page"] == 1
    saved = json.loads((chap_dir / "manifest.json").read_text(encoding="utf-8"))
    obj = saved["pages"][0]["text_objects"][0]
    assert obj["translation"] == "Dài"
    assert obj["auto_translation"] == "Dài"
    assert obj["render_blocker"] == "render_fit_failed"
    assert saved["pages"][0]["render_blockers"][0]["object_id"] == "text_long"


def test_set_letter_bounds_preserves_multigroup_rect_and_cuts_double_lobe_only():
    letters = np.zeros((160, 100), dtype=np.uint8)
    letters[10:30, 20:80] = 255
    letters[120:145, 20:80] = 255
    rect_page = {
        "boxes": [
            {
                "id": "b_rect",
                "x1": 0,
                "y1": 0,
                "x2": 100,
                "y2": 160,
                "letters_mask": encode_mask(letters),
                "bubble_mask": None,
            }
        ],
        "text_objects": [
            {
                "id": "text_rect",
                "source_boxes": ["b_rect"],
                "region": {"x1": 0, "y1": 0, "x2": 100, "y2": 160},
            }
        ],
    }
    set_letter_bounds(rect_page)
    assert rect_page["text_objects"][0]["letter_bounds"] == {"x1": 20, "y1": 10, "x2": 80, "y2": 145}

    widths = [80] * 8 + [20] * 4 + [80] * 12
    pinched = _mask_from_widths(widths, (0, 0, 100, 160), kind="bubble")
    lobe_page = {
        "boxes": [
            {
                "id": "b_lobe",
                "x1": 0,
                "y1": 0,
                "x2": 100,
                "y2": 160,
                "letters_mask": encode_mask(letters),
                "bubble_mask": pinched,
            }
        ],
        "text_objects": [
            {
                "id": "text_lobe",
                "source_boxes": ["b_lobe"],
                "region": {"x1": 0, "y1": 0, "x2": 100, "y2": 160},
            }
        ],
    }
    set_letter_bounds(lobe_page)
    assert lobe_page["text_objects"][0]["letter_bounds"] == {"x1": 20, "y1": 10, "x2": 80, "y2": 30}




def test_sync_seam_mirrors_keeps_local_letters_mask_on_large_page_shift():
    local = np.zeros((40, 80), dtype=np.uint8)
    local[10:30, 15:65] = 255
    owner_page = {
        "source_page": "p1",
        "stitch_core": {"source_y1": 0, "core_source_y1": 0, "core_source_y2": 1000},
        "text_objects": [
            {
                "id": "text_seam",
                "translation": "Câu thoại",
                "region": {"x1": 10, "y1": 900, "x2": 90, "y2": 940},
                "letters_mask": encode_mask(local),
            }
        ],
    }
    mirror_page = {
        "source_page": "p1",
        "stitch_core": {"source_y1": 800, "core_source_y1": 800, "core_source_y2": 1600},
        "text_objects": [
            {"id": "text_seam_m", "region": {"x1": 10, "y1": 100, "x2": 90, "y2": 140}}
        ],
    }
    sync_seam_mirrors({"pages": [owner_page, mirror_page]})
    mirror_letters = decode_mask_value(mirror_page["text_objects"][0].get("letters_mask"))
    assert mirror_letters is not None and mirror_letters.any()
    assert np.array_equal(mirror_letters > 0, local > 0)


def test_page_renderer_shifted_rerenders_cleanly_over_bgcolor_and_skips_unresolvable_collision():
    # Background with diagonal texture; two identical short boxes stack cleanly via shifted/stacked.
    img = Image.new("RGB", (400, 300), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for x in range(0, 400, 12):
        draw.line([(x, 0), (x, 300)], fill=(180, 210, 240), width=2)
    base = img.copy()

    # Use shifted on a vertically tall box where middle overlaps previous placed box.
    # Container="free" with large region leaves room for shifted without hitting cand_frame top/bottom.
    a = {
        "id": "a",
        "translation": "Một",
        "region": {"x1": 50, "y1": 60, "x2": 220, "y2": 100},
        "container": "free",
        "style": {"font": FONT, "bgColor": "#ffffff", "color": "#000000"},
    }
    b = {
        "id": "b",
        "translation": "Hai",
        "region": {"x1": 50, "y1": 75, "x2": 220, "y2": 200},
        "container": "free",
        "style": {"font": FONT, "bgColor": "#ffffff", "color": "#000000"},
    }
    req = RenderRequest(chapter_id="c1", page_index=0, translations={"a": "Một", "b": "Hai"})
    verdicts: list[dict] = []
    out = img.copy()
    render_text_objects(out, req, [a, b], *({} for _ in range(10)), verdicts=verdicts)
    assert verdicts[1]["guard"] in ("shifted", "stacked")
    # Every changed pixel from b below y=110 must sit within a single connected box (no split bg_color tear).
    # Verify background stripes between y=102..112 stay uncorrupted (or clean gap before shifted b).
    band = np.asarray(out)[102:105, 50:220]
    band_base = np.asarray(base)[102:105, 50:220]
    if verdicts[1]["guard"] == "shifted":
        assert verdicts[1]["shift_dy"] != 0
        # Above shifted b's bg_color backdrop (y=102..105 is the gap), original stripe texture remains untouched.
        assert np.array_equal(band, band_base)

    # No lateral stacked fallback: squeezing text into the strip beside a
    # blocker paints it off-anchor (ch2 p15 white-on-white strip), so an
    # unresolvable lateral collision skips with review instead.
    wide_mask = _mask_from_widths([280] * MASK_ROWS, (20, 170, 300, 220), kind="rect")
    blk = {
        "id": "blk",
        "translation": "GIỮA\nGIỮA\nGIỮA\nGIỮA",
        "container": "box",
        "region": {"x1": 120, "y1": 120, "x2": 200, "y2": 225},
        "style": {"font": FONT, "fontSize": 18, "bgColor": "#ffffff", "color": "#000000"},
    }
    lat = {
        "id": "lat",
        "translation": "Trái",
        "region": {"x1": 20, "y1": 170, "x2": 300, "y2": 220},
        "container": "bubble",
        "bubble_mask": wide_mask,
        "style": {"font": FONT, "color": "#000000"},
    }
    out_lat = base.copy()
    v_lat: list[dict] = []
    render_text_objects(out_lat, RenderRequest(chapter_id="cl", page_index=0, translations={"blk": "GIỮA\nGIỮA\nGIỮA\nGIỮA", "lat": "Trái"}),
                        [blk, lat], *({} for _ in range(10)), verdicts=v_lat)
    lat_verdict = next(item for item in v_lat if item["id"] == "lat")
    assert lat_verdict["guard"] == "skipped_collision"
    assert lat_verdict["review"] is True
    # For unresolvable tight box collision inside a constrained bubble frame, second object
    # must be skipped with review=True (never pasting colliding ink).
    small_mask = _mask_from_widths([60] * MASK_ROWS, (250, 50, 320, 86), kind="bubble")
    bubble_base = base.copy()
    ImageDraw.Draw(bubble_base).rectangle([250, 50, 320, 86], fill="#ffffff")
    tiny_a = {
        "id": "ta",
        "translation": "ABCD EFGH",
        "region": {"x1": 250, "y1": 50, "x2": 320, "y2": 66},
        "container": "bubble",
        "bubble_mask": small_mask,
        "style": {"font": FONT, "color": "#000000"},
    }
    tiny_b = {
        "id": "tb",
        "translation": "WXYZ MNOP",
        "region": {"x1": 250, "y1": 58, "x2": 320, "y2": 86},
        "container": "bubble",
        "bubble_mask": small_mask,
        "style": {"font": FONT, "color": "#000000"},
    }
    only_a = bubble_base.copy()
    render_text_objects(only_a, RenderRequest(chapter_id="c2", page_index=0, translations={"ta": "ABCD EFGH"}),
                        [tiny_a], *({} for _ in range(10)))
    out2 = bubble_base.copy()
    v2: list[dict] = []
    req2 = RenderRequest(chapter_id="c2", page_index=0, translations={"ta": "ABCD EFGH", "tb": "WXYZ MNOP"})
    render_text_objects(out2, req2, [tiny_a, tiny_b], *({} for _ in range(10)), verdicts=v2)
    assert len(v2) == 2
    assert v2[1]["guard"] in ("skipped_collision", "low_render_contrast")
    assert v2[1]["review"] is True
    assert np.array_equal(np.asarray(out2), np.asarray(only_a)), "colliding text must not be pasted"


def test_page_renderer_hex_lettering_color_precedence_and_spills_false_in_mask():
    img = Image.new("RGB", (320, 260), "black")
    ImageDraw.Draw(img).ellipse([20, 20, 300, 240], fill="white")
    bmask = derive_bubble_mask(np.asarray(img)[:, :, ::-1].copy(), (20, 20, 300, 240))
    assert bmask is not None
    obj = {
        "id": "h1",
        "translation": "Chào các bạn nhỏ",
        "region": {"x1": 20, "y1": 20, "x2": 300, "y2": 240},
        "letter_bounds": {"x1": 140, "y1": 80, "x2": 175, "y2": 180},
        "bubble_mask": bmask,
        "container": "bubble",
        "lettering_color": "#cc0000",
        "ocr_text_color": "#0000cc",
        "style": {"font": FONT},
    }
    req = RenderRequest(chapter_id="hc", page_index=0, translations={"h1": obj["translation"]})
    verdicts: list[dict] = []
    out = img.copy()
    render_text_objects(out, req, [obj], *({} for _ in range(10)), verdicts=verdicts)
    assert verdicts[0]["frame_source"] == "mask"
    assert verdicts[0]["spills_letter_box"] is False
    arr = np.asarray(out)
    ink = _ink_mask(img, out)
    assert ink.any()
    med_rgb = np.median(arr[ink], axis=0)
    assert med_rgb[0] > med_rgb[2] + 60, f"expected red hex lettering_color over blue ocr_text_color, got {med_rgb}"


def test_text_renderer_auto_fill_on_dark_bgcolor_and_enlarge_inscribed_fallback():
    white_img = Image.new("RGB", (260, 120), "white")
    rendered = render_text_in_box(
        white_img.copy(),
        "Sáng",
        (20, 20, 220, 90),
        font_name=FONT,
        fill="auto",
        bg_color="#101010",
    )
    arr = np.asarray(rendered)
    # Interior text pixels inside the dark caption box must be white (high luminance), not dark.
    crop = arr[25:85, 25:215]
    bright_text_pixels = np.count_nonzero((crop[..., 0] > 200) & (crop[..., 1] > 200) & (crop[..., 2] > 200))
    assert bright_text_pixels > 30

    # Enlarge=True with dense text inside an oval should fall back to readable size in inscribed rect
    # instead of raising below_readable_floor when floor alone doesn't fit.
    bubble_img = Image.new("RGB", (300, 220), "black")
    ImageDraw.Draw(bubble_img).ellipse([20, 20, 280, 200], fill="white")
    bmask = derive_bubble_mask(np.asarray(bubble_img)[:, :, ::-1].copy(), (20, 20, 280, 200))
    stats: dict = {}
    out = render_text_in_box(
        bubble_img.copy(),
        "Đây là một đoạn thoại khá dài cần tự động thu xuống cỡ đọc được thay vì lỗi",
        (20, 20, 280, 200),
        font_name=FONT,
        container="bubble",
        enlarge=True,
        source_cap_px=24,
        bubble_mask=bmask,
        stats=stats,
    )
    assert stats["size"] >= 11
    assert _ink_mask(bubble_img, out).any()

    # Fixed oversized font_size that overflows horizontally must fall back instead of clipping.
    ov_stats: dict = {}
    render_text_in_box(
        white_img.copy(),
        "SIÊUDÀI",
        (10, 10, 160, 110),
        font_name=FONT,
        font_size=60,
        stroke_width=3,
        stats=ov_stats,
    )
    assert ov_stats["size"] < 60
    assert ov_stats["ink_box"][2] <= 160


def test_source_ink_hex_handles_light_text_on_dark_and_mixed_panel_border():
    dark_img = np.zeros((100, 160, 3), dtype=np.uint8)
    # Bright cyan-ish text strokes (>5px thick) on black panel -> BGR (240, 200, 20)
    cv2.putText(dark_img, "HEY!", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (240, 200, 20), 6)
    hx = source_ink_hex(dark_img, (0, 0, 160, 100))
    assert hx is not None
    r, g, b = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
    assert b > 180 and g > 150 and r < 80, f"expected light cyan-blue BGR->RGB hex, got {hx}"

    # Mixed border (left 50% black panel, right 50% white bubble with dark red text).
    mixed = np.full((120, 200, 3), 255, dtype=np.uint8)
    mixed[:, :95] = 0
    cv2.putText(mixed, "AB", (105, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 220), 6)
    hx_mix = source_ink_hex(mixed, (0, 0, 200, 120))
    assert hx_mix is not None
    mr, mg, mb = int(hx_mix[1:3], 16), int(hx_mix[3:5], 16), int(hx_mix[5:7], 16)
    assert mr > 160 and mb < 80, f"expected red dark-fg text hex on mixed border, got {hx_mix}"


def test_language_filters_protect_vietnamese_and_catch_english():
    assert _line_is_english("CON TO") is False
    assert _line_is_english("BA ME") is False
    assert _line_is_english("IN AN") is False
    assert _line_is_english("Were you talking to me?") is True
    assert _line_is_english("GO TO ME") is True


def test_render_one_retries_concurrent_render_conflicts(monkeypatch):
    from fastapi import HTTPException
    from app.routers import export, render_commit

    manifest = {"pages": [{"text_objects": []}]}
    attempts = []

    def render(_req):
        attempts.append(1)
        if len(attempts) <= 2:
            raise HTTPException(409, "Slice changed")
        return {"skipped_objects": []}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export, "_render_request_from_page", lambda *_: None)
    job = AIModeJob(job_id="j", settings=AIModeSettings(url="https://x", provider="openai", model="m"),
                    chapter_id="a1b2c3d6", stage="render",
                    stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda _: None)
    asyncio.run(runner._render_one(0))
    assert len(attempts) == 3
    assert runner.report["render_errors"] == []


def test_overset_verdicts_remain_layout_conflicts(monkeypatch):
    from app.routers import render_commit

    def fake_render(image, req, objects, *args, verdicts=None, **kwargs):
        verdicts.extend([{"id": "bubble", "guard": "balloon_overset", "review": True},
                         {"id": "free", "guard": "placement_overset", "review": True}])
        return 0

    monkeypatch.setattr(render_commit, "render_text_objects", fake_render)
    monkeypatch.setattr(render_commit, "_resolve_snapshot_fonts", lambda *_: None)
    request = RenderRequest(chapter_id="a1b2c3d6", page_index=0, translations={})
    page = {"text_objects": [{"id": "bubble"}, {"id": "free"}]}
    conflicts, issues = [], {}
    count, skipped = render_commit._render_snapshot(
        Image.new("RGB", (80, 80)), request, page, {}, render_commit._request_style_maps(request),
        layout_conflicts=conflicts, layout_issue_types=issues)
    assert count == 0
    assert skipped == []
    assert issues == {"bubble": "balloon_overset", "free": "placement_overset"}


def test_ai_render_blocks_overset_machine_translation_but_keeps_user_edit(monkeypatch):
    from app.dependencies import pipeline
    from app.routers import export, render_commit

    region = {"x1": 10, "y1": 20, "x2": 60, "y2": 40}
    manifest = {"pages": [{"text_objects": [
        {"id": "auto", "region": region, "translation": "Dài", "auto_translation": "Dài", "auto_generated": True},
        {"id": "edited", "region": region, "translation": "Tự sửa", "auto_translation": "Dài", "auto_generated": True},
    ]}]}
    calls, preserved = [], []

    def render(_req):
        calls.append(1)
        return {"skipped_objects": [], "layout_issue_types": {
            "auto": "balloon_overset", "edited": "placement_overset"}} if len(calls) == 1 else {}

    monkeypatch.setattr(render_commit, "render_page", render)
    monkeypatch.setattr(export, "_render_request_from_page", lambda *_: None)
    monkeypatch.setattr(pipeline, "preserve_and_reinpaint",
                        lambda _chapter, _index, regions, **_kwargs: preserved.extend(regions))
    job = AIModeJob(job_id="j", settings=AIModeSettings(url="https://x", provider="openai", model="m"),
                    chapter_id="a1b2c3d6", stage="render",
                    stages={"render": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "key")
    monkeypatch.setattr(runner, "_manifest", lambda: manifest)
    monkeypatch.setattr(runner, "_ensure_objects", lambda _: None)
    asyncio.run(runner._render_one(0))
    # I-R3: the machine overset is a blocker, never a source restore; the
    # user-edited object is not a fit-failure candidate and stays untouched.
    assert preserved == []
    assert runner.report["render_fit_blockers"] == 1
    blockers = manifest["pages"][0]["render_blockers"]
    assert [b["object_id"] for b in blockers] == ["auto"]
    assert blockers[0]["reason"] == "balloon_overset"
    assert manifest["pages"][0]["text_objects"][0]["translation"] == "Dài"
    assert manifest["pages"][0]["text_objects"][1]["translation"] == "Tự sửa"
    assert "render_blocker" not in manifest["pages"][0]["text_objects"][1]


def test_vertical_narrow_manga_box_and_overset_floor_never_leave_invisible_blank():
    from app.render.page_renderer import render_text_objects
    from app.routers.render_commit import RenderRequest

    page_im = Image.new("RGB", (320, 320), "white")
    objs = [
        {
            "id": "vert_author",
            "region": {"x1": 20, "y1": 20, "x2": 52, "y2": 240},  # 32x220 vertical strip
            "translation": "Tác giả: Tanaka",
            "typography_role": "narration",
            "style": {"font": "default", "color": "#000000", "fontSize": "auto"},
        },
        {
            "id": "tight_overset",
            "region": {"x1": 90, "y1": 40, "x2": 180, "y2": 82},  # 90x42 tight box
            "translation": "Đoạn thoại quá dài phải thu nhỏ xuống mức sàn đọc",
            "typography_role": "dialogue",
            "verified_balloon": True,
            "style": {"font": "default", "color": "#000000", "fontSize": "auto"},
        },
    ]
    req = RenderRequest(
        chapter_id="a1b2c3d7",
        page_index=0,
        translations={
            "vert_author": "Tác giả: Tanaka",
            "tight_overset": "Đoạn thoại quá dài phải thu nhỏ xuống mức sàn đọc",
        },
        fonts={"vert_author": "default", "tight_overset": "default"},
        colors={"vert_author": "#000000", "tight_overset": "#000000"},
    )
    verdicts: list[dict] = []
    out_im = page_im.copy()
    rendered_cnt = render_text_objects(out_im, req, objs, *({} for _ in range(10)), verdicts=verdicts)
    arr = np.asarray(out_im)

    # 1) Vertical narrow box rendered rotated ink inside [20..52, 20..240]
    vert_ink = np.count_nonzero(np.min(arr[20:240, 20:52], axis=2) < 200)
    assert vert_ink > 30
    # 2) Tight overset box still emits I-R3 verdict AND paints fallback ink instead of invisible blank
    assert any(v["id"] == "tight_overset" and v.get("review") for v in verdicts)
    tight_ink = np.count_nonzero(np.min(arr[40:82, 90:180], axis=2) < 200)
    assert tight_ink > 20
    assert rendered_cnt >= 2


def _render_free_text_on_dark(obj_id: str, profile: dict | None = None,
                              style: dict | None = None):
    base = Image.new("RGB", (260, 180), (43, 42, 41))
    obj = {
        "id": obj_id,
        "translation": "Ghi chú trên nền tối",
        "container": None,
        "region": {"x1": 60, "y1": 50, "x2": 220, "y2": 120},
        "style": {"font": FONT, **(style or {})},
        "auto_generated": True,
        "auto_geometry": {"x1": 60, "y1": 50, "x2": 220, "y2": 120},
    }
    if profile is not None:
        obj["ocr_color_profile"] = profile
    out = base.copy()
    verdicts: list[dict] = []
    req = RenderRequest(
        chapter_id="c_contrast",
        page_index=0,
        translations={obj_id: obj["translation"]},
    )
    render_text_objects(out, req, [obj], *({} for _ in range(10)), verdicts=verdicts)
    return base, out, verdicts


def _changed_pixel_contrast(base: Image.Image, out: Image.Image,
                            region: tuple[int, int, int, int]):
    x1, y1, x2, y2 = region
    b = np.asarray(base)[y1:y2, x1:x2].astype(np.int16)
    o = np.asarray(out)[y1:y2, x1:x2].astype(np.int16)
    changed = np.any(b != o, axis=2)
    ink_px = int(changed.sum())
    if ink_px == 0:
        return ink_px, 0.0, None
    contrast = float(np.median(np.abs(o - b).max(axis=2)[changed]))
    median_rgb = tuple(int(v) for v in np.median(o[changed], axis=0))
    return ink_px, contrast, median_rgb


def test_free_text_saved_raw_palette_low_contrast_still_paints_and_flags_blocker():
    # Mirrors BB2 p64: narration/thought with container=None, auto style, saved
    # raw #000000 profile over near-black flat art.
    raw_profile = {"fill": "#000000", "source": "raw", "sample_version": 1}
    base, out, verdicts = _render_free_text_on_dark("narr_dark", raw_profile)
    ink_px, contrast, median_rgb = _changed_pixel_contrast(base, out, (60, 50, 220, 120))
    assert ink_px > 0, "fixture must paint ink"
    assert contrast < 45.0, f"fixture must stay below guard: {contrast} rgb={median_rgb}"
    assert median_rgb is not None and max(median_rgb) < 20
    verdict = verdicts[0]
    print(f"low-contrast free text: ink_px={ink_px} contrast={contrast:.1f} "
          f"median_rgb={median_rgb} guard={verdict.get('guard')} "
          f"review={verdict.get('review')}")
    assert verdict["guard"] == "low_render_contrast"
    assert verdict["review"] is True


def test_free_text_auto_high_contrast_and_manual_low_contrast_are_not_flagged():
    white_profile = {"fill": "#ffffff", "source": "raw", "sample_version": 1}
    base, out, verdicts = _render_free_text_on_dark("narr_light", white_profile)
    ink_px, contrast, _ = _changed_pixel_contrast(base, out, (60, 50, 220, 120))
    assert ink_px > 0 and contrast >= 45.0
    assert verdicts[0]["guard"] == "clear"
    assert not verdicts[0].get("review")

    base, out, verdicts = _render_free_text_on_dark(
        "narr_manual", None, {"color": "#202020", "strokeWidth": 0})
    ink_px, contrast, _ = _changed_pixel_contrast(base, out, (60, 50, 220, 120))
    assert ink_px > 0 and contrast < 45.0
    assert verdicts[0]["guard"] == "clear"
    assert not verdicts[0].get("review")


def test_bubble_low_contrast_is_rejected_without_painting():
    base = Image.new("RGB", (260, 180), (43, 42, 41))
    mask = _mask_from_widths([140] * 30, (40, 40, 200, 120), kind="bubble")
    obj = {
        "id": "bubble_dark",
        "translation": "Thoại tối",
        "container": "bubble",
        "bubble_mask": mask,
        "region": {"x1": 40, "y1": 40, "x2": 200, "y2": 120},
        "style": {"font": FONT},
        "ocr_color_profile": {"fill": "#000000", "source": "raw", "sample_version": 1},
    }
    out = base.copy()
    verdicts: list[dict] = []
    req = RenderRequest(chapter_id="c_bubble", page_index=0,
                        translations={"bubble_dark": obj["translation"]})
    render_text_objects(out, req, [obj], *({} for _ in range(10)), verdicts=verdicts)
    assert verdicts[0]["guard"] == "low_render_contrast"
    assert verdicts[0]["review"] is True
    assert np.array_equal(np.asarray(out), np.asarray(base))

