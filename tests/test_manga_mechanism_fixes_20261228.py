"""Mechanism fixes from the 2026-12-28 manga audit (worker B trace).

Each test pins one live mechanism that produced ant/rotated/overlapping/
leftover/lost/fragment lettering on feat-project tip 3a66f71c1:
1. compose frame = source letter column instead of the bubble outline
2. vertical-rotation fallback for bubble dialogue
3. fixed auto stroke + min_rad floor merging zero-font glyphs at small size
4. verify_cleanup blind to boxes with safe_to_inpaint=False
5. Pass-1 ``skip`` terminal for readable sentences without bubble evidence
6. stray fragment objects painted over art / inside a larger object
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.render.text_renderer import render_text_in_box


def _ink_bbox(out, base):
    diff = np.abs(np.asarray(out).astype(int) - np.asarray(base).astype(int)).max(axis=2) > 0
    ys, xs = np.nonzero(diff)
    assert xs.size, "expected visible lettering"
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# --- 1. Bubble frame, not letter column -----------------------------------

def test_bubble_outline_frame_replaces_letter_column_frame():
    # Mieruko SEE-ME geometry class: 60x160 letter column inside a ~200px
    # bubble. Before the fix compose shrank preferred 35 -> size 18 inside
    # the column even though the bubble outline was known.
    base = Image.new("RGB", (600, 800), "white")
    region = (270, 300, 330, 460)
    mask = {"kind": "bubble", "bbox": (200, 280, 400, 480), "cx": 300, "cy": 380, "rows": []}
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "Cậu có thấy tớ không?", region, fill="#000000",
        container="bubble", source_cap_px=21, source_letter_box=region,
        letter_block=region, compose_layout=True, keep_compounds=True,
        anchor_center=(300, 380), bubble_mask=mask, verified_balloon=True,
        stats=stats,
    )
    assert stats["size"] >= 28, stats
    x1, y1, x2, y2 = _ink_bbox(out, base)
    assert 200 <= x1 and x2 <= 400 and 280 <= y1 and y2 <= 480
    assert abs((x1 + x2) / 2 - 300) <= 8
    assert abs((y1 + y2) / 2 - 380) <= 8


def test_tall_oval_bubble_render_stays_inside_outline():
    # Mieruko ch2 p9: 127x87 letter block inside a 141x267 tall oval.
    # The outline bbox was adopted as a rectangular compose frame and the
    # bubble growth floor blocked shrinking toward the letter block, so
    # size-40 lettering spilled 160px outside the oval (mask_overflow).
    base = Image.new("RGB", (975, 1400), (180, 180, 180))
    bbox = (302, 927, 443, 1194)
    ImageDraw.Draw(base).ellipse(bbox, fill="white", outline="black", width=3)
    spans = []
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    rx, ry = (bbox[2] - bbox[0]) / 2, (bbox[3] - bbox[1]) / 2
    for y in range(bbox[1], bbox[3]):
        half = rx * max(0.0, 1 - ((y + 0.5 - cy) / ry) ** 2) ** 0.5
        spans.append([y - bbox[1], y - bbox[1] + 1,
                      [[int(cx - half) - bbox[0], int(cx + half) - bbox[0]]]])
    mask = {"kind": "bubble", "bbox": bbox, "cx": int(cx), "cy": int(cy),
            "rows": [], "pixel_spans": spans}
    region = (309, 1019, 436, 1106)
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "NHÌN KIA, KHÔNG CÓ GÌ--", region, fill="#000000",
        container="bubble", source_cap_px=20, source_letter_box=region,
        letter_block=region, compose_layout=True, keep_compounds=True,
        anchor_center=(372.5, 1062.5), bubble_mask=mask,
        verified_balloon=True, stats=stats,
    )
    diff = np.abs(np.asarray(out).astype(int) - np.asarray(base).astype(int)).max(axis=2) > 0
    inside = np.zeros(diff.shape, dtype=bool)
    for top, bottom, intervals in spans:
        for left, right in intervals:
            inside[bbox[1] + top:bbox[1] + bottom, bbox[0] + left:bbox[0] + right] = True
    assert int((diff & ~inside).sum()) == 0, stats
    assert stats["size"] <= 36, stats


def test_derived_bubble_outline_frame_replaces_letter_column_frame():
    # Same geometry but no mask supplied: the outline is derived from the
    # cleaned page (white ellipse on art) and must still become the frame.
    base = Image.new("RGB", (600, 800), (180, 180, 180))
    ImageDraw.Draw(base).ellipse([200, 280, 400, 480], fill="white", outline="black", width=3)
    region = (270, 300, 330, 460)
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "Cậu có thấy tớ không?", region, fill="#000000",
        container="bubble", source_cap_px=21, source_letter_box=region,
        letter_block=region, compose_layout=True, keep_compounds=True,
        anchor_center=(300, 380), stats=stats,
    )
    assert stats["size"] >= 28, stats
    x1, y1, x2, y2 = _ink_bbox(out, base)
    assert 205 <= x1 and x2 <= 395 and 285 <= y1 and y2 <= 475


def test_narration_box_keeps_letter_column_wrap_clamp():
    # Murim ch4 p60 class: frame wider than the narration letter column;
    # the clamp stays for box/screen so text cannot spill the box border.
    base = Image.new("RGB", (800, 700), "white")
    region = (50, 100, 626, 500)
    letter = (108, 150, 568, 494)
    stats: dict = {}
    out = render_text_in_box(
        base.copy(),
        "Ngày hôm đó, hắn đã quyết định rời khỏi ngôi làng và không bao giờ quay trở lại nữa.",
        region, fill="#000000", container="box", source_cap_px=40,
        source_letter_box=letter, letter_block=letter,
        compose_layout=True, anchor_center=(338, 300), stats=stats,
    )
    x1, _y1, x2, _y2 = _ink_bbox(out, base)
    assert x2 - x1 <= (letter[2] - letter[0]) + 10


# --- 2. No rotation fallback for bubble dialogue ---------------------------

def test_bubble_dialogue_never_rotates_vertical():
    # ant_wet ch1p1 repro: 76x140 bubble rotated -90 at size 22 before.
    base = Image.new("RGB", (975, 1400), "white")
    box = (133, 818, 209, 958)
    stats: dict = {}
    render_text_in_box(
        base.copy(), "TỚ ƯỚT HẾT RỒI.", box, fill="#000000",
        container="bubble", source_cap_px=14, source_letter_box=box,
        letter_block=box, compose_layout=True, keep_compounds=True,
        anchor_center=(171, 888), wrap_width=76, typography_role="dialogue",
        stats=stats,
    )
    assert not stats.get("vertical_rotated"), stats
    assert stats.get("angle_deg") in (None, 0, 0.0)


def test_page_renderer_bubble_retry_does_not_rotate():
    from app.render.page_renderer import render_text_objects
    from app.routers import render_commit
    from app.schemas import RenderRequest

    base = Image.new("RGB", (975, 1400), "white")
    region = {"x1": 133, "y1": 818, "x2": 209, "y2": 958}
    obj = {
        "id": "wet", "region": region, "auto_geometry": dict(region),
        "auto_generated": True, "translation": "TỚ ƯỚT HẾT RỒI.",
        "auto_translation": "TỚ ƯỚT HẾT RỒI.", "container": "bubble",
        "typography_role": "dialogue", "source_cap_px": 14,
        "letter_bounds": dict(region), "style": {"fontSize": "auto"},
    }
    req = RenderRequest(chapter_id="s", page_index=0, translations={})
    verdicts: list = []
    out = base.copy()
    count = render_text_objects(
        out, req, [obj], *render_commit._request_style_maps(req).values(),
        verdicts=verdicts,
    )
    assert count == 1
    x1, y1, x2, y2 = _ink_bbox(out, base)
    assert (y2 - y1) <= 2 * (x2 - x1), "ink is a vertical strip: dialogue was rotated"


def test_detector_angle_still_rotates_sfx():
    base = Image.new("RGB", (600, 800), "white")
    stats: dict = {}
    render_text_in_box(
        base.copy(), "ẦM!", (200, 300, 400, 420), fill="#000000",
        container="free", typography_role="sfx", angle_deg=30.0, stats=stats,
    )
    assert stats.get("angle_deg") == 30.0


# --- 3. Zero-font stroke / radius scale with cap height --------------------

def test_zero_font_stroke_radius_scales_with_cap_height():
    from app.render.zero_font import _stroke_radius

    # Floor must not dominate at dialogue cap heights (size 18/22).
    assert _stroke_radius(10.8, {}) < 0.75
    assert _stroke_radius(13.2, {}) < 0.85
    # Large display sizes keep the proportional radius.
    assert _stroke_radius(30.0, {}) == pytest.approx(30.0 * 0.068 * 0.86)


@pytest.mark.parametrize("size", [18, 22])
def test_auto_stroke_does_not_merge_zero_font_glyphs(size):
    # Non-uniform (screentone-like) background keeps the auto stroke alive
    # at paint time; fixed stroke=2 merged every glyph (0 empty columns
    # inside the ink span) at these sizes before the fix.
    arr = np.full((400, 700, 3), 255, np.uint8)
    arr[:, ::16] = 200
    base = Image.fromarray(arr)
    stats: dict = {}
    out = render_text_in_box(
        base.copy(), "NHÌN KIA KHÔNG", (100, 100, 600, 300), fill="#000000",
        container="bubble", font_size=size, adapt_contrast=True, stats=stats,
    )
    diff = np.abs(np.asarray(out).astype(int) - arr.astype(int)).max(axis=2) > 10
    ys, xs = np.nonzero(diff)
    ink = diff[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    empty_cols = int((~ink.any(axis=0)).sum())
    assert empty_cols >= 4, f"size {size}: glyphs merged, empty_cols={empty_cols}"


# --- 4. verify_cleanup sees unsafe boxes -----------------------------------

def test_verify_cleanup_flags_leftover_in_unsafe_box():
    from app.image_io import encode_mask
    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((80, 120, 3), 240, dtype=np.uint8)
    raw[20:60, 20:95] = 20
    seed = np.zeros((80, 120), dtype=np.uint8)
    seed[20:60, 20:95] = 255
    clean = raw.copy()  # leftover EN: nothing was cleaned
    page = {"boxes": [{
        "id": "leftover", "x1": 0, "y1": 0, "x2": 120, "y2": 80,
        "safe_to_inpaint": False, "letters_mask": encode_mask(seed),
    }]}
    verify_cleanup(page, raw, clean)
    assert not page["cleanup_verified"]
    assert page["residue_regions"] and page["residue_regions"][0]["box_id"] == "leftover"


def test_verify_cleanup_still_skips_preserved_and_removed_boxes():
    from app.image_io import encode_mask
    from app.inpaint.cleanup_verification import verify_cleanup

    raw = np.full((80, 120, 3), 240, dtype=np.uint8)
    raw[20:60, 20:95] = 20
    seed = np.zeros((80, 120), dtype=np.uint8)
    seed[20:60, 20:95] = 255
    clean = raw.copy()
    page = {"boxes": [
        {"id": "gone", "x1": 0, "y1": 0, "x2": 120, "y2": 80, "removed": True,
         "safe_to_inpaint": False, "letters_mask": encode_mask(seed)},
        {"id": "kept", "x1": 0, "y1": 0, "x2": 120, "y2": 80,
         "safe_to_inpaint": False, "letters_mask": encode_mask(seed)},
    ]}
    verify_cleanup(page, raw, clean,
                   preserve_regions=[{"x1": 0, "y1": 0, "x2": 120, "y2": 80}])
    assert page["residue_regions"] == []


# --- 5. Readable skip sentences reach Pass 2 --------------------------------

def test_reader_first_skip_sentence_without_bubble_joins_pass2(monkeypatch):
    from app.ai_providers import resolve_provider
    from app.translation.reader_first import ReaderFirstClient
    from app.translation.waterfall_session import WaterfallItem

    provider = resolve_provider("minirouter", protocol="openai",
                                api_base="https://api.minirouter.sh/v1")
    client = ReaderFirstClient(provider, "meta/muse-ember", "test-key",
                               target_lang="vi", workers=2)
    items = [
        WaterfallItem(seq=i, page_index=0, obj_id=f"p0_b{i}",
                      region={"x1": 10, "y1": i * 90, "x2": 220, "y2": i * 90 + 80},
                      sig=f"s{i}", char_budget=60)
        for i in range(1, 5)
    ]

    def fake_call_chat_json(messages, **kwargs):
        if kwargs.get("stage_tag") == "l1_read":
            return (
                {"items": [
                    {"id": 1, "src": "I'm probably going to stay home today.",
                     "kind": "skip", "spk": "?", "to": "?"},
                    {"id": 2, "src": "Presented by Asura Scans team",
                     "kind": "skip", "spk": "?", "to": "?"},
                    {"id": 3, "src": "BOOM BOOM BOOM", "kind": "sfx",
                     "spk": "?", "to": "?"},
                    {"id": 4, "src": "BOOM ksshhh", "kind": "skip",
                     "spk": "?", "to": "?"},
                ]},
                "{}", {"prompt_tokens": 50, "completion_tokens": 20}, 0.0005,
            )
        return (
            {"setting": "Modern",
             "translations": [{"id": 1, "text": "Chắc hôm nay tớ ở nhà thôi."}]},
            "{}", {"prompt_tokens": 40, "completion_tokens": 20}, 0.0003,
        )

    monkeypatch.setattr(client, "_call_chat_json", fake_call_chat_json)
    img = np.full((500, 260, 3), 240, dtype=np.uint8)
    res = client.run_chapter(items, image_loader=lambda _pi: img)

    assert items[0].vi_text == "Chắc hôm nay tớ ở nhà thôi."
    assert items[1].vi_text == "", "credit must stay skip"
    assert items[2].vi_text == "", "non-bubble SFX must stay preserved"
    assert items[3].vi_text == "", "short non-sentence skip must stay skip"
    assert not res.errors


def test_chapter_flow_writes_translated_skip_sentence(tmp_path, monkeypatch):
    import asyncio

    import app.config as cfg
    import app.series_memory as sm
    import app.translation.reader_first as rf_mod
    from app import manifest_utils as manifests
    from app.ai_mode.job import AIModeJob, AIModeRunner, AIModeSettings
    from app.ai_providers import PROVIDERS
    from app.translation.waterfall_session import WaterfallResult

    raw_dir = tmp_path / "raw" / "c1c2c3c4"
    proc_dir = tmp_path / "proc" / "c1c2c3c4"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    img_path = raw_dir / "000.png"
    Image.new("RGB", (300, 300), "white").save(img_path)
    manifest = {
        "chapter_id": "c1c2c3c4",
        "pages": [{
            "original": str(img_path), "width": 300, "height": 300,
            "text_objects": [{
                "id": "lost1",
                "region": {"x1": 10, "y1": 10, "x2": 160, "y2": 120},
                "container": "free", "verified_balloon": False,
                "source_cap_px": 11,
            }],
        }],
    }
    monkeypatch.setattr(cfg, "RAW_DIR", raw_dir.parent)
    monkeypatch.setattr(cfg, "PROCESSED_DIR", proc_dir.parent)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", proc_dir.parent)
    manifests.save_manifest_raw("c1c2c3c4", manifest)

    class _FakeWF:
        def __init__(self, *_args, **_kwargs):
            pass

        def run_chapter(self, items, *_args, **_kwargs):
            for it in items:
                it.kind = "skip"
                it.raw_text = "I'm probably going to stay home today."
                it.vi_text = "Chắc hôm nay tớ ở nhà thôi."
                it.l1_done = True
            return WaterfallResult(setting="modern", director={}, peek_pages=[],
                                   items=items, applied_fixes={},
                                   dropped_by_page={})

    monkeypatch.setattr(rf_mod, "ReaderFirstClient", _FakeWF)
    monkeypatch.setattr(sm, "load",
                        lambda *_a, **_k: {"notes": "", "characters": [],
                                           "typography": None})
    job = AIModeJob(job_id="j_skip",
                    settings=AIModeSettings(url="https://example.com",
                                            provider="openai", model="m"),
                    chapter_id="c1c2c3c4", stage="translate",
                    stages={"translate": {"done": 0, "total": 0, "detail": ""}})
    runner = AIModeRunner(job, PROVIDERS["openai"], "k")
    monkeypatch.setattr(runner, "_ensure_objects", lambda _idx: None)
    asyncio.run(runner.chapter_waterfall_translate())

    saved = manifests.load_manifest_raw("c1c2c3c4")
    obj = saved["pages"][0]["text_objects"][0]
    assert obj.get("translation") == "Chắc hôm nay tớ ở nhà thôi."


# --- 6. Stray fragment dedup -------------------------------------------------

def _render_objects(objects):
    from app.render.page_renderer import render_text_objects
    from app.routers import render_commit
    from app.schemas import RenderRequest

    base = Image.new("RGB", (700, 600), "white")
    req = RenderRequest(chapter_id="s", page_index=0, translations={})
    verdicts: list = []
    out = base.copy()
    count = render_text_objects(
        out, req, objects, *render_commit._request_style_maps(req).values(),
        verdicts=verdicts,
    )
    return count, verdicts, out, base


def _obj(oid, region, text):
    return {
        "id": oid, "region": region, "auto_geometry": dict(region),
        "auto_generated": True, "translation": text, "auto_translation": text,
        "container": "bubble", "typography_role": "dialogue",
        "source_cap_px": 20, "style": {"fontSize": "auto"},
    }


def test_fragment_inside_larger_object_is_deduped():
    big = _obj("big", {"x1": 100, "y1": 100, "x2": 400, "y2": 300},
               "NHÌN KIA, KHÔNG CÓ GÌ CẢ.")
    frag = _obj("frag", {"x1": 150, "y1": 150, "x2": 196, "y2": 206}, "NHÌN")
    count, verdicts, _out, _base = _render_objects([big, frag])
    assert count == 1, verdicts
    assert any(v.get("id") == "frag" and v.get("guard") == "dedup_frame"
               for v in verdicts)


def test_contained_real_dialogue_is_not_deduped():
    big = _obj("big", {"x1": 100, "y1": 100, "x2": 400, "y2": 300},
               "NHÌN KIA, KHÔNG CÓ GÌ CẢ.")
    other = _obj("other", {"x1": 150, "y1": 150, "x2": 260, "y2": 230},
                 "Đi thôi nào.")
    count, verdicts, _out, _base = _render_objects([big, other])
    # Not deduped: the contained dialogue keeps its own verdict. With the
    # force_painted backdoor deleted it cannot paint over the big object's
    # ink, so it surfaces as a reviewed collision instead of overlapping.
    assert count == 1
    other_v = next(v for v in verdicts if v.get("id") == "other")
    assert other_v["guard"] == "skipped_collision" and other_v["review"]


def test_screentone_stamp_into_white_ring_rejected():
    import numpy as np
    from app.inpaint.screentone import _stamps_dark_into_white_ring
    gray = np.full((120, 160), 255, np.uint8)
    filled = np.full((120, 160, 3), 255, np.uint8)
    fill = np.zeros((120, 160), bool); fill[40:80, 50:110] = True
    filled[40:80:9, 50:110] = 0  # stamped dark ticks, Mieruko ch2 p9
    assert _stamps_dark_into_white_ring(gray, filled, fill, fill)
    filled[:] = 255
    assert not _stamps_dark_into_white_ring(gray, filled, fill, fill)
    gray[:] = 180  # genuine tone surround: guard must not fire
    filled[40:80:9, 50:110] = 0
    assert not _stamps_dark_into_white_ring(gray, filled, fill, fill)
