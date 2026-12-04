"""Real failure-mode regressions caught on space-marine-ch1.pdf and chapter 8e95118f."""
from __future__ import annotations

import numpy as np
from PIL import Image

from app.render.page_renderer import render_text_objects
from app.render.visual_font_matcher import match_font
from app.routers.render_commit import _resolve_snapshot_fonts
from app.schemas import RenderRequest
from app.translation.contact_sheet import (
    BLANK_KINDS,
    ContactSheetTranslator,
    build_contact_sheet,
    crop_bubble_with_context,
    filter_geometry_fragments,
)
from app.ai_providers import PROVIDERS


def test_large_alert_box_with_noisy_tiny_source_cap_never_renders_ant_size():
    """Regression for space-marine-ch1 p114 / p051: noisy source_cap_px=9 inside a 320x200 box
    must not shrink compose_layout text down to ~12px."""
    img = Image.new("RGB", (900, 1000), (140, 50, 50))
    obj = {
        "id": "alert_1",
        "translation": "Tín hiệu MOG đang dâng lên...",
        "region": {"x1": 240, "y1": 200, "x2": 560, "y2": 400},
        "auto_geometry": {"x1": 240, "y1": 200, "x2": 560, "y2": 400},
        "auto_generated": True,
        "container": "box",
        "typography_role": "dialogue",
        "source_cap_px": 9,
        "style": {"font": "dialogue.mac-dinh-3", "fontSize": "auto"},
    }
    req = RenderRequest(chapter_id="test-ch", page_index=0, translations={"alert_1": obj["translation"]})
    verdicts: list = []
    render_text_objects(img, req, [obj], *({} for _ in range(10)), verdicts=verdicts)
    assert verdicts and verdicts[0]["size"] >= 22, f"Expected readable box font >=22px, got {verdicts}"


def test_dialogue_bubbles_on_same_page_do_not_flip_on_weak_style_match(monkeypatch):
    """Regression for space-marine-ch1 p017 / p089: weak per-bubble source_style_match jitter
    must not flip one ordinary dialogue bubble to sans-serif while sibling bubbles stay comic."""
    from app.render import visual_font_matcher

    def fake_match(_raw, obj, _target):
        if obj["id"] == "b2":
            return ("dialogue.be-vietnam-pro", {"reason": "source_style_match", "distance": 0.14, "margin": 0.02})
        return None

    monkeypatch.setattr(visual_font_matcher, "match_font", fake_match)
    page = {
        "text_objects": [
            {"id": "b1", "container": "bubble", "typography_role": "dialogue", "auto_generated": True,
             "font_selection_mode": "auto", "style": {"font": "auto"}, "translation": "Cậu nói anh ta từng làm lính đánh thuê?"},
            {"id": "b2", "container": "bubble", "typography_role": "dialogue", "auto_generated": True,
             "font_selection_mode": "auto", "style": {"font": "auto"}, "translation": "Không có thiết bị bảo hộ thì không tránh được."},
            {"id": "b3", "container": "bubble", "typography_role": "dialogue", "auto_generated": True,
             "font_selection_mode": "auto", "style": {"font": "auto"}, "translation": "Anh ta còn sống đúng là kỳ tích."},
        ]
    }
    styles = {"fonts": {}}
    _resolve_snapshot_fonts(page, styles, lambda: np.zeros((20, 20, 3), dtype=np.uint8))
    assert styles["fonts"]["b1"] == styles["fonts"]["b2"] == styles["fonts"]["b3"] == "dialogue.mac-dinh-3"


def test_geometry_filter_drops_specks_and_contained_fragments_keeps_real_bubbles():
    """Regression for 8e95118f S45/S57 speck fragments and space-marine p104 stray box."""
    objs = [
        {"id": "full_bubble", "region": {"x1": 100, "y1": 100, "x2": 360, "y2": 240}},
        {"id": "speck_dot", "region": {"x1": 150, "y1": 150, "x2": 162, "y2": 160}},
        {"id": "contained_letters", "region": {"x1": 140, "y1": 130, "x2": 200, "y2": 180}},
        {"id": "manual_tiny", "manual": True, "region": {"x1": 10, "y1": 10, "x2": 22, "y2": 22}},
        {"id": "separate_bubble", "region": {"x1": 400, "y1": 300, "x2": 580, "y2": 390}},
    ]
    kept, dropped = filter_geometry_fragments(objs)
    kept_ids = {o["id"] for o in kept}
    dropped_ids = {o["id"] for o in dropped}
    assert kept_ids == {"full_bubble", "manual_tiny", "separate_bubble"}
    assert dropped_ids == {"speck_dot", "contained_letters"}


def test_contact_sheet_forces_blank_for_sfx_ads_and_fragments(monkeypatch):
    """Code must enforce empty translation for uploader_ad/sfx/fragment even if the LLM fills vi."""
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    crops = [crop_bubble_with_context(img, {"x1": 40, "y1": 40, "x2": 200, "y2": 120}, f"#{i}") for i in (1, 2, 3, 4)]
    jpg = build_contact_sheet(crops)
    assert jpg[:2] == b"\xff\xd8"

    translator = ContactSheetTranslator(PROVIDERS["deepseek"], "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setattr(
        translator,
        "_post_openai_json",
        lambda **_kw: (
            {
                "translations": [
                    {"id": "1", "kind": "dialogue", "src": "SOMEONE VANISHED!", "verbatim_names": [], "vi": "Có người biến mất!"},
                    {"id": "2", "kind": "sfx", "src": "퍼", "verbatim_names": [], "vi": "XÈO!"},
                    {"id": "3", "kind": "uploader_ad", "src": "ASURASCANS.COM", "verbatim_names": [], "vi": "Đọc tại Asura"},
                    {"id": "4", "kind": "fragment", "src": "BR", "verbatim_names": [], "vi": "Bẻ tay"},
                ]
            },
            {"prompt_tokens": 1200, "completion_tokens": 100},
            0.0005,
        ),
    )
    res = translator.translate_sheet(jpg, sheet_num=1, item_ids=["1", "2", "3", "4"], api_key="test-key")
    assert res.items["1"].translation == "Có người biến mất!"
    for blank_id in ("2", "3", "4"):
        assert res.items[blank_id].kind in BLANK_KINDS
        assert res.items[blank_id].translation == ""


def test_slicer_never_cuts_through_kiuyha_detected_text_box():
    """User requirement: if Kiuyha detects text on a row range, the slicer must not cut there."""
    from app.downloader.slicer import _find_cut_rows
    from app.parameters import SLICE_MAX_HEIGHT, SLICE_TARGET_HEIGHT

    h = SLICE_MAX_HEIGHT + 1600
    w = 900
    # Busy continuous vertical panel so fallback cut is required near SLICE_TARGET_HEIGHT.
    rng = np.random.default_rng(42)
    color = rng.integers(30, 210, size=(h, w, 3), dtype=np.uint8)
    # Put a flat-colored speech bubble right at SLICE_TARGET_HEIGHT (lowest variance trap!).
    bubble_y1 = SLICE_TARGET_HEIGHT - 120
    bubble_y2 = SLICE_TARGET_HEIGHT + 120
    color[bubble_y1:bubble_y2, 200:700] = 255
    gray = np.mean(color, axis=2).astype(np.uint8)

    class StubDetector:
        def raw_boxes(self, band):
            # Report the bubble wherever white pixels appear inside the band.
            white_rows = np.flatnonzero(np.mean(band[:, 200:700], axis=(1, 2)) > 240)
            if not white_rows.size:
                return []
            return [(200, int(white_rows[0]), 700, int(white_rows[-1]), 0.95)]

    cuts = _find_cut_rows(gray, h, w, color=color, text_detector=StubDetector())
    assert cuts, "Expected at least one cut on tall panel"
    for cut in cuts:
        assert not (bubble_y1 - 10 <= cut <= bubble_y2 + 10), f"Cut {cut} sliced through detected text [{bubble_y1}, {bubble_y2}]"


def test_webtoon_sequence_stitches_across_host_chop_without_splitting_bubble(tmp_path):
    """Regression for f9f252b9 013.webp (16000px) + 014.webp (695px) host chop mid-bubble."""
    import cv2
    from app.downloader.slicer import slice_webtoon_sequence

    w = 900
    # Build two consecutive webtoon chunks with a speech bubble straddling their seam.
    top_chunk = np.zeros((3200, w, 3), dtype=np.uint8)
    bot_chunk = np.zeros((695, w, 3), dtype=np.uint8)
    # White bubble spanning bottom 120px of top_chunk and top 120px of bot_chunk.
    cv2.ellipse(top_chunk, (450, 3200), (160, 140), 0, 180, 360, (255, 255, 255), -1)
    cv2.ellipse(bot_chunk, (450, 0), (160, 140), 0, 0, 180, (255, 255, 255), -1)
    p1, p2 = tmp_path / "013.png", tmp_path / "014.png"
    cv2.imwrite(str(p1), top_chunk)
    cv2.imwrite(str(p2), bot_chunk)

    seq = slice_webtoon_sequence([p1, p2], tmp_path / "sliced")
    slices = [item for _, items in seq for item in items]
    # None of the emitted slices should have bright bubble pixels touching the cut boundary!
    for s in slices:
        im = cv2.imread(str(s["path"]))
        assert im[0].max() < 200 and im[-1].max() < 200, f"Bubble chopped at slice edge of {s['path']}"


def test_consistency_polish_rejects_fix_that_erases_character_name(monkeypatch):
    """Guardrail: consistency fixes must never replace 'Eiyu!' with 'Ơi!', while keeping valid term/name fixes."""
    translator = ContactSheetTranslator(PROVIDERS["deepseek"], "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setattr(
        translator,
        "_post_openai_json",
        lambda **_kw: (
            {
                "setting": "game",
                "person_names_verbatim": ["Morita Eiyu"],
                "term_audit": [{"source": "ERASURE", "variants_seen": ["XÓA ÁN", "Xóa sổ"], "canonical": "Xóa sổ"}],
                "issue_audit": [],
                "glossary": [{"source": "ERASURE", "target": "Xóa sổ"}],
                "fixes": [
                    {"id": "1", "vi": "Ơi!"},  # BAD: erases 'Eiyu'
                    {"id": "2", "vi": "[XÓA SỔ] ĐỀ CỬ?"},  # GOOD: fixes term drift
                    {"id": "3", "vi": "Eiyu..."},  # GOOD: restores erased name from 'Hự...'
                ],
            },
            {"prompt_tokens": 500, "completion_tokens": 120},
            0.0004,
        ),
    )
    res = translator.polish_chapter_consistency(
        [
            {"id": "1", "page": 1, "kind": "shout", "src": "EIYU!", "vi": "Eiyu!"},
            {"id": "2", "page": 13, "kind": "system_ui", "src": "[ERASURE] NOMINATE?", "vi": "[XÓA ÁN] ĐỀ CỬ?"},
            {"id": "3", "page": 41, "kind": "shout", "src": "EIYU...", "vi": "Hự..."},
        ],
        api_key="test-key",
    )
    assert "1" not in res.fixes
    assert res.fixes["2"] == "[XÓA SỔ] ĐỀ CỬ?"
    assert res.fixes["3"] == "Eiyu..."


def test_slice_webtoon_sequence_preserves_canonical_global_seam_coords_across_multi_strip_stitch(tmp_path, monkeypatch):
    """Regression for ch56 HTTP 409: stitched webtoon strips must emit contiguous global core
    coordinates and a single shared source_height so global_seam.build_global_inputs & tiling succeed."""
    import cv2
    from PIL import Image
    from app.downloader.slicer import slice_webtoon_sequence
    from app.render import global_seam

    w = 400
    rng = np.random.default_rng(123)
    # 3 consecutive same-width webtoon strips (total height = 9300px) + 1 different-width strip
    strips = []
    for h in (4200, 4200, 900):
        arr = np.full((h, w, 3), 240, dtype=np.uint8)
        # Paint distinctive horizontal color bands so every row has unique pixel identity
        for y in range(0, h, 300):
            col = tuple(int(v) for v in rng.integers(30, 220, size=3))
            arr[y + 40:min(h, y + 220), 40:w - 40] = col
        strips.append(arr)
    other_strip = np.full((1200, 500, 3), 200, dtype=np.uint8)

    raw_paths = []
    for i, arr in enumerate(strips + [other_strip]):
        p = tmp_path / f"raw_{i:02d}.png"
        cv2.imwrite(str(p), arr)
        raw_paths.append(p)

    seq = slice_webtoon_sequence(raw_paths, tmp_path / "sliced")
    # Expect exactly 2 groups: group 0 (stitched 3 strips, total H=9300) and group 3 (500x1200)
    assert len(seq) == 2
    src_idx_0, items_0 = seq[0]
    src_idx_1, items_1 = seq[1]
    assert src_idx_0 == 0 and src_idx_1 == 3
    assert len(items_0) >= 4
    assert len(items_1) == 1

    total_h = sum(a.shape[0] for a in strips)
    expected_y = 0
    pages = []
    for slice_idx, item in enumerate(items_0):
        assert item["source_height"] == total_h
        assert item["core_source_y1"] == expected_y
        assert item["core_source_y2"] > item["core_source_y1"]
        assert 0 <= item["source_y1"] <= item["core_source_y1"] < item["core_source_y2"] <= item["source_y2"] <= total_h
        assert item["core_y1"] == item["core_source_y1"] - item["source_y1"]
        assert item["core_y2"] == item["core_source_y2"] - item["source_y1"]
        im = cv2.imread(str(item["path"]))
        assert im.shape[0] == item["height"] == item["source_y2"] - item["source_y1"]
        expected_y = item["core_source_y2"]
        pages.append(
            {
                "original": str(item["path"]),
                "clean": str(item["path"]),
                "source_page": src_idx_0,
                "slice_index": slice_idx,
                "boxes": [],
                "text_objects": [],
                "preserve_regions": [],
                "skipped": False,
                "process_required": False,
                "stitch_core": {
                    k: item[k]
                    for k in (
                        "source_y1", "source_y2", "core_y1", "core_y2",
                        "core_source_y1", "core_source_y2", "unsafe_before",
                        "unsafe_after", "source_height",
                    )
                },
            }
        )
    assert expected_y == total_h

    group = list(enumerate(pages))
    def open_img(path, _is_raw):
        with Image.open(path) as im:
            return im.convert("RGB")

    # 1. Direct build_global_inputs MUST succeed and reconstruct the exact stacked pixels!
    clean, raw, _synthetic, ranges, _aliases = global_seam.build_global_inputs(group, open_img)
    assert raw.size == (w, total_h)
    expected_rgb = cv2.cvtColor(np.vstack(strips), cv2.COLOR_BGR2RGB)
    assert np.array_equal(np.asarray(raw), expected_rgb)
    assert len(ranges) == len(pages)

    # 2. Tiled global rendering (forcing _MAX_GLOBAL_PIXELS small) MUST also partition & render cleanly!
    monkeypatch.setattr(global_seam, "_MAX_GLOBAL_PIXELS", w * 4500)
    windows = global_seam._safe_tile_windows(group, w)
    assert len(windows) >= 2
    raster = global_seam.render_global_once(
        "test-ch56-tiled",
        group,
        open_img,
        lambda _c, _r, _s: ({}, [], set()),
    )
    assert raster.size == (w, total_h)
    for idx in range(len(pages)):
        sliced_im = raster.slice(idx)
        assert sliced_im.size == (w, pages[idx]["stitch_core"]["source_y2"] - pages[idx]["stitch_core"]["source_y1"])


def test_slice_webtoon_sequence_preserves_symmetric_overlap_on_carried_unsafe_cut(tmp_path):
    """When the carried last_cut between two stitched webtoon strips is unsafe, both adjacent slices
    must agree on unsafe_after / unsafe_before and carry symmetric overlap context into global_seam."""
    import cv2
    from PIL import Image
    from app.downloader.slicer import SLICE_OVERLAP_CONTEXT, slice_webtoon_sequence
    from app.render import global_seam

    w = 320
    rng = np.random.default_rng(7)
    # Dense continuous texture on EVERY row -> every cut (including carry boundary!) is unsafe.
    # Both strips exceed SLICE_MAX_HEIGHT (4096) so step 1 carries an unsafe tail into step 2.
    s1 = rng.integers(20, 235, size=(5200, w, 3), dtype=np.uint8)
    s2 = rng.integers(20, 235, size=(5200, w, 3), dtype=np.uint8)
    p1, p2 = tmp_path / "busy_00.png", tmp_path / "busy_01.png"
    cv2.imwrite(str(p1), s1)
    cv2.imwrite(str(p2), s2)

    seq = slice_webtoon_sequence([p1, p2], tmp_path / "sliced")
    assert len(seq) == 1
    src_idx, items = seq[0]
    assert len(items) >= 3
    total_h = s1.shape[0] + s2.shape[0]

    # Verify symmetric unsafe flags and overlap context across EVERY internal boundary
    for prev, nxt in zip(items, items[1:]):
        assert prev["core_source_y2"] == nxt["core_source_y1"]
        assert prev["unsafe_after"] == nxt["unsafe_before"]
        if prev["unsafe_after"]:
            assert prev["source_y2"] - prev["core_source_y2"] == SLICE_OVERLAP_CONTEXT
            assert nxt["core_source_y1"] - nxt["source_y1"] == SLICE_OVERLAP_CONTEXT

    pages = [
        {
            "original": str(it["path"]),
            "clean": str(it["path"]),
            "source_page": src_idx,
            "slice_index": i,
            "boxes": [],
            "text_objects": [],
            "preserve_regions": [],
            "skipped": False,
            "process_required": False,
            "stitch_core": {
                k: it[k]
                for k in (
                    "source_y1", "source_y2", "core_y1", "core_y2",
                    "core_source_y1", "core_source_y2", "unsafe_before",
                    "unsafe_after", "source_height",
                )
            },
        }
        for i, it in enumerate(items)
    ]

    def open_img(path, _is_raw):
        with Image.open(path) as im:
            return im.convert("RGB")

    _clean, raw, *_ = global_seam.build_global_inputs(list(enumerate(pages)), open_img)
    expected_rgb = cv2.cvtColor(np.vstack([s1, s2]), cv2.COLOR_BGR2RGB)
    assert np.array_equal(np.asarray(raw), expected_rgb)
    assert all(it["source_height"] == total_h for it in items)

