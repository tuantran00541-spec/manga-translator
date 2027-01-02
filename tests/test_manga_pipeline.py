from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from app.detector.boxes import BubbleBox
from app.pipeline import ChapterPipeline
from app.pipelines import (
    COMIC_FORMAT_MANGA,
    COMIC_FORMAT_MANHWA,
    MANGA_PROFILE,
    MangaTextDetector,
    detect_comic_format_from_images,
    ingest_manga_pages,
    resolve_pipeline_profile,
)
from app.translation.reading_order import rtl_z_order


class _MockEnd2EndSession:
    """Stub ONNX Runtime session emitting YOLO26 end-to-end (1, N, 6) boxes."""

    def __init__(self, rows_xyxy_conf: list[tuple[float, float, float, float, float]]):
        self._rows = rows_xyxy_conf
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=[1, 3, 1280, 1280])]

    def run(self, _outputs, _feed):
        self.calls += 1
        arr = np.zeros((1, max(1, len(self._rows)), 6), dtype=np.float32)
        for idx, (x1, y1, x2, y2, conf) in enumerate(self._rows):
            arr[0, idx] = [x1, y1, x2, y2, conf, 0.0]
        return [arr]


def test_detect_comic_format_from_images_distinguishes_manga_vs_webtoon(tmp_path):
    manga_paths = []
    for i in range(3):
        p = tmp_path / f"m_{i}.png"
        Image.new("RGB", (1200, 1700), color=(255, 255, 255)).save(p)
        manga_paths.append(p)
    assert detect_comic_format_from_images(manga_paths) == COMIC_FORMAT_MANGA

    webtoon_paths = []
    for i in range(2):
        p = tmp_path / f"w_{i}.png"
        Image.new("RGB", (800, 3200), color=(255, 255, 255)).save(p)
        webtoon_paths.append(p)
    assert detect_comic_format_from_images(webtoon_paths) == COMIC_FORMAT_MANHWA


def test_ingest_manga_pages_preserves_pages_and_normalizes_high_res_scans(tmp_path):
    raw_big = tmp_path / "raw_big.png"
    raw_small = tmp_path / "raw_small.png"
    Image.new("RGB", (3200, 4400), color=(245, 245, 245)).save(raw_big)
    Image.new("RGB", (900, 1250), color=(245, 245, 245)).save(raw_small)

    pages = ingest_manga_pages([raw_big, raw_small], tmp_path / "pages", max_page_width=1600)
    assert len(pages) == 2
    assert "stitch_core" not in pages[0]
    assert "stitch_core" not in pages[1]
    assert pages[0]["width"] == 1600
    assert pages[0]["height"] == 2200
    assert pages[0]["raw_width"] == 3200
    assert pages[1]["width"] == 900
    assert pages[1]["height"] == 1250


def test_rtl_z_order_orders_right_to_left_within_rows_and_top_to_bottom():
    items = [
        {"id": "top_left", "region": [100, 100, 300, 220]},
        {"id": "top_right", "region": [700, 110, 920, 230]},
        {"id": "bot_left", "region": [120, 600, 340, 820]},
        {"id": "bot_right", "region": [650, 610, 880, 790]},
    ]
    assert [x["id"] for x in rtl_z_order(items)] == ["top_right", "top_left", "bot_right", "bot_left"]


def test_manga_detector_handles_end2end_yolo26_and_filters_low_conf_speckles(monkeypatch, tmp_path):
    from app.pipelines import manga as manga_mod

    img = np.full((1280, 1280, 3), 245, dtype=np.uint8)
    # Real white speech bubble with multi-glyph text
    cv2.ellipse(img, (900, 300), (140, 100), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (900, 300), (140, 100), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "HELLO", (810, 290), cv2.FONT_HERSHEY_DUPLEX, 1.0, (15, 15, 15), 2)
    cv2.putText(img, "WORLD!", (810, 330), cv2.FONT_HERSHEY_DUPLEX, 1.0, (15, 15, 15), 2)
    # Tiny low-conf squiggle artifact on gray background
    img[700:760, 200:260] = 150
    cv2.line(img, (215, 720), (230, 740), (20, 20, 20), 2)

    sess = _MockEnd2EndSession([
        (780, 230, 1020, 360, 0.92),
        (205, 705, 255, 755, 0.30),
    ])

    def fake_letter_mask(image, core, with_letters=True):
        x1, y1, x2, y2 = core
        crop = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        ink = gray < 90
        mask = cv2.dilate(ink.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        return core, mask, ink

    monkeypatch.setattr(manga_mod, "letter_mask", fake_letter_mask)

    model_file = tmp_path / "kiuyha-manga-yolo26s.onnx"
    model_file.write_bytes(b"")
    det = MangaTextDetector(str(model_file), session=sess)
    boxes = det.detect(img)
    assert len(boxes) == 1
    assert boxes[0].x1 >= 780 and boxes[0].x2 <= 1020
    assert boxes[0].confidence >= 0.9
    assert det.last_metrics()["pipeline_profile"] == COMIC_FORMAT_MANGA


def test_build_chapter_auto_detects_manga_and_skips_webtoon_slicing(monkeypatch, tmp_path):
    import app.config as cfg
    import app.manifest_utils as manifests
    import app.pipeline as pipeline_mod

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    proc_dir.mkdir()
    monkeypatch.setattr(cfg, "RAW_DIR", raw_dir)
    monkeypatch.setattr(cfg, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(pipeline_mod, "RAW_DIR", raw_dir)
    monkeypatch.setattr(pipeline_mod, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", proc_dir)

    chapter_id = "11223344"
    chap_raw = raw_dir / chapter_id
    chap_raw.mkdir()
    raw_paths = []
    for i in range(3):
        p = chap_raw / f"{i:03d}.png"
        Image.new("RGB", (2000, 2800), color=(250, 250, 250)).save(p)
        raw_paths.append(p)

    pipeline = ChapterPipeline()
    manifest = pipeline._build_chapter_from_raw_paths(
        chapter_id,
        raw_paths,
        source_url=None,
        workers=1,
        comic_format="auto",
    )
    assert manifest["comic_format"] == COMIC_FORMAT_MANGA
    assert manifest["requested_comic_format"] == "auto"
    assert resolve_pipeline_profile(manifest) is MANGA_PROFILE
    assert len(manifest["pages"]) == 3
    assert all("stitch_core" not in pg for pg in manifest["pages"])
    assert all(pg["width"] == 2000 for pg in manifest["pages"])
    assert all(pg["raw_width"] == 2000 for pg in manifest["pages"])


def test_vision_waterfall_translation_survives_ensure_objects_without_paddle_ocr():
    from app.text_objects import ensure_page_text_objects, invalidate_stale_machine_translation

    page = {
        "boxes": [
            {"id": "box_1", "x1": 100, "y1": 100, "x2": 320, "y2": 220, "confidence": 0.95},
        ],
        "text_objects": [
            {
                "id": "text_1",
                "auto_generated": True,
                "source_boxes": ["box_1"],
                "region": {"x1": 100, "y1": 100, "x2": 320, "y2": 220},
                "auto_geometry": {"x1": 100, "y1": 100, "x2": 320, "y2": 220},
                "ocr_text": "",
                "auto_ocr_text": "",
                "source_read": "I ENDED UP GENUINELY FALLING ILL.",
                "translation_input_text": "I ENDED UP GENUINELY FALLING ILL.",
                "translation": "Rốt cuộc em bị ốm thật luôn rồi.",
                "auto_translation": "Rốt cuộc em bị ốm thật luôn rồi.",
                "translation_source": "minirouter",
                "translation_model": "deepseek/deepseek-v4.1-flash-1017",
            }
        ],
    }

    assert invalidate_stale_machine_translation(page["text_objects"][0], "") is False
    ensure_page_text_objects(page)
    obj = page["text_objects"][0]
    assert obj["translation"] == "Rốt cuộc em bị ốm thật luôn rồi."
    assert obj["auto_translation"] == "Rốt cuộc em bị ốm thật luôn rồi."
    assert "previous_machine_translation" not in obj


def test_clip_sibling_bleed_trims_overlapping_manga_lobe_masks():
    from app.pipelines.manga import _clip_sibling_bleed, _tighten_manga_box

    # Lobe A occupies x=[100..200], y=[100..180]; Lobe B occupies x=[185..290], y=[165..250].
    # Suppose CTD bleed pulled A's mask down into B's territory up to (230, 220).
    core_a = (100, 100, 195, 175)
    core_b = (195, 170, 290, 250)
    mask_a = np.zeros((130, 140), dtype=np.uint8)
    # Real glyphs inside A
    mask_a[15:65, 15:85] = 255
    # Bleed pixels inside B
    mask_a[85:120, 105:135] = 255
    letters_a = mask_a > 0
    box_a = BubbleBox(100, 100, 240, 230, confidence=0.9, mask=mask_a, letters=letters_a, core=core_a)

    clipped = _tighten_manga_box(_clip_sibling_bleed(box_a, core_a, [core_b]), pad=3)
    assert clipped.x2 <= 195
    assert clipped.y2 <= 175


def test_manga_wide_page_compact_bubbles_avoid_mid_word_chop_and_blank_overset():
    from app.render.text_renderer import render_text_in_box

    # Simulate a 1600px-wide Manga page where scale=2.0 would push the default floor to 24px
    canvas = Image.new("RGB", (1600, 2200), color=(255, 255, 255))

    # 1) Short single word in a compact 67x61 bubble must stay intact on 1 line (never "KHÔN\nG,")
    stats_no: dict = {}
    render_text_in_box(
        canvas.copy(),
        "Không,",
        (910, 1505, 977, 1566),
        stats=stats_no,
        compact_word_floor=MANGA_PROFILE.compact_word_floor,
    )
    assert stats_no.get("lines") == 1

    # 2) Multi-word sentence in a compact 127x136 panel-clipped bubble must render instead of blank overset
    stats_min: dict = {}
    render_text_in_box(
        canvas.copy(),
        "Có rảnh một phút không? Ừ, tôi đang rảnh.",
        (252, 242, 379, 378),
        stats=stats_min,
        compact_word_floor=MANGA_PROFILE.compact_word_floor,
    )
    assert stats_min.get("lines", 0) >= 2


def test_flat_bubble_interior_fill_protects_white_bubble_and_skips_transparent_art_bubble():
    from app.detector.bubble_mask import derive_bubble_mask
    from app.inpaint.lama_inpainter import Inpainter

    # 1) Flat white speech bubble surrounded by dark artwork
    img = np.full((300, 300, 3), 50, dtype=np.uint8)
    cv2.circle(img, (150, 150), 95, (10, 10, 10), -1)
    cv2.circle(img, (150, 150), 87, (255, 255, 255), -1)
    cv2.putText(img, "NO!", (115, 160), cv2.FONT_HERSHEY_DUPLEX, 1.0, (15, 15, 15), 2)

    bm = derive_bubble_mask(img, (105, 120, 195, 180))
    assert bm is not None and bm.get("kind") == "bubble"

    result = img.copy()
    local_mask = np.zeros((300, 300), dtype=np.uint8)
    local_mask[125:175, 110:190] = 255
    box = BubbleBox(105, 120, 195, 180, confidence=0.9, bubble_mask=bm)

    filled = Inpainter._fill_flat_bubble_interiors(result, img, local_mask, None, [box], (0, 0, 300, 300))
    assert filled is True
    assert int(np.count_nonzero(local_mask > 127)) == 0
    assert float(result[125:175, 110:190].mean()) == 255.0

    # 2) Real transparent/textured bubble (strong stripes visible inside bubble interior) must NOT flat-fill
    trans = img.copy()
    for y in range(70, 230, 8):
        cv2.line(trans, (65, y), (235, y), (90, 90, 90), 2)
    result_t = trans.copy()
    mask_t = np.zeros((300, 300), dtype=np.uint8)
    mask_t[125:175, 110:190] = 255
    filled_t = Inpainter._fill_flat_bubble_interiors(result_t, trans, mask_t, None, [box], (0, 0, 300, 300))
    assert filled_t is False
    assert int(np.count_nonzero(mask_t > 127)) > 0

    # 3) HF #7 / I-C2: when mask covers 100% of safe_inter (0 unmasked sample pixels),
    # modal fallback recovers the solid white fill + paints rim pixels within dist<=60 while
    # preserving the black outline rim intact.
    full_mask = np.zeros((300, 300), dtype=np.uint8)
    for y in range(60, 241):
        for x in range(60, 241):
            if (x - 150) ** 2 + (y - 150) ** 2 <= 90 ** 2:
                full_mask[y, x] = 255
    full_mask_color = full_mask.copy()
    result_full = img.copy()
    filled_full = Inpainter._fill_flat_bubble_interiors(
        result_full, img, full_mask, None, [box], (0, 0, 300, 300)
    )
    assert filled_full is True
    # Interior text & paper spots inside radius <= 84 become clean white (fill_loss == 0)
    assert int(result_full[150, 150].min()) == 255
    # Contrasting black outline border pixels (radius 88..94) remain untouched (< 40)
    assert int(result_full[150, 60].max()) < 40
    # Masked dark rim pixels outside interior stay in full_mask or untouched rather than whitened
    assert int(result_full[60, 150].max()) < 40

    # 4) REPORT(6) #3: saturated colored flat bubble interior (pastel peach/gold BGR)
    # must pass channel-wise std <= 9.0 rather than failing cross-channel std.
    colored = np.full((300, 300, 3), 50, dtype=np.uint8)
    cv2.circle(colored, (150, 150), 95, (10, 10, 10), -1)
    cv2.circle(colored, (150, 150), 87, (130, 200, 250), -1)
    cv2.putText(colored, "NO!", (115, 160), cv2.FONT_HERSHEY_DUPLEX, 1.0, (15, 15, 15), 2)
    result_color = colored.copy()
    filled_color = Inpainter._fill_flat_bubble_interiors(
        result_color, colored, full_mask_color, None, [box], (0, 0, 300, 300)
    )
    assert filled_color is True
    assert np.allclose(result_color[150, 150], np.array([130, 200, 250]), atol=4)



def test_drop_overlapping_letters_keeps_repeated_dialogue_with_vision_source_read():
    from app.ai_mode.seams import drop_overlapping_letters

    # Two separate non-overlapping panels repeating the exact same >=5-word gag line (P06)
    manifest = {
        "comic_format": "manga",
        "pages": [
            {
                "text_objects": [
                    {
                        "id": "panel_a",
                        "region": {"x1": 116, "y1": 1522, "x2": 351, "y2": 1693},
                        "verified_balloon": True,
                        "ocr_text": "",
                        "source_read": "IT SIMPLY CANNOT BE HELPED.",
                        "translation": "Đành chịu thôi, biết làm sao được.",
                    },
                    {
                        "id": "panel_b",
                        "region": {"x1": 135, "y1": 1207, "x2": 298, "y2": 1338},
                        "verified_balloon": False,
                        "ocr_text": "",
                        "source_read": "IT SIMPLY CANNOT BE HELPED.",
                        "translation": "Đành chịu thôi, biết làm sao được.",
                    },
                ]
            }
        ],
    }
    dropped = drop_overlapping_letters(manifest)
    assert dropped == []
    assert all(o["translation"] == "Đành chịu thôi, biết làm sao được." for o in manifest["pages"][0]["text_objects"])


def test_manga_detector_keeps_overlapping_separate_bubbles_apart(monkeypatch, tmp_path):
    """D-1: attach bubble_mask before final NMS so separate-lobe bubbles with IoU > 0.45 stay split."""
    from app.pipelines import manga as manga_mod

    img = np.full((1280, 1280, 3), 120, dtype=np.uint8)
    # L-shaped bubble A and rectangular bubble B sitting inside its top-right pocket (10px gap),
    # whose tightened boxes overlap with IoU ~ 0.48 (passes raw dedupe <0.50/0.80, hits final NMS >0.45).
    l_pts = np.array([[200, 205], [286, 205], [286, 394], [538, 394], [538, 455], [200, 455]], dtype=np.int32)
    cv2.fillPoly(img, [l_pts], (255, 255, 255))
    cv2.polylines(img, [l_pts], True, (15, 15, 15), 3)
    cv2.rectangle(img, (296, 196), (546, 384), (255, 255, 255), -1)
    cv2.rectangle(img, (296, 196), (546, 384), (15, 15, 15), 3)

    # Multi-glyph text strictly inside each white interior.
    for cx, cy in ((220, 224), (242, 275), (242, 330), (242, 385), (242, 424), (320, 424), (390, 424), (460, 424), (520, 438)):
        cv2.circle(img, (cx, cy), 12, (15, 15, 15), -1)
    cv2.putText(img, "WAIT A SEC!", (308, 232), cv2.FONT_HERSHEY_DUPLEX, 1.0, (15, 15, 15), 2)
    cv2.putText(img, "STOP RIGHT THERE", (304, 294), cv2.FONT_HERSHEY_DUPLEX, 0.86, (15, 15, 15), 2)
    cv2.putText(img, "DO IT NOW!!", (312, 372), cv2.FONT_HERSHEY_DUPLEX, 1.0, (15, 15, 15), 2)

    sess = _MockEnd2EndSession([
        (40, 205, 538, 540, 0.92),
        (296, 130, 590, 384, 0.88),
    ])

    def fake_letter_mask(image, core, with_letters=True):
        x1, y1, x2, y2 = core
        ys, xs = np.mgrid[y1:y2, x1:x2]
        if x1 < 250:
            in_lobe = (xs >= 205) & (xs <= 281) & (ys >= 210) & (ys <= 450)
            in_lobe |= (xs >= 205) & (xs <= 533) & (ys >= 399) & (ys <= 450)
        else:
            in_lobe = (xs >= 301) & (xs <= 541) & (ys >= 201) & (ys <= 379)
        gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        ink = (gray < 60) & in_lobe
        mask = cv2.dilate(ink.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        return core, mask, ink

    monkeypatch.setattr(manga_mod, "letter_mask", fake_letter_mask)

    from app.detector.boxes import box_iou

    model_file = tmp_path / "kiuyha-manga-yolo26s.onnx"
    model_file.write_bytes(b"")
    det = MangaTextDetector(str(model_file), session=sess)
    boxes = det.detect(img)
    assert len(boxes) == 2
    assert box_iou(boxes[0], boxes[1]) > 0.45
    assert all(isinstance(b.bubble_mask, dict) and b.bubble_mask.get("kind") == "bubble" for b in boxes)


def test_ingest_manga_pages_preserves_high_res_above_legacy_1600(tmp_path):
    raw_mid = tmp_path / "mid.png"
    raw_ultra = tmp_path / "ultra.png"
    Image.new("RGB", (2000, 2800), color=(250, 250, 250)).save(raw_mid)
    Image.new("RGB", (4535, 6307), color=(250, 250, 250)).save(raw_ultra)

    pages = ingest_manga_pages([raw_mid, raw_ultra], tmp_path / "pages")
    assert pages[0]["width"] == 2000
    assert pages[1]["width"] >= 2470
    assert pages[1]["raw_width"] == 4535


def test_manga_anti_junk_keeps_low_conf_flat_white_glyph_while_rejecting_art_noise():
    from app.detector.boxes import BubbleBox
    from app.pipelines.manga import _passes_manga_anti_junk

    paper = np.full((120, 120, 3), 252, dtype=np.uint8)
    q_letters = np.zeros((32, 24), dtype=bool)
    # Two-component "?" shape: upper curved hook + lower dot (ncc=2, fill_tight < 0.50)
    q_letters[4:7, 6:17] = True
    q_letters[7:14, 14:17] = True
    q_letters[12:14, 11:15] = True
    q_letters[14:18, 10:13] = True
    q_letters[21:25, 10:14] = True
    q_box = BubbleBox(40, 40, 64, 72, 0.30, q_letters.astype(np.uint8) * 255, letters=q_letters)
    assert _passes_manga_anti_junk(q_box, image=paper)

    textured = np.full((120, 120, 3), 80, dtype=np.uint8)
    textured[::2, :] = 140
    assert not _passes_manga_anti_junk(q_box, image=textured)


def test_manga_fixes_isolated_from_manhwa_profile(monkeypatch):
    monkeypatch.setenv("MANGA_HARNESS_BUBBLE_RIM_GUARD", "0")
    from app.detector.boxes import BubbleBox
    from app.detector.mask_builder import build_mask
    from app.pipelines import MANGA_PROFILE, MANHWA_PROFILE

    manhwa_kw = MANHWA_PROFILE.inpaint_kwargs()
    manga_kw = MANGA_PROFILE.inpaint_kwargs()
    assert manhwa_kw["allow_mask_dilation_escalation"] is True
    assert manhwa_kw["prioritize_screentone"] is False
    assert manhwa_kw["mask_dilate_kernel_size"] == 7
    assert manga_kw["allow_mask_dilation_escalation"] is False
    assert manga_kw["prioritize_screentone"] is True
    assert manga_kw["mask_dilate_kernel_size"] == 1

    # High-contrast textured background: Manhwa profile keeps dilation escalation, Manga disables it.
    local_mask = np.zeros((21, 29), dtype=np.uint8)
    local_mask[10, 14] = 255
    box = BubbleBox(
        20, 15, 49, 36, 0.9, local_mask,
        source_role="text_segmenter",
        source_model="kiuyha-tuned-1023.onnx",
        semantic_type="free_text",
        safe_to_inpaint=True,
    )
    checker = np.full((60, 80, 3), 230, dtype=np.uint8)
    yy, xx = np.indices(checker.shape[:2])
    checker[(xx + yy) % 2 == 0] = 20

    manhwa_mask = build_mask((60, 80), [box], checker, allow_dilation_escalation=manhwa_kw["allow_mask_dilation_escalation"])
    manga_mask = build_mask((60, 80), [box], checker, allow_dilation_escalation=manga_kw["allow_mask_dilation_escalation"])
    assert np.count_nonzero(manhwa_mask) > np.count_nonzero(manga_mask)


def test_dm10g_is_isolated_per_profile(monkeypatch):
    from app.inpaint.lama_inpainter import _dm10g_enabled
    from app.pipelines import MANHWA_PROFILE

    monkeypatch.delenv("MANGA_LAMA_DM10G", raising=False)
    assert _dm10g_enabled(MANGA_PROFILE.inpaint_kwargs()["dm10g_dilation"]) is True
    assert _dm10g_enabled(MANHWA_PROFILE.inpaint_kwargs()["dm10g_dilation"]) is False
    monkeypatch.setenv("MANGA_LAMA_DM10G", "1")
    assert _dm10g_enabled(MANHWA_PROFILE.inpaint_kwargs()["dm10g_dilation"]) is True


