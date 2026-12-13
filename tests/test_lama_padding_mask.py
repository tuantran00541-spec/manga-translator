import cv2
import numpy as np
import pytest

from app.inpaint.lama_inpainter import Inpainter


def _inpainter(dynamic: bool):
    inpainter = Inpainter()
    inpainter.dynamic_lama = dynamic
    seen = {}

    def run(canvas, mask_canvas):
        seen["canvas"], seen["mask"] = canvas, mask_canvas
        return canvas.copy()

    inpainter._run_lama = run
    inpainter._ensure_session = lambda: None
    return inpainter, seen


@pytest.mark.parametrize("dynamic", [True, False])
def test_padding_marks_text_cut_by_the_crop_edge_as_masked(dynamic):
    crop = np.full((45, 61, 3), 30, np.uint8)
    crop[:10, 20:40] = 255
    mask = np.zeros((45, 61), np.uint8)
    mask[:12, 18:42] = 255
    inpainter, seen = _inpainter(dynamic)
    fill = inpainter._lama_fill_single_dynamic if dynamic else inpainter._lama_fill_single_fixed
    fill(crop, mask)

    canvas, mask_canvas = seen["canvas"], seen["mask"]
    white = canvas.min(axis=2) > 200
    assert white.any()
    assert not np.any(white & (mask_canvas <= 127)), "no known pixel may carry the text being erased"


@pytest.mark.parametrize("size", [(600, 216), (700, 250), (45, 61), (512, 200)])
def test_the_dynamic_model_only_sees_sides_that_are_multiples_of_16(size):
    inpainter, seen = _inpainter(True)
    crop = np.full((*size, 3), 90, np.uint8)
    mask = np.zeros(size, np.uint8)
    mask[size[0] // 3:size[0] // 2, size[1] // 4:3 * size[1] // 4] = 255
    result = inpainter._lama_fill_single_dynamic(crop, mask)
    assert result.shape == crop.shape
    assert seen["canvas"].shape[0] % 16 == 0 and seen["canvas"].shape[1] % 16 == 0


def test_dynamic_lama_uses_384_for_smooth_crops_and_512_for_textured_crops():
    inpainter, seen = _inpainter(True)
    mask = np.zeros((512, 512), np.uint8)
    mask[180:330, 180:330] = 255

    smooth = np.full((512, 512, 3), 230, np.uint8)
    inpainter._lama_fill_single_dynamic(smooth, mask)
    assert max(seen["canvas"].shape[:2]) == 384

    textured = np.random.default_rng(11).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    inpainter._lama_fill_single_dynamic(textured, mask)
    assert max(seen["canvas"].shape[:2]) == 512


def test_lama_fill_tightens_sparse_mask_crop_before_inference(monkeypatch):
    inpainter, _ = _inpainter(True)
    inpainter._ensure_session = lambda: None
    seen_shapes = []
    inpainter._lama_fill_single = lambda c, m: (seen_shapes.append(c.shape[:2]), c.copy())[1]

    image = np.random.default_rng(5).integers(0, 255, (800, 800, 3), dtype=np.uint8)
    crop = image[100:600, 100:600]
    local_mask = np.zeros((500, 500), np.uint8)
    local_mask[220:260, 200:280] = 255  # small 40x80 mask inside 500x500 crop
    # X3 default: dead-margin trim is off on the auto path, so the full crop reaches inference.
    inpainter._lama_fill(image, crop, local_mask, (100, 100, 600, 600))
    assert seen_shapes and seen_shapes[0] == (500, 500)
    seen_shapes.clear()
    # Legacy rollback gate restores the tightening behaviour.
    monkeypatch.setattr("app.inpaint.lama_inpainter.LAMA_TRIM_DEAD_MARGIN", True)
    inpainter._lama_fill(image, crop, local_mask, (100, 100, 600, 600))
    assert seen_shapes and seen_shapes[0][0] < 250 and seen_shapes[0][1] < 250


def test_x3_defaults_skip_tone_finishing_and_gate_restores_it(monkeypatch):
    from app.parameters import (
        LAMA_CONTINUE_LINEWORK,
        LAMA_MATCH_BOUNDARY_TONE,
        LAMA_RESTORE_AMBIENT_GRAIN,
        LAMA_TRIM_DEAD_MARGIN,
        LAMA_ZERO_MASKED_INPUT,
    )

    assert not any((
        LAMA_MATCH_BOUNDARY_TONE,
        LAMA_CONTINUE_LINEWORK,
        LAMA_RESTORE_AMBIENT_GRAIN,
        LAMA_TRIM_DEAD_MARGIN,
        LAMA_ZERO_MASKED_INPUT,
    ))

    image = np.full((200, 220, 3), 180, np.uint8)
    mask = np.zeros((200, 220), np.uint8)
    mask[60:140, 50:170] = 255

    def drifted(c, m):
        # Model output drifted -10 everywhere, context included, so the tone
        # matcher sees a real ring residual to correct when its gate is on.
        return np.clip(c.astype(np.int16) - 10, 0, 255).astype(np.uint8)

    inpainter, _ = _inpainter(True)
    inpainter._lama_fill_single = drifted
    out = inpainter._lama_fill(image.copy(), image.copy(), mask, (0, 0, 220, 200))
    assert int(out[100, 110].mean()) == 170  # X3: no boundary-tone correction

    monkeypatch.setattr("app.inpaint.lama_inpainter.LAMA_MATCH_BOUNDARY_TONE", True)
    out_legacy = inpainter._lama_fill(image.copy(), image.copy(), mask, (0, 0, 220, 200))
    assert abs(float(out_legacy[100, 110].mean()) - 180.0) <= 1.0


def test_border_protected_display_inpaints_art_notches_per_component():
    inpainter, _ = _inpainter(True)
    seen_shapes = []
    inpainter._lama_fill_single = lambda c, m: (seen_shapes.append(c.shape[:2]), c.copy())[1]

    img = np.full((600, 800, 3), 255, np.uint8)
    # Colored panel art strip along bottom
    img[480:600, :] = (20, 40, 200)
    mask = np.zeros((600, 800), np.uint8)
    # Two small widely separated protrusions touching the colored art
    mask[460:500, 80:120] = 255
    mask[460:500, 680:720] = 255
    inpainter._paint_border_protected_display(img, mask, (0, 0, 800, 600))
    assert len(seen_shapes) == 2
    assert all(w < 200 and h < 200 for h, w in seen_shapes)


def test_border_protected_display_uses_original_context_and_conceals_full_ink():
    inpainter, _ = _inpainter(True)
    seen = []
    inpainter._lama_fill_single = lambda crop, hole: (seen.append((crop.copy(), hole.copy())), crop.copy())[1]
    image = np.full((240, 260, 3), 253, np.uint8)
    image[140:] = (35, 90, 160)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[113:166, 122:146] = 255
    image[mask > 0] = (16, 16, 16)

    inpainter._paint_border_protected_display(image, mask, (0, 0, 260, 240))
    assert len(seen) == 1
    crop, model_mask = seen[0]
    assert np.count_nonzero(model_mask) == np.count_nonzero(mask)
    assert np.all(crop[model_mask > 0] == 16)


def test_sparse_contour_at_the_hole_keeps_native_resolution():
    inpainter, seen = _inpainter(True)
    image = np.full((512, 512, 3), 215, np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[230:282, 230:282] = 255
    cv2.line(image, (165, 212), (344, 296), (26, 32, 42), 2, cv2.LINE_AA)

    inpainter._lama_fill_single_dynamic(image, mask)
    assert max(seen["canvas"].shape[:2]) == 512


def test_mask_repair_does_not_claim_art_next_to_confirmed_text():
    from app.detector.boxes import BubbleBox
    from app.detector.mask_builder import build_mask

    canvas = np.full((120, 200, 3), (220, 180, 140), np.uint8)
    y, x = np.indices(canvas.shape[:2])
    canvas[(x >= 100) & (y > .77 * (x - 103) + 52)] = (125, 181, 175)
    cv2.line(canvas, (101, 51), (169, 103), (45, 35, 25), 3)
    canvas[44:60, 72:92] = (30, 30, 30)
    mask = np.zeros((100, 170), np.uint8)
    mask[34:50, 57:77] = 255
    box = BubbleBox(15, 10, 185, 110, .95, mask, safe_to_inpaint=True)

    expanded = build_mask(canvas.shape[:2], [box], canvas)
    assert expanded[51, 82] == 255
    assert expanded[81, 140] == 0


def test_build_mask_can_skip_ink_repair_and_runtime_threads_stay_balanced():
    from app.detector.boxes import BubbleBox
    from app.detector import mask_builder
    from app.runtime_responsiveness import recommended_ort_intra_threads, recommended_workers

    crop = np.full((120, 200, 3), 255, np.uint8)
    crop[40:80, 40:160] = 0
    box = BubbleBox(40, 40, 160, 80, 0.9, np.zeros((40, 120), np.uint8), safe_to_inpaint=True)
    box.mask[10:20, 10:30] = 255
    m_skip = mask_builder.build_mask((120, 200), [box], crop, repair_ink=False)
    m_repair = mask_builder.build_mask((120, 200), [box], crop, repair_ink=True)
    assert int((m_skip > 0).sum()) < int((m_repair > 0).sum())

    for cpus in (4, 8, 12, 16):
        workers = recommended_workers(cpus)
        threads = recommended_ort_intra_threads(cpus)
        assert threads >= 2
        assert workers * threads <= cpus


def test_dark_surrounding_art_and_bubble_edges_survive_contaminated_ctd_mask():
    from app.detector.boxes import BubbleBox
    from app.detector.ink_mask import PAPER_INK_MASK, isolated_paper_ink
    from app.detector.mask_builder import build_mask

    gray = np.full((300, 500), 36, np.uint8)
    points = np.array([(40, 30), (170, 63), (240, 45), (340, 65), (455, 25),
                       (423, 160), (450, 270), (220, 220), (47, 263), (68, 144)])
    cv2.fillPoly(gray, [points], 253)
    original_paper = gray.copy()
    cv2.putText(gray, "HELP", (105, 172), cv2.FONT_HERSHEY_DUPLEX, 2.9, 0, 10, cv2.LINE_AA)
    glyph = (gray != original_paper)
    grown = original_paper == 253
    contaminated_seed = glyph | (grown & (np.indices(gray.shape)[1] < 255))

    mask, letters = isolated_paper_ink(gray, grown, contaminated_seed)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    box = BubbleBox(0, 0, 500, 300, .9, mask.astype(np.uint8) * 255, letters=letters,
                    mask_source=PAPER_INK_MASK, safe_to_inpaint=True)
    inpainter, seen = _inpainter(True)
    cleaned = inpainter.inpaint(image, [box])

    assert np.array_equal(build_mask(gray.shape, [box], image) > 0, mask)
    assert np.array_equal(cleaned[~mask], image[~mask])
    assert np.array_equal(cleaned[..., 0], original_paper)
    assert not seen


def test_motion_blur_shout_halo_inside_bubble_is_captured_without_touching_border():
    from app.detector.boxes import BubbleBox
    from app.detector.bubble_mask import derive_bubble_mask
    from app.detector.mask_builder import build_mask

    canvas = np.full((420, 560, 3), (35, 30, 55), np.uint8)
    cv2.ellipse(canvas, (280, 210), (235, 165), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(canvas, (280, 210), (235, 165), 0, 0, 360, (10, 10, 10), 6)
    border_pixels = (canvas[:, :, 0] < 30) & (canvas[:, :, 1] < 30) & (canvas[:, :, 2] < 30)

    # Simulate vertical motion-blur ghost streaks (gray ~210-230) 45px above & below dark shout text
    cv2.putText(canvas, "ORGANIZERS", (135, 155), cv2.FONT_HERSHEY_DUPLEX, 1.4, (220, 222, 226), 6, cv2.LINE_AA)
    cv2.putText(canvas, "ORGANIZERS", (135, 278), cv2.FONT_HERSHEY_DUPLEX, 1.4, (224, 226, 230), 6, cv2.LINE_AA)
    cv2.putText(canvas, "SHOUT!", (180, 220), cv2.FONT_HERSHEY_DUPLEX, 1.5, (15, 15, 15), 5, cv2.LINE_AA)

    bmask = derive_bubble_mask(canvas, (140, 120, 420, 300))
    assert bmask["kind"] == "bubble"
    # Tight detector mask covers only the central dark text, missing the faint motion-blur bands
    tight = np.zeros((70, 220), np.uint8)
    tight[10:60, 15:205] = 255
    box = BubbleBox(165, 175, 385, 245, 0.92, tight, bubble_mask=bmask, safe_to_inpaint=True)

    expanded = build_mask(canvas.shape[:2], [box], canvas)
    # Both upper and lower motion-blur ghost lines must be masked
    assert expanded[145, 220] == 255
    assert expanded[268, 220] == 255
    # Black bubble outline must remain 100% untouched
    assert not np.any(expanded[border_pixels] > 0)


def test_halo_expansion_ignores_unrelated_dark_sfx_and_textured_bubbles():
    from app.detector.boxes import BubbleBox
    from app.detector.bubble_mask import derive_bubble_mask
    from app.detector.mask_builder import build_mask

    # 1. Flat white bubble with a separate dark standalone SFX/mark -> must NOT swallow dark standalone mark
    canvas = np.full((420, 560, 3), 25, np.uint8)
    cv2.ellipse(canvas, (280, 210), (235, 165), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(canvas, (280, 210), (235, 165), 0, 0, 360, (10, 10, 10), 5)
    cv2.putText(canvas, "TEXT", (200, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 4, cv2.LINE_AA)
    cv2.rectangle(canvas, (230, 275), (320, 305), (10, 10, 10), -1)  # standalone dark mark (diff=245 >= 110)

    bmask = derive_bubble_mask(canvas, (150, 110, 410, 240))
    tight = np.zeros((60, 150), np.uint8)
    tight[8:52, 8:142] = 255
    box = BubbleBox(190, 130, 340, 190, 0.9, tight, bubble_mask=bmask, safe_to_inpaint=True)
    expanded = build_mask(canvas.shape[:2], [box], canvas)
    assert expanded[290, 275] == 0

    # 2. Heavily textured/art interior -> rim_flat < 0.78 -> abstains completely
    rng = np.random.default_rng(7)
    noisy = rng.integers(60, 220, (420, 560, 3), dtype=np.uint8)
    expanded_noisy = build_mask(noisy.shape[:2], [box], noisy)
    assert expanded_noisy[290, 275] == 0


def test_inpainter_forwards_shifted_bubble_mask_and_wipes_motion_blur():
    from app.detector.boxes import BubbleBox
    from app.detector.bubble_mask import derive_bubble_mask

    image = np.full((600, 700, 3), (30, 30, 40), np.uint8)
    cv2.ellipse(image, (350, 300), (260, 195), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(image, (350, 300), (260, 195), 0, 0, 360, (10, 10, 10), 6)
    cv2.putText(image, "GHOST", (250, 265), cv2.FONT_HERSHEY_DUPLEX, 1.4, (218, 220, 224), 6, cv2.LINE_AA)
    cv2.putText(image, "SHOUT!", (245, 315), cv2.FONT_HERSHEY_DUPLEX, 1.4, (15, 15, 15), 5, cv2.LINE_AA)

    bmask = derive_bubble_mask(image, (200, 200, 500, 400))
    tight = np.zeros((60, 200), np.uint8)
    tight[8:52, 8:192] = 255
    box = BubbleBox(240, 275, 440, 335, 0.95, tight, bubble_mask=bmask, safe_to_inpaint=True)

    inpainter, _seen = _inpainter(True)
    # Stub LaMa to fill masked pixels white (simulating flat-bubble LaMa output on CI without weights)
    def _fill_white(canvas, mask_canvas):
        out = canvas.copy()
        out[mask_canvas > 127] = 255
        return out

    inpainter._run_lama = _fill_white
    captured = {}
    orig_paint = inpainter._smart_paint_region

    def spy_paint(img, local_mask, crop_box, *args, **kwargs):
        captured["crop_box"] = crop_box
        captured["local_mask"] = local_mask.copy()
        return orig_paint(img, local_mask, crop_box, *args, **kwargs)

    inpainter._smart_paint_region = spy_paint
    cleaned = inpainter.inpaint(image, [box])
    # Shifted bubble_mask must reach build_mask so the ghost band above shout is masked & wiped
    cx1, cy1, cx2, cy2 = captured["crop_box"]
    assert cy1 <= 230 and cx1 <= 245 and cx2 >= 435 and cy2 >= 270
    ghost_band = image[230:270, 245:435].min(axis=2) < 245
    assert int(np.count_nonzero(ghost_band)) > 50
    local_ghost_mask = captured["local_mask"][230 - cy1:270 - cy1, 245 - cx1:435 - cx1]
    masked_ghost = ghost_band & (local_ghost_mask > 127)
    assert float(np.mean(local_ghost_mask[ghost_band] > 127)) >= 0.90
    assert float(cleaned[230:270, 245:435][masked_ghost].mean()) >= 250.0


def test_lama_fill_skips_model_dilation_on_pre_dilated_or_high_contrast_rim():
    inpainter, _ = _inpainter(True)
    seen_masks = []
    inpainter._lama_fill_single = lambda c, m: (seen_masks.append(m.copy()), c.copy())[1]

    # 1. Pre-dilated manual feather path -> must NOT double-dilate model_mask past local_mask
    img = np.full((200, 220, 3), 130, np.uint8)
    rect_mask = np.zeros((200, 220), np.uint8)
    rect_mask[60:140, 50:170] = 255
    inpainter._lama_fill(img, img.copy(), rect_mask, (0, 0, 220, 200), feather=True)
    assert int(np.count_nonzero(seen_masks[-1] > 127)) == int(np.count_nonzero(rect_mask > 127))

    # 2. Automatic mask whose outer collar crosses a sharp white-vs-black border -> must NOT dilate
    oval_panel = np.zeros((200, 220, 3), np.uint8)
    cv2.ellipse(oval_panel, (110, 100), (62, 42), 0, 0, 360, (255, 255, 255), -1)
    oval_mask = np.zeros((200, 220), np.uint8)
    cv2.ellipse(oval_mask, (110, 100), (61, 41), 0, 0, 360, 255, -1)
    inpainter._lama_fill(oval_panel, oval_panel.copy(), oval_mask, (0, 0, 220, 200))
    assert int(np.count_nonzero(seen_masks[-1] > 127)) == int(np.count_nonzero(oval_mask > 127))

    # 3. Tight text-stroke mask on smooth/low-contrast textured background -> MUST keep dilation
    art = np.full((200, 220, 3), 130, np.uint8)
    text_mask = np.zeros((200, 220), np.uint8)
    cv2.putText(text_mask, "HEY", (45, 115), cv2.FONT_HERSHEY_DUPLEX, 1.5, 255, 5)
    inpainter._lama_fill(art, art.copy(), text_mask, (0, 0, 220, 200))
    assert int(np.count_nonzero(seen_masks[-1] > 127)) > int(np.count_nonzero(text_mask > 127))
