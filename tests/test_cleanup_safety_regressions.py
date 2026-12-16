import numpy as np
import pytest
import cv2
from PIL import Image, ImageDraw

from app.config import DEFAULT_FONT
from app.detector.boxes import BubbleBox
from app.detector.mask_builder import build_mask
from app.render.text_renderer import _fit_text, render_text_in_box
from app.pipeline import ChapterPipeline


def _letter_mask() -> np.ndarray:
    mask = np.zeros((21, 29), dtype=np.uint8)
    mask[5:16, 8:21] = 255
    return mask


def test_padded_free_text_mask_is_not_a_rectangle_fallback():
    local_mask = _letter_mask()
    box = BubbleBox(
        20, 15, 49, 36, 0.9, local_mask,
        source_role="text_segmenter",
        source_model="kiuyha-tuned-1023.onnx",
        semantic_type="free_text",
        safe_to_inpaint=True,
    )
    page_mask = build_mask((60, 80), [box])

    assert page_mask[15:36, 20:49].sum() > 0
    assert page_mask[15:18, 20:23].sum() == 0
    assert page_mask[0:10, :].sum() == 0


def test_a_saved_automatic_rectangle_requires_local_ink_evidence():
    image = np.full((70, 170, 3), (216, 218, 240), np.uint8)
    cv2.putText(image, "TEXT", (23, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 35, 40), 2)
    box = BubbleBox(
        5, 7, 120, 60, 0.8, np.full((53, 115), 255, np.uint8),
        source_role="text_segmenter", mask_source="text_segmenter", safe_to_inpaint=True,
    )
    ink = image[:, :, 0] == 30
    restored = build_mask(image.shape[:2], [box], image, force_max_dilation=True)
    assert np.all(restored[ink] == 255)
    assert np.count_nonzero(restored) < box.mask.size // 4

    art = image.copy()
    art[:, :60] = (35, 72, 165)
    assert not build_mask(art.shape[:2], [box], art).any()

    box.allow_rectangle_fallback = True
    manual = build_mask(art.shape[:2], [box], art)
    assert np.all(manual[7:60, 5:120] == 255)


def test_validation_max_dilation_covers_both_runtime_dilation_branches():
    local_mask = np.zeros((21, 29), dtype=np.uint8)
    local_mask[10, 14] = 255
    box = BubbleBox(
        20, 15, 49, 36, 0.9, local_mask,
        source_role="text_segmenter",
        source_model="kiuyha-tuned-1023.onnx",
        semantic_type="free_text",
        safe_to_inpaint=True,
    )

    smooth = np.full((60, 80, 3), 230, dtype=np.uint8)
    checker = smooth.copy()
    yy, xx = np.indices(checker.shape[:2])
    checker[(xx + yy) % 2 == 0] = 20

    normal = build_mask((60, 80), [box], smooth)
    adaptive = build_mask((60, 80), [box], checker)
    validation = build_mask(
        (60, 80),
        [box],
        smooth,
        force_max_dilation=True,
    )

    assert np.all(validation[normal > 127] > 127)
    assert np.all(validation[adaptive > 127] > 127)
    assert np.count_nonzero(validation) > np.count_nonzero(normal)
    assert np.array_equal(validation, adaptive)


class _PipelineDetector:
    def __init__(self, source, leftover, stubborn=False):
        self._source = source
        self._leftover = leftover
        self._stubborn = stubborn
        self.passes = 0

    def detect(self, image, **_kwargs):
        return [self._source] if self._source is not None else []

    @staticmethod
    def last_metrics():
        return {}

    def leftover_boxes(self, image, first_pass):
        assert first_pass
        self.passes += 1
        leftover = self._leftover
        if not self._stubborn:
            self._leftover = None
        return [leftover] if leftover is not None else []


class _PipelineInpainter:
    lama_model_path = None
    session_loaded = False
    _prefer_dynamic = False
    serialized_inference = False

    @staticmethod
    def inpaint(image, boxes, **_kwargs):
        # Paint each box's mask with the page background, like a real clean.
        out = image.copy()
        for box in boxes:
            if box.mask is None:
                continue
            region = out[box.y1:box.y2, box.x1:box.x2]
            region[box.mask > 127] = 200
        return out

    @staticmethod
    def inpaint_mask(image, _mask, **_kwargs):
        return image.copy()

    @staticmethod
    def last_metrics():
        return {}


def _process(tmp_path, leftover, text=True, stubborn=False, preserve=None):
    # I-C1 fixture: real glyph ink inside the source box. The first-pass
    # mask covers only the left glyphs; the right glyphs survive as
    # measured residual ink for the leftover round.
    image = np.full((60, 80, 3), 200, np.uint8)
    image[15:25, 14:26] = 10  # covered by the first-pass mask
    image[17:27, 32:38] = 10  # residual ink the first pass misses
    letters = np.zeros((20, 30), np.uint8)
    letters[5:15, 4:16] = 255
    mask = np.zeros((20, 30), np.uint8)
    mask[4:16, 3:17] = 255
    source = BubbleBox(
        10, 10, 40, 30, 0.9, mask,
        source_role="text_segmenter", source_model="kiuyha-tuned-1023.onnx",
        semantic_type="free_text", safe_to_inpaint=True, letters=letters,
    ) if text else None
    pipeline = ChapterPipeline.__new__(ChapterPipeline)
    pipeline._detector = _PipelineDetector(source, leftover, stubborn)
    pipeline._inpainter = _PipelineInpainter()
    image_path = tmp_path / "page.png"
    assert cv2.imwrite(str(image_path), image)
    result = pipeline._process_page(image_path, tmp_path, preserve_regions=preserve)
    result["_passes"] = pipeline._detector.passes
    return result


def test_second_pass_leftover_is_saved_with_the_first_pass_box(tmp_path):
    leftover = BubbleBox(20, 15, 60, 35, 0.8, np.full((20, 40), 255, np.uint8), source_role="text_segmenter")
    result = _process(tmp_path, leftover)

    (box,) = result["boxes"]
    assert (box["x1"], box["y1"], box["x2"], box["y2"]) == (10, 10, 60, 35)
    assert result["processing_metrics"]["detector"]["second_pass_boxes"] == 1
    assert result["cleanup_verified"] is True


def test_clean_page_without_leftovers_is_verified(tmp_path):
    result = _process(tmp_path, None)

    assert result["residue_checked"] is True
    assert result["cleanup_verified"] is True
    assert result["detection_issues"] == []


@pytest.mark.parametrize("background", [(255, 255, 255), (0, 0, 0)])
def test_white_and_black_caption_boxes_keep_a_readable_auto_font(background):
    image = Image.new("RGB", (220, 120), background)
    draw = ImageDraw.Draw(image)
    size, lines, fits = _fit_text(
        draw,
        "A concise caption that wraps naturally.",
        190,
        80,
        str(DEFAULT_FONT),
        minimum_size=12,
    )
    assert fits
    assert size >= 12
    assert lines
    rendered = render_text_in_box(
        image, "A concise caption that wraps naturally.", (15, 20, 205, 100),
        bg_color="#ffffff" if background == (0, 0, 0) else "#000000",
    )
    assert rendered is image


def test_auto_fit_refuses_unreadable_transparent_dialogue():
    image = Image.new("RGB", (100, 60), "white")
    with pytest.raises(ValueError, match="minimum readable"):
        render_text_in_box(
            image,
            "This deliberately long translation cannot fit in this tiny box.",
            (45, 25, 55, 35),
            bg_color="transparent",
        )


def test_a_page_without_text_is_processed(tmp_path):
    result = _process(tmp_path, None, text=False)

    assert result["boxes"] == []
    assert result["processing_metrics"]["detector"]["second_pass_boxes"] == 0


def test_text_kept_as_art_or_left_unchanged_is_not_inpainted_again(tmp_path):
    leftover = BubbleBox(20, 15, 60, 35, 0.8, np.full((20, 40), 255, np.uint8), source_role="text_segmenter")
    kept = _process(tmp_path, leftover, stubborn=True, preserve=[{"x1": 15, "y1": 10, "x2": 65, "y2": 40}])
    assert kept["processing_metrics"]["detector"]["second_pass_boxes"] == 0 and kept["_passes"] == 1
    stuck = _process(tmp_path, leftover, stubborn=True)
    assert stuck["processing_metrics"]["detector"]["second_pass_boxes"] == 1 and stuck["_passes"] == 2


def _capture_warnings():
    from app.logging_config import logger

    messages = []
    sink_id = logger.add(lambda text: messages.append(text), format="{message}", level="WARNING")
    return messages, lambda: logger.remove(sink_id)


def test_skipping_an_unauthorized_box_says_its_mask_goes_too():
    mask = np.full((21, 29), 255, dtype=np.uint8)
    box = BubbleBox(20, 15, 49, 36, 0.9, mask, source_role="text_segmenter",
                    source_model="kiuyha-tuned-1023.onnx", semantic_type="free_text",
                    safe_to_inpaint=False)
    messages, remove = _capture_warnings()
    try:
        page_mask = build_mask((60, 80), [box])
    finally:
        remove()
    assert page_mask[15:36, 20:49].sum() == 0, "the mask is dropped with the box"
    assert any("its segmentation mask is dropped with it" in text for text in messages)


def test_mask_repair_without_a_crop_image_leaves_the_mask_standing():
    from app.detector.mask_builder import _repair_mask_from_ink

    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255
    messages, remove = _capture_warnings()
    try:
        repaired = _repair_mask_from_ink(mask, None, [(0, 0, 20, 20)])
    finally:
        remove()
    assert np.array_equal(repaired, mask)
    assert any("no crop image" in text for text in messages)


def test_a_corrupt_page_artifact_journal_is_kept_and_skipped(tmp_path):
    import json

    from app.manifest_utils import recover_page_artifact_transactions

    journal = tmp_path / ".page-0.artifact-txn.json"
    journal.write_text("{not json", encoding="utf-8")
    messages, remove = _capture_warnings()
    try:
        recovered = recover_page_artifact_transactions(tmp_path)
    finally:
        remove()
    assert recovered == 0
    assert journal.is_file(), "the corrupt journal is kept, not deleted"
    assert any("corrupt" in text.lower() or "invalid" in text.lower() for text in messages)
