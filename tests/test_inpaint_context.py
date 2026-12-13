import numpy as np
import pytest

from app.detector.boxes import BubbleBox
from app.inpaint.lama_inpainter import Inpainter


def _box(x1, y1, x2, y2):
    return BubbleBox(x1, y1, x2, y2, 0.9, np.full((y2 - y1, x2 - x1), 255, np.uint8), safe_to_inpaint=True)


def test_text_not_erased_yet_is_hidden_from_lama():
    image = np.random.default_rng(3).integers(0, 255, (1000, 1000, 3), dtype=np.uint8)
    inpainter = Inpainter()
    inpainter._ensure_session = lambda: None
    inpainter.dynamic_lama = True
    seen = []
    inpainter._lama_fill_single = lambda crop, mask: (seen.append(mask.copy()), crop)[1]
    inpainter.inpaint(image, [_box(100, 100, 400, 300), _box(100, 340, 400, 380)])
    first, second = seen
    assert first[290, 200] == 255, "the second text is a hole while the first is inpainted"
    assert second[2, 200] == 0, "the first text, already erased, is context again"


def test_tiles_holding_only_hidden_text_are_not_painted():
    inpainter = Inpainter()
    inpainter.dynamic_lama = True
    runs = []
    inpainter._lama_fill_single = lambda crop, mask: (runs.append(1), crop)[1]
    crop = np.zeros((600, 3000, 3), np.uint8)
    hole, own = np.zeros((600, 3000), np.uint8), np.zeros((600, 3000), np.uint8)
    own[100:200, 100:300] = 255
    hole[100:200, 2600:2800] = 255
    inpainter._lama_fill_tiled(crop, np.maximum(hole, own), own=own)
    assert len(runs) == 1


def test_lama_never_sees_the_pixels_under_the_hole(monkeypatch):
    inpainter = Inpainter()
    inpainter._ensure_session = lambda: None
    inpainter.dynamic_lama = True
    inpainter.image_input, inpainter.mask_input, inpainter.output_name = "image", "mask", "output"
    fed = {}

    class Session:
        def run(self, _names, feed):
            fed.update(feed)
            raise StopIteration

    inpainter.session = Session()
    canvas = np.full((16, 16, 3), 250, np.uint8)
    mask = np.zeros((16, 16), np.uint8)
    mask[4:12, 4:12] = 255
    # X3 default (ablation 2026-12-13): masked-input zeroing measured dead on the
    # dynamic path, so the canvas reaches the model untouched.
    with pytest.raises(StopIteration):
        inpainter._run_lama(canvas, mask)
    assert fed["image"][0, :, 4:12, 4:12].min() > 0.9
    # Rollback gate restores the never-sees-the-hole guarantee.
    monkeypatch.setattr("app.inpaint.lama_inpainter.LAMA_ZERO_MASKED_INPUT", True)
    with pytest.raises(StopIteration):
        inpainter._run_lama(canvas, mask)
    assert fed["image"][0, :, 4:12, 4:12].max() == 0 and fed["image"][0, :, 0, 0].min() > 0.9


def test_lama_context_dilation_does_not_expand_write_authority():
    image = np.random.default_rng(8).integers(40, 220, (120, 140, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[42:78, 52:88] = 255
    seen = []
    inpainter = Inpainter()
    inpainter.dynamic_lama = True
    inpainter._ensure_session = lambda: None
    inpainter._lama_fill_single = lambda crop, model_mask: (
        seen.append(model_mask.copy()), np.zeros_like(crop)
    )[1]
    inpainter._begin_metrics()

    result = inpainter._lama_fill(
        image.copy(), image.copy(), mask, (0, 0, image.shape[1], image.shape[0])
    )

    assert np.count_nonzero(seen[0]) > np.count_nonzero(mask)
    assert np.array_equal(result[mask == 0], image[mask == 0])
    assert not np.array_equal(result[mask > 0], image[mask > 0])


def test_protected_pixels_survive_lama_context_dilation():
    image = np.random.default_rng(9).integers(40, 220, (120, 140, 3), dtype=np.uint8)
    box = _box(28, 30, 100, 92)
    protected = {"x1": 75, "y1": 30, "x2": 100, "y2": 92}
    inpainter = Inpainter()
    inpainter.dynamic_lama = True
    inpainter._ensure_session = lambda: None
    inpainter._smart_fill_color = lambda *_args: None
    inpainter._ring_fill_color = lambda *_args: None
    inpainter._lama_fill_single = lambda crop, _mask: np.zeros_like(crop)

    result = inpainter.inpaint(image, [box], protected_regions=[protected])

    assert np.array_equal(result[30:92, 75:100], image[30:92, 75:100])
