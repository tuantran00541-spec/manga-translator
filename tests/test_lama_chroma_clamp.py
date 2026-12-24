import numpy as np

from app.inpaint.lama_session import _clamp_grayscale_hole_chroma


def test_grayscale_hole_chroma_is_clamped():
    canvas = np.full((64, 64, 3), 220, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    painted = np.full((64, 64, 3), 220, dtype=np.uint8)
    # Simulate LaMa model.34 weakly-coupled RGB leak (max-min = 8) inside hole
    painted[20:40, 20:40] = np.array([224, 218, 216], dtype=np.uint8)

    out = _clamp_grayscale_hole_chroma(canvas, mask, painted)
    hole = mask > 127
    spread = out[hole].max(axis=1) - out[hole].min(axis=1)
    assert int(spread.max()) == 0
    assert out[25, 25, 0] == out[25, 25, 1] == out[25, 25, 2] == 219


def test_color_crop_is_untouched():
    canvas = np.full((64, 64, 3), (40, 120, 200), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    painted = canvas.copy()
    painted[20:40, 20:40] = np.array([205, 120, 45], dtype=np.uint8)

    out = _clamp_grayscale_hole_chroma(canvas, mask, painted)
    assert np.array_equal(out, painted)
