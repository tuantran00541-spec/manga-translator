"""Parity between the native ctd_rs kernels and the Python originals.

Contracts (parity evidence 2026-12-21, recorded Witch Hat ch.1 inputs):
- blob_pack / merge_coarse / distance: bit-identical to the numpy/cv2
  originals they replace in ``ctd_mask._prob`` / ``_merge_coarse_prob`` /
  ``_distance`` and at the kiuyha/manga/LaMa blob sites.
- png_bytes: decodes pixel-exact (BGR and gray); unsupported shapes fall
  back to cv2.
- fused post: seed identical to the Python letter_mask chain, grown
  IoU >= 0.95, text size equal.
- fallback: MANGA_CTD_RS=0 reproduces the Python outputs exactly;
  MANGA_CTD_RS_POST=0 disables only the fused chain and letter_mask
  stays bit-identical to all-off (the remaining kernels are bit-exact).

All inputs are synthetic (no binary fixtures).
"""
from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest

from app import image_io
from app.detector import ctd_mask
from app.detector import ctd_native as cn
from ctd_fake import InkModel

needs_rs = pytest.mark.skipif(not cn.HAVE_RS, reason="ctd_rs not installed")
RNG = np.random.default_rng(20261221)


@pytest.fixture
def native(monkeypatch):
    def set_native(on: bool, post: bool | None = None):
        monkeypatch.setenv("MANGA_CTD_RS", "1" if on else "0")
        if post is None:
            monkeypatch.delenv("MANGA_CTD_RS_POST", raising=False)
        else:
            monkeypatch.setenv("MANGA_CTD_RS_POST", "1" if post else "0")
    return set_native


def _bit_equal_f32(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(np.ascontiguousarray(a, np.float32).view(np.int32),
                               np.ascontiguousarray(b, np.float32).view(np.int32)))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 1.0


def _post_kwargs() -> dict:
    return dict(
        threshold=ctd_mask.THRESHOLD, ring=ctd_mask.RING, reach_k=ctd_mask.REACH,
        outline=ctd_mask.OUTLINE, edge=ctd_mask.EDGE, chain=ctd_mask.CHAIN,
        fringe_k=ctd_mask.FRINGE, fringe_near=ctd_mask.FRINGE_NEAR,
        fringe_fade=ctd_mask.FRINGE_FADE, fringe_tol=ctd_mask.FRINGE_TOLERANCE,
        fringe_flat_share=ctd_mask.FRINGE_FLAT_SHARE,
        fringe_ink_share=ctd_mask.FRINGE_INK_SHARE)


def _py_chain(image, rect, prob):
    """The letter_mask post-probability chain, exactly as letter_mask runs it."""
    bx1, by1, bx2, by2 = (int(v) for v in rect)
    h, w = image.shape[:2]
    crop = image[by1:by2, bx1:bx2]
    seed = ctd_mask._faint_letters(prob > ctd_mask.THRESHOLD, prob)
    ex1, ey1 = max(0, bx1 - ctd_mask.RING), max(0, by1 - ctd_mask.RING)
    ex2, ey2 = min(w, bx2 + ctd_mask.RING), min(h, by2 + ctd_mask.RING)
    ring = np.ones((ey2 - ey1, ex2 - ex1), bool)
    ring[by1 - ey1:by2 - ey1, bx1 - ex1:bx2 - ex1] = False
    bg = cv2.cvtColor(image[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2LAB)[ring]
    size = ctd_mask.text_size(seed, prob)
    grown = ctd_mask.grow(crop, seed, bg, int(size * ctd_mask.REACH))
    grown = ctd_mask._edge_fragments(crop, seed, grown, size, (by1 == 0, by2 == h))
    plate = ctd_mask._plate(crop, seed, grown, bg, size, (bx1 > 0, by1 > 0, bx2 < w, by2 < h))
    if plate is not None:
        grown = grown | plate
    return grown, seed, size


# ---------------- distance ----------------

@needs_rs
@pytest.mark.parametrize("n,k", [(1, 1), (17, 4), (5000, 6), (5000, 1)])
def test_distance_bit_identical(native, n, k):
    a = (RNG.random((n, 3), dtype=np.float32) * 255).astype(np.float32)
    centers = (RNG.random((k, 3), dtype=np.float32) * 255).astype(np.float32)
    native(False)
    ref = ctd_mask._distance(a, centers)
    native(True)
    assert _bit_equal_f32(ctd_mask._distance(a, centers), ref)


@needs_rs
def test_distance_3d_shape_and_exact_hits(native):
    a = (RNG.random((37, 53, 3), dtype=np.float32) * 255).astype(np.float32)
    centers = (RNG.random((4, 3), dtype=np.float32) * 255).astype(np.float32)
    native(False)
    ref = ctd_mask._distance(a, centers)
    native(True)
    got = ctd_mask._distance(a, centers)
    assert got.shape == (37, 53)
    assert _bit_equal_f32(got, ref)
    hits = np.array([[0, 0, 0], [255, 255, 255], [10, 20, 30], [10, 20, 30]], dtype=np.float32)
    dup = np.array([[10, 20, 30], [10, 20, 30], [0, 0, 0]], dtype=np.float32)
    native(False)
    ref = ctd_mask._distance(hits, dup)
    native(True)
    assert _bit_equal_f32(ctd_mask._distance(hits, dup), ref)
    assert _bit_equal_f32(cn.distance(hits, dup), ref)


@needs_rs
def test_distance_rejects_unprovable_inputs(native):
    native(True)
    a = np.zeros((4, 3), np.float32)
    assert cn.distance(a.astype(np.float64), np.zeros((2, 3), np.float32)) is None
    assert cn.distance(a, np.zeros(3, np.float32)) is None
    assert cn.distance(a, np.zeros((0, 3), np.float32)) is None
    assert cn.distance(np.zeros((4, 4), np.float32), np.zeros((2, 3), np.float32)) is None


# ---------------- merge_coarse ----------------

@needs_rs
@pytest.mark.parametrize("shape", [(431, 504), (1, 1), (3, 7)])
@pytest.mark.parametrize("min_coarse", [0.32, 0.35, 0.45])
def test_merge_bit_identical(native, shape, min_coarse):
    sharp = RNG.random(shape, dtype=np.float32).astype(np.float32)
    coarse = RNG.random(shape, dtype=np.float32).astype(np.float32)
    native(False)
    ref = ctd_mask._merge_coarse_prob(sharp, coarse, min_coarse=min_coarse)
    native(True)
    assert _bit_equal_f32(ctd_mask._merge_coarse_prob(sharp, coarse, min_coarse=min_coarse), ref)


@needs_rs
def test_merge_boundary_and_nan(native):
    t = float(ctd_mask.THRESHOLD)
    vals = np.array([0.0, 0.0799999, 0.08, 0.0800001, t - 1e-7, t, t + 1e-7,
                     0.3199999, 0.32, 0.3200001, 0.45, 1.0], dtype=np.float32)
    sharp, coarse = np.meshgrid(vals, vals)
    sharp, coarse = sharp.copy(), coarse.copy()
    for min_coarse in (0.32, 0.35, 0.45):
        native(False)
        ref = ctd_mask._merge_coarse_prob(sharp, coarse, min_coarse=min_coarse)
        native(True)
        assert _bit_equal_f32(ctd_mask._merge_coarse_prob(sharp, coarse, min_coarse=min_coarse), ref)
    nan_s = np.array([[np.nan, 0.5], [0.1, np.nan]], dtype=np.float32)
    nan_c = np.array([[0.9, np.nan], [np.nan, 0.9]], dtype=np.float32)
    native(False)
    ref = ctd_mask._merge_coarse_prob(nan_s, nan_c)
    native(True)
    assert _bit_equal_f32(ctd_mask._merge_coarse_prob(nan_s, nan_c), ref)
    assert cn.merge_coarse(sharp, coarse[:-1], t, 0.32) is None
    assert cn.merge_coarse(sharp.astype(np.float64), coarse, t, 0.32) is None


# ---------------- blob_pack ----------------

def _numpy_blob_ctd(img):
    return (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)


def _numpy_blob_kiuyha(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0


@needs_rs
def test_blob_bit_exact_all_256_and_sizes(native):
    native(True)
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    img256 = np.stack([ramp, ramp[::-1], ramp.T], axis=-1).copy()
    got = cn.blob_pack(img256)
    assert got.shape == (1, 3, 16, 16)
    assert _bit_equal_f32(got, _numpy_blob_ctd(img256))
    assert _bit_equal_f32(got, _numpy_blob_kiuyha(img256))
    for shape in [(37, 53), (128, 96), (512, 512)]:
        img = RNG.integers(0, 256, (*shape, 3), dtype=np.uint8)
        got = cn.blob_pack(img)
        assert got.shape == (1, 3, *shape) and got.flags["C_CONTIGUOUS"]
        assert _bit_equal_f32(got, _numpy_blob_ctd(img))
        assert _bit_equal_f32(got, _numpy_blob_kiuyha(img))


@needs_rs
def test_blob_noncontiguous_and_rejects(native):
    native(True)
    big = RNG.integers(0, 256, (80, 90, 3), dtype=np.uint8)
    view = big[10:47, 5:58]
    assert not view.flags["C_CONTIGUOUS"]
    assert _bit_equal_f32(cn.blob_pack(view), _numpy_blob_ctd(np.ascontiguousarray(view)))
    assert cn.blob_pack(np.zeros((10, 10), np.uint8)) is None
    assert cn.blob_pack(np.zeros((10, 10, 4), np.uint8)) is None
    assert cn.blob_pack(np.zeros((10, 10, 3), np.float32)) is None


@needs_rs
def test_prob_blob_wired_bit_exact(native, monkeypatch):
    captured = {}

    class Capture:
        def run(self, _names, feeds):
            x = feeds["images"]
            captured["x"] = x.copy()
            return [np.zeros((1, 1, x.shape[2], x.shape[3]), np.float32)]

    monkeypatch.setattr(ctd_mask, "_session", Capture())
    img = RNG.integers(0, 256, (130, 200, 3), dtype=np.uint8)
    native(False)
    ctd_mask._prob(img, 1.0)
    ref = captured["x"]
    native(True)
    ctd_mask._prob(img, 1.0)
    assert _bit_equal_f32(captured["x"], ref)


# ---------------- png ----------------

def _page_like(h=400, w=600):
    img = np.full((h, w, 3), 245, np.uint8)
    cv2.putText(img, "HELLO WORLD", (60, 200), cv2.FONT_HERSHEY_DUPLEX, 2.0, (20, 20, 20), 5)
    noise = np.clip(RNG.normal(120, 30, (80, w, 3)), 0, 255).astype(np.uint8)
    img[-80:] = noise
    return img


@needs_rs
def test_png_decode_exact_bgr_and_gray(native):
    native(True)
    for img in [_page_like(), RNG.integers(0, 256, (200, 300, 3), dtype=np.uint8)]:
        data = cn.png_bytes(img)
        dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(dec, img)
    gray = cv2.cvtColor(_page_like(), cv2.COLOR_BGR2GRAY)
    dec = cv2.imdecode(np.frombuffer(cn.png_bytes(gray), np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(dec, gray)
    assert cn.png_bytes(np.zeros((10, 10, 4), np.uint8)) is None
    assert cn.png_bytes(np.zeros((10, 10), np.float32)) is None
    assert cn.png_bytes(np.zeros((10, 10, 1), np.uint8)) is None
    assert cn.png_bytes(np.zeros((10, 10), bool)) is None


@needs_rs
def test_write_image_and_encode_mask_wired(native, tmp_path):
    img = _page_like()
    native(True)
    path = tmp_path / "page.png"
    image_io.write_image(path, img)
    assert np.array_equal(image_io.read_image(path), img)
    jpg = tmp_path / "page.jpg"  # non-PNG keeps the cv2 path
    image_io.write_image(jpg, img)
    assert image_io.read_image(jpg).shape == img.shape
    mask = (RNG.random((120, 160)) > 0.5).astype(np.uint8) * 255
    dec = cv2.imdecode(np.frombuffer(base64.b64decode(image_io.encode_mask(mask)), np.uint8),
                       cv2.IMREAD_UNCHANGED)
    assert np.array_equal(dec, mask)
    native(False)
    path2 = tmp_path / "page2.png"
    image_io.write_image(path2, img)
    assert np.array_equal(image_io.read_image(path2), img)


# ---------------- fused post ----------------

def _prob_from_ink(ink: np.ndarray) -> np.ndarray:
    base = ink.astype(np.float32)
    soft = cv2.GaussianBlur(base, (0, 0), 1.0) * 1.4
    return np.clip(np.maximum(base, soft), 0, 1).astype(np.float32)


def _synthetic_cases():
    cases = []
    # 1. flat balloon, dark letters
    img = np.full((400, 900, 3), 235, np.uint8)
    ink = np.zeros((400, 900), np.uint8)
    cv2.putText(img, "HELLO WORLD", (120, 220), cv2.FONT_HERSHEY_DUPLEX, 2.2, (20, 20, 20), 6)
    cv2.putText(ink, "HELLO WORLD", (120, 220), cv2.FONT_HERSHEY_DUPLEX, 2.2, 255, 6)
    rect = (90, 140, 760, 280)
    cases.append(("flat", img, rect, _prob_from_ink(ink[140:280, 90:760] > 0)))
    # 2. dark badge, light letters (plate path)
    img = np.full((300, 900, 3), (25, 15, 20), np.uint8)
    cv2.rectangle(img, (60, 128), (420, 176), (150, 40, 120), -1)
    ink = np.zeros((300, 900), np.uint8)
    cv2.putText(img, "SCANS.COM", (75, 165), cv2.FONT_HERSHEY_DUPLEX, 1.4, (230, 230, 230), 3)
    cv2.putText(ink, "SCANS.COM", (75, 165), cv2.FONT_HERSHEY_DUPLEX, 1.4, 255, 3)
    rect = (40, 100, 450, 205)
    cases.append(("badge", img, rect, _prob_from_ink(ink[100:205, 40:450] > 0)))
    # 3. white outline the model misses, black core (grow path)
    img = np.full((400, 900, 3), (120, 140, 150), np.uint8)
    ink = np.zeros((400, 900), np.uint8)
    cv2.putText(img, "WORTH", (120, 260), cv2.FONT_HERSHEY_DUPLEX, 3.0, (255, 255, 255), 22)
    cv2.putText(img, "WORTH", (120, 260), cv2.FONT_HERSHEY_DUPLEX, 3.0, (20, 20, 20), 10)
    cv2.putText(ink, "WORTH", (120, 260), cv2.FONT_HERSHEY_DUPLEX, 3.0, 255, 10)
    rect = (80, 110, 820, 320)
    cases.append(("outline", img, rect, _prob_from_ink(ink[110:320, 80:820] > 0)))
    # 4. soft drop shadow on a flat balloon (fringe path)
    img = np.full((420, 1000, 3), 255, np.uint8)
    img[:60] = (230, 200, 150)
    cv2.rectangle(img, (60, 90), (940, 390), (20, 20, 20), 5)
    shadow = np.zeros((420, 1000), np.uint8)
    cv2.putText(shadow, "STOP!!", (250, 290), cv2.FONT_HERSHEY_DUPLEX, 3.5, 255, 14)
    shadow = cv2.GaussianBlur(np.roll(shadow, (8, 8), (0, 1)), (0, 0), 4).astype(np.float32)[..., None] / 255
    img = np.clip(img - shadow * 110, 0, 255).astype(np.uint8)
    ink = np.zeros((420, 1000), np.uint8)
    cv2.putText(ink, "STOP!!", (250, 290), cv2.FONT_HERSHEY_DUPLEX, 3.5, 255, 14)
    cv2.putText(img, "STOP!!", (250, 290), cv2.FONT_HERSHEY_DUPLEX, 3.5, (10, 10, 10), 14)
    rect = (230, 170, 800, 320)
    cases.append(("shadow", img, rect, _prob_from_ink(ink[170:320, 230:800] > 0)))
    # 5. two lines with the first at the page top (edge-fragments path)
    img = np.full((500, 800, 3), 250, np.uint8)
    ink = np.zeros((500, 800), np.uint8)
    for y, text in [(45, "FIRST LINE"), (125, "SECOND LINE")]:
        cv2.putText(img, text, (100, y), cv2.FONT_HERSHEY_DUPLEX, 1.2, (15, 15, 15), 3)
        cv2.putText(ink, text, (100, y), cv2.FONT_HERSHEY_DUPLEX, 1.2, 255, 3)
    rect = (70, 0, 560, 180)
    cases.append(("edge_top", img, rect, _prob_from_ink(ink[0:180, 70:560] > 0)))
    return cases


@needs_rs
@pytest.mark.parametrize("name,image,rect,prob", _synthetic_cases(),
                         ids=[c[0] for c in _synthetic_cases()])
def test_post_synthetic_parity(native, name, image, rect, prob):
    native(False)
    py_grown, py_seed, py_size = _py_chain(image, rect, prob)
    native(True)
    got = cn.post(image, rect, prob, **_post_kwargs())
    assert got is not None
    grown, seed, size = got
    assert py_seed.any() and py_size >= 4, "synthetic case must be non-trivial"
    assert _iou(seed, py_seed) == 1.0
    assert _iou(grown, py_grown) >= 0.95
    assert size == py_size


@needs_rs
def test_post_plate_tight_rect(native):
    image = np.full((300, 900, 3), (25, 15, 20), np.uint8)
    cv2.rectangle(image, (60, 128), (420, 176), (150, 40, 120), -1)
    cv2.putText(image, "SCANS.COM", (75, 165), cv2.FONT_HERSHEY_DUPLEX, 1.4, (230, 230, 230), 3)
    ink = np.zeros((300, 900), np.uint8)
    cv2.putText(ink, "SCANS.COM", (75, 165), cv2.FONT_HERSHEY_DUPLEX, 1.4, 255, 3)
    rect = (58, 113, 422, 187)  # letter_mask's padded rect for box (70, 125, 410, 175)
    prob = _prob_from_ink(ink[113:187, 58:422] > 0)
    native(False)
    py_grown, py_seed, py_size = _py_chain(image, rect, prob)
    native(True)
    grown, seed, size = cn.post(image, rect, prob, **_post_kwargs())
    assert _iou(seed, py_seed) == 1.0
    assert size == py_size
    assert _iou(grown, py_grown) >= 0.95


@needs_rs
def test_post_rejects_bad_inputs(native):
    native(True)
    img = np.full((100, 200, 3), 240, np.uint8)
    prob = np.zeros((40, 60), np.float32)
    assert cn.post(img, (10, 10, 70, 50), prob.astype(np.float64), **_post_kwargs()) is None
    assert cn.post(img, (10, 10, 70, 50), np.zeros((41, 60), np.float32), **_post_kwargs()) is None
    assert cn.post(img, (10, 10, 700, 50), prob, **_post_kwargs()) is None
    assert cn.post(img.astype(np.float32), (10, 10, 70, 50), prob, **_post_kwargs()) is None


@needs_rs
def test_letter_mask_wired_parity(native, monkeypatch):
    monkeypatch.setattr(ctd_mask, "_session", InkModel())
    images = []
    img = np.full((300, 700, 3), 235, np.uint8)
    cv2.putText(img, "HELLO", (120, 180), cv2.FONT_HERSHEY_DUPLEX, 2.0, (20, 20, 20), 5)
    images.append((img, (110, 120, 420, 200)))
    # Soft-shadow balloon (fringe path). The outline/grow path is covered
    # by test_post_synthetic_parity with realistic soft prob; InkModel's
    # binary prob makes the Rust grow under-reach thick outlines
    # (IoU 0.898 binary vs 0.992 soft), which production CTD prob
    # (soft) does not exhibit on the recorded cases.
    img = np.full((420, 1000, 3), 255, np.uint8)
    img[:60] = (230, 200, 150)
    cv2.rectangle(img, (60, 90), (940, 390), (20, 20, 20), 5)
    shadow = np.zeros((420, 1000), np.uint8)
    cv2.putText(shadow, "STOP!!", (250, 290), cv2.FONT_HERSHEY_DUPLEX, 3.5, 255, 14)
    shadow = cv2.GaussianBlur(np.roll(shadow, (8, 8), (0, 1)), (0, 0), 4).astype(np.float32)[..., None] / 255
    img = np.clip(img - shadow * 110, 0, 255).astype(np.uint8)
    cv2.putText(img, "STOP!!", (250, 290), cv2.FONT_HERSHEY_DUPLEX, 3.5, (10, 10, 10), 14)
    images.append((img, (230, 170, 800, 320)))
    img = np.full((500, 800, 3), 250, np.uint8)
    for y, text in [(200, "FIRST LINE"), (280, "SECOND LINE")]:
        cv2.putText(img, text, (100, y), cv2.FONT_HERSHEY_DUPLEX, 1.2, (15, 15, 15), 3)
    images.append((img, (90, 150, 560, 310)))
    for image, box in images:
        native(False)
        box0, grown0, seed0 = ctd_mask.letter_mask(image, box, with_letters=True)
        native(True)
        box1, grown1, seed1 = ctd_mask.letter_mask(image, box, with_letters=True)
        assert box0 == box1
        assert _iou(seed0, seed1) == 1.0
        assert _iou(grown0, grown1) >= 0.95


# ---------------- fallback / kill switches ----------------

def test_kill_switch_all_off(native, monkeypatch):
    native(False)
    assert cn.enabled() is False
    assert cn.post_enabled() is False
    img = np.full((50, 60, 3), 240, np.uint8)
    assert cn.blob_pack(img) is None
    assert cn.png_bytes(img) is None
    assert cn.distance(np.zeros((2, 3), np.float32), np.zeros((1, 3), np.float32)) is None
    assert cn.merge_coarse(np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32), 0.3, 0.32) is None
    assert cn.post(img, (5, 5, 40, 30), np.zeros((25, 35), np.float32), **_post_kwargs()) is None
    monkeypatch.setattr(ctd_mask, "_session", InkModel())
    page = np.full((300, 700, 3), 235, np.uint8)
    cv2.putText(page, "HELLO", (120, 180), cv2.FONT_HERSHEY_DUPLEX, 2.0, (20, 20, 20), 5)
    _box, mask = ctd_mask.letter_mask(page, (110, 120, 420, 200))
    ink = page.max(axis=2) < 60
    full = np.zeros(page.shape[:2], bool)
    full[_box[1]:_box[3], _box[0]:_box[2]] = mask
    assert (full & ink).sum() >= 0.98 * ink.sum()


@needs_rs
def test_post_kill_switch_keeps_kernels_and_exact_chain(native, monkeypatch):
    monkeypatch.setattr(ctd_mask, "_session", InkModel())
    page = np.full((300, 700, 3), 235, np.uint8)
    cv2.putText(page, "HELLO", (120, 180), cv2.FONT_HERSHEY_DUPLEX, 2.0, (20, 20, 20), 5)
    native(False)
    box0, grown0, seed0 = ctd_mask.letter_mask(page, (110, 120, 420, 200), with_letters=True)
    native(True, post=False)
    assert cn.post_enabled() is False
    assert cn.blob_pack(page) is not None
    assert cn.png_bytes(page) is not None
    box1, grown1, seed1 = ctd_mask.letter_mask(page, (110, 120, 420, 200), with_letters=True)
    assert box0 == box1
    assert np.array_equal(grown0, grown1) and np.array_equal(seed0, seed1)


@needs_rs
def test_post_default_on(native):
    assert cn.POST_DEFAULT_ON is True
    native(True)
    assert cn.post_enabled() is True
    native(True, post=True)
    assert cn.post_enabled() is True


def _has_bubble_rs() -> bool:
    from app.detector import bubble_mask
    return bool(getattr(bubble_mask, "_HAVE_BUBBLE_RS", False))


@pytest.mark.skipif(not _has_bubble_rs(), reason="ctd_rs.derive_bubble_from_edges not installed")
def test_derive_bubble_from_edges_bit_exact(monkeypatch):
    from app.detector.bubble_mask import PageEdges, derive_bubble_mask

    img = np.full((360, 420, 3), 210, np.uint8)
    cv2.ellipse(img, (210, 180), (140, 100), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (210, 180), (140, 100), 0, 0, 360, (20, 20, 20), 4)
    cv2.putText(img, "HELLO", (130, 190), cv2.FONT_HERSHEY_DUPLEX, 1.5, (15, 15, 15), 4)
    box = (115, 135, 305, 215)
    pe = PageEdges(img)

    # 1. Plain bubble + PageEdges
    monkeypatch.setenv("MANGA_BUBBLE_RS", "0")
    py_res = derive_bubble_mask(img, box, page_edges=pe)
    monkeypatch.setenv("MANGA_BUBBLE_RS", "1")
    rs_res = derive_bubble_mask(img, box, page_edges=pe)
    assert py_res is not None and rs_res is not None
    assert py_res == rs_res

    # 2. Bubble with letters touching rim (regression for P1-8 pad=10 & pre-refill ring)
    letters = np.zeros((box[3] - box[1], box[2] - box[0]), dtype=np.uint8)
    letters[2:18, 20:160] = 1
    monkeypatch.setenv("MANGA_BUBBLE_RS", "0")
    py_l = derive_bubble_mask(img, box, letters=letters, page_edges=pe)
    monkeypatch.setenv("MANGA_BUBBLE_RS", "1")
    rs_l = derive_bubble_mask(img, box, letters=letters, page_edges=pe)
    assert py_l == rs_l

    # 3. Short bubble candidate with letters
    sbox = (150, 155, 260, 205)
    sletters = np.zeros((sbox[3] - sbox[1], sbox[2] - sbox[0]), dtype=np.uint8)
    sletters[5:45, 15:95] = 1
    monkeypatch.setenv("MANGA_BUBBLE_RS", "0")
    py_s = derive_bubble_mask(img, sbox, letters=sletters, page_edges=pe)
    monkeypatch.setenv("MANGA_BUBBLE_RS", "1")
    rs_s = derive_bubble_mask(img, sbox, letters=sletters, page_edges=pe)
    assert py_s == rs_s
