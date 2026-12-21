"""Parity + behavior pins for the 2026-12-21 speed-scan fixes.

Equivalence tests compare the optimized implementations against inline
reference copies of the original algorithms on randomized inputs; they
must pass on both base and patched trees (they pin parity). Manifest
format tests pin the new compact-write behavior and fail on base.
"""
from __future__ import annotations

import copy
import json
import random

import numpy as np
import pytest

import app.config as cfg
import app.manifest_utils as manifests
from app.detector import boxes as boxes_mod
from app.detector import bubble_mask as bm
from app.render import harvest_font as hf
from app.render import zero_font as zf


# ---------------------------------------------------------------------------
# urlify_manifest: targeted copies instead of deepcopy
# ---------------------------------------------------------------------------

def _sample_manifest() -> dict:
    return {
        "chapter_id": "a1b2c3d7",
        "pages": [
            {
                "original": "data/raw/a1b2c3d7/0.jpg",
                "clean": "data/processed/a1b2c3d7/clean_0.png",
                "boxes": [
                    {"x1": 1, "y1": 2, "x2": 3, "y2": 4,
                     "mask": [[1, 2]], "letters_mask": [[3]], "text": "hi"},
                    {"x1": 5, "y1": 6, "x2": 7, "y2": 8, "text": "yo"},
                ],
                "bubble_mask": {"rows": [[[0, 10]]]},
            },
            {"original": "data/raw/a1b2c3d7/1.jpg", "boxes": []},
        ],
    }


def test_urlify_output_matches_deepcopy_reference():
    manifest = _sample_manifest()
    result = manifests.urlify_manifest(manifest)
    assert result["pages"][0]["original"] == "/api/image/a1b2c3d7/0/original"
    assert result["pages"][0]["clean"] == "/api/image/a1b2c3d7/0/clean"
    assert "mask" not in result["pages"][0]["boxes"][0]
    assert "letters_mask" not in result["pages"][0]["boxes"][0]
    assert result["pages"][0]["boxes"][0]["text"] == "hi"
    assert result["pages"][1]["original"] == "/api/image/a1b2c3d7/1/original"
    assert "clean" not in result["pages"][1]


def test_urlify_does_not_mutate_input_and_isolates_top_level():
    manifest = _sample_manifest()
    before = copy.deepcopy(manifest)
    result = manifests.urlify_manifest(manifest)
    assert manifest == before
    result["extra"] = True
    result["pages"][0]["original"] = "changed"
    assert "extra" not in manifest
    assert manifest["pages"][0]["original"] == "data/raw/a1b2c3d7/0.jpg"


def test_urlify_tolerates_missing_and_none_boxes():
    manifest = {"chapter_id": "a1b2c3d7",
                "pages": [{"original": "x"}, {"original": "y", "boxes": None}]}
    result = manifests.urlify_manifest(manifest)
    assert result["pages"][0]["original"] == "/api/image/a1b2c3d7/0/original"
    assert result["pages"][1]["boxes"] is None


# ---------------------------------------------------------------------------
# Manifest write: compact dump, backup rotation, .bak recovery
# ---------------------------------------------------------------------------

@pytest.fixture()
def manifest_env(tmp_path, monkeypatch):
    proc = tmp_path / "processed"
    proc.mkdir()
    monkeypatch.setattr(cfg, "PROCESSED_DIR", proc)
    monkeypatch.setattr(manifests, "PROCESSED_DIR", proc)
    cache = getattr(manifests, "_LAST_WRITTEN_MANIFEST", None)
    if cache is not None:
        cache.clear()
    return proc


def _big_manifest(marker: str) -> dict:
    pages = []
    for i in range(6):
        pages.append({
            "original": f"data/raw/a1b2c3d7/{i}.jpg",
            "boxes": [{
                "x1": 10, "y1": 10, "x2": 110, "y2": 60, "text": marker,
                "bubble_mask": {"kind": "bubble", "bbox": [10, 10, 110, 60],
                                "rows": [[[10, 110]] for _ in range(40)]},
            }],
        })
    return {"chapter_id": "a1b2c3d7", "pages": pages}


def test_manifest_write_is_compact_and_round_trips(manifest_env):
    manifests.save_manifest_raw("a1b2c3d7", _big_manifest("v1"))
    raw = (manifest_env / "a1b2c3d7" / "manifest.json").read_bytes()
    parsed = json.loads(raw)
    assert parsed["pages"][0]["boxes"][0]["text"] == "v1"
    # Compact separators: no indent newlines, far smaller than indent=2.
    assert b"\n  " not in raw
    indented = json.dumps(parsed, ensure_ascii=False, indent=2).encode()
    assert len(raw) < len(indented) // 2


def test_manifest_backup_rotation_and_recovery(manifest_env):
    manifests.save_manifest_raw("a1b2c3d7", _big_manifest("v1"))
    manifests.save_manifest_raw("a1b2c3d7", _big_manifest("v2"))
    chapter_dir = manifest_env / "a1b2c3d7"
    backup = json.loads((chapter_dir / "manifest.json.bak").read_bytes())
    assert backup["pages"][0]["boxes"][0]["text"] == "v1"
    (chapter_dir / "manifest.json").unlink()
    recovered = manifests.load_manifest_raw("a1b2c3d7")
    assert recovered["pages"][0]["boxes"][0]["text"] == "v1"


def test_manifest_save_after_external_corruption(manifest_env):
    manifests.save_manifest_raw("a1b2c3d7", _big_manifest("v1"))
    final = manifest_env / "a1b2c3d7" / "manifest.json"
    final.write_bytes(b"{not json")
    manifests.save_manifest_raw("a1b2c3d7", _big_manifest("v2"))
    parsed = json.loads(final.read_bytes())
    assert parsed["pages"][0]["boxes"][0]["text"] == "v2"


# ---------------------------------------------------------------------------
# _flood_seed equivalence
# ---------------------------------------------------------------------------

def _flood_seed_reference(mask, seed):
    h, w = mask.shape[:2]
    sx, sy = seed
    if 0 <= sx < w and 0 <= sy < h and mask[sy, sx] == 0:
        return sx, sy
    for radius in (1, 2, 3, 5, 8, 12):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                x, y = sx + dx, sy + dy
                if 0 <= x < w and 0 <= y < h and mask[y, x] == 0:
                    return x, y
    return None


def test_flood_seed_matches_reference_on_random_masks():
    rng = np.random.default_rng(20261221)
    for _ in range(300):
        h, w = rng.integers(5, 60, size=2)
        density = rng.uniform(0.0, 0.95)
        mask = (rng.random((h, w)) < density).astype(np.uint8) * 255
        seed = (int(rng.integers(-5, w + 5)), int(rng.integers(-5, h + 5)))
        assert bm._flood_seed(mask, seed) == _flood_seed_reference(mask, seed)


# ---------------------------------------------------------------------------
# _skeleton_graph equivalence
# ---------------------------------------------------------------------------

def _skeleton_graph_reference(skel):
    pts_arr = np.argwhere(skel > 0)
    H, W = skel.shape
    idx = -np.ones((H, W), np.int32)
    if len(pts_arr):
        idx[pts_arr[:, 0], pts_arr[:, 1]] = np.arange(len(pts_arr))
    neigh = []
    for y, x in pts_arr:
        nb = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and idx[yy, xx] >= 0:
                    nb.append(int(idx[yy, xx]))
        neigh.append(nb)
    return pts_arr, neigh


def test_skeleton_graph_matches_reference_on_random_skeletons():
    rng = np.random.default_rng(7)
    for _ in range(120):
        h, w = rng.integers(1, 40, size=2)
        skel = (rng.random((h, w)) < rng.uniform(0.0, 0.5)).astype(np.uint8)
        pts_a, neigh_a = hf._skeleton_graph(skel)
        pts_b, neigh_b = _skeleton_graph_reference(skel)
        assert np.array_equal(pts_a, pts_b)
        assert neigh_a == neigh_b


# ---------------------------------------------------------------------------
# Span sweeps equivalence
# ---------------------------------------------------------------------------

def _spans_overlap_reference(a, b):
    shared = 0
    for ay1, ay2, axs in a:
        for by1, by2, bxs in b:
            overlap_y = min(ay2, by2) - max(ay1, by1)
            if overlap_y > 0:
                shared += overlap_y * boxes_mod._intervals_overlap(axs, bxs)
    return shared


def _random_band_spans(rng: random.Random, bands: int = 12):
    spans = []
    y = 0
    for _ in range(bands):
        height = rng.randint(1, 9)
        xs = []
        x = rng.randint(0, 5)
        for _ in range(rng.randint(0, 3)):
            width = rng.randint(1, 12)
            xs.append((x, x + width))
            x += width + rng.randint(1, 6)
        if xs:
            spans.append((y, y + height, xs))
        y += height
    return spans


def test_spans_overlap_sweep_matches_reference():
    rng = random.Random(99)
    for _ in range(300):
        a = _random_band_spans(rng)
        b = _random_band_spans(rng)
        assert boxes_mod._spans_overlap_area(a, b) == _spans_overlap_reference(a, b)


def _interior_spans_reference(interior, bx1, by1, bx2, by2, ox1, oy1):
    spans = []
    for y in range(by1 - oy1, by2 - oy1):
        row = np.flatnonzero(interior[y])
        if len(row) == 0:
            continue
        breaks = np.flatnonzero(np.diff(row) != 1)
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, len(row) - 1]
        runs = [(int(row[s]) + ox1, int(row[e]) + 1 + ox1) for s, e in zip(starts, ends)]
        spans.append((y + oy1, y + oy1 + 1, runs))
    return spans


def test_interior_row_spans_matches_reference():
    rng = np.random.default_rng(3)
    for _ in range(150):
        h, w = rng.integers(2, 50, size=2)
        interior = rng.random((h, w)) < rng.uniform(0.0, 0.9)
        ys, xs = np.nonzero(interior)
        if len(ys) == 0:
            continue
        # Production passes the bbox of the interior region.
        bx1, bx2 = int(xs.min()), int(xs.max()) + 1
        by1, by2 = int(ys.min()), int(ys.max()) + 1
        got = bm._interior_row_spans(interior, bx1, by1, bx2, by2, 0, 0)
        want = _interior_spans_reference(interior, bx1, by1, bx2, by2, 0, 0)
        assert got == want


def _rows_from_spans_reference(spans, bbox, inset=None):
    if inset is None:
        inset = bm.MASK_INSET_PX
    bx1, by1, bx2, by2 = bbox
    height = max(1, by2 - by1)
    rows = []
    for i in range(bm.MASK_ROWS):
        band_y1 = by1 + (i * height) // bm.MASK_ROWS
        band_y2 = by1 + ((i + 1) * height) // bm.MASK_ROWS
        active = [(sy1, sy2, xs) for sy1, sy2, xs in spans
                  if sy2 > band_y1 and sy1 < band_y2]
        if not active:
            rows.append([])
            continue
        pts = sorted({band_y1, band_y2}
                     | {max(band_y1, sy1) for sy1, _, _ in active}
                     | {min(band_y2, sy2) for _, sy2, _ in active})
        common = None
        for ya, yb in zip(pts, pts[1:]):
            if yb <= ya:
                continue
            slice_xs = []
            for sy1, sy2, xs in active:
                if sy1 <= ya and sy2 >= yb:
                    slice_xs.extend(xs)
            merged_slice = bm._merge_intervals(slice_xs)
            if not merged_slice:
                continue
            common = merged_slice if common is None else \
                bm._intersect_interval_lists(common, merged_slice)
            if not common:
                break
        if common is None:
            common = []
        elif not common and len(pts) > 2:
            mid_y = (band_y1 + band_y2) // 2
            slice_xs = [pair for sy1, sy2, xs in active
                        if sy1 <= mid_y < sy2 for pair in xs]
            if not slice_xs:
                for ya, yb in zip(pts, pts[1:]):
                    slice_xs = [pair for sy1, sy2, xs in active
                                if sy1 <= ya and sy2 >= yb for pair in xs]
                    if slice_xs:
                        break
            common = bm._merge_intervals(slice_xs)
        kept = []
        for a, b in common:
            a2 = a + inset if inset > 0 else a
            b2 = b - inset if inset > 0 else b
            if b2 - a2 <= 0:
                a2, b2 = a, b
            if b2 > a2:
                kept.append([a2 - bx1, b2 - bx1])
        rows.append(kept)
    return rows


def test_rows_from_spans_sweep_matches_reference():
    rng = random.Random(5)
    for _ in range(200):
        spans = _random_band_spans(rng, bands=20)
        bbox = (0, 0, 60, spans[-1][1] if spans else 10)
        assert bm._rows_from_spans(spans, bbox) == \
            _rows_from_spans_reference(spans, bbox)


# ---------------------------------------------------------------------------
# NMS grouping IoU matrix equivalence
# ---------------------------------------------------------------------------

def _bubble_box(x1, y1, x2, y2):
    return boxes_mod.BubbleBox(
        x1=x1, y1=y1, x2=x2, y2=y2, confidence=0.9,
        source_role="text_segmenter",
        mask=np.ones((y2 - y1, x2 - x1), dtype=np.uint8),
        bubble_mask={"kind": "bubble", "bbox": [x1, y1, x2, y2],
                     "rows": [[[x1, x2]] for _ in range(min(24, y2 - y1))]},
    )


def test_nms_group_assignment_matches_box_iou_reference():
    import cv2

    rng = random.Random(11)
    for _ in range(60):
        members = []
        for _ in range(rng.randint(2, 9)):
            x1 = rng.randint(0, 200)
            y1 = rng.randint(0, 200)
            members.append(_bubble_box(x1, y1, x1 + rng.randint(10, 90),
                                       y1 + rng.randint(10, 60)))
        threshold = 0.3
        rects = [[b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1] for b in members]
        scores = [max(boxes_mod.DETECTOR_NMS_SCORE_FLOOR, float(b.confidence))
                  for b in members]
        kept = [int(i) for i in np.array(
            cv2.dnn.NMSBoxes(rects, scores, boxes_mod.DETECTOR_NMS_SCORE_FLOOR,
                             threshold)).flatten()]
        buckets = {index: [members[index]] for index in kept}
        singles = []
        for index, box in enumerate(members):
            if index in buckets or not box.verified_mask:
                continue
            target = max(kept, key=lambda k: boxes_mod.box_iou(box, members[k]))
            if boxes_mod.box_iou(box, members[target]) > threshold:
                if boxes_mod.bubble_masks_are_separate_lobes(
                        box.bubble_mask, members[target].bubble_mask):
                    singles.append(box)
                else:
                    buckets[target].append(box)
        expected = [boxes_mod._merge_mask_evidence(buckets[k]) for k in kept] + singles
        got = boxes_mod._nms_group(members, threshold)
        assert [(b.x1, b.y1, b.x2, b.y2) for b in got] == \
               [(b.x1, b.y1, b.x2, b.y2) for b in expected]
        assert [b.bubble_mask for b in got] == [b.bubble_mask for b in expected]


def test_verified_mask_cache_stays_exact_after_mask_swap():
    box = _bubble_box(0, 0, 20, 10)
    assert box.verified_mask is True
    assert box.verified_mask is True
    box.mask = np.zeros((10, 20), dtype=np.uint8)
    assert box.verified_mask is False
    box.mask = None
    assert box.verified_mask is False


# ---------------------------------------------------------------------------
# zero_font caches
# ---------------------------------------------------------------------------

def test_line_units_cached_value_stable():
    line = "Xin chào thế giới"
    first = zf._line_units(line)
    assert zf._line_units(line) == first
    assert zf._line_units.cache_info().hits >= 1


# ---------------------------------------------------------------------------
# smart_fill early exit
# ---------------------------------------------------------------------------

def test_smart_fill_color_white_ring_and_reject():
    from app.inpaint import smart_fill as sf

    crop = np.full((60, 80, 3), 250, dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[20:40, 30:50] = 255
    color = sf.smart_fill_color(crop, mask)
    assert color is not None
    assert np.all(color >= 245)

    noisy = np.random.default_rng(1).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    assert sf.smart_fill_color(noisy, mask) is None
