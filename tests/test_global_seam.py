import numpy as np
import pytest
from PIL import Image

from app.render.global_seam import build_global_inputs, render_global_once
from app.render.layout_plan import LayoutPlan, RasterLayer


def fixture_group():
    def page(offset,lo,hi,physical_end,index,objects):
        return {"original":f"raw{index}","clean":f"clean{index}","slice_index":index,"source_page":0,
                "stitch_core":{"source_y1":offset,"source_y2":physical_end,
                               "core_source_y1":lo,"core_source_y2":hi,"source_height":100,
                               "core_y1":lo-offset,"core_y2":hi-offset},
                "text_objects":objects,"boxes":[]}
    owner={"id":"owner","translation":"Xin chào","region":{"x1":10,"y1":30,"x2":40,"y2":70}}
    mirror={"id":"mirror","translation":"Xin chào","seam_owner":{"page":0,"id":"owner"},
            "region":{"x1":10,"y1":-10,"x2":40,"y2":30}}
    group=[(0,page(0,0,50,60,0,[owner])),(1,page(40,50,100,100,1,[mirror]))]
    def open_image(value,raw):
        return Image.new("RGB",(60,60),"white")
    return group,open_image


def test_owner_is_rasterized_once_and_overlap_is_identical():
    group,open_image=fixture_group()
    calls=[]
    def render(clean,raw,synthetic):
        calls.append(len(synthetic["text_objects"]))
        assert synthetic["text_objects"][0]["id"]=="0:owner"
        layer=RasterLayer.from_alpha("glyph",(10,42),np.full((20,20),255,np.uint8),(0,0,0))
        LayoutPlan("font",20,((10,42,"Xin chào"),),(10,30,40,70),(layer,)).paint(clean)
        return {},[],{"0:owner"}
    first=render_global_once("test-global-seam-pixel-identity",group,open_image,render).slice(0)
    second=render_global_once("test-global-seam-pixel-identity",group,open_image,render).slice(1)
    assert calls==[1]
    assert np.array_equal(np.asarray(first)[40:60],np.asarray(second)[:20])


def test_bad_physical_core_offset_rejected():
    group,open_image=fixture_group()
    group[1][1]["stitch_core"]["core_y1"]=11
    with pytest.raises(ValueError,match="offset"):
        build_global_inputs(group,open_image)


def test_font_and_colour_metadata_survive_a_cache_hit():
    group,open_image=fixture_group()
    sink,calls={},[]
    def render(clean,raw,synthetic):
        calls.append(1)
        sink["resolved_fonts"]={"0:owner":{"font":"f","font_selection_mode":"auto","font_match":{}}}
        sink["source_colors"]={"boxes":{"0:b1":{"fill":[1,2,3]}}}
        return {},[],{"0:owner"}
    key="test-global-seam-metadata-sink"
    first=render_global_once(key,group,open_image,render,metadata_sink=sink)
    assert first.resolved_fonts["0:owner"]["font"]=="f"
    sink.clear()
    second=render_global_once(key,group,open_image,render,metadata_sink=sink)
    assert calls==[1],"the raster must be reused"
    assert sink["resolved_fonts"]["0:owner"]["font"]=="f"
    assert sink["source_colors"]["boxes"]["0:b1"]["fill"]==[1,2,3]
    assert second.resolved_fonts==first.resolved_fonts


def test_group_key_changes_when_owner_is_edited():
    from app.render.global_seam import group_key,group_indices
    group,_ = fixture_group()
    assert group_indices([p for _,p in group],1)==(0,1)
    before = group_key(group)
    group[0][1]["text_objects"][0]["translation"]="Đợi ở đây."
    assert group_key(group)!=before


def test_group_publication_rolls_back_all_slices_on_manifest_failure(tmp_path):
    import pytest
    from app.manifest_utils import publish_group_then_commit
    pairs = []
    for i in range(3):
        old, new = tmp_path / f"old-{i}", tmp_path / f"new-{i}"
        old.write_bytes(f"previous {i}".encode())
        new.write_bytes(f"new {i}".encode())
        pairs.append((new, old))
    def fail():
        raise RuntimeError("manifest write failed")
    with pytest.raises(RuntimeError):
        publish_group_then_commit(pairs, fail)
    assert [old.read_bytes() for _, old in pairs] == [f"previous {i}".encode() for i in range(3)]


def test_large_global_source_renders_bounded_tiles_and_keeps_overlap_pixels(monkeypatch):
    from app.render import global_seam as seam
    monkeypatch.setattr(seam, "_MAX_GLOBAL_PIXELS", 60 * 110)
    group = []
    for index in range(4):
        a, b = index * 50, (index + 1) * 50
        offset, end = max(0, a-10), min(200, b+10)
        page = {"original": f"raw{index}", "clean": f"clean{index}",
                "source_page": 0, "slice_index": index, "boxes": [], "text_objects": [],
                "stitch_core": {"source_y1": offset, "source_y2": end,
                                "core_source_y1": a, "core_source_y2": b,
                                "core_y1": a-offset, "core_y2": b-offset, "source_height": 200}}
        group.append((index, page))
    for index in (0, 2):
        group[index][1]["text_objects"] = [{"id": "owner", "translation": "Hello",
            "region": {"x1": 10, "y1": 30 if index == 0 else 40, "x2": 40, "y2": 70 if index == 0 else 80}}]
        group[index+1][1]["text_objects"] = [{"id": "mirror", "translation": "Hello",
            "region": {"x1": 10, "y1": -10, "x2": 40, "y2": 30},
            "seam_owner": {"page": index, "id": "owner"}}]
    def open_image(value, raw):
        idx = int(value[-1])
        core = group[idx][1]["stitch_core"]
        return Image.new("RGB", (60, core["source_y2"]-core["source_y1"]), "white")
    calls = []
    def render(clean, raw, synthetic):
        calls.append(clean.height)
        for obj in synthetic["text_objects"]:
            rect = obj["region"]
            clean.paste((0,0,0), (rect["x1"],rect["y1"],rect["x2"],rect["y2"]))
        return {}, [], {o["id"] for o in synthetic["text_objects"]}
    raster = seam.render_global_once("test-bounded-tiles", group, open_image, render)
    assert isinstance(raster, seam.TiledGlobalRaster)
    assert calls == [100, 100]
    for index in range(3):
        first, second = np.asarray(raster.slice(index)), np.asarray(raster.slice(index+1))
        assert np.array_equal(first[-20:], second[:20])


def test_mirror_whose_owner_is_in_preserve_region_skips_cleanly():
    group, open_image = fixture_group()
    # Owner on slice 0 sits inside a preserve region (e.g. SFX), while mirror on slice 1 does not.
    group[0][1]["preserve_regions"] = [{"x1": 5, "y1": 25, "x2": 45, "y2": 75}]
    # Add an unrelated active object on slice 1 to confirm normal objects still render.
    group[1][1]["text_objects"].append(
        {"id": "dialogue", "translation": "Ổn rồi", "region": {"x1": 10, "y1": 35, "x2": 40, "y2": 55}}
    )
    _, _, synthetic, _, aliases = build_global_inputs(group, open_image)
    assert [o["id"] for o in synthetic["text_objects"]] == ["1:dialogue"]
    assert (1, "mirror") not in aliases
    assert (0, "owner") not in aliases
    assert aliases[(1, "dialogue")] == "1:dialogue"


def test_bidirectional_preserved_seam_mirrors_skip_cleanly():
    group, open_image = fixture_group()
    # p0 owns owner_a (preserved) and mirrors owner_b; p1 owns owner_b (preserved) and mirrors owner_a.
    group[0][1]["preserve_regions"] = [{"x1": 5, "y1": 25, "x2": 45, "y2": 75}]
    group[1][1]["preserve_regions"] = [{"x1": 5, "y1": 5, "x2": 45, "y2": 45}]
    group[0][1]["text_objects"].append(
        {"id": "mirror_b", "translation": "", "seam_owner": {"page": 1, "id": "owner_b"},
         "region": {"x1": 10, "y1": 45, "x2": 40, "y2": 60}}
    )
    group[1][1]["text_objects"].append(
        {"id": "owner_b", "translation": "", "region": {"x1": 10, "y1": 10, "x2": 40, "y2": 40}}
    )
    _, _, synthetic, _, aliases = build_global_inputs(group, open_image)
    assert synthetic["text_objects"] == []
    assert aliases == {}


@pytest.mark.parametrize("flag,val", [("source_missing", True), ("overlap_dropped", True), ("joined_into", "parent")])
def test_mirror_whose_owner_is_suppressed_by_flags_skips_cleanly(flag, val):
    group, open_image = fixture_group()
    group[0][1]["text_objects"][0][flag] = val
    # Also ensure an overlap_dropped/joined_into mirror or non-mirror never leaks into synthetic objects.
    group[1][1]["text_objects"].append(
        {"id": "dropped_obj", "translation": "Bỏ", "overlap_dropped": True,
         "region": {"x1": 10, "y1": 30, "x2": 40, "y2": 50}}
    )
    _, _, synthetic, _, aliases = build_global_inputs(group, open_image)
    assert synthetic["text_objects"] == []
    assert aliases == {}


def test_dangling_and_cyclic_mirrors_still_raise():
    # 1. Truly missing owner (deleted, not suppressed) must still fail loudly.
    group, open_image = fixture_group()
    group[0][1]["text_objects"] = []
    with pytest.raises(ValueError, match="independent canonical owner"):
        build_global_inputs(group, open_image)

    # 2. Direct 2-cycle of non-suppressed mirrors (p0 <-> p1) must still fail loudly.
    group2, open_image2 = fixture_group()
    group2[0][1]["text_objects"][0]["seam_owner"] = {"page": 1, "id": "mirror"}
    with pytest.raises(ValueError, match="independent canonical owner"):
        build_global_inputs(group2, open_image2)


def test_tiled_render_handles_cross_tile_preserved_owner_string_page_and_cache_isolation(monkeypatch):
    from app.render import global_seam as seam

    monkeypatch.setattr(seam, "_MAX_GLOBAL_PIXELS", 60 * 110)
    group = []
    for index in range(4):
        a, b = index * 50, (index + 1) * 50
        offset, end = max(0, a - 10), min(200, b + 10)
        page = {
            "original": f"raw{index}", "clean": f"clean{index}",
            "source_page": 0, "slice_index": index, "boxes": [], "text_objects": [],
            "stitch_core": {
                "source_y1": offset, "source_y2": end,
                "core_source_y1": a, "core_source_y2": b,
                "core_y1": a - offset, "core_y2": b - offset, "source_height": 200,
            },
        }
        group.append((index, page))
    # Tile 0 (slice 1) holds a mirror whose owner on Tile 1 (slice 2) is inside a preserve region;
    # also use string page index "2" to verify safe int coercion in _safe_tile_windows.
    group[1][1]["text_objects"] = [{
        "id": "m1", "translation": "", "seam_owner": {"page": "2", "id": "o2"},
        "region": {"x1": 10, "y1": 45, "x2": 40, "y2": 65},
    }]
    group[2][1]["preserve_regions"] = [{"x1": 5, "y1": 12, "x2": 45, "y2": 32}]
    group[2][1]["text_objects"] = [
        {"id": "o2", "translation": "", "region": {"x1": 10, "y1": 14, "x2": 40, "y2": 30}},
        {"id": "active", "translation": "Chào", "region": {"x1": 10, "y1": 36, "x2": 40, "y2": 48}},
    ]

    def open_image(value, raw):
        idx = int(value[-1])
        core = group[idx][1]["stitch_core"]
        return Image.new("RGB", (60, core["source_y2"] - core["source_y1"]), "white")

    sink = {}

    def render(clean, raw, synthetic):
        sink["resolved_fonts"] = {
            o["id"]: {"font": "narration.mac-dinh-2", "font_match": {"reason": "source_glyph_match"}}
            for o in synthetic["text_objects"]
        }
        return {}, [], {o["id"] for o in synthetic["text_objects"]}

    key = "test-cross-tile-preserved-owner-and-isolation"
    raster = seam.render_global_once(key, group, open_image, render, metadata_sink=sink)
    assert isinstance(raster, seam.TiledGlobalRaster)
    assert dict(raster.aliases) == {(2, "active"): "2:active"}
    # Mutating returned sink metadata must not corrupt the cached raster's nested dicts.
    sink["resolved_fonts"]["2:active"]["font_match"]["reason"] = "mutated"
    sink2 = {}
    seam.render_global_once(key, group, open_image, render, metadata_sink=sink2)
    assert sink2["resolved_fonts"]["2:active"]["font_match"]["reason"] == "source_glyph_match"


def test_create_seam_mirrors_skips_owner_inside_preserve_region():
    from app.ai_mode.seams import create_seam_mirrors

    manifest = {
        "pages": [
            {
                "source_page": 0, "slice_index": 0,
                "stitch_core": {"source_y1": 0, "core_source_y1": 0, "core_source_y2": 100},
                "preserve_regions": [{"x1": 5, "y1": 70, "x2": 55, "y2": 115}],
                "text_objects": [
                    {"id": "sfx_owner", "region": {"x1": 10, "y1": 75, "x2": 50, "y2": 110}, "ocr_text": "BAM"}
                ],
                "boxes": [],
            },
            {
                "source_page": 0, "slice_index": 1,
                "stitch_core": {"source_y1": 70, "core_source_y1": 100, "core_source_y2": 200},
                "preserve_regions": [],
                "text_objects": [],
                "boxes": [
                    {"id": "b1", "x1": 10, "y1": 5, "x2": 50, "y2": 40,
                     "overlap_context_only": True, "ocr_text": "BAM"}
                ],
            },
        ]
    }
    assert create_seam_mirrors(manifest) == []
    assert manifest["pages"][1]["text_objects"] == []


def test_group_key_invariant_to_identical_byte_rewrite_and_multi_slot_cache(tmp_path):
    import os
    from app.render.global_seam import cache_global_raster, group_key

    p0 = tmp_path / "c0.png"
    p1 = tmp_path / "c1.png"
    Image.new("RGB", (40, 40), "white").save(p0)
    Image.new("RGB", (40, 40), "white").save(p1)
    raw_bytes = p0.read_bytes()

    group = [
        (0, {"original": str(p0), "clean": str(p0), "slice_index": 0, "source_page": 0, "boxes": [], "text_objects": []}),
        (1, {"original": str(p1), "clean": str(p1), "slice_index": 1, "source_page": 0, "boxes": [], "text_objects": []}),
    ]
    k_before = group_key(group)
    p0.write_bytes(raw_bytes)
    os.utime(p0, (1_800_000_001, 1_800_000_001))
    assert group_key(group) == k_before

    # Two distinct keys + re-aliased post-commit key all coexist without 1-slot thrashing
    calls = []

    def open_img(_v, _r):
        return Image.new("RGB", (40, 40), "white")

    def render(clean, raw, syn):
        calls.append(1)
        return {}, [], set()

    g_a = [(0, {"original": str(p0), "clean": str(p0), "slice_index": 0, "source_page": 0, "boxes": [], "text_objects": [{"id": "a", "region": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}], "stitch_core": {"source_y1": 0, "source_y2": 40, "core_source_y1": 0, "core_source_y2": 20, "core_y1": 0, "core_y2": 20, "source_height": 60}}),
           (1, {"original": str(p1), "clean": str(p1), "slice_index": 1, "source_page": 0, "boxes": [], "text_objects": [], "stitch_core": {"source_y1": 20, "source_y2": 60, "core_source_y1": 20, "core_source_y2": 60, "core_y1": 0, "core_y2": 40, "source_height": 60}})]
    r_a = render_global_once("multi-slot-key-a", g_a, open_img, render)
    cache_global_raster("multi-slot-key-a-post-commit", r_a)
    render_global_once("multi-slot-key-b", g_a, open_img, render)
    assert calls == [1, 1]
    assert render_global_once("multi-slot-key-a-post-commit", g_a, open_img, render) is r_a
    assert render_global_once("multi-slot-key-a", g_a, open_img, render) is r_a
    assert calls == [1, 1]



def test_tiled_storage_under_cache_dir_not_system_tmp(tmp_path, monkeypatch):
    # 86-slice webtoon group: tiles are ~512MB raw; system /tmp may be a
    # 512MB tmpfs (ENOSPC hang 2026-12-24). Tiles must live under cache_dir.
    import app.render.global_seam as seam
    monkeypatch.setenv("MANGA_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(seam, "_MAX_GLOBAL_PIXELS", 60 * 110)
    group = []
    for index in range(4):
        a, b = index * 50, (index + 1) * 50
        offset, end = max(0, a-10), min(200, b+10)
        group.append((index, {"original": f"raw{index}", "clean": f"clean{index}",
            "source_page": 0, "slice_index": index, "boxes": [], "text_objects": [],
            "stitch_core": {"source_y1": offset, "source_y2": end,
                "core_source_y1": a, "core_source_y2": b,
                "core_y1": a-offset, "core_y2": b-offset, "source_height": 200}}))
    def open_image(value, raw):
        idx = int(value[-1]); core = group[idx][1]["stitch_core"]
        return Image.new("RGB", (60, core["source_y2"]-core["source_y1"]), "white")
    raster = seam.render_global_once("test-tile-storage-dir", group, open_image,
                                     lambda c, r, s: ({}, [], set()))
    assert isinstance(raster, seam.TiledGlobalRaster)
    for _top, _bottom, path in raster.tiles:
        assert str(path).startswith(str(tmp_path))

def test_global_render_failure_is_negative_cached(monkeypatch):
    # One failed group render must not be retried per member slice
    # (85 retries x ~88s looked like a render hang).
    import app.render.global_seam as seam
    group, open_image = fixture_group()
    calls = []
    def render(clean, raw, synthetic):
        calls.append(1)
        raise OSError(28, "No space left on device")
    with pytest.raises(OSError):
        seam.render_global_once("test-negative-cache", group, open_image, render)
    with pytest.raises(OSError):
        seam.render_global_once("test-negative-cache", group, open_image, render)
    assert calls == [1]
