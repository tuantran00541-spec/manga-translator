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
