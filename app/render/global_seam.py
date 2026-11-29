"""Canonical source-page rasterization for stitched text-object pages."""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from app.detector.bubble_mask import shift_bubble_mask
from app.render.font_catalog import font_library_revision
from app.region_policy import page_preserve_regions, text_object_in_preserve_region
from app.text_objects import DEFAULT_TEXT_OBJECT_STYLE, source_box_ids


_MAX_GLOBAL_PIXELS = 24_000_000
_cache_lock = threading.Lock()
_cached: tuple[str, "GlobalRaster"] | None = None


def group_indices(pages, index):
    page = pages[index]
    source = page.get("source_page")
    if source is None or not isinstance(page.get("stitch_core"), dict):
        return ()
    group = tuple(i for i,p in enumerate(pages) if p.get("source_page") == source
                  and isinstance(p.get("stitch_core"), dict))
    if len(group) < 2 or any(not isinstance(pages[i].get("text_objects"), list) for i in group):
        return ()
    # Isolated slices do not need to allocate a whole source page.
    for i in group:
        p = pages[i]
        c = p["stitch_core"]
        for obj in p.get("text_objects") or []:
            if not isinstance(obj,dict):
                continue
            if obj.get("seam_owner"):
                return group
            if str(obj.get("translation") or "").strip():
                try:
                    region = obj["region"]
                    offset = int(c["source_y1"])
                    if int(region["y1"])+offset < int(c["core_source_y1"]) or int(region["y2"])+offset > int(c["core_source_y2"]):
                        return group
                except (KeyError,TypeError,ValueError):
                    continue
    return ()


def _file_key(value):
    if not value:
        return None
    try:
        st = Path(value).stat()
        return (str(value), st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return (str(value), None)


def _normalized_object(obj):
    out = copy.deepcopy(obj)
    style = {**DEFAULT_TEXT_OBJECT_STYLE, **(out.get("style") or {})}
    if out.get("font_selection_mode") == "auto":
        style["font"] = "auto"
    for key in ("fontSize", "strokeWidth", "cornerRadius"):
        style[key] = str(style[key])
    out["style"] = style
    out.pop("font_match", None)
    return out


def mirror_style_changed(before,after):
    return _normalized_object(before)["style"] != _normalized_object(after)["style"]


def group_key(group, size_bands=None):
    payload = []
    for index, page in group:
        payload.append((index, {
            "source": _file_key(page.get("original")), "clean": _file_key(page.get("clean")),
            "stitch": page.get("stitch_core"), "slice": page.get("slice_index"),
            "source_page": page.get("source_page"), "skipped": bool(page.get("skipped")),
            "process_required": bool(page.get("process_required")),
            "revisions": [page.get(k) for k in ("source_revision", "process_revision", "clean_revision")],
            "objects": [_normalized_object(o) for o in page.get("text_objects") or [] if isinstance(o, dict)],
            "boxes": page.get("boxes") or [], "preserve": page_preserve_regions(page),
        }))
    return hashlib.sha256(json.dumps(["global-seam-v2", payload, size_bands or {}, font_library_revision()],
                          ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _shift_region(region, dy):
    return {**region, "y1": int(region["y1"])+dy, "y2": int(region["y2"])+dy}


def _shift_record(record, dy):
    item = copy.deepcopy(record)
    for key in ("region", "auto_geometry", "letter_bounds", "ocr_text_region"):
        if isinstance(item.get(key), dict):
            item[key] = _shift_region(item[key], dy)
    if "y1" in item and "y2" in item:
        item = _shift_region(item, dy)
    if isinstance(item.get("bubble_mask"), dict):
        item["bubble_mask"] = shift_bubble_mask(item["bubble_mask"], dy=dy)
    return item


def build_global_inputs(group, open_image):
    ordered = sorted(group, key=lambda pair: int(pair[1]["stitch_core"]["core_source_y1"]))
    height = int(ordered[0][1]["stitch_core"]["source_height"])
    if height <= 0:
        raise ValueError("Invalid global source height")
    ranges, offsets, records = {}, {}, {}
    clean = raw = None
    expected = 0
    for sequence, (index, page) in enumerate(ordered):
        if page.get("skipped") or page.get("process_required") or not page.get("clean"):
            raise ValueError("All slices of a shared lettering source must be processed")
        if not page.get("text_objects") and any(not b.get("removed") and not b.get("overlap_context_only")
                                                for b in page.get("boxes") or [] if isinstance(b, dict)):
            raise ValueError("Convert legacy boxes before global seam rendering")
        c = page["stitch_core"]
        offset = int(c["source_y1"])
        a,b = int(c["core_source_y1"]),int(c["core_source_y2"])
        if (a != expected or b <= a or b > height or int(c["source_height"]) != height
                or int(page.get("slice_index", sequence)) != sequence
                or int(c.get("core_y1", a-offset)) != a-offset or int(c.get("core_y2", b-offset)) != b-offset):
            raise ValueError("Invalid source core ordering or offset")
        ci,ri = open_image(page["clean"], False), open_image(page["original"], True)
        w,h = ci.size
        if (ri.size != ci.size or not 0 <= offset <= a < b <= offset+h <= height
                or int(c.get("source_y2", offset+h)) != offset+h or w*height > _MAX_GLOBAL_PIXELS):
            raise ValueError("Global source image exceeds bounds or safe pixel limit")
        if clean is None:
            clean,raw = Image.new("RGB",(w,height)),Image.new("RGB",(w,height))
        if w != clean.width:
            raise ValueError("Inconsistent source slice widths")
        clean.paste(ci.crop((0,a-offset,w,b-offset)),(0,a))
        raw.paste(ri.crop((0,a-offset,w,b-offset)),(0,a))
        ranges[index],offsets[index] = (0,offset,w,offset+h),offset
        for obj in page.get("text_objects") or []:
            if isinstance(obj,dict) and obj.get("id") and not obj.get("source_missing") and not text_object_in_preserve_region(page,obj):
                key = (index,str(obj["id"]))
                if key in records:
                    raise ValueError("Duplicate text object ID")
                records[key] = obj
        expected = b
    if expected != height:
        raise ValueError("Missing source core pixels")
    synthetic = {"clean":"global","text_objects":[],"boxes":[],"preserve_regions":[]}
    aliases = {}
    def global_id(index,oid):
        return f"{index}:{oid}"
    for index,page in ordered:
        for region in page_preserve_regions(page):
            synthetic["preserve_regions"].append(_shift_region(region,offsets[index]))
        for box in page.get("boxes") or []:
            if isinstance(box,dict) and box.get("id"):
                item = _shift_record(box,offsets[index])
                item["id"] = global_id(index,box["id"])
                synthetic["boxes"].append(item)
    for (index,oid),obj in records.items():
        mirror = obj.get("seam_owner")
        if mirror:
            owner_key = (int(mirror["page"]),str(mirror["id"]))
            owner = records.get(owner_key)
            if owner is None or owner.get("seam_owner"):
                raise ValueError("Seam mirror has no independent canonical owner")
            value = str(obj.get("translation") or "")
            if value != str(owner.get("translation") or "") and (obj.get("manual") or obj.get("geometry_overridden")
                    or (value and value != str(obj.get("auto_translation") or ""))):
                raise ValueError("Conflicting seam mirror edit; edit the canonical owner")
            aliases[(index,oid)] = global_id(*owner_key)
            continue
        item = _shift_record(_normalized_object(obj),offsets[index])
        item["id"] = global_id(index,oid)
        item["source_boxes"] = [global_id(index,ref) for ref in sorted(source_box_ids(obj))]
        synthetic["text_objects"].append(item)
        aliases[(index,oid)] = item["id"]
    return clean,raw,synthetic,ranges,aliases


@dataclass(frozen=True)
class GlobalRaster:
    size: tuple[int,int]
    pixels: bytes
    ranges: tuple
    aliases: tuple
    issues: tuple
    skipped: tuple
    accepted: frozenset
    resolved_fonts: dict = field(default_factory=dict)
    source_colors: dict = field(default_factory=dict)

    def slice(self,index):
        x1,y1,x2,y2 = dict(self.ranges)[index]
        width = self.size[0]
        if x1 != 0 or x2 != width:
            raise ValueError("Global raster must be full width")
        return Image.frombytes("RGB",(width,y2-y1),self.pixels[y1*width*3:y2*width*3])


def _copy_colors(colors):
    return {str(collection): dict(profiles) for collection, profiles in (colors or {}).items()
            if isinstance(profiles, dict)}


def render_global_once(key,group,open_image,render,metadata_sink=None):
    global _cached
    with _cache_lock:
        if _cached is not None and _cached[0] == key:
            raster = _cached[1]
            if metadata_sink is not None:
                # A cache hit skips the render callback; refill the sink from the
                # raster so font and colour metadata still reach the commit.
                metadata_sink["resolved_fonts"] = dict(raster.resolved_fonts)
                metadata_sink["source_colors"] = _copy_colors(raster.source_colors)
            return raster
        clean,raw,synthetic,ranges,aliases = build_global_inputs(group,open_image)
        issues,skipped,accepted = render(clean,raw,synthetic)
        result = GlobalRaster(clean.size,clean.tobytes(),tuple(ranges.items()),
                              tuple(aliases.items()),tuple(issues.items()),tuple(skipped),frozenset(accepted),
                              dict((metadata_sink or {}).get("resolved_fonts") or {}),
                              _copy_colors((metadata_sink or {}).get("source_colors")))
        _cached = (key,result)
        return result
