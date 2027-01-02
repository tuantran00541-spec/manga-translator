"""Canonical source-page rasterization for stitched text-object pages."""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from app.detector.bubble_mask import shift_bubble_mask
from app.render.font_catalog import font_library_revision
from app.region_policy import page_preserve_regions, text_object_in_preserve_region
from app.text_objects import DEFAULT_TEXT_OBJECT_STYLE, source_box_ids


_MAX_GLOBAL_PIXELS = 24_000_000
_cache_lock = threading.Lock()
_GLOBAL_RASTER_CACHE: OrderedDict[str, "GlobalRaster | TiledGlobalRaster"] = OrderedDict()
_GLOBAL_RASTER_CACHE_MAX = 8
_GLOBAL_RASTER_CACHE_MAX_BYTES = 600 * 1024 * 1024  # 600 MB budget
_FAILURE_CACHE: dict[str, tuple[float, str]] = {}
_FAILURE_TTL_S = 300.0
_DIGEST_LOCK = threading.Lock()
_DIGEST_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}
_DIGEST_CACHE_MAX = 4096


def content_digest(path: Path) -> str:
    """Return stat-memoized SHA-256 hex digest of a file's bytes."""
    resolved = str(path)
    st = path.stat()
    stat_key = (
        resolved,
        int(getattr(st, "st_dev", 0) or 0),
        int(getattr(st, "st_ino", 0) or 0),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )
    with _DIGEST_LOCK:
        cached = _DIGEST_CACHE.get(stat_key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _DIGEST_LOCK:
        if len(_DIGEST_CACHE) >= _DIGEST_CACHE_MAX:
            _DIGEST_CACHE.clear()
        _DIGEST_CACHE[stat_key] = digest
    return digest


def normalized_style_dict(style: dict | None, *, font_selection_mode: str = "") -> dict:
    """Normalize a text-object style dict consistently for seam keys and render signatures."""
    out = {**DEFAULT_TEXT_OBJECT_STYLE, **(style if isinstance(style, dict) else {})}
    if str(font_selection_mode or "").lower() == "auto":
        out["font"] = "auto"
    for key in ("fontSize", "strokeWidth", "cornerRadius"):
        out[key] = str(out[key])
    return out


def _raster_disk_bytes(raster) -> int:
    tiles = getattr(raster, "tiles", None)
    if tiles:
        total = 0
        for _, _, path in tiles:
            try:
                total += Path(path).stat().st_size
            except OSError:
                pass
        return total
    data = getattr(raster, "pixels", None)
    return len(data) if isinstance(data, (bytes, bytearray)) else 0


def _evict_raster_cache_unlocked() -> None:
    def _total_bytes() -> int:
        seen: set[int] = set()
        total = 0
        for r in _GLOBAL_RASTER_CACHE.values():
            rid = id(r)
            if rid not in seen:
                seen.add(rid)
                total += _raster_disk_bytes(r)
        return total

    while _GLOBAL_RASTER_CACHE and (
        len(_GLOBAL_RASTER_CACHE) > _GLOBAL_RASTER_CACHE_MAX
        or (len(_GLOBAL_RASTER_CACHE) > 1 and _total_bytes() > _GLOBAL_RASTER_CACHE_MAX_BYTES)
    ):
        _, evicted = _GLOBAL_RASTER_CACHE.popitem(last=False)
        still_referenced = any(v is evicted for v in _GLOBAL_RASTER_CACHE.values())
        storage = getattr(evicted, "storage", None)
        if not still_referenced and storage is not None:
            try:
                storage.cleanup()
            except OSError:
                pass


def cleanup_stale_global_seam_tiles() -> int:
    """Sweep orphaned global-seam tile directories left behind by prior crashed processes."""
    import shutil
    from app.config import cache_dir

    tile_root = cache_dir() / "global-seam-tiles"
    if not tile_root.is_dir():
        return 0
    removed = 0
    for entry in list(tile_root.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("manga-global-seam-"):
            continue
        try:
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        except OSError:
            continue
    return removed


def cache_global_raster(key: str, raster: "GlobalRaster | TiledGlobalRaster") -> None:
    """Associate an additional cache key (e.g. post-commit normalized group_key) with a raster."""
    if not key:
        return
    with _cache_lock:
        _GLOBAL_RASTER_CACHE[key] = raster
        _GLOBAL_RASTER_CACHE.move_to_end(key)
        _evict_raster_cache_unlocked()


def _is_suppressed_object(page: dict, obj: dict) -> bool:
    return bool(
        obj.get("source_missing")
        or obj.get("overlap_dropped")
        or obj.get("joined_into")
        or text_object_in_preserve_region(page, obj)
    )


def _parse_seam_owner(obj: dict) -> tuple[int, str] | None:
    mirror = obj.get("seam_owner")
    if not mirror:
        return None
    if not isinstance(mirror, dict) or "page" not in mirror or not mirror.get("id"):
        raise ValueError("Invalid seam_owner metadata")
    return int(mirror["page"]), str(mirror["id"])


def _collect_suppressed_owners(group, skipped_indices: set[int]) -> set[tuple[int, str]]:
    suppressed: set[tuple[int, str]] = set()
    for index, page in group:
        if index in skipped_indices:
            continue
        for obj in page.get("text_objects") or []:
            if isinstance(obj, dict) and obj.get("id") and _is_suppressed_object(page, obj):
                suppressed.add((index, str(obj["id"])))
    return suppressed


def group_indices(pages, index):
    page = pages[index]
    source = page.get("source_page")
    if source is None or not isinstance(page.get("stitch_core"), dict):
        return ()
    group = tuple(i for i,p in enumerate(pages) if p.get("source_page") == source
                  and isinstance(p.get("stitch_core"), dict))
    if len(group) < 2 or any(not pages[i].get("skipped") and
                            not isinstance(pages[i].get("text_objects"), list) for i in group):
        return ()
    # Isolated slices do not need to allocate a whole source page.
    for i in group:
        p = pages[i]
        if p.get("skipped"):
            continue
        c = p["stitch_core"]
        for obj in p.get("text_objects") or []:
            if not isinstance(obj,dict) or _is_suppressed_object(p, obj):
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
        return (str(value), content_digest(Path(str(value))))
    except OSError:
        return (str(value), None)


def _normalized_object(obj):
    out = {k: v for k, v in obj.items() if k != "font_match"}
    out["style"] = normalized_style_dict(
        obj.get("style"),
        font_selection_mode=str(obj.get("font_selection_mode") or ""),
    )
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
            "typography_prior": page.get("typography_prior") or {},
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
    obb = item.get("obb")
    if isinstance(obb, (list, tuple)) and len(obb) == 4:
        item["obb"] = [[int(pt[0]), int(pt[1]) + dy] for pt in obb]
    return item


def build_global_inputs(group, open_image, window=None, *, skipped_indices=None, suppressed_owners=None):
    if not group:
        raise ValueError("Empty global seam group")
    ordered = sorted(group, key=lambda pair: int(pair[1]["stitch_core"]["core_source_y1"]))
    height = int(ordered[0][1]["stitch_core"]["source_height"])
    top, bottom, first_sequence = window or (0, height, 0)
    if not 0 <= top < bottom <= height:
        raise ValueError("Invalid global tile bounds")
    canvas_height = bottom - top
    if height <= 0:
        raise ValueError("Invalid global source height")
    ranges, offsets, records = {}, {}, {}
    clean = raw = None
    protected = []
    if skipped_indices is None:
        skipped_indices = {index for index, page in ordered if page.get("skipped")}
    suppressed = set(suppressed_owners) if suppressed_owners is not None else set()
    expected = top
    for sequence, (index, page) in enumerate(ordered, start=first_sequence):
        skipped = index in skipped_indices
        # A stale process_required flag with a clean image present must
        # not fail the whole group render; only a missing clean does.
        if not skipped and not page.get("clean"):
            raise ValueError("All slices of a shared lettering source must be processed")
        if (not skipped and not page.get("text_objects")
                and any(not b.get("removed") and not b.get("overlap_context_only")
                        for b in page.get("boxes") or [] if isinstance(b, dict))):
            raise ValueError("Convert legacy boxes before global seam rendering")
        c = page["stitch_core"]
        offset = int(c["source_y1"])
        a,b = int(c["core_source_y1"]),int(c["core_source_y2"])
        if (a != expected or b <= a or b > bottom or int(c["source_height"]) != height
                or int(page.get("slice_index", sequence)) != sequence
                or int(c.get("core_y1", a-offset)) != a-offset or int(c.get("core_y2", b-offset)) != b-offset):
            raise ValueError("Invalid source core ordering or offset")
        ri = open_image(page["original"], True)
        ci = ri if skipped else open_image(page["clean"], False)
        w,h = ci.size
        if (ri.size != ci.size or not 0 <= offset <= a < b <= offset+h <= height
                or int(c.get("source_y2", offset+h)) != offset+h or w*canvas_height > _MAX_GLOBAL_PIXELS):
            raise ValueError("Global source image exceeds bounds or safe pixel limit")
        if clean is None:
            clean,raw = Image.new("RGB",(w,canvas_height)),Image.new("RGB",(w,canvas_height))
        if w != clean.width:
            raise ValueError("Inconsistent source slice widths")
        clean.paste(ci.crop((0,a-offset,w,b-offset)),(0,a-top))
        raw.paste(ri.crop((0,a-offset,w,b-offset)),(0,a-top))
        expected = b
        if skipped:
            protected.append({"x1": 0, "y1": a-top, "x2": w, "y2": b-top})
            continue
        ranges[index],offsets[index] = (0,offset,w,offset+h),offset-top
        for obj in page.get("text_objects") or []:
            if isinstance(obj,dict) and obj.get("id"):
                key = (index,str(obj["id"]))
                if _is_suppressed_object(page, obj):
                    suppressed.add(key)
                    continue
                if key in records:
                    raise ValueError("Duplicate text object ID")
                records[key] = obj
    if expected != bottom:
        raise ValueError("Missing source core pixels")
    priors = [page.get("typography_prior") or {} for index, page in ordered if index not in skipped_indices]
    common_prior = priors[0] if priors and all(prior == priors[0] for prior in priors) else {}
    synthetic = {"clean":"global","text_objects":[],"boxes":[],"preserve_regions":protected,
                 "typography_prior": common_prior}
    aliases = {}
    def global_id(index,oid):
        return f"{index}:{oid}"
    for index,page in ordered:
        if index in skipped_indices:
            continue
        for region in page_preserve_regions(page):
            synthetic["preserve_regions"].append(_shift_region(region,offsets[index]))
        for box in page.get("boxes") or []:
            if isinstance(box,dict) and box.get("id"):
                item = _shift_record(box,offsets[index])
                item["id"] = global_id(index,box["id"])
                synthetic["boxes"].append(item)
    for (index,oid),obj in records.items():
        owner_key = _parse_seam_owner(obj)
        if owner_key is not None:
            if owner_key[0] in skipped_indices or owner_key in suppressed:
                continue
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

    def stage_slices(self, items: list[tuple[int, Path]], *, compress_level: int = 1) -> None:
        from concurrent.futures import ThreadPoolExecutor

        def _save(item: tuple[int, Path]) -> None:
            idx, tp = item
            self.slice(idx).save(tp, format="PNG", compress_level=compress_level)

        if len(items) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
                list(pool.map(_save, items))
        else:
            for item in items:
                _save(item)


@dataclass(frozen=True)
class TiledGlobalRaster:
    size: tuple[int, int]
    ranges: tuple
    aliases: tuple
    issues: tuple
    skipped: tuple
    accepted: frozenset
    resolved_fonts: dict
    source_colors: dict
    tiles: tuple
    storage: object = field(repr=False, compare=False)

    def slice(self, index):
        x1, y1, x2, y2 = dict(self.ranges)[index]
        width = self.size[0]
        if x1 != 0 or x2 != width:
            raise ValueError("Global raster must be full width")
        image = Image.new("RGB", (width, y2-y1))
        expected = y1
        for top, bottom, path in self.tiles:
            a, b = max(top, y1), min(bottom, y2)
            if a >= b:
                continue
            if a != expected:
                raise ValueError("Missing tile pixels")
            with Image.open(path) as tile:
                image.paste(tile.crop((0, a-top, width, b-top)), (0, a-y1))
            expected = b
        if expected != y2:
            raise ValueError("Missing tile pixels")
        return image

    def stage_slices(self, items: list[tuple[int, Path]], *, compress_level: int = 1) -> None:
        """Open each scratch tile ONCE (instead of once per slice) and save slices in parallel."""
        from concurrent.futures import ThreadPoolExecutor

        range_map = dict(self.ranges)
        width = self.size[0]
        by_tile: dict[int, list[tuple[int, Path, int, int]]] = {}
        multi_tile: list[tuple[int, Path]] = []
        for idx, tp in items:
            x1, y1, x2, y2 = range_map[idx]
            if x1 != 0 or x2 != width:
                raise ValueError("Global raster must be full width")
            hit_tiles = [
                ti for ti, (top, bottom, _path) in enumerate(self.tiles)
                if max(top, y1) < min(bottom, y2)
            ]
            if len(hit_tiles) == 1:
                by_tile.setdefault(hit_tiles[0], []).append((idx, tp, y1, y2))
            else:
                multi_tile.append((idx, tp))

        def _save_tile_group(tile_idx: int, group_items: list[tuple[int, Path, int, int]]) -> None:
            top, _bottom, path = self.tiles[tile_idx]
            with Image.open(path) as tile:
                tile.load()
                for _idx, tp, y1, y2 in group_items:
                    tile.crop((0, y1 - top, width, y2 - top)).save(tp, format="PNG", compress_level=compress_level)

        with ThreadPoolExecutor(max_workers=min(6, max(1, len(by_tile) + len(multi_tile)))) as pool:
            futs = [pool.submit(_save_tile_group, ti, g) for ti, g in by_tile.items()]
            for idx, tp in multi_tile:
                futs.append(pool.submit(lambda i=idx, p=tp: self.slice(i).save(p, format="PNG", compress_level=compress_level)))
            for fut in futs:
                fut.result()


def _safe_tile_windows(group, width, *, skipped_indices=None, suppressed_owners=None):
    """Partition only at core boundaries with no dependent lettering across them."""
    if not group:
        raise ValueError("Empty global seam group")
    ordered = sorted(group, key=lambda pair: int(pair[1]["stitch_core"]["core_source_y1"]))
    height = int(ordered[0][1]["stitch_core"]["source_height"])
    if width * height <= _MAX_GLOBAL_PIXELS:
        return [(ordered, (0, height, 0))]
    maximum_height = _MAX_GLOBAL_PIXELS // width
    if maximum_height <= 0:
        raise ValueError("Source width exceeds global raster allocation budget")
    centres, boundaries = {}, [0]
    for seq, (index, page) in enumerate(ordered):
        core = page["stitch_core"]
        a, b = int(core["core_source_y1"]), int(core["core_source_y2"])
        if (a != boundaries[-1] or not a < b <= height or int(core["source_height"]) != height
                or int(page.get("slice_index", seq)) != seq):
            raise ValueError("Invalid source core ordering or offset")
        boundaries.append(b)
        centres[index] = (a+b)//2
    if boundaries[-1] != height:
        raise ValueError("Missing source core pixels")

    forbidden = []
    if skipped_indices is None:
        skipped_indices = {index for index, page in ordered if page.get("skipped")}
    if suppressed_owners is None:
        suppressed_owners = _collect_suppressed_owners(ordered, skipped_indices)
    for index, page in ordered:
        if index in skipped_indices:
            continue
        offset = int(page["stitch_core"]["source_y1"])
        centre = centres[index]
        refs = set()
        active = [o for o in page.get("text_objects") or []
                  if isinstance(o, dict) and not _is_suppressed_object(page, o)]
        for obj in active:
            owner_key = _parse_seam_owner(obj)
            if owner_key is not None:
                if owner_key[0] in skipped_indices or owner_key in suppressed_owners:
                    continue
                owner_centre = centres.get(owner_key[0])
                if owner_centre is None:
                    raise ValueError("Seam mirror has no tile owner")
                forbidden.append((min(centre, owner_centre), max(centre, owner_centre)))
            refs.update(source_box_ids(obj))
            for field_name in ("region", "auto_geometry", "letter_bounds", "ocr_text_region"):
                region = obj.get(field_name)
                if isinstance(region, dict):
                    a, b = int(region["y1"])+offset, int(region["y2"])+offset
                    forbidden.append((min(centre, a-8), max(centre, b+8)))
            mask = obj.get("bubble_mask")
            if isinstance(mask, dict) and isinstance(mask.get("bbox"), (list, tuple)) and len(mask["bbox"]) == 4:
                a,b = int(mask["bbox"][1])+offset, int(mask["bbox"][3])+offset
                forbidden.append((min(centre, a-8), max(centre, b+8)))
        for box in page.get("boxes") or []:
            if (isinstance(box, dict) and not box.get("removed")
                    and (str(box.get("id")) in refs or not box.get("overlap_context_only"))):
                a,b = int(box["y1"])+offset, int(box["y2"])+offset
                forbidden.append((min(centre, a-8), max(centre, b+8)))
        for region in page_preserve_regions(page):
            a,b = int(region["y1"])+offset, int(region["y2"])+offset
            forbidden.append((min(centre, a), max(centre, b)))

    safe = [i for i, cut in enumerate(boundaries) if i in (0, len(boundaries)-1)
            or not any(a < cut < b for a,b in forbidden)]
    windows = []
    start = 0
    while start < len(ordered):
        choices = [end for end in safe if end > start and boundaries[end]-boundaries[start] <= maximum_height]
        if not choices:
            raise ValueError("A connected lettering component exceeds the global raster budget; cannot split safely")
        end = max(choices)
        windows.append((ordered[start:end], (boundaries[start], boundaries[end], start)))
        start = end
    return windows


def _copy_colors(colors):
    return {str(collection): dict(profiles) for collection, profiles in (colors or {}).items()
            if isinstance(profiles, dict)}


def render_global_once(key,group,open_image,render,metadata_sink=None):
    if not group:
        raise ValueError("Empty global seam group")
    with _cache_lock:
        failed = _FAILURE_CACHE.get(key)
        if failed is not None and time.monotonic() - failed[0] < _FAILURE_TTL_S:
            raise OSError(f"Global seam render recently failed: {failed[1]}")
        if key in _GLOBAL_RASTER_CACHE:
            raster = _GLOBAL_RASTER_CACHE[key]
            _GLOBAL_RASTER_CACHE.move_to_end(key)
            if metadata_sink is not None:
                # A cache hit skips the render callback; refill the sink from the
                # raster so font and colour metadata still reach the commit.
                metadata_sink["resolved_fonts"] = copy.deepcopy(raster.resolved_fonts)
                metadata_sink["source_colors"] = _copy_colors(raster.source_colors)
            return raster
        page = group[0][1]
        sample = open_image(page["original"], True)
        width = sample.width
        del sample
        skipped_indices = {index for index, item in group if item.get("skipped")}
        suppressed_owners = _collect_suppressed_owners(group, skipped_indices)
        windows = _safe_tile_windows(
            group, width, skipped_indices=skipped_indices, suppressed_owners=suppressed_owners
        )
        if len(windows) > 1:
            from app.config import cache_dir
            tile_root = cache_dir() / "global-seam-tiles"
            tile_root.mkdir(parents=True, exist_ok=True)
            storage = tempfile.TemporaryDirectory(prefix="manga-global-seam-", dir=tile_root)
            ranges, aliases, issues, skipped, accepted, fonts, colors, tiles = {}, {}, {}, [], set(), {}, {}, []
            try:
                for sequence, (items, window) in enumerate(windows):
                    clean, raw, synthetic, local_ranges, local_aliases = build_global_inputs(
                        items, open_image, window,
                        skipped_indices=skipped_indices,
                        suppressed_owners=suppressed_owners,
                    )
                    if metadata_sink is not None:
                        metadata_sink.clear()
                    local_issues, local_skipped, local_accepted = render(clean, raw, synthetic)
                    ranges.update(local_ranges)
                    aliases.update(local_aliases)
                    issues.update(local_issues)
                    skipped.extend(local_skipped)
                    accepted.update(local_accepted)
                    fonts.update(copy.deepcopy((metadata_sink or {}).get("resolved_fonts") or {}))
                    for collection, profiles in _copy_colors((metadata_sink or {}).get("source_colors")).items():
                        colors.setdefault(collection, {}).update(profiles)
                    path = Path(storage.name) / f"tile-{sequence:04d}.png"
                    clean.save(path, format="PNG", compress_level=1)
                    tiles.append((window[0], window[1], path))
                    del clean, raw, synthetic
                height = windows[-1][1][1]
                result = TiledGlobalRaster((width,height), tuple(ranges.items()), tuple(aliases.items()),
                                           tuple(issues.items()), tuple(skipped), frozenset(accepted),
                                           fonts, colors, tuple(tiles), storage)
                if metadata_sink is not None:
                    metadata_sink["resolved_fonts"] = copy.deepcopy(fonts)
                    metadata_sink["source_colors"] = copy.deepcopy(colors)
                _GLOBAL_RASTER_CACHE[key] = result
                _GLOBAL_RASTER_CACHE.move_to_end(key)
                _evict_raster_cache_unlocked()
                return result
            except Exception as exc:
                storage.cleanup()
                _FAILURE_CACHE[key] = (time.monotonic(), str(exc)[:200])
                raise
        clean,raw,synthetic,ranges,aliases = build_global_inputs(
            group, open_image,
            skipped_indices=skipped_indices,
            suppressed_owners=suppressed_owners,
        )
        try:
            issues,skipped,accepted = render(clean,raw,synthetic)
        except Exception as exc:
            _FAILURE_CACHE[key] = (time.monotonic(), str(exc)[:200])
            raise
        result = GlobalRaster(clean.size,clean.tobytes(),tuple(ranges.items()),
                              tuple(aliases.items()),tuple(issues.items()),tuple(skipped),frozenset(accepted),
                              copy.deepcopy((metadata_sink or {}).get("resolved_fonts") or {}),
                              _copy_colors((metadata_sink or {}).get("source_colors")))
        _GLOBAL_RASTER_CACHE[key] = result
        _GLOBAL_RASTER_CACHE.move_to_end(key)
        _evict_raster_cache_unlocked()
        return result
