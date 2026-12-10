import hashlib
import io
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import synth  # noqa: E402

HF = "https://huggingface.co/datasets"
TILE = 1024

# Blind-spot oversampling ("train đúng chỗ mù", user 2026-11-29): tiles carrying
# eye-verified miss-hunt boxes are emitted OVERLAY_DUP times (original + copies)
# so the retrain trains on the text the base model missed instead of drowning
# those 214 boxes in tens of thousands of easy dialogue boxes.
# TRAIN TILES ONLY: validation must stay natural — never oversample the
# validation split, or best-checkpoint selection would be picked on a val set
# dominated by blind-spot tiles. Realval keeps all 190 heldout tiles exactly
# once (75/190 = 39.5% of them carry blind-spot boxes — that IS the chapter's
# natural composition, not a skew); the heldout synth copies are not duplicated
# either. Measured shares (stage-1b verification, 3807 tiles total): x5 puts
# blind-spot tiles at 6.2% of the train split (235/3805 tile-instances).
OVERLAY_DUP = 5
SFX_ONLY_DUP = 2  # sfx-only overlay tiles repeat less (round-7 rebalance)


def save(root, split, name, image, boxes):
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(root / "images" / split / f"{name}.jpg", quality=random.randint(70, 95))
    w, h = image.size
    rows = [f"0 {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}"
            for a, b, c, d in boxes if c - a > 2 and d - b > 2]
    (root / "labels" / split / f"{name}.txt").write_text("\n".join(rows))


def old_boxes(model, image, conf):
    result = model.predict(image, imgsz=1280, conf=conf, verbose=False)[0]
    return [tuple(int(v) for v in b) for b in result.boxes.xyxy.tolist()]


def load_miss_hunt():
    """Eye-verified boxes the old model missed, keyed by tile name.

    miss_hunt.json sits next to this file (Stage 1a). Each entry is a list of
    {"x1","y1","x2","y2",...} in tile-local pixels. Missing file -> no overlay.
    Returns (overlay, types): overlay maps tile name -> [(x1,y1,x2,y2), ...],
    types maps tile name -> [type, ...] in the same order.
    """
    path = Path(__file__).resolve().parent / "miss_hunt.json"
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text())
    overlay, types = {}, {}
    for name, boxes in data.get("tiles", {}).items():
        overlay[name] = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in boxes]
        types[name] = [b.get("type", "other") for b in boxes]
    return overlay, types


def load_hard_negatives():
    """Round-5 hard negatives: tile-local boxes eye-verified as NOT text.

    hard_negatives.json sits next to this file. Each entry is a list of
    [x1,y1,x2,y2] in tile-local pixels, mined from Space Marine ch1 where
    NEW4/OLD fired on SFX fragments, monster teeth/claws, ammo, insignia,
    armor texture and other art (115 eye-verified FP regions -> 111 tiles,
    170 tile-local boxes). Missing file -> no negatives.
    Returns {tile name: [(x1,y1,x2,y2), ...]}.
    """
    path = Path(__file__).resolve().parent / "hard_negatives.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {name: [tuple(int(v) for v in b) for b in boxes]
            for name, boxes in data.get("tiles", {}).items()}


def overlay_copies(name, has_overlay, sfx_only=False):
    """Tile instance names for one tile: OVERLAY_DUP copies if it carries
    eye-verified blind-spot boxes, else exactly one."""
    if not has_overlay:
        return [name]
    dup = SFX_ONLY_DUP if sfx_only else OVERLAY_DUP
    return [name] + [f"{name}-o{i}" for i in range(1, dup)]


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-9)


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def merge_overlay(old, overlay):
    """Merge eye-verified overlay boxes into old-model boxes.

    An overlay box that overlaps an old box at IoU >= 0.8 is the same text:
    keep only the tighter of the two (the overlay box is hand-tightened).
    Returns (merged, added, replaced).
    """
    merged = list(old)
    added = replaced = 0
    for ob in overlay:
        dup = next((i for i, b in enumerate(merged) if _iou(b, ob) >= 0.8), None)
        if dup is None:
            merged.append(ob)
            added += 1
        elif _area(ob) < _area(merged[dup]):
            merged[dup] = ob
            replaced += 1
    return merged, added, replaced


def _keep_empty(name):
    """Round-3 empty-tile filter (measured 2026-11-30, see REPORT-ROUND3.md):
    38.2% of real train tiles were 'empty' (base model @0.4 saw no text) and
    a 10-tile eye-check found 6/10 contain obvious text (mostly big SFX) —
    the 'empty' label is a false negative more often than a true negative,
    and training on it teaches the model to suppress real text. Keep a
    deterministic ~10% of empties as background negatives (YOLO convention
    0-10% background) via a stable hash of the tile name; drop the rest
    (real tile + its synth copy, which carries the same unlabeled text).
    Overlay tiles are never empty and are never dropped; hard-negative tiles
    (round 5) are never dropped either; realval untouched.
    """
    return int(hashlib.sha256(name.encode()).hexdigest(), 16) % 10 == 0


def tiles(image):
    w, h = image.size
    side = min(w, TILE * 2)
    step = int(side * 0.75)
    for top in range(0, max(1, h - side // 3), step):
        crop = image.crop((0, top, w, min(h, top + side)))
        if np.asarray(crop.convert("L")).std() > 8:
            yield top, crop


def chapters(model, root, plan, stats):
    from app.optimized_pipeline import OptimizedChapterPipeline
    pipeline = OptimizedChapterPipeline()
    overlay, overlay_types = load_miss_hunt()
    hardneg = load_hard_negatives()
    for n, (url, split) in enumerate(plan):
        try:
            pages = pipeline.download_chapter(url, f"ky{n:03d}", workers=2)["pages"]
        except Exception as exc:
            print(f"skip {url}: {exc}", flush=True)
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", url.split("/comics/")[-1].lower()).strip("-")
        for p, page in enumerate(pages):
            path = Path(page["original"])
            image = Image.open(path).convert("RGB")
            for top, crop in tiles(image):
                name = f"{slug}-{p:03d}-{top}"
                boxes = old_boxes(model, crop, 0.4)
                # Round-5 hard negatives: strip any base label overlapping an
                # eye-verified FP region at IoU >= 0.5 (the base labeler itself
                # fires on 2 of these), BEFORE merge_overlay so overlay boxes
                # (whole SFX glyphs / real text on the same tile) are never
                # stripped. Negatives are NOT duplicated (no OVERLAY_DUP):
                # background tiles teach suppression once, not five times.
                negs = hardneg.get(name, [])
                has_neg = bool(negs)
                if has_neg:
                    stats["hardneg_tiles"] = stats.get("hardneg_tiles", 0) + 1
                    stats["hardneg_boxes"] = stats.get("hardneg_boxes", 0) + len(negs)
                    before = len(boxes)
                    boxes = [b for b in boxes
                             if not any(_iou(b, nb) >= 0.5 for nb in negs)]
                    stripped = before - len(boxes)
                    if stripped:
                        stats["hardneg_stripped"] = stats.get("hardneg_stripped", 0) + stripped
                extra = overlay.get(name, [])
                if extra:
                    boxes, added, replaced = merge_overlay(boxes, extra)
                    stats["miss_hunt_added"] = stats.get("miss_hunt_added", 0) + added
                    stats["miss_hunt_replaced"] = stats.get("miss_hunt_replaced", 0) + replaced
                    stats["overlay_tiles"] = stats.get("overlay_tiles", 0) + 1
                    stats["overlay_boxes"] = stats.get("overlay_boxes", 0) + len(extra)
                    by_type = stats.setdefault("overlay_boxes_by_type", {})
                    for t in overlay_types.get(name, []):
                        by_type[t] = by_type.get(t, 0) + 1
                # Held-out chapter goes to "realval": eye-verified real labels.
                # Train chapters unchanged ("train"); synth split stays "synth".
                real, synth_split = ("train", "train") if split == "train" else ("realval", "synth")
                # Blind-spot oversampling, TRAIN tiles only (see OVERLAY_DUP
                # comment): validation tiles are emitted exactly once.
                sfx_only = bool(extra) and bool(overlay_types.get(name)) and \
                    set(overlay_types.get(name)) == {"sfx"}
                names = overlay_copies(name, bool(extra) and split == "train", sfx_only)
                if extra:
                    stats["overlay_copies_total"] = stats.get("overlay_copies_total", 0) + len(names)
                # Round-3 empty-tile filter (train split only): drop tiles whose
                # label would be empty unless the stable hash keeps this one as
                # a background negative. Overlay tiles and realval never reach
                # here empty. The synth copy is dropped with the real tile: it
                # carries the same unlabeled text under its drawn blocks.
                # Round-5: hard-negative tiles are force-kept even when empty
                # (82/111 become empty after stripping) — without this, ~90%
                # of them would be dropped by the filter and the negative
                # signal would never reach training.
                kept = [b for b in boxes if b[2] - b[0] > 2 and b[3] - b[1] > 2]
                if split == "train" and not extra and not kept:
                    stats["empty_total"] = stats.get("empty_total", 0) + 1
                    if has_neg:
                        stats["hardneg_kept_empty"] = stats.get("hardneg_kept_empty", 0) + 1
                        stats["empty_kept"] = stats.get("empty_kept", 0) + 1
                    elif not _keep_empty(name):
                        stats["empty_dropped"] = stats.get("empty_dropped", 0) + 1
                        continue
                    else:
                        stats["empty_kept"] = stats.get("empty_kept", 0) + 1
                drawn, synth_added = synth.draw_blocks(crop, boxes, random.randint(1, 4))
                for inst in names:
                    save(root, real, inst, crop, boxes)
                    save(root, synth_split, f"{inst}-s", drawn, boxes + synth_added)
                    stats[real] = stats.get(real, 0) + 1
                    stats[synth_split] = stats.get(synth_split, 0) + 1


def webtoon(model, root, shard, split, limit, stats):
    import pyarrow.parquet as pq
    url = f"{HF}/jhc90/webtoon_text_inpainting_data/resolve/main/data/train-{shard:05d}-of-00050.parquet"
    local = Path(f"/tmp/webtoon-{shard}.parquet")
    if not local.exists():
        urllib.request.urlretrieve(url, local)
    table = pq.ParquetFile(local)
    count = 0
    for batch in table.iter_batches(batch_size=64, columns=["input_image", "metadata"]):
        for row in batch.to_pylist():
            if count >= limit:
                return
            image = Image.open(io.BytesIO(row["input_image"]["bytes"])).convert("RGB")
            box = tuple(row["metadata"]["bbox"])
            boxes = [b for b in old_boxes(model, image, 0.5) if synth._free(b, [box])] + [box]
            save(root, split, f"webtoon-{shard}-{count:05d}", image, boxes)
            count += 1
            stats[split] = stats.get(split, 0) + 1
    local.unlink()


def totaltext(root, stats):
    base = f"{HF}/yunusserhat/Total-Text-Dataset/resolve/main"
    names = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/yunusserhat/Total-Text-Dataset"))["siblings"]
    for item in names:
        path = item["rfilename"]
        if not re.fullmatch(r"Images/Test/img\d+\.(jpg|JPG)", path):
            continue
        stem = path.rsplit("/", 1)[1].split(".")[0]
        try:
            gt = urllib.request.urlopen(f"{base}/txt_format/Test/poly_gt_{stem}.txt").read().decode()
            image = Image.open(io.BytesIO(urllib.request.urlopen(f"{base}/{path}").read())).convert("RGB")
        except Exception:
            continue
        boxes = []
        for line in gt.splitlines():
            xs = [int(v) for v in re.findall(r"-?\d+", (re.search(r"x: \[\[(.*?)\]\]", line) or [None, ""])[1])]
            ys = [int(v) for v in re.findall(r"-?\d+", (re.search(r"y: \[\[(.*?)\]\]", line) or [None, ""])[1])]
            if xs and ys and "#" not in (re.search(r"transcriptions: \[u?'(.*?)'\]", line) or [None, "#"])[1]:
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
        if boxes:
            save(root, "art", f"tt-{stem}", image, boxes)
            stats["art"] = stats.get("art", 0) + 1


def main(weights, out, plan_file):
    from ultralytics import YOLO
    random.seed(0)
    root, stats = Path(out), {}
    model = YOLO(weights)
    plan = json.loads(Path(plan_file).read_text())
    chapters(model, root, [(c["url"], c["split"]) for c in plan["chapters"]], stats)
    for shard, split, limit in plan["webtoon"]:
        webtoon(model, root, shard, split, limit, stats)
    totaltext(root, stats)
    (root / "data.yaml").write_text(
        f"path: {root.resolve()}\ntrain: images/train\n"
        "# val is held-out REAL text with eye-verified labels (miss-hunt), not synthetic:\n"
        "# the best checkpoint must be picked on real verified text, not drawn blocks.\n"
        "val: images/realval\nnames:\n  0: text\n")
    (root / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
