#!/usr/bin/env python3
"""Moji RF-DETR -> Kiuyha distillation labeling (GitHub runner only).

Teacher contract (2026-12-28): Moji sliced coverage 61/90, SFX 12/26,
dialogue 2/20, precision 0.174, single/small 0/13. Its boxes are
CONTAINERS, so a raw Moji box must never enter training. Moji only
proposes an ROI; the training box is the tight bbox of CTD letter-mask
ink inside that ROI, after removing ink already covered by existing
labels. Candidates that cannot be tightened are dropped (or, when the
mask is essentially empty at high teacher confidence, mined as hard
negatives). Kiuyha dataset is single-class (0: text); Moji class is
kept only for filtering/statistics.

Subcommands: shard | merge | apply | timing | selftest
"""
import argparse, hashlib, json, math, os, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["bubble", "box", "diegetic", "free", "sfx"]
# Stricter than Moji 'recommended' 0.25: precision was 0.174 sliced.
THRESHOLDS = {"sfx": 0.35, "free": 0.40, "bubble": 0.45, "box": 0.45, "diegetic": 0.60}
CLASS_WEIGHT = {"sfx": 1.20, "free": 1.10, "bubble": 1.0, "box": 1.0, "diegetic": 0.80}
BANNED_TOKENS = ("audit", "wudang", "7031f67e", "68c64ed5")  # eval/unseen, never teacher input
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CTD_INK_THRESHOLD = 0.30  # app knob mask.ink_threshold default


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, ua)


def cover(inner, outer):
    """Fraction of `inner` area covered by `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1) / max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def chapter_of(name):
    return Path(name).stem.split("_")[0]


def list_images(data_dir, split):
    d = Path(data_dir) / "images" / split
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


def read_labels(data_dir, split, stem, w, h):
    p = Path(data_dir) / "labels" / split / (stem + ".txt")
    boxes = []
    if p.exists():
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(x) for x in t[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def size_bucket(box):
    w, h = box[2] - box[0], box[3] - box[1]
    if max(w, h) <= 64:
        return "single_small"
    if max(w, h) <= 128:
        return "small"
    if max(w, h) <= 256:
        return "medium"
    return "large"


def priority(cand):
    # v2: NO tiny-box bonus. v1 bonus + fragment clusters filled the cap
    # with ink fragments (median 28x27, tight_ratio median 0.011).
    w, h = cand["box"][2] - cand["box"][0], cand["box"][3] - cand["box"][1]
    bonus = 1.10 if 32 <= max(w, h) <= 160 else 0.95 if max(w, h) > 256 else 1.0
    return cand["score"] * CLASS_WEIGHT[cand["label"]] * bonus


# ------------------------------------------------------------------ models
class Moji:
    """adambarbato/moji-detect-rfdetr ONNX, Apache-2.0, 704x704 direct square."""

    def __init__(self, path):
        import numpy as np, onnxruntime as ort
        self.np = np
        so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)

    def raw(self, img_bgr):
        import cv2
        np = self.np
        h, w = img_bgr.shape[:2]
        rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (704, 704),
                         interpolation=cv2.INTER_LINEAR)
        x = ((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None] - self.mean) / self.std
        dets, logits = self.sess.run(None, {"input": x.astype(np.float32)})
        probs = 1 / (1 + np.exp(-np.clip(logits[0], -60, 60)))
        out = []
        for i in range(dets.shape[1]):
            cx, cy, bw, bh = (float(v) for v in dets[0][i])
            box = [max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h),
                   min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)]
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            for c, label in enumerate(LABELS):
                s = float(probs[i, c])
                if s >= THRESHOLDS[label]:
                    out.append({"box": box, "score": s, "label": label})
        return out

    def sliced(self, img_bgr):
        """Prior rig geometry: window max(900, W*4/3), 25% overlap, NMS 0.60."""
        h, w = img_bgr.shape[:2]
        win = max(900, w * 4 // 3); step = int(win * 0.75)
        if h <= win:
            spans = [(0, h)]
        else:
            ys = list(range(0, h - win + 1, step))
            if ys[-1] != h - win:
                ys.append(h - win)
            spans = [(y, y + win) for y in ys]
        cand = []
        for y1, y2 in spans:
            for d in self.raw(img_bgr[y1:y2]):
                b = d["box"]
                cand.append({"box": [b[0], b[1] + y1, b[2], b[3] + y1],
                             "score": d["score"], "label": d["label"]})
        cand.sort(key=lambda d: -d["score"])
        kept = []
        for d in cand:
            if all(iou(d["box"], k["box"]) < 0.60 for k in kept):
                kept.append(d)
        return kept, len(spans)


class Ctd:
    """Repo models/ctd_seg.onnx raw letter-probability (app _prob scale=1)."""

    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def prob(self, img_bgr):
        import cv2, numpy as np
        h, w = img_bgr.shape[:2]
        scale = 1.5 if max(h, w) < 256 else 1.0
        im = img_bgr
        if scale != 1.0:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ih, iw = im.shape[:2]
        im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64, cv2.BORDER_REPLICATE)
        x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        p = self.sess.run(None, {self.input_name: x})[0]
        p = p[0, 0] if p.ndim == 4 else p[0]
        p = p[:ih, :iw]
        if scale != 1.0:
            p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        return p


def tighten(mask, roi, old_boxes, img_w, img_h):
    """Tight boxes from letter-mask ink in ROI, minus ink of old labels.

    mask: bool array over the ROI crop (roi = [x1,y1,x2,y2] in image px).
    Returns list of dicts {box, ink_px, ink_density}.
    """
    import cv2, numpy as np
    ox, oy = roi[0], roi[1]
    m = mask.astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    heights = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8:  # speckle
            continue
        cx, cy = ox + cent[i][0], oy + cent[i][1]
        comp = [ox + x, oy + y, ox + x + w, oy + y + h]
        # Ink belonging to an existing label is not a new positive.
        if any((b[0] - 6 <= cx <= b[2] + 6 and b[1] - 6 <= cy <= b[3] + 6)
               or cover(comp, b) > 0.30 for b in old_boxes):
            continue
        keep[lab == i] = 1
        heights.append(h)
    if not keep.any():
        return []
    # v2 clustering: kernel scaled to ROI so letters/words/lines merge
    # into one text block instead of per-stroke fragments.
    roi_min = min(roi[2] - roi[0], roi[3] - roi[1])
    k = int(min(45, max(15, round(roi_min / 10)))) | 1
    dilated = cv2.dilate(keep, np.ones((k, k), np.uint8))
    n2, lab2 = cv2.connectedComponents(dilated, connectivity=8)
    out = []
    roi_area = max(1.0, (roi[2] - roi[0]) * (roi[3] - roi[1]))
    for i in range(1, n2):
        ys, xs = np.nonzero((lab2 == i) & (keep > 0))
        if len(xs) < 120:
            continue
        x1, x2 = ox + xs.min() - 3, ox + xs.max() + 4
        y1, y2 = oy + ys.min() - 3, oy + ys.max() + 4
        box = [float(max(0, x1)), float(max(0, y1)),
               float(min(img_w, x2)), float(min(img_h, y2))]
        bw, bh = box[2] - box[0], box[3] - box[1]
        if bw < 20 or bh < 20 or bw * bh < 600:
            continue  # ink fragment, not a text box (v1 poison)
        if bw / max(1.0, bh) > 12 or bh / max(1.0, bw) > 12:
            continue
        density = len(xs) / max(1.0, bw * bh)
        if density < 0.04 or density > 0.85:  # empty / solid fill (bubble, panel)
            continue
        if bw * bh > 0.90 * img_w * img_h or bw * bh / roi_area < 0.03:
            continue
        # Any overlap with an old label expanded 10px = fragment of that
        # label's ink spilling outside its box (v1 overlay evidence).
        if any(box[0] < b[2] + 10 and box[2] > b[0] - 10
               and box[1] < b[3] + 10 and box[3] > b[1] - 10 for b in old_boxes):
            continue
        out.append({"box": box, "ink_px": int(len(xs)),
                    "ink_density": round(float(density), 4),
                    "tight_ratio": round(float(bw * bh / roi_area), 4)})
    return out


# ------------------------------------------------------------------ shard
def cmd_shard(a):
    import cv2
    data = Path(a.data_dir)
    train = list_images(data, "train")
    val_chapters = {chapter_of(p.name) for p in list_images(data, "val")}
    moji, ctd = Moji(a.moji), Ctd(a.ctd)
    mine = [p for i, p in enumerate(train) if i % a.num_shards == a.shard]
    counts = Counter(); rows = []
    t0 = time.time()
    for idx, path in enumerate(mine):
        if any(tok in path.name for tok in BANNED_TOKENS) or chapter_of(path.name) in val_chapters:
            counts["excluded_leak_guard"] += 1
            continue
        img = cv2.imread(str(path))
        if img is None:
            counts["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        old = read_labels(data, "train", path.stem, w, h)
        rois, n_slices = moji.sliced(img)
        counts["images"] += 1; counts["slices"] += n_slices; counts["rois"] += len(rois)
        for roi in rois:
            rb = roi["box"]
            if (rb[2] - rb[0]) * (rb[3] - rb[1]) > 0.85 * w * h:
                counts["roi_whole_image"] += 1
                continue
            x1, y1 = int(max(0, rb[0] - 6)), int(max(0, rb[1] - 6))
            x2, y2 = int(min(w, rb[2] + 6)), int(min(h, rb[3] + 6))
            prob = ctd.prob(img[y1:y2, x1:x2])
            mask = prob > CTD_INK_THRESHOLD
            ink_frac = float(mask.mean()) if mask.size else 0.0
            cands = tighten(mask, [x1, y1, x2, y2], old, w, h)
            # A bubble/box ROI whose ink bbox is the whole ROI was not
            # tightened at all: container in disguise, drop it.
            cands = [c for c in cands
                     if not (roi["label"] in ("bubble", "box") and c["tight_ratio"] > 0.95)]
            for c in cands:
                # v3 role-noise filter: v4 dataset excluded purple
                # watermark/credits (purple-frac > 0.30, HSV H125-165
                # S>70 V>40, eye-checked); v2 overlay re-added
                # ASURASCANS watermark boxes (~3/24 sample).
                bx1, by1, bx2, by2 = (int(v) for v in c["box"])
                crop = img[max(0, by1):by2, max(0, bx1):bx2]
                if crop.size:
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    purple = ((hsv[:, :, 0] >= 125) & (hsv[:, :, 0] <= 165)
                              & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 40)).mean()
                    if purple > 0.30:
                        counts["rejected_purple_watermark"] += 1
                        continue
                rows.append({"kind": "pos", "image": path.name, "w": w, "h": h,
                             "box": [round(v, 1) for v in c["box"]],
                             "roi": [round(v, 1) for v in rb],
                             "label": roi["label"], "score": round(roi["score"], 4),
                             "ink_density": c["ink_density"], "tight_ratio": c["tight_ratio"]})
                counts["pos_candidates"] += 1
            if not cands:
                counts["roi_no_new_ink"] += 1
                # Hard negative: teacher confident, letter mask ~empty,
                # and the region does not cover an existing label.
                if (roi["score"] >= 0.55 and ink_frac < 0.003
                        and rb[2] - rb[0] >= 96 and rb[3] - rb[1] >= 96
                        and all(cover(b, rb) < 0.05 for b in old)):
                    rows.append({"kind": "hn", "image": path.name, "w": w, "h": h,
                                 "box": [round(v, 1) for v in rb], "roi": [round(v, 1) for v in rb],
                                 "label": roi["label"], "score": round(roi["score"], 4),
                                 "ink_frac": round(ink_frac, 5)})
                    counts["hn_candidates"] += 1
        if (idx + 1) % 100 == 0:
            print(f"shard {a.shard}: {idx+1}/{len(mine)} {counts} "
                  f"{time.time()-t0:.0f}s", flush=True)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meta = {"shard": a.shard, "num_shards": a.num_shards, "counts": dict(counts),
            "seconds": round(time.time() - t0, 1)}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print("SHARD DONE", json.dumps(meta), flush=True)


# ------------------------------------------------------------------ merge
def md5_of(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_merge(a):
    import cv2
    data = Path(a.data_dir)
    train, val = list_images(data, "train"), list_images(data, "val")
    train_by_name = {p.name: p for p in train}
    # Base label census (needs image sizes; use PIL header only).
    from PIL import Image
    old_pos = val_pos = 0; old_boxes = {}
    for split, imgs in (("train", train), ("val", val)):
        for p in imgs:
            with Image.open(p) as im:
                w, h = im.size
            boxes = read_labels(data, split, p.stem, w, h)
            if split == "train":
                old_pos += len(boxes); old_boxes[p.name] = boxes
            else:
                val_pos += len(boxes)
    rows, shard_meta = [], []
    for f in sorted(Path(a.shards).rglob("*.jsonl")):
        rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        mf = Path(str(f) + ".meta.json")
        if mf.exists():
            shard_meta.append(json.loads(mf.read_text()))
    pos = [r for r in rows if r["kind"] == "pos"]
    hn = [r for r in rows if r["kind"] == "hn"]
    # Cross-shard / within-image dedup of tightened boxes.
    pos.sort(key=lambda r: -priority(r))
    kept, per_image_boxes = [], defaultdict(list)
    for r in pos:
        if r["image"] not in train_by_name:
            continue
        if any(iou(r["box"], b) >= 0.50 for b in per_image_boxes[r["image"]]):
            continue
        if any(iou(r["box"], b) >= 0.50 for b in old_boxes.get(r["image"], [])):
            continue
        kept.append(r); per_image_boxes[r["image"]].append(r["box"])
    # Cap: Moji positives <= 30% of final positives; <=3/image; chapter cap.
    cap = int(0.15 / 0.85 * old_pos)  # v2: 15% of final, well under 30% ceiling
    chapter_cap = max(40, int(0.10 * cap))
    added, per_img, per_ch = [], Counter(), Counter()
    for r in kept:
        if len(added) >= cap:
            break
        ch = chapter_of(r["image"])
        if per_img[r["image"]] >= 2 or per_ch[ch] >= chapter_cap:
            continue
        added.append(r); per_img[r["image"]] += 1; per_ch[ch] += 1
    # Hard negatives: <=8% of train images, <=1/image, highest conf first.
    hn.sort(key=lambda r: -r["score"])
    hn_cap = min(200, int(0.08 * len(train)))
    hn_kept, hn_img = [], set()
    for r in hn:
        if len(hn_kept) >= hn_cap:
            break
        if r["image"] in hn_img or r["image"] not in train_by_name:
            continue
        hn_kept.append(r); hn_img.add(r["image"])
    # Leak checks.
    train_ch = {chapter_of(p.name) for p in train}
    val_ch = {chapter_of(p.name) for p in val}
    name_overlap = {p.name for p in train} & {p.name for p in val}
    train_hashes = {md5_of(p) for p in train}
    val_hashes = {md5_of(p) for p in val}
    final_ratio = len(added) / max(1, old_pos + len(added))
    stats = {
        "base": {"train_images": len(train), "val_images": len(val),
                 "train_positives_old": old_pos, "val_positives": val_pos,
                 "train_chapters": len(train_ch), "val_chapters": len(val_ch)},
        "teacher": {"shards": shard_meta,
                    "images_processed": sum(m["counts"].get("images", 0) for m in shard_meta),
                    "rois": sum(m["counts"].get("rois", 0) for m in shard_meta),
                    "pos_candidates_raw": len(pos), "pos_after_dedup": len(kept),
                    "hn_candidates_raw": len(hn)},
        "added": {"count": len(added), "cap_15pct": cap,
                  "ratio_of_final_positives": round(final_ratio, 4),
                  "by_moji_class": dict(Counter(r["label"] for r in added)),
                  "sfx": sum(1 for r in added if r["label"] == "sfx"),
                  "by_size": dict(Counter(size_bucket(r["box"]) for r in added)),
                  "single_small": sum(1 for r in added if size_bucket(r["box"]) == "single_small"),
                  "images_touched": len(per_img),
                  "tight_ratio_median": round(statistics.median(
                      [r["tight_ratio"] for r in added]), 4) if added else None,
                  "score_median": round(statistics.median(
                      [r["score"] for r in added]), 4) if added else None,
                  "w_median": round(statistics.median(
                      [r["box"][2] - r["box"][0] for r in added]), 1) if added else None,
                  "h_median": round(statistics.median(
                      [r["box"][3] - r["box"][1] for r in added]), 1) if added else None,
                  "fragment_share_maxdim_le32": round(
                      sum(1 for r in added if max(r["box"][2] - r["box"][0],
                          r["box"][3] - r["box"][1]) <= 32) / max(1, len(added)), 4)},
        "hard_negatives": {"count": len(hn_kept), "cap": hn_cap,
                           "by_moji_class": dict(Counter(r["label"] for r in hn_kept))},
        "leak": {"chapter_overlap": sorted(train_ch & val_ch),
                 "filename_overlap": sorted(name_overlap),
                 "content_hash_overlap": len(train_hashes & val_hashes),
                 "added_images_not_in_train": sum(1 for r in added if r["image"] not in train_by_name),
                 "val_modified": False},
    }
    # Delta + HN crops + overlays.
    delta = Path(a.out); (delta / "hn").mkdir(parents=True, exist_ok=True)
    (delta / "overlays").mkdir(exist_ok=True)
    hn_records = []
    for i, r in enumerate(hn_kept):
        img = cv2.imread(str(train_by_name[r["image"]]))
        x1, y1, x2, y2 = (int(v) for v in r["box"])
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size == 0:
            continue
        fname = f"{Path(r['image']).stem}__hn{i}.jpg"
        cv2.imwrite(str(delta / "hn" / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        hn_records.append({"file": fname, "source_image": r["image"], "box": r["box"],
                           "label": r["label"], "score": r["score"]})
    stats["hard_negatives"]["count"] = len(hn_records)
    import random as _random
    overlay_pool = list(added); _random.Random(0).shuffle(overlay_pool)
    seen_img, n_overlay = set(), 0
    for r in overlay_pool:
        if n_overlay >= 24 or r["image"] in seen_img:
            continue
        seen_img.add(r["image"])
        img = cv2.imread(str(train_by_name[r["image"]]))
        if img is None:
            continue
        for b in old_boxes.get(r["image"], []):
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 2)
        for rr in [x for x in added if x["image"] == r["image"]]:
            cv2.rectangle(img, (int(rr["roi"][0]), int(rr["roi"][1])),
                          (int(rr["roi"][2]), int(rr["roi"][3])), (0, 220, 220), 1)
            cv2.rectangle(img, (int(rr["box"][0]), int(rr["box"][1])),
                          (int(rr["box"][2]), int(rr["box"][3])), (0, 0, 255), 3)
            cv2.putText(img, f"{rr['label']} {rr['score']:.2f}",
                        (int(rr["box"][0]), max(14, int(rr["box"][1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        scale = min(1.0, 1000 / max(img.shape[:2]))
        if scale < 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale)
        cv2.imwrite(str(delta / "overlays" / f"overlay_{n_overlay:02d}_{Path(r['image']).stem}.jpg"),
                    img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        n_overlay += 1
    stats["overlays"] = n_overlay
    (delta / "delta.json").write_text(json.dumps(
        {"added": added, "hn": hn_records, "stats": stats}, indent=1))
    (delta / "stats.json").write_text(json.dumps(stats, indent=1))
    md = ["## Moji distill dataset stats (gate before train)", "",
          f"- base train/val images: {len(train)}/{len(val)}; old positives "
          f"train {old_pos}, val {val_pos}",
          f"- teacher images processed: {stats['teacher']['images_processed']}, "
          f"ROIs {stats['teacher']['rois']}, pos raw {len(pos)} -> dedup {len(kept)}",
          f"- ADDED Moji-tightened positives: {len(added)} "
          f"({final_ratio:.1%} of final, cap {cap}); by class "
          f"{stats['added']['by_moji_class']}; by size {stats['added']['by_size']}; "
          f"SFX {stats['added']['sfx']}, single/small {stats['added']['single_small']}",
          f"- hard negatives: {len(hn_records)} (cap {hn_cap})",
          f"- leak: chapter overlap {stats['leak']['chapter_overlap']}, "
          f"filename overlap {len(name_overlap)}, hash overlap "
          f"{stats['leak']['content_hash_overlap']}, val modified: no",
          f"- tight_ratio median {stats['added']['tight_ratio_median']} "
          f"(1.0 would mean container passed through); w/h median "
          f"{stats['added']['w_median']}x{stats['added']['h_median']}; "
          f"fragment share (maxdim<=32) {stats['added']['fragment_share_maxdim_le32']}", ""]
    (delta / "stats.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a").write("\n".join(md) + "\n")
    # Gate: fail loud, train job must not start on a meaningless delta.
    problems = []
    if stats["teacher"]["images_processed"] < 0.98 * len(train):
        problems.append("teacher did not process >=98% of train images")
    if len(added) < 80:
        problems.append(f"added positives {len(added)} < 80")
    if stats["added"]["sfx"] < 20:
        problems.append(f"added SFX {stats['added']['sfx']} < 20")
    if final_ratio > 0.30:
        problems.append("Moji ratio > 30%")
    # v2 anti-fragment eye-gate proxies (v1: tight_ratio med 0.011,
    # 49% maxdim<=32, w/h med 28x27 -> poison, train cancelled).
    if (stats["added"]["tight_ratio_median"] or 0) < 0.05:
        problems.append(f"tight_ratio median {stats['added']['tight_ratio_median']} < 0.05 (fragment clusters)")
    if stats["added"]["fragment_share_maxdim_le32"] > 0.15:
        problems.append(f"fragment share {stats['added']['fragment_share_maxdim_le32']} > 0.15")
    if (stats["added"]["w_median"] or 0) < 24 or (stats["added"]["h_median"] or 0) < 24:
        problems.append(f"w/h median {stats['added']['w_median']}x{stats['added']['h_median']} < 24")
    if stats["leak"]["chapter_overlap"] or name_overlap or stats["leak"]["content_hash_overlap"]:
        problems.append("train/val leak detected")
    if problems:
        print("STATS GATE FAIL:", problems, flush=True)
        sys.exit(2)
    print("STATS GATE PASS", flush=True)


# ------------------------------------------------------------------ apply
def cmd_apply(a):
    import shutil
    data, delta = Path(a.data_dir), Path(a.delta)
    d = json.loads((delta / "delta.json").read_text())
    by_image = defaultdict(list)
    for r in d["added"]:
        by_image[r["image"]].append(r)
    for name, rows in by_image.items():
        stem = Path(name).stem
        lp = data / "labels" / "train" / (stem + ".txt")
        lines = []
        for r in rows:
            w, h, b = r["w"], r["h"], r["box"]
            cx, cy = (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h
            bw, bh = (b[2] - b[0]) / w, (b[3] - b[1]) / h
            assert all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh)), (name, r)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        with lp.open("a") as f:
            f.write("\n".join(lines) + "\n")
    for r in d["hn"]:
        shutil.copy(delta / "hn" / r["file"], data / "images" / "train" / r["file"])
        (data / "labels" / "train" / (Path(r["file"]).stem + ".txt")).write_text("")
    n_train = len(list_images(data, "train")); n_val = len(list_images(data, "val"))
    expect = d["stats"]["base"]["train_images"] + len(d["hn"])
    print(f"APPLIED added={len(d['added'])} hn={len(d['hn'])} "
          f"train_images={n_train} (expect {expect}) val_images={n_val}", flush=True)
    assert n_train == expect and n_val == d["stats"]["base"]["val_images"]


# ------------------------------------------------------------------ timing
def cmd_timing(a):
    import numpy as np, onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(a.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [1, 3, a.imgsz, a.imgsz]
    x = np.zeros(shape, np.float32)
    for _ in range(2):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(10):
        t = time.perf_counter(); sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t) * 1000)
    print(f"CPU timing {Path(a.onnx).name}: raw forward {a.imgsz}x{a.imgsz}, 4 threads, "
          f"mean {statistics.mean(ts):.1f}ms median {statistics.median(ts):.1f}ms "
          f"min {min(ts):.1f} max {max(ts):.1f} (n=10, dummy input; app sliced "
          f"timing is in the embedded-eval log)", flush=True)


def cmd_selftest(a):
    assert abs(iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1) < 1e-9
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    assert cover([2, 2, 8, 8], [0, 0, 10, 10]) == 1
    assert size_bucket([0, 0, 40, 20]) == "single_small"
    assert chapter_of("abc123_001_box_x_1_2.jpg") == "abc123"
    # cap math: added <= 30% of final
    old = 1000; cap = int(0.30 / 0.70 * old)
    assert cap / (old + cap) <= 0.30
    try:
        import cv2, numpy as np
    except ImportError:
        print("SELFTEST PASS (pure; cv2 absent, tighten not exercised)")
        return
    mask = np.zeros((200, 300), bool)
    mask[20:60, 20:120] = True    # old-labelled ink
    mask[120:175, 180:270] = True  # novel ink
    out = tighten(mask, [0, 0, 300, 200], [[15, 15, 125, 65]], 300, 200)
    assert len(out) == 1, out
    b = out[0]["box"]
    assert b[0] >= 170 and b[1] >= 110, b  # tight around novel ink only
    frag = np.zeros((200, 300), bool); frag[30:48, 130:148] = True
    assert tighten(frag, [0, 0, 300, 200], [[15, 15, 125, 65]], 300, 200) == []  # fragment next to old label
    solid = np.ones((100, 100), bool)
    assert tighten(solid, [0, 0, 100, 100], [], 100, 100) == []  # solid fill rejected
    print("SELFTEST PASS (pure + tighten)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shard"); s.add_argument("--data-dir", required=True)
    s.add_argument("--moji", required=True); s.add_argument("--ctd", required=True)
    s.add_argument("--shard", type=int, required=True)
    s.add_argument("--num-shards", type=int, required=True); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_shard)
    m = sub.add_parser("merge"); m.add_argument("--data-dir", required=True)
    m.add_argument("--shards", required=True); m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_merge)
    ap_ = sub.add_parser("apply"); ap_.add_argument("--data-dir", required=True)
    ap_.add_argument("--delta", required=True); ap_.set_defaults(fn=cmd_apply)
    t = sub.add_parser("timing"); t.add_argument("--onnx", required=True)
    t.add_argument("--imgsz", type=int, default=1280); t.set_defaults(fn=cmd_timing)
    st = sub.add_parser("selftest"); st.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
