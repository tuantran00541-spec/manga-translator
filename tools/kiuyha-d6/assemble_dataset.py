"""Assemble Kiuyha D6-leg training datasets (arms: real / mix / synth).

Sources
  real  : darkmix6 (release kiuyha-darkmix6-v1) FILTERED of every P0
          holdout series. darkmix6 contamination found by manifest audit
          (2026-12-15): wudang 106, ch124 86 (dark-ch124), sm 136
          (dark-sm), surv/chc/cha audit tiles 52/19/9 (bal-audit-*),
          surviving-the-game-as-a-barbarian 128 (bal-act + darkrep;
          treated as the P0 `surv` series - conservative), mta 3
          (neg-r7-mta). Total drop 539 / keep 658 train + 45 val (nano).
  mine  : H3 S0-disagreement clusters, kowloon only (wudang 846 clusters
          are P0 holdout and are excluded from training). Split against
          gt604 kowloon GT: 131 hard positives (cluster on GT text),
          153 candidate hard negatives (no GT overlap), 1 ambiguous.
          Candidate negatives must also pass: crop intersects no GT text
          box, and (when --ctd-onnx given) CTD prob>0.5 fraction inside
          the cluster box <= 2%.
  d6    : Worker A D6 dataset (YOLO layout or manifest layout, see
          load_d6). Positives carry exact frame boxes; negatives are
          text-free pattern tiles. Series manifest must not intersect
          the P0 holdout set (asserted).

Arms
  real  : filtered darkmix6 only.
  mix   : real + D6 positives + H3 hard-positive crops + hard negatives
          (60% real H3 crops / 40% D6 patterns by instance count).
          Negative instances target --target-ratio x positive images
          (default 0.6, inside the 1:2..1:1 band). Per-family repeat
          weight = 1 + fp_f/max_fp in [1,2], where fp_f is the measured
          false-positive contribution of the family under the production
          nextleg detector (detections at conf>=0.25 on the family's
          negative tiles).
  synth : D6 positives + D6 pattern negatives only (no real data).
          Fails loud when D6 positives < 200.

Outputs: YOLO dataset dir + manifest.json (series list, holdout
intersection asserted empty, per-source/family counts, realized
neg:pos ratio) + eye/ contact sheets for the decisive crops.
"""
import argparse
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HOLDOUT = {"wudang", "ch124", "villainous", "kunon", "busybody",
           "surv", "chc", "cha", "mta", "sm"}

DROP_RULES = [
    (re.compile(r"^wudang6?-"), "wudang"),
    (re.compile(r"^dark-ch124-"), "ch124"),
    (re.compile(r"^dark-sm-"), "sm"),
    (re.compile(r"bal-audit-surv-"), "surv"),
    (re.compile(r"bal-audit-chc-"), "chc"),
    (re.compile(r"bal-audit-cha-"), "cha"),
    (re.compile(r"surviving-the-game-as-a-barbarian"), "surv"),
    (re.compile(r"neg-r7-mta-"), "mta"),
]

SERIES_PATTERNS = [
    (re.compile(r"^wudang6?-"), "wudang"),
    (re.compile(r"^dark-(ch124|sm)-"), None),  # group 1
    (re.compile(r"bal-audit-(surv|chc|cha)-"), None),
    (re.compile(r"(?:bal|darkrep-bal)-\w+-([a-z0-9-]+?)-chapter"), None),
    (re.compile(r"^kowloon-"), "kowloon"),
    (re.compile(r"^nano"), "nano"),
    (re.compile(r"neg-r7-([a-z-]+?)-ch"), None),
]


def series_of(name):
    for pat, fixed in SERIES_PATTERNS:
        m = pat.search(name)
        if m:
            return fixed if fixed else m.group(1)
    return "unknown:" + name.split("-")[0]


def drop_series(name):
    for pat, s in DROP_RULES:
        if pat.search(name):
            return s
    return None


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def center_in(a, b):
    return b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[1] <= (a[1] + a[3]) / 2 <= b[3]


def load_dm6(zip_path, workdir, smoke_cap=0, seed=0):
    """Extract filtered darkmix6. Returns (train_items, val_items, stats).
    Item: dict(img=Path, label=Path|None, series=str, source='dm6')."""
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    train_imgs = sorted(n for n in names if "/images/train/" in n)
    val_imgs = sorted(n for n in names if "/images/val/" in n)
    label_set = {n for n in names if "/labels/" in n}
    drops = Counter()
    keep = []
    for n in train_imgs:
        base = Path(n).name
        ds = drop_series(base)
        if ds:
            drops[ds] += 1
        else:
            keep.append(n)
    rng = random.Random(seed)
    if smoke_cap and len(keep) > smoke_cap:
        keep = sorted(rng.sample(keep, smoke_cap))
    out = Path(workdir) / "dm6"
    items = []
    for split, lst in (("train", keep), ("val", val_imgs)):
        res = []
        for n in lst:
            base = Path(n).name
            stem = Path(base).stem
            img_dst = out / split / base
            img_dst.parent.mkdir(parents=True, exist_ok=True)
            img_dst.write_bytes(z.read(n))
            lab_name = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            lab_dst = None
            if lab_name in label_set:
                lab_dst = out / split / (stem + ".txt")
                lab_dst.write_bytes(z.read(lab_name))
            res.append({"img": img_dst, "label": lab_dst, "series": series_of(base),
                        "source": "dm6", "name": stem})
        items.append(res)
    stats = {"dm6_train_total": len(train_imgs), "dm6_dropped": dict(drops),
             "dm6_dropped_total": sum(drops.values()), "dm6_keep": len(keep),
             "dm6_val": len(val_imgs)}
    return items[0], items[1], stats


def classify_clusters(h3_path, gt604_path):
    """Split H3 kowloon clusters into hard positives / candidate negatives."""
    clusters = json.loads(Path(h3_path).read_text())
    gt_all = json.loads(Path(gt604_path).read_text())
    gt_by_slice = defaultdict(list)
    for x in gt_all:
        if x["chapter"] == "kowloon":
            gt_by_slice[x["slice"].replace(".json", "")].append(x)
    pos, neg, amb = [], [], []
    for c in clusters:
        gs = gt_by_slice.get(c["slice"], [])
        texts = [x for x in gs if x["label"] == "text"]
        bt = max([iou(c["box"], x["box"]) for x in texts] + [0.0])
        ba = max([iou(c["box"], x["box"]) for x in gs if x["label"] != "text"] + [0.0])
        ct = any(center_in(c["box"], x["box"]) for x in texts)
        fam = "-".join(c["passes_present"]) + f"-n{c['n_present']}"
        rec = {**c, "family": fam, "gt_texts": texts}
        if bt > 0.3 or ct:
            pos.append(rec)
        elif bt > 0.05 or ba > 0.05:
            amb.append(rec)
        else:
            neg.append(rec)
    return pos, neg, amb, gt_by_slice


def crop_box(box, W, H, expand=1.6, min_side=320, max_side=900):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max((x2 - x1) * expand, (y2 - y1) * expand, min_side)
    side = min(side, max_side, W, H)
    cx1 = min(max(cx - side / 2, 0), W - side)
    cy1 = min(max(cy - side / 2, 0), H - side)
    return [int(cx1), int(cy1), int(cx1 + side), int(cy1 + side)]


def yolo_line(box, crop):
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    x1 = max(box[0], crop[0]); y1 = max(box[1], crop[1])
    x2 = min(box[2], crop[2]); y2 = min(box[3], crop[3])
    if x2 <= x1 or y2 <= y1:
        return None
    area_frac = ((x2 - x1) * (y2 - y1)) / max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    if area_frac < 0.6:
        return None
    cx = ((x1 + x2) / 2 - crop[0]) / cw
    cy = ((y1 + y2) / 2 - crop[1]) / ch
    return f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / cw:.6f} {(y2 - y1) / ch:.6f}"


def build_mine_crops(slices_dir, pos, neg, gt_by_slice, workdir, ctd=None):
    """Write hard-positive crops (labeled) and candidate-negative crops.
    Returns (pos_items, neg_items, stats). Items carry family + crop meta."""
    import cv2

    slices_dir = Path(slices_dir)
    slice_files = {}
    for p in slices_dir.rglob("*"):
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            slice_files[p.stem] = p
    out = Path(workdir) / "mine"
    out.mkdir(parents=True, exist_ok=True)
    stats = Counter()

    def load_slice(name):
        p = slice_files.get(name)
        if p is None:
            stats["slice_missing"] += 1
            return None, None
        img = cv2.imread(str(p))
        if img is None:
            stats["slice_unreadable"] += 1
            return None, None
        return img, p

    pos_items, seen_crops = [], []
    for i, c in enumerate(pos):
        img, _ = load_slice(c["slice"])
        if img is None:
            continue
        H, W = img.shape[:2]
        matched = [x for x in c["gt_texts"] if iou(c["box"], x["box"]) > 0.3 or center_in(c["box"], x["box"])]
        ux1 = min([c["box"][0]] + [x["box"][0] for x in matched])
        uy1 = min([c["box"][1]] + [x["box"][1] for x in matched])
        ux2 = max([c["box"][2]] + [x["box"][2] for x in matched])
        uy2 = max([c["box"][3]] + [x["box"][3] for x in matched])
        crop = crop_box([ux1, uy1, ux2, uy2], W, H, expand=1.5, min_side=384)
        if any(s == c["slice"] and iou(crop, oc) > 0.7 for s, oc in seen_crops):
            stats["pos_crop_dedup"] += 1
            continue
        seen_crops.append((c["slice"], crop))
        lines = [yolo_line(x["box"], crop) for x in c["gt_texts"]]
        lines = [l for l in lines if l]
        if not lines:
            stats["pos_crop_no_label"] += 1
            continue
        name = f"minepos-{c['slice']}-{i:03d}"
        img_dst = out / (name + ".jpg")
        cv2.imwrite(str(img_dst), img[crop[1]:crop[3], crop[0]:crop[2]],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        lab_dst = out / (name + ".txt")
        lab_dst.write_text("\n".join(lines) + "\n")
        pos_items.append({"img": img_dst, "label": lab_dst, "series": "kowloon",
                          "source": "mine_pos", "name": name, "family": c["family"],
                          "crop": crop, "slice": c["slice"]})
        stats["pos_crops"] += 1

    neg_items = []
    for i, c in enumerate(neg):
        img, _ = load_slice(c["slice"])
        if img is None:
            continue
        H, W = img.shape[:2]
        texts = [x for x in gt_by_slice.get(c["slice"], []) if x["label"] == "text"]
        if ctd is not None:
            frac = ctd_text_frac(ctd, img, c["box"])
            if frac > 0.02:
                stats["neg_ctd_reject"] += 1
                continue
        # up to 3 crop variants per cluster (scale/offset diversity so the
        # negative sampler repeats tiles less)
        variants = []
        for vi, expand in enumerate((1.6, 2.0, 2.6)):
            crop = crop_box(c["box"], W, H, expand=expand, min_side=320)
            if vi > 0:
                side = crop[2] - crop[0]
                shift = int(side * 0.12) * (1 if vi == 1 else -1)
                crop = [min(max(crop[0] + shift, 0), W - side),
                        min(max(crop[1] - shift, 0), H - side),
                        min(max(crop[0] + shift, 0), W - side) + side,
                        min(max(crop[1] - shift, 0), H - side) + side]
            if any(iou(crop, x["box"]) > 0.02 or center_in(x["box"], crop) for x in texts):
                stats["neg_crop_gt_intersect"] += 1
                continue
            if any(iou(crop, v) > 0.85 for v in variants):
                continue
            variants.append(crop)
        for vi, crop in enumerate(variants):
            name = f"mineneg-{c['slice']}-{i:03d}v{vi}"
            img_dst = out / (name + ".jpg")
            cv2.imwrite(str(img_dst), img[crop[1]:crop[3], crop[0]:crop[2]],
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            neg_items.append({"img": img_dst, "label": None, "series": "kowloon",
                              "source": "mine_neg", "name": name, "family": c["family"],
                              "crop": crop, "slice": c["slice"], "cluster_box": c["box"]})
            stats["neg_crops"] += 1
        if variants:
            stats["neg_clusters_used"] += 1
    return pos_items, neg_items, dict(stats)


def ctd_text_frac(ctd_sess, img_bgr, box):
    """Fraction of pixels with CTD prob>0.5 inside box (champion CTD ONNX,
    single-tile inference on the box crop expanded 1.3x)."""
    import cv2
    import numpy as np

    H, W = img_bgr.shape[:2]
    crop = crop_box(box, W, H, expand=1.3, min_side=128, max_side=1024)
    tile = img_bgr[crop[1]:crop[3], crop[0]:crop[2]]
    th, tw = tile.shape[:2]
    size = 1024
    resized = cv2.resize(tile, (size, size), interpolation=cv2.INTER_LINEAR)
    blob = resized[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None]
    name = ctd_sess.get_inputs()[0].name
    out = ctd_sess.run(None, {name: blob})[0]
    prob = np.asarray(out, dtype=np.float32)
    prob = prob[0, 0] if prob.ndim == 4 else prob[0]
    prob = cv2.resize(prob, (tw, th), interpolation=cv2.INTER_LINEAR)
    x1 = max(int(box[0] - crop[0]), 0); y1 = max(int(box[1] - crop[1]), 0)
    x2 = min(int(box[2] - crop[0]), tw); y2 = min(int(box[3] - crop[1]), th)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((prob[y1:y2, x1:x2] > 0.5).mean())


def load_d6(d6_dir):
    """Load Worker A D6 dataset. Accepted layouts:
      A) YOLO: images/train/* + labels/train/* (missing/empty label = negative)
      B) manifest: manifest.json {items:[{image, boxes:[[x1,y1,x2,y2]..],
         kind: positive|negative, family, series}]} with pixel boxes.
      C) Worker A export: d6_manifest.json {entries:[{id, crop, core, halo,
         series, type, split, bg}]} — frame boxes are derived from the
         exact core mask (dilated-component bboxes) in
         materialize_d6_labels; negatives = type negative/hard_negative
         or empty core; family = d6-<bg|type>.
    Returns (pos_items, neg_items, series_set)."""
    d6 = Path(d6_dir)
    pos_items, neg_items, series = [], [], set()
    jsonl = next(iter(sorted(d6.rglob("manifest.jsonl"))), None)
    if jsonl is not None:
        # Layout D: Worker A factory export (manifest.jsonl + train/img +
        # train/alpha). meta.box is the exact render text bbox (body
        # convention); hard negatives carry stratum hard_negative.
        token_re = re.compile(r"(^|[-_])(wudang|ch124|villainous|kunon|busybody|surv|chc|cha|mta|sm)([-_]|$)")
        root = jsonl.parent
        for line in jsonl.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("split", "train") == "val":
                continue
            sid = str(e.get("id", ""))
            if token_re.search(sid.lower()) or token_re.search(str(e.get("plate_id", "")).lower()):
                raise SystemExit(f"D6 entry carries holdout token: {sid}")
            split = e.get("split", "train")
            img = root / split / "img" / (sid + ".webp")
            if not img.exists():
                img = root / "img" / (sid + ".webp")
            core = root / split / "alpha" / (sid + "_core.png")
            if not core.exists():
                core = root / "alpha" / (sid + "_core.png")
            stratum = str(e.get("stratum", "glow"))
            neg = stratum == "hard_negative" or e.get("neg_kind") is not None
            fam = ("d6-neg-" + str(e.get("neg_kind", "pattern"))) if neg else ("d6-" + stratum)
            rec = {"img": img, "series": "d6-synth", "source": "d6",
                   "name": sid, "family": fam, "core": core if core.exists() else None,
                   "boxes_px": [e["box"]] if e.get("box") else []}
            series.add("d6-synth")
            if neg:
                rec["label"] = None
                rec["boxes_px"] = []
                neg_items.append(rec)
            else:
                rec["label"] = "pending"
                pos_items.append(rec)
        return pos_items, neg_items, series
    d6_manifest = next((d6 / n for n in ("d6_manifest.json", "dataset.json")
                        if (d6 / n).exists()), None)
    if d6_manifest is not None:
        m = json.loads(d6_manifest.read_text())
        entries = m["entries"] if isinstance(m, dict) else m
        token_re = re.compile(r"(^|[-_])(wudang|ch124|villainous|kunon|busybody|surv|chc|cha|mta|sm)([-_]|$)")
        for e in entries:
            if e.get("split", "train") == "val":
                continue
            if token_re.search(str(e.get("id", "")).lower()):
                raise SystemExit(f"D6 entry id carries holdout token: {e.get('id')}")
            s = str(e.get("series", "d6-synth"))
            series.add(s)
            img = d6 / (e.get("crop") or e.get("img") or e.get("image"))
            core = d6 / e["core"] if e.get("core") else None
            neg = e.get("type") in ("negative", "hard_negative", "neg")
            fam = "d6-" + str(e.get("bg") or e.get("type") or "pattern")
            rec = {"img": img, "series": s, "source": "d6",
                   "name": "d6-" + str(e.get("id", img.stem)), "family": fam,
                   "core": core, "boxes_px": e.get("boxes") or []}
            if neg:
                rec["label"] = None
                neg_items.append(rec)
            else:
                rec["label"] = "pending"
                pos_items.append(rec)
        return pos_items, neg_items, series
    manifest = d6 / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        for s in m.get("series", []):
            series.add(s)
        for it in m.get("items", []):
            img = d6 / it["image"]
            series.add(it.get("series", "d6-synth"))
            boxes = it.get("boxes") or []
            rec = {"img": img, "series": it.get("series", "d6-synth"),
                   "source": "d6", "name": img.stem, "family": it.get("family", "d6-pattern"),
                   "boxes_px": boxes}
            if it.get("kind") == "negative" or not boxes:
                rec["label"] = None
                neg_items.append(rec)
            else:
                rec["label"] = "pending"
                pos_items.append(rec)
        return pos_items, neg_items, series
    img_dir = d6 / "images" / "train"
    if not img_dir.exists():
        img_dir = d6 / "images"
    lab_dir = d6 / "labels" / "train"
    if not lab_dir.exists():
        lab_dir = d6 / "labels"
    for img in sorted(img_dir.glob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        lab = lab_dir / (img.stem + ".txt")
        has = lab.exists() and lab.read_text().strip() != ""
        rec = {"img": img, "label": lab if has else None, "series": "d6-synth",
               "source": "d6", "name": img.stem, "family": "d6-pattern"}
        (pos_items if has else neg_items).append(rec)
    return pos_items, neg_items, series


def core_to_boxes(core_path, dilate=13, pad=4, min_area=12):
    """Frame boxes from an exact core mask: dilate to group glyphs of one
    text block, bbox per dilated component (body convention, matching
    dm6 opaque-body-core labels). Returns [[x1,y1,x2,y2], ...]."""
    import cv2
    import numpy as np

    core = cv2.imread(str(core_path), cv2.IMREAD_GRAYSCALE)
    if core is None:
        return []
    mask = (core > 127).astype(np.uint8)
    if mask.sum() == 0:
        return []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
    dil = cv2.dilate(mask, kernel)
    n, labels = cv2.connectedComponents(dil, connectivity=8)
    H, W = mask.shape
    boxes = []
    for i in range(1, n):
        ys, xs = np.where((labels == i) & (mask > 0))
        if len(xs) < min_area:
            continue
        boxes.append([max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
                      min(int(xs.max()) + pad + 1, W), min(int(ys.max()) + pad + 1, H)])
    return boxes


def materialize_d6_labels(items, workdir):
    """Write YOLO labels for D6 positives: pixel boxes when the manifest
    carries them, else boxes derived from the exact core mask. Items
    whose core yields no box are demoted to negatives (returned)."""
    import cv2

    out = Path(workdir) / "d6labels"
    out.mkdir(parents=True, exist_ok=True)
    demoted = []
    for it in items:
        if it.get("label") != "pending":
            continue
        boxes = it.get("boxes_px") or []
        if it.get("core"):
            core_boxes = core_to_boxes(it["core"])
            if not core_boxes:
                it["label"] = None
                demoted.append(it)
                continue
            if not boxes:
                boxes = core_boxes
        img = cv2.imread(str(it["img"]))
        H, W = img.shape[:2]
        lines = []
        for b in boxes:
            cx = (b[0] + b[2]) / 2 / W
            cy = (b[1] + b[3]) / 2 / H
            lines.append(f"0 {cx:.6f} {cy:.6f} {(b[2] - b[0]) / W:.6f} {(b[3] - b[1]) / H:.6f}")
        if not lines:
            it["label"] = None
            demoted.append(it)
            continue
        lab = out / (it["name"] + ".txt")
        lab.write_text("\n".join(lines) + "\n")
        it["label"] = lab
    return demoted


def measure_fp(detector, neg_items):
    """False-positive contribution per negative family under production."""
    import cv2

    fp = Counter()
    tiles = Counter()
    for it in neg_items:
        img = cv2.imread(str(it["img"]))
        if img is None:
            continue
        dets = detector.detect_bgr(img)
        fp[it["family"]] += len(dets)
        tiles[it["family"]] += 1
    return fp, tiles


def plan_repeats(pos_count, real_negs, d6_negs, fp, target_ratio=0.6, real_share=0.6,
                 max_repeat=6):
    """Instance plan: total neg instances = target_ratio * pos_count,
    split real_share / (1-real_share), per-family weight 1+fp/max_fp.
    Per-tile repeats are capped at max_repeat (diversity guard); the
    realized ratio is reported by the caller when the cap binds."""
    total = int(round(target_ratio * pos_count))
    fams = {}
    max_fp = max(fp.values()) if fp else 0
    for group, items, share in (("real", real_negs, real_share), ("d6", d6_negs, 1 - real_share)):
        by_fam = defaultdict(list)
        for it in items:
            by_fam[it["family"]].append(it)
        group_total = int(round(total * share)) if items else 0
        weights = {f: 1.0 + (fp.get(f, 0) / max_fp if max_fp else 0.0) for f in by_fam}
        wsum = sum(weights[f] * len(v) for f, v in by_fam.items()) or 1.0
        for f, v in by_fam.items():
            n_inst = int(round(group_total * weights[f] * len(v) / wsum))
            n_inst = min(n_inst, max_repeat * len(v))
            fams[f] = {"group": group, "tiles": len(v), "fp": fp.get(f, 0),
                       "weight": round(weights[f], 3), "instances": n_inst}
    return fams


def write_dataset(out_dir, train_items, val_items, neg_plan, neg_items, seed=0):
    out = Path(out_dir)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    written = Counter()

    def put(item, split, suffix=""):
        dst_img = out / "images" / split / (item["name"] + suffix + Path(item["img"]).suffix.lower())
        shutil.copyfile(item["img"], dst_img)
        if item.get("label"):
            shutil.copyfile(item["label"], out / "labels" / split / (item["name"] + suffix + ".txt"))
        written[split] += 1

    for it in train_items:
        put(it, "train")
    for it in val_items:
        put(it, "val")
    by_fam = defaultdict(list)
    for it in neg_items:
        by_fam[it["family"]].append(it)
    for fam, plan in neg_plan.items():
        tiles = by_fam.get(fam, [])
        if not tiles:
            continue
        order = tiles[:]
        rng.shuffle(order)
        for k in range(plan["instances"]):
            put(order[k % len(order)], "train", suffix=f"-r{k // len(order)}")
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [text]\n")
    return dict(written)


def eye_sheets(pos_items, neg_items, out_dir, per_sheet=24, tile=360):
    import cv2
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def sheet(items, kind, draw):
        for si in range(0, max(1, len(items)), per_sheet):
            chunk = items[si:si + per_sheet]
            if not chunk:
                break
            cols = 6
            rows = (len(chunk) + cols - 1) // cols
            canvas = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
            for i, it in enumerate(chunk):
                img = cv2.imread(str(it["img"]))
                if img is None:
                    continue
                img = draw(img, it)
                h, w = img.shape[:2]
                s = tile / max(h, w)
                img = cv2.resize(img, (int(w * s), int(h * s)))
                y, x = (i // cols) * tile, (i % cols) * tile
                canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
                cv2.putText(canvas, it["name"][:28], (x + 4, y + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
            cv2.imwrite(str(out / f"{kind}-{si // per_sheet}.jpg"), canvas,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

    def draw_pos(img, it):
        if it.get("label"):
            H, W = img.shape[:2]
            for line in Path(it["label"]).read_text().splitlines():
                p = line.split()
                if len(p) == 5:
                    cx, cy, w, h = map(float, p[1:])
                    cv2.rectangle(img, (int((cx - w / 2) * W), int((cy - h / 2) * H)),
                                  (int((cx + w / 2) * W), int((cy + h / 2) * H)), (0, 200, 0), 3)
        return img

    def draw_neg(img, it):
        if it.get("cluster_box") and it.get("crop"):
            c, b = it["crop"], it["cluster_box"]
            cv2.rectangle(img, (int(b[0] - c[0]), int(b[1] - c[1])),
                          (int(b[2] - c[0]), int(b[3] - c[1])), (0, 0, 255), 3)
        return img

    sheet(pos_items, "mine-pos", draw_pos)
    sheet(neg_items, "mine-neg", draw_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["real", "mix", "synth"], required=True)
    ap.add_argument("--dm6-zip", default="darkmix6-data.zip")
    ap.add_argument("--d6-dir", default="")
    ap.add_argument("--kowloon-slices", default="")
    ap.add_argument("--h3-json", default="tools/kiuyha-d6/h3_kowloon_hard_cases.json")
    ap.add_argument("--gt604", default="tools/kiuyha-f2-e2e/gt604.json")
    ap.add_argument("--nextleg-onnx", default="")
    ap.add_argument("--ctd-onnx", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="assemble-work")
    ap.add_argument("--target-ratio", type=float, default=0.6)
    ap.add_argument("--d6-pos-cap", type=int, default=1500,
                    help="stratified cap on D6 positives (train-time budget)")
    ap.add_argument("--smoke-cap", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    manifest = {"arm": args.arm, "holdout": sorted(HOLDOUT)}

    dm6_train, dm6_val, dm6_stats = load_dm6(args.dm6_zip, workdir,
                                             smoke_cap=args.smoke_cap, seed=args.seed)
    manifest.update(dm6_stats)
    print("dm6:", dm6_stats, flush=True)

    train_items, neg_items = [], []
    series = set()

    if args.arm in ("real", "mix"):
        train_items += dm6_train
        series |= {it["series"] for it in dm6_train}

    d6_pos, d6_neg = [], []
    if args.arm in ("mix", "synth"):
        if not args.d6_dir:
            raise SystemExit(f"arm {args.arm} requires --d6-dir")
        d6_pos, d6_neg, d6_series = load_d6(args.d6_dir)
        demoted = materialize_d6_labels(d6_pos, workdir)
        if demoted:
            d6_pos = [it for it in d6_pos if it.get("label")]
            d6_neg = d6_neg + demoted
            manifest["d6_demoted_empty_core"] = len(demoted)
            print(f"d6: {len(demoted)} positives demoted (empty core)", flush=True)
        inter = sorted(d6_series & HOLDOUT)
        manifest["d6_series"] = sorted(d6_series)
        manifest["d6_holdout_intersection"] = inter
        assert not inter, f"D6 dataset intersects holdout: {inter}"
        manifest["d6_pos_total"] = len(d6_pos)
        manifest["d6_neg"] = len(d6_neg)
        if len(d6_pos) > args.d6_pos_cap:
            # stratified subsample by family (seeded) for the CPU time budget
            rng = random.Random(args.seed)
            by_fam = defaultdict(list)
            for it in d6_pos:
                by_fam[it["family"]].append(it)
            keep = []
            for fam, lst in sorted(by_fam.items()):
                rng.shuffle(lst)
                share = max(1, int(round(args.d6_pos_cap * len(lst) / len(d6_pos))))
                keep.extend(lst[:share])
            d6_pos = keep[:args.d6_pos_cap] if len(keep) > args.d6_pos_cap else keep
            manifest["d6_pos_subsampled"] = len(d6_pos)
        manifest["d6_pos"] = len(d6_pos)
        print(f"d6: pos={len(d6_pos)} (total {manifest['d6_pos_total']}) neg={len(d6_neg)} series={sorted(d6_series)}", flush=True)
        if args.arm == "synth" and len(d6_pos) < 200:
            raise SystemExit(f"synth arm infeasible: D6 positives {len(d6_pos)} < 200")
        train_items += d6_pos
        series |= d6_series

    mine_pos, mine_neg = [], []
    if args.arm == "mix":
        pos, neg, amb, gt_by_slice = classify_clusters(args.h3_json, args.gt604)
        manifest["mine_clusters"] = {"hard_pos": len(pos), "cand_neg": len(neg),
                                     "ambiguous": len(amb),
                                     "wudang_excluded_holdout": 846}
        print("mine:", manifest["mine_clusters"], flush=True)
        ctd = None
        if args.ctd_onnx:
            import onnxruntime as ort
            ctd = ort.InferenceSession(args.ctd_onnx, providers=["CPUExecutionProvider"])
        mine_pos, mine_neg, mine_stats = build_mine_crops(
            args.kowloon_slices, pos, neg, gt_by_slice, workdir, ctd=ctd)
        manifest["mine_crops"] = mine_stats
        print("mine crops:", mine_stats, flush=True)
        train_items += mine_pos
        series.add("kowloon")

    neg_plan = {}
    if args.arm == "mix":
        neg_items = mine_neg + d6_neg
        fp = Counter()
        if args.nextleg_onnx:
            from detector_onnx import RawDetector
            det = RawDetector(args.nextleg_onnx, conf=0.25)
            fp, tiles = measure_fp(det, neg_items)
            manifest["fp_by_family"] = dict(fp)
            manifest["neg_tiles_by_family"] = dict(tiles)
            print("fp by family:", dict(fp), flush=True)
        pos_count = len(train_items)
        neg_plan = plan_repeats(pos_count, mine_neg, d6_neg, fp,
                                target_ratio=args.target_ratio)
        manifest["neg_plan"] = neg_plan
        manifest["pos_images"] = pos_count
        total_neg = sum(p["instances"] for p in neg_plan.values())
        manifest["neg_instances"] = total_neg
        manifest["realized_neg_pos_ratio"] = round(total_neg / max(1, pos_count), 3)
    elif args.arm == "synth":
        neg_items = d6_neg
        fp = Counter()
        if args.nextleg_onnx:
            from detector_onnx import RawDetector
            det = RawDetector(args.nextleg_onnx, conf=0.25)
            fp, tiles = measure_fp(det, neg_items)
            manifest["fp_by_family"] = dict(fp)
        neg_plan = plan_repeats(len(train_items), [], d6_neg, fp,
                                target_ratio=args.target_ratio, real_share=0.0)
        manifest["neg_plan"] = neg_plan
        manifest["pos_images"] = len(train_items)
        total_neg = sum(p["instances"] for p in neg_plan.values())
        manifest["neg_instances"] = total_neg
        manifest["realized_neg_pos_ratio"] = round(total_neg / max(1, len(train_items)), 3)

    manifest["train_series"] = sorted(series)
    inter = sorted(series & HOLDOUT)
    manifest["holdout_intersection"] = inter
    assert not inter, f"train series intersect holdout: {inter}"

    written = write_dataset(args.out, train_items, dm6_val, neg_plan, neg_items,
                            seed=args.seed)
    manifest["written"] = written
    eye_sheets(mine_pos, mine_neg, Path(args.out) / "eye")
    Path(args.out, "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: manifest[k] for k in ("arm", "written", "holdout_intersection")},
                     ensure_ascii=False))
    print("assemble: PASS")


if __name__ == "__main__":
    main()
