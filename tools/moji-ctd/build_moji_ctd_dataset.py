#!/usr/bin/env python3
"""Build merged CTD crop+mask dataset: v5-clean base + Moji-delta entries.

User order 2026-12-29: distill Moji data into a CTD candidate train.
Candidate only; no production weights touched.

Provenance / anti-self-distillation contract:
  * Moji delta (run 52334016600, artifact moji-delta-52334016600) added
    1466 tight boxes over 1188 Kiuyha TRAIN crops. The tight box was
    derived from CTD letter-ink inside a Moji ROI, so the box itself is
    CTD-influenced. The mask GT built here must therefore NOT come from
    CTD: no CTD model, probability, or filled box is used anywhere in
    this file. Mask = independent ink segmentation inside the tight box.
  * ink_mask_v2 code was searched for 2026-12-29 (repo code search: 0
    hits for ink_mask_v2 / ink_v2; workspace kiuyha-sfx-20261224 has the
    CTD-MASK-LABEL-FIX.md report but v5-maskfix/ink_v2.py is absent).
    ink_mask_v2() below is a reimplementation from that report's spec:
    1- and 2-threshold (3-class) Otsu on 6 channels (gray/B/G/R/S/V,
    each class a candidate), blackhat/tophat k=15/25 on gray, aggressive
    slab-drop, geometry scoring after cleanup (coverage prior centred
    0.18, border ownership, solid-blob + thickness + single-blob
    penalties, component reward). It is NOT claimed byte-identical to
    the lost v5 code. Solid-fill masks are rejected, never kept.
  * Base = ctd-sfx-mask-v5-clean (6565 = train 6233 / val 332). Val
    entries are copied byte-identical and asserted unchanged; val is
    the untouched gate. Moji entries are train-only.
  * Pad ring: mask is positive only inside the tight box, so any other
    text in the pad ring would be a false-negative label. Pad is shrunk
    per-side to avoid old Kiuyha label boxes and other Moji boxes; if
    another box still intersects the ring materially, the entry is
    dropped (reason pad_ring_text).
  * Dedup vs v5: v5 manifest has chapter/page/box_w/box_h but no box
    coordinates, so box IoU vs v5 is not computable from metadata.
    Dedup is done against the old Kiuyha labels on the same crop
    (the pool v5 boxes were built from): IoU>0.30 or >50% of the Moji
    box covered by an old label -> dropped. Same-page/same-size v5
    near-matches are counted in stats for transparency, not dropped.
  * Hard negatives: kept only if independent ink segmentation verifies
    the crop is essentially text-free (stroke coverage <= 0.02 with a
    plausible stroke geometry check); otherwise dropped.
  * Type mapping (v5 type vocabulary): sfx->sfx, bubble->dialogue,
    free->free_text, box->system_ui, diegetic->unknown. There is no
    bubble GT channel in CTD; bubble entries supervise letter ink only.
  * Sampling: bubble repeat 0.5 (850 raw must not dominate), sfx 2.0,
    free_text 1.5, system_ui/unknown 1.0, single/small (maxdim<=64)
    x1.5 capped at 3.0. Weight = ink quality.

Output: <out>/dataset.json + crops/ + masks/ (rig format, merged),
<stats> JSON + markdown, overlay contact sheets for eye-check.
Gate: exits non-zero if any pre-registered stats gate fails, so the
train job (needs: build) never starts on a broken dataset.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

BANNED_TOKENS = ("audit", "wudang", "7031f67e", "68c64ed5")
TYPE_MAP = {"sfx": "sfx", "bubble": "dialogue", "free": "free_text",
            "box": "system_ui", "diegetic": "unknown"}
REPEAT_MAP = {"sfx": 2.0, "bubble": 0.5, "free": 1.5,
              "box": 1.0, "diegetic": 1.0}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------------------------------------------------------------- ink v2
def _hist(channel: np.ndarray):
    hist = cv2.calcHist([channel], [0], None, [256], [0, 256]).ravel()
    hist = hist / max(hist.sum(), 1)
    omega = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256))
    return hist, omega, mu


def otsu1(channel: np.ndarray):
    """(threshold, eta) for 1-threshold Otsu."""
    hist, omega, mu = _hist(channel)
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    valid = denom > 1e-9
    sigma_b2 = np.zeros(256)
    sigma_b2[valid] = (mu_t * omega[valid] - mu[valid]) ** 2 / denom[valid]
    t = int(np.argmax(sigma_b2))
    var_total = float(((np.arange(256) - mu_t) ** 2 * hist).sum())
    eta = float(sigma_b2[t] / var_total) if var_total > 1e-9 else 0.0
    return t, eta


def otsu2(channel: np.ndarray):
    """(t1, t2, eta) for 2-threshold / 3-class Otsu (matrix form)."""
    hist, omega, mu = _hist(channel)
    mu_t = mu[-1]
    w0 = omega[:, None]                       # t1 rows
    w2cum = omega[None, :]                    # t2 cols
    w1 = w2cum - w0
    w2 = 1.0 - w2cum
    m0 = mu[:, None]
    m1 = mu[None, :] - m0
    m2 = mu_t - mu[None, :]
    eps = 1e-12
    between = (np.where(w0 > eps, m0 ** 2 / np.maximum(w0, eps), 0.0)
               + np.where(w1 > eps, m1 ** 2 / np.maximum(w1, eps), 0.0)
               + np.where(w2 > eps, m2 ** 2 / np.maximum(w2, eps), 0.0)
               - mu_t ** 2)
    valid = (w0 > 1e-6) & (w1 > 1e-6) & (w2 > 1e-6)
    valid &= np.arange(256)[None, :] > np.arange(256)[:, None]
    between = np.where(valid, between, -1.0)
    flat = int(np.argmax(between))
    t1, t2 = divmod(flat, 256)
    var_total = float(((np.arange(256) - mu_t) ** 2 * hist).sum())
    eta = float(between[t1, t2] / var_total) if var_total > 1e-9 else 0.0
    return int(t1), int(t2), max(0.0, min(1.0, eta))


def _cleanup(mask: np.ndarray) -> np.ndarray:
    """Speck-drop, aggressive slab-drop, close, capped hole-fill (v2 spec)."""
    h, w = mask.shape
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    min_area = max(4, int(0.0004 * h * w))
    if n > 1:
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[lab].astype(np.uint8)
    # Aggressive slab-drop: border-touching component >8% of box is
    # background geometry (bubble interior / panel / surround).
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(m, 8)
    if n3 > 2:
        border_lab = set(np.unique(np.concatenate(
            [lab3[0], lab3[-1], lab3[:, 0], lab3[:, -1]])).tolist()) - {0}
        drop = [i for i in border_lab
                if st3[i, cv2.CC_STAT_AREA] > 0.08 * h * w]
        if drop and len(drop) < n3 - 1:
            m2 = m.copy()
            m2[np.isin(lab3, drop)] = 0
            dropped = float(m.mean() - m2.mean())
            if float(m2.mean()) >= 0.01 and dropped <= 30.0 * float(m2.mean()):
                m = m2
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    inv = (1 - m).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
    if n2 > 1:
        border_labels = set(np.unique(np.concatenate(
            [lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])).tolist())
        holes = np.ones(n2, bool)
        holes[list(border_labels)] = False
        holes[0] = False
        holes &= st2[:, cv2.CC_STAT_AREA] <= max(300, 0.05 * h * w)
        m = np.where(holes[lab2], 1, m).astype(np.uint8)
    return m.astype(bool)


def _geometry(mask: np.ndarray):
    """Coverage / component / solid-fill geometry of a cleaned mask."""
    h, w = mask.shape
    cov = float(mask.mean())
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0)
    min_area = max(4, int(0.0004 * h * w))
    good = areas[areas >= min_area] if areas.size else areas
    largest_box = float(areas.max() / (h * w)) if areas.size else 0.0
    largest_fill = 0.0
    if areas.size:
        i = 1 + int(np.argmax(areas))
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        largest_fill = float(areas.max() / max(1, bw * bh))
    r = max(1, min(4, min(h, w) // 12))
    border = np.concatenate([mask[:r].ravel(), mask[-r:].ravel(),
                             mask[:, :r].ravel(), mask[:, -r:].ravel()])
    dt_p90 = 0.0
    if mask.any():
        dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        dt_p90 = float(np.percentile(dt[mask], 90))
    solid = bool(cov >= 0.30 and largest_box >= 0.20 and largest_fill >= 0.55)
    return {"coverage": cov, "n_components": int(len(good)),
            "largest_box_frac": largest_box, "largest_fill": largest_fill,
            "border_frac": float(border.mean()), "dt_p90": dt_p90,
            "solid_s3": solid}


def _score(geo: dict, eta: float, contrast: float) -> float:
    cov = min(max(geo["coverage"], 1e-4), 0.999)
    logit = math.log(cov / (1 - cov))
    s = (1.6 * eta + min(contrast, 160.0) / 128.0
         - 0.9 * abs(logit - math.log(0.18 / 0.82))
         - 2.2 * geo["border_frac"]
         - 6.0 * max(0.0, geo["largest_box_frac"] - 0.12) * geo["largest_fill"]
         - 0.08 * min(10.0, max(0.0, geo["dt_p90"] - 6.0))
         + 0.15 * min(4.0, math.log1p(geo["n_components"])))
    if geo["n_components"] <= 1 and cov >= 0.30 and geo["largest_fill"] >= 0.55:
        s -= 1.6
    return s


def ink_mask_v2(box_img: np.ndarray):
    """Stroke-only independent ink inside one tight box.

    Returns (mask bool, info). No CTD anywhere. Candidate generation and
    scoring follow the CTD-MASK-LABEL-FIX.md ink_mask_v2 spec (see module
    docstring for the lost-code caveat).
    """
    h, w = box_img.shape[:2]
    gray = cv2.cvtColor(box_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(box_img, cv2.COLOR_BGR2HSV)
    chans = {"gray": gray, "B": box_img[:, :, 0], "G": box_img[:, :, 1],
             "R": box_img[:, :, 2], "S": hsv[:, :, 1], "V": hsv[:, :, 2]}
    raw = []  # (raw_score, method, eta, contrast, cand_mask, polarity)
    for name, ch in chans.items():
        t, eta = otsu1(ch)
        t1, t2, eta2 = otsu2(ch)
        cands = [
            (f"otsu1:{name}:low", eta, ch <= t, "dark_on_light"),
            (f"otsu1:{name}:high", eta, ch > t, "light_on_dark"),
            (f"otsu2:{name}:low", eta2, ch <= t1, "dark_on_light"),
            (f"otsu2:{name}:mid", eta2, (ch > t1) & (ch <= t2), "mid"),
            (f"otsu2:{name}:high", eta2, ch > t2, "light_on_dark"),
        ]
        for method, e, cand, pol in cands:
            cov = float(cand.mean())
            if cov < 0.003 or cov > 0.80:
                continue
            inside = ch[cand]
            outside = ch[~cand]
            contrast = abs(float(np.median(inside)) - float(np.median(outside))) \
                if inside.size and outside.size else 0.0
            if contrast < 12:
                continue
            geo0 = {"coverage": cov, "border_frac": 0.0,
                    "largest_box_frac": 0.0, "largest_fill": 0.0,
                    "dt_p90": 0.0, "n_components": 4}
            raw.append((_score(geo0, e, contrast), method, e, contrast,
                        cand, pol))
    # Local-contrast stroke responses: bubble/panel interiors do not
    # respond to blackhat/tophat, letter strokes do.
    for k in (15, 25):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for op, pol in ((cv2.MORPH_BLACKHAT, "dark_on_light"),
                        (cv2.MORPH_TOPHAT, "light_on_dark")):
            resp = cv2.morphologyEx(gray, op, kernel)
            t, eta = otsu1(resp)
            thr = max(18.0, float(t))
            cand = resp > thr
            cov = float(cand.mean())
            if cov < 0.003 or cov > 0.80:
                continue
            contrast = float(np.median(resp[cand])) if cand.any() else 0.0
            geo0 = {"coverage": cov, "border_frac": 0.0,
                    "largest_box_frac": 0.0, "largest_fill": 0.0,
                    "dt_p90": 0.0, "n_components": 4}
            name = "blackhat" if op == cv2.MORPH_BLACKHAT else "tophat"
            raw.append((_score(geo0, eta, contrast), f"{name}{k}", eta,
                        contrast, cand, pol))
    if not raw:
        return np.zeros((h, w), bool), {"method": "none", "eta": 0.0,
                                        "contrast": 0.0, "coverage": 0.0,
                                        "polarity": "none", "solid_s3": False,
                                        "n_components": 0,
                                        "largest_box_frac": 0.0,
                                        "largest_fill": 0.0, "border_frac": 0.0,
                                        "dt_p90": 0.0, "score": -99.0}
    raw.sort(key=lambda r: -r[0])
    # Clean up the top candidates (plus best of each family) and rescore
    # on cleaned geometry, as the v2 spec requires.
    picks, seen_fam = [], set()
    for r in raw:
        fam = r[1].split(":")[0]
        if len(picks) < 14 or fam not in seen_fam:
            picks.append(r)
            seen_fam.add(fam)
        if len(picks) >= 18:
            break
    best = None
    for _rs, method, eta, contrast, cand, pol in picks:
        cleaned = _cleanup(cand)
        if not cleaned.any():
            continue
        geo = _geometry(cleaned)
        if geo["coverage"] < 0.002 or geo["coverage"] > 0.85:
            continue
        s = _score(geo, eta, contrast)
        if best is None or s > best[0]:
            best = (s, method, eta, contrast, cleaned, pol, geo)
    if best is None:
        return np.zeros((h, w), bool), {"method": "none", "eta": 0.0,
                                        "contrast": 0.0, "coverage": 0.0,
                                        "polarity": "none", "solid_s3": False,
                                        "n_components": 0,
                                        "largest_box_frac": 0.0,
                                        "largest_fill": 0.0, "border_frac": 0.0,
                                        "dt_p90": 0.0, "score": -99.0}
    s, method, eta, contrast, mask, pol, geo = best
    info = {"method": method, "eta": round(float(eta), 4),
            "contrast": round(float(contrast), 1), "polarity": pol,
            "score": round(float(s), 4),
            "coverage": round(geo["coverage"], 4),
            "n_components": geo["n_components"],
            "largest_box_frac": round(geo["largest_box_frac"], 4),
            "largest_fill": round(geo["largest_fill"], 4),
            "border_frac": round(geo["border_frac"], 4),
            "dt_p90": round(geo["dt_p90"], 2),
            "solid_s3": geo["solid_s3"]}
    return mask, info


# ---------------------------------------------------------------- helpers
def chapter_of(name: str) -> str:
    return Path(name).stem.split("_")[0]


def size_bucket(box) -> str:
    m = max(box[2] - box[0], box[3] - box[1])
    return ("single_small" if m <= 64 else "small" if m <= 128
            else "medium" if m <= 256 else "large")


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / max(1.0, union)


def cover_frac(inner, outer) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return ((ix2 - ix1) * (iy2 - iy1)
            / max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1])))


def inter_area(a, b) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return float(ix * iy) if ix > 0 and iy > 0 else 0.0


def read_yolo_labels(data_dir: Path, split: str, stem: str, w: int, h: int):
    p = data_dir / "labels" / split / (stem + ".txt")
    boxes = []
    if p.exists():
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(x) for x in t[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def quality_weight(info: dict) -> float:
    q = 1.0
    if info["eta"] < 0.55 or info["method"].startswith(("blackhat", "tophat")):
        q = 0.5
    if not (0.03 <= info["coverage"] <= 0.55):
        q = min(q, 0.5)
    if info["contrast"] < 30:
        q = min(q, 0.5)
    return q


# ---------------------------------------------------------------- build
def build(args) -> dict:
    kiuyha = Path(args.kiuyha_dir)
    v5 = Path(args.v5_dir)
    delta_dir = Path(args.delta_dir)
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "crops" / split).mkdir(parents=True, exist_ok=True)
        (out / "masks" / split).mkdir(parents=True, exist_ok=True)
    overlays_dir = Path(args.overlays)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    v5_entries = json.loads((v5 / "dataset.json").read_text())["entries"]
    v5_train = [e for e in v5_entries if e["split"] == "train"]
    v5_val = [e for e in v5_entries if e["split"] == "val"]
    v5_val_groups = {e["group"] for e in v5_val}
    domain_by_chapter = {}
    for e in v5_train:
        domain_by_chapter.setdefault(e["group"], Counter())[e["domain"]] += 1
    domain_by_chapter = {k: v.most_common(1)[0][0]
                         for k, v in domain_by_chapter.items()}
    # v5 same-page/same-size near-match index (transparency count only).
    v5_size_index = defaultdict(list)
    man_path = v5 / "manifest.csv"
    if man_path.exists():
        for row in csv.DictReader(open(man_path)):
            if row["split"] != "train":
                continue
            page = "_".join(row["id"].split("_")[:2])
            v5_size_index[page].append((int(row["box_w"]), int(row["box_h"])))

    kiuyha_val_chapters = {chapter_of(p.name)
                           for p in (kiuyha / "images" / "val").iterdir()
                           if p.suffix.lower() in IMG_EXTS}
    delta = json.loads((delta_dir / "delta.json").read_text())
    added, hn = delta["added"], delta["hn"]
    assert len(added) == 1466 and len(hn) == 128, (len(added), len(hn))

    # Copy v5 base byte-identical (train + val).
    entries = []
    for e in v5_entries:
        shutil.copyfile(v5 / e["crop"], out / e["crop"])
        shutil.copyfile(v5 / e["mask"], out / e["mask"])
        entries.append(dict(e))

    by_image = defaultdict(list)
    for i, r in enumerate(added):
        by_image[r["image"]].append(i)

    dropped = Counter()
    kept_rows = []
    overlay_pool = []  # (tag, eid)
    v5_near_matches = 0
    img_cache = {}

    def load_image(name):
        if name not in img_cache:
            if len(img_cache) > 4:
                img_cache.clear()
            img = cv2.imread(str(kiuyha / "images" / "train" / name),
                             cv2.IMREAD_COLOR)
            img_cache[name] = img
        return img_cache[name]

    # Deterministic order: score desc within image for self-dedup.
    order = sorted(range(len(added)),
                   key=lambda i: (added[i]["image"], -added[i]["score"]))
    kept_boxes_by_image = defaultdict(list)
    for idx in order:
        r = added[idx]
        label = r["label"]
        chapter = chapter_of(r["image"])
        box = [float(v) for v in r["box"]]
        bw, bh = box[2] - box[0], box[3] - box[1]
        reason = None
        if any(tok in r["image"] for tok in BANNED_TOKENS):
            reason = "banned_token"
        elif chapter in v5_val_groups or chapter in kiuyha_val_chapters:
            reason = "val_chapter_leak"
        elif label not in TYPE_MAP:
            reason = "unknown_label"
        elif bw < 6 or bh < 6:
            reason = "tiny_box"
        elif bw > 900 or bh > 900:
            reason = "huge_box"
        if reason:
            dropped[reason] += 1
            continue
        img = load_image(r["image"])
        if img is None:
            dropped["image_missing"] += 1
            continue
        H, W = img.shape[:2]
        if abs(W - r["w"]) > 2 or abs(H - r["h"]) > 2:
            dropped["image_size_mismatch"] += 1
            continue
        # Self-dedup among Moji boxes on the same image.
        if any(iou(box, kb) > 0.70 for kb in kept_boxes_by_image[r["image"]]):
            dropped["moji_self_dup"] += 1
            continue
        old_boxes = read_yolo_labels(kiuyha, "train",
                                     Path(r["image"]).stem, W, H)
        if any(iou(box, ob) > 0.30 or cover_frac(box, ob) > 0.50
               for ob in old_boxes):
            dropped["dedup_old_label"] += 1
            continue
        page = "_".join(Path(r["image"]).stem.split("_")[:2])
        if any(abs(bw - vw) <= 4 and abs(bh - vh) <= 4
               for vw, vh in v5_size_index.get(page, [])):
            v5_near_matches += 1
        bx1 = max(0, int(math.floor(box[0])))
        by1 = max(0, int(math.floor(box[1])))
        bx2 = min(W, int(math.ceil(box[2])))
        by2 = min(H, int(math.ceil(box[3])))
        if bx2 - bx1 < 6 or by2 - by1 < 6:
            dropped["tiny_box_clipped"] += 1
            continue
        ink, info = ink_mask_v2(img[by1:by2, bx1:bx2])
        cov = info["coverage"]
        if info["method"] == "none" or cov < 0.008:
            dropped["ink_empty"] += 1
            continue
        if cov > 0.65:
            dropped["ink_coverage_high"] += 1
            continue
        if info["solid_s3"] or (info["largest_box_frac"] >= 0.35
                                and info["largest_fill"] >= 0.60):
            dropped["solid_fill"] += 1
            continue
        if info["contrast"] < 18:
            dropped["ink_low_contrast"] += 1
            continue
        # Pad ring: shrink per side away from other text boxes.
        pad0 = min(48, max(8, int((by2 - by1) * 0.25)))
        pads = {"l": pad0, "t": pad0, "r": pad0, "b": pad0}
        others = list(old_boxes) + [added[j]["box"]
                                    for j in by_image[r["image"]] if j != idx]
        for ob in others:
            ox1, oy1, ox2, oy2 = (float(v) for v in ob)
            y_overlap = min(by2, oy2) - max(by1, oy1) > 0
            x_overlap = min(bx2, ox2) - max(bx1, ox1) > 0
            if y_overlap and ox2 <= bx1:
                pads["l"] = min(pads["l"], max(0, int(bx1 - ox2)))
            if y_overlap and ox1 >= bx2:
                pads["r"] = min(pads["r"], max(0, int(ox1 - bx2)))
            if x_overlap and oy2 <= by1:
                pads["t"] = min(pads["t"], max(0, int(by1 - oy2)))
            if x_overlap and oy1 >= by2:
                pads["b"] = min(pads["b"], max(0, int(oy1 - by2)))
        cx1 = max(0, bx1 - pads["l"])
        cy1 = max(0, by1 - pads["t"])
        cx2 = min(W, bx2 + pads["r"])
        cy2 = min(H, by2 + pads["b"])
        ring_area = (cx2 - cx1) * (cy2 - cy1) - (bx2 - bx1) * (by2 - by1)
        ring_intrusion = 0.0
        for ob in others:
            inter = inter_area([cx1, cy1, cx2, cy2], ob)
            inter -= inter_area([bx1, by1, bx2, by2], ob)
            ring_intrusion = max(ring_intrusion, inter)
        if ring_intrusion > max(150.0, 0.02 * bw * bh):
            dropped["pad_ring_text"] += 1
            continue
        crop = img[cy1:cy2, cx1:cx2]
        mask = np.zeros(crop.shape[:2], np.uint8)
        mask[by1 - cy1:by2 - cy1, bx1 - cx1:bx2 - cx1] = \
            ink.astype(np.uint8) * 255
        eid = f"moji_{Path(r['image']).stem}_{idx:04d}"
        eid = "".join(c if c.isalnum() or c in "_-" else "_" for c in eid)
        cv2.imwrite(str(out / "crops" / "train" / f"{eid}.jpg"), crop,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "masks" / "train" / f"{eid}.png"), mask)
        size = size_bucket(box)
        repeat = REPEAT_MAP[label]
        if size == "single_small":
            repeat = min(3.0, repeat * 1.5)
        q = quality_weight(info)
        entries.append({
            "id": eid, "type": TYPE_MAP[label],
            "crop": f"crops/train/{eid}.jpg",
            "mask": f"masks/train/{eid}.png",
            "split": "train", "weight": q, "repeat": repeat,
            "window": True, "group": chapter,
            "domain": domain_by_chapter.get(chapter, "unknown"),
            "strata": f"moji_{label}|{size}",
        })
        kept_boxes_by_image[r["image"]].append(box)
        kept_rows.append({
            "id": eid, "label": label, "type": TYPE_MAP[label],
            "size": size, "chapter": chapter, "image": r["image"],
            "box_w": round(bw, 1), "box_h": round(bh, 1),
            "score": r["score"], "repeat": repeat, "weight": q,
            "pad": pads, "ring_area": int(ring_area),
            "ring_intrusion": round(ring_intrusion, 1),
            "delta_ink_density_ctd_report_only": r.get("ink_density"),
            **info})
        overlay_pool.append((label, size, eid))

    # Hard negatives: independent text-free verification only.
    hn_kept, hn_dropped = [], Counter()
    for i, r in enumerate(hn):
        chapter = chapter_of(r["source_image"])
        if (any(tok in r["source_image"] for tok in BANNED_TOKENS)
                or chapter in v5_val_groups
                or chapter in kiuyha_val_chapters):
            hn_dropped["leak_or_banned"] += 1
            continue
        img = cv2.imread(str(delta_dir / "hn" / r["file"]), cv2.IMREAD_COLOR)
        if img is None:
            hn_dropped["image_missing"] += 1
            continue
        _ink, info = ink_mask_v2(img)
        # Text-free = no plausible stroke mask. Art edges produce either
        # solid blobs (rejected geometry) or high coverage; both fail.
        text_free = (info["coverage"] <= 0.02
                     or (info["solid_s3"] and info["coverage"] > 0.65))
        if not text_free:
            hn_dropped["ink_present_unverified"] += 1
            continue
        eid = f"moji_hn_{i:03d}_{Path(r['file']).stem}"[:110]
        eid = "".join(c if c.isalnum() or c in "_-" else "_" for c in eid)
        cv2.imwrite(str(out / "crops" / "train" / f"{eid}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "masks" / "train" / f"{eid}.png"),
                    np.zeros(img.shape[:2], np.uint8))
        entries.append({
            "id": eid, "type": "hardneg",
            "crop": f"crops/train/{eid}.jpg",
            "mask": f"masks/train/{eid}.png",
            "split": "train", "weight": 1.0, "repeat": 1,
            "window": True, "group": chapter,
            "domain": domain_by_chapter.get(chapter, "unknown"),
            "strata": f"moji_hn|{r['label']}",
        })
        hn_kept.append({"id": eid, "label": r["label"], "chapter": chapter,
                        **info})

    (out / "dataset.json").write_text(json.dumps({"entries": entries}, indent=1))

    # Overlay contact sheets: stratified by label + size, plus HN kept.
    def overlay_pair(eid):
        crop = cv2.imread(str(out / "crops" / "train" / f"{eid}.jpg"))
        m = cv2.imread(str(out / "masks" / "train" / f"{eid}.png"),
                       cv2.IMREAD_GRAYSCALE)
        ov = crop.copy()
        ov[m > 0] = (0.45 * ov[m > 0]
                     + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        pair = np.hstack([crop, ov])
        scale = min(1.0, 480 / max(1, pair.shape[1]))
        if scale < 1.0:
            pair = cv2.resize(pair, (int(pair.shape[1] * scale),
                                     int(pair.shape[0] * scale)))
        canvas = np.full((pair.shape[0] + 22, 480, 3), 255, np.uint8)
        canvas[22:22 + pair.shape[0], :pair.shape[1]] = pair
        cv2.putText(canvas, eid[:58], (4, 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 0), 1, cv2.LINE_AA)
        return canvas

    picks = []
    for label in ("sfx", "bubble", "free", "box", "diegetic"):
        pool = [eid for lab, _sz, eid in overlay_pool if lab == label]
        step = max(1, len(pool) // 12)
        picks += [(label, eid) for eid in pool[::step][:12]]
    ss = [eid for _lab, sz, eid in overlay_pool if sz == "single_small"]
    picks += [("single_small", eid) for eid in ss[::max(1, len(ss) // 12)][:12]]
    picks += [("hn_kept", r["id"]) for r in hn_kept[:12]]
    sheets = []
    for s in range(0, len(picks), 12):
        cells = [overlay_pair(eid) for _tag, eid in picks[s:s + 12]]
        rows = []
        for rr in range(0, len(cells), 3):
            row = cells[rr:rr + 3]
            mh = max(c.shape[0] for c in row)
            row = [np.vstack([c, np.full((mh - c.shape[0], 480, 3), 255,
                                          np.uint8)]) for c in row]
            while len(row) < 3:
                row.append(np.full((mh, 480, 3), 255, np.uint8))
            rows.append(np.hstack(row))
        sheet = np.vstack(rows)
        name = f"contact_{s // 12:02d}.jpg"
        cv2.imwrite(str(overlays_dir / name), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        sheets.append(name)
    (overlays_dir / "picks.json").write_text(json.dumps(
        [{"tag": t, "id": e} for t, e in picks], indent=1))

    covs = np.array([r["coverage"] for r in kept_rows]) if kept_rows \
        else np.zeros(1)
    eff = Counter()
    for r in kept_rows:
        eff[r["label"]] += r["repeat"]
    eff_total = sum(eff.values()) or 1.0
    merged_train = [e for e in entries if e["split"] == "train"]
    merged_val = [e for e in entries if e["split"] == "val"]
    train_groups = {e["group"] for e in merged_train}
    val_groups = {e["group"] for e in merged_val}
    stats = {
        "base_v5": {"entries": len(v5_entries), "train": len(v5_train),
                    "val": len(v5_val), "val_groups": sorted(v5_val_groups)},
        "delta": {"added": len(added), "hn": len(hn),
                  "by_label": dict(Counter(r["label"] for r in added))},
        "moji_kept": len(kept_rows),
        "moji_kept_by_label": dict(Counter(r["label"] for r in kept_rows)),
        "moji_kept_by_type": dict(Counter(r["type"] for r in kept_rows)),
        "moji_kept_by_size": dict(Counter(r["size"] for r in kept_rows)),
        "moji_kept_chapters": len({r["chapter"] for r in kept_rows}),
        "moji_dropped": dict(dropped),
        "moji_dropped_total": int(sum(dropped.values())),
        "hn_kept": len(hn_kept),
        "hn_kept_by_label": dict(Counter(r["label"] for r in hn_kept)),
        "hn_dropped": dict(hn_dropped),
        "merged": {"entries": len(entries), "train": len(merged_train),
                   "val": len(merged_val),
                   "train_by_type": dict(Counter(e["type"]
                                                 for e in merged_train)),
                   "val_by_type": dict(Counter(e["type"]
                                               for e in merged_val))},
        "effective_repeat_by_label": {k: round(v, 1) for k, v in eff.items()},
        "effective_bubble_share": round(eff.get("bubble", 0) / eff_total, 4),
        "coverage": {
            "mean": round(float(covs.mean()), 4),
            "median": round(float(np.median(covs)), 4),
            "p10": round(float(np.percentile(covs, 10)), 4),
            "p90": round(float(np.percentile(covs, 90)), 4),
            "max": round(float(covs.max()), 4)},
        "method": dict(Counter(r["method"].split(":")[0]
                               for r in kept_rows)),
        "polarity": dict(Counter(r["polarity"] for r in kept_rows)),
        "solid_s3_kept": int(sum(1 for r in kept_rows if r["solid_s3"])),
        "quality_weight": dict(Counter(str(r["weight"]) for r in kept_rows)),
        "v5_same_page_same_size_near_matches_report_only": v5_near_matches,
        "leak": {"train_val_group_overlap": sorted(train_groups & val_groups),
                 "val_entries_unchanged": merged_val == v5_val,
                 "moji_val_chapter_kept": int(sum(
                     1 for r in kept_rows
                     if r["chapter"] in v5_val_groups
                     or r["chapter"] in kiuyha_val_chapters))},
        "overlay_sheets": sheets,
        "overlay_picks": len(picks),
    }
    # Pre-registered gate: broken-build detector, not a quality claim.
    gate = {
        "kept>=500": len(kept_rows) >= 500,
        "sfx_kept>=100": stats["moji_kept_by_label"].get("sfx", 0) >= 100,
        "single_small_kept>=60":
            stats["moji_kept_by_size"].get("single_small", 0) >= 60,
        "solid_s3_kept==0": stats["solid_s3_kept"] == 0,
        "coverage_median_0.03_0.45": 0.03 <= stats["coverage"]["median"] <= 0.45,
        "coverage_p90<=0.65": stats["coverage"]["p90"] <= 0.65,
        "bubble_effective_share<=0.35": stats["effective_bubble_share"] <= 0.35,
        "leak0": (not stats["leak"]["train_val_group_overlap"]
                  and stats["leak"]["moji_val_chapter_kept"] == 0),
        "val332_unchanged": (len(merged_val) == 332
                             and stats["leak"]["val_entries_unchanged"]),
        "accounted_1466": len(kept_rows) + sum(dropped.values()) == 1466,
        "hn_accounted_128": len(hn_kept) + sum(hn_dropped.values()) == 128,
    }
    stats["gate"] = gate
    stats["gate_pass"] = all(gate.values())
    Path(args.stats).write_text(json.dumps(
        {"summary": stats, "kept_rows": kept_rows, "hn_kept_rows": hn_kept},
        indent=1))
    md = ["## Moji -> CTD dataset build (gate before train)", "",
          f"- v5 base train/val: {len(v5_train)}/{len(v5_val)} "
          f"(val groups {sorted(v5_val_groups)}, unchanged: "
          f"{stats['leak']['val_entries_unchanged']})",
          f"- Moji added kept/dropped: {len(kept_rows)}/"
          f"{sum(dropped.values())} of 1466; by label "
          f"{stats['moji_kept_by_label']}; by size "
          f"{stats['moji_kept_by_size']}",
          f"- dropped reasons: {dict(dropped)}",
          f"- HN kept/dropped: {len(hn_kept)}/{sum(hn_dropped.values())} "
          f"of 128; {dict(hn_dropped)}",
          f"- merged train/val: {len(merged_train)}/{len(merged_val)}; "
          f"train by type {stats['merged']['train_by_type']}",
          f"- coverage mean/median/p90: {stats['coverage']['mean']}/"
          f"{stats['coverage']['median']}/{stats['coverage']['p90']}; "
          f"solid S3 kept {stats['solid_s3_kept']}; method "
          f"{stats['method']}; polarity {stats['polarity']}",
          f"- effective repeat by label {stats['effective_repeat_by_label']}"
          f" (bubble share {stats['effective_bubble_share']})",
          f"- leak: {stats['leak']}",
          f"- GATE {'PASS' if stats['gate_pass'] else 'FAIL'}: {gate}", ""]
    Path(args.stats_md).write_text("\n".join(md))
    print("\n".join(md))
    return stats


def selftest() -> None:
    rng = np.random.default_rng(0)
    # White bubble + black strokes on dark art: mask must be strokes,
    # not the solid bubble interior (the v4 solid-fill failure).
    img = np.full((200, 300, 3), 40, np.uint8)
    cv2.ellipse(img, (150, 100), (130, 80), 0, 0, 360, (245, 245, 245), -1)
    for i, x in enumerate(range(70, 240, 24)):
        cv2.rectangle(img, (x, 70 + (i % 3) * 18), (x + 12, 118),
                      (10, 10, 10), -1)
    mask, info = ink_mask_v2(img)
    assert 0.03 < info["coverage"] < 0.35, info
    assert not info["solid_s3"], info
    # Light SFX strokes on dark background.
    img2 = np.full((160, 260, 3), 30, np.uint8)
    for x in range(30, 230, 32):
        cv2.line(img2, (x, 30), (x + 18, 130), (240, 240, 240), 9)
    _m2, info2 = ink_mask_v2(img2)
    assert 0.05 < info2["coverage"] < 0.55, info2
    # Blank crop: near-empty ink.
    img3 = np.full((160, 260, 3), 200, np.uint8)
    img3 += rng.integers(0, 4, img3.shape).astype(np.uint8)
    _m3, info3 = ink_mask_v2(img3)
    assert info3["coverage"] <= 0.02 or info3["contrast"] < 18, info3
    print("selftest PASS", info, info2, info3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kiuyha-dir", default="")
    ap.add_argument("--v5-dir", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--stats", default="moji_ctd_stats.json")
    ap.add_argument("--stats-md", default="moji_ctd_stats.md")
    ap.add_argument("--overlays", default="overlays")
    ap.add_argument("cmd", nargs="?", default="build",
                    choices=["build", "selftest"])
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
        return
    stats = build(args)
    raise SystemExit(0 if stats["gate_pass"] else 1)


if __name__ == "__main__":
    main()
