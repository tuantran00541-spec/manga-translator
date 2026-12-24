"""Build CTD crop+mask dataset from the Kiuyha SFX-hard bbox dataset.

Mask GT is INDEPENDENT of CTD: ink segmentation inside the target bbox only
(multi-channel Otsu, polarity from the bbox border ring, morphology cleanup,
hole fill). No CTD probability is used anywhere.

Crop geometry matches production inference (app/detector/ctd_mask.py):
pad = clamp(8..48, 0.25*box_h) around the target box, clipped to the
context crop. Mask is positive only inside the target box; the pad ring is
negative (ghost/art-bleed supervision).

Output: <out>/crops/<split>/<id>.jpg, <out>/masks/<split>/<id>.png,
<out>/dataset.json (rig format), <out>/mask_stats.json, overlays for eye-check.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def otsu_sep(channel: np.ndarray):
    """Return (threshold, separability eta = between-class / total variance)."""
    hist = cv2.calcHist([channel], [0], None, [256], [0, 256]).ravel()
    hist = hist / max(hist.sum(), 1)
    omega = np.cumsum(hist)
    mu = np.cumsum(hist * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    valid = denom > 1e-9
    sigma_b2 = np.zeros(256)
    sigma_b2[valid] = (mu_t * omega[valid] - mu[valid]) ** 2 / denom[valid]
    t = int(np.argmax(sigma_b2))
    var_total = float(((np.arange(256) - mu_t) ** 2 * hist).sum())
    eta = float(sigma_b2[t] / var_total) if var_total > 1e-9 else 0.0
    return t, eta


def ink_mask(box_img: np.ndarray):
    """Ink inside one bbox. Returns (mask bool, info dict)."""
    h, w = box_img.shape[:2]
    gray = cv2.cvtColor(box_img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(box_img, cv2.COLOR_BGR2HSV)
    chans = {"gray": gray, "B": box_img[:, :, 0], "G": box_img[:, :, 1],
             "R": box_img[:, :, 2], "S": hsv[:, :, 1], "V": hsv[:, :, 2]}
    r = max(1, min(4, min(h, w) // 12))
    def border_of(m):
        return np.concatenate([m[:r].ravel(), m[-r:].ravel(),
                               m[:, :r].ravel(), m[:, -r:].ravel()])
    # Score every (channel, polarity) candidate: Otsu separability, ink
    # coverage prior (~25% of a tight text box), and background owning the
    # border ring. Border-median alone flips on banner/title boxes where
    # the surround outside the banner dominates the ring.
    best = None
    for name, ch in chans.items():
        t, eta = otsu_sep(ch)
        for pol, cand in (("dark_on_light", ch <= t), ("light_on_dark", ch > t)):
            cov = float(cand.mean())
            if cov < 0.003 or cov > 0.97:
                continue
            logit = np.log(cov / (1 - cov))
            score = (2.0 * eta - 0.8 * abs(logit - np.log(0.25 / 0.75))
                     - 1.5 * float(border_of(cand).mean()))
            if best is None or score > best[0]:
                best = (score, name, t, eta, ch, pol, cand)
    _, name, t, eta, ch, polarity, mask = best
    lo = ch[ch <= t]
    hi = ch[ch > t]
    lo_med = float(np.median(lo)) if lo.size else 0.0
    hi_med = float(np.median(hi)) if hi.size else 255.0
    ink_med, bg_class_med = ((lo_med, hi_med) if polarity == "dark_on_light"
                             else (hi_med, lo_med))
    contrast = abs(ink_med - bg_class_med)
    raw_cov = float(mask.mean())
    method = "otsu"
    # Fallback: local-contrast (adaptive) when Otsu is weak or coverage absurd.
    if eta < 0.55 or not (0.01 <= raw_cov <= 0.70):
        blur = cv2.medianBlur(gray, 5)
        bg_est = cv2.morphologyEx(
            blur, cv2.MORPH_CLOSE if polarity == "dark_on_light" else cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        diff = (bg_est.astype(np.int16) - gray.astype(np.int16)
                if polarity == "dark_on_light"
                else gray.astype(np.int16) - bg_est.astype(np.int16))
        thr = max(18.0, 0.35 * contrast)
        cand = diff > thr
        if 0.005 <= float(cand.mean()) <= 0.75:
            mask, method = cand, "adaptive_local"
    # Inverted-mask rescue: a white speech bubble / banner on a dark
    # surround can win Otsu as one huge component (letters become holes).
    # If coverage is high, one component dominates, and the complement
    # looks like letter strokes (>=3 components), ink is the complement.
    if float(mask.mean()) > 0.55:
        n0, _, st0, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8)
        if n0 > 1:
            largest = float(st0[1:, cv2.CC_STAT_AREA].max()) / max(mask.sum(), 1)
            comp = ~mask
            nc, _, stc, _ = cv2.connectedComponentsWithStats(
                comp.astype(np.uint8), 8)
            good = int((stc[1:, cv2.CC_STAT_AREA] >= max(4, 0.0004 * h * w)).sum()) if nc > 1 else 0
            if largest > 0.7 and good >= 3 and 0.02 <= float(comp.mean()) <= 0.5:
                mask = comp
                polarity = ("light_on_dark" if polarity == "dark_on_light"
                            else "dark_on_light")
                method += "+invert"
    # Morphology: drop specks, close 1px gaps, fill enclosed holes.
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    min_area = max(4, int(0.0004 * h * w))
    if n > 1:
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[lab].astype(np.uint8)
    # Drop border-touching slabs (dark surround / white panel sharing the
    # ink class): a component touching the bbox border and covering >8% of
    # the box is background geometry, not a glyph, unless it is all we have.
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
            if float(m2.mean()) >= 0.04 and dropped <= 6.0 * float(m2.mean()):
                m = m2
                method += "+slabdrop"
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Hole fill: background components not touching the border become ink.
    inv = (1 - m).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(inv, 4)
    if n2 > 1:
        border_labels = set(np.unique(np.concatenate(
            [lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])).tolist())
        holes = np.ones(n2, bool)
        holes[list(border_labels)] = False
        holes[0] = False
        # Cap hole size: letter counters fill, a whole bubble interior does not.
        _, _, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
        holes &= st2[:, cv2.CC_STAT_AREA] <= max(300, 0.05 * h * w)
        m = np.where(holes[lab2], 1, m).astype(np.uint8)
    info = {"channel": name, "otsu_t": int(t), "eta": round(eta, 4),
            "polarity": polarity, "contrast": round(contrast, 1),
            "method": method, "raw_coverage": round(raw_cov, 4),
            "coverage": round(float(m.mean()), 4)}
    return m.astype(bool), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="SFX dataset dir (manifest.csv + images/)")
    ap.add_argument("--out", default="")
    ap.add_argument("--overlays", type=int, default=24)
    ap.add_argument("--validate", default="",
                    help="validate an existing built dataset dir and exit")
    args = ap.parse_args()
    if args.validate:
        root = Path(args.validate)
        entries = json.loads((root / "dataset.json").read_text())["entries"]
        bad = []
        for e in entries:
            img = cv2.imread(str(root / e["crop"]), cv2.IMREAD_COLOR)
            msk = cv2.imread(str(root / e["mask"]), cv2.IMREAD_GRAYSCALE)
            if (img is None or msk is None or img.shape[:2] != msk.shape
                    or set(np.unique(msk).tolist()) - {0, 255}):
                bad.append(e["id"])
        tr = {e["group"] for e in entries if e["split"] == "train"}
        va = {e["group"] for e in entries if e["split"] == "val"}
        ok = not bad and not (tr & va)
        print(json.dumps({"entries": len(entries),
                          "by_split": dict(Counter(e["split"] for e in entries)),
                          "bad": bad[:10], "chapter_overlap": sorted(tr & va),
                          "validation": "PASS" if ok else "FAIL"}, indent=1))
        raise SystemExit(0 if ok else 1)
    src, out = Path(args.src), Path(args.out)
    rows = list(csv.DictReader(open(src / "manifest.csv")))
    entries, stats_rows = [], []
    for split in ("train", "val"):
        (out / "crops" / split).mkdir(parents=True, exist_ok=True)
        (out / "masks" / split).mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    overlay_candidates = []
    for i, r in enumerate(rows):
        img = cv2.imread(str(src / r["image"]), cv2.IMREAD_COLOR)
        assert img is not None, r["image"]
        H, W = img.shape[:2]
        bx1 = int(r["box_x1"]) - int(r["crop_x1"])
        by1 = int(r["box_y1"]) - int(r["crop_y1"])
        bx2 = int(r["box_x2"]) - int(r["crop_x1"])
        by2 = int(r["box_y2"]) - int(r["crop_y1"])
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(W, bx2), min(H, by2)
        if bx2 - bx1 < 4 or by2 - by1 < 4:
            stats_rows.append({"id": r["target_box_id"], "fail": "tiny_box"})
            continue
        box_img = img[by1:by2, bx1:bx2]
        ink, info = ink_mask(box_img)
        pad = min(48, max(8, int((by2 - by1) * 0.25)))
        cx1, cy1 = max(0, bx1 - pad), max(0, by1 - pad)
        cx2, cy2 = min(W, bx2 + pad), min(H, by2 + pad)
        crop = img[cy1:cy2, cx1:cx2]
        mask = np.zeros(crop.shape[:2], np.uint8)
        mask[by1 - cy1:by2 - cy1, bx1 - cx1:bx2 - cx1] = ink.astype(np.uint8) * 255
        eid = f"{r['chapter']}_{int(r['page']):03d}_{r['target_box_id']}"
        split = r["split"]
        cv2.imwrite(str(out / "crops" / split / f"{eid}.jpg"), crop,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "masks" / split / f"{eid}.png"), mask)
        cov = info["coverage"]
        quality = 1.0
        if info["eta"] < 0.55 or info["method"].startswith("adaptive"):
            quality = 0.5
        if not (0.03 <= cov <= 0.55):
            quality = min(quality, 0.5)
        if not (0.01 <= cov <= 0.70):
            quality = 0.25
        entries.append({
            "id": eid, "type": r["role"] or "unknown",
            "crop": f"crops/{split}/{eid}.jpg",
            "mask": f"masks/{split}/{eid}.png",
            "split": split, "weight": quality, "repeat": 1,
            "window": True, "group": r["chapter"],
            "domain": r["domain"], "strata": r["strata"],
        })
        stats_rows.append({"id": eid, "split": split, "chapter": r["chapter"],
                           "role": r["role"], "domain": r["domain"],
                           "box_w": bx2 - bx1, "box_h": by2 - by1,
                           "crop_w": cx2 - cx1, "crop_h": cy2 - cy1,
                           "quality_weight": quality, **info})
        overlay_candidates.append((i, eid, split, r, info))
    # Stratified overlay sample for eye-check.
    picks = []
    def take(pred, k, tag):
        c = [c for c in overlay_candidates if pred(c) and c[1] not in picks]
        step = max(1, len(c) // max(k, 1))
        for c in c[::step][:k]:
            picks.append(c[1])
            overlay_candidates[overlay_candidates.index(c)] = (*c[:4], {**c[4], "tag": tag})
    take(lambda c: c[4]["polarity"] == "light_on_dark", 6, "light_on_dark")
    take(lambda c: "outline" in c[3]["hard_flags"], 5, "outline")
    take(lambda c: "skewed" in c[3]["hard_flags"], 4, "skewed")
    take(lambda c: "large_sfx" in c[3]["hard_flags"], 4, "large_sfx")
    take(lambda c: c[4]["eta"] < 0.55, 5, "low_eta")
    take(lambda c: True, args.overlays, "plain")
    by_id = {e["id"]: e for e in entries}
    for eid in picks[:args.overlays + 12]:
        e = by_id[eid]
        crop = cv2.imread(str(out / e["crop"]))
        m = cv2.imread(str(out / e["mask"]), cv2.IMREAD_GRAYSCALE)
        ov = crop.copy()
        ov[m > 0] = (0.45 * ov[m > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        pair = np.hstack([crop, ov])
        cv2.imwrite(str(out / "overlays" / f"{eid}.png"), pair)
    (out / "dataset.json").write_text(json.dumps({"entries": entries}, indent=1))
    ok = [s for s in stats_rows if "fail" not in s]
    covs = np.array([s["coverage"] for s in ok])
    summary = {
        "entries": len(entries),
        "by_split": dict(Counter(e["split"] for e in entries)),
        "chapters_train": sorted({e["group"] for e in entries if e["split"] == "train"}),
        "chapters_val": sorted({e["group"] for e in entries if e["split"] == "val"}),
        "polarity": dict(Counter(s["polarity"] for s in ok)),
        "method": dict(Counter(s["method"] for s in ok)),
        "channel": dict(Counter(s["channel"] for s in ok)),
        "coverage_mean": round(float(covs.mean()), 4),
        "coverage_median": round(float(np.median(covs)), 4),
        "coverage_p10": round(float(np.percentile(covs, 10)), 4),
        "coverage_p90": round(float(np.percentile(covs, 90)), 4),
        "coverage_outside_1_70pct": int(((covs < 0.01) | (covs > 0.70)).sum()),
        "eta_below_0.55": int(sum(1 for s in ok if s["eta"] < 0.55)),
        "quality_weight": dict(Counter(str(s["quality_weight"]) for s in ok)),
        "fails": [s for s in stats_rows if "fail" in s],
        "overlay_picks": picks,
    }
    (out / "mask_stats.json").write_text(json.dumps(
        {"summary": summary, "rows": stats_rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
