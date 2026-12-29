#!/usr/bin/env python3
"""App variant only, after mask_builder fix; compare vs bench-rows app."""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from bench import page_boxes, load_pages, box_metrics, strata, WT, OUT
sys.path.insert(0, str(WT))
os.environ.setdefault("MANGA_LAMA_DYNAMIC_MODEL",
    str(Path.home() / "workspace/vm-clean-timing-20261221/wt/models/lama-winner-a125-opset18.onnx"))
from app.detector.mask_builder import bubble_border_protect_mask
from app.inpaint.lama_inpainter import Inpainter
from app.pipelines.manga import MANGA_PROFILE
from app.pipelines.manhwa import MANHWA_PROFILE

inp = Inpainter(); inp._ensure_session()
rows = []
t_all = 0.0
for name, fmt, page in load_pages():
    image = cv2.imread(page["original"])
    boxes, meta = page_boxes(page)
    if not boxes:
        continue
    opts = (MANGA_PROFILE if fmt == "manga" else MANHWA_PROFILE).inpaint_kwargs()
    h, w = image.shape[:2]
    all_letters = np.zeros((h, w), np.uint8)
    for b in boxes:
        if b.letters is not None and np.asarray(b.letters).shape == (b.y2-b.y1, b.x2-b.x1):
            all_letters[b.y1:b.y2, b.x1:b.x2] |= (np.asarray(b.letters) > 0).astype(np.uint8) * 255
        elif b.mask is not None:
            all_letters[b.y1:b.y2, b.x1:b.x2] |= b.mask
    all_letters_dil = cv2.dilate(all_letters, np.ones((9, 9), np.uint8)) > 0
    protect = bubble_border_protect_mask((h, w), boxes, image)
    t0 = time.perf_counter()
    clean = inp.inpaint(image, boxes, **opts)
    dt = time.perf_counter() - t0; t_all += dt
    if name == "manga-d04b-p14":
        cv2.imwrite(str(OUT / "diag-p14-app-after.jpg"), clean, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / "diag-ddff-app-after.png"), clean[377:670, 572:1030])
    gray_r = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
    gray_c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.int16)
    for b, m in zip(boxes, meta):
        mm = box_metrics(image, clean, b, all_letters_dil, gray_r, gray_c)
        if protect is not None:
            win = np.zeros((h, w), bool)
            win[max(0,b.y1-24):b.y2+24, max(0,b.x1-24):b.x2+24] = True
            ch = np.abs(gray_c - gray_r) > 30
            mm["border_damage_px"] = int((ch & protect & win).sum())
        rows.append({"page": name, "fmt": fmt, "box": m["id"], **mm})
    print(name, fmt, len(boxes), round(dt, 2), flush=True)
(OUT / "verify-app-rows.json").write_text(json.dumps(rows))
old = json.load(open(OUT / "bench-rows.json"))
for fmt in ("manga", "manhwa"):
    new = [r for r in rows if r["fmt"] == fmt]
    oldsub = [r for r in old if r["fmt"] == fmt]
    def agg(rs, get):
        ink = sum(get(r)["ink_px"] for r in rs)
        ret = sum(get(r)["retained_px"] for r in rs)
        return (f"n={len(rs)} retained%={100*ret/max(1,ink):.3f} retpx={ret} "
                f"dmg={sum(get(r)['damage_px'] for r in rs)} "
                f"borderdmg={sum(get(r).get('border_damage_px',0) for r in rs)} "
                f"retbad={sum(1 for r in rs if get(r)['retained_frac']>0.05)}")
    print(fmt, "BEFORE", agg(oldsub, lambda r: r["variants"]["app"]))
    print(fmt, "AFTER ", agg(new, lambda r: r))
    print(fmt, "raw   ", agg(oldsub, lambda r: r["variants"]["raw"]))
    print(fmt, "stored", agg(oldsub, lambda r: r["variants"]["stored_clean"]))
print("app total s", round(t_all, 1))
worst = sorted([r for r in rows if r["fmt"]=="manga"], key=lambda r: -r["retained_px"])[:8]
for r in worst:
    print("worst", r["page"], r["box"], r["retained_px"], "/", r["ink_px"], "dmg", r["damage_px"])
