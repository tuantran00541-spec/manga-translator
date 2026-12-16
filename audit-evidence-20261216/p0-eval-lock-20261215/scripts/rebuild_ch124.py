"""Targeted rebuild: ch124 glow cases with prob-only core + tight halo
(ink-evidence floods on speedline backgrounds)."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
sys.path.insert(0, "/home/hatch/workspace/p0-eval-lock-20261215/scripts")
from ctd_prob import ctd_prob
from oracle_v2 import _anchored, _dev_local

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
DATA = f"{ROOT}/data"
MODEL = f"{DATA}/models/ctd_ch124.onnx"
SLICE_DIR = f"{DATA}/ch124/slices"
TARGETS = ["ch124-001_36-b00", "ch124-001_36-b02", "ch124-001_37-b00", "ch124-001_37-b02",
           "ch124-001_37-b04", "ch124-001_37-b05", "ch124-001_37-b06", "ch124-001_37-b07",
           "ch124-001_38-b00", "ch124-001_38-b01", "ch124-001_38-b02", "ch124-001_41-b01",
           "ch124-001_42-b00", "ch124-001_45-b00", "ch124-001_46-b01", "ch124-001_46-b03"]

def font(sz=18):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()

def overlay_crop(crop_rgb, core, oracle):
    ov = crop_rgb.copy()
    ov[oracle] = (0.45 * ov[oracle] + 0.55 * np.array([255, 60, 60])).astype(np.uint8)
    ov[core] = (0.35 * ov[core] + 0.65 * np.array([60, 255, 60])).astype(np.uint8)
    return ov

cases = json.load(open(f"{ROOT}/cases_draft.json"))
by_id = {c["id"]: c for c in cases}
_prob = {}
items = []
for cid in TARGETS:
    case = by_id[cid]
    sl, box = case["slice"], case["box"]
    im = Image.open(os.path.join(SLICE_DIR, sl)).convert("RGB")
    arr = np.asarray(im)
    if sl not in _prob:
        _prob[sl] = ctd_prob(im, MODEL)
    prob = _prob[sl]
    m = 48
    x1, y1, x2, y2 = box
    cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
    cx2, cy2 = min(arr.shape[1], x2 + m), min(arr.shape[0], y2 + m)
    crop = arr[cy1:cy2, cx1:cx2]
    pcp = prob[cy1:cy2, cx1:cx2]
    b = [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]
    core = _anchored(pcp > 0.5, b)
    # bright-glyph ink: very bright or cyan-dominant pixels near prob evidence
    f = crop.astype(np.float32)
    L = f.mean(axis=2)
    cyan = (f[..., 2] > 110) & (f[..., 2] > f[..., 0] + 15)
    bright = (L > 165) | cyan
    near = ndimage.binary_dilation(pcp > 0.10, iterations=4)
    ink = _anchored(bright & near, b, min_area=40)
    core = core | ink
    core = _anchored(core, b, min_area=20)
    dev = _dev_local(crop)
    R = 8
    dist = ndimage.distance_transform_edt(~core)
    halo = (dist <= R) & ((pcp > 0.08) | (dev > 20))
    u = ndimage.binary_closing(core | halo, iterations=1)
    lab, n = ndimage.label(u)
    if n:
        keep = set(np.unique(lab[core])) - {0}
        u = np.isin(lab, list(keep))
    oracle = ndimage.binary_dilation(u, iterations=2) & (dist <= R + 3)
    oracle |= core
    full_c = np.zeros(arr.shape[:2], dtype=np.uint8); full_c[cy1:cy2, cx1:cx2][core] = 255
    full_o = np.zeros(arr.shape[:2], dtype=np.uint8); full_o[cy1:cy2, cx1:cx2][oracle] = 255
    Image.fromarray(full_c).save(os.path.join(ROOT, case["core_gt_path"]))
    Image.fromarray(full_o).save(os.path.join(ROOT, case["oracle_mask_path"]))
    st = {"R": R, "core_px": int(core.sum()), "oracle_px": int(oracle.sum()),
          "oracle_over_core": round(float(oracle.sum() / max(core.sum(), 1)), 2)}
    case["oracle_stats"] = st
    case["core_recipe"] = "silver v3-ch124: CTD prob>0.5 ∪ bright/cyan glyph ink near prob evidence (scripts/rebuild_ch124.py)"
    case["oracle_recipe"] = "silver v3-ch124: core ∪ tight halo(dist<=8, prob>0.08/dev>20) + closing1 + dilation2 (scripts/rebuild_ch124.py)"
    items.append((cid, crop, overlay_crop(crop, core, oracle)))
    print(cid, st, flush=True)

f = font()
for s in range(0, len(items), 6):
    batch = items[s:s+6]
    cells = []
    for cid, orig, ov in batch:
        tw = 520
        def rs(a):
            im = Image.fromarray(a); return im.resize((tw, int(im.size[1] * tw / im.size[0])))
        o1, o2 = rs(orig), rs(ov)
        cell = Image.new("RGB", (tw * 2, max(o1.size[1], o2.size[1]) + 28), (25, 25, 25))
        d = ImageDraw.Draw(cell)
        d.rectangle([0, 0, tw * 2, 26], fill=(120, 30, 140)); d.text((6, 4), cid + "  v3 orig|oracle(red)+core(green)", fill=(255, 255, 255), font=f)
        cell.paste(o1, (0, 28)); cell.paste(o2, (tw, 28))
        cells.append(cell)
    H = sum(c.size[1] for c in cells)
    S = Image.new("RGB", (1040, H), (0, 0, 0)); y = 0
    for c in cells:
        S.paste(c, (0, y)); y += c.size[1]
    S.save(f"{ROOT}/overlays2/ov3_{s//6:02d}.jpg", quality=88)
    print("sheet", s // 6)
json.dump(cases, open(f"{ROOT}/cases_draft.json", "w"), indent=1, ensure_ascii=False)
print("done")
