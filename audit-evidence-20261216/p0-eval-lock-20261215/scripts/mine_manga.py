"""Mine kunon/busybody pages: CTD components -> candidate boxes grouped by proximity; tone score; sheets."""
import os, json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/hatch/workspace/p0-eval-lock-20261215/scripts")
from ctd_prob import ctd_prob, components
from scipy import ndimage

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
MODEL = f"{ROOT}/data/models/ctd_ch124.onnx"

def font(sz=18):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()

def group_boxes(comps, gap=60):
    """Merge component bboxes whose expanded boxes overlap (union-find)."""
    n = len(comps)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    for i in range(n):
        for j in range(i + 1, n):
            a, b = comps[i], comps[j]
            if not (a["x2"] + gap < b["x1"] or b["x2"] + gap < a["x1"] or a["y2"] + gap < b["y1"] or b["y2"] + gap < a["y1"]):
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(comps[i])
    out = []
    for g in groups.values():
        out.append({"x1": min(c["x1"] for c in g), "y1": min(c["y1"] for c in g),
                    "x2": max(c["x2"] for c in g), "y2": max(c["y2"] for c in g),
                    "ncomp": len(g), "area": sum(c["area"] for c in g)})
    return out

def tone_score(gray, box, prob):
    """Screentone evidence: periodic dot pattern in non-text pixels of box (FFT peak ratio) + gray-level occupancy."""
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2].astype(np.float32)
    pmask = prob[y1:y2, x1:x2] > 0.35
    if crop.size < 400:
        return 0.0, 0.0
    bg = crop[~ndimage.binary_dilation(pmask, iterations=3)]
    if bg.size < 200:
        return 0.0, 0.0
    mid = float(((bg > 40) & (bg < 215)).mean())
    # FFT on bg-filled crop (text filled with bg median)
    filled = crop.copy()
    filled[pmask] = np.median(bg)
    f = np.abs(np.fft.rfft2(filled - filled.mean()))
    f[:2, :2] = 0
    peak = float(f.max() / (f.mean() + 1e-6))
    return mid, peak

def mine(series, chap_dir, pages):
    cands = []
    for pg in pages:
        path = os.path.join(chap_dir, pg)
        im = Image.open(path).convert("RGB")
        gray = np.asarray(im.convert("L"))
        prob_p = f"{ROOT}/data/prob_{series}_{pg.replace('.png','')}.npy"
        if os.path.exists(prob_p):
            prob = np.load(prob_p).astype(np.float32)
        else:
            prob = ctd_prob(im, MODEL)
            np.save(prob_p, prob.astype(np.float16))
        comps, _ = components(prob, thr=0.35, min_area=60)
        boxes = group_boxes(comps, gap=70)
        for bi, b in enumerate(boxes):
            w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
            if w < 40 or h < 25 or w > 1000 or h > 1200:
                continue
            mid, peak = tone_score(gray, [b["x1"], b["y1"], b["x2"], b["y2"]], prob)
            cands.append({"series": series, "page": pg, "box_idx": bi,
                          "box": [b["x1"], b["y1"], b["x2"], b["y2"]],
                          "ncomp": b["ncomp"], "area": b["area"],
                          "tone_mid": round(mid, 3), "tone_peak": round(peak, 2)})
        print(series, pg, "boxes", len(boxes))
    return cands

def sheets(cands, chap_dir, name):
    items = []
    for c in cands:
        im = Image.open(os.path.join(chap_dir, c["page"])).convert("RGB")
        x1, y1, x2, y2 = c["box"]; w, h = im.size
        pad = 30
        crop = im.crop((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)))
        lab = f"{c['series']} {c['page']} b{c['box_idx']} mid{c['tone_mid']} pk{c['tone_peak']}"
        items.append((lab, crop))
    cols, tw = 4, 420
    for s in range(0, len(items), 24):
        batch = items[s:s+24]
        rows = (len(batch) + cols - 1) // cols
        ths = [min(int(im.size[1] * tw / im.size[0]), 460) for _, im in batch]
        cellh = (max(ths) if ths else 100) + 30
        S = Image.new("RGB", (cols * tw, rows * cellh), (30, 30, 30))
        d = ImageDraw.Draw(S); f = font()
        for i, (lab, im) in enumerate(batch):
            r, cc = divmod(i, cols); x, y = cc * tw, r * cellh
            th = min(int(im.size[1] * tw / im.size[0]), 460)
            S.paste(im.resize((tw, th)), (x, y + 26))
            d.rectangle([x, y, x + tw, y + 24], fill=(30, 120, 60))
            d.text((x + 5, y + 3), lab, fill=(255, 255, 255), font=f)
        S.save(f"{ROOT}/sheets/{name}_{s//24:02d}.jpg", quality=86)
        print(name, s // 24, len(batch))

if __name__ == "__main__":
    kunon_dir = "/home/hatch/workspace/showcase-manga-20261214/chapter"
    busy_dir = "/home/hatch/workspace/showcase-hayai-20261215/chapter"
    kp = sorted(f for f in os.listdir(kunon_dir) if f.endswith(".png"))
    bp = sorted(f for f in os.listdir(busy_dir) if f.endswith(".png"))
    kc = mine("kunon", kunon_dir, kp)
    bc = mine("busybody", busy_dir, bp)
    json.dump(kc, open(f"{ROOT}/sheets/kunon_cands.json", "w"))
    json.dump(bc, open(f"{ROOT}/sheets/busybody_cands.json", "w"))
    sheets(kc, kunon_dir, "kunon")
    sheets(bc, busy_dir, "busy")
