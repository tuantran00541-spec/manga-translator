import csv, os, json
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
DATA = f"{ROOT}/data"
R4 = "/home/hatch/workspace/harness-research-20261215/round4-results"
OUT = f"{ROOT}/sheets"

def font(sz=18):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()

def sheet(items, name, cols=4, tw=420):
    rows = (len(items) + cols - 1) // cols
    ths = [min(int(im.size[1] * tw / im.size[0]), 460) for _, im in items]
    cellh = (max(ths) if ths else 100) + 30
    S = Image.new("RGB", (cols * tw, rows * cellh), (30, 30, 30))
    d = ImageDraw.Draw(S); f = font()
    for i, (lab, im) in enumerate(items):
        r, c = divmod(i, cols); x, y = c * tw, r * cellh
        th = min(int(im.size[1] * tw / im.size[0]), 460)
        S.paste(im.resize((tw, th)), (x, y + 26))
        d.rectangle([x, y, x + tw, y + 24], fill=(30, 90, 180))
        d.text((x + 5, y + 3), lab, fill=(255, 255, 255), font=f)
    S.save(f"{OUT}/{name}.jpg", quality=86)
    print(name, len(items))

def crop_box(im, box, pad=0.15):
    x1, y1, x2, y2 = box; w, h = im.size
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return im.crop((max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)))

pool_keys = set()
for r in json.load(open(f"{OUT}/cand_pool.json")):
    pool_keys.add((r["_ch"], r["slice"], int(r["box_idx"])))

items = []
for ch in ["wudang", "ch124"]:
    rows = list(csv.DictReader(open(f"{R4}/harness4-{ch}/r4-{ch}/per_box.csv")))
    for r in rows:
        if (ch, r["slice"], int(r["box_idx"])) in pool_keys:
            continue
        if float(r["ghost_A0"]) >= 5 or float(r["fringe_A0"]) >= 25 or r["gv3_risk"] == "1":
            sp = f"{DATA}/{ch}/slices/{r['slice']}"
            if not os.path.exists(sp):
                continue
            im = Image.open(sp).convert("RGB")
            box = [int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])]
            lab = f"{ch} {r['slice']} b{r['box_idx']} g{float(r['ghost_A0']):.0f} f{float(r['fringe_A0']):.0f}"
            items.append((lab, crop_box(im, box)))
print("rest items", len(items))
for i in range(0, len(items), 24):
    sheet(items[i:i+24], f"rest_{i//24:02d}")

# villainous rest via eye jpgs if exist else skip (eye only for flagged)
vrows = list(csv.DictReader(open(f"{R4}/harness4-villainous/r4-villainous/per_box.csv")))
vpool = {(r["slice"], int(r["box_idx"])) for r in json.load(open(f"{OUT}/vill_pool.json"))}
vitems = []
for r in vrows:
    if (r["slice"], int(r["box_idx"])) in vpool:
        continue
    ep = f"{R4}/harness4-villainous/r4-villainous/eye/flag_{r['slice'].replace('.png','')}_b{int(r['box_idx']):03d}.jpg"
    if not os.path.exists(ep):
        continue
    im = Image.open(ep).convert("RGB"); w, h = im.size
    vitems.append((f"vill {r['slice']} b{r['box_idx']} g{float(r['ghost_A0']):.0f}", im.crop((0, 0, w // 3, h))))
print("vill rest", len(vitems))
for i in range(0, len(vitems), 24):
    sheet(vitems[i:i+24], f"villrest_{i//24:02d}")
