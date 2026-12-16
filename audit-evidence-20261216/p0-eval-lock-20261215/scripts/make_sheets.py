import csv, os, json
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
DATA = f"{ROOT}/data"
R4 = "/home/hatch/workspace/harness-research-20261215/round4-results"
OUT = f"{ROOT}/sheets"
os.makedirs(OUT, exist_ok=True)

def font(sz=22):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

def sheet(items, name, cols=3, tw=560):
    # items: (label, PIL image)
    rows = (len(items) + cols - 1) // cols
    ths = []
    for lab, im in items:
        w, h = im.size
        th = int(h * tw / w)
        ths.append(min(th, 620))
    cellh = max(ths) + 34 if ths else 100
    S = Image.new("RGB", (cols * tw, rows * cellh), (30, 30, 30))
    d = ImageDraw.Draw(S)
    f = font(20)
    for i, (lab, im) in enumerate(items):
        r, c = divmod(i, cols)
        x, y = c * tw, r * cellh
        w, h = im.size
        th = min(int(h * tw / w), 620)
        im2 = im.resize((tw, th))
        S.paste(im2, (x, y + 30))
        d.rectangle([x, y, x + tw, y + 28], fill=(180, 30, 30))
        d.text((x + 6, y + 4), lab, fill=(255, 255, 255), font=f)
    S.save(f"{OUT}/{name}.jpg", quality=88)
    print(name, len(items))

def crop_box(im, box, pad=0.18):
    x1, y1, x2, y2 = box
    w, h = im.size
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return im.crop((max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)))

pool = []
for ch in ["wudang", "ch124"]:
    rows = list(csv.DictReader(open(f"{R4}/harness4-{ch}/r4-{ch}/per_box.csv")))
    for r in rows:
        r["_ch"] = ch
        pool.append(r)

# candidates: ghost_A0>=20 OR gv3_risk=1 with ghost>=5
cand = [r for r in pool if float(r["ghost_A0"]) >= 20 or (r["gv3_risk"] == "1" and float(r["ghost_A0"]) >= 5)]
cand.sort(key=lambda r: (r["_ch"], r["slice"], int(r["box_idx"])))
print("cand", len(cand))
json.dump([{k: r[k] for k in r} for r in cand], open(f"{OUT}/cand_pool.json", "w"))

items = []
missing = []
for r in cand:
    sp = f"{DATA}/{r['_ch']}/slices/{r['slice']}"
    if not os.path.exists(sp):
        missing.append((r["_ch"], r["slice"]))
        continue
    im = Image.open(sp).convert("RGB")
    box = [int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])]
    lab = f"{r['_ch']} {r['slice']} b{r['box_idx']} g{float(r['ghost_A0']):.0f} f{float(r['fringe_A0']):.0f} gv3={r['gv3_risk']}"
    items.append((lab, crop_box(im, box)))
print("missing slices:", sorted(set(missing)))
for i in range(0, len(items), 12):
    sheet(items[i:i+12], f"pool_{i//12:02d}")

# villainous from eye jpgs (orig = left third)
vrows = list(csv.DictReader(open(f"{R4}/harness4-villainous/r4-villainous/per_box.csv")))
vcand = [r for r in vrows if float(r["ghost_A0"]) >= 15]
vcand.sort(key=lambda r: (r["slice"], int(r["box_idx"])))
vitems = []
for r in vcand:
    ep = f"{R4}/harness4-villainous/r4-villainous/eye/flag_{r['slice'].replace('.png','')}_b{int(r['box_idx']):03d}.jpg"
    if not os.path.exists(ep):
        continue
    im = Image.open(ep).convert("RGB")
    w, h = im.size
    orig = im.crop((0, 0, w // 3, h))
    lab = f"vill {r['slice']} b{r['box_idx']} g{float(r['ghost_A0']):.0f} f{float(r['fringe_A0']):.0f} gv3={r['gv3_risk']}"
    vitems.append((lab, orig))
print("vill items", len(vitems))
for i in range(0, len(vitems), 12):
    sheet(vitems[i:i+12], f"vill_{i//12:02d}")
json.dump(vcand, open(f"{OUT}/vill_pool.json", "w"))
