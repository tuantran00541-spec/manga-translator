"""Rebuild glow oracles + tiny cores with oracle_v2. Writes overlays2/ sheets."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/hatch/workspace/p0-eval-lock-20261215/scripts")
from ctd_prob import ctd_prob
from oracle_v2 import build_v2

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
DATA = f"{ROOT}/data"
MODELS = {"wudang": f"{DATA}/models/ctd_wudang.onnx", "ch124": f"{DATA}/models/ctd_ch124.onnx"}
SLICE_DIR = {"wudang": f"{DATA}/wudang/slices", "ch124": f"{DATA}/ch124/slices"}
OV2 = f"{ROOT}/overlays2"
os.makedirs(OV2, exist_ok=True)

def font(sz=18):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()

def overlay_crop(crop_rgb, core, oracle):
    ov = crop_rgb.copy()
    ov[oracle] = (0.45 * ov[oracle] + 0.55 * np.array([255, 60, 60])).astype(np.uint8)
    ov[core] = (0.35 * ov[core] + 0.65 * np.array([60, 255, 60])).astype(np.uint8)
    return ov

cases = json.load(open(f"{ROOT}/cases_draft.json"))
_prob = {}
def prob_for(series, sl, im):
    k = (series, sl)
    if k not in _prob:
        p = f"{DATA}/prob_{series}_{sl.replace('.png','')}.npz"
        if os.path.exists(p):
            _prob[k] = np.load(p)["p"].astype(np.float32)
        else:
            _prob[k] = ctd_prob(im, MODELS[series])  # no disk cache (quota)
    return _prob[k]

def core_px(case):
    if not case.get("core_gt_path"):
        return 0
    a = np.asarray(Image.open(os.path.join(ROOT, case["core_gt_path"])).convert("L"))
    return int((a > 127).sum())

overlay_items = []
rebuilt = []
for case in cases:
    series = case["series"]
    is_glow = case["stratum"] == "glow"
    tiny = core_px(case) < 200 and case["stratum"] != "hard_negative"
    if series == "synthetic-tone" and case["stratum"] == "screentone":
        # synthetic: GT mask is exact
        rid = case["slice"].replace("_crop.png", "")
        gt = np.asarray(Image.open(f"{DATA}/ctd-eval/raw/{rid}_mask.png").convert("L")) > 127
        Image.fromarray((gt * 255).astype(np.uint8)).save(os.path.join(ROOT, case["core_gt_path"]))
        case["core_recipe"] = "synthetic GT mask (exact)"
        rebuilt.append(case["id"]); continue
    if not (is_glow or tiny):
        continue
    marker = f"{ROOT}/oracle/{case['id']}_v2.json"
    if os.path.exists(marker) and series in SLICE_DIR:
        st = json.load(open(marker))
        case["core_recipe"] = "silver v2: CTD prob>0.5 ∪ ink-evidence components, fill holes (scripts/oracle_v2.py)"
        if is_glow:
            case["oracle_stats"] = st
            case["oracle_recipe"] = "silver v2: core(prob+ink) ∪ tight halo(dist<=R<=12, prob/dev evidence) + closing1 + dilation2, hard cap dist<=R+3 (scripts/oracle_v2.py)"
            sl = case["slice"]; box = case["box"]
            im = Image.open(os.path.join(SLICE_DIR[series], sl)).convert("RGB")
            arr = np.asarray(im)
            m = 48
            x1, y1, x2, y2 = box
            cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
            cx2, cy2 = min(arr.shape[1], x2 + m), min(arr.shape[0], y2 + m)
            core = np.asarray(Image.open(os.path.join(ROOT, case["core_gt_path"])).convert("L"))[cy1:cy2, cx1:cx2] > 127
            oracle = np.asarray(Image.open(os.path.join(ROOT, case["oracle_mask_path"])).convert("L"))[cy1:cy2, cx1:cx2] > 127
            overlay_items.append((case["id"], arr[cy1:cy2, cx1:cx2], overlay_crop(arr[cy1:cy2, cx1:cx2], core, oracle)))
        rebuilt.append(case["id"])
        continue
    if series in SLICE_DIR:
        sl = case["slice"]; box = case["box"]
        im = Image.open(os.path.join(SLICE_DIR[series], sl)).convert("RGB")
        arr = np.asarray(im)
        prob = prob_for(series, sl, im)
        m = 48
        x1, y1, x2, y2 = box
        cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
        cx2, cy2 = min(arr.shape[1], x2 + m), min(arr.shape[0], y2 + m)
        crop = arr[cy1:cy2, cx1:cx2]
        res = build_v2(crop, prob[cy1:cy2, cx1:cx2], [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1])
        full_c = np.zeros(arr.shape[:2], dtype=np.uint8)
        full_c[cy1:cy2, cx1:cx2][res["core"]] = 255
        Image.fromarray(full_c).save(os.path.join(ROOT, case["core_gt_path"]))
        case["core_recipe"] = "silver v2: CTD prob>0.5 ∪ ink-evidence components, fill holes (scripts/oracle_v2.py)"
        if is_glow:
            full_o = np.zeros(arr.shape[:2], dtype=np.uint8)
            full_o[cy1:cy2, cx1:cx2][res["oracle"]] = 255
            Image.fromarray(full_o).save(os.path.join(ROOT, case["oracle_mask_path"]))
            case["oracle_stats"] = res["stats"]
            case["oracle_recipe"] = "silver v2: core(prob+ink) ∪ tight halo(dist<=R<=12, prob/dev evidence) + closing1 + dilation2, hard cap dist<=R+3 (scripts/oracle_v2.py)"
            overlay_items.append((case["id"], crop, overlay_crop(crop, res["core"], res["oracle"])))
        json.dump(res["stats"], open(marker, "w"))
        rebuilt.append(case["id"])
        print("rebuilt", case["id"], res["stats"], flush=True)
    elif case["id"].startswith("raw-"):
        rid = case["slice"].replace("_crop.png", "")
        im = Image.open(f"{DATA}/ctd-eval/raw/{rid}_crop.png").convert("RGB")
        arr = np.asarray(im)
        h, w = arr.shape[:2]
        prob = ctd_prob(im, MODELS["ch124"])
        raw_gt = np.asarray(Image.open(f"{DATA}/ctd-eval/raw/{rid}_mask.png").convert("L")) > 127
        res = build_v2(arr, prob, [0, 0, w, h], raw_gt=raw_gt)
        Image.fromarray((res["core"] * 255).astype(np.uint8)).save(os.path.join(ROOT, case["core_gt_path"]))
        case["core_recipe"] = "silver v2: refined raw GT ∪ ink-evidence components (scripts/oracle_v2.py)"
        if is_glow:
            Image.fromarray((res["oracle"] * 255).astype(np.uint8)).save(os.path.join(ROOT, case["oracle_mask_path"]))
            case["oracle_stats"] = res["stats"]
            case["oracle_recipe"] = "silver v2: core ∪ tight halo(R<=12) + closing1 + dilation2 (scripts/oracle_v2.py)"
            overlay_items.append((case["id"], arr, overlay_crop(arr, res["core"], res["oracle"])))
        rebuilt.append(case["id"])
        print("rebuilt", case["id"], res["stats"])

f = font()
for s in range(0, len(overlay_items), 6):
    batch = overlay_items[s:s+6]
    cells = []
    for cid, orig, ov in batch:
        tw = 520
        def rs(a):
            im = Image.fromarray(a); return im.resize((tw, int(im.size[1] * tw / im.size[0])))
        o1, o2 = rs(orig), rs(ov)
        cell = Image.new("RGB", (tw * 2, max(o1.size[1], o2.size[1]) + 28), (25, 25, 25))
        d = ImageDraw.Draw(cell)
        d.rectangle([0, 0, tw * 2, 26], fill=(30, 90, 160)); d.text((6, 4), cid + "  v2 orig|oracle(red)+core(green)", fill=(255, 255, 255), font=f)
        cell.paste(o1, (0, 28)); cell.paste(o2, (tw, 28))
        cells.append(cell)
    H = sum(c.size[1] for c in cells)
    S = Image.new("RGB", (1040, H), (0, 0, 0)); y = 0
    for c in cells:
        S.paste(c, (0, y)); y += c.size[1]
    S.save(f"{OV2}/ov2_{s//6:02d}.jpg", quality=88)
    print("sheet", s // 6)

json.dump(cases, open(f"{ROOT}/cases_draft.json", "w"), indent=1, ensure_ascii=False)
print("rebuilt total", len(rebuilt), "overlays", len(overlay_items))
