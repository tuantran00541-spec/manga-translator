"""Build eval cases: selection from eye labels + CTD prob + silver-oracle + overlays.
Outputs: cases_draft.json, oracle/*.png (full-slice oracle + core), overlays/*.jpg sheets.
"""
import csv, json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/hatch/workspace/p0-eval-lock-20261215/scripts")
from labels import LABELS, RAW
from ctd_prob import ctd_prob
from oracle import build_oracle

ROOT = "/home/hatch/workspace/p0-eval-lock-20261215"
DATA = f"{ROOT}/data"
R4 = "/home/hatch/workspace/harness-research-20261215/round4-results"
ORACLE_DIR = f"{ROOT}/oracle"
OV_DIR = f"{ROOT}/overlays"
os.makedirs(ORACLE_DIR, exist_ok=True)
os.makedirs(OV_DIR, exist_ok=True)

MODELS = {"wudang": f"{DATA}/models/ctd_wudang.onnx", "ch124": f"{DATA}/models/ctd_ch124.onnx",
          "villainous": f"{DATA}/models/ctd_ch124.onnx", "kunon": f"{DATA}/models/ctd_ch124.onnx",
          "busybody": f"{DATA}/models/ctd_ch124.onnx"}
SLICE_SRC = {
 "wudang": ("hayai-eval-v1/hayai-eval-slices-v1.zip:wudang/slices", f"{DATA}/wudang/slices"),
 "ch124": ("hayai-eval-v1/hayai-eval-slices-v1.zip:ch124/slices", f"{DATA}/ch124/slices"),
 "villainous": ("showcase-20261214 chapter pages (slices runner-packaged, re-slice required)", None),
}

def font(sz=18):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()

_prob_cache = {}
def prob_for(series, slice_name, img):
    key = (series, slice_name)
    if key not in _prob_cache:
        p = f"{DATA}/prob_{series}_{slice_name.replace('.png','')}.npz"
        if os.path.exists(p):
            _prob_cache[key] = np.load(p)["p"].astype(np.float32)
        else:
            pr = ctd_prob(img, MODELS[series])
            np.savez_compressed(p, p=pr.astype(np.float16))
            _prob_cache[key] = pr
    return _prob_cache[key]

def load_mask(path):
    return np.asarray(Image.open(path).convert("L")) > 127

def stats_of(core, oracle, R=None):
    return {"R": R, "core_px": int(core.sum()), "oracle_px": int(oracle.sum()),
            "oracle_over_core": round(float(oracle.sum() / max(core.sum(), 1)), 2)}

def per_box(series):
    rows = list(csv.DictReader(open(f"{R4}/harness4-{series}/r4-{series}/per_box.csv")))
    return {(r["slice"], int(r["box_idx"])): r for r in rows}

def overlay_crop(crop_rgb, core, oracle):
    ov = crop_rgb.copy()
    ov[oracle] = (0.45 * ov[oracle] + 0.55 * np.array([255, 60, 60])).astype(np.uint8)
    ov[core] = (0.35 * ov[core] + 0.65 * np.array([60, 255, 60])).astype(np.uint8)
    return ov

cases = []
overlay_items = []  # (case_id, orig_crop, overlay_crop)

# ---- manga pages (kunon, busybody): mined candidates + prob npy ----
MANGA_DIR = {"kunon": "/home/hatch/workspace/showcase-manga-20261214/chapter",
             "busybody": "/home/hatch/workspace/showcase-hayai-20261215/chapter"}
for series in ["kunon", "busybody"]:
    cands = {(c["page"], c["box_idx"]): c for c in
             json.load(open(f"{ROOT}/sheets/{series}_cands.json"))}
    for (_, pg, bi) in sorted([k for k in LABELS if k[0] == series], key=lambda k: (k[1], k[2])):
        stratum, subtype = LABELS[(series, pg, bi)]
        c = cands.get((pg, bi))
        if c is None:
            print("MISSING manga cand", series, pg, bi); continue
        box = c["box"]
        cid = f"{series}-{pg.replace('.png','')}-b{bi:02d}"
        cp = f"oracle/{cid}_core.png"
        if os.path.exists(f"{ROOT}/{cp}"):
            cases.append({"id": cid, "series": series, "slice": pg, "box": box,
                          "stratum": stratum, "subtype": subtype,
                          "source": f"showcase pages {MANGA_DIR[series]} (mined: scripts/mine_manga.py)",
                          "ghost_A0": None, "fringe_A0": None,
                          "gt_proxy": {"tone_mid": c["tone_mid"], "tone_peak": c["tone_peak"]},
                          "ctd_mask_packaged": None, "oracle_mask_path": None,
                          "core_gt_path": cp,
                          "core_recipe": "silver: CTD prob>0.5 components anchored in box (scripts/oracle.py)",
                          "eye_label": "eye-sheet labeled"})
            continue
        im = Image.open(os.path.join(MANGA_DIR[series], pg)).convert("RGB")
        arr = np.asarray(im)
        prob = np.load(f"{DATA}/prob_{series}_{pg.replace('.png','')}.npy").astype(np.float32)
        m = 48
        x1, y1, x2, y2 = box
        cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
        cx2, cy2 = min(arr.shape[1], x2 + m), min(arr.shape[0], y2 + m)
        res = build_oracle(arr[cy1:cy2, cx1:cx2], prob[cy1:cy2, cx1:cx2],
                           [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1])
        full_c = np.zeros(arr.shape[:2], dtype=np.uint8)
        full_c[cy1:cy2, cx1:cx2][res["core"]] = 255
        cp = f"oracle/{cid}_core.png"
        Image.fromarray(full_c).save(f"{ROOT}/{cp}")
        cases.append({"id": cid, "series": series, "slice": pg, "box": box,
                      "stratum": stratum, "subtype": subtype,
                      "source": f"showcase pages {MANGA_DIR[series]} (mined: scripts/mine_manga.py)",
                      "ghost_A0": None, "fringe_A0": None,
                      "gt_proxy": {"tone_mid": c["tone_mid"], "tone_peak": c["tone_peak"]},
                      "ctd_mask_packaged": None, "oracle_mask_path": None,
                      "core_gt_path": cp,
                      "core_recipe": "silver: CTD prob>0.5 components anchored in box (scripts/oracle.py)",
                      "eye_label": "eye-sheet labeled"})
    print(series, "done")


json.dump(cases, open(f"{ROOT}/cases_checkpoint.json", "w"), indent=1, ensure_ascii=False)
print("checkpoint after manga:", len(cases))

# ---- slice-based series (wudang, ch124) ----
for series in ["wudang", "ch124"]:
    pb = per_box(series)
    src_label, slice_dir = SLICE_SRC[series]
    keys = sorted([k for k in LABELS if k[0] == series], key=lambda k: (k[1], k[2]))
    for (_, sl, bi) in keys:
        stratum, subtype = LABELS[(series, sl, bi)]
        if stratum == "exclude_fragment":
            continue
        r = pb.get((sl, bi))
        if r is None:
            print("MISSING per_box", series, sl, bi); continue
        box = [int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])]
        cid = f"{series}-{sl.replace('.png','')}-b{bi:02d}"
        case = {"id": cid, "series": series, "slice": sl, "box": box, "stratum": stratum,
                "subtype": subtype, "source": src_label,
                "ghost_A0": float(r["ghost_A0"]), "fringe_A0": float(r["fringe_A0"]),
                "gt_proxy": {"gt_ghost": int(r["gt_ghost"]), "gt_eval": int(r["gt_eval"])},
                "ctd_mask_packaged": (f"data/wudang/masks/{sl}" if series == "wudang" else None),
                "oracle_mask_path": None, "core_gt_path": None, "eye_label": "pending"}
        # core GT for every local case; oracle only for glow (resumable)
        cp = f"oracle/{cid}_core.png"; op = f"oracle/{cid}_oracle.png"
        case["core_gt_path"] = cp
        case["core_recipe"] = "silver: CTD prob>0.5 components anchored in box (scripts/oracle.py)"
        m = 48
        x1, y1, x2, y2 = box
        if os.path.exists(f"{ROOT}/{cp}") and (stratum != "glow" or os.path.exists(f"{ROOT}/{op}")):
            if stratum == "glow":
                im = Image.open(os.path.join(slice_dir, sl)).convert("RGB")
                arr = np.asarray(im)
                cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
                cx2, cy2 = min(arr.shape[1], x2 + m), min(arr.shape[0], y2 + m)
                core = load_mask(f"{ROOT}/{cp}")[cy1:cy2, cx1:cx2]
                oracle = load_mask(f"{ROOT}/{op}")[cy1:cy2, cx1:cx2]
                case["oracle_mask_path"] = op
                case["oracle_stats"] = stats_of(core, oracle)
                case["oracle_recipe"] = "silver: CTD prob>0.5 core + prob>0.15 low + luminance-deviation halo(R) + closing2 + dilation2 (scripts/oracle.py)"
                overlay_items.append((cid, arr[cy1:cy2, cx1:cx2], overlay_crop(arr[cy1:cy2, cx1:cx2], core, oracle)))
            cases.append(case); continue
        im = Image.open(os.path.join(slice_dir, sl)).convert("RGB")
        arr = np.asarray(im)
        prob = prob_for(series, sl, im)
        cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
        cx2, cy2 = min(arr.shape[1], x2 + m), min(arr.shape[0], y2 + m)
        crop = arr[cy1:cy2, cx1:cx2]
        pcp = prob[cy1:cy2, cx1:cx2]
        res = build_oracle(crop, pcp, [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1])
        full_c = np.zeros(arr.shape[:2], dtype=np.uint8)
        full_c[cy1:cy2, cx1:cx2][res["core"]] = 255
        Image.fromarray(full_c).save(f"{ROOT}/{cp}")
        if stratum == "glow":
            full_o = np.zeros(arr.shape[:2], dtype=np.uint8)
            full_o[cy1:cy2, cx1:cx2][res["oracle"]] = 255
            Image.fromarray(full_o).save(f"{ROOT}/{op}")
            case["oracle_mask_path"] = op
            case["oracle_stats"] = res["stats"]
            case["oracle_recipe"] = "silver: CTD prob>0.5 core + prob>0.15 low + luminance-deviation halo(R) + closing2 + dilation2 (scripts/oracle.py)"
            overlay_items.append((cid, crop, overlay_crop(crop, res["core"], res["oracle"])))
        cases.append(case)
    print(series, "done", len([c for c in cases if c["series"] == series]))

# ---- villainous (no local slices; oracle deferred to runner re-slice) ----
pb = per_box("villainous")
for (_, sl, bi) in sorted([k for k in LABELS if k[0] == "villainous"], key=lambda k: (k[1], k[2])):
    stratum, subtype = LABELS[("villainous", sl, bi)]
    r = pb.get((sl, bi))
    if r is None:
        continue
    cases.append({"id": f"villainous-{sl.replace('.png','')}-b{bi:02d}", "series": "villainous",
                  "slice": sl, "box": [int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])],
                  "stratum": stratum, "subtype": subtype,
                  "source": SLICE_SRC["villainous"][0],
                  "ghost_A0": float(r["ghost_A0"]), "fringe_A0": float(r["fringe_A0"]),
                  "gt_proxy": {"gt_ghost": int(r["gt_ghost"]), "gt_eval": int(r["gt_eval"])},
                  "ctd_mask_packaged": None, "oracle_mask_path": None, "core_gt_path": None,
                  "eye_label": "eye-sheet (orig panel)", "oracle_recipe": "n/a (non-glow) or build after re-slice"})

# ---- raw crops ----
raw_dir = f"{DATA}/ctd-eval/raw"
for rid, (stratum, subtype) in RAW.items():
    if stratum == "exclude_fragment":
        continue
    series = rid.split("-")[0].split("_")[0]
    if rid.startswith("hay_a_mta"):
        series = "mta"
    elif rid.startswith("hay_a_sm"):
        series = "sm"
    elif rid.startswith(("tone_", "control_")):
        series = "synthetic-tone"
    crop_p = f"{raw_dir}/{rid}_crop.png"; mask_p = f"{raw_dir}/{rid}_mask.png"
    im = Image.open(crop_p).convert("RGB")
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    case = {"id": f"raw-{rid}", "series": series, "slice": f"{rid}_crop.png",
            "box": [0, 0, w, h], "stratum": stratum, "subtype": subtype,
            "source": "ctd-eval-v1/ctd-eval-v1.zip:raw", "ghost_A0": None, "fringe_A0": None,
            "gt_proxy": {"raw_gt_mask": f"data/ctd-eval/raw/{rid}_mask.png (noisy, refined for core GT)"},
            "ctd_mask_packaged": f"data/ctd-eval/raw/{rid}_mask.png",
            "oracle_mask_path": None, "core_gt_path": None, "eye_label": "pending"}
    prob = ctd_prob(im, MODELS["ch124"])
    raw_gt = np.asarray(Image.open(mask_p).convert("L")) > 127
    res = build_oracle(arr, prob, [0, 0, w, h], raw_gt=raw_gt)
    cp = f"oracle/raw-{rid}_core.png"
    Image.fromarray((res["core"] * 255).astype(np.uint8)).save(f"{ROOT}/{cp}")
    case["core_gt_path"] = cp
    case["core_recipe"] = "silver: raw GT refined by CTD prob>0.15 neighbourhood ∪ prob>0.5 core (scripts/oracle.py)"
    if stratum == "glow":
        op = f"oracle/raw-{rid}_oracle.png"
        Image.fromarray((res["oracle"] * 255).astype(np.uint8)).save(f"{ROOT}/{op}")
        case["oracle_mask_path"] = op
        case["oracle_stats"] = res["stats"]
        case["oracle_recipe"] = "silver: refined raw GT core + CTD prob low + halo(R) + closing2 + dilation2 (scripts/oracle.py)"
        overlay_items.append((case["id"], arr, overlay_crop(arr, res["core"], res["oracle"])))
    cases.append(case)
print("raw done")

# ---- overlay sheets (orig | overlay pairs, 6 per sheet) ----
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
        d.rectangle([0, 0, tw * 2, 26], fill=(160, 30, 30)); d.text((6, 4), cid + "  orig|oracle(red)+core(green)", fill=(255, 255, 255), font=f)
        cell.paste(o1, (0, 28)); cell.paste(o2, (tw, 28))
        cells.append(cell)
    H = sum(c.size[1] for c in cells)
    S = Image.new("RGB", (1040, H), (0, 0, 0)); y = 0
    for c in cells:
        S.paste(c, (0, y)); y += c.size[1]
    S.save(f"{OV_DIR}/ov_{s//6:02d}.jpg", quality=88)
    print("overlay sheet", s // 6, len(batch))

json.dump(cases, open(f"{ROOT}/cases_draft.json", "w"), indent=1, ensure_ascii=False)
from collections import Counter
print(Counter((c["stratum"], c["series"]) for c in cases))
print("total", len(cases), "overlays", len(overlay_items))
