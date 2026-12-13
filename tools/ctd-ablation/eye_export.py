#!/usr/bin/env python3
"""Worker F eye-export: run rig pipeline on runner for eye cases, export PNGs.

Per case (arm, chapter, unit): original, mask overlay, cleaned (light-clean +
leftover + per-box gate_and_reclean honoring arm CFG sweep/reclean), halo-band
overlay (resid-ink in mask band magenta), boxes.json (bbox/mask_source/alive/
letters/ghost/halo). Heavy compute runs on GitHub Actions only.
Usage: eye_export.py --out-dir eye-out [--cases cases.json]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import app_stage_ablation as R

CASES = [
    ("fringe_off", "wudang", "001_24"),
    ("largetext_off", "wudang", "001_16"), ("largetext_off", "wudang", "001_11"),
    ("largetext_off", "wudang", "001_58"), ("largetext_off", "wudang", "001_70"),
    ("largetext_off", "ch124", "001_37"),
    ("whitebubble_off", "ch124", "001_04"), ("whitebubble_off", "sm", "019_03"),
    ("opponent_off", "wudang", "001_53"),
    ("faint_off", "wudang", "001_53"), ("faint_off", "wudang", "001_49"),
    ("rotated_off", "sm", "019_02"),
    ("refine_trim_off", "ch124", "001_37"), ("refine_trim_off", "sm", "039_03"),
    ("bridge_off", "wudang", "001_100"),
    ("rescue_off", "sm", "019_01"), ("rescue_off", "kowloon", "page-03"),
    ("rescue_off", "ch124", "001_37"),
    ("enhanced_off", "sm", "019_02"), ("enhanced_off", "sm", "035_01"),
    ("probes_off", "sm", "032_00"),
    ("sweep_off", "wudang", "001_82"), ("sweep_off", "ch124", "001_37"),
    ("haloexpand_off", "wudang", "001_47"),
]

def halo_overlay(clean, mask_full):
    o = clean.copy()
    m = (mask_full > 127).astype(np.uint8)
    if not np.any(m):
        return o
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    band = (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)
    resid = R.rg._resid_ink(clean) & band
    o[band] = (0.7 * o[band] + 0.3 * np.array((255, 255, 0), np.float32)).astype(np.uint8)
    o[resid] = (255, 0, 255)
    return o

def run_case(arm, ch, unit, path, out):
    kd = R.load_kd(arm)
    R.cm.letter_mask = R.cached_lm
    kd.letter_mask = R.cached_lm
    arms = json.loads((HERE / "appstage_arms.json").read_text())
    R.apply_arm(kd, arms[arm]["ops"])
    det = kd.KiuyhaTextDetector(R.os.environ["MANGA_KIUYHA_MODEL"])
    inp = R.LightInpainter()
    img = cv2.imread(str(path))
    R._cache.clear(); R.LM_CALLS["n"] = 0
    boxes = det.detect(img)
    alive_boxes = [b for b in boxes if R.alive(b)]
    full_mask = R.mb.build_mask(img.shape[:2], alive_boxes, crop_img=img,
                                repair_ink=R.CFG["repair_ink"])
    clean = inp.inpaint_mask(img, full_mask)
    targets = alive_boxes
    for _ in range(R.CFG["leftover_passes"]):
        leftovers = det.leftover_boxes(clean, targets)
        if not leftovers:
            break
        clean = inp.inpaint(clean, leftovers)
        targets = leftovers
    recs = []
    for b in boxes:
        rec = {"box": [int(b.x1), int(b.y1), int(b.x2), int(b.y2)],
               "alive": R.alive(b), "mask_source": getattr(b, "mask_source", None),
               "letters_px": int(np.count_nonzero(getattr(b, "letters", []))),
               "deferred_reason": getattr(b, "deferred_reason", None)}
        if rec["alive"]:
            rect = tuple(rec["box"])
            if R.CFG["reclean"]:
                if R.CFG["sweep"]:
                    clean_b, g, recleaned = R.rg.gate_and_reclean(img, clean, rect, inp, mask=full_mask)
                else:
                    g = R.rg.ghost_check(img, clean, rect, mask=full_mask)
                    recleaned = False
                    clean_b = clean
                    if not g.ok and g.has_interior and g.real_interior:
                        clean_b = R.rg.reclean_ghost(clean, g, inp)
                        g = R.rg.ghost_check(img, clean_b, rect, mask=full_mask)
                        recleaned = True
            else:
                if R.CFG["sweep"]:
                    clean_b, _ = R.rg.sweep_shadow_residue(img, clean, rect, mask=full_mask)
                else:
                    clean_b = clean
                g = R.rg.ghost_check(img, clean_b, rect, mask=full_mask)
                recleaned = False
            clean = clean_b
            rec["ghost_px"] = int(g.ghost_px)
            rec["recleaned"] = bool(recleaned)
            bm = np.zeros(img.shape[:2], np.uint8)
            bmask = getattr(b, "mask", None)
            if bmask is not None and np.any(bmask):
                y1, x1 = max(0, b.y1), max(0, b.x1)
                sub = bmask[:img.shape[0]-y1, :img.shape[1]-x1]
                bm[y1:y1+sub.shape[0], x1:x1+sub.shape[1]] = (sub > 0).astype(np.uint8) * 255
            rec["halo_px"] = R.halo_px(clean_b, bm)
            rec["mask_px"] = int((bm > 127).sum())
        recs.append(rec)
    ovl = img.copy()
    m = full_mask > 127
    ovl[m] = (0.45 * ovl[m] + 0.55 * np.array((255, 0, 255), np.float32)).astype(np.uint8)
    for r in recs:
        c = (0, 255, 0) if r["alive"] else (0, 0, 255)
        cv2.rectangle(ovl, (r["box"][0], r["box"][1]), (r["box"][2], r["box"][3]), c, 3)
    d = out / f"{arm}__{ch}_{unit}"
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "orig.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(d / "mask_overlay.jpg"), ovl, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(d / "cleaned.jpg"), clean, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(d / "halo_band.jpg"), halo_overlay(clean, full_mask), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (d / "boxes.json").write_text(json.dumps(
        {"arm": arm, "chapter": ch, "unit": unit, "lm_calls": R.LM_CALLS["n"],
         "mask_px_total": int((full_mask > 127).sum()), "boxes": recs}, indent=1))
    print(f"{arm} {ch} {unit}: alive={len(alive_boxes)}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm", default="")  # internal: one arm per process (patches leak)
    args = ap.parse_args()
    out = Path(args.out_dir)
    cases = list(CASES)
    seen = {(c, u) for _, c, u in cases}
    cases += [("baseline", c, u) for c, u in sorted(seen)]
    if not args.arm:
        import subprocess
        for arm in sorted({a for a, _, _ in cases}):
            print(f"== arm {arm}", flush=True)
            subprocess.run([sys.executable, __file__, "--out-dir", str(out),
                            "--arm", arm], check=True)
        print("EYE EXPORT DONE", flush=True)
        return
    units = {(c, u): p for c, u, p in R.units_list(["wudang", "sm", "ch124", "kowloon"])}
    for arm, ch, unit in cases:
        if arm == args.arm:
            run_case(arm, ch, unit, units[(ch, unit)], out)

if __name__ == "__main__":
    main()
