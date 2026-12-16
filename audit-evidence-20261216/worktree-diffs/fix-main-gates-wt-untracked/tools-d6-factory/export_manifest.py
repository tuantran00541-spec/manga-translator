#!/usr/bin/env python3
"""Export D6 dataset in Worker-B loader layout (d6_manifest.json).

Local mode: manifest points at existing webp/png files in-place.
--png mode: copies dataset to --out with crops converted to PNG
(cv2-safe) and manifest rewritten. Used by the GitHub workflow for
artifact d6-dataset-v1.
"""
import argparse, json, os, shutil
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=None, help="output dir for --png mode")
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    man = [json.loads(l) for l in open(os.path.join(args.dataset, "manifest.jsonl"))]
    entries = []
    outdir = args.out or args.dataset
    if args.png:
        for sub in ["crops", "core", "halo"]:
            os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    for m in man:
        sid, split = m["id"], m["split"]
        if m.get("canvas_source") == "real_plate":
            series = f"agnes-{m['plate_hash']}"
        else:
            series = f"d6-synth-{m.get('synth_kind', 'art')}"
        if args.png:
            Image.open(os.path.join(args.dataset, split, "img", sid + ".webp")).convert("RGB") \
                .save(os.path.join(outdir, "crops", sid + ".png"))
            shutil.copy(os.path.join(args.dataset, split, "alpha", sid + "_core.png"),
                        os.path.join(outdir, "core", sid + ".png"))
            shutil.copy(os.path.join(args.dataset, split, "alpha", sid + "_halo.png"),
                        os.path.join(outdir, "halo", sid + ".png"))
            crop, core, halo = f"crops/{sid}.png", f"core/{sid}.png", f"halo/{sid}.png"
        else:
            crop = f"{split}/img/{sid}.webp"
            core = f"{split}/alpha/{sid}_core.png"
            halo = f"{split}/alpha/{sid}_halo.png"
        entries.append({"id": sid, "crop": crop, "core": core, "halo": halo,
                        "series": series, "type": m["stratum"], "split": split,
                        "box": m["box"], "canvas_source": m.get("canvas_source")})
    with open(os.path.join(outdir, "d6_manifest.json"), "w") as f:
        json.dump({"version": "d6-dataset-v1", "entries": entries}, f, indent=1)
    print(f"d6_manifest.json: {len(entries)} entries -> {outdir}")

if __name__ == "__main__":
    main()
