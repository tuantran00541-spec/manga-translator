"""PIL mini-D6 generator: exact alpha_core / alpha_halo smoke data.

Renders pseudo-glyph text (real letters via a TTF when available,
stroke-shape glyphs otherwise) over varied backgrounds (flat,
gradient, screentone dots, blurred blocks), composites a soft glow
halo, and writes exact core/halo alpha PNGs + d6_manifest.json in the
same layout the train loader consumes from Worker A's export. Smoke
only — proves plumbing, never used for verdicts.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORDS = ["BOOM", "CRASH", "SHINE", "GLOW", "STAR", "MOON", "FIRE", "WAVE",
         "KRAK", "DOOM", "LIGHT", "POW", "ZAP", "ROAR", "FLASH", "NOVA"]


def find_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_bg(rng, size=256):
    kind = rng.choice(["flat", "gradient", "tone", "blocks", "dark"])
    if kind == "flat":
        c = tuple(rng.randint(150, 255) for _ in range(3))
        return Image.new("RGB", (size, size), c), kind
    if kind == "dark":
        c = tuple(rng.randint(10, 70) for _ in range(3))
        return Image.new("RGB", (size, size), c), kind
    if kind == "gradient":
        a = np.linspace(rng.randint(0, 120), rng.randint(150, 255), size)
        img = np.repeat(a[None, :, None], size, axis=0)
        img = np.repeat(img, 3, axis=2).astype(np.uint8)
        return Image.fromarray(img), kind
    if kind == "tone":
        img = np.full((size, size, 3), 230, np.uint8)
        step = rng.choice([6, 8, 10])
        for y in range(0, size, step):
            for x in range(0, size, step):
                img[y:y + 3, x:x + 3] = 120
        return Image.fromarray(img), kind
    img = Image.new("RGB", (size, size), (200, 200, 200))
    d = ImageDraw.Draw(img)
    for _ in range(14):
        x0, y0 = rng.randint(0, size - 60), rng.randint(0, size - 60)
        d.rectangle([x0, y0, x0 + rng.randint(20, 90), y0 + rng.randint(20, 90)],
                    fill=tuple(rng.randint(60, 240) for _ in range(3)))
    return img.filter(ImageFilter.GaussianBlur(3)), kind


def glyph_alpha(rng, size=256):
    """Exact core alpha: rendered text (alpha channel = coverage)."""
    layer = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(layer)
    word = rng.choice(WORDS)
    fs = rng.randint(28, 64)
    font = find_font(fs)
    x = rng.randint(10, 60)
    y = rng.randint(30, size - 90)
    d.text((x, y), word, font=font, fill=255)
    if rng.random() < 0.5:  # second line / extra strokes
        d.text((x + rng.randint(-10, 30), y + fs + 6),
               rng.choice(WORDS), font=find_font(max(18, fs - 14)), fill=255)
    return np.asarray(layer).astype(np.float32) / 255.0


def make_sample(rng, size=256):
    bg, bg_kind = make_bg(rng, size)
    core = glyph_alpha(rng, size)
    if rng.random() < 0.18:  # negative: no glyph
        core = np.zeros_like(core)
    dil = np.asarray(Image.fromarray((core * 255).astype(np.uint8)).filter(
        ImageFilter.MaxFilter(rng.choice([9, 13, 17])))).astype(np.float32) / 255.0
    halo = np.asarray(Image.fromarray((dil * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(rng.uniform(3.0, 8.0)))).astype(np.float32) / 255.0
    halo = np.clip(halo - core, 0, 1)
    core_rgb = np.array([rng.choice([255, 20, 240]), rng.choice([255, 30, 220]),
                         rng.choice([255, 40, 200])], np.float32)
    halo_rgb = np.array([255, 250, 230], np.float32) if core_rgb.mean() > 128 \
        else np.array([240, 240, 255], np.float32)
    img = np.asarray(bg).astype(np.float32)
    img = img * (1 - halo[..., None]) + halo_rgb * halo[..., None] * 0.85
    img = img * (1 - core[..., None]) + core_rgb * core[..., None]
    return (np.clip(img, 0, 255).astype(np.uint8),
            (core > 0.5).astype(np.uint8) * 255,
            (halo > 0.08).astype(np.uint8) * 255, bg_kind,
            bool(core.any()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("crops", "core", "halo"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = random.Random(1234 + args.seed)
    entries = []
    for split, n in (("train", args.n_train), ("val", args.n_val)):
        for i in range(n):
            img, core, halo, bg_kind, has = make_sample(rng)
            cid = f"smoke_{split}_{i:04d}"
            Image.fromarray(img).save(out / "crops" / f"{cid}.png")
            Image.fromarray(core).save(out / "core" / f"{cid}.png")
            Image.fromarray(halo).save(out / "halo" / f"{cid}.png")
            entries.append({
                "id": cid, "crop": f"crops/{cid}.png",
                "core": f"core/{cid}.png", "halo": f"halo/{cid}.png",
                "series": "smoke-synth", "type": "glow" if has else "negative",
                "split": split, "bg": bg_kind})
    (out / "d6_manifest.json").write_text(json.dumps(
        {"version": "smoke-d6-v1", "entries": entries}, indent=1))
    print(f"smoke D6: {len(entries)} entries -> {out}")


if __name__ == "__main__":
    main()
