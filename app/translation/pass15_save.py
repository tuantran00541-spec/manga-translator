"""Optional Pass 1.5 "save" filter.

After Pass 1 has removed SFX-only images, a vision model looks at the page
with Kiuyha boxes numbered and returns only the boxes worth keeping:

    {"save": [1, 3, 7]}

SAVE means exactly two kinds of box:
  1. dialogue inside a bubble (speech bubble, thought bubble, or a
     narration box carrying dialogue/narration that must be translated);
  2. free text that must be translated/kept (signs, handwriting, in-story
     system/UI text, subtitles/titles that need translation).

NOT save: SFX (drawn sound effects), credits/scanlator/watermark text,
junk or duplicate boxes, and boxes containing only artwork (faces, eyes,
line art) rather than text to translate. Boxes not in ``save`` are skipped
entirely: no CTD mask is built and LaMa never cleans them.

The feature is opt-in (``MANGA_PASS15_SAVE=1``) and off by default, so the
existing pipeline is unchanged when disabled.
"""
from __future__ import annotations

import json
import os
import re

PROMPT = """You are shown one manga/manhwa page image. Detected text boxes are outlined and numbered with large red labels (1, 2, 3, ...). The number sits at the top-left corner of its box.

Decide which numbered boxes to SAVE for translation and cleaning.

SAVE a box only if it is one of these two kinds:
1. Dialogue inside a bubble: speech bubble, thought bubble, or a narration box that carries dialogue or narration which must be translated.
2. Free text that must be translated or kept: text outside bubbles such as signs, handwriting, in-story system/UI text, or subtitles/titles that need translation.

Do NOT save:
- SFX: drawn sound-effect lettering.
- Credits, scanlator notes, or watermarks.
- Junk or duplicate boxes.
- Boxes that contain only artwork (faces, eyes, line art) and no text to translate.

Reply with ONLY this JSON, no explanation:
{"save": [<box numbers to save>]}
Use the exact numbers printed on the image. If nothing should be saved, reply {"save": []}."""


def enabled() -> bool:
    return os.getenv("MANGA_PASS15_SAVE", "").strip() in ("1", "true", "yes", "on")


def jpeg_quality() -> int:
    try:
        return max(50, min(100, int(os.getenv("MANGA_PASS15_JPEG_QUALITY", "90"))))
    except ValueError:
        return 90


def overlay_numbered(image, boxes):
    """Draw large high-contrast numbers at each box's top-left, offset above
    the box so the label does not cover the text inside."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(image).convert("RGB") if not hasattr(image, "convert") else image.convert("RGB")
    draw = ImageDraw.Draw(img)
    w = img.width
    font_size = max(28, w // 22)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default(size=font_size)
    for i, b in enumerate(boxes, start=1):
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(3, w // 300))
        label = str(i)
        tw = draw.textlength(label, font=font)
        lx = max(0, min(x1, w - tw - 12))
        ly = max(0, y1 - font_size - 10)
        draw.rectangle([lx - 4, ly - 2, lx + tw + 8, ly + font_size + 6], fill=(255, 0, 0))
        draw.text((lx + 2, ly), label, fill=(255, 255, 255), font=font)
    return img


def encode_jpeg(img, quality: int | None = None) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality or jpeg_quality())
    return buf.getvalue()


def parse_save(text: str, box_count: int) -> list[int]:
    """Extract the save list; tolerate code fences / surrounding prose.
    Returns sorted unique 1-based indices within range. On unparseable
    output returns all boxes (fail-open: never drop dialogue on a parse
    error)."""
    raw = str(text or "")
    match = re.search(r"\{[^{}]*\"save\"[^{}]*\}", raw, re.S)
    if not match:
        return list(range(1, box_count + 1))
    try:
        data = json.loads(match.group(0))
        save = data.get("save")
        if not isinstance(save, list):
            return list(range(1, box_count + 1))
    except Exception:
        return list(range(1, box_count + 1))
    out = []
    for v in save:
        try:
            n = int(v)
        except (TypeError, ValueError):
            continue
        if 1 <= n <= box_count and n not in out:
            out.append(n)
    return sorted(out)


def apply_save(boxes: list[dict], save: list[int]) -> tuple[int, int]:
    """Mark non-saved boxes pass1_skip_clean so CTD/LaMa skip them.
    Returns (kept, dropped)."""
    keep = set(save)
    kept = dropped = 0
    for i, rec in enumerate(boxes, start=1):
        if i in keep:
            kept += 1
        else:
            rec["pass1_skip_clean"] = True
            rec["pass15_dropped"] = True
            dropped += 1
    return kept, dropped
