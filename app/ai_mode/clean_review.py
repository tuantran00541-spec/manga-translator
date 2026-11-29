from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.ai_mode.vision_json import request_vision_json
from app.region_policy import overlap_share

OVERLAP = 0.3
MIN_SIDE_PX = 10
MAX_AREA_RATIO = 0.4
MARGIN_PX = 6
CROP_PAD_PX = 24
MAX_CROP_SIDE = 900
SHEET_SIDE = 2048
TAG_PX = 30
GAP_PX = 8
CLEAN_REVIEW_EFFORT = "low"

CLEAN_REVIEW_PROMPT = (
    "IMAGE: a sheet of manga before/after crop pairs (black tag = pair id). LEFT is raw with text; RIGHT is after erasure.\n"
    "QUESTION: compared with LEFT, does RIGHT still need re-cleaning because of EITHER:\n"
    "  (1) leftover erased text (letter fragments, ghost strokes, dark outlines), OR\n"
    "  (2) obvious erasure damage (heavy blurry smudges, blotches, or melted/warped background lines where text sat)?\n"
    "TIE-BREAKER: These are regions intended for cleanup. Text identical in LEFT and RIGHT is retained source text and MUST be flagged. Do not flag unrelated surrounding text, intact borders, or paper grain.\n"
    'ANSWER with JSON only: {"residue":["<id>"]} ([] when all pairs are clean).'
)


@dataclass(frozen=True)
class Crop:
    id: str
    page_index: int
    rect: tuple[int, int, int, int]
    image: np.ndarray


def _is_spotless_flat_clean(
    original: np.ndarray,
    clean: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> bool:
    """Return True when `original` had lettering inside the box and `clean` is a completely uniform flat fill."""
    h, w = clean.shape[:2]
    ix1, iy1 = max(0, x1 + 2), max(0, y1 + 2)
    ix2, iy2 = min(w, x2 - 2), min(h, y2 - 2)
    if ix2 - ix1 < 6 or iy2 - iy1 < 6:
        return False
    orig_patch = original[iy1:iy2, ix1:ix2]
    clean_patch = clean[iy1:iy2, ix1:ix2]
    if orig_patch.size == 0 or clean_patch.size == 0:
        return False
    if float(np.std(orig_patch)) < 8.0:
        return False
    return float(np.std(clean_patch)) < 3.5 and (int(clean_patch.max()) - int(clean_patch.min())) <= 18


def crops_for(page_index: int, original: np.ndarray, clean: np.ndarray, boxes) -> list[Crop]:
    h, w = clean.shape[:2]
    out = []
    for n, (x1, y1, x2, y2) in enumerate(boxes):
        # A flat result is not proof of success: it may have erased artwork.
        # Only skip if surrounding raw pixels independently support a flat fill.
        if _is_spotless_flat_clean(original, clean, x1, y1, x2, y2):
            pad = 8
            a, b, c, d = max(0, x1-pad), max(0, y1-pad), min(w, x2+pad), min(h, y2+pad)
            patch = original[b:d, a:c]
            ring = np.ones(patch.shape[:2], dtype=bool)
            ring[max(0,y1-b):min(d-b,y2-b), max(0,x1-a):min(c-a,x2-a)] = False
            if ring.any() and float(np.std(patch[ring], axis=0).max()) < 3.5:
                if np.max(np.abs(np.median(patch[ring], axis=0) - np.median(clean[y1:y2,x1:x2], axis=(0,1)))) < 12:
                    continue
        cx1, cy1 = max(0, x1 - CROP_PAD_PX), max(0, y1 - CROP_PAD_PX)
        cx2, cy2 = min(w, x2 + CROP_PAD_PX), min(h, y2 + CROP_PAD_PX)
        if cx2 - cx1 < MIN_SIDE_PX or cy2 - cy1 < MIN_SIDE_PX:
            continue
        before, after = original[cy1:cy2, cx1:cx2], clean[cy1:cy2, cx1:cx2]
        crop = np.hstack([before, np.full((before.shape[0], GAP_PX, 3), 255, np.uint8), after])
        scale = min(1.0, MAX_CROP_SIDE / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out.append(Crop(f"{page_index + 1}.{n + 1}", page_index, (x1, y1, x2, y2), crop))
    return out


def pack(crops: list[Crop]) -> list[tuple[np.ndarray, list[Crop]]]:
    sheets, placed, rows = [], [], []
    x = y = row_h = 0

    def flush():
        nonlocal placed, rows
        if placed:
            height = max(top + c.image.shape[0] + TAG_PX for _, top, c in rows)
            width = max(left + max(c.image.shape[1], 70) for left, _, c in rows)
            sheet = np.full((height, width, 3), 255, np.uint8)
            for left, top, crop in rows:
                ch, cw = crop.image.shape[:2]
                cv2.rectangle(sheet, (left, top), (left + max(cw, 70), top + TAG_PX - 2), (0, 0, 0), -1)
                cv2.putText(sheet, crop.id, (left + 4, top + TAG_PX - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)
                sheet[top + TAG_PX:top + TAG_PX + ch, left:left + cw] = crop.image
            sheets.append((sheet, placed))
        placed, rows = [], []

    for crop in sorted(crops, key=lambda c: -c.image.shape[0]):
        ch, cw = crop.image.shape[0] + TAG_PX, max(crop.image.shape[1], 70)
        if x and x + cw > SHEET_SIDE:
            x, y, row_h = 0, y + row_h + GAP_PX, 0
        if y and y + ch > SHEET_SIDE:
            flush()
            x = y = row_h = 0
        rows.append((x, y, crop))
        placed.append(crop)
        x, row_h = x + cw + GAP_PX, max(row_h, ch)
    flush()
    return sheets


def _covered(box, others) -> bool:
    return any(overlap_share(box, other) >= OVERLAP for other in others)


def review_sheet(provider, model: str, api_key: str, sheet: np.ndarray, crops: list[Crop]) -> tuple[list[Crop], float | None]:
    result = request_vision_json(provider, model, api_key, CLEAN_REVIEW_PROMPT, [("SHEET OF CROPS", sheet)],
                                 max_tokens=1000000, reasoning_effort=CLEAN_REVIEW_EFFORT, stage="review")
    flagged = {str(item) for item in result.data.get("residue") or [] if isinstance(item, (str, int, float))}
    return [crop for crop in crops if crop.id in flagged], result.estimated_cost_usd
