"""Binary source-ink extraction for text objects."""
from __future__ import annotations

import cv2
import numpy as np

from app.detector.ink_mask import flat_background_ink
from app.mask_store import decode_mask_value


def source_ink(raw, obj):
    """Extract binary ink mask for a text object from raw BGR image or letters_mask."""
    if raw is None or not isinstance(obj.get("region"), dict):
        return None
    try:
        r = obj.get("ocr_text_region") or obj["region"]
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    h, w = raw.shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        return None
    pad = max(3, min(10, (y2 - y1) // 6))
    crop = raw[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0 or crop.size > 3_000_000 or min(crop.shape[:2]) < 4:
        return None

    # Pass 1: flat_background_ink (cleanest on white/black speech bubbles)
    ink = flat_background_ink(crop)
    if ink is not None and ink.any():
        fill = float((ink > 0).mean())
        if 0.003 <= fill <= 0.62:
            return (ink > 0).astype(np.uint8)

    # Pass 2: Opponent-Channel Otsu for saturated UI panels (blue/cyan/red/purple)
    bgr = crop[:, :, :3] if crop.ndim == 3 and crop.shape[2] >= 3 else None
    if bgr is not None:
        bgr_u8 = bgr if bgr.dtype == np.uint8 else np.clip(bgr, 0, 255).astype(np.uint8)
        ch_h, ch_w = bgr_u8.shape[:2]
        bh, bw = max(1, ch_h // 10), max(1, ch_w // 10)
        b_ring = np.concatenate([
            bgr_u8[:bh].reshape(-1, 3),
            bgr_u8[-bh:].reshape(-1, 3),
            bgr_u8[:, :bw].reshape(-1, 3),
            bgr_u8[:, -bw:].reshape(-1, 3),
        ], axis=0).astype(np.float32)
        bg_med = np.median(b_ring, axis=0)
        if float(bg_med.max() - bg_med.min()) >= 45.0:
            weak_ch = int(np.argmin(bg_med))
            _, hi = cv2.threshold(bgr_u8[:, :, weak_ch], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            border_hi = np.concatenate([hi[0, :], hi[-1, :], hi[:, 0], hi[:, -1]])
            fg = (hi == 0) if np.mean(border_hi > 0) >= 0.5 else (hi > 0)
            if 0.01 <= float(fg.mean()) <= 0.52:
                return fg.astype(np.uint8)
    else:
        bgr_u8 = None

    # Pass 3: Adaptive Top-Hat / Black-Hat local stroke extraction on grayscale
    gray = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2GRAY) if bgr_u8 is not None else (
        np.clip(crop[:, :, 0] if crop.ndim == 3 else crop, 0, 255).astype(np.uint8)
    )
    border_g = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    med_bg = float(np.median(border_g))
    k_size = max(9, min(21, (min(gray.shape[:2]) // 6) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    strokes = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT if med_bg < 140.0 else cv2.MORPH_BLACKHAT, kernel)
    if float(strokes.max()) >= 30.0:
        _, bin_s = cv2.threshold(strokes, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = bin_s > 0
        if 0.01 <= float(fg.mean()) <= 0.52:
            return fg.astype(np.uint8)

    # Pass 4: Fallback to precomputed letters_mask whose shape agrees with region
    region = obj["region"]
    try:
        mask = decode_mask_value(obj.get("letters_mask"))
        shape = (int(region["y2"]) - int(region["y1"]), int(region["x2"]) - int(region["x1"]))
        if mask is not None and mask.ndim == 2 and mask.shape == shape and mask.any():
            return (mask > 0).astype(np.uint8)
    except (TypeError, ValueError, KeyError, OSError):
        pass
    return None
