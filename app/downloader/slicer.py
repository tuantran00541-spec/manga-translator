from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from app.image_io import read_image, write_image
from app.parameters import (
    SLICE_BACKGROUND_DISTANCE,
    SLICE_CLOSE_KERNEL_SIZE,
    SLICE_CONTENT_CANNY_HIGH,
    SLICE_CONTENT_CANNY_LOW,
    SLICE_CONTENT_SCORE_WEIGHT,
    SLICE_CONTOUR_MIN_HEIGHT,
    SLICE_CONTOUR_MIN_WIDTH,
    SLICE_CONTOUR_PAD_Y,
    SLICE_FALLBACK_BAND as FALLBACK_BAND,
    SLICE_FALLBACK_TOLERANCE_RATIO,
    SLICE_MAX_HEIGHT,
    SLICE_MIN_HEIGHT,
    SLICE_OVERLAP_CONTEXT,
    SLICE_SAFE_CUT_BAND as SAFE_CUT_BAND,
    SLICE_SEARCH_WINDOW,
    SLICE_TARGET_HEIGHT,
)


def _horizontal_kernel_width(width: int) -> int:
    if width <= 1:
        return 1
    max_odd = width if width % 2 == 1 else width - 1
    return max(1, min(max_odd, max(3, (width // 12) | 1)))


def _detect_text_forbidden_rows(
    image: np.ndarray | None,
    y_lo: int,
    y_hi: int,
    text_detector,
    *,
    pad_y: int = 24,
    context_y: int = 320,
    max_tile_h: int = 1600,
    tile_overlap: int = 256,
) -> np.ndarray | None:
    """Ask Kiuyha detector for text boxes in [y_lo, y_hi] and mark their y-spans (plus enclosing bubbles) forbidden to cut."""
    if image is None or text_detector is None or image.ndim < 2:
        return None
    h, w = image.shape[:2]
    band_y1 = max(0, int(y_lo) - context_y)
    band_y2 = min(h, int(y_hi) + context_y)
    if band_y2 - band_y1 < 16:
        return None
    detect_fn = getattr(text_detector, "raw_boxes", None) or text_detector.detect_slice

    # Tile tall bands (<=1600px) so single-pass letterbox doesn't crush text in 3000-4000px strips.
    all_boxes: list[tuple[int, int, int, int]] = []
    ty1 = band_y1
    stride = max(256, max_tile_h - tile_overlap)
    while ty1 < band_y2:
        ty2 = min(band_y2, ty1 + max_tile_h)
        tile = image[ty1:ty2]
        if tile.shape[0] >= 16:
            try:
                tile_boxes = detect_fn(tile) or []
            except Exception as exc:
                logger.debug("Slicer text guard skipped: {}", exc)
                return None
            for box in tile_boxes:
                if len(box) < 4:
                    continue
                bx1 = max(0, min(w, int(box[0])))
                by1 = max(0, min(h, ty1 + int(box[1])))
                bx2 = max(0, min(w, int(box[2])))
                by2 = max(0, min(h, ty1 + int(box[3])))
                if bx2 > bx1 and by2 > by1:
                    all_boxes.append((bx1, by1, bx2, by2))
        if ty2 >= band_y2:
            break
        ty1 += stride

    if not all_boxes:
        return None
    forbidden = np.zeros(h, dtype=bool)
    try:
        from app.detector.bubble_mask import derive_bubble_mask
    except Exception:
        derive_bubble_mask = None

    for bx1, by1, bx2, by2 in all_boxes:
        fy1 = max(0, by1 - pad_y)
        fy2 = min(h, by2 + pad_y)
        if derive_bubble_mask is not None:
            try:
                bm = derive_bubble_mask(image, (bx1, by1, bx2, by2))
                if isinstance(bm, dict) and bm.get("kind") == "bubble" and isinstance(bm.get("bbox"), list) and len(bm["bbox"]) == 4:
                    fy1 = min(fy1, max(0, int(bm["bbox"][1]) - 8))
                    fy2 = max(fy2, min(h, int(bm["bbox"][3]) + 8))
            except Exception:
                pass
        if fy2 > fy1:
            forbidden[fy1:fy2] = True

    # Bridge vertical necks (<=120px) between vertically adjacent, horizontally overlapping text boxes
    # so rimless double-lobe speech bubbles are never sliced through their white neck.
    ordered = sorted(all_boxes, key=lambda b: (b[1], b[0]))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            gap = b[1] - a[3]
            if gap > 120:
                break
            if gap <= 0:
                continue
            ov_x = min(a[2], b[2]) - max(a[0], b[0])
            min_w = max(1, min(a[2] - a[0], b[2] - b[0]))
            if ov_x >= 0.30 * min_w:
                forbidden[max(0, a[3]):min(h, b[1])] = True
    return forbidden


def _is_webtoon_strip(h: int, w: int) -> bool:
    return w > 0 and (h >= SLICE_MAX_HEIGHT or (h / float(w)) >= 2.2)


def _slice_array(
    image: np.ndarray,
    out_dir: Path,
    prefix: str,
    *,
    text_detector=None,
    start_index: int = 0,
    hold_tail: bool = False,
    global_y_offset: int = 0,
    leading_context: int = 0,
    leading_unsafe: bool = False,
) -> tuple[list[dict], np.ndarray | None, int, int, bool]:
    """Slice an in-memory BGR image into clean slices while preserving global stitched coordinates.

    `image` may start with `leading_context` overlap rows immediately preceding `global_y_offset`.
    Returns `(emitted_meta, tail_buffer, next_global_y, next_leading_context, next_leading_unsafe)`.
    """
    h_buf, w = image.shape[:2]
    leading_context = max(0, min(int(leading_context), max(0, h_buf - 1)))
    core_h = h_buf - leading_context
    core_image = image[leading_context:, :] if leading_context > 0 else image
    ext = ".png"
    out_dir.mkdir(parents=True, exist_ok=True)

    if core_h <= SLICE_MAX_HEIGHT:
        if hold_tail:
            return [], image, global_y_offset, leading_context, leading_unsafe
        unsafe_before = bool(leading_unsafe and global_y_offset > 0)
        comb_core_start = leading_context
        comb_core_end = h_buf
        comb_src_start = max(0, comb_core_start - SLICE_OVERLAP_CONTEXT) if unsafe_before else comb_core_start
        comb_src_end = comb_core_end
        segment = image[comb_src_start:comb_src_end, :]
        out_path = out_dir / f"{prefix}_{start_index:02d}{ext}"
        write_image(out_path, segment)
        global_core_y1 = global_y_offset
        global_core_y2 = global_y_offset + core_h
        global_src_y1 = global_core_y1 - (comb_core_start - comb_src_start)
        global_src_y2 = global_core_y2
        return [
            {
                "path": out_path,
                "width": w,
                "height": comb_src_end - comb_src_start,
                "source_y1": global_src_y1,
                "source_y2": global_src_y2,
                "core_y1": comb_core_start - comb_src_start,
                "core_y2": comb_core_end - comb_src_start,
                "core_source_y1": global_core_y1,
                "core_source_y2": global_core_y2,
                "unsafe_before": unsafe_before,
                "unsafe_after": False,
                "source_height": global_core_y2,
            }
        ], None, global_core_y2, 0, False

    gray = cv2.cvtColor(core_image, cv2.COLOR_BGR2GRAY)
    occupied = _get_content_row_mask(gray, core_h, w, color=core_image)
    cut_rows = _find_cut_rows(
        gray, core_h, w, unsafe_rows=occupied, color=core_image, text_detector=text_detector
    )
    safe_cuts = set(map(int, _safe_cut_rows(occupied)))
    del gray, occupied

    if hold_tail and cut_rows:
        # Emit all slices before the final cut; carry the final segment (plus overlap context if
        # the carry cut was unsafe) forward so consecutive webtoon strips stitch with exact global coords.
        last_cut = int(cut_rows[-1])
        next_leading_unsafe = last_cut not in safe_cuts
        comb_last = leading_context + last_cut
        next_leading_context = min(comb_last, SLICE_OVERLAP_CONTEXT) if next_leading_unsafe else 0
        tail = image[comb_last - next_leading_context:, :].copy()
        emit_boundaries = [0] + cut_rows
        next_global_y = global_y_offset + last_cut
    elif hold_tail:
        return [], image, global_y_offset, leading_context, leading_unsafe
    else:
        tail = None
        emit_boundaries = [0] + cut_rows + [core_h]
        next_global_y = global_y_offset + core_h
        next_leading_context = 0
        next_leading_unsafe = False

    meta = []
    provisional_height = global_y_offset + core_h
    for i in range(len(emit_boundaries) - 1):
        c_start, c_end = int(emit_boundaries[i]), int(emit_boundaries[i + 1])
        if c_end <= c_start:
            continue
        global_core_y1 = global_y_offset + c_start
        global_core_y2 = global_y_offset + c_end
        unsafe_before = (
            bool(leading_unsafe and global_core_y1 > 0)
            if c_start == 0
            else (c_start not in safe_cuts)
        )
        unsafe_after = c_end < core_h and c_end not in safe_cuts
        comb_core_y1 = leading_context + c_start
        comb_core_y2 = leading_context + c_end
        comb_src_y1 = max(0, comb_core_y1 - SLICE_OVERLAP_CONTEXT) if unsafe_before else comb_core_y1
        comb_src_y2 = min(h_buf, comb_core_y2 + SLICE_OVERLAP_CONTEXT) if unsafe_after else comb_core_y2
        global_src_y1 = global_core_y1 - (comb_core_y1 - comb_src_y1)
        global_src_y2 = global_core_y2 + (comb_src_y2 - comb_core_y2)
        segment = image[comb_src_y1:comb_src_y2, :]
        out_path = out_dir / f"{prefix}_{start_index + len(meta):02d}{ext}"
        write_image(out_path, segment)
        meta.append(
            {
                "path": out_path,
                "width": w,
                "height": comb_src_y2 - comb_src_y1,
                "source_y1": global_src_y1,
                "source_y2": global_src_y2,
                "core_y1": comb_core_y1 - comb_src_y1,
                "core_y2": comb_core_y2 - comb_src_y1,
                "core_source_y1": global_core_y1,
                "core_source_y2": global_core_y2,
                "unsafe_before": unsafe_before,
                "unsafe_after": unsafe_after,
                "source_height": provisional_height,
            }
        )
    return meta, tail, next_global_y, next_leading_context, next_leading_unsafe


def slice_webtoon_sequence(
    raw_paths: list[Path],
    out_dir: Path,
    *,
    text_detector=None,
) -> list[tuple[int, list[dict]]]:
    """Slice a chapter's raw images while streaming-stitching consecutive same-width webtoon strips.

    Eliminates mid-bubble chops caused by webtoon hosts hard-splitting at WebP's 16,000px ceiling
    (e.g. 900x16000 + 900x695) and preserves canonical contiguous global coordinates and a single
    shared `source_height` per stitched `source_page` group so `global_seam.build_global_inputs`
    renders seamlessly across every cut.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped: list[tuple[int, list[dict]]] = []
    carry: np.ndarray | None = None
    carry_source_index: int = 0
    carry_emitted: list[dict] = []
    carry_global_y: int = 0
    carry_leading_context: int = 0
    carry_leading_unsafe: bool = False
    carry_total_height: int = 0
    carry_is_webtoon: bool = False

    def _flush_carry() -> None:
        nonlocal carry, carry_emitted, carry_global_y
        nonlocal carry_leading_context, carry_leading_unsafe, carry_total_height, carry_is_webtoon
        final_height = carry_total_height
        if carry is not None:
            emitted, _, next_y, _, _ = _slice_array(
                carry,
                out_dir,
                f"{carry_source_index:03d}",
                text_detector=text_detector,
                start_index=len(carry_emitted),
                hold_tail=False,
                global_y_offset=carry_global_y,
                leading_context=carry_leading_context,
                leading_unsafe=carry_leading_unsafe,
            )
            carry_emitted.extend(emitted)
            final_height = next_y
        if carry_emitted:
            for item in carry_emitted:
                item["source_height"] = final_height
            grouped.append((carry_source_index, carry_emitted))
        carry = None
        carry_emitted = []
        carry_global_y = 0
        carry_leading_context = 0
        carry_leading_unsafe = False
        carry_total_height = 0
        carry_is_webtoon = False

    for idx, raw_path in enumerate(raw_paths):
        try:
            img = read_image(raw_path)
        except (OSError, ValueError):
            logger.warning("Skipping undecodable image {}", raw_path)
            continue
        h, w = img.shape[:2]
        img_is_webtoon = _is_webtoon_strip(h, w)

        if carry is not None:
            same_width = carry.shape[1] == w
            # Stitch consecutive same-width strips whenever either side is a vertical webtoon
            # (catches 900x16000 followed by 900x695 host leftovers!).
            if same_width and (carry_is_webtoon or img_is_webtoon):
                combined = np.vstack([carry, img])
                carry_total_height += h
                del carry, img
                (
                    emitted,
                    tail,
                    carry_global_y,
                    carry_leading_context,
                    carry_leading_unsafe,
                ) = _slice_array(
                    combined,
                    out_dir,
                    f"{carry_source_index:03d}",
                    text_detector=text_detector,
                    start_index=len(carry_emitted),
                    hold_tail=True,
                    global_y_offset=carry_global_y,
                    leading_context=carry_leading_context,
                    leading_unsafe=carry_leading_unsafe,
                )
                carry_emitted.extend(emitted)
                carry = tail
                carry_is_webtoon = True
                continue
            _flush_carry()

        if img_is_webtoon:
            carry_source_index = idx
            carry_emitted = []
            carry_total_height = h
            (
                emitted,
                tail,
                carry_global_y,
                carry_leading_context,
                carry_leading_unsafe,
            ) = _slice_array(
                img,
                out_dir,
                f"{idx:03d}",
                text_detector=text_detector,
                start_index=0,
                hold_tail=True,
                global_y_offset=0,
                leading_context=0,
                leading_unsafe=False,
            )
            carry_emitted.extend(emitted)
            carry = tail
            carry_is_webtoon = True
        else:
            emitted, _, _, _, _ = _slice_array(
                img,
                out_dir,
                f"{idx:03d}",
                text_detector=text_detector,
                start_index=0,
                hold_tail=False,
            )
            if emitted:
                grouped.append((idx, emitted))

    _flush_carry()
    return grouped


def slice_image(
    image_path: Path,
    out_dir: Path,
    prefix: str,
    *,
    return_metadata: bool = False,
    text_detector=None,
):
    try:
        image = read_image(image_path)
    except (OSError, ValueError):
        logger.warning("Skipping undecodable image {}", image_path)
        return []

    meta, _, _, _, _ = _slice_array(
        image, out_dir, prefix, text_detector=text_detector, start_index=0, hold_tail=False
    )
    if return_metadata:
        return meta
    return [item["path"] for item in meta]


def _find_cut_rows(
    gray: np.ndarray,
    h: int,
    w: int,
    *,
    unsafe_rows: np.ndarray | None = None,
    color: np.ndarray | None = None,
    text_detector=None,
) -> list[int]:
    if h <= SLICE_MAX_HEIGHT:
        return []

    if unsafe_rows is None:
        unsafe_rows = _get_content_row_mask(gray, h, w)
    safe_rows = _safe_cut_rows(unsafe_rows)
    scores = _get_row_scores(gray)

    cuts: list[int] = []
    y = 0

    while h - y > SLICE_MAX_HEIGHT:
        remaining = h - y
        min_height = min(SLICE_MIN_HEIGHT, remaining // 2)
        allowed_lo = y + min_height
        allowed_hi = min(y + SLICE_MAX_HEIGHT, h - min_height)
        if allowed_lo > allowed_hi:
            break
        target = max(allowed_lo, min(allowed_hi, y + SLICE_TARGET_HEIGHT))

        lo = max(allowed_lo, target - SLICE_SEARCH_WINDOW)
        hi = min(allowed_hi, target + SLICE_SEARCH_WINDOW)
        cut = _find_safe_cut(safe_rows, scores, lo, hi, target)

        if cut is None:
            cut = _find_safe_cut(
                safe_rows, scores, allowed_lo, allowed_hi, target
            )

        if cut is None:
            # Keep the panel together when the next safe gutter is farther away.
            cut = _find_safe_cut(
                safe_rows, scores, allowed_hi + 1, h - min_height, target
            )

        if (cut is None or cut - y > SLICE_MAX_HEIGHT + SLICE_OVERLAP_CONTEXT * 2) and remaining > SLICE_MAX_HEIGHT + SLICE_OVERLAP_CONTEXT * 2:
            forbidden = _detect_text_forbidden_rows(color, allowed_lo, allowed_hi, text_detector)
            cut = _find_low_content_cut(
                scores, lo, hi, target, unsafe_rows=unsafe_rows, forbidden_rows=forbidden
            )
            if forbidden is not None and cut is not None and forbidden[cut]:
                # Search full allowed range for a non-text row before accepting a cut.
                wider = _find_low_content_cut(
                    scores, allowed_lo, allowed_hi, target, unsafe_rows=unsafe_rows, forbidden_rows=forbidden
                )
                if wider is not None and not forbidden[wider]:
                    cut = wider
        elif cut is not None and text_detector is not None and color is not None:
            # Skip Kiuyha on pure solid blank gutters; verify whenever non-flat content is near cut.
            near_lo = max(0, cut - 24)
            near_hi = min(h, cut + 25)
            if float(np.max(scores[near_lo:near_hi])) >= 2.0:
                local_forbidden = _detect_text_forbidden_rows(color, cut - 40, cut + 40, text_detector)
                if local_forbidden is not None and local_forbidden[cut]:
                    filtered_safe = safe_rows[~local_forbidden[safe_rows]]
                    alt = (
                        _find_safe_cut(filtered_safe, scores, lo, hi, target)
                        or _find_safe_cut(filtered_safe, scores, allowed_lo, allowed_hi, target)
                        or _find_low_content_cut(
                            scores, allowed_lo, allowed_hi, target,
                            unsafe_rows=unsafe_rows, forbidden_rows=local_forbidden,
                        )
                    )
                    if alt is not None:
                        cut = alt

        if cut is None or cut <= y:
            break

        cuts.append(int(cut))
        y = int(cut)

    return cuts


def _content(gray: np.ndarray) -> np.ndarray:
    """Detect pixels that stand out from their local background (supports white, black, and colored gutters)."""
    if gray.ndim != 2 or gray.shape[1] < 2:
        return np.zeros_like(gray, dtype=np.uint8)
    kernel = _horizontal_kernel_width(gray.shape[1])
    background = cv2.blur(gray, (kernel, 1))
    dev = cv2.absdiff(gray, background)
    return np.where(dev > SLICE_BACKGROUND_DISTANCE, np.uint8(255), np.uint8(0))


def _row_std(gray: np.ndarray, chunk: int = 1024) -> np.ndarray:
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.zeros(h, dtype=np.float32)
    sums = np.empty(h, dtype=np.int64)
    squares = np.empty(h, dtype=np.int64)
    for top in range(0, h, chunk):
        part = gray[top : top + chunk].astype(np.int32)
        sums[top : top + chunk] = part.sum(axis=1, dtype=np.int64)
        squares[top : top + chunk] = (part * part).sum(axis=1, dtype=np.int64)
    variance = np.maximum(0.0, (w * squares - sums * sums) / float(w * w))
    return np.sqrt(variance).astype(np.float32)


def _row_transitions(
    gray: np.ndarray, threshold: int = 28, chunk: int = 1024
) -> np.ndarray:
    """Count horizontal high-contrast stroke transitions per row (peaks sharply on text lines)."""
    h, w = gray.shape[:2]
    if h == 0 or w < 2:
        return np.zeros(h, dtype=np.float32)
    counts = np.empty(h, dtype=np.float32)
    for top in range(0, h, chunk):
        part = gray[top : top + chunk].astype(np.int16)
        counts[top : top + chunk] = np.count_nonzero(
            np.abs(np.diff(part, axis=1)) > threshold, axis=1
        )
    return counts


def _get_row_scores(gray: np.ndarray) -> np.ndarray:
    from app.inpaint.inpaint_native import slicer_row_std_and_transitions_rs

    rs_pair = slicer_row_std_and_transitions_rs(gray, threshold=28)
    if rs_pair is not None:
        row_std, text_transitions = rs_pair
    else:
        row_std = _row_std(gray)
        text_transitions = _row_transitions(gray)
    content_count_per_row = np.count_nonzero(_content(gray), axis=1).astype(np.float32)
    return (
        row_std
        + content_count_per_row * SLICE_CONTENT_SCORE_WEIGHT
        + text_transitions * 3.0
    )


def _safe_cut_rows(unsafe_rows: np.ndarray) -> np.ndarray:
    window = 2 * SAFE_CUT_BAND + 1
    if unsafe_rows.size < window:
        return np.empty(0, dtype=np.intp)
    integral = np.r_[0, np.cumsum(unsafe_rows.astype(bool), dtype=np.int32)]
    return np.flatnonzero(integral[window:] == integral[:-window]) + SAFE_CUT_BAND


def _find_safe_cut(
    safe_rows: np.ndarray,
    scores: np.ndarray,
    lo: int,
    hi: int,
    target: int,
) -> int | None:
    if lo > hi or safe_rows.size == 0:
        return None

    start, end = np.searchsorted(safe_rows, (lo, hi + 1))
    if start >= end:
        return None

    # Expand to the enclosing contiguous safe runs so gap width/midpoint are not
    # skewed when a wide gutter straddles lo or hi.
    run_start = int(start)
    while run_start > 0 and safe_rows[run_start] - safe_rows[run_start - 1] == 1:
        run_start -= 1
    run_end = int(end)
    n_safe = int(safe_rows.size)
    while run_end < n_safe and safe_rows[run_end] - safe_rows[run_end - 1] == 1:
        run_end += 1

    enclosing = safe_rows[run_start:run_end]
    breaks = np.flatnonzero(np.diff(enclosing) > 1) + 1
    runs = np.split(enclosing, breaks)

    best_cut: int | None = None
    best_rank: tuple[float, float] | None = None
    for run in runs:
        r_lo, r_hi = int(run[0]), int(run[-1])
        clamped_lo = max(r_lo, int(lo))
        clamped_hi = min(r_hi, int(hi))
        if clamped_lo > clamped_hi:
            continue
        width = r_hi - r_lo + 1
        if r_lo <= target <= r_hi:
            margin = min(64, width // 2)
            ideal = max(r_lo + margin, min(r_hi - margin, int(target)))
        else:
            ideal = (r_lo + r_hi) // 2
        cut = max(clamped_lo, min(clamped_hi, ideal))
        dist = abs(cut - int(target))
        clearance_bonus = min(width, 160) * 0.35
        rank = (dist - clearance_bonus, float(scores[cut]))
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_cut = int(cut)

    return best_cut


def _find_low_content_cut(
    scores: np.ndarray,
    lo: int,
    hi: int,
    target: int,
    unsafe_rows: np.ndarray | None = None,
    forbidden_rows: np.ndarray | None = None,
) -> int | None:
    if lo > hi or len(scores) == 0:
        return None

    radius = FALLBACK_BAND
    lo = max(radius, int(lo))
    hi = min(len(scores) - radius - 1, int(hi))
    if lo > hi:
        return None

    win_start = lo - radius
    win_end = hi + radius + 1
    local = np.asarray(scores[win_start:win_end], dtype=np.float64)
    integral = np.concatenate(([0.0], np.cumsum(local)))
    rows = np.arange(lo, hi + 1)
    width = 2 * radius + 1
    band_score = (integral[width:] - integral[:-width]) / float(width)

    # Strictly avoid rows containing Kiuyha-detected text whenever ANY non-text row exists.
    allowed_mask = np.ones(rows.size, dtype=bool)
    if forbidden_rows is not None and len(forbidden_rows) > hi:
        non_text = ~np.asarray(forbidden_rows, dtype=bool)[rows]
        if np.any(non_text):
            allowed_mask = non_text

    cand_rows = rows[allowed_mask]
    cand_scores = band_score[allowed_mask]
    best = float(np.min(cand_scores))
    tolerance = max(1.0, abs(best) * SLICE_FALLBACK_TOLERANCE_RATIO)
    low_content = cand_rows[cand_scores <= best + tolerance]
    if unsafe_rows is not None and low_content.size:
        unsafe_bool = np.asarray(unsafe_rows, dtype=bool)
        safe_candidates = low_content[~unsafe_bool[low_content]]
        if safe_candidates.size:
            low_content = safe_candidates
    if low_content.size == 0:
        return int(cand_rows[int(np.argmin(cand_scores))])

    distance = np.abs(low_content - int(target))
    nearest = low_content[distance == distance.min()]
    if nearest.size == 1:
        return int(nearest[0])

    idx = np.searchsorted(rows, nearest)
    return int(nearest[int(np.argmin(band_score[idx]))])


def _get_content_row_mask(
    gray: np.ndarray, h: int, w: int, *, color: np.ndarray | None = None
) -> np.ndarray:
    full_edges = cv2.Canny(gray, SLICE_CONTENT_CANNY_LOW, SLICE_CONTENT_CANNY_HIGH)
    mask = np.any(full_edges, axis=1)

    scale = 2 if (w >= 400 and h >= 1600) else 1
    if scale == 2:
        del full_edges
        sh, sw = max(1, h // 2), max(1, w // 2)
        work = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(work, SLICE_CONTENT_CANNY_LOW, SLICE_CONTENT_CANNY_HIGH)
    else:
        sh, sw = h, w
        work = gray
        edges = full_edges

    combined = cv2.bitwise_or(edges, _content(work))

    k_size = max(3, (SLICE_CLOSE_KERNEL_SIZE // scale) | 1)
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (k_size, k_size),
    )
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(
        combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_w = max(4, SLICE_CONTOUR_MIN_WIDTH // scale)
    min_h = max(4, SLICE_CONTOUR_MIN_HEIGHT // scale)
    for c in contours:
        _x_box, y_box, w_box, h_box = cv2.boundingRect(c)
        if w_box >= min_w and h_box >= min_h:
            y_start = max(0, y_box * scale - SLICE_CONTOUR_PAD_Y)
            y_end = min(h, (y_box + h_box) * scale + SLICE_CONTOUR_PAD_Y)
            mask[y_start:y_end] = True

    if color is not None and color.ndim == 3 and color.shape[0] == h and color.shape[1] >= 2:
        kernel = _horizontal_kernel_width(color.shape[1])
        chunk = 1024
        for y0 in range(0, h, chunk):
            y1 = min(h, y0 + chunk)
            strip = color[y0:y1]
            color_bg = cv2.blur(strip, (kernel, 1))
            color_dev = cv2.absdiff(strip, color_bg)
            mask[y0:y1] |= np.any(color_dev >= SLICE_BACKGROUND_DISTANCE, axis=(1, 2))

    return mask
