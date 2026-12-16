"""Silver-oracle v2: ink-evidence core + tight halo (fixes v1 flood / giant-glyph miss)."""
import numpy as np
from scipy import ndimage


def _anchored(mask, box, min_frac_in=0.25, min_area=15):
    x1, y1, x2, y2 = box
    lab, n = ndimage.label(mask)
    out = np.zeros_like(mask)
    if n == 0:
        return out
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < min_area:
            continue
        ys, xs = sl
        ix1, iy1 = max(xs.start, x1), max(ys.start, y1)
        ix2, iy2 = min(xs.stop, x2), min(ys.stop, y2)
        inside = 0
        if ix2 > ix1 and iy2 > iy1:
            inside = int(comp[iy1 - ys.start:iy2 - ys.start, ix1 - xs.start:ix2 - xs.start].sum())
        cy, cx = ndimage.center_of_mass(comp)
        cy += ys.start; cx += xs.start
        if inside / max(area, 1) >= min_frac_in or (x1 <= cx < x2 and y1 <= cy < y2):
            out[sl][comp] = True
    return out


def _dev_local(crop_rgb):
    f = crop_rgb.astype(np.float32)
    blur = np.stack([ndimage.gaussian_filter(f[..., c], 10) for c in range(3)], axis=2)
    return np.abs(f - blur).max(axis=2)


def build_v2(crop_rgb, prob, box, raw_gt=None):
    """box in crop coords. Returns core, oracle, stats."""
    gray = crop_rgb.astype(np.float32).mean(axis=2)
    bright_bg = float(np.median(gray)) > 200
    dev = _dev_local(crop_rgb)
    ink_thr = 15.0 if bright_bg else 30.0
    # prob core
    core_p = _anchored(prob > 0.5, box)
    if raw_gt is not None:
        near = ndimage.binary_dilation(prob > 0.15, iterations=3)
        core_p = _anchored((raw_gt & near) | core_p, box)
    # ink components
    ink = dev > ink_thr
    ink = ndimage.binary_closing(ink, iterations=1)
    lab, n = ndimage.label(ink)
    H, W = gray.shape
    prob_near = ndimage.binary_dilation(prob > 0.10, iterations=3)
    core_i = np.zeros_like(ink)
    bw = max(box[2] - box[0], 1); bh = max(box[3] - box[1], 1)
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < 60:
            continue
        ys, xs = sl
        w = xs.stop - xs.start; h = ys.stop - ys.start
        # reject panel-border lines: very wide thin comps
        if w > 0.8 * W and h < 12:
            continue
        if h > 0.8 * H and w < 12:
            continue
        # reject background structures covering most of the crop
        if area > 0.7 * H * W:
            continue
        # must overlap prob evidence or be a large glyph body
        sub_near = prob_near[sl][comp]
        if sub_near.mean() < 0.02 and area < 300:
            continue
        # anchored in box
        ix1, iy1 = max(xs.start, box[0]), max(ys.start, box[1])
        ix2, iy2 = min(xs.stop, box[2]), min(ys.stop, box[3])
        inside = 0
        if ix2 > ix1 and iy2 > iy1:
            inside = int(comp[iy1 - ys.start:iy2 - ys.start, ix1 - xs.start:ix2 - xs.start].sum())
        if inside / max(area, 1) < 0.2:
            cy, cx = ndimage.center_of_mass(comp)
            if not (box[0] <= cx + xs.start < box[2] and box[1] <= cy + ys.start < box[3]):
                continue
        core_i[sl][comp] = True
    # per-component fill (v3): fill each ink comp's holes individually so
    # inter-letter gaps are NOT swallowed into the core
    core_i_filled = np.zeros_like(core_i)
    lab3, n3 = ndimage.label(core_i)
    for i, sl in enumerate(ndimage.find_objects(lab3), start=1):
        if sl is None:
            continue
        comp = lab3[sl] == i
        core_i_filled[sl][ndimage.binary_fill_holes(comp)] = True
    core = core_p | core_i_filled
    clip = np.zeros_like(core)
    clip[max(0, box[1] - 4):box[3] + 4, max(0, box[0] - 4):box[2] + 4] = True
    core = core & clip
    core = _anchored(core, box, min_area=20)
    # glow radius from radial dev profile
    R = 8
    if core.any():
        dist = ndimage.distance_transform_edt(~core)
        prof = []
        for r in range(1, 41):
            ring = (dist >= r) & (dist < r + 1)
            prof.append(float(dev[ring].mean()) if ring.any() else 0.0)
        peak = max(prof[:6]) if prof else 0.0
        if peak >= 4:
            for r, v in enumerate(prof, start=1):
                if v > 0.2 * peak:
                    R = r
        R = int(min(max(R, 4), 12))
        dist = ndimage.distance_transform_edt(~core)
        halo_thr = 9.0 if bright_bg else 15.0
        halo = (dist <= R) & ((prob > 0.08) | (dev > halo_thr))
        u = ndimage.binary_closing(core | halo, iterations=1)
        u = ndimage.binary_fill_holes(u)
        lab2, n2 = ndimage.label(u)
        if n2:
            keep = set(np.unique(lab2[core])) - {0}
            u = np.isin(lab2, list(keep))
        oracle = ndimage.binary_dilation(u, iterations=2)
        oracle &= dist <= R + 3  # hard cap: no flood creep
        oracle |= core
    else:
        oracle = core.copy()
    stats = {"R": int(R), "core_px": int(core.sum()), "oracle_px": int(oracle.sum()),
             "oracle_over_core": round(float(oracle.sum() / max(core.sum(), 1)), 2)}
    return {"core": core, "oracle": oracle, "stats": stats}
