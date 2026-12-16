"""Silver-oracle construction for glow cases.

oracle = alpha_core ∪ glow_halo, built as:
  core  = CTD prob>0.5 components anchored in box
  low   = CTD prob>0.15 region connected to core
  halo  = pixels within glow radius R of core whose luminance deviates from
          local far-ring background (glow is luminous / low-contrast ink)
  R     = estimated from radial |dL| profile decay (cap 4..40 px)
  oracle = dilation(closing(core ∪ low ∪ halo, 3px), 2px), connected to core.
Also returns silver core GT (prob>0.5 comps, or refined raw GT when provided).
"""
import numpy as np
from scipy import ndimage


def _keep_anchored(mask, box, min_frac_in=0.25):
    """Keep components whose centroid is in box or >=min_frac_in of area inside box."""
    x1, y1, x2, y2 = box
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    out = np.zeros_like(mask)
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < 15:
            continue
        ys, xs = sl
        # area inside box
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


def estimate_glow_radius(gray, core, max_r=40):
    """Radial profile of mean |L - far_bg| vs distance from core; R where it decays <20% of peak."""
    if not core.any():
        return 8
    dist = ndimage.distance_transform_edt(~core)
    far = dist > max_r
    bg = float(np.median(gray[far])) if far.any() else float(np.median(gray))
    dev = np.abs(gray.astype(np.float32) - bg)
    prof = []
    for r in range(1, max_r + 1):
        ring = (dist >= r) & (dist < r + 1)
        prof.append(float(dev[ring].mean()) if ring.any() else 0.0)
    peak = max(prof[:6]) if prof else 0.0
    if peak < 4:
        return 6
    R = 6
    for r, v in enumerate(prof, start=1):
        if v > 0.2 * peak:
            R = r
    return int(min(max(R, 4), max_r))


def build_oracle(crop_rgb, prob, box_in_crop, raw_gt=None):
    """crop_rgb: HxWx3 uint8; prob: HxW float; box_in_crop: [x1,y1,x2,y2] in crop coords.
    Returns dict with core, oracle (bool HxW), R, stats."""
    gray = crop_rgb.astype(np.float32).mean(axis=2)
    core_raw = prob > 0.5
    core = _keep_anchored(core_raw, box_in_crop)
    if raw_gt is not None:
        # refine noisy raw GT: keep GT near prob evidence, union core
        near = ndimage.binary_dilation(prob > 0.15, iterations=3)
        core = _keep_anchored((raw_gt & near) | core, box_in_crop)
    low = _keep_anchored(prob > 0.15, box_in_crop)
    # halo: within R of core, luminance deviates from far-ring bg OR prob>0.08
    R = estimate_glow_radius(gray, core)
    dist = ndimage.distance_transform_edt(~core)
    far = dist > R + 12
    bg = float(np.median(gray[far])) if far.any() else float(np.median(gray))
    dev = np.abs(gray - bg)
    # local bg via large gaussian for gradient backgrounds
    bg_local = ndimage.gaussian_filter(gray, sigma=18)
    dev_local = np.abs(gray - bg_local)
    halo = (dist <= R) & ((dev > 10) | (dev_local > 8) | (prob > 0.08))
    u = core | low | halo
    u = ndimage.binary_closing(u, iterations=2)
    u = ndimage.binary_fill_holes(u)
    # keep only components connected to core
    lab, n = ndimage.label(u)
    if n and core.any():
        core_labels = set(np.unique(lab[core])) - {0}
        u = np.isin(lab, list(core_labels))
    oracle = ndimage.binary_dilation(u, iterations=2)
    # clip to box expanded by R+8
    x1, y1, x2, y2 = box_in_crop
    clip = np.zeros_like(oracle)
    clip[max(0, y1 - R - 8):y2 + R + 8, max(0, x1 - R - 8):x2 + R + 8] = True
    oracle &= clip
    core &= clip
    stats = {"R": int(R), "core_px": int(core.sum()), "oracle_px": int(oracle.sum()),
             "oracle_over_core": round(float(oracle.sum() / max(core.sum(), 1)), 2)}
    return {"core": core, "oracle": oracle, "R": int(R), "stats": stats}
