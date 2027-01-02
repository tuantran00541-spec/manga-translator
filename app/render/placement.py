from __future__ import annotations

import cv2
import numpy as np

from app.mask_store import decode_mask_value
from app.render.balloon_layout import box_bounds
from app.text_objects import source_box_ids


def user_position(record: dict) -> bool:
    saved = box_bounds(record.get("auto_geometry"))
    return bool(record.get("manual") or record.get("geometry_overridden") or record.get("origin") == "manual"
                or (saved and not record.get("seam_owner") and box_bounds(record.get("region")) != saved))




def ink_cluster_bounds(mask, origin=(0, 0)):
    """Bounds of the dominant letter cluster in a glyph mask.

    A detector box routinely contains ink that is not this text: SFX
    strokes below the bubble, bubble outline arcs, the neighbouring
    balloon's letters (Grand Duke ch2 p87 / ch1 p102 / ch1 p114). A bbox
    over every mask pixel lets those strays drag the anchor centre and
    inflate the letter block, so the render starts outside the bubble
    and the outline check rejects the bubble as containment. Letters of
    one text block sit within a fraction of a glyph height of each
    other; neighbour ink is separated by a larger empty gap. Cluster
    components by that gap and bound the cluster holding the most ink.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    total = int(binary.sum())
    if total < 4:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for x, y, w, h, area in stats[1:]:
        if area >= 4:
            comps.append((int(x), int(y), int(x + w), int(y + h), int(area)))
    if not comps:
        return None
    significant = [c for c in comps if c[4] >= max(12, 0.005 * total)] or comps
    typical_h = float(np.median([c[3] - c[1] for c in significant]))
    gap = min(64.0, max(10.0, 0.45 * typical_h))
    comps.sort(key=lambda c: c[0])
    parent = list(range(len(comps)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(comps):
        for j in range(i + 1, len(comps)):
            b = comps[j]
            if b[0] - a[2] > gap:
                break
            dx = max(a[0] - b[2], b[0] - a[2], 0)
            dy = max(a[1] - b[3], b[1] - a[3], 0)
            if dx <= gap and dy <= gap:
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[pi] = pj
    clusters: dict[int, list] = {}
    for i, comp in enumerate(comps):
        clusters.setdefault(find(i), []).append(comp)
    best = max(clusters.values(), key=lambda group: sum(c[4] for c in group))
    ox, oy = origin
    return (ox + min(c[0] for c in best), oy + min(c[1] for c in best),
            ox + max(c[2] for c in best), oy + max(c[3] for c in best))










