from __future__ import annotations

from app.render.balloon_layout import balloon_chambers, box_bounds, owning_chamber, verified_outline
from app.render.visual_font_matcher import ink_profile, similar_profiles, source_ink


def resolve_groups(objects, resolved, raw, clean=None):
    if raw is None:
        return
    candidates = {}
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        oid = str(obj.get('id') or '')
        mask = obj.get('bubble_mask')
        bounds = box_bounds(obj.get('region'))
        if (not oid or not bounds or not isinstance(mask, dict) or mask.get('kind') != 'bubble'
                or resolved.get(oid, {}).get('font_selection_mode') in ('user', 'legacy')
                or obj.get('typography_role') not in (None, '', 'dialogue', 'thought', 'whisper', 'shout', 'dark_threat')):
            continue
        frame = mask.get('bbox')
        if not isinstance(frame, (list, tuple)) or len(frame) != 4 or not mask.get('rows'):
            continue
        candidates.setdefault(tuple(frame), []).append((obj, bounds, mask))
    entries_to_check = [entries for entries in candidates.values() if len(entries) == 2]
    if clean is not None and len(candidates) <= 40:
        distinct = [entries[0] for entries in candidates.values() if len(entries) == 1]
        for i, first in enumerate(distinct):
            for second in distinct[i+1:]:
                af, bf = first[2]['bbox'], second[2]['bbox']
                if (max(af[0], bf[0]) - min(af[2], bf[2]) > 16
                        or max(af[1], bf[1]) - min(af[3], bf[3]) > 16):
                    continue
                try:
                    outline = verified_outline(clean, (first[1], second[1]), (first[2], second[2]), lambda: raw)
                except (KeyError, TypeError, ValueError, IndexError):
                    continue
                if outline is not None:
                    entries_to_check.append([(first[0], first[1], outline), (second[0], second[1], outline)])
    grouped = set()
    for entries in entries_to_check:
        if len(entries) != 2:
            continue
        (a, ab, am), (b, bb, bm) = entries
        if str(a['id']) in grouped or str(b['id']) in grouped:
            continue
        if am.get('rows') != bm.get('rows'):
            continue
        if a.get('speaker') and b.get('speaker') and a['speaker'] != b['speaker']:
            continue
        try:
            chambers = balloon_chambers(am)
            ca, cb = owning_chamber(chambers, ab), owning_chamber(chambers, bb)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if ca is None or cb is None or ca == cb:
            continue
        pa, pb = ink_profile(source_ink(raw, a)), ink_profile(source_ink(raw, b))
        if not similar_profiles(pa, pb):
            continue
        ra, rb = resolved.get(str(a['id'])), resolved.get(str(b['id']))
        if not isinstance(ra, dict) or not isinstance(rb, dict):
            continue
        if (ra.get('font_match', {}).get('reason') == 'source_glyph_match'
                and rb.get('font_match', {}).get('reason') == 'source_glyph_match'
                and ra.get('font') != rb.get('font')):
            continue
        # Prefer a visual match; otherwise keep the first chamber's automatic font.
        members = sorted((a, b), key=lambda obj: (obj['region']['y1'], obj['region']['x1'], str(obj['id'])))
        leader = next((obj for obj in members
                       if (resolved.get(str(obj['id'])) or {}).get('font_match', {}).get('reason') == 'source_glyph_match'),
                      members[0])
        font = (resolved.get(str(leader['id'])) or {}).get('font')
        if not font:
            continue
        group = 'balloon:' + ':'.join(str(int(v)) for v in am['bbox'])
        grouped.update(str(obj['id']) for obj in members)
        for obj in members:
            item = resolved.get(str(obj['id']))
            if not isinstance(item, dict):
                continue
            previous = item.get('font')
            item['font'] = font
            item['font_match'] = {**(item.get('font_match') or {}), 'typography_group': group,
                                  'group_font': font, 'pre_group_font': previous}
