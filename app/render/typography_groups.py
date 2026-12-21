from __future__ import annotations

from app.render.balloon_layout import balloon_chambers, box_bounds, owning_chamber, verified_outline
from app.render.font_profiles import ink_profile, similar_profiles
from app.render.source_ink import source_ink
from app.render.font_catalog import resolve_font_id
from app.render.font_metrics import font_draws_text


def resolve_groups(objects, resolved, raw, clean=None, translations=None):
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
    entries_to_check = [entries for entries in candidates.values() if 2 <= len(entries) <= 8]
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
    for entries in sorted(entries_to_check, key=lambda items: (-len(items), tuple(str(o[0]["id"]) for o in items))):
        if not 2 <= len(entries) <= 8:
            continue
        if any(str(obj["id"]) in grouped for obj, _, _ in entries):
            continue
        mask = entries[0][2]
        if any(other.get("rows") != mask.get("rows") for _, _, other in entries):
            continue
        members = sorted((obj for obj, _, _ in entries),
                         key=lambda obj: (obj["region"]["y1"], obj["region"]["x1"], str(obj["id"])))
        speakers = {obj.get("speaker") for obj in members if obj.get("speaker")}
        if len(speakers) > 1:
            continue
        try:
            chambers = balloon_chambers(mask)
            owners = [owning_chamber(chambers, bounds) for _, bounds, _ in entries]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if None in owners or len(set(owners)) != len(owners):
            continue
        profiles = [ink_profile(source_ink(raw, obj)) for obj in members]
        known = [profile for profile in profiles if profile is not None]
        if any(not similar_profiles(a, b) for i, a in enumerate(known) for b in known[i + 1:]):
            continue
        # Short text often lacks enough components for an independent profile.
        # Use a shared verified balloon and role in this case, unless evidence
        # explicitly indicates different source styles.
        roles = {obj.get("typography_role") for obj in members if obj.get("typography_role")}
        if len(known) != len(members) and (not known or len(roles) > 1) and not (len(speakers) == 1 and len(roles) <= 1):
            continue
        if any(not isinstance(resolved.get(str(obj["id"])), dict) for obj in members):
            continue

        def rank(obj):
            meta = resolved[str(obj["id"])].get("font_match") or {}
            reason = meta.get("reason")
            return (0 if reason == "source_glyph_match" else 1 if reason == "source_style_match" else 2,
                    -float(meta.get("score") or 0) if reason == "source_glyph_match"
                    else float(meta.get("distance") or 0),
                    members.index(obj))

        texts = [str((translations or {}).get(str(obj["id"]), obj.get("translation") or "")) for obj in members]
        font = None
        for leader in sorted(members, key=rank):
            candidate = resolved[str(leader["id"])].get("font")
            if not candidate:
                continue
            if any(texts):
                try:
                    path = resolve_font_id(candidate)
                    if not all(font_draws_text(path, text) for text in texts):
                        continue
                except (ValueError, OSError):
                    continue
            font = candidate
            break
        if not font:
            continue
        group = "balloon:" + ":".join(str(int(v)) for v in mask["bbox"])
        grouped.update(str(obj["id"]) for obj in members)
        for obj in members:
            item = resolved[str(obj["id"])]
            previous = item.get("font")
            item["font"] = font
            item["font_match"] = {**(item.get("font_match") or {}), "typography_group": group,
                                  "group_font": font, "pre_group_font": previous}
