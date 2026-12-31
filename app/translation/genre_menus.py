"""Terse genre menus for Vietnamese comic translation (menu design 2026-12-21).

Two-layer design (user orders 2026-12-21 15:45-18:59 +07):
- Manga keeps ONE universal 3-item menu (address from vai vế/trên dưới/
  quan hệ; names+nicknames exact; smooth emotion) — manga is never
  genre-split.
- Webtoon/manhwa gets one focused menu per GENRE. The model sees only its
  chapter's genre menu, plus the 3-item translation core.

Menu law: each item is one terse bullet — requirement + tick box, at most
a compact example. Menus REPLACE the prose REGISTER line in the shared
rulebook (prompt stays <= plain by replacement, not append).

Measured (menu-prompt-prototype-20261221/GENRE-MENU-REPORT.md): murim
terse D2 flagged 1.0 vs T-menu 3.5 on BB ch.2; manga terse D2 1.0 vs 5.5
on WHA ch.2. The other genre menus below ship UNMEASURED (no chapter
data in the workspace yet) and must not be claimed as wins.

Genre selection order (webtoon/manhwa): series/manifest genre override first,
then the classified setting mapped through SETTING_TO_GENRE, then the generic
webtoon fallback. Manga always gets the universal manga menu; the series/manifest
override is ignored for manga. Regression and sports-game have no setting key;
they are reachable through the series/manifest override.
"""
from __future__ import annotations

CORE_MENU = """MENU — CORE (tick each):
[C1] ☐ Translate every id; ≤ max_chars.
[C2] ☐ ui/narration: no first-person.
[C3] ☐ Names/glossary exact."""

MANGA_MENU = """MENU — MANGA (tick each):
[MG1] ☐ Address from vai vế/trên dưới/quan hệ; lock per pair, never flip.
[MG2] ☐ Names+nicknames: exact spelling, never rename.
[MG3] ☐ Emotion smooth, natural spoken Vietnamese; no forced literal phrasing."""

MURIM_MENU = """MENU — MURIM (tick each):
[MU1] ☐ Hán-Việt terms (môn phái, sư phụ, nội công...).
[MU2] ☐ No tớ/cậu/bạn/mình/tôi; self=ta/role, other=ngươi/title. Scan+fix before submit.
[MU3] ☐ Address by rank: sư phụ/đệ tử, sư huynh/đệ, tiền bối, huynh đài.
[MU4] ☐ Lock one self/other per spk→to; record matrix; re-scan, zero flips.
[MU5] ☐ Thought: murim self-word (ta/role).
[MU6] ☐ One Hán-Việt rendering per term & person name (no Latin/HV mix); glossary; sư phụ never thầy.
[MU7] ☐ Narration cổ phong; insults murim-style, no modern slang."""

HUNTER_GATE_MENU = """MENU — HUNTER/GATE (tick each):
[HU1] ☐ System windows = ui: terse game text, numbers/ranks exact (S/A/B, cấp, HP/MP), no first-person.
[HU2] ☐ Modern speech; address by age/hunter rank (anh/chị/em, tiền bối); no ta/ngươi.
[HU3] ☐ Lock one self/other per spk→to; record matrix; re-scan, zero flips.
[HU4] ☐ One rendering per skill/item/gate term; glossary (cổng, thức tỉnh, guild/bang hội fixed).
[HU5] ☐ Thought: modern self-talk (tôi/mình); system voice never "ta".
[HU6] ☐ Guild/association titles fixed (hội trưởng, đội trưởng...); names verbatim Latin."""

REGRESSION_MENU = """MENU — REGRESSION (tick each):
[RG1] ☐ Two timelines: past-life memory = older-self voice; present speech = current-age register.
[RG2] ☐ Regression terms one rendering (hồi quy, tiền kiếp, kiếp trước...); glossary.
[RG3] ☐ Lock one self/other per spk→to per timeline; record matrix; re-scan, zero flips.
[RG4] ☐ Future knowledge stays certain (sẽ/phải), never softened into guesses (có lẽ/chắc là).
[RG5] ☐ Address by present vai vế; past-life rank only when speaking as past self.
[RG6] ☐ Names/terms exact across both timelines; same person, same spelling."""

ROYAL_ROMANCE_MENU = """MENU — ROYAL ROMANCE (tick each):
[RO1] ☐ Address by title: bệ hạ/điện hạ/công tước/hầu tước...; self by station (thần/thiếp/nô tì...).
[RO2] ☐ No modern tớ/cậu/bạn in court speech; peers by title+name.
[RO3] ☐ Lock one self/other per spk→to; record matrix; re-scan, zero flips.
[RO4] ☐ Court terms one rendering (hoàng cung, yến tiệc, sắc phong...); no murim sect terms.
[RO5] ☐ Thought: station self-word; romantic lines smooth, not stiff literal.
[RO6] ☐ Names: eastern court = full Hán Việt; western court = verbatim Latin."""

MODERN_ACTION_MENU = """MENU — MODERN ACTION/SCHOOL (tick each):
[MA1] ☐ Modern speech; peers one locked pair (tớ/cậu or mình/bạn); seniors anh/chị, đàn anh.
[MA2] ☐ thầy/cô teachers, sếp/đội trưởng at work; dạ/ạ to elders; no ta/ngươi.
[MA3] ☐ Lock one self/other per spk→to; record matrix; re-scan, zero flips.
[MA4] ☐ Thought: natural self-talk (mình/tôi).
[MA5] ☐ Names one spelling; honorifics → anh/chị+name, fixed.
[MA6] ☐ Slang/insults modern equivalents, controlled; jokes natural, not literal."""

APOCALYPSE_MENU = """MENU — APOCALYPSE (tick each):
[AP1] ☐ Terse urgent speech; orders short; no cổ phong, no ta/ngươi.
[AP2] ☐ Ranks/units fixed (đội trưởng, trung sĩ...); rank address in unit, anh/chị/em among survivors.
[AP3] ☐ Lock one self/other per spk→to; record matrix; re-scan, zero flips.
[AP4] ☐ Survival terms one rendering (khu an toàn, nhiễm, vật tư...); numbers exact.
[AP5] ☐ Thought: raw self-talk; fear/panic lines punchy, not stiff.
[AP6] ☐ System/AI voice impersonal (bạn/người chơi), never "ta"."""

SPORTS_GAME_MENU = """MENU — SPORTS/GAME (tick each):
[SP1] ☐ Game/system text = ui: stats/skills exact numbers, terse; no first-person.
[SP2] ☐ Team address by role/age (đội trưởng, huấn luyện viên, anh/chị/em); rivals name+anh/chị.
[SP3] ☐ Lock one self/other per spk→to; record matrix; re-scan, zero flips.
[SP4] ☐ One rendering per skill/position/item term; glossary; keep standard game terms (HP/MP/buff).
[SP5] ☐ Thought: player self-talk modern; commentary narration neutral, no character pronouns.
[SP6] ☐ Match calls/shouts punchy spoken Vietnamese, not literal."""

GENERIC_WEBTOON_MENU = """MENU — WEBTOON (tick each):
[GN1] ☐ Address from vai vế/trên dưới/quan hệ; lock per pair, never flip.
[GN2] ☐ Register fits world: historical ta/ngươi, modern tôi/cậu — pick once per pair from scene.
[GN3] ☐ Names+nicknames exact spelling, never rename.
[GN4] ☐ One rendering per term; glossary.
[GN5] ☐ Emotion smooth, natural spoken Vietnamese; no forced literal phrasing."""

TICK_SPEC = (
    'TICK: add top-level "menu":[{"id":"C1","done":true,"evidence":[...]}] — one entry per item, '
    "in order. Evidence: address pairs (lock items), scanned/fixed ids (ban items), names checked "
    "(name items), smoothed ids (tone/emotion items), else applied ids. done=false if unmet. Other JSON fields unchanged."
)

GENRE_MENUS = {
    "murim": MURIM_MENU,
    "hunter-gate": HUNTER_GATE_MENU,
    "regression": REGRESSION_MENU,
    "royal-romance": ROYAL_ROMANCE_MENU,
    "modern-action": MODERN_ACTION_MENU,
    "apocalypse": APOCALYPSE_MENU,
    "sports-game": SPORTS_GAME_MENU,
    "generic-webtoon": GENERIC_WEBTOON_MENU,
    "manga": MANGA_MENU,
}

GENRE_DESCRIPTIONS = {
    "murim": "martial/cultivation worlds (sects, inner energy, cultivation realms)",
    "hunter-gate": "hunter/gate/system modern fantasy (ranks, guilds, system windows)",
    "regression": "regression/reincarnation/second-chance (two-timeline protagonist)",
    "royal-romance": "royal/noble romance-fantasy (court titles, palace, nobility)",
    "modern-action": "modern action/school (city, school, gangs, office)",
    "apocalypse": "apocalypse/survival (collapse, units, survival zones)",
    "sports-game": "sports/esports/game worlds (teams, matches, game systems)",
    "generic-webtoon": "unknown/other webtoon world (fallback)",
}

# Classified story setting (prompts.SETTING_REGISTERS keys) -> genre menu.
# Here "game" is the RPG/litRPG/system setting -> hunter-gate. The explicit
# series/manifest genre alias "game" instead maps to sports-game below.
# OPEN: regression and sports-game have no classifier setting key in
# SETTING_REGISTERS, so they are reachable only via series/manifest genre
# override; adding fabricated setting keys would require changing the classifier.
SETTING_TO_GENRE = {
    "murim": "murim",
    "cultivation": "murim",
    "court": "royal-romance",
    "western": "royal-romance",
    "modern": "modern-action",
    "game": "hunter-gate",
    "scifi": "apocalypse",
    "military": "apocalypse",
    "horror": "generic-webtoon",
    "family": "modern-action",
}

# Explicit series/manifest genre aliases -> genre menu key.
# Here "game" means sports/esports/game worlds -> sports-game, unlike the
# classified setting "game" in SETTING_TO_GENRE (RPG/litRPG/system -> hunter-gate).
_GENRE_ALIASES = {
    "hunter": "hunter-gate",
    "gate": "hunter-gate",
    "system": "hunter-gate",
    "litrpg": "hunter-gate",
    "reincarnation": "regression",
    "second-chance": "regression",
    "returner": "regression",
    "romance-fantasy": "royal-romance",
    "royal": "royal-romance",
    "court": "royal-romance",
    "western": "royal-romance",
    "school": "modern-action",
    "modern": "modern-action",
    "romance": "modern-action",
    "slice-of-life": "modern-action",
    "survival": "apocalypse",
    "scifi": "apocalypse",
    "military": "apocalypse",
    "sports": "sports-game",
    "esports": "sports-game",
    "game": "sports-game",
    "fantasy-isekai": "hunter-gate",
    "modern-romance-school": "modern-action",
    "cultivation": "murim",
    "wuxia": "murim",
    "generic": "generic-webtoon",
}


def parse_genre(value) -> str | None:
    """Normalize a series/manifest genre value to a GENRE_MENUS key."""
    key = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    if not key:
        return None
    if key in GENRE_MENUS:
        return key
    return _GENRE_ALIASES.get(key)


def select_genre(
    setting: str | None = None,
    series_genre: str | None = None,
    comic_format: str | None = None,
) -> str:
    """Resolve the menu genre for a chapter.

    Manga always gets the universal manga menu. Webtoon: explicit
    series/manifest genre first, then the classified setting's mapping,
    then the generic webtoon fallback.
    """
    fmt = str(comic_format or "").strip().lower()
    if fmt == "manga":
        return "manga"
    explicit = parse_genre(series_genre)
    if explicit and explicit != "manga":
        return explicit
    mapped = SETTING_TO_GENRE.get(str(setting or "").strip().lower())
    if mapped:
        return mapped
    return "generic-webtoon"


def menu_block(genre: str, *, tick: bool = True) -> str:
    """CORE + genre menu (+ tick spec) as rulebook lines.

    When ``tick=False``, strip the ``(tick each)`` header cue and ``☐`` boxes
    so weak models never invent a nested ``menu`` JSON field.
    """
    menu = GENRE_MENUS.get(genre) or GENERIC_WEBTOON_MENU
    parts = [CORE_MENU, menu]
    if tick:
        parts.append(TICK_SPEC)
        return "\n".join(parts)
    cleaned = [
        block.replace(" (tick each)", "").replace("☐ ", "")
        for block in parts
    ]
    return "\n".join(cleaned)


def genre_menu_lines(
    setting: str | None = None,
    series_genre: str | None = None,
    comic_format: str | None = None,
    *,
    tick: bool = True,
) -> list[str]:
    """Rulebook lines carrying the resolved genre menu."""
    genre = select_genre(setting, series_genre, comic_format)
    return [f"- GENRE MENU ({genre}):", menu_block(genre, tick=tick)]
