# Comic font library (Zero-Font v2)

`app/static/fonts/font_catalog.json` is version 2 with `"zero_font": true` and **0 bundled `.ttf` font files** (`records: []`).

The native renderer synthesizes text directly in pure code via `app/render/zero_font.py` (spline strokes + StyleDNA nib rendering, 0 AI calls):

- `zero-font://auto` (default) — automatic style/role synthesis for dialogue, emphasis, narration, thought, and UI
- `zero-font://sfx` — display/SFX synthesis
- Supported scripts: Latin / Vietnamese (full diacritic separation), compositional Korean Hangul (24 Jamo → 11,172 syllables), Cyrillic, Arabic (RTL), and CJK (9,761 Hanzi/Kanji/Kana stroke skeletons)
- Unsupported scripts (e.g. Devanagari) are rejected cleanly by `supports_zero_font_text` so callers fall back safely.

`font_catalog.json` remains the source of truth. Clients should send a stable
catalog `font_id` (such as `default`, `zero-font.auto`, or `zero-font://auto`),
not a filesystem path. Opt-in override env: `MANGA_ZERO_FONT_MODE=1`.

## Selection modes

Precedence, highest first:

- `font_selection_mode=user`: a valid editor/API choice is always kept. An
  unknown ID falls back to `default`.
- `font_selection_mode=ai`: the font A.I mode set from the text's role and
  container (`app/render/font_guide.py`). An unknown ID falls back to
  `default`.
- `font_selection_mode=auto` (also used for newly detected text objects): use
  the AI choice when there is one, otherwise `default`.
- A legacy object with an unmarked non-default style keeps that font.

There is no visual font matcher. An earlier CPU matcher compared the original
lettering crop with catalog samples, but it could not work for Chinese,
Japanese or Korean sources (no bundled font has those glyphs, so every sample
rendered blank) and misranked Latin samples too, so it was removed.

The API surface is `GET /api/fonts` (catalog metadata).
