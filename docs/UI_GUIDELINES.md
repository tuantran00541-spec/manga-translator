# UI System Guidelines — Minimal Workstation

These rules define the UI architecture shipped on `main`.

## Product model

The application is a creative workstation, not a dashboard. Once a chapter is open, the manga canvas is the primary content and application chrome must remain quieter than the canvas.

Stages remain:

1. **Import** — URL, local files, recent chapters.
2. **Clean** — page/slice selection, exclusions, automatic processing.
3. **Review** — manual correction of cleaned pages.
4. **Edit** — text regions, OCR, translation, styling, rendering/export.

Stage semantics are stable; their old horizontal presentation is not.

## Workbench layout

Desktop workspaces use one shared structure:

1. **App Rail** — stage navigation and global entry points.
2. **Page Navigator** — shared page/slice navigation and state.
3. **Canvas** — dominant primary workspace.
4. **Context Inspector** — properties/actions for the current selection.
5. Optional thin **Top Command Bar** — chapter identity, job/save state, zoom, and the primary action.

Preview, Review, and Editor must not create their own independent page-navigation systems.

Panels should be collapsible where practical. On narrow screens, side panels become drawers/sheets instead of squeezing the canvas into unusable widths.

## Context follows selection

The Context Inspector changes according to what the user selects:

- no selection → page/chapter state and main actions;
- page → page processing/review state;
- detected/review region → provenance, QC state, repaint/review actions;
- text object → OCR, translation, geometry, typography, appearance and object actions.

Do not show every available control at once.

## Visual hierarchy

Use at most four persistent surface levels:

1. app background;
2. panel/sidebar;
3. raised interactive surface;
4. popover/modal/overlay.

Avoid card nesting as a layout technique. Cards are for bounded data objects, not every container.

Navigation should be visually dimmer than the canvas/content. Semantic state may be stronger when attention is required.

## Tokens

New UI uses one token source only.

Required scales:

- spacing: `4 / 8 / 12 / 16 / 24 / 32`;
- radii: small / medium / large;
- control heights: compact / standard;
- surfaces: app / panel / raised / overlay;
- text: primary / secondary / muted;
- semantic: accent / success / warning / danger / review.

Compatibility aliases such as `--ink`, `--panel`, `--paper`, `--blue` may exist only during migration and must be deleted when their last consumer is migrated.

New component CSS must not use `!important` except for a documented browser/third-party normalization case.

## Actions

- **Primary** — advances or commits the main task in the current context.
- **Secondary** — reversible tools/actions.
- **Danger** — deletion/reset; visually separated from the primary action.
- **Gesture tools** — select, brush, draw region, pan/zoom; these belong close to the canvas.

Persistent configuration is not a toolbar action. Provider keys, privacy, defaults and non-gesture settings belong in Settings or the Inspector.

Buttons use concise **verb + object** labels. Icon-only controls require an accessible label and tooltip.

## State

Critical state must never be represented by color alone. Pair semantic color with text and/or icon for:

- verified;
- needs review;
- OCR failure/stale OCR;
- processing;
- rendered;
- skipped;
- error.

Long-running operations must disable controls that could invalidate the operation snapshot while preserving safe navigation only when the backend semantics allow it.

## Canvas

The canvas owns:

- page image;
- selection overlays;
- direct manipulation;
- brush/draw overlays;
- zoom/pan affordances.

Do not wrap the canvas in decorative card chrome unless the boundary communicates a real state or interaction.

## Navigation

Page index, Prev/Next, jump, selection continuity and stage-to-stage canonical page mapping are shared behavior.

There must be exactly one implementation of page navigation logic. Stage modules consume it; they do not recreate it.

## Settings

Global configuration lives in the application Settings surface. Provider/API settings use consistent sections instead of provider-specific ad-hoc UI layouts.

Privacy text must clearly state when source/clean images or annotated reading pages are sent to an external provider.

## Responsive behavior

- Desktop: rail + page navigator + canvas + inspector.
- Medium widths: one sidebar may collapse; canvas remains primary.
- Tablet/mobile: sidebars become drawers/sheets and only task-critical controls stay visible.
- No document-level horizontal overflow.
- Core navigation cannot depend on a horizontally scrolling thumbnail strip.

## Accessibility and interaction

- Visible keyboard focus everywhere.
- Minimum practical target size follows WCAG guidance; visually compact controls still need usable hit areas.
- Repetitive editing tools should support keyboard shortcuts where safe.
- Hover cannot be the only way to reveal destructive or required actions.
- Motion is short and functional; respect reduced-motion preferences.

## Source ownership

The shipped browser surface shares one monochrome token system and four modular stylesheets:

- `tokens.css` — monochrome design tokens (`#000000` / `#ffffff` primitives and derived scales);
- `foundation.css` — reset and global accessibility primitives;
- `studio.css` — shell, controls, responsive panes, canvas, editor, preview and review styles;
- `app.css` — AI Mode, queue panel, Chaos Agent UI, Settings modal, Proxy Monitor and header language toggle;
- `page-navigator.js` — shared page navigation;
- `icons.js` — shared inline SVG icon factory (`window.createUiIcon`) instead of raw Unicode glyph arrows/icons;
- `i18n.js` — live `VI` / `EN` interface localization preserving editable chapter textboxes (`.review-proof-source`, `.review-proof-translation`, `.translation-textarea`).

`app.css`, `foundation.css` and `studio.css` must stay strictly monochrome without raw color literals (`#hex`, `rgb()`, `rgba()`, `color-mix()`, `hsl()`, `hsla()`, `oklch()`, `oklab()`, `hwb()`), verified by `tests/test_theme_picker_contract.py` and `scripts/browser_sanity.py`.

The Editor owns its lifecycle directly. It must not be wrapped by shell or
compatibility renderers, and overlay transforms must be installed explicitly
for the current editor canvas rather than by a document-wide observer.

Editor source ownership is split by responsibility: `editor.js` owns canvas
and stage lifecycle, `editor-inspector.js` owns panel rendering, and
`editor-persistence.js` owns ordered saves. Review busy state is
synchronized explicitly; DOM mutation observers must not be used as a job-state
or event-binding mechanism.

## Product language

Both **English (`EN`)** and **Vietnamese (`VI`)** UI modes should use neutral, concise, professional copy. Internal names may remain English in code/API; user-facing copy should avoid unnecessary implementation vocabulary.

Preferred Vietnamese localization terms (`VI` mode):

- chapter → **chương**
- text object → **vùng chữ**
- clean image → **ảnh đã xử lý**
- repaint → **xử lý vùng đánh dấu**
- render → **kết xuất**
- excluded region → **vùng loại trừ**
- manual mask → **vùng chỉnh sửa thủ công**
