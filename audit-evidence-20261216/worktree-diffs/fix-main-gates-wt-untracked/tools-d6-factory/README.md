# D6 factory — exact-alpha dataset (Worker A, leg D6)

User order 2026-12-15 20:02 +07. Builds the D6 exact-alpha dataset
consumed by `tools/ctd-d6/` (Worker B) via artifact `d6-dataset-v1`
(workflow `.github/workflows/d6-factory.yml`, dispatch only).

## Design (declared)

- Composite `I = αF + (1−α)B`, layered: halo under glyph.
  `α = α_core + (1−α_core)·α_halo`; α_core/α_halo stored separately
  (8-bit PNG). F = core color (uniform or PNG when stroke/gradient),
  halo color uniform. B stored as JPEG q92; I composited from the
  decoded B and stored lossless (WebP locally, PNG in the artifact
  export). Exactness gate per batch of 250 re-reads stored files:
  max |I − recompute| ≤ 1 level inside α>0, I == B outside.
- Canvas 320×320. Real plates: Agnes bulk-v3 clean plates passing
  verdict strict/strict_judge_pass + SSIM_outside(mask_new dil.16)
  ≥ 0.98 + strong-diff(>40) outside ≤ 2% + no-op/credits/eye
  exclusions (530 plates; provenance + holdout proof in the factory
  report). Crop window centered on the plate's text box with a
  stray-ink guard. Synthetic canvases: screentone dot patterns,
  gradients, muted art-noise, speed lines, drawn bubbles.
- Strata (text samples): glow 32% (halo radius tiers
  small/medium/large, incl. pale-on-light low-contrast slice),
  flat_dialogue 40%, sfx_nonglow 15% (outline/gradient),
  screentone 10%, cursive_overset 3% (capped: real script/overset
  error share < 3% in harness round3/4 audits + P0 subtypes).
  Real-canvas share 70% overall. Hard negatives (speed lines, tone,
  panel edges, bubble tails, ornaments, empty bubbles, real art
  crops) added on top for Kiuyha.
- Scale: 6000 train + 600 val-synth text, 1200 + 120 hard negatives.
  Val split is plate-disjoint. Real verdict val remains the P0 lock.
- Noise augmentation (blur/JPEG/noise) is a separate flagged file
  (`img_aug`), applied after composite; the exactness gate always
  runs on the exact image.
- Fonts: system DejaVu/Liberation/Noto (+CJK TTC) and bundled
  anime_ace/comic-shanns display fonts; per-script coverage is
  self-tested at startup. Text: EN/VI/Hangul/CJK wordlists built in.

## Files

- `factory.py` — generator + exactness gate.
- `export_manifest.py` — Worker-B loader layout (`d6_manifest.json`).
- `audit.py` — distribution audit vs P0 (reference only).
- `plates.tar.gz` — filtered Agnes plates (clean + mask_new + meta).
- `fonts/` — bundled display fonts.
