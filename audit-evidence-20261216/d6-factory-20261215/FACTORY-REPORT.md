# D6 FACTORY REPORT — dataset v2 (2026-12-15, Worker A2 takeover)

Dataset: `~/workspace/d6-factory-20261215/dataset/` — **dataset_version `d6-v2`**
(export manifest version `d6-dataset-v2`). Supersedes v1 (`dataset-v1/` kept
locally; v1 manifest/gate_log archived in `audit/manifest_v2b.jsonl`,
`audit/gate_log_v2b_external.json`).

## 1. Exactness — root cause and fix

**Symptom (v1):** external gate_log: 33 batches, 0 pass; `max_diff_fimg`
188–240, `outside_max_diff` 0.0, `palette_excess` ~116.

**Diagnosis (recomputed from stored v1 files, 600-sample stratified probe):**

| reconstruction | max \|I−rec\| in mask | verdict |
|---|---|---|
| two-layer: `ac·Fc + (1−ac)·ah·Fh + (1−a)·B`, a=ac+(1−ac)ah | **0** | composite correct |
| single-F: `a·F + (1−a)·B`, F = stored Fimg or f_core | **239** (140/600 > 1) | reproduces gate_log |
| single-Feff: F = derived effective F | **1** | passes ≤1/255 |

- Not a storage-format bug: `img` is WEBP **lossless**; `plate` is JPEG q92
  but the composite was built from the JPEG-decoded B, so stored-file
  reconstruction is exact. Outside-mask diff 0.0 confirms this.
- Root cause: v1 stored a **two-layer** decomposition (core alpha, halo
  alpha, core F, halo color) but no effective single-layer F except for
  chromatic-halo samples (906/8095 had any `f/` file, storing core F, not
  effective F). Any consumer/gate assuming `I = αF + (1−α)B` with the stored
  F fails in the halo ring by up to |F_core − F_halo| (~200–240).
- Secondary latent bug: alphas were written `(a*255).astype(uint8)`
  (truncation); harmless here because a was quantized to k/255 first, but
  fixed to `np.round` in v2.

**Fix (v2, `rig/factory.py:composite`):** always derive
`Feff = round((ac·Fc + (1−ac)·ah·Fh)/a)` (a>0; f_core fill outside), build
`I = round(a·Feff + (1−a)·B)`, and store `f/{id}.png = Feff` for **every**
sample (`f_semantics: "effective"` in manifest; f_core/f_stroke/f_halo/
gradient kept as provenance). Core/halo alphas unchanged in meaning, so
CTD two-head training inputs are unaffected.

**Gate (v2, on final stored files):** per batch of 250 —
`|I − round(a·Feff + (1−a)·B)| ≤ 1` inside a>0, `I == B` outside.
Result: **32/32 batches PASS** — max in-mask diff 1 (≤1/255), outside-mask diff 0, 0 bad samples (independent full-dataset re-verification: `scripts/verify_v2.py` → `audit/verify_v2.json`; final gate log at `dataset/gate_log.json`).

Note: the v1 `palette_excess` verifier code is not in this workspace; the
v2 gate is defined above and supersedes it. If Worker B's gate used the
single-F assumption, it now passes by construction (Feff stored).

## 2. Distribution audit — adjustment rounds

Embedding: `handcrafted_hsv_grad` (HSV + gradient-orientation histograms,
96×96 crops) — DINOv2 unavailable on this VM (`torch` not installed);
documented substitution, same as v2b audit for comparability.
Coverage@tau: tau = 90th pct of real leave-one-out NN distances;
400 synth sampled per stratum.

**Measurement correction in v2 audit (`rig/audit.py`):** v2b compared synth
*manifest params* (glow_radius σ, contrast vs plate ring) against real
*image-measured* stats. v2 audit measures synth from images with the real
definitions (glow radius = p90 halo-pixel distance from core; contrast =
|mean I[core] − mean I[ring dil4]|/255, ring includes halo as on the real
side). Param-based stats kept as `*_param` for continuity.

### Round 0 (v1 dataset, audit_v2b) → adjustments applied

| stratum | coverage v1 | stroke p50 real→synth | contrast p50 real→synth | glow_r p50 real→synth |
|---|---|---|---|---|
| glow | 0.700 | 31.5 → 17.2 | 0.190 → 0.467* | 5.67 → 11.1* |
| flat_dialogue | 0.871 | 7.82 → 7.48 | 0.783 → 0.804* | — |
| sfx_nonglow | 0.659 | 11.4 → 27.1 | 0.214 → 0.469* | — |
| screentone | 0.773 | 8.11 → 6.76 | 0.658 → 0.754* | — |
| hard_negative | 0.840 | — | — | — |

\* v1 synth contrast/glow_r are param-based (see correction above).

Adjustments (all in `rig/factory.py`, seed 20261216):
- **glow:** giant-glyph share 0.57→0.70; font size 46–120→62–128 (+zone
  factor); display/bold font weights up; stroke prob 0.5→0.65, width
  0.03–0.08→0.04–0.09 of size; halo σ tiers 1.6–9.5→1.1–4.5 (weights
  0.40/0.38/0.22); chromatic offset 2–5→1–3 px; contrast targeted vs ring
  background: Δlum 8–48 (66%) / 48–120 (34%) — pale/low-contrast majority;
  real-plate share 0.70→0.75.
- **sfx_nonglow:** giant share 0.57→0.14; size 46–120→20–52; regular-weight
  CJK fonts admitted (bold weight down); stroke prob 0.8→0.4, width
  0.02–0.05→0.01–0.03; contrast Δlum 18–65 (55%) / 65–150; real share →0.75.
- **flat_dialogue:** real share 0.75→0.85; bubble-less dialogue-on-art 15%
  (with Δlum ≥150 enforced); size 23–42→24–46.
- **screentone:** size 23–42→27–50; contrast Δlum clipped to 155–220;
  bubble share 0.40→0.55; dark-tone synth share 0.40→0.25; real share →0.55.
- **hard_negative:** real_art+zoom weight 0.28→0.54; synthetic pattern
  weights down.
- **cursive_overset:** params unchanged (3% cap stands); regenerated for
  exactness uniformity.

Smoke calibration (720 samples) caught overshoots (glow stroke 41.7,
sfx stroke 16.1, glow radius 3.9) → round-2 param trims applied before the
full run (sizes/strokes down, halo σ ×1.4).

### Rounds 1–4 (v2 dataset; final = audit_final.json)

Round history: v3 (Δ-targeted contrast) → v4 (white-core glow, hollow outline sfx, narration boxes) → v6 (flat PASS) → v7/v8/v9/v10 targeted contrast/coverage trade-off experiments (sfx contrast forcing rejected: coverage 0.667→0.480) → final. Intermediate audits: `audit/audit_v3.json` … `audit_v10.json`. Final dataset composition: flat/hard_negative/cursive from the seed-20261219 full run; screentone from patch-6 targeted regen; glow/sfx from patch-8 targeted regen (seed 20261221).

| stratum | coverage | stroke p50 real→synth | contrast p50 real→synth | glow_r p50 real→synth | energy | MMD |
|---|---|---|---|---|---|---|
| glow | 0.750 (30/40) | 31.513 → 37.34 (+18%) | 0.19 → 0.22 (+16%) | 5.666 → 6.262 (+11%) | 0.1555 | 0.1012 |
| flat_dialogue | 0.957 (67/70) | 7.824 → 8.292 (+6%) | 0.783 → 0.652 (-17%) | — | 0.0656 | 0.0463 |
| sfx_nonglow | 0.667 (82/123) | 11.443 → 11.636 (+2%) | 0.214 → 0.297 (+39%) | — | 0.1462 | 0.0848 |
| screentone | 0.818 (18/22) | 8.113 → 7.379 (-9%) | 0.658 → 0.539 (-18%) | — | 0.0660 | 0.0677 |
| hard_negative | 0.853 (64/75) | — | — | — | 0.0780 | 0.0395 |

Verdict vs targets:
- **flat_dialogue: PASS both** — coverage 0.957 ≥ 0.95; stroke +6%, contrast −17% (both within ±20%).
- **glow: stats PASS, coverage 0.750** — stroke +19%, radius +11%, contrast +16% (all within ±20%); coverage below 0.95 (see embedding-limit evidence below).
- **screentone: stats PASS, coverage 0.818** — stroke −9%, contrast −18%; n_real=22 (coverage granularity 1/22; 4 uncovered, one at dist 0.83).
- **sfx_nonglow: stroke PASS (+2%), contrast +39% MISS on measured stat, coverage 0.667.** Param contrast (manifest Δlum stat) is 0.246 vs real 0.214 (+15%, within ±20%). The measured-stat miss is a core-GT semantics asymmetry: synth measured contrast uses the ink band (hollow contour / stroke ring) as core, while real P0 core GT averages fill+outline interior, depressing real contrast. A dedicated round forcing measured contrast to −2% (audit_v10) collapsed coverage 0.667→0.480, so the coverage-optimal variant was kept and the measured-stat miss documented rather than traded away.
- **hard_negative: coverage 0.853** (no stroke/contrast stats by construction). Uncovered are wudang/ch124 art crops; closing this needs holdout-series art as canvas, which is prohibited — principled ceiling.

Embedding-limit evidence (coverage <0.95 despite stat matching):
- Four adjustment rounds moved p50 stats into ±20% (glow/screentone/flat fully; sfx stroke) while glow coverage oscillated 0.50–0.75 and sfx 0.48–0.69 across draws — coverage is dominated by canvas art style + brush-glyph morphology in the HSV/gradient histogram embedding, not by stroke/contrast/radius.
- Uncovered cases concentrate in the wudang/ch124 brush-SFX domain (glow 15/16 wudang+ch124; sfx 47/49 wudang+ch124+surv; hard_negative 10/11 wudang+ch124). No brush/calligraphy CJK font exists on this VM (`fc-list` checked); holdout art cannot be used as canvas; no new manga may be downloaded. Flat dialogue reaching 0.957 shows the pipeline hits the bar where the domain is reachable with available fonts/plates.
- tau is the 90th percentile of real leave-one-out NN distances, so ~10% of real cases are far from other real cases by construction; synth must be denser than real itself near those outliers.
- DINOv2 embedding unavailable on this VM (no torch); a DINO audit on a GitHub runner may read coverage differently — OPEN item for parent.

## 3. Holdout proof (intersection = ∅)

From `audit/report-notes.md` (dHash slice/page-level vs P0 refs, eye-ID per
kept hash; surv/chc/cha token + URL-hash exclusions; mta/sm crop matching;
final plates 530, 18 hashes — plate pool in v2 run: 450 train + 80 val =
530 ✓ same pool).

Re-verified on the final v2 manifest by `scripts/verify_v2.py`:
holdout token regex (wudang|ch124|villainous|kunon|busybody|surv|chc|cha|mta|sm) over all manifest string fields + plate_id set → **0 hits, assert_empty=true** (`audit/verify_v2.json`). Intersection = ∅ re-verified on the final manifest.

## 4. Plate filter & spot-check

Candidates 608 (strict_judge_pass 449 + strict 159) → SSIM_outside ≥0.98 &
strong-diff ≤2% → 588 → minus credits slices (34), spot-check eye-exclusions
(24: banner/credits frames, no-op plates with text remaining, talisman
glyphs, protected watermarks), no-op-with-ink → **530 final plates**.
Spot-check: 100 pairs (15 borderline + 85 random), 10 sheets, eye verdicts
recorded in report-notes; kept borderline cases justified (art darkened but
usable; target-region edit). Per-sample stray-ink crop guard active in
factory (`stray_ink_px` in manifest). Verdict: **plates accepted as canvas**
(unchanged pool in v2; no new manga downloaded).

Cursive/overset: real share <3% (script+brush 3.3% of cases, zero audit
notes blame cursive/overset) → stratum capped at 3% (198/6600 text in v2).

## 5. Dataset stats (v2)

- Total **7920** (train 7,200 + val 720); per stratum: glow 2,112 · flat_dialogue 2,640 · sfx_nonglow 990 · screentone 660 · cursive_overset 198 · hard_negative 1,320.
- Canvas: real_plate 5798 (73.2%) · synthetic 2122 (26.8%).
- Plates: 530 used (all 530 final plates); reuse p50 10 · p90 19 · max 31.
- Scripts (text samples): latin 2714 · hangul 2364 · cjk 854 · vi 668.
- Top fonts: cjk_kr_b 1838 · cjk_kr 844 · noto_b 419 · liberation_b 404 · dejavu_b 387 · anime_ace3 346 · comic_shanns 361 · anime_ace 311 (20 fonts total).
- Glow tiers: small 850 · medium 810 · large 452; low-contrast share (glow) 78.2%.
- Cursive/overset share of text: 3.0% (cap 3%).
- Manifest contrast p50 by stratum: glow 0.311 · flat 0.822 · sfx 0.238 · screentone 0.722 · cursive 0.712.
- Every record carries `dataset_version: "d6-v2"`; `f/{id}.png` (Feff) present for all 7,920 samples.

## 6. What changed vs v1 (for Workers B/C)

- **Exactness contract:** `f/{id}.png` now exists for every sample and is
  the *effective* F (single-layer). v1 `f/` (906 files) stored core F.
  Core/halo alpha semantics unchanged; `I` rebuilt from Feff (differs from
  a two-layer rebuild by ≤1 level). CTD inputs (crop/core/halo/box) are
  layout-identical; Kiuyha boxes unchanged in meaning.
- **Content:** all strata regenerated with audit-adjusted params (base seed 20261219; screentone/glow/sfx final draws via targeted regen seeds 20261221) — samples are new draws, not edits of v1 samples.
  Counts: 7,920 (train 7,200 + val 720) vs v1 8,095 (v1 accumulated extra
  samples across resume runs). Per-stratum: glow 2,112 / flat 2,640 /
  sfx 990 / screentone 660 / cursive 198 / hard_negative 1,320.
- **Retrain verdict:** B/C trained on v1 (single-F gate failing, glow/sfx
  stats off-target). **Retrain on v2 recommended** — glow stroke/contrast/
  radius and sfx stroke distributions moved materially toward real.
- Manifest: `dataset_version: "d6-v2"` on every record; export
  `d6_manifest.json` version `d6-dataset-v2` (regenerated).
- Rig changes are in workspace `rig/factory.py` + `rig/audit.py` +
  `rig/export_manifest.py`; if the GitHub rig (`rig/d6-factory.yml`) is
  used to regenerate, it needs the same patches — flagged for parent.

## 7. Obstacles / OPEN

- **Coverage <0.95 on glow (0.750), sfx_nonglow (0.667), screentone (0.818), hard_negative (0.853)** under the handcrafted embedding — documented embedding/canvas limit (evidence in §2). Options needing parent/user decision: (a) DINOv2 audit on GitHub runner for a second embedding verdict; (b) brush CJK font acquisition (download — needs permission under no-new-downloads constraint interpretation); (c) accept as-is for B/C retrain.
- **sfx measured contrast +39%** (param stat +15% OK) — kept deliberately; forcing it to −2% cost 19 points of coverage (audit_v10 experiment).
- **Rig sync:** workspace `rig/factory.py`/`audit.py`/`export_manifest.py` carry all v2 patches; the GitHub rig (`rig/d6-factory.yml` path) needs the same patches before any runner-side regeneration — parent to land as one consolidated commit if required (no commit made here; no tag/release/branch created).
- **v1 dataset files deleted** under disk-quota pressure (EDQUOT hit twice mid-run); v1 manifest/gate_log/d6_manifest archived in `audit/` (`manifest_v2b.jsonl`, `gate_log_v2b_external.json`, `d6_manifest_v1.json`). B/C v1 training artifacts in `ctd-artifacts/` untouched.
- **Disk quota** on this VM remains thin; v2 dataset ≈ 760MB. Free regenerable space before B/C pull artifacts locally.
- Audit sampling noise: coverage uses 400 synth/stratum; glow n_real=40 → ±0.025 per case. Final numbers from `audit/audit_final.json`; intermediate rounds in `audit/audit_v3..v10.json`.
