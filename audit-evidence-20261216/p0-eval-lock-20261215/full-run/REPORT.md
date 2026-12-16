# P0 oracle-mask diagnosis — FULL RUN report (worker C)

Run: **49539412060** (success, 22m48s, 2026-12-15T12:25–12:47Z) · commit `055cd28a4bcc7d484a24a5be6184f30d55e0ee1c` (main) · rig `tools/p0-oracle-mask/oracle_mask_rig.py` (b68c78942 + 45e686a4c, unchanged) · LaMa winner md5 `f6066a53e9907c2a4b2284ac71b69cde` ✓
Cases asset: `p0-oracle-cases-full-v1.zip` (15,934,948 B) uploaded to **existing** tag `hayai-eval-v1` (no new tag/release; ai-cost fires only on push to `.github/ai-cost.txt` — verified, not triggered). 62 cases = glow 40 + screentone 22 from `p0-eval-lock-20261215/cases.json`; oracle masks = locked `oracle/` files (full-slice canvases, unmodified). Arm (i) M1: wudang = packaged comp mask (20), ch124 = live CTD letter_mask w/ `ctd_ch124.onnx` (18), raw/screentone = letter_mask w/ `ctd_wudang.onnx` fallback. Arm (iii): glow = `oracle_file` (39/39), screentone = declared silver-oracle.
Artifacts: `full-run/p0-full/` (summary.json, SUMMARY.md, per_case.csv, cases_resolved.json, eye/*.jpg ×60, run.log) + `full-run/analysis.json`.

## VERDICT: COVERAGE (dominant) — fix CTD/D6 mask coverage+precision; do NOT open LaMa architecture

Rig's pre-registered pooled rule returns INCONCLUSIVE, but that pooled read is invalid here: per-series results conflict and the ghost_pct leg is demonstrably saturated/inverted on ch124 backgrounds (eye evidence below). Per EVAL-SPEC §1 (per-series + eye; no pooled-only verdict when series conflict), the decisive read is COVERAGE. PRIOR evidence does not fire on any series. A secondary in-mask residue exists on fragment/pale cases (LaMa polish later), it is not the primary disease.

## Numbers (paired, bootstrap 2000× seed 42, rig machinery)

### Glow pooled (n=39 usable; 1 error, see OPEN)
- ghost inkw: i=55.22 ii8=52.78 ii16=51.40 iii=46.69
- (iii)−(i): mean **−10.06** CI[−16.22,−3.86], median −3.72, rel −15.5%, helped/hurt 28/6
- (ii8)−(i): −2.64 CI[−5.07,+0.21]; (ii16)−(i): −3.31 CI[−7.56,+2.06], helped/hurt 22/11 → oracle ≫ uniform dilation; dilation hurts 11 cases
- gv3 resid: i=0.621 iii=**0.459** (≤0.6); gv3 (iii)−(i) −0.163 CI[−0.42,+0.16], median −0.094
- residual arm(i): in .273 / annulus .189 / far .539; arm(iii): in .300 / ann .156 / far .545
- Rig rule: coverage ✗ (rel −15.5% > −30%; annulus 18.9% <50%), prior ✗ (gv3 0.459 ≤0.6; in-frac .30 <50%) → INCONCLUSIVE (pooled only)

### Wudang (n=20, packaged-CTD arm = production semantics) → **COVERAGE by the pre-registered rule**
- ghost inkw: i=21.08 → iii=13.78; (iii)−(i) **−8.90 CI[−15.16,−3.43]**, rel **−34.7%** (≤−30% ✓), helped/hurt 14/2
- (ii16)−(i): −4.23 CI[−8.38,−0.50]
- gv3 iii=**0.144** (median 0.077); gv3 (iii)−(i) −0.34 CI[−0.65,−0.10]
- residual arm(i): in .383 / ann .183 / far .434; arm(iii): in .391 / ann .136 / far .473
- Pass-weak sensitivity (n=17): −7.16 CI[−12.70,−2.28], rel −32.0% → **COVERAGE holds**

### ch124 (n=18, live letter_mask arm) → COVERAGE by eye + flood-excluded stats; ghost_pct saturated
- ghost inkw: i=74.30 → iii=64.99; (iii)−(i) −11.71 CI[−23.33,+0.02], rel −12.5%, helped/hurt 13/4
- M1 pathology both ways: M3/M1 median 1.44, max 4.55 (under-coverage; pale glyphs missed, e.g. 001_47-b00 M1=20k vs oracle 93k px) **and** 5/18 flood cases M1>M3 (001_36-b02 M1=219k vs oracle 71k; 001_42-b00 M1=439k vs 190k)
- Excl. flood cases (n=13): (iii)−(i) **−20.45 CI[−31.49,−10.84]**, helped 12/13; rel −23.2% (compressed by 90+ baseline saturation)
- gv3 iii mean 0.837 / **median 0.31**; mean dragged by pale-on-white artifacts (001_47-b00 gv3=6.0, 001_49-b00 2.02 — eye-clean, see below)
- Pass-only (n=11): −10.32 CI[−27.33,+7.59], rel −9.4% (ghost_pct saturation, not absence of effect — eye)

### Pass-weak sensitivity (spec-required)
Pooled pass-only (n=29): −8.24 CI[−15.27,−0.65], rel −13.1%, gv3 iii=0.249 → same qualitative read (CI<0, no prior). Wudang pass-only stays COVERAGE. Verdict does not depend on pass-weak cases.
Oracle-overlap sensitivity (excl. 7 cases sharing oracle pixels, n=32): −6.70 CI[−12.73,−0.71], rel −12.0% → unchanged direction.

### Screentone gate (n=22, silver-oracle arm iii)
- **Gate PASS**: d_gv3(iii−i) mean **−0.148** (|·|≤0.3 ✓); d_ghost −7.04 CI[−12.05,−2.45]; d_art −0.024
- kunon (n=9): (iii)−(i) −14.70 CI[−23.18,−5.86], rel −43.6% → CTD under-covers screentone text too (caveat: M1 = manhwa CTD model on manga)
- busybody (n=12): (iii)−(i) −0.41 CI incl 0; (ii16)−(i) −7.85 CI[−14.33,−2.23]

### Advisor gates
- Wudang Δ: gv3 iii 0.144 ≤ +0.6 ✓
- Screentone Δ: −0.148 within ±0.3 ✓
- Slice glow ≤+9 (ghost_pct): wudang iii inkw 13.8 ✗ (7/20 cases ≤9), ch124 65.0 ✗ — ch124 number is metric saturation (eye-clean below); wudang residual smudge under oracle is real but second-order (21.1→13.8 from mask alone)

## Eye-check (full-res sheets, 9 decisive cases)

ghost_pct (slice_metrics on E=M1∪M3) **inverts on ch124**: flooded-M1 smear fills score low ghost; art-preserving oracle fills score high. Eye + gv3 agree with each other, not with ghost_pct, on ch124.
- `ch124-001_37-b06` (g 99.5→91.7): oracle removes glyph (faint smudge); CTD leaves full glyph. Metric saturated.
- `ch124-001_37-b00` (g 92.4→88.7): oracle removes glyph; CTD leaves most. gv3 iii=0.25.
- `ch124-001_36-b02` (hurt +53.5): CTD arm = flooded mask bleaches box to dark smear (art destroyed); oracle preserves speedlines, glyph gone (small tip at slice edge). "Hurt" is a metric inversion.
- `ch124-001_42-b00` (hurt +19.0): CTD floods → white bleach; oracle clean with small flecks. Inversion again.
- `ch124-001_49-b00` (g 96.8→97.5, gv3 2.02): pale glyph; CTD leaves it, oracle removes it. Both metrics artifact on white bg + M1 flood zone.
- `ch124-001_47-b00` (gv3 6.0): pale glyph missed by CTD, removed by oracle; gv3=6.0 is denominator artifact.
- `ch124-001_38-b02` (help −60.7): oracle removes glyph CTD left. Textbook coverage.
- `ch124-001_64-b00` (hurt +0.72): both arms clean; near-tie.
- `wudang-001_16-b05` (g 30.3→5.4): CTD mask misses most of glyph; oracle → clean. Textbook coverage.
- `wudang-001_15-b06` (g 86.9→66.8, gv3 1.12): box-cut giant-glyph fragment overlapping b01; genuine in-mask residual remains under oracle — the one clear prior-flavored case, on a fragment case.
- `wudang-001_10-b01` (hurt +8.1): both arms remove caption; oracle fill sheen marginally more visible. Minor.

## Consequence
- **COVERAGE → next leg = CTD mask fix (D6 exact-alpha / core+halo supervision)**: halo recall (wudang rel −34.7% from mask alone), pale-glyph recall (ch124 47/49), speedline flood suppression (5/18 ch124 M1 floods). No LaMa architecture change; residual-in-mask loss / glow channel not justified as primary (gv3 iii median 0.077 wudang / 0.31 ch124 under oracle).
- Dilation is not a substitute: (ii16) gains ≪ oracle gains and hurt 11/39 cases.
- LaMa polish (smudge/fragment residue, wudang ghost_iii 13.8 vs gate 9) is a later, second-order leg.

## Obstacles / OPEN
1. `raw-surv-002_9_glow_x2` errored: letter_mask (ctd_wudang on rain crop) <50px → rig dropped it. Glow usable 39/40; surv series has no usable case. (It was pass-weak; pass-only sensitivity unaffected.)
2. **ghost_pct invalid on ch124-style backgrounds** (saturation 90–99 + flood inversion). Future legs on such series must lead with gv3 + eye, or re-register the verdict rule (spec version change). The pooled INCONCLUSIVE is a metric artifact, documented above — do not quote it without per-series.
3. Arm (i) definition differs by series (wudang packaged comp vs ch124/raw live letter_mask) — both are "current CTD" per packaging, recorded per case in cases_resolved.json.
4. Screentone arm (iii) is silver-oracle (no eye-validated oracle exists for screentone); gate passes, but kunon's large silver-oracle gain uses a manhwa CTD model for M1 — treat as directional.
5. 7 glow cases share oracle pixels with a same-slice neighbor (overlapping frames); sensitivity excl. them unchanged. Oracle masks extend up to ~48px beyond Kiuyha boxes on ch124 (glyphs cut by frames) — kept unclipped per lock; residual "far" share is partly this geometry.
6. Residual localization "far" dominance (54%) mixes bg-texture deviation with true halo residual; annulus-50% leg of the verdict rule is not interpretable on ch124 geometry. Recommend residual-vs-M3 zoning in any rig v2.
