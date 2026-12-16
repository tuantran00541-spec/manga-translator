# CTD D6 rig — exact-alpha synthetic (Worker B, leg D6)

User order 2026-12-15 20:02 +07. Fine-tune champion `phe_hn06v2_s0`
(release `ctd-aft-precision-v1`, md5 `b25bb553898796eda0bd43aabf28da1b`)
on D6 exact-alpha data. Copies only, NO deploy.

## Declared choices (pre-registered, do not change after seeing numbers)

- **α_halo treatment: light penalty, not pure ignore.** Target = α_core.
  Halo pixels (α_halo > 0, outside core) get BCE weight ×0.3 and are
  excluded from Tversky/Dice FP counting. Rationale: pure ignore leaves
  the champion's halo-firing untouched; the P0 gate requires mask area
  in (oracle ∖ core) to drop ≥50%, which needs an explicit (but soft)
  gradient toward core-only firing. 0.3 keeps soft fringe unpunished
  enough to avoid teaching "glow region = background" suppression of
  faint cores.
- **Arms** (3 seeds each, 1500 steps, batch 4×gacc2, lr 5e-5, trunk
  freeze 200 steps, boundary-loss ×3, NO glow-aug in any arm — D6 is
  the glow teacher; engram's glow-aug would confound):
  - `real`: dataset-v4 (release ctd-aft-precision-v1, md5
    `b62d873aca6f374f1e7d18c28bc9db3c`) filtered to non-synthetic
    groups AND holdout-token-free (see `holdout_filter` in
    train_d6.py; drops harvest_wudang/harvest_sm/real53-cha/
    credits-cha/harvest mta·sm/glowreal_w). POS 70 / NEG 30 sampler
    (head_routing), repeats as in engram rig.
  - `mix`: batch sampler — each POS draw is 50% real / 50% D6; NEG
    draws 50% real NEG / 50% D6 negatives (D6 entries with empty core
    or type negative/hard_negative; if D6 has no negatives, NEG = real).
  - `synth`: D6 only.
- **D6 loader** accepts Worker A's export: a directory with
  `d6_manifest.json` (or `dataset.json`/`manifest.json`) whose entries
  carry `crop|img`, `core|core_mask|mask`, optional
  `halo|halo_mask|alpha_halo`, optional `alpha` (single PNG where
  core = alpha≥128... see loader docstring), `series`, `type`,
  `split`. Every entry's series/id is asserted holdout-free; the run
  writes `train_manifest.json` (series list + intersection = ∅ proof).
- **Eval** (`eval_p0.py`): P0 lock (cases.json + oracle core GT),
  shipped as `p0pack/` crops (box+64px window; villainous excluded —
  no core GT in the lock, spec OPEN-4). Decode: raw prob > 0.35 for
  every model incl. champion (paired; A1 rescue/suppressor affect box
  acceptance, not per-pixel core metrics — declared simplification).
  Primary: glyph-core IoU/F1 per-case → per-series + pooled, glow
  reported separately. Secondary: mask area in halo (oracle∖core),
  hard_negative FP rate, flat/screentone core recall. Bootstrap CI
  2000× (case resample, paired Δ). glow_raw: P0 glow cases from raw
  crops (chc/surv, n=2 in P0) reported per-image + the engram
  glow_raw n=5 set is covered by the mine eval (H4+seed0) run in the
  same workflow. Retention: R29 fixed-box surrogate (same definition
  family as eval_engram stage 4b: raw-decode covered count /29 on
  rescue29 boxes; labelled surrogate — distill app-stage R29 is the
  stricter number, gate here is surrogate ≥12/29 AND ≥ champion-raw
  paired) + P0 retention (share of P0 text cases with core coverage
  ≥0.5, raw decode).
- **Gates**: mix − real glow core IoU ≥ +0.10 (or > 2σ across seeds if
  σ larger); halo mask area −50% vs champion; retention ≥12/29; no
  real stratum regresses ≥1σ. Kill D6-for-CTD if mix ≤ real on P0.
  A stratum regressing >1σ → one reweight/filter round, kill the
  slice after 2 failed rounds.

## Files

- `train_d6.py` — arms real/mix/synth, learning-curve val probes
  (real val + D6 val every 250 steps), checkpoints.
- `export_d6.py` — ONNX export + parity (opset 17, dynamic H/W).
- `eval_p0.py` — P0 metrics + bootstrap + retention + overlay sheets.
- `gen_smoke_d6.py` — PIL mini-D6 (exact α_core/α_halo) proving the
  pipeline before Worker A's dataset lands.
- `build_p0pack.py` — builds `p0pack/` from the P0 lock (local).
- `p0pack/` — cases subset + per-case crops (img/core/oracle) + R29 crops.

Workflow: `.github/workflows/ctd-d6-train.yml` (dispatch only).
Modes: smoke | train | eval-all.

## Amendment 2026-12-15 (declared before mix/synth dispatch)

Strict non-synth real-only collapsed: glow IoU 0.033/0.036 vs champion
0.239 (runs 49552054654/49552062646), POS pool ~114 unique entries —
a strawman baseline. Real arm redefined as champion-recipe data minus
holdout: group allowlist {synth_glow2, synth_phe, harvest_hn,
harvest_pos, harvest_kowloon, real53} + holdout-token filter.
synth_orig/synth_precision excluded (precision-a lineage; pool holds
cha/mta/sm crops). synth_glow2/synth_phe real-bg provenance cannot be
proven per-crop; dhash audit found 0/3185 near-matches vs holdout
slices (weak window-vs-page test). Any residual bg leakage inflates
real and champion equally — conservative for a D6-keep verdict.
Strict-real runs kept as diagnostic. Full arms use name=d6v2.

## Amendment 2026-12-16 — r3 = reweight round 2 (declared before dispatch)

r2 (flat-filter 50%, HN x2.0, screentone x1.5; runs 49694082439/
49694103995/49694124710) verdict vs gates: glow 0.240 (sigma 0.025)
vs real 0.221, delta +0.019 CI95 [-0.015,+0.055] — FAIL (+0.10/2sigma);
halo reduction +43/+42/-34% per seed — FAIL (-50%); R29 11/11/11 —
FAIL (>=12); screentone delta vs real -0.047, hard_negative -0.073 —
regression >1sigma persists. Per-series glow splits: wudang +0.069
CI [0.022,0.123], ch124 -0.038 CI [-0.075,0.006]. Eye-check diagnosis:
D6 glow is 100% filled-core (hollow_outline 0/1920); mix gains on
filled bright cores (wudang-001_91) but loses champ's hollow-outline
glow skill (ch124-001_45: cand fires nothing) and fires rim-only on
gradient glyphs (wudang-001_60). All arms also drift from champ
(real flat -0.055, screentone -0.111 vs champ) under lr 5e-5 /
freeze-200 recipe. Halo firing tracks the high-recall seed.

r3 changes (one consolidated rig commit + dataset r3 zip):
- Recipe anti-drift: lr 3e-5, trunk_freeze 600, trunk_lr_mult 0.25
  (new workflow inputs lr/trunk_freeze_steps/trunk_lr_mult, defaults
  preserve r2 recipe).
- Dataset d6-dataset-a2v2-r3.zip (from r2 zip): weights glow
  low_contrast x1.5 / other glow x1.25, screentone x0.5 (was 1.5 —
  D6 screentone positives correlate with tone FP inflation),
  hard_negative x3.0 (was 2.0); glow train cores eroded 2px
  (1838 e2 / 76 e1 / 6 keep) to teach tighter-than-fringe firing
  for the halo gate. Val split untouched.
- Arms: mix-r3 x3 seeds AND real-r3 x3 seeds (recipe-matched
  control; without it the recipe change confounds D6 attribution).
- Gates unchanged. After r3: if mix <= real on P0 glow (delta CI
  includes 0 and point < 2sigma) or any gate still fails ->
  kill D6-for-CTD per pre-registration (2 reweight rounds used).
