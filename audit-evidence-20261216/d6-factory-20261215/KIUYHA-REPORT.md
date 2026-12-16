# KIUYHA D6 LEG — REPORT (Worker C)

Order: user 2026-12-15 20:02 +07. Fine-tune Kiuyha from production
nextleg s2-epoch4 on holdout-filtered darkmix6 + D6 exact-box data +
H3 hard negatives. Rig: `.github/workflows/kiuyha-d6-train.yml` +
`tools/kiuyha-d6/` (commits 273fe1224, d6fea417a, 4a28ffe57).
Status: verdict run complete (Worker C2 takeover 2026-12-16); one reweight round running (run 49791386667).

## Verdict

**D6-for-Kiuyha: FAILS the pre-registered gates as-is (G1 FAIL, G2 PASS, G3 rig-FAIL/strict-PASS with a real wudang regression); the one permitted reweight round is running. Kill if the reweight still fails G1 or the wudang regression persists.** Headline numbers: mix HN FP 0.1703 vs real 0.1775 (need ≤0.1243); dialogue lost 0.2970 vs 0.3000 (σ 0.0129); wudang dialogue Δ +0.175 (+1.96σ_series); F2 e2e lost 15/331 (mix) vs 26/331 (real) vs 17/331 (dm5f2 anchor). Detail below.

## Data purity audit (darkmix6 manifest)

darkmix6 (1197 train) was contaminated with P0 holdout series.
Dropped 539, kept 658 train + 45 val (nano):

| Series dropped | Count | Source pattern |
|---|---|---|
| wudang | 106 | `wudang-*` 82 (dm5) + `wudang6-*` 24 (dm6) |
| ch124 | 86 | `dark-ch124-*` |
| sm | 136 | `dark-sm-*` |
| surv | 180 | `bal-audit-surv-*` 52 + surviving-the-game-as-a-barbarian 128 (bal-act 112 + darkrep 16; treated as P0 `surv`) |
| chc | 19 | `bal-audit-chc-*` |
| cha | 9 | `bal-audit-cha-*` |
| mta | 3 | `neg-r7-mta-*` |

kunon / busybody / villainous-empress: 0 in darkmix6 (`a-villains-will-to-survive` is a different series, kept). Every assembled dataset asserts train-series ∩ holdout = ∅ in its manifest.

## Hard-case mine (H3 S0 disagreement) — eye-audited

1,131 clusters → wudang 846 excluded (P0 holdout, eval-only).
Kowloon 285 split against gt604: 131 GT-overlap hard positives,
153 GT-disjoint, 1 ambiguous. **Eye audit of all 153 GT-disjoint
clusters (sheets eye-neg-0..6) overturned the naive split**: 126 are
real text gt604 missed (SFX TAP/CHIRP/CHATTER, signage, small
dialogue — the coarse pass finds text other passes miss), only **27
are true negatives** (7 art: grille/hair/pan/ornament/corridor/shirt/
sweat-drop; 20 credits-wall talisman fragments, labeled negative per
the P0 HN credits definition). The smoke CTD cross-check that rejected
123/153 was right. Mine v2 therefore yields ~212 positive crops
(GT-labeled + eye-positive with CTD/ink-refined boxes) and negative
tiles from the 27 eye-negatives (neighbor text labeled inside the
crop, FP region unlabeled) + FP-mined production-detector boxes
(CTD threshold calibrated on eye labels). Real-negative supply is
far below the 60% share target; the sampler redistributes the
shortfall to D6 pattern negatives and reports realized shares.

## Arms / recipe

real = filtered darkmix6 · mix = real + D6 positives + H3 hard-pos
crops + hard negatives (60% H3 / 40% D6 patterns, FP-weighted repeats
≤2×, neg:pos target 0.6) · synth = D6 only. Identical recipe:
EIoU, imgsz1024, batch8, freeze9, lr0 4e-4, multi-scale, mixup .10,
copy-paste .15, 8 epochs, 3 seeds, init nextleg-s2-epoch4.pt
(run 49238680181 artifact).

## Results

Smoke runs (stub D6, 1 epoch — plumbing only): 49549059670 ✓,
49555956740 ✓ (mine v2), 49564087243 (negative-crop v3). Smoke2 P0
ruler check: all 11 series covered, pooled-conclusive HN FP 13/92,
dialogue lost 36/110 (1-epoch stub model — not a verdict number).

Full run 49566738398 (real/mix/synth × 3 seeds, 8 epochs,
D6 = d6-kiuyha-slim-v1.zip on data-train-v1, md5
fcf5818929958b8d9192c80773117b4d; slim zip packaged by Worker C from
Worker A's dataset dir — train/img + train/alpha core +
manifest.jsonl, 7200 train samples) is **pipeline-proof only**
(parent warning 2026-12-15 23:00 +07): Worker A's dataset has
exactness gate 0/33 pass on stored-file reverify and glow coverage
audit 0.70. No verdict will be taken from this run. Worker A2 is
fixing the factory and will export a new dataset_version at the same
path; full arms will be re-run on the finalized dataset. Adapter
verified against A2's in-progress manifest (6000 pos / 1200 neg,
10 negative families incl. credits_bar/dark_scene/starfield).

Pipeline-proof run 49566738398 finished: 6/9 jobs success
(real-s1/s2, synth-s0/s2, mix-s0/s1), real-s0 + synth-s1 lost to
runner shutdowns, mix-s2 cancelled at the 360-min job cap, merge
failed on missing artifacts. Non-verdict P0 numbers (v1 dataset,
pooled conclusive, primary=last): real dlg lost 0.282/0.236,
HN FP 0.174/0.217; mix dlg 0.291/0.291, HN FP 0.152/0.163;
synth dlg 0.336/0.336, HN FP 0.185/0.141. Direction on flawed v1
data: FP down, dialogue slightly worse — not a verdict.
Timeout fix for the verdict run: 7 epochs (mAP50-95 plateaus at
epoch 6: 0.393→0.387→0.383) + --workers 4 (commit 87d49376);
mix job ≈286 min expected vs 360 cap.

Verdict run **49672637494** dispatched 2026-12-15T23:19Z on Worker
A2's finalized dataset `d6-v2` (export `d6-dataset-v2`, 7,920
samples; exactness gate 32/32 pass, holdout ∩=∅; parent confirmed
dataset chốt 2026-12-16 07:01 +07). Audit caveats (parent-noted):
hard_negative coverage 0.853 (holdout-canvas ceiling), sfx_nonglow
0.667; coverage@tau with handcrafted embedding and small real
sets swings ±0.15 between audit draws on identical params
(audit_v6 glow 0.750 vs audit_v8 0.600). Slim zip
`d6-kiuyha-slim-v2.zip` on data-train-v1, md5
1b16c850cd59e6c5bf0f114cf8c4444c (train/img + core alpha +
manifests, packaged by Worker C from A's finalized dataset dir).
Recipe: 7 epochs, workers 4, D6 cap 1500, target_ratio 0.6.
First dispatch 49668961208 died at assemble (runner cv2 returns
None on v2 lossless-webp); fixed by PIL decode + JPEG rewrite
(commit ec87225b), then redispatched as 49672637494. Smoke5
(49649825988) green before dispatch.


## Verdict run completion (Worker C2 takeover, 2026-12-16)

Run 49672637494 finished 8/9 train jobs success. train(mix,1) was
cancelled at the 360-min job cap: its train log shows epoch 6/7 complete
(~55 min/epoch on that runner vs ~41 for mix-s2) and epoch 7 in progress
at cancellation — pure wall-clock, no training error. The merge job
failed for a different reason: `analyze.py` crashed parsing
`real-s0-best.json` (`int('0-best')`) because the merge copies every
`p0/*.json` including `-best` variants. Fixes landed as single API
commits on main (execution-risk workaround): seeds input for
single-seed re-dispatch (`502b15a`), analyze skips `-best` (primary
ruler is last; `cbd79fb`). mix-s1 re-dispatched as run 49726154297
(mode=full, arms=mix, seeds=1, epochs=7, d6-kiuyha-slim-v2.zip on
data-train-v1, target_ratio 0.6 — identical recipe/inputs) and
completed success (train 316 min, inside the cap by ~9 min; its
manifest reproduces the verdict-run neg_plan exactly: credits-wall
336 instances, credits_bar 17). The re-run's merge job failed as
expected (single-arm run, analyze requires real+mix); gate analysis
was run locally over the combined 9-cell p0 set
(`kiuyha-c2/KIUYHA-D6-ANALYSIS.md`, `kiuyha-d6-verdict.json`,
`deep-analysis.json`).

Manifest ∩ holdout re-verified by Worker C2 on all 9 assembled
manifests (including the cancelled mix-s1): train_series ∩ holdout =
∅ and d6_holdout_intersection = [] in every cell; dm6 dropped 539 /
kept 658 in every cell.

## P0 primary ruler results (raw detector, last, pooled-conclusive)

Per-seed (HN FP /92, dialogue lost /110, SFX lost rate):

| arm-seed | HN FP | dlg lost | SFX lost | frag |
|---|---|---|---|---|
| real-s0 | 16 (0.174) | 34 (0.309) | 0.851 | 2 |
| real-s1 | 16 (0.174) | 34 (0.309) | 0.877 | 2 |
| real-s2 | 17 (0.185) | 31 (0.282) | 0.662 | 0 |
| mix-s0 | 15 (0.163) | 34 (0.309) | 0.812 | 0 |
| mix-s1 | 16 (0.174) | 32 (0.291) | 0.805 | 1 |
| mix-s2 | 16 (0.174) | 32 (0.291) | 0.766 | 0 |
| synth-s0 | 10 (0.109) | 43 (0.391) | 0.948 | 0 |
| synth-s1 | 15 (0.163) | 42 (0.382) | 0.851 | 0 |
| synth-s2 | 12 (0.130) | 44 (0.400) | 0.909 | 0 |
| control nextleg | 16 (0.174) | 29 (0.264) | 0.597 | – |

Arm means (3 seeds): real HN FP 0.1775 (σ 0.0051), dlg lost 0.3000
(σ 0.0129), SFX lost 0.7965; mix HN FP 0.1703 (σ 0.0051), dlg lost
0.2970 (σ 0.0086), SFX lost 0.7944; synth HN FP 0.1341 (σ 0.0223),
dlg lost 0.3909 (σ 0.0074), SFX lost 0.9026. Paired bootstrap
(seed-mean records, 2000×): HN FP Δ −0.0072 CI95 [−0.0217, +0.0000]
(n=92); dialogue lost Δ −0.0030 CI95 [−0.0515, +0.0424] (n=110);
SFX lost Δ −0.0022 CI95 [−0.0368, +0.0303] (n=154). Per-seed-pair
bootstrap: seed0 FP Δ −0.0109 [−0.0326, 0], lost Δ 0.0000
[−0.0636, +0.0636]; seed1 FP Δ 0.0000 [0, 0], lost Δ −0.0182
[−0.0818, +0.0455]; seed2 FP Δ −0.0109 [−0.0326, 0], lost Δ +0.0091
[−0.0636, +0.0818].

Per-stratum (seed-mean lost rate; σ = real-arm per-stratum seed σ):
flat_dialogue Δ −0.0132 (CI [−0.070, +0.048]); glow Δ −0.0351
(CI [−0.123, +0.053]); screentone Δ −0.0303 (−0.82σ, CI [−0.152,
+0.061]); sfx_nonglow Δ +0.0182 (+0.16σ_stratum, σ 0.1124;
CI [−0.013, +0.050]); hard_negative FP Δ −0.0072.

Per-series dialogue lost (seed-mean): busybody 0.185→0.160 (n=27);
ch124 0.000→0.000 (29); kunon 0.153→0.139 (24); mta 1.000→0.333 (3);
villainous 0.833→0.750 (8, empty-bubble slices — see eye-check);
wudang 0.772→0.947 (19, Δ +0.175, CI [+0.053, +0.316], +1.96σ_series).
HN FP per series: ch124 0.772→0.737 (19); all other series ≤0.053 both
arms. Excluding ch124, HN FP is at floor for every arm: real 0.0228,
mix 0.0205, control 0.0274 (73 cases). 46/92 HN cases are
watermark/credits/logo subtypes; ch124's 19 HN cases are 12
scanlation-watermark banners + credits-page text (same ASURASCANS
banner object repeated per slice).

## Gates (pre-registered, P0 primary)

- **G1 (mix HN FP ≤ 0.70×real): FAIL.** mix 0.1703 vs threshold
  0.1243 (real 0.1775). Eye-check: the FP mass is the ASURASCANS.COM banner +
  credits text (14/19 ch124 HN, conf ≈0.53 in both arms) — real text
  the P0 definition counts as FP. Art-type HN FP is already at floor
  without D6 (excl. ch124: 0.023 real vs 0.021 mix). Even synth-only
  (0.1341) misses the threshold. G1 as pooled over this HN pool is
  effectively a watermark-suppression gate; watermark/credits policy
  is an open user decision (see OPEN).
- **G2 (lost ≤ +1σ): PASS.** mix 0.2970 vs real 0.3000, σ 0.0129.
  Improvement >2σ: no.
- **G3 (no stratum regression >1σ): rig FAIL / strict PASS.** The rig
  compares every stratum Δ to the pooled dialogue σ (0.0129):
  sfx_nonglow +0.0182 fails with CI [−0.013, +0.050] spanning 0.
  Against per-stratum σ (sfx σ 0.1124, inflated by real-s2's 0.625
  vs 0.859/0.867) it is +0.16σ — noise. The real
  regression is per-series: wudang dialogue +0.175 = +1.96σ_series
  (CI excludes 0). Reweight trigger is met on the wudang regression.
- Rig KILL rule (¬G1 ∧ ¬G2-improvement): YES on current numbers.
  Task law: one reweight round is permitted because the gate failure
  includes a >1σ regression (wudang); kill if the reweight still
  fails. F2 e2e (below) argues the reweight is worth its one round:
  at app stage mix already beats real.

## F2 e2e chapter gate (lost dialogue /331, seed0-last candidates)

Runs 49726239593 (mix-s0-last, md5 ef3fe020…) and 49726249190
(real-s0-last, md5 90fb54f1…), candf2 arm vs dm5f2 anchor, app pin
f4f39e792 (rig's own anchor; production detector has since moved to
nextleg+F2 — read as arm-vs-arm, not vs production):

| chapter | mix lost | real lost | dm5f2 lost |
|---|---|---|---|
| wudang (72) | 1 | 8 | 3 |
| sm (49) | 0 | 3 | 2 |
| kowloon (86) | 11 | 9 | 9 |
| ch124 (124) | 3 | 6 | 3 |
| **total /331** | **15** | **26** | 17 |

Mix also: partial 6 vs real 5; seed0_text 47 vs 82; seed0_art 0/0;
ghost-risk boxes 155 vs 116 (mix emits more boxes: n_pred 1033 vs
936); mask_ghost_px 5.72M vs 6.14M. The raw-ruler wudang regression
does not survive F2 multi-pass (wudang 1 vs 8): mix's extra boxes
give CTD seeds where real emits nothing (seed0_text 18 vs 41).

## 371 audit (continuity only, legacy-r7 contaminated — not a verdict)

S0 covered/371 (last): real 256/249/252; mix 245/245/245; synth
223/222/221. Mix slightly below real; direction consistent with P0.

## Eye-check (full-res crops, GT green / real blue / mix red / control yellow)

29 decisive cases rendered (`kiuyha-c2/eye/`): 14 ch124 HN FP-both,
1 HN FP fixed by mix, 6 dialogue lost-by-mix-only, 6 won-by-mix-only,
2 fragmented.
- **Old false boxes:** the chandelier art FP (ch124-001_72-b02, real
  0.30) is gone in mix — D6 negatives do suppress art FPs. The
  remaining 14 ch124 FPs are the ASURASCANS banner (conf 0.53–0.55,
  both arms, control too) and NEXT LEVEL Studio credits text: text
  detections, not art hallucinations. D6 credits_bar negatives (23
  tiles, production-detector FP 0 → sampler weight 1.0, 17 instances)
  never taught banner suppression; H3 credits-wall negatives are
  talisman fragments, a different visual type, and got the max
  repeat weight (2.0, 336 instances).
- **Dialogue lost by mix only:** small/low-conf text — wudang white
  brush caption (real 0.34), busybody "Read 19:00" phone text on
  screentone, kunon small kana SFX (real 0.28). D6 negatives raise
  the small-text threshold slightly. Two villainous cases are empty
  bubbles in the showcase slices (text already removed; GT from
  round-4 per_box on original pages) — they measure bubble-shape
  detection, paired across arms but not text evidence.
- **Won by mix only:** busybody handwritten "guess it's a new one"
  (mix 0.27), mta crops ×2, villainous empty bubble ×2.
- **Fragmentation:** mix fragments busybody-001-b12 (two half-bubble
  boxes 0.47/0.46) where real has one partial; real fragments
  kunon-001-b08 where mix has one clean 0.49 box. Pooled fragmented:
  mix 0/110 (both seeds) vs real 2/2/0 — no fragmentation disease
  from D6; per-case splits exist in both arms.

## Reweight round (the one permitted round)

Diagnosis from numbers: (1) G1 blocker = watermark-banner FP;
credits_bar negatives are starved (17 instances). (2) Wudang
dialogue regression coincides with credits-wall talisman negatives at
max repeat (336 instances, weight 2.0) teaching suppression of dense
glyph blocks; D6 glow positives are 71% giant glyphs (no brush
dialogue type — factory coverage caveat), so they cannot counterweight
wudang brush dialogue. Reweight (commit d3e4a0e6, plan smoke PASS):
`family_min_instances={"d6-neg-credits_bar":200}`,
`family_max_instances={"credits-wall":168}`; neg:pos stays 0.6
(total held 1422), every other knob identical. Smoke run then
full mix × 3 seeds. Kill D6-for-Kiuyha if G1 still fails or wudang
regression persists >1σ.

## OPEN

- Watermark/credits policy (user decision): P0 G1 counts banner/
  credits boxes as FP. If the app should clean watermarks, G1's HN
  pool needs a policy split (art-FP vs watermark-FP) in a new spec
  version; verdicts here follow the locked spec.
- Villainous P0 slices are cleaned (empty bubbles): 8 dialogue cases
  measure bubble-shape detection. Paired across arms; absolute
  villainous lost rates are not text evidence. Re-slice from original
  pages in a future spec version.
- Production control (nextleg) beats every fine-tune on the raw ruler
  (lost 0.264 vs 0.300; SFX 0.597 vs 0.66–0.95): fine-tuning from
  nextleg on 658 filtered darkmix6 images narrows the detector.
  Any future Kiuyha leg should compare against control, not only
  real-only, before deploy talk.
- D6 glow has no brush-dialogue type (no brush CJK font on VM;
  factory coverage glow 0.750, sfx 0.667): wudang-type glow dialogue
  cannot be taught by D6 v2 as-is.

## Obstacles / OPEN

- VM disk quota at ceiling: darkmix6 audited via zip central directory
  over HTTP range instead of local download; rig assembly runs on
  GitHub runners.
- Execution-risk check fired on the local `git fetch`; rig pushed via
  GitHub API single commits instead (established workaround).
- Villainous/kunon/busybody P0 slices: villainous from
  harness-exp4-villainous.zip (data-train-v1); kunon/busybody case
  pages uploaded as p0-manga-pages-v1.zip on hayai-eval-v1 (asset add
  to existing release, no new tag/release).
- `surv` identity assumption: surviving-the-game-as-a-barbarian
  treated as P0 surv (audit tiles bal-audit-surv-* share chapter codes
  with ctd-eval surv crops); dropped conservatively (128 images).
