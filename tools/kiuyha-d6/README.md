# Kiuyha D6 leg rig (Worker C, 2026-12-15)

Fine-tune Kiuyha from production nextleg s2-epoch4 against its measured
diseases: false boxes (11/18 seed0 cases), fragmentation, single/small.

## Data purity (P0 holdout)

darkmix6 was audited by manifest and found contaminated with P0 holdout
series; `assemble_dataset.py` drops 539/1197 train images:
wudang 106, ch124 86, sm 136, surv 180 (52 audit tiles + 128
surviving-the-game-as-a-barbarian, treated as the P0 `surv` series),
chc 19, cha 9, mta 3. Kept: 658 train + 45 val (nano). Every assembled
dataset writes `manifest.json` and asserts train-series ∩ holdout = ∅.

H3 disagreement mine: 1,131 clusters total; wudang 846 are holdout and
excluded from training. Kowloon 285 split against gt604: 131 hard
positives, 153 candidate hard negatives (GT-none + crop-GT-disjoint +
CTD cross-check), 1 ambiguous dropped.

## Arms

- `real`: filtered darkmix6.
- `mix`: real + D6 positives + H3 hard-positive crops + hard negatives
  (60% H3 real / 40% D6 patterns; per-family repeat weight
  1 + FP/maxFP ≤ 2× from measured nextleg FP contribution; negative
  instances = target_ratio × positive images, default 0.6).
- `synth`: D6 positives + D6 pattern negatives only (fails loud <200 pos).

Recipe (all arms identical): EIoU, imgsz 1024, batch 8, freeze 9,
lr0 4e-4 AdamW cos, multi-scale, mixup 0.10, copy-paste 0.15,
HSV 0.45/0.45, close-mosaic 3, 8 epochs, 3 seeds.

## Rulers

1. **P0 Kiuyha metric** (`p0_eval.py`): raw-detector ruler, lost
   dialogue (flat+screentone+glow-dialogue) + FP on hard_negative +
   fragmentation, per-series + pooled; surv/chc/cha flagged
   non-conclusive (legacy r7). Runner covers wudang/ch124/mta/sm;
   kunon/busybody/villainous evaluated locally with the same script.
2. **371-GT audit + body metrics**: continuity with nextleg numbers
   (audit pages are surv/chc/cha — not a Kiuyha verdict ruler).
3. **F2 e2e gate** (lost/331): chapter usability, run for the winning
   candidate via `kiuyha-f2-e2e.yml` candf2 arm.

Gates (`analyze.py`): G1 mix HN FP ≤ 0.70× real; G2 lost not worse
>1σ_seed (improvement claim >2σ); G3 no stratum regression >1σ;
paired bootstrap CI 2000. Kill synthetic if mix fails G1 without G2
improvement; stratum regression >1σ triggers one reweight round.
