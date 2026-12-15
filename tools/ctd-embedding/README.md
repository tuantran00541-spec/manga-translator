# CTD-Embedding probe (2026-12-15)

Cheap probe of a CONTINUOUS glyph-ness embedding for CTD, after the
discrete Engram codebook was killed (oracle +0.2038 headroom exists,
but learned codebook unused: 30–43/2048 slots, mem−ctl −0.0040).
User order 2026-12-15 18:56 +07: "Lama với ctd luôn test thử 1 tí
xem" — probe rẻ, gate giết rõ.

## Mechanism

Stride-8 cell embedding (dim 24, L2-normalized) from c425 features;
learnable prototypes p_glyph / p_bg; score
`s = cos(e,p_glyph) − cos(e,p_bg)`. Contrastive 2-prototype CE
(tau 0.1): glyph-core cells → p_glyph, far negative cells → p_bg,
boundary cells ignored. Glow augmentation (p=0.35) corrupts
positives so invariance must be learned by the embedding.

Fusion (declared before training):
`logits += fusion_scale * fusion_w * up8_bilinear(s)`, fusion_w
init 0 → exact champion parity at init.

## Arms (equal steps/seed/recipe; trunk+tail FROZEN whole run)

- `emb` — EmbHead + contrastive (weight 0.5)
- `ctl` — equal-parameter conv head (149,106 vs 149,129 params),
  direct logit map, same fusion
- `noemb` — EmbHead identical, contrastive weight 0 (ablation)

Recipe shared with the Engram rig: dataset-v4 POS70/NEG30, synth-glow
anneal 1.0→0.55 cap 0.7, glow-aug 0.35, boundary loss x3, 1200
steps, batch 4×gacc2, lr 5e-5 (head x3), seed 0. No AUG-only arm:
with trunk+tail frozen, a no-head arm is exactly the champion; the
recipe-only effect was already measured by the Engram run
(aug ≈ mem ≈ ctl on the mine).

## Gate (pre-registered, not changed after seeing numbers)

- PRIMARY: pooled glyph-core IoU (GT eroded 3x3 x2, thr 0.3) on
  glow_raw real holdout (n=5: chc-000_2, surv-002_9, surv-006_30,
  surv-009_11, surv-010_1): emb − ctl ≥ +0.02.
- dFP_neg ≤ 0.01 (emb − champion FP on val glow_neg, px-weighted).
- ABLATION: emb − noemb > +0.005 on glow_raw AND val glow_real
  pooled core IoU.
- MINE consensus: emb ink-cov delta ≥ ctl delta − 0.005 on
  h4_advisorA and h4_missedGT (mine_eval.py, H4+seed0).
- GIU (keep) iff all four pass; else GIET (kill). Secondary
  (swelling, FP_raw, seed0 via eval_engram gates; full IoU, core
  recall, rim FP, thr 0.5) reported, must not degrade clearly.

Per-image glow_raw + paired bootstrap CIs reported; three sources
(glow_raw / mine / ablation) must agree before crediting the
embedding (user note 2026-12-15 16:16 +07).

## Rig

- `model_emb.py`, `train_emb.py`, `export_emb.py`, `probe_eval.py`
- Reuses `tools/ctd-engram/eval_engram.py` (hard gates; arms mapped
  emb→memory, emb_off→nomem, ctl→convctl, noemb→glowaug) and
  `tools/ctd-engram/mine_eval.py` + `mine.json` (194-box mine).
- Workflow: `.github/workflows/ctd-embedding-probe.yml`
  (workflow_dispatch only; modes smoke|train|eval-all).
- Dataset-v4 + champion phe_hn06v2_s0 from release
  ctd-aft-precision-v1; eval pkg ctd-eval-v1. Copies only, no
  deploy, no ai-cost, no new manga.
