# Moji -> CTD distillation (2026-12-29, candidate only)

Workflow: `.github/workflows/ctd-moji-distill.yml` (name exactly
`CTD Moji distill train`; cleanup-cron allowlist must match that string).
Push to `exp/moji-ctd-20261229` is the dispatch; main is never touched.

Data contract:

- Base `ctd-sfx-mask-v5-clean` train 6233 / val 332; val copied
  byte-identical and asserted unchanged (untouched gate).
- Moji delta run 52334016600 artifact `moji-delta-52334016600`:
  1466 tight boxes / 1188 Kiuyha train crops, classes bubble 850 /
  free 258 / sfx 221 / box 101 / diegetic 36, HN 128.
- Tight boxes were CTD-ink-derived, so mask GT is independent ink
  segmentation only (`build_moji_ctd_dataset.py: ink_mask_v2`,
  reimplemented from the CTD-MASK-LABEL-FIX.md spec — original
  `v5-maskfix/ink_v2.py` not found in repo or workspace, searched
  2026-12-29). No CTD probability, CTD mask, or filled box is GT.
  Solid-fill (S3) masks are rejected.
- Type map: sfx->sfx, bubble->dialogue, free->free_text,
  box->system_ui, diegetic->unknown. CTD is single-channel letter
  ink; there is no bubble channel.
- Repeat: sfx 2.0, free 1.5, bubble 0.5, box/diegetic 1.0,
  single/small x1.5 capped 3.0. Weight = ink quality.
- Pad ring shrunk away from old-label / other-Moji boxes; entries
  whose ring still contains other text are dropped. Dedup vs old
  Kiuyha labels (IoU/cover); v5 manifest has no box coordinates, so
  IoU vs v5 is not computable — same-page/same-size near-matches are
  counted in stats only.
- HN kept only if independent ink verifies text-free
  (coverage <= 0.02); busy-art HN crops fail this by design.
- Audit/Wudang/unseen tokens and val chapters are excluded from
  training; eval_full uses them downstream only.

Train: 1 seed, init production pruned CTD (sha256-pinned in the
workflow), freeze stem+E1, lr 5e-5 cosine, 3000 steps eff batch 8,
checkpoints pre-registered at 1500/2250/3000, val332 gate paired vs
init (reference v5clean_s1 microF1 0.7052 / ghost 0.1808 / macro
0.7685; init 0.4942 / ghost 0.1591), then eval_full. Candidate only:
artifacts, no deploy.
