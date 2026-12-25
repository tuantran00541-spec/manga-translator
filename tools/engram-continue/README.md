# engram-continue (CTD + Kiuyha) — GitHub Actions only

Continue of DS1214 engram work (ENGRAM-DS1214, 2026-12-25). Candidate only:
no deploy, no promote, no production weight/config change. Training runs
on GitHub Actions in this repo only — never on the VM, never a new repo.

Workflow: `.github/workflows/engram-continue-train.yml` (manual dispatch
only, `mode=both|ctd|kiuyha`).

## Jobs

1. **ctd** — full 13-part stream extract of `ctd-sfx-mask-v4-clean`
   (6248 train crops, frozen candidate `sfx_pruned_v4clean_r2_s1_step2250`),
   fit linear + VQ512 residual engram. Independent dev split (parts 11–12)
   selects arm/alpha/threshold for the fit11 model (parts 0–10), fixing the
   DS selection bias; fit13 (all parts) is then evaluated once on val333
   vs base candidate vs DS v2 model, with shuffled-VQ controls (3 seeds).
   DS reference: base microF1 0.7165/ghost 0.1877, DS lin a=1.0 th=0.3
   0.7353/0.1483 (trained 4/13 parts, alpha read on val333).
2. **kiuyha** — stronger learned rescue verifier on the broad 429-page pool:
   chapter-disjoint CV (2-fold + balanced 5-fold), logistic/MLP/GBM/RF/ET,
   conf+PCA+meta+geometry+series+page-ctx feature sets, nested tuning,
   calibration, conf-threshold operating-point combos, audit371 transfer.
   DS reference: logistic AUC 0.743, top200 +132 matched prec 0.375;
   conf>0.20 +496 matched prec 0.363.

## Assets

Release `engram-continue-assets-v1` (prerelease, same repo):
`engram-continue-assets-v1.tar.gz` with candidate ONNX, DS v2 model,
broad pool / featcache / PCA / S4 feats / audit pool npz, proposals jsonl,
v4 manifests, audit GT + boxes. CTD dataset zip comes from release
`ctd-sfx-mask-v4-clean` (same repo).

## Files

- `ctd_features.py` — 49-d pixel features (DS1214, unchanged)
- `ctd_extract.py` — stream extract, part files, resume-safe
- `ctd_engram.py` — fit11/dev-select/fit13/val333 + shuffled control
- `kiuyha_verifier.py` — verifier CV + operating points + audit transfer
