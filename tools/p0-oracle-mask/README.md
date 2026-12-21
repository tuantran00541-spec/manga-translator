# P0 oracle-mask diagnosis — LaMa ghost-glow

Decisive experiment (advisor session 7, section B): is LaMa's
ghost-glow a **COVERAGE** disease (CTD mask misses the glow halo) or
a **PRIOR** disease (LaMa regenerates ghost inside a correct mask)?

Rig: `oracle_mask_rig.py` · Workflow: `.github/workflows/p0-oracle-mask.yml`
(manual dispatch, CPU only, no deploy, no AI-cost).

## Arms (per case = one box on one slice)

LaMa winner `lama-winner-a125-opset18.onnx` (models-v1, md5
`7e43932e79f78a9a3d1347e95b23f533`) cleans the original slice
single-pass (app `Inpainter.inpaint`, `force_lama`, crop pad 48, no
leftover loop) under:

| arm | mask |
|---|---|
| (i) | CTD mask as packaged/supplied |
| (ii8) / (ii16) | CTD mask dilated 8px / 16px |
| (iii) | oracle mask, or declared silver-oracle when no oracle file |

Silver-oracle (recorded per case as `oracle_source`): CTD
low-threshold (prob ≥ 0.15) components touching dilate(M1,16) ∪ M1,
closing 5px, dilate 3px, clipped to box+24px. Ink-deviation
fallback when no CTD session is available.

## Measurement

Fixed eval mask `E = M1 ∪ M3` for every arm. Per arm:
`slice_metrics` ghost_pct/fringe/resid (vendored from
`train/hayai-bulk/app_gates.py`) + `ghost_v3` residual (round-4
verbatim). Residual localization: `e = |clean_ref − out|` when a
clean plate is supplied, else ink-residual vs original; L1 energy
fractions inside mask(i) vs 0–16px annulus vs farther. Paired
bootstrap 95% CI (2000×, seed 42) for (iii)−(i), (ii8)−(i),
(ii16)−(i); helped d<−0.5 / hurt d>+0.5 ghost_pct points.
Screentone stratum gate: |Δ ghost_v3 residual (iii)−(i)| ≤ 0.3.
Eye sheets: ORIG | out(i) | out(iii) | residual map.

## Pre-registered verdict (glow stratum)

- **COVERAGE**: CI of ghost(iii)−ghost(i) entirely < 0 **and**
  ink-weighted relative ghost delta ≤ −30%, **or** ≥50% of arm-(i)
  residual energy in the 0–16px annulus outside mask(i).
- **PRIOR**: mean ghost_v3 residual under (iii) > +0.6 **and** ≥50%
  of arm-(iii) residual energy inside mask(i).
- **MIXED** when both fire; **INCONCLUSIVE** when neither fires or
  fewer than 3 usable glow cases. Smoke runs are flagged
  `smoke_only`, never decisive.

## cases.json contract

```json
[{"id": "wudang-001_46-b3", "series": "wudang", "slice": "001_46.png",
  "box": [x1, y1, x2, y2], "stratum": "glow",
  "data_source": "hayai-eval-slices-v1:wudang",
  "ctd_mask_path": "optional", "oracle_mask_path": "optional",
  "clean_ref_path": "optional", "slice_path": "optional"}]
```

`box` also accepts `{x1,y1,x2,y2}`. Paths resolve against the cases
file dir, then `--data-root`. Mask PNGs may be full-slice or
box-crop sized. Without `ctd_mask_path`, M1 comes from the packaged
comp mask (`<series>/masks/<slice>`) restricted to the box, else
CTD `letter_mask`. Strata: `glow` (verdict), `screentone` (gate),
others reported only.

## Run

- Smoke: dispatch workflow with `mode=smoke` (Wudang glow slices
  001_46/60/93 from hayai-eval-slices-v1).
- Full: dispatch with `mode=full` and either `cases_release` +
  `cases_asset`, or commit `tools/p0-oracle-mask/cases.json`.
- Local selftest (no assets): `python oracle_mask_rig.py --selftest`.

Outputs: `summary.json`, `SUMMARY.md`, `per_case.csv`,
`cases_resolved.json`, `eye/*.jpg` in the run artifact
`p0-oracle-mask-<mode>`.
