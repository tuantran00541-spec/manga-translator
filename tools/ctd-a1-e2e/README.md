# CTD A1 e2e chapter gate

Chapter-stage end-to-end check for the CTD A1 decode verdict
(`REPORT-ctd-a1-v4`): Kiuyha k2dark-s2 boxes -> CTD mask under three
configs -> LaMa stack clean on the grown mask, per slice.

Configs:

- `a_champ_old` — champion `phe_hn06v2_s0`, old decode (thr 0.30, T 1.0)
- `b_v3_a1` — `glow_hn06v3_s0`, A1 decode (thr 0.35, T 0.75
  `sigmoid(logit(p)/T)`, rescue Rb, suppressor S3)
- `c_v3_old` — `glow_hn06v3_s0`, old decode (thr 0.30, T 1.0)

## Pieces

- `e2e_rig.py` — one config x one chapter per run. Seed/grown replicate
  the A1 sweep exactly on the pinned appcopy; clean is the app
  `Inpainter.inpaint` with the LaMa stack (`force_lama=True`).
- `appcopy/` — pinned app subset (ctd_mask md5
  `06117f9a5b6f70c8738f2da958d35983`, REACH_ROUNDS=0, V6-fixed) copied
  from the fix-main-gates tree the A1 sweep ran on. Do not edit; the
  workflow verifies the md5.
- `merge_cells.py` — concatenates cell CSVs and verifies the A1 gate
  totals (chapters/ch124 grown+seed0 per config).

## Data

- Slice images + 604 boxes: release `ctd-eval-v1` (chapters 424 =
  wudang 192 + sm 118 + kowloon 114; ch124 180), champion ONNX included.
- A1 component prob cache (both models), v3_s0 ONNX, LaMa stack
  `lama-stack-a125-b2.onnx`, 33 boxless Wudang slices: release
  `ctd-a1-e2e-assets` (split zips + `md5sums.txt`).

## Run

Workflow `CTD A1 e2e chapter gate` (`.github/workflows/ctd-a1-e2e.yml`),
manual dispatch. Matrix = config x chapter (12 cells); a merge job
verifies gate totals against the A1 published numbers and fails on
mismatch. Artifacts: `ctd-a1-e2e-<config>-<chapter>` (per-slice
`orig.png`, `mask_<config>.png`, `clean_<config>.png`, `per_box.csv`,
`per_slice.csv`, `summary.json`) and `ctd-a1-e2e-merged`.

Local smoke (one cell):

```
python tools/ctd-a1-e2e/e2e_rig.py --pkg <ctd-eval-v1 dir> \
  --assets <assets dir> --appcopy tools/ctd-a1-e2e/appcopy \
  --config b_v3_a1 --chapter wudang --out /tmp/cell
```
