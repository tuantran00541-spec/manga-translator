# MI-GAN manga clean probe (candidate only, no deploy)

Question (user, 2026-12-25): MI-GAN is 5.95M params (vs LaMa ~51M),
MIT code+weights — train it on GitHub and see if it beats LaMa.

## Pre-registration

- Start: upstream `migan_512_places2.pt` (Places2), sha256
  `1d6087eee0aac8923ad2606be5d8caeb4824d3e4de331995e420c74e124a466a`,
  MIT (LICENSE-WEIGHTS). Architecture adapted from upstream
  `lib/model_zoo/migan_inference.py` with dynamic-HxW upsample/noise
  (see model.py header); exported ONNX obeys the app dynamic LaMa
  contract (image/mask float32, mask 1=hole, output `inpainted` 0..1),
  so the app Inpainter + DM10G mask geometry apply unchanged.
- Train: SAME D6 pairs as LaMa-D6 (`d6-lama-glow-v1.zip`, md5
  `e8783fdde18fc7aa135b23fe12ae6cdb`), same mask variants
  full/dm10g/partial (0.40/0.25/0.35), same strata weights
  glow/screentone/flat/sfx (0.70/0.12/0.10/0.08), 512 canvas.
  Loss: hole L1 x6 + valid x1 + ink-residual x2 + grad x1 +
  mid-FFT x0.25 + var-collapse x0.5 + counterfactual x0.5 (p=0.6).
  AdamW lr 5e-5 -> 5e-6 cosine, warmup 50, batch 1, full fine-tune,
  2 seeds.
- Eval (embedded): SAME P0 lock + gate as LaMa-D6
  (`tools/lama-d6/eval_p0.py`, glow 40 + screentone 22, control =
  LaMa winner + DM10G, G1/G2/G3 + reading rule). Two eval arms:
  fine-tuned s0/s1 (gate verdict) and zero-shot base (reference).
- KEEP requires the same gate as LaMa-D6. Anything else = candidate
  stays candidate; production LaMa + DM10G unchanged. No deploy
  without a separate user order + chapter/eye gate.

## Files

- `model.py` — generator + dynamic contract wrapper
- `train_migan.py` — fine-tune + ONNX export + parity/dynamic checks
  (`--export-base-only` for the zero-shot arm)
- Workflow: `.github/workflows/migan-train.yml`
  (mode=smoke for a short end-to-end path check)
