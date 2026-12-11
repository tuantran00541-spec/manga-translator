# LaMa GitHub train rig

Targeted fine-tune of the **manga** LaMa weights on a GitHub CPU runner.
Workflow: `.github/workflows/lama-github-train.yml` (manual dispatch only).

- Weights: production ONNX from HF `ogkalu/lama-manga-onnx-dynamic`,
  sha256-verified in the workflow and again in the script; rebuilt as a
  torch replica via `anon_mapping.json` (BN-fold -> Identity, folded
  biases as Parameters). Model code: `advimman/lama` cloned at runtime.
- Trainable: `model.17.conv2` + blocks 20-22 (~9.30M/50.95M), rest frozen,
  `model.eval()`, AdamW lr 3e-5 cosine -> 1e-5, batch 1 @ 512.
- Loss: L1 hole+valid + Haar wavelet + Scharr edge + `w_fft` (0.08) x
  FFT-mag **sum-ratio hole-only**. Per-bin-mean FFT-mag explodes on
  screentone — never reintroduce it.
- Data: synthetic-only this leg (screentone/gradient/busy/flat +
  text-line/SFX/box masks, deterministic per seed/step). Hayai pairs are
  not used: their target is a LaMa-distill.
- Modes: `smoke` (fwd512 x2, train512, train256 timing) and `train`
  (eval before/after + PNGs, atomic `checkpoint_latest.pt`, metrics JSONL).
- Resume a leg: dispatch with `resume_run_id=<previous run id>`; the
  workflow downloads that run's artifact and passes its checkpoint.
  Keep `lr` at/below the previous leg's end lr to avoid restart shock;
  the cosine horizon defaults to start_step + steps of the new leg.

Local check without torch: `python3 train_lama.py --self-test`.
