# LaMa-D6 glow probe (Worker D, leg D6 exact-alpha)

Question: can D6 glow pairs fine-tune the LaMa winner past DM10G
(dilation-10 + brightness guard, deployed 2026-12-15)? P0 proved
ghost-glow is coverage-dominant and CTD-D6 was killed; this is the
cheap residual probe on the LaMa side. If it loses, kill fast —
DM10G stays the glow treatment.

## Pre-registration (declared before dispatch)

- Start state: winner exactly (ORIG + alpha1.25 vs ft1000, ckpt
  step4500, B-combo hooks on), s40 parity-gated (25.58 / 24.33).
- Train: D6 exact-alpha pairs (d6-lama-glow-v1.zip from d6-v2;
  manifest holdout token scan = 0). Input = real I masked by train
  mask; target = B plate. Mask variants full/dm10g/partial
  (0.40/0.25/0.35). Loss = base (w_fft=0) + residual-in-mask
  (ink-weighted L1 in dilate(mask,16), w=2.0) + counterfactual
  consistency (partial-mask output pulled to full-mask output,
  w=0.5, p=0.6 on full/dm10g draws). Sampling glow 0.70 /
  screentone 0.12 / flat 0.10 / sfx 0.08. 1500 steps, grad_accum 2,
  lr 2e-5->5e-6, bottleneck+decoder. **2 seeds (probe, declared).**
- Eval (embedded, same workflow): P0 lock glow 40 + screentone 22.
  Control = winner ONNX + DM10G (production Inpainter, same CTD
  mask M1 per case; only weights differ). Metrics on E = M1 ∪ M3
  via oracle-rig arm_metrics. Paired bootstrap 2000x seed 42.
- Gate: G1 glow seed-mean dGhost <= -0.5 and each seed < 0;
  G2 screentone |seed-mean d gv3_residual| <= 0.3;
  G3 no glow case seed-mean dGhost > +5;
  reading rule (P0 OPEN-1, ghost_pct inverts on ch124): KEEP also
  requires glow seed-mean d gv3_residual <= 0. Per-series reported;
  pooled never overrides a per-series contradiction unless gv3 and
  eye evidence agree.
- Eye-check full-res: wudang 001_46/60/93 + best/worst dGhost cases.
- Copies only, no deploy, no ai-cost, no new tag/release/branch.

## Files

- `train_lama_d6.py` — winner build + D6 fine-tune (+ `--self-test`)
- `export_d6.py` — opset-18 ONNX export with B-combo fold parity
- `eval_p0.py` — paired P0 eval + gate + eye sheets
- Workflow: `.github/workflows/lama-d6-glow.yml`
  (matrix train s0/s1 -> export -> eval job; mode=smoke for a
  6-step end-to-end path check)
