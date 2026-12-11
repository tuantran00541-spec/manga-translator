# LaMa data
Data synthetic sinh deterministic theo (seed, step) — không commit ảnh sinh ra.
- Generator + rig: `tools/lama-github-train/train_lama.py` trên main (commit 375a8bb7, fix FFT gate ae04022c).
- Leg ft1000: run 48758271239, 1.000 step, seed 0, lr 3e-5 cosine→1e-5, w_fft 0,08 FFT-mag sum-ratio hole-only, target model.17.conv2 + blocks 20–22.
- Synth: screentone dot lattice period 4–8px (over-represent 3/6), gradient, busy, flat; mask text-lines/SFX strokes/box, hole 0,02–0,60.
- Kết quả: screentone raw 35,71→31,11; lai ngoại suy α=1,25 → 26,76.
Xem config.json.
