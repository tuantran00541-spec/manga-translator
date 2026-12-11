# Local model files

The Kiuyha and CTD models are committed; `install.bat` / `install.sh` fetch LaMa (and fetch or build `ctd_seg.onnx` only if it is missing):

- `kiuyha-tuned-new5.onnx` — text detector, already in the repository (default; round-5 retrain NEW5, S0 0.334/S4 0.288 on 24-page GT; override with `MANGA_KIUYHA_MODEL`)
- `ctd_seg.onnx` — letter masks, already in the repository (V2: comic-text-detector with the D4 residual branch zeroed, deployed 2026-12-11 with REACH_ROUNDS=0 + V6 scale-adaptive probability; MTA ch2 chapter test: seed +12.8%, grown +4.7%, forwards/box 2.38→1.30 vs stock)
- `lama-manga-dynamic.onnx` — preferred inpaint model
- `lama.onnx` — fixed 512×512 inpaint fallback, needed when the dynamic model is absent

The app checks these files at startup.
