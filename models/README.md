# Local model files

The Kiuyha and CTD models are committed; `install.bat` / `install.sh` fetch LaMa (and fetch or build `ctd_seg.onnx` only if it is missing):

- `kiuyha-tuned-nextleg.onnx` — text detector, already in the repository (default; override with `MANGA_KIUYHA_MODEL`)
- `kiuyha-tuned-new5.onnx` — text detector, already in the repository (round-5 retrain NEW5, S0 0.334/S4 0.288 on 24-page GT; select with `MANGA_KIUYHA_MODEL`)
- `kiuyha-tuned-dm5s2.onnx` — text detector, already in the repository (select with `MANGA_KIUYHA_MODEL`)
- `kiuyha-manga-yolo26s.onnx` — dedicated manga-format text detector (fetched by the installer; required for `comic_format=manga`, override with `MANGA_MANGA_MODEL`)
- `ctd_seg.onnx` — letter masks, already in the repository (V2: comic-text-detector with the D4 residual branch zeroed, deployed 2026-12-11 with REACH_ROUNDS=0 + V6 scale-adaptive probability; MTA ch2 chapter test: seed +12.8%, grown +4.7%, forwards/box 2.38→1.30 vs stock)
- `lama-winner-a125-opset18.onnx` — preferred inpaint model (winner step4500, alpha 1.25 + B-combo baked into the export, opset18 MatMul; s40 24.33 parity vs torch; fetched from the models-v1 release by the installer; override with `MANGA_LAMA_DYNAMIC_MODEL`)
- `lama-manga-dynamic.onnx` — previous dynamic inpaint model, kept as fallback when the winner file is absent or fails to load (rollback: `MANGA_LAMA_DYNAMIC_MODEL=lama-manga-dynamic.onnx`)
- `lama.onnx` — fixed 512×512 inpaint fallback, needed when no dynamic model is present

The app checks these files at startup.
