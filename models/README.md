# Local model files

Only the Kiuyha model is committed; `install.bat` / `install.sh` fetch LaMa and build `ctd_seg.onnx`:

- `kiuyha-tuned-1023.onnx` — text detector, already in the repository (default; round-4 retrain NEW4, tune run 46461564699; override with `MANGA_KIUYHA_MODEL`)
- `kiuyha-tuned-transient-1024.onnx` — experimental Kiuyha YOLO text detector trained for transient bubbles (same `[1, 3, 1280, 1280]` -> `[1, 5, 33600]` ONNX contract); select via `MANGA_KIUYHA_MODEL=kiuyha-tuned-transient-1024.onnx`
- `ctd_seg.onnx` — letter masks, built from the released comic-text-detector
- `lama-manga-dynamic.onnx` — preferred inpaint model
- `lama.onnx` — fixed 512×512 inpaint fallback, needed when the dynamic model is absent

The app checks these files at startup.
