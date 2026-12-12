# Hayai bulk train — leg mới (resume ft2)

Fine-tune Hayai Inpaint Nano trên dataset bulk (cặp Agnes-clean), chạy trên
GitHub runner CPU qua workflow `hayai-bulk-train.yml`. Không deploy app;
output là checkpoint `.pt` + eval CSV trong artifact của run.

## Recipe (mặc định của leg này)

| Mục | Giá trị |
|---|---|
| Init/resume | `ft2_step4000.pt` (md5 `a27f8f42e6e93bbb708c0d191d16006f`) |
| LR | 3e-5 → 1e-5 cosine (AdamW, wd 0) |
| Steps / batch / crop | 2000 / 1 / 512 |
| Save | mỗi 500 step → `ckpt_step500/1000/1500/2000.pt` (+ `last.pt`) |
| EMA | 0.995 (checkpoint chứa `gen` + `ema_gen`; eval dùng `ema_gen`) |
| Loss | hole/valid L1 + Haar wavelet L1 + Scharr edge L1, **`w_fft=0`** |
| Threads | 2 (4 thread thrash trên workload này) |

FFT-mag bị cấm ở leg này (đã xác nhận là thủ phạm residual screentone;
ft2 gốc cũng train không FFT — `ft2_config.json` không có `w_fft`).
Term FFT vẫn được tính và log (`fft_l1`) để so sánh, nhưng trọng số 0.

## Dataset

Workflow tải asset `hayai-bulk-train-v1.zip` từ Release `data-train-v1`
của repo này. Zip chứa `dataset/train`, `dataset/val` + manifest.
Mỗi mẫu là triplet:

- `<id>_gt.png` — ground truth sạch (dùng để train)
- `<id>_mask.png` — hole mask (255 = vùng cần inpaint)
- `<id>_input.png` — input đã khoét sẵn (loader bỏ qua; model tự mask GT)

`train.py --data` trỏ vào thư mục train; loader pair (`_gt`, `_mask`)
theo đúng `<id>` (hỗ trợ suffix `_mask_tight`/`_mask_d3`), fallback về
pairing kiểu cũ của rig ft1/ft2 khi không có file `_gt`.

## Files

- `train.py` — training loop (copy từ rig `hayai-finetune-trial`, chỉnh
  loader triplet + default recipe ở trên)
- `model.py` — HayaiInpaintNano (nguyên bản rig cũ)
- `eval.py` — eval 8 case chuẩn (flat/gradient/screentone/busy/photo,
  s40 + s80) với metric phase-tolerant (`pt_mae`, `fft_mag_rel_l1`);
  `gt_metrics` vendor nguyên văn từ baseline, case PNG vendor ở
  `eval_cases/` để chạy được trên runner trống
- `ft2_step4000.pt` — checkpoint resume + baseline eval

## Chạy

Dispatch (coordinator chạy sau khi zip dataset đã lên Release):

```bash
gh workflow run hayai-bulk-train.yml --repo tuantran00541-spec/manga-translator \
  -f steps=2000 -f lr=3e-5 -f lr_min=1e-5 -f w_fft=0 -f save_every=500
```

Workflow tự: tải + verify dataset (in số triplet train/val) → smoke
resume 3 step synthetic → eval baseline ft2 → train → eval từng
checkpoint → upload artifact `hayai-bulk-train-<run_id>`
(checkpoints + `eval/*.csv` + `runs/train.log`).

Smoke local:

```bash
python train.py --synthetic 8 --steps 3 --batch 1 --crop 256 \
  --resume ft2_step4000.pt --threads 2 --save-every 3 --out /tmp/smoke
python eval.py --weights ft2_step4000.pt --out /tmp/eval_ft2.csv --threads 2
```
