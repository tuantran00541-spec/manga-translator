# data-train — data train 4 model (2026-12-11)

Data ảnh lớn nằm ở GitHub Release **data-train-v1**: https://github.com/tuantran00541-spec/manga-translator/releases/tag/data-train-v1
Thư mục này giữ manifest + checksum + mô tả để tái tạo. Chi tiết từng asset trong `manifest.json`.

| Model | Asset | Mẫu | Kích thước |
|---|---|---|---|
| Kiuyha | kiuyha-round7-data.zip | 67 pos + 22 neg | 1,8 MB |
| Kiuyha | kiuyha-single-char-dataset.zip | 949 file | 280,0 MB |
| CTD | ctd-precision-dataset.zip | 2.106 mẫu | 84,5 MB |
| CTD | ctd-deep-data-eval.zip | 2.118 file | 116,9 MB |
| Hayai | hayai-dataset-v1v2.zip | 844 cặp | 300,9 MB |
| LaMa | generator trên main `tools/lama-github-train/` | synth deterministic theo seed | — |

Không chứa keys/secrets. Tải asset, verify md5 theo manifest.json trước khi dùng.
