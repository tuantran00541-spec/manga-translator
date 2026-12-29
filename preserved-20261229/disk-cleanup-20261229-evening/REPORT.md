# Disk cleanup 2026-12-29 tối

User order 2026-12-29 21:23 +07: dọn bớt disk. Chỉ xóa cache tái tạo / bản trùng verify hash / worktree sạch đã push; không xóa dataset/model/report/chapter duy nhất hay dirty.

## Đo trước/sau

- Trước: `/home/hatch` 150G, used 109G, avail 41G (73%).
- Sau: used 116.000.370.688 B, avail 43.943.858.176 B, 73% (df làm tròn GB không đổi; byte-level trước không đo).
- Giải phóng đo bằng `du -sb` trước khi xóa: **854.980.937 B (~815 MiB)** + **5.476 file** trong worktree đã gỡ (giảm áp lực quota file-count).
- Quota: `df -i` không lộ inode (0/0, overlay). Write test nhỏ trong workspace sau dọn: OK. Quota file-count Errno 122 trước đây không đo trực tiếp được từ df.

## Đã xóa

1. Worktree `~/workspace/fix-bugs-wt` — 647.985.521 B, 5.476 file. Verify trước khi gỡ: `git status --porcelain` sạch; HEAD `815f5b7e7` là ancestor của remote `feat-project` `c47927449` (GitHub compare: ahead 3, behind 0); ignored chỉ gồm `.venv` 521M, `__pycache__`, `.pytest_cache`, `models/.ov-cache` 9,6M, `data/` chỉ file `.lock` 0 B, `logs/app.log` 152K. Gỡ bằng `git worktree remove --force` từ `manga-main` (force chỉ vì ignored cache/venv đã verify ở trên).
2. `lama-ov-fix-20261220/models/lama-winner-a125-opset18-renamed.onnx` — 204.913.580 B, md5 `7e43932e79f78a9a3d1347e95b23f533` trùng hệt bản gốc giữ lại `lama-train-20261224/artifacts/winner.onnx` (verify còn nguyên sau xóa).
3. Cache tái tạo: `~/.cache/pip` 1.154.896 B, `~/.cache/hatch-thumbnails` 926.940 B.

## Không xóa (có lý do)

- `~/.cache/ms-playwright` 554M (chromium-1134 + ffmpeg): cache tái tạo được nhưng đang dùng cho UI gate/video; xóa là lần sau phải tải lại. Để user chốt nếu muốn lấy 554M này.
- `manga-main/.venv` 1,7G và `custom.hcmunre-lcms/.venv` 40M: venv đang dùng.
- Worktree dirty/có dữ liệu riêng: `night4b-wt` (slash chip chờ duyệt), `chaos-review-wt`, `clean-wt`, `merge-wt6`, `render-overflow-wt`, `main-fresh-wt`, `kiuyha-label-eval-fix-wt`, `fix-main-gates-wt`, `lama-retrain-wt`, `main-ctd-deploy-wt` (alternate object path hỏng). Không đụng.
- `vm-clean-timing-20261221/wt` 935M tuy sạch nhưng ignored `data/` 643M + `models/` 233M có thể là dữ liệu duy nhất — giữ, cần user chốt.
- Cặp cùng size nhưng md5 khác nhau, giữ cả hai: `manga-main/models/lama-manga-dynamic.onnx` (`577a89df…`) vs `lama-github-train/eval/lama-ft1000.onnx` (`b69f232e…`).
- Dataset zip, chapter zip, model artifact gốc, report: không đụng.

## Obstacles / OPEN

- Muốn giải phóng lớn hơn cần user chốt nhóm: Playwright cache 554M, `vm-clean-timing` wt 935M, zip dataset/chapter cũ (>1GB mỗi file), worktree dirty cũ.
- Quota file-count vẫn là trần thật và không đo được từ df; vòng này giảm 5.476 file.
