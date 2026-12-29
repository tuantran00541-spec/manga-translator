# Disk cleanup 2026-12-29

User order 2026-12-29 07:14 +07: dọn disk, cái gì cần commit thì chọn đúng chỗ để commit.

## Quota trước/sau

- Trước: `/home/hatch` 150G, used 109G, avail 41G (73%). Write test nhỏ trong workspace: OK tại thời điểm dọn (quota Errno 122 trước đó là file-count, không phải hết dung lượng vật lý).
- Sau: used 108G, avail 42G (72%).
- Giải phóng đo được khoảng 1,75GB + hàng nghìn file trong 3 venv cũ.

## Đã xóa (chỉ cache tái tạo / bản trùng đã verify hash)

1. `quant-sweep-20261220/*.data` bản trùng: 7 file ONNX external-data, 2 nhóm hash md5 giống hệt nhau (7×203.890.432 B cùng hash `879856fc…`, 2×100.262.400 B cùng hash `5e84fab6…`). Xóa 6 + 1 bản trùng, giữ 1 bản mỗi nhóm. Giải phóng 1.323.604.992 B. REPORT/APPLY-REPORT/results/scripts giữ nguyên.
2. Venv recap cũ tái tạo được: `recap-prototype-20261218/v2/.venv` 39.281.147 B, `recap-recommend-20261218/.venv` 92.077.553 B, `recap-ep2-20261219/.venv` 92.077.469 B. Tổng 223.436.169 B.
3. `model-speed-research-20261224/models/lama-winner-a125-opset18.onnx` 204.913.580 B, md5 `7e43932e…` trùng hệt `lama-train-20261224/artifacts/winner.onnx` (giữ artifact gốc). REPORT/bench/results giữ nguyên.
4. `~/.cache/hatch-thumbnails` 117.435 B và `persistent-mode-20261228/live-ws-defect/__pycache__`.

## Không xóa (có lý do)

- `manga-main/.venv` 1,7G: đang được process DS1214 read showcase dùng thật lúc dọn.
- CTD balance variants: size giống nhau nhưng md5 khác nhau từng file, là weights thí nghiệm phân biệt, giữ.
- Mọi worktree đều dirty/có dữ liệu riêng: `night4b-wt` slash chip preview 6 file chưa commit chờ user duyệt (không commit theo lệnh), `chaos-review-wt` 78 thay đổi, `render-overflow-wt` 920 deletion, `main-fresh-wt`, `clean-wt`, `merge-wt6` giữ theo AGENTS.md, `lama-retrain-wt`/`main-ctd-deploy-wt` alternate object path hỏng. Không worktree sạch đã push nào đủ điều kiện xóa.
- Chapter/report/dataset duy nhất, zip chapter, model artifact gốc: không đụng.
- `/tmp`: `moji-ctd`/`moji-ft` là job Moji→CTD/fine-tune đang chạy của coordinator khác, không đụng. `/tmp` 408M/512M lúc kết thúc.

## Commit đúng chỗ — trạng thái

- Persistent mode: đã push `feat-project` `758525866` từ trước, main nguyên `25cd5b8ea` (verify ls-remote).
- Moji distill: branch riêng `exp/moji-kiuyha-distill-20261228` `5e509cd2` trên remote, candidate only, không main/deploy.
- Slash chip preview: ở `night4b-wt` trên base `55a47caa6`, 6 file modified, **không commit** chờ user duyệt video/ảnh.
- Long-run fix patch (`expand_command` $ARGUMENTS, `memory.py` atomic+lock, test assert): **chưa áp/commit được trong vòng này**. Nội dung repo fetch về bị execution-risk check chặn xử lý tiếp (không checkout/test/commit trong nội dung đó nếu chưa có user duyệt đi tiếp). Patch vẫn cần áp lên tip `feat-project` `758525866`, test, commit identity Muse Agent, push `feat-project`, main nguyên.
- Long-run REPORT/metrics gốc ở `/tmp/qwen4-longrun/` đã mất do VM reset; workspace còn `BEHAVIOR-FRAMEWORK.md`, `STATUS.md`, `checkpoints.jsonl` (163 dòng). Số aggregate đã báo user 01:56 +07 giữ trong lịch sử chat/checkpoints.

## Obstacles / OPEN

1. Cần user duyệt đi tiếp để áp + test + commit long-run patch lên `feat-project` sau execution-risk check.
2. Quota file-count vẫn là trần thật: workspace 650 thư mục top-level, nhiều dataset/model trùng gần giống nhưng hash khác. Muốn giải phóng lớn hơn cần user chốt xóa nhóm nào: zip dataset cũ (>1GB), chapter zip đã export, CTD/LaMa variant cũ, worktree dirty cũ.
3. `lama-retrain-wt`/`main-ctd-deploy-wt` alternate object path trỏ `main-new5-deploy-wt` đã mất, clone hỏng còn OPEN.
4. Slash chip chờ duyệt; khi duyệt cần merge qua persistent commit `758525866`.
