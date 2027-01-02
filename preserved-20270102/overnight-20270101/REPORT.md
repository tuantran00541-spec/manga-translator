# Report vòng đêm 2027-01-01 → 2027-01-02

Lệnh user: “Ok chạy tiếp đi vẫn qwen3.8 27b của sovinfra cho nhanh” + “Chạy đến sáng nếu bộ này hết chapter thì mở project manga và tìm 1 bộ mới ra có nhìu chap để chạy” + “Ồ vậy khỏe vô tư rồi đo cache với token các thứ tiếp nha”.
Code local `a14df763`, lane SovInfra `qwen3.8-27b`, không commit/push. Driver dừng 06:47 +07, không khởi chapter mới sau 06:30 +07.

## Kết quả

- Monster's Streamer Star (Project `a3fefda2ac63`): chạy nốt ch14–18, hết bộ 18/18.
  Blockers: ch14 96, ch15 84, ch16 65, ch17 155, ch18 189. Mọi chapter `completed_with_blockers`, chưa chapter nào sạch.
  Ch17 output 158/160, ch18 source lát vụn MangaGoku (Asura tải trực tiếp 403/DNS fake-IP).
- Pick Me Up, Infinite Gacha (Project mới `84404eb8cc51`, 234 chapter WeebCentral, source tải sẵn tới ch45): xong ch1–26.
  Blockers: 66, 83, 49, 52, 48, 41, 53, 39, 55, 27, 24, 43, 44, 45, 38, 21, 37, 51, 41, 35, 47, 45 (chạy lại, bản đầu 96/output 0), 46, 57, 71, 62.
  Mọi chapter `completed_with_blockers`, chưa chapter nào sạch.

## Token/cache/cost (đo per-request, cost unknown vì lane free)

- Monster ch14–18: 206 request, prompt 965.165, cached 14.400 (1,5%), completion 37.599, reasoning 0.
- Pick Me Up ch1–26 (ledger cuối, gồm cả lượt chạy lại/resume): 950 request, prompt 5.079.025, cached 628.224 (12,4%), completion 240.737, reasoning 0, lỗi API 0.
  - Pass1: 562 req, prompt 3.840.764, cached 8.576 (0,2%).
  - Pass2: 328 req, prompt 1.133.587, cached 619.648 (54,7%).
  - Genre classify vẫn 1 req/chapter (26 req, prompt 42.102).

## Lỗi đầy đủ (không tính SFX/credit preserve là lỗi)

- Xuyên suốt: `missing_translation`, `preserve_conflict`, `retained_ink`, `coverage_unchecked` chiếm phần lớn blockers; eye-check contact mẫu thoại chính/UI đúng chỗ, không thấy gộp bubble đôi/mất thoại chính/lệch vị trí rõ.
- Còn sót EN/UI: Monster ch14 p041 “DROOP”, p066 double-text; ch15 banner stream EN; ch16 p035 hộp trống, “FLINCH”. Pick Me Up ch1 label “[CRUDE WOODEN SHIELD]”, ch2 p018 double-text nhẹ, ch5 “FACILITY UPGRADES”.
- VM/runtime restart giết driver+server 5 lần (Monster ch18, Pick Me Up ch13, ch18, ch22, ch25); resume thành công, checkpoint translate bị discard nên Pass2 đọc lại.
- Disk quota đầy 2 lần dù df còn ~41G trống: ch16 lỗi manifest, lần 2 không ghi được state/log. Đã dọn `data/cache/global-seam-tiles` 7,5G, cache 602M, ảnh forensic cũ (report forensic giữ nguyên).
- Pick Me Up ch22 bản đầu done nhưng output 0 trang (`render_stale` 50) làm driver sập ở contact sheet rồi stop series; đã vá gate guard + runner reset todo khi output rỗng, chạy lại xong 45 blockers, output đủ.
- Monster ch17–18 output thiếu trang/render_error với source lát vụn.

## File

- Log tổng: `OVERNIGHT.md` cùng thư mục (timestamp UTC).
- Contact/forensic/report từng chapter: `~/workspace/project-monster-streamer-star-20261231/` và `~/workspace/project-pick-me-up-20270101/`.
- Disk còn 41G trống theo df; quota user vẫn sát trần, cần dọn các thư mục test cũ lớn nếu chạy tiếp.
- Server/driver đã dừng.
