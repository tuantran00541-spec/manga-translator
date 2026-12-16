# DM10G deploy — code + gates XONG; e2e chapter DỪNG theo lệnh user

Ngày: 2026-12-15 · Lệnh deploy 19:05 +07 ("Deploy trc đi") · Lệnh dừng chapter 19:06 +07 ("Khoan hẳn chạy chapter") — phần e2e chapter KHÔNG chạy, chờ lệnh tiếp của user.

## Deploy

- **Commit deploy:** `545e0bf15ae7e3cfc99feb7db19c7804ae517886` — `app/inpaint/lama_inpainter.py`: `_lama_fill` model-side dilation radius 10 + brightness guard (cap radius=2 khi collar_med ≥180 và collar−far >80; collar = vành 19px, far = vành 49−33px, đúng rig gate). Rollback: `MANGA_LAMA_DM10G=0` → hành vi cũ (clip 1–4 + rim-guard std≥55).
- **Commit test:** `879cd1c3bd799ca4181f2f41f9fcaa5252616fec` — cập nhật 2 test mã hoá hành vi cũ sang ngữ nghĩa DM10G + thêm ca trap 001_64.
- Push qua GitHub API (main đã drift khỏi worktree; md5 file sau push khớp bản patch `81a9e7d227609fd37214c0e42fa639dc`). Không tag/release/branch mới. Smoke trước push: py_compile OK + guard logic 3/3 ca tổng hợp (001_64-like → r=2; glow-like → r=10; flat-bright → r=10).

## Gates trên head mới (879cd1c)

- **Release gate** `49537444861`: failure ở đúng baseline cũ — python-tests chỉ còn `test_repaint_original_context.py` + `test_theme_picker_contract.py` (cả hai đỏ từ trước DM10G, verify trên head 8552edd7 run 49535806005) + source-sanity ENOENT `app/routers/translation.py` (baseline). Hai test inpaint DM10G làm đỏ ở commit đầu (test_inpaint_realism, test_lama_padding_mask) đã xanh sau commit test.
- **Live UI smoke** `49536446645`: chỉ đỏ `test_layout_palette_is_monochrome` (test palette cũ đã biết).
- ctd-aft-precision-train push run failure như mọi push gần đây (không phải ai-cost).

## Chẩn đoán 2 test đỏ (đã xử lý)

Cả hai test mã hoá hành vi dilation cũ một cách chủ đích: (1) pixel 10px ngoài mask phải không bị mask — DM10G mask đúng pixel đó theo thiết kế; (2) rim trắng/đen phải không dilate — DM10G dilate có giới hạn 10px (write mask vẫn chặn pixel ghi cuối; gate B/W 31 trang không thấy hại). Test được viết lại theo ngữ nghĩa DM10G + ca guard 001_64, không nới lỏng gate chất lượng nào khác.

## OPEN

- **E2E chapter xác nhận (Kunon manga + Villainous manhwa qua app native job): DỪNG theo lệnh user 19:06 +07.** Deploy code đã lên main và gates ở baseline; verdict giữ/rollback cuối cùng chờ e2e khi user ra lệnh chạy chapter.
- seam_out +1,16 (giá band repaint) — theo dõi khi chạy chapter thật; dự phòng DM6+guard chưa đo.
