# DM10NG B/W deploy gate — verdict: DEPLOY DM10G (DM10NG + brightness guard)

Ngày: 2026-12-15 · Lệnh user 18:30 +07 · Run full `49533075693` (success, analyze success) · Smoke `49531332862`, `49532297018` · Rig: `tools/lama-engram/dm10ng_bw_gate.py` + `analyze_dm10ng_bw.py`, workflow `lama-dm10ng-bw-gate.yml` (commits `a25341c49`, `ce2cd2576`, `46ca7c9de`). Copies only — chưa deploy, chờ lệnh user.

## Verdict một dòng

**DM10G qua cả 4 gate đăng ký trước → đủ điều kiện thay LaMa winner làm mặc định.** DM10NG trần (không guard) NO-DEPLOY vì ca 001_64. Guard chữa 001_64 về mức W0 mà không mất bất kỳ gain glow nào, và chi phí screentone trên manga B/W thật đo được là ~0 ở outside-mask, lattice giữ nguyên bằng mắt full-res.

## Gate (đăng ký trước)

| Gate | Ngưỡng | DM10NG | DM10G |
|---|---|---|---|
| G1 screentone outside-mask MAE | Δ ≤ +0,002 | +0,00000 ✓ | +0,00000 ✓ |
| G2 ghost B/W | thắng W0 | −0,905 ✓ | −0,905 ✓ |
| G3 không ca nổ kiểu 001_64 | 001_64 Δ ≤ +5; B/W max Δ ≤ +10 | 001_64 **+29,96** ✗ | 001_64 **+0,14** ✓; B/W max +0,88 ✓ |
| G4 wall | ≤ 1,2× W0 | ×1,008 ✓ | ×1,012 ✓ |

## Số paired B/W (Kunon ch.31 21 trang + Busybody ch.29 10 trang, cùng box/mask)

| metric (mean) | W0 | DM10NG | DM10G |
|---|---|---|---|
| outside_mae (chuẩn hoá) | 0,0000 | 0,0000 | 0,0000 |
| band_mae | 2,11 | 2,68 | 2,68 |
| band_tone_mae | 12,35 | 16,37 | 16,36 |
| band_grad_ratio | 0,908 | 0,924 | 0,924 |
| ghost_pct | 6,55 | 5,64 | 5,64 |
| fringe_pct | 10,01 | 8,43 | 8,43 |
| seam_out | 5,39 | 6,55 | 6,55 |
| fill_dev | 6,06 | 5,90 | 5,90 |
| model_ms tổng | 97.805 | 98.570 | 98.935 |

Theo series: Kunon ghost 5,11→4,48; Busybody 9,56→8,08. Ghost thắng lớn nhất: busybody/001 −6,88 (panel RATTLE), busybody/003 −4,66, kunon/002 −3,71. Trang tệ nhất: kunon/016 +0,88 — không đáng kể. Guard nổ đúng 1 lần trên B/W (kunon/020), vô hại.

**Đọc band_tone_mae (+4,0):** đây là chi phí repaint thật của band giãn 10px — pixel trong band bị vẽ lại nên MAE so với gốc tăng. Nhưng band_grad_ratio *tăng* (0,908→0,924, gần 1 = năng lượng gradient lattice được giữ) và eye-check full-res xác nhận lattice không bị rửa (mục dưới). MAE tăng vì pha chấm tone vẽ lại lệch pha gốc, không phải vì mất tone — cùng cơ chế phase-tolerant metric ở s40/s80 (pt_mae DM10G thắng W0).

## s40/s80 screentone (forced-model)

| case | W0 mae/pt | DM10G mae/pt | seam W0→DM10G | outside W0→DM10G |
|---|---|---|---|---|
| s40 | 24,41 / 26,03 | **23,77 / 23,92** | 27,76→26,62 | 2,633→2,495 |
| s80 | 28,58 / 30,02 | **27,74 / 29,26** | 30,12→29,61 | 6,919→6,666 |

Dilation thắng cả hai case tone ép-model: mask tight của case tone thiếu fringe, giãn 10px phủ đúng phần thiếu. Ảnh s40-DM10G: lattice trong hole được sinh lại đều, hàng chấm giữa nhạt nhẹ (bệnh canvas đã biết, cùng họ W0).

## Ca 001_64 — cơ chế + guard

**Cơ chế (chẩn đoán từ guard stats, ngược giả thuyết đầu):** hole_lum 145,6; **collar_med 254**; far_med 57. Mask CTD chỉ phủ lõi glyph trắng; vành collar 19px quanh mask chứa phần nét trắng còn lại + halo → collar sáng rực trong khi nền xa là trời đêm tối. Giãn mask 10px đưa thêm ngữ cảnh sáng vào hole, LaMa tái dựng glyph "HAHAHA" đọc được (eye sheet xác nhận: DM10NG chữ đọc rõ, W0 chỉ còn vệt mờ). Đây là khuếch đại qua *ngữ cảnh collar*, không phải hole sáng.

**Guard v2:** cap radius = 2 khi `collar_med ≥ 180` và `collar_med − far_med > 80`. Tách biệt sạch trên dữ liệu đo: 001_64 delta = 197; mọi ca glow delta ≤ 44 (wudang 001_60: collar 10, delta 1; ch124 001_46: delta 24/44). Kết quả: 001_64 ghost 61,88→**32,06** (W0: 31,92), seam 37,4→5,3; glow slices giữ nguyên từng số (wudang 001_60: 18,85 cả hai arm; 001_46: 33,26; 001_93: 21,55). DM10G40 (ngưỡng 50) cho kết quả y hệt DM10G trên mọi slice — ngưỡng 80 đã đủ tách, chọn 80 (bảo thủ hơn).

Lưu ý: 001_64 ở mức W0 vẫn còn vệt trắng mờ (ghost 32) — đó là bệnh mask-coverage phía CTD (mask không phủ hết glyph), ngoài phạm vi LaMa; guard chỉ ngăn dilation làm nó tệ hơn.

## Eye-check (đã mở full-res, không báo số chay)

- **Busybody p.1 panel RATTLE** (crop 808×573): DM10G vs W0 — lưới tone cửa nguyên vẹn, speed lines nguyên, không smudge (khác hẳn bệnh Hayai trên cùng panel). Hai arm gần như không phân biệt được bằng mắt.
- **Kunon p.13** (trang hành động): speed lines + hatch sàn nguyên, bubble sạch, không rửa lattice.
- **Kunon p.3**: bubble sạch, tone tóc/sàn nguyên.
- **001_64 sheet** (orig/W0/DM10NG/DM10G): DM10NG tái dựng "HAHAHA" đọc được; DM10G trở về vệt mờ như W0 — guard đúng cơ chế.
- **s40-DM10G**: lattice sinh lại đều trong hole.

## Điều kiện deploy (khi user ra lệnh)

Thay đổi app tối thiểu trong `Inpainter._lama_fill`: radius model-side = 10 thay cho clip 1–4 hiện tại; rim-guard std≥55 hiện tại thay bằng guard collar/far ở trên (rim-guard cũ chặn đúng các slice glow — đã chứng minh ở Phase 2a). Rollback: env flag tắt dilation (về radius cũ). Sau deploy: chạy lại 1 chapter manga + 1 manhwa thật qua app native job để xác nhận e2e trước khi coi là production.

## Obstacles / OPEN

- Smoke 1 fail 2 gốc: IndentationError của guard code (dedent rig) + asset maska/cleana thiếu cho slice arm-b — fix gộp 1 commit `ce2cd2576`, guard viết lại dạng anchor-relative indent + v2 sau smoke-calibration (`46ca7c9de`).
- stfill regions Kunon: W0 1 → DM10G 2 (một region đổi route sang screentone-fill). Model-side dilation không đọc routing nên đây là hệ quả gián tiếp qua refine; không thấy hại ở số trang đó (ghost kunon vẫn thắng) nhưng ghi nhận để theo dõi sau deploy.
- seam_out mean +1,16 (5,39→6,55): giá thật của band repaint, eye-check không thấy seam lộ ở các crop quyết định; nếu sau deploy mắt user thấy seam, phương án dự phòng là radius 6 + guard (chưa đo — DM6 ở Phase 2a không chữa glow vì rim-guard, nhưng DM6+guard-v2 chưa có số).
- 001_47 mask-miss (CTD mù bright-on-white) vẫn nguyên ở mọi arm — bệnh CTD, thuộc mỏ H4/D6, không chặn deploy LaMa.
- B/W gate dùng detector nextleg + CTD production V2 tái tạo box/mask (không dùng box của job showcase gốc vì chapter data processed đã bị dọn) — paired vẫn hợp lệ vì 3 arm dùng chung box/mask.

## Files

- Số paired: `full/lama-dm10ng-bw-analysis/dm10ng_bw_report.md` + `dm10ng_bw_analysis.json`
- Eye sheets: `full/lama-dm10ng-bw-analysis/eye/` (9 sheet) + crop full-res `full/crop_*.jpg`
- CSV gốc: `full/lama-dm10ng-bw-shard-*/**/bw_gate.csv`, `full/lama-dm10ng-tone-glow/{tone,glow64}/`
- Guard stats: `full/lama-dm10ng-tone-glow/glow64/guard_stats.json`
- Runs: smoke 49530737290 (fail-fix), 49531332862, 49532297018; full 49533075693
