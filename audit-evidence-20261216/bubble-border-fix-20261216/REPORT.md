# Bubble border fix + full defect sweep — báo cáo 2026-12-16

Lệnh user: 07:11 (chẩn đoán + fix viền bubble Star ch.27), 07:20 (áp dụng mọi chapter đã dịch xong, xuất lại PDF), 07:21 (dò toàn diện mọi lỗi còn lại). Đối chiếu vòng 2 của DeepSeek 1214 lúc 08:14, ADDENDUM nhận 10:23.

## 1. Kết quả headline

- **Fix viền bubble: PASS gate** (manhwa + manga). Commit `3d2193c1a` trên main hiện tại `3f5e7c2e7`, 6 files, +303/−11, tests 39/39 pass. **Chưa push** — chờ duyệt deploy (báo cáo này là bước báo trước khi push theo brief).
- **4 chapter đã sửa + xuất PDF v2:** Star ch.27 (74 trang), Aoashi ch.404 (19), Max Level Returner ch.117 (57), Moonlight Act ch.50 (17). Mất thoại 0 ở cả 4; ghost EN/JP đọc được trong bubble: 0 sau sửa (trừ residue vụn không đọc thành chữ, ghi OPEN nhỏ).
- **Villainous ch.6 + Kunon ch.31: OPEN** — dữ liệu processed đã mất khỏi đĩa (chỉ còn ảnh gốc + PDF cũ), sửa cần chạy lại toàn bộ (detect + dịch), cần quyết định của user.
- **1214 vòng 2:** 8 NEW-DEFECT — 7/7 Star đã nằm trong danh sách reprocess của đội và đã qua gate mở rộng (surv/sector 1.0 trên clean thật + eye-check); 1 Aoashi (`DEMIAN CANT!!`) là tên riêng, giữ đúng policy. Đính chính nhãn slice42→41 đúng. Claim "Kamaboko-chan là false-positive" của 1214 **sai** — ảnh gốc ghi かよちゃん (Kayo-chan), OCR của app đọc sai thành かまぼこちゃん.

## 2. Chẩn đoán cơ chế (đo trên Star ch.27, chapter_id `096c90b2`)

Audit số học 69 bubble có bubble_mask (gốc ↔ mask ↔ clean ↔ render):

**Cơ chế A — đường tự động (mask CTD tràn viền):** mọi defect tự động đều có mask CTD chạm mực viền (mindist = 0.0). Survival viền: slice 67 = 0.412, 24 = 0.523, 34 = 0.600, 68 = 0.610, 42 = 0.755, 17 = 0.780/0.794, 35 = 0.824, 15 = 0.923. Bubble có mindist ≥ 30px: survival 1.0. Viền dày/gai sống sót; viền mỏng + chữ sát viền bị ăn.

**Cơ chế B — manual re-clean:** file `manual_lama_mask_*.png` vẽ tay phủ cả bubble kể cả viền. Slice 3: mask = hình chữ nhật đầy (fill_ratio 1.000), auto_clean giữ viền nhưng manual clean đổi 12951/14324 px tối. 15 trang manual (0-based): 2,7,9,22,36,47,49,51,52,53,54,60,68,70,71. Survival tệ nhất: trang 49 = 0.066, trang 2 = 0.206, trang 51 = 0.545.

**Nguyên nhân gốc A (đã verify trong code):** profile manhwa đặt `clamp_compact_bubble_masks=False` (`app/pipelines/manhwa.py:40`; manga = True). Rim guard trong `app/detector/mask_builder.py` kẹp mask vào interior đã erode nhưng gate `inside_share>=0.72 and core_share>=0.85` **loại đúng các ca tệ nhất** (slice 24 inside_share 0.669; slice 68 inside_share 0.672 + core_share 0.823). Interior của bubble_mask tự nó sạch (interior ∩ mực viền = 0); erode 3x3 (1px) đủ. Chuỗi dilation: build_mask adaptive 7/9px + DM10G radius 10.

**Nguyên nhân gốc B:** `_write_page_cleanup` trong `app/page_processing.py` áp mọi `manual_mask_*.png`/`manual_lama_mask_*.png` qua `inpaint_mask(..., force_lama)` không bảo vệ viền. **B2:** `inpaint_mask` dilate từng component (kernel 9–15, radius 4–7px) + feather 3px — dilation phủ lại dải viền đã clip, nên fix clip-only thất bại ở ca tệ nhất (trang 2: 0.206 → 0.187).

**Lỗi wiring production (phát hiện khi áp dụng):**
- `app/pipeline.py`: `_process_one` bỏ qua `pipeline_profile` cho manhwa → `inpaint_opts={}` → rim guard tắt âm thầm trong production.
- `app/page_processing.py`: `_process_page` mặc định `pipeline_profile=None` → nay mặc định `MANHWA_PROFILE`.
- Leftover pass gọi `inpainter.inpaint(clean_image, leftovers, ...)` không truyền `**inpaint_opts` — đây là đường ăn viền Star trang 20/33/67 sau khi main pass đã sửa.
- `app/inpaint/lama_inpainter.py:733`: neighbor `hole = build_mask(...)` không truyền `clamp_compact_bubbles`.

## 3. Fix (commit `3d2193c1a`, một commit gộp)

6 files: `app/detector/mask_builder.py`, `app/inpaint/lama_inpainter.py`, `app/page_processing.py`, `app/pipeline.py`, `app/pipelines/manhwa.py`, `tests/test_manga_pipeline.py`.

1. **Rim guard threshold:** clamp áp dụng khi lõi chữ nằm chủ yếu trong interior gốc (`core_share>=0.5`); không có chữ thì `inside_share>=0.5`. Bỏ gate `inside_share>=0.72` gây đảo ngược.
2. **`bubble_border_band`:** vòng contour của interior đã verify (dilate−erode 9x9 ellipse) lọc theo mực tương phản với median interior (±60), dilate 9x9 (+4px phủ fringe anti-alias + feather bleed).
3. **Spike extension + `_ring_only_ink`:** component mực chạm vòng trong interior dilate 41x41 được thêm vào vùng bảo vệ, nhưng chỉ giữ mực trong dải biên (dilate ngoài 11x11, erode trong 7x7) — giữ mực outline gai, loại nét chữ sâu bên trong (ghost line bottoms vẫn sơn được).
4. **`bubble_border_protect_mask`:** hợp các band + miễn trừ lõi chữ (chữ ∩ interior gốc vẫn sơn được) + guard cho box rect qua `_border_ink_components` (component mực dạng vòng gần box rect: area≥80, w/h≥40, fill≤0.4, chạm ≥3 cạnh bbox, overlap chữ ≤25%).
5. **`protect_bubble_borders`:** rào chắn cuối ở cuối `build_mask` (sau precise merge), gate bởi `bubble_rim_guard_enabled(clamp_compact_bubbles)`; rollback env `MANGA_HARNESS_BUBBLE_RIM_GUARD=0`.
6. **Profile manhwa:** `clamp_compact_bubble_masks=True`.
7. **Manual clip:** `_write_page_cleanup` dựng protect mask (bands + ring components trong vùng manual mask), clip manual mask, truyền `protect_mask` vào `inpaint_mask`, trừ sau dilation component.
8. **Wiring fixes** như mục 2.

Sự cố worktree 09:20 +07: `main-fresh-wt` bị reset về FETCH_HEAD (main mới có commit D6), commit fix `787c873d7` bị orphan (còn trong reflog). Đã cherry-pick lên `3f5e7c2e7` → `9d818db56` → tinh chỉnh ring-only → `3d2193c1a`. Bài học đã áp dụng: verify `git log` HEAD + `grep -c bubble_border` (=6) trước khi tin code server; restart server sau mọi lần HEAD di chuyển.

## 4. Gate

- **Gate 1 (auto, Star defect slices 10,15,17,24,32,34,35,36,50,52,54,67,68,69 + control 5,9,13,37,70):** survival → **1.0 mọi lát**, worst sector → **1.0**. Ghost residual tăng ở vài box (32: 0.003→0.163; 67: 0→0.159; 34: 0.01→0.067) — eye-check full-res: slice 67 viền gai khôi phục đầy đủ, interior trắng, không ghost đọc được (metric đếm px chữ chồng gai viền); slice 32 SFX Hàn giữ nguyên cả gốc/cũ/mới (policy SFX); slice 34 viền trên bubble dưới khôi phục.
- **Gate 4 (manual, trang 2,7,9,22,36,47,49,51,52,53,54,60,68,70,71):** survival → **1.0 tất cả** (trang 2: 0.206→1.0, 49: 0.066→1.0, 51: 0.545→1.0, 68: 0.528→1.0), sector → 1.0. Ghost trang 51: 0.046→0.080 — eye-pass (interior trắng tinh, đuôi bubble giữ nguyên).
- **Manga control (Aoashi 18/16, Moonlight 3/5):** Aoashi18 viền 0.0→1.0; Moonlight3 0.688→0.898, sector 0.273→1.0; **screentone MAE ngoài box: mới 0.0 mọi nơi** (cũ 0.294/0.196 do art wash). Không hại screentone.
- **Gate mở rộng theo ADDENDUM (đo trên clean thật, file `gate/gate_extended.json`):** trang 66,67,41,23,20,31,14,28,32,34,51,24,35,69 — **mọi box bubble surv = 1.0, sector = 1.0**. Ghost residual trên clean thật: p66 0.311, p67 0.159, p41 0.189, p23 0.132, p32 0.163, p34 0.067, p51 0.080 — crop clean full-res p66/p41 cho thấy interior trắng tinh, 0 nét chữ còn lại: metric đếm mực outline gai được bảo vệ (letters mask gộp outline), không phải ghost thật. Eye-check render từng lát: sạch.
- **Audit cuối trên clean thật:** Star: mọi trang surv/sector 1.0 (chỉ liệt kê trang manual theo thiết kế). MaxLevel: chỉ trang 12 (manual, 1.0). Aoashi: 5 trang marginal còn lại (1: 0.987/1.0; 4: 0.932/1.0; 12: 0.967/0.955; 13: 0.935/0.156; 15: 0.988/0.946) — eye-check trang 13 bubble nguyên vẹn thị giác (metric từ bubble screentone mờ), chấp nhận. Moonlight: metric thấp ở vài trang (0: 0.422; 6: 0.2; 3: 0.693; 11: 0.864; 12: 0.653) — eye-check từng trang cho thấy metric misfire trên hộp đen đen/trắng và vùng title (band mực tính cả fill hộp đen + glyph title); render thị giác sạch.

**Kết luận gate: PASS** (manhwa + manga), gồm cả gate mở rộng của 1214.

## 5. Áp dụng từng chapter

PDF mới tại `~/workspace/bubble-border-fix-20261216/pdfs/`. Contact sheet tại `~/workspace/bubble-border-fix-20261216/contact-sheets/`. Scan gốc từng chapter tại `scans/`. Ảnh eye-check tại `eye/` và `eye/addendum/`.

### 5.1 Star of a Supreme Ruler ch.27 (`096c90b2`, 74 lát) → `star-supreme-ruler-ch27-v2.pdf`

Reprocess 33 lát (gồm mọi lát defect + nghi ngờ cùng cơ chế). Audit cuối: mọi lát surv/sector 1.0.

| Lát (0-based) | Defect | Trạng thái |
|---|---|---|
| 2, 49, 67, 68 | Mất hẳn bubble (manual/auto) | Đã sửa — viền khôi phục 1.0, eye-pass |
| 10, 15, 16, 23, 24, 32, 33, 34, 35, 51, 69 | Viền bị ăn (nhiều mức) | Đã sửa — 1.0 |
| 14, 20, 28, 31, 41, 66 | Viền bị ăn (1214 bổ sung; đội đã có trong reprocess) | Đã sửa — gate mở rộng 1.0 + eye-pass |
| 0 | Credits EN chưa dịch | Đã dịch + render VI (banner đỏ CHAPTER mất trong clean, "CHƯƠNG 27" chữ thường — chấp nhận) |
| 36 | "HAHAHAHA~!" EN còn | Đã sửa → "Ha ha ha~!" |
| 41 (1214 đính chính từ 42) | Trùng/chia sai HAHAHAHA | Đã sửa — trên: "Công tử sẽ không bao giờ ngã thêm lần nào nữa đâu!", dưới: "Ha ha ha~!" |
| 51, 53 | Chữ tràn đáy / chạm viền | Đã sửa (region inset) |
| 14 | Chữ tràn ngang bubble (phát hiện khi eye-check đối chiếu) | Đã sửa (region inset) |
| 34 | Chữ chạm gai viền | Đã sửa (region inset) |
| 73 | Quảng cáo tuyển dụng Asura EN | Đã dịch VI |
| 19, 70 | SFX "Clang..." | Giữ SFX Hàn theo policy thing-sound |
| Nhiều lát | Watermark ASURASCANS.COM | OPEN — policy, không xử lý hàng loạt |
| Toàn chương | Font Đ gạch ngang dài | OPEN — lựa chọn font của chapter |

Mất thoại 0; ghost EN trong bubble 0.

### 5.2 Aoashi ch.404 (`dbb55310`, 19 trang) → `aoashi-ch404-v2.pdf`

| Trang (S = idx+1) | Defect | Trạng thái |
|---|---|---|
| S17 (16) | Ghost EN "IN ON THE GOAL!" đọc được nửa dòng | Đã sửa — mở box + thu preserve region, ghost hết (eye-verified) |
| S18 (17) | Scoreboard bị phá (hộp đen vỡ, "E" sót, ESP trùng) | Đã sửa — khôi phục scoreboard gốc |
| S19 (18) | Mất viền phải bubble + art wash; chữ ~3× tràn; hộp đen lệch; SFX "!!" bị xóa; ghost banner | Đã sửa toàn bộ (reprocess + region + preserve SFX + repaint ghost) |
| S15 (14) | Crest bị xóa thay "SERION 1"; TV score bug + logo ALKASS bị xóa; "LIVE→TRỰC TIẾP" sai vị trí; ticker dọc ngoài màn hình | Đã sửa — khôi phục crest/logo/LIVE badge gốc; ticker ngang ở đáy panel. LIVE badge giữ EN diegetic (OPEN nhỏ) |
| S10 (9) | Banner "ERNATIONAL CUP" mất chữ E; biển quảng cáo phẳng + ghost | Đã sửa — khôi phục biển gốc |
| S3 (2) | "CHẠY ĐI!" nhỏ lệch tâm | Đã sửa. 2 object CHẠY ĐI! = 2 bubble "GO!" gốc — không phải trùng (1214 A2 false-positive) |
| S3 (2) | "DEMIAN CANT!!" còn EN (1214 A1) | Tên riêng nhân vật — giữ Latin đúng policy, không phải defect |
| S2 (1) | Chữ EN dọc lề "IN ORDER TO WIN..." (1214 A3) | Đã sửa — dịch 1214-free qua relay ("ĐỂ CHIẾN THẮNG, HỌ PHẢI CHẶN DEMIAN TẠI ĐÂY, NHƯNG...?!"), repaint strip, render dọc |
| S5 (4) | Gạch nối thừa "AKU-TSU" | Đã sửa → "Anh Akutsu..." |
| S6 (5) | Chữ căn phải chạm viền | Đã sửa (region) |
| S13 (12) | Thừa dấu chấm "AKUTSU......!!" | Đã sửa |
| S1 (0) | Credits scanlator EN giữ nguyên (7 preserve region) | OPEN — quyết định policy của user |
| 10 lát | SFX JP giữ nguyên | Policy, giữ (trừ "!!" bị xóa đã khôi phục) |

Mất thoại 0. Audit marginal còn 5 trang (mục 4) — eye-accepted.

### 5.3 Max Level Returner ch.117 (`8fcd491f`, 57 lát) → `max-level-returner-ch117-v2.pdf`

| Lát (1-based) | Defect | Trạng thái |
|---|---|---|
| 17, 28, 33, 50 | Viền bị ăn (surv 0.445–0.838) | Đã sửa — audit cuối 1.0 |
| 1 | 4 box link credits bị xóa trắng | Đã sửa — khôi phục link gốc |
| 5 | Logo title bị chồng chữ phẳng | Đã sửa — khôi phục logo kim loại |
| 13 | Vệt glow nâu quanh chữ skill | Đã sửa (repaint lama) |
| 22 | Chữ "A...!" bịa trong glyph SFX ㅇ + lỗ clean | Đã sửa — khôi phục glyph |
| 43 | Blob trắng "BỐP!" đè glyph SFX | Đã sửa — khôi phục glyph |
| 53 | Trùng text double-bubble | Đã sửa — dưới giữ "chính là lòng thương xót và sự trắc ẩn." |
| 56 | Logo cuối bị xóa nửa | Đã sửa — khôi phục logo |
| 4 | Vệt trắng chạm glyph SFX | Đã sửa |
| 57 | Card tuyển dụng Asura EN | Đã dịch VI |

Mất thoại 0; ghost đọc được 0. SFX Hàn giữ theo policy.

### 5.4 Moonlight Act ch.50 (`bc5e1fb1`, 17 trang) → `moonlight-act-ch50-v2.pdf`

Scan gốc: 40 defect (Nặng 11, Trung 15, Nhẹ 14), không trang nào sạch hoàn toàn. Đã xử lý toàn bộ nhóm sửa được trên dữ liệu sẵn có; dịch bổ sung qua relay 1214-free (2.346 + 275 tokens, $0).

| Trang (idx) | Defect chính | Trạng thái |
|---|---|---|
| 0 | Title nửa-clean JP+EN sót; "ĐIỀU 12DES-TROY!" đè art | Đã sửa — title "ĐIỀU 12⑥ KAYO-CHAN" + "PHÁ HỦY!" |
| 1 | Title smudge phá art; "KAMABOKO-CHAN" sai dịch; ⑥ lặp | Đã sửa — khôi phục art, title VI "ĐIỀU 12⑥ KAYO-CHAN". Ảnh gốc ghi かよちゃん: OCR app đọc sai かまぼこちゃん là root cause |
| 2 | "…ĐỢI…" nhỏ trong bubble lớn | Đã sửa (region + fontSize) |
| 3 | "FOR 50 YEARS." EN đọc được dưới VI; bubble phải chữ nhỏ; hộp đen ghost JP + mép răng cưa; viền phải "AVENGE…!?" bị ăn | Đã sửa — dịch thêm "suốt 50 năm", repaint ghost (còn vụn chữ ở mép trái dưới, không đọc thành chữ — OPEN nhỏ), hộp đen phẳng |
| 4 | 2 hộp đen gradient xám + ghost は | Đã sửa — repaint phẳng đen |
| 5 | "AHAHAAA…" nhỏ | Đã sửa (region) |
| 6 | Hộp đen vệt xám + blob, cong khung cửa; note scanlator EN; cột JP dọc đọc được | Đã sửa — repaint phẳng, note → "*KAYO, ĐỪNG ĐƯA TÓC VÀO MIỆNG NỮA", cột JP xóa (glyph-mask repaint sau khi gỡ preserve region che) |
| 7 | Cột JP hai bên narration đọc được; "*CLOSES*" EN | Đã sửa — repaint cột JP, caption → "*ĐÓNG CỬA*" |
| 8 | Biển "Nhà vệ sinh" tràn đè icon; caption nhỏ | Đã sửa (region) |
| 9 | Bubble giữa tràn hai bên; "AH?" EN chưa dịch; hộp đen xám/ghost | Đã sửa — "HẢ?" vào đúng bubble (bubble interior xám nhẹ, chữ đọc rõ — OPEN cosmetic nhỏ) |
| 10 | Hộp đen xám sáng chữ trắng khó đọc; bubble phải tràn đè mặt, mất viền phải; ghost mép hộp | Đã sửa — repaint phẳng + region |
| 11 | "KAYOOOOOO!!" + "CUỐN SÁCH!" nhỏ | Đã sửa (region + fontSize) |
| 12 | Chữ đè speed lines, nét cắt chữ "SÁCH" | Đã sửa (halo stroke trắng) |
| 13 | "BUT," EN còn nguyên (detector miss); bubble dưới-trái mất viền đáy + tràn; "KHÔNGGG," nhỏ | Đã sửa — thêm box + "NHƯNG," |
| 14 | SFX かよちゃん bị xóa trắng; 2 hộp đen EN 100% + ghost JP; "KHỐN NẠN" ×3 lệch cỡ/vị trí + ちくしょう xóa dở | Đã sửa — khôi phục SFX JP (policy), hộp đen → "QUA CỬA SỔ." / "TA ĐÃ THẤY CHÚNG,", ちくしょう clean + "KHỐN NẠN!" ×3 đúng vị trí glyph |
| 15 | 2 hộp đen blob gradient xóa art (trăng/tóc), mất hình box, chữ tràn, glyph ろ。 sót | Đã sửa — khôi phục art, box chặt + nền đen chữ trắng, repaint glyph |
| 16 | "KAYO-CHAN…" nhỏ bị cắt mép; "I'M SORRY…" residue "…" | Đã sửa (region + repaint) |
| Toàn chương | Font Đ gạch ngang như nét kẻ ở cỡ nhỏ | OPEN — lựa chọn font |

Bài học kỹ thuật ghi nhận: text object mà source box đã bị remove sẽ bị renderer bỏ qua lặng lẽ (guard `placement_unverified` trong `render_text_objects`) — object tạo mới (manual, không source ref) render bình thường. Đã áp dụng cho title trang 1 + hộp đen trang 15.

### 5.5 Villainous Empress ch.6 + Kunon ch.31 — OPEN

Dữ liệu processed (manifest/mask/clean) của cả hai chapter không còn trên đĩa (chapter id `ae9c1937` / `936df8a9` không tìm thấy trong workspace, đã tìm sâu 6 cấp). Chỉ còn ảnh gốc + PDF cũ tại `~/workspace/showcase-20261214/` và `~/workspace/showcase-manga-20261214/`. Defect đã biết từ showcase: Villainous slice 17/33 ăn viền, slice 43 mất cụm thoại, slice 31 residue; Kunon p.10 overset, p.17 mask chữ. Sửa cần chạy lại toàn bộ chapter (detect + dịch + clean + render) — cần quyết định của user, không tự chạy.

## 6. Đối chiếu 1214 vòng 2 (ADDENDUM 10:23 +07)

1214 không xem được pixel (Read chỉ trả metadata) — mọi kết luận của nó là artifact-based. Đội đã eye-check full-res từng mục:

| Mục 1214 | Verdict đội (pixel) | Trạng thái sửa |
|---|---|---|
| S1 Star slice66 "Chú ơi!" mất ~59% mực viền (surv.412) | **Confirmed** — đội scan sót lát này trong danh sách defect, nhưng 66 đã có trong reprocess list | Đã sửa — gate mở rộng surv/sector 1.0, clean crop trắng tinh, eye-pass |
| S2 Star slice41 viền.755 + là nơi thật của lỗi chia HAHAHAHA (không phải 42) | **Confirmed** — nhãn 42→41 đúng (key42 rỗng) | Đã sửa cả viền lẫn chia text |
| S3 Star slice23 nâng Nhẹ→Trung-Nặng (.523) | **Confirmed** mức độ | Đã sửa — 1.0, eye-pass |
| S4–S7 Star slice20/31/14/28 viền.869/.913/.923/.956 | **Confirmed** (đội scan sót trong bảng, đều có trong reprocess) | Đã sửa — 1.0, eye-pass. Slice14 phát hiện thêm overset khi eye-check, đã sửa |
| Slice67 thiếu trong gate3 + ghost risk.159 | **Confirmed** thiếu phủ gate3 | Gate mở rộng phủ 67: surv/sector 1.0; ghost 0.159 là metric artifact (letters mask gộp outline gai), clean crop trắng tinh |
| Ghost_new tăng sau fix (51:.080; 32:.163; 34:.067) | **Confirmed số đo, false-alarm thị giác** — đo trên clean thật + eye-check: không ghost đọc được | Không cần sửa thêm |
| Slice24/35/69 mâu thuẫn audit | **Resolved** — lệch nhãn 1-based của audit.json; render hiện tại cả ba lát sạch, 1.0 | — |
| Slice68 trích "CHÚ ƠI!" sai lát | **Confirmed** — "Chú ơi!" ở slice66 | Đã sửa ở 66; 68 giữ 3 bubble.528/.981/.998 → 1.0 |
| A1 Aoashi S3 "DEMIAN CANT!!" EN | **False-positive** — tên riêng nhân vật, crowd shout tên | Giữ Latin đúng policy |
| A2 Aoashi S3 hai object "CHẠY ĐI!" nghi trùng | **False-positive** — gốc có 2 bubble "GO!" | Giữ cả hai |
| A3 Aoashi S2 English lề dọc | **Confirmed** | Đã sửa (dịch relay + repaint + render dọc) |
| Moonlight #3 "Kamaboko-chan mistranslation là false-positive" | **1214 sai** — ảnh gốc ghi かよちゃん (đã soi pixel 2 trang title); OCR app đọc sai かまぼこちゃん | Đội đúng: đã sửa thành KAYO-CHAN; root cause = OCR upstream |
| MLR: 0 NEW-DEFECT; OPEN L16 HIYAT/HẤY-A | Đồng ý — phiên âm tiếng hét, giữ nguyên | — |
| Cơ chế fix: nhánh manual + nhánh rim guard khớp audit; gate3 phủ chưa đủ | Đồng ý; gate mở rộng đã phủ đủ 14 lát 1214 nêu | — |

## 7. OPEN items (cần quyết định user)

1. **Deploy fix lên main:** commit `3d2193c1a` sẵn sàng (gate PASS, tests 39/39). Chờ duyệt push. Khi push: `HEAD:main` từ `main-fresh-wt` (verify HEAD trước — D6 team có thể reset worktree), Release gate + Live UI smoke sẽ fire (fix chạm `app/**`).
2. **Villainous ch.6 + Kunon ch.31:** dữ liệu processed đã mất — chạy lại toàn bộ hay bỏ?
3. **Aoashi S1 credits scanlator EN:** giữ (policy hiện tại) hay dịch?
4. **Star watermark ASURASCANS.COM:** giữ hay xử lý hàng loạt?
5. **Font Đ gạch ngang** (Star + Moonlight): đổi font dialogue hay giữ?
6. Cosmetic nhỏ còn lại (không ảnh hưởng đọc): Moonlight trang 3 vụn chữ mép trái bubble (không đọc thành chữ), trang 9 bubble "HẢ?" interior xám nhẹ, trang 1 dải title art mưa bị làm phẳng; Star trang 0 banner đỏ CHAPTER mất; Aoashi LIVE badge EN diegetic.
7. **Bug family render-close** (re-clean sau render làm mất cờ rendered → job kẹt finish; manifest-write Errno 122 giết job không retry) — đã root-cause ở overnight chain, chưa sửa, ngoài phạm vi đợt này; fix gộp riêng khi user lệnh.

## 8. Sản phẩm

- PDF v2: `pdfs/star-supreme-ruler-ch27-v2.pdf` (74 trang), `pdfs/aoashi-ch404-v2.pdf` (19), `pdfs/max-level-returner-ch117-v2.pdf` (57), `pdfs/moonlight-act-ch50-v2.pdf` (17).
- Contact sheet: `contact-sheets/{star,aoashi,maxlevel,moonlight}-fixed.jpg`.
- Gate data: `gate/` (gate.json, gate3.json, gate_extended.json, eye JPGs).
- Scan gốc: `scans/` (4 file). ADDENDUM 1214: `scans-1214/ADDENDUM.md`.
- Eye-check: `eye/` + `eye/addendum/` (cặp gốc|v2 + crop fix từng vòng).
- Fix commit: `3d2193c1a` tại `~/workspace/main-fresh-wt` (detached HEAD trên `3f5e7c2e7`), chưa push.
- Chi phí LLM đợt này: relay 1214-free 2.346 + 275 tokens, $0. Hạ tầng: scratch đã chuyển hết về `scratch/` trong workspace; file-count home 383.996 sau gc.
