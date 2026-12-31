# Fix lỗi nặng ch7 Academy Veteran — báo cáo lượt fix sau gate

Ngày: 2026-12-30. Code: `~/workspace/manga-main` working tree (không commit/push, không revert sửa chưa commit của Project session + render). Không restart/kill server, không chạy chapter mới.

## Verdict

- **Ch8 đã mở lúc 15:21 UTC** (job `52e916a5`, chapter `5826021d`, 88 slice) trên code server load lúc start. **Job ch8 đó thiếu cả hai fix của lượt này** (empty-read skip-clean + arm guard SFX mới), và arm `_large_display` cũ trong code server có false-positive preserve SFX sạch (p041/p043/p062/p071 ở ch7) + lọt medium smear. Fix dưới đây áp cho gate re-render ch7 + chapter sau khi server load code mới.
- Sau fix, gate re-render toàn ch7 (snapshot từng trang) + ch6 + ch5 đối chứng: **ch7 uncleaned_source_box 31 verdict, 0 error**; mọi case nặng đã liệt kê ở gate report đều chuyển thành preserve glyph gốc + blocker (không còn chữ đôi), trừ các case lọt ghi ở mục "Còn lọt".
- Chapter sau mở được với code này; blocker preserve SFX sẽ tăng (đúng bản chất: clean không xoá nổi glyph display lớn — cần fix upstream mask/inpaint để dịch được, guard chỉ ngăn chữ đôi).

## Cụm 1 — SFX display chữ đôi (p044/p048/p056/p063/p073/p077/p080/p081/p084/p086/p087/p088/p089/p090)

### Cơ chế gốc

CTD mask chỉ phủ mảnh glyph (mask_share = letters_mask_px / diện tích region: heavy lớn phần lớn ≤0,15), LaMa smear phần còn lại, guard `uncleaned_source_box` cũ lọt vì retained/ink_diff/seed chồng lấn SFX sạch: fg-ink Otsu gồm cả art bóng/brush đen khổng lồ (p041 vòng brush, p043 frame, p062 tóc/chân, p071 speed lines) nên retained 0,58–0,84 / diff 16–31 / seed 0,10–0,41 ở cả hai nhóm. Arm `_large_display` đang có trong working tree **false-positive cả 4 SFX sạch p041/p043/p062/p071** (re-render cũ diff 45.764 / 111.803 / 65.044 / 126.968 px so backup, mất bản dịch Việt) — trái khẳng định "không false-positive" trong gate report.

Discriminator tách được: **mask_share** (SFX sạch lớn mask blob phủ glyph: p041 0,27, p062 0,214; heavy ≤0,15, hoặc ≤0,23 khi retained ≥0,65). Đã đo và loại: mask∩ink/ink, component chạm seed, màu seed median, saturated component, CTD still_reads trên clean, core-color, letter-pieces. Dữ liệu: `sfx-discrim-ch5-7.json` (104 SFX), `sfx-color/sat/pieces/core-ch5-7.json`, script `measure_sfx_*.py` cùng thư mục.

### Fix

`app/inpaint/cleanup_verification.py::sfx_uncleaned_verdict()` (hàm thuần, bảng số đo thật trong test) + wiring `app/render/page_renderer.py`:

- BASE (giữ): ink≥24, retained≥0,75, diff<10. PARTIAL (giữ): retained≥0,50, diff<16, seed≥0,60.
- SMALL: ink≥2000, retained≥0,75, diff<16, seed≥0,35 (p056 "Rè rè").
- LARGE-A: ink≥40k, retained≥0,55, diff<40, seed≥0,10, mask_share≤0,15. LARGE-B: retained≥0,65, 20≤diff<40, seed≥0,20, mask_share≤0,23.
- MEDIUM: ink≥8000, retained≥0,35, 45≤diff<65, seed≥0,10, mask_share≤0,32, dịch ≤4 token (loại sign dài p059). Free-shout medium: ink≥100k, retained≥0,50, seed≥0,30, mask_share≤0,15, ≤6 token (p081 HAHA).
- NOSEED: seed None + ink≥40k, retained≥0,70, diff<40, mask_share≤0,23.
- Fragment source (source_read bắt đầu/kết thúc `-`, p042 SLITHERING chẻ SLI-/-THER-/-ING): preserve luôn.
- **Judge trên region gốc, không phải placement coords**: coords shrink (ink window/seam) làm p048/p056 verdict True trên region → False trên rect shrink, gate render đầu lọt thật. Restore raw theo region (fallback coords nếu chồng text đã đặt).
- Free shout (role shout, container không bubble/spiky) vào guard nhưng **chỉ arm medium**: arm untouched false-preserve shout trong bubble gai (ch5 p064 ÁÁ retained 0,982/diff 1,2 là outline bubble, glyph đã xoá — gate ch5 bắt được, đã fix + test).

### Gate

Snapshot re-render (`gate_ch7_fix.py` → `gate-ch7-fix-result.json`, ảnh `forensic-{ch5,ch6,ch7}-gate-fix/`):

- ch7: 93 trang, guards clear 158 / uncleaned 31 / ant_text 5 / low_contrast 2 / mask_overflow 2, errors 0, 359s. Uncleaned pages: 7, 35, 42×3, 43, 44×3, 48, 56×3, 63×2, 71, 72×3, 73, 77, 80, 81, 84, 86, 87, 88, 89, 90×3. Soi mắt sheet backup-vs-fix (`forensic-ch7/crops/gatefix*.jpg`, `gatefix2_p*.jpg`): p041/p062 Vù/Sột render Việt bình thường (hết FP), p042 glyph Hàn nguyên vẹn thay "Trượt-/-t-/-ing", p048 Rắc-dưới preserve (Rắc-trên ghost nhẹ vẫn render — xem Còn lọt), p056 cả 3 SFX preserve, p077 cụm lớn preserve, p081 HAHA gốc thay blob + "Ha ha" mờ.
- ch6 đối chứng: uncleaned 5 (p053, p075, p079, p080×2); p053/p079 giống hệt backup (preserve từ trước), p075 Bốp là true-positive mới (smear xanh thật), errors 0.
- ch5 đối chứng: uncleaned 4 (p048, p059, p064, p071); p048/p059/p071 diff 0 px so gate-after, p064 FP shout đã fix (spot re-render verdict clear, ÁÁ render lại), errors 0.
- Global-seam re-render thật toàn ch7 (`rerender_ch7_main.py`, 1 group 93 trang, 170s, errors 0, ghi `data/output/13b9bc8b/`): trang changed >200px so backup chỉ gồm p042, p043, p044, p048, p056, p063, p071, p073, p077, p080, p081, p084, p086, p087, p088, p089, p090 — đúng cụm nặng + 2 FP đã biết, không trang sạch nào đổi (p041/p062 giống hệt backup ở đường global).

## Cụm 2 — Box giả rỗng clean phá art (p055/p076)

### Cơ chế gốc

`_collect_pass1_skip_and_preserve` (`app/ai_mode/chapter_flow.py`) chỉ skip-clean kind skip/title/credit; speech/fragment đọc rỗng vẫn CTD+LaMa. p076 còn có bubble evidence giả nên đề xuất gốc "rỗng + không bubble evidence" chưa đủ. Bằng chứng an toàn: `reader_first.py` loại item `not it.raw_text` khỏi Pass 2 nên empty-read không bao giờ có translation để render; bubble OCR promotion chạy trước collect nên bubble còn rỗng là unreadable cả vision lẫn OCR, vẫn surface missing_translation downstream. Clean chỉ phá art hoặc xoá source thành bubble trống.

### Fix

Arm mới: empty read → skip-clean + preserve mọi kind, trừ (a) skip + measured ink (invariant review3 `i_t3_skipped_ink` phải block, không silent preserve), (b) step1-skip trên dialogue object (vision_kind speech/dialogue/thought/narration/shout — verdict skip không tin được khi rerun, dialogue giữ clean; test cũ `test_pipeline_review_fixes` bắt được khi thu hẹp). Test cũ `test_pass1_collect_speech_empty_not_preserved` cập nhật thành `..._preserved_not_cleaned` kèm lý do ch7.

## Test

- Mới `tests/test_ch7_heavy_fixes.py` (9 test: empty-read mọi kind + bubble evidence + invariant + bảng discriminator heavy/clean đo thật ch7 + fragment/free-shout): fail-trước (2 failed + ImportError verdict + TypeError arm mới), pass-sau.
- Chạy: `test_ch7_heavy_fixes + test_review3_fixes + test_academy_ch5_trace_fixes + test_pipeline_review_fixes` 36 passed; `test_chapter_flow + test_cleanup_safety_regressions` 43 passed; `test_render_core + test_editorial_gate` 35 passed 1 skipped; `test_d4_d5_fixes` trong lượt 15 passed. `test_cleanup_audit_regressions` lỗi collection starlette/httpx2 có sẵn, không liên quan.

## Còn lọt / chưa fix (blocker thật, không vá)

- **FP preserve còn lại: p043, p071** — số đo trùng hệt heavy (mask_share 0,11–0,18), không discriminator nào tách được trên dữ liệu ch5–ch7. Tradeoff: glyph Hàn + blocker thay vì chữ đôi.
- p048 "Rắc" trên (ink 5.956, retained 0,175, diff 36,3, seed 0,481): ghost vàng nhẹ sau chữ Việt, vẫn render. p077 "Xèo xèo" trên (mask_share 0,30): ghost xanh sau chữ Việt. p084 "Vù" dưới (retained 0,167), p089 "Trườn" dưới (retained 0,267, diff 43,2), p044 "Hự" (retained 0,171, diff 94,6 — chưa rõ nặng thật): clean đã xoá phần lớn, guard không bắt; nới ngưỡng sẽ FP SFX sạch đã đo (p066 diff 34,5, p068 diff 40,1, p032 diff 69,7).
- p063 glyph trên không có box (detect miss) — ngoài tầm guard render.
- p072 cụm SFX Hàn preserve không render: guard đúng hướng, blocker thật; muốn dịch phải fix upstream mask/inpaint cho glyph display lớn (gốc của toàn cụm 1), không phải nới guard.
- p042 hết dịch mảnh nhưng glyph Hàn preserve + blocker; merge box SFX trước vision chưa làm (rủi ro upstream).

## File đã sửa (chưa commit)

- `app/inpaint/cleanup_verification.py` — `sfx_uncleaned_verdict()`.
- `app/render/page_renderer.py` — wiring guard (region rect, mask_share, fragment, free shout, restore region), thay arm `_large_display` cũ.
- `app/ai_mode/chapter_flow.py` — empty-read skip-clean/preserve.
- `tests/test_ch7_heavy_fixes.py` (mới), `tests/test_review3_fixes.py` (cập nhật 1 test).
