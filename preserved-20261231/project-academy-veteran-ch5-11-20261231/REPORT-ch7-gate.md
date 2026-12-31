# Cổng ch7 Academy Veteran — forensic + eye-check + trace

- Job `d29b3464`, chapter `13b9bc8b`, 93 slice, `completed_with_blockers`, unique_blockers=103
  (missing_translation 26, render_fit 12, retained_ink 57, page_not_processed 4,
  overlap_drop 3, coverage_unchecked 1, qc_queue 40). 40 request River DS1214, cache 49,9%, cost unknown.
- Đã chạy `forensic_chapter.py 13b9bc8b ch7` (venv manga-main): 93 slice, 269 box,
  mask_source text_segmenter 227 / kiuyha_fast 32 / closed_flat_island 7 / border_protected_display 3.
  Sheets/grids: `forensic-ch7/sheets/`, `forensic-ch7/grids/` (24 grid), metrics `forensic-ch7/metrics.json`,
  crop nặng `forensic-ch7/crops/heavy_p*.jpg`, contact `forensic-ch7/contact-heavy.jpg`.
- Eye-check toàn bộ 93/93 slice render vs raw/detect/clean qua grid + full-res crop các case nặng.
- KHÔNG chạy chapter mới, KHÔNG restart server, KHÔNG commit/push. Không sửa code trong lượt này
  (lý do ở mục Fix).

## Verdict

**CHƯA mở ch8 vô điều kiện.** Thoại/bong bóng sạch gần như toàn bộ, nhưng lỗi nặng thật còn sống
tập trung ở SFX display lớn + 2 case clean phá art do box giả. Fix large-display đang được sửa
song song trong working tree (xem dưới) bắt được một phần; các case còn lọt (p042, p048, p056,
p063-trên, p073, p077, p081, p087, p089) vẫn sẽ tái diễn ở ch8 nếu mở ngay trên code tại thời
điểm gate. Mở ch8 chỉ nên sau khi fix đó qua gate re-render toàn chapter + kiểm tra không
false-positive trên SFX sạch (p041/p043/p062/p071), hoặc chấp nhận rõ ràng SFX lớn bị preserve
nguyên gốc Hàn + blocker thay vì chữ đôi.

## Phân loại eye-check (93 slice)

- **Sạch: ~55 slice.** Toàn bộ thoại thường/thought/narration/UI quest/sign phần lớn đúng vị trí,
  không mất thoại, không lệch bong bóng, màu chữ theo gốc (nâu p025/p033, xanh p037/p058) giữ tốt.
  Title p046 + credit p092 preserve đúng policy.
- **Nhẹ: ~20 slice.** Chữ nhỏ/ant ở lobe phụ (p005 dưới, p014 trên, p020, p042 narration, p049 reward,
  p053 gold-box dưới, p059 sign gộp 2 box thành 1 khối nhưng đọc được), SFX nhỏ bị ép dọc/mép
  (p023 "Vụt", p035 "Ha ha", p061 "Cộp cộp", p062 "Sột" nhỏ hơn gốc nhiều), tương phản thấp
  (p022 "Thì thầm" xám nhạt, p017/p056 SFX), ghost chấm nhỏ (p030 dấu "?" còn chấm gốc, p032, p065
  vệt sáng trong bong bóng + chữ sát mép, p066 blob trắng TCH, p078 "Bịch" bị cắt đỉnh ở seam +
  gai xanh còn sót), SFX Hàn không detect (p047, p063-trên — tính nặng ở dưới), sign nhỏ chưa dịch
  p007 "관계자 외 출입금지".
- **Nặng: 18 slice** — p042, p044, p048, p055, p056, p063, p072, p073, p076, p077, p080, p081,
  p084, p086, p087, p088, p089, p090 (đếm theo slice có ít nhất 1 lỗi nặng; p048/p056/p076 ở
  ngưỡng nặng-trung bình). Chi tiết dưới.

## Lỗi nặng thật (full-res đã xác nhận)

1. **SFX display lớn: clean không xoá được glyph, render vẽ tiếng Việt đè lên → chữ đôi.**
   p044 (Kyaa/Á trên nửa glyph đỏ còn nguyên), p048 (Rắc ×2 trên nét Hàn), p056 (Rè rè/Rè rè rè/Nhúc nhích
   trên ghost), p063 dưới (Thình trên 둑 còn nguyên; glyph 두 phía trên không có box, giữ nguyên Hàn),
   p073 (Bốp tí hon trên glyph cam nguyên vẹn), p077 (Xèo xèo/Trườn trên ghost xanh), p080
   (Nhỏ giọt… ×2 chồng nét Hàn), p081 (AH AH clean thành blob đen, Ha ha tương phản thấp trên blob),
   p084 (Vù trên 타닥 còn nguyên; dưới clean bôi nâu), p086 (Kya lệch phải, glyph thứ hai bị xoá
   không render), p087 (Bịch trên glyph xanh còn sót + viền bong bóng GAH bị clean ăn mất hai bên),
   p088 (Rắc trên nét xanh + blob mờ), p089 (Trườn ×2 trên ghost), p090 (Siết ghost; Á nhỏ trên
   glyph xanh lớn nguyên vẹn ở dưới).
2. **p072: cả cụm SFX đỏ/cam giữ nguyên Hàn, không render** (3 object `uncleaned_source_box`).
   Guard preserve đúng hướng (không chữ đôi) nhưng nội dung chưa dịch — blocker thật, không phải false alarm.
3. **p042: SFX "SLITHERING" bị Kiuyha chẻ 3 box conf ~0,15**, vision đọc mảnh "SLI- / -THER- / -ING",
   dịch thành "Trượt- / -t- / -ing" vẽ rời trên nét còn sót. Lỗi detect-split + dịch mảnh, không phải render.
4. **Clean phá art do box giả (vision đọc rỗng nhưng vẫn tẩy):**
   - p055: 2 box giả (conf 0,52/0,30) trên lưới tre + tóc → clean bôi mờ trắng cả mảng phải, tóc có vệt lạ.
   - p076: box giả conf 0,125 phủ mặt → má phải lốm đốm đen, nét miệng bị ngắn lại.
   Các box giả khác (p040 sàn, p052 điện thoại, p054, p069 tay, p079 cửa sổ, p086 mảnh kính)
   may mắn không để lại hư hại nhìn thấy.

## Trace cơ chế gốc

### A. Vì sao SFX lớn không clean mà vẫn render đè
- Box SFX lớn đều `safe_to_inpaint=True`, mask CTD `text_segmenter` chỉ phủ một mảnh glyph:
  đo trên ch7, `mask∩ink/ink` của case nặng chỉ 0,09–0,31 (p044 Kyaa 0,166; p080 0,170; p086 0,112;
  p088 0,143), trong khi SFX sạch tốt phủ 0,6–1,0 (p018 0,607; p036 0,999; p078 0,829).
  LaMa chỉ tẩy trong mask → glyph thành smear cùng màu, hình vẫn đọc được.
- Guard render `uncleaned_source_box` (page_renderer) chỉ bắt khi retained_ratio ≥0,75 và
  ink_diff <10, hoặc arm partial (retained ≥0,50, ink_diff <16, seed_share ≥0,60).
  Case nặng ch7 đo được: retained 0,50–0,84 nhưng ink_diff 19–62 (smear đổi màu nhiều) và
  seed_share chỉ 0,10–0,45 (seed là mảnh) → lọt cả hai arm. p073 sát ngưỡng nhất:
  rect renderer retained 0,747 (dưới 0,75 một chút).
- Thống kê chồng lấn: SFX sạch tốt p041 (ret 0,778, ink_diff 27,8, seed 0,405) và p043
  (0,753 / 24,1 / 0,315) nằm cùng vùng số với case nặng, vì fg-ink gồm cả art bóng đen.
  Chỉ nới ngưỡng retained/seed là sẽ false-positive preserve SFX đang đẹp. Đây là lý do
  không vá ngưỡng bừa trong lượt này.

### B. Box giả vẫn bị tẩy
- 26 missing_translation: 25 object source rỗng (box giả trên art/lưới/mặt/cửa sổ) + 1 sign thật p007.
  Vision gán kind `speech`/`fragment` + rỗng, disposition `untranslated`, nhưng box vẫn
  `safe_to_inpaint=True` (trừ kiuyha_fast) và `_collect_pass1_skip_and_preserve` chỉ skip-clean
  cho kind skip/title/credit — speech-rỗng không được skip, clean chạy song song sau Pass-1
  nên vẫn CTD+LaMa trên art. p055/p076 là hậu quả nhìn thấy; 9 box speech-rỗng còn lại là rủi ro tương tự.
- Fix gốc đúng hướng (chưa làm, cần test riêng): object Pass-1 đọc rỗng + không bubble evidence
  → `pass1_skip_clean` + preserve, bất kể kind speech/fragment. Rủi ro: thoại thật vision đọc sót
  sẽ không được tẩy (nhưng khi đó cũng không có bản dịch để render, giữ gốc + blocker là đúng hơn tẩy art).

### C. False alarm / số không khớp mắt
- `retained_ink` forensic thô (≥0,20) flag 196/269 box, retained ~0,59 đồng đều cả thoại sạch:
  letters_mask segmenter gồm nền, metric tuyệt đối vô nghĩa; chỉ outlier >0,7 mới đáng tin.
  Blocker retained_ink=57 của job thì thật hơn: khớp các SFX/ghost liệt kê trên + vài ghost nhỏ.
- `page_not_processed=4` (p007, p018, p040, p069): cả 4 render đẹp, `rendered=True`,
  chỉ `process_required=True`/`detect_fast_done=False`/`cleanup_verified=False` — flag trạng thái
  không nhất quán, không phải trang chưa xử lý.
- `coverage_unchecked=1` p034: slice bàn tay, zero box là đúng — false alarm.
- `overlap_drop=3` (p053 điện thoại, p081 HAHA, p086 KYA): duplicate object thật; nội dung
  p053/p081 đã có keeper, riêng p086 glyph thứ hai bị xoá mà không render nên mắt thấy thiếu.
- `render_fit=12`: 7 uncleaned (p007 exit-sign fragment, p035 exit sign, p063, p072×3, p090)
  + 4 low_contrast (p017, p018, p056, p081) + 1 balloon_overset p031 — khớp mắt, không thừa.
- `missing_translation=26`: 25 false (box giả rỗng) + 1 thật nhỏ (sign p007). Không mất thoại nào.
- `qc_queue=40`: hàng đợi QC local, phần lớn trùng các trang retained ở trên.

## Fix / gate trong lượt này

- **Không sửa code**: trong lúc gate chạy, `app/render/page_renderer.py` đang được sửa song song
  trong cùng working tree (mtime đổi 13:46→15:14 UTC, thêm arm `_large_display`:
  ink ≥50k, retained ≥0,60, ink_diff <40, seed_share ≥0,10 → preserve raw + blocker).
  Đụng cùng file lúc này là chồng vá + tranh chấp; tôi chuyển sang kiểm chứng fix đó trên ảnh thật.
- Gate re-render toàn chapter bằng code trước arm mới (`gate_ch7.py`, kết quả `gate-ch7-result.json`,
  ảnh `forensic-ch7-gate-after/`): guards clear 180, ant_text 5, uncleaned 7, low_contrast 4,
  mask_overflow 2, balloon_overset 1, stacked 1, dedup_frame 1; residue retained 59 + outside 8;
  errors 0; 19 trang changed>200px so với render đã ship (khác biệt layout nhỏ, không trang nặng nào đổi).
- Kiểm chứng arm `_large_display` hiện tại trên 19 trang (re-render lẻ, verdict + soi ảnh
  `forensic-ch7/crops/fixcheck_p*.jpg`):
  - Bắt đúng, preserve glyph gốc sạch thay chữ đôi: p044 (2 object dưới), p080, p084-trên, p086, p088, p090-giữa.
  - Không false-positive trên SFX sạch tốt: p041, p043, p062, p071 vẫn `clear` (giữ nguyên Vù/Rầm/Sột/Rầm).
  - Còn lọt: p042 (3 mảnh), p048, p056, p063-trên (không box), p073, p077, p081, p087, p089,
    p084-dưới, p090-trên. Các case này ink nhỏ hơn ngưỡng 50k hoặc retained/seed dưới ngưỡng arm.
- Chưa chạy test suite cho arm mới (code đang sửa dở song song; chạy test lúc này không kết luận được).

## Đề xuất trước khi mở ch8

1. Chốt arm `_large_display` + gate re-render toàn ch7 (và ch5/ch6 nếu muốn chắc không hồi quy
   SFX sạch), soi full-res các trang changed.
2. Cân nhắc arm cho SFX trung bình (p048/p056/p077/p089: ink 6k–67k, mask_cov_ink thấp) —
   discriminator hứa hẹn nhất là mask coverage của glyph, không phải retained/seed đơn thuần;
   cần đo trên ch5–ch7 trước khi chốt ngưỡng, tránh vá triệu chứng.
3. Fix box-giả-rỗng skip-clean (mục B) kèm test: đây là lỗi phá art, nặng hơn SFX chưa dịch.
4. p042-type split SFX conf thấp: merge box SFX kề nhau trước vision, hoặc guard mảnh
   "-THER-/-ING" không dịch rời. Chưa đủ bằng chứng để vá ngay.
5. Dọn flag `process_required`/`detect_fast_done` cho trang đã render xong để blocker số đáng tin hơn.
