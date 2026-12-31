# Trace: vì sao lát credit ch5 (p000/p086) bị clean thay vì skip/preserve từ đầu

Ngày 2026-12-30, worker A. Code manga-main `feat-project` HEAD `32ec4e3`.
Không commit, không apply patch vào manga-main, không chạy chapter.
Patch đề xuất: `credit-skip-clean.patch` cùng thư mục (git apply --check OK).

## Kết luận gốc

Không phải classifier không nhận ra credit. Credit bị clean vì **policy cũ
chủ đích tẩy watermark** + 3 cổng loại trừ trong hàm duy nhất quyết định
skip-clean, và nhãn `non_story` chỉ được gắn **sau** khi clean đã khởi động,
ở nơi clean không hề đọc.

1. **Lát không phải lát credit thuần** nên slice-skip không áp: p000 có title
   truyện, p086 có narration + UI quest; manifest cả hai `skipped=False`.
   Slice classifier `is_credit` (app/translation/prompts.py:217-234) chỉ skip
   nguyên lát. Credit ở đây là object-level, phải xử ở box-level.
2. **Hàm quyết định duy nhất** `_collect_pass1_skip_and_preserve`
   (app/ai_mode/chapter_flow.py:226-320), chạy ở callback sau Pass 1
   (chapter_flow.py:960-994, trước parallel clean) và precompute sau Pass 2
   (chapter_flow.py:1064-1065). Docstring cũ nói thẳng: "watermark reads …
   never get pass1_skip_clean / preserve_regions — LaMa must still erase
   those pixels". Ba cổng loại credit:
   - chapter_flow.py:274-275 (bản cũ): `_is_scanlator_watermark(raw)` →
     continue. Bắt ASURASCANS.COM, Discord, CONTINUE…ASURASCANS.COM/NOVELS.
   - chapter_flow.py:279-281 (bản cũ): bubble evidence → continue. p000
     ASURASCANS.COM + Discord có `verified_balloon=True, container=bubble`
     (detector vẽ outline quanh logo).
   - chapter_flow.py:287-304 (bản cũ): kind=skip + có mực thật
     (`has_source_ink` tính cả raw_text, app/bubble_evidence.py:84-96) +
     không phải dialogue kind → continue. Bắt TL/RD/TS/PR | …, "Read at",
     "for the fastest releases" (strict credit nhưng loose watermark=False).
   - Cổng non-story-page (chapter_flow.py:243-266) cũng không cứu: cần ≥2
     item, 0 story/bubble, có skip/title; p000 có title + bubble credit,
     p086 có narration/ui.
3. **Nhãn non_story đến quá muộn và clean không đọc nó**:
   `editorial_disposition="non_story"` gắn ở chapter_flow.py:1209-1211
   (sau Pass 2), trong khi parallel clean đã start ngay sau Pass 1
   (chapter_flow.py:991-994). `grep editorial_disposition|non_story`
   trên app/page_processing.py + app/pipeline.py + app/page_processing_jobs.py
   = 0 hit. Clean chỉ tôn trọng `preserve_regions` (pipeline.py:714 →
   page_processing.py:638, 690-695, 933-1037) và `pass1_skip_clean`
   (page_processing.py:647, 693). Credit không có cả hai → box
   `safe_to_inpaint=True` → CTD segment + LaMa inpaint
   (page_processing.py:876-884, 1013-1029).
4. **Manifest ch5 (5d5ae09b) xác nhận**: p000 preserve_regions=0, 9/9 box
   không pass1_skip_clean, 6 object non_story (TL/RD/TS/PR, Discord,
   ASURASCANS.COM) đều safe_to_inpaint=True. p086 preserve_regions=1 (chỉ
   SFX 파링, box đó pass1_skip_clean=True), 4 object credit non_story
   (CONTINUE…, for the fastest releases, ASURASCANS.COM, Read at) đều
   không skip. LaMa tẩy logo lớn không hết: seed_retained_share p000=0,159,
   p086=0,432 (REPORT-ch5-gate.md §3) → smear.
5. **Vì sao 32ec4e3 phải repaint raw sau smear**: lúc render, clean đã xong
   từ lâu; chỗ duy nhất còn cứu được là render guard
   app/render/page_renderer.py:294-367 — object non_story + share ≥0,12 →
   paste lại raw (union fragment chồng nhau). Nó là vá hậu kiểm theo ngưỡng:
   credit tẩy sạch ≤0,06 thì mất hẳn, tẩy dở ≥0,12 thì nguyên vẹn — kết quả
   phụ thuộc LaMa, không phải policy. Gốc là đừng clean ngay từ đầu.

## Patch tối thiểu tận gốc (credit-skip-clean.patch, chưa apply)

Một nhánh trong `_collect_pass1_skip_and_preserve`, đặt **trước** 3 cổng
loại trừ: `kind in ("skip","sfx","title") and
is_non_story_credit_text(it.raw_text)` (classifier strict sẵn có,
app/region_policy.py:123-144) → `preserve = skip = True`.
- Cả hai cờ đều bắt buộc: `pass1_skip_clean` chặn CTD/LaMa cho box đó,
  nhưng page-leftover pass (page_processing.py:1063-1100) quét cả trang và
  chỉ loại trừ `preserve_regions` — thiếu preserve thì credit nguyên vẹn
  bị re-detect rồi clean lại. Preserve region còn được persist vào manifest
  nên re-clean thủ công sau này cũng được bảo vệ (pipeline.py:714).
- Kind gate bảo vệ dialogue: kind speech/narration/system/ui không bao giờ
  vào nhánh này, kể cả khi thoại nhắc domain scans.
- Test cũ `test_pass1_collect_skips_watermark` assert policy tẩy watermark
  nên phải lật thành test preserve; thêm test dialogue-mention-domain và
  loose-watermark-word vẫn clean.

## Kiểm chứng (clone scratch /tmp, manga-main không bị đụng)

- Fail trước: chỉ áp phần test → `test_pass1_collect_preserves_strict_credit…`
  FAIL (asurascans.com), 8 test collect còn lại PASS.
- Pass sau: áp phần code → 9/9 test_pass1_collect PASS +
  `test_pass1_skip_with_read_text_is_not_preserved_or_skip_cleaned`
  (dialogue skip-có-mực vẫn clean) PASS. pytest vắng trong venv nên chạy
  trực tiếp test function với stub module.
- Mô phỏng object thật manifest ch5 qua hàm đã patch: p000 6/6 box credit
  skip_clean (title/아칼데미/"5" không), p086 4/4 box credit skip_clean
  (ui/narration/THIS MANHWA…/Story/JHS không; SFX giữ nguyên).
- `git apply --check` trên manga-main 32ec4e3: OK. Working tree manga-main
  sạch ngoài 11 untracked tests cũ.

## Rủi ro hồi quy

- **Dialogue bị gắn kind=skip nhầm + text khớp strict credit** → preserve
  raw, mất clean (và vốn đã mất dịch vì disposition non_story). Nhưng so
  với hiện tại (tẩy dở = smear, tẩy sạch = mất chữ) thì preserve nguyên
  văn là outcome ít hại hơn và nhìn thấy được để sửa. Dialogue kind đúng
  thì không ảnh hưởng.
- **Lỗ compact-domain của classifier strict**: bỏ khoảng trắng rồi match
  regex domain chung nên "Check asurascans.com" / "I read it on
  fooscans.net" cũng strict=True (đã đo). Kind gate là hàng rào chính;
  đừng sửa classifier trong patch này vì "CONTINUE READING…ASURASCANS.COM/
  NOVELS" đang dựa vào chính lỗ đó để được nhận diện — sửa classifier phải
  kèm mở rộng promo pattern, việc riêng.
- **Preserve rect nuốt thoại kề**: preserve region là rect của object;
  cơ chế attach ink (chapter_flow.py:305-320, page_processing.py:933-970)
  bảo vệ theo glyph ink, không restore cả rect — cùng cơ chế SFX/title
  đang dùng. Box credit chồng thoại thật vẫn là rủi ro cũ của preserve.
- **Credit kind=speech/title-đọc-được/official credit**: title đã preserve
  sẵn; speech giữ nguyên hành vi cũ. Official author/studio credit không
  khớp strict pattern (Story:/JHS STUDIO đo strict=False) → không đổi.
- **Manifest/clean cũ** (ch5 đã clean): patch chỉ tác động run clean mới;
  render guard 32ec4e3 giữ lại làm lưới cho bản đã smear. Muốn ch5 sạch
  tận gốc phải re-clean p000/p086 sau khi patch land — việc riêng, cần lệnh.
- Verify/blocker: preserved credit đã được exempt ở editorial_gate.py:960
  và manifest_utils.py:1407-1452; preserve region cũng loại khỏi
  verify_cleanup. Không kỳ vọng blocker mới, nhưng gate 183 slice
  (ch4+ch5) nên chạy lại sau khi land để đếm guard.

## Test plan khi land

1. `tests/test_review3_fixes.py -k pass1_collect` (9 test, gồm 3 mới/lật).
2. `tests/test_fix_bugs_worker_a.py::test_pass1_skip_with_read_text…` +
   `tests/test_academy_ch5_open_fixes.py` (render guard không hồi quy).
3. Gate re-render/verify ch4+ch5 183 slice như REPORT-ch5-gate.md §1:
   kỳ vọng non_story_smear_preserved → 0 trên clean mới, residue không tăng.
4. Chapter tiếp theo (ch6 resume): đối chiếu raw/detect/clean/render lát
   đầu + lát credit cuối; credit phải nguyên vẹn ngay ở clean_*.png,
   không chờ render repaint.
