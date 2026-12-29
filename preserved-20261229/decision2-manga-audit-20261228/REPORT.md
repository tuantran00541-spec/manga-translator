# Decision 2 manga audit + đối chiếu code — 2026-12-28

User 11:16 +07: “Dò lại mấy chapter manga đã dịch sài google decision2 chấm để lọc ảnh lấy những ảnh lỗi để đối chiếu code”.

## Phạm vi / inventory

| Chapter | Trang | Clean | Render | Ghi chú |
|---|---:|---:|---:|---|
| 62826b2f | 88 | 88 | 88 | manga, render cũ 23/12 |
| 7e9a22e3 | 58 | 58 | 58 | manga, render cũ 23/12 |
| 8c74c0cd | 15 | 15 | 15 | manga, render cũ 24/12 |
| d04b98ab | 72 | 72 | 72 | manga, render cũ 24/12 |
| Mieruko-chan ch1–3 | 7 ảnh mẫu | — | 7 | full output /tmp/part2 mất do VM restart; không phải toàn chapter |

Loại: 68c64ed5, 7031f67e (manifest không clean/render/object). Manhwa 6dc19ccc/885e1c42/c3d5f6fc/daea4930 chỉ inventory, ngoài phạm vi manga. Không dịch lại.

## Decision 2

- Model/provider: `gemini-decision-2` qua custom.gemini. Tier1 mọi ảnh, tier2 defect class trên flagged (render bổ sung rotated_text/ant_text/overlap, leftover_orig gồm EN/JP/KO/ZH), tier3 quadrant trên severe.
- 473 ảnh, 664 call (473/124/67), 944.099 input token, 0 HTTP 429/block, 0 null.
- Flagged tier1 124/473. Severe (severity_visible/covers p≥0.5): 67 (render 45, clean 22; d04b98ab 42, 62826b2f 8, 8c74c0cd 7, 7e9a22e3 6, Mieruko mẫu 4).
- Defect class trong severe (p≥0.5, đếm trùng trang): ant_text 26, unreadable 24, overlap 13, bubble_harm 9, missing 7, overflow 7, art_damage clean 6, leftover_orig 5, glyph 4, leftover clean 2, rotated_text 1, smear 1.
- Eye-check cả 67 severe: **40 lỗi thật, 6 mild, 21 false positive**. Render 36 true/5 mild/4 FP; clean 4 true/1 mild/17 FP. FP pattern: clean bubble trống + SFX giữ lại chấm severity cao; title/cover chấm art_damage/smear. Chi tiết REPORT-A.md + eye-table.md.
- Caveat: tier2 chỉ trên flagged nên severe là lower bound; ant_text flagged 47 nhưng chỉ 26 vào severe. Render 4 chapter cũ 23–24/12, không tự nó chứng minh code hiện tại còn lỗi — phần trace/repro trên tip làm việc đó.

## Đối chiếu code → cơ chế gốc (REPORT-B.md)

1. Frame = cột chữ nguồn 44–90px, không phải bubble ~150px → compose shrink preferred 41 xuống floor 14 (ant). Cap median 13–14 là cap-height EN thật, không phải thủ phạm.
2. Zero-font lettering mặc định, advance ~58% font thật + stroke cố định + min_rad floor không scale → glyph dính/overlap.
3. Guard flag-review-rồi-vẫn-sơn/vẫn-xóa, không đảo quyết định sai (leftover verify mù, skip terminal, spill vẫn sơn).
4. Xoay dọc: aspect≥1.6 + probe xoay lớn hơn + retry angle=-90 cho bubble.
5. Residue Mieruko đo trước fix rim-band cb1caa78b; sau fix retained −26% (bench part3). Compact clamp còn OPEN.

## Fix đã commit

Commit/push `feat-project` **9ad4fbed943b28c1df70fb24104ba45bd80623c6** (từ 3a66f71c1), FETCH_HEAD verify, main nguyên 25cd5b8ea. 7 files, +491/−19 (phần lớn test mới `tests/test_manga_mechanism_fixes_20261228.py` 15 test: trước fix 11 FAIL/4 guard PASS, sau 15/15 PASS).

- Ant/wrap: bubble/spiky compose trong bubble outline verified/derived, bỏ letter-column wrap clamp + preferred shrink theo cột chữ; box/screen/narration giữ clamp. SEE-ME size 18→35, WOW 12→34; page_renderer thật ellipse bubble size 35 frame mask. Giới hạn: không recover được outline thì vẫn ant cột chữ (WOW 14, SEE-ME 18 trên trang trắng không outline) — không mở frame mù.
- Xoay dọc: bỏ rotation fallback + retry -90 cho bubble/spiky; free strip + detector angle SFX giữ. ant_wet vertical size22 → horizontal size23/3 dòng.
- Zero-font overlap: stroke radius scale theo cap_h (cap10.8: 0.85→0.632), auto stroke size<28 → 0. Ship font thật/xóa silent fallback là quyết định sản phẩm user, OPEN.
- Leftover verify: bỏ gate safe_to_inpaint trong verify_cleanup; preserve/removed/overlap-context vẫn loại trừ.
- Lost skip: skip có câu đọc được (≥3 word tokens, tổng ≥12, không credit/watermark) vào Pass2 kể cả không bubble evidence; credit/SFX/short skip vẫn ngoài.
- Stray fragment: dedup fragment ≥90% trong object lớn + words nằm trong translation lớn (NHÌN count 2→1). Spill>50% no-paint OPEN (xung đột thoại hợp lệ trong bubble frame mới).

Regression: batch anchor/ant/double-bubble/containment/seam/vertical/rotated/zero-font/reader-first/cleanup/box/bubble 155 PASS/10 FAIL; batch chapter-flow/render/balloon/font 112 PASS/8 FAIL/4 skipped. Cả 18 fail verify pre-existing trên tip sạch trong env này (venv không khớp pinned requirements, playwright stub import — CI deps thật là gate cuối).

## Obstacles / OPEN

- Mieruko full output/manifest mất theo /tmp; chỉ chấm 7 mẫu, repro giả định letter_block=region không bubble_mask; đường xoay cụ thể WOW/SKIRT OPEN (chứng minh qua ant_wet + code).
- Zero-font: ship font thật hay xóa silent ZeroFont fallback (font_metrics.py:45-46) chờ user chốt.
- Residue compact clamp cần bench paired; spill no-paint cần tiêu chí fragment/art riêng; bubble không outline vẫn ant.
- Quota workspace sát trần: imgcache job 99M gây Errno 122, đã xóa cache chính job + JPEG in-memory resume đủ 473/473; thư mục audit 19M.
- Chưa rerun Decision 2 sau fix trên chapter manga thật mới; chưa lên main.

## File

REPORT-A.md, REPORT-B.md, scores.jsonl, summary.json, severe.json, inventory.json, eye-table.md, contact-sheets/ (nhóm lỗi + severe-all-1..6), crops/ (15 crop quadrant), repro_b.py, repro_b2.py, repro_b_sheet.jpg, workerC-before-after.jpg.
