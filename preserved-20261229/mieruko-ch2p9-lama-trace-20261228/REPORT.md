# LaMa trace manga + webtoon — 2026-12-28

Case: Mieruko-chan ch2 p9, box 309,1019,436,1106. Ghost đen không phải
leftover/rim/clamp: screentone fill copy lattice (-9,+1) đóng dấu viền
bubble + mép tóc vào bubble trắng (filled dark 877/9188=9.5%, ring kề
100% trắng, chu kỳ 9px, mô phỏng khớp 100%). Reclean gỡ 798→274px rồi
gate clean-screentone tự-chứng-nhận chặn. Render cũ ant+stroke làm
unreadable; lớp render đã sửa ở 9ad4fbed9, ghost clean còn 274px.

Ablation paired, stored boxes/masks, CPU lama-winner-a125:
manga 292 box/36 trang, webtoon 137 box/39 slice.
Retained%/damage/border:
- Manga app 1.324/1653/2330; raw LaMa 0.575/8617/14642;
  no flat/rim 1.202/1457/2024; kernel1 damage 1446;
  reclean sim retained -1712px, damage +21062px.
- Webtoon app 2.807/560/662; raw 1.399/7282/5203;
  no flat/rim 2.676/4/453 (0.90→3.89s/trang);
  reclean retained -179px, damage +4230px.
- Compact clamp off + rim on = app exact từng pixel cả hai format:
  clamp dead khi có rim barrier. Rim off: manga damage +10833,
  webtoon damage +73037 → giữ rim, tách khỏi clamp.
- Screentone webtoon on harmful; manga neutral trên bench nhưng
  case p9 chứng minh stamp ghost → guard hậu kiểm.
- Smart-fill router giữ vì LaMa-everything chậm 4-14x dù sạch hơn.

Fix:
1. `app/inpaint/screentone.py`: reject fill nếu ring 9x9 quanh write
   mask >=98% trắng >=235 mà filled đưa >1% dark<100.
2. `app/detector/mask_builder.py`: rim barrier luôn bật, tách clamp.
3. Manga+manhwa profile: clamp/flat-fill/broken-rim reconstruct off;
   manga kernel 3→1.
4. `LEFTOVER_PASSES=0`: tắt residual reclean + page-leftover rescue.

Verify p9 sau fix: screentone reject, smart-fill, dark px trong box
2046→0, second_pass_boxes=0, eye-check panel kèm sạch.
Regression: 141 passed, 1 skipped, 4 failed test_reader_first
(pre-existing, không liên quan clean). Test mới guard screentone.

OPEN: rerun Decision2/gate chapter sau fix chưa chạy; black oval manga
n=0, webtoon art n=3 mỏng; pad16 manga tốt nhưng webtoon hại nên
không lấy; default manhwa routing risk còn nguyên; quota sát trần.
