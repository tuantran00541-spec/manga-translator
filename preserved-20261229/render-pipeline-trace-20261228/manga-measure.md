# Đo render MANGA dữ liệu thật — 2026-12-28 (read-only, không sửa code/commit)

Nguồn: REPORT/REPORT-A/REPORT-B/eye-table/summary/scores của
`decision2-manga-audit-20261228/` (Decision 2: 473 ảnh, 67 severe, eye 40 true/
6 mild/21 FP) + chapter data `manga-main/data/{processed,output}`:
62826b2f 88p, 7e9a22e3 58p, 8c74c0cd 15p, d04b98ab 72p = **233 trang, 1.789
object, 1.457 translated, 1.455 đo ink**. Ink = diff render−clean (max kênh >40),
CC 8-connectivity gán object gần nhất theo Kiuyha region (0 CC không gán).
cap_est = p75 trọng số diện tích chiều cao CC glyph; size_est=cap_est/0.60
(zero-font, REPORT-B), ước lượng ±15% (manifest không lưu size render).
Overflow bubble trên bubble_mask pixel_spans (n=950; core verified+bubble 826).

## Bảng số (1.455 object; median [p10–p90])

| Chỉ số | Số |
|---|---|
| size_est px thô | 23,3 [15,0–33,3]; core bubble+verified (1.176) med 21,7 |
| size chuẩn hoá /800 med theo chapter | 628:15,2 7e9:13,3 8c7:33,3(trang600) d04:18,7 |
| cap_est/source_cap (n=1.205) | 0,79 [0,53–1,08]; size/source_cap 1,32 |
| ink_w/letter_w; ink_h/letter_h | 0,71 [0,39–0,84]; 0,72 [0,42–0,88]; bbox area/letter 0,48 |
| ink_w/bubble_w; ink_h/bubble_h (verified) | 0,50 [0,21–0,70]; 0,33 [0,10–0,60] |
| ink bbox/bubble mask area (950) | 0,19 [0,03–0,46]; letter/bubble 0,42 |
| \|offset tâm ink−region Kiuyha\| | 3,0px [1,0–5,4], dx −1,5 dy −0,5 |
| \|offset tâm ink−letter\|; −bubble cx/cy | 2,7px; 1,1px (cx/cy là anchor gần tâm region, lệch med 3,6px) |
| ink ngoài region | >10%: 24; >50%: 4; overflow >20px: 6; >50px: 1 |
| ink ngoài bubble mask | >10%: 28/950 nhưng 22 unverified (mask sai); core verified 6/826 |
| reg_w/bub_w; reg_h/bub_h (verified) | 0,76; 0,52 (bubble rộng med 152 vs region 115px) |

Ant: size≤38: 1.359/1.455 (93,4% — ngưỡng không phân biệt ở thang trang
~1.100px); **≤22: 706 (48,5%); ≤18: 331 (22,8%)**. Theo chapter ≤22/≤18:
628 266/102, 7e9 227/125, 8c7 9/2, d04 204/102. Core ≤22 609/1.176 (51,8%).
Bubble trống: ink<10% bubble mask 272/950 (<5%: 157); ink_h<15% bub_h 224;
size≤22+fill<10%: 209. Nhỏ nhất: d04 p19 "Tao bắn trúng nó rồi!" size~8,3
(cap9, ink22×55); loạt size~11,7 ở 628 p53/p75/p81.

## Lỗi nặng nhất

1. **Ant/empty hệ thống** (trên). Cực đoan d04 p5 "Twilight" ink 61×11 trong
   bubble 258×526, size~15, cap nguồn 32. Khớp Decision 2 ant_text 19/46 true+mild.
2. **Shout dọc→1 dòng ngang xuyên panel:** 8c7 p13 "GÀOOOO…" 56,5% ink ngoài
   bubble, ink 278×13 (region 93×484); p14 26,8% ngoài. 628 p33 "ĐIỀM GỞ…"
   27,7% ngoài bubble, ink cao 113 vs region 46.
3. **Glyph fused:** ink trong CC rộng >max(30,2,2×cap): >30% ở 171/1.455
   (11,8%), >50% ở 85; core 143/1.176. Eye: 7e9 p50 "Kunishige Rokuhiro.."
   wide-CC 100%. Overflow region đơn thuần không phải lỗi (ink cao hơn cột chữ
   nhưng trong bubble).
4. **Unverified container** 232/1.455 (16,0%, d04 155); 22/90 có mask >10% ink
   ngoài mask (vd d04 p47 "Thẩm vấn..." 62,8%, chữ trên art đen).
5. Gần như **không có** ở 4 chapter: rotated thật 0/40 tall-narrow (wrap ngang
   1 từ/dòng, eye 628p78/d04p36; rotated chỉ Mieruko ch1p1 p=0,94 eye=true);
   seam 0 (slice_index=0 cả 233 trang; trùng thoại trang kề 4 cặp không ở mép);
   overlap ink bbox >5% chỉ 6 cặp (>25%: 1, 628p75, glyph không đè nhau);
   stacked 1 cặp (d04p25 "Trong mọi show"+"…" cùng bubble, chữ có sơn — không
   missing); missing render 1 ("♪" blocker below_readable_floor). Không câu
   thoại đọc được bị skip (332 untranslated = 292 SFX preserve, 25 skip/
   non_story, 11 title, 2 speech-SFX, 1 narration, 1 untranslated).

Offset tâm median 3px: lỗi ở frame=cột chữ, không phải lệch tâm.

## Eye-check / obstacles

`manga-outliers.jpg` cùng thư mục: 8 tile grayscale nén mạnh (quota workspace
Errno 122) — ant/empty d04p5, overflow 8c7p13, ant d04p22/p19, tall-narrow
628p78, overflow 628p33, stacked d04p25, merged 7e9p50, rotated Mieruko ch1p1;
hộp=bubble/region/ink. Bản màu 12 tile + script/số thô: /tmp/manga-measure/.
Đã mở full-res crop Decision 2 đối chiếu. OPEN: size là ước lượng CC; gán CC
case stacked có thể nhầm object; mask chỉ 950/1.455, unverified không tin được;
render 23–24/12 trước fix 9ad4fbed9 → baseline, đo lại sau fix cùng cách để so.
