# Đo pipeline render WEBTOON/manhwa — Genius ch1–4 + murim ch1–4 — 2026-12-28

Read-only, không sửa code/commit. Nguồn: `~/workspace/anchor-gate100-20261228/REPORT.md`
(code đã sửa `f59f15af8`, baseline `aa0c2d8e5`), `scan-fixed.json`, `pages-fixed.json`,
`scan-baseaa0.json`, `eye/` + manifest 8 chapter (để đo seam/rotated). Phân tích bằng script nhỏ
trên `scan-fixed.json`; eye-check full-res 12 lát `eye/` (liệt kê §8).

## 0. Mẫu và định nghĩa (đọc trước khi dùng số)

| Mẫu | n |
|---|---:|
| Lát (slice) tổng / có thoại dịch render thật | 624 / 493 |
| Verdict object / có size | 1.094 / 1.078 |
| **Ink đáng tin** (size ≠ null và ink overlap region > 0) — mẫu cho mọi số offset/ink/overflow | **1.067** |
| Object/slice render: median / max | 2 / 10 |

- `offset_kiuyha` = tâm ink − tâm **region** (Kiuyha); `offset_letter` = tâm ink − tâm **letter_bounds**.
  Định nghĩa lấy từ `scan_all.py` trong thư mục dữ liệu, không đoán.
- Ink bbox đo từ composition bằng **font default, không stroke** (theo REPORT gốc): overestimate bề ngang
  so font condensed thật → overflow ngang là cận trên, phải eye-check mới kết luận tràn thật.
- 11 object sized bị loại khỏi mẫu ink: 7 `clear` text chứa `\n` capture không match (ink null) +
  4 capture mismatch text trùng (`???` genius2 p44, `......` murim2 p97, `!` murim4 p26,
  joined genius2 p73; ink overlap region = 0). Đây là lỗi **đo**, không phải mất thoại.
  Ngược lại ink của `dedup_frame`/`below_readable_floor` trong JSON là ink mượn của capture cùng text — không dùng.
- `cap_ratio = 0,7 × size / source_cap_px`, chỉ tính `source_cap ≥ 30` (định nghĩa của `scan_all.py`).
  `source_cap` chỉ có khi có container: bubble 548/549, box 129/130, **không container 0/415** —
  nên cap_ratio không đo được cho 38% object (đúng nhóm ant/offset nặng nhất).

## 1. Offset tâm — trục Y đã khóa, trục X lệch hệ thống theo series

Mẫu ink đáng tin n=1.067 (letter n=1.066, 1 object letter 0×0):

| Chỉ số | median | p90 | >10px | >25px | >50px | >100px |
|---|---:|---:|---:|---:|---:|---:|
| \|offset_y Kiuyha\| | **0,5** | **1,5** | 18 (1,7%) | 11 | **8 (0,7%)** | 6 |
| \|offset_x Kiuyha\| | 4,5 | 34,5 | 462 (43,3%) | 201 (18,8%) | 37 (3,5%) | 4 |
| \|offset_y letter\| | 9,5 | 55,5 | 513 (48,1%) | 303 | 134 (12,6%) | 10 |
| \|offset_x letter\| | 14,0 | 42,5 | 631 (59,2%) | 319 | 60 (5,6%) | 6 |

- Anchor Y vào region là cơ chế đang chạy thật: 98,3% object lệch Y ≤10px; baseline cùng mẫu
  median 4,0 / p90 27,5 / >50px = 29 → sau sửa 0,5 / 1,5 / 8 (khớp REPORT gốc).
- **Offset_x có bias theo series**: signed median murim **+16,0px** (mean +13,6) vs genius **0,0** (mean −1,7);
  narration signed median +17,2. Tâm letter − tâm region median chỉ +2px ở cả hai series, nên bias X
  không phải do letter block — ink/frame của murim bị đẩy phải ~16px so region. Đây là số mới ngoài REPORT gốc.
- 8 outlier \|offset_y Kiuyha\| >50px đều thuộc nhóm đã biết: joined/seam genius2 p72 (×2, +156/−165),
  murim4 p39 seam copy (−190), murim3 p12 recomposed (−144,5), genius1 p19 (−122,5),
  genius3 p51 (+114), genius4 p18 (−79), murim2 p24 shout lobe (+50,5). Bubble/box: **0 outlier >50px**;
  cả 8 đều container=None.

## 2. Ink vs letter block / region

| Tỉ lệ (n=1.066–1.067) | p10 | median | p90 | <0,7 | >1,0 | >1,05 |
|---|---:|---:|---:|---:|---:|---:|
| ink_w / letter_w | 0,61 | 0,90 | 1,10 | 173 (16,2%) | 241 | 165 (15,5%) |
| ink_h / letter_h | 0,35 | 0,77 | 1,08 | 421 (39,5%) | 231 | 132 (12,4%) |
| ink_area / letter_area | 0,26 | 0,69 | 1,02 | — | — | — |
| ink_w / region_w | 0,48 | 0,70 | 0,91 | 532 | 30 (2,8%) | 15 |
| ink_h / region_h | 0,19 | 0,42 | 0,74 | 939 | **1** | 1 |

Chữ Việt render lấp ~90% bề ngang nhưng chỉ ~77% bề cao letter block gốc (median) — block gốc
thường cao hơn nhu cầu (nhiều dòng gốc hơn / line-height lớn), không phải chữ bị bóp dọc đồng loạt.
Đuôi dưới ink_h/letter_h <0,5 có 221 object (20,7%): chủ yếu shout (median 0,56) và vision_kind=None
(median 0,32 — nhóm joined/seam/fragment).

## 3. Size / cap ratio / chữ kiến (ant ≤38)

- Size (n=1.078 sized): median 67, p10 44, p90 103, min 13, max 200; ≥100: 120; **=200 (chạm cap): 11**,
  gần như toàn dấu câu/shout ngắn (`...`, `!`, `Hả?`, `Ườ?!`).
- **Ant size ≤38: 55/1.078 (5,1%)**; ≤30: 29; ≤25: 18; ≤20: 13. Phân tầng ant:
  - Series: **genius 47 (8,8% object genius) vs murim 8 (1,3%)**; genius2 riêng 22 (14,6%), murim2 **0**.
  - Container: None 39/55, bubble 9, box 7. Role: dialogue 28, thought 13, system_ui 7, shout/narration 3+3, title 1.
  - Guard: clear 49, low_render_contrast 5/12 (41,7% nhóm low-contrast là ant), recomposed 1.
  - 24/55 ant bị shrink size/preferred <0,8 (fit ép nhỏ); còn lại preferred vốn đã nhỏ (letter/region fragment).
  - Ant trong region lớn (≥350×200) chỉ 13 case — phần lớn ant nằm region nhỏ thật (median region 229×98),
    tức lỗi gốc là region/letter fragment hoặc thoại phụ nhỏ, không phải sizing ép trong bubble to.
    Ngoại lệ nặng eye-check: murim1 p42 shout size 16 trong bubble nhọn rất to nhưng region chỉ 77×93 (§8).
- Cap ratio (n=619): median **1,16**, p10 0,87, p90 1,57; <0,75: **16**; <0,9: 181; >1,3: 215.
  Phân phối hai đỉnh (bin 0,9: 196 object; bin 1,6: 108) và lệch theo container:
  **bubble median 1,20** (chữ to hơn cap gốc ~20%) vs **box median 0,88** (nhỏ hơn ~12%).
  16 case <0,75 gồm 2 case cap gốc dị thường 231px (`Ườ?!` genius3 p30 size 54 cap_ratio 0,16 và
  p31 size 200 cap_ratio 0,61 — cùng một shout qua seam, hai size cực đoan), title genius3 p2 (0,50),
  `KHÔNG ĐƯỢC.` genius2 p52 (0,45), 2 URL example.com. Bỏ cap >100 thì <0,75 còn 11/607.
- Shrink so preferred: size/preferred <0,8: 43/1.022; <0,6: 21; median 1,0 (đa số giữ preferred).
  **Preferred = null ở 49 object sized, trong đó 34 object size đúng 54** — dấu vân tay fallback
  mask-band/seam copy; tổng size=54 là 40/1.078.

## 4. Overflow

| Ink ra ngoài bbox | any | >10px | >25px | >50px | max | phía tràn |
|---|---:|---:|---:|---:|---:|---|
| region (n=1.067) | 97 (9,1%) | 71 | 41 | 19 | 174 | **phải 94**, trái 2, trên 3, dưới 1 |
| frame | 129 (12,1%) | 95 | 58 | 23 | 159 | phải 119 |
| bubble_bbox | 161 (15,1%) | 115 | 75 | 31 | 550 | phải 141 |
| letter | 777 (72,9%) | 550 | 343 | 148 | 557 | đều 4 phía |

- `mask_overflow`: **0/1.094**. `spills_letter_box`: 5. Edge clearance median 25px, <10px: 104/1.022 (10,2%).
- Tràn dọc gần như đã hết: ink_h > region_h chỉ 1 object (genius1 p19, joined narration).
  Tràn ngang dồn hết sang phải (94/97) — khớp bias offset_x +16px của murim + ink đo font default
  overestimate; eye-check murim4 p40 cho thấy phần thật: narration size 183/200, glyph chạm/cắt mép
  phải trang (ink_w 1.032/1.029 trên trang rộng 900, out-right 149/147px theo metric).
  Murim chiếm 26/30 case ink_w > region_w; genius 4/30.

## 5. Overlap / missing / skipped / stacked / recomposed

| Guard | n | size null | Eye-check thực tế |
|---|---:|---:|---|
| clear | 1.052 | 0 | — |
| low_render_contrast | 12 | 0 | render, 5 case ant (genius1 p11 TIẾP TỤC 13) |
| recomposed | 10 | 0 | render 2 lobe; **10/10 overlap bbox** object bạn |
| dedup_frame | 9 | 9 | không render (imgur ×4 genius2 p43/44, hình ảnh ×2, AAA/AA murim2) |
| below_readable_floor | 7 | 7 | không render — mất thoại thật nếu không có bản seam owner |
| skipped_collision | 2 | 0 | **vẫn render đẹp** (genius1 p3, genius4 p9) — label ≠ mất thoại |
| stacked | 2 | 0 | render; genius2 p72 chồng joined, murim3 p38 stepped-box xếp đúng |

- **Mất thoại cứng: 16/1.094 (1,5%)** = dedup 9 + below-floor 7. Trong 7 below-floor, ít nhất
  3 là bản seam copy có owner ở lát kề (genius2 p43/p73, murim1 p112) nên không mất nội dung;
  còn lại gồm `★★★`/`★★★★★` genius4 p22, `(´_`)` genius1 p44, system genius1 p35.
- Ink overlap cùng lát: **12 cặp** trên 12/493 lát; >5% diện tích ink nhỏ hơn: 8 cặp; >20%: 2 cặp —
  genius2 p72 joined/stacked **93,7%** và murim3 p12 clear/recomposed **76,6%** (cả hai lỗi thật, §8).
  10 cặp còn lại đều recomposed/stacked với object bạn: bbox lobe chồng nhau theo thiết kế stepped/double
  bubble, eye-check murim3 p38 + murim2 p28 không thấy glyph đè nhau. Region overlap upstream: 133 cặp,
  86 cặp >20% — geometry gốc chồng nhau nhiều hơn ink render 10 lần.
- Lines: median 2, ≥5 dòng: 17 object (max 9 dòng murim1 p34 76 từ size 47; murim4 p60 35 từ size 49).
  Words ≥20: 40 object, size median 48,5, chỉ 2 ant — thoại dài không phải nguồn ant chính.

## 6. Seam duplicate

- Manifest: **49 object translated có `seam_owner`** (bản copy của object ở lát kề) và **43/49 vẫn render**
  (chỉ 3 dedup + 3 below-floor bị chặn); 32/49 render ở size 54 fallback. Đây là cơ chế sinh duplicate
  qua seam, không phải render tự nhân bản.
- Text trùng nguyên văn ở hai lát kề: 41 bộ (chapter, cặp lát, text) phân biệt, trong đó **24 bộ text dài ≥20 ký tự**
  (không thể là câu cảm thán lặp tự nhiên) — vd murim4 p39→40 `Trời, trăng, sao...` size 19 (copy, lệch
  −190px, ink ở mép dưới) vs 183 (owner); genius2 p72→73 cụm ĐẠI PHÚ; murim2 p22→23, p11→12.
  Cùng lát trùng text dài: 3 bộ (imgur genius2 p43/p44, murim4 p38 `Một con dao găm...`).
- Hệ quả đọc: duplicate thường khác size cực đoan (19 vs 183; 54 vs 78/91; 54 vs 200 `Ườ?!`) nên lộ rõ.

## 7. Rotated

- **Không đo được từ dữ liệu: 0 object có góc xoay.** Scan không có field angle; manifest 1.094 object
  translated đều `shape=rectangle`, `horizontalAlign=center`, `verticalAlign=middle`, không key
  rotation/angle/orientation nào. Pipeline hiện tại không biểu diễn được text xoay.
- Proxy tall-narrow: region_h/region_w >2 chỉ 4 object, letter_h/letter_w >2 chỉ 6 — đều dấu câu/shout
  fragment (`!`, `AA`, `Aaa!`), không phải thoại xoay thật.
- Text xoay trong truyện nằm ngoài mẫu render: 697 object không dịch gồm sfx 185 + skip 173 + title 19
  (vision_kind), preserve 188 + non_story 182 (editorial). Eye-check: SFX Hàn xoay murim2 p28 giữ nguyên
  (đúng ý preserve); ngược lại genius3 p38 còn `Why should I?` tiếng Anh sót cạnh bản dịch ant 15 —
  lỗi clean/preserve, không phải render xoay.

## 8. Phân tầng container / kind (mẫu ink đáng tin)

| Nhóm | n | size med | ant % | \|off_y K\| med/p90/>50 | \|off_x K\| med/p90 | ink_h/letter_h med | ink_w>region_w |
|---|---:|---:|---:|---|---:|---:|---:|
| bubble | 544 | 70 | 1,7% | 0,5 / 1,5 / 0 | 9,0 / 26,5 | 0,76 | 7 |
| box | 130 | 58 | 5,4% | 0,5 / 1,5 / 0 | 4,5 / 37,0 | 1,00 | 7 |
| không container | 393 | 66 | **9,7%** | 0,5 / 1,5 / **8** | 2,0 / 47,0 | 0,73 | 16 |
| dialogue | 547 | 70 | 4,9% | 0,5 / 1,5 / 5 | 4,0 / 25,5 | 0,72 | 11 |
| thought | 281 | 61 | 4,6% | 0,5 / 1,5 / 0 | 2,0 / 36,0 | 0,84 | 7 |
| narration | 120 | 63 | 2,5% | 0,5 / 1,5 / 2 | **26,0 / 59,5** | 0,94 | 10 |
| shout | 71 | 86 | 4,2% | 0,5 / 2,0 / 1 | 6,5 / 33,5 | 0,56 | 1 |
| system_ui | 45 | 51 | **15,6%** | 0,5 / 1,0 / 0 | 1,0 / 26,5 | 0,96 | 1 |
| vision=None | 42 | 54 | 16,7% | 0,5 / **79,0 / 6** | 2,5 / 62,5 | 0,32 | 0 |
| genius (4 ch) | 533 | 60 | 8,8% | 0,5 / 1,0 / 5 | 1,0 / 22,5 | 0,76 | 4 |
| murim (4 ch) | 534 | 72 | 1,3% | 0,5 / 1,5 / 3 | **19,5 / 40,5** | 0,79 | 26 |

Đọc bảng: container thật (bubble/box) là vùng an toàn — 0 offset_y outlier, ant thấp.
Mọi lỗi nặng dồn vào **không container + vision_kind=None** (joined/seam/fragment/watermark):
nhóm 42 object này chứa 6/8 offset outlier và ant 16,7%. Narration lệch X nhất, system_ui ant nhất.

## 9. Eye-check full-res (12 lát `eye/`, đối chiếu số)

1. **murim3 p12** — recomposed size 31 (preferred 73) tách 2 lobe: dòng 1 chen trên đầu lobe trên,
   phần còn lại chữ kiến ở lobe dưới, cạnh object bạn size 70. Overlap bbox 76,6% là lỗi thật, thứ tự đọc vỡ.
2. **genius2 p72** — joined bubble cuối lát: `LỚN NHẤT ĐỜI NGươi.` rồi `...ĐỂ NHẬN ĐẠI PHÚ` ngược thứ tự,
   chữ nằm ngoài/dưới outline bubble, overlap 93,7%; thêm banner tím sót clean góc trái.
3. **murim4 p40** — narration 183/200 chạm mép phải trang; bản copy p39 size 19 ở mép dưới lát trước.
4. **genius1 p11** — `TIẾP TỤC` size 13 kiến giữa nút, anh em 37/41/31; box stepped trên cùng trống
   (không có object trong scan — thiếu upstream, không phải render mất).
5. **murim1 p42** — shout size 16 kiến ở góc trên bubble nhọn khổng lồ; region 77×93 là fragment.
6. **genius2 p43** — `BUT HANS` Anh sót; imgur watermark render lặp nhiều lần size 17–32 ở đáy;
   thoại `Vậy thì, hợp tác nhé` size 18 trên art.
7. **genius3 p2** — title size 38 nhỏ trong stepped box, cap_ratio 0,50, cạnh object size 74.
8. **murim2 p28** — recomposed `MAU RA KHỎI ĐÂY!!` size 97 lobe trên, bạn size 197 lobe dưới: đọc được,
   chữ chạm mép lobe; SFX Hàn xoay preserve nguyên.
9. **genius1 p3 + genius4 p9** — skipped_collision render bình thường, căn giữa tốt.
10. **murim3 p38** — stacked stepped-box xếp dọc đúng, không đè glyph; `Tùy ngươi chọn!` size 34 trên art.
11. **genius3 p38** — ant 15 cạnh `Why should I?` sót clean: trùng nội dung hai ngôn ngữ.

Contact sheet crop 8 outlier trên: `webtoon-outliers.jpg` cùng thư mục report này.

## 10. Lỗi nặng nhất (xếp hạng theo hại người đọc × tần suất)

1. **Seam/joined duplicate còn render** — 43/49 seam copy render, 24 bộ text dài trùng qua lát kề,
   size lệch cực đoan; genius2 p72/73 + murim4 p39/40 là mặt tiền. Gốc ở ownership/dedup upstream
   của render, anchor không cứu được.
2. **Không-container/vision-None là vùng lỗi** — 393 object chứa cả 8 offset_y outlier, ant 9,7%,
   không có source_cap để sizing; fragment region (murim1 p42) sinh ant trong bubble to.
3. **Ant tập trung Genius + system_ui** — 55 ant, genius 8,8% vs murim 1,3%, system_ui 15,6%;
   size 13–16 có thật trên trang (genius1 p11/p14/p17, murim1 p42).
4. **Bias offset_x murim +16px / narration +26px median** — tràn phải 94/97 case; narration khổ lớn
   chạm mép trang (murim4 p40). Trục Y đã khóa (p90 1,5px) nên đây là việc còn lại của anchor X.
5. **Cap ratio hai chế độ** — bubble 1,20 vs box 0,88 median; chữ bubble phình ~20% so gốc trong khi
   box/title teo; 16 case <0,75. Cần quyết định chính sách, số không tự nói đúng/sai.
6. **Mất thoại cứng 16** (dedup 9 + below-floor 7) — nhỏ, một phần là seam copy/watermark nên chặn là đúng;
   cần rà 7 below-floor còn lại thay vì nới floor mù.

## Obstacles / OPEN

- Ink đo font default không stroke: overflow ngang + ink_w/letter_w là cận trên; số tràn thật cần
  đo lại bằng font render thật (condensed) — eye-check xác nhận murim4 p40 tràn thật, các case
  ink_w>region_w nhỏ (1,0–1,05) chưa kết luận được.
- Rotated không có field trong scan/manifest: không khẳng định được tỉ lệ thoại xoay bị render thẳng;
  chỉ biết SFX xoay được preserve ngoài mẫu.
- `source_cap` thiếu ở 415 object không container → cap_ratio mù đúng nhóm lỗi nặng.
- Capture mismatch 11 object sized + ink mượn của dedup/below-floor: thống kê ink phải lọc mẫu
  đáng tin như §0, dùng thẳng toàn bộ JSON sẽ ra offset nghìn px giả.
- Không rerun render/dịch; số là của code `f59f15af8` trên dữ liệu gate 2026-12-28.
