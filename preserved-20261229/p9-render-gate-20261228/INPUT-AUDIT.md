# Input audit — gate 693 lát / 2551 object có dịch (baseline ed3d3a619)

Read-only, không sửa code/commit. Denom chính = 2551 object có dịch (= baseline rows, join đủ 2551/2551);
trên cùng 693 lát còn 738 object không dịch (tổng 3289) — dùng cho đếm rỗng/trùng.
Murim1–4 nằm ở `~/workspace/chaos-review-wt/data/processed/{dec558e9,c84a6abe,a5dfed09,2b351178}`
theo `measure_gate100.py`, không phải vm-clean-timing. Chi tiết máy đọc: `input-audit.json` cùng thư mục.

## Bảng số đầu vào hỏng (object có dịch, trừ ghi chú)

| Hạng mục | Tổng | Manga /1457 | Webtoon /1094 | Ghi chú |
|---|---:|---:|---:|---|
| Format/profile sai hoặc default | 0/12 chương | 0 | 0 | manga=`manga`, webtoon=`manhwa`, requested=actual, source=`user` cả 12; không chạm fallback manhwa |
| Container None | 644 (25,2%) | 229 | 415 (37,9%) | bubble 1730, box 177 |
| Verified_balloon thiếu | 652 | 232 | 420 | container có mà verified thiếu: 8; verified mà container None: 0 |
| Container None nhưng mask kind=bubble | 137 | 87 | 50 | mask bubble không được verify; còn lại 507 rect |
| Container=bubble mà mask không phải bubble | 0 | 0 | 0 | mask rows rỗng/thiếu: 0; rows luôn 24 |
| Source_cap thiếu | 667 (26,1%) | 250 | 417 | gần như trùng container-None; container có mà cap thiếu chỉ 23 |
| Source_cap <10 (không phải dấu câu) | 7 | 6 | 1 | cap>100: 13; cap>letter_h: 0. Cap median manga 16, webtoon 40 |
| Letter_bounds thiếu | 1 | 0 | 1 | toàn bộ 3289 object: 3 |
| Letter bị region cắt (>10px) | 10 | 0 | 10 | cắt bất kỳ: 13, toàn webtoon |
| Region/letter area >2 (không dấu câu) | 514 | 4 | 510 | >4: 154 webtoon, 0 manga. Region cao >2× letter: 357 webtoon |
| Tâm letter lệch tâm region >50px (y) | 136 | 0 | 136 | >20px: 352 webtoon |
| Conf Kiuyha <0,4 | 79 | 24 | 55 | thang conf khác model: median manga 0,945 (kiuyha-manga-yolo26s), webtoon 0,527 (kiuyha-tuned-nextleg) — không so trực tiếp |
| Source box detector thiếu | 3 | 0 | 3 | region ≠ detector box: 43 webtoon, 0 manga (manga region = box detector 1457/1457) |
| Region ngoài trang | 12 | 0 | 12 | seam slice y âm/vượt biên |
| Letter ngoài mask bbox | 105 | 75 | 30 | mask coverage <0,6: 235; <0,4: 43 |
| Mask bbox trùng hệt object khác cùng trang | 4 object/2 nhóm | 2 | 2 | d04b98ab p33, genius2 p72 |
| Balloon entry ↔ object lệch | 6 container không entry; 1 entry mà container None | — | — | 1934 entry, mỗi entry 1 source; cap/letter/mask mismatch 1/1/2 |
| Trùng id (trang/chương/toàn cục) | 0 | 0 | 0 | |
| Cùng trang: region IoU>0,5 | 6 cặp (4 cặp cả hai có dịch) | — | — | cùng translation + IoU>0,3: 3 cặp, đều URL imgur genius2 p43, region trùng hệt |
| Seam copy: seam_owner có dịch | 49 | 0 | 49 | guard clear 41, dedup_frame 3, uncleaned 3; inked 42/49 — phần lớn bản seam vẫn render (theo stitch core) |
| Trang kề cùng text ≥12 ký tự + x-overlap ≥0,5 | 50 cặp | — | — | chỉ 1 cặp không có cờ seam_owner (URL example.com murim1 p109–110) |
| Translation rỗng (toàn 3289) | 738 | 300 | 438 | preserve/non-story 531, unclassified (không vision, không source) 177, story-kind thiếu dịch 15, title 10, duplicate 4, sfx 1 |
| Chữ Hán sót trong translation | 6 | 0 | 6 | kana 0, hangul 0; EN-leftover heuristic 0; translation = source (không dấu câu) 61, phần lớn tên/laugh |
| URL làm translation | 15 | 0 | 15 | imgur 13 (genius2 p43–44) + example.com 2 |
| Có dịch nhưng không vision_kind/source_read | 49 | 0 | 49 | trùng nhau |
| Clean: cleanup_verified=false | 309/693 lát | 45/200 | 264/493 | residue 450 region/287 lát; unverified region 89; original file thiếu 186 lát webtoon |
| Clean dims lệch / trùng path / rev lệch | 0 | 0 | 0 | 693/693 clean đúng width/height |

## Truy ngược lỗi output baseline (phân loại loại trừ, thứ tự ưu tiên ghi trong JSON)

| Lỗi | n | Input | Cơ chế render | Khác/đo |
|---|---:|---|---|---|
| Ink ngoài bubble frac>5% (đo được 2031) | 238 | container-None 44; mask-shape (letter ngoài bbox/coverage thấp, frame trong bbox) 25 | frame ngoài mask bbox 111 (webtoon 104); frame trong bbox nhưng ink lọt góc mask 58 (manga 54) | guard clear 224/238, frame_source=mask 192 |
| Ink ngoài bubble >50px | 532 | container-None 54; mask-shape 31 | frame ngoài bbox 235 (webtoon 226); góc mask 212 (manga 202) | |
| Ant size≤38 | 1030 (manga 980, webtoon 50) | cap thiếu 208; punct-only 21 | render dưới cap (cap_ratio<0,75) chỉ 37 | size khớp cap 511 + render trên cap nhưng ≤38 tuyệt đối 253 = thang manga (cap median 16), không phải chữ kiến thật. Webtoon ant mới thật: 50, trong đó container-None 38 |
| Ghost bubble >200px (đo 2043) | 45 | container-None 31; mask bbox >3× region 20; shared mask 2 | — | retained source-dark >0,5: 8 (clean hỏng thật); 0,1–0,5: 13; ≤0,1: 17 (art/screentone/mask ôm art). Cleanup_verified=false 30/45, residue hit 12/45 |
| Ghost letter frac>10% (đo 502) | 46 | container-None 46/46, rect mask | guard dedup/uncleaned 9 | cleanup false 44/46; tầng này lẫn art nền, tách stratum như caveat summary |
| Overlap ink >0 | 16 object | region partner IoU>0,05: 8 | ink nở ra ngoài region rời nhau: 8 | guard recomposed 6, stacked 2, clear 8 |
| Offset letter \|y\|>50 | 135 (toàn webtoon) | region-vs-letter chiếm ưu thế: letter sub-box/tall region 22 + region lệch mà bubble tâm đúng 6 + source lệch tâm trong bubble 99 | ink-vs-frame 6, frame-vs-region 2 | đầu vào hình học webtoon + chính sách anchor tâm bubble/region, không phải render trượt |
| Overflow region >20px (phụ) | 323 (manga 316) | — | frame từ mask bubble lớn hơn region=text-box | thiết kế, không tự nó là lỗi; ngoài-bubble mới là lỗi |

## Verdict tầng gây lỗi

1. **Format/profile sạch** — 0/12 sai/default. Không đổ lỗi tầng này.
2. **Tầng đầu vào lớn nhất: container/verified + source_cap thiếu** (644 + 667/2551), dồn webtoon
   (genius1 72/132, genius2 75/161, murim2 74/165 container-None) và manga-d04b98ab (152/581).
   Hệ quả: frame fallback `region_no_frame`, cap_ratio không đo được, ghost/outside stratum bẩn.
3. **Hình học webtoon**: region cao/rộng hơn letter (510/1094 area>2 không dấu câu; tâm lệch >50px 136)
   → offset_letter 135 gần như toàn bộ từ đầu vào/anchor, cơ chế chỉ 8/135.
   Manga ngược lại: region bó sát letter (cắt 0, area median 1,17).
4. **Outside-bubble là lỗi cơ chế là chính**: 169/238 (frac>5%) frame ngoài bbox hoặc lọt góc mask
   dù container verified + guard clear. Webtoon = frame vượt bbox; manga = frame chữ nhật vs hình mask.
5. **Ghost phần lớn không phải clean hỏng**: chỉ 8/45 retained>0,5. Phần còn lại mask chưa verify
   ôm art/panel (container-None 31/45) + screentone. Nhưng cleanup_verified=false 309/693 lát là
   nợ verify thật, và ghost-letter 46/46 container-None.
6. **Ant là artifact thang đo ở manga** (980/1030); ant webtoon 50 mới đáng sửa, gắn container-None 38/50.
7. **Dịch/trùng nhỏ nhưng bẩn điểm**: Hán sót 6, URL 15, story-kind rỗng 15, unclassified rỗng 177
   (detector/vision không phân loại — tầng detect), trùng id 0, seam copy có cờ gần đủ (thiếu cờ 1 cặp URL).

Ví dụ tệ nhất: murim4 p38 `text_e611e9573b204c5c` letter 4×5px trong region 599×920
(ratio 27554, container None, câu thật); genius1 p35 `text_c240b17ec75c4a73` ghost 13631px,
mask bbox 900×1244 container None; genius2 p43–44 cụm URL imgur trùng region/seam.

## Obstacles / giới hạn

- Không render lại, không mở mắt kiểm từng object: phân loại input-vs-cơ chế dựa hình học + row baseline,
  các lớp "mask-shape/art" là suy luận từ coverage/bbox/retained, chưa phải verdict pixel từng ca.
- Conf hai model khác thang, không đặt ngưỡng chung. `source_cap_px` manga median 16 khiến cap_ratio
  và ant≤38 không so trực tiếp webtoon được.
- Ghost retained thiếu khi original không có/size lệch (186 lát webtoon thiếu original file);
  ghost>200 có retained 38/45.
- Seam: đếm cặp trang kề trên toàn manifest (kể cả lát ngoài gate) để bắt copy; render dedup theo
  stitch core nên seam_owner inked 42/49 không đồng nghĩa hiện trùng trên bản ghép cuối.
