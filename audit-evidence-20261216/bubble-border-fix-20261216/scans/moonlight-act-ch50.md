# Quét lỗi Moonlight Act ch.50 (manga B/W, 17 trang) — 2026-12-16

- Chapter id `bc5e1fb1`, dữ liệu `~/workspace/main-fresh-wt/data/` (raw/sliced, processed clean + manifest, output rendered).
- Phương pháp: sheet gốc|rendered 4 trang/sheet (5 sheet, xem hết 17/17), crop full-res gốc|clean|rendered cho 26 vùng nghi ngờ, đối chiếu manifest text_objects + QA cũ (`chapter-random-20261215/work/mangadex_qa.json`, REPORT.md).
- Số trang dưới đây là số file (page_000 = trang 1). Số in trên trang = số file +1 từ trang 7 trở đi (trang 6 là spread đôi). Báo cáo cũ dùng số in: "trang 15 BUT" = file 14 ở đây; "trang 16 hộp đen" = file 15.
- Đính chính báo cáo cũ: mảnh EN sót trang 4 là **"FOR 50 YEARS."** (gốc ghi 50, không phải 60).
- Screentone: đo diff clean↔gốc ngoài mọi region chữ: MAE ≈ 0.00 ở 15/17 trang (trang 4: 0.26, trang 15: 0.04) — lưới chấm/speed line ngoài vùng chữ nguyên vẹn toàn chapter, không smudge diện rộng. Hỏng art chỉ xảy ra trong vùng clean ăn chữ (liệt kê dưới).
- Mức độ: Nặng = đọc được chữ gốc sót / mất thoại / hỏng art rõ / dịch sai; Trung = tràn viền, ghost rõ, chữ khó đọc; Nhẹ = chữ nhỏ, font, chú thích sót.
- Sửa: R = re-render đủ; M = re-mask + re-clean; D = cần dịch bổ sung/sửa dịch; A = clean đã phá art, phải re-clean từ raw với mask đúng.

## Bảng defect theo trang

| # | Trang | Vị trí | Loại lỗi | Mức | Cơ chế nghi ngờ | Sửa |
|---|---|---|---|---|---|---|
| 1 | 1 | Dòng title y≈460–500 | Title bị tẩy dở: clean ăn mất 第12条⑥かよちゃん PART 6 · 5 - KAYO-CHAN" — JP+EN residue đọc được, title dịch dở | Nặng | mask/clean ăn title từng phần; object "5 - Kayo-chan" render đè residue | M+D (hoặc khôi phục title JP nguyên vẹn) |
| 2 | 1 | Bubble "DES-TROY!" trái | Render nhồi cả title "ĐIỀU 12DES-TROY!" vào bubble thoại (object 53,459–236,675), chữ chồng tóc/art; mép trên bubble/panel bị clean ăn vệt trắng | Nặng | dịch gộp title+thoại 1 object; mask ăn viền | M+R (tách title khỏi bubble) |
| 3 | 2 | Title lớn đáy trang | Clean tạo vệt xám-trắng lớn xóa art (chân, rain lines mất), residue ん còn; rendered "KAMABOKO-CHAN" **dịch sai** (かよちゃん = Kayo-chan), ⑥ nhân đôi đè residue, chữ halo trên vệt xám | Nặng | mask title quá rộng + LaMa lấp nền phức tạp; dịch sai tên | A+D |
| 4 | 3 | Bubble "…-AITED" đáy phải | "…ĐỢI…" chữ nhỏ trong bubble lớn | Nhẹ | render undersized | R |
| 5 | 4 | Bubble trái mặt quỷ (466,290–547,356) | **"FOR 50 YEARS." EN còn nguyên đọc được** dưới dòng VI; bản dịch thiếu ý "50 năm" | Nặng | mask chỉ phủ nửa trên bubble, nửa dưới ngoài box | M+D ("Suốt 50 năm.") |
| 6 | 4 | Bubble phải "I'VE WAITED…" | "TA ĐÃ ĐỢI…" chữ tí hon dồn mép phải bubble lớn | Trung | render undersized/căn sai | R |
| 7 | 4 | Hộp đen đáy trái "KAYO, HAVE YOU TAKEN YOUR BATH?" | Ghost JP mờ còn trong hộp sau clean, mép hộp răng cưa; rendered ghost vẫn thấy quanh chữ trắng | Trung | mask coverage nền đen thiếu (bệnh P0) | M |
| 8 | 4 | Bubble "AVENGE…!?" đáy phải | Viền bubble bị ăn phía phải, speed lines bị vệt trắng ăn; chữ sát mép | Trung | mask lấn viền bubble | M |
| 9 | 5 | Hai hộp đen giữa trang | Clean để gradient xám (không phẳng đen), ghost JP は đọc được đáy hộp trái, glyph mờ hộp phải | Trung | LaMa lấp hộp đen thành gradient; mask thiếu đáy hộp | M |
| 10 | 5 | "YES, MAMA." | Font Bangers khác hệ, chữ nhỏ | Nhẹ | font-match chọn lệch | R |
| 11 | 6 (spread) | Bubble trái "AHAHAAA…" | Chữ nhỏ hơn bubble nhiều | Nhẹ | render undersized | R |
| 12 | 7 | Hộp đen "THE HUNTER CUT OPEN THE WOLF'S BELLY" | Clean biến hộp thành vệt xám + blob đen, mất viền hộp, khung cửa sổ méo; chữ trắng trên nền xám | Trung–Nặng | LaMa fail trên hộp đen chồng art | A |
| 13 | 7 | Chú thích dưới panel giữa | "*KAYO, STOP PUTTING YOUR HAIR IN YOUR MOUTH" EN scanlator giữ nguyên | Nhẹ | skip chính sách note | D (dịch hoặc xóa) |
| 14 | 7 | Cột JP dọc cạnh mặt Kayo | JP gốc (かよ…よしなさい) đọc được còn nguyên | Nhẹ–Trung | scan EN gốc để JP lộ; mask không phủ | M (nếu muốn sạch JP) |
| 15 | 8 | Cột narration đen trái | Hai cột JP dọc hai bên đọc rõ (んなふ…/読み手…/うのだ。/いだろうか。) quanh chữ VI | Trung | mask chỉ phủ dải EN giữa cột | M |
| 16 | 8 | Dưới SFX パタン | "*CLOSES*" EN giữ nguyên | Nhẹ | caption SFX bị skip | D |
| 17 | 9 | Biển お手洗 | "Nhà vệ sinh" tràn khỏi biển cả hai phía, đè icon người, không phối cảnh | Trung | render không khớp hình biển | R |
| 18 | 9 | Caption "*MEN'S WASHROOM*" | "*NHÀ VỆ SINH NAM*" tí hon, méo, sát viền panel | Nhẹ | render undersized | R |
| 19 | 10 | Bubble giữa trên "I FEEL LIKE LIGHTING…" | Chữ tràn ngang khỏi bubble cả hai phía, đè screentone/nhà, halo trắng | Nặng | render không wrap theo bubble_mask | R |
| 20 | 10 | Bubble nhỏ "AH?" trên trái | EN giữ nguyên, không dịch | Nhẹ–Trung | detector/translate bỏ sót bubble nhỏ | D |
| 21 | 10 | Hộp đen "…I CAN'T BACK DOWN ANYMORE…" | Clean vệt xám mất hình hộp, mép ăn vào panel mặt; nét ghost JP gạch qua chữ | Trung | LaMa hộp đen | A |
| 22 | 10 | Hộp đen đáy phải "WE WENT TO A RANDOM HOUSE…" | Ghost JP outline còn dưới chữ, glyph mờ góc dưới phải | Nhẹ–Trung | mask coverage | M |
| 23 | 10 | "OKAAAY." | "ĐƯỢC THÔIIII." chữ tí hon | Nhẹ | render undersized | R |
| 24 | 11 | Hộp đen trên phải "MAYBE BECAUSE OF THE DRY WINTER NIGHT…" | Clean vệt xám sáng: chữ trắng trên nền sáng khó đọc, ghost outline đáy hộp | Trung–Nặng | LaMa lấp hộp đen thành gradient sáng | A |
| 25 | 11 | Bubble phải dưới "I…I TOLD YOU RIGHT, THAT IT'S GONNA BE A FIRE…" | Chữ tràn đè mặt/tay nhân vật, mất viền bubble phía phải | Trung | render tràn vùng thoại tự do | R |
| 26 | 11 | Hộp đen dưới phải "WE COMPLETELY UNDERESTIMATED…" | Ghost JP ở mép trên hộp + glyph đáy hộp còn thấy | Nhẹ–Trung | mask coverage | M |
| 27 | 12 | "KAYOO OOOO!!" | "KAYOOOOOO!!" chữ tí hon gần không đọc được (gốc chữ shout lớn) | Trung | render undersized | R |
| 28 | 12 | "THE BOOK!" | "CUỐN SÁCH!" tí hon | Nhẹ–Trung | render undersized | R |
| 29 | 12 | Bubble đôi đáy trái | Hai thùy: "CHỈ TRONG CHỚP MẮT, CÔ BÉ ĐÓ," (phải) + "đã lao vào ngôi nhà đang cháy…" (trái) — đúng RTL gốc nhưng VI dễ đọc ngược; chữ sát viền thùy phải | Nhẹ | gán text theo thùy | R (tùy chọn) |
| 30 | 13 | "YOU CAN JUST BUY MY BOOK AGAIN." | Chữ đè speed lines/gạch, nét gạch xuyên chữ "SÁCH" | Nhẹ–Trung | render trên art không halo đủ | R |
| 31 | 14 | Bubble "BUT," đáy phải | **EN còn nguyên, bubble không có box trong manifest** — detector bỏ sót hẳn | Nặng | Kiuyha/detect miss bubble nhỏ sát mép | D+M+R (thêm box) |
| 32 | 14 | Bubble "I CAN'T… SLEEP…" đáy trái | Viền dưới bubble bị clean ăn (mảng trắng dưới bubble); chữ "ĐƯỢC…" tràn xuống dưới viền | Trung | mask ăn viền + render tràn | M+R |
| 33 | 14 | "NOOO," mép phải | "KHÔNGGG," tí hon | Nhẹ | render undersized | R |
| 34 | 15 | SFX lớn かよちゃん trên phải | SFX bị clean xóa thành khoảng trắng, rain lines quanh bị vệt dọc hỏng; rendered chỉ còn "KAYO-CHAN" EN tí hon ở mép phải — mất SFX, caption không dịch sai vị trí | Nặng | mask coi SFX là text, clean xóa; render caption EN sót | A+D (khôi phục SFX JP hoặc render VI lớn) |
| 35 | 15 | Hai hộp đen trái "THROUGH THE WINDOW." / "I SAW THEM," | **EN còn nguyên + ghost JP dưới** — chưa dịch (xác nhận báo cáo cũ) | Nặng | không có translation cho vùng này (object rỗng 801,84–988,742) | D+M |
| 36 | 15 | "DAMMIT" ×3 + SFX ちくしょう | "KHỐN NẠN" nhân ba sai cỡ/vị trí (1 lớn đè vệt xám + 2 tí hon trên đỉnh; 3 object chồng nhau); SFX JP trái bị clean xóa dở thành blob xám ăn tóc/váy, giữa+phải giữ nguyên → trùng nghĩa JP+VI | Nặng | 3 object KHỐN NẠN chồng; mask SFX từng phần | A+R (gộp 1 render, xử lý JP nhất quán) |
| 37 | 16 | Hai hộp đen giữa "HURRY UP AND MOONSTRUCK ME." / "DEAR MOON…" | Clean blob gradient lớn xóa art nền (mặt trăng, tóc xoáy mất), mất hình hộp; chữ phải tràn khỏi hộp đè art; ghost JP mờ mép blob; glyph ろ。 sót dưới hộp trái (xác nhận ghost JP hộp đen báo cáo cũ, nặng hơn mô tả) | Nặng | LaMa fail hộp đen trên art phức tạp; mask coverage | A |
| 38 | 17 | "KAYO-CHAN…" đáy trái | Chữ tí hon bị cắt ở viền trái bubble/panel, mất đầu chữ | Trung | render undersized + clip | R |
| 39 | 17 | Bubble "I'M SORRY…" | Clean còn residue "…" trong bubble (render đè một phần) | Nhẹ | mask sót dấu chấm | M (nhẹ) |
| 40 | Toàn chapter | Font dialogue.mac-dinh-3 | Chữ Đ có crossbar dài trông như gạch ngang qua từ (ĐỐI, ĐÃ, ĐANG…) ở cỡ nhỏ — giảm độ đọc | Nhẹ | glyph font | R (đổi font/nét Đ) |

## Xác nhận mục đã biết từ QA cũ

- EN sót trang 4/15/16 (số in) = file 4 "FOR 50 YEARS." (#5), file 14 "BUT," (#31), file 15 "THROUGH THE WINDOW." + "I SAW THEM," (#35): **xác nhận cả ba**, và file 15 nặng hơn (EN nguyên vẹn 100%, không phải mảnh).
- Ghost JP dưới lớp EN trong hộp đen: xác nhận ở file 15 (#35) và file 16 (#37); tìm thêm ghost JP hộp đen ở file 4 (#7), 5 (#9), 8 (#15), 10 (#21–22), 11 (#24, #26).
- "Lost dialogue 0" của QA cũ: **không còn đúng** theo quét này — "BUT," (file 14) và hai hộp đen file 15 là thoại/narration chưa dịch; "AH?" (file 10) sót. Bubble thoại chính không mất hẳn, nhưng có 4 vùng thoại/narration EN sót.
- Screentone nguyên vẹn: xác nhận (số đo trên), trừ vùng art bị clean ăn trong #3, #8, #34, #36, #37.

## Trang sạch / gần sạch

- Không trang nào sạch tuyệt đối.
- Gần sạch nhất: **trang 3** (chỉ #4 nhẹ), **trang 6 spread** (chỉ #11 nhẹ; clean + tone hoàn hảo).
- Nhẹ–trung, không defect nặng: trang 5, 13, 17.
- Có defect nặng: trang 1, 2, 4, 10, 14, 15, 16.

## Giữ nguyên đúng chính sách (không tính defect)

- SFX thing-sound JP: ガチャア, ズバッ/ズドン, ファン, パタン, フン, ホ, わああ, うわああ/ぎゃああ, だ, ガガ, ゴホ (file 14), SFX lửa file 11.
- Signage/bìa/bia mộ JP: KARIN + biển hiệu trang 1, xe cảnh sát trang 3, bìa 赤ずきんちゃん trang 5, biển sách trang 15, bia mộ あかずきん trang 14, biển hiệu nền trang 10.
- Ngoại lệ SFX bị xử lý sai: かよちゃん trang 15 (#34) và ちくしょう trang 15 (#36) — hai SFX thoại (không phải thing-sound thuần) bị xóa dở/trùng.

## Tổng hợp theo loại

- Chữ gốc sót đọc được (EN/JP nguyên vẹn): 9 vùng (#1, #5, #13, #14, #15, #16, #20, #31, #35) + ghost JP hộp đen 7 vùng (#7, #9, #15, #21, #22, #24, #26, #37).
- Mất thoại / dịch thiếu ý: 4 (#5 thiếu "50 năm", #20, #31, #35).
- Dịch sai: 1 (#3 KAMABOKO-CHAN).
- Overset/tràn viền/đè art: 7 (#2, #17, #19, #25, #30, #32, #37).
- Chữ tí hon/undersized/clip: 9 (#4, #6, #11, #18, #23, #27, #28, #33, #38).
- Viền bubble/hộp bị ăn, clean hỏng art: 9 (#2, #3, #8, #12, #21, #24, #32, #34, #36, #37).
- Trùng lặp: 2 (#3 ⑥ đôi, #36 KHỐN NẠN ×3).
- Mất SFX: 1 (#34) + SFX xóa dở 1 (#36).
- Screentone hỏng diện rộng: 0 (chỉ hỏng cục bộ trong vùng clean ăn art).
- Tổng: **40 defect** (Nặng 11, Trung 15, Nhẹ 14; đếm theo dòng bảng, một dòng có thể gồm nhiều vùng cùng cơ chế).

## Gợi ý thứ tự sửa (cho đội sửa, ngoài phạm vi quét)

1. Dịch bổ sung + thêm box: #31, #35, #20, #5, sửa #3, #13, #16.
2. Re-clean từ raw với mask hộp đen phẳng (không LaMa gradient): #37, #24, #21, #12, #9, #7.
3. Khôi phục art/SFX: #3, #34, #36.
4. Re-render thuần: #19, #17, #27, #38, #6, #25, #32.
