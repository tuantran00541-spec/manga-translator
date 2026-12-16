# Quét lỗi Aoashi ch.404 (chapter dbb55310, manga B/W, 19 lát)

- Ngày quét: 2026-12-16. Phương pháp: sheet gốc|rendered 4 lát/sheet (5 sheet) + pair full-res từng lát (19 pair) + crop full-res gốc|clean|rendered cho mọi vùng nghi ngờ (28 crop) + diff số học orig↔rendered ngoài text-region để rà art damage. Chỉ quét + báo cáo, không sửa.
- QA cũ (qa.json): 124 boxes / 123 objects / 93 translated / lost_dialogue 0 / residue 1 (S19 hộp đen). Eye-check xác nhận: **không mất thoại hội thoại nào**; các defect nằm ở ghost, overset, sign/screen/hộp đen, vị trí chữ và SFX giữ nguyên.

## Tổng số defect theo loại

| Loại | Số | Ghi chú |
|---|---|---|
| Ghost/residue chữ gốc còn đọc được | 7 | 2 nặng (S17, S18), 5 nhẹ |
| Overset / chữ chồng-trùng | 5 | 3 nặng (S19 ×3), 1 chạm viền (S17), 1 trùng chữ (S18) |
| Viền bubble bị ăn (+ art bị wash) | 1 | S19 trái, nặng |
| Chữ sai vị trí / quá nhỏ trong khung | 6 | S3, S6, S15 ×2, S19 ×2 |
| Sign/logo/credits bị phá hoặc chưa xử lý | 5 | S1 credits, S10 sign ×2, S15 crest, S15 screen |
| Mất chữ sign/SFX (clean xóa, không khôi phục) | 2 | S15 score bug+logo màn hình, S19 SFX "!!" |
| Dịch sai/thiếu (nhẹ) | 2 | gạch nối "Aku-tsu", thừa chấm "AKUTSU ......!!" |
| SFX JP giữ nguyên chưa dịch | 10 lát | 21 vùng preserve + SFX lớn không detect (S14, S17) |
| Mất thoại hội thoại | 0 | mọi bubble thoại EN đều có bản VI |

Mức độ: **nặng 5** (S17 ghost, S18 scoreboard, S19 viền+overset, S19 "Một ngón tay", S19 "VỪA NÃY,") · **vừa 5** (S15 crest, S15 screen ×3 dòng gộp 1 cụm, S10 sign ×2) · **nhẹ 9** + SFX giữ nguyên 10 lát.

## Bảng defect đầy đủ

| # | Lát | Vị trí (tọa độ trang 1451×2048, S1: 908×644) | Loại lỗi | Mức | Cơ chế nghi ngờ | Đường sửa |
|---|---|---|---|---|---|---|
| 1 | 17 | Bubble "DEMIAN MỘT LẦN NỮA ĐANG ÁP SÁT KHUNG THÀNH!", dòng 3 EN "IN ON THE GOAL!" còn nửa dưới chữ đọc được dưới chữ VI; vùng ghost ≈[430,1330,670,1390], text region [418,1274,677,1370] | Ghost/residue EN | **Nặng** | Mask cắt ngang dòng chữ thứ 3 (mask chỉ phủ phần trên dòng), clean để lại chân chữ | Re-mask phủ hết 3 dòng → re-clean → re-render |
| 2 | 18 | Bảng tỉ số góc trên-trái [68,602,586,787]: clean phá hộp đen (còn chữ "E" gốc + vệt đen), hộp trắng còn vệt mực ghost của "95:02"; render đè "ESP 95:02" outline lệch hộp, trùng "E" (E gốc + ESP render), ghost lộ bên phải "95:02" | Hộp đen bị phá + ghost + chữ trùng/chồng | **Nặng** | Mask ăn vào scoreboard (detect "ESP 95:02" là text), LaMa/smart-fill không khôi phục được hộp đen/trắng | Re-clean dạng preserve: bỏ mask vùng scoreboard, giữ nguyên gốc (số liệu không cần dịch), bỏ text object "ESP 95:02" |
| 3 | 19 | Bubble trái "I USED UP... THE LAST OF MY STAMINA." → "MÌNH ĐÃ DÙNG HẾT... CHÚT THỂ LỰC CUỐI CÙNG.": viền phải của bubble bị ăn mất hẳn, art mặt/cỏ bên phải bubble bị wash trắng; chữ VI tràn ra ngoài phạm vi bubble gốc đè lên vùng art đã wash. Region [104,806,484,1399], vùng art hỏng ≈[460,750,560,1400] | Viền bubble bị ăn + overset tràn ngoài + art damage | **Nặng** | Mask quá rộng vượt viền bubble sang art; clean (LaMa) wash cả viền + art kề; render đặt chữ theo region rộng | Re-mask bám trong viền bubble → re-clean → re-render thu chữ vào trong bubble |
| 4 | 19 | "A SINGLE FINGER..." → "Một ngón tay...": font render khổng lồ (~3× gốc), khối chữ vượt xa region [157,1761,409,1868], chạm mép screentone phải, "Một" sát mép trên vùng trắng | Overset (chữ quá khổ) | **Nặng** | Render fit lỗi (fontSize không thu theo region) | Re-render (thu font, căn trong vùng trắng) |
| 5 | 19 | "JUST NOW," → "VỪA NÃY,": glyph quá khổ vượt bề ngang bubble, dấu phẩy chạm viền phải/art; region [1157,998,1379,1242] | Overset | **Nặng** | Render fit lỗi | Re-render |
| 6 | 15 | Logo tròn trên áo cầu thủ (crest Esperion) tại ≈[1069,381,1151,447]: clean xóa sạch crest, render thay bằng chữ phẳng "SERION 1" trên áo | Logo bị xóa + chữ thay thế sai | Vừa | Detect chữ trong crest → mask/inpaint xóa logo; OCR cụt "SERION 1" rồi render lại | Re-clean preserve vùng crest (bỏ mask + bỏ text object) |
| 7 | 15 | Màn hình TV: score bug góc trên-trái màn hình + logo "ALKASS INTERNATIONAL CUP" góc trên-phải bị clean xóa, không khôi phục | Mất chữ sign/graphic | Vừa | Mask phủ cả graphic màn hình | Re-clean preserve graphic màn hình (giữ gốc) |
| 8 | 15 | "LIVE" → "TRỰC TIẾP" [497,1284,578,1389]: render giữa màn hình đè lên cầu thủ, gốc là badge nhỏ ở góc màn hình | Chữ sai vị trí | Vừa | Region render đặt sai chỗ | Re-render đặt lại vị trí badge góc màn hình (hoặc preserve "LIVE") |
| 9 | 15 | Ticker đáy màn hình "19-YEAR-OLD FOOTBALLER..." → "19 CẦU THỦ BÓNG ĐÁ..." [213,995,318,1125]: render xếp dọc nhỏ bên trái ngoài mép màn hình, gốc là strip ngang đáy màn hình | Chữ sai vị trí/dạng | Vừa | Region dọc hẹp thay vì strip ngang | Re-render theo strip ngang đáy màn hình |
| 10 | 10 | Banner giữa trang [770,595,1168,643]: gốc "ERNATIONAL CUP" (chữ đầu bị mép panel cắt sẵn), clean xóa cả dòng, render lại "RNATIONAL CUP" nhỏ hơn, lệch font, mất thêm chữ "E" | Sign bị phá + mất chữ đầu | Vừa | Mask/clean xóa dòng sign, render OCR cụt | Re-clean preserve banner (giữ nguyên dòng gốc) |
| 11 | 10 | Bảng quảng cáo dưới [22,1702,120,1754] + [337,1761,508,1889]: logo lớn "ALKASS INTERNATIONAL CUP" theo phối cảnh bị clean xóa, render lại chữ phẳng nhỏ lệch phối cảnh; bảng trái còn ghost mờ "INTERNATIONAL CUP" đọc được dưới chữ "ALKASS" render | Sign bị phá + ghost mờ | Vừa | Mask/clean xóa logo phối cảnh; clean chưa sạch ở bảng trái | Re-clean preserve boards (giữ logo gốc) |
| 12 | 1 | Toàn trang credits scanlator EN giữ nguyên ("scanlation by A PAIR OF 2+", reddit/discord...) | Credits chưa xử lý | Nhẹ | Preserve toàn trang (7 preserve regions, 0 translated) — có chủ đích | Quyết định chính sách: giữ credits gốc hoặc dịch; không cần re-clean |
| 13 | 3 | "GO!" → "CHẠY ĐI!" [574,18,698,103]: chữ nhỏ, lệch phải, bubble rộng trống phần lớn (gốc "GO!" lớn giữa bubble) | Chữ quá nhỏ + lệch vị trí | Nhẹ | Region hẹp hơn bubble nhiều | Re-render (phóng chữ, căn giữa bubble) |
| 14 | 5 | "AKU-TSU..." → "ANH AKU-TSU..." [396,1718,525,1796]: giữ gạch nối ngắt dòng của bản EN khi đã gộp một dòng | Dịch/render thừa gạch nối | Nhẹ | Dịch giữ nguyên hyphen gốc | Sửa text "Anh Akutsu..." → re-render |
| 15 | 6 | Bubble dài "thì một khi Akutsu cướp được bóng..." [507,338,759,562]: chữ dồn phải sát viền phải, trái trống (gốc căn giữa) | Chữ lệch vị trí, sát viền | Nhẹ | Render căn phải theo region | Re-render căn giữa |
| 16 | 13 | "AKUTSU ...!!!" → "AKUTSU ......!!" [1099,80,1261,155]: thừa 3 dấu chấm | Dịch thừa dấu | Nhẹ | Dịch/render punctuation | Sửa text → re-render |
| 17 | 17 | "NO FOUL!!" → "KHÔNG PHẠM LỖI!!" [778,468,979,675]: mép phải chữ chạm viền gai bubble; 2 chấm mực residue nhỏ bên trái chữ trong bubble | Overset nhẹ (chạm viền) + residue chấm mực | Nhẹ | Render hơi quá khổ; mask sót chấm mực | Re-render thu nhỏ/căn giữa; re-clean chấm mực nếu cần |
| 18 | 19 | Hộp đen "I CAN'T MOVE." → "MÌNH KHÔNG CỬ ĐỘNG NỔI." [450,582,1019,683]: chữ nhỏ lệch phải, nửa trái hộp trống; clean còn vệt smudge mờ giữa hộp (residue_regions retained_source_ink) | Hộp đen: chữ nhỏ/lệch + ghost smudge mờ | Nhẹ | Region hẹp lệch phải; clean hộp đen chưa phẳng tuyệt đối | Re-render căn giữa/phóng chữ; re-clean hộp đen cho phẳng nếu muốn hết smudge |
| 19 | 19 | SFX "!!" lớn bên trái mặt Ashito ≈[180,820,280,960]: clean xóa mất, không render lại | Mất SFX | Nhẹ | Mask/clean xóa SFX (không có text object tương ứng) | Re-clean preserve SFX hoặc render lại "!!" |
| 20 | 19 | Banner cuối "Ở CHƯƠNG SAU, TRANG MỞ ĐẦU IN MÀU KÈM THEO TIN TỨC CỰC KỲ LỚN. KHÔNG THỂ BỎ LỠ." [512,1896,1178,2048]: chữ nhỏ lệch phải trên screentone (gốc bold lớn trái); còn ghost icon lưỡi liềm mờ bên trái chữ | Chữ nhỏ/lệch + ghost icon mờ | Nhẹ | Region lệch phải; clean sót icon gốc | Re-render phóng chữ/căn trái; re-clean icon |
| 21 | 19 | Eo nối hai bubble "VÔ ÍCH RỒI."/"VỪA NÃY," ≈[1230,1010,1260,1050]: vệt/chấm mực đen nhỏ sót trên art tại điểm nối bubble (thấy trong clean + rendered) | Residue chấm mực | Nhẹ | Mask sót tại eo bubble | Re-clean điểm nối (gộp khi sửa #5) |

## SFX JP giữ nguyên chưa dịch (theo lát)

Chính sách hiện tại là preserve: các vùng dưới đây giữ nguyên nét SFX Nhật, không có bản VI. Ghi nhận để quyết định chính sách (giữ SFX gốc là lựa chọn phổ biến; chỉ tính là defect nếu muốn dịch SFX).

| Lát | Vùng preserve (x1,y1,x2,y2) | Ghi chú |
|---|---|---|
| 3 | [603,276,765,450], [334,438,435,504] | SFX lớn giữa-trên + SFX nhỏ cạnh bubble "CHẠY ĐI!" |
| 4 | [192,0,425,342], [539,337,751,635], [1059,332,1177,513], [493,508,608,590] | 4 SFX nửa trên trang |
| 6 | [903,261,1050,402], [798,1623,895,1935] | SFX dọc trên-phải + vùng panel tối dưới-phải |
| 7 | [347,0,545,216], [1119,321,1227,375], [469,1668,682,2003] | SFX trên + SFX lớn đáy giữa |
| 8 | [520,127,575,175], [385,1370,498,1445], [1062,1609,1252,1695], [175,1943,458,2018] | Toàn lát chỉ có SFX, rendered ≈ gốc (diff 158px) |
| 13 | [813,166,1039,347], [398,529,594,655], [666,713,783,845] | 3 SFX |
| 14 | (không detect) | SFX JP lớn "ウォォァ" trên + giữa-phải giữ nguyên art |
| 17 | [484,1353,751,1733] + SFX lớn không detect | SFX "ア" nhiều chỗ giữ nguyên |
| 18 | [1189,608,1397,929] | SFX dọc panel phải |
| 19 | [1188,361,1333,552] | SFX trên-phải (nét "ア" đôi) |

Ngoại lệ: SFX "!!" ở S19 bị clean **xóa mất** (defect #19) — không nhất quán với chính sách preserve.

## Lát sạch

- **Sạch hoàn toàn (không defect): lát 2, 9, 11, 12, 16.**
- Sạch trừ ghi chú nhẹ/SFX: lát 4 (chỉ SFX preserve), 5 (gạch nối #14), 13 (SFX + #16), 14 (chỉ SFX JP giữ nguyên).
- Lát 8: không thoại, chỉ SFX preserve — rendered trùng gốc, không art damage.

## Kiểm chứng các nghi ngờ đã loại trừ

- S9 ba bubble "CÁI... / CÁI QUÁI GÌ THẾ? / CÁI QUÁI GÌ THẾ?!" khớp gốc "WHAT... / WHAT THE? / WHAT THE?!" — không trùng lặp.
- S14 hai bubble "MÌNH LÀM ĐƯỢC! / Mình làm được!!" khớp gốc hai panel "I DID IT! / I DID IT!!" — không trùng lặp. "ASHI-TO!!" khớp gốc (hô tách âm tiết).
- S19 "MÌNH KHÔNG CỬ ĐỘNG NỔI." xuất hiện 2 lần (hộp đen + bubble cuối) khớp gốc lặp "I CAN'T MOVE." hai panel — không trùng lặp.
- S7 "Suzak" đúng nguyên văn EN gốc "USE SUZAK TO..." — không sai dịch.
- S10 vùng deferred [266,223,550,429] (missing_glyph_mask) là cận cảnh mắt, không có chữ — không mất thoại.
- S2 hai bubble "hai phút" là hai thoại gốc khác nhau ("TWO MORE MINUTES..." / "THERE'S ONLY... TWO MINUTES LEFT!") — không trùng.
- Diff số học: thay đổi ngoài text-region chỉ tập trung ở S3/S14/S17/S19 và đều giải thích được bằng bubble-mask rộng hơn region (S3, S14) hoặc defect đã liệt kê (S17 ghost, S19 art wash + chữ quá khổ). Không phát hiện viền bubble bị ăn ở lát nào khác ngoài S19.
- Số trang in "18" ở S19 bị clean xóa cùng vùng bubble trái — không đáng kể, gộp trong #3.
