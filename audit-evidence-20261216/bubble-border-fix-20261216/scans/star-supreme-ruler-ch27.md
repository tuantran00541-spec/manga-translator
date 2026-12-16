# Quét lỗi Star of a Supreme Ruler ch.27 (chapter 096c90b2, manhwa, 74 lát)

- Quét 2026-12-16: sheet gốc|rendered 4 lát/sheet, xem hết 74/74 lát + đối chiếu audit số học viền (border survival từng bubble) + crop full-res các lát defect.
- Đánh số lát = page index 0-based (lát N ↔ page_{N:03d}.png).
- Chính sách SFX: SFX Hàn (팍, 콰...) giữ nguyên đúng chính sách thing-sound của app — không tính defect, trừ SFX bị đọc thành thoại.

## Defect viền bubble / mất bubble (cơ chế A: mask CTD tràn viền khi manhwa tắt rim guard; cơ chế B: manual mask phủ cả bubble)

| Lát | Mức | Ghi chú |
|---|---|---|
| 2 | Nặng | Bubble mất hẳn, chữ VI trôi không khung (manual mask hình chữ nhật phủ cả bubble; survival 0.206) |
| 10 | Trung | Viền bị ăn (survival 0.846, sector 0.322) |
| 15 | Nhẹ | Viền mỏng mất đoạn (survival 0.992, sector 0.875) |
| 16 | Trung | 2 bubble: viền trái/trên bị ăn, chữ chạm mép |
| 23 | Nhẹ | Gai trên bubble "ÔÔÔ!" bị ăn |
| 24 | Trung | Audit: mask∩viền 312px, rim guard bị reject (inside_share 0.669) |
| 32 | Nhẹ | Viền bị ăn nhẹ (survival 0.961) |
| 33 | Trung | Viền phải bubble dưới bị ăn, chữ nằm ngoài khung |
| 34 | Trung | Mất đoạn viền trên bubble dưới (sector 0.01) |
| 35 | Nhẹ | Viền bị ăn nhẹ |
| 49 | Nặng | Bubble mất hẳn (manual; survival 0.066) |
| 51 | Trung | Viền bị ăn (survival 0.545) + chữ tràn đáy bubble dưới |
| 67 | Nặng | Bubble mất hẳn "NÀY CÔ NƯƠNG!" (survival 0.61, sector 0) |
| 68 | Nặng | Bubble mất hẳn "CHÚ ƠI!" + 2 bubble viền mỏng (survival 0.528) |
| 69 | Nhẹ | Manual mask, viền bị ăn nhẹ |

## Defect khác

| Lát | Loại | Mức | Chi tiết | Đường sửa |
|---|---|---|---|---|
| 0 | Credits chưa dịch | Trung | Trang credits Asura EN nguyên vẹn (title + nhãn TRANSLATOR/PROOFREADER...) | Dịch nhãn + title (repaint + text object), giữ tên riêng |
| 37 | Chữ EN sót | Nhẹ | "HAHAHAHA~!" giữ nguyên EN | Sửa text object → "HA HA HA~!" |
| 42 | Trùng lặp + chia text sai | Trung | Bubble trên chứa cả "HAHAHAHA~!", bubble dưới lặp "LẠI NỮA! HAHAHAHA~!"; gốc: trên="YOU WILL NEVER FALL AGAIN!", dưới="HAHAHAHA~!" | Chia lại text 2 object + re-render |
| 51 | Overset | Trung | Chữ bubble dưới tràn khỏi đáy bubble | Thu font/căn lại + re-render |
| 53 | Chữ sát viền | Nhẹ | Khối chữ đặc, chạm viền | Thu font nhẹ + re-render |
| 19, 70 | SFX EN sót | Nhẹ | "Clang..." EN của scanlator giữ nguyên | Giữ theo chính sách SFX hoặc dịch "XOẢNG..." — quyết định: dịch |
| 73 | Quảng cáo tuyển dụng EN | Nhẹ | Thẻ Asura EN nguyên vẹn | Dịch dòng chữ chính, giữ Asura.gg/discord |
| nhiều lát | Watermark ASURASCANS.COM | Nhẹ | Watermark scanlator còn trên art | OPEN (không sửa hàng loạt; manual mask đã gỡ một phần) |

## Kiểm chứng âm tính

- Mất thoại: 0 (mọi bubble EN có VI tương ứng; đối chiếu từng lát).
- Ghost EN đọc được trong bubble: 0 ngoài các mục trên.
- Lát 61/62 lặp câu "CẢM GIÁC NHƯ ĐÃ HƠN MỘT NĂM RỒI." khớp gốc lặp echo — không phải trùng lặp lỗi.
