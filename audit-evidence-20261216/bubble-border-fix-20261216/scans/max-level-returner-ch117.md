# Quét lỗi — Max Level Returner ch.117 (manhwa, 57 lát)

- Chapter id `8fcd491f`, dữ liệu `~/workspace/main-fresh-wt/data/` (raw sliced / processed / output).
- Cách quét: 15 sheet gốc|rendered (4 lát/sheet) xem toàn bộ 57/57 lát + crop full-res mọi vùng có thoại/residue/nghi ngờ (crop ở `/tmp/mlr117/`).
- Đánh số lát = số trang QA 1–57 (lát N ↔ `output/8fcd491f/page_{N-1:03d}.png`).
- **manual_lama_mask: KHÔNG có** — `find processed/8fcd491f -iname "*manual*"` = 0 file, không lát nào có. Mask hiện có nằm ở `processed/8fcd491f/masks/page_NNN/box_<id>.<hash>.png` (2 file/box). Lát 43 có `auto_clean_001_41.png` + clean_revision 2 (đã re-clean tự động 1 lần).

## Tổng kết số defect theo loại

| Loại | Số | Lát |
|---|---|---|
| Viền bubble bị ăn / mất bubble | 4 | 17, 28, 33, 50 |
| Title/logo chồng lớp hoặc tẩy dở | 2 | 5, 56 |
| SFX bị đọc thành thoại/shout | 2 | 22, 43 |
| Text nhân đôi (overset) | 1 | 53 |
| Mất nội dung credits (clean wipe) | 1 | 1 |
| Vệt clean sót / chạm glyph | 2 | 13, 4 |
| Mất thoại | 0 | — |
| Ghost EN/KR đọc được trong bubble | 0 | — |
| Dịch sai nghĩa phát hiện bằng mắt | 0 | — |

Tổng: **12 defect** trên 12 lát (lát 1 tính 1 defect chính + 1 ghi chú thẩm mỹ). 45 lát sạch.

## Bảng defect

| # | Lát | Vị trí | Loại lỗi | Mức độ | Cơ chế nghi ngờ | Cách sửa |
|---|---|---|---|---|---|---|
| 1 | 1 | 4 hộp link đáy trang credits (y≈1640–1867): discord.gg/asurascans, asurascans.com, patreon.com/venerableasura, paypal.me/AsuraScanlation | Mất nội dung: chữ bị tẩy trắng, hộp trống | Trung bình | Clean: 4 box có translation rỗng (skip) nhưng mask/clean vẫn chạy → xoá mực không render lại (đúng 4 residue rect app báo) | Restore gốc vùng links (re-clean mask rỗng / preserve) — không cần dịch |
| 2 | 5 | Logo title giữa lát (y≈560–1250) | Title chồng lớp: "MAX LEVEL" xám phẳng đè lên logo kim loại bị clean một phần ("Max" méo nét, "Level" còn chữ L kim loại + "LEVEL" phẳng bên cạnh); "Returner" nguyên. Số "117" bị re-render đổi style viết tay | Trung bình–cao | Detect tách logo thành fragment ("Max"/"Level"/"117"/"11") → mask/clean ăn một phần chữ kim loại → render chữ phẳng đè lên | Re-mask preserve toàn bộ logo + restore gốc vùng logo (bỏ render logo); re-clean đơn thuần không khôi phục được chữ kim loại |
| 3 | 13 | Chữ skill "BLADE ARMOUR" → "Giáp Lưỡi Kiếm" (y≈1677–1794) | Vệt bẩn nâu sẫm quanh chữ (quầng glow gốc sót sau clean) | Nhẹ–trung bình | Mask/clean phủ thiếu quầng sáng quanh glyph | Re-mask rộng hơn + re-clean + re-render |
| 4 | 17 | Bubble shout "KEUU...!" → "KHỰ...!" (box 463,206–888,522, phải-trên lát) | Viền bubble bị ăn gần hết: chỉ còn mảnh viền trên/phải/dưới, mất đuôi bubble, chữ trôi trên nền trắng | Cao | Mask ăn viền: box = khung bubble, CTD mask phủ cả viền → clean lấp trắng | Re-mask bảo vệ viền (mask chỉ glyph) + re-clean + re-render |
| 5 | 22 | Glyph ㅇ của SFX 아 (x≈588–694, y≈926–1148) | Chữ bịa "A...!" render trong lòng glyph SFX + clean đục lỗ hồng trong glyph (gốc glyph trống, không có chữ) | Trung bình | Detect/OCR đọc lòng glyph thành thoại → mask/clean đục lỗ → render | Bỏ box + re-clean restore glyph (mask rỗng); không cần dịch |
| 6 | 28 | Bubble shout "THIS IS THE END!" → "ĐÂY LÀ KẾT THÚC!" (trái-trên lát) | Viền bị ăn phía trái + trên-trái (mất gai trái, mất đoạn viền trên), chữ chạm mép; vệt trắng clean tràn xuống art dưới bubble | Trung bình–cao | Mask ăn viền (cùng họ lát 17/33) | Re-mask bảo vệ viền + re-clean + re-render |
| 7 | 33 | Bubble shout "KEUK!!" → "KHỰC!!" (box 38,232–355,488, trái-trên lát) | Viền trên bị ăn: mất viền trên + gai trái, chữ nằm trên miệng bubble hở | Cao | Mask ăn viền | Re-mask bảo vệ viền + re-clean + re-render |
| 8 | 43 | Glyph ㅇ của SFX 우 (box 110,2140–381,2466, dưới-trái lát) | Blob trắng "BỐP!" che glyph SFX; chấm đỏ residue nhỏ trong blob | Trung bình | SFX bị phân loại thành shout → mask/clean + render blob trắng | Reclassify box thành SFX skip + re-clean restore glyph |
| 9 | 50 | Bubble shout "KYAAAH!!" → "ÁAAAA!!" (trên-trái lát) | Viền trên bị ăn một phần: đoạn viền trên mờ/mất, mất gai trái-trên | Trung bình | Mask ăn viền (nhẹ hơn lát 17/33) | Re-mask bảo vệ viền + re-clean + re-render |
| 10 | 53 | Double-bubble dưới lát (box c7ed 0,1406–505,1789 + 68ca 126,1611–633,2033, hai box chồng nhau) | Text nhân đôi: bubble trên chứa trọn câu (gồm cả "CHÍNH LÀ LÒNG THƯƠNG XÓT VÀ SỰ TRẮC ẨN."), bubble dưới lặp lại đuôi "PHẢI VỨT BỎ ĐỂ SỐNG SÓT TRONG THẾ GIỚI VĨNH HẰNG, CHÍNH LÀ LÒNG THƯƠNG XÓT VÀ SỰ TRẮC ẨN." Gốc: trên = "THE FIRST THINGS... ETERNAL WORLD,", dưới = "WERE MERCY AND COMPASSION." | Cao | Dịch/render: 2 box chồng nhau cho 1 double-bubble, gán dịch trùng đuôi | Chia lại text cho 2 box (dưới chỉ giữ "CHÍNH LÀ LÒNG THƯƠNG XÓT VÀ SỰ TRẮC ẨN.") + re-render; không cần re-clean, không cần dịch mới |
| 11 | 56 | Logo cuối chương (y≈2826–3262) | Logo kim loại bị tẩy, thay bằng chữ thường "MAX LEVEL RETURNER"; còn mảnh residue logo (mảnh trên-trái + chóp nét dưới) | Trung bình | Mask/clean logo + render chữ thường, clean sót mảnh | Restore logo gốc (preserve, bỏ dịch logo) — ưu tiên hơn re-clean sạch mảnh |
| 12 | 4 | Đáy lát, glyph 다 thứ ba của SFX 타다다 | Vệt trắng nhỏ chạm mép dưới glyph | Nhẹ | Clean chạm glyph ở mép lát | Re-clean mask rỗng vùng đó (restore gốc) |

### Ghi chú thẩm mỹ (không tính defect chính)
- Lát 1: title "MAX LEVEL RETURNER" + tên credits bị re-render font thường, mất hiệu ứng phát sáng/neon gốc. Đọc được, không sai nội dung.
- Lát 56: khối copyright Hàn được dịch gộp thành 1 đoạn VI (tên phiên âm) — đọc được, layout khác gốc.

## Đối chiếu defect đã biết trước (QA cũ)

| Đã biết | Kết quả xác nhận bằng mắt |
|---|---|
| Lát 5 title chồng lớp | **Đúng** (defect #2) |
| Lát 17 + 33 viền bubble bị ăn | **Đúng** (#4, #7) — và phát hiện thêm cùng họ ở **lát 28, 50** |
| Lát 22 chữ lọt trong SFX | **Đúng** (#5) — chữ là bịa (gốc không có), kèm lỗ clean trong glyph |
| Lát 43 blob "BỐP!" | **Đúng** (#8) |
| Lát 54 text nhân đôi hai bubble | **Không còn trên output hiện tại**: lát 54 hai bubble đúng hai nửa câu, viền nguyên, không ghost (2 residue rect app báo là false positive). Nhân đôi thật nằm ở **lát 53** (#10) |
| Lát 56 logo cuối tẩy dở | **Đúng** (#11) |

## Kiểm tra âm tính (đã soi, không lỗi)

- **Mất thoại: 0.** Mọi bubble EN đều có bản dịch VI; các lát không thoại đều là SFX/action.
- **Ghost EN/KR đọc được trong bubble: 0** trên toàn chapter.
- Residue rect app báo ở lát 14, 16, 26, 54: false positive — SFX Hàn giữ nguyên đúng chính sách thing-sound (콰/부/아...), không phải ghost.
- SFX Hàn giữ nguyên toàn chapter đúng chính sách; watermark ASURASCANS.COM giữ nguyên.
- Lát 57 (thẻ tuyển dụng Asura, EN nguyên vẹn): scanlator card chưa xử lý — ghi nhận, không tính defect; giữ hay bỏ là quyết định của chủ.

## Danh sách lát sạch (45 lát)

2, 3, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25, 26, 27, 29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 51, 52, 54, 55, 57

(Lát 57 sạch theo nghĩa không defect thị giác; nội dung EN scanlator giữ nguyên như ghi chú trên. Lát có defect: 1, 4, 5, 13, 17, 22, 28, 33, 43, 50, 53, 56.)

## OPEN

- Họ lỗi viền bubble bị ăn (4 lát: 17/28/33/50) là họ lớn nhất — sửa gốc ở mask (bảo vệ viền) sẽ diệt cả họ; sửa từng lát bằng re-mask + re-clean + re-render.
- Lát 53 cần chia lại text 2 box trước re-render (dịch đã có, chỉ cắt đúng phần).
- Lát 1/5/56: quyết định giữ logo/links gốc (restore) hay chấp nhận chữ thường — cần lệnh của chủ trước khi sửa.
