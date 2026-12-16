# Brief cho DeepSeek 1214 (Claude Code) — dò lỗi vòng 2 trên các chapter đã dịch

Bạn là thợ dò lỗi độc lập vòng 2. Một đội chẩn đoán khác đã quét 4 chapter và đang sửa lỗi viền bubble. Nhiệm vụ của bạn: kiểm chứng độc lập danh sách lỗi của họ và mò tiếp những gì họ có thể đã bỏ sót. KHÔNG sửa code, KHÔNG sửa chapter — chỉ dò và báo cáo.

## Dữ liệu đầu vào (đọc trước khi dò)
- Danh sách lỗi của đội chẩn đoán: ~/workspace/bubble-border-fix-20261216/scans/ (4 file: star-supreme-ruler-ch27.md, aoashi-ch404.md, max-level-returner-ch117.md, moonlight-act-ch50.md)
- Số gate của fix viền: ~/workspace/bubble-border-fix-20261216/gate/gate.json và gate3.json (survival viền trước/sau từng bubble)
- Chapter đã dịch:
  - Star of a Supreme Ruler ch.27 + Aoashi ch.404: ~/workspace/chapter-overnight-20261215/ (PDF trong pdfs/, dữ liệu chapter trong chapters/)
  - Max Level Returner ch.117 + Moonlight Act ch.50: ~/workspace/chapter-random-20261215/
- Scratch của đội: ~/workspace/bubble-border-fix-20261216/scratch/ và work/

## Việc phải làm
1. Đọc kỹ 4 file scans của đội. Ghi lại từng defect họ đã liệt kê (lát, loại, mức).
2. Tự mở ảnh rendered của từng chapter (dùng công cụ Read trên file ảnh PNG/JPG; xem theo lát/trang) và dò độc lập các loại lỗi sau:
   - Bubble mất viền / mất hẳn bubble / chữ trôi không khung
   - Mất thoại (bubble gốc có chữ mà bản dịch thiếu)
   - Ghost chữ gốc EN/JP/KR còn đọc được
   - Chữ tràn bubble (overset), chữ chạm/sát viền, chữ chồng nhau, chữ trùng lặp
   - SFX dịch sai hoặc SFX bị đọc thành thoại; thoại bị đọc thành SFX
   - Chữ đặt sai bubble (chia text sai giữa 2 bubble)
   - Credits/logo/quảng cáo chưa dịch
   - Lỗi dịch nghĩa rõ ràng (đối chiếu gốc khi đọc được)
3. Đối chiếu 2 danh sách:
   - Lỗi đội đã bắt mà bạn xác nhận đúng → đánh dấu CONFIRMED
   - Lỗi đội liệt kê mà bạn thấy không phải lỗi (false positive) → nêu bằng chứng
   - Lỗi MỚI đội bỏ sót → liệt kê đầy đủ: chapter, lát/trang, vị trí, loại, mức độ, mô tả, đường sửa đề xuất
   - Kiểm tra thêm: gate số học của đội (gate3.json) có lát nào survival còn thấp sau fix không; lát nào đội đánh dấu "nhẹ" mà thực tế nặng hơn không.
4. Ưu tiên các lát đội chưa nhắc tới — đó là nơi lỗi sót thường nằm. Xem hết mọi lát của Star ch.27 (74 lát) và MLR ch.117; Aoashi + Moonlight xem tối thiểu các lát đội đã flag + mẫu ngẫu nhiên 1/3 số lát còn lại, ghi rõ lát nào đã xem.

## Đầu ra (bắt buộc)
Viết file ~/workspace/bubble-border-fix-20261216/scans-1214/ADDENDUM.md gồm:
- Bảng CONFIRMED / FALSE-POSITIVE / NEW-DEFECT theo từng chapter
- Với mỗi NEW-DEFECT: lát, loại, mức, mô tả cụ thể, đường sửa đề xuất
- Danh sách lát đã xem thực tế từng chapter (trung thực, không ghi lát chưa mở)
- Nhận xét ngắn về fix viền của đội dựa trên gate3.json: cơ chế họ nêu (mask tràn viền khi tắt rim guard + manual mask phủ bubble) có khớp bằng chứng bạn thấy không

Báo cáo cuối trong chat: headline + số NEW-DEFECT từng chapter + 3 lỗi mới nặng nhất. Không sửa file chapter, không chạy server, không gọi API dịch. Chỉ đọc và ghi ADDENDUM.md.
