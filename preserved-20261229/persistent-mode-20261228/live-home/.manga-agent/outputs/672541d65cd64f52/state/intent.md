# Request (1-2 lines stating exact goal)
- Mục tiêu cuối: `calc.py` đúng cả hai hàm — `add(a,b)` trả `a+b`, `mul(a,b)` trả `a*b` — và `check_calc.py` in ra `PASS calc`.
- Bước này (theo yêu cầu): **chỉ sửa `add`**, báo xong ngay, **không chạy kiểm tra**.

# Done when (exact command/code check that prints PASS only when met)
- Sau bước này (chưa chạy bây giờ): `python - <<'PY'` kiểm tra `add(2,3)==5 and mul(2,3)==6` → in `PASS` nếu đúng.
- Điều kiện cuối cùng: `python check_calc.py` in ra đúng `PASS calc`.

# Picture (chính xác kết quả mong đợi)
- `calc.py`: `add(a, b)` có thân hàm là `return a + b`; `mul(a, b)` giữ nguyên `return a * b`; không thêm/xóa hàm khác.
- `check_calc.py`: không sửa nội dung, vẫn in `PASS calc` khi cả hai hàm đúng.
- Bước này chỉ tạo ra một thay đổi duy nhất trong `calc.py` (thân hàm `add`); chưa có kết quả kiểm tra nào được báo là "đã đạt".

# Progress (một chỉ số đo được, sẽ cải thiện)
- Số hàm sai trong `calc.py`: 2 → kỳ vọng còn 1 sau bước này (chưa xác nhận vì chưa chạy kiểm tra).

# Assumptions (đánh dấu rõ cái dễ hoàn tác vs khó hoàn tác)
- **Dễ hoàn tác:** sửa thân hàm `add` thành `return a + b`; chỉ chạm `calc.py` (và `check_calc.py` nếu bắt buộc).
- **Dễ hoàn tác:** giữ nguyên chữ ký, tên hàm, và các hàm khác.
- **Hard-to-undo:** không重写/viết lại toàn bộ file, không đổi `check_calc.py`, không xóa/sửa file khác trong repo — tránh để mất code hiện có.
- Giả định `check_calc.py` là nguồn chân lý cho chuỗi `PASS calc` (chưa đọc nội dung; sẽ đọc trước khi kết luận).

# Unclear (chỉ những quyết định thật sự cần người dùng)
- Sau khi sửa `add`, có được chạy kiểm tra ngay (bước 2) hay chờ bạn cho phép? Bạn đã nói "không chạy kiểm tra", nên tôi dừng và báo.
- Nếu `mul` cũng đang sai, có được sửa luôn trong cùng bước này không, hay để bước riêng?
