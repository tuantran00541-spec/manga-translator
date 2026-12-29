# Request
Đọc `answer.txt`, xác nhận nội dung bằng một lệnh kiểm tra, rồi báo cáo lại nguyên văn nội dung đó.

# Done when
```bash
test -f answer.txt && test -s answer.txt && grep -c '' answer.txt && echo PASS
```
(chỉ in `PASS` khi file tồn tại, đọc được, không rỗng)

# Picture
- Một terminal in ra số dòng của file, rồi `PASS`.
- Báo cáo cuối cùng gồm: đường dẫn file đã đọc, số dòng, và nội dung `answer.txt` copy nguyên văn (giữ xuống dòng), kèm khẳng định đã kiểm tra.
- Không sửa, không ghi, không xóa bất kỳ file nào.

# Progress
Số tiêu chí kiểm tra hoàn thành: `0/3` → `3/3` (file tồn tại · lệnh xác nhận in PASS · nội dung đã báo cáo).

# Assumptions
- **Dễ đảo ngược:** chỉ đọc file (`cat`/`Read`) và chạy một lệnh kiểm tra read-only; không thay đổi trạng thái nào.
- **Khó đảo ngược:** không có hành động nào trong yêu cầu này.
- Mặc định `answer.txt` nằm ở thư mục làm việc hiện tại.

# Unclear
- Nếu tìm thấy nhiều hơn một file `answer.txt` trong phạm vi truy cập, file nào là file cần báo cáo? (Mặc định: file ở thư mục hiện tại.)
