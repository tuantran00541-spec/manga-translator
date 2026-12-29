# Ảnh giao diện app thật — 2026-12-28

- Branch: `feat-project`, SHA verify live qua `git ls-remote`: `aa0c2d8e58feff37aa6decba86bfcd729e640bd2` (main nguyên `25cd5b8ea`).
- Chụp từ bản export sạch của commit đã push (`git archive`), không chụp worktree đội render đang sửa dở (`app/render/page_renderer.py`, `text_renderer.py` đang dirty).
- App thật FastAPI/uvicorn port 8231 + Chromium headless CDP, viewport **1440×900**, click thật từng route và nút VI/EN.
- Ảnh: `vi-home/import/project/chaos/settings.png`, `en-home/import/project/chaos/settings.png` (10 ảnh).

## Eye-check full-resolution

- Không tràn ngang ở cả 5 view EN (scrollWidth = clientWidth = 1440); câu chữ cô đọng, nút không vỡ dòng.
- EN sạch tiếng Việt: quét ký tự tiếng Việt trong body text cho 0 ở Home/Project/Chaos/Settings, 1 ở Import (chữ "ệ" trong "Vietnamese" là false positive của regex — ảnh EN Import không còn tiếng Việt).
- Project VI/EN: mô tả 2 dòng gọn, form thẳng hàng; phần dưới fold có scrollbar dọc, bình thường.
- Chaos: 4 thẻ gợi ý gọn, composer dưới cùng không che nội dung.
- Settings: drawer mở đúng, danh sách provider cuộn được, nút Edit/Delete rõ.

## Lỗi nhỏ thấy được

- VI Chaos còn lẫn tiếng Anh: "Workspaces", "No sessions yet." trong sidebar.
- VI Settings còn nút "Edit / Delete" tiếng Anh (EN thì đúng).
- Home trống nhiều khoảng trắng vì bản export không có dữ liệu chương gần đây — trạng thái rỗng, không phải lỗi layout.
- Server log cảnh báo thiếu `models/lama-winner-a125-opset18.onnx` trong bản export (model không nằm trong git archive); không ảnh hưởng giao diện chụp.
