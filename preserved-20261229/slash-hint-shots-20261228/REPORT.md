# Hint lệnh `/` Chaos EN/VI — 2026-12-28

- Branch `feat-project`, SHA verify live `git ls-remote`: `aa0c2d8e58feff37aa6decba86bfcd729e640bd2` (main nguyên `25cd5b8ea`).
- App thật từ bản export sạch commit đã push (`git archive`), uvicorn port 8232, Chromium headless CDP viewport 1440×900, tab Chaos, gõ thật `/` rồi `/trans` vào composer, EN trước VI sau. Không mockup.
- DOM hint dump: `hints-dom.json`; script `shoot.py` (+ `shoot2.py` quét nốt lệnh bị cap).

## Verdict: EN không dính tiếng Việt ở mô tả lệnh

Quét DOM `#agent-hints` + eye-check full-resolution:

- EN gõ `/`: 16 dòng hiện (cap hiển thị 16/21, cuộn được), mô tả toàn tiếng Anh: `/help` "List commands", `/compact` "Compact the conversation…", `/md_compact` "Session MD: … (word threshold, default 524k)", `/effort` "Set reasoning effort: /effort default|low|medium|high|max", …
- EN gõ `/trans`: 1 dòng `/translator` "Toggle Manga Translator app-only mode: /translator [on|off]".
- 5 lệnh bị cap 16 che đã quét riêng bằng prefix `/pl /to /mod /in`: `/plugins`, `/tools`, `/models`, `/intent` (+`/translator` ở trên) mô tả EN sạch. Đủ **21/21** lệnh không dính tiếng Việt khi EN.
- VI gõ `/`: mô tả tiếng Việt đúng ("Xem các lệnh", "Tóm gọn hội thoại…"); VI `/trans`: "Bật/tắt chế độ chỉ điều khiển app Manga Translator…".

Ảnh: `en-slash.png`, `en-trans.png`, `vi-slash.png`, `vi-trans.png` (+ `en-pl/to/mod/in.png` cho 5 lệnh còn lại).

## Lỗi nhỏ ngoài hint (đã biết từ vòng chụp UI trước)

- VI sidebar Chaos vẫn lẫn tiếng Anh "Workspaces / No sessions yet." — ngoài mô tả lệnh, chưa sửa (chưa có lệnh fix riêng).
