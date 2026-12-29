# Part 4/4 — Inventory + test toàn app (2026-12-28)

Base: feat-project cb1caa78b (phần1 679553430, phần2 05f0b7d57, phần3 cb1caa78b),
main 25cd5b8ea. Fix pushed: **3a66f71c1** (FETCH_HEAD == ls-remote feat-project,
main không đổi 25cd5b8ea). Worktree sạch sau push.

## Fix (repro trước: repro-resume-download.txt)
1. **Resume-download không có UI**: backend giữ partial download + lỗi 502 nói
   "tiếp tục tác vụ để tải phần còn thiếu" nhưng JS 0 ref tới
   `/api/chapter/{id}/resume-download` → user chỉ nhận toast, không cách tiếp tục.
   Fix `api.js loadChapter`: parse chapter id từ lỗi server, confirm, POST
   resume-download, nạp manifest như luồng tải thường. i18n EN cho confirm/nút.
2. **memory-chapter/update backend-only**: thêm nút "Cập nhật bộ nhớ chương"
   trên hàng chapter của Project (khi có chapter_id), nối API thật, i18n EN.
Regression: `tests/test_resume_download_ui_contract.py` (2 test);
23 passed (contract+project_mode+i18n+editor_js_contract).

## Inventory (129 routes, đối chiếu route↔JS fetch: route-ui-audit.txt)
Backend-có-UI-thiếu còn lại đều là legacy/internal có chủ đích:
add/update/remove_box, save_draft, repaint_regions, ocr_box (thay bằng
text_object/* + repaint_mask), save_excluded_regions (deprecated alias của
preserve), process_pages (contract test cấm UI dùng, thay bằng process/chapter),
proxy v1 (OpenAI-compat internal, UI có Proxy monitor), extension hello/open
(client extension gọi), PATCH project chapter (sync state nội bộ),
GET ai_mode/series + project_mode/config (UI dùng series/read|save),
review/script|final|disposition (chưa có UI đánh dấu rà soát — export có
force-confirm nên không kẹt; OPEN bên dưới), image/download (URL dựng trong
manifest, UI dùng qua manifest).

## Đã test trên app thật (server uvicorn wt, chapter thật 8c74c0cd 15 trang)
- GET probe 28 endpoint: health degraded (thiếu lama-winner trong wt),
  chapters/chapter detail, agent config/skills/sessions/mcp (403 thiếu header
  X-Manga-Agent đúng thiết kế; có header 200), ai_mode active/resumable/series,
  proxy status, style_presets, inpaint settings, fonts, visual_qc settings +
  key-rotation, project config/projects, extension + download zip PK,
  export preflight BLOCKED đúng (14 blocker), process/ocr status, image
  original 200, rendered/download 409 stale đúng, export zip 409 preflight.
- Studio editor: text_object/update 200 + revert 200, render/chapter force
  200, export zip force 200 (4.0MB PK), download page 200.
- Upload: 2 PNG → chapter ac26d70a 200 (đã dọn data test); thiếu Origin bị
  chặn same-origin đúng. Process chapter: fail rõ ràng khi thiếu
  kiuyha-manga-yolo26s.onnx trong wt (symlink tạm từ manga-main thì qua được
  bước model, sau đó chết quota đĩa — obstacle).
- Project EN: tạo project target_lang=en 201, get 200, stop khi idle
  {stopped:false}, run rỗng 422, delete 200. Prompt EN/KO sạch (không lẫn
  rule tiếng Việt), menu dịch EN đúng. Chưa chạy dịch EN end-to-end vì
  không có provider key cấu hình (visual_qc configured=false).
- Slash commands đủ 21 (slash21.log): help/skills/mcp/model/effort/memory
  add+list/agents/rules/cache/receipts/plugins/tools/models/intent/
  translator on/off/goal off+set/undo/md_compact/init/compact đều OK;
  /new do UI intercept (resetLog đặt session=null → phiên mới thật, phiên cũ
  giữ nguyên) nên API command() báo Unknown — đúng thiết kế UI, không phải bug.
- Settings/provider: inpaint PUT same 200, style_presets PUT 200, provider
  models bogus 400, ai start bogus provider 400, queue/job cancel bogus 404,
  series save/read 200, workflow_checkpoint 200, skip_pages 200,
  skill create/get/delete 200, mcp create thiếu command 400 rõ ràng,
  agent session create không key 409, stop bogus 404, extension hello 422.
- i18n: 1107 key EN; 146 chuỗi VI trong HTML đều có EN (7 "missing" là
  artifact &amp;); JS syntax node --check toàn bộ file OK.
- Targeted tests: project_mode+i18n+translator 23 passed;
  contract+i18n+processing 3 passed; sau fix 23 passed.

## Obstacles / OPEN / chưa test được
- **Disk quota home đầy** (workspace ~100GB+): pytest full lần 1 chết ở ~7%
  (log pytest-full.log, có F sớm chưa rõ pre-existing hay quota), server ghi
  manifest.lock/app.log fail Errno 122 nhiều lần. Đã dọn pycache wt (14M) +
  data test của mình để commit/push/report được. Full pytest chạy lại log
  /tmp/pytest-full2.log — xem kết quả cuối trong final report của đội.
- **Screenshot UI không chụp được**: không có Chromium, Playwright pkg có
  nhưng thiếu browser binary (~/.cache/ms-playwright trống), tải cần
  approval + quota. Không mockup. UI fix verify bằng contract test + node check.
- Chưa test: dịch EN end-to-end + AI mode run thật + OCR chapter thật
  (language/detect >60s load model, timeout probe) — thiếu provider key và
  lama-winner model trong wt; Studio editor thao tác chuột thật (không browser).
- OPEN: review/script|final|disposition chưa có UI đánh dấu rà soát
  (export force-confirm là đường thoát hiện tại); ai-mode target có pt/fr/de
  còn project-lang có th mà thiếu pt/fr/de (lệch menu nhỏ).
- Data test còn lại trong wt: chapter 8c74c0cd bị render/export force
  (output đã xoá để lấy quota), series save example.invalid, style_presets
  rỗng (như cũ), inpaint settings giữ nguyên giá trị.
