# Video Qwen4 FPT chat thật với harness — 2026-12-28

- App: `feat-project` `0d7eee8fb`, main nguyên `25cd5b8ea`.
- Model: `Qwen4-35B-A3B` qua FPT `token-api.fpt.ai`, chat thật trong Chaos UI.
- Video: một mạch không cắt ghép, 1440×900 gốc, bản giao 1152px/15fps để qua quota workspace; thời lượng khoảng 9 phút 30 giây.
- Overlay nhỏ góc phải là nhãn mốc quay, không phải UI app.
- Transport: app pinned transport không qua được Muse surrogate proxy trên VM, nên server wrapper inject transport urllib qua proxy FPT; UI/session/tool/browser vẫn app thật. Không lộ key/password thật.
- Workspace test cô lập `/tmp/qwen4-video/ws`, home/store cô lập; không paid chapter run.

## Số đo
- 40 request Qwen4 FPT.
- Prompt tokens: 299.231; completion: 11.176; cached: 191.488 (64,0% prompt).
- Tổng latency model: 176,2 giây.
- Tool calls: browser 10, read 7, run_command 2, write 1, create 1, read_file 1, goal_done 1.
- Cost: FPT lane test/free theo cấu hình hiện tại, app không trả cost USD; không claim $0 tuyệt đối ngoài lane này.

## Mốc video
00:04 mở app · 00:07 Import · 00:10 Project · 00:13 Chaos · 00:16 model · 00:20 slash · 00:24 /help · 00:45 /browser · 00:56 chat+read · 01:16 read outline/search/slice/multi · 01:35 write+verify · 01:54 command card · 02:10 read-only · 02:44 full access · 03:17 browser chained · 04:01 diff · 04:24 image · 04:36 shot · 05:18 live · 05:29 logout · 06:01 subagent/create · 06:25 /tools · 06:36 /agents · 06:47 /cache · 06:58 /receipts · 07:09 session MD · 07:20 translator · 07:41 queue/stop · 07:59 resume · 08:10 compact · 08:30 recall · 08:42 EN/light · 08:48 dark · 08:53 settings · 09:00 project · 09:04 kết thúc.

## Kết quả thật
- Read một cửa: model đọc workspace, outline/search/slice/multi, tổng data = 100.
- Write một cửa: `result.txt` = `QWEN4_HARNESS_OK total=100`, read verify PASS.
- Command card: `command-card-ok 42`.
- Read-only: write không expose, `forbidden.txt` không được tạo; model không vòng.
- Browser chained một call: open local test page, type `Tin`, click Submit, snap → `clicked Tin`; password luôn `***`, không lộ.
- Same-URL diff: `+ changed state`, `- clicked Tin`.
- Browser shot: capture OK, temp image auto-cleaned; model không nhận pixel để mô tả trực tiếp.
- Browser live/text/image/local/logout đều quay thao tác; live là mode toggle trong headless recording, không có cửa sổ Chrome riêng hiện trong video.
- Subagent/create: create gọi thật, subagent read-only trả tổng 100, main verify khớp `result.txt`.
- Queue/stop/resume: gửi câu dài, xếp hàng câu 2+2, stop, hỏi lại → còn phản hồi, 2+2=4.
- Compact/session MD: compact chạy, recall 4 ý đúng; session MD có segment/compact file.
- i18n VI/EN, light/dark, settings/project/translator on/off đều quay.

## Lỗi/giới hạn thấy trong video
1. Model catalog FPT trả 502 ba lần (`/api/visual_qc/providers/fpt/models`); model đã preset nên chat vẫn chạy.
2. Browser console error của trang test không hiện trong snapshot; model báo không có console error dù trang cố tình `console.error`.
3. Shot cleanup trước khi model thấy pixel: capture thành công nhưng mô tả ảnh chỉ dựa snapshot.
4. Read-only chặn ở tầng không expose tool, nên không có error string hệ thống để model báo.
5. Queue: câu dài có thể đã chạy một phần trước stop; video chứng minh stop/resume phản hồi, không chứng minh queue semantics sâu.
6. Health app degraded vì thiếu `lama-winner-a125-opset18.onnx` trong worktree; không ảnh hưởng chat/harness, không chạy chapter.
7. Quota workspace sát trần: bản MP4 giao đã nén 1152px/15fps; bản gốc WebM 39MB ở `/tmp` không bền.

## Obstacles / OPEN
- Chưa test auth thật/CAPTCHA/upload/download/DNS rebinding/profile cookie thật.
- Chưa test chapter translation trong video theo lệnh không paid chapter run.
- Cần dọn quota workspace nếu muốn giữ video gốc 1440×900 trong workspace.
