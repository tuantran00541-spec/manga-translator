# DS1214 free TokenRouter — read showcase + /persistent test dài — 2026-12-29

User đổi từ Qwen4 (hết free) sang `deepseek/deepseek-v4.1-flash-1214-free` qua TokenRouter. App thật `feat-project` `758525866`, main nguyên `25cd5b8ea`. Không sửa code, không commit. Video một mạch không cắt ghép 23:50 (1280×800 gốc, bản giao 960×600/10fps 3,0MB vì quota workspace): phần 1 read showcase read-only trên checkout thật, phần 2 `/persistent on` + task sửa 4 bug full access trong workspace cô lập.

Transport: server wrapper inject surrogate `custom.tokenrouter` (app pinned transport không qua được proxy VM); UI/session/tool/gate đều app thật. Reasoning effort low, max_tokens 8192. Retry 429 backoff ở wrapper, ghi đủ attempts trong metrics.jsonl.

## Số đo tổng

| Phần | Request | Attempts (429) | Tool call | Prompt | Completion | Cached | Cache-hit | Latency model tổng | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Read showcase | 7 | 13 (6) | 25 read | 119.500 | 7.732 | 91.264 | 76,4% | 194,8s | 346,9s |
| Persistent | 38 | 53 (15) | 35 (create 32, write 2, read 1) | 427.159 | 9.122 | 403.456 | 94,5% | 577,0s | 880,8s |
| Tổng | 45 | 66 (21) | 60 | 546.659 | 16.854 | 494.720 | 90,5% | 771,8s | ~20,5 phút |

Latency/request median: read 22,1s, persistent 12,3s, tổng 14,3s. 429 TokenRouter free là chi phí wall lớn nhất: 21/66 attempts.

## Phần 1 — DS1214 múa read

25 lần `read` trong 6 request có tool (4, 7, 3, 2, 5, 4 call/request — bắn song song ác), 19 ok / 6 fail. Phủ đủ dạng: `all app/agent -tests -*.png` (99 file), `outline` session_loop (66 symbol), search symbol, nhiều file một call, lát `[start:end]`, đuôi `[-80:]`, search persistent/READ_ONLY. Lỗi cú pháp: 0. Hai query yếu: `outline app/agent/main.py` (file không tồn tại, trả not-found đúng thiết kế) và `search access mode persistent` (chuỗi liền 0 match) — model tự sửa bằng query khác.

Web fail 6/6 không phải lỗi model/cú pháp: `web https://example.com`, http, www, `find:title`, example.org và web search đều bị chặn hostname resolve ra IP non-public 198.18.143.x (SSRF guard + DNS VM). Model báo đúng là không lấy được tiêu đề, không bịa.

Grounding: final kèm file:dòng khớp code thật — dispatch `_tool_read` `app/agent/tools.py:871`, nhánh all/outline/search/web `:880-894`, read-only `session_config.py:573-583`, `session_commands.py:475-476`, browser read-only `browser.py:252-254`. Không thấy khẳng định sai trong final.

## Phần 2 — /persistent test dài

Task: sửa 4 bug cố ý (`mul` cộng thay nhân, `mean` sai mẫu, `maximum` lấy nhì, `count_words` lệch 1), `check_all.py` phải in PASS all.

- Model đọc, tự tạo subagent phân tích, write sửa (1 write fail rồi write lại ok), chạy check PASS, báo xong.
- Gate persistent ép vòng verify 1/3. Model recheck bằng `create` chạy `check_all.py` + grep BUG lặp lại **30 tool call trong một vòng verify** trước khi ra `PERSISTENT_VERDICT: PASS`. Gate nhận PASS: status pass, round 1/3, reason `check_all.py → PASS all (exit 0), grep BUG không còn marker`.
- Verify độc lập sau run: `python3 check_all.py` → PASS all, grep BUG sạch. 4/4 bug sửa đúng.

### Điểm dở / chống loop

Vòng verify thành công nhưng **loop recheck intra-round là thật**: 30 lần create gần như cùng lệnh trong một vòng, tốn phần lớn 38 request/427k prompt của phần persistent. Chống loop hiện tại chỉ chặn ở biên verdict (fingerprint no-progress, max 3 rounds, budget 250k spent token/1800s — `session_loop.py:897-908`), không chặn lặp tool giống nhau trong một vòng. Spent tính uncached+completion (`session_commands.py:242-243`) nên cache-hit 94,5% làm budget 250k rất xa. Đề xuất: fingerprint tool-call+output trong vòng verify, trùng N lần thì ép verdict hoặc cắt.

Thêm: model dùng `create` (code chạy tools.run_command) thay vì run_command trực tiếp, và create tự giữ thành tool (`verify_round`, `final_evidence`...) — chạy được nhưng vòng vo.

## Obstacles / OPEN

- VM reset giữa chừng xóa bản quay đầu + /tmp; đã quay lại trọn vẹn. Quota workspace Errno 122: video nén 960×600/10fps, browser cài ở `~/.cache/ms-playwright` ngoài quota.
- Read web chưa chứng minh được trên VM này vì DNS non-public + SSRF guard; cần môi trường egress thật để gate dạng web.
- Chưa fix chống loop intra-round (lệnh là test/showcase, không sửa code).
- 429 free tier: 21 lần, retry backoff cứu được cả 45 request, không request nào chết.
