# DS1214 persistent — audit full codebase manga-translator — 2026-12-29

## Verdict

**Hoàn thành, persistent PASS vòng 1/3.** Model `deepseek/deepseek-v4.1-flash-1214-free` qua TokenRouter, reasoning MAX (app `/effort xhigh` → wrapper map `reasoning_effort=max`, vì TokenRouter từ chối `xhigh`), `/persistent on`, full access chỉ trong checkout cô lập sạch `feat-project 75852586671fe21fc524c7f47760a30dd9678f55`. Không push, không deploy, không chapter trả phí, không đụng `night4b-wt`, main không đổi. Code sản phẩm không bị sửa (audit-only).

**36 finding của model (0 critical, 11 high, 16 medium, 9 low; 22 BUG THẬT / 14 NGHI NGỜ) + 1 finding worker quan sát trực tiếp (W-01 effort mapping) = 37 trong findings.csv/json.** Baseline pytest full suite: **65 failed / 1915 passed / 60 skipped** (272s; run đầu 66/1914 — 1 test flaky). Persistent verify: script kiểm 36 finding/36 ID duy nhất, 8/8 mảng, bảng tổng khớp, 53 spot-check file:dòng 0 out-of-range → `PERSISTENT_VERDICT: PASS`.

Harness: AgentSession thật của app (session/tool/gate/persistent/subagent) + transport wrapper inject surrogate `custom.tokenrouter` (pinned transport app không qua proxy VM, như prior test). Không có lớp HTTP/UI server; stream là dashboard live từ metrics/log thật, screenshot Playwright mỗi 90s + timelapse.

## Số đo (metrics.jsonl, per-request)

| Đoạn | Request (OK) | Attempts | 429 | 524 | Prompt | Cached | Cache-hit | Completion | Tool call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run 1+2 (non-streaming, chết 524 + VM reset) | 280 (270) | 980 | 704 | 5 | 9.719.152 | 8.278.144 | 85,2% | 166.897 | 400 |
| Recovery (streaming SSE) | 178 (178) | 245 | 67 | 0 | 29.988.351 | 29.587.712 | 98,7% | 703.201 | 243 |
| **Tổng** | **458 (448)** | **1.225** | **771** | **5** | **39.707.503** | **37.865.856** | **95,4%** | **870.098** | **643** |

- Tool theo loại: read_file 229, create 192, read 139, search 36, list_dir 18, job_output 10, symbols 8, write 8, glob 3. Parallel call/turn: trung bình 1,44, max 6.
- Latency/request median 37,6s (recovery 44,9s); tổng latency model ~29.980s cộng dồn song song. Wall clock toàn test ~08:11–13:09 +07 (~5h, gồm 2 VM reset, 1 lần quota, resume 3 lần).
- Context root cuối: 391.393 prompt token/request, cached 390.144 (99,7% request cuối). Compact ngưỡng 400k chưa kích hoạt.
- **7 request chạm max_tokens 16384 với text=0/calls=[]** — reasoning MAX + context >300k ăn hết output, harness phải nudge lượt sau mới ghi được. Đây là hành vi model/harness quan trọng nhất của test.
- 429 free tier: 771/1.225 attempts (63%), chủ yếu khi fan-out subagent song song run 1 (704/980). Giới hạn 2 subagent + streaming ở recovery: 67/245 (27%), không request nào chết hẳn sau khi có retry 52x.

## Top findings (file:dòng, mức độ)

Chi tiết đầy đủ: `AUDIT_FINDINGS.md` (293 dòng) + `findings.csv`/`findings.json` (37 dòng gồm W-01).

| ID | Mức | Trạng thái | Finding | File:dòng |
|---|---|---|---|---|
| A2-01 | high | BUG THẬT | Pass-2 prompt bỏ shared rulebook/genre menu (cache hash có, prompt thật không) | `app/translation/reader_first.py:750-767,973-982` |
| A2-02 | high | BUG THẬT | Genre webtoon đã classify/lưu không tới prompt Pass-2 | `app/translation/reader_first.py:831-883,885-982` |
| A2-03 | high | BUG THẬT | Contract drift AI-mode `detect` vs `scan` làm job fail trong test | `app/ai_mode/job.py:39-47,808-816` |
| A3-01 | high | BUG THẬT | `plan_balloon_regions` false-split bubble 1 ngăn (tail/dent/spiky/tall/cloud) | `app/render/balloon_layout.py:496-623` |
| A3-02 | high | BUG THẬT | Collision không giải được vẫn paste chữ | `app/render/page_renderer.py:1014-1141,1209-1252` |
| A3-03 | high | BUG THẬT | Bubble low-contrast báo nhầm guard `skipped_collision` | `app/render/page_renderer.py:915,1114-1168` |
| A3-04 | high | BUG THẬT | Frame-derived font size không phải ceiling, cap nhỏ bị inflate 48-51px | `app/render/text_renderer.py:1335,1886-2017` |
| A3-05 | high | BUG THẬT | Balloon group verified tách thành 2 text object | `app/text_objects.py:206-275,304-381` |
| A1-01 | high | BUG THẬT | Access-mode note dính vào user message đầu mọi session mới | `app/agent/session_commands.py:470-481`, `session.py:147` |
| A1-02 | high | BUG THẬT | Full-access specs thiếu `findings_append`, lộ read/write/browser trái contract | `app/agent/session_tools.py:91-116` |
| SEC-01 | high | NGHI NGỜ | Browser SSRF guard chỉ check IP literal/localhost, hostname DNS resolve private lọt | `app/agent/browser.py:331-344` |
| W-01 | medium | BUG THẬT | Effort `xhigh` bị TokenRouter 400; client thật lặng lẽ drop reasoning | `session_config.py:69-70`, `session_commands.py:920-921`, `client.py:755-800` |
| P4-01 | medium | BUG THẬT | `projects.json` corrupt → lặng lẽ thành rỗng rồi ghi đè (mất dữ liệu) | xem AUDIT_FINDINGS.md Area 4 |

Phân loại 65 test fail: cụm lớn nhất là contract drift test-vs-code (detect/scan, `SECURITY:` vs `Security:`, access-mode suffix, provider `fpt`/custom leakage, Code-Mode spec), render/balloon geometry thật, Session MD/compaction drift. Không phải lỗi môi trường.

## Spot-check độc lập của worker

- A1-01: đúng — `session.py:147` full_access mặc định, `_announced_access_mode` mặc định `workspace_write`, note append vào history user đầu.
- A1-02: đúng — nhánh full-access `session_tools.py` không thêm `findings_append` (2 nhánh kia có).
- SEC-01: đúng logic — `_host_is_private` trả `False` khi host là DNS name (`_host_ip` → None), không resolve DNS.
- A3-01: repro trực tiếp `pytest tests/test_bubble_taxonomy_matrix.py` → **5 failed, 14 passed**.
- W-01: evidence live HTTP 400 lúc 08:11 +07.
- Finding còn lại: model đã repro qua baseline suite + triage; worker chưa verify độc lập từng cái — trạng thái BUG THẬT/NGHI NGỜ giữ nguyên theo model.

## Hành vi model

- Đào sâu thật: fan-out subagent theo mảng, chạy full pytest 2 lần, triage từng cụm fail, spot-check file:dòng. Grounding tốt, không thấy bịa file:dòng (53/53 spot-check trong range).
- **Không ghi findings dần** dù được dặn 3 lần: giữ trong context tới cuối → mất trắng khi 524/VM reset/quota. Chỉ khi bị ép chunk nhỏ + write trực tiếp mới ghi, và ghi tốt (8 mảng, bảng tổng khớp).
- Ưa dùng `create` (192 lần) thay vì write/read trực tiếp; vòng verify persistent gọn (3 tool call, không loop intra-round như prior test 30 create).
- Reasoning MAX ở context >300k: 7 lượt output rỗng vì reasoning ăn hết 16384 token; mỗi chunk findings tốn ~2 request (1 rỗng + 1 ghi).
- Cache rất mạnh khi context ổn định: recovery 98,7% aggregate, request cuối 99,7%.

## Obstacles / OPEN

- Run 1 chết HTTP 524 (wrapper non-streaming chưa retry 52x) sau 85 phút/275 request; run 2 524 lặp trên context 166k. Streaming SSE (như client thật) hết 524: 0/178 request recovery.
- VM reset 2 lần mất /tmp (checkout/session/runner lần 1; lần 2 session đã lưu workspace nên resume được). Quota đĩa Errno 122 một lần vì 101 screenshot stream — đã tỉa shots còn 13, timelapse giữ.
- Chưa fix finding nào (lệnh là audit/test). Ưu tiên sửa đề xuất: A2-01/A2-02 (genre menu), A3-01..A3-05 (render), A1-01/A1-02 (harness contract), W-01 (effort mapping), SEC-01 (DNS resolve trong SSRF guard).
- Chống loop/ghi dần: harness nên ép checkpoint findings ra file theo mảng (persistent gate chỉ check cuối), và cảnh báo khi reasoning ăn hết output (finish=length + text rỗng) thay vì nudge im lặng.
- Stream UI thật của app (HTTP server) chưa quay — dashboard metrics/log thật thay thế, ghi rõ trong STATUS.

## Deliverables

- `REPORT.md` (file này), `AUDIT_FINDINGS.md`, `findings.csv`, `findings.json`, `metrics.jsonl` (458 request), `STATUS.md` (checkpoint + stream log), `shots/` (13 ảnh), `stream-timelapse.mp4`, `runner.py`, `stream.py`, `session-recovery.json`, `result-recovery.json`.
