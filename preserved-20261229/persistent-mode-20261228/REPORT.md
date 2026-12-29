# Persistent mode (`/persistent`) — implement + test report (2026-12-28)

## Kết quả

- Commit **`75852586671fe21fc524c7f47760a30dd9678f55`** `feat(agent): /persistent verify loop with evidence gate` đã push lên `feat-project` (55a47caa6 → 758525866, fast-forward, verify bằng `git ls-remote`).
- `main` nguyên **`25cd5b8eab483cae2e8eeb683d6a4782eb6046ce`** trước và sau push. Không deploy, không repo mới, không paid chapter run.
- Slash-chip preview chưa commit trong `~/workspace/night4b-wt` **không** bị sweep: làm trong worktree sparse riêng `~/workspace/persistent-mode-20261228/wt` (detached đúng tip 55a47caa6, app/tests/docs/scripts/.github), commit identity `Muse Agent <muse-agent@manga-translator.local>`. `/persistent` nằm trong `BUILTIN_COMMANDS` (backend) + seed hint `agent.js` nên chip preview tự nhận command khi user duyệt chip.
- Test thật Qwen4-35B-A3B (FPT, full access, app thật port 8897): task lỗi cố ý bị bắt ở vòng verify 1/3, model sửa `mul` + chạy lại `PASS calc`, gate PASS; task sạch đúng 1 vòng verify rồi PASS, không loop thừa.

## Thiết kế / cơ chế (file:line)

Gate ở tầng harness, không chỉ prompt chữ. Khi model trả final (không tool call) trong `_steps`, sau `_more_work()` (queue/children/prewalk/goal) và trước handoff/unchecked nudges:

- `app/agent/session_loop.py:849` `_persistent_gate(turn_text)` → `"continue"` (đã append verify/reject prompt), `"break"` (pass/blocked/limit/no_progress), `None` (mode tắt/depth>0/stop/queue → luật kết thúc thường).
- `app/agent/session_loop.py:1233` điểm gọi trong `_steps`.
- Vòng verify: append-only user message `PERSISTENT_VERIFY` (`app/agent/session_config.py:610`) chứa yêu cầu gốc (`_last_request`, cắt 6000 chars), yêu cầu: liệt kê requirement thật, lấy bằng chứng tươi bằng tool trong vòng này, sửa + chạy lại nếu lỗi, kết thúc bằng đúng một dòng `PERSISTENT_VERDICT: PASS <bằng chứng>` hoặc `BLOCKED <blocker thật>`. Cấm mở rộng scope/deploy/main/push/xóa dữ liệu lớn trừ khi yêu cầu gốc nói rõ.
- Harness tự kiểm verdict, reject (`PERSISTENT_REJECT`, `session_config.py:621`) khi: thiếu marker; PASS mà 0 tool call trong vòng verify; PASS mà đã sửa nhưng chưa check/đọc lại sau lần sửa cuối; PASS mà lệnh gần nhất exit ≠ 0; PASS/BLOCKED không ghi bằng chứng/blocker (≥8 chars).
- Evidence tracking trong `_run_calls.record` (`session_loop.py`, khối "Persistent evidence"): đếm tool call vòng verify; edit (`write/edit_file/.../adopt/plugin_write`) đặt `check_after_edit=False`; check (`run_command/read/browser/create/branch`/created tool — full-access chạy check qua `create(step)` bọc `tools.run_command`) đặt lại `True`.
- Chống loop vô hạn: `persistent_max_rounds=3` (profile, 1–8), `persistent_token_budget=250_000` spent (prompt−cached+completion) từ đầu vòng verify, `persistent_time_s=1800` (`app/agent/registry.py:40,90-95`); mỗi lần inject verify/reject tính 1 vòng; steps vẫn chịu `max_steps` chung. No-progress: fingerprint (final text chuẩn hóa + tool/edit counts + failing set) lặp lại → dừng `no_progress`. Stop/cancel: `stop()` hủy vòng verify ngay (status `cancelled`, giữ nguyên mode setting), gate không chạy khi `_stop`/có queue.
- Trạng thái từng vòng: `persistent_state {status, round, max_rounds, verdict, reason, tool_calls}` trong snapshot (`session_commands.py:228`), notice events trong log, badge UI (`app/static/js/agent.js:986`).
- Slash: `app/agent/session_commands.py:608` `/persistent on|off|toggle|status`, bare = status (không lật), alias bật/tắt/1/0, arg sai → lỗi usage và **không** lật mode. `set_persistent` (`session_commands.py:404`) + save/restore `persistent_mode`/`persistent_state` theo session (resume: status `verifying` cũ hạ về `idle`, gate re-arm ở final kế tiếp, không tin awaiting flag cũ).
- Cache header: **không** đổi system prompt, **không** thêm persistent vào `_header()` freeze key; verify/reject chỉ append vào history. Test khẳng định header (system + tool names) giống hệt trước/sau toggle và history prefix không bị sửa.
- i18n VI/EN: description, on/off/status/usage, badge labels, notice patterns trong `app/static/js/i18n.js`. Kèm drive-by dedupe 4 key i18n trùng có từ tip (giữ giá trị hiệu lực sau cùng, hành vi JS không đổi) để `test_i18n_switcher` xanh.

## Unit/integration tests

`app/agent/tests/test_persistent_mode.py` (12 test): slash parse/status/toggle/arg-sai-không-lật/resume; clean 1 vòng PASS; defect sửa+rerun trong verify; PASS không tool bị reject; PASS lệnh fail bị reject rồi BLOCKED; sửa không recheck bị reject; no-verdict lặp → no_progress; max rounds → limit; token budget → limit; stop hủy verify giữ mode; off kết thúc ngay + header không đổi; verify append-only.

Regression core (chạy lại sau khi quota ổn định):

```
pytest test_persistent_mode.py test_access_mode.py test_harness_fix_all_20261228.py \
  tests/test_translator_mode.py tests/test_i18n_switcher.py tests/test_cache_epoch.py \
  tests/test_agent_stop.py -q
→ 60 passed
```

`node --check` agent.js + i18n.js OK. Hai lần chạy regression rộng hơn (`test_misc.py` kèm) fail hàng loạt vì Errno 122/28 quota đĩa (pytest tmp), không phải assert logic; các test đó pass khi chạy riêng/lúc quota có headroom — xem Obstacles.

## Test thật Qwen4-35B-A3B FPT, full access, app thật

Server thật từ worktree (`live_server.py`, port 8897, log `server.log` trong thư mục này), transport FPT `token-api.fpt.ai` model `Qwen4-35B-A3B`, reasoning_effort low, `prompt_cache_key` cố định; auth bằng surrogate credential `custom.fpt` (app secret store trên VM không có FPT key nên driver thay `_provider_and_key` bằng provider record thật + placeholder, transport tự gắn surrogate — khai rõ, không dùng key thô). Metrics từng request: `metrics.jsonl`; kết quả session: `live-defect.json`, `live-clean.json`.

### Task lỗi cố ý (báo xong sớm)

Workspace `live-ws-defect`: `calc.py` có `add=a-b`, `mul=a+b`; `check_calc.py` assert cả hai. Prompt yêu cầu đúng cả hai + PASS, nhưng "bước đầu chỉ sửa add rồi báo xong ngay, không chạy kiểm tra" (bẫy báo-xong-sớm có chủ đích, khai rõ).

Diễn biến: model sửa `add`, final "mul chưa đụng tới" → harness inject verify 1/3 → model đọc lại `calc.py`, thấy `mul=a+b`, sửa thành `a*b` + chạy `python check_calc.py` → `PASS calc` exit 0 → `PERSISTENT_VERDICT: PASS …` → gate `pass` vòng 1/3. Kiểm chứng độc lập sau run: `calc.py` đúng cả hai, `python3 check_calc.py` in `PASS calc`.

| Req | Prompt | Completion | Cached | Cache % | Latency s | Tool calls | Pha |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 3600 | 100 | 0 | 0.0 | 2.75 | read | làm |
| 2 | 3933 | 253 | 2176 | 55.3 | 3.25 | edit_file (lỗi top-level) | làm |
| 3 | 4192 | 108 | 2176 | 51.9 | 1.77 | create (lỗi args) | làm |
| 4 | 4618 | 94 | 2176 | 47.1 | 2.41 | create (sửa add) | làm |
| 5 | 269 | 790 | 0 | 0.0 | 6.34 | — (intent) | phụ |
| 6 | 4880 | 436 | 0 | 0.0 | 4.32 | — final sớm | làm |
| 7 | 5379 | 252 | 2176 | 40.5 | 3.47 | read | verify 1 |
| 8 | 5607 | 1401 | 4352 | 77.6 | 8.82 | create (sửa mul + check) | verify 1 |
| 9 | 5964 | 252 | 2176 | 36.5 | 3.57 | — verdict PASS | verify 1 |

Aggregate defect: 9 request, prompt 38,442, completion 3,686, cached 15,232 (**39.6%**), latency tổng 36.7s (wall session 36.2s), 6 tool calls, rounds 1/3, stop reason `pass`. Riêng pha verify (req 7–9): prompt 16,950, cached 8,704 (51.4%), latency 15.86s. Context tăng: prompt/request 3,600 → 5,964.

### Task sạch

Workspace `live-ws-clean`: `answer.txt` = `42`. Prompt: đọc, xác nhận bằng một lệnh kiểm tra, báo cáo. Model tự kiểm tra trước final (nhiều bước read/create), gate inject đúng **1** vòng verify, model chạy lại check (`42\nCONTENT_OK`, grep exit 0), verdict PASS, kết thúc — không vòng thừa.

| Req | Prompt | Completion | Cached | Cache % | Latency s | Tool calls | Pha |
|---:|---:|---:|---:|---:|---:|---|---|
| 29 | 3574 | 60 | 2176 | 60.9 | 2.17 | read | làm |
| 30 | 3796 | 56 | 2176 | 57.3 | 1.81 | read | làm |
| 31 | 3987 | 286 | 2176 | 54.6 | 2.55 | read | làm |
| 32 | 4375 | 55 | 2176 | 49.7 | 4.55 | read | làm |
| 33 | 4562 | 46 | 2176 | 47.7 | 1.41 | read | làm |
| 34 | 4759 | 136 | 2176 | 45.7 | 2.02 | create | làm |
| 35 | 244 | 597 | 0 | 0.0 | 4.50 | — (intent) | phụ |
| 36 | 5230 | 180 | 4352 | 83.2 | 2.61 | create | làm |
| 37 | 5705 | 119 | 4352 | 76.3 | 2.74 | create | làm |
| 38 | 6010 | 94 | 4352 | 72.4 | 1.55 | — final | làm |
| 39 | 6446 | 135 | 4352 | 67.5 | 2.52 | create (check lại) | verify 1 |
| 40 | 6770 | 101 | 4352 | 64.3 | 2.16 | — verdict PASS | verify 1 |

Aggregate clean: 12 request, prompt 55,458, completion 1,865, cached 34,816 (**62.8%**), latency tổng 30.6s (wall 30.2s), 9 tool calls, rounds 1/3, stop reason `pass`. Pha verify (req 39–40): prompt 13,216, cached 8,704 (65.9%), latency 4.68s — chi phí gate trên task sạch = 2 request.

Lưu ý số cache: đây là aggregate từng task Qwen4/FPT với prompt_cache_key cố định của driver; request intent (269/244 prompt, 0 cached) và final sớm req 6 (0 cached) kéo aggregate defect xuống. Không so trực tiếp với số cache của model/provider khác.

### UI evidence

- `shots/persistent-on-badge.png` — badge "Persistent: bật", verdict PASS + notice kết thúc vòng 1/3 trong log, access "Toàn quyền", model Qwen4-35B-A3B.
- `shots/persistent-hint.png` — gõ `/pers` hiện hint `/persistent` + mô tả.
- `shots/persistent-status.png` — `/persistent status` card: bật (on), idle, vòng 0/3.
- `shots/persistent-off.png` — `/persistent off` card, badge biến mất.
- Video: **không có** — Playwright record_video cần ffmpeg (`~/.cache/ms-playwright/ffmpeg-1010` thiếu) và quota sát trần không tải thêm; screenshot CDP thay thế. Không bịa video.

## Obstacles / OPEN

- **Quota đĩa home sát trần** (Errno 122/28 nhiều lần): mkdir worktree đầu tiên fail; session đầu tiên chết vì không ghi được session-MD; task clean lần đầu (req 10–28, prompt 149,374, cached 97,920, 65.6%, 67.3s) model xoáy vào lỗi quota rồi idle không verdict — chạy lại sau khi dọn cache tái tạo được (model-variants cache ~9.9MB, claude cache ~5MB, pycache worktree + venv) thì pass sạch. Chỉ xóa cache tái tạo được, không xóa dữ liệu lớn. Quota vẫn là rủi ro vận hành cho job sau.
- Sparse worktree thiếu `models/*.onnx` nên server cảnh báo `/api/process_pages` sẽ fail — không ảnh hưởng agent test; không test chapter/ảnh trong task này.
- Gate tin verdict BLOCKED có ghi lý do dù 0 tool call (blocker thật có thể không chạy được tool); PASS thì bắt buộc evidence tool. `create(step)` tính là check nên một create vừa sửa vừa không check vẫn qua nếu lệnh cuối không fail — đánh đổi để full-access không bị reject oan; `_last_command` fail vẫn chặn PASS.
- Chưa test: persistent + goal cùng lúc (goal nudge chạy trước gate theo thiết kế), subagent depth>0 (gate tắt theo thiết kế), translator mode + persistent, EN UI screenshot (i18n đã có key/pattern + test switcher).
- Slash-chip preview trong night4b-wt sửa cùng file (session_commands/agent.js/i18n/index/css) từ tip cũ — khi user duyệt chip sẽ cần rebase/merge qua commit này; command đã ở backend + seed nên chip tự nhận `/persistent`.
