# Harness live check — a23068428

Ngày: 2026-12-28 tối Asia/Saigon. User đã xác nhận chạy/test checkout `a23068428`. Chỉ check/repro, không sửa code/commit. Repo worktree sạch tại `feat-project a23068428`.

## Verdict

Browser/read một cửa chạy thật và nhanh, test gốc pass, nhưng read-only hiện **không phải ranh giới an toàn**: chained browser click/type lọt gate, hover tương tác được, browser mở localhost/private/redirect nội bộ, read đọc ngoài workspace. Thêm lỗi password value lọt vào snapshot/page.md qua label fallback, và command card light-theme gần như không đọc được do trùng class CSS.

## Test gốc

Chạy thật Chromium headless shell qua Playwright:

```text
app/agent/tests/test_browser_tool.py
app/agent/tests/test_access_mode.py
app/agent/tests/test_trust_and_reads.py
7 passed in 7.70s
```

Môi trường VM thiếu dependency nên cài pytest/Playwright/FastAPI/loguru/bs4/httpx/psutil/filelock/keyring/regex/multipart/uvicorn vào `/tmp/harness-pylibs`; `cv2`, `onnxruntime`, `playwright_stealth` dùng stub tối thiểu chỉ để import harness/UI. Browser/read path chạy code thật, không stub. HOME cô lập `/tmp/harness-home`.

## Repro đã xác nhận

### P0 — chained browser vượt read-only

- Direct `click @e3` trong read-only: bị chặn đúng.
- Một tool call read-only:
  `open http://127.0.0.1:<port>/ ; type @e1 CHAINED ; click @e3`
  trả ok, trang hiện `Clicked:CHAINED`, server nhận `/clicked`.
- `hover @e4` trong read-only trả ok, trang hiện `Hovered`, server nhận `/hovered`.

Nguyên nhân: gate ở `app/agent/session_subagents.py:715-727` chỉ kiểm token đầu; `BrowserSession.run` ở `app/agent/browser.py:600-609` tách ` ; ` rồi chạy mọi bước. Hover không nằm trong danh sách chặn.

### P1 — SSRF/private network

Read-only mở được:

- `http://127.0.0.1:<port>/private` → `PRIVATE-ENDPOINT`
- `http://127.0.0.1:<port>/redirect-private` → redirect `/private`, vẫn đọc được

`_validate_url` cho phép `127.0.0.1`, `10.0.0.1`, `192.168.1.1`, `[::1]`, `metadata.google.internal`; chỉ chặn literal link-local/multicast như `169.254.169.254`. Chưa test DNS rebinding/hostname nội bộ thật và persistent profile cookie thật, nhưng code không có DNS/redirect revalidation. `/browser` dùng persistent profile khi bật qua session command.

Lưu ý phụ: `file:///etc/passwd` bị biến thành `https://file:///etc/passwd` thay vì reject scheme rõ ràng; không đọc file local trong repro này.

### P1 — read ngoài workspace

Trong read-only, cả hai đều trả nội dung file ngoài workspace:

- `read q=/tmp/harness-repro/outside.txt`
- `read q=../outside.txt`

Output chứa `OUTSIDE-WORKSPACE-SECRET`. `Workspace.resolve()` không containment.

### P1/P2 — password lọt snapshot + page.md retention

Trang test có input text `prefilled-secret-ish` và password `pw123`. Snapshot/page.md ghi:

```text
- [input @e1 text] prefilled-secret-ish (value="prefilled-secret-ish")
- [input @e2 password] pw123 (value="***")
```

Value password được mask, nhưng label fallback lấy `el.value` nên password thật vẫn lọt. `page.md` nằm ở `~/.manga-agent/browser-shots/page.md`, mode `0o660` trong HOME cô lập, vẫn tồn tại sau `browser close`. Mỗi snapshot ghi đè, không thấy retention/chmod riêng trong code.

### P2 — chain split nhầm text

Trong workspace-write, `type @e1 hello ; click @e3` không nhập literal `hello ; click @e3`; nó nhập `hello` rồi click, trang hiện `Clicked:hello`, server nhận `/clicked`.

## Đo output/latency/tool-call

Token là ước lượng `chars/4`, không phải tokenizer provider.

| Call | Latency | Output |
|---|---:|---:|
| read all workspace nhỏ | 0,8ms | 60 chars / ~15 tok |
| read outline | 0,7ms | 49 / ~12 |
| read search | 0,7ms | 223 / ~56 |
| read multi-range | 0,8ms | 136 / ~34 |
| read all app/agent -tests | 146,9ms | 6.222 / ~1.556 |
| read outline browser.py | 13,6ms | 396 / ~99 |
| read search BrowserSession in:app/agent | 99,6ms | 897 / ~224 |
| read multi-range repo | 1,5ms | 2.920 / ~730 |
| browser open localhost lần đầu | 1.901,3ms | 420 / ~105 |
| browser chained open+type+click, 1 tool call | 1.501,4ms | 373 / ~93 |
| browser hover | 437,8ms | 323 / ~81 |
| browser snap private | 4,4ms | 226 / ~56 |
| browser scroll | 309,1ms | 255 / ~64 |
| browser big DOM open, 500 p + 500 button | 2.091,8ms | 2.893 / ~723 |
| browser big snap | 15,9ms | 2.830 / ~708 |
| browser big snap full | 13,3ms | 10.180 / ~2.545 |
| browser big scroll | 321,0ms | 3.184 / ~796 |

Điểm mạnh thật: chained action giảm tool-call; same-URL diff output nhỏ; snapshot viewport cap tốt. Open chậm chủ yếu launch/networkidle/wait cố định.

## UI thật

Server app local chạy, vào Chaos, gõ `/browser`: slash hint hiện đúng, layout không vỡ ở 1440×900.

Command card: render bằng đúng class UI trong agent log. Ở light theme, chữ lệnh trong card trắng trên nền sáng, gần như không đọc được; output đen đọc rõ. Nguyên nhân khả nghi mạnh: `.agent-cmd-card` bị định nghĩa hai lần trong `app/static/css/app.css` — run-command card ở dòng 723 dùng nền media/chữ on-media, slash-command card ở dòng 811 ghi đè nền raised sáng nhưng `.agent-cmd-text` vẫn màu on-media.

Ảnh:

- `ui-browser-slash.png`
- `ui-command-browser-card.png`

## File evidence

- `repro-results.json`: số đo/preview/hits/validate_url của repro chính.
- `REPORT.md`: bản check tĩnh trước đó.

## Obstacles / OPEN

- Chưa fix/commit theo lệnh check.
- Chưa test DNS rebinding, hostname nội bộ thật, persistent profile cookie thật, auth/CAPTCHA/upload/download/popup/iframe/canvas.
- Chưa đo token bằng tokenizer từng provider; số token là chars/4.
- UI screenshot dùng server thật + DOM card đúng class; chưa tạo session model thật để sinh tool row tự nhiên vì HOME cô lập không có provider.
- Quota file-count workspace sát trần; đã xóa pip/thumbnail cache tái tạo được để ghi report/ảnh. Cần lệnh dọn dữ liệu lớn riêng nếu muốn hết quota.
- Dependency VM thiếu; stub cv2/onnxruntime/playwright_stealth chỉ cho import, không chạm browser/read logic.
