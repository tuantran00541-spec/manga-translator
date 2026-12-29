# Harness check — 2026-12-28 evening

## Verdict

Chưa verify chạy thật được. Remote live đã xác nhận, diff đã đọc tĩnh, nhưng checkout vừa kéo về bị execution-risk flag nên không chạy/import/test/UI screenshot theo chỉ dẫn an toàn hệ thống. Cần user xác nhận rõ mới tiếp tục execution trên bản này.

## Live remote

- `feat-project`: `a23068428ba95712f6ca766f51923a319eb31e4b`
- `main`: `25cd5b8eab483cae2e8eeb683d6a4782eb6046ce` (không đổi)
- Mốc trước: `9288d3142`
- Sau mốc: 4 commit của `tuantran00541-spec`, 19:07–19:25 Asia/Saigon:
  1. `1cf29a5f2` Markdown Computer Use browser tool, `/browser live|text|image`, vision guard
  2. `d79ea0aef` networkidle ngắn khi open SPA
  3. `84f8ed5c3` structured viewport Markdown, same-URL diff, chained actions, console/HTTP errors
  4. `a23068428` auto-delete screenshot PNG tạm sau khi load
- Diff: 10 file, +928/−17. File mới `app/agent/browser.py` (692 dòng) và `app/agent/tests/test_browser_tool.py` (106 dòng); sửa session commands/config/loop/subagents/tools và UI render/agent JS.
- Read/write một cửa đã vào trước `9288d3142` (`ff56fe9a6`, `6c2ad20eb`, `5d77068cd`, `a12c1ae2f`), không nằm trong 4 commit mới nhất. Browser là phần “phê pha” mới nhất.

## Đọc tĩnh: điểm tốt

- Browser trả Markdown viewport có `@eN`, landmark/modal/alert, trạng thái disabled/expanded/checked/selected, password value được mask `***`.
- Snapshot thường cap 6.000 ký tự, full cap 16.000; same-URL diff giảm output sau click/type/hover/select/press.
- Read spec gộp file/range/outline/all/search/web search/web fetch; output cap mặc định 32.000, tối đa 120.000.
- Access mode specs: read-only chỉ `read/browser/view_image` + session phụ; workspace-write thêm `write/run_command`; full-access có create/branch/adopt + read/write/browser.
- Screenshot: chỉ khi image mode, PNG tạm bị unlink trong `finally`, ảnh >4MB không đưa vào context nhưng vẫn bị xóa.
- Web/browser output được bọc `UNTRUSTED WEB CONTENT`, session tainted.
- Test file có một integration test bao phủ read-only open/scroll, chặn click đơn, workspace-write type/click/diff/chain, select hint, JSON page, image/text toggle, close. Chưa chạy trong vòng này.

## Bug/rủi ro thấy bằng đọc tĩnh

### P0 — chained browser vượt read-only gate

`app/agent/session_subagents.py:719-727` chỉ lấy token đầu của `q` để chặn click/type/select/press. Nhưng `app/agent/browser.py:600-609` tách mọi bước sau ` ; ` và chạy tuần tự.

Repro dự kiến (chưa chạy): read-only gọi `browser(q="open http://127.0.0.1:<port>/ ; click @e2")` hoặc `... ; type @e1 x ; click @e2`. Token đầu là `open` nên qua gate; bước sau vẫn tương tác. Hover cũng không nằm trong danh sách chặn dù hover có thể kích hoạt UI/network.

### P1 — browser SSRF/private network + persistent profile

`app/agent/browser.py:237-255` chỉ chặn literal IP link-local/multicast. Nó cho phép localhost, private LAN, hostname resolve nội bộ/DNS rebinding, redirect tới nội bộ. `/browser` dùng persistent profile giữ cookie/đăng nhập (`session_commands.py` phần `/browser`), nên read-only `open` vẫn có thể GET local service/admin page bằng session đã đăng nhập; click chain ở trên nâng thành tương tác.

Nếu localhost là chủ đích dev, cần phân biệt rõ mode/trust và chặn metadata/private theo policy, đặc biệt khi profile có cookie.

### P1 — read một cửa đọc ngoài workspace

`app/agent/tools.py:298-303` `Workspace.resolve()` chỉ `(root / path).resolve()`, không containment. Absolute path/`../` đi ra ngoài; `_read_all`, `_read_search`, `_read_outline`, `_read_one_file` đều dùng resolve này. Read-only vì vậy không chỉ đọc workspace. Workspace-write chặn edit ngoài workspace ở tầng session, nhưng read vẫn ra ngoài; run_command cũng chỉ cwd workspace, không phải sandbox.

Nếu full local access là chủ đích harness cá nhân thì đây là policy cần ghi rõ; nếu access mode hứa cách ly thì là bug.

### P2 — snapshot ghi page.md bền, có input value

`BrowserSession._snapshot` luôn ghi full Markdown vào `~/.manga-agent/browser-shots/page.md` (hoặc shots_dir), gồm URL/title/input values không phải password, không thấy chmod 0600/retention. Screenshot đã auto-delete nhưng page.md ở lại và bị ghi đè mỗi snapshot. Đây là rò dữ liệu phụ và file-state ngoài workspace trong read-only.

### P2 — chained type tách nhầm nội dung chứa ` ; `

`BrowserSession.run` split chuỗi trước khi parse type, nên text hợp lệ chứa ` ; ` bị hiểu thành lệnh kế tiếp. Vừa lỗi UX, vừa là bề mặt injection nếu model chép text web vào type.

### P2 — output/context chưa đo thật

Cap ký tự có, nhưng chưa đo token/tool-call/latency trên trang thật, SPA nặng, bảng dài, modal/shadow DOM, iframe, canvas, file upload, download, popup, auth, CAPTCHA. Snapshot JS duyệt DOM và `getComputedStyle` nhiều node; trang cực lớn có thể chậm dù lines cap 120/260. `_errors` chỉ lấy 5 lỗi cuối khi snapshot nhưng list có thể phình giữa các snapshot nếu trang spam console/HTTP.

### P2 — UI command card chưa screenshot

Diff UI chỉ thêm verb/tally browser và slash hint `/browser`; command card đẹp user khen có từ trước. Chưa chạy UI nên chưa xác nhận layout, overflow, EN/VI, trạng thái live/text/image/close.

## Chưa làm được / OPEN

- Chưa chạy `test_browser_tool.py`, test access/read/write/create/web liên quan.
- Chưa đo tool call/token/output/latency thật.
- Chưa screenshot UI command card/browser mode.
- Chưa verify Playwright/Chrome/Edge launch trên VM và Windows profile.
- Chưa repro động P0/P1; kết luận hiện là static trace.
- Không sửa code, đúng lệnh check.

## Cần quyết

User xác nhận cho phép chạy/test checkout `a23068428` dù execution-risk flag, đội sẽ chạy test thật + repro P0/P1 + đo output/token + screenshot UI, vẫn không tự fix nếu chưa lệnh.
