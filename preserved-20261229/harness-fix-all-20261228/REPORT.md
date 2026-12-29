# Harness fix-all + i18n/UI + unslop — 2026-12-28

Base remote `feat-project` = `a23068428ba95712f6ca766f51923a319eb31e4b` (user đã xác nhận chạy/test).
`main` = `25cd5b8eab483cae2e8eeb683d6a4782eb6046ce` (không đổi).
Audit 4 lane read-only: browser/security, read/write+access/trust, UI/session/cache, i18n/UI.

## Direction (unslop, 5 dòng)
- Product: app dịch truyện + harness agent cho một người dùng chạy chapter thật mỗi ngày.
- Character: nhanh, chính xác, hơi trơn — phản hồi tức thì, chuyển động ngắn có kiểm soát.
- World: bàn biên tập truyện — giấy/trang truyện là nội dung, chrome quanh nó yên tĩnh.
- Moments: trang truyện và command card là hai điểm giàu chi tiết; còn lại trung tính.
- Signature: chấm trạng thái xanh + card lệnh gọn một khối, đọc được cả light/dark.

Kiểu chọn: quiet chrome + motion ngắn transform/opacity (press 90ms scale .98/.96,
popover fade+rise 4px 180ms, spring settle nhẹ 1.12 không bounce, glass rất nhẹ
94% + blur 12px chỉ ở popover). Không gradient/glow/blob/bouncy/transition-all
(đã kiểm: 0 `transition: all` trong app.css).

## Lỗi → fix

| # | Lỗi (repro/audit) | Fix gốc |
|---|---|---|
| B1 | Read-only chained `open; type; click` vượt gate, hover tương tác | Parser chung `parse_steps`/`step_command`, allowlist mọi step, hover/tab/reload/close chặn |
| B2 | SSRF localhost/LAN/redirect, `file://` biến thành https | `_validate_url` chặn scheme lạ + private/loopback/numeric-IP/metadata; route abort request private; opt-in `/browser local on` từ user |
| B3 | Password/OTP/thẻ lọt snapshot + `page.md` 0660 tồn tại sau close | Label không fallback value, mask autocomplete nhạy cảm, thư mục 0700/file 0600, xóa khi close, redact URL credential/query |
| B4 | Chain split text chứa `; ` thành lệnh thật | Quote text giữ literal: `type @e1 "hello; click @e3"` |
| B5 | Stale/spoofed `@e`, diff same-URL sai, shot lọt text-mode, screenshot trùng tên | Fingerprint verify trước act, multiset diff cùng mode/tab, gate shot mọi step + shot step duy nhất, tên uuid |
| B6 | Console/error leak + `_errors` phình, huge DOM O(n²), popup hijack, timeout op chạy muộn | deque 50 + redact, node budget 20000, popup chỉ switch khi action sinh ra, cancelled op bị drop |
| B7 | Profile không áp khi browser đã tạo, không logout | `/browser logout|clear` đóng + xóa profile; local on/off rõ ràng |
| R1 | Read/write ngoài workspace + symlink trong read-only/workspace-write | `Workspace.resolve` containment theo access mode, secret file chặn dưới full-access |
| R2 | Tool một-cửa không trong rules CATEGORY → `.env`/`.git/hooks` bypass DEFAULT deny | Đăng ký read/write/browser/view_image/symbols + subjects parse q/paths/files; test parity mọi SPECS ∈ CATEGORY |
| R3 | injection_guard không biết `read`/`q` | `_READISH` + `_names_secret_file` soi q/paths/files |
| R4 | `files` JSON-string bypass outside-write check | `targets()` coerce trước check |
| R5 | view_image secret đội lốt `.png` gửi provider | Magic-bytes verify theo suffix |
| R6 | clip spill secret ra `/tmp` tên đoán được, không dọn | Spill `~/.manga-agent/outputs/spill` 0700/0600 |
| R7 | web_download ghi đè non-atomic không fresh-check | `_fresh(overwrite=True)` + mkstemp/fsync/replace |
| R8 | Search ReDoS, huge file load toàn bộ, duplicate write target, comma filename | regex timeout, stream slice cap, duplicate reject, file thật đọc một file |
| R9 | findings_append không cap trong read-only | Cap 20000 ký tự/call |
| S1 | Session MD state giả mạo → path traversal packet + drop segment | Validate compact name/segment names khi load state |
| S2 | `/md_compact` không seal active → append sau compact mất | `seal_active()` sau write_compact |
| S3 | Subagent explore/plan gọi created exec tool + chain library | Depth>0 + agent read-only: created chỉ kind=read, library lọc theo allowed |
| S4 | Hạ access mode không propagate subagent đang chạy | `set_access_mode` đệ quy hạ quyền children |
| U1 | Command card light-theme chữ trắng nền sáng (trùng class) | Tách `.agent-run-card` vs `.agent-cmd-card` |
| U2 | Light theme scroll-bottom/toast nền tối chữ đen, cmd-grid tràn mobile, metric-pop tràn | Token surface-raised, grid minmax(0,auto)+wrap, pop max-width |
| U3 | Xóa session không confirm | Confirm VI/EN cả hai đường xóa |
| I1 | EN sót slash access/browser, message local/logout/access/compact/stop, access tooltip, project empty | EXACT + PATTERNS mới, đồng bộ seed↔backend |
| I2 | Tool verb/tally VI cứng khi EN | VERBS_EN/TALLY_EN theo `data-ui-lang` |
| I3 | i18n observer dịch cả tool output/session title | Skip `.agent-cmd-out/.agent-live/.agent-queue-text/.agent-session-title/.agent-changes-path` |
| M1 | Press scale .965/.91 sâu, spring overshoot 1.38, popover không enter | .98/.96, spring 1.12, pop-in 180ms fade+rise+glass nhẹ |

## Test
- Test mới `test_harness_fix_all_20261228.py`: 29 passed (parse/allowlist/SSRF 16 URL/
  containment/symlink/secret/duplicate/comma/huge range/ReDoS/card class/rules parity/
  targets coerce/fake png/session-md traversal).
- Regression agent (trừ browser chờ Chromium): **183 passed / 38,23s**.
- Access/trust subset: 31 passed. JS `node --check` agent/agent-render/i18n: ok.
- Browser test thật + screenshot VI/EN light/dark: CHƯA chạy được vòng này — Chromium
  headless-shell tải 3 lần đều fail ở extract (quota file-count workspace + /tmp 512MB,
  zip 131,6MiB), Chromium hệ thống /opt/meta-chromium không launch qua Playwright
  (Hatch WebGL domain policy). Bằng chứng thay thế: run-card nay nền --surface-media
  #171717 + chữ --text-on-media #fafafa cả hai theme (contrast ~15:1, trước: chữ #fafafa
  trên --surface-raised gần trắng ở light). Cần chạy lại test_browser_tool + screenshot
  trên máy user/CI sau khi dọn quota.

## Obstacles / OPEN
- Quota file-count workspace/home sát trần (Errno 122 khi ghi), `/tmp` 512MB đầy giữa chừng;
  chỉ xóa cache tái tạo được. Cần user quyết dọn dữ liệu lớn.
- DNS rebinding TOCTOU trong browser route (thấy URL không thấy IP resolve) — muốn kín cần proxy pin IP.
- Op browser đã chạy không hủy được khi timeout (chỉ drop op chưa chạy).
- Symlink race TOCTOU resolve→open còn lại.
- Workspace Write `run_command` vẫn shell thật cwd workspace, không sandbox — containment write-tool
  không phải security boundary với shell; nhãn UI chưa đổi thành "shell không giới hạn" (quyết định sản phẩm).
- `page.md` vẫn một file dùng chung toàn cục (đã 0600 + xóa khi close, chưa per-session).
- Tool-call `type` password plaintext trong history chưa redact.
- Iframe nội dung chưa duyệt sâu (đã liệt kê + cảnh báo CAPTCHA), upload chưa hỗ trợ (lỗi rõ).
- Compact mất ảnh head/summary truncated, cache header generation, create evict âm thầm,
  tainted create/plugin persistence: đã audit, chưa fix vòng này.
- Metrics bar EN cứng trong VI mode + settings Chaos EN: chưa đổi (cần viết label VI gốc + dictionary).
