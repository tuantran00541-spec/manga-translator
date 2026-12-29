# Unslop UI gate — 2026-12-28

Base: `feat-project@0d7eee8fb`. Final tip: `feat-project@55a47caa6`.
`main` nguyên `25cd5b8ea`. Gate chạy trên GitHub runner (VM quota/Chromium chặn):
Live UI smoke run 52322189777 — **success**, gồm theme/i18n contract, live UI
smoke desktop/mobile, và unslop gate mới.

## Gate

`scripts/unslop_ui_gate.py` chụp thật Chromium: Home/Import/Project/Chaos/
slash `/browser`/command card `/help`/access popover/Settings × VI/EN ×
light/dark × desktop 1440×900/mobile 390×844 = **64 ảnh** (+18 ảnh live-ui-smoke).
Fail nếu: tràn ngang, contrast popover/card/hints <4.5, VI lọt EN, CLS >0.1,
`/help` không ra command card. Kết quả cuối: **failures []**.

| Tổ hợp | Route latency ms | Popover FPS | CLS |
|---|---|---|---|
| desktop VI light | 46–67 | 60.6 | 0.0002 |
| desktop VI dark | 46–63 | 60.9 | 0.0002 |
| desktop EN light | 40–58 | 62.0 | 0.0003 |
| desktop EN dark | 40–59 | 62.1 | 0.0003 |
| mobile VI light | 72–85 | 61.3 | 0 |
| mobile VI dark | 72–86 | 61.3 | 0 |
| mobile EN light | 71–93 | 61.3 | 0.002 |
| mobile EN dark | 71–86 | 61.2 | 0.002 |

Eye-check full-res: Home VI light, Chaos VI/EN light/dark, slash browser EN,
command card VI light, Project VI, Import mobile EN, Settings mobile EN dark,
Chaos mobile VI. Card lệnh đọc rõ cả light; sidebar VI hết EN lọt; mobile
status xuống hàng riêng, không còn cột chữ hẹp.

## Lỗi bắt được bằng gate → fix

1. **Theme contract fail ngay vòng đầu** (run 52319176831): glass popover dùng
   `color-mix` trong app.css, phá contract monochrome. Tokenize toàn bộ
   app.css: 0 hex/rgba/color-mix còn lại; thêm token `--surface-popover`,
   `--overlay-*` (đen alpha light / trắng alpha dark), danger/success/info,
   metric, toggle, on-media. Sửa luôn contrast light: ws pop/hover/row-menu
   nền `#262629` chữ đen, cmd-copy chữ tối trên media, hover trắng-alpha
   vô hình ở light, status `#f87171/#22c55e` dưới AA.
2. **Motion hai hệ**: popover phụ 190ms scale .96 ngược hướng, toast 220ms,
   cmd-card 220ms, toggle 240ms → thống nhất 180ms fade+rise 4px scale .99;
   slash hints thêm glass + pop-in như `.agent-pop`; cmd-pill ellipsis.
3. **i18n EN lọt VI**: sidebar session (Search/View/Add/Close/Workspace path),
   access labels, metrics bar, Copy, archive toast, Workspaces, No sessions
   yet → nguồn VI + dictionary EN; pattern cho metric/age động.
4. **Slash đòi model**: `/help` bị chặn chọn provider, rồi đòi tạo session
   (backend cần provider id). Slash không còn qua provider check; `/help`
   render local từ danh sách lệnh, ra command card thật không cần model.
5. **Mobile Chaos**: status bị ép cột hẹp cạnh nav → wrap xuống hàng riêng;
   composer padding gọn, pick label max 118px.

Commits: `2995c6757` tokenize+i18n+gate script, `2a4166306` gate vào Live UI
smoke, 4 commit API vòng 2 (slash/VI/mobile), `184f4db16` /help local,
`55a47caa6` contrast parser `color(srgb)`. Một commit trung gian `5105deb7f`
xóa nhầm file do index cũ đã bị reset khỏi remote, không còn trong lịch sử tip.

## Obstacles / OPEN

- Quota file-count workspace/home vẫn sát trần: git index/objects local fail
  Errno 122 giữa chừng, phải commit qua GitHub API từng file; artifact đầy đủ
  82 ảnh nằm trên run 52322189777, workspace chỉ giữ 6 ảnh chọn + metrics.
- Browser tool chưa có pane UI riêng; gate chụp slash `/browser` + hints,
  chưa chạy turn browser thật (cần model/provider).
- Slash hints chưa keyboard ↑↓/Tab/Enter + aria listbox (audit ghi nhận).
- Chaos signature glow/rotate vô hạn còn nguyên (chủ đích), chưa đo replay
  khi quay lại route.
- Settings mobile: tab strip cuộn ngang, tab cuối bị cắt một phần — cuộn được,
  chưa đổi layout.
