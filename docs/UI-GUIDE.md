# UI Guide — luật cho agent sửa `app/static/`

Đọc file này trước khi sửa CSS/JS giao diện. `docs/UI_GUIDELINES.md` giữ kiến
trúc sản phẩm (stage, layout); file này giữ luật token/component để UI không
trôi khi nhiều agent cùng sửa. Nguồn sự thật duy nhất về giá trị:
`app/static/css/tokens.css`. Nguồn sự thật về tương phản:
`scripts/contrast_check.py`.

## 1. Luật token (không ngoại lệ cho CSS mới/sửa)

- **Màu:** chỉ `var(--…)` từ `tokens.css`. Cấm hex, `rgb()`, `rgba()`,
  `hsl()`, `color-mix()` ngoài `tokens.css` (đã có test chặn trong
  `tests/test_theme_picker_contract.py`).
- **Cỡ chữ:** chỉ thang `--fs-*` (caption/small/body/emph/title/display).
  Cấm `font-size: <px>` mới; nấc lẻ (10.5/11.5/13.5px…) là nợ cũ, không
  nhân thêm — khi chạm vào một rule cũ, chuyển nó về nấc `--fs-*` gần nhất.
- **Spacing:** chỉ `--space-1…8` (lưới 4px) cho margin/padding/gap.
  Cấm px thô mới; `0` và `1px` cho border là ngoại lệ duy nhất.
- **Radius:** chỉ token ngữ nghĩa `--radius-*` (inner/element/container/
  page/pill). Cấm `border-radius: <px>` gõ tay.
- **Elevation:** panel nổi (popover, toast, dialog, menu) dùng
  `--elev-1/2/3` / `--shadow-*`; mặt phẳng thường phân tầng bằng
  `--surface-*` + `--border-subtle`, không thêm shadow trang trí.
- **Motion:** `--motion-fast`/`--motion-normal` + một easing chung; tôn
  trọng `prefers-reduced-motion` (đã có trong `foundation.css`).
- Cần giá trị mới? Thêm token vào `tokens.css` (cả hai theme), không gõ
  thẳng vào component.

## 2. Cặp màu — chữ luôn đi với nền của nó

- Chữ: `--text-primary` (chính), `--text-secondary` (phụ), `--text-muted`
  (mờ), `--text-disabled` (chỉ cho control bị vô hiệu).
- Nền: `--surface-app` < `--surface-panel` < `--surface-raised` <
  `--surface-input`; hover dùng `--surface-hover`.
- Accent: nền `--accent`/`--accent-hover`/`--accent-pressed` luôn kèm chữ
  `--accent-contrast`. Không tự chọn màu chữ trên accent.
- Status có 3 tầng: đặc (`--success`…), nền nhạt (`--success-soft`…),
  chữ trên nền nhạt (`--on-success-muted`…); chữ trên nền đặc là
  `--on-success`…. Badge/pill status chỉ dùng các cặp này.
- Phân loại truyện: `--format-manhwa` trên `--format-manhwa-bg`,
  `--format-manga` trên `--format-manga-bg`.
- Bề mặt media (canvas, ảnh trang, panel log): `--surface-media` +
  `--text-on-media`; bề mặt này tối ở cả hai theme.
- Thêm cặp fg/bg mới → thêm cặp đó vào `PAIRS` trong
  `scripts/contrast_check.py` trong cùng thay đổi.

## 3. Anatomy component (class thật trong CSS hiện tại)

- **Button** `.ui-btn` + một biến thể: `.ui-btn-primary` (hành động chính),
  mặc định (phụ), `.ui-btn-ghost` (yên lặng), `.ui-btn-danger` (phá hủy),
  `.ui-btn-compact` (toolbar dày). Tối đa **một primary trên một màn hình**;
  nhãn là động từ ("Dịch chương", "Xuất PDF"), không phải "OK"/"Submit".
- **Icon button** `.ui-icon-btn` + `.ui-icon`: bắt buộc `aria-label` và
  tooltip; vùng chạm ≥44px (mở rộng bằng padding/min-size, không nhất
  thiết phóng to glyph).
- **Badge** `.ui-badge` (`.recent-stage-badge`, `.agent-badge`): pill nhỏ,
  chữ 700, luôn dùng cặp bg/on của mục 2; không dùng badge cho hành động
  bấm được.
- **Card** (`.review-card`, `.koharu-page-card`, `.agent-hub-card`): vật
  thể dữ liệu có biên; không lồng card trong card để làm layout. Nền
  `--surface-panel`, biên `--border-subtle`, radius container.
- **List row** (`.koharu-layer-row`, `.agent-row`, `.ai-mode-toc-row`):
  một hàng = một đối tượng; hover `--surface-hover`; trạng thái chọn dùng
  `--selection-bg`/`--selection-border`; hành động phụ hiện khi hover
  nhưng phải tới được bằng bàn phím (`:focus-visible`).
- **Progress** `.ui-progress` (phần tử `<progress>` gốc): kèm số % dạng
  `tabular-nums`; trạng thái xong/lỗi đổi sang cặp status, không tự chế
  màu. Việc chạy dài phải có đường hủy.
- **Toast** `.ui-toast` (+ `.is-visible`, `.is-success`, `.is-error`):
  thông báo thoáng qua, tự ẩn; lỗi cần hành động của người dùng thì dùng
  panel/dialog, không chôn trong toast.
- **Segmented / toggle nhóm** `.review-view-switch`
  (`[aria-pressed="true"]`) và `.ai-mode-scope` (`.is-active`): một lựa
  chọn đang bật duy nhất, thể hiện bằng `aria-pressed` hoặc `.is-active`;
  đoạn đang bật dùng cặp accent hoặc `--surface-panel` trên nền yên lặng.
- **Input** `.ui-input`/`.ui-select`/`.ui-textarea` trong `.ui-field` +
  `.ui-control-label`: nhãn luôn nhìn thấy (không placeholder-thay-nhãn);
  lỗi hiện cạnh trường bằng cặp danger-muted.
- **Trạng thái rỗng** `.ui-empty-state`/`.ui-state`: nói rõ trống vì sao
  và bước tiếp theo là gì.

## 4. State bắt buộc cho mọi control

- `:hover` (chỉ khi không `:disabled`), `:active`/pressed, `:disabled`
  (`cursor: not-allowed`, mờ đi — nền `foundation.css` đã lo), loading
  (`aria-busy="true"`, `.ui-icon-spinner`, chặn bấm lại, giữ nguyên bề
  rộng nhãn), `:focus-visible` (outline `2px solid var(--focus-ring)`,
  offset 2px — cấm `outline: none` mà không có thay thế nhìn thấy được).
- Tương phản: chữ ≥ **4.5:1**, chữ lớn/icon/viền focus ≥ **3:1** ở mọi
  state (rest/hover/pressed). `--text-disabled` được miễn theo WCAG nhưng
  vẫn phải đọc ra là "đang tắt".
- Số liệu job (số trang, %, chi phí, thời gian, zoom) dùng
  `font-variant-numeric: tabular-nums` để cột số không nhảy.

## 5. Dark mode

- Chỉ token đổi: `:root[data-resolved-theme="dark"]` trong `tokens.css`.
  Cấm selector theo theme trong CSS component, cấm nhánh "if dark" trong
  JS để chọn màu. Component viết một lần bằng token, chạy cả hai theme.
- Panel log và canvas là bề mặt media: giữ tối ở cả hai theme bằng cặp
  `--surface-media`/`--text-on-media`.

## 6. Kiểm chứng trước khi báo xong

1. `python scripts/contrast_check.py` — xanh ở cả hai theme (CI chạy bước
   này trong job `source-sanity` của release gate).
2. Chụp màn hình trước/sau ở **cả hai theme, độ phân giải đầy đủ**, mở
   ảnh xem tận mắt — contact sheet thu nhỏ không đủ để kết luận.
3. So **failure-set** của gate trước/sau thay đổi (không chỉ nhìn màu
   xanh/đỏ của run): thay đổi UI không được thêm test fail mới.
4. `node --check` cho JS đã sửa; `node scripts/theme_runtime_sanity.js`
   khi đụng theme/shell.

## 7. Điều cấm tóm tắt

Hex/px thô ngoài `tokens.css` · cỡ chữ ngoài `--fs-*` · màu chữ tự đoán
trên nền status/accent · hai primary trên một màn hình · `outline: none`
trần · nhánh dark trong component · vùng chạm <44px · số liệu không
tabular · báo "xong" khi chưa chạy mục 6.
