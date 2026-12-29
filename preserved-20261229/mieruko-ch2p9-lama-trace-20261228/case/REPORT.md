# Mieruko-chan ch2 p9 unreadable — trace (2026-12-28)

Worktree `feat-project` 9ad4fbed9, READ-ONLY (git status sạch, không sửa/commit).
Source tải lại MangaDex chapter 1883dfbf-b89b-4791-b7be-69b1ba89cc8c index 9
(`n10-a9b30c...png`, 975x1400) vào /tmp. Chạy thật 2 đường:
(1) server project-mode 1 trang (FPT Qwen4-35B-A3B, env như run_chapter.py,
appdata bind-mount /tmp) — 67s, region/cap/container khớp metrics cũ
(309,1019,436,1106, cap20, bubble, verified_balloon=true),
translation mới "NHÌN KIA, KHÔNG CÓ GÌ--";
(2) `_process_page` trực tiếp + monkeypatch log screentone/inpaint từng pass.
Ảnh: `panel-src-mask-clean-render.jpg`, `similar-d04b98ab-p11-clean-sign.jpg`.

## Verdict

Mảnh đen quanh chữ KHÔNG phải leftover original, KHÔNG phải fragment object,
KHÔNG phải rim/clamp. Là **ghost do screentone fill đóng dấu viền bubble/mép
tóc vào trong bubble trắng**, reclean LaMa gỡ một phần rồi bị gate
"clean screentone" chặn, cộng (ở render cũ) ant text + zero-font stroke cố
định làm dính chữ. Tổ hợp 3 lớp, lớp gốc là screentone. HEAD 9ad4fbed9 sửa
lớp render (chữ to, đọc được) nhưng ghost trong clean VẪN CÒN nguyên
(274px đen trong box, quanh dòng "KIA,").

## Số pixel (dark = gray<100, trong box 309,1019,436,1106)

| Stage | dark px | ghi chú |
|---|---:|---|
| Source ink | 2046 | 3 dòng SEE,/THERE'S/NOTHI-- |
| Mask (stored) | 6306 | phủ ink 2046/2046 = 100%, uncovered 0 |
| Clean sau inpaint#1 (screentone) | 798 | filled dark 877/9188 write px = 9.5% |
| Clean sau reclean LaMa | 274 | ∩ source ink chỉ 2px → không phải leftover tại chỗ |
| Old render | 1746 | ∩ clean 113px; phần còn lại render ink + stroke dilation |
| New render HEAD | 2592 (trong box) | ∩ clean 274/274: ghost còn nguyên dưới chữ to |

- Clean fragment columns: x mod 9 chỉ có residue 0–6, thiếu hẳn 7,8 →
  chu kỳ dọc 9px. Lattice vector đo được: **(-9, +1)**.
- Mô phỏng lại phép copy của `try_screentone_fill_with_mask` khớp filled
  **100% pixel**. Nguồn của 877px đen: 388px từ x local 36–59 (mép tóc +
  viền bubble trái, global x≈297–320), 489px từ x local 180–186 (viền
  bubble phải, global x≈441–447). Không pixel nào từ chữ gốc.
- Ring 9px quanh write-mask: 1856px, **100% trắng 255**, 0% đen. Fill tự
  đưa 9.5% đen vào vùng mà context kề bên trắng tuyệt đối.

## Cơ chế (file:line, HEAD 9ad4fbed9)

1. Manga profile bật `prioritize_screentone=True`
   (`app/pipelines/manga.py:96`).
2. `_smart_paint_region` thử screentone **trước** smart-fill-color và
   flat-bubble fill (`app/inpaint/lama_inpainter.py:1481-1486`, trước
   `:1489` và `:1537`). Bubble trắng đáng lẽ flat-fill, không bao giờ tới lượt.
3. `try_screentone_fill_with_mask` (`app/inpaint/screentone.py:196`):
   crop 223x183 (box + 48px pad) chứa tóc đen trái, viền bubble, gradient
   xám. FFT lattice (`_best_lattice_vectors:110`) ra vector (-9,1) từ
   context đó; `_has_crossing_linework:156` không veto; low-chroma qua
   (manga B/W luôn qua). Fill = mask 6993px + halo trắng 2195px = 9188px.
4. Vòng copy (`screentone.py:248-264`): mỗi pixel fill lấy mẫu đầu tiên
   theo shift k·(-9,1) rơi vào `clean_ctx`. Pixel sâu trong mask: shift
   nhỏ còn nằm trong fill/halo (invalid), shift đủ lớn thoát ra ngoài
   bubble → trúng viền/tóc đen → stamp vệt đen mỗi 9px.
5. Leftover/reclean (`app/page_processing.py:894-919`): residual box
   (309,1039,436,1088) mask 1049px, LaMa gỡ 798→274px. Vòng 2 bị
   `_is_clean_screentone` (`app/inpaint/cleanup_verification.py:303-314`)
   chặn: chính fragment chu kỳ 9 tự khớp `has_periodic_screentone`
   (vectors [(-9,1)] đo trên rect residual) + CTD không đọc ra chữ →
   coi là tone sạch, skip. Manifest: `cleanup_verified=true`,
   `residue_regions=[]` — verify mù vì chỉ tìm retained source stroke
   (chỉ còn 2px tại vị trí gốc).
6. Render cũ: compose trong letter column 127x87 → ant text 2 dòng
   cap~15px + zero-font auto stroke=2/min_rad floor (đã sửa ở HEAD:
   `text_renderer.py` stroke scale, `zero_font.py:1042` floor scale)
   → glyph dính vào ghost tick → unreadable (Decision2 p=0.91,
   overlap 0.61, leftover_orig chỉ 0.089 — đúng là không phải leftover).

## Case tương tự (Decision2 audit)

- Manifest còn trong `~/workspace/manga-main/data/processed`: screentone
  fill xuất hiện 14 trang / 4 chapter (d04b98ab 6, 7e9a22e3 7, 62826b2f 1,
  8c74c0cd 0). 6 trang trong số đó nằm trong severe-render
  (d04 p10/p11/p27/p50, 7e9 p31/p35).
- **d04b98ab p11 chứng minh cùng cơ chế bằng mắt**: biển/bubble trắng
  "THE TRAIN TO BERLINT..." clean bị stamp sọc dọc đều khắp mặt biển
  (ảnh kèm). Ghost metric box đó: clean đen không-trong-raw 1125px,
  kept 294px.
- Các trang screentone còn lại chưa chứng minh từng trang (fill trên nền
  tone thật là hợp lệ); signature để quét: `screentone_fill_regions>=1`
  + clean dark trong box mà raw không đen + chu kỳ cột đều.

## Fix đề xuất tối thiểu (chưa làm — read-only)

1. **Guard hậu kiểm trong `try_screentone_fill_with_mask`** (1 chỗ, phủ cả
   bubble lẫn biển trắng): sau khi synth, nếu ring kề write-mask gần như
   trắng phẳng (vd ≥98% px ≥235 ở ring 9px) mà filled đưa dark<100
   >1% write px → return None (rơi xuống flat/smart/LaMa). Case này:
   ring 100% trắng, filled 9.5% đen → reject chắc chắn; tone thật có
   ring không trắng nên không đụng.
   Hoặc tương đương: dời screentone xuống sau `_smart_fill_color` +
   `_fill_flat_bubble_interiors` trong `_smart_paint_region` — nhưng biển
   trắng không phải bubble_mask sẽ vẫn lọt, nên guard hậu kiểm chắc hơn.
2. **Bỏ tự-chứng-nhận ở reclean**: `_is_clean_screentone` không exempt
   khi rect nằm trong bubble đã verified / ring trắng; hoặc verify_cleanup
   đếm thêm clean-dark trong letters_mask giãn nở bất kể vị trí raw
   (ghost 274px sẽ bị flag thay vì verified).
3. Test hồi quy: p9 này (expect clean dark trong box ≈0, screentone
   reject) + d04 p11 sign + 1 case tone thật (fill vẫn nhận).

## Obstacles

- Appdata gốc mất (/tmp) → repro bằng run mới; translation lệch nhẹ
  ("GÌ--" vs "G--") không ảnh hưởng cơ chế clean.
- Quota workspace chạm trần giữa chừng (Errno 122): đã dọn __pycache__
  trong wt, ghi panel/report sau đó OK. File trung gian ở /tmp/mieruko-p9
  (source, clean từng pass, mask, log trace) — mất khi VM thay.
- Chưa quét mắt từng trang screentone còn lại; chỉ p9 + d04p11 là proven.
