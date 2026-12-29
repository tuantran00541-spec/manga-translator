# Xóa cơ chế lệch anchor + chữ nhỏ hơn box Kiuyha — 2026-12-28

Phản hồi user 07:26 +07 trên `ch2p20-after.png` (vòng aa0c2d8e5):
“Xóa rồi nó vẫn nằm lệch vị trí và vẫn nhỏ hơn cái box của kiuyha là sao nhỉ”.

## Verdict

Ba cơ chế còn lại đã bị xóa, không vá rule bù:

1. **Single-chamber mask-bbox anchor** (`app/render/text_renderer.py`, nhánh
   `use_mask` cũ quanh dòng 1856–1886 của aa0c2d8e5): anchor bị ghi đè thành
   tâm `bubble_mask.bbox` — bbox gồm đuôi bubble — và frame bị clamp vào mask.
   Nay single-chamber frame = Kiuyha frame, anchor = anchor caller truyền
   (Kiuyha/letter anchor). Mask chỉ còn tách double-lobe thành chambers.
2. **Preferred cap** `preferred = min(preferred, max(floor, body_cap, source_match))`
   (dòng ~1837 cũ): size bị khóa ở source-match dù block nhỏ hơn letter block.
   Nay preferred theo source letter block: probe block ở size source-matched,
   scale hai chiều về letter block, clamp 0,75–1,35 (chữ ngắn trong letter box
   khổng lồ không phình; bản dịch dài hơn nguồn không tràn box). Không fill
   mù chiều cao bubble (thử xóa cap đơn thuần cho size 164, block 597×642 —
   loại, ảnh `ch2p20-candidate-delete-only.png`).
3. **Tight/half fit attempts cho anchored dialogue**
   (`app/render/page_renderer.py:639`): attempt letter-box co frame quanh
   anchor, rank lines-first chọn attempt 1 dòng size 30 thay vì Kiuyha frame
   size 60 (Genius ch2 p5). Anchored dialogue chỉ render Kiuyha coords.

Kèm theo: `letter_block` (letter_bounds thật) tách khỏi `source_letter_box`
(placement anchor union = cả region) để sizing không dùng region; wrap theo
letter column khi hẹp hơn Kiuyha frame (murim ch4 p60 region 576 vs letter
column 460, wrap frame-wide tràn viền narration box).

## Case ch2 p20 (ce2e4778, text_32e683d92bc940b2)

Kiuyha 97,342–811,1028 = 714×686, tâm (454,685). Letter 177,606–746,762 =
569×156, tâm (461.5,684). Mask bbox 139,366–783,1177 = 644×811, tâm
(461,771.5).

| | Trước | Sau |
|---|---|---|
| size / preferred | 67 / 67 | 83 / 83 |
| ink bbox | 233,709–692,834 = 459×125 | 176,607–733,763 = 557×156 |
| offset tâm Kiuyha | (+8.5, +86.5)px | (+0.5, 0)px |
| offset tâm letter | (+1, +87.5)px | (−7, +1)px |
| guard | clear | clear, edge_clearance 43 |

Ảnh: `ch2p20-before.png`, `ch2p20-after.png` (eye-check full-resolution:
chữ giữa bubble, không tràn mép, không dính đuôi).
Số: `repro-before.json`, `repro-after.json`, script `repro_ch2p20.py`.

## Quét 4 chapter Genius (549 verdict, 537 sized)

`scan.py`, `scan-before.json`, `scan-after4.json`. Before = aa0c2d8e5
(stash edit, chạy lại), after = code vòng này.

| Chỉ số | Trước | Sau |
|---|---|---|
| guard clear | 525 | 527 |
| recomposed | 2 | 0 |
| below_readable_floor / skipped_collision | 6 / 2 | 6 / 2 |
| size median / p10 / p90 | 60 / 42 / 81 | 60 / 40 / 86 |
| size ≤38 | 45 | 47 |
| cap_ratio <0,75 | 4 | 10 |
| ink_w <0,7 letter_w | 106 | 100 |
| ink_h <0,7 letter_h | 268 | 215 |
| \|offset_y Kiuyha\| >50px | 27 | 16* |
| \|offset_y Kiuyha\| median / p90 | 2.5 / 26.0 | 0.5 / 1.0 |
| size đổi | — | 477 (271 tăng, 206 giảm về letter block) |

\* 16 outlier gồm capture mismatch trùng text (ink không overlap region);
trên 520 object ink overlap region: offset_y median 0.5, p90 1.0.
cap_ratio <0,75 tăng vì preferred nay fit letter block/Kiuyha frame thay vì
phình theo mask frame lớn hơn region (vd KHÔNG ĐƯỢC. size 200→93 trong
region 416×220; HÊ HÊ... 130→85 trong 241×150) — đó là hết tràn, không
phải chữ kiến. Size ≤38 còn lại là frame hẹp thật.

## Double-bubble / mất thoại / tràn

- Murim ch4 p60 render lại: 3/3 rendered, skipped rỗng, guard clear ×3
  (trước stacked ×1). Double-lobe tách đúng hai lobe, size 50, 7 dòng;
  narration box trên size 66, 4 dòng, trong viền. Ảnh
  `murim-ch4p60-after.png`, eye-check full-resolution.
- Scan 4 chapter: skipped_collision 2→2, below floor 6→6, clear 525→527.
  Không mất thoại mới, không tràn mới (ink > region w/h: 4/1 trên 520).

## Test

- Mới/cập nhật `tests/test_frame_anchor_sizing.py`: mask-tail bbox không kéo
  anchor/không shrink (hình học ch2p20), centroid mask bị bỏ qua, anchor
  Kiuyha giữ nguyên.
- Regression: frame_anchor + ant_lost_delete + double_bubble + invariant
  c1/j1/m1/r3 + render_containment + seam_double_bubble: **79 passed,
  1 failed pre-existing** (`test_frame_derived_size_is_a_ceiling...`
  preferred 48 vs 40, fail sẵn trên aa0c2d8e5, stash verify).
- Balloon pipeline 6 fail cũng pre-existing trên base (stash verify cùng
  đợt). Waterfall + chapter_flow: 72 passed (cùng 1 fail pre-existing trên).

## Obstacles / OPEN

- Chưa rerun gate 4 chapter + Decision 2 sau deletion; chưa claim dứt điểm
  bằng scan object-level. Lên main vẫn chưa sẵn sàng (dịch mean ~0,54,
  quota seam, lỗi còn lại).
- cap_ratio <0,75 còn 10 object fit frame hẹp/letter block; size 13–38 ở
  frame hẹp thật vẫn OPEN như vòng trước.
- Kind exclusion sfx/title/skip ngoài bubble giữ nguyên (quyết định sản
  phẩm của user).
- Offset outlier capture trùng text trong scan script, không phải render
  thật; số offset chính đã lọc overlap region.
