# Worker B — trace cơ chế lỗi manga render/clean, feat-project tip 3a66f71c1 (2026-12-28)

Worktree `translator-project-lama-20261228/wt` sạch, đúng tip. Chỉ đọc + repro, không sửa code.
Repro: `repro_b.py` (geometry thật metrics-ch1/ch2 qua `render_text_in_box`, style giống caller:
bubble+compose+anchor_center+wrap_width=region width), `repro_b2.py` (đối chứng font TTF thật),
`repro_b_sheet.jpg`. Chạy bằng venv /tmp (cv2/regex/loguru cài thêm, system python thiếu).

## Kết luận gốc (3 cơ chế sinh phần lớn lỗi)

1. **Frame = cột chữ nguồn, không phải bubble.** Region manga oval cao chỉ rộng 44–90px
   (WOW 45x81, SKIRT 44x78, SEE-ME 60x160) trong khi bubble thật ~150px. Caller khóa
   `wrap_width = region width` (`page_renderer.py:631`), compose còn kẹp wrap theo
   letter column (`text_renderer.py:1830-1837`). VI dài hơn EN → compose shrink từ
   preferred 41 (=34×975/800) xuống floor đọc 14 (=12×1.218). Đây là ant text thật;
   `source_cap_px` median 13–14 chỉ là cap-height EN thật trên trang 975px, không phải
   thủ phạm (matching cho font ~23, base preferred lấy max với body 41 ở
   `text_renderer.py:1857-1860`). Vòng anchor/cap delete 30c66fb8e/f59f15af8 đã bỏ
   mask-anchor + preferred cap nhưng giữ nguyên frame cột-chữ này.
2. **Zero-font là lettering mặc định và metrics của nó nói dối fit logic.**
   `font_catalog.json`: `zero_font:true, records:[]`; `default.ttf` không tracked,
   thiếu file → lặng lẽ ZeroFontFace (`font_metrics.py:45-46`). Advance/char ở size 22:
   zero 8.1–9.0px vs DejaVu Bold 14.0–15.4px (~58%). Fit tưởng chữ vừa box hẹp ở
   size 22. Thêm stroke cố định: `RENDER_AUTO_STROKE_WIDTH=2` (`parameters.py:294`,
   áp ở `text_renderer.py:977-978`) + `min_rad=0.85` floor (`zero_font.py:1041-1042`)
   không scale theo cap_h (=0.60×size): ở size 14 advance ~5.4px mà nét hiệu dụng
   ~5.7px → glyph dính/overlap, counter đóng. Đó là overlap ch2p9 + ant không đọc được.
3. **Mọi guard đều "flag review rồi vẫn sơn / vẫn xóa", không cơ chế nào đảo quyết định sai:**
   collision → force-paint đè (`page_renderer.py:1096-1113`, từ aa0c2d8e5);
   spill khỏi letter box → chỉ `art_overlap` review (`:1116-1120`);
   skip → xóa chữ + flag, không dịch lại (dưới); residue → blocker, không reclean thêm.

## Bảng trace từng nhóm

| # | Nhóm | Cơ chế file:line (tip) | Còn sống? | Bằng chứng repro/số |
|---|---|---|---|---|
| 1 | VI xoay dọc 90° | Fallback dọc `text_renderer.py:1186-1253`: aspect≥1.6 (`VERTICAL_ASPECT_MIN:611`) + horizontal không đạt floor/fit + probe xoay lớn hơn → `_render_vertical_rotated_text_in_box:665`. Đường 2: `page_renderer.py:770-805` render fail + h≥1.8w, w<90 → retry `angle_deg=-90` | **Sống** | Repro `ant_wet` 76x140 cap14 → `vertical_rotated=True, angle=-90, size22` (ngang bị ép floor). WOW/SKIRT synthetic ra ngang size14 tràn frame (ink SKIRT y1064-1192 vs frame 1089-1167) — bản thật xoay do mask/attempt khác, cả 2 đường đều còn |
| 2 | Ant text | Frame cột chữ + `wrap_width` khóa (trên); floor `RENDER_MIN_READABLE_FONT_SIZE=12` (`parameters.py:285`) scale theo `REFERENCE_PAGE_WIDTH=800` (`text_fitting.py:36`) → 14px ở 975px; compose shrink không sàn theo bubble | **Sống** | Repro: WOW size14/4 dòng, SKIRT 14/5, SEE-ME 18, SALT cap9 17, ROSARY 14 tràn frame; control box rộng 260x160 cùng text/cap → size55. Cap không quyết định, bề rộng frame quyết định |
| 3 | Glyph overlap | Zero-font advance 58% font thật + stroke cố định 2 + min_rad floor (trên); cộng force-paint khi collision `page_renderer.py:1096-1113` sơn bất chấp `actual_collision` | **Sống** | Repro overlap ch2p9 127x87 cap20: zero size22/2 dòng (ảnh mẫu dính chữ), DejaVu size18/3 dòng đọc được. Sheet: mọi case size≤22 glyph dính |
| 4 | Leftover EN không clean (WOW) | Clean chỉ chạy trên box `safe_to_inpaint` (`page_processing.py:781-806`); leftover/page-rescue bị gate preserve/deferred + residual (`:894-962`); `verify_cleanup` chỉ quét box safe (`cleanup_verification.py:358-362`) → chữ ngoài box vô hình với mọi net. WOW region (149,660)-(194,741) nằm ở lobe dưới, bubble EN thật ở trên → detector geometry lệch 1 bubble, không có cross-check ink-trong-region khớp OCR (chỉ có khi anchors path `page_renderer.py:196-213`) | **Sống** | Ảnh ch1-p1: EN nguyên vẹn + VI WOW xoay ở bubble dưới. Pass1.5 không liên quan: opt-in `MANGA_PASS15_SAVE`, `pass15_save_filter` không nơi nào set (`page_processing.py:565` là chỗ đọc duy nhất) |
| 5 | Lost dialogue classify skip | Kind=skip từ Pass1 là terminal: chỉ vào Pass2 nếu có bubble evidence (`reader_first.py:1584-1588`); rescue OCR chỉ khi raw rỗng + bubble (`chapter_flow.py:958-1002`); nhánh skip ghi translation="" + flag I-T3, clean vẫn xóa (`chapter_flow.py:1153-1214`, `_collect_pass1_skip_and_preserve:248-266` skip+has_ink → không preserve) | **Sống** | ch1p5 "I'M PROBABLY..." raw đọc được, cap11, region 102x154 → bubble trống đã clean. Container không phải bubble/verified là mất, bất kể text là câu thoại |
| 6 | Clean residue 16/11/12, clean_errors=0 | clean_errors chỉ đếm exception. Residue = `verify_cleanup` retained ink ≥25% seed hoặc delta-retain ≥55% (`cleanup_verification.py:424-427`) sau khi reclean cạn: `LEFTOVER_PASSES=2` (`page_processing.py:212,894`), page rescue chỉ khi `residual_rounds<2` (`:916`), gate `min_pixels/min_share` (`cleanup_verification.py:299`) | **Một phần đã chết**: số Mieruko đo **trước** cb1caa78b (rim-band veto); bench part3 sau fix retained ink manga 18,508→13,636px (−26%), blocked letters 30,601→0. Còn sống: compact clamp cắt chữ ngoài interior (worst box 57% ink retained, part3 OPEN) + reclean gate | Không repro lại LaMa (part3 đã bench paired). Residue còn lại dự kiến giảm ~1/4, chưa về 0 |
| 7 | Stray fragment đè art, chữ nhỏ mép trang | Detector tách fragment ("CAN"→"NHÌN" 46x56 cap=None) thành object độc lập; dedup chỉ khi trùng translation + overlap (`page_renderer.py:228-252`); authorized=None + spill → vẫn sơn, chỉ flag (`:1116-1120`); force-paint collision (nhóm 3); frame mép trang không clip ink tràn | **Sống** | Repro SKIRT ink tràn frame 25px mỗi phía vẫn return thành công; ch1p3 "NHÌN" đè art |

Dữ liệu cũ: manifest 8c74c0cd (15pp/31 obj, cap median 18, region width median 98) và
d04b98ab (72pp/762 obj, cap 19, width 105) — frame rộng hơn Mieruko (44–90) nên ant/rotation
ít lộ; render 23–24/12 là code trước anchor-delete, không dùng kết luận cơ chế hiện hành.
Cơ chế trên đều verify trên tip bằng repro, không phải lỗi dữ liệu cũ.

## Đề xuất xóa cơ chế gốc (xếp theo tác động manga)

1. **Xóa wrap theo cột chữ nguồn**: bỏ `wrap_width=region width` (`page_renderer.py:631`)
   và kẹp `anchored_wrap` theo letter_w (`text_renderer.py:1830-1837`); compose trong
   inner_frame/bubble outline. Frame phải là bubble (mask inscribed/outline khi có,
   mở rộng region theo bubble khi verified), không phải letter bbox.
   Rủi ro: narration box manhwa tràn biên (case murim ch4p60 trong comment) — giữ kẹp
   chỉ khi container=box/screen, bỏ cho bubble/spiky. Test: case WOW/SEE-ME size ≥28
   ngang; murim narration không tràn; frame_anchor suite.
2. **Xóa stroke cố định cho zero-font**: stroke + min_rad scale theo cap_h
   (stroke_w=0 khi size<28 hoặc tỉ lệ cap_h), hoặc ship `default.ttf` thật và xóa
   fallback lặng lẽ `font_metrics.py:45-46` (thiếu font = lỗi rõ). Rủi ro: chữ mỏng
   trên art phức tạp — halo/contrast đã có đường riêng. Test: advance vs ink width
   size 14/18/22, counter mở; overlap case đọc được.
3. **Xóa rotation fallback cho dialogue**: bỏ `text_renderer.py:1186-1253` +
   `page_renderer.py:770-805` cho container bubble/spiky (giữ `angle_deg` từ detector
   cho SFX/free thật sự dọc). Ngang ant + review còn sửa được, xoay dọc là hỏng hẳn.
   Sau fix 1, horizontal sẽ đạt floor ở đa số case. Test: ant_wet không xoay.
4. **Xóa gate bubble-evidence cho skip có text câu**: `reader_first.py:1586` bỏ điều
   kiện `_is_bubble` khi raw_text là câu đọc được (không watermark/art) → vào Pass2;
   `chapter_flow.py` nhánh skip không còn là terminal cho text như vậy.
   Rủi ro: credit/SFX bị dịch — watermark regex + `_looks_like_art_text` vẫn chặn.
   Test: ch1p5 case vào Pass2; credit "Presented by..." vẫn skip.
5. **Xóa force-paint + sơn-khi-spill**: `page_renderer.py:1096-1113` chỉ sơn khi
   collision share nhỏ; spill >50% ngoài authorized/letter box → không sơn, blocker.
   Đánh đổi mất thoại ↔ overlap: overlap unreadable tệ hơn blocker rõ ràng.
   Kèm dedup fragment chứa trong object lớn hơn cùng trang (CAN case).
6. **Leftover/residue**: bỏ gate `safe_to_inpaint` trong `verify_cleanup` (quét cả
   page-leftover detector boxes) để chữ ngoài box thành residue blocker thay vì vô hình;
   compact clamp fallback unclamped khi letter coverage <70% (đề xuất part3, cần bench paired).
   Rủi ro art damage — part3 số reclean +10k damage/−5.2k retained, phải gate theo budget.

## Obstacles / OPEN
- Manifest Mieruko gốc mất theo /tmp/part2: không có container/verified_balloon/letter_bounds
  thật của từng object; repro giả định letter_block=region, không bubble_mask. Rotation
  WOW/SKIRT không tái hiện đúng đường (ra ngang tràn frame) — cơ chế xoay chứng minh qua
  ant_wet + code, đường cụ thể của 2 case kia OPEN.
- Không chạy lại clean/LaMa cho nhóm 4/6 (dựa bench part3 paired + code trace).
- Zero-font có phải lettering dự định production hay thiếu font đóng gói: catalog ghi
  zero_font:true nhưng coordinator/user cần chốt — đề xuất 2 có 2 nhánh tùy quyết định này.
