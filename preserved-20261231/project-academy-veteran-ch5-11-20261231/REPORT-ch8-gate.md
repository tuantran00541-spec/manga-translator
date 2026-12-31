# REPORT ch8 gate — Academy Veteran Chapter 8 (`5826021d`)

Ngày: 2026-12-30 UTC. Không chạy ch9. Không commit/push.

## Verdict

**Mở ch9 được về mặt pipeline** (job terminal, output 88/88, session/memory đã ghi),
nhưng **ch8 chưa sạch để xuất bản**: SFX display lớn phần lớn bị preserve nguyên
glyph Hàn (blocker có chủ đích của guard, không phải double-text), một số
ghost/smear còn lọt, chữ kiến ở narration/thought. Đây là giới hạn
mask/inpaint upstream đã biết từ ch5–ch7, không phải regression mới của ch8.
Fix gốc mới phát hiện trong ch8 (genre-drift resume, dưới) đã sửa + có test;
nên để coordinator mở ch9 với code hiện tại trong working tree.

## Job / số liệu

- Job cuối: `cc1e6ffa2a6448a3a9bb4f2637ed219b`, `completed_with_blockers`,
  wall 7079s. Stage elapsed: download 0.5s, detect 1.3s (skip), translate
  424.4s, clean 141.3s (phần lớn skip), review 2500.2s, render 3770.9s,
  finish 219.9s. Review/render chậm bất thường so ch7 (995s/1215s).
- Blockers: unique=194 — retained_ink 99, render_fit 53,
  missing_translation 20, overlap_drop_unaccounted 5, page_not_processed 5,
  preserve_conflict 5, coverage_unchecked 2, qc_error 2,
  translation_language 2, seam_mirror_unaccounted 1; policy_pending=3,
  qc_queue=61. QC errors: slice 40 và 60 "Page must be active and processed
  before review fixes".
- Request job cuối: 36 River `deepseek-ai/DeepSeek-V4.1-Flash-1214`,
  prompt_tokens 381,956, cached 247,296, **cache hit 64.7%** (ch7 49.9%,
  ch6 44.9%), cost unknown.
- **Tổng paid ch8 (ledger-external, mọi lần chạy): 79 start / 78 end / 1 error**
  — pass1 59, pass2 17 end + 1 error, genre 1, text_other (memory) 1.
  Prompt tokens tổng 766,446; cached 472,064 (61.6%). Chênh lệch so 36 của
  job cuối là do sự cố resume dưới đây (đọc lại trả phí), không phải job tự nhân đôi.
- Session project `2d94ad7dccba`: generation 2 (bị reset 1 lần do bug
  genre-drift), lane_generation 1, compactions 1, pass1_turns 29,
  pass2_turns 7, chapters [Chapter 8], chapter_keys [b5c9ff3a19f9] — không
  nhân đôi segment. Memory chapter đã cập nhật
  (`memory_chapter_after_ch8.md`).
- Manifest: 88 slice, 279 box/object; vision_kind: sfx 121, speech 53,
  fragment 35, thought 23, None 17, skip 12, shout 8, narration 7, title 3.
  Mask source: text_segmenter 220, kiuyha_fast 53, closed_flat_island 4,
  border_protected_display 2. cleanup_verified False 60/88 trang;
  process_required còn ở p39, p50, p59, p64, p81.

## Sự cố giữa job + fix gốc (lỗi mới)

1. ~16:55 UTC runner+server bị SIGTERM từ ngoài giữa review (job đầu
   `52e916a5`, detect/translate/clean xong, translate 41 request, cache
   59.2%). Không phải lỗi job.
2. Coordinator relaunch `run_chapter.py 8` hai lần (job `de32fec0` bị tôi
   stop lúc 16:59 để chặn đọc lại trả phí; coordinator relaunch tiếp job
   `cc1e6ffa` lúc 17:00 — tôi không chặn nữa, monitor tới terminal).
3. **Root cause đọc lại trả phí — genre-drift resume bug:** genre được
   classify `sports-game` trong Pass2 và đóng băng vào bible; lúc resume
   genre từ bible ghi đè trước ensure_header+fingerprint → pass2_menu_hash
   đổi → header identity change → generation 2 cold reset, transcript
   72,591 → 3,203 chars; fingerprint pass1/base chứa genre+menu Pass2 →
   checkpoint bị discard (241 pass1 rows) → đọc lại toàn bộ (~36 request
   thừa + 1 pass1 của job bị stop). Không phải prompt drift (mtime prompt
   files trước lúc server load).
4. **Fix đã áp (working tree, chưa commit):**
   - `app/project_mode/session.py`: bỏ `pass2_menu_hash` khỏi
     `HEADER_IDENTITY_KEYS`, thêm `SOFT_HEADER_KEYS` — đổi menu genre chỉ
     là soft/lane change (giữ transcript, cache nguội 1 lần), không reset generation.
   - `app/translation/reader_first.py`: fingerprint pass1/base dùng
     `genre=None` và base chỉ gồm prompt Pass1; pass2_fp vẫn gắn genre.
     Lưu ý: checkpoint viết trước fix, resume sau fix sẽ invalid 1 lần
     (công thức base đổi, genre lúc lưu không khôi phục được).
   - Test mới trong `tests/test_project_session.py`:
     `test_header_genre_menu_drift_keeps_transcript`,
     `test_checkpoint_survives_genre_drift` (replay 0 paid call).
     Chạy: `test_project_session.py` + `test_ch7_heavy_fixes.py` = **23 passed**.

## Eye-check 88/88 (forensic-ch8, 22 grid raw|detect|clean|render)

Phân loại theo trang (một trang có thể nhiều mức; lấy mức nặng nhất):

- **Sạch/đạt:** p0 (credit preserve đúng), p2, p4, p9, p15, p17, p21
  (title preserve), p22, p26, p28, p35, p39, p42, p43, p46, p47, p51, p53,
  p57, p58, p60, p62, p73, p74, p75, p77–p80, p83, p87 (credit preserve).
  Dialogue/thought/narration dịch đúng, bubble sạch.
- **Nhẹ (ghost mờ, chữ kiến, lệch vị trí SFX, còn đọc được):** p3, p5, p7,
  p11, p14 (cắt seam), p16, p19, p20, p23, p24, p29 (Ợc/Ực tí hon), p30,
  p31 (Khẽ lướt dọc), p32, p33, p34, p41, p44 (Rành rọt sai nghĩa SFX
  또박 + bubble trên-trái trống), p45 (thiếu Bốp thứ 3), p48, p49, p50,
  p54–p56, p59, p61, p66, p68, p71, p76, p81, p82, p84 (footnote kiến).
- **Nặng (glyph Hàn preserve nguyên khối lớn / double-text rõ):** p1, p6,
  p8, p10, p12, p13, p18, p25, p27, p36, p37, p38, p52 (Ực to trên ghost),
  p63–p65, p67, p69 (Xoẹt chồng smear đỏ), p70, p72, p85, p86.
  Đây chủ yếu là guard `sfx_uncleaned_verdict` preserve + blocker
  `uncleaned_source_box` (50 verdict trên 33 trang) — đúng thiết kế
  fail-closed của fix ch7, cần mask/inpaint upstream tốt hơn mới hết.
- **False alarm:** retained_ink metric (176 box ≥0.20, kể cả dialogue sạch
  ~0.59) không đáng tin ngoài outlier >0.7; page_not_processed 5 và
  coverage_unchecked 2 không tương ứng trang hỏng khi soi mắt;
  missing_translation 20 phần lớn là fragment/empty-read/credit/title
  preserve có chủ đích; box giả trên speedline/mắt (p51, p57) không phá art.
- **Empty-read clean phá art:** 43 object empty-read (fragment 20, None 17,
  speech 3, skip 3) trên 28 trang, bị clean ở lần chạy đầu (trước fix
  skip-clean). Soi raw vs clean: không thấy phá art đáng kể ngoài vùng
  SFX vốn đã smear/preserve; **re-render đủ, không cần re-clean** cho ch8.
  Fix skip-clean đã có trong code cho chương sau.

## Gate re-render (áp fix ch7 lên ch8)

Bối cảnh khác kế hoạch ban đầu: job cuối chạy trên server load code 17:00
UTC **đã có** guard SFX mới + empty-read skip-clean, nên render shipped
không còn là arm cũ. Gate vẫn chạy đủ hai lớp, không paid request:

1. Snapshot gate `gate_ch8_fix.py` (260s, 0 error): guards clear 137,
   uncleaned_source_box 51, ant_text 8, dedup_frame 5, low_render_contrast
   2, below_readable_floor 1, mask_overflow 1, merged_source_box 1,
   placement_unverified 1; residue retained 94 + outside_box 23.
   Changed >200px so shipped: 35 trang — soi đủ 6 contact sheet
   (`forensic-ch8/crops/gatefix_sheet*.jpg`): khác biệt là ngữ cảnh
   seam/layout của snapshot từng trang, vài chỗ snapshot **tệ hơn**
   shipped (p77 bubble trống, p85 mất RẦM!, p56 Á! tí hon) và vài chỗ
   preserve glyph thay ghost (p19, p72). Snapshot không authoritative;
   không áp snapshot lên output.
2. Global-seam re-render `rerender_ch8_main.py` (185s, 0 error, backup ở
   `backup-ch8-output-before-fix-render/` + manifest backup): chỉ **2 trang
   đổi >200px — p13 (6074px) và p38 (3986px)** — và cả hai là sửa đúng
   hai bubble trống của shipped (p13 "Chết tiệt...", p38 "Phù, suýt nữa
   thì..."; shipped bị guard low_render_contrast/context chặn, bản dịch
   đã có trong manifest). Output hiện tại trong `data/output/5826021d`
   là bản global re-render này; 86/88 trang còn lại giữ nguyên shipped.

## Lỗi còn lọt (chưa fix, ngoài phạm vi gate này)

- SFX display lớn preserve nguyên glyph: 50 `uncleaned_source_box` —
  upstream mask (mask_share thấp) + LaMa; cần cải tiến detect/mask/inpaint,
  không vá guard thêm (đã có discriminator từ ch7, FP còn lại không tách được).
- Ghost/smear medium còn lọt ở các trang nhẹ liệt kê trên (p5, p7, p20,
  p23, p24, p36, p52, p69, p82...).
- Chữ kiến narration/thought (ant_text 8: p1, p34, p41×3, p44, p55, p75)
  và below_readable_floor p37; low_render_contrast p13 (đã hết ở global
  re-render) + p77 trong snapshot.
- Dịch SFX sai nghĩa p44 "Rành rọt" (또박); SFX bị lệch khỏi vị trí gốc
  (p37 RẦM! rơi xuống dưới seam, p50 Xoẹt lệch phải, p82 Sột soạt lệch).
- Review/render rất chậm (2500s/3771s) — chưa trace, có thể contention;
  global re-render chỉ 185s nên không phải renderer tự thân chậm.

## Artefact

- `forensic-ch8/` (sheets, grids, metrics.json, SUMMARY.md),
  `forensic-ch8/contact-heavy.jpg`, `forensic-ch8/crops/`
- `gate-ch8-fix-result.json`, `rerender-ch8-main-result.json`,
  `job-ch8.json`, `monitor-ch8.log`, `ledger-external.jsonl`
- Backup: `backup-ch8-output-before-fix-render/`,
  `backup-ch8-manifest-before-fix-render.json`
- Disk còn trống ~57G. Không chạy ch9.
