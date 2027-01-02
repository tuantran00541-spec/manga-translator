# Monster's Streamer Star ch1 — Project test gate

- Code: `feat-project` `94c1fcec`; project `a3fefda2ac63`, chapter `9c5cda06`, job cuối `a095c11b`.
- Source Asura tải qua GitHub Actions run `52967973675`: 31 ảnh, upload thành 108 slice.
- Kết quả job: `completed_with_blockers`, mọi stage 108/108, translated 358, wall lượt resume 12.358s. Runtime restart giết lượt đầu ở detect 92/108; resume tái dùng detect tới 95/108 rồi chạy tiếp.
- Lane: 100millionseek `deepseek-v4.1-flash-free` tới translate 35/39, user lệnh đổi River DS1214 lúc 22:36 +07; River phục vụ Pass1 còn lại, genre, vision_other và toàn bộ Pass2. Memory chapter vẫn gọi 100millionseek 1 request.
- Physical ledger: 150 request kết thúc, prompt 276.147, completion 160.596, cached 81.152 (29,4% toàn bộ; River Pass2 cached 81.152/116.240 = 69,8%), cost unknown. 100millionseek 117 request, 58 lỗi 413 vì free cap body <2MB, mỗi lượt Pass1 phải shrink rồi retry; latency cộng dồn 9.230s. River 33 request, 0 lỗi, latency cộng dồn 375s.
- QC: unique_blockers 307 — render_stale 107, retained_ink 73, missing_translation 59, preserve_conflict 31, story_object_missing_ocr 28, waterfall_blocker 4, coverage_unchecked 2, overlap_drop_unaccounted 1, page_not_processed 1, render_error 1.
- Forensic 108/108 slice, 621 box, 619 text object. Mask source: text_segmenter 323, kiuyha_fast 268, closed_flat_island 28, local_ink 1, border_protected_display 1. Flags: retained_ink>=0.20 ở 291 box, empty_translation_with_source 135, low_proposal_conf<0.25 118, no_ctd_letters_mask 268. Residue retained_source_ink 54 + outside_box 39.
- Eye-check raw|detect|clean|render mẫu p000–p003, p052–p055 và output p000 full-resolution: credit Asura preserve nguyên; bubble/UI clean sạch, không phá art rõ; SFX Hàn p002 và DING/LIVE còn preserve. Nhưng render thật chỉ có `page_000.png`; p001–p107 không có output render, forensic cột render là clean fallback. Bubble/UI trống hàng loạt vì global seam render fail: `Zero-Font does not cover all graphemes` — bản dịch có ký tự như 👀, ♡, ✝. Đây là lỗi nặng nhất, cổng ch1 chưa đạt, không chạy ch2.
- Disk lúc xong còn 54G trống. Forensic sheets/grids 147M đã nén/gọn sau eye-check, giữ summary/metrics/contact; source và chapter data giữ để trace/fix render.

## Fix + render lại (2026-12-31 23:37 +07 lệnh user)
- Fix local (chưa commit): `drawable()` strip ký tự trang trí So/Sk/Sm/emoji Zero-Font không vẽ được thay vì ném lỗi giết cả trang; box symbol-only -> rỗng, renderer flag riêng `unsupported_glyphs`/`symbol_only_text` thay vì sập chapter. Test mới `test_zero_font_strips_decorative_symbols_instead_of_failing_page` pass; test_font_catalog+cascade 6 pass 1 skip (test_zero_font lỗi collect có sẵn trước fix).
- VM restart 23:41 +07 giết lượt render đầu; chạy lại xong: output đủ 108/108 page, fit_blockers 0, finish_blockers 164 (retained_source_ink 73, dialogue_missing_translation 59, preserve_conflict 31, process_required 1).
- Eye-check full-res p005/p064: thoại render đúng chỗ, ♡/👀 strip sạch không để lại rác; còn overlap UI đáy p005 ("INTI...TIẾT LỘ") và vệt đen/mờ trong chat box p064 — lỗi clean/màu cũ, không phải render-killer.
- Source ch2–16 tải sẵn qua GitHub Actions run 53001361700 (15 chapter, 306 ảnh) vào source-dl/chapter-2..16. Tiếp tục ch2 bằng River DS1214.
