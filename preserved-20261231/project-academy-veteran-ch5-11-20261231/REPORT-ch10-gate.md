# Academy Veteran ch10 — cổng chapter (River DS1214)

Ngày: 2026-12-31 (+07). Lệnh user: “Chạy nốt ch10 đi sài river làm cho xong”.
**Ch10 đã chạy xong. Chưa chạy ch11.** Không commit/push.

## Kết quả job

- Chapter `3660f9c3`, 25 ảnh nguồn, **84 slice**, output **84/84** `page_000.png`…`page_083.png`.
- Job cuối `b7a47e2dc77642e29d1fca7f8e39da07`: **completed_with_blockers**, mọi stage done 84/84 (download/detect/translate/clean/review/render), finish 1/1.
- `state.json` ch10 = `done`, lane `river`; `projects.json` Chapter 10 = `done`, provider/model River `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
- QC warning nguyên văn: `unique_blockers=332, by_kind=coverage_unchecked:84,missing_translation:33,overlap_drop_unaccounted:3,page_not_processed:6,preserve_conflict:7,qc_error:4,render_fit:29,retained_ink:81,seam_mirror_unaccounted:1,translation_language:2,waterfall_blocker:82, policy_pending=2, qc_queue=53`.
- Số gate trên **không** đồng nghĩa ảnh sạch; phần eye-check bên dưới mới là phán quyết ảnh.

## Request / cache / cost (ledger job cuối, cộng dồn mọi attempt River)

- **119 request**, cost **unknown** (119/119 unknown-cost, `total_cost_usd=null`).
- Prompt **2.517.254**, cached **2.119.424 = 84,2%**, calls có usage 118, calls có cache hit 102.
- Translate: 112 request, prompt 2.501.871, cached 2.114.048 = **84,5%**, completion 134.157, reasoning 80.804.
- Pass1.5: **7 request**, prompt 15.383, cached 5.376 = 34,9%, completion 1.527. Log clean: 7 lượt gọi thật, kept/dropped = 4/0, 6/0, 2/1, 13/0, 6/0, 3/0, 7/2 (tổng kept 41, dropped 3). `report["pass15"]` vẫn **không có** trong job report — stats chỉ nằm ở ledger stage `pass15` + log, chưa surface vào report.
- Vision route: 101 request (100 ok), prompt 1.386.264, cached 1.094.656. Text route: 18 request, prompt 1.130.990, cached 1.024.768.

### Các attempt (không cộng cache gây hiểu lầm)

1. Luna Experiential `be1574cb` (trước lệnh River): 23 request thành công, prompt 965.301, cached 3,9%, cost 0 USD, dừng vì trần free 1M token/ngày. Chi tiết: `REPORT-ch10-luna.md`.
2. River `57759c0d`: detect/translate 84/84, clean 61/84, 26 request, cache 79,0% — runtime restart giết server, không terminal.
3. River resume `0a05db3c`: ledger mang theo 14 request; **checkpoint translate bị discard, đọc lại 29 lượt** (request 14→53, cache 87,2%); clean/review 84/84, render 1/84 thì runtime restart giết tiếp ở render (ledger 60, cache 86,9%).
4. River resume `dabbec31`: ledger 60; **lại discard translate, đọc lại toàn bộ** (+59 request → 119, cache tụt 86,9%→84,2%); clean 84/84, review 82/84 thì runtime restart giết lần nữa.
5. River resume `b7a47e2d` (cuối): lần này checkpoint reuse thật — detect/translate/clean từ cache, **0 request mới** (119 giữ nguyên), review redo, render 84/84, finish done. Wall resume cuối 2.389s.

Bài học số liệu: 2 lần resume đầu tốn lại ~98 request chỉ vì checkpoint translate discard; lần thứ ba reuse được nên không tốn. Lỗi discard chưa fix tận gốc, chỉ là lần này fingerprint khớp.

## Project session

- Session file `project_memory/2d94ad7dccba/session.json` 355.601 bytes, generation 2, lane_generation 3, compact_generation 1 (compactions 1), chapters [8, 9, 10], Pass1 turns 82, Pass2 turns 23, header provider/model River DS1214.
- Session không cold-reset khi đổi Luna→River; transcript giữ nguyên, cache lạnh một lần rồi hit lại 84–87% ở các lượt đọc lại.

## Forensic scan 84/84

`forensic_chapter.py 3660f9c3 ch10` → `forensic-ch10/` (sheets raw|detect|clean|render, grids, crops, metrics.json, SUMMARY.md):

- 84 slice, **315 box**; mask_source: text_segmenter 246, kiuyha_fast 61, border_protected_display 7, closed_flat_island 1.
- Flags: retained_ink>=0.20: **215 box** (số này thổi phồng ở bubble trắng — clean fill trắng trùng raw trắng nên diff nhỏ; không dùng làm phán quyết), empty_translation_with_source 33, no_ctd_letters_mask 61, low_proposal_conf<0.25: 19.
- Residue: retained_source_ink 80, outside_box 16, post_repaint_residue 4. Render blockers: uncleaned_source_box 27, low_render_contrast 2.

## Eye-check 84/84 (grids raw|detect|clean|render, tách số với forensic)

Thoại thường phần lớn đúng vị trí, không mất thoại hàng loạt. Lỗi thật còn sống:

### Nặng — thoại lệch/mất

- **p028–p029 lệch thoại dây chuyền (off-by-one)**: bản dịch bị gán xoay vòng qua các lobe/bubble — p028 “SWORDSMEN LIKE ME…” nhận bản dịch của “NAME ONE CLASS…”, “NAME ONE CLASS…” nhận “COME ON, LET'S GRAB SOME SPOTS”, “COME ON…” nhận “Cậu nói luyện hai tiếng nhỉ?” (câu của p029), và p029 “YOU SAID YOU WERE TRAINING FOR TWO HOURS, RIGHT?” bị render trùng “Vậy hẹn gặp lại sau nhé!” giống bubble dưới. Đã đối chiếu manifest text_objects: translation gán sai ngay trong dữ liệu, không phải lỗi render.
- **p033**: narration “GRINDING STATS EARLY ON IS GAMING 101.” còn nguyên tiếng Anh trên ảnh render (bản dịch có trong manifest nhưng guard uncleaned preserve raw, không vẽ tiếng Việt).
- **p035**: UI “PRIVATE COMBAT MODE.” mất hẳn — hexagon trống, không có text_object tương ứng (detect/fragment miss).
- **p024**: thought lobe dưới chữ tiếng Việt tí hon, bị viền spiky cắt, còn leftover “Lee Yeeun…” ở góc.
- **p008**: chữ trong bubble spiky bị viền cắt hai đầu dòng.
- **p032**: UI “ACCESS GRANTED.” bản dịch chồng chữ lên nhau (double-text trong hexagon).
- **p018**: bubble dưới cùng bị clean xóa mất nửa trên viền, chữ render nằm ngoài bubble.
- **p073**: chữ nhỏ “Vào nhờ quan hệ~ / Lải nhải…” chồng/clip ở mép bubble.

### SFX Hàn preserve / partial-clean (giới hạn mask/inpaint upstream, chưa fix tận gốc)

- Preserve nguyên glyph, không có tiếng Việt: p002 (dưới), p027 (trên), p032, p036, p038, p039, p041, p042 (trên/giữa), p043 (trên), p046 (dưới), p049, p054, p057–p058, p060, p061 (trên), p065, p066, p067.
- Partial-clean + vẽ tiếng Việt đè residue (double-text/ghost): p001, p002 (trên), p007 (WOW), p017, p031, p034, p035, p038 (Vụt), p042 (Xoẹt!), p043 (Ầm), p045–p048, p051, p052–p053, p056–p057, p059, p061 (dưới), p062–p063, p069, p081–p082.
- Đây là cùng họ lỗi SFX ch6–ch9: CTD letters_mask fragment / clean mask thiếu / LaMa smear, guard fail-closed preserve thay vì double-text ở ca lớn. Chưa sửa gốc.

### Nhẹ

- p010 leftover “St*rbucks…” tí hon dưới bubble; p015 chữ kiến ở chân trang; p022/p077 biển chỉ dẫn chữ lệch nghiêng, nhỏ; p071 UI stats chữ nhỏ nhưng đọc được.
- Credit/non-story: p000 (Asura credit), p005/p012/p019/p037/p052 watermark, p021 logo Hàn, p083 credit cuối — **đều preserve, không bị clean**. Đạt yêu cầu skip/preserve.

## Lỗi hệ thống lộ trong lượt này

- Runtime restart giết server **3 lần** giữa job (clean 61/84 → render 1/84 → review 82/84). Mỗi lần phải resume tay bằng `resume_ch10.py`; không có watchdog tự resume.
- Checkpoint translate discard ở 2/3 lần resume → tốn lại ~98 request River. Lần cuối reuse được, chưa rõ điều kiện phân biệt; chưa fix.
- Pre-render clean rescue: **19 lần** `No module named 'app.locks'` trong log resume — rescue chạy nhưng manifest update fail trên các trang p3/p19/p33/p36/p40/p44/p47/p49/p50/p52/p60/p63/p64/p67/p68/p70/p72/p82…; import bug `app.locks` vẫn còn sống ở đường clean_rescue.
- Render stage tiến độ đứng 1/84 suốt pre-render rescue (~15 phút) rồi nhảy 84/84 — progress không phản ánh rescue, nhìn như treo.
- `report["pass15"]` không surface dù Pass1.5 gọi live 7 request.

## File bằng chứng

- Job snapshot: `job-ch10.json`; log: `run-ch10-river.log`, `run-ch10-river-resume.log`, `run-ch10-river-resume2.log`, `run-ch10-river-resume3.log`, `server-ch10-resume.log`.
- Forensic: `forensic-ch10/SUMMARY.md`, `forensic-ch10/grids/` (21 grid), `forensic-ch10/sheets/`, `forensic-ch10/metrics.json`.
- Output render: `~/workspace/manga-main/data/output/3660f9c3/page_000.png`…`page_083.png`.
- Memory chapter: `memory_chapter_after_ch10.md`.

## OPEN / chưa làm

- Chưa fix lệch thoại p028–p029, mất UI p035, EN leftover p033, overlap p032, bubble p018 — cần trace + fix + re-render các slice đó trước khi coi ch10 đạt cổng.
- SFX preserve/partial-clean chưa fix gốc (CTD mask/LaMa).
- Checkpoint translate discard, `app.locks` import ở clean_rescue, watchdog auto-resume, `report["pass15"]` — chưa fix.
- **Ch11 chưa chạy** và không tự chạy: chờ fix cổng ch10 / lệnh tiếp theo.

---

# Gate bổ sung 2026-12-31 — eye-check ch10 trước ch11 (code mới + Qwen4 River)

Lệnh user nguyên văn: "ok ch11 đến 13 chạy trên code mới này sài qwen4 của river ai nha".
Gate này quyết định ch11 có mở trên code mới `c7d5c3e6` + Qwen4 River
(`Qwen/Qwen4-35B-A3B-FP8`, đã cấu hình trong `run_chapter_qwen4.py`) hay không.
Không bắt đầu ch11 trong lượt gate. Không commit/push.
Ảnh: contact-ch10.jpg (84/84 slice), contact-ch10-heavy.jpg (crop full-res
p024/p028/p032/p033/p008), forensic-ch10/ (21 grids + 84 sheets
raw|detect|clean|render, SUMMARY.md, metrics.json).

## Verdict

**MỞ ch11 — nhưng chỉ ch11, chạy một mình rồi gate lại, không chạy dồn 11→13.**
Ch10 chưa sạch để xuất bản (28/84 slice nặng theo mắt), nhưng phần nặng đa số
là SFX Hàn display preserve/double-text — giới hạn upstream mask/inpaint đã
biết từ ch5–ch9, không phải regression riêng của code mới. Lỗi thoại thật
(lệch/trùng dịch p028–p029, thoại tí hon p024, tràn bubble p008, double-text
p032, narration preserve p033, UI trống p035) trace vào manifest kế thừa lượt
chạy lẫn code cũ `b41e7645`+working-tree rồi resume trên `c7d5c3e6` (job cuối
`b7a47e2d`, translate stage "0 vùng đã dịch" — dịch không chạy lại trên code
mới). Ch11 tươi trên code mới + Qwen4 là phép thử phân biệt.

Điều kiện soi bắt buộc ở gate ch11:
1. `chapter_coverage_checked` > 0 (ch10: 0/84).
2. Không dịch lệch/trùng kiểu p028–p029.
3. Không thoại tí hon 1 dòng kiểu p024, không tràn bubble kiểu p008.
4. Credit/non-story preserve nguyên (ch10 đạt).
Nếu 1–3 tái xuất hiện trên ch11 tươi: dừng trước ch12, fix code.

## Forensic 84/84

`forensic_chapter.py 3660f9c3 ch10` exit 0: 84 slice, 315 box;
mask text_segmenter (CTD) 246, kiuyha_fast 61, border_protected_display 7,
closed_flat_island 1. Flags: retained_ink>=0.20: 215 box, no_ctd_letters_mask
61, empty_translation_with_source 33, low_proposal_conf 19. Residue:
retained_source_ink 80, outside_box 16, post_repaint 4. Render blockers:
uncleaned_source_box 27, low_render_contrast 2 (p015, p028).
Manifest: 317 object, 216 có dịch; speech 73 (65), thought 30/30,
narration 12/12, sfx 84 (81), ui 24 (23). cleanup_verified True 31/84.
Finish blockers 123 (retained 66, render_fit 29, dialogue_missing 11,
preserve_conflict 7, process_required 6, title_policy 2, language 2).
Số retained_ink forensic cao giả tạo trên bubble trắng repaint trắng
(speech 66/67 >=0,20 nhưng mắt thấy sạch) — kết luận theo ảnh, không theo số.

## Eye-check 21/21 grids + full-res nặng/credit

- Sạch 29: p000,003,005,009,010,011,013,019,020,021,023,025,026,030,034,037,
  040,044,050,055,064,068,070,074,076,078,079,080,083.
- Nhẹ 27 (ghost/ant-text, SFX sót nét, low-contrast): p001,004,006,007,012,
  014,015,016,017,018,022,031,036,045,051,053,056,059,062,067,069,071,072,
  075,077,081,082.
- Nặng 28: p002,008,024,027,028,029,032,033,035,038,039,041,042,043,046,047,
  048,049,052,054,057,058,060,061,063,065,066,073.
  Trong đó 21 slice SFX display preserve/double (upstream đã biết);
  7 slice lỗi thoại/UI thật: p008,024,028,029,032,033,035 (+p073 thoại phụ đè mép).

### Lỗi thoại thật

1. p028–p029 dịch lệch một nhịp + trùng: p028 SWORDSMEN→bản dịch câu NAME
   ONE, NAME ONE→COME ON, COME ON→"Cậu nói luyện hai tiếng nhỉ?" (câu p029),
   lobe dưới cặp bubble trống (low_render_contrast); p029 hai bubble cùng
   "Vậy hẹn gặp lại sau nhé!", câu TWO HOURS mất. Lỗi gán translation, lượt
   dịch code cũ, resume không dịch lại.
2. p024 thoại tí hon: thought dài box [177,2054,828,2645]
   border_protected_display, letter_bounds 546×389 nhưng render 1 dòng ~10px
   tràn mép + ghost "Lee Yeeun might catch on too". Dịch đủ, render-fit sai.
3. p008 tràn bubble gai hai bên, mất chữ đầu/cuối.
4. p032 double-text "ĐÃ ĐƯỢC CẤP QUYỀN." chồng hai lớp trong hexagon +
   SFX Hàn preserve; hai box chồng vùng fragment/ui.
5. p033 "GRINDING STATS EARLY ON IS GAMING 101." có dịch nhưng
   safe_to_inpaint=False (kiuyha_fast) → preserve nguyên tiếng Anh, mất thoại.
6. p035 hexagon "PRIVATE COMBAT MODE." clean thành trống, không text_object;
   "Cạch" lệch dưới hexagon. Mất UI thật, ngoài 33 missing_translation.
7. p073 thoại phụ nhỏ đè mép bubble chính.

### missing_translation 33: phần lớn false flag

27/33 safe_to_inpaint=False (credit/title/watermark/skip: ASURASCANS.COM ×7,
credit p000 ×7, p021 ×2, p083 ×7, clock "1 2 3", 덜컥, 슥) — preserve đúng.
6/33 safe=True: "..." ×2 trong vùng credit p000, WHOOSH ×3 trùng box p035,
SWISH p056. Không câu thoại truyện nào trong 33 mất thật; mất thật nằm ngoài
số này (mục 1,5,6) — gate ch11 soi mắt, không tin số missing_translation.

### Credit/non-story: ĐẠT

p000 credit Asura nguyên vẹn full-res, p021 title Hàn + credit preserve,
p083 credit cuối/JHS/Asura preserve; watermark giữa chapter giữ nguyên,
không bị clean. title_policy_pending 2 là policy đã biết.

### Coverage 0/84

`chapter_coverage_checked` False 84/84 (ch9 71/74, ch8 86/88) →
coverage_unchecked 84 + waterfall 82/332 unique. `record_chapter_coverage`
(app/editorial_gate.py:418) chỉ ghi khi report translate có
chapter_unchecked_slices; resume translate 0 vùng nên không ghi, gate tự
động mù coverage. Ch11 tươi phải >0, nếu vẫn 0 là bug code mới.

## Fix code: không fix trong lượt gate

Không fix đơn lẻ an toàn (render-fit trên balloon/mask kế thừa, box chồng
chéo detect, phân loại preserve, gán dịch lượt cũ). Vá triệu chứng trên
manifest ch10 không chứng minh code mới hết lỗi. Để ch11 tươi làm phép thử.
manga-main HEAD `c7d5c3e6`, working tree sạch, không commit/push.

## Blocker còn sống khi mở ch11

SFX display preserve/double (upstream); render-fit bubble gai/đôi p008/p024;
gán dịch lệch/trùng p028–p029; preserve nhầm narration/UI p033/p035;
coverage khi resume; cost unknown 119/119, cache 84,2% là số lượt resume.
