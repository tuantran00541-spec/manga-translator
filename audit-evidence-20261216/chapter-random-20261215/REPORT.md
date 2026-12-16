# Chapter random 2026-12-15 — AsuraScan + MangaDex (DM10G e2e, lane 1214-free)

App: main `ffe8e48d7` tại `~/workspace/main-fresh-wt` (Kiuyha nextleg+F2, CTD V2, LaMa winner opset18 + DM10G bật). Lane: `deepseek/deepseek-v4.1-flash-1214-free` (TokenRouter, $0) cho MỌI bước LLM kể cả vision, qua relay local → Muse egress proxy. Smoke qua relay: text 200 (2.55s), ảnh 200 (5.1s, đọc đúng "DO THIS!" + SFX ズバッ), song song 4 ảnh 4/4 200 sau khi relay serialize.

## 1. Manhwa — Max Level Returner ch.117 (AsuraScan)

- Random: seed `1797346711`; shuffle latest-updates trang 1–4 (pool 80 → 72 ứng viên sau khi loại Villainous + genre adult), chọn chapter non-premium đầu tiên có 8–60 trang lọc ≤120MB. URL: https://asurascans.com/comics/max-level-returner/chapter/117 — 13 trang nguồn → app cắt 57 lát, chapter_id `8fcd491f`.
- Job `f5507b4410f34d75b9e007ebd3c16d66`: **completed_with_blockers**. 42 regions dịch, 3 sửa L5, 0 unreadable, render 57/57, render_errors [].
- LLM: 50 requests (translate 38 + postprocess 12), **184,589 tokens** (prompt 125,586 / completion 59,003), **$0**. L1: 148 items (skip 106 — gần như toàn SFX tiếng Hàn thing-sound + credits), speech 14, shout 6, ui 13, title 7.
- QA mắt (57/57 lát, cặp gốc↔render): **lost dialogue 0** — mọi bubble EN đều có bản dịch; skip đều là SFX Hàn (콰/팡/쿠우...) giữ nguyên đúng chính sách thing-sound. Ghost EN đọc được trong bubble: 0. Ink ngoài bubble: 0.
- Defect (6):
  1. Lát 5 (title): logo "Max Level Returner" bị render chồng hai lớp ("MAX LEVEL" đè lên logo gốc còn sót).
  2. Lát 17 + 33: viền bubble shout bị tẩy mất một phần ("KEUU...!" → "KHỰ...!", "KEUK!!" → "KHỰC!!" trôi ngoài viền) — mask ăn viền bubble ở mép lát.
  3. Lát 22: chữ "A...!" tí hon render lọt trong glyph SFX 아.
  4. Lát 43: blob trắng "BỐP!" đè lên SFX 우 (SFX bị đọc thành shout).
  5. Lát 54: text chồng dòng bị nhân đôi — cả hai bubble chứa toàn bộ bản dịch gộp (họ hàng lỗi overset Kunon p.10); đây là blocker duy nhất của job.
  6. Lát 56: logo cuối chương bị tẩy dở, còn mảnh residue + chữ thường thay thế.
- Residue app báo: 11 rect (trang 1 credits giữ EN có chủ đích; 22/43/54 khớp defect trên).
- So showcase manhwa cũ (Villainous ch.6: 117 regions, 1 lost cluster, 12 residue blockers): chapter này ít thoại hơn hẳn (42 regions, action/SFX chiếm đa số) nên không so trực tiếp được số regions; thước chung: lost dialogue 0 vs 1 cluster, ghost đọc được 0 cả hai.

## 2. Manga B/W — Moonlight Act ch.50 (MangaDex)

- Random: seed `1797346745`; shuffle 100 manga Nhật mới cập nhật có chapter EN (safe+suggestive), loại Kunon/Busybody, lọc màu bằng saturation mẫu (median colorful_fraction 0.0, tone_block 0.62 — B/W screentone thật). Chapter `11e55a70-4eee-436e-a327-e1add9fa9437`, 17 trang, chapter_id `bc5e1fb1`.
- Job `5c9cc955cdd0435584a3f769c03523d3` (resume sau khi job đầu chết render vì quota): **completed_with_blockers**. 107 regions dịch, 9 sửa L5, 0 unreadable, render 17/17, render_errors [].
- LLM: 72 requests (translate 37 + postprocess 35), **398,078 tokens**, **$0**. L1: 122 items (speech 62, narration 30, shout 9, skip 15).
- QA mắt (17/17 trang + crop clean full-res trang 4/11/15): **lost dialogue 0** (không bubble nào mất hẳn). Screentone: lưới chấm + speed line nguyên vẹn ở mọi crop; tone fraction clean thấp hơn gốc 0.01–0.05 (phần chữ đã tẩy) — không smudge kiểu Hayai. Outside-box MAE mean 0.096 (cao ở trang 4/11/15 do vùng SFX/lửa repaint ngoài khung Kiuyha; mắt xác nhận không hỏng tone).
- Defect/residue (9 rect app báo, 6 blocker residue):
  1. Trang 4: "FOR 60 YEARS." còn EN trong bubble (dịch sót một mảnh).
  2. Trang 15: bubble "BUT," còn EN; hộp narration đen còn ghost chữ Nhật dưới lớp EN (mask thiếu trên nền đen — đúng bệnh coverage P0).
  3. Trang 16: "I SAW THEM." + "THROUGH THE WINDOW." trong hộp đen còn ghost JP, chưa dịch.
  4. Trang 8: chú thích scanlator EN "*KAYO, STOP PUTTING YOUR HAIR IN YOUR MOUTH" giữ nguyên.
  5. Trang 2: title lớn render đè art, còn mảnh ん; trang 1 title JP giữ nguyên (art title).
  6. Biển hiệu/bia mộ chữ Nhật giữ nguyên (chính sách signage).
- So showcase manga cũ (Kunon ch.31: 144 regions, 0 lost): cùng thước lost dialogue 0; Kunon không có EN sót trong bubble, chapter này có 3 mảnh EN sót (trang 4/15/16) — đều ở hộp đen/narration nhỏ, không phải bubble thoại chính.

## 3. Verdict DM10G

**GIỮ DM10G.** Cả hai chapter: ghost EN đọc được trong bubble = 0; screentone manga nguyên vẹn (crop full-res trang 4/11/15: lưới chấm + speed line không vỡ, không smudge); residue còn lại đều thuộc bệnh mask-coverage (hộp đen, viền bubble, SFX bị đọc thành shout) chứ không phải ghost-glow của LaMa — đúng kết luận P0 (coverage, không phải prior). Không có bằng chứng nào chống DM10G trong e2e này; giá seam-repaint không lộ ở mắt thường trên hai chapter.

## 4. Lane evidence

- Relay log: 281 requests tổng (kể cả các job hỏng), 179 HTTP 200, 150 có ảnh, 47 có tools — tất cả routed `deepseek/deepseek-v4.1-flash-1214-free`. 1214-free trên TokenRouter nhận ảnh thật (khác snapshot MiniRouter).
- Sự cố lane: job Asura đầu tiên chết vì 95× HTTP 429 (1214-free giới hạn concurrency; app chạy 4 worker song song). Relay đã serialize mọi upstream call + retry 429/5xx (tối đa 7 lần, tôn trọng Retry-After) và normalize `reasoning_effort` none→low (1214-free reject `none` bằng 400). Sau đó mọi job chạy sạch 200.
- Token reasoning chiếm phần lớn completion ở translate (Asura: 48,448/53,447 reasoning tokens) — lane free nên $0, nhưng nếu tính tiền thì reasoning là chi phí chính.

## 5. Bug app tìm thấy + đã fix

`POST /api/render/chapter` crash TypeError trên main `ffe8e48d7`: `group_indices(pages_list)` thiếu tham số `index` (export.py:497). Fix: lặp index, gom group seam duy nhất + singleton cho trang ngoài group. Tests: test_global_seam + test_ai_render_restore + test_v01_product_closure 20/20 pass. Commit `46a8f2bd8` đã push main (rebase trên `a28ba5233`).

Bug họ hàng ghi nhận thêm (chưa fix, chờ lệnh): (a) postprocess re-clean làm mất hiệu lực render của trang đã render mà finish không render lại (trang 0/9 Asura bị đánh dấu skipped + clean_revision lệch → export 409; phải unskip + process + render tay) — cùng họ lỗi mất trang 7 ở Busybody; (b) manifest save (backup 6MB) fail là fatal không retry khi quota chập chờn.

## 6. Sự cố hạ tầng

- Disk quota workspace (Errno 122) chập chờn suốt buổi tối: giết 1 job Asura ở translate (manifest backup write), 1 job MangaDex ở render 5/17, và nhiều lần render/export. Xử lý: xoá pycache + 8 bản sao ONNX trùng md5 (đã verify trùng với bản canonical còn giữ: strongest-chapter-test/app-copy ×2, evidence-opt-round/app-copy ×2, main-latest-wt, data-phe localtest, lama-crop160, lama-ablation pkg — mỗi bản 206MB, bản gốc giữ nguyên ở manga-main/models + strongest-chapter-test/models), render tuần tự từng trang, staging seam qua /tmp bind-mount khi quota workspace nghẽn. Không xoá dữ liệu chapter nào.
- Server bị OOM-kill một lần (exit 137) khi QA chạy song song với job; sau đó server chạy env low-memory + workers=2, QA chạy tuần tự.
- VM restart giữa chừng (relay+server chết), dữ liệu chapter nguyên vẹn, chạy tiếp bình thường.

## 7. File

- PDF: `asura-max-level-returner-ch117-vi.pdf` (57 lát), `mangadex-moonlight-act-ch50-vi.pdf` (17 trang)
- Export zip của app: `asura-export.zip` (3 trang nguồn đã stitch: cover + mega-page 136,205px + end card — app gộp lát 1–55 thành một source_page), `mangadex-export.zip` (17 trang)
- Contact sheet: `asura-rendered-contact.jpg`, `mangadex-rendered-contact.jpg`; review cặp gốc↔render: `asura/review/` (29 sheet), `mangadex/review/` (rendered + clean + crops)
- Số liệu: `work/asura_qa.json`, `work/mangadex_qa.json`, job finals `work/*_job_final.json`, relay log `work/relay_requests.jsonl`
- Dữ liệu chapter giữ tại `~/workspace/main-fresh-wt/data/{raw,processed,output}/{8fcd491f,bc5e1fb1}/`

## OPEN

- Fix họ bug re-clean-invalidates-render + manifest-write-fatal: chờ lệnh (đề xuất gộp một commit: finish render lại trang mất hiệu lực + manifest save retry).
- Defect chapter (title chồng lớp, viền bubble bị ăn, SFX→shout blob, text nhân đôi lát 54, EN sót hộp đen): ghi nhận cho đợt fix gộp sau, chưa sửa vì ngoài phạm vi chạy chapter.
- Quota workspace vẫn mỏng (~503k files): cần dọn worktree cũ theo phê duyệt từng cái.
