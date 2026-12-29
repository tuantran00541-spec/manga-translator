# Trace mất thoại object-level — Genius Professor ch1–4 (read-only, 2026-12-28)

Tip `57f08795b`, worktree `~/workspace/vm-clean-timing-20261221/wt`, manifest
`data/processed/{f21d345b,ce2e4778,7eab24c2,b41a284e}/manifest.json` +
`waterfall_state.json` + `ai_mode_job.json`, decision
`~/workspace/project-final-test-20261227/decision/scores.jsonl`, code grep tại tip.
Không sửa code. Mọi số dưới đây đo trực tiếp từ manifest/state/log, không suy từ report.

## 0. Tổng quan đo được

| | ch1 f21d345b | ch2 ce2e4778 | ch3 7eab24c2 | ch4 b41a284e | Tổng |
|---|---|---|---|---|---|
| slices | 67 | 75 | 68 | 58 | 268 |
| boxes (Kiuyha) | 291 | 215 | 214 | 199 | 919 |
| text_objects | 291 | 221 | 214 | 199 | 925 |
| có translation | 132 | 161 | 127 | 129 | 549 |
| **translation rỗng** | **159** | **60** | **87** | **70** | **376** |
| Pass1 items (log `items=`) | 145 | 199 | 126 | 194 | 664 |
| pass1_by_seq / pass2_by_id | 145/115 | 199/145 | 126/116 | 194/131 | 664/507 |
| segmenter boxes (safe_to_inpaint) | 148 | 167 | 127 | 141 | 583 |
| proposal boxes (text_proposal, safe=False) | 143 | 48 | 87 | 58 | 336 |
| finish_blockers dialogue_missing | 6 | 1 | 4 | 3 | 14 |

`ocr_text` rỗng ở **925/925** object — pipeline này không có OCR text nào trong manifest;
nguồn đọc duy nhất là `source_read` (Pass1), có ở 618 object.

Điểm cấu trúc quan trọng nhất: **261/925 object không nằm trong Pass1 items của run cuối**
(objects − items = 146/22/88/5). Manifest là hợp thành của nhiều lần rerun (ch1 chạy
a→e, ch3 chạy 2 lần): preserve_regions/kind/disposition của run trước sống sót trong
manifest, trong khi `dedup_chapter_items` loại object trong preserve region khỏi items
(`app/translation/waterfall_session.py:669`), loại seam mirror (`:668`), loại ngoài
stitch_core (`:696,699`, core_dropped), loại IoU/overlap_share ≥0.70 và speck <12px.
Object bị loại ở tầng này không bao giờ được Pass1 đọc, không có `vision_kind`/
`source_read`, và mọi gate phía sau đều mù với nó (xem §3).

## 1. Phân loại 376 object translation rỗng theo tầng

| Tầng / cơ chế | ch1 | ch2 | ch3 | ch4 | Tổng | Bằng chứng |
|---|---|---|---|---|---|---|
| **Không có vision_kind (chưa từng qua Pass1 stamp)** | 129 | 6 | 16 | 4 | **155** | trong đó ngoài stitch_core (seam mirror, có seam_owner): 12/2/16/4 = 34; **trong core: 117/4/0/0 = 121** |
| — NV trong core + nằm trong preserve_region | 117 | 0 | 0 | 0 | 117 | geometry ≥50% trong preserve; box pass1_skip_clean: 114/129 ch1 |
| **kind=skip (Pass1/L1 verdict, disposition non_story)** | 15 | 27 | 42 | 35 | **119** | source_read rỗng 119/119; hallucination_blocked=watermark 15/20/4/13 |
| **kind=sfx (disposition preserve)** | 4 | 23 | 25 | 28 | **80** | source_read có 76/80, toàn hangul/onomatopoeia ngắn, 0 case sentence-like ≥4 token |
| kind=title (title_untranslated) | 1 | 1 | 4 | 3 | 9 | source_read có đủ, I-T3 có flag |
| **Dialogue thật rỗng (speech/thought/narration/ui)** | 10 | 3 | 0 | 0 | **13** | chi tiết §2 |
| Render skip trên object CÓ translation | 6 | 1 | 1 | 2 | 10 | render_blocker: collision 2, below_floor 3, low_contrast 5 |
| Overlap_dropped (duplicate có keeper) | 1 | 3 | 0 | 0 | 4 | overlap_disposition=i_t2_exact_duplicate |
| Detect: unverified_regions / deferred / content_heavy_zero_box | 20/0/0 | 18/1/1 | 21/1/1 | 6/1/0 | 65/3/2 | detection_issues trong manifest |
| Clean residue_regions (retained_source_ink + post_repaint) | 29+5 | 48+1 | 36+4 | 46+6 | 159+16 | residue_regions |
| Export quota (Errno 122) | 0 | qc 6 + render 2 | render 1 | render 1 | — | ai_mode_job report_errors; sau rerender rendered=đủ 268/268 |

Pixel check trên clean image (dark-pixel fraction trong region, stride 3):
NV-empty ch1 có pass1_skip_clean: median 0.142, 87/114 region còn >2% pixel tối —
tức **mực gốc/art còn nguyên trên clean** (preserve, không bị tẩy): người đọc thấy
chữ gốc leftover chứ không phải bubble trống, và render không vẽ gì lên. Skip-empty
median dark 0.39–0.65 (ch2/ch4), sfx-empty median ~0.21 — cùng cơ chế giữ pixel gốc.
Dialogue-empty ch1 median 0.072 — bubble đã tẩy phần lớn mà không có chữ dịch = mất thật.

Decision-2 (render, tier1 defect p≥0.5): severe 23/67, 14/75, 12/68, 15/58
(report gốc dùng ngưỡng khác: 17/11/7/5). Tier2 trên subset severe:
missing p≥0.5 = 6/5/1/5 trang, leftover_orig = 15/6/6/7, overflow = 6/5/6/7,
unreadable = 12/6/5/3. Leftover >> missing, khớp cơ chế preserve-không-dịch ở trên.

## 2. Dialogue thật bị mất (13 case + title 9)

Pass2 chunk fail HTTP 524 là nguyên nhân trực tiếp, ghi trong ai_mode_job:
ch1 "Pass 2 chunk 2/3 + rescue 524; 18 line(s) untranslated after rescue",
ch3 "5 line(s) untranslated after rescue (seq 79,81,82,83,84)",
ch2/ch4 mỗi chương 1 chunk 524 nhưng rescue cứu hết dialogue (chỉ còn title/imgur).

Case mẫu ch1 (editorial_disposition=untranslated, review_reason=missing_translation):
- p5 `text_ec65012fe1114dcf` speech/bubble src=`......`
- p5 `text_4ad62d809b6d463a` thought/bubble src=`HOW DID IT COME TO THIS?`
- p6 `text_55965b24eb394ec3` thought src=`I COULD HAVE SWORN...`
- p6 `text_9b78d12f6b384942` thought src=`...THAT ALL I WANTED WAS TO LIVE AN EASY LIFE...`
- p7 `text_161bd19612094e89` narration/box src=`SEVERAL MONTHS EARLIER.`
- p11 `text_a24b51a3671444cb` thought/box src=`"HERO ACADEMY."`
- p11 `text_33e34071dd684e64` thought/box src=`THE GAME I'M PLAYING IS CALLED...`
- p42 `text_945e47813f5d46e8` ui/bubble src=`PLEASE REVIEW THE QUEST DETAILS!` (không review_reason)
- p4 `text_a29bd4ca2d744950` speech/bubble disposition=duplicate (có bản dịch ở slice kề)
- p27 `text_8732d996e2f14ca4` speech/bubble disposition=non_story, không source_read

ch2: p44 `text_2728b25108964034`, `text_dfd932b485af418c` speech src=`https://i.imgur.com/...`;
p74 `text_2da26d3292054ece` speech src=`image` — Pass1 đọc watermark/placeholder thành
speech, Pass2 không dịch, không disposition, không blocker.
Title rỗng 9 case đều có source_read + title_untranslated (vd ch3 p12/p67
`text_464941a763cf4e34`/`text_4e65b2c2f1e8467f` src hangul, ch4 p4/p57 tương tự).

Pass2 cắt cụt: không có case ratio vi/src <0.35 trong 189 object src≥40 ký tự đã dịch
(min ratio 0.49, ch4 p20 `text_109a1687515a4cda` — cắt + CJK leak `封印`). Cắt/rỗng ở
Pass2 = chunk 524 ở trên, không phải truncation từng dòng.

Render skip mẫu: ch1 p3 `text_c4044bd201944981` skipped_collision (có bản dịch);
ch4 p9 `text_7ff1f9fc547f46a0` skipped_collision; ch1 p35/p44 + ch4 p22
below_readable_floor; low_render_contrast 5 case (ch1 p11/p14/p54, ch2 p74, ch3 p21).

## 3. Vì sao internal gate báo gần như 0 trong khi rỗng = 376

Ba lớp miễn trừ chồng nhau, mỗi lớp tự nó đủ làm object vô hình:

1. **I-T3 finish gate** (`app/manifest_utils.py:1386-1435`): bỏ qua object có
   disposition ∈ {duplicate, non_story, noise, preserve}, hallucination_blocked,
   seam_owner, overlap_dropped, source_missing; chỉ xét bubble hoặc
   vision_kind ∈ {speech, dialogue, narration, system, ui, fragment} hoặc
   title_untranslated. Hệ quả đo được: thought/shout không-bubble không được xét
   (ch1 thought rỗng p6×2, p11×2 không có blocker), NV/skip/sfx không được xét.
   Tổng blocker dialogue_missing = 14 (9 title + 5 bubble ch1) trên 376 rỗng.
2. **Editorial gate** (`app/editorial_gate.py`): candidate chỉ khi confidence ≥0.70
   (`app/parameters.py:162` EDITORIAL_STORY_CANDIDATE_CONFIDENCE) — object rỗng đạt
   ngưỡng chỉ 1/2/2/3 theo chương; disposition drop được `continue` tại `:790`;
   `cleaned_missing_ocr` (`:803-814`) đòi box `safe_to_inpaint` (`cleaned_box_ids`
   `:617-624`) — proposal box safe=False nên không bao giờ kích hoạt, và có ngoại lệ
   riêng cho kind sfx/uploader_ad đã attempted không-bubble. Vì ocr_text rỗng toàn bộ,
   nhánh source_text (`:836+`) cũng không bắt được gì ngoài story_like.
3. **Kind-skip ở Pass2 + stamp disposition** (`app/translation/reader_first.py:1558`):
   kind ∈ {title, sfx, skip} ngoài bubble không vào script Pass2; khi stamp
   (`app/ai_mode/chapter_flow.py:1079-1207`) sfx→preserve, skip→non_story/preserve,
   và **skip không ghi source_read** (119/119 rỗng) — verdict skip tự xóa bằng chứng
   để kiểm chứng nó có phải dialogue bị phân loại sai hay không. Sanitize ở
   `app/translation/waterfall_session.py:769` cũng trả `("", "skip")` khi text rỗng
   hoặc kind skip, và `_SFX_ONLY_RE` (`:779-781`) ép hangul/kana ngắn ngoài balloon
   thành skip. Đo được: sfx có source_read thì 0/76 sentence-like (phân loại sfx
   trông đúng), nhưng skip thì không kiểm chứng được vì src đã bị xóa.
4. **Preserve/pass1_skip_clean tự động** (`chapter_flow.py:181-270`
   `_collect_pass1_skip_and_preserve`, ghi flag `:868`/`:1302`): box skip/sfx/title
   được preserve region + skip clean (`app/page_processing.py:580,627,1058` loại khỏi
   CTD/LaMa). Đây là cơ chế giữ chữ gốc trên trang (leftover) đồng thời, qua
   `waterfall_session.py:669`, loại object khỏi Pass1 ở lần rerun sau — vòng tự khóa:
   đã preserve thì không bao giờ được đọc lại. ch1: 117 NV-empty trong core nằm trong
   preserve, 114 có pass1_skip_clean, 87/114 còn mực tối >2% trên clean.
   ch3: 65/67 skip/sfx-empty trong preserve + pass1_skip_clean (65) trong khi
   pass1_by_seq chỉ có skip 4 + sfx 2 — stamp/preserve là tàn dư run trước, không
   khớp state Pass1 của run cuối.
5. **Render drop thay vì vẽ** (`app/render/page_renderer.py:825` below_readable_floor,
   `:1093-1129` skipped_collision): 10 object có bản dịch bị không vẽ. Cộng
   render_blockers ở page level 6/1/1/2, render_skipped_objects 2/0/0/1.
6. **Finish blockers stale**: ch2–4 manifest còn render_stale 75/67/58 +
   process_required 5/1/1 dù rendered=true đủ — blocker không được tính lại sau
   rerender, nên số blocker nội bộ không dùng để kết luận được.

Detect miss thật (không có box): không đo trực tiếp được từ manifest; proxy là
unverified_regions 65, deferred 3, content_heavy_zero_box 2 trang (ch2, ch3),
residue retained_source_ink 159 region. Đây là tầng duy nhất chưa có object để đếm.

## 4. Cơ chế nào XÓA được (không thêm rule bù), xếp theo số object chạm

1. **Xóa kind-based exclusion khỏi Pass2** (`reader_first.py:1558`) và nhánh stamp
   preserve/non_story theo kind (`chapter_flow.py:1079-1207`): mọi object Pass1 đọc
   được đều vào Pass2 và được dịch/vẽ. Chạm 119 skip + 80 sfx + 9 title = 208 object
   rỗng hiện tại. Đánh đổi: SFX/watermark/credit sẽ được dịch và tẩy như thoại —
   đó là hệ quả trực tiếp của việc xóa, không vá bằng taxonomy mới.
2. **Xóa preserve_regions/pass1_skip_clean tự động** (`chapter_flow.py:181-270,868,1302`)
   và **xóa loại-trừ-preserve khỏi dedup** (`waterfall_session.py:669`): object không
   còn bị khóa ngoài Pass1 qua các lần rerun, clean không còn giữ chữ gốc. Chạm
   117 NV ch1 + 65 skip/sfx ch3 + toàn bộ leftover_orig (Decision 15/6/6/7 trang).
3. **Xóa miễn trừ disposition/kind trong gate** (`manifest_utils.py:1395-1405`,
   `editorial_gate.py:790`) và **xóa ngưỡng candidate 0.70 + tiền điều kiện
   safe_to_inpaint của cleaned_missing_ocr** (`parameters.py:162`,
   `editorial_gate.py:617-624,803-814`): gate đếm mọi object rỗng có mực, không
   phân biệt kind/disposition/confidence. Đây là xóa cơ chế che, không thêm rule:
   sau khi xóa 1+2, số rỗng còn lại phải hiện nguyên trong blocker.
4. **Xóa việc skip xóa source_read** (`chapter_flow.py:1153-1207` nhánh skip,
   `waterfall_session.py:769`): verdict nào cũng giữ src đã đọc. Nếu xóa cả cơ chế
   skip ở mục 1 thì mục này tự hết; giữ lại như điểm kiểm chứng khi chưa xóa 1.
5. **Xóa render drop** (`page_renderer.py:825,1093-1129`): collision/floor không còn
   là lý do không vẽ — vẽ chồng/nhỏ vẫn còn thoại, drop là mất hẳn. Chạm 10 object.
6. **Xóa L0 drop không kế toán** (core/IoU/speck/seam, `waterfall_session.py:660-720`):
   object bị dedup loại hiện không để lại disposition/blocker (trừ fragment stamp ở
   `chapter_flow.py:713-724`, đo được 0 fragment trong 4 chương). Xóa dedup thì
   thoại trùng slice sẽ dịch/vẽ trùng — nhưng không còn mất im lặng; seam mirror
   34 NV ngoài core + overlap_dropped 4 là phần dedup đang xử lý đúng, cần quyết
   định riêng nếu giữ seam thì giữ kèm kế toán keeper như overlap_dropped đã có.

Không đề xuất thêm: taxonomy skip mới, ngưỡng confidence mới, rescue/OCR fallback
mới, rule nhận diện dialogue-trong-sfx. Số liệu cho thấy mất thoại không đến từ
thiếu rule phân loại (sfx 0/76 sentence-like) mà từ các cơ chế loại trừ/miễn trừ/
preserve ở trên cộng Pass2 chunk 524 (18+5 dòng) và render drop (10).

## 5. Giới hạn đo

- Chronology rerun ch1/ch3 không khôi phục được từ manifest cuối: khẳng định
  "preserve/kind là tàn dư run trước" dựa trên không-khớp số học items↔objects↔
  pass1_by_seq và log, không có snapshot manifest giữa các run.
- NV/skip object có phải dialogue thật hay art/watermark: không kết luận được vì
  source_read bị xóa (skip) hoặc chưa từng đọc (NV); pixel chỉ chứng minh còn mực.
  Muốn biết phải đọc lại chính các region đó — việc đó thuộc bước sau khi xóa cơ chế.
- Detect miss (thoại không có box) chỉ có proxy unverified/residue, chưa đếm object.
