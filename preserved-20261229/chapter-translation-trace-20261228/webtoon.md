# WEBTOON/MANHWA chapter translation — trace evidence (2026-12-28)

Trace-only, không fix/sửa/commit, không paid run mới. Tip được giao:
feat-project `a23068428ba95712f6ca766f51923a319eb31e4b`, main `25cd5b8ea`
(user đã xác nhận chạy/test a23068428). Render fix DS1214 `de8e13308` merge
`9288d3142` nằm trong ancestry của tip; các commit sau đó theo log là
agent/browser. File:line dưới đây đọc trực tiếp từ cây local
`~/workspace/translator-project-lama-20261228/wt` (cây chứa nội dung fix
de8e13308, chính là cây chạy gate fix5) — xem Obstacles về giới hạn verify
diff a23068428 trực tiếp.

## Phạm vi + cách đếm

- 8 chapter thật: Genius Professor ch1–4 (`f21d345b/ce2e4778/7eab24c2/b41a284e`)
  + murim ch1–4 (`dec558e9/c84a6abe/a5dfed09/2b351178`), format `manhwa`,
  genre `generic-webtoon`.
- Toàn bộ manifest: **624 lát** (67/75/68/58/114/104/73/65), 1.791 object,
  1.094 có dịch, 697 rỗng. Gate 693 phần webtoon: **493 lát có ≥1 object dịch
  + clean tồn tại / 1.094 object** (56/68/62/54/77/76/52/48 lát theo chapter).
- **n độc lập = lát (chapter,page) phân biệt, loại object `seam_owner`**
  (bản copy qua seam không đếm đôi), không đếm object/crop trùng. Object count
  chỉ ghi kèm. Chỉ gọi **nghiêm trọng** khi n>100 lát độc lập VÀ là lỗi thật;
  n≤100 = nghi ngờ/chưa đủ gate. Metric artifact tách riêng dù n>100.
- Nguồn: manifest/ai_mode_job/waterfall_state 8 chapter (đo lại offline bằng
  `analyze.py`), rows after4 + summary baseline/after4/fix5 của gate 693,
  INPUT-AUDIT, report anchor-gate100/ant/anchor-cap/DS1214 (chỉ đầu mối, số
  chính đo lại), eye-check contact fix5 + 6 lát full-res.
- Denominator ghi rõ từng dòng: gate=493 lát, all=624 lát.

## Verdict tổng

Nghiêm trọng thật (>100 lát, 8/8 chapter trừ ghi chú) nằm ở **tầng đầu vào +
verify**, không còn ở render output sau DS1214 fix:

1. **Container/verified/source_cap thiếu** — 216–217/493 lát (43,8–44,0%).
2. **Hình học region ≫ letter** — area>2: 328/493 lát; tâm lệch >50px:
   120/493 lát. Đây là rủi ro đầu vào đã chứng minh sinh offset/outside,
   không phải 328 lát đều hỏng mắt thấy.
3. **Clean chưa verify / residue / needs_review** — 264/243/275 trên 493 lát.
   Nợ verify nghiêm trọng; ghost thật chỉ ~8 case (cả 2 format).
4. **Object rỗng không vision/không source** — 112/624 lát, 6 chapter:
   nghi ngờ mất thoại/leftover diện rộng, chưa chứng minh từng object là
   thoại vì chưa từng được đọc hoặc source đã bị xóa.

Render output ở fix5 (de8e13308, trong tip): outside>5% còn **9 object**,
ant≤38 **62 object**, offset|y|>50 **89 object**, ghost>200px **22 object**,
overlap **2 object** — mọi hạng mục ≤100 lát nên theo ngưỡng giao việc đều
là **nghi ngờ/chưa đủ gate nghiêm trọng**, dù từng case thật đã eye-check.
Không claim 0 bug, không claim sạch.

## Bảng lỗi chính (n lát độc lập, loại seam copy)

| # | Lỗi / tầng | Object (indep) | n lát / denom | n chapter | Tỉ lệ lát | Phân loại |
|---|---|---:|---:|---:|---:|---|
| 1 | Container None (detect/container) | 415 (370) | **216/493** | 8 | 43,8% | **Nghiêm trọng** |
| 2 | Verified_balloon thiếu | 420 (371) | **216/493** | 8 | 43,8% | **Nghiêm trọng** (cùng nhóm #1) |
| 3 | Source_cap thiếu | 417 (372) | **217/493** | 8 | 44,0% | **Nghiêm trọng** (cùng nhóm #1) |
| 4 | Region/letter area>2, không dấu câu | 511 (499) | **328/493** | 8 | 66,5% | **Nghiêm trọng hình học đầu vào** |
| 5 | Region/letter area>4 | 154 (148) | **121/493** | 8 | 24,5% | **Nghiêm trọng hình học** |
| 6 | Tâm letter lệch tâm region >50px (y) | 136 (127) | **120/493** | 8 | 24,3% | **Nghiêm trọng hình học** |
| 7 | Cleanup_verified=false (clean) | — | **264/493** gate; 303/624 all | 8 | 53,6% | **Nghiêm trọng nợ verify** |
| 8 | Residue region còn trên lát gate | 382 region | **243/493** | 8 | 49,3% | **Nghiêm trọng nợ verify** |
| 9 | Needs_review trên lát gate | — | **275/493** | 8 | 55,8% | Nợ review, không tự nó là defect |
| 10 | Translation rỗng, mọi loại | 697 (660) | 331/624 | 8 | 53,0% | Phần lớn sfx/skip/preserve có chủ đích — xem §Pass1/2 |
| 11 | Rỗng + không vision_kind + không source_read | 290 (253) | **112/624** | 6 | 17,9% | **Nghiêm trọng nghi ngờ mất thoại/leftover** |
| 12 | Frame fallback `region_no_frame` (after4 rows) | 405 (366) | 227/493 | 8 | 46,0% | Hệ quả #1, cơ chế render |
| 13 | Ink_h<0,7 letter_h (after4) | 473 (440) | 294/493 | 8 | 59,6% | **Metric artifact** chủ yếu |
| 14 | Cap_ratio>1,33 (after4) | 238 (238) | 182/493 | 8 | 36,9% | **Metric artifact** (cap legacy) |
| 15 | Offset letter \|y\|>50 after4 → fix5 | 140→89 obj | 124/493 → ≤89 | 8 | 25,2%→≤18% | Đã xuống dưới ngưỡng; nghi ngờ còn lại |
| 16 | Ant size≤38 after4 → fix5 | 67→62 obj | 43/493 → ≤62 | 8 | 8,7% | Nghi ngờ, case thật có |
| 17 | Outside bubble >5% baseline→after4→fix5 | 129→24→9 obj | ≤9 ở fix5 | — | — | Nghi ngờ còn lại, case thật có |
| 18 | Ghost bubble >200px fix5 | 22 obj | ≤22 | — | — | Phần lớn metric artifact |
| 19 | Ghost letter frac>10% after4/fix5 | 36/35 obj | 20/493 (after4) | 7 | 4,1% | Lẫn art nền, stratum bẩn |
| 20 | Seam_owner có dịch (copy) | 49 copy | 0 indep theo định nghĩa | — | — | Duplicate per-slice thật, export core dedupe |
| 21 | Cặp lát kề cùng text ≥12 ký tự | 74 cặp | — | — | — | 73/74 có cờ seam; 1 cặp URL không cờ |
| 22 | Story-kind rỗng (speech/thought/…) | 30 (30) all; 11 gate | 21/624 | 5 | 3,4% | Mất thoại thật, chưa đủ gate |
| 23 | Title chưa dịch | 17 (17) all; 7 gate | 16/624 | 7 | 2,6% | Thật, chưa đủ gate |
| 24 | Hán sót trong bản dịch | 6 (6) | 5/493 | 4 | 1,0% | Thật, chưa đủ gate |
| 25 | URL làm bản dịch | 15 (8) | 3/493 | 2 | 0,6% | Thật (imgur/example), chưa đủ gate |
| 26 | Letter bị region cắt >10px | 10 (3 indep) | 2/493 | 2 | 0,4% | 7/10 là seam copy; indep nhỏ |
| 27 | Overlap ink fix5 | 2 obj | 1 lát (murim2 p66) | 1 | — | Halo, eye-check không glyph chồng |
| 28 | Guard không clear fix5 | 44 obj (1050 clear/1094) | — | — | — | skipped_collision 3, low_contrast 10, dedup 9, uncleaned 5… |

## End-to-end theo tầng

### Import / format / seam slicing
- Format sai/default: **0/8 chapter** — `comic_format=requested=manhwa`,
  `source=user`, genre `generic-webtoon` cả 8. Không đổ lỗi tầng này.
- `stitch_core` có ở **624/624 lát**; clean tồn tại 624/624, rendered tồn tại
  624/624, clean dims khớp page 693/693 (INPUT-AUDIT, PIL header).
- Cơ chế: `app/pipelines/manhwa.py:58` slice seam-aware + stitch_core
  (`:87-125`), shared-seam detect `:202-321`, map detection qua seam
  `:130-197`. Export stitch theo source_page: `app/routers/export.py:644`,
  `:782-823`; global seam dedupe `app/render/global_seam.py:280-285,441`.
- Original file thiếu 210/624 lát, 3 chapter (raw murim đã xóa khỏi archive)
  — giới hạn đo ghost/retained, không phải lỗi pipeline.
- 131/624 lát không có object dịch (không vào gate render) — phần lớn
  art/SFX/credit, chưa audit mắt từng lát.

### Detect / container / CTD
- Detector: `kiuyha-tuned-nextleg.onnx` 1.785 box; mask_source:
  text_segmenter 1.070, kiuyha_fast 613, closed_flat_island 73,
  border_protected_display 28, local_ink 1. `safe_to_inpaint=false` 613 box,
  `pass1_skip_clean` 509 box. Conf<0,4: 291 box nhưng thang conf webtoon
  median 0,527 (INPUT-AUDIT) — ngưỡng 0,4 là artifact thang đo, không kết
  luận miss.
- Container phân bố object dịch: bubble 549, box 130, **None 415**.
  Container chỉ được stamp khi balloon proposal thắng:
  `app/render/balloon_layout.py:611-620` (cap đo từ original, container
  box/bubble, source_cap median; không proposal → không stamp). Hệ quả:
  verified thiếu 420, source_cap thiếu 417, gần như trùng nhau (container có
  mà cap thiếu chỉ 2 object webtoon). Render rơi `region_no_frame`
  227/493 lát (after4), cap_ratio không đo được cho nhóm này, ghost/outside
  stratum bẩn.
- Hình học: region/letter area median webtoon 1,96 (manga 1,17), p90 4,60;
  region cao >2× letter 357 object; tâm lệch >20px 249 lát, >50px 120 lát.
  Ví dụ tệ nhất murim4 p38 `text_e611e9573b204c5c`: letter 4×5px trong
  region 599×920, ratio 27.554, container None, câu thật
  "Một con dao găm làm từ tơ." — letter_bounds/CTD vỡ, không phải render.
- CTD/mask: `app/detector/ctd_mask.py:105` probability, `:340` letter_mask,
  `:378` still_reads; mask builder `app/detector/mask_builder.py:691`
  build_mask, rim guard `:29`. Mask bubble nhưng container None: 50 object;
  letter ngoài mask bbox 30; mask coverage<0,6: 103 (INPUT-AUDIT).
- Unverified region: 47/624 lát; deferred/residue xem §Clean. Detect miss
  thật (thoại không có box) **không đo được** từ manifest — chỉ proxy
  unverified/residue. Đây là OPEN lớn nhất của tầng detect.

### Pass 1 / 1.5 / Pass 2 / dịch
- Cả 8 chapter `reader_first`, pass1_done=true, job
  `completed_with_blockers` 8/8. Pass1 items/pass2 items:
  genius 145/115, 199/145, 126/116, 194/131; murim 180/157, 180/154,
  171/116, 107/97. Pass 1 PNG lossless gốc: `app/translation/reader_first.py:84-91`;
  rescue missed `:665-684`; Pass2 split/rescue sau 524 `:790-816`.
- Pass 1.5 save filter **off by default**: `app/page_processing.py:562-567`,
  `app/translation/pass15_save.py:77` (lossless), `:122` (dropped flag).
  Không có field pass15 trong manifest 8 chapter — không bằng chứng nó chạy
  ở dữ liệu này, không đổ lỗi/credit cho nó.
- Rỗng 697 object: vision sfx 185, skip 173, None 290, title 19,
  speech 15, thought 6, shout 4, narration 3, ui 1, fragment 1;
  disposition preserve 188, non_story 182, untranslated 17, duplicate 4,
  None 306. SFX/skip/preserve là loại trừ có chủ đích (sfx đo 0/76
  sentence-like ở Genius) — không đếm là mất thoại.
- **Nhóm đáng lo: rỗng + không vision + không source = 253 object indep /
  112 lát / 6 chapter** (gate-slice subset 177 object theo INPUT-AUDIT).
  Cơ chế đã trace ở vòng ant/lost-dialogue và một phần đã xóa ở aa0c2d8e5
  (preserve self-lock, skip xóa source, gate mù thought/shout, editorial
  precondition, render drop, Pass2 rescue) — nhưng **dữ liệu manifest hiện
  tại vẫn mang trạng thái cũ**, chưa rerun chapter trả phí để chứng minh
  nhóm này hết ở tip. Pixel: object preserve còn mực gốc trên clean
  (leftover), dialogue-empty bubble đã tẩy mà không chữ (mất thật) —
  lost-dialogue-trace đo trên Genius.
- Mất thoại thật đã xác định: story-kind rỗng 30 object/21 lát/5 chapter
  (vd genius1 p5 thought "HOW DID IT COME TO THIS?", p11 "HERO ACADEMY.",
  p42 ui "PLEASE REVIEW THE QUEST DETAILS!"), title 17/16 lát. Nguyên nhân
  trực tiếp lịch sử: Pass2 chunk HTTP 524 (genius1 18 dòng, genius3 5 dòng
  sau rescue cũ). n≤100 → chưa đủ gate nghiêm trọng theo ngưỡng, nhưng là
  lỗi thật, không phải artifact.
- Chất lượng dịch: Hán sót 6 object/5 lát (vd genius1 p5 "万岁新晋者!"),
  URL 15 object/8 indep/3 lát (genius2 p43-44 imgur, murim1 p109-110
  example.com), "hình ảnh" từ placeholder `image` render thật genius2 p73
  (eye-check). Chưa rerun Decision 2 ở tip; số mean ~0,54 trong report cũ
  **không verify lại** ở vòng này, không dùng làm kết luận.

### Clean / ghost
- Cleanup_verified=false **264/493 lát gate (53,6%), 8/8 chapter**;
  residue region 382 trên 243 lát; unverified region 85 (gate, INPUT-AUDIT);
  needs_review 275/493. Cơ chế verify: `app/inpaint/cleanup_verification.py:440`
  (`cleanup_verified = not issues and not detection_issues`), `:357` reset
  khi residue; chapter_flow gate `:571-591`.
- Ghost metric fix5: ghost_bubble>200px 22 object, maxcomp>100 21,
  ghost_letter>10% 35. Nhưng phân loại retained source-dark (INPUT-AUDIT,
  baseline): ghost>200 cả 2 format 45 object, retained>0,5 (clean hỏng thật)
  chỉ **~8**, còn lại mask chưa verify ôm art/screentone (container-None
  31/45). **Ghost phần lớn là metric artifact; clean hỏng thật n nhỏ.**
  Ví dụ thật: genius3 p38 eye-check còn "Why should I?" tiếng Anh sót cạnh
  bản dịch; genius1 p35 ghost 13.631px, mask 900×1244 container None.
- Kết luận tầng: nợ verify nghiêm trọng (>100 lát) nhưng không suy ra
  264 lát đều ghost. Muốn kết luận phải clean lại + retained pixel từng lát
  (chưa làm, gate render trên clean stored).

### Render: outside / ant / offset / overlap
Chuỗi baseline `ed3d3a619` → after4 `a6d957890` → fix5 `de8e13308` (trong tip),
cùng 493 lát/1.094 object, render trên clean stored, không dịch lại:

| Metric webtoon | Baseline | After4 | Fix5 |
|---|---:|---:|---:|
| Outside >5% ink | 129 obj | 24 | **9** |
| Outside >50px | 267 | 29 | **11** |
| Outside pixel tổng | — | 143.390 | **31.709** |
| Offset \|y\|>50 | 135 | 139 (124 lát) | **89 obj** |
| Offset \|y\| median | — | 9,0px | **0,5px** |
| Ant ≤38 | 50 | 67 (43 lát) | **62 obj** |
| Cap_ratio<0,75 | 14 | 36 | **20** |
| Size median | 68 | 66 | **68** |
| Ghost >200px | 21 | 22 | 22 |
| Overlap obj | 4 | 0 | 2 (halo) |
| Skipped guard | 21 | 20 | 21 |

- Cơ chế outside chính đã bị xóa ở de8e13308: outline spiky/shout bị reject
  → `region_no_frame` mất containment (`_placement_outline`
  `app/render/_page_renderer_helpers.py:348-369`, `bubble_mask_is_clean`
  `app/render/placement.py:166`); anchor chỉ nhận letter centre khi lệch
  3–9px (`_frame_anchor_center` helpers:65, nay anchor letter centre);
  stored containment mask helpers:86, dùng ở `page_renderer.py:598-660`;
  compose floor-spill im lặng (`app/render/composition.py:216,443`, nay
  `contained=False` → mask_overflow+review); rerender giữ anchor cũ
  (helpers:462, page_renderer:1031,1084).
- Eye-check contact fix5 (24 pick, mở xem trực tiếp): genius4 p36 chữ về
  trong bubble spiky (trước: đè SFX đỏ trên bubble, anchor-gate eye);
  genius2 p73 trong bubble; murim spiky căn giữa. Còn tràn mép murim1 p88,
  murim3 p26, murim2 p44. Murim1 p42 ant thật: chữ tí hon trong bubble nhọn
  khổng lồ; murim3 p12 double-lobe lobe trên chữ nhỏ.
- Ant/cap artifact: cap_ratio = 0,7·size/source_cap (legacy); size≤38 ở
  webtoon một phần frame hẹp thật, một phần fit letter-block có chủ đích
  (vd "KHÔNG ĐƯỢC." 200→93). Ink đo bằng font default overestimate font
  condensed thật (anchor-gate). Ink_h<0,7 letter 294 lát là hệ quả
  letter_h chứa region cao/multi-line, không phải chữ kiến diện rộng.
- Guard fix5: clear 1.050, recomposed 5, stacked 4, skipped_collision 3
  (genius2 p73 worst outside còn lại 13.719px — force-paint cũ nay chặn để
  review), dedup_frame 9, uncleaned 5, low_contrast 10, below_floor 3,
  NO_VERDICT 3 (source_missing genius2), balloon_overset 1, no_visible_ink 1.
  Render errors gate: 0/493 lát. Sized 1.073, inked 1.066/1.094.

### Seam duplicate
- Seam_owner: 86 object all, 49 có dịch, baseline inked 42/49 (guard clear
  41, dedup 3, uncleaned 3) — per-slice render vẫn vẽ bản copy, dedupe nằm
  ở stitch core/export (`global_seam.py:280-285`), không ở slice render.
- Cặp lát kề cùng text ≥12: 74 cặp đo lại (INPUT-AUDIT 50 cặp khi thêm
  x-overlap≥0,5); chỉ **1 cặp không cờ seam** (murim1 p109-110 URL
  example.com). Duplicate id: 0. Same-page exact region: 3 cặp imgur.
- Eye-check genius2 p72→p73: cùng bubble "LIẾU MẮT QUA TỪ BÊN LỀ…" +
  double-lobe "…ĐỂ NHẬN ĐẠI PHÚ / LỚN NHẤT ĐỜI NGươi." hiện ở đáy p72
  (ngoài bubble, joined) và đầu/giữa p73 (trong bubble) — duplicate
  per-slice thật, đồng thời joined-object tách lobe sai thứ tự ở p72.
  Chưa verify bản export stitch cuối có còn trùng không (không có zip
  export trong dữ liệu; rendered per-slice đủ 624/624).
- n: 49 copy / 74 cặp, ≤100 → chưa đủ gate nghiêm trọng, nhưng cơ chế thật.

### Export / finish
- Rendered tồn tại 624/624, clean 624/624; nhưng job
  `completed_with_blockers` 8/8, finish_blockers: render_stale
  genius2 75 + genius3 67 + genius4 58 + murim1 113 + murim4 65 = 378
  entry, dialogue_missing tổng 25, render_fit 11, process_required 13.
  Render_stale là blocker stale không tính lại sau rerender (rendered đủ)
  — artifact trạng thái, nhưng export phải refresh stale
  (`export.py:724 _refresh_stale_export_renders`, preflight `:469`).
  Chưa chạy export zip thật ở vòng này (trace-only, quota) → OPEN.
- QC pending 25–54/chapter, translate_errors 0–6, render_errors 0–2,
  clean_errors 0–4 (murim4 qc_errors 30). Không chapter nào finish sạch.

## Metric artifact đã loại
1. Ghost bubble/letter: mask chưa verify ôm art/screentone, container-None
   stratum — retained thật ~8/45.
2. Ant≤38 + cap_ratio: cap legacy 0,7·size/cap, fit letter-block có chủ
   đích, font default đo ink overestimate.
3. Ink_h/ink_w ratio vs letter: letter_h chứa region cao; 294 lát không
   phải 294 lát chữ kiến.
4. Offset vs region/bubble sau fix: anchor nay theo letter nên offset_region
   tăng (median 6,0px) là hệ quả đúng thiết kế; offset_letter mới là số chính.
5. Conf<0,4: thang conf nextleg median 0,527.
6. Overlap fix5 2 object: halo footprint, eye-check không glyph chồng
   (murim2 p66 1.034px chữ dọc sạch). Capture assignment từng gây phantom
   overlap genius2 p72 7.422px, đã sửa ở vòng DS1214.
7. Render_stale blockers: trạng thái stale, rendered đủ 624/624.
8. Mask_overflow tăng after4→fix5 (17→22 webtoon): flag contained=False mới
   đếm spill cũ im lặng, không so trực tiếp.

## Obstacles / OPEN
- **Quota workspace đầy (Errno 122) giữa chừng**: ghi workspace thất bại
  một thời gian, evidence dựng ở `/tmp/webtoon-trace/` rồi copy thành công
  vào `~/workspace/chapter-translation-trace-20261228/` khi quota trống lại.
  Quota sát trần vẫn là rủi ro cho gate/export sau.
- **Verify diff tip a23068428 trực tiếp bị chặn**: một exec fetch bị gắn
  execution-risk notice, không chạy git/checkout trên nội dung fetch đó.
  File:line lấy từ cây local chứa de8e13308 (merge vào tip qua 9288d3142,
  commit sau là agent/browser theo log đã thấy). Chưa chứng minh độc lập
  rằng 4 commit agent không chạm render/translation — OPEN cần parent verify
  diff `9288d3142..a23068428` bằng đường an toàn.
- Rows fix5 đã xóa vì quota (chỉ summary): n lát fix5 cho outside/ant/offset
  là chặn trên ≤ object count, không phải đếm lát chính xác. After4 rows còn
  đủ để đếm lát chính xác ở mốc trước fix.
- Chưa clean lại 493 lát bằng code tip, chưa rerun chapter trả phí, chưa
  Decision 2, chưa export zip stitch verify seam duplicate cuối.
- Detect miss thật + nhóm 112 lát no-vision: không kết luận được nếu không
  đọc lại region (paid) hoặc audit mắt mẫu lớn.
- Dữ liệu là trạng thái manifest cũ (trước một số fix aa0c2d8e5/de8e13308
  về cơ chế): số đầu vào/container/clean phản ánh dữ liệu đã chạy, không
  phải output của pipeline tip chạy mới từ đầu. Đây là giới hạn lớn nhất
  khi extrapolate sang chapter mới ở a23068428.

## Evidence
- `webtoon-evidence.json` — scope/defects/slice_defects/render_after4/
  summaries/adjacent pairs, đo lại offline.
- `webtoon-defects.csv` — bảng n lát/chapter/tỉ lệ + cờ severe>100.
- `contact-webtoon.jpg` — 6 lát eye (genius2 p72/p73 seam, genius4 p36
  outside/SFX, genius3 p38 ghost EN, murim1 p42 ant, murim3 p12 double-lobe),
  nguồn anchor-gate100 eye full-res.
- `analyze.py` — script đo lại từ manifest + gate rows, không chạy app code.
- Nguồn gốc: `~/workspace/p9-render-gate-20261228/{REPORT,INPUT-AUDIT}.md`,
  `~/workspace/ds1214-render-trace-20261228/REPORT.md` + gate summary/contact,
  `~/workspace/anchor-gate100-20261228/REPORT.md`,
  `~/workspace/ant-text-delete-20261228/{REPORT,lost-dialogue-trace}.md`.
