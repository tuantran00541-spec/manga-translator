# Pipeline / Project / Provider / Cache / Resume / Cancel / Blocker / Import-Download-Export / Memory / Pass1 / Translation — trace 2026-12-28

Trace-only: không sửa code, không commit, không paid run mới.
Code đối chiếu: `feat-project` tip `a23068428ba95712f6ca766f51923a319eb31e4b`
(63 commit ahead `main 25cd5b8ea`, main là ancestor). User đã xác nhận chạy/test tip này;
báo cáo này không tự chạy lại chapter.

Evidence máy đọc: `pipeline-evidence.json`, `pipeline-findings.csv`,
script tái tính `pipeline-evidence.py` (chỉ đọc report/log/manifest-summary có sẵn).

## Phạm vi dữ liệu thật

| Nguồn | n độc lập | Format | Ghi chú |
|---|---:|---|---|
| Genius Professor ch1–4, project Qwen4 FPT | 268 lát (67/75/68/58), 240 lát có thoại dịch, 549 object dịch (anchor gate), 507 cặp EN→VI grade | manhwa | Decision 2: 1.644 rows, tier1 clean 268 + render 268 |
| Mieruko-chan ch1–3, project MangaDex Qwen4 FPT | 48 trang (16/15/17), 321 region, 266 translated | manga | full output ở `/tmp/part2` đã mất do VM restart; còn metrics/log/7 ảnh mẫu |
| Anchor gate | 624 lát, 493 lát render, 1.094 verdict object | webtoon (Genius+Murim) | code `f59f15af8`, trước tip |
| Input audit gate | 693 lát, 2.551 object có dịch, 3.289 object tổng | manga 200 lát + webtoon 493 lát, 12 chapter | baseline `ed3d3a619`, trước tip |
| Decision 2 manga cũ | 473 ảnh (clean+render), 4 chapter + 7 mẫu Mieruko | manga | render 23–24/12, code cũ — chỉ lịch sử |

**Config deviation quyết định:** cả Genius và Mieruko đều chạy
`MANGA_PASS2_CHUNK_SIZE=10`, `MANGA_PASS2_STATELESS=1`, workers=1,
`MANGA_PARALLEL_CLEAN=0`, CPU ORT. Default tip là chunk 30
(`app/translation/reader_first.py:73`, comment tại chỗ: Qwen4 echo script ở 30,
10 mới ổn), session history, parallel clean mặc định bật
(`app/ai_mode/job.py:437`), workers theo máy. **Đường default của tip chưa có
gate chapter thật nào trong evidence này** — mọi số dưới đây là config đã gọt.

Quy tắc nghiêm trọng: chỉ gọi SEVERE khi bằng chứng >100 ảnh độc lập
(trang/lát, không đếm object trùng). Lỗi hệ thống trong code chưa đo >100 ảnh
ghi "nghi ngờ / chưa đủ gate".

## SEVERE (>100 ảnh độc lập)

### S1. Chất lượng dịch: không có semantic QA, grade thấp trên 110 lát — CÒN SỐNG Ở TIP (chưa đo lại sau Pass1 PNG)

- Tầng: Pass 2 translation + QA gate.
- Số: Genius grade Decision 2 mean 0,538 (ch1 0,540 / ch2 0,509 / ch3 0,571 / ch4 0,537,
  mốc stress6 0,772). `p<0,3`: 152/507 dòng trên **110/238 lát độc lập (46,2%)**,
  4 chapter manhwa. `p<0,5`: 213 dòng / 141 lát.
- Cơ chế: `_translation_needs_repair` (`reader_first.py:299`) chỉ bắt leak
  ngôn ngữ nguồn (chỉ target `vi`, `app/translation/vision.py:is_untranslated_leak`)
  và truncation thô (source ≥12 từ mà output <45% số từ). Mistranslation,
  sai xưng hô, sai thuật ngữ, câu ngắn cụt đều qua. Không back-translation,
  không grade/QA fork trong pipeline (comment `reader_first.py:1037` tự nhận
  "Reader-First has no L5 QA fork"). `max_chars` ép ngắn
  (`reader_first.py:1605`) trong khi prompt skeleton nói `<= max_chars`
  (`reader_first.py:493`) — prompt menu nói soft hint, skeleton nói cứng.
- Ví dụ thật: CJK sót 5 dòng/4 lát trong pairs (ch1 p5 `万岁新晋者!`,
  ch3 p37 `Thầy演示...`, ch4 p20 `...phong ấn` dạng `封印`);
  `extra=phụ`, `degenerate=thai đạo` vào memory; title ch1
  `SỐNG SỐNG ẢO ẢO`. Sau đó có guard CJK `c2ff3006a` + drop-unrepaired
  `05f0b7d57` (Mieruko ch2 id81) — leak dạng đó đã có cơ chế chặn,
  nhưng mistranslation thuần thì không.
- Caveat: judge Decision 2 strict với VI tự nhiên, lỗi đọc EN không được chấm,
  pairs chỉ gồm dòng đã dịch. Số thấp là thật theo eye-check của report gốc,
  nhưng không phải tỉ lệ lỗi pixel.
- Tip: Pass1 PNG gốc (`a6d957890`) có thể cải thiện đọc nguồn; Pass2/QA không đổi
  về cơ chế. Chưa có chapter gate sau `a6d957890` → chưa claim hết.

### S2. Pass 1 nén/thu nhỏ trước khi model đọc — ĐÃ SỬA Ở ĐƯỜNG CHÍNH, CHƯA QUA GATE >100

- Tầng: Pass 1 image encoding / provider limit.
- Số: **316/316 ảnh** của 7 chapter project đo được đều gửi bản thu nhỏ JPEG q75:
  Genius lát 900×~2.487 (median anchor rendered) → tile cap 960×1360 rồi
  session cap rộng 850 ⇒ ~492×1360 (45% tuyến tính); Mieruko 975×1400 → 850×1221.
  Đây là cơ chế làm mất chữ nhỏ trước khi model thấy, đúng lớp lỗi
  lost-dialogue/ant-source.
- Tip: `a6d957890` xóa cap: `_encode_png_b64` PNG gốc
  (`reader_first.py:81`), tile không resize + header strip 30px
  (`reader_first.py:95`), Pass 1.5 PNG (`app/translation/pass15_save.py:encode_png`),
  rescue crop PNG gốc. Provider limit xử lý phản ứng trong
  `app/api_proxy.py:911` `downsize_payload_images` 2048/q90 → 1536/q82 → 1024/q72.
- Còn sống dạng khác (nghi ngờ, chưa đo):
  1. Payload phình: session 3 ảnh PNG gốc/turn (`reader_first.py:74`);
     stateless sheet ghép 4 tile gốc thành 1 ảnh (`reader_first.py:132`,
     webtoon strip ~3.624px rộng, manga 2×2 ~1.958×2.868) — provider có thể
     tự downscale nội bộ hoặc trả 413; chưa có log chapter nào ở tip để biết.
  2. `_shrink_b64_image_with_mime` (`api_proxy.py:887`):
     `scale = min(1, max(max_side/max(h,w), min(1, 256/min(h,w))))` —
     ảnh hẹp-rất-cao (min side ≤256) thì scale=1, không thu nhỏ được theo
     dimension limit, chỉ re-encode JPEG; attempt sau lặp lại.
  3. Docstring nói shrink theo "dimension or byte cap" nhưng code chỉ parse
     số `px/pixels` đầu tiên trong error (`api_proxy.py:925`); byte cap không parse,
     `maximum dimension 1024` không có `px` không parse.
  4. Đường legacy waterfall vẫn JPEG thu nhỏ: `encode_annotated_page`
     max_w=512/q78 và 768/q84 (`app/translation/waterfall_session.py:2201,2480`),
     crop-grid JPEG q94. `ReaderFirstClient` override `run_chapter` nên đường
     này không chạy trong AI mode hiện tại, nhưng vẫn là code sống trong class cha.
  5. Vision phụ vẫn nén: format classifier JPEG q78 + resize
     (`app/ai_mode/format_classifier.py:76,139`), visual QC JPEG q92 + resize,
     postprocess compare JPEG q88. Không phải Pass 1 đọc thoại, nhưng quyết định
     format/QC trên ảnh đã nén.
- Gate còn thiếu: 1 chapter manhwa + 1 manga ở tip, đếm 413/downsize/split,
  payload MB/request, Pass1 recall so với bản q75 cũ. Chưa có.

### S3. Blocker bị nuốt thành "done": 7/7 chapter, 316 ảnh — CÒN SỐNG

- Tầng: job status / project state / export gate.
- Số: Genius 4/4 + Mieruko 3/3 đều `completed_with_blockers` →
  project `done` kèm warning chỉ liệt kê **tên key**
  (`editorial_blockers, finish_blockers, chapter_unchecked_slices,
  chapter_local_qc_pending...`), không count, không trang, không object.
  316/316 ảnh thuộc chapter done-có-blocker.
- Cơ chế: `_DONE_STATUSES` gồm `completed_with_blockers`
  (`app/routers/project_mode.py:172`), `_blockers_text` chỉ join tên key
  (`project_mode.py:175`). Chapter done bị skip vĩnh viễn ở lần run sau
  (`project_mode.py:253` chỉ chạy state != done); muốn sửa phải PATCH state tay
  hoặc resume AI-mode ngoài project. Export là gate riêng: preflight 409,
  `force` bỏ qua editorial/finish/layout (`app/routers/export.py:387`) —
  user thấy "done" ở project nhưng export bị chặn, hoặc force xuất bản lỗi.
  Review script/final/disposition chưa có UI (part4 inventory) nên blocker
  không có đường xử lý trong app ngoài force.
- Lỗ hổng status: `has_blockers` (`app/ai_mode/job.py:826`) không gồm
  `qc_errors` và `render_errors`. Nếu chỉ hai loại này có lỗi mà
  finish/editorial không bắt, job báo `completed` sạch và còn expire
  waterfall/repair/render/review state (`job.py:843`).
- Đây là quyết định sản phẩm đã chốt (completed_with_blockers = done kèm cảnh báo),
  nhưng warning hiện tại không đủ thông tin để user biết cảnh báo nặng cỡ nào:
  Genius ch1 render severe 17/67 lát và ch4 5/58 cùng một dòng chữ.

### S4. Memory chapter viết ra nhưng không được đọc lại; series memory không học khi có blocker — CÒN SỐNG, 233 ảnh

- Tầng: project memory / continuity.
- Số: chapter sau chapter đầu: Genius ch2–4 201 lát + Mieruko ch2–3 32 trang
  = **233 ảnh** dịch mà không hề nhận `memory_chapter.md` (diễn biến, nguyên tắc,
  nhân vật) của chapter trước.
- Cơ chế: grep toàn `app/` — `memory_chapter` chỉ được ghi/đọc qua endpoint
  project, không có đường nào nạp vào prompt Pass1/Pass2. Chapter sau chỉ nhận
  `story_notes` tĩnh + series glossary/address/characters đã settle
  (`app/ai_mode/chapter_flow.py:658,933`). Mà series learn bị hoãn khi có
  editorial/finish/layout/unchecked/QC blocker
  (`app/ai_mode/job_rendering.py:1077` `series_memory_deferred`) — cả 7 chapter
  đều có blocker, nên glossary/address học được trong chapter không settle
  cho chapter sau qua đường series; chỉ còn cast_bible trong manifest chapter đó
  và rules chép vào `memory_chapter.md` (file không ai đọc khi dịch).
- Hệ quả đo được: thuật ngữ sai (`extra=phụ`, `degenerate=thai đạo`) nằm trong
  memory từ ch1; xưng hô Mieruko `tớ/cậu` ↔ `ta` lật cho ghost lines;
  `Blond Professor`/`Blonde Professor` là hai nhân vật riêng trong memory Genius.
- Đếm nhân vật sai cả hai chiều: `count_appearances`
  (`app/project_mode/memory_chapter.py:162`) đếm mention tên trong text đã dịch
  và ép `max(mentions,1)` (`memory_chapter.py:175`) cho mọi nhân vật trong cast
  chapter đó — nhân vật vắng mặt vẫn +1, nhân vật chính không có trong cast
  chapter thì 0. Bằng chứng: Van Ecclesia 0 ở ch2–4 (nhân vật chính),
  Hana 0 ở Mieruko ch3 (trung tâm chapter), Hana tổng 3.
- Summary chỉ đọc 12.000 ký tự đầu (`memory_chapter.py:275`) nhưng prompt nói
  "toàn bộ thoại"; Genius pairs VI 4.359–5.397 ký tự/chapter nên chưa chạm,
  chapter dài hơn sẽ mất đuôi chapter — đúng phần "kết chapter dừng ở đâu".
  Timeout memory call (15,180)s (`memory_chapter.py:332`) rồi fallback extract;
  lỗi memory bị nuốt `except Exception: pass` (`project_mode.py:309`),
  chapter vẫn done, không warning nào ghi memory hỏng/rỗng.
- Rules chỉ append, không sửa/xóa rule cũ, cap 60 cắt rule mới nhất
  (`memory_chapter.py:update_after_chapter`): rule sai cũ ở lại vĩnh viễn,
  rule đúng học sau khi đủ 60 bị bỏ lặng lẽ.

### S5. Clean QC chưa verify trên 309/693 lát gate — CÒN SỐNG (chưa đo lại ở tip)

- Tầng: clean/review blocker (phần pipeline; chi tiết pixel thuộc lane clean).
- Số: input audit baseline `ed3d3a619`: `cleanup_verified=false` 309/693 lát
  (44,6%; manga 45/200, webtoon 264/493), residue 450 region trên 287 lát,
  12 chapter 2 format. Project thật: `chapter_local_qc_pending` xuất hiện ở
  6/7 chapter (trừ Mieruko ch3), Mieruko residue 16/11/12 dù `clean_errors=0`,
  needs_review 27/48 trang.
- Cơ chế: review outcome `residue/error` → `chapter_local_qc_pending`
  (`app/ai_mode/chapter_flow.py:579,593`) → blocker → vẫn done theo S3.
  `clean_errors=0` không có nghĩa clean sạch; residue là tín hiệu riêng
  không nằm trong tên warning user thấy ngoài key `chapter_local_qc_pending`.

### S6. Disk quota giết render/export Genius 268 lát — ĐÃ GIẢM, CHƯA HẾT CƠ CHẾ

- Số: render PNG export ban đầu 0–1/chapter, global-seam cache 400–925MB
  regenerate, `Errno 122` trong server log ch2/ch3/ch4 (76/58/62 lần nhắc),
  finish-gate re-render fail hàng loạt trang. Sau dọn cache + re-render mới đủ
  67/75/68/58.
- Tip: seam tiles vào `TemporaryDirectory` + raster cache có cap số entry
  (`app/render/global_seam.py:514`), failure cache TTL. Nhưng export vẫn ghi
  archive đầy đủ vào `OUTPUT_DIR` với `ZIP_STORED` (`app/routers/export.py:782`),
  mỗi bộ options một file giữ lại, không cleanup, không preflight disk/inode
  trước project run (chỉ auto-resume mới check `_free_inodes`).
  Pass1 PNG gốc (S2) tăng RAM/payload. Máy user/VM quota vẫn là điểm chết
  không có cảnh báo sớm.

## Dưới gate >100 nhưng đo thật (không nâng severe)

### L1. Lost dialogue — nhiều cơ chế, mỗi cơ chế n nhỏ, tổng chưa qua gate theo ảnh độc lập

- Genius Decision 2 tier2 (chỉ 64 lát render bị flag, lower bound):
  `missing` severe 17/268 lát (6,3%), `leftover_orig` 34, `unreadable` 26,
  `overflow` 24. Tier2 không chấm lát không flag nên đây là sàn, không phải tỉ lệ thật.
- Mieruko: `dialogue_missing_translation` blocker 3/3/2; missing region
  24/11/19 nhưng phần lớn SFX/skip/fragment đúng chủ đích. Mất thoại thật
  eye-confirmed: ch1 p5 bubble rỗng (skip classification — đã sửa bằng
  `_skip_sentence` `reader_first.py:1584`, câu ≥3 từ/≥12 ký tự vào Pass2),
  ch1 p9 `Extra stro` speech không dịch, ch2 p9 `ta-da` mất.
  Câu skip ngắn (<3 từ) ngoài bubble vẫn terminal: `HELP ME`, `RUN!` dạng
  2 từ bị tag skip sẽ không vào Pass2 và bị clean/preserve tùy bubble evidence.
- Input audit: story-kind rỗng dịch 15 object, unclassified (không vision,
  không source) 177 object webtoon, title rỗng 10, URL làm translation 15
  (imgur genius2 p43–44), Hán sót 6. Đây là object, không phải ảnh độc lập;
  audit JSON không cho số lát của từng lớp → chưa đủ gate ảnh.
- Anchor gate render: skipped_collision 2 object/2 lát, below_readable_floor
  7/6, dedup_frame 9/5, low_render_contrast 12/10 trên 493 lát — lane render,
  ghi để đối chiếu, không tính vào pipeline.
- Cơ chế còn sống: detector không tạo box thì Pass1 không có seq để đọc;
  L0 dedup relabel fragment/sfx hoặc duplicate
  (`app/ai_mode/chapter_flow.py` dropped_by_page); raw_text rỗng + kind
  sfx/skip/title không vào `pass1_missing_seqs`; Pass2 rescue tới per-line
  (`reader_first.py:1909`) nhưng dòng vẫn thiếu sau rescue chỉ thành
  translate_error/blocker rồi done theo S3.
- Decision 2 manga cũ: missing severe 7, ant 26, unreadable 24 trên 473 ảnh,
  eye-check 40 lỗi thật/67 severe — code cũ, không dùng để kết luận tip.

### L2. Container/verified/source_cap thiếu — 644 object, chưa đủ gate theo lát

Input audit: container None 644/2.551 object dịch (25,2%; webtoon 415/1.094=37,9%),
source_cap thiếu 667/2.551 (26,1%), region/letter area >2: 510 object webtoon,
tâm letter lệch >50px: 136. Audit không xuất số lát độc lập cho các lớp này
nên theo quy tắc không gọi severe-theo-ảnh, dù object >100.
Format/profile thì sạch 0/12 chapter sai — không đổ lỗi tầng format.
Hệ quả pipeline: `_is_bubble` false → sfx/title/skip không vào Pass2,
frame fallback region, cap không đo được.

### L3. Provider/cache: Pass2 cache 0 trong config đo; default session chưa đo

- Genius cache_epoch: Pass1 l1_read hit 12/20, 15/29, 11/21, 12/22 call,
  cached 45.696–63.104 token/chapter; Pass2 l4_translate **78 call,
  cached_tokens=0 toàn bộ** vì stateless. Mieruko cached 0/0/2.176.
- Session Pass1 history không append-only thật: turn cũ trong history là
  text placeholder `[N pages read and archived]`, turn thật trước đó chứa ảnh,
  nên prefix đứt ở turn trước mỗi lần (log `append_only:false`,
  first_diff tăng dần) — cache hit chỉ tới phần archive, đúng bội số chunk
  2.176 token của FPT.
- Pass2 session default: history seed bằng transcript Pass1 tối đa 40 turn
  (120 lát) + mỗi chunk append; repair/retry không append vào history nên
  chunk sau thấy bản leak gốc, không thấy bản đã sửa; chunk fail/partial vẫn
  append assistant text; rescue append trùng script id vào cùng history;
  ContextOverflow thì `history.clear()` mất toàn bộ ngữ cảnh chunk trước
  (`reader_first.py:798`). Usage bị ghi đè khi retry/repair
  (`usage = usage2/usage3`) nên cost/cache stats thiếu phần call đầu.
- Semantic translation cache (`app/translation/translation_cache.py`):
  key không gồm source_lang, không gồm dòng kề/trang/vị trí, context digest chỉ
  là stable context đầu chapter (không gồm chapter_updates học giữa chapter),
  prompt version hash `shared_rulebook` trong khi prompt thật là
  `compact_translation_menu` + skeleton — đổi menu mà rulebook không đổi thì
  cache cũ vẫn replay. Entry lưu trước QA/glossary-diacritics, TTL 90 ngày.
  Chunk-context chỉ replay khi cả range cached; cache một phần thì context
  chunk đó học được bị mất.
- Project chỉ có 1 provider/model, không fallback lane, không translate lane riêng;
  provider 429/quota/auth thì chapter error rồi chapter sau thử lại cùng lane.
  Default cứng `fpt`/`Qwen4-35B-A3B` (`app/project_mode/store.py:13`).
  FPT rate limit thật lúc probe là 10 RPM (cache-opt report), không phải 100.

### L4. Resume/cancel: project run không bền qua restart, cancel có zombie

- `_RUN_STATE` chỉ trong RAM (`project_mode.py:167`). Server chết giữa project:
  chapter state `running` nằm trong store, không auto-resume project;
  AI job có thể auto-resume riêng (tối đa 3 lần, `app/ai_mode/checkpoint.py:29`)
  nhưng xong không ai cập nhật project state/memory. User bấm run lại thì
  chapter `running/error/todo` chạy lại từ đầu job (checkpoint Pass1/Pass2 cứu
  phần dịch), chapter URL tải lại thành chapter_id mới vì project chỉ lưu
  `chapter_id` kết quả, không cập nhật `source_chapter_id` để tái dùng.
- Cancel job: `cancel()` đặt status `cancelled` ngay (`job.py:900`) trong khi
  task/worker còn chạy tới stage boundary; `active_job()` chỉ tính
  pending/running (`job.py:736`) nên job mới start được trong lúc zombie còn
  ghi manifest/render/tiêu provider call trên cùng chapter. Project stop thì
  chờ `wait_for_job` nên queue project không chạy tiếp, nhưng API/user start
  job khác thì race thật.
- Stop project lúc đang chờ slot 409 hoặc chưa có job_id: stop trả
  `stopped:true, job_id:""`, vòng chờ 409 sau đó raise → chapter bị ghi
  `error` thay vì `todo`/dừng; nếu start thành công ngay sau stop thì job
  chạy trọn chapter vì cancel chỉ gọi tại thời điểm stop.
- Resume Pass1 session: turn dở dang đọc lại toàn turn nhưng row cũ của seq
  không được trả lại vẫn ở `pass1_by_seq` (trộn hai lần đọc); turn fail rồi
  resume sau khi các turn sau đã xong thì history chứa transcript tương lai
  trước khi đọc lại turn cũ. Pass2 checkpoint có script-hash filter tốt;
  legacy checkpoint không hash + lane swap thì bỏ toàn bộ translation.
- Auto-resume preflight transient (thiếu model, inode <5.000, không key) thì
  loop return, không hẹn thử lại tới lần restart sau.

### L5. Import/download/export: mất trang lặng lẽ ở nhiều cửa

- Upload zip/cbz: entry quá giới hạn/invalid/không phải ảnh bị skip hoặc break
  chỉ bằng `logger.warning` (`app/pipeline.py:251,278,325`), manifest trả
  success, user không biết thiếu trang. Giới hạn 300 file/500MB tổng/100MB file.
  Upload ảnh rời giữ thứ tự gửi lên, chỉ zip mới natural-sort.
- Manga ingest: trang unreadable bị `continue` lặng lẽ
  (`app/pipelines/manga.py:173`), source_page hở số, chapter vẫn tạo.
  Trang rộng >2.800px bị resize xuống working copy (raw giữ nguyên nhưng
  Pass1 đọc working copy) — nén ở tầng ingest cho scan hi-res.
- Download: `_filter_usable_pages` xóa file width <300px lặng lẽ
  (`app/downloader/registry.py:151`) nếu còn trang khác; dedupe URL bỏ trang
  trùng URL hợp lệ; file cũ cùng index được tái dùng không check URL/hash
  khi tải lại cùng chapter_id. Partial download có resume thật
  (`download_state.json`, UI confirm từ `3a66f71c1`) — phần này tốt.
- Export: không có export cả project; từng chapter zip/cbz, force bỏ qua gate.
  Skipped page xuất bản fallback (ảnh gốc/clean) lẫn trong archive.
  Archive ghi đĩa đầy đủ rồi mới FileResponse, giữ lại theo options key.
- Project add chapter: `source_chapter_id` một mình không kèm url/title bị
  từ chối (`store.py:add_chapter` đòi url hoặc title) dù runner hỗ trợ local-only.
  Duplicate url/source không dedupe. Delete project không dừng run đang chạy,
  không xóa memory/series/chapter data. Store JSON hỏng → `_load` trả rỗng,
  lần save sau ghi đè mất toàn bộ project lặng lẽ; lock chỉ trong process.

### L6. Pass 1.5 save: opt-in, chưa wiring AI mode

`MANGA_PASS15_SAVE=1` mới bật, mặc định tắt; chỉ hook ở page_processing
deferred path, AI-mode provider wiring còn OPEN từ report gốc.
Live test cũ 10 trang giữ 18/bỏ 10/28 box. Parse fail thì fail-open giữ hết
(tốt), nhưng model trả save thiếu dialogue thì box bị `pass1_skip_clean`
không CTD/LaMa — lost-dialogue mới nếu bật, chưa đo >100 ảnh.

## Đối chiếu tip vs evidence — cái đã hết / còn sống

| Lớp | Ở bản đo (27–28/12 sáng) | Ở tip a23068428 |
|---|---|---|
| Pass1 nén q75/downscale | 316/316 ảnh | Hết ở reader-first/pass15 (PNG gốc), chưa gate lại; legacy waterfall + vision phụ còn nén |
| CJK leak render thẳng | Genius 5 dòng, Mieruko id81 | Có guard + drop-unrepaired → rescue; chưa đo chapter mới |
| Skip sentence mất thoại | Mieruko ch1 p5 | Câu ≥3 từ vào Pass2; câu ngắn ngoài bubble còn terminal |
| Memory ghi sau done-mark | Genius ch1 memory rỗng | Ghi trước done-mark; lỗi memory vẫn nuốt lặng lẽ, memory vẫn không được đọc lại |
| URL+local chapter tải lại | Genius ch1 lỗi | Local thắng; chapter URL fail vẫn tải lại chapter mới |
| Resume-download không UI | part4 repro | Đã có confirm UI; project run vẫn không bền restart |
| Seam cache quota | Genius export chết | Temp dir + cap entry; export archive/disk preflight chưa có |
| Blocker → done | 7/7 chapter | Nguyên trạng, warning vẫn chỉ tên key |
| Translation quality/QA | grade mean 0,538 | Cơ chế QA nguyên trạng; chunk default 30 xấu hơn config đo 10 |
| Series memory learn | deferred vì blocker | Nguyên trạng |

## Obstacles / OPEN

- Không có chapter nào chạy ở tip với config default để đo: Pass1 PNG payload/413,
  chunk 30, session history, parallel clean, OpenVINO/workers thật. User xác nhận
  đã chạy/test tip nhưng log/manifest của lần đó không nằm trong evidence được giao.
- Mieruko full output mất (`/tmp/part2`); Genius raw slice ch1–3 đã xóa vì quota.
  Không đếm lại được object-level lost dialogue từ manifest gốc của 7 chapter,
  chỉ từ metrics/pairs/decision/anchor.
- Input audit không xuất số lát độc lập cho container/cap/unclassified nên các lớp
  đó không qua được quy tắc severe-theo-ảnh dù object >100.
- Decision 2 tier2 chỉ chấm lát bị flag: missing/leftover/unreadable là lower bound.
  Grade judge là model, không phải eye-check từng dòng.
- Full pytest ở tip không chạy trong trace này (số 2.027 passed/83 failed là ở
  `3a66f71c1`, trước 20+ commit). Test project_mode có 16 test, reader_first 26,
  ai_mode_resume 4, resume_download contract 2 — không test nào đo chất lượng dịch,
  memory continuity qua chapter, cancel zombie race, hay Pass1 payload ở tip.
- Gate cần để đóng các severe: (1) 1 manhwa ≥100 lát + 1 manga ở tip config default,
  grade + missing/leftover + 413/downsize log; (2) project 3 chapter liên tiếp
  kiểm memory/glossary có thật sự vào prompt chapter sau; (3) export cả project
  khi còn blocker, đếm trang xuất ra so manifest.
