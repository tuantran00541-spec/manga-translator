# Project Academy Veteran ch1–4 + đo prompt thật — Report cuối

Ngày chạy: 2026-12-30 (log UTC; lệnh user Asia/Saigon). Truyện: *The Academy Veteran Breaks the Game*, Asura ch1–4.
Project ID `2d94ad7dccba`. Render: `~/workspace/manga-main/data/output/<chapter_id>/page_*.png`.
Ảnh: [contact-worst.jpg](sandbox://workspace/project-academy-veteran-20261230/contact-worst.jpg) · [contact-sample.jpg](sandbox://workspace/project-academy-veteran-20261230/contact-sample.jpg) · ledger: [ledger-external.jsonl](sandbox://workspace/project-academy-veteran-20261230/ledger-external.jsonl) · phân tích: [ledger-analysis.json](sandbox://workspace/project-academy-veteran-20261230/ledger-analysis.json)

## Verdict

- **4/4 chapter done + Decision 2 chấm đủ 405/405 render slice.** Project mode chạy thật: upload → detect → Reader-First pass1/pass2 → clean CTD+LaMa → review → render → finish → memory_chapter cập nhật sau mỗi chapter (59→93→105→108 dòng), chapter sau dùng tiếp.
- **Chưa deployable / chưa claim sạch.** Mọi chapter `completed_with_blockers` (editorial 78–90, finish 114–136 blocker/chapter). Decision 2 + eye-check full-res xác nhận lỗi thật: bubble/lobe trống mất thoại, chữ bị viền spiky cắt, leftover EN đè dưới chữ VI.
- **Prompt đo thật: 189 physical request, prompt 1.589.159 token, cached 937.984 (59,0% aggregate), uncached 651.175.** So Grand Duke baseline (225 req / prompt 2.724.842; một lượt sạch ước 2.014.282; ước sau fix ~1.223.520): thấp hơn lượt sạch GD ~21%, cao hơn ước sau-fix ~30% — phần vượt chủ yếu là **Pass2 repair loop ch2** (xem mục Đo prompt), không phải Pass1.
- **Pass1 epoch-block (fix 225c5f1c0) giữ slope thấp thật:** prompt/turn phẳng ~6,1–8,0k từ turn đầu tới turn cuối mỗi chapter, không phình theo history. **Pass2 là chỗ phình:** history seed transcript + repair resend full prompt 25–26k nhiều lần.
- Lane: Kimi K3.2 Flash (TokenRouter) mở đầu ch1, 429 `user_rate_limit_exceeded` ở pass1 turn ~6 → fallback River DS1214 giữa job, không restart transcript; text lane Kimi thêm vài request rồi 429, ch2–4 River toàn bộ. Cost thật **unknown** (usage cả hai provider không có field cost; ledger ghi 0.0 vì field vắng, không phải chi phí 0; không bịa giá).

## 1. Dọn disk + clone + restore (verify)

| | Trước dọn | Sau clone shallow | Sau restore + chạy xong |
|---|---|---|---|
| `~/workspace/manga-main` | 26GB (.git 20GB gồm 6,27GB tmp_pack rác, data 4,1GB, .venv 1,7GB, models 254MB), branch main local `c0838d42d`, 11 untracked tests | 165M, branch `feat-project` HEAD `225c5f1c091c5e4c3449077454f90ec4d9a981d9`, `.git` shallow 71M, status sạch | 11G tổng: `.git` 71M, `data` 8,9G (4,1G preserved + chapter/render mới), `models` 272M, `.venv` mới 1,1G |
| df `~` | 109G used / 41G avail / 73% (coordinator báo; inventory-before ghi 103G/47G/69% lúc 02:23 UTC) | 89G / 61G / 60% | 92G / 58G / 62% |

- Remote verify `git ls-remote` lúc bắt đầu: feat-project `225c5f1c0…` = HEAD clone; main `25cd5b8ea…` nguyên suốt run (verify lại cuối run vẫn `25cd5b8eab483cae2e8eeb683d6a4782eb6046ce`). Cuối run feat-project remote đã tiến +1 commit (`1030505c0…`, không phải của run này; local behind 1, không pull giữa run để giữ code đo ổn định).
- Restore từ `~/workspace/manga-main-preserved-20261230/`: `data/` (4,1G), `logs/` (332K), `.manga-install.json`, 11 untracked tests → `tests/` (git status cuối run đúng 11 file `??` đó, không file lạ), model thiếu bổ sung: `kiuyha-manga-yolo26s.onnx` (md5 `0af695e4e77ac8fc4efb06efeb8b47cf`), `lama-manga-dynamic.onnx` (197M, md5 `577a89df66b2634e47338529475b0389`). Model tracked trong clone giữ nguyên, md5 trùng preserved: README `984fa24f…`, `ctd_seg.onnx` `46ba5564…`, `kiuyha-tuned-new5.onnx` `95bda2e2…`, `kiuyha-tuned-nextleg.onnx` `01026e20…` (bản preserved trùng đã xóa, chỉ còn `inventory-before.txt` trong preserved).
- **Hệ quả worktree (ghi rõ):** `.git` cũ là shared object store của 26 worktree khác (night4b-wt slash preview dirty 6 file, chaos-review-wt dirty 121, render-overflow-wt 920, v.v. theo inventory-before). File working tree của chúng còn trên đĩa nhưng git metadata đã mất cùng `.git` cũ — các worktree đó không còn dùng git được (không status/commit/push từ chúng), muốn cứu phải clone/fetch lại object store rồi gắn lại hoặc copy file dirty sang clone mới. Run này **không xóa worktree nào**.
- `.venv` cũ bị xóa cùng manga-main; venv ở translator wt không tồn tại. Tạo venv mới `~/workspace/manga-main/.venv` (Python 3.12.3): cài full `requirements.txt` fail `Errno 28` (quota file-count, df vẫn trống 61G — cùng bệnh Grand Duke), đã xóa pip cache và cài slim (bỏ paddleocr/paddlepaddle, giữ playwright/stealth vì `app.main` import; OCR paddle là lazy import). `app.main` import OK, server chạy thật 4 chapter. Ghi OPEN: paddle OCR không có trong venv này.
- Model path verify trong `app/config.py` của clone: detector `kiuyha-tuned-nextleg.onnx` + aux `kiuyha-tuned-new5.onnx` (KIUYHA_TEXT_MODELS), CTD `ctd_seg.onnx`, LaMa dynamic mặc định `lama-winner-a125-opset18.onnx` — file không có trong clone/preserved, đã symlink từ `~/workspace/vm-clean-timing-20261221/wt/models/` (md5 `7e43932e79f78a9a3d1347e95b23f533`, đúng winner a125), fallback `lama-manga-dynamic.onnx` có sẵn. Server log xác nhận load LaMa winner + nextleg/new5/ctd_seg, CPUExecutionProvider.

## 2. Source

Workflow `chapter-run.yml` trên feat-project, run `52662851786` success, artifact `project-chapters` (không tạo repo mới). 118 webp / 55.450.126 byte: ch1 30 / ch2 24 / ch3 33 / ch4 31 ảnh. PIL decode 118/118, sha256 0 trùng (`source/manifest.json`, `source/verify.json`). Ảnh `000.webp` mỗi chapter là thẻ credit Asura width 1532, ảnh truyện width 900, cao tối đa 16.000. App nhận source local upload, giữ URL Asura làm provenance.

## 3. Kết quả từng chapter

Wall là wall lần chạy cuối của chapter (ch1/ch3/ch4 gồm restart/resume nên không so trực tiếp); stage elapsed từ job snapshot cuối. Detect s/slice: ch1 resume-skip (132,9s/97 phần còn lại), ch2 thật 773,4/108 = **7,16s/slice**, ch3 resume 351,9/104, ch4 resume 435,7/96 — chậm hơn Grand Duke sau fix (3,15–3,59) dù env w2/intra1/serialize0 đã verify trong runner + ORT profile log `workers=2 intra_threads=1`; slice truyện này cao hơn (source h tới 16.000) và cell contention, chưa trace sâu — ghi OPEN, không claim env sai.

| Ch | chapter_id | ảnh | slice | item/vùng dịch | wall cuối (s) | detect | translate | clean | review | render | finish | warning QC |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | ed6cccb8 | 30 | 97 | 242 / 159 | 2538 | 132,9 | 420,3 | 679,2 | 727,9 | 412,8 | 152,6 | editorial 84, finish 116, fit 2, layout 4, translate_err 11, unchecked 2, pending 64 |
| 2 | 15488a46 | 24 | 108 | 253 / 188 | 5300 | 773,4 | 872,1 | 1136,7 | 1751,5 | 556,1 | 191,3 | editorial 89, finish 136, fit 9, layout 10, translate_err 7, unchecked 6, pending 64 |
| 3 | cba419e7 | 33 | 104 | 280 / 180 | 6667 | 351,9 | 450,1 | 682,8 | 551,9 | 18,8 | **4595,3** | editorial 78, finish 114, fit 3, layout 5, translate_err 2, render_err 1, unchecked 1, pending 65 |
| 4 | d83387f7 | 31 | 96 | 273 / 164 | 2872 | 435,7 | 408,3 | 599,4 | 740,6 | 477,1 | 177,8 | editorial 90, finish 127, fit 6, layout 9, translate_err 12, qc_err 1, unchecked 1, pending 61 |

Tổng: 405 slice, 691 vùng dịch (159+188+180+164), render đủ 97+108+104+96 file `page_*.png`.

**Sự cố trong run:** service/VM restart 3 lần (ch1 detect ~631s, ch3 detect 361s, ch4 detect 75s) — watchdog `watchdog.py resume` idempotent resume đúng, không chạy lại chapter done, không chấm lại chapter đã scored, ledger không mất dòng. Ch3 finish kẹt 4.595s: trace code `enforce_finish_gate` (app/manifest_utils.py) + `finish()` (app/ai_mode/job_rendering.py) — render stage chỉ 18,8s (toàn bộ page stale signature) nên finish gate re-render tuần tự ~104 page, mỗi page ~44s CPU, fail 409 ở page 1/4/82; hữu hạn, tự xong, không kill job. Đây là lỗi hiệu năng thật: render skip ở stage render rồi trả giá gấp ~10× ở finish, và finish không có progress done/total.

## 4. Đo prompt từng request (ledger thật)

Ledger `ledger-external.jsonl`: mọi physical POST qua `server_runner.py` (start+end), gồm provider/model, chapter, stage phân loại theo marker prompt (pass1/pass2/genre/memory=text_other), messages, số ảnh + dims/bytes/pixels từng ảnh, text/system/assistant/history/last-user chars, temperature, reasoning_effort, usage đầy đủ (prompt/completion/reasoning/cached), latency, status. Không lưu payload/credential. Phân tích tự động: `analyze_ledger.py` → `ledger-analysis.json`.

### Aggregate theo provider/model/chapter (cache hit = cached/prompt của đúng ô đó)

| Ch | provider/model | req | ok/err | prompt | completion | reasoning | cached | cache hit | uncached/req | latency tổng (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | TokenRouter `moonshotai/kimi-k3.2-flash` | 16 | 11/5 | 59.351 | 6.188 | 711 | 20.736 | 34,9% | 2.413 | 99,6 |
| 1 | River `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 28 | 28/0 | 194.672 | 23.115 | 11.548 | 66.816 | 34,3% | 4.566 | 202,3 |
| 2 | River DS1214 | 61 | 61/0 | 752.743 | 78.205 | 45.757 | 590.592 | 78,5% | 2.658 | 441,0 |
| 3 | River DS1214 | 44 | 44/0 | 318.383 | 45.455 | 25.462 | 147.200 | 46,2% | 3.891 | 326,9 |
| 4 | River DS1214 | 40 | 40/0 | 264.010 | 41.526 | 24.419 | 112.640 | 42,7% | 3.784 | 312,4 |
| **Tổng** | | **189** | **184/5** | **1.589.159** | **194.489** | **107.897** | **937.984** | **59,0%** | **3.445** | **1.382,3** |

Err 5 đều TokenRouter ch1: 1×400 temperature (app gửi 0.0, Kimi chỉ nhận 1, proxy rescue bỏ field — OPEN cũ còn nguyên) + 4×429 `user_rate_limit_exceeded` (2 pass1 + 2 pass2) kích fallback. River 173 req 0 err.

### Theo stage (aggregate 4 chapter, cả hai provider)

| Stage | req (ok) | prompt | % prompt | cached | cache hit | uncached/req | ảnh | text_chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pass1 | 131 (128) | 807.080 | 50,8% | 265.728 | 32,9% | 4.132 | 391 | 1.186.019 |
| Pass2 | 50 (48) | 760.912 | 47,9% | 672.256 | 88,3% | 1.773 | 0 | 1.956.326 |
| Genre | 4 | 7.652 | 0,5% | 0 | 0% | 1.913 | 0 | 21.835 |
| Memory | 4 | 13.515 | 0,9% | 0 | 0% | 3.379 | 0 | 27.283 |

Theo chapter×stage (ok only): Pass1 prompt ch1 185.399 / ch2 213.987 / ch3 216.109 / ch4 191.585, cache hit 26,1/40,8/32,1/31,7%. Pass2 prompt ch1 63.944 (7 req) / **ch2 531.974 (26 req)** / ch3 97.112 (8 req) / ch4 67.882 (7 req), cache hit 61,3/**94,6**/80,1/76,6%.

### Cái gì phình, cái gì không

1. **Pass1 không phình nữa (epoch-block 12 lượt của fix 225c5f1c0 hoạt động):** prompt/turn ch1 6.230→6.105 (max 8.599), ch2 3.637→7.453 (max 10.237), ch3 3.671→8.014 (max 8.789), ch4 3.674→6.396 (max 8.489) trong khi text_chars/turn tăng 2,5k→11–13k và messages tăng tới 16–24. Slope prompt thấp và phẳng; phần tăng còn lại là ảnh slice cao/thấp khác nhau, không phải history tích lũy vô hạn như trước fix.
2. **Pass2 phình theo history + repair resend là cơ chế phình chính còn lại:** prompt/turn tăng đều 2,6–3,3k → 15,2–26,2k (seed transcript + chunk trước trong history; text_chars/turn cuối 36–66k). Riêng ch2: sau khi đạt ~25,3k, có **15 request repair liên tiếp resend gần nguyên prompt 25,1–26,2k** (messages dao động 16/17/18/19, prompt lặp 25.072/25.140 hai lần y hệt) — tổng Pass2 ch2 531.974 token = 33% prompt cả run, gấp ~7× Pass2 chapter thường. Cứu lại: cache hit 94,6% nên uncached chỉ 28.678 cho cả cụm repair; thiệt hại thật là latency + completion/reasoning lặp, không phải uncached prompt. Chưa fix trong run này (đang đo, sửa repair loop giữa run làm hỏng phép đo + rủi ro transcript); ghi OPEN ưu tiên: cap/sửa điều kiện repair, hoặc repair bằng delta thay vì resend full history.
3. **Ảnh vs text trong Pass1:** 391 ảnh, 1.066 MP tổng, ~3,0 ảnh/req, 8,13 MP/req. Ước lượng bằng hệ số text-token đo từ Pass2 (0,399 token/char, request không ảnh): text ≈ 467k token (57,9% prompt Pass1), ảnh+overhead ≈ 340k (42,1%). Đây là ước lượng có nhãn, không phải số provider tách sẵn. System prompt Pass1 lặp mỗi turn: system_chars tổng 314.007/128 req ≈ 2.453 char/req — phần này cache được một phần nhưng vẫn nằm trong mọi prompt.
4. **Cache:** aggregate 59,0% bị kéo lên bởi Pass2 repair ch2 (94,6%); Pass1 chỉ 32,9% vì ảnh mới mỗi turn + epoch reset làm mất prefix. Uncached/req Pass1 4.132 là chi phí thật chính; Pass2 uncached/req 1.773 dù prompt/req 15.218. So Grand Duke: tổng prompt 1.589.159 vs GD 2.724.842 (225 req) và ước sạch sau fix ~1.223.520 — run này không có replay operator như GD ch1, nhưng có repair ch2; bỏ cụm repair ch2 (~380k prompt, ~95% cached) thì prompt ≈ 1,21M, khớp ước sau-fix. Kết luận: fix Pass1 đã ăn, nút thắt prompt còn lại là Pass2 history+repair, không phải ảnh.
5. Không cắt ảnh gốc/lossless Pass1, không thêm timeout dịch, không nén trước — đúng cấm của user; không có thay đổi nào như vậy trong run.

## 5. Decision 2 + eye-check

Google `gemini-decision-2`, 1 request/ảnh, 6 câu/ảnh, pacer 44k TPM, checkpoint `decision/scores.jsonl`. Flagged = p≥0,5.

| Ch | ảnh | token | fit_box | blur | missing | leftover | ant | clear |
|---|---:|---:|---|---|---|---|---|---|
| 1 | 97 | 157.641 | 8 (.124) | 2 (.072) | 3 (.055) | 4 (.065) | 7 (.137) | 8 (.157) |
| 2 | 108 | 175.671 | 5 (.112) | 1 (.051) | 4 (.055) | 3 (.050) | 12 (.146) | 11 (.152) |
| 3 | 104 | 168.901 | 7 (.111) | 3 (.068) | 2 (.037) | 2 (.038) | 7 (.121) | 9 (.138) |
| 4 | 96 | 155.936 | 4 (.087) | 4 (.090) | 2 (.039) | 8 (.092) | 9 (.165) | 11 (.166) |
| Tổng | 405 | 658.149 | 24/405 | 10 | 11 | 17 | 35 | 39/405 |

Eye-check contact-worst + full-res ch3 p5:
- ch1 p4 missing thật một phần: bubble SFX trống, chữ VI đè art. ch1 p73 fit gần false-positive (bubble bị cắt ở mép slice).
- ch2 p102 + p52 missing thật: bubble trắng/xanh trống hoàn toàn ở cuối slice.
- ch3 p5 nặng nhất, full-res xác nhận: double-bubble spiky, chữ bị viền gai cắt ở dòng cuối, lobe dưới trống, chữ nhỏ so với bubble.
- ch3 p91 leftover `DIE.` nhiều khả năng SFX/title giữ nguyên — false-positive.
- ch4 p60 missing thật: lobe trên của double-bubble trống. ch4 p8 leftover thật: `CANNOT FORGIVE!` EN còn nguyên dưới chữ VI trong hộp hệ thống, chồng chữ.
Lớp lỗi lặp lại: (a) multi-bubble lobe trống/mất thoại, (b) fit trong bubble spiky/đặc biệt, (c) leftover trong UI/system box. Ant/overlap flagged cao nhất (35/405).

## 6. Lỗi + fix + commit

- Không có commit code trong run này (không sửa app giữa phép đo; remote feat-project tiến +1 do bên ngoài). Lỗi vận hành đã xử lý: quota file-count khi pip (xóa pip cache, venv slim), restart 3 lần (watchdog resume), finish gate ch3 (trace code, để tự xong hữu hạn).
- Kimi temperature 400 đầu process vẫn còn (OPEN cũ từ Grand Duke, chưa fix).

## 7. OPEN

1. **Pass2 repair loop resend full history** (ch2: 15 req × ~25k prompt): trace điều kiện repair, cap số lần / delta-only repair, test + đo lại. Đây là nút prompt lớn nhất còn lại.
2. **Finish gate re-render tuần tự toàn chapter khi render stage skip** (ch3: render 18,8s → finish 4.595s, không progress): vì sao toàn bộ page stale ở ch3 mà ch1/2/4 không; parallelize hoặc tránh stale signature; thêm done/total cho finish.
3. Detect 7,16s/slice ch2 dù w2/intra1/serialize0 (GD 3,15–3,59): trace theo chiều cao slice/contention, bench lại trên slice truyện này.
4. Kimi temperature: app gửi 1 cho kimi-k3.x thay vì để proxy rescue 400 mỗi process.
5. Render quality: multi-bubble lobe trống, spiky bubble fit, leftover UI box — chưa deployable.
6. Venv slim thiếu paddle OCR; quota file-count vẫn sát trần (df trống nhưng inode quota) — 26 worktree mồ côi git metadata chưa xử lý, không xóa khi chưa có lệnh.
7. Cost thật unknown cả hai provider; balance TokenRouter/River không verify được bằng API trong run (chỉ biết 429 rate-limit ở Kimi sau ~11 request ok).

## Artifact

Thư mục `~/workspace/project-academy-veteran-20261230/`: REPORT.md (file này), state.json, PROGRESS.log, ledger-external.jsonl + ledger-analysis.json + analyze_ledger.py, job-ch1..4.json, decision/ (scores.jsonl + summary-ch1..4.json), memory_chapter*.md, run/decision/server/watchdog logs, contact-worst.jpg, contact-sample.jpg, source/ (manifest+verify+118 webp), runner run_chapter.py/server_runner.py/decision6.py/watchdog.py (resume: `~/workspace/manga-main/.venv/bin/python ~/workspace/project-academy-veteran-20261230/watchdog.py resume`), inventory-before.txt, pip logs.
