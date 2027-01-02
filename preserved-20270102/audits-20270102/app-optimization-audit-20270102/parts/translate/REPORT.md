# Audit TRANSLATE Pass1/Pass2 + token/cache — 2027-01-02

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi: chỉ phân tích ledger/manifest/log sẵn có, không gọi API mới, không sửa code, không chạy chapter.
Repo `~/workspace/manga-main`, nhánh `feat-project`, HEAD `a14df763`, cây sạch (verify cuối bài).
Dữ liệu: `ledger-external.jsonl` per-request (phase=end) cắt theo `ledger-offset-ch*.txt` của
Pick Me Up ch1–26 (`~/workspace/project-pick-me-up-20270101/`) + Monster ch14–18
(`~/workspace/project-monster-streamer-star-20261231/`), đối chiếu job JSON + manifest cuối + server log.
Số kèm nhãn **ĐO THẬT** (từ ledger/job/manifest) hoặc **ƯỚC TÍNH** (kèm giả định).
`results.json` cùng thư mục chứa số máy đọc được.

Giải mã stage của ledger ngoài (classifier ở `server_runner.py:93-103`, khớp chữ ký payload):
`vision_other` = **Pass1 rescue** (system 494 chars đúng nguyên văn prompt rescue `pass1_read.py:697-701`, 1 ảnh strip);
`text_other` = **project memory_chapter summary** (temperature 0.3 duy nhất, `memory_chapter.py:457`).
Pass2 leak-repair/empty-retry nhận diện bằng `messages=4` (gửi lại nguyên messages + 1 user, `pass2_translate.py:524-527,545-554`).

## 1. Bức tranh tổng (ĐO THẬT)

| | Pick Me Up ch1–26 | Monster ch14–18 | /chapter Pick | /chapter Monster |
|---|---|---|---|---|
| Request | 950 | 206 | 36,5 | 41,2 |
| Prompt token | 5.079.025 | 965.165 | 195.347 | 193.033 |
| Completion | 240.737 | 37.599 | 9.259 | 7.520 |
| Cached | 628.224 (12,4%) | 14.400 (1,5%) | — | — |
| Latency API cộng dồn | 4.199,9s | 824,1s | 161,5s | 164,8s |
| Translate stage (job) | 5.110,5s | 1.175,5s | 196,6s | 235,1s |
| Script lines / translated | 3.507 / 3.444 | 651 / 650 | 135 / 132 | 130 / 130 |
| Pass1 items / missing sau rescue | 5.348 / 0 | 1.348 / 0 | — | — |
| Pass2 missing sau rescue | 63 (1,8%) | 1 | 2,4 | 0,2 |
| Lỗi API / reasoning token | 0 / 0 | 0 / 0 | — | — |

Latency API cộng dồn nhỏ hơn translate stage ~35s/chapter (Pick) tới ~70s/chapter (Monster):
phần chênh là việc local trong stage — vẽ tile + encode PNG, checkpoint save sau mỗi turn/chunk,
OCR promotion đồng bộ. Không có timing log tách nhỏ hơn, đây là khoảng trống đo.

### Theo thành phần (ĐO THẬT)

Pick Me Up ch1–26 (Monster ch14–18 trong ngoặc khi khác đáng kể):

| Thành phần | Req | Prompt | % prompt | Cached | Completion | Latency |
|---|---|---|---|---|---|---|
| Pass1 đọc ảnh | 562 | 3.840.764 | 75,6% (Monster 88,9%) | 8.576 (0,2%; Monster 0) | 138.402 | 3.180,1s |
| Pass2 dịch chính+rescue (msg2/3) | 221 | 734.801 | 14,5% | 241.664 | 92.085 | 794,8s |
| — trong đó main chunk (suy luận*) | 149 | 473.652 | 9,3% | 94.080 | 83.794 | 669,8s |
| — trong đó rescue 2 vòng (suy luận*) | 72 | 261.149 | 5,1% | 147.584 | 8.291 | 125,0s |
| Pass2 leak-repair/empty-retry (msg4) | 107 | 398.786 | 7,9% (Monster: 4 req) | 377.984 (94,8%) | 5.851 | 126,7s |
| Genre classify | 26 | 42.102 | 0,8% | 0 | 325 | 27,8s |
| Memory summary (text_other) | 27 | 59.941 | 1,2% | 0 | 3.901 | 61,1s |
| Pass1 rescue (vision_other) | 7 | 2.631 | 0,05% | 0 | 173 | 9,5s |

\* Main vs rescue không có nhãn trong ledger; suy luận theo thứ tự gọi trong chapter so với
`ceil(script_lines/30)` chunk chính kỳ vọng (131 chunk/26 chapter + chunk của 4 lượt chạy lại bị discard = 149).
Rescue `last_user_chars` median 323 (≈3–4 dòng) so với main 2.800 — khớp chunk 12/4 dòng của
`reader_first.py:895`. Monster: rescue suy luận 6 req/13.511 prompt/8,9s — rẻ hơn hẳn.

## 2. Lãng phí lớn nhất, xếp theo độ chắc chắn

### 2.1. Lượt chạy lại bị discard nguyên chapter — 624.612 prompt token (ĐO THẬT)

Pick ch12/15/21/24 mỗi chapter có 2 lượt Pass1→Pass2 trong ledger; lượt đầu bị bỏ khi resume
(checkpoint translate discard). Lượt discard: **119 request, 624.612 prompt (12,3% tổng Pick),
510s latency**, tức trung bình 24.024 prompt + 19,6s latency cho mỗi chapter trong 26 chapter.
Job JSON chỉ ghi lượt cuối (tổng job request 782 + 26 memory = 808, ledger thật 950; chênh 142).
Monster ch14–18 không có lượt discard nào (ledger khớp job + memory).
Đây là khoản tiết kiệm chắc chắn nhất: không đổi chất lượng, chỉ cần checkpoint sống qua restart
(`reader_first_checkpoint.py`, `session_cache.py:350-390` checkpoint_discard_reason) hoặc ít nhất
giữ Pass1 rows khi fingerprint lệch do setting/genre tự suy ra. Server log còn 1 dòng discard mẫu
(Pick ch2, 257 rows) nhưng log bị cắt sau 23:46 01/01 nên không đếm đủ — cần counter discard vào report.

### 2.2. Pass1: ảnh nguyên pixel PNG, 3 lát/request, chạy tuần tự (ĐO THẬT + ƯỚC TÍNH)

- 562 request, 1.640 ảnh (529 req × 3 ảnh), mỗi ảnh median 800×2430, 1,94 MP, 1,14 MB PNG;
  tổng upload **2,14 GB** ảnh (base64 trên dây ~2,85 GB) cho 26 chapter.
  Code cố ý không co: `_encode_png_b64` lossless nguyên pixel (`pass1_read.py:180-190`),
  đóng gói 3 lát/turn, trần 9 MP/turn (`pass1_read.py:17-20`), median thực tế 5,69 MP/req.
- Fit tuyến tính prompt ≈ **971 token/MP + 311 token/1k text chars** (Monster 981/287 — khớp):
  ảnh chiếm ~3,17M/3,84M prompt Pass1 (**~82%**), text (system 2.839 chars cố định mọi request +
  history + tail) ~18%. Prompt/req median 6.774, latency 5,66s/req, tuần tự từng turn
  (session mode không có ThreadPool; sheet mode cũ song song 3 worker ở `reader_first.py:448-455`).
- **ƯỚC TÍNH co ảnh**: hạ tuyến tính 0,85 (800→680px ngang) giảm diện tích 27,8% → tiết kiệm
  ~33,8k prompt/chapter (17% tổng); 0,75 (600px) giảm 43,8% → ~53,3k/chapter (27% tổng).
  Giả định provider tính token theo pixel như fit; **chất lượng chưa đo** — chữ UI nhỏ là rủi ro chính,
  phải A/B recall Pass1 (hiện 5.348/5.348 box đọc được, missing 0) trước khi bật.
  Đổi PNG→WebP/JPEG giữ nguyên kích thước: prompt token không đổi, chỉ giảm byte upload/CPU encode.
- **ƯỚC TÍNH đóng gói 4 lát/turn**: request giảm ~25%, tiết kiệm system+history lặp lại
  ~6,1k prompt/chapter; median 4 lát ≈7,6 MP vẫn dưới trần 9 MP. Rủi ro recall/attribution khi
  nhiều lát một turn — chưa đo.
- **Thời gian**: Pass1 latency 122s/chapter tuần tự là cục lớn nhất của translate stage.
  Song song hoá turn (giữ cast registry seed thay cho transcript tuần tự) **ước tính** cắt 40–60%
  latency Pass1 (~50–70s/chapter) nếu provider chịu concurrency; token không đổi.
  Đây là đòn bẩy phút/chapter lớn nhất, nhưng đụng thiết kế session — cần quyết định riêng.
- Ảnh gửi trùng: 39/1.640 ảnh trùng đúng (w,h,bytes) trong cùng chapter — phần lớn từ lượt discard
  ở 2.1, không phải gửi trùng trong một lượt chạy sạch. Monster 0 trùng.
- 186/1.411 lát Pick (13,2%) và 146/542 lát Monster (26,9%) cuối cùng không có dòng dịch nào
  (toàn sfx/skip/title/fragment; manifest kinds: Pick sfx 1.276 + skip 176 + title 66 + fragment 149
  trên 5.413 box). Nhưng trước Pass1 chưa biết kind, nên không cắt mù được; chỉ cắt được nếu
  detector/OCR tiền phân loại credit/SFX-only đủ tin cậy — hiện chưa có số đo độ tin cậy đó.
  Lát 0 box thì đã không gửi (`reader_first.py:244-248` pages_map chỉ chứa trang có item).

### 2.3. Pass2: history + system gửi lại gấp ~5,8 lần script (ĐO THẬT)

Pick Pass2 tổng text 3.057.980 chars = system 909.743 + history packet 1.696.477 + tail/script 451.760.
Tức overhead (system+history) gấp **5,8×** nội dung dịch thật. Cache cứu một phần:
Pass2 cached 54,7% (main+rescue msg2/3 chỉ 35,7%; leak-repair 94,8%).
Monster Pass2 cached chỉ 16,1% và cache_mode lật giữa `cached`/`no_cache` theo chapter (2/5 vs 3/5)
vì monitor khoá `cached` vĩnh viễn sau 1 hit (`session_cache.py:319-346`: `hits==0` mới được
chuyển no_cache) và **probe lại từ đầu mỗi chapter** — mode không persist theo provider+model+stage.
Pass1 cũng probe lại: history median turn2/3/4 = 631/1.271/1.889 chars rồi tụt ~760 sau khi
monitor chốt no_cache ở turn ~5; phần history thừa lúc probe **ước tính** ~775 token/chapter.
- **ƯỚC TÍNH**: persist cache-mode theo (provider, model, stage) + cắt history Pass2 xuống
  last-chunk + locked context khi hit-rate thấp: history chars giảm ~70% → ~14,2k prompt/chapter
  gross (phần uncached tiết kiệm thật nhỏ hơn, chưa tách được vì cached token giá rẻ hơn tuỳ lane).
- **ƯỚC TÍNH**: chunk 30→60 dòng (`pass2_translate.py:10`) giảm nửa số lần gửi system+history:
  tiết kiệm ~5,4–7,3k prompt/chapter trên main chunk; rủi ro truncation/leak tăng — leak hiện đã cao (2.4).

### 2.4. Leak-repair: 107 request cho Pick, 4 cho Monster (ĐO THẬT)

Mỗi chunk có dòng leak/truncation là 1 request repair gửi lại **toàn bộ messages**
(system+history+script, median prompt 3.912) chỉ để sửa vài id (`pass2_translate.py:537-575`),
completion median 44 token. Tổng 398.786 prompt nhưng 94,8% cached nên uncached chỉ 20.802 —
tốn chủ yếu là **107 round-trip + 126,7s latency (4,9s/chapter)** và độ phức tạp, không phải token billed.
Bất thường cần đào: Pick 107 repair/221 chunk-call so với Monster 4/31 — cùng model/lane.
Nghi phạm: script Pick nhiều UI/system line (618 ui/5.413 box) dễ dính predicate truncation
`len(out) < 0.45*len(src)` cho src ≥12 từ (`pass2_helpers.py:196-208`) hoặc leak-check ASCII;
genre menu hunter-gate vs sports-game cũng khác. Chưa có counter id/repair trong report để kết luận —
log mẫu ch1–3 cho thấy repair 1–6 id/lần và repair hỏng thì id bị drop xuống rescue.
- **ƯỚC TÍNH**: gom leak-repair cuối chapter 1 call (hoặc đẩy thẳng vào rescue vòng 1 đã có sẵn)
  → 107→~26 call, tiết kiệm ~3,7s latency/chapter + bỏ 81 round-trip; payload repair slim
  (chỉ system rút gọn + dòng hỏng) cắt ~3,1k prompt gross/call.
- Rescue 2 vòng (12 rồi 4, `reader_first.py:895-925`) tốn 72 call/261k prompt/125s mà cuối cùng
  vẫn missing 63 dòng (1,8%). Mỗi rescue call vẫn mang history packet median 6.953 chars —
  payload rescue nên slim như repair. Hiệu quả riêng vòng 2 **không đo được** vì không có counter
  theo vòng; cần instrument trước khi cắt vòng nào.

### 2.5. Genre classify mỗi chapter + series memory không bao giờ học (ĐO THẬT)

Genre: 26 req, 42.102 prompt, 27,8s — trực tiếp chỉ 1.619 prompt + 1,07s/chapter (0,8%).
Nhưng gốc rễ đắt hơn: `series_memory_deferred` ở **31/31 chapter** (cả hai bộ) vì gate ở
`job_finish.py:144-159` chặn học khi còn bất kỳ blocker nào — mà chapter nào cũng
completed_with_blockers. Hệ quả dây chuyền: genre/setting/glossary/address không settle vào series
→ genre phân loại lại mỗi chapter (kết quả lật hunter-gate 20 lần / generic-webtoon 5 / sports-game 1
trong log Pick), `generic-webtoon` bị vứt ở `chapter_flow.py:350-351` nên càng phải phân loại lại,
Pass2 system prompt đổi theo genre (2.632/2.801/2.809 chars) phá prefix cache xuyên chapter và
đổi semantic-cache key. Sample classify gửi tới 70 dòng (`pass2_translate.py:223-232`) cho 1 nhãn.
- **ƯỚC TÍNH**: học riêng genre/setting (rủi ro thấp) bất chấp blocker + persist cả generic:
  tiết kiệm trực tiếp 1,6k prompt/chapter, gián tiếp ổn định system prompt/register/semantic key.
  Nếu giữ classify: sample 15 dòng đầu + title/notes đủ cho nhãn, prompt/call giảm ~60%.

### 2.6. Memory summary trả tiền mỗi chapter, hai hệ memory chồng nhau (ĐO THẬT)

text_other: 27 req (26 chapter + 1 lượt trùng), 59.941 prompt, 61,1s; prompt/call median ~2.304,
sample thoại cap 12.000 chars (`memory_chapter.py:423`), output ≤180 từ. Summary này vào
`story_notes_context` (cap 1.500 chars, `memory_chapter.py:148`) rồi nằm trong stable context
gửi kèm mọi Pass2 chunk. Trong khi series_memory (glossary/address/genre) không học được gì (2.5)
và cast_bible vẫn ghi vào manifest mỗi chapter. Chưa có A/B nào chứng minh summary cải thiện dịch.
- **ƯỚC TÍNH**: bỏ/shrink summary (extract fallback sẵn có, hoặc tóm tắt mỗi 3–5 chapter,
  sample đầu+cuối chapter) tiết kiệm ~1,5–2,2k prompt + ~2,3s/chapter.

### 2.7. Semantic cache: 0 hit đo được, key quá chặt (ĐO THẬT là không có counter)

Không có counter hit/miss ở bất kỳ đâu (report/log/ledger). Suy luận gián tiếp: số main chunk-call
khớp đúng kỳ vọng `ceil(script/30)` ở chapter không discard → **không có range nào được skip trọn**
nhờ semantic cache trong 31 chapter; hit từng dòng lẻ (chunk vẫn gọi với ít dòng hơn) không tách được.
Key gồm context_digest của stable context — trong đó story_notes chứa memory summary **đổi mỗi chapter**
— cộng spk/to/max_chars/model/genre-menu hash (`translation_cache.py:44-86`, `pass2_translate.py:127-146`):
hit xuyên chapter gần như không thể, chỉ còn giá trị khi rerun đúng chapter đó.
- Đề xuất: thêm counter hit/miss vào report trước; nới key cho dòng UI/system ngắn lặp lại
  (source+kind+genre+glossary liên quan, bỏ story_notes/spk/to/max_chars) mới có cơ hội hit thật.
  Tiết kiệm **chưa ước tính được** vì chưa đo tỉ lệ dòng lặp xuyên chapter.

### 2.8. Phần rẻ/0 token — giữ nguyên, chỉ thiếu counter (ĐO THẬT)

- **Pass1 rescue**: 7 call/26 chapter, 2.631 prompt tổng, mua được missing=0 cuối Pass1 cả hai bộ.
  Rẻ, giữ.
- **Glossary enforce diacritics** (`pass2_helpers.py:125-168`, gọi `reader_first.py:945`): 0 token,
  deterministic. Số dòng bị sửa không được đếm (chỉ re-store cache) — thêm counter để biết nó cứu bao nhiêu.
- **Background OCR + OCR promotion** (`reader_first.py:266-292,540-574`; `pass1_policy.py:100-132`;
  callback `chapter_flow.py:414-430`): 0 token API, nhưng promoted count bị vứt ở caller,
  và trường `ocr` chỉ append vào script line khi khác src (`reader_first_checkpoint.py:205-208`)
  nên mức phình Pass2 script do OCR **không đo được** từ ledger. OCR pool 1 worker chạy suốt Pass1 —
  chi phí CPU tranh với detect/clean chưa đo. Giữ, thêm counter promoted + số dòng có ocr field.
- **System prompt đóng băng trong chapter**: Pass1 system đúng 2.839 chars ở 721/721 request cả hai bộ;
  Pass2 frozen_system cố định trong chapter (`pass2_translate.py:383-395`). Không phình.
  History bị chặn: Pass1 no-cache giữ 1 turn, Pass2 epoch 8 chunk/compact 64k chars nhưng chapter
  ~5 chunk nên chưa từng compact (compactions=0 gần hết; Pick 3 chapter có 1 lần).
- Reasoning token = 0, lỗi API = 0, completion Pass1 246 token/req (~26/box gồm kind/spk/to) —
  không có mỡ ở đây. Bỏ trường `to` **ước tính** chỉ ~0,6–1k completion/chapter, không đáng rủi ro xưng hô.

## 3. Vì sao cache Pass1 ~0% (ĐO THẬT + suy luận từ payload)

System prompt byte-identical, transcript append-only, ảnh nằm cuối message
(`pass1_read.py:433-472`) — thứ tự đã tối ưu cho prefix cache. Nhưng SovInfra trả
`created_cache_tokens` 3.813.760 mà hit chỉ 1/562 call Pass1, trong khi text-only Pass2 hit 208/328.
Kết luận: lane này không hit prefix cache khi request có ảnh (hoặc hash cả request) — không sửa được
bằng prompt ordering. Hệ quả thực dụng: đừng trả history dài cho Pass1 trên lane vision-no-cache;
monitor đã tự cắt xuống 1 turn nhưng probe lại mỗi chapter (2.3). Persist mode là đủ.
Ngược lại Pass2 text cache thật (54,7% Pick) — giữ append-only history cho Pass2 nhưng tỉa theo hit-rate.

## 4. Bảng đề xuất gọt, xếp ưu tiên

| # | Đề xuất | Tiết kiệm/chapter | Loại | Rủi ro |
|---|---|---|---|---|
| 1 | Checkpoint sống qua restart, hết discard lượt chạy | 24,0k prompt + 19,6s (Pick, đo thật) | ĐO THẬT | Thấp |
| 2 | A/B co ảnh Pass1 0,85 / 0,75 tuyến tính | 33,8k / 53,3k prompt | ƯỚC TÍNH | Recall chữ nhỏ — phải đo |
| 3 | Song song hoá Pass1 turn | 50–70s latency | ƯỚC TÍNH | Cast continuity, concurrency lane |
| 4 | 4 lát/turn Pass1 | ~6,1k prompt | ƯỚC TÍNH | Attribution khi nhiều lát |
| 5 | Tỉa history Pass2 theo hit-rate + persist cache-mode | ~14,2k prompt gross + bỏ probe | ƯỚC TÍNH | Xưng hô/glossary continuity |
| 6 | Gom leak-repair cuối chapter / slim payload repair+rescue | ~3,7s + 81 round-trip/26ch | ƯỚC TÍNH | Thấp |
| 7 | Học genre/setting bất chấp blocker, persist generic | 1,6k prompt + ổn định prompt/key | ĐO THẬT (trực tiếp) | Thấp |
| 8 | Shrink/bỏ memory summary mỗi chapter | 1,5–2,2k prompt + 2,3s | ƯỚC TÍNH | Chưa có A/B giá trị summary |
| 9 | Counter: semantic hit/miss, rescue theo vòng, leak id, OCR promoted, glossary-enforce changed, checkpoint discard | — (điều kiện để gọt tiếp) | — | Không |
| 10 | Nới semantic-cache key cho dòng UI lặp | Chưa ước tính được | — | Dịch stale context |

Không đề xuất cắt: Pass1 rescue, glossary enforce, OCR promotion (0/rẻ token, mua chất lượng thật),
system prompt Pass1/Pass2 (đã đóng băng, không phình), SFX/credit preserve (luật user, không tính là lỗi).

## 5. Giới hạn đo

- Server log bị cắt (Pick log dừng 23:46 01/01, chỉ phủ ch1–3; Monster log dừng trước ch14) nên
  leak/partial/discard đếm từ log không đủ — các số trên dựa ledger signature + job report.
- Main/rescue Pass2 và hit semantic-cache là suy luận/không counter, đã ghi rõ chỗ nào.
- Latency là cộng dồn per-request; translate stage dài hơn do việc local chưa tách timing.
- Cost USD unknown (lane free) nên mọi tiết kiệm tính bằng token/giây, không quy tiền.

Verify: `git -C ~/workspace/manga-main status --porcelain` rỗng, HEAD `a14df763`, nhánh `feat-project`.
