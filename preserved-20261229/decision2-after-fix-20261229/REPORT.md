# Decision 2 sau fix 7c1fadac2 — chấm ảnh render thật, 6 câu đơn giản

Ngày chạy: 2026-12-29 (Asia/Saigon). Model: `gemini-decision-2` qua custom.gemini
(generativelanguage.googleapis.com/v1beta/decisions). Không sửa code, không commit.
Code render: checkout `~/workspace/fix-bugs-wt` tại `7c1fadac2` (verify HEAD trước khi chạy,
`git status` sạch sau khi chạy).

## Kết luận ngắn

- 160 ảnh độc lập (51 manga + 109 webtoon), mỗi ảnh 1 call Decision 2 chứa cả 6 câu noul
  đơn giản theo yêu cầu user. 160 call, 261.254 input token, 0 lỗi 429/400, 0 câu thiếu p.
- Theo ngưỡng p≥0.5: overflow/clip 19/160 (11,9%), nhòe/khó đọc 1/160 (0,6%),
  mất thoại/bubble trống 8/160 (5,0%), chữ gốc sót 6/160 (3,8%),
  chữ ant/chồng chữ 9/160 (5,6%), lỗi rõ ở mức đọc thường 46/160 (28,8%).
  56/160 ảnh (35,0%) có ít nhất 1 câu p≥0.5.
- Eye-check full-res 12 ảnh p cao nhất: 9 lỗi thật rõ, 2 mild, 1 false-positive.
  Lỗi thật còn sống sau fix, chủ yếu: bubble trống/mất thoại, chữ gốc sót nguyên bubble,
  text đặt ngoài/trên bubble, glyph gốc sót ở mép. Đây không phải gate pixel — là mắt
  Decision 2 + mắt người đối chiếu trên ảnh render thật.
- Câu `visible_defect` (6) bắn cao hơn hẳn các câu cụ thể, nhất là webtoon
  (40/109 = 36,7% so với manga 6/51 = 11,8%), và có false-positive rõ
  (genius3 p25 p=0,937 mà ảnh sạch). Đọc số câu 6 như tín hiệu sàng lọc, không phải tỉ lệ lỗi thật.

## Phạm vi và cách chọn ảnh (không cherry-pick)

- Nguồn: clean + text_objects có sẵn, re-render bằng wiring của
  `~/workspace/p9-render-gate-20261228/measure_gate100.py` (profile kwargs theo comic_format,
  size_bands, stitch core, protected preserve regions, source boxes; styles rỗng nên font
  mặc định — caveat kế thừa từ measure_gate100, snapshot-font resolution bị bỏ qua).
- Universe: 12 chapter — manga 4 chapter (62826b2f, 7e9a22e3, 8c74c0cd, d04b98ab;
  200 trang) + webtoon genius1–4, murim1–4 (493 lát). Ứng viên = trang/lát có clean image
  và ≥1 object đã dịch: 693 (manga 200, webtoon 493).
- Sample deterministic 160: mỗi chapter base 8 + 64 còn lại chia tỉ lệ theo số ứng viên
  (largest remainder), trong chapter lấy stride `cand[int(i*len/alloc)]`.
  Phân bổ: manga-62826b2f 15/75, manga-7e9a22e3 13/48, manga-8c74c0cd 9/9 (toàn bộ ứng viên),
  manga-d04b98ab 14/68, genius1 13/56, genius2 14/68, genius3 14/62, genius4 13/54,
  murim1 15/77, murim2 15/76, murim3 13/52, murim4 12/48.
  Danh sách pick đầy đủ trong `sample.json`; ảnh JPEG q85 trong `renders/` (160 file, 51MB).
- 6 câu noul (p_yes = có lỗi), wording nguyên văn trong `score_after_fix.py`:
  1. `overflow` — text tràn bubble/box, chạm/cắt qua viền, bị clip?
  2. `blurry_unreadable` — text nhòe/smear/khó đọc?
  3. `missing_blank` — bubble trống hoặc mất thoại nơi rõ ràng phải có chữ?
  4. `leftover_orig` — còn chữ gốc EN/JP/KO/ZH lẽ ra phải thay (SFX thuộc artwork không tính)?
  5. `ant_or_overlap` — chữ quá nhỏ (ant) hoặc chồng chữ/ký tự khác?
  6. `visible_defect` — có lỗi rõ mà người đọc thường thấy ở mức đọc thường, không cần zoom?
- Pacer TPM 44.000 như script cũ, checkpoint `scores.jsonl` resume-safe
  (960 dòng = 160 ảnh × 6 câu). Quy tắc 429: chờ 65s retry 1 lần, 429 lặp thì dừng ngay —
  thực tế không gặp 429 nào.

## Bảng p≥0.5 theo câu × format

| Câu | Manga (n=51) | Webtoon (n=109) | Tất cả (n=160) | p max | p mean |
|---|---|---|---|---|---|
| overflow | 6 (11,8%) | 13 (11,9%) | 19 (11,9%) | 0,934 | 0,170 |
| blurry_unreadable | 0 (0%) | 1 (0,9%) | 1 (0,6%) | 0,500 | 0,045 |
| missing_blank | 2 (3,9%) | 6 (5,5%) | 8 (5,0%) | 0,990 | 0,072 |
| leftover_orig | 3 (5,9%) | 3 (2,8%) | 6 (3,8%) | 0,985 | 0,066 |
| ant_or_overlap | 3 (5,9%) | 6 (5,5%) | 9 (5,6%) | 0,907 | 0,117 |
| visible_defect | 6 (11,8%) | 40 (36,7%) | 46 (28,8%) | 0,974 | 0,331 |

Ảnh có ≥1 câu p≥0.5: 56/160 (35,0%). Ảnh có ≥1 câu p≥0.3: 73/160 (45,6%).

## Bảng p≥0.5 theo chapter (số ảnh)

| Chapter | n | overflow | blurry | missing | leftover | ant/overlap | visible |
|---|---|---|---|---|---|---|---|
| manga-62826b2f | 15 | 1 | 0 | 0 | 1 | 0 | 1 |
| manga-7e9a22e3 | 13 | 2 | 0 | 0 | 1 | 2 | 1 |
| manga-8c74c0cd | 9 | 0 | 0 | 2 | 0 | 0 | 2 |
| manga-d04b98ab | 14 | 3 | 0 | 0 | 1 | 1 | 2 |
| genius1 | 13 | 2 | 1 | 2 | 1 | 2 | 5 |
| genius2 | 14 | 2 | 0 | 2 | 0 | 0 | 8 |
| genius3 | 14 | 1 | 0 | 0 | 1 | 1 | 6 |
| genius4 | 13 | 3 | 0 | 0 | 0 | 0 | 2 |
| murim1 | 15 | 1 | 0 | 1 | 0 | 2 | 5 |
| murim2 | 15 | 1 | 0 | 1 | 0 | 0 | 7 |
| murim3 | 13 | 3 | 0 | 0 | 1 | 1 | 4 |
| murim4 | 12 | 0 | 0 | 0 | 0 | 0 | 3 |

## Eye-check (full-res, 12 ảnh p cao nhất + 3 ảnh p thấp)

Contact sheet 12 ảnh nặng nhất: `contact-worst12.jpg` (nhãn p từng câu; bản full-res trong `renders/`).

| Ảnh | p nổi bật | Verdict mắt người |
|---|---|---|
| genius1 p5 | missing 0,990, visible 0,951, overflow 0,882 | **Lỗi thật nặng**: 2 bubble trên còn nguyên tiếng Trung chưa dịch, 2 bubble trống hoàn toàn. Lưu ý leftover_orig chỉ p=0,097 — Decision 2 sót câu chữ gốc ở ảnh này (false-negative). |
| murim1 p101 | missing 0,989, visible 0,974, overflow 0,924, ant/overlap 0,780 | **Lỗi thật nặng**: câu thoại đặt trên/ngoài bubble, bubble trống ở dưới, cung viền bubble cắt qua chữ. |
| manga-7e9a22e3 p5 | leftover 0,985, visible 0,952, ant/overlap 0,907 | **Lỗi thật**: góc dưới phải còn tiếng Anh bị che một phần ("…IS MMERED THIN, OLDED, AND MMERED IGAIN…") chồng với chữ Việt; chữ "Được rồi!!" ant ở panel trên trái. |
| genius2 p27 | missing 0,980, visible 0,967 | **Lỗi thật**: box đôi, lobe lớn trống hoàn toàn, chữ chỉ nằm ở lobe nhỏ. |
| manga-8c74c0cd p4 | missing 0,980, visible 0,943 | **Mild / overcall**: chữ vừa, đọc rõ; chỉ có lobe phải của burst bubble ở panel giữa trống (có thể là mất thoại, có thể là khoảng lặng gốc). p=0,98 là quá tay. |
| genius3 p38 | leftover 0,979, overflow 0,934, visible 0,932, ant/overlap 0,879 | **Lỗi thật nặng**: bubble trên chữ bị cắt ở mép lát ("QUAN TRỌNG GÌ" cụt), còn "Why should I?" tiếng Anh bị xóa dở + bản Việt ant "Sao ta phải giúp?" trùng lặp. |
| genius2 p11 | missing 0,974, visible 0,881 | **Lỗi thật**: bubble gai lớn ở dưới trống hoàn toàn. |
| manga-62826b2f p72 | leftover 0,971, visible 0,894 | **Lỗi thật**: bubble "M- MY… TREASURE…" còn nguyên tiếng Anh chưa dịch. |
| murim3 p29 | visible 0,953, leftover 0,858, ant/overlap 0,787, overflow 0,774 | **Lỗi thật**: mảnh glyph Anh sót mép phải ("] ILLS E"), khối chữ Việt lệch trái. |
| genius1 p27 | visible 0,940, missing 0,919, blurry 0,500 | **Lỗi thật**: bubble đen chứa glyph garble/sót ("??!! ōō"), viền bubble dưới bị ăn mất một đoạn. |
| genius3 p25 | visible 0,937 (các câu khác ≤0,041) | **False-positive**: ảnh sạch, chữ vừa bubble, chỉ có SFX Hàn thuộc artwork. (Chữ "tôi tôi" trùng là lỗi nội dung dịch, không phải render.) |
| genius2 p38 | overflow 0,933, visible 0,683 | **Mild**: "Thiếu gia," chạm viền trái bubble, chữ lệch cao trong bubble, viền có vết nick nhỏ. Có chạm viền thật nhưng p=0,93 phóng đại mức độ. |

Ảnh p thấp (genius1 p18, genius4 p18, manga-7e9a22e3 p28; max p ≤0,052): cả 3 sạch thật,
chữ vừa, không sót chữ gốc — true-negative. (genius4 p18 bubble dưới bị cắt bởi mép lát
nhưng chữ đọc trọn, là biên lát cắt chứ không phải clip chữ.)

Tổng eye-check top-12: 9 lỗi thật rõ, 2 mild/overcall, 1 false-positive.
Các câu cụ thể (overflow/missing/leftover/ant) khớp mắt người tốt ở vùng p cao;
câu visible_defect là câu nhiễu nhất. Có ít nhất 1 false-negative đáng kể
(genius1 p5 leftover p=0,097 dù 2 bubble tiếng Trung nguyên vẹn).

## So baseline (chỉ phần tương đương, caveat lớn)

Hai baseline có sẵn đều dùng câu hỏi khác, ảnh khác, và tier-2 chỉ hỏi khi tier-1 defect
p≥0.5 (điều kiện hóa — tỉ lệ tier-2 không so trực tiếp được với tỉ lệ không điều kiện ở đây).
Số dưới đây ghi cả dạng "trên tổng số ảnh tier-1" (cận dưới, coi ảnh không được hỏi là âm tính)
để đặt cạnh, **không kết luận tăng/giảm** từ các số này.

**Manga — audit cũ** `decision2-manga-audit-20261228/scores.jsonl` (render cũ 23–24/12,
240 ảnh gồm 7 ảnh mieruko; tier-1 defect 98/240 = 40,8%; tier-2 n=98):
overflow 10 (4,2% trên 240), missing 10 (4,2%), leftover_orig 9 (3,8%),
unreadable 30 (12,5%), ant_text 47 (19,6%), overlap 13 (5,4%), severity_visible 45 (18,8%).
Lần này manga n=51 (re-render code mới, sample stride): overflow 11,8%, blurry 0%,
missing 3,9%, leftover 5,9%, ant/overlap gộp 5,9%, visible 11,8%.

**Webtoon genius — project-final-test** `project-final-test-20261227/decision/scores.jsonl`
(268 lát genius1–4; tier-1 defect 64/268 = 23,9%; tier-2 n=64):
overflow 24 (9,0% trên 268), missing 17 (6,3%), leftover_orig 34 (12,7%),
unreadable 26 (9,7%), severity_visible 43 (16,0%).
Lần này webtoon n=109 (genius+murim, re-render code mới): overflow 11,9%, blurry 0,9%,
missing 5,5%, leftover 2,8%, ant/overlap 5,5%, visible 36,7%.

Caveat không bỏ được: (1) wording câu hỏi khác (lần này đơn giản theo yêu cầu user,
ant+overlap gộp một câu, visible hỏi không điều kiện); (2) ảnh khác (sample 160 stride
vs toàn bộ chapter; re-render từ clean+text_objects cũ bằng code 7c1fadac2 vs render
output cũ); (3) tier-2 baseline bị điều kiện hóa bởi tier-1; (4) re-render dùng font
mặc định (styles rỗng). Muốn delta thật phải chấm lại cùng bộ ảnh + cùng câu hỏi
trên code trước/sau fix.

## Obstacles / OPEN

1. **Quota đĩa**: workspace chạm trần quota (Errno 122) ngay khi tạo thư mục — df còn ~41G
   nhưng quota file-count/dung lượng người dùng đã sát. Đã giải phóng chỉ cache tái tạo được:
   toàn bộ `__pycache__` trong workspace (3.777 file, ~66MB) và `~/.cache/pip` (~261MB).
   Không xóa dữ liệu project nào. Quota vẫn sát: render 160 ảnh (51MB) đã 2 lần chạm trần
   giữa chừng (1 file JPEG cụt genius4-p10 do quota, đã xóa và render lại, verify load OK).
   Việc lớn tiếp theo cần user chốt dọn nhóm nào (theo `disk-cleanup-20261229/REPORT.md`).
2. **Lỗi thật còn sống sau fix** (eye-verified): bubble trống/mất thoại (genius1 p5,
   genius2 p27, genius2 p11), chữ gốc sót nguyên bubble (genius1 p5 tiếng Trung,
   manga-62826b2f p72 tiếng Anh), text ngoài bubble (murim1 p101), glyph sót mép
   (murim3 p29, genius3 p38, manga-7e9a22e3 p5). Chưa rõ các lỗi này nằm ở clean,
   text_objects/translation thiếu, hay render — audit này chỉ chấm ảnh cuối, không trace gốc.
3. **Câu visible_defect nhiễu** (webtoon 36,7%, có FP p=0,937 trên ảnh sạch) và có
   false-negative leftover (genius1 p5). Decision 2 dùng làm sàng lọc + eye-check,
   không dùng p đơn lẻ làm gate.
4. OPEN: nếu muốn so trước/sau fix công bằng, chạy lại đúng script này trên cùng 160 pick
   bằng code trước fix (cùng câu hỏi, cùng ảnh nguồn) — chưa làm trong task này.

## File deliver

- `REPORT.md` — file này.
- `scores.jsonl` — 960 dòng (160 ảnh × 6 câu), kèm format/chapter/page/p_yes/token/path.
- `contact-worst12.jpg` — contact sheet 12 ảnh p cao nhất, nhãn p từng câu.
- `renders/` — 160 ảnh render JPEG q85 đã chấm.
- `sample.json` — cách chọn, phân bổ, danh sách pick + clean path từng ảnh.
- `render_sample.py`, `score_after_fix.py` — script tái chạy (resume-safe).
- `state.json`, `render*.log`, `score*.log` — log chạy (2 đợt chấm: 94 + 66 call do
  dừng ở ảnh JPEG cụt, resume từ checkpoint; tổng 160 call, 261.254 token).
