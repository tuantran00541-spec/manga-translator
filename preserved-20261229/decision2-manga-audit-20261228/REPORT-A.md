# REPORT-A — Google Decision 2 audit, manga chapters đã dịch (Worker A, 2026-12-28)

Verdict: chấm xong 473 ảnh (233 clean + 240 render gồm 7 mẫu Mieruko), 124 flagged tier1,
67 severe (severity_visible/covers p>=0.5). Eye-check cả 67 severe: **40 lỗi thật,
6 mild (thật nhưng severity thổi phồng), 21 false positive**. Lỗi thật tập trung render
d04b98ab (29/40 true) — chủ yếu ant_text; clean severe phần lớn là FP (17/22 clean severe
là FP: bubble trống sau clean + SFX bị chấm là defect). Không claim lỗi code còn sống —
render chấm ở đây là render cũ 23–24/12 (manifest mtime), Mieruko là mẫu 28/12.

## Phương pháp / model
- Model `gemini-decision-2`, provider custom.gemini
  (generativelanguage.googleapis.com/v1beta/decisions), qua
  `~/workspace/custom-connectors/custom.gemini/bin/gemini.py` (`_post("/decisions")`).
- Script adapt riêng `score_audit.py` (không sửa bản gốc
  `~/workspace/project-final-test-20261227/decision/score.py`): tier1 defect screen mọi
  clean+render; tier2 defect class trên flagged (clean: leftover/smear/glyph/art_damage/
  bubble_harm; render: overflow/missing/leftover_orig [wording EN/JP/KO/ZH]/unreadable/
  **rotated_text/ant_text/overlap**/art_damage; + severity_visible/covers);
  tier3 quadrant trên severe. TPM pacer 44000, checkpoint `scores.jsonl` resume-safe,
  dừng ngay HTTP 429 (không xảy ra; 0 block/400, 0 null answer).
- Tổng: **664 call** (tier1 473, tier2 124, tier3 67), **944,099 input token**
  (theo usage trả về, cộng từ scores.jsonl). Ảnh gửi JPEG q80 full-resolution.
- Eye-check: cả 67 severe trên contact sheet `severe-all-1..6.jpg` (tile 620px, label
  chapter/page/kind/sev/defect) + mở full-res gốc các case mơ hồ/top:
  62826b2f clean p18, 8c74c0cd clean p4, 8c74c0cd render p13, crop quadrant
  d04b98ab clean p12. Verdict từng trang ở bảng dưới + `eye_verdicts.py`/`severe.json`.

## Inventory
| chapter | format | pages | clean | render | objects | translated | manifest mtime | trạng thái |
|---|---|---|---|---|---|---|---|---|
| 62826b2f | manga | 88 | 88 | 88 | 554 | 451 | 2026-12-23 19:42 | chấm |
| 7e9a22e3 | manga | 58 | 58 | 58 | 442 | 399 | 2026-12-23 17:01 | chấm |
| 8c74c0cd | manga | 15 | 15 | 15 | 31 | 26 | 2026-12-24 05:42 | chấm |
| d04b98ab | manga | 72 | 72 | 72 | 762 | 581 | 2026-12-24 01:14 | chấm |
| 68c64ed5 | manga | 58 | 0 | 0 | 0 | 0 | 2026-12-23 15:59 | loại: manifest không clean/render/object |
| 7031f67e | manga | 15 | 0 | 0 | 0 | 0 | 2026-12-24 05:20 | loại: manifest không clean/render/object |
| 6dc19ccc | manhwa | 52 | 52 | 52 | 174 | 119 | 2026-12-23 15:58 | ngoài phạm vi manga, không chấm |
| 885e1c42 | manhwa | 88 | 88 | 88 | 197 | 95 | 2026-12-24 05:57 | ngoài phạm vi manga, không chấm |
| c3d5f6fc | manhwa | 60 | 60 | 60 | 195 | 157 | 2026-12-23 14:52 | ngoài phạm vi manga, không chấm |
| daea4930 | manhwa | 35 | 35 | 35 | 240 | 184 | 2026-12-23 15:12 | ngoài phạm vi manga, không chấm |
| mieruko ch1–3 | manga | 7 ảnh mẫu (ch1 p1/p3/p5, ch2 p0/p9, ch3 p0/p8) | 0 | 7 | – | – | mẫu 2026-12-28 | chấm như render mẫu, KHÔNG phải toàn chapter (full output /tmp/part2 mất do VM restart) |

Nguồn: `~/workspace/manga-main/data` (processed/<cid>/manifest.json, output/<cid>/page_*.png);
Mieruko: `~/workspace/translator-project-lama-20261228/part2-project-mangadex/ch*.jpg`.
Render 4 chapter là render cũ 23–24/12 — kết quả không nói code hiện tại còn lỗi hay không.

## Kết quả chấm (Decision 2, chưa lọc mắt)
Flagged tier1 (p>=0.5): 124/473 — 62826b2f clean 6/88, render 29/88; 7e9a22e3 clean 3/58,
render 17/58; 8c74c0cd clean 3/15, render 10/15; d04b98ab clean 14/72, render 38/72;
mieruko ch1 3/3, ch2 1/2, ch3 0/2.

Severe (severity_visible hoặc severity_covers p>=0.5): 67 — 62826b2f clean 5, render 3;
7e9a22e3 clean 2, render 4; 8c74c0cd clean 3, render 4; d04b98ab clean 12, render 30;
mieruko ch1 3, ch2 1, ch3 0.

Defect class p>=0.5 trong severe (1 trang đếm nhiều class):
render/ant_text 26, render/unreadable 24, render/overlap 13, clean/bubble_harm 9,
render/missing 7, render/overflow 7, clean/art_damage 6, render/leftover_orig 5,
clean/glyph 4, clean/leftover 2, render/art_damage 2, clean/smear 1, render/rotated_text 1.
(Flagged toàn bộ: ant_text 47 là class lớn nhất.)

Top outlier sev p: d04b98ab clean p12 (0.97), d04b98ab clean p47 (0.97),
62826b2f clean p18 (0.96), d04b98ab render p12 (0.96), 7e9a22e3 render p7 (0.96, FP title page),
7e9a22e3 clean p5 (0.94, mild), d04b98ab render p47 (0.93), 8c74c0cd clean p4 (0.93),
d04b98ab clean p68 (0.92, FP), 62826b2f clean p41 (0.92, FP).

## Eye-check: lỗi thật vs false positive
- **40 true / 6 mild / 21 FP** trên 67 severe. Theo kind: render 36 true + 5 mild + 4 FP (45);
  clean 4 true + 1 mild + 17 FP (22).
- True theo chapter: d04b98ab 29, 62826b2f 4, mieruko-ch1 3, 8c74c0cd 2, 7e9a22e3 1, mieruko-ch2 1.
- Primary defect của true+mild: render/ant_text 19, render/unreadable 7, render/leftover_orig 5,
  render/missing 4, clean/bubble_harm 3, render/overlap 3, clean/art_damage 1, clean/glyph 1,
  render/rotated_text 1, render/overflow 1, render/severity_only 1.
- Nhóm lỗi thật nổi bật:
  - **ant_text render d04b98ab**: chữ VI tí hon trong bubble lớn / bubble gần trống
    (p5, p11, p19, p21, p23, p24, p32, p37, p44, p46, p49, p61, p63, p66, p69...).
  - **leftover EN**: d04b98ab render p12 ("Your target..."), p47 (mảnh EN), 62826b2f render p31
    ("IT'S A DRAGON"), p72 ("MY TREASURE..."), mieruko ch1 p1 ("WOW IT'S POURING."),
    d04b98ab clean p47 (ghost EN bị xóa dở), p12 (báo EN + hộp trắng chữ nhật đè art).
  - **bubble/art damage clean thật (ít)**: 62826b2f clean p18 (viền bubble bị ăn/merge thành
    blob trắng đè art + mảnh "IG"/"T'", full-res), 8c74c0cd clean p4 (viền bubble mờ/bị ăn),
    d04b98ab clean p12.
  - **overflow/overlap/unreadable**: 8c74c0cd render p13 (dòng glyph chấm ngang xuyên panel,
    full-res), d04b98ab render p53 (chữ ngoài bubble), p10, p31, p50 (chữ đè mặt),
    p27 (chữ garbled trong burst đen), mieruko ch2 p9 (glyph overlap), ch1 p3 (rotated/ant).
  - **missing**: mieruko ch1 p5, d04b98ab render p65, p11/p24 (bubble gần trống).
- **False positive list (21)**: 7e9a22e3 render p7 (title page), render p54;
  8c74c0cd clean p13, p6 (JP SFX giữ lại), render p4, p8;
  62826b2f clean p1 (cover art), p41, p42, p56;
  d04b98ab clean p18, p19, p27, p34, p48, p50, p61, p65, p68, p70; 7e9a22e3 clean p35.
  Pattern FP: clean page bubble trống (đúng kỳ vọng sau clean) + SFX EN/JP giữ lại bị
  Decision 2 chấm severity cao; title/cover art bị chấm art_damage/smear.
- Mild (6): 7e9a22e3 clean p5, render p31; d04b98ab render p70, p60, p43; 8c74c0cd render p6.

## Bảng severe + verdict mắt (67 trang, xếp theo sev p giảm dần)

| chapter | page | kind | primary defect (p) | sev p | defects p>=0.5 | eye verdict | note |
|---|---|---|---|---|---|---|---|
| d04b98ab | 12 | clean | bubble_harm (0.63) | 0.97 | art_damage, bubble_harm, glyph | true | bubble-art damage + leftover EN newspaper; white rectangle boxes over art |
| d04b98ab | 47 | clean | art_damage (0.65) | 0.97 | art_damage | true | leftover/ghost EN dialogue fragments partly erased |
| 62826b2f | 18 | clean | glyph (0.96) | 0.96 | glyph, leftover | true | bubble borders eaten/merged white blobs cover art; leftover 'IG'/'T'' fragments (full-res) |
| d04b98ab | 12 | render | leftover_orig (0.95) | 0.96 | art_damage, leftover_orig, overlap, unreadable | true | ant + leftover EN ('Your target...') + overlap |
| 7e9a22e3 | 7 | render | art_damage (0.77) | 0.96 | art_damage | fp | title page KAGURABACHI, blank by design; art_damage claim false |
| 7e9a22e3 | 5 | clean | bubble_harm (0.76) | 0.94 | bubble_harm | mild | small leftover EN caption bottom-right; severity overrated |
| d04b98ab | 47 | render | leftover_orig (0.96) | 0.93 | ant_text, leftover_orig, overlap, unreadable | true | ant text over face/art + leftover EN fragments + overlap |
| 8c74c0cd | 4 | clean | bubble_harm (0.93) | 0.93 | art_damage, bubble_harm | true | bubble borders partly erased/faint (full-res) |
| d04b98ab | 68 | clean | glyph (0.81) | 0.92 | glyph | fp | empty clean bubbles + EN SFX (ZZZ/SNUGGLE) preserved; no glyph defect |
| 62826b2f | 41 | clean | severity_only (0.10) | 0.92 | - | fp | SFX battle page, clean intact |
| 7e9a22e3 | 5 | render | leftover_orig (0.93) | 0.92 | leftover_orig, overlap, unreadable | true | ant VI in black areas + leftover EN caption |
| mieruko-ch1 | 1 | render | rotated_text (0.94) | 0.91 | ant_text, rotated_text | true | rotated/ant VI + leftover EN 'WOW IT'S POURING.' |
| d04b98ab | 5 | render | ant_text (0.97) | 0.90 | ant_text, missing | true | ant text in huge bubble + leftover '*wisp*' |
| mieruko-ch2 | 9 | render | unreadable (0.91) | 0.87 | overlap, unreadable | true | glyph overlap, unreadable |
| 8c74c0cd | 13 | render | overflow (0.97) | 0.86 | missing, overflow, overlap, unreadable | true | overflow: horizontal dotted tiny-glyph line exits panel; missing dialogue in burst bubble (full-res) |
| mieruko-ch1 | 5 | render | missing (0.98) | 0.85 | missing | true | missing dialogue (empty bubble) |
| d04b98ab | 11 | render | unreadable (0.92) | 0.85 | ant_text, unreadable | true | ant/missing: bubbles near-empty, tiny VI |
| 62826b2f | 31 | render | leftover_orig (0.99) | 0.84 | ant_text, leftover_orig | true | leftover EN bubble 'IT'S A DRAGON' + ant |
| d04b98ab | 61 | clean | bubble_harm (0.79) | 0.84 | art_damage, bubble_harm | fp | empty clean bubbles + SFX only |
| 62826b2f | 1 | clean | smear (0.89) | 0.84 | art_damage, smear | fp | color cover art (red runes on stone) intentional; smear/art claim false |
| d04b98ab | 50 | clean | severity_only (0.47) | 0.84 | - | fp | empty clean bubbles + SFX only |
| 62826b2f | 42 | clean | bubble_harm (0.70) | 0.83 | bubble_harm | fp | SFX battle page, bubbles intact |
| 62826b2f | 56 | clean | bubble_harm (0.57) | 0.83 | bubble_harm | fp | SFX battle page, bubbles intact |
| d04b98ab | 37 | render | missing (0.91) | 0.83 | ant_text, missing | true | ant VI + leftover EN poster |
| d04b98ab | 53 | render | ant_text (0.88) | 0.82 | ant_text, overflow, overlap, unreadable | true | overflow: VI outside bubbles/panel + ant |
| 8c74c0cd | 13 | clean | bubble_harm (0.61) | 0.82 | bubble_harm | fp | SFX monster page clean intact |
| d04b98ab | 19 | render | overlap (0.86) | 0.81 | ant_text, overlap, unreadable | true | ant VI, near-empty big bubbles |
| d04b98ab | 65 | clean | severity_only (0.32) | 0.79 | - | fp | empty clean bubbles only |
| d04b98ab | 21 | render | ant_text (0.94) | 0.78 | ant_text, unreadable | true | ant VI + leftover EN crossword |
| 7e9a22e3 | 31 | render | unreadable (0.92) | 0.78 | overlap, unreadable | mild | small/ant VI in places; overlap claim weak |
| d04b98ab | 10 | render | unreadable (0.91) | 0.77 | overflow, overlap, unreadable | true | overflow/ant: text outside bubbles |
| d04b98ab | 66 | render | ant_text (0.98) | 0.77 | ant_text, unreadable | true | ant VI in bubbles + big EN 'MISSION CLEAR' |
| 7e9a22e3 | 54 | render | severity_only (0.25) | 0.77 | - | fp | dark art page, text small but placed; no severe defect |
| d04b98ab | 70 | render | unreadable (0.95) | 0.77 | overflow, unreadable | mild | ant tiny lines; main bubbles readable |
| d04b98ab | 24 | render | ant_text (0.97) | 0.76 | ant_text, unreadable | true | ant/missing: bubbles near-empty |
| d04b98ab | 44 | render | ant_text (0.63) | 0.76 | ant_text | true | ant VI |
| d04b98ab | 69 | render | unreadable (0.90) | 0.75 | ant_text, overlap, unreadable | true | ant VI in bottom bubbles |
| d04b98ab | 19 | clean | severity_only (0.29) | 0.75 | - | fp | empty clean bubbles only |
| d04b98ab | 18 | clean | severity_only (0.22) | 0.75 | - | fp | empty clean bubbles only |
| d04b98ab | 50 | render | severity_only (0.45) | 0.74 | - | true | ant/overlap: tiny VI over faces |
| d04b98ab | 22 | render | ant_text (0.58) | 0.74 | ant_text | true | ant + slanted tiny VI in bubble |
| d04b98ab | 31 | render | overlap (0.89) | 0.74 | overlap | true | overlap/placement: VI over art, black bar |
| d04b98ab | 27 | clean | art_damage (0.74) | 0.73 | art_damage, glyph | fp | empty clean bubbles + SFX only |
| d04b98ab | 16 | render | ant_text (0.87) | 0.73 | ant_text, overflow, unreadable | true | ant VI |
| d04b98ab | 48 | clean | severity_only (0.07) | 0.72 | - | fp | empty clean bubbles only |
| 7e9a22e3 | 35 | clean | bubble_harm (0.55) | 0.71 | bubble_harm | fp | empty clean bubbles only |
| d04b98ab | 49 | render | ant_text (0.88) | 0.69 | ant_text, unreadable | true | ant VI + leftover 'Nguyen?!' |
| d04b98ab | 34 | clean | severity_only (0.31) | 0.65 | - | fp | empty clean bubbles only |
| d04b98ab | 32 | render | ant_text (0.97) | 0.65 | ant_text | true | ant VI in tall bubbles |
| d04b98ab | 70 | clean | severity_only (0.34) | 0.65 | - | fp | empty clean bubbles only |
| 8c74c0cd | 6 | clean | leftover (0.73) | 0.64 | bubble_harm, leftover | fp | JP SFX preserved + empty bubbles; leftover is SFX, not dialogue |
| d04b98ab | 23 | render | ant_text (0.73) | 0.64 | ant_text, unreadable | true | ant VI in bottom panels |
| d04b98ab | 61 | render | ant_text (0.93) | 0.64 | ant_text | true | ant VI |
| d04b98ab | 18 | render | ant_text (0.93) | 0.64 | ant_text, overflow, unreadable | true | ant/overflow VI |
| 8c74c0cd | 4 | render | missing (0.85) | 0.64 | missing | fp | dialogue present and readable; missing claim false |
| 62826b2f | 33 | render | missing (0.98) | 0.62 | missing, overflow, overlap | true | ant tiny VI in bubbles (missing/overflow labels wrong class) |
| 62826b2f | 72 | render | leftover_orig (0.76) | 0.60 | leftover_orig | true | leftover EN 'MY TREASURE...' |
| d04b98ab | 15 | render | ant_text (0.66) | 0.57 | ant_text, unreadable | true | ant VI overlapping train window art |
| d04b98ab | 65 | render | missing (0.95) | 0.57 | missing | true | missing/ant: empty bubbles, tiny 'K-212' |
| 8c74c0cd | 8 | render | unreadable (0.77) | 0.56 | unreadable | fp | near-textless page, one readable bubble; unreadable claim false |
| mieruko-ch1 | 3 | render | overlap (0.71) | 0.55 | overlap | true | rotated/ant VI + stray fragment over art |
| d04b98ab | 63 | render | ant_text (0.94) | 0.55 | ant_text | true | ant VI in bubbles |
| d04b98ab | 46 | render | ant_text (0.77) | 0.55 | ant_text, unreadable | true | ant VI |
| d04b98ab | 60 | render | ant_text (0.76) | 0.55 | ant_text | mild | ant/missing mild: near-empty bubble |
| 8c74c0cd | 6 | render | ant_text (0.87) | 0.53 | ant_text, unreadable | mild | ant 'Oa oa' tiny in big bubbles |
| d04b98ab | 27 | render | unreadable (0.88) | 0.53 | unreadable | true | unreadable/garbled VI in black burst + tiny lines |
| d04b98ab | 43 | render | ant_text (0.69) | 0.52 | ant_text | mild | ant tiny line bottom-left; rest SFX page |

## Artifacts (thư mục này: ~/workspace/decision2-manga-audit-20261228/)
- `scores.jsonl` (1903 row: chapter/kind/index/tier/question/p_yes/tokens/model/provider/path/ts)
- `summary.json` (counts, severe list kèm eye verdict), `severe.json`, `inventory.json`
- `contact-sheets/severe-<kind>-<primary>-<n>.jpg` theo nhóm lỗi (<=12 ảnh/sheet, label
  chapter/page/kind/sev/defect) + `severe-all-1..6.jpg` toàn bộ severe theo sev p
- `crops/<group>__<chapter>-p<page>-<kind>-<quadrant>.jpg`: crop quadrant full-res đại diện
  mỗi nhóm lỗi (15 crop, JPEG q80)
- `score_audit.py`, `analyze.py`, `make_sheets.py`, `eye_verdicts.py`, `eye-table.md`, `score.log`, `state.json`

## Obstacles / OPEN
- **Errno 122 quota giữa chừng**: imgcache JPEG trên đĩa đạt 99M thì ghi fail
  (7e9a22e3 clean p38, sau 214 call tier1). Đã xóa imgcache của chính job, chuyển JPEG q80
  in-memory, resume từ checkpoint — chấm đủ 473/473, không mất row. Không xóa dữ liệu
  chapter/report cũ. Thư mục audit hiện ~19M (contact sheets + crops).
- Mieruko chỉ có 7 ảnh mẫu; không suy ra tỉ lệ lỗi toàn chapter ch1–3.
- Render 4 chapter cũ 23–24/12: không kết luận code hiện tại (feat-project tip được giao
  3a66f71c) còn các lỗi này hay không — đội trace khác xử lý.
- Tier2 chỉ chạy trên tier1-flagged (124/473): defect ở trang tier1 p<0.5 không được chấm
  sâu; severe count là lower bound theo funnel này. Ant_text ở flagged là 47 nhưng chỉ
  26 vào severe — nhiều trang ant nhẹ nằm dưới ngưỡng severity.
- Eye-check tile 620px cho phần lớn; full-res gốc chỉ mở cho case mơ hồ/top nêu trên.
  Verdict mild/FP ở mức severity có thể lệch nếu soi pixel từng trang.
- OPEN: không có (phần chấm + lọc mắt xong). Việc fix/trace code ngoài phạm vi worker A.
