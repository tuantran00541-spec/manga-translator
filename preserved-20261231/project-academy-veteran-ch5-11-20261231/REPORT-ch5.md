# Academy Veteran ch5 — forensic report (2026-12-30)

## 1. Run

- chapter_id `5d5ae09b`, project `2d94ad7dccba`, project_chapter `919b860b2dd3`,
  job `039000f54b54458483129274834254e6`, 19 source images (000 = credit),
  **87 slice**, wall **2059s**, state done, EXIT:0. Không resume/restart —
  job chạy nền từ đầu tới cuối, monitor qua live API + `run-ch5.log`.
- Code chạy: manga-main `feat-project` **1030505c0**; fix vòng này commit
  **77433a88** (push feat-project, main nguyên, 11 untracked tests giữ nguyên).
- Stage elapsed (live API): download 0,0s · detect **346,2s** · translate
  **397,1s** · clean **311,1s** · review **463,8s** · render+finish phần còn lại.
- Lane: TokenRouter `moonshotai/kimi-k3.2-flash` trước theo lệnh; **fallback
  River DS1214 kích thật**: lane switch ghi 2026-12-30T08:51:03Z (river req thứ 2),
  TokenRouter tổng 16 req (11 ok, 4×429 + 1×400), River 36 req 0 err.
  Project store provider cuối run → river DS1214 (ch6 sẽ đi River trực tiếp
  trừ khi user lệnh reset lane lại).
- Reader-First: items=197, translated **158/159**, turns=28, errors=1
  (id55 — xem §3.1). Memory chapter đã cập nhật (project mode tự ghi,
  dump trong `run-ch5.log`).
- Warning QC: `unique_blockers=94, coverage_unchecked:3, missing_translation:6,
  render_fit:1, retained_ink:82, story_object_missing_ocr:1, waterfall_blocker:1,
  policy_pending=1, qc_queue=52`. Manifest finish_blockers=81
  (retained_source_ink 74, dialogue_missing_translation 5, render_fit 1,
  title_policy_pending 1).

## 2. Forensic (87/87 slice)

`forensic_compare.py --chapter-id 5d5ae09b --crops 16` → `forensic-ch5/`
(SUMMARY.md, metrics.json/csv, sheets/ 87, crops/ 16).
Boxes **200**: text_segmenter 162, closed_flat_island 9, kiuyha_fast 26,
border_protected_display 3. Bubble rect-only 64/200, no CTD letters mask 26/200.

Flag counts/box: bubble_rect_only 64, empty_translation_with_source 36,
no_ctd_letters_mask 26, letter_bounds==box 26, letters_outside_letter_bounds≥5% 14,
letters_outside_bubble≥5% 12, anchor_delta≥60px 10, retained_ink≥0.20 **5**.
Clean ngoài box: max p004 469px, p064 413px, còn lại ≤58px.
Render ngoài region: max p064 490px, p083 58px, p043 39px.

Eye-check full-res: crops p000#1, p013#1, p020#0, p024#0, p032#0, p048#3,
p059#0, p086#8; sheets p004, p035, p040, p064, p079 (mẫu sạch/flag nhẹ);
SFX sheet 7 box dịch (`forensic-ch5/sfx_translated_raw_render.jpg`).

### Verdict từng flag nặng

| Slice/box | Số pixel | Verdict |
|---|---|---|
| p020#0 `"ESMERALDA RISNERGER."` | retained 0,0 (clean tẩy sạch), translation rỗng, render trống | **LỖI THẬT — mất thoại** (§3.1, đã fix) |
| p059#0 SFX 스윽→Sột | retained_ink 0,747 (ink 1499px trong letters fragment), letter_bounds 89×75 trong box 601×992, mean_diff box 0,12 | **LỖI THẬT — chữ Việt đè glyph Hàn nguyên vẹn** (§3.2, đã fix) |
| p048#3 SFX 삐→Bíp | retained 0,423 (ink 10305px), mean_diff 3,84 | **LỖI THẬT — đè chữ** (§3.2, đã fix) |
| p071#0 SFX 스륵→Sột | retained forensic 0,058 nhưng letter_bounds chỉ phủ nửa dưới box; stats toàn box retained 0,868, mean_diff 8,06 | **LỖI THẬT — đè chữ + smear** (§3.2, đã fix) |
| p024#0 biển NORTHERN EUROPEAN… | retained 0,283 (ink 84382px — gồm nền biển), clean sạch bằng mắt, render tràn trái/dưới biển | **LỖI THẬT render fit** (biển nghiêng, chưa fix — OPEN §5) |
| p032#0 thought | retained 0,216, clean trắng sạch bằng mắt (ink gồm khung viền), render chạm mép hộp nhưng đọc rõ | False alarm retained; fit sát mép, chấp nhận |
| p059#3 speech untranslated, source rỗng | ink 85px, retained 0,42; vùng là khói/art, không chữ | False alarm (detect thừa trên art) |
| p000#1-6 credit, p086#6-9 credit | empty translation, disposition non_story | Đúng policy non-story; riêng p086 clean để lại mảnh "A…NS…M" smear (OPEN §5) |
| 19 box SFX kiuyha_fast preserve | empty translation, disposition preserve, render = raw | Đúng policy preserve SFX |
| p035 title Hàn + credit dòng | disposition None, render = raw nguyên vẹn | Preserve thực tế; title_policy_pending=1 còn mở |
| p013#1, p064 SFX preserve; p004/p040/p079 mẫu sạch | clean sạch, render trong bubble, đọc rõ | Sạch bằng mắt (không claim gate nội bộ) |
| p006#2/p026#2/p029#1/p060#1/p078#2 SFX dịch | retained 0,0–0,11, mean_diff box 9,9–20,7 | Clean+render đạt bằng mắt |
| p060#2 SFX 럭→Rụp | retained 0,06, nét Hàn còn thấy sau chữ Việt | Lỗi nhẹ còn lại (OPEN §5) |

Empty translation 36 = non_story 11 + preserve SFX 19 + untranslated 4
(p020 thought + 3 fragment credit p086) + title/fragment p035 2.
Missing_translation blocker 6 khớp nhóm này trừ preserve/non-story.

## 3. Trace + fix (commit 77433a88)

### 3.1 Mất thoại p020 — proper-name echo bị guard leak giết

Trace: Pass2 trả `{"id":55,"text":"\"Esmeralda Risnerger.\""}` (đúng — tên riêng
giữ nguyên) → `is_untranslated_leak` (`app/translation/vision.py`, echo rule:
trùng source ≥2 từ = leak) → `_translation_needs_repair`
(`app/translation/reader_first.py:407`) → leak repair trả lại đúng tên →
bị reject, id bị drop (`reader_first.py:1258-1268`) → rescue retry chunk nhỏ
lặp cùng verdict (server log 08:55:24–08:55:37, 3 vòng) → translated 158/159,
clean đã tẩy, render trống.

Fix `vision.py`: echo Titlecase toàn bộ + không từ tiếng Anh đã biết =
tên riêng, không phải leak. Echo ALL-CAPS (biển/câu chưa dịch) và mọi từ
tiếng Anh đã biết vẫn là leak.

### 3.2 SFX đè glyph — guard uncleaned chỉ chạy cho deferred box

Trace: Kiuyha box SFX lớn, CTD letters mask chỉ phủ mảnh (p059 letters
2440px/box 596k px²; p071 letter_bounds nửa dưới) → clean không tẩy được
glyph (box vẫn `safe_to_inpaint=True`, `deferred_reason=None`) → guard
`uncleaned_source_box` trong `app/render/page_renderer.py` chỉ xét deferred
box → render vẽ Sột/Bíp đè lên glyph Hàn. p071 thêm: bubble_mask kind=bubble
giả trên art SFX làm ink stats chỉ đo trong outline (retained 0,271 thay vì
0,868 toàn box).

Fix `page_renderer.py`: SFX role xét guard trên toàn box bất kể deferred,
ngưỡng retained ≥0,75 + mean_diff <10 (ch5 SFX clean đạt: mean_diff
16,9–28,4; chưa tẩy: 0,1–8,1), không dùng bubble_mask cho SFX, khi trigger
thì repaint raw trong box (gỡ smear, preserve SFX như kiuyha_fast) + verdict
`uncleaned_source_box` review, trừ khi đè lên dialogue đã vẽ trước.

### 3.3 Test + re-verify ảnh thật

- `tests/test_academy_ch5_trace_fixes.py` (3 test): fail-trước (name echo,
  uncleaned SFX) → pass-sau; cleaned SFX vẫn render. Pytest không có trong
  venv — chạy trực tiếp từng test function bằng `.venv/bin/python`.
  Test cũ liên quan pass: `test_is_untranslated_leak_catches_single_word_and_source_echo`,
  `test_leak_and_truncation_need_repair`, B1 deferred guard trong
  `test_d4_d5_fixes.py`.
- Re-render slice thật từ manifest clean+objects với code fix
  (`forensic-ch5/after-fix/`, sheet `forensic-ch5/before_after_fix.jpg`):
  p020 tên render đủ trong hộp; p048/p059/p071 SFX preserve raw, hết đè chữ,
  smear p071 được gỡ; p006/p026/p029/p060/p078 SFX clean đạt vẫn render;
  p024 giữ nguyên (OPEN).
- Gate hồi quy >100 slice: render lại **183 slice** (ch5 87 + ch4 96) từ
  manifest: ch5 uncleaned guard đúng 3 box lỗi trên; ch4 24 guard =
  16 deferred/safe=False có từ trước + 8 SFX safe=True mới — eye-check
  before/after 8 box (`forensic-ch5/ch4_sfx_guard_before_after.jpg`):
  before đều đè chữ Việt lên glyph Hàn, after preserve sạch, 0 false positive
  (p82 crop mẫu là box SFX khác vẫn render bình thường).

## 4. Cache/prompt ch5 (ledger-external.jsonl, analyze_ledger_ch58.py)

Chi tiết: `ledger-analysis-ch5.md` + `.json`. Cost **unknown** (không field cost).

- Tổng: **52 req** (47 ok/5 err), prompt **424.952**, completion 34.349,
  reasoning 13.513, cached 270.592 (**63,7%** aggregate), uncached 154.360,
  uncached/req **2.968**, latency tổng 312,3s, ảnh 93.
- Per-lane: River DS1214 36 req 0 err, prompt 367.188, cached 251.648
  (**68,5%**), uncached/req 3.209. TokenRouter Kimi 16 req (11 ok/5 err:
  4×429, 1×400), prompt 57.764, cached 18.944 (**32,8%**), uncached/req 2.426.
- Per-stage: Pass1 31 req (28 ok/3 err), prompt 176.403, cache **32,5%**,
  uncached/req **3.841**. Pass2 19 req (17 ok/2 err), prompt 242.354,
  cache **88,0%**, uncached/req 1.532. Genre 1/2.367/0%. Other 1/3.828/0%.
- Lane×stage: River Pass1 23 req cache 35,5% uncached/req 4.084;
  River Pass2 13 req cache 90,2%; Kimi Pass1 8 req (5 ok) cache 18,3%;
  Kimi Pass2 6 req (4 ok) cache 64,0%.
- Repair-like resend (heuristic, tập con Pass2): River 8/13 req, prompt
  146.150, cache 98,6%, uncached 2.022, run dài nhất **7 req seq45–51**
  (prompt 133.252, uncached 1.924 — cụm rescue id55 + validation);
  Kimi 2/6 req, prompt 10.475, cache 95,3%, uncached 491.
- Pass1 slope: River epoch slope +423/+333/+384 token/turn (7/12/4 turn,
  mean 6.332/turn); Kimi 5 turn slope +668, mean 6.154.
- So baseline ch1-4 (189 req, prompt 1.589.159, cache 59,0%, Pass1 cache
  32,9% uncached/req 4.132, Pass2 repair phình ch2): ch5 Pass1 cache 32,5%
  ≈ baseline, uncached/req Pass1 3.841 thấp hơn 4.132; aggregate cache
  63,7% cao hơn 59,0% nhờ Pass2 River cache 90,2% + repair resend cache
  98,6% (uncached thiệt hại nhỏ, thiệt hại chính là latency/completion lặp).
  TokenRouter lặp lại đúng pattern ch1 (16 req, 4×429+1×400, cache ~33-35%)
  — Kimi lane không bền, River gánh phần lớn chapter.

## 5. OPEN / obstacles

1. **p024 biển nghiêng render tràn** — fit dùng letter_bounds trục thẳng,
   không theo góc/perspective biển; chữ đọc rõ nhưng tràn mép trái/dưới.
   Chưa fix (chạm render fit dùng chung, cần gate riêng).
2. p086 credit cuối chapter clean smear mảnh chữ; p000 title render
   below_readable_floor (render_fit blocker duy nhất) + retained title ink.
3. p060#2 SFX residue nét Hàn sau chữ Việt (retained 0,06, dưới ngưỡng guard).
4. Retained_ink blocker nội bộ 82/unique — ngưỡng nội bộ chặt hơn forensic
   (74 finish_blocker retained); mẫu mắt sạch vẫn có blocker, chưa đối chiếu
   từng blocker, không claim chapter sạch.
5. Artifact thiếu như PROTOCOL: 26 box kiuyha_fast không CTD mask,
   bubble rect-only 64/200, anchor render không persist.
6. Ledger không field cost/repair/chunk — repair là heuristic, cost unknown.
7. Pytest vắng trong venv manga-main — test chạy trực tiếp function;
   CI/GH mới là gate pytest đầy đủ.

## 6. Cổng ch6

**Chưa qua tự động.** Hai lỗi nặng nhất (mất thoại p020, SFX đè glyph
p048/p059/p071) đã fix tận gốc + re-verify ảnh thật + gate 183 slice +
commit/push 77433a88. Còn OPEN mục 1–3 (biển tràn, credit smear/title floor,
SFX residue nhẹ) — cần user chốt: chấp nhận các lỗi còn lại để mở ch6
(River trực tiếp theo lane hiện tại, hoặc reset Kimi trước), hay fix biển
nghiêng trước. Không tự chạy ch6 trong vòng này.
