# Chapter translation trace — full report


---

# REPORT.md

# Trace toàn bộ lỗi chạy dịch chapter — feat-project a23068428

Trace-only: không fix, không sửa code, không commit, không paid run mới.
Tip live verify cuối trace: `feat-project=a23068428ba95712f6ca766f51923a319eb31e4b`, `main=25cd5b8eab483cae2e8eeb683d6a4782eb6046ce`.
Diff de8e13308..a23068428 chỉ chạm `app/agent/*`, không chạm render/clean/translation.

## Gate nghiêm trọng

Chỉ gọi **nghiêm trọng** khi lỗi thật có bằng chứng trên **>100 ảnh độc lập** (trang/lát phân biệt; không đếm object, crop, seam copy trùng). n≤100 = nghi ngờ/chưa đủ gate. Phơi nhiễm >100 ảnh nhưng chưa chứng minh hại tương ứng không tự thành lỗi nghiêm trọng.

Mẫu chính: manga gate rerun offline tại tip 200 trang/4 chapter/1.457 object dịch; webtoon 493 lát gate/624 lát manifest, 8 chapter/1.094 object dịch; project Genius 268 lát + Mieruko 48 trang; input audit 693 lát/12 chapter.

## Nghiêm trọng thật (>100 ảnh độc lập)

1. **Chất lượng dịch không có semantic QA** — Genius grade mean 0,538; p<0,3 trên 110/238 lát (46,2%), 4 chapter. Repair chỉ bắt leak/truncation thô; mistranslation, xưng hô, thuật ngữ qua hết. Còn sống ở tip, chưa đo lại sau Pass1 PNG gốc.
2. **Container/verified/source_cap thiếu, webtoon** — container None 216/493 lát (43,8%), verified thiếu 216 lát, source_cap thiếu 217 lát, 8/8 chapter. Container chỉ stamp khi balloon proposal thắng (`app/render/balloon_layout.py:611-620`); hệ quả `region_no_frame` 227/493 lát ở after4.
3. **Hình học region≫letter, webtoon** — area>2: 328/493 lát (66,5%); area>4: 121 lát; tâm letter lệch region >50px: 120 lát; 8/8 chapter. Rủi ro đầu vào sinh offset/outside, không phải mọi lát đều hỏng mắt thấy.
4. **Clean chưa verify** — cleanup_verified=false 309/693 lát (44,6%), residue 287 lát, 12 chapter 2 format; webtoon riêng 264/493 lát (53,6%). Ghost thật chỉ khoảng 8/45 ghost>200 cả hai format; phần còn lại mask ôm art/screentone.
5. **Blocker vẫn thành done** — 7/7 project chapter, 316 ảnh, `completed_with_blockers` → project done; warning chỉ tên key, không count/trang (`project_mode.py:172,175`). Done bị skip vĩnh viễn; `has_blockers` (`job.py:826`) thiếu qc/render errors.
6. **Memory chapter không đọc lại, series memory không học** — 233 ảnh. `memory_chapter.md` không nạp vào prompt; series learn hoãn khi có blocker (`job_rendering.py:1077`) mà 7/7 chapter có blocker; đếm nhân vật ép `max(mentions,1)` (`memory_chapter.py:175`).
7. **Rỗng không vision/không source, webtoon** — 112/624 lát, 6 chapter, 253 object độc lập. Nghi ngờ mất thoại/leftover diện rộng; chưa chứng minh từng object là thoại và manifest mang trạng thái cũ trước fix cơ chế, chưa rerun trả phí ở tip.
8. **Disk quota trong project run** — Genius export ban đầu 0–1 PNG/chapter, seam cache 400–925MB, Errno 122 dày; tip giảm bằng temp/cap nhưng export giữ đĩa, không cleanup/preflight.

## Đã sửa ở tip nhưng chưa qua gate chapter thật

- **Pass1 nén/downscale**: bằng chứng cũ 316/316 ảnh; tip gửi PNG gốc (`reader_first.py:81`), provider-limit phản ứng 2048→1536→1024 (`api_proxy.py:911`). Chưa đo payload 3 PNG/turn, sheet 4 tile gốc, 413/downscale nội bộ; legacy waterfall vẫn JPEG nén.
- CJK leak render thẳng, skip-sentence dài, memory ghi trước done-mark, local thắng URL, resume-download UI, seam cache temp: đã hết dạng cũ.
- Render containment/anchor: webtoon outside>5% 129→24→9 object, outside pixel 143.390→31.709; manga outside>5% tại tip 26 object/23 trang. Tất cả output còn lại ≤100 ảnh nên chưa nghiêm trọng theo gate.

## Nghi ngờ/chưa đủ gate (n≤100 ảnh hoặc chưa chứng minh hại)

- Manga container None 95/200 trang; source_cap thiếu 104/200 trang nhưng cap_ratio<0,75 chỉ 4 object — phơi nhiễm, hại ant không tương ứng.
- Pass1.5 chết wiring: opt-in có, filter chỉ đọc `getattr(...pass15_save_filter...)` (`app/page_processing.py:567`), 0 chỗ gán; SFX phơi nhiễm 114/233 trang, hại clean-art eye-true 4 trang.
- Manga outside bubble >5%: 23/200 trang; ghost retained>0,5: 6 trang; residue manifest cũ 44/233 trang; title không dịch 11/233 trang; finish blockers 26/233 trang.
- Webtoon ant≤38 62 object, cap_ratio<0,75 20, ghost>200 22, overlap halo 2, seam duplicate chưa verify export stitch cuối, story-kind rỗng 21 lát, Hán sót 5 lát, URL translation 3 lát.
- Lost dialogue: Genius missing severe 17/268 lát (lower bound vì chỉ chấm lát flag), leftover 34, unreadable 26; Mieruko missing blocker 3/3/2. Skip ngắn <3 từ ngoài bubble còn terminal.
- Cache/provider: Pass2 stateless cached=0 trong config đo; Pass1 history không append-only; semantic cache key thiếu ngữ cảnh; project một provider/model, không fallback.
- Resume/cancel: `_RUN_STATE` RAM-only, restart không auto-resume project; cancel đặt cancelled khi worker còn chạy; delete project không dừng run; store JSON hỏng có thể ghi đè mất project.
- Import/download/export: file unreadable skip lặng lẽ, upload rời không natural-sort, download xóa trang <300px lặng lẽ, dedupe URL, tái dùng file cũ không check hash.

## Artifact đã loại

Ant manga size≤38 (thang cap median 16px), overflow region/phình ink_h do frame=bubble, ghost mask ôm art/SFX, overlap halo không glyph chồng, render_stale, conf Kiuyha thang thấp, mask_overflow tăng do flag mới, Decision2 clean severe phần lớn false positive.

## Config deviation quan trọng

Genius/Mieruko evidence chạy chunk Pass2=10, stateless, workers=1, parallel clean tắt. Default tip chunk 30, session history, parallel clean bật. **Đường default tip chưa có gate chapter thật** cho Pass1 PNG payload/413, chunk 30, session, parallel clean.

## Obstacles / OPEN

- Chưa rerun chapter manga/webtoon trọn vẹn ở config default tip, chưa Decision2 chấm lại, chưa clean lại 693 lát bằng code tip, chưa export zip verify cuối.
- Mieruko full output mất `/tmp/part2`; Genius raw ch1–3 xóa vì quota; rows fix5 webtoon đã xóa nên n lát fix5 là chặn trên.
- Detect miss không có ground truth; glyph-fused zero-font chưa đo lại; chất lượng dịch là model judge.
- Quota workspace sát trần, Errno 122 xuất hiện trong trace.
- Gate đóng: 1 manhwa ≥100 lát + 1 manga ở tip default với grade/missing/413 log; project 3 chapter kiểm memory/glossary vào prompt; export khi còn blocker đếm trang ra so manifest.

## File lane

- `manga.md`, `manga.json`, `manga.csv`, `contact-gate-tip.jpg`, `gate-summary-manga-tip-a230.json`
- `webtoon.md`, `webtoon-evidence.json`, `webtoon-defects.csv`, `contact-webtoon.jpg`
- `pipeline.md`, `pipeline-evidence.json`, `pipeline-findings.csv`


---

# manga.md

# MANGA chapter translation — trace end-to-end tại feat-project a23068428 (2026-12-28)

Trace-only: không sửa code, không commit, không paid run mới. Code verify trên
`git archive a23068428ba95712f6ca766f51923a319eb31e4b` trích sạch vào /tmp
(worktree `chaos-review-wt` ở đúng tip nhưng đang dirty WIP đội khác — không dùng).
Render code tại tip = de8e13308 + merge; diff de8e13308..a23068428 chỉ chạm
`app/agent/*` + static agent, không chạm render/clean/translation. Main theo brief
25cd5b8ea (local `main` ở manga-main là c0838d42d — không dùng làm mốc, ghi OPEN).

## Mẫu số (n trang độc lập, không đếm object/crop trùng)

| Nguồn | Trang | Chapter | Object | Ghi chú |
|---|---:|---:|---:|---|
| Gate manga rerun offline tại tip (render trên clean stored, không dịch lại) | 200 trang có ≥1 object dịch | 4 (62826b2f, 7e9a22e3, 8c74c0cd, d04b98ab) | 1.457 translated | Cùng bộ lát/object gate 693; manifest tổng 233 trang/1.789 object |
| Decision 2 audit 2026-12-28 (đầu mối, render cũ 23–24/12) | 473 ảnh (233 clean + 240 render gồm 7 mẫu Mieruko) | 4 + Mieruko ch1–3 mẫu | — | Severe 67; eye-check: 40 true/38 trang phân biệt, 6 mild, 21 FP |
| Mieruko-chan ch1–3 project run 2026-12-28 (trước fix 9ad4fbed9/ed3d3a619) | 48 | 3 | 321 region, dịch 65/89 + 86/98 + 115/134 | Full output mất theo /tmp; còn 7 ảnh mẫu + metrics/log; trace này eye-check full-res ch1p1, ch2p9 |

Quy tắc gọi tên: **nghiêm trọng chỉ khi n>100 trang độc lập có hại thật đã verify**.
n≤100 = nghi ngờ/chưa đủ gate. "Phơi nhiễm cơ chế" (exposure) tách khỏi "hại đã thấy".

## Verdict ngắn

Không lỗi hại-thật nào đạt gate nghiêm trọng >100 trang tại tip trên dữ liệu sẵn có.
Hai phơi nhiễm >100 trang là nợ đầu vào/metric, chưa chứng minh hại tương ứng:
source_cap thiếu 104/200 trang gate và SFX-preserve 114/233 trang (Pass 1.5 chết wiring).
Lỗi hại thật còn sống đều ở mức nghi ngờ n≤100: ink ngoài bubble, ghost/residue clean,
container-None/region_no_frame, title không dịch, leftover/missing kiểu Mieruko.
Ant/overflow/phình theo ngưỡng tuyệt đối là artifact thang đo manga, đã loại (mục cuối).

## Bảng lỗi theo tầng

| # | Tầng | Lỗi / cơ chế tại a23068428 (file:line) | n trang độc lập | n chapter | Tỉ lệ | Ví dụ | Bằng chứng mắt/pixel | Mức |
|---|---|---|---:|---:|---|---|---|---|
| 1 | Detect/container | Container chỉ được set khi balloon plan thành công: `app/render/balloon_layout.py:496` `plan_balloon_regions`, container gán ở `:618`, áp vào object `app/text_objects.py:353`; plan fail → container=None vĩnh viễn, không fallback phân loại. Hệ quả render frame `region_no_frame` (tip: 189 object/83 trang) | 95/200 trang gate có object dịch container-None (229 object); region_no_frame 83 trang (tip) | 4 | 47,5% trang gate | d04b98ab: 152/581 object dịch container-None trên 48/68 trang; 62826b2f 31 obj/22 trang | Đếm manifest trực tiếp; gate rows after4 frame_source; contact fix5 tile d04 p22/p27 chữ cột hẹp trên art | Nghi ngờ (n≤100), nợ đầu vào lớn nhất |
| 2 | Container/cap | source_cap chỉ có khi balloon plan có cap (`balloon_layout.py:618` cùng plan; `text_objects.py:354-355`); thiếu cap → preferred size rơi về body/band, cap_ratio không đo được | 104/200 trang gate (250 object) | 4 | 52% trang gate | d04b98ab 155 obj; 7e9a22e3 57 obj | Đếm manifest; nhưng gate tip cap_ratio<0,75 chỉ 4 object, size median 31 — hại ant không tương ứng | Phơi nhiễm >100, **không** gọi nghiêm trọng: hại chưa verify |
| 3 | CTD/mask | letters_mask thiếu ở object đã dịch (CTD không cấp mask chữ) | 3/200 trang (4 object) | 2 | 1,5% | 7e9a22e3 1, d04b98ab 3 object | Đếm manifest | Nghi ngờ, nhỏ |
| 4 | Pass 1 | Phân loại kind: speech/shout/narration/thought dịch gần đủ; rỗng story-kind thật chỉ 4 object (scream/SFX-as-speech + 1 narration tên riêng) trên 4 trang; skip có câu đọc được: 0/233 trang trong 4 chapter gate. Mieruko ch1p5 skip-sentence mất thoại là case thật nhưng cơ chế đã đổi (mục 6) | 4/233 | 3 | 1,7% | 628 p41 "GEEH GYAAA", 8c7 p4 "KOOM ksshhh", d04 p12 "KIN HEYWOOD" | Đếm manifest source_read vs translation; eye Decision2 missing 4 trang true (render cũ) | Nghi ngờ |
| 5 | Pass 1.5 | **Chết wiring tại tip**: opt-in `MANGA_PASS15_SAVE` (`app/translation/pass15_save.py:47`) nhưng filter chỉ được đọc qua `getattr(self,"pass15_save_filter",None)` (`app/page_processing.py:567`) và không nơi nào trong app/tests gán thuộc tính đó (grep toàn tip: 1 chỗ đọc, 0 chỗ gán). Bật env một mình = không chạy. SFX/art box vì thế chỉ dựa Pass1 skip_clean | Phơi nhiễm: SFX 293 object/114/233 trang; hại clean-art đã verify: Decision2 clean true chỉ 4 trang | 4 | 48,9% trang có SFX | Live test cũ 10 trang giữ 18/bỏ 10/28 box (quality 90) không tái lập được qua đường app hiện tại | Grep tip + đếm manifest + eye clean severe 4 true/17 FP | Phơi nhiễm >100, hại chưa đủ gate; lỗi wiring là thật |
| 6 | Pass 2 / dịch | Skip-sentence rescue đã sống: `app/translation/reader_first.py:1584-1593` skip ≥3 token/tổng ≥12, không watermark/credit → vào Pass2 kể cả không bubble. Còn hở: skip ngắn <3 token, sfx/title ngoài bubble vẫn terminal (`:1593`); title đọc được giữ pixel + không dịch (`app/ai_mode/chapter_flow.py:181` `_collect_pass1_skip_and_preserve`, title preserve) | Title rỗng: 11/233 trang (11 object); Mieruko dialogue_missing 3/3/2 (trước fix) | 4 | 4,7% | "KAGURABACHI", "ONEPUNCH-MAN", "SPY×FAMILY", "CHAPTER 1: NORMANNI" đều finish_blocker title | Đếm manifest + finish_blockers; Mieruko ch1p5 eye full-res (bubble trống, trước fix) | Nghi ngờ; title là policy OPEN, không tự gọi bug |
| 7 | Dịch (chất lượng/leak) | CJK/URL/EN-heavy trong translation: 0/233 trang cả 4 chapter (heuristic ≥3 EN function-word; CJK regex; URL regex). Translation=source chỉ 7 trang/3 chapter, toàn laugh/tên ("HA HA HA!", "Kunishige Rokuhiro..."). CJK leak Mieruko ch2 id81 đã fix drop-unrepaired (05f0b7d57, ancestor của tip) | 0 leak; 7 eq-source | 3 | 0% / 3,0% | — | Quét toàn bộ 1.457 translation; spot-check ngữ nghĩa Decision2 không chấm dịch — OPEN | Không thấy lỗi; chất lượng ngữ nghĩa chưa có gate |
| 8 | Clean/CTD/LaMa | Residue còn: cleanup_verified=false 62/233 trang, residue_regions 68 region/44 trang (manifest, clean cũ 23–24/12). Cơ chế tại tip: `LEFTOVER_PASSES=0` (`app/page_processing.py:214`) tắt residual reclean + page-leftover rescue; verify chỉ flag (`app/inpaint/cleanup_verification.py:349`, ngưỡng seed_retained≥0,25 ở `:435`), không tự sửa. Clean chỉ chạy box safe_to_inpaint (`page_processing.py:783`) | 44/233 trang residue (manifest); gate tip ghost>200px 24 object/20 trang | 4 | 18,9% trang | d04b98ab residue 43 region/25 trang; Mieruko residue 16/11/12 trước ed3d3a619 | Pixel gate ghost + retained-frac phân loại: ghost>200 phần lớn artifact: tại tip retained>0,5 chỉ 7/24 object/6 trang; eye contact tip: d04 p67/p36 ghost là chính chữ VI/SFX trong mask, nhưng d04 p10 + 7e9 p31 vệt ghost sọc đen làm chữ không đọc được là thật | Nghi ngờ; clean lại 200 trang bằng code tip chưa chạy (OPEN) |
| 9 | Render | Ink ngoài bubble >5% còn 26 object/23 trang tại tip (gate rerun); cơ chế còn lại: outline reject → stored containment chỉ giữ khi cover≥80% letter + bbox≤4,5× (`app/render/_page_renderer_helpers.py:86`, dùng ở `page_renderer.py:626`); compose floor-spill nay flag contained=False (`app/render/composition.py:443`) thay vì clear im lặng; anchor letter-centre (`_page_renderer_helpers.py:65`); mask_overflow flag 90 object/64 trang, review 96 object/65 trang (một phần là flag mới đếm spill cũ im lặng) | 23/200 | 4 | 11,5% trang gate | d04b98ab chiếm 16/26 object outside>5% ở fix5; eye contact tip: 7e9 p51 chữ vượt mép trên/dưới bubble (1.462px ngoài, 36,5%), 628 p26 shout cột đè art/panel (87,3% ngoài), d04 p53 chữ đè tòa nhà, 8c7 p12 đè art quái vật | Pixel gate rerun tip + eye contact sheet gate | Nghi ngờ (n≤100) |
| 10 | Render | Guard chặn sơn: below_readable_floor 2 + low_render_contrast 4 object (fix5, đều d04b98ab) → thoại không sơn/mờ, finish_blocker render_fit | ≤6 trang | 1 | ≤3% | d04 p10/p26 low contrast (finish_blockers manifest) | Gate guards + manifest blockers | Nghi ngờ, nhỏ nhưng mất thoại thật |
| 11 | Render/zero-font | Default font file không tracked (`app/static/fonts/` chỉ có font_catalog.json tại tip) → ZeroFont là lettering mặc định (`app/render/font_metrics.py:36-54` fallback lặng lẽ). Stroke floor đã scale theo cap_h (`app/render/zero_font.py:1041-1047`) sau audit; advance zero-font ~58% font thật (repro cũ) vẫn làm fit lạc quan. Glyph-fused đo trên render cũ 171/1.455 object — chưa đo lại tại tip | Chưa đo tại tip (OPEN) | — | — | Mieruko ch2p9 glyph dính (render cũ, eye full-res trace này: "NHÌN KIA, KHÔNG CÓ G--" còn ghost vệt dưới) | Eye ch2p9; code trace | Nghi ngờ/chưa đủ gate tại tip |
| 12 | Export/finish | Output PNG đủ 233/233 trang, dims khớp manifest 233/233 (đo trực tiếp). Nhưng finish_blockers còn ở 26 trang phân biệt/4 chapter (title 11, low_contrast 11, dialogue_missing 4, preserve_conflict 3, skipped_collision 1, balloon_overset 1, below_floor 1) và export gate chặn khi finish_blocked (`app/routers/export.py:404,631,644`) trừ force | 26/233 trang có blocker | 4 | 11,2% | 628: 8 trang, d04: 9 trang | Đếm manifest + kiểm output file/dims | Nghi ngờ; export không mất trang |
| 13 | Detect (miss) | Dialogue bị detector bỏ sót hoàn toàn không đếm được từ manifest (không có GT). Bằng chứng gián tiếp: Decision2 leftover_orig eye-true 5 trang + missing 4 trang (render cũ, gồm Mieruko ch1p1 "WOW IT'S POURING." nguyên vẹn — eye full-res trace này xác nhận ảnh cũ); verify_cleanup tại tip đã bỏ gate safe_to_inpaint (`cleanup_verification.py:349` comment) nên leftover thành residue flag thay vì vô hình, nhưng LEFTOVER_PASSES=0 nên không reclean | 5–9/240 ảnh render Decision2 | ≥3 | ~2–4% | Mieruko ch1p1, 628 p31 "IT'S A DRAGON", p72 "MY TREASURE..." | Eye Decision2 + full-res ch1p1 | Nghi ngờ; cần chapter mới chạy tip + Decision2 lại |

## Metric artifact đã loại (không tính là lỗi)

- **Ant size≤38**: 1.106/1.457 object trên 189/200 trang — thang manga
  (source_cap median 16px, size median 31). Ant thật theo cap_ratio<0,75
  chỉ 4 object. Ngưỡng tuyệt đối 38 không phân biệt được ở trang ~1.100px.
- **Overflow region >20px**: 225 object/125 trang (tip) — frame=bubble lớn hơn
  cột chữ nguồn là thiết kế; lỗi là ink ngoài bubble (mục 9), không phải ngoài region.
- **Phình ink_h>1,6×letter_h**: 190 object/104 trang (tip) — VI wrap cao hơn cột
  chữ EN trong bubble oval cao; không tự nó là tràn.
- **Ghost bubble >200px**: phần lớn mask chưa verify ôm art/SFX/screentone;
  retained source-dark >0,5 (clean hỏng thật) chỉ ~8 case trong audit đầu vào
  cả manga+webtoon. Eye contact fix5 xác nhận pattern này ở tile manga.
- **Decision2 clean severe**: 17/22 FP (bubble trống sau clean + SFX giữ lại bị
  chấm severity). Chỉ dùng eye-true, không dùng p thô.
- **Overlap ink**: fix5 còn 2 object, eye full-res là halo footprint, không glyph
  chồng glyph (báo cáo ds1214-render-trace).
- **Rotated**: gate manga rotated_render=0/1.457 tại fix5; rotation Mieruko ch1p1/p3
  là render trước 9ad4fbed9 (bỏ rotation fallback cho bubble). Chưa thấy tái phát tại tip.

## Đối chiếu đầu mối cũ → còn sống tại tip?

| Đầu mối | Trạng thái tại a23068428 |
|---|---|
| Ant cột-chữ (Decision2 ant 16/38 trang true) | Cơ chế gốc đã xóa (compose trong bubble outline, 9ad4fbed9 + a6d957890 + de8e13308); cap_ratio<0,75 còn 4 object. Không còn hệ thống |
| Rotated dọc Mieruko | Fallback xoay bubble đã bỏ; gate rotated=0. Chưa tái phát |
| Glyph overlap zero-font | Stroke floor scale theo cap_h đã ship; advance lạc quan + font mặc định thiếu file còn nguyên; chưa đo fused tại tip |
| Leftover EN ngoài box | verify_cleanup bỏ gate safe_to_inpaint → flag được; reclean vẫn tắt (LEFTOVER_PASSES=0) |
| Lost dialogue skip | Skip-sentence vào Pass2; skip ngắn/sfx/title ngoài bubble vẫn terminal |
| Residue Mieruko 16/11/12 | Đo trước ed3d3a619 (screentone stamp fix, kernel 3→1, clamp/flat-fill off); p9 dark 2.046→0px. Chưa clean lại chapter manga nào bằng tip để đếm residue mới |
| Pass1.5 save | Vẫn chết wiring (mục 5) — đầu mối còn sống nguyên vẹn |
| Container/cap thiếu | Còn nguyên (mục 1–2), là nợ đầu vào lớn nhất theo trang |

## Obstacles / OPEN

- Gate rerun tại tip là render trên clean stored 23–24/12, không clean/dịch lại:
  tầng clean/detect/Pass1/Pass2 tại tip chưa có chapter manga mới chạy trọn để đo.
  Cần 1 chapter manga mới qua tip + Decision2 chấm lại mới đóng được mục 4/6/8/13.
- Mieruko full manifest/output mất theo /tmp/part2: không đếm lại được container/
  residue theo trang tại tip; chỉ 7 mẫu + metrics tổng.
- Glyph-fused zero-font chưa đo lại tại tip (cần render-diff CC như manga-measure cũ).
- Chất lượng dịch ngữ nghĩa (xưng hô, sai nghĩa) không có gate số: Decision2 chỉ
  chấm defect hình ảnh; spot-check Mieruko có lỗi ("họ vẫn còn trong phòng thay đồ",
  pronoun flip) nhưng n=1 chapter mẫu, không suy tỉ lệ.
- Local main (c0838d42d) lệch mốc brief (25cd5b8ea): trace này chỉ dùng feat-project
  tip a23068428, không kết luận về main.
- Quota workspace chạm trần đầu buổi (Errno 122), sau đó hở; gate chạy ở /tmp,
  report/JSON/contact ghi vào thư mục đích khi quota cho phép.
- Detector miss (mục 13) không có GT: mọi tỉ lệ detect-recall đều là gián tiếp.

## File evidence

- `manga.md` (file này), `manga.json` (số máy đọc), `manga.csv` (bảng lỗi),
  `contact-gate-tip.jpg` (contact sheet gate rerun tại tip, outlier manga),
  `gate-summary-manga-tip-a230.json` (summary gate rerun).
- Nguồn cũ đối chiếu: `~/workspace/p9-render-gate-20261228/` (gate 693 + INPUT-AUDIT),
  `~/workspace/ds1214-render-trace-20261228/` (fix5), `~/workspace/decision2-manga-audit-20261228/`,
  `~/workspace/translator-project-lama-20261228/part2-project-mangadex/` (Mieruko),
  `~/workspace/mieruko-ch2p9-lama-trace-20261228/` (LaMa ablation).


---

# webtoon.md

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


---

# pipeline.md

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
