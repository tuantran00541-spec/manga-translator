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
