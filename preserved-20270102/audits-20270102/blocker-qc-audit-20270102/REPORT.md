# Audit blocker + khâu kiểm tra/QC trong app — 2027-01-02

Lệnh user nguyên văn: “Bạn đào xem có bao nhiêu block với 1 đống khâu kiểm tra vớ vẩn trong app nữa”

Phạm vi: read-only, code `~/workspace/manga-main` nhánh `feat-project`, HEAD `a14df763` (verify lúc audit, cây sạch), đối chiếu 31 job JSON đêm 2027-01-01→02 (Monster's Streamer Star ch14–18 + Pick Me Up, Infinite Gacha ch1–26). Không sửa code, không chạy chapter, không gọi API.

Luật bất biến áp khi phán quyết: SFX và credit preserve nguyên, không dịch SFX, không tính preserve là lỗi; `preserve_conflict`/double-text chỉ đáng tính khi có bằng chứng chữ dịch đè lên art preserve hoặc clean phá art.

## Kết luận trước

- **Blocker: 50 kind / 34 root_kind trên giấy** vào ledger. Trừ dead producer còn **34 kind sống / 28 root sống**. Ở mặc định AI thuần (trừ script-review thủ công + local QC tắt mặc định) còn **31 kind / 25 root**.
- **Khâu kiểm tra: 54 khâu** độc lập trên đường một chapter (download→detect→translate→clean→review→render→finish→export), trong đó 48 chạy thường trực ở mặc định manhwa, 5 tắt/dead mặc định, 1 chỉ khi có manual mask.
- Phán quyết: **GIỮ 40 · HẠ XUỐNG HẬU KIỂM 6 · CẮT 8**.
- Vấn đề chính không phải các khâu tự sửa/rescue — phần lớn là bảo vệ sản phẩm thật. Vấn đề là **tầng đếm blocker ở cuối**: cùng một lỗi bị finish gate (9 kind) + editorial gate (20 kind) + layout view suy lại độc lập, rồi cần thêm một ledger chỉ để khử trùng số đếm của chính chúng.
- Số thật đêm qua: **1.809 unique blockers / 31 chapter** (trung bình 58,4/chapter, 0 chapter sạch), nhưng trước khi dedup app ghi **2.721 lượt nhắc blocker từ 5 nguồn** — **845 lượt (31,1%) là nguồn thứ hai của cùng một lỗi**.
- Thời gian kiểm tra thuần túy đo được (`review` + `finish` stage): **33,0 / 474,8 phút = 7,0%**, trung bình 1,07 phút/chapter. Cắt gate trùng không tiết kiệm trọn 33 phút này (finish còn re-render lát stale + học series memory); phần tiết kiệm chắc chắn là **độ nhiễu report** và vài request/CPU phụ (genre classify 1 request/chapter, background OCR toàn chapter, annulus verify).
- **Có vi phạm luật SFX/credit preserve** ở 3 chỗ rõ: SFX trong bubble preserve vẫn hard-block; `preserve_conflict` không kiểm chứng double-text/clean phá art mà chỉ đo geometry; residue của SFX nguyên vẹn bị tính `retained_ink`. Chi tiết mục 5.

## 1. Phương pháp đếm

- Blocker kind: đếm literal tại nơi sinh (`_blocker(...)` trong `app/editorial_gate.py`, `"kind":` trong `app/manifest_blockers.py`, `_LAYOUT_REASONS` trong `app/routers/render_snapshot.py`, `add(...)` trong `app/blocker_ledger.py`). Không đếm tên counter/report layer (`editorial_blockers`, `render_fit_blockers`, `review_list`… là view, không phải kind).
- Root mapping thật ở `app/blocker_ledger.py:16-37`: `untranslated_object`/`untranslated_story_object`/`dialogue_missing_translation` → `missing_translation`; `post_inpaint_text_residue`/`retained_source_ink` → `retained_ink`; `content_heavy_zero_box`/`chapter_coverage_unchecked` → `coverage_unchecked`; `process_required` → `page_not_processed`; `translation_language_unreviewed` → `translation_language`; 11 layout guard → `render_fit`. Kind không có trong map là root của chính nó.
- Severity: `blocker` (vào `unique_blocker_count`), `policy_pending`, `queue` (`app/blocker_ledger.py:42,59-62,144,157-159`). Chỉ 2 kind không phải blocker: `title_policy_pending` (policy) và `local_qc_pending` (queue).
- Khâu kiểm tra: 1 khâu = 1 điểm quyết định/kiểm tra có trigger và hệ quả riêng trong đường chapter AI/Project. Không đếm từng `if` con, từng blocker kind, retry transport thuần, checkpoint/cache thuần lưu trữ, các lượt model nội bộ của detector (gộp theo chức năng).
- Số liệu đêm qua đo trực tiếp từ job JSON; script tái lập ở phụ lục.

## 2. Toàn bộ loại blocker

| Tầng | Số kind | Root mới cộng thêm |
|---|---:|---:|
| Editorial (`app/editorial_gate.py`, AI finish) | 20 | 18 |
| Finish gate (`app/manifest_blockers.py`) | 9 | +6 |
| Render layout issue_type (`app/routers/render_snapshot.py`) | 14 | +3 (11 map về `render_fit`) |
| Synthetic ledger (stage error/coverage/recovery/local QC) | 7 | +7 |
| **Tổng trên giấy vào ledger** | **50** | **34 root** |
| Trừ dead producer | **34 sống** | **28 root sống** |
| AI thuần mặc định | **31** | **25 root** |

Ngoài ledger: `final_review_stale` chỉ ở export (editorial thành 21 kind/19 root), fallback `render_layout` trong ledger không có producer. Tính cả hai literal lý thuyết: 52 kind/36 root.

### 2.1 Editorial — `app/editorial_gate.py` (đều severity blocker)

| Kind | Nơi sinh | Điều kiện kích hoạt | Root |
|---|---|---|---|
| `auto_restore_unreviewed` | :71 | Auto-restore trong preserve region, reason ≠ `kept_art`, không phải mọi object khớp đều human-review preserve. **Dead producer**: không caller nào truyền `review_reason` | chính nó |
| `content_heavy_zero_box` | :86 | Lát có nội dung nhưng detect 0 box, không preserve region, chưa final-approve (`app/editorial_coverage.py:31-58`) | `coverage_unchecked` |
| `chapter_coverage_unchecked` | :99 | `chapter_coverage_checked is False`, chưa approve đúng render revision | `coverage_unchecked` |
| `chapter_discovered_text` | :101 | Vùng chữ phát hiện thêm ngoài preserve không được object đã dịch/drop phủ ≥80%. **Dead producer**: không nơi set `chapter_unresolved_discovery` | chính nó |
| `promote_missing_object` | :140,150 | Story candidate disposition `promote` đã review nhưng không có live object | chính nó |
| `implicit_drop_without_disposition` | :143,150 | Candidate chỉ có ref `source_missing`, không disposition drop/preserve đã review | chính nó |
| `unaccounted_story_candidate` | :146,150 | Candidate không live object, không drop disposition, ngoài preserve | chính nó |
| `unresolved_cleanup_review` | :202 | Candidate deferred/needs-review, cleanup chưa resolved | chính nó |
| `join_content_unaccounted` | :234 | Object `joined_into` mà target thiếu/inactive/không mang đủ source/translation | chính nó |
| `seam_mirror_unaccounted` | :250 | Seam mirror không có owner sống độc lập hoặc owner không dịch/conflict | chính nó |
| `overlap_drop_unaccounted` | :267 | Duplicate bị drop không có keeper sống phủ region + text trùng | chính nó |
| `translation_language_unreviewed` | :290 | Flag leak ngôn ngữ, script review không current, lọc dòng ngoại ngữ cắt mất phần dịch | `translation_language` |
| `partial_source_missing` | :294 | `partially_missing` và script review không current | chính nó |
| `untranslated_object` | :314 | Disposition `untranslated` + translation rỗng, story-like hoặc box đã clean mất OCR | `missing_translation` |
| `source_read_conflict` | :329 | Có key `source_read_conflict`, script review không current | chính nó |
| `story_object_missing_ocr` | :336 | Không source, không translation, không phải attempted skip/sfx/fragment | chính nó |
| `untranslated_story_object` | :346 | Có source, không translation, story-like | `missing_translation` |
| `script_unreviewed` | :363 | Có source+translation, `script_review_required`/script marker, chưa review. Chỉ editor bật, và bật 1 object là áp cả chapter | chính nó |
| `script_review_stale` | :374 | Đã review nhưng fingerprint source/translation đổi | chính nó |
| `post_inpaint_text_residue` | :469, :498 | `residue_regions` còn unresolved; bản unboxed không có check resolved nào | `retained_ink` |
| `final_review_stale` | :391 | Chỉ export (`require_final_approval=True`), không vào AI ledger (`app/ai_mode/job_finish.py:94` truyền False) | chính nó |

### 2.2 Finish gate — `app/manifest_blockers.py`

| Kind | Nơi sinh | Điều kiện | Root |
|---|---|---|---|
| `render_stale` | :158,166,177,185 | Chưa render / clean mới hơn render / signature stale | chính nó |
| `process_required` | :193 | `page.process_required` | `page_not_processed` |
| `render_fit` | :198, :206 | Có `render_blockers` trên page hoặc `render_skipped_objects` | chính nó |
| `preserve_conflict` | :233 | Active speech object nằm ≥50% trong preserve region; fragment thuần không translation được miễn :224-231 | chính nó |
| `dialogue_missing_translation` | :292 | Bubble evidence hoặc vision kind dialogue/fragment/title-marker, có source, translation rỗng | `missing_translation` |
| `title_policy_pending` | :292 | Như trên nhưng `title_untranslated` — policy, không vào unique count | chính nó |
| `translation_language` | :338 | Re-derive leak theo target lang hoặc stored flag; chỉ miễn `human_reviewed` | chính nó |
| `retained_source_ink` | :383 | Residue còn mực, translation không rỗng, không human-reviewed | `retained_ink` |
| `stage_count_mismatch` | :411 | `expected_page_count` khác cả tổng page lẫn active page | chính nó |

Reason dưới `render_fit`: 14 layout guard + `render_fit_failed` (:40,81) + `render_skipped` (:212) + `render_attempt_cap` (`app/ai_mode/job_rendering.py:311`) + `render_http_error` (`job_rendering.py:324`) = 18 reason literal.

### 2.3 Render layout — `app/routers/render_snapshot.py:20-35`

14 issue_type: `skipped_collision`, `unanchored_glyph`, `balloon_overset`, `placement_unverified`, `placement_ambiguous`, `placement_outside_bounds`, `placement_overset`, `no_visible_ink`, `low_render_contrast`, `invalid_geometry`, `screen_sliver_skipped`, `below_readable_floor`, `below_source_floor`, `uncleaned_source_box`.

**Chỉ `invalid_geometry` còn producer sống** (`app/render/page_renderer.py:429`). 13 guard còn lại chỉ còn nhãn trong render_snapshot, JS editor và test; chỉ sống lại nếu manifest cũ còn persist, hoặc conflict id thiếu issue_type thì mặc định thành `skipped_collision` (`render_snapshot.py:42`). Đêm qua `render_fit_blockers = 0` và `render_layout_blockers = 0` ở cả 31/31 chapter — stack này chạy mà không bắt được gì.

### 2.4 Synthetic ledger — `app/blocker_ledger.py:124-144`

| Kind | Producer | Điều kiện |
|---|---|---|
| `translate_error` | `app/ai_mode/chapter_flow.py:428` | 1 template: skipped-bubble OCR promotion exception |
| `waterfall_blocker` | `app/translation/reader_first.py:404,468,495,527,890,924,931` | 7 template Pass1/Pass2; mỗi message khác nhau = 1 entry |
| `clean_error` | `app/ai_mode/job.py:509-518` | Clean `completed_with_errors`, 1 message/page, cap 50 |
| `qc_error` | `chapter_flow.py:134`, `app/ai_mode/job_seams.py:125` | Local QC exception (env bật) hoặc seam repaint exception |
| `render_error` | `job_rendering.py:165,289,308,317` | 4 template exception render |
| `chapter_coverage_unchecked` | `chapter_flow.py:639,671,742` | Slice sfx-speech-conflict / L1 chưa done / Pass2 thiếu translation |
| `chapter_recovery_pending` | — | **Dead**: chỉ init/reset `[]`, không nơi append |
| `local_qc_pending` | `chapter_flow.py:117,131,135` | Queue, mặc định tắt (`MANGA_LOCAL_REVIEW_CTD=0`) |

Tầng flag phụ nuôi blocker, không tính vào 50 kind: `deferred_reason` 4 kind (`app/detector/kiuyha_segment.py:89,183,423`), residue reason 2 (`app/inpaint/cleanup_verification.py:193,363`), `review_reason` 3, postprocess repair reason 8 (chỉ agent repair), export code 3.


## 3. Toàn bộ khâu kiểm tra trên đường chạy chính (54 khâu)

Phán quyết: **GIỮ** = bảo vệ sản phẩm thật hoặc hành động tự động rõ; **HẠ HẬU KIỂM** = chỉ chạy khi audit/export, không đứng đường chính; **CẮT** = dead/trùng/không hành động.

### 3.1 Ingest / Detect

| # | Khâu (file:line) | Khi nào / mặc định | Tốn | Hành động hay chỉ ghi | Phán quyết |
|---|---|---|---|---|---|
| 1 | Format classifier vision `app/ai_mode/job.py:268`, `app/translation/format_classifier.py:246` | Chỉ `comic_format=auto` | 1 request vision/chapter | Chọn manhwa/manga, fail thì heuristic | **GIỮ** — opt-in, quyết định thật |
| 2 | Slicer safe-cut + text-forbidden rows `app/downloader/slicer.py:37,408` | Download manhwa, bật | CPU/lát | Tránh cắt qua chữ khi chia lát | **GIỮ** |
| 3 | Kiuyha multi-pass + low-score rescue ≤4 box + braille-UI `app/detector/kiuyha_detector.py:251,272` | Detect, bật | Nhiều lượt model CPU/lát, 0 token | Sinh box, vớt box điểm thấp | **GIỮ** — recall là gốc |
| 4 | Fast NMS + gắn bubble mask `kiuyha_detector.py:48,326` | Detect, bật | CPU | Khử box trùng, gắn bằng chứng bubble | **GIỮ** |
| 5 | Shared-seam supplemental detect `app/pipeline.py:447,584` | Manhwa, bật | Thêm detect strip seam | Bổ sung box đường nối lát | **GIỮ** |
| 6 | Fingerprint stale detect/clean `job.py:362,528`, `app/manifest_blockers.py:510` | Detect/clean/resume | Hash + stat | Bỏ qua lát còn hạn, reprocess lát stale | **GIỮ** — tiết kiệm chạy lại |
| 7 | Zero-box content-heavy + detection_issues `app/page_processing.py:979-1002` | Sau clean/lát, bật | CPU rẻ | Chỉ ghi cờ `needs_review`, nuôi coverage blocker | **GIỮ** — rẻ, bắt lát detect hụt toàn bộ |

### 3.2 Translate (Reader-First)

| # | Khâu | Khi nào / mặc định | Tốn | Hành động hay chỉ ghi | Phán quyết |
|---|---|---|---|---|---|
| 8 | Prepare balloons + letter bounds + ensure text_objects `app/ai_mode/job_seams.py:208` | Trước Pass1 + sau clean | CPU | Gộp balloon, chốt bounds render | **GIỮ** |
| 9 | Seam mirrors + xếp hàng repaint `job_seams.py:20` | Manhwa trước Pass1 | CPU | Chống double-text ở seam | **GIỮ** |
| 10 | L0 dedup stitch-core/speck/IoU ≥0,70 `app/translation/types.py:213` | Trước Pass1 | CPU, 0 token | Drop object trùng/vụn | **GIỮ** — nhưng drop phá hủy, dựa hoàn toàn IoU |
| 11 | Ledger cap request + budget `app/ai_mode/chapter_flow.py:288`, `app/translation/pass1_policy.py:23` | Suốt translate | Đếm request | Chặn cứng vượt cap 90–240 request/chapter; budget tiền chỉ warning | **GIỮ** cap; budget là số liệu |
| 12 | Validate Pass1: bỏ id bịa, normalize kind `app/translation/reader_first.py:390,464,535` | Mỗi turn/sheet | CPU | Bỏ row model bịa id | **GIỮ** |
| 13 | Pass1 rescue box sót, crop strip batch 8 `reader_first.py:490` | Sau Pass1 nếu sót | Request vision/batch 8 box | Đọc lại box bị bỏ sót | **GIỮ** — cứu thoại thật |
| 14 | Background OCR mọi box ≥14px + quality gate + promotion `reader_first.py:280`, `app/ocr/quality.py:91` | Song song Pass1, bật | CPU OCR toàn chapter | Promotion cứu bubble bị skip vào Pass2 | **HẠ HẬU KIỂM** — chỉ OCR box bubble skip/trống |
| 15 | Genre classify `reader_first.py:663`, `app/translation/pass2_translate.py:215` | Manhwa+vi+chưa genre | 1 request text/chapter, sample tới 70 dòng | Chọn menu register Pass2 | **CẮT** khỏi mỗi chapter — 1 lần/series đủ (đêm qua 26 request Pick Me Up) |
| 16 | Pass2 resilient: compact + split chunk khi lỗi `pass2_translate.py:149` | Mỗi chunk 30 dòng | Request phát sinh khi lỗi | Tự chia nhỏ cứu chunk | **GIỮ** |
| 17 | Pass2 rescue 2 vòng 12→4 `reader_first.py:893,929` | Sau Pass2 nếu sót | Request text/batch | Dịch lại dòng sót, hết rescue ghi blocker | **GIỮ** |
| 18 | Semantic-cache repair check `reader_first.py:772` | Khi hit cache | CPU | Từ chối serve bản dịch cache lỗi/leak | **GIỮ** |
| 19 | Glossary diacritics enforce `reader_first.py:940` | Sau Pass2 | CPU | Tự sửa dấu tên/thuật ngữ | **GIỮ** |
| 20 | Untranslated-leak check `chapter_flow.py:755` | Ghi translation | CPU | Chỉ gắn cờ `translation_language_issue` | **HẠ HẬU KIỂM** — đang kiểm 3 lần (đây + finish + editorial), giữ 1 |
| 21 | Watermark/art-text/skip-sfx-title policy `chapter_flow.py:583-742` | Sau Pass2 | CPU | Quyết preserve/flag/title-policy | **GIỮ** — tên "hallucination" gây hiểu lầm, thực chất bắt watermark/credit |
| 22 | Collect skip/preserve + parallel clean `pass1_policy.py:136`, `chapter_flow.py:462` | Sau Pass1 | CPU + RAM | Chặn CTD/LaMa đụng SFX/credit/box chưa đọc | **GIỮ** — bảo vệ luật preserve |
| 23 | Seam sync overlap/I-T2/trim/mirror `job_seams.py:168`, `app/translation/seam_overlap.py:102,290` | Sau translate, manhwa | CPU | Tự drop/trim bản dịch trùng seam | **GIỮ** — chống double-text, nhưng là chỗ drop thoại nguy hiểm nhất |
| 24 | Lane circuit-breaker/retry/fallback `app/translation/lane_routing.py:367` | Mọi request AI | Request retry khi lỗi | Failover lane, fail-fast lane chết | **GIỮ** |

### 3.3 Clean

| # | Khâu | Khi nào / mặc định | Tốn | Hành động hay chỉ ghi | Phán quyết |
|---|---|---|---|---|---|
| 25 | Pass1.5 save filter `app/translation/pass15_save.py:61,169`, `job.py:426` | **Mặc định TẮT** (`MANGA_PASS15_SAVE` trống) | Khi bật: 1 request vision/lát | Model chọn box đáng clean | **CẮT** — trùng kind Pass1 đã phân loại; tắt mặc định = dead code có dây |
| 26 | Deferred CTD segment + display-split/fragment defer `app/detector/kiuyha_segment.py:41,122,256` | Clean, bật | CTD CPU/lát | Sinh letters mask; không mask thì defer | **GIỮ** — gốc chất lượng clean |
| 27 | Preserve/skip exclusion + preserve-ink attach `app/page_processing.py:630,920` | Clean, bật | CPU | Không inpaint vùng preserve | **GIỮ** |
| 28 | Inpaint router smart-fill/screentone/LaMa + rim guard `app/inpaint/lama_inpainter.py:139,510` | Clean, bật | LaMa CPU/lát | Chọn cách tẩy theo nền, bảo vệ viền bubble | **GIỮ** |
| 29 | Hybrid AI inpaint `app/inpaint/api_inpaint.py:55` | **Mặc định TẮT** | Khi bật tối đa 3 call ảnh/chapter | Tẩy model ảnh vùng khó | **GIỮ** dạng opt-in — tắt thì không tốn |
| 30 | Verify-cleanup in-box retained ink `app/inpaint/cleanup_verification.py:116` | Cuối clean/lát | CPU so raw/clean | Chỉ ghi `residue_regions`, nuôi rescue #39 + blocker | **GIỮ** — bằng chứng mực sót rẻ |
| 31 | Annulus outside-box verify `cleanup_verification.py:201-368` | Cuối clean/lát | CPU, ~170 dòng logic 4 phía | Chỉ ghi cờ, không repaint | **HẠ HẬU KIỂM** — lịch sử false-positive dài, chỉ chạy khi seed chạm mép thật |
| 32 | Manual mask/restore/AI-repaint layers `page_processing.py:326` | Chỉ khi có file manual | LaMa khi có mask | Áp sửa tay editor | **GIỮ** — đường editor |
| 33 | Stale processing-state discard `app/pipeline.py:462,688` | Commit clean | So snapshot | Hủy output clean stale | **GIỮ** |
| 34 | `screen()` art-screen `pipeline.py:694`, `page_processing.py:790` | **Dead** — mọi caller truyền `None` | 0 | Không bao giờ chạy | **CẮT** — dead code thuần |

### 3.4 Review stage

| # | Khâu | Khi nào / mặc định | Tốn | Hành động hay chỉ ghi | Phán quyết |
|---|---|---|---|---|---|
| 35 | Apply pending seam repaints `job_seams.py:91`, `chapter_flow.py:60` | Đầu review, manhwa | Repaint CPU/lát có queue | Xóa mực seam trùng trên clean | **GIỮ** — việc thật duy nhất của review mặc định |
| 36 | Local CTD review `chapter_flow.py:57-67`, `job.py:684` | **Mặc định TẮT** (`MANGA_LOCAL_REVIEW_CTD=0`) | Khi bật CTD/lát; comment code tự nhận ~7–8 phút/chapter | Repaint 1 lần rồi verify | **CẮT** — trùng #30 + #39; chính code đã tắt vì chậm |

### 3.5 Render

| # | Khâu | Khi nào / mặc định | Tốn | Hành động hay chỉ ghi | Phán quyết |
|---|---|---|---|---|---|
| 37 | Settle blanks stamp `job_seams.py:233` | Đầu render | CPU | Chỉ đóng dấu để gate sau đếm | **HẠ HẬU KIỂM** — gate tự suy được từ translation rỗng |
| 38 | Needs-render signature + checkpoint + attempt cap 4 `app/ai_mode/job_rendering.py:22,25,191` | Render | Hash/stat + manifest I/O | Bỏ qua lát đã render đúng, chặn vòng vô hạn | **GIỮ** |
| 39 | Pre-render clean rescue `app/inpaint/clean_rescue.py:20`, `job_rendering.py:188` | Trước render/lát bẩn | Đo CPU/lát + LaMa khi cứu | Tự tẩy lại vùng còn mực dưới bản dịch | **GIỮ** — hành động thật; nhưng là lần đo mực thứ 3 |
| 40 | Render-commit validation 409 `app/routers/render_commit.py:143` | Mỗi render | CPU | Chặn render trạng thái sai | **GIỮ** |
| 41 | Font resolve + glyph `drawable()` `app/render/page_renderer.py:446` | Mỗi render | CPU/lát | Chọn font; glyph không vẽ được thì skip im lặng, không blocker | **GIỮ** — nhưng lỗ surface: thoại mất không dấu vết |
| 42 | Fit binary-search + contrast/stroke `page_renderer.py:240,298` | Mỗi object | CPU | Tự shrink tới 8px, chỉnh tương phản | **GIỮ** — nhưng overset không sinh blocker, chữ 8px vẫn "clear" |
| 43 | Verdict/layout-conflict stack `app/routers/render_snapshot.py:21,368`, `app/manifest_blockers.py:13` | Mỗi render | CPU | Ghi layout conflict/render-fit | **CẮT** phần vestigial — 11 fit-guard + 14 layout-reason, renderer chỉ còn sinh `invalid_geometry` |
| 44 | Global-seam group render `job_rendering.py:69` | Manhwa | Render theo nhóm | Vẽ seam một lần, chia pixel | **GIỮ** |

### 3.6 Finish / Export — tầng đếm blocker

| # | Khâu | Khi nào / mặc định | Tốn | Hành động hay chỉ ghi | Phán quyết |
|---|---|---|---|---|---|
| 45 | Enforce finish gate: re-render lát stale 1 vòng `app/manifest_blockers.py:429`, `app/ai_mode/job_finish.py:58` | Finish | Render lại lát stale | Tự sửa render cũ | **GIỮ** |
| 46 | Finish blockers 9 kind `manifest_blockers.py:143,400` | Finish | CPU quét manifest | Chỉ ghi; chặn trạng thái sạch/export/học memory | **GIỮ** làm gate duy nhất |
| 47 | Editorial preflight 20 kind `app/editorial_gate.py:39`, gọi `job_finish.py:95` | Finish | CPU quét manifest lần 2 | Chỉ ghi; trùng missing/language/residue/coverage với #46 | **CẮT** bản trùng — hợp nhất vào #46, giữ kind riêng thật (join/seam/overlap accounting, unaccounted candidate) |
| 48 | Layout conflict reviews `render_snapshot.py:38`, `job_finish.py:87` | Finish | Đọc lại field đã ghi | View của render_fit ở #46 | **CẮT** — view trùng |
| 49 | Coverage record + unchecked slices `app/editorial_coverage.py:67`, `chapter_flow.py:207,860` | Translate + finish | Ghi manifest | Chỉ ghi trạng thái lát chưa kiểm | **HẠ HẬU KIỂM** — gộp vào gate #46 |
| 50 | Blocker ledger dedup `app/blocker_ledger.py:56`, `job_finish.py:112` | Finish | CPU | Chỉ đếm — tồn tại vì #46+#47+#48 đếm trùng nhau | **CẮT** khi hợp nhất gate; ledger là thuốc cho bệnh tự gây |
| 51 | Report-has-blockers → `completed_with_blockers` `job.py:761,937` | Cuối job | CPU rẻ | Gắn nhãn trạng thái | **GIỮ** |
| 52 | Series-memory defer gate `job_finish.py:145` | Finish | CPU | Chặn học glossary/cast khi còn blocker | **GIỮ** — bảo vệ chapter sau |
| 53 | Export gate 409 `app/routers/export.py:64,388` | Khi export | Quét manifest lần nữa | Chặn export thật, `force` bypass | **GIỮ** — hậu kiểm đúng chỗ, chỉ cần 1 preflight sau hợp nhất |
| 54 | Prompt-cache/request-ledger report merge `job_finish.py:120-135` | Finish | CPU | Chỉ sản xuất số token/cache | **HẠ HẬU KIỂM** — đo khi audit, không cần mọi chapter |

### 3.7 Dead / không surface ngoài 54 khâu

- **Visual QC**: `app/routers/visual_qc.py` (709 dòng) chỉ có endpoint settings/key/model-list — không có endpoint QC nào. Tên gây hiểu lầm là có khâu kiểm tra ảnh.
- **Postprocess repair agent**: `postprocess_tools.py` + `postprocess_compare.py` + `postprocess_audit_routing.py` (~2.100 dòng) chỉ gọi từ `app/agent/app_bridge.py:333,550`, không nằm đường chapter AI/Project.
- **Script/final review**: chỉ khi editor bật cờ (`app/routers/editor.py:237,263`), mặc định không chạy; bật 1 object áp cả chapter.
- **`chapter_discovered_text`**, **`auto_restore_unreviewed`**, **13/14 layout guard**, **`chapter_recovery_pending`**, **`chapter_billing_blocker`**: dead producer, consumer còn sống nên manifest cũ vẫn kích hoạt được.
- **Di sản waterfall**: `applied_fixes={}`, `peek_pages=[]`, `review_sheets=0` luôn rỗng/0 nhưng vẫn surface trong report như thể có L5 fix/review sheet.
- **Counter chết**: `qc_flagged`/`review_flags`/`unreadable` init 0 không nơi tăng (`job.py:154-155`); `chapter_budget_exceeded` luôn bị set False (`chapter_flow.py:939`); `non_story_pages` tính xong không dùng; setting `polish` không ai đọc.
- **Lỗ surface ngược**: glyph không vẽ được (#41) và fit shrink 8px (#42) làm mất thoại/chữ tí hon mà không blocker nào ghi — trong khi tầng đếm ở finish lại đếm một lỗi tới 3 lần.

## 4. Chồng chéo: một lỗi bị đếm mấy lần

Ledger (`app/blocker_ledger.py:45-53,105-144`) gộp theo `(page, object-or-box, root, reason-if-no-object)`. Gộp đúng các cặp editorial+finish cùng object/root. Nhưng còn các lỗ:

1. **Counter report vẫn chồng nhau, chỉ `unique_blocker_count` mới dedup** (`job_finish.py:90-117`): `editorial_blockers`, `len(finish_blockers)`, `render_fit_blockers` (tập con của finish), `render_layout_blockers`, 5 list stage error, `review_list`. Cộng các counter này là đếm trùng 2–4 lần.
2. **Box-only vs object không gộp**: candidate editorial chỉ có `box_id`, finish chỉ có `object_id`, root khác nhau (`unaccounted_story_candidate` vs `missing_translation`) → cùng một vùng chữ thành 2 root. Ledger không có mapping box→object.
3. **Stage error không link page/object** (page=None, key = nguyên message): không bao giờ gộp được với root mà nó gây ra, luôn cộng thêm vào unique. Cùng lỗi gốc khác số lát trong message = nhiều entry.
4. **Dây chuyền tự sinh**: Pass2 thiếu translation → `waterfall_blocker` (aggregate) + `missing_translation`/object + `coverage_unchecked`/page + object restore raw vào preserve region (`chapter_flow.py:738-742`) → thêm `preserve_conflict`. Một thoại mất = tới 4 root unique. Clean fail 1 page tương tự: `clean_error` + `page_not_processed` + `render_stale` + editorial candidate.
5. **Render fit 4 view**: layout detail + finish `render_fit` + counter + `review_list`; export lại chặn 3 cổng tuần tự trên cùng vấn đề (`app/routers/export.py:64-88,396-412`), cổng đầu che cổng sau.
6. **Title rò severity**: finish là policy_pending, editorial vẫn hard-block cùng object bằng `untranslated_story_object` (semantic `title` là story-like) → ledger giữ 2 entry. `finish_blocked` và series-memory defer cũng không loại policy như export/status.
7. **Exemption không nhất quán**: `translation_language` editorial miễn khi script review current, finish chỉ miễn `human_reviewed`; residue editorial miễn preserve disposition, finish chỉ miễn human-reviewed + đòi translation. Qua cổng này vẫn dính cổng kia.
8. **Resume carry stage error** qua checkpoint (`app/ai_mode/checkpoint.py:390`, `job.py:844-849`): lỗi cũ sống qua resume, cộng với root hiện tại dù đã fix một phần.
9. **Collapse ngược (đếm thiếu)**: unboxed residue và `chapter_discovered_text` không có id trong ledger key → mọi region cùng page gộp thành 1 entry.

## 5. Đối chiếu luật SFX/credit preserve — có vi phạm

Đúng luật: SFX/title art ngoài bubble được stamp preserve + editorial_reviewed (`chapter_flow.py:664-665`), miễn ở cả hai gate; credit/watermark strict (whole-read regex, `app/region_policy.py:96-134`) miễn ở editorial, finish và preserve_conflict.

Vi phạm / lệch luật:

1. **Bubble SFX preserve vẫn hard-block**: SFX trong bubble không được stamp preserve, bị gắn `i_t3_skipped_bubble` (`chapter_flow.py:653-656`) → finish `dialogue_missing_translation` + editorial `untranslated_story_object` (vision `sfx` là story-like). Preserve nguyên bị tính lỗi, không cần double-text hay clean phá art.
2. **`preserve_conflict` không kiểm chứng double-text/clean phá art**: chỉ cần geometry ≥50% trong preserve + "active speech" (`app/region_policy.py:145-182`). Renderer thực tế không vẽ object trong preserve region (`app/routers/render_snapshot.py:297-305`), nên blocker này đo nguy cơ thoại bị nuốt, không đo chữ dịch đè art. Object inactive (joined/seam/overlap) cũng không bị skip → đếm thêm. Ngược lại double-text thật ngoài preserve region không có kind riêng.
3. **Residue của SFX nguyên vẹn bị tính retained ink**: `verify_cleanup` chỉ loại preserve region, không loại SFX/credit disposition (`app/inpaint/cleanup_verification.py:137-146`, comment tự nhận "preserved SFX/art is flagged at most"). Unboxed residue không có check resolved; finish chỉ miễn human-reviewed.
4. **Candidate semantic `sfx`** không live object/disposition/preserve region → `unaccounted_story_candidate` + có thể `unresolved_cleanup_review`. SFX chưa ai stamp preserve thì mặc định là lỗi.
5. **Credit không strict** (dài >96 ký tự, format lạ) vẫn dính editorial untranslated; readable title dính cả policy lẫn hard missing.
6. **Postprocess repair flag** `missing_translation` (`postprocess_compare.py:943-959`) cố ý tính cả SFX preserve chưa human-reviewed là thiếu dịch — không vào ledger nhưng lái vòng repair của agent.

## 6. Số liệu thật đêm 2027-01-01→02 (đo từ 31 job JSON)

31/31 chapter `completed_with_blockers`, `finish_blocked=True` cả 31/31, 0 chapter sạch.

### 6.1 Blockers theo root_kind

Tổng root_kind = `unique_blocker_count` ở mọi cấp gộp (đã verify); `len(blocker_ledger) = unique + policy_pending` cả 31 chapter.

| root_kind | Tổng | % unique | TB/chapter | Monster 5ch (TB) | Pick Me Up 26ch (TB) | Số chapter có |
|---|---:|---:|---:|---:|---:|---:|
| missing_translation | 906 | 50,1% | 29,2 | 238 (47,6) | 668 (25,7) | 31/31 |
| preserve_conflict | 355 | 19,6% | 11,5 | 151 (30,2) | 204 (7,8) | 30/31 |
| retained_ink | 321 | 17,7% | 10,4 | 113 (22,6) | 208 (8,0) | 31/31 |
| coverage_unchecked | 143 | 7,9% | 4,6 | 67 (13,4) | 76 (2,9) | 29/31 |
| waterfall_blocker | 34 | 1,9% | 1,1 | 4 (0,8) | 30 (1,2) | 24/31 |
| page_not_processed | 18 | 1,0% | 0,6 | 4 (0,8) | 14 (0,5) | 11/31 |
| translation_language | 14 | 0,8% | 0,5 | 4 (0,8) | 10 (0,4) | 6/31 |
| render_error | 7 | 0,4% | 0,2 | 4 (0,8) | 3 (0,1) | 5/31 |
| render_stale | 7 | 0,4% | 0,2 | 4 (0,8) | 3 (0,1) | 5/31 |
| overlap_drop_unaccounted | 4 | 0,2% | 0,1 | 0 | 4 (0,2) | 3/31 |
| **Tổng unique** | **1.809** | 100% | **58,4** | **589 (117,8)** | **1.220 (46,9)** | |

Ngoài unique còn 67 `title_policy_pending` — đã loại khỏi unique đúng luật, nhưng vẫn nằm trong list `finish_blockers` làm list đó phình thêm 67.

`preserve_conflict` 355 cái reason duy nhất `speech_object_inside_preserve_region`; JSON không cho biết preserve region là SFX/credit hay vùng dialogue bị nuốt, nên không trừ khỏi số lỗi và không kết luận false positive từ JSON — nhưng theo mục 5, code sinh kind này không kiểm chứng double-text/clean phá art, nên đây là nhóm đáng triage bằng ảnh nhất.

### 6.2 Chồng chéo đo được

- Trước dedup: **2.721 lượt nhắc** từ 5 nguồn (`finish` 1.688, `editorial` 953, `coverage` 39, `waterfall` 34, `render_errors` 7) → 1.876 ledger entries (1.809 blocker + 67 policy). **845 lượt (31,1%) là nguồn thứ hai của cùng một lỗi.**
- `retained_ink` bị đếm 2 nguồn **321/321 (100%)**: editorial gọi `post_inpaint_text_residue`, finish gọi `retained_source_ink`, cùng object.
- `missing_translation`: 485/906 bị cả editorial lẫn finish bắt; 421 chỉ finish bắt.
- `coverage_unchecked` 143 = 104 content-heavy zero-box + 39 lát chưa check (39 lát bị cả coverage lẫn editorial ghi).
- **7 lát bị đếm 3 lần**: cùng page dính `page_not_processed` + `render_stale` + `render_error` → 21 blockers cho 7 lát, thừa 14.
- Tổng cộng đêm qua app dùng **10 root_kind, 15 ledger kind, 6 editorial kind, 7 finish kind, 5 nguồn** sinh blocker — tức phần lớn 50 kind trên giấy không xuất hiện, nhưng 5 nguồn vẫn chồng nhau.

### 6.3 Thời gian từng stage (`stages[].elapsed_s`, đo thật)

Tổng stage 474,8 phút ≈ wall created→updated 475,0 phút.

| Stage | Tổng phút | % | TB/chapter | Median/chapter |
|---|---:|---:|---:|---:|
| detect | 70,6 | 14,9% | 2,28 | 1,98 |
| translate | 104,8 | 22,1% | 3,38 | 3,34 |
| clean | 104,5 | 22,0% | 3,37 | 3,48 |
| review | 7,0 | 1,5% | 0,23 | 0,01 |
| render | 161,8 | 34,1% | 5,22 | 4,25 |
| finish | 26,0 | 5,5% | 0,84 | 0,15 |

Lưu ý: 4 chapter có stage gần 0 giây kiểu checkpoint/resume nên detect/clean bị understated. Review bimodal: 17/31 chapter ≤0,6s (`seam_only_fast` cả 31, `review_sheets=0` cả 31), 6 chapter >30s chiếm 4,76/7,03 phút. Finish bimodal: 15 chapter >30s (tới 174,4s) chiếm 24,25/26,0 phút; JSON không có breakdown substep của finish nên không kết luận được finish dài đang làm gì từ JSON — cần trace code/log nếu muốn cắt đúng chỗ. Kiểm tra nhúng trong detect/translate/clean/render cũng không tách được thời gian riêng từ JSON.

### 6.4 Khâu chạy mà ra 0 cả 31 chapter

`render_fit_blockers`, `render_layout_blockers`, `qc_flagged`, `qc_errors`, `review_flags`, `review_list`, `review_sheets`, `repainted_regions`, `repaint_retried`, `clean_rescue_ai`, `restored_regions`, `residue_left`, `balloon_objects_merged`, `duplicated_leading_trimmed`, `translate_errors`, `clean_errors`, `chapter_local_qc_pending`, `chapter_recovery_pending`, `qc_queue_count`, waterfall `peek_pages`, `l5_fixes` — tất cả tổng = 0. Đáng ngờ nhất: `residue_left=0` trong khi retained_ink = 321; `qc_*=0` trong khi review vẫn tốn 7 phút.

Ngược lại check có bắt việc thật (không thành blocker): `hallucinations_blocked` 74, `clean_rescue_lama` 36, `seam_repaints_applied` 30, `i_t2_dropped` 11, `overlaps_dropped` 7, `geometry_fragments_dropped` 3.

Bất nhất nội bộ JSON: 14 chapter có chuỗi "Pass 1: N box(es) unreadable/missing after rescue" nhưng field `pass1_missing_after_rescue=0` cả 31 chapter, recall 1,0. Waterfall 34 entries là 105 item gốc (41 box Pass1 + 64 line Pass2) nén lại. `translated` tổng 4.110 so với 1.809 unique = 44 unique/100 translated (Monster 90,6%, Pick Me Up 35,3%); 1.953 lát → 0,93 unique/lát.

## 7. Danh sách cắt đề xuất (chờ user phán, chưa sửa code)

### Cắt ngay, không mất bảo vệ
1. #25 Pass1.5 save filter — trùng kind Pass1, tắt mặc định.
2. #34 `screen()` — dead code thuần.
3. #36 Local CTD review — trùng #30 + #39, code tự tắt vì chậm ~7–8 phút/chapter khi bật.
4. #43 Render guard stack vestigial — 13/14 guard dead producer, đêm qua bắt 0.
5. #15 Genre classify mỗi chapter → 1 lần/series (tiết kiệm đo được: 1 request/chapter; đêm qua 26 request riêng Pick Me Up).

### Cắt có điều kiện hợp nhất gate
6. #47 Editorial preflight bản trùng + #48 layout view + #50 ledger dedup → giữ #46 finish gate làm gate duy nhất, chuyển kind riêng thật của editorial (join/seam/overlap accounting, unaccounted candidate) vào đó. Tiết kiệm đo được: bỏ 845 lượt nhắc trùng (31,1% lượt nhắc), report chỉ còn một nguồn số.
7. Sửa 3 vi phạm luật preserve ở mục 5 (bubble SFX, preserve_conflict theo bằng chứng double-text/clean phá art, residue SFX nguyên vẹn) — phần này giảm unique count thật, không chỉ giảm lượt nhắc; mức giảm cần triage ảnh mới đo được, không ước bừa.

### Hạ xuống hậu kiểm
8. #14 Background OCR toàn chapter → chỉ box bubble skip/trống.
9. #20 Leak check 3 lần → 1 lần ở finish gate.
10. #31 Annulus verify → chỉ khi seed chạm mép thật.
11. #37 Settle blanks stamp, #49 coverage record tiền trạm, #54 token/cache report merge → gộp vào gate/audit khi cần.

### Giữ trên đường chính
Rescue Pass1/Pass2, skip/preserve, verify-cleanup in-box, pre-render rescue, finish re-render lát stale, export gate, series-memory defer, render-commit validation, seam sync/repaint, lane failover, cap request. Đây là bảo vệ sản phẩm thật: output thiếu trang, render stale, mất thoại chính, double-text ở seam.

### Ước tính tiết kiệm (phân biệt đo thật vs ước tính)
- **Đo thật**: review+finish = 33,0 phút/31 chapter (1,07 phút/chapter, 7,0% stage time) — đây là trần trên của phần kiểm tra thuần túy tách được, không phải số sẽ tiết kiệm trọn. Genre classify = 1 request/chapter. Lượt nhắc trùng = 845/2.721 (31,1%).
- **Ước tính**: hợp nhất gate + hạ hậu kiểm tiết kiệm khoảng 0,3–0,7 phút/chapter thời gian finish/review và gần như toàn bộ độ nhiễu counter chồng nhau; unique blocker count chỉ giảm đáng kể nếu sửa thêm vi phạm luật preserve + dây chuyền stage-error (mục 4.3–4.4), mức giảm chưa đo được nếu chưa triage ảnh từng box.

## Phụ lục: script tái lập số liệu JSON (read-only)

```python
import json, collections, statistics
files = ([("Monster", n, f"/home/hatch/workspace/project-monster-streamer-star-20261231/job-ch{n}.json") for n in range(14, 19)]
       + [("Pick", n, f"/home/hatch/workspace/project-pick-me-up-20270101/job-ch{n}.json") for n in range(1, 27)])
data = []
for s, n, p in files:
    d = json.load(open(p)); d["_s"], d["_ch"] = s, n; data.append(d)

def agg(sub, label):
    R = [d["report"] for d in sub]; uniq = sum(r["unique_blocker_count"] for r in R)
    print(label, "n=", len(sub), "unique=", uniq, "avg/ch=", round(uniq/len(sub), 2),
          "ledger=", sum(len(r["blocker_ledger"]) for r in R),
          "policy=", sum(r["policy_pending_count"] for r in R),
          "editorial=", sum(r["editorial_blockers"] for r in R),
          "finish_list=", sum(len(r["finish_blockers"]) for r in R),
          "translated=", sum(r["translated"] for r in R),
          "fit=", sum(r["render_fit_blockers"] for r in R),
          "layout=", sum(r["render_layout_blockers"] for r in R),
          "waterfall=", sum(len(r["waterfall_blockers"]) for r in R))
    root = collections.Counter()
    for r in R: root.update(r["blockers_by_root_kind"])
    for k, v in root.most_common():
        print(f"  {k}: {v} avg/ch {v/len(sub):.2f} {100*v/uniq:.1f}%")
    combo = collections.Counter(tuple(sorted(e["sources"])) for r in R for e in r["blocker_ledger"])
    print("  source combos:", dict(combo.most_common()))
    print("  mentions:", sum(len(e["sources"]) for r in R for e in r["blocker_ledger"]))
    st = collections.Counter(); vals = collections.defaultdict(list)
    for d in sub:
        for x in d["stages"]:
            st[x["key"]] += x["elapsed_s"]; vals[x["key"]].append(x["elapsed_s"])
    tot = sum(st.values())
    for k in ["download","detect","translate","clean","review","render","finish"]:
        print(f"  {k}: {st[k]/60:.1f}min {100*st[k]/tot:.1f}% avg/ch {st[k]/len(sub)/60:.2f}min median {statistics.median(vals[k])/60:.2f}min")

agg([d for d in data if d["_s"]=="Monster"], "Monster ch14-18")
agg([d for d in data if d["_s"]=="Pick"], "PickMeUp ch1-26")
agg(data, "TOTAL 31")
```
