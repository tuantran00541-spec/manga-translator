# REPORT ch9 gate — Academy Veteran Chapter 9 (`07528cdd`)

Ngày: 2026-12-30 UTC. Không chạy ch10. Không commit/push. Disk trống 56G suốt lượt (không phải dọn).

## Verdict

**Tính năng Project session xuyên chapter ĐẠT.** Ch9 append thẳng vào session
ch8: không epoch reset, không cold reset, không nhân đôi segment, cache leo
77,4% (translate) — cao hơn ch8 64,7% và ch7 49,9%. **Mở ch10 được về mặt
pipeline/session.** Ch9 chưa sạch để xuất bản: SFX display lớn vẫn preserve
glyph Hàn ở vài trang, ghost/ant-text còn lọt — cùng giới hạn upstream
mask/inpaint đã biết từ ch5–ch8, không phải regression của session.

## Session append xuyên chapter (mục tiêu check chính)

Snapshot trước/sau: `session-before-ch9.json` / `session-after-ch9.json`.

- Generation **2 → 2**, lane_generation 1 → 1, compact_generation 1,
  compactions 1 → 1. Header byte-identical (kể cả `pass2_menu_hash`
  e7f69fc8, genre bible vẫn `sports-game` — fix genre-drift ch8 giữ được),
  compact_text không đổi. Server log: 33 dòng `cache_epoch` đều `epoch:1`,
  không dòng cold-reset/header-changed nào.
- Pass1 turns **29 → 53** (+24 ch9), Pass2 turns **7 → 15** (+8 ch9);
  prefix ch8 **byte-identical** ở cả hai lane (so trực tiếp list turn
  snapshot trước/sau). Chapters [Chapter 8] → [Chapter 8, Chapter 9],
  chapter_keys thêm `c9a0aa00782e`, không trùng.
- Request đầu ch9 Pass1 có **60 messages** (= system + 29 turn ch8 ×2 +
  user mới), tăng +2 mỗi turn tới 106; Pass2 bắt đầu 16 messages
  (= system + 7 turn ch8 ×2 + user mới) tới 30. Đây là append thật,
  không phải replay/compact lại.
- Cache per-request: nguội ở seq 1–2 (0%, provider cache đã evict qua đêm/
  đổi chapter — prefix vẫn nguyên), từ seq 3 leo 73,7% → 83,6%, sau proxy
  error seq 15 đạt 99,6%; một lần tụt 0% ở seq 16 rồi hồi 63,3% → 85–90,8%
  cuối Pass1. Pass2 nguội seq 31 (0%, lane text riêng) rồi 87,7% → 94,3%.
  Không có pattern tụt về 0 sau request đầu như cold-reset.

## Job / số liệu

- Job `e7da5178e124422fa0cafe00c3ce08c1`, `completed_with_blockers`,
  wall 5653s, 74/74 slice (23 ảnh nguồn). Stage: download 0,1s,
  detect 608,2s, translate 2065,7s, clean 965,7s, review 869,7s,
  render 945,9s, finish 159,6s. Review/render nhanh hơn hẳn ch8
  (2500s/3771s) — ch8 đúng là contention bất thường.
- Blockers unique=93 — retained_ink 43, missing_translation 21,
  preserve_conflict 12, render_fit 10, coverage_unchecked 3,
  page_not_processed 2, qc_error 1, story_object_missing_ocr 1;
  policy_pending=1, qc_queue=33. Render blockers manifest:
  uncleaned_source_box 7 (p39, p41, p48, p53, p60, p64, p71),
  low_render_contrast 3 (p0, p33, p66).
- Manifest: 74 slice, 312 box/object; vision_kind speech 130, sfx 38,
  fragment 34, narration 28, None 26, skip 18, thought 15, ui 11,
  shout 7, title 5. Mask: text_segmenter 232, kiuyha_fast 68,
  closed_flat_island 9, border_protected_display 3.
  cleanup_verified False 32/74. Translated 219/219, errors 0.
- Request: 39 start / 33 end / 6 error (toàn bộ ProxyError, dưới).
  End: pass1 24, pass2 8, text_other (memory) 1. Prompt 845.171,
  cached 651.520, **cache hit 77,1% tổng / 77,4% translate**
  (pass1 74,7%, pass2 83,1%), completion 60.205, **cost unknown**
  (usage không có field cost; job `cost_usd: null`, 38 unknown-cost request).
  So sánh: ch8 64,7%, ch7 49,9% — session append xuyên chapter cho cache
  tốt hơn cả hai chương trước dù prompt dài hơn (history ch8+ch9).
- Memory chapter đã cập nhật (`memory_chapter_after_ch9.md`).

### Per-request (ledger-external, chapter 9)

| seq | stage | msgs | prompt | cached | uncached | hit |
|---|---|---|---|---|---|---|
| 1 | pass1 | 60 | 16,124 | 0 | 16,124 | 0.0% |
| 2 | pass1 | 62 | 16,878 | 0 | 16,878 | 0.0% |
| 3 | pass1 | 64 | 18,055 | 13,312 | 4,743 | 73.7% |
| 4 | pass1 | 66 | 18,486 | 14,336 | 4,150 | 77.6% |
| 5 | pass1 | 68 | 19,021 | 15,104 | 3,917 | 79.4% |
| 6 | pass1 | 70 | 19,475 | 15,360 | 4,115 | 78.9% |
| 7 | pass1 | 72 | 19,976 | 15,872 | 4,104 | 79.5% |
| 8 | pass1 | 74 | 20,676 | 16,384 | 4,292 | 79.2% |
| 9 | pass1 | 76 | 21,591 | 17,152 | 4,439 | 79.4% |
| 10 | pass1 | 78 | 22,344 | 17,664 | 4,680 | 79.1% |
| 11 | pass1 | 80 | 23,124 | 18,688 | 4,436 | 80.8% |
| 12 | pass1 | 82 | 23,636 | 19,456 | 4,180 | 82.3% |
| 13 | pass1 | 84 | 24,189 | 20,224 | 3,965 | 83.6% |
| 14 | pass1 ERROR ProxyError | 86 | – | – | – | 274s |
| 15 | pass1 | 86 | 24,681 | 24,576 | 105 | 99.6% |
| 16 | pass1 | 88 | 25,286 | 0 | 25,286 | 0.0% |
| 17 | pass1 | 90 | 25,879 | 16,384 | 9,495 | 63.3% |
| 18 | pass1 ERROR ProxyError | 92 | – | – | – | 273s |
| 19 | pass1 ERROR ProxyError | 92 | – | – | – | 274s |
| 20 | pass1 ERROR ProxyError | 92 | – | – | – | 296s |
| 21 | pass1 ERROR ProxyError | 92 | – | – | – | 273s |
| 22 | pass1 ERROR ProxyError | 92 | – | – | – | 274s |
| 23 | pass1 | 92 | 26,260 | 26,112 | 148 | 99.4% |
| 24 | pass1 | 94 | 26,838 | 23,040 | 3,798 | 85.8% |
| 25 | pass1 | 96 | 27,528 | 23,296 | 4,232 | 84.6% |
| 26 | pass1 | 98 | 28,151 | 23,808 | 4,343 | 84.6% |
| 27 | pass1 | 100 | 28,949 | 24,576 | 4,373 | 84.9% |
| 28 | pass1 | 102 | 29,681 | 25,088 | 4,593 | 84.5% |
| 29 | pass1 | 104 | 30,031 | 25,856 | 4,175 | 86.1% |
| 30 | pass1 | 106 | 29,330 | 26,624 | 2,706 | 90.8% |
| 31 | pass2 | 16 | 22,533 | 0 | 22,533 | 0.0% |
| 32 | pass2 | 18 | 25,700 | 22,528 | 3,172 | 87.7% |
| 33 | pass2 | 20 | 29,107 | 25,600 | 3,507 | 88.0% |
| 34 | pass2 | 22 | 32,616 | 28,928 | 3,688 | 88.7% |
| 35 | pass2 | 24 | 36,154 | 32,512 | 3,642 | 89.9% |
| 36 | pass2 | 26 | 39,765 | 36,096 | 3,669 | 90.8% |
| 37 | pass2 | 28 | 43,472 | 39,680 | 3,792 | 91.3% |
| 38 | pass2 | 30 | 45,882 | 43,264 | 2,618 | 94.3% |
| 39 | text_other | 1 | 3,753 | 0 | 3,753 | 0.0% |

## Sự cố giữa job (không cần fix code)

6 ProxyError `Unable to connect to proxy / RemoteDisconnected` tới
api.river.ai: seq 14 (msgs 86, 274s) rồi seq 18–22 (msgs 92, 273–296s ×5).
Retry cùng payload thành công (seq 15 cache 99,6%, seq 23 cache 99,4%),
không nhân đôi turn (pass1 +24 đúng số turn), không paid thừa ngoài các
attempt error không usage. Kiểm tra tại chỗ: proxy vẫn sống cho request nhỏ
(api.river.ai/v1/models 401 trong 1,9s) và payload lớn hơn đã qua ở ch8/ch9
(7,7–8,2MB image_bytes) nên không phải size limit — transient proxy/upstream
timeout ~273s. Không sửa code, không restart, job tự hồi và chạy tới terminal.
Lưu ý còn lọt: retry identical tốn ~23 phút cho một turn; nếu proxy chết dài
hơn, circuit-breaker/fallback không có lane dự phòng (River là lane duy nhất)
sẽ treo tới hết budget — chưa fix, ngoài phạm vi gate này.

## Eye-check 74/74 (forensic-ch9, 19 grid raw|detect|clean|render)

- **Sạch/đạt:** p1, p3, p4, p6, p8, p9 (title preserve đúng), p12, p13,
  p15, p17, p18, p19, p22, p23, p25–p27, p29–p32, p34, p36, p39, p40,
  p44, p46, p49–p52, p55–p57, p59, p62, p63, p68, p70, p72,
  p73 (credit preserve). Dialogue/thought/narration dịch đúng, bubble sạch,
  xưng hô/tên riêng nhất quán với ch8 (Orhe, Ivan Hunt, Lee Yuna, Choi
  Hyeonu, Han Suyeong, Lee Hyeonseong, Kim Yuhyeon).
- **Nhẹ (ghost mờ, chữ kiến, SFX lệch vị trí, còn đọc được):** p0 (title
  credit dịch nhỏ chồng glyph), p2 (chữ kiến thư giới thiệu, dòng lặp),
  p5 (khung narration bị clean xoá viền), p11 (banner kiến), p14/p21/p24/
  p54/p60/p66 (chữ kiến thought/bubble, p66 bubble đậm khó đọc),
  p16 (Xào xạc lệch phải + nét residue), p20 (text chạm viền hexagon),
  p28 (dòng cuối xám low-contrast), p35 (Ròng ròng lệch phải), p37/p69
  (Róc rách rơi xuống dưới seam), p38 (vòng ghost sau Rì rầm), p42
  (footnote gộp vào thought), p43 (Bốp lệch), p45 (thought tràn viền),
  p47 (nét đỏ residue quanh Xoẹt!), p58 (residue quanh Sột), p61
  (Giật mình lệch), p64 (SFX mất, còn vòng ghost), p65 (Ha ha! tí hon),
  p67 (Cộp cộp lệch + residue).
- **Nặng (glyph Hàn preserve nguyên khối / double-text rõ):** p7 (hai glyph
  display lớn 학/동 preserve + "Học" tí hon ở đáy), p10 (ghost ACADEMY
  chồng dưới "Học viện Orhe"), p33 (biển 안내게시판 ghost + text kiến),
  p41 (SFX đỏ preserve), p48 (악 preserve nguyên + Xoẹt! trùng seam p47),
  p53 (SFX preserve + text tràn khỏi bubble đỏ), p71 (glyph 저벅 đáy
  preserve). Chủ yếu guard `uncleaned_source_box` fail-closed đúng thiết kế
  ch7 + mask/inpaint upstream không xoá nổi display lớn.
- **False alarm:** retained_ink metric (222 box ≥0,20, dialogue sạch ~0,61)
  vẫn không đáng tin ngoài outlier p48 0,994 / p7 0,942 — đúng hai case
  preserve thật; missing_translation 21 phần lớn fragment/empty-read/
  credit/title preserve có chủ đích (empty-read 62 object, skip-clean fix
  ch7 hoạt động: không thấy phá art do clean box rỗng); page_not_processed 2
  và coverage_unchecked 3 không tương ứng trang hỏng khi soi mắt.

## Gate re-render

Không áp fix code nào trong lượt ch9 (sự cố duy nhất là ProxyError transient,
tự hồi bằng retry) nên không cần gate re-render; output shipped trong
`data/output/07528cdd` (74 trang) là bản job terminal, giữ nguyên.

## Lỗi còn lọt (chưa fix, ngoài phạm vi gate này)

- SFX display lớn preserve glyph: 7 `uncleaned_source_box` — upstream
  mask/inpaint, như ch5–ch8.
- Ghost/double-text p10, p33; SFX lệch vị trí hệ thống (p16, p35, p37,
  p43, p61, p67, p69 — placement rơi khỏi vùng glyph gốc); chữ kiến
  thought/narration (p14, p21, p24, p54, p60, p66).
- ProxyError retry identical tốn ~273s/attempt, không fallback lane;
  cache tụt 0% đơn lẻ seq 16 (provider eviction, tự hồi).
- Detect 608s + clean 966s vẫn là phần CPU nặng nhất sau translate.

## Artefact

- `forensic-ch9/` (sheets, grids, metrics.json, SUMMARY.md),
  `forensic-ch9/contact-heavy.jpg`
- `job-ch9.json`, `run-ch9.log`, `server-ch9.log`, `monitor-ch9.log`,
  `ledger-external.jsonl`, `session-before-ch9.json`,
  `session-after-ch9.json`, `memory_chapter_after_ch9.md`
- Disk trống ~56G. Không chạy ch10.
