# Xóa cơ chế chữ con kiến + mất thoại — 2026-12-28

Commit `aa0c2d8e58feff37aa6decba86bfcd729e640bd2` trên `feat-project`
(base `57f08795b`), main không đụng (`25cd5b8ea`). 7 files, +175/−57
(gồm test mới 112 dòng; code +63/−57).

## Verdict

Cơ chế sinh chữ con kiến đã trace tận gốc và XÓA, không vá: **letters-mask
cap override** trong `app/render/page_renderer.py`. Cơ chế mất thoại đã xóa
6 đường chấp nhận mất: preserve self-lock, skip xóa bằng chứng, gate mù
thought/shout, editorial safe_to_inpaint precondition, render drop
collision/floor, Pass 2 bounded rescue. Không xóa file nào: file chứa cơ
chế (`page_renderer.py` 1236 dòng) là orchestration render thiết yếu —
xóa file sẽ xóa toàn bộ đường render; cơ chế bị xóa là 21 dòng rule
letters-mask-cap bên trong, kèm import/caller của nó. `source_size.py`
giữ vì raw cap measurement là đầu vào đúng (cap 40), chỉ mask-cap mới sai.

## Chữ con kiến: cơ chế + số đo

Case bằng chứng ch2 p20 `text_32e683d92bc940b2`: bubble 714×686,
manifest/raw cap **40**, letters-mask cap **18** (CTD mask vỡ thành mảnh
18px). Rule cũ: `16 <= mask_cap < 0.5*raw_cap` → mask thắng → effective
cap 18 → source_match ~29 → preferred bị body cap 38 giữ → **size 38,
1 dòng** trong bubble khổng lồ. Repro riêng trước sửa: captured
source_cap_px=[18], size 38, preferred 38. Sau xóa: captured [38],
**size 66, 2 dòng** (render thật manifest cap: size 67). Ảnh trước
`project-final-test-20261227/ch2-render-p20.png`, sau `ch2p20-after.png`
(eye-check full-resolution: 2 dòng tím size 67, không tràn).

Quét 4 chapter: **10 object** bị mask-cap override (preferred ~38–42 →
58–99 sau xóa), danh sách `affected.txt`. Replay render 549 verdict /
537 sized trước→sau: size≤38 **47→45**, size<45 & region_h≥300 **19→17**,
cap_ratio<0.75 **6→4**, median 60→60, p10 41→42, guards không đổi
(clear 525, low_contrast 7, below_floor 6, dedup 6, skipped_collision 2
— nay vẫn vẽ, xem dưới). Chỉ 3 object đổi size trong replay (raw ch1–3
đã xóa nên replay không tái tạo mask override ở đó): ch4 p29 38→60,
p31 38→69, p36 86→60 (mask fallback từng thổi size, nay source-matched).

Body cap 38 KHÔNG phải cơ chế ant: preferred = max(body, source_match),
body chỉ nâng preferred khi source_match thấp; xóa nó làm ant tệ hơn.
Size 13–20 còn lại (9 object) là frame Kiuyha hẹp (region_h 50–89) ép
fit, không phải cap — OPEN riêng.

## Mất thoại: cơ chế đã xóa

Đo object-level 4 chapter (chi tiết `lost-dialogue-trace.md`): 925
object, 549 có dịch, 376 rỗng; dialogue thật rỗng 13, title 9, render
drop 10, NV chưa qua Pass1 155 (117 ch1 trong preserve), skip 119
(source_read bị xóa 119/119), sfx 80 (0/76 sentence-like — phân loại
đúng, không đụng).

Đã xóa, mỗi cái có repro riêng trước sửa:
1. **Preserve self-lock** `waterfall_session.py:669`: object trong
   preserve region bị loại khỏi Pass1 mọi rerun → không bao giờ đọc lại.
   Repro: items ['b'] → ['a','b'].
2. **Skip xóa bằng chứng** `waterfall_session.py` sanitize: kind=skip
   trả ("",skip) xóa text đã đọc; nay giữ text, chapter_flow stamp
   source_read cho skip.
3. **Gate mù thought/shout** `manifest_utils.py`: I-T3 chỉ xét
   speech/dialogue/narration/system/ui/fragment; thought/shout rỗng
   thoát blocker. Nay gồm thought+shout.
4. **Editorial precondition** `editorial_gate.py`: cleaned_missing_ocr
   đòi safe_to_inpaint nên proposal box không bao giờ kích hoạt; xóa
   điều kiện safe.
5. **Render drop** `page_renderer.py`: collision/floor fallback không
   vẽ khi ink chồng; nay vẽ (guard skipped_collision + review giữ để
   QC thấy), thoại không mất hẳn.
6. **Pass 2 bounded rescue** `reader_first.py`: chunk 524 → rơi chunk,
   rescue 1 vòng cùng size 524 → 18 dòng ch1 + 5 dòng ch3 mất vĩnh
   viễn, completed_with_blockers render tiếp. Nay: mọi exception split
   chunk tới per-line; rescue shrink 30→10→3→1 không cap vòng; chunk
   partial log raw JSON + chunk_ids/parsed_ids/missing_ids vào
   stage_stats `pass2_raw_chunks` để phân biệt model omission vs parser
   drop (ch3 không HTTP error, raw không lưu nên trước đây không phân
   biệt được). Repro: fake 524 chunk>1 → trước RAISED, sau đủ 4/4 id.

## Test

- Mới `tests/test_ant_lost_delete.py` 5 test: mask-cap không override,
  preserve không khóa Pass1, skip giữ text, thought/shout blocker,
  Pass2 524 split per-line. Pass.
- Regression: ant+double-bubble+invariant+waterfall+chapter_flow
  **90 passed**; ant+double+invariant+optimization+deep_audit 59 passed.
- `test_reader_first.py` 4 failed — **pre-existing**, verify bằng stash
  trên base 57f08795b vẫn fail (menu genre prompt), không do vòng này.
- Render replay đủ 4 chapter trước/sau (số trên), eye-check ch2p20 sau.
- Decision 2 chấm lại: KHÔNG chạy (raw ch1–3 đã xóa, render archive chỉ
  JPEG; chấm lại cần rerun chapter trả phí — không tự ý).

## Obstacles / OPEN

- Kind exclusion Pass2 (sfx/title/skip ngoài bubble) + preserve SFX:
  giữ nguyên vì sfx đo đúng 0/76 sentence-like; xóa nó = dịch/tẩy SFX,
  watermark, credit như thoại — quyết định sản phẩm của user, chưa xóa.
- Title rỗng 9 case vẫn flag title_untranslated, chưa dịch.
- Pass2 524 trigger là provider; per-line split giảm mất nhưng single-line
  call vẫn có thể 524 → khi đó error named + blocker, không im lặng.
- Size 13–20 frame hẹp, detect miss proxy 65 unverified, global-seam
  quota, dịch mean ~0,54: verdict lên main vẫn CHƯA sẵn sàng.
- gc pack-objects lỗi trên worktree (gc.log cũ) — không ảnh hưởng push,
  FETCH_HEAD verify aa0c2d8e5.
