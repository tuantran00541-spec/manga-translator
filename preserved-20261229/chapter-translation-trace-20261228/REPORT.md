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
