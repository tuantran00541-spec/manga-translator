# Báo cáo chuỗi dịch đêm 2026-12-15 → 2026-12-16

Lệnh user 23:09 +07: chạy random manga/webtoon đến 07:00 sáng 2026-12-16 để đo throughput thật.
Chuỗi đêm bắt đầu 01:04 +07 (sau khi đội chapter-random xong QA), đóng 06:50 +07.
App: `~/workspace/main-fresh-wt` (main `ffe8e48d7`, DM10G bật), native AI-mode job, lane free qua relay → TokenRouter. **Chi phí: $0 toàn bộ.**

## Kết quả tổng

| Chỉ số | Số |
|---|---|
| Chapter thử chạy | 2 |
| Hoàn thành pipeline (PDF đủ trang + QA) | 2 |
| Hoàn thành sạch (0 blocker) | 0 |
| Hoàn thành có blocker | 2 |
| Chapter hỏng hẳn | 0 |
| Tổng requests qua relay | 281 |
| Tổng tokens | 941,479 |
| Chi phí | $0 |

## Throughput

- Thời gian chuỗi hoạt động: 01:04 → 06:50 +07 ≈ 5.77 giờ → **0.35 chapter/giờ** tính cả sự cố.
- Manga (Aoashi ch.404, 19 trang): job 34.5 phút, cycle 35.1 phút → **1.71 chapter/giờ** theo thời gian job thuần.
- Webtoon (Star of a Supreme Ruler ch.27, 13 trang nguồn → 74 lát): wall-clock 02:01 → 06:44 ≈ 283 phút cho 1 chapter, nhưng gồm 3 lần chạy job + 2 lần server chết + 1 lần kẹt render-close. Job thuần dài nhất (c73060fa) chạy 90+ phút và kẹt ở render-close dù render đã xong 73/73.
- Kết luận đo: throughput bị chặn bởi độ ổn định của render-close/finish và quota file-count, không phải tốc độ dịch. Manga B/W 19 trang hoàn thành trong ~35 phút; webtoon 74 lát không đóng được job trong 90 phút dù dữ liệu render đã đủ trên đĩa.

## Danh sách chapter

### 1. Aoashi ch.404 — MangaDex (manga B/W), seed 1797366088
- chapter_id `dbb55310`, 19 trang, job cuối `6cfbca33…` (job đầu `4460c2a9…` chết Errno 122 ở clean, xem mục quota).
- Job: 2,067.65s; 47 requests, 233,908 tokens, $0.
- QA: 19 lát, 124 boxes, 123 objects, 93 translated, **lost_dialogue 0**, residue 1 (p.19), render đủ 19/19.
- Eye-check: defects — contact sheet 19/19 rendered, thoại Việt có mặt, screentone nguyên, không trang trống; còn chữ Anh ở s2 (text dọc lề) và s3 "DEMIAN CANT".
- PDF: `pdfs/01-aoashi-ch404-vi.pdf` (19/19 trang). Phân loại: **completed_with_blockers**.

### 2. The Star of a Supreme Ruler ch.27 — AsuraScan (webtoon), seed 1797377105
- chapter_id `096c90b2`, 13 trang nguồn → 74 lát.
- QA cuối: 74 lát, 112 boxes, 111 objects, 84 translated, **lost_dialogue 0**, residue 17, render_missing [] (74/74 PNG trên đĩa).
- Eye-check: defects — contact sheet 74/74 rendered, thoại Việt xuyên suốt, art nguyên, không trang trống; residue 17, trang credits của scanlator không dịch.
- PDF: `pdfs/02-the-star-of-a-supreme-ruler-ch27-vi.pdf` (74/74 trang, ghép trực tiếp từ render trên đĩa sau khi app export lỗi 500 — xem dưới).
- Phân loại: **completed_with_blockers** (job kẹt ở finish, không phải chapter hỏng).

## Chapter 2 chạy 3 lần — nguyên nhân gốc

1. **Job `2d194ea3…`** (02:02:17 → ~03:05 +07): download/clean/review/translate 74/74 xong, render 4/74 thì **server + coordinator bị SIGTERM**; job record mất (API 404 sau restart). Finals từ relay window: 67 requests (55×200, 8×503, 3×502, 1×404), 54 image requests, 164,266 tokens, $0.
2. **Job `ea4acafb…`** (03:06:24 → 04:55:59 +07): resume từ checkpoint manifest. Render đạt 74/74 done-count nhưng **finish pending >20 phút** (kẹt render-close), rồi server + coordinator SIGTERM lần hai lúc 04:55:59; job record mất. Relay window 03:06–04:56: 107 requests (89×200, 16×503, 2×502), 344,912 tokens, $0. Lúc chết: manifest 73/74 rendered flags, 74 output PNG, 84/111 objects translated.
3. **Job `c73060fa…`** (04:57:10 → 06:35 +07): translate recovery 73/73 xong, render lại đạt **73/73 done nhưng finish pending từ 05:43** — đúng trạng thái kẹt của `ea4acafb`. Server log: render_commit cuối lúc 05:48 +07, sau đó không còn log render. Coordinator giết server 06:35 để xuất từ đĩa. Relay window: 60 requests (58×200, 2×504), 198,393 tokens, $0.

**Nguyên nhân gốc (bằng chứng):** họ bug render-close của app, liên quan re-clean-invalidates-render:
- Manifest cuối: trang 0 có `render_revision=2` nhưng `rendered=false` — một lần re-clean đã xoá cờ rendered sau khi trang đã render; render stage đếm 73/73 (tổng stage = 73) trong khi manifest có 74 trang, nên stage không bao giờ đóng được để chuyển finish.
- App export `force=true` cố re-render trang stale đó và chết **Errno 122** (quota file-count quay lại) → HTTP 500. PDF cuối được ghép từ 74 PNG đã render trên đĩa (trang 0 bản revision 2 tồn tại).
- Hai lần SIGTERM server/coordinator (~03:05 và 04:55:59) là sự cố hạ tầng VM riêng, không phải lỗi chapter; cả hai lần dữ liệu checkpoint sống sót và resume được.

## Chuyển lane GLM — lý do thật

- **1214-free không chết.** Chuyển lane lúc **04:36:31 +07** do coordinator áp trần poll 90 phút lên job `ea4acafb` trong khi job vẫn đang chạy render 74/74 — phân loại nhầm "timeout_job_90m", không phải lane death. Retry start bị 409 (job còn chạy) và cycle bị ghi failed nhầm; đã sửa trong state/ledger.
- Số liệu 1214-free window 03:06–04:37: 97 requests, 79×200, 18 lane errors (16×503, 2×502), 286,765 tokens — lane vẫn trả lời, chỉ có lỗi 5xx rải rác như job 1.
- GLM-5.3 Flash free (`z-ai/glm-5.3-flash-free`) được giữ cho phần còn lại sau smoke OK 04:36:48 +07; job 3 chạy GLM: 58/60 requests 200. Việc giữ GLM là quyết định vận hành sau khi đã chuyển, không phải vì 1214 chết.

## Sự cố quota file-count

- 01:16 +07: job Aoashi chết Errno 122 ở clean. Nguyên nhân: **quota số file ~503k**, không phải dung lượng (43GB trống). Workspace lúc đó 490,003 files.
- Dọn cây tái tạo được (venv/node_modules/__pycache__ cũ): **490,003 → 419,820 files** (giải phóng 70,183). Không xoá dữ liệu chapter đã dịch, không xoá kept-items; giữ `manga-main/.venv` (runtime server).
- Quota quay lại lúc export chapter 2 (06:4x): file count đã leo lại đủ để Errno 122 nổ khi app re-render trang stale. Đây là OPEN vận hành: cần dọn định kỳ cây tái tạo hoặc tăng quota.

## Sự cố khác

- 01:05/01:09 +07: picker MangaDex hỏng vì User-Agent (bot-challenge cho browser UA, kể cả CDN `mangadex.network`); đã sửa sang curl UA, không mất chapter nào.
- Coordinator trần poll 90 phút phân loại nhầm job đang chạy thành timeout (gây chuyển lane nhầm) — OPEN cho fix gộp: trần poll phải phân biệt "stage done-count đầy nhưng finish pending" với job chết.

## OPEN items

1. **Bug render-close/finish kẹt** (2/2 job dài của chapter 2): trang có rendered=false sau re-clean làm render stage không đóng; cần fix gộp với họ bug re-clean-invalidates-render + manifest-write-fatal đã biết. Chưa sửa code trong đêm (ngoài phạm vi đo throughput, fix cần chẩn đoán gộp).
2. **Quota file-count** quay lại sau dọn (Errno 122 lúc export 06:4x): cần lịch dọn cây tái tạo hoặc kiểm tra file count trước mỗi export dài.
3. **Coordinator 90m poll cap** misclassify job sống thành timeout → chuyển lane nhầm; sửa logic poll khi stage done-count đã đầy.
4. Defect chất lượng còn lại: Aoashi residue p.19 + chữ Anh s2/s3; Star residue 17 + trang credits không dịch. Lost dialogue cả hai chapter = 0.

## File

- PDF: `pdfs/01-aoashi-ch404-vi.pdf`, `pdfs/02-the-star-of-a-supreme-ruler-ch27-vi.pdf`
- Contact sheets: `contact_sheets/01-aoashi-ch404-contact.jpg`, `contact_sheets/02-the-star-of-a-supreme-ruler-ch27-contact.jpg`
- Ledger/state: `work/ledger.jsonl`, `work/state.json`; QA từng chapter trong `chapters/*/qa.json`, kết quả `chapters/*/result.json`
- Server + relay đã tắt sau khi đóng chuỗi; toàn bộ dữ liệu chapter giữ nguyên trong `~/workspace/main-fresh-wt/data/`.
