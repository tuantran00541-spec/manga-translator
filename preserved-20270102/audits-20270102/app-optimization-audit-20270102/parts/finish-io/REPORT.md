# Audit FINISH / EXPORT / CHECKPOINT / RESUME / IO / DISK — 2027-01-02

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi: read-only trên code `~/workspace/manga-main` (feat-project, HEAD `a14df763`, cây sạch lúc bắt đầu; audit không ghi gì vào repo), log/manifest/report sẵn có của vòng đêm 31 chapter (Monster ch14–18 + Pick Me Up ch1–26). Không sửa code, không commit/push, không chạy chapter, không gọi API. Benchmark là script riêng đo trên file dữ liệu thật (deepcopy/json/PNG/zip), không import code app. Số ghi **[đo]** = đo trực tiếp, **[ước]** = suy từ code/log có nêu căn cứ.

## Kết luận nhanh

1. **FINISH 26,0 phút gần như là một bug thuật toán**: 15/31 chapter có `seam_owner` tốn finish 41–174s (trung bình 97,0s), 16 chapter không seam tốn 4,9–9,3s (trung bình 6,5s) **[đo]**. Phần dư 1.358s = 22,6 phút, tức 87% thời gian finish. Nguyên nhân: mỗi lần kiểm tra chữ ký render của **một** lát lại tính `group_key` của **toàn chapter** (deepcopy mọi text_object/box + json-dump payload cỡ manifest), và finish quét 2 lượt × P lát. Memoize một lần/chapter là cắt gần hết.
2. **EXPORT còn nặng hơn finish** trên chapter seam: gate quét chữ ký 3 lượt × P lát (ước 115–188s chỉ riêng group_key) cộng stitch + re-encode PNG level 6 (~96s/chapter 64 lát **[đo replica]**). ZIP để `ZIP_STORED` là đúng (deflate trên PNG chỉ giảm 0,8% mà tốn thêm giây).
3. **Resume discard checkpoint là lãng phí token lớn nhất cụm này**: 3 lần restart giữa translate (Pick ch13/22/25) cháy 92 request trước khi chết và phải đọc/dịch lại toàn bộ; cộng ch22 chạy lại (output 0) và ch16 disk-quota, tổng 142 request, ước ~791k prompt token lãng phí trong đêm = ~25,5k token/chapter tính trên 31 chapter, khoảng 13% prompt trung bình/chapter **[đo request, ước token theo gate cùng chapter]**. Log app xác nhận cả 5 lần resume đều `checkpoint Pass 1 discarded`, `base_ok=False`.
4. **Một chapter giữ lại ~253MB** (raw 90 + processed 86 + output 77MB) **[đo]**, 31 chapter = 7,8GB/đêm, chưa kể tile seam tạm 300–358MB/chapter seam (PNG `compress_level=0`) bị leak khi server chết và forensic driver ~35MB/chapter. Quota đầy dù `df` còn 41G vì quota là trần riêng của user/home, trong khi workspace chứa hàng chục thư mục test/worktree cũ 1–4,7GB mỗi cái và `manga-main` đã 25GB.

---

## 1. FINISH bóc substep

Code: `app/ai_mode/job_finish.py:21-185`. Số liệu stage từ `data/processed/*/ai_mode_job.json` của đúng 31 chapter đêm đó: finish tổng 1.559,8s = 26,0 phút, trung bình 50,3s/chapter **[đo]**.

| Substep | Việc làm | Tốn | Mua gì |
|---|---|---|---|
| Re-render lát stale | `enforce_finish_gate` → `finish_blockers` lượt 1; lát `render_stale` được `render_page` tuần tự, mỗi lát load lại manifest | Đêm đó gần như 0: stale còn lại 0–2/chapter, mtime output đều trước finish, không thấy re-render trong finish **[đo]**. Nếu chạy thật: ~4s/lát tuần tự **[ước theo render stage]** | Cứu lát stale trước khi chốt; nhưng seam-blocked thì dừng ngay sau lỗi đầu (`_seam_blocked`) |
| Finish gate lượt 2 | `finish_blockers` lại trên manifest reload: per-lát kiểm revision, fit blocker, preserve-conflict, missing translation, language leak, retained ink + `rendered_current` (chữ ký render) | Baseline nằm trong ~3–5s của nửa đầu; **chapter seam: +90,5s/chapter dư** (xem dưới) **[đo]** | Danh sách blocker authoritative cho report; lượt 1 chỉ để tìm stale, lượt 2 mới là số công bố — hai lượt quét cùng một thứ |
| Layout view | `layout_conflict_reviews`: list-comp đọc `render_layout_conflicts` đã ghi sẵn | ~0ms **[đo code]** | Đếm layout blocker; rẻ |
| Ghi manifest | Load manifest lần 3 dưới lock, ghi `finish_blockers` + `workflow=review` + coverage, `save_manifest_raw` (externalize masks mọi lát, ghi full ~2,5MB, fsync, rotate `.bak`) | Trong baseline nửa đầu **[ước]** | Trạng thái review + blocker bền trên đĩa |
| Editorial preflight | `_preflight_copy`: **deepcopy toàn manifest** rồi `editorial_preflight` quét dict | Nửa sau finish (manifest→report) đo bằng mtime: 1,3–4,5s/chapter; riêng deepcopy manifest đo 0,9–2,7s **[đo]** | Editorial blocker count + chi tiết; deepcopy là phần đắt nhất của nửa sau |
| Ledger dedup | `build_blocker_ledger` gộp các view gate chồng nhau | ms **[ước]** | Unique blocker count — số duy nhất cộng được; rẻ, giữ |
| Token/cache report merge | `request_ledger.close_chapter/snapshot`, merge pass15, `merge_prompt_cache_with_ledger` | ms **[ước]** | Số token/cache cuối chapter gồm cả postprocess |
| Series-memory học | Chỉ học khi không blocker nào; cả 31 chapter đều `series_memory_deferred` | **0s đêm đó** **[đo]** | Hiện mua được 0: chapter nào cũng có blocker nên glossary/typography không bao giờ được học trong vòng chạy này. Đây là vấn đề chính sách, không phải tốc độ |
| Ghi report + prune crops | `ai_mode_report.json` indent=1 (~0,1MB), `prune_agent_crops(keep_latest=0)` | Trong gap 1,3–4,5s trên **[đo]** | Report bền; dọn crop tạm |

### Vì sao chapter seam chậm gấp 15 lần

Tương quan hoàn hảo trên 31 chapter **[đo]**: `seam_owner > 0` ⇔ finish 41–174s; `seam_owner = 0` ⇔ finish 4,9–9,3s. Chuỗi nhân quả trong code:

- `page_finish_blockers` gọi `rendered_current(page_index, page)` cho từng lát → `render_artifact_is_current` → `render_input_signature` (`app/render/identity.py:211-219`): nếu profile global-seam và `group_indices` trả group, payload chữ ký chứa `group_key` của **cả group**. Với manhwa, mọi lát cùng `source_page` nên group = toàn chapter (64–74 lát) chỉ cần 1 object seam/cross-boundary.
- `group_key` (`app/render/global_seam.py:166-180`): deepcopy mọi text_object của mọi lát (gồm bubble_mask dạng list hàng), kèm boxes nguyên văn, rồi `json.dumps(sort_keys=True)` payload cỡ manifest (3,2–4,3MB) + sha256 + `font_library_revision()`. Replica đo trên manifest thật: **0,60–0,98s cho một lần group_key** **[đo]**.
- Finish gọi `finish_blockers` **2 lượt** × P lát, mỗi lát tính lại group_key y hệt: 2×64×0,6 ≈ 76s (ch1, dư đo được ~128s; replica chưa tính stat/digest/font-rev nên thấp hơn thật). `_signature_context` đã memoize size_bands + fonts_rev nhưng **không** memoize group_key; tham số `precomputed_group_key` tồn tại trong `render_input_signature` nhưng `_current_rendered_path` không truyền nó (chỉ render_commit dùng).

Tiết kiệm nếu memoize group_key theo (manifest revision, group) hoặc thread `precomputed_group_key` qua `_signature_context`: **~90s/chapter seam, ~44s/chapter tính trung bình mọi chapter, ~22,6 phút/đêm 31 chapter** — finish về ~6,5s/chapter. Đây cũng là fix cho export/render-check bên dưới vì cùng một đường chữ ký.

Gọt thêm (nhỏ): bỏ lượt `finish_blockers` thứ nhất khi không có stale (hoặc dùng kết quả lượt 1 nếu không re-render lát nào); `_preflight_copy` deepcopy thay bằng copy nông theo page như `urlify_manifest` đã làm (tiết kiệm ~1–2,7s/chapter **[đo deepcopy]**); series-memory: cân nhắc học từ chapter có blocker không liên quan dịch (hiện 0/31 học được).

## 2. EXPORT

Code: `app/routers/export.py:write_chapter_archive` + `app/export_pages.py`. Export không chạy trong vòng đêm (driver lấy output trực tiếp), số dưới là đếm lượt quét từ code + benchmark replica trên output thật.

**Gate quét manifest mấy lần** (mỗi export, P = số lát):

| Bước | Load manifest | Quét |
|---|---|---|
| `_refresh_stale_export_renders` | 1 (+1/lát stale) | `rendered_current` × P |
| `_snapshot_export_inputs` | 1 | ensure text_objects × P, editorial preflight 1, layout 1, finish_blockers 1 (chữ ký × P), export path (chữ ký × P nữa qua `_export_path_for_page`) |
| Đóng gói | — | `validate_image_size` × P, partition mở header ảnh × P, stitch mở mỗi ảnh 2 lần |
| Kiểm cuối | 2 (`_export_snapshot_is_current` + load lại) | export path/chữ ký × P, editorial preflight lần 2, layout lần 2 |

Tổng: manifest load ≥4 lần, editorial 2, layout 2, finish 1, và **chữ ký render 3–4 lượt × P**. Trên chapter seam mỗi chữ ký kéo theo group_key toàn chapter 0,6–0,98s **[đo]** → riêng gate ước **115–188s/export** (64 lát × 3 lượt) **[ước]**, chưa đóng gói. Memoize group_key cắt gần hết phần này; bỏ kiểm cuối trùng (snapshot revision đã đủ chứng minh không đổi) cắt thêm 1 lượt chữ ký + 1 editorial + 1 layout.

**Đóng gói ZIP/CBZ**: `zipfile.ZIP_STORED` — đúng lựa chọn cho PNG: benchmark 16 lát, stored 24,1MB/0,72s so với deflate 23,9MB/3,29s **[đo]**. Phần đắt là trước đó: stitch theo source_page thành chunk cao tối đa 60.000px rồi **re-encode PNG mặc định level 6**. Benchmark chunk 16 lát (800×42.105): level 6 = 24,1s/21,9MB; level 1 = 9,3s/24,1MB **[đo]**. Quy ra chapter 64 lát: ~96s so với ~37s, đổi lấy file nhỏ hơn 9%. Output gốc vốn đã là PNG level ~1 (1,22MB/lát), nên export mặc định đang trả ~1 phút CPU để nén lại thứ đã nén. Đề xuất: stitch save `compress_level=1` (khớp render_commit), hoặc khi chunk chỉ có 1 lát và core phủ toàn ảnh thì copy file nguyên trạng thay vì decode→encode. Format jpg/webp qua `finish_page` thì encode theo quality 90 mặc định, không có vấn đề này.

Ước tổng export chapter seam 64 lát hiện tại: gate 115–188s + stitch/encode ~96s + zip copy ~3s ≈ **3,5–5 phút**; sau memoize group_key + level 1: ~40–50s **[ước]**.

## 3. CHECKPOINT / RESUME

### Checkpoint ghi/đọc bao nhiêu, tần suất nào

| File | Kích thước | Tần suất ghi | Ghi chú |
|---|---|---|---|
| `waterfall_state.json` (translate) | trung bình 168KB/chapter **[đo]** | Mỗi `_save_state`: mỗi turn Pass1 / chunk Pass2, ~30–40 lần/chapter, indent=2, fsync file + thư mục | Kèm luôn `save_job_checkpoint` cùng nhịp |
| `ai_mode_job.json` | ~45KB **[đo]** | Cùng nhịp translate + mỗi biên stage | Chứa ledger + routes + report_errors |
| `render_state.json` | ~27KB **[đo]** | Flush mỗi 8 lát render | Đã batch, ổn |
| `manifest.json` + `.bak` | ~2,46MB × 2 **[đo]** | Mỗi commit clean/render/finish; ghi full + fsync + externalize masks mọi lát (trừ khi truyền dirty set) | Ước ~2 save/lát × 64 × 2,5MB ≈ 320MB write/chapter **[ước]**; fragment cache giảm CPU serialize nhưng không giảm byte ghi |

Tổng write checkpoint translate/job/render chỉ vài MB/chapter — không phải vấn đề IO. Vấn đề là checkpoint **bị discard khi resume** nên tiền đã trả cho API mất trắng.

### Resume discard tốn bao nhiêu (đếm từ ledger offset + log)

Driver ghi ledger offset lúc start mỗi chapter; offset tăng đúng 2 đơn vị/request (kiểm chứng trên chapter sạch: chênh offset/2 = request gate). Request cháy trước khi chết = chênh offset giữa start đầu và start resume, không nằm trong ledger gate cuối.

| Sự kiện | Request cháy | Gate cuối (req / prompt) | Log discard |
|---|---|---|---|
| Monster ch18 restart giữa detect 54/186 | 0 | 65 / 224.944 | — (chưa tới translate) |
| Pick ch13 restart | **32** | 32 / 176.161 | 18:44 `pass1_rows_discarded: 212, base_ok: False` |
| Pick ch18 restart (~1,5 phút sau start) | 0 | 28 / 151.091 | — |
| Pick ch22 restart | **21** | 21 / 131.481 | 21:22 `rows_discarded: 154, base_ok: False` |
| Pick ch22 chạy lại vì output 0 | **21** | 21 / 129.692 | 22:02 discard lần nữa 154 rows |
| Pick ch25 restart | **39** | 39 / 215.466 | 23:14 `rows_discarded: 257, base_ok: False` |
| Pick ch16 disk quota giữa chừng | **29** | 31 / 138.670 | 19:35 `rows_discarded: 148, base_ok: False` |

Mẫu số chung: request cháy **bằng đúng** request của lượt chạy lại — translate đã xong (hoặc gần xong) trước khi chết, checkpoint bị discard nên đọc/dịch lại từ đầu. Cả 5 lần resume có checkpoint đều discard với `base_ok=False`, `setting_ok=True`, `genre_ok=True` (log `logs/app.log`). Base fingerprint (`compute_base_content_fingerprint`) gồm items (seq/page/obj_id/**sig hình học**/verified/container), **image_digests** của lát, story_notes, comic_format, session_mode, prompt version — cùng code/cùng lane mà vẫn lệch, nên drift nằm ở items/image_digests/story_notes sau khi detect/clean chạy lại hoặc project session bồi thêm notes. Cần log thêm thành phần nào lệch (hiện chỉ log boolean) mới fix tận gốc được; hướng gọt: fingerprint theo từng lát/seq để giữ phần rows còn khớp thay vì discard toàn chapter, và loại image_digest của ảnh clean khỏi base (ảnh clean sinh lại là digest đổi dù nội dung dịch không đổi).

Quy ra trung bình: restart thuần túy (ch13+22+25) = 92 request, ước 523k prompt token (lấy prompt gate cùng chapter làm proxy) → **3,0 request và ~16,9k prompt token lãng phí/chapter** trên 31 chapter. Cộng chạy lại ch22 + quota ch16: 142 request, ~791k token → **4,6 request, ~25,5k token/chapter**, ~13% prompt trung bình 195k/chapter của Pick. Chưa tính wall time chạy lại (~6–11 phút/lần) và detect/clean/render redo. Các vòng trước cũng có discard tương tự trong log (30–31/12: rows 177–355 nhiều lần) nhưng không có ledger offset để đếm request.

## 4. IO / DISK

### Một chapter ghi/giữ bao nhiêu **[đo trên 31 chapter]**

| Phần | Trung bình/chapter | Tổng 31 chapter | Định dạng |
|---|---|---|---|
| `data/raw/<cid>` | 90MB | 2,78GB | Source jpg/webp (~120–208KB/trang) + `sliced/*.png` 1,39MB/lát |
| `data/processed/<cid>` | 86MB | 2,67GB | `clean_*.png` 1,21MB/lát (76MB), auto_clean, masks/ 15KB/file, manifest+bak ~5MB, checkpoint ~0,25MB |
| `data/output/<cid>` | 77MB | 2,37GB | `page_*.png` 1,22MB/lát + report 0,1MB |
| **Giữ lại trong app** | **~253MB** | **7,8GB** | |
| Tile seam tạm (chapter seam) | 300–358MB transient | — | PNG `compress_level=0`, 5–6 tile ~65MB |
| Forensic/contact driver (ngoài app) | ~35MB | 921MB/26 chapter Pick | Ảnh grid + contact |

Ảnh trung gian: clean/output PNG nén level ~1 (đo mẫu: gốc 1,475MB/lát ≈ level 1 1,461MB; level 6 chỉ giảm 10% nhưng encode 1,64s/lát so với 0,55s; level 9 giảm 13%, 5,2s/lát) **[đo]**. WebP q90 = 176KB/lát (nhỏ 8,4×, encode ~1s/lát), JPEG q92 = 291KB/lát, WebP lossless = 869KB/lát nhưng encode 5,2s/lát **[đo]**. Raw sliced PNG là khoản phình rõ nhất: source jpg 208KB/trang bị cắt thành PNG 1,39MB/lát.

Phần xóa/nén được sau chapter (khi không cần sửa lại): raw sliced PNG (sinh lại được từ source, ~65MB/chapter), clean PNG (sinh lại từ raw+mask nhưng tốn LaMa — chỉ xóa khi chốt chapter), tile seam (tạm, phải tự dọn), forensic grid. Archive lạnh: chuyển clean+output sang WebP q90 giảm ~153MB → ~18MB/chapter nếu chấp nhận lossy cho bản lưu; giữ lossless thì WebP lossless giảm ~41% nhưng encode quá chậm để làm mặc định.

### Vì sao quota đầy dù `df` còn 41G

`df` cho thấy filesystem còn 41G trống, nhưng lỗi là `Errno 122 Disk quota exceeded` khi rotate `manifest.json.bak` — trần quota riêng của user/home, không phải dung lượng đĩa. Đo hiện tại: `manga-main` 25GB (data: raw 8,6 + processed 6,8 + output 5,5 + cache 1,3GB), và workspace còn hàng chục thư mục test/worktree cũ mỗi cái 1–4,7GB (chapter-test-newcode 4,7G, chapter-overnight 4,6G, mta-ch2-6 3,3G, ctd-deep-weights 3,3G, …). Mỗi đêm chạy thêm ~7,8GB retained + forensic ~1,1GB + tile leak, nên quota chạm trần giữa chapter dù đĩa vật lý còn trống.

Tile seam là leak có cấu trúc: `render_global_once` tạo `TemporaryDirectory` trong `data/cache/global-seam-tiles`, giữ bởi LRU raster cache tối đa 8 entry (tới ~2,6GB tile sống cùng lúc), eviction dựa vào finalizer của TemporaryDirectory, **không có sweep lúc startup**. Server/VM chết là thư mục ở lại vĩnh viễn: đêm đó phải dọn tay 7,5GB, và hiện tại vẫn còn 4 thư mục 296–358MB từ tối 01/01 (tổng 1,3GB) **[đo]**. Fix rẻ: sweep thư mục tile cũ hơn tuổi process lúc startup + hạ `compress_level=0` xuống 1 (tile 65MB → ước ~15MB, encode thêm ~0,5s/tile) hoặc ghi tile vào `/tmp` thật.

## 5. Đề xuất tối ưu (xếp theo lợi ích)

| # | Việc | Tiết kiệm | Căn cứ |
|---|---|---|---|
| 1 | Memoize `group_key` theo group/manifest-revision, thread qua `_signature_context`/`_current_rendered_path` (tham số `precomputed_group_key` đã có) | Finish −90s/chapter seam (−44s/chapter trung bình, −22,6 phút/đêm); export gate −115–188s/lần; render-check cũng nhẹ theo | Đo tương quan seam/finish + replica group_key |
| 2 | Checkpoint resume giữ rows theo seq/lát khi base fingerprint lệch một phần; log thành phần fingerprint lệch; cân nhắc bỏ image_digest ảnh clean khỏi base | Tránh ~25,5k prompt token + 4,6 request lãng phí/chapter ở nhịp restart hiện tại; mỗi lần restart đỡ 6–11 phút chạy lại | Ledger offset + log discard 5/5 |
| 3 | Sweep tile seam lúc startup + tile PNG level 1 thay level 0 | Hết leak 300–358MB/lần chết server; cache sống tối đa 2,6GB → ~0,6GB | Đo 4 thư mục leak 1,3GB, code không sweep |
| 4 | Export stitch `compress_level=1`; chunk 1 lát copy nguyên file; bỏ gate kiểm cuối trùng | −59s/export chapter 64 lát; −1 lượt chữ ký + editorial + layout | Benchmark chunk 16 lát |
| 5 | Chính sách giữ file sau chapter: xóa raw sliced PNG, archive clean/output WebP q90 khi chốt, dọn worktree/test cũ | −65MB/chapter ngay; archive lạnh −135MB/chapter; giải phóng quota hàng chục GB từ thư mục cũ | Đo IO/chapter + du workspace |
| 6 | Finish: dùng lại kết quả gate lượt 1 khi không re-render; preflight copy nông thay deepcopy | −2–5s/chapter | Đọc code + đo deepcopy 0,9–2,7s |
| 7 | Series-memory: cho học khi blocker không thuộc dịch thuật, hoặc ghi rõ là tắt trong Project mode | Hiện 0/31 chapter học được — tính năng đang chết trong vòng chạy thật | Report `series_memory_deferred` 31/31 |

Không đề xuất: deflate ZIP/CBZ (vô ích trên PNG), PNG level 6/9 cho ảnh trung gian (đổi 3–10× encode lấy 10–13% dung lượng), giảm tần suất checkpoint translate (chỉ vài MB/chapter và là thứ cứu token khi fix được #2).
