# Tổng hợp lỗi, chỗ ngốn thời gian và lý do cắt/gọt app — 2027-01-02

Lệnh user nguyên văn: “Làm file tổng hợp toàn bộ đi chỉ nêu lỗi và chỗ ngốn thời gian và lý do cắt bớt xóa bớt và chỉ ra dòng nào luôn”

Phạm vi: code `~/workspace/manga-main`, nhánh `feat-project`, HEAD `a14df763`. Mọi `file:dòng` dưới đây đã verify lại trên code hiện hành khi lập file. Chỉ nêu lỗi, chỗ ngốn thời gian/token/đĩa và lý do cắt/xóa/gate/hạ hậu kiểm/sửa thuật toán. Không sửa code trong audit này.

Luật áp dụng: SFX và credit preserve nguyên, không dịch SFX, không tính preserve là lỗi.

## Bảng tổng

| Chỉ số | Giá trị |
|---|---:|
| Tổng số mục đánh số | **67 mục** + phụ lục dead code từng hàm |
| Thời gian chapter hiện tại | ~**15,3 phút/chapter** (474,8 phút stage / 31 chapter) |
| Tiết kiệm thời gian thực tế kỳ vọng khi làm hết phần an toàn | **4,5–6,0 phút/chapter**, giảm **30–40%**, còn ~9,3–10,8 phút/chapter |
| Trần cộng máy móc các mục an toàn | 6,0–7,5 phút/chapter — **không dùng làm cam kết** vì nhiều mục chồng lấp ở render/finish và tranh CPU |
| Token tiết kiệm chắc chắn | checkpoint resume **24,0k prompt/chapter**; genre + memory + cache-mode ~**3–4k/chapter**; history Pass2 ~**14,2k gross/chapter**; co ảnh Pass1 **33,8–53,3k/chapter** nhưng phải A/B trước |
| Đĩa | tile seam leak **300–358MB/lần server chết**, cache sống tối đa ~2,6GB; giữ lại ~**253MB/chapter** |
| Dead code cắt được | ~**1.850 dòng** (1.547 dòng hàm CSV + 33 dòng method ngoài CSV + phần còn lại file/facade/setting/route/constant), chưa kể StyleDNA 225 dòng chờ phán |
| Nhiễu blocker bỏ được | **845/2.721 lượt nhắc trùng (31,1%)** khi hợp nhất gate |

**Lưu ý chống cộng trùng:** các khoảng tiết kiệm từng mục chồng nhau một phần (group_key/manifest/QC gate cùng ở render+finish; song song Pass1 chồng overlap clean; detect gate chồng supplemental seam). Tổng 4,5–6,0 phút/chapter là ước tính tổng hợp đã trừ chồng lấp, không phải cộng trần từng mục. **ĐO THẬT** = đo trực tiếp trên dữ liệu/code thật; **ƯỚC TÍNH** = suy từ tỉ lệ đo được.

---

## Nhóm 1 — Render / Finish: thuật toán bậc hai và chi phí chết

### Mục 1. `group_key` toàn chapter tính lại cho từng lát
- **Vị trí:** `app/render/global_seam.py:111-141` (group = mọi lát cùng `source_page`), `app/render/global_seam.py:166-180` (`group_key()`: deepcopy mọi text_object + boxes → `json.dumps(sort_keys=True)` + sha256); `app/render/identity.py:211-218` (signature tự tính khi không có `precomputed_group_key`), `app/render/identity.py:235-267` (`render_artifact_is_current()` không nhận `precomputed_group_key`); điểm tính thêm: `app/routers/render_commit.py:157`, `:183`, `:321-323`, `:468`, `app/ai_mode/render_checkpoint_mixin.py:228,258`, `app/routers/image.py:42-50`.
- **Bằng chứng ĐO THẬT:** group 35–74 lát chỉ vì 2–10 mirror/chapter, 15/31 chapter grouped; group_key 0,30–0,98s/lần; signature lát grouped 0,5–0,85s so với ungrouped ~0,007s; finish chapter seam TB 97,0s so với không seam 6,6s; phần dư finish 22,6 phút = 87% finish stage. Signature khớp 100%, render_stale chỉ 7 lát/31 chapter nên finish dài không phải re-render.
- **Lý do sửa:** cùng một group_key y hệt tính lại P lần × nhiều lượt quét; API `precomputed_group_key` đã có sẵn nhưng không được truyền qua các probe.
- **Hành động:** tính group_key 1 lần/lượt quét theo group + manifest revision, truyền qua mọi probe (checkpoint, finish, needs-render, export); dài hạn thu hẹp group về owner/mirror/crossing ±1 lát.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **1,3–1,5 phút/chapter**. Không đổi pixel. Rủi ro thấp: invalidate đúng khi manifest đổi giữa lượt quét.

### Mục 2. Checkpoint render quét trùng rep + group + refresh
- **Vị trí:** `app/ai_mode/job_rendering.py:152,172,180-182,351`; `app/ai_mode/render_checkpoint_mixin.py:358-419` (prepare), `:421-469` (mỗi entry = 2 signature/lát), `:471-…` (refresh quét toàn chapter).
- **Bằng chứng ĐO THẬT:** checkpoint hits/adopted = 0/31 chapter lượt chạy đầu; một lượt quét grouped ~12–48s.
- **Lý do cắt:** lượt đầu không có gì để skip nhưng vẫn trả tiền quét; rep và group quét trùng nhau.
- **Hành động:** gộp rep+group thành một lần checkpoint; refresh chỉ quét lát vừa đổi; prepare thoát sớm khi chưa có entry/output.
- **Tiết kiệm/rủi ro:** nằm trong trần Mục 1, không cộng đôi. Rủi ro: resume sau crash vẫn phải nhận diện lát đã xong.

### Mục 3. Manifest load + deepcopy toàn chapter dưới lock, từng lát
- **Vị trí:** `app/routers/render_commit.py:143-190` (giữ lock + `deepcopy(pages)` toàn chapter + signature + group_key); `app/ai_mode/job.py:258-260`; `app/ai_mode/job_seams.py:224-232`; `app/manifest_utils.py:145-…` (parse JSON + normalize mỗi lần, không cache); `app/routers/export.py:92-105` (deepcopy toàn manifest cho preflight).
- **Bằng chứng ĐO THẬT:** load manifest 3MB 0,22–0,27s/lần, ~8 lần/lát ungrouped; deepcopy toàn pages 0,65–1,43s so với 1 page 0,015–0,036s; sàn tuần tự dưới lock ~2,5–3,1s/lát bất kể workers.
- **Lý do sửa:** snapshot chỉ cần page + group pages; giữ lock trong lúc deepcopy/parse làm worker khác đứng chờ.
- **Hành động:** cache manifest đã parse trong job (invalidate khi save); snapshot chỉ deepcopy page + group; bỏ load lặp; preflight copy nông theo page.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **0,9–1,4 phút/chapter**. Không đổi pixel. Rủi ro trung bình: cache stale/mutation chia sẻ.

### Mục 4. Finish gate quét 2 lượt
- **Vị trí:** `app/ai_mode/job_finish.py:51-90`; `app/manifest_blockers.py:400-426` (lượt 2), `:429-461` (lượt 1).
- **Bằng chứng ĐO THẬT:** stale 0–2 lát/chapter, re-render trong finish ~0; nửa sau finish chỉ 1,3–4,5s/chapter.
- **Lý do cắt:** không re-render lát nào thì lượt 2 quét lại nguyên trạng.
- **Hành động:** dùng lại kết quả lượt 1 khi không có lát stale; chỉ quét lượt 2 cho lát đã re-render.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH 2–5s/chapter ngoài Mục 1. Rủi ro thấp.

### Mục 5. Stack chọn font chạy đầy đủ khi catalog rỗng
- **Vị trí:** `app/routers/render_snapshot.py:66-118`; `app/render/visual_font_matcher.py:53-…,95-…` (trích source ink trước khi kiểm tra ứng viên có file); `app/render/typography_groups.py:10-…`; `app/config.py:76` (`DEFAULT_FONT` trỏ file không tồn tại; `app/static/fonts/` chỉ có `font_catalog.json` 57 byte).
- **Bằng chứng ĐO THẬT:** 164ms/lát (~40% snapshot); 4.119/4.119 object kết thúc ở ZeroFont.
- **Lý do gate:** chọn/thống nhất font khi chỉ có một font khả dụng là chi phí chết.
- **Hành động:** tắt match/groups/chambers/stabilize khi catalog không có font file, kiểm tra một lần/chapter; bật lại tự động khi có font thật.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **0,1–0,17 phút/chapter**. Rủi ro thấp.

### Mục 6. Fit đo span O(n²) × binary-search size
- **Vị trí:** `app/render/page_renderer.py:71-75,78-105` (DP đo mọi span), `:298-373` (binary-search ~7 size, mỗi size wrap + đo lại); `app/render/zero_font.py:198-…` (`getbbox` phân tích từng span).
- **Bằng chứng ĐO THẬT:** fit 22,5ms/object = 72% thời gian vẽ; 307 lần đo/object. Vẽ thật chỉ ~0,35s/lát ≈ 22s/chapter (~7% stage render).
- **Lý do sửa:** đo lại cùng độ rộng từ ở mọi span và mọi size.
- **Hành động:** prefix-sum độ rộng từ qua `getlength`, cache độ rộng theo size; cân nhắc Rust native/cache mask xuyên chapter.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **~0,15 phút/chapter**. Rủi ro: lệch điểm ngắt dòng, cần so pixel tập mẫu.

### Mục 7. Decode raw mỗi lát để refresh màu nguồn
- **Vị trí:** `app/routers/render_snapshot.py:253-289`; `app/ocr/visual_metadata.py:288-…`.
- **Bằng chứng ĐO THẬT:** 83ms/lát snapshot; decode raw 0,09s, clean 0,11s/lát.
- **Lý do gate:** chỉ box thiếu profile mới cần raw, nhưng ảnh vẫn bị decode trước khi kiểm tra.
- **Hành động:** kiểm tra thiếu profile trước khi load; cache raw theo lát trong group.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH 0,05–0,08 phút/chapter. Rủi ro thấp.

### Mục 8. PNG encode/decode lặp + tile double-encode
- **Vị trí:** `app/routers/render_commit.py:313-316,508`; `app/render/global_seam.py:206-…` (decode clean+raw từng lát), `:323-402` (stage PNG level 1), `:540` (tile level 0 rồi stage lại level 1).
- **Bằng chứng ĐO THẬT:** PNG level1 0,24s/lát, level0 0,12s, JPEG q90 0,013s; mô phỏng chapter grouped: tile canvas 13,8s + lưu tile 5,7s + stage 8,7s trong lõi 40,4s.
- **Lý do cắt:** tile encode một lần rồi từng lát encode lại là việc trùng.
- **Hành động:** bỏ tile PNG trung gian (giữ RAM/mmap) hoặc level 1; đổi format bản trung gian là quyết định riêng.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **0,13–0,24 phút/chapter**. Rủi ro tương thích/lossy nếu đổi format.

### Mục 9. Rescue-measure đo mọi object đã dịch, lát sạch không đóng dấu
- **Vị trí:** `app/ai_mode/clean_rescue.py:20-140` (đo mọi object có translation), `:137-138` (lát sạch return sớm không đóng dấu), `:178,208` (chỉ đóng dấu khi đã rescue); `app/ai_mode/job_rendering.py:124-146,214`.
- **Bằng chứng ĐO THẬT:** 169–189 object/chapter, 13,2–15,1s/chapter; object có flag chỉ 8–13; lát đóng dấu 0–2/chapter.
- **Lý do gate:** đo toàn bộ để tìm thiểu số có flag; không đóng dấu lát sạch nên resume đo lại.
- **Hành động:** gate measure theo flag deferred/residue; đóng dấu lát sạch kèm clean digest.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **0,15–0,2 phút/chapter**. Rủi ro: sót ca uncleaned không flag.

## Nhóm 2 — Export

### Mục 10. Gate export quét chữ ký 3 lượt × P lát + editorial/layout 2 lượt
- **Vị trí:** `app/routers/export.py:27-30` (sig-ctx chỉ dùng ở refresh), `:264-277` (probe không sig-ctx), `:387-442` (snapshot: editorial 1 + layout 1 + probe P), `:444-473` (kiểm cuối probe P), `:730-770` (refresh stale), `:772-881`, `:863-875` (editorial/layout lần 2).
- **Bằng chứng:** ĐO THẬT group_key 0,60–0,98s/lần → ƯỚC TÍNH gate chữ ký riêng **115–188s/export** chapter seam 64 lát.
- **Lý do cắt:** ba lượt probe cùng chữ ký, hai lượt editorial/layout, manifest load ≥4 lần cho một lần xuất.
- **Hành động:** Mục 1 (group_key một lần) + truyền sig-ctx vào mọi probe; bỏ kiểm cuối trùng, thay bằng so revision.
- **Tiết kiệm/rủi ro:** gần hết 115–188s gate seam. Rủi ro: chapter sửa giữa lúc đóng gói, giữ kiểm file revision rẻ.

### Mục 11. Stitch re-encode PNG level 6 tuần tự
- **Vị trí:** `app/routers/export.py:200-262` (3 chỗ `save(format="PNG")` không `compress_level`), `:224-228` (chunk một lát cũng decode→encode), `:788` (`ZIP_STORED` đúng), `:795-862` (stitch tuần tự).
- **Bằng chứng ĐO THẬT replica:** chapter 64 lát stitch level6 ~96s so với level1 ~37s, file nhỏ hơn 9%. Tổng export seam ƯỚC TÍNH 3,5–5 phút.
- **Lý do sửa:** level 6 đắt mà chỉ nhỏ hơn 9%; chunk phủ toàn ảnh không cần encode lại.
- **Hành động:** `compress_level=1`; chunk một lát copy file; song song encode theo source-page kẹp 2.
- **Tiết kiệm/rủi ro:** **−59s/export** 64 lát đo nền. Rủi ro RAM canvas.

## Nhóm 3 — IO / Disk

### Mục 12. Tile seam leak, không sweep startup
- **Vị trí:** `app/render/global_seam.py:25` (LRU 8 entry), `:490-580`, `:517-519` (TemporaryDirectory trong cache), `:540` (tile PNG level 0), `:552,575` (eviction chỉ pop LRU).
- **Bằng chứng ĐO THẬT:** tile transient 300–358MB/chapter seam, LRU sống tối đa ~2,6GB; đêm chạy dọn tay 7,5GB; lúc audit còn 1,3GB tile sót.
- **Lý do cắt:** server chết là tile thành rác vĩnh viễn, không ai dọn.
- **Hành động:** sweep tile cũ hơn tuổi process lúc startup; tile level 1 hoặc `/tmp` thật; hạ LRU theo byte budget.
- **Tiết kiệm/rủi ro:** hết leak **300–358MB/lần server chết**, cache sống ~2,6GB → ~0,6GB. Rủi ro thấp.

### Mục 13. Manifest ghi full mỗi commit + giữ lại ~253MB/chapter
- **Vị trí:** `app/manifest_utils.py:230-…` (fragment-cache serialize), `:338-…` (ghi full payload + fsync + rotate `.bak`), `:407-…`, `:430-437` (externalize masks trừ khi có dirty set); caller không truyền dirty set: `app/ai_mode/job_finish.py:78-87`, `app/ai_mode/clean_rescue.py:190-214`.
- **Bằng chứng ĐO THẬT:** giữ lại ~253MB/chapter (raw 90 + processed 86 + output 77), 31 chapter = 7,8GB/đêm; ƯỚC TÍNH ghi ~320MB/chapter. Quota đầy dù `df` còn 41G vì trần quota user/home.
- **Lý do cắt:** ghi full payload mỗi commit dù chỉ đổi một lát; raw sliced PNG sinh lại được nhưng giữ vĩnh viễn.
- **Hành động:** truyền dirty set ở mọi caller một-lát; sau chapter xóa raw sliced PNG (~65MB/chapter); archive clean/output khi chốt.
- **Tiết kiệm/rủi ro:** −65MB/chapter ngay, archive lạnh −~135MB/chapter. Rủi ro: xóa clean thì sửa lại tốn LaMa.

## Nhóm 4 — Concurrency / Workers / OOM

### Mục 14. Workers lấy theo core máy client, server không kẹp
- **Vị trí:** `app/static/js/api.js:442-445` (`navigator.hardwareConcurrency` kẹp 1..8), gửi tại `app/static/js/ai-mode.js:743`, `api.js:366`, `main.js:172`, `upload.js:67`; server chỉ kẹp 1..8 tại `app/routers/ai_mode.py:34,473`, `app/schemas.py:58,193`; mặc định server đúng tại `app/parameters.py:112-114` nhưng UI ghi đè.
- **Bằng chứng:** cơ chế chắc chắn từ code; mở UI từ PC 8+ core → 8 page-worker trên VM ~1,5 CPU.
- **Lý do sửa:** phần cứng máy mở UI không liên quan phần cứng server chạy model.
- **Hành động:** server lấy `min(client, recommended_workers())`; bỏ hardwareConcurrency phía UI.
- **Tiết kiệm/rủi ro:** chặn kịch bản OOM/tranh chấp lớn nhất. Rủi ro thấp.

### Mục 15. Profile phần cứng nhìn sai VM
- **Vị trí:** `app/runtime_responsiveness.py:25-40` (cgroup cpu.max), `:116-120` (`visible_cpu_count`), `:125-137` (workers), `:139-183` (intra threads); `app/ort_utils.py:714-741` (OpenVINO ép arena/mem-pattern bật).
- **Bằng chứng ĐO THẬT:** code thấy cpu=4, RAM 7,8GB, low_mem=False; quota thật ~1,5 CPU/6GB → oversubscribe ƯỚC TÍNH ~2,7× CPU.
- **Lý do sửa:** mọi mặc định workers/threads/arena suy từ số sai.
- **Hành động:** env khai báo budget thật (`MANGA_CPU_BUDGET`, `MANGA_RAM_BUDGET_GB`) suy ra workers/OV threads/arena.
- **Tiết kiệm/rủi ro:** hết oversubscribe mặc định. Rủi ro khai sai thì chậm oan.

### Mục 16. OV threads 4 + NUM_STREAMS=1 + cv2 không cap + pool lồng nhau
- **Vị trí:** `app/ort_utils.py:449-464` (CTD/LaMa threads=4, NUM_STREAMS=1), `:745-756` (intra LaMa=4); session dùng chung `app/detector/ctd_mask.py:36-71`, `app/inpaint/lama_runtime.py:291-293`; không có `cv2.setNumThreads` ở đâu; pool PNG lồng `app/render/global_seam.py:331,399`; submit toàn bộ lát `app/pipeline.py:663-665,818-822`.
- **Bằng chứng ĐO THẬT:** LaMa cộng dồn/wall trung vị 0,85, cực trị 1,44 → một stream đã bão hòa; log có `bad_alloc`/OOM thật; parallel clean từng RSS 5,48GB trên cell 6GB.
- **Lý do gate:** tăng worker không tăng thông lượng model, chỉ tranh CPU/RAM.
- **Hành động:** OV threads suy từ CPU budget (1,5 CPU → 2), cap cv2 1–2, bounded submit ~2×workers, hạ workers khi RSS vượt ngưỡng.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **0–10% wall clean** + hết OOM. Cần A/B một chapter cố định.

### Mục 17. Queue chapter tuần tự tuyệt đối, không prefetch
- **Vị trí:** `app/ai_mode/queue.py:76-87,90-140`.
- **Bằng chứng:** cơ chế từ code; download+slice+detect chapter kế đứng yên trong lúc chapter hiện chờ API dịch.
- **Lý do sửa:** thời gian chờ API là thời gian chết của pipeline local.
- **Hành động:** prefetch download+slice, detect một worker khi clean xong, gate RAM/disk.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH bỏ download+detect khỏi đường tới hạn khi chạy Project/queue. Rủi ro tranh CPU/RAM.

## Nhóm 5 — UI preview

### Mục 18. Preview overlay HTML/CSS lệch rendered hệ thống
- **Vị trí:** `app/static/js/editor.js:485-493`; `app/static/js/review-stitch/strip.js:14-31`; `app/static/js/review-stitch/overlays.js:47-110` (cỡ chữ kẹp 11–34px tại `:109`, font rơi về Comic Neue tại `:106`); backend fit 8–96px tại `app/render/page_renderer.py:298-373`.
- **Bằng chứng:** lệch từ code: bubble lớn preview nhỏ hơn thật, bubble chật preview tràn không báo, ngắt dòng khác, object backend skip vẫn hiện.
- **Lý do sửa:** preview một đằng, bản xuất một nẻo.
- **Hành động:** hiển thị ảnh rendered backend làm proof, hoặc trả cỡ chữ/dòng backend đã fit xuống overlay.
- **Tiết kiệm/rủi ro:** 0 phút chạy; hết sai lệch preview. Rủi ro đồng bộ khi sửa chữ.

### Mục 19. Variant `rendered` chết
- **Vị trí:** `app/static/js/review-stitch/state.js:2,62`; `app/static/js/review-stitch/index.js:517-518,830` (`syncVariant()` ép `"clean"`); `app/static/js/review-stitch/strip.js:21-22,67-69,186-188` (nhánh dựa URL không ai gán); backend `page["rendered"]` là bool tại `app/render/identity.py:229`, `app/manifest_utils.py:475-499,505`; endpoint thật `app/routers/image.py:52-101`.
- **Bằng chứng:** không nút/phím nào gán `"rendered"`; ép bằng console cũng rơi về clean.
- **Lý do cắt/bật:** đường chết gây hiểu nhầm đã có proof rendered.
- **Hành động:** bật nút Clean/Rendered/Original dùng endpoint sẵn có, hoặc xóa nhánh chết.
- **Tiết kiệm/rủi ro:** 0 phút. Rủi ro thấp.

### Mục 20. Strip tải mọi lát full-res + mỗi request ảnh parse lại toàn manifest
- **Vị trí:** `app/static/js/review-stitch/strip.js:60-200`; `app/routers/image.py:61-101` (load manifest full mỗi request, không resize/thumbnail/cache header); peek đổi src mọi lát `index.js:474-500`.
- **Bằng chứng ĐO THẬT:** chapter 67 lát clean PNG 73,4MB, decode ~379MB; parse manifest tốn 130–310ms CPU/request, cuộn hết chapter ~14 CPU-giây parse lặp.
- **Lý do cắt:** ảnh hiển thị nhỏ nhưng tải full-res; manifest parse lại cho từng ảnh.
- **Hành động:** cache manifest đã parse theo (chapter, mtime_ns, size); ảnh preview resize/webp + thumbnail, full-res khi zoom sâu.
- **Tiết kiệm/rủi ro:** bỏ 130–310ms CPU/request ảnh; mở chapter từ 73MB xuống vài MB ƯỚC TÍNH. Rủi ro cache stale.

## Nhóm 6 — Detect: chạy model thừa lượt

### Mục 21. Braille-UI quét vô điều kiện, 0 box ròng
- **Vị trí:** `app/detector/kiuyha_detector.py:298-308`; `app/detector/kiuyha_legacy.py:661-710` (tối đa 4 vùng màu × 2 lượt thẳng/xoay, điều kiện vùng màu chưa phủ ≥30% tại `:682-689`, không kiểm tra có chữ).
- **Bằng chứng ĐO THẬT:** 36 lượt inference, 4,36s/22 lát (~25% detect, khâu đơn lẻ tốn nhất), **0 box ròng** sau NMS; lát art không chữ vẫn bị quét 6–8 lượt.
- **Lý do gate:** chạy cả trên vùng không chữ.
- **Hành động:** chỉ chạy khi có bằng chứng UI/chat chưa phủ; không xóa hẳn vì từng cứu UI nghiêng.
- **Tiết kiệm/rủi ro:** trong gói Mục 24. Rủi ro gate sai mất box UI nghiêng hiếm.

### Mục 22. Rotated fallback phạt lát rỗng
- **Vị trí:** `app/detector/kiuyha_detector.py:266-267`; `app/detector/kiuyha_legacy.py:342-357` (xoay 90° hai chiều, 2 lượt).
- **Bằng chứng ĐO THẬT:** 20 lượt, 2,48s/22 lát (14%), **0 box**; 10/22 lát dính, phần lớn lát art không chữ.
- **Lý do gate:** manhwa ngang gần như không có chữ dọc; lát càng trống càng bị phạt.
- **Hành động:** tắt mặc định cho manhwa ngang; chỉ bật theo format/series có chữ dọc hoặc mật độ mực cao bất thường.
- **Tiết kiệm/rủi ro:** trong gói Mục 24. Rủi ro thấp với manhwa.

### Mục 23. Page windows vô điều kiện vì aux tắt mặc định
- **Vị trí:** `app/detector/kiuyha_detector.py:256-262` (chỉ bỏ qua khi có aux session và lát ngắn); aux tắt mặc định `app/detector/segmenter.py:263-270`; `app/detector/kiuyha_legacy.py:444`.
- **Bằng chứng ĐO THẬT:** 22 lượt/22 lát, 2,69s (16%); cộng coarse+rescue chỉ thêm 4/105 box (nhãn thẻ/UI nhỏ lát dài).
- **Lý do gate:** lát ngắn coarse đã đủ độ phân giải vẫn chạy thêm một lượt; điều kiện skip không bao giờ đúng ở mặc định.
- **Hành động:** gate theo chiều cao lát (ngưỡng ~2.600px cần đo thêm).
- **Tiết kiệm/rủi ro:** cắt hẳn cùng Mục 21/22/24 đưa detect 0,78→0,20s/lát, ƯỚC TÍNH ~1,7 phút/chapter nhưng mất 4 box nhãn nhỏ; gate theo chiều cao tiết kiệm ít hơn. Rủi ro mất nhãn UI nhỏ lát dài nếu ngưỡng sai.

### Mục 24. Bubble mask gắn cho mọi box ở detect, kể cả box preserve
- **Vị trí:** `app/detector/kiuyha_detector.py:332-333`; `app/detector/geometry_nms.py:211-217`.
- **Bằng chứng ĐO THẬT:** 1,56s/22 lát (9% detect), không sinh box. Ablation gộp Mục 21+22+24: 0,780→0,326s/lát, box giữ **105/105**.
- **Lý do gate:** gắn mask cho box SFX/credit chắc chắn preserve là việc thừa; segment còn gắn lại lần nữa (Mục 28).
- **Hành động:** chỉ gắn cho box sẽ dịch, hoặc bỏ ở detect để segment gắn một lần.
- **Tiết kiệm/rủi ro:** gói Mục 21+22+24 ĐO THẬT **−58% detect_fast**, ƯỚC TÍNH **~1,3 phút/chapter**. Rủi ro: rà downstream đọc `bubble_mask` trước segment.

## Nhóm 7 — Clean segment / seam / verify

### Mục 25. Enhanced + opponent letter mask không thắng lần nào, gọi chồng hai nhánh
- **Vị trí:** `app/detector/kiuyha_segment.py:199-254` (opponent `:231-236`, enhanced `:245-253`), gọi lần hai ở nhánh fragment `app/detector/kiuyha_segment.py:322-334`; định nghĩa `app/detector/segmenter.py:486-518`, `:660-710`.
- **Bằng chứng ĐO THẬT:** ablation tắt cả hai: wall segment −26%, output **giống hệt từng pixel** trên 81 piece/26 lát.
- **Lý do gate:** hai fallback không thắng lần nào trên tập đo, lại bị gọi chồng.
- **Hành động:** chỉ chạy khi CTD coverage cực thấp và box không phải SFX/preserve; bỏ lần gọi trùng ở nhánh fragment; A/B một chapter thật trước khi tắt hẳn.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH 0,16–0,39 phút/chapter. Rủi ro trung bình: tập đo chưa phủ hết dạng chữ.

### Mục 26. Rotated letter mask, nhánh blind-diagonal phòng thủ quá tay
- **Vị trí:** `app/detector/kiuyha_segment.py:204-216`; `app/detector/segmenter.py:714-776` (probe CTD ±90°, 2 lượt).
- **Bằng chứng ĐO THẬT:** ~20% segment; ablation tắt: wall −25%, chỉ mất 1/81 piece safe, mask −0,4% px.
- **Lý do siết:** box gần vuông ở manhwa ngang vẫn bị probe xoay.
- **Hành động:** chỉ khi box cao/hẹp rõ và CTD gần như mù; bỏ blind-diagonal cho box vuông.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH tới 0,30 phút/chapter; chồng lấp một phần với Mục 25. Rủi ro thấp–trung.

### Mục 27. Seam repaint tuần tự từng lát
- **Vị trí:** `app/ai_mode/job_seams.py:91-166`, vòng tuần tự `:119-162`, mỗi lát một `pipeline_fix` đầy đủ.
- **Bằng chứng ĐO THẬT:** 14 chapter có mirror tốn 5,7–61,2s/chapter so với 0,3–0,6s khi không mirror; phần vượt 407,6s/31 chapter, ~6,5s/mirror.
- **Lý do sửa:** các lát độc lập nhưng chạy nối tiếp.
- **Hành động:** song song hoá theo lát, khóa manifest khi clear queue; hoặc gộp rect vào manual-mask của clean stage.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH ~0,2 phút/chapter trung bình, 0,35–0,45 phút/chapter bị ảnh hưởng. Rủi ro thấp.

### Mục 28. Attach bubble mask trong segment trùng detect
- **Vị trí:** `app/detector/kiuyha_segment.py:427-429`; cùng hàm `app/detector/geometry_nms.py:211-217` đã chạy ở detect (Mục 24).
- **Bằng chứng ĐO THẬT:** ~13% segment timer (3,1% clean wall).
- **Lý do gate:** gắn lại mask đã có cho mọi box.
- **Hành động:** chỉ derive lại khi geometry đổi sau segment/split/clamp.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH ~0,20 phút/chapter. Rủi ro thấp. Không trùng tiết kiệm với Mục 24.

### Mục 29. Verify-cleanup + annulus chỉ ghi, không tự sửa
- **Vị trí:** `app/inpaint/cleanup_verification.py:116` (verify), `:150-195` (in-box), `:196-368` (annulus, đã gate seed gần mép tại `:209-235`).
- **Bằng chứng ĐO THẬT:** verify = 0,4% clean wall; ablation tắt annulus residue 35→23 trên 26 lát, tức annulus mua 12 region thật; verify ghi 35 residue, không tự sửa clean.
- **Lý do hạ:** chi phí tuyệt đối rất nhỏ; chỉ đáng hạ kèm hợp nhất gate (Mục 37), không làm riêng.
- **Hành động:** giữ in-box trên đường chính; annulus chỉ hạ khi hợp nhất gate.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH ~0,05 phút/chapter gộp balloon, không cộng vào tổng clean. Rủi ro mất bằng chứng mực ngoài box.

## Nhóm 8 — Slicer / supplemental seam

### Mục 30. Slicer ghi PNG lát + content-row-mask quét trùng pixel
- **Vị trí:** `app/downloader/slicer.py:148` (PNG), `:184`, `:408-489`, `:532-546`, `:664-713` (Canny full-res `:667` rồi Canny half-res `:670-681` + color deviation `:703-711` trên cùng ảnh).
- **Bằng chứng ĐO THẬT tỉ lệ:** slice 21–33s/chapter đo phình do tranh CPU; ghi PNG ~45%, content-row-mask ~22% wall slicer. Slicer nằm ngoài 474,8 phút stage đã báo.
- **Lý do cắt:** hai lớp Canny + color quét trùng toàn bộ pixel; PNG trung gian còn bị encode lại ở clean/render.
- **Hành động:** content-mask chỉ half-res; slice trung gian nén thấp/JPEG chất lượng cao.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **0,15–0,25 phút/chapter** ngoài stage đã báo. Rủi ro trung bình: đổi format chạm downstream, cần so cut/unsafe.

### Mục 31. Text-forbidden guard của slicer chạy Kiuyha trên band sẽ quét lại
- **Vị trí:** `app/downloader/slicer.py:37-110`, nhánh fallback `:452-463`, nhánh local-verify `:464-481`.
- **Bằng chứng ĐO THẬT:** 2–5 lượt gọi/chapter, 0,8–7,5s/chapter đo phình; ablation tắt guard: số lát/unsafe/overlap không đổi, guard chỉ dời đúng 1 cut/chapter.
- **Lý do gate:** detect stage sau quét lại toàn lát.
- **Hành động:** bỏ nhánh local-verify khi cut đã safe; giữ nhánh fallback rộng.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH 0,02–0,1 phút/chapter. Rủi ro thấp.

### Mục 32. Supplemental seam detect chạy full detect trên strip hẹp
- **Vị trí:** `app/pipeline.py:622-643`; `app/pipelines/manhwa.py:213-320`, strip `:292-298` gọi full coarse+page+braille+rotated.
- **Bằng chứng ĐO THẬT:** 29 attempt, wall 58,4s đo phình; trả 140 box, chỉ **2 box cắt ngang core**, 138/140 trùng detect thường.
- **Lý do gate:** strip hẹp không cần braille/rotated/page-windows.
- **Hành động:** raw một lượt + rescue cho seam strip.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH 0,02–0,05 phút/chapter, nằm trong detect stage nên không cộng với Mục 24. Rủi ro trung bình: phải giữ 2 box core-crossing.

## Nhóm 9 — Blocker/QC: phần cắt và hạ hậu kiểm

Số nền ĐO THẬT 31 chapter: 1.809 unique blockers (58,4/chapter, 0 chapter sạch), trước dedup 2.721 lượt nhắc từ 5 nguồn, 845 lượt (31,1%) là nguồn thứ hai của cùng một lỗi; review+finish = 33,0/474,8 phút (7,0%).

### Mục 33. Genre classify mỗi chapter
- **Vị trí:** `app/translation/reader_first.py:653-671`; `app/translation/pass2_translate.py:215-267` (sample tối đa 70 dòng, 1 request); `app/ai_mode/chapter_flow.py:347-351` (`generic-webtoon` bị null hoá), `:539-543` (chỉ ghi manifest chapter, không ghi series).
- **Bằng chứng ĐO THẬT:** 1 request/chapter; Pick Me Up 26 request/26 chapter cùng một series.
- **Lý do cắt:** genre là thuộc tính series, không phải chapter; kết quả không ghi series nên chapter sau classify lại.
- **Hành động:** classify một lần/series, ghi series memory, persist cả `generic-webtoon`.
- **Tiết kiệm/rủi ro:** 1 request text/chapter (1.619 prompt + 1,07s/chapter đo ở Mục 54). Rủi ro thấp.

### Mục 34. Pass1.5 save filter dead có dây
- **Vị trí:** `app/translation/pass15_save.py:61-62` (mặc định tắt), `:169-260`; `app/ai_mode/job.py:426-439,457-463,589-596`; `app/page_processing.py:576-581`; report merge `app/ai_mode/job_finish.py:120-129`.
- **Bằng chứng ĐO THẬT:** mặc định tắt = 0 request; khi bật tốn 1 request vision/lát.
- **Lý do xóa:** trùng phân loại kind Pass1 đã làm; tắt mặc định vẫn phải bảo trì.
- **Hành động:** xóa filter + dây nối + report merge.
- **Tiết kiệm/rủi ro:** 0 phút ở mặc định; bỏ nguy cơ bật nhầm. Rủi ro: kiểm tra env thực tế trước khi xóa.

### Mục 35. `screen()` art-screen dead code thuần
- **Vị trí:** `app/pipeline.py:694`; `app/page_processing.py:525,754,789-791`; caller truyền None: `app/routers/chapters.py:132,147,456`, `app/page_processing_jobs.py:100`.
- **Bằng chứng ĐO THẬT grep:** không caller nào truyền hàm screen thật; runtime 0.
- **Lý do xóa:** tham số chết xuyên bốn tầng.
- **Hành động:** xóa tham số `screen` và nhánh điều kiện.
- **Tiết kiệm/rủi ro:** 0 runtime, giảm bề mặt code. Rủi ro thấp.

### Mục 36. Local CTD review tắt mặc định, trùng verify + rescue
- **Vị trí:** `app/ai_mode/chapter_flow.py:57-145` (mặc định `MANGA_LOCAL_REVIEW_CTD=0`, comment `:64-66` tự ghi ~7–8 phút/chapter khi bật); `app/ai_mode/job.py:684-700`.
- **Bằng chứng ĐO THẬT:** review stage thật 7,0 phút/31 chapter toàn seam; `qc_*`/`review_sheets` = 0 cả 31 chapter.
- **Lý do xóa:** trùng verify-cleanup in-box (Mục 29) + pre-render rescue; chính code đã tắt vì chậm.
- **Hành động:** xóa thân local CTD + `_verify_repaint`, giữ seam repaint (Mục 27).
- **Tiết kiệm/rủi ro:** 0 ở mặc định; bỏ nguy cơ bật lại 7–8 phút/chapter. Rủi ro thấp.

### Mục 37. Editorial + layout view + ledger đếm trùng một lỗi ba lần
- **Vị trí:** finish gate `app/manifest_blockers.py:143-426` (9 kind); editorial `app/editorial_gate.py:39-502` (20 kind) gọi tại `app/ai_mode/job_finish.py:94-105`; layout view `app/routers/render_snapshot.py:38-48` gọi `job_finish.py:87-92`; ledger `app/blocker_ledger.py:16-37,56-170` gọi `job_finish.py:110-117`; stage-error không link page/object `app/blocker_ledger.py:124-144`.
- **Bằng chứng ĐO THẬT:** 2.721 lượt nhắc → 1.876 ledger entries; retained_ink đếm 2 nguồn 321/321 (100%); missing_translation 485/906 bị cả hai gate bắt; 7 lát đếm 3 lần thành 21 blockers.
- **Lý do hợp nhất:** cùng một lỗi bị ba tầng suy lại độc lập, ledger tồn tại để khử trùng số đếm của chính chúng.
- **Hành động:** giữ finish gate duy nhất, chuyển kind riêng thật của editorial (join/seam/overlap `app/editorial_gate.py:234-275`, unaccounted candidate) vào đó, xóa layout view trùng và ledger.
- **Tiết kiệm/rủi ro:** bỏ 845 lượt nhắc trùng (31,1%); ƯỚC TÍNH **0,3–0,7 phút/chapter**. Unique count không tự giảm nhờ hợp nhất. Rủi ro trung bình: export/series-memory đang đọc các counter này.

### Mục 38. Render guard stack vestigial 13/14 guard dead
- **Vị trí:** 14 layout reason `app/routers/render_snapshot.py:20-35`; producer sống duy nhất `invalid_geometry` tại `app/render/page_renderer.py:429`; fit guards `app/manifest_blockers.py:10-22`; nhánh chết `app/routers/render_snapshot.py:368-373`.
- **Bằng chứng ĐO THẬT:** `render_fit_blockers=0` và `render_layout_blockers=0` cả 31/31 chapter.
- **Lý do xóa:** nhãn chết trong snapshot/JS/test; stack chạy không bắt gì.
- **Hành động:** xóa 13 reason + fit-guard thừa, giữ `invalid_geometry`.
- **Tiết kiệm/rủi ro:** CPU ~0; giảm kind trên giấy 50/34 về gần số sống 31/25. Rủi ro manifest cũ mất nhãn hiển thị.

### Mục 39. Background OCR quét mọi box toàn chapter
- **Vị trí:** `app/translation/reader_first.py:263-290` (mọi box ≥14×14px), chờ tối đa 8s tại `:554-563`.
- **Bằng chứng:** ƯỚC TÍNH, chưa đo CPU riêng; OCR song song Pass1 tranh CPU detect/clean; giá trị thật chỉ ở promotion cứu bubble bị skip.
- **Lý do hạ:** phần lớn box Pass1 đọc được rồi, OCR nền là dự phòng cho thiểu số.
- **Hành động:** chỉ OCR box bubble skip/trống sau Pass1.
- **Tiết kiệm/rủi ro:** CPU tranh chấp chưa đo; bỏ chờ đuôi 8s. Rủi ro promotion chậm hơn, đo số promotion thật trước.

### Mục 40. Leak check kiểm ba lần, hai chuẩn miễn khác nhau
- **Vị trí:** lần 1 `app/ai_mode/chapter_flow.py:747-764`; lần 2 `app/manifest_blockers.py:314-343`; lần 3 `app/editorial_gate.py:285-292`.
- **Bằng chứng ĐO THẬT:** `translation_language` chỉ 14/1.809 unique (0,8%); exemption không nhất quán nên qua cổng này vẫn dính cổng kia.
- **Lý do hạ:** ba lần kiểm cùng một điều kiện.
- **Hành động:** giữ một lần ở gate hợp nhất (Mục 37), re-derive từ source, bỏ flag lúc ghi.
- **Tiết kiệm/rủi ro:** CPU ~0; bỏ một nguồn blocker trùng. Rủi ro thấp.

### Mục 41. Annulus verify hạ hậu kiểm
- **Vị trí:** `app/inpaint/cleanup_verification.py:196-368`, đã gate seed gần mép `:209-235`. Chi tiết ở Mục 29, không lặp tiết kiệm.
- **Bằng chứng ĐO THẬT:** verify 0,4% clean wall; annulus mua 12/35 residue regions.
- **Lý do hạ:** chỉ đáng làm kèm Mục 37.
- **Hành động:** hạ kèm hợp nhất gate nếu còn muốn.
- **Tiết kiệm/rủi ro:** ~0,05 phút/chapter đã ghi ở Mục 29, không cộng thêm.

### Mục 42. Settle-blanks stamp tiền trạm
- **Vị trí:** `app/ai_mode/job_seams.py:233-275`, gọi đầu render `app/ai_mode/job_rendering.py:76`; dấu chỉ để editorial đếm `app/editorial_gate.py:311-320`.
- **Bằng chứng:** ƯỚC TÍNH CPU quét rẻ, chưa đo riêng.
- **Lý do hạ:** gate tự suy được từ translation rỗng + source.
- **Hành động:** bỏ stamp, gate hợp nhất tự phân loại blank, giữ logic miễn credit strict trong gate.
- **Tiết kiệm/rủi ro:** ~0 đo được; bỏ một vòng ghi manifest dưới lock. Rủi ro thấp.

### Mục 43. Coverage record tiền trạm + zero-box báo động giả
- **Vị trí:** `app/editorial_coverage.py:67-92`; gọi tại `app/ai_mode/chapter_flow.py:207,306,860`, `app/ai_mode/job_finish.py:85`; zero-box producer `app/page_processing.py:998-1001` chỉ dựa `gray.std()`.
- **Bằng chứng ĐO THẬT:** `coverage_unchecked` 143/1.809 (7,9%) = 104 content-heavy zero-box + 39 lát chưa check; kiểm mắt 9/10 lát zero-box không có chữ nào, 1 lát chỉ SFX preserve.
- **Lý do hạ:** `content_heavy` đo biến thiên hình, không đo có chữ; record tiền trạm ghi trạng thái để gate đếm lại.
- **Hành động:** gộp vào gate hợp nhất; phân biệt có nội dung hình với có chữ bằng bằng chứng mực/component; bỏ record trung gian.
- **Tiết kiệm/rủi ro:** giảm tới ~104 blocker nhiễu/31 chapter nếu miễn đúng lát art; CPU ~0. Rủi ro: lát detect hụt thật vẫn phải bị bắt.

### Mục 44. Token/cache report merge mọi chapter ở ba điểm
- **Vị trí:** `app/ai_mode/job_finish.py:118-136`; `app/ai_mode/chapter_flow.py:912-913`; `app/ai_mode/job.py:971-972,1051-1052`.
- **Bằng chứng:** ƯỚC TÍNH CPU merge rẻ; số token/cache chỉ dùng khi audit, không quyết định gì trên đường chapter.
- **Lý do hạ:** sản xuất số đo mọi chapter ở ba điểm merge.
- **Hành động:** chỉ merge khi audit/export report, giữ ledger thô.
- **Tiết kiệm/rủi ro:** ~0 phút/chapter. Rủi ro thấp: kiểm tra consumer đọc ngay sau finish.

## Nhóm 10 — Vi phạm luật SFX/credit preserve

### Mục 45. SFX trong bubble preserve vẫn hard-block
- **Vị trí:** `app/ai_mode/chapter_flow.py:586-656` (trong bubble chỉ gắn `i_t3_skipped_bubble` tại `:653-656`, không stamp preserve; ngoài bubble stamp tại `:664-665`); finish `app/manifest_blockers.py:258-303`; editorial `app/editorial_dispositions.py:156-164` (vision_kind `sfx` là story-like) → `app/editorial_gate.py:343-355`.
- **Bằng chứng:** code-path verify trực tiếp; chưa tách được số ca trong 906 missing_translation từ JSON.
- **Lý do sửa:** SFX preserve nguyên bị tính lỗi dù không double-text, không clean phá art — trái luật preserve.
- **Hành động:** stamp preserve cho bubble SFX đã quyết preserve, miễn cả hai gate như SFX ngoài bubble.
- **Tiết kiệm/rủi ro:** giảm unique thật, mức chưa đo. Rủi ro dialogue thật bị gọi nhầm sfx được miễn oan; giữ nhánh `sfx_speech_conflict` `app/ai_mode/chapter_flow.py:626-640`.

### Mục 46. `preserve_conflict` chỉ đo geometry, không kiểm chứng double-text/clean phá art
- **Vị trí:** sinh tại `app/manifest_blockers.py:214-238`; geometry `app/region_policy.py:30,55-85,145-182`; renderer không vẽ object trong preserve region `app/routers/render_snapshot.py:290-298`.
- **Bằng chứng ĐO THẬT:** 355/1.809 unique (19,6%, 30/31 chapter), reason duy nhất `speech_object_inside_preserve_region`.
- **Lý do sửa:** blocker đo nguy cơ thoại bị nuốt, không đo vi phạm preserve; không có chữ dịch đè art để đo.
- **Hành động:** chỉ block khi có bằng chứng chữ dịch đè/clean phá art preserve, hoặc dialogue thật bị preserve region nuốt mất bản dịch; SFX/credit preserve nguyên thì miễn.
- **Tiết kiệm/rủi ro:** nhóm giảm unique tiềm năng lớn nhất (355), mức thật cần triage ảnh. Rủi ro nới quá tay nuốt thoại thật.

### Mục 47. Residue của SFX nguyên vẹn bị tính retained ink
- **Vị trí:** `app/inpaint/cleanup_verification.py:127-136` (chỉ loại preserve region, không loại disposition; comment `:132-133` tự nhận); editorial residue `app/editorial_gate.py:443-447`, unboxed không check resolved `:483-502`; finish đòi translation không rỗng `app/manifest_blockers.py:376-377`, comment stale `:347-349`.
- **Bằng chứng ĐO THẬT:** retained_ink 321/1.809 (17,7%), đếm 2 nguồn 321/321; chưa tách phần thuộc SFX nguyên vẹn.
- **Lý do sửa:** mực SFX giữ nguyên theo luật bị ghi residue rồi thành blocker.
- **Hành động:** loại box/object disposition preserve/SFX/credit khỏi verify + editorial residue kể cả unboxed; sửa comment stale.
- **Tiết kiệm/rủi ro:** giảm unique thật, mức chưa đo. Rủi ro miễn theo disposition của chính box, không miễn theo vùng lân cận.

## Nhóm 11 — Translate: token và latency

Nền ĐO THẬT: Pick Me Up 26 chapter = 950 request, 5.079.025 prompt (195.347/chapter), latency API 161,5s/chapter, translate stage 196,6s/chapter. Monster 5 chapter = 193.033 prompt/chapter.

### Mục 48. Pass1 chạy tuần tự từng turn
- **Vị trí:** `app/translation/reader_first.py:296-303` (đóng gói turn), `:310` (vòng for tuần tự), `:371` (gọi từng turn, không ThreadPool); sheet mode cũ song song tại `:438-442` không phải đường đang chạy.
- **Bằng chứng ĐO THẬT:** Pass1 562 request/26 chapter, latency **122,3s/chapter tuần tự**, cục latency lớn nhất của translate.
- **Lý do song song:** turn sau chỉ phụ thuộc transcript/cast registry, không phụ thuộc ảnh turn trước.
- **Hành động:** song song hoá turn trong giới hạn concurrency đã verify của lane (SovInfra chưa verify >2), giữ cast registry seed.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **50–70s/chapter**, token không đổi. Rủi ro cast continuity, rate-limit lane.

### Mục 49. Pass1 ảnh nguyên pixel PNG, 3 lát/request
- **Vị trí:** `app/translation/pass1_read.py:18` (`SESSION_PAGES_PER_TURN=3`), `:19-21` (trần 9 MP/turn), `:179-190` (PNG lossless nguyên pixel), `:457-463`.
- **Bằng chứng ĐO THẬT:** 1.640 ảnh, median 1,94 MP, tổng upload 2,14GB/26 chapter; ảnh ≈ **82% prompt Pass1**; Pass1 = 75,6% prompt Pick, 88,9% Monster.
- **Lý do gate:** token tính theo pixel nên co ảnh là đòn token lớn nhất; nhưng chưa có A/B bác bỏ lý do giữ nguyên pixel cho chữ nhỏ.
- **Hành động:** A/B co 0,85 và 0,75 đo recall Pass1 trước khi bật; cân nhắc 4 lát/turn.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH co 0,85 → **~33,8k prompt/chapter**; 0,75 → **~53,3k/chapter**; 4 lát/turn ~6,1k/chapter. Rủi ro cao nếu chưa A/B: recall chữ UI nhỏ.

### Mục 50. Cache Pass1 ~0% + probe lại mỗi chapter
- **Vị trí:** `app/translation/pass1_read.py:426-463` (system đóng băng, ảnh cuối); `app/translation/session_cache.py:310-335` (monitor), khởi tạo mới mỗi chapter `app/translation/reader_first.py:292`; history window `:337-366`.
- **Bằng chứng ĐO THẬT:** Pass1 cached **0,2%** Pick, **0** Monster; lane tạo 3,81M created-cache token nhưng hit 1/562 call có ảnh; system đúng 2.839 chars ở 721/721 request nên ordering đã đúng, đây là giới hạn provider.
- **Lý do gate:** trả history dài cho lane vision-no-cache là token không được cache cứu; probe lại mỗi chapter lặp khoản thừa.
- **Hành động:** persist cache-mode theo (provider, model, stage); lane no-cache với ảnh vào thẳng rolling window một turn.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH ~775 token/chapter phần probe + ổn định mode Pass2. Rủi ro thấp, cần TTL/re-probe.

### Mục 51. Pass2 history + system gấp 5,8× script
- **Vị trí:** `app/translation/pass2_translate.py:17` (chunk 30, trùng `app/translation/pass2_helpers.py:13`), `:373-385` (frozen system), `:388-437` (history packet).
- **Bằng chứng ĐO THẬT:** Pass2 text 3.057.980 chars = system 909.743 + history 1.696.477 + script 451.760; overhead gấp **5,8×** nội dung dịch; cached Pass2 54,7% Pick.
- **Lý do tỉa:** history append-only chỉ đáng giá khi hit-rate cache cao.
- **Hành động:** tỉa history theo hit-rate đo được + persist cache-mode (Mục 50); chunk 60 chỉ sau khi xử lý leak (Mục 52).
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH history −70% → **~14,2k prompt/chapter gross**. Rủi ro xưng hô/glossary continuity.

### Mục 52. Pass2 leak-repair gửi lại toàn bộ chunk cho vài id
- **Vị trí:** predicate `app/translation/pass2_helpers.py:191-193`; repair `app/translation/pass2_translate.py:535-578`, dựng payload `:539`.
- **Bằng chứng ĐO THẬT:** Pick 107 request/398.786 prompt/126,7s (**4,9s/chapter**), 94,8% cached nên tốn round-trip/latency hơn token; Monster cùng model/lane chỉ 4 request — bất thường chưa có counter kết luận.
- **Lý do gom:** sửa vài id bằng payload nguyên chunk là thừa; rescue vòng 1 đã tồn tại.
- **Hành động:** counter id/repair trước; gom cuối chapter một call hoặc đẩy vào rescue; payload slim.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **~3,7s latency/chapter**, bỏ 81 round-trip/26 chapter. Rủi ro thấp.

### Mục 53. Pass2 rescue 2 vòng mang history đầy đủ
- **Vị trí:** `app/translation/reader_first.py:895-935` (vòng 12 rồi 4); Pass1 rescue `app/translation/pass1_read.py:694-698` rẻ, không cắt.
- **Bằng chứng ĐO THẬT:** rescue Pass2 72 call/261.149 prompt/125,0s ≈ **10,0k prompt + 4,8s/chapter**, cuối cùng vẫn missing 63 dòng; hiệu quả riêng vòng 2 không đo được vì không counter.
- **Lý do gate:** payload history đầy đủ cho 3–4 dòng là thừa; chưa biết vòng 2 mua bao nhiêu dòng.
- **Hành động:** counter theo vòng trước khi cắt; slim payload rescue.
- **Tiết kiệm/rủi ro:** chưa ước tính phần vòng 2; slim payload ~3,1k prompt gross/call. Rủi ro cắt vòng làm tăng missing.

### Mục 54. Series-memory không bao giờ settle, genre lật nhãn mỗi chapter
- **Vị trí:** gate học `app/ai_mode/job_finish.py:145-170` (bất kỳ blocker nào cũng defer); genre `app/translation/pass2_translate.py:215-234`, caller `app/translation/reader_first.py:663`; `generic-webtoon` bị vứt `app/ai_mode/chapter_flow.py:349-351`.
- **Bằng chứng ĐO THẬT:** `series_memory_deferred` **31/31 chapter**; genre 26 request/42.102 prompt/27,8s = **1.619 prompt + 1,07s/chapter**; nhãn lật hunter-gate 20 / generic 5 / sports 1, đổi Pass2 system và semantic key.
- **Lý do sửa:** gate blocker chặn cả phần học rủi ro thấp (genre/setting) lẫn rủi ro cao (glossary/address).
- **Hành động:** học riêng genre/setting bất chấp blocker, persist `generic-webtoon`; glossary/address giữ gate cũ. Gộp tiết kiệm genre với Mục 33, không cộng đôi.
- **Tiết kiệm/rủi ro:** trực tiếp 1,6k prompt + 1,1s/chapter đã ghi ở Mục 33; gián tiếp ổn định prompt/key chưa tách số. Rủi ro thấp.

### Mục 55. Memory summary trả tiền mỗi chapter, hai hệ memory chồng nhau
- **Vị trí:** `app/project_mode/memory_chapter.py:148` (story_notes cap 1.500 chars vào mọi Pass2 chunk), `:417` (sample cap 12.000 chars), `:457`.
- **Bằng chứng ĐO THẬT:** 27 request/59.941 prompt/61,1s ≈ **2,3k prompt + 2,35s/chapter**; chưa có A/B chứng minh summary cải thiện dịch; series-memory đồng thời không học được gì (Mục 54).
- **Lý do cắt/gate:** hai hệ memory cùng tồn tại, một hệ tốn call/chapter chưa chứng minh giá trị.
- **Hành động:** shrink/bỏ summary hoặc tóm tắt mỗi 3–5 chapter; A/B trước khi giữ.
- **Tiết kiệm/rủi ro:** ƯỚC TÍNH **1,5–2,2k prompt + ~2,3s/chapter**. Rủi ro mất context chưa đo.

### Mục 56. Semantic cache không counter, key quá chặt
- **Vị trí:** `app/translation/translation_cache.py:45-87` (key gồm context_digest, menu_hash…); caller `app/translation/pass2_translate.py:127-146`; store/restore `app/translation/reader_first.py:694-751`.
- **Bằng chứng ĐO THẬT:** không có counter hit/miss ở đâu; main chunk-call khớp `ceil(script/30)` nên không range nào được skip trọn trong 31 chapter. Key chứa story_notes đổi mỗi chapter (Mục 55) và genre lật nhãn (Mục 54).
- **Lý do gate/nới:** hit xuyên chapter gần như không thể với key hiện tại; không counter thì không biết mua được gì.
- **Hành động:** thêm counter hit/miss; nới key cho dòng UI/system ngắn lặp lại.
- **Tiết kiệm/rủi ro:** chưa ước tính được. Rủi ro nới key: dịch stale context.

### Mục 57. Checkpoint translate bị discard khi resume
- **Vị trí:** `app/translation/reader_first_checkpoint.py:112-176` (không fresh thì state mới rỗng, Pass1 rows cũ bị bỏ), `:143-157`; `app/translation/session_cache.py:341-387`; rows lưu sau mỗi turn `app/translation/reader_first.py:406-408`.
- **Bằng chứng ĐO THẬT:** 4 chapter discard nguyên lượt: **119 request, 624.612 prompt (12,3% tổng Pick), 510s latency**, trung bình **24.024 prompt + 19,6s/chapter**.
- **Lý do sửa:** fingerprint lệch do setting/genre tự suy ra không đáng một lượt đọc lại nguyên chapter.
- **Hành động:** checkpoint sống qua restart; giữ Pass1 rows khi lệch do setting/genre tự suy ra; counter discard vào report.
- **Tiết kiệm/rủi ro:** ĐO THẬT **24,0k prompt + 19,6s/chapter**. Không đổi chất lượng nếu giữ đúng rows cùng nội dung.

### Mục 58. Phần 0-token thiếu counter nên chưa chứng minh giá trị
- **Vị trí:** glossary enforce `app/translation/pass2_helpers.py:125-168`, gọi `app/translation/reader_first.py:938-949` (đã có biến đếm nhưng không surface); background OCR `app/translation/reader_first.py:259-290` (xem Mục 39).
- **Bằng chứng ĐO THẬT:** 0 token API; số dòng glossary sửa, OCR promoted, semantic hit/miss, rescue theo vòng, leak id, checkpoint discard đều không đo được từ report hiện tại.
- **Lý do thêm counter:** không có số thì mọi quyết định gọt Mục 39/52/53/56 đều là đoán.
- **Hành động:** thêm 6 counter trước khi gọt tiếp các mục đó.
- **Tiết kiệm/rủi ro:** không trực tiếp; là điều kiện biến ước tính thành số đo. Rủi ro không.

## Nhóm 12 — Bug sống và tính năng chưa nối dây

### Mục 59. `api_proxy` thiếu import, đường rescue sẽ `AttributeError`
- **Vị trí:** định nghĩa `app/api_proxy_payload.py:138` (`is_tools_limit_error`), `:667-676` (`repair_json_text`), `:679-726` (`repair_json_object`); import thiếu hai tên tại `app/api_proxy.py:39-57`; caller thật `app/routers/api_proxy.py:364,383`, `app/ai_mode/vision_json.py:68`, `app/agent/client.py:910`.
- **Bằng chứng:** tĩnh, chắc chắn: đúng 4 chỗ gọi thiếu định nghĩa, gọi là `AttributeError` thay vì rescue JSON/tools-limit.
- **Lý do sửa trước mọi cắt:** đây là bug sống, không phải dead code; cấm cắt hai hàm repair.
- **Hành động:** thêm `repair_json_object`, `is_tools_limit_error` vào import (2 dòng) + test qua `app.api_proxy`.
- **Tiết kiệm/rủi ro:** không tiết kiệm dòng; khôi phục rescue đang hỏng. Rủi ro không.

### Mục 60. Zero-Font StyleDNA viết xong không nối dây
- **Vị trí:** `app/render/zero_font_dna.py:90-272` (183 dòng, 0 caller prod, chỉ re-export `app/render/zero_font.py:18-23,56`); `app/render/zero_font_native.py:112-144`; `app/render/zero_font.py:296,300-312` (`get_active_zero_font_dna()` luôn `None`); nhánh DNA chết `app/render/zero_font.py:350-366`, `app/render/font_metrics.py:48-54`, `app/render/source_size.py:193-214`.
- **Bằng chứng:** grep toàn `app/`: 0 caller prod cho extractor và context manager.
- **Lý do phán quyết:** để nguyên là dead code có dây, đúng dạng lỗi Pass1.5 cũ.
- **Hành động:** nối extractor vào render snapshot + eye-check ảnh thật, hoặc cắt 225 dòng + nhánh DNA. Cần user phán.
- **Tiết kiệm/rủi ro:** cắt = **225 dòng**; nối = thêm chi phí chưa đo. Rủi ro nối: đổi hình chữ toàn render chưa eye-check.

## Nhóm 13 — Dead code, route, setting, env chết

Bằng chứng chung: reachability tĩnh từ `app.main` trên 233 module prod, resolve re-export qua facade, không resolve được thì coi là sống. Tiết kiệm thời gian/token của nhóm này không đo được phút/chapter vì code không chạy trên đường AI/Project; lợi ích là giảm bề mặt lỗi/bảo trì. Chi phí thật là xóa/sửa test giữ chúng. Từng hàm kèm dòng ở Phụ lục.

### Mục 61. Cụm module render SFX vẽ lại SFX chưa từng nối — 498 dòng
- **Vị trí:** `app/render/display_lettering.py` (313 dòng, không importer prod), `app/render/layout_plan.py` (99 dòng), `app/render/lettering_plane.py` (86 dòng); importer prod duy nhất của hai file sau là `display_lettering.py:10,12`.
- **Lý do xóa:** luật hiện hành preserve SFX nguyên, không vẽ lại SFX; cụm này chưa từng nối.
- **Hành động:** xóa 3 file + test liên quan.
- **Tiết kiệm/rủi ro:** **498 dòng**. Rủi ro mất khả năng vẽ lại SFX display chưa nối, trái luật preserve nếu nối.

### Mục 62. Chuỗi vision client cũ — 384 dòng hàm
- **Vị trí:** `app/ai_mode/vision_json.py:36-438` (343 dòng hàm chết, giữ `parse_json_object`); `app/visual_qc/gemini.py:17-48` (30 dòng, cả file 48); `app/api_proxy.py:342-352` (11 dòng).
- **Bằng chứng:** importer prod của `vision_json` chỉ lấy `parse_json_object` (`app/translation/flat_format.py:16`, `app/translation/session_cache.py:15`); đường vision hiện hành đi session_cache/lane_routing.
- **Lý do xóa:** chuỗi client cũ không còn đường gọi prod.
- **Hành động:** xóa chuỗi trên, sửa test gọi chúng. Lưu ý xóa không sửa được bug Mục 59 ở 3 caller còn lại.
- **Tiết kiệm/rủi ro:** **384 dòng hàm** (402 nếu xóa cả `gemini.py`). Rủi ro thấp.

### Mục 63. Facade `text_renderer` + `waterfall_session` — 189 dòng
- **Vị trí:** `app/render/text_renderer.py` (104 dòng, docstring tự nhận compatibility facade; prod chỉ lấy re-export tại `app/routers/render_commit.py:28`, định nghĩa thật `app/render/font_metrics.py:321`); `app/translation/waterfall_session.py` (85 dòng re-export thuần, importer prod duy nhất `app/ai_mode/chapter_flow.py:183`).
- **Lý do xóa:** facade chỉ chuyển tiếp import, engine waterfall L1–L5 đã retire.
- **Hành động:** đổi import về module gốc, xóa 2 file, sửa test import qua facade.
- **Tiết kiệm/rủi ro:** **189 dòng**. Rủi ro churn import test; hành vi prod không đổi.

### Mục 64. Hàm test-only/không caller rải rác — ~696 dòng
- **Vị trí:** theo từng file ở Phụ lục: `app/render/placement.py` 186 dòng, `app/inpaint/smart_fill.py` 107, `app/render/_page_renderer_helpers.py` 79, `app/detector/bubble_mask_ops.py` 51, `app/detector/bubble_mask.py` 39, và các hàm lẻ ở detector/render/translation/agent.
- **Bằng chứng:** chỉ test gọi hoặc không caller nào; phần sống cùng file đã ghi rõ ở Phụ lục để không cắt nhầm (`render_boxes_legacy`, `kiuyha_legacy.py` 917 dòng là mixin lõi detect, cấm cắt).
- **Lý do xóa:** code không chạy prod nhưng vẫn phải bảo trì và gây hiểu nhầm là tính năng đang hoạt động.
- **Hành động:** cắt theo từng file kèm test của chúng.
- **Tiết kiệm/rủi ro:** ~**663 dòng hàm CSV + 33 dòng method ngoài CSV**. Rủi ro thấp từng hàm, tích lũy là sửa test hàng loạt.

### Mục 65. Route không UI nào gọi
- **Vị trí cắt được:** `GET /series` `app/routers/ai_mode.py:842`; `POST /save_excluded_regions` `app/routers/chapters.py:560` và biến thể `:565` (đã deprecated); `POST …/preserve-regions` `app/routers/chapters.py:555`; `GET /export/{chapter_id}/preflight` `app/routers/export.py:474`; `GET /config` `app/routers/project_mode.py:45`.
- **Vị trí cần phán:** `POST /jobs/{job_id}/route` `app/routers/ai_mode.py:792`; `POST /process_pages` `app/routers/chapters.py:427`; `POST /api/extension/open` `app/routers/extension.py:48`.
- **Bằng chứng:** đối chiếu literal `/api/...` toàn bộ JS/template/extension, kiểm tra tay false-negative.
- **Lý do xóa/phán:** bề mặt API không ai dùng; nhóm cần phán là tính năng chưa nối UI.
- **Hành động:** xóa nhóm cắt được (~35 dòng handler); user phán nhóm còn lại.
- **Tiết kiệm/rủi ro:** không đo phút. Rủi ro client ngoài repo đang gọi, không verify được từ repo.

### Mục 66. Ba setting AI-mode chết — ~30 dòng plumbing
- **Vị trí:** `polish` khai `app/routers/ai_mode.py:36`, plumbing `:265,350,484` → `app/ai_mode/job.py:69`; `images_per_request` khai `:38`, plumbing `:266,351,464,474,485` → `job.py:70`; `execution_mode` khai `:37`, validator `:53-59` chỉ cho `"reader_first"`, plumbing `:267,352,486` → `job.py:74`.
- **Bằng chứng:** grep toàn `app/` chỉ ra đúng 3 dòng copy tại `app/routers/ai_mode.py:350-352`, không nơi nào đọc để đổi hành vi.
- **Lý do xóa:** field không đổi được hành vi nhưng vẫn xuyên schema/job/report.
- **Hành động:** cắt cả ba field + plumbing, giữ tolerant parse checkpoint cũ.
- **Tiết kiệm/rủi ro:** ~30 dòng, hành vi không đổi. Rủi ro checkpoint cũ còn field.

### Mục 67. Env/constant/prompt chết
- **Vị trí:** 4 env `MANGA_POSTPROCESS_MAX_*` → `app/parameters.py:321-324` (không importer); `MANGA_QC_MAX_SIDE` → `app/parameters.py:326` → `app/visual_qc/gemini.py:12` (chết theo Mục 62); 8 constant render `app/parameters.py:284-295`; 3 prompt constant `app/translation/prompts.py:224-258` (30 dòng, chỉ test).
- **Bằng chứng:** grep toàn `app/` chỉ có định nghĩa. Lưu ý `MANGA_POSTPROCESS_READ_TIMEOUT_S` tại `app/parameters.py:325` **sống** (`app/ai_mode/postprocess_audit_routing.py:14,40`), cấm cắt.
- **Lý do xóa:** env/constant không ai đọc gây hiểu nhầm là núm chỉnh được.
- **Hành động:** cắt 4 env + 8 constant + 3 prompt; `MANGA_QC_MAX_SIDE` cắt theo chuỗi Mục 62.
- **Tiết kiệm/rủi ro:** ~43 dòng + 5 env. Rủi ro script ngoài repo set env bị bỏ qua im lặng, đúng bản chất env chết hiện tại.

---

## Phụ lục — Dead code từng hàm (dòng đã verify trên HEAD `a14df763`)

Quy ước: `tên:start-end (số dòng, T=còn test giữ, F=không test)`. Tổng CSV 88 hàm/class, 2.166 dòng; phần cắt được theo hàm 68 hàm/1.547 dòng. Bảy hàm có decorator một dòng trước def.

**Mục 61 — cụm render SFX:**
- `app/render/display_lettering.py`: `_SourceFrame:21-26 (6,F)`, `_stem_slope:29-43 (15,F)`, `_polarity_frame:46-81 (36,F)`, `_source_frame:84-139 (56,T)`, `_text_alpha:142-151 (10,T)`, `_corners:154-155 (2,T)`, `_match_font:158-180 (23,F)`, `_stroke_radius:183-191 (9,T)`, `_project_glyphs:194-230 (37,F)`, `render_source_sfx:233-313 (81,T)`.
- `app/render/layout_plan.py`: `RasterLayer:14-55 (42,T)`, `LayoutPlan:59-99 (41,T)`.
- `app/render/lettering_plane.py`: `LetteringPlane:14-33 (20,T)`, `projection_is_readable:36-48 (13,T)`, `reconstruct_lettering_plane:51-86 (36,T)`.

**Mục 62 — chuỗi vision cũ:**
- `app/ai_mode/vision_json.py`: `VisionJSONResult:36-40 (5,F)`, `_merge_json_dicts:89-106 (18,F)`, `sum_usage_dicts:109-122 (14,T)`, `_merge_vision_results:125-137 (13,F)`, `request_vision_json:140-298 (159,T)`, `_openai:301-381 (81,T)`, `_thinking_level:384-385 (2,F)`, `_gemini:388-438 (51,F)`.
- `app/visual_qc/gemini.py`: `_encode_for_gemini:17-29 (13,F)`, `encode_image_strips:32-48 (17,T)`.
- `app/api_proxy.py`: `get_wrapped_image_cap:342-352 (11,T)`.

**Mục 63 — facade:**
- `app/render/text_renderer.py`: `_parse_color_profile:17-38 (22,F)`, `render_text_in_box:41-91 (51,T)`.
- `app/translation/waterfall_session.py`: toàn file 85 dòng re-export, 0 hàm.

**Mục 64 — rải rác theo file:**
- `app/render/placement.py`: `detector_position:17-21 (5,F)`, `_visible_ink:80-89 (10,F)`, `source_ink_bounds:92-136 (45,T)`, `ink_window:139-144 (6,F)`, `free_text_surface:147-172 (26,T)`, `bubble_mask_is_clean:175-268 (94,T)`.
- `app/inpaint/smart_fill.py`: `_is_eligible_letter_component:98-109 (12,T)`, `try_flat_interior_letters_fill:112-206 (95,T)`.
- `app/render/_page_renderer_helpers.py`: `_protected_boxes:46-61 (16,T)`, `_ink_mask:64-65 (2,T)`, `_mask_bbox:68-72 (5,T)`, `_render_diff:75-90 (16,T)`, `_candidate_footprint:93-110 (18,T)`, `_ink_inside_placement:113-121 (9,T)`, `letter_box:158-170 (13,T)`. Giữ `render_boxes_legacy` cùng file.
- `app/detector/bubble_mask_ops.py`: `clip_bubble_mask:45-70 (26,T)`, `bubble_mask_crop:73-97 (25,T)`.
- `app/detector/bubble_mask.py`: `mask_inscribed_rect:668-706 (39,T)`.
- `app/render/zero_font_raster.py`: `_wrap_text:244-278 (35,T)`.
- `app/detector/rim_protect.py`: `protect_bubble_borders:506-520 (15,F)`.
- `app/render/font_metrics.py`: `_light_background_grey:307-311 (5,F)`, `_line_start_x:385-404 (20,F)`.
- `app/render/source_size.py`: `source_ink_hex:155-168 (14,T)`, `punct_glyph_ratio:221-233 (13,F)`, `punct_font_px:236-238 (3,F)`.
- `app/inpaint/inpaint_native.py`: `cleanup_residual_mask_rs:107-129 (23,T)`.
- `app/detector/ctd_native.py`: `png_bytes:140-162 (23,T)`.
- `app/detector/geometry_nms.py`: `_overlaps:259-265 (7,F)`, `_same_detection:280-285 (6,F)`.
- `app/detector/boxes.py`: `box_iou:179-187 (9,T)`.
- `app/render/zero_font_glyphs.py`: `is_zero_font_id:20-21 (2,F)`, `zero_font_env_enabled:24-25 (2,F)`.
- `app/render/size_bands.py`: `preferred_dialogue_cap:22-23 (2,F)`.
- `app/render/visual_font_matcher.py`: `rank_fallbacks:47-48 (2,T)`.
- `app/translation/types.py`: `_is_all_caps_alpha:335-337 (3,F)`.
- `app/ai_mode/pass1_policy.py`: `_is_scanlator_watermark:30-33 (4,T)`.
- `app/routers/agent.py`: `_session:118-122 (5,T)`.
- `app/series_memory.py`: `save:189-191 (3,T)`.
- `app/agent/session.py`: `_failed:266-268 (3,F)`, `_alive:271-272 (2,F)`.
- Ngoài CSV: `SessionMarkdown._packet_index` `app/agent/session_md.py:436-455 (20)`, `ChapterPipeline._map_seam_detection_to_page` `app/pipeline.py:418-430 (13)`.

**Không cắt, đã loại khỏi tổng để không đếm trùng:** postprocess 12 hàm/323 dòng ở `app/ai_mode/postprocess_compare.py:705-1074` và `app/ai_mode/postprocess_audit_routing.py:17-149` (đã tính ở audit QC); `repair_json_text`/`repair_json_object` (Mục 59, bug sống); `app/dependencies.py:51-60` lazy pipeline; `app/main.py:335-339` exception handler; `app/detector/kiuyha_legacy.py` 917 dòng là mixin lõi detect.

---

## Checklist thứ tự làm

1. **Mục 59** sửa import `api_proxy` (2 dòng) — bug sống, làm trước mọi cắt.
2. **Mục 1 + 2 + 3 + 4** group_key một lần, checkpoint gộp, cache manifest, finish một lượt — không đổi pixel, lợi ích lớn nhất.
3. **Mục 21 + 22 + 24** gate detect braille/rotated/bubble mask; **Mục 23** gate page-windows theo chiều cao lát.
4. **Mục 25 + 26 + 28** gate clean segment; **Mục 27** song song seam repaint. A/B một chapter thật trước khi tắt hẳn Mục 25.
5. **Mục 57** checkpoint resume không discard; **Mục 33 + 54** genre một lần/series + series-memory settle; **Mục 50** persist cache-mode; **Mục 55** shrink memory summary.
6. **Mục 48** song song Pass1 turn sau khi verify concurrency lane; **Mục 14 + 15 + 16** kẹp workers/threads theo server.
7. **Mục 37** hợp nhất gate blocker + **Mục 45 + 46 + 47** sửa luật SFX/credit preserve; **Mục 43** zero-box phân biệt có chữ.
8. **Mục 5 + 6 + 7 + 8 + 9** gate font/fit/decode/PNG/rescue-measure; **Mục 10 + 11** export gate + stitch level 1; **Mục 12 + 13** tile sweep + manifest dirty set.
9. **Mục 34 + 35 + 36 + 38** xóa Pass1.5/screen/local CTD/render guard; **Mục 61 + 62 + 63 + 64 + 65 + 66 + 67** cắt dead code/route/setting/env theo phụ lục.
10. **Mục 39 + 40 + 41 + 42 + 44** hạ hậu kiểm; **Mục 30 + 31 + 32** slicer/seam strip; **Mục 18 + 19 + 20** UI preview/rendered/thumbnail; **Mục 17** prefetch chapter kế.
11. **Mục 58** thêm counter trước, rồi **Mục 52 + 53 + 56** gom leak-repair/rescue/semantic cache theo số đo.
12. **Cần A/B hoặc user phán trước khi đụng:** Mục 49 co ảnh Pass1, Mục 51 tỉa history/chunk 60, Mục 60 StyleDNA nối hay cắt, route cần phán ở Mục 65, đổi format ảnh ở Mục 8/13/30.
