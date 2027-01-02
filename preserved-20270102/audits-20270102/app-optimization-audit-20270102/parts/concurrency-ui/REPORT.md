# Audit CONCURRENCY/WORKERS + UI/PREVIEW — a14df763 (feat-project)

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi: chỉ đọc code/log/dữ liệu sẵn có + đo local nhẹ. Không sửa code app, không commit/push,
không chạy chapter dịch, không gọi API trả phí. Cây app sạch trước và sau audit (`git status --porcelain` rỗng).

Nhãn bằng chứng: **[đo]** = đo thật trong lượt này hoặc số ghi trong manifest/log sẵn có;
**[code]** = suy trực tiếp từ code; **[ước]** = ước tính, chưa đo A/B.

---

## 0. Kết luận nhanh (xếp theo đáng làm)

1. **Workers từ UI lấy theo core máy client, không theo server** — `getWorkersSetting()` trả
   `navigator.hardwareConcurrency` kẹp 1..8 (`app/static/js/api.js:442-445`) và gửi thẳng vào job
   (`ai-mode.js:743`, `api.js:366`, `main.js:172`, `upload.js:67`); server chỉ kẹp 1..8
   (`app/routers/ai_mode.py:34`, `app/schemas.py:58,193`), không kẹp theo phần cứng server.
   Mở UI từ PC 8+ core ⇒ 8 page-worker chạy trên VM ~1,5 CPU. Đây là chỗ tranh CPU/RAM/OOM lớn nhất
   và rẻ nhất để gọt: server tự kẹp workers theo `recommended_workers()` bất kể client gửi gì.
2. **Code nhìn thấy phần cứng sai lệch so với VM thật**: trong VM `os.cpu_count()=4`, RAM 7,8GB,
   không có cgroup limit đọc được ⇒ profile tự chọn workers=2, ORT intra=2, arena/mem-pattern bật
   **[đo: chạy `detect_hardware_profile()` + log `app.log` "cpu=4 ram_gb=7.8 low_mem=False ->
   workers=2 intra_threads=2"]**. Runtime thật ~1,5 CPU chia sẻ/6GB ⇒ mọi mặc định đang oversubscribe
   ~2,7× CPU. `visible_cpu_count()` chỉ đọc cgroup `cpu.max` (`runtime_responsiveness.py:26-40`),
   quota ở tầng hypervisor thì vô hình.
3. **Mỗi model 1 session dùng chung, OpenVINO NUM_STREAMS=1** (`ort_utils.py:449-458`): tăng page-worker
   không tăng thông lượng model, chỉ xếp hàng trong OV + nhân bản bộ nhớ trang/crop. LaMa/CTD OV
   threads=4, Kiuyha=2, trên 1,5 CPU thật là thừa thread. Số manifest: clean workers=2,
   `lama_model_ms` cộng dồn/wall trung vị 0,85, có run 108 lát wall 1483s mà tổng LaMa 2138s
   (tỉ lệ 1,44) **[đo từ 57 manifest ≥30 lát]** — hai worker chồng nhau trong LaMa và làm chậm lẫn nhau.
4. **Preview tab chỉnh sửa vẫn là overlay HTML/CSS trên ảnh clean; variant `rendered` vẫn chết**
   (chi tiết mục 3). Cỡ chữ auto của overlay là công thức heuristic kẹp 11–34px, backend là
   binary-search fit thật (8–96px) ⇒ preview lệch rendered thật một cách hệ thống, không phải lỗi lẻ.
5. **Strip chỉnh sửa tải mọi lát full-res PNG**: chapter mẫu 67 lát = 73,4MB PNG, 126Mpx,
   strip cao 157.579px, decode RGB ~379MB nếu nạp hết **[đo]**; mỗi request ảnh còn parse lại
   toàn bộ manifest 1,6–3,0MB (~130–310ms CPU/request) **[đo]** ⇒ mở 1 chapter tốn ~14 CPU-giây
   chỉ để parse manifest lặp lại, chưa kể decode PNG phía trình duyệt.
6. **Overlap stage đã có một chỗ tốt** (clean song song Pass 2) nhưng là nguồn áp lực RAM đã ghi
   trong code (RSS 5,48GB, IO pressure 98% trên cell 6GB — `app/ai_mode/job.py:444-450`).
   Chỗ overlap còn trống lớn nhất: tải+detect chapter kế tiếp trong lúc chapter hiện tại chờ API
   dịch; hiện queue chạy tuần tự tuyệt đối, 1 job tại một thời điểm.

---

## 1. WORKERS hiện tại theo stage

### 1.1 Bảng tổng

| Stage | Song song hiện tại | Nguồn số | Ghi chú |
|---|---|---|---|
| Uvicorn | 1 process (env `WORKERS`, mặc định 1) | `app/config.py:81`, `run.py:361-368` | Đúng: nhân process = nhân session model + RAM |
| Download ảnh | 4 thread cố định (env `MANGA_DOWNLOAD_WORKERS`, kẹp 1..8) | `app/parameters.py:115-117`, `app/downloader/base.py:81-90` | Không dùng `settings.workers`; submit hết URL vào pool |
| Slice/ingest | Tuần tự từng raw | `app/pipelines/manhwa.py:47-66`, `app/pipelines/manga.py:146-196` | `workers` truyền vào `_build_chapter_from_raw_paths` nhưng không dùng trong thân hàm **[code]** |
| Detect nhanh (Kiuyha) | `workers` page-thread, kẹp ≤8 | `app/pipeline.py:620,663` | Seam-detect chạy trước, cũng `workers` thread (`app/pipelines/manhwa.py:322-327`), có barrier giữa hai pha |
| Translate Pass 1 (session mode, mặc định) | **Tuần tự** từng turn 3 lát | `app/translation/reader_first.py:295-416`, `pass1_read.py:18` | Có chủ đích: session/context/cache. Non-session mới song song ≤ min(3, workers) sheet (`reader_first.py:437-438`) |
| OCR nền trong Pass 1 | 1 thread | `reader_first.py:289` | Chồng Pass 1, tranh CPU với clean song song (xem 1.4) |
| Translate Pass 2 | **Tuần tự** từng chunk 30 câu | `reader_first.py:802`, `pass2_translate.py:17` | Có chủ đích: context/glossary/cache nối chunk |
| Clean (CTD+LaMa) | `workers` page-thread, kẹp ≤8 | `app/pipeline.py:741-749,818-820` | Trong 1 lát: cluster/LaMa run tuần tự; song song chỉ ở mức lát |
| Review QC cục bộ | Tuần tự từng lát (khi bật `MANGA_LOCAL_REVIEW_CTD=1`; mặc định tắt) | `app/ai_mode/chapter_flow.py:57-151` | Mặc định seam-only, rẻ |
| Render (AI mode) | Semaphore `min(4, workers)` group + pool PNG nội bộ 8/6 thread | `app/ai_mode/job_rendering.py:80,181`, `app/render/global_seam.py:331,399` | Lồng song song: 2 group × 8 thread encode PNG |
| Render chapter (export thủ công) | Global-seam nhiều lát ⇒ **1 worker**; còn lại ≤4 | `app/routers/export.py:43-52,605-612` | Serialize để tránh 409 manifest; comment nói group lớn chiếm hết việc nên "costs ~nothing" |
| Export ZIP/CBZ | Tuần tự từng source-page: stitch canvas + encode PNG lại, `ZIP_STORED` | `app/routers/export.py:790-862`, `_stitch_png_to_file:200-262` | Không song song; canvas strip tối đa 60.000px cao / 100Mpx (`export_pages.py:19,22`) |
| OCR job riêng | concurrency mặc định 1, trần 2; tối đa 2 job active | `app/parameters.py:121-126`, `app/ocr/jobs.py:84,213` | Hợp lý cho VM nhỏ |
| Atlas/API inpaint | 1 worker (`MAX_ATLAS_WORKERS = 1`) | `app/inpaint/api_inpaint.py:50,1084-1087` | Tuần tự có chủ đích |
| Job/queue chapter | 1 AI job tại một thời điểm; queue tuần tự từng chapter | `app/ai_mode/job.py:821-838`, `app/ai_mode/queue.py:92-140` | Backpressure cứng ở mức chapter |

Mặc định server: `PIPELINE_DEFAULT_WORKERS` = env `MANGA_PIPELINE_DEFAULT_WORKERS` hoặc
`recommended_workers()` (`app/parameters.py:112-114`): RAM <6GiB ⇒ ≤2; CPU ≤2 ⇒ 1; CPU 3–12 ⇒ 2;
>12 ⇒ CPU/4 kẹp 8 (`app/runtime_responsiveness.py:125-136`). Trên VM này ra **2** **[đo]** —
nhưng đường UI ghi đè bằng core client (mục 0.1), còn driver chạy chapter qua đêm đặt 2
(mọi manifest mẫu đều `workers=2` **[đo]**).

`ReaderFirstClient.workers = min(6, settings.workers)` (`app/ai_mode/chapter_flow.py:371`) gần như
không có tác dụng ở session mode vì Pass 1/Pass 2 đều tuần tự; chỉ non-session Pass 1 dùng tới.

### 1.2 ONNX/OpenVINO thread từng model

Provider mặc định auto → OpenVINO cho Kiuyha/CTD/LaMa, CPU fallback (`app/ort_utils.py:449-520`
vùng `_openvino_selected/_provider_stack`); log xác nhận cả 3 model chạy
`backend=openvino providers=['OpenVINOExecutionProvider','CPUExecutionProvider']` **[đo từ app.log]**.

| Model | OV INFERENCE_NUM_THREADS | OV NUM_STREAMS | ORT intra_op | Serialize run? |
|---|---|---|---|---|
| Kiuyha (detect) | 2 (`min(2, configured)`) | 1 | 2 (headroom) | Không |
| CTD (mask) | 4 | 1 | 2 | Không (session dùng chung toàn cục, `app/detector/ctd_mask.py:36-71`) |
| LaMa dynamic (clean) | 4 | 1 | 4 (mặc định riêng, `ort_utils.py:747-752`) | Không (`serialize_inference=False` khi dynamic, `app/inpaint/lama_runtime.py:291-293`) |
| LaMa fixed 512 | 4 | 1 | 4 | Có, trừ khi `MANGA_FIXED_LAMA_CONCURRENT_INFERENCE=1` |
| Model khác/OCR ONNX | 2 | 1 | 2 | Tùy caller |

`inter_op_num_threads=1`, execution mode SEQUENTIAL cho mọi session (`ort_utils.py:755-756` vùng
`make_session`). Headroom ghi env `MANGA_ORT_INTRA_OP_THREADS=2` lúc pipeline khởi tạo
(`app/dependencies.py:11-18`, `runtime_responsiveness.py:167-183`) **[đo: `configure_local_cpu_headroom()` trả 2]**.

Hệ quả trên VM 1,5 CPU thật **[code + ước]**:
- 1 run LaMa/CTD đã xin 4 thread OV; 2 page-worker cùng clean ⇒ 8 thread OV + thread cv2
  (OpenCV mặc định 4 thread/op, code không gọi `cv2.setNumThreads` ở đâu — **[đo]** `cv2.getNumThreads()=4`,
  grep không có chỗ cap) + OCR nền + encode PNG… tranh 1,5 CPU. Thread thừa không tăng thông lượng,
  chỉ thêm context-switch và cache thrash.
- NUM_STREAMS=1 nghĩa là các run cùng model xếp hàng trong plugin OV; page-worker thứ hai không
  làm model nhanh hơn, nó chỉ chồng phần việc ngoài model (đọc/ghi PNG, cv2 mask, smart-fill)
  và giữ thêm một bộ ảnh/crop trong RAM.
- Arena + mem-pattern bật vì RAM nhìn thấy 7,8GB không phải low-mem **[đo]**; trên cell 6GB thật
  đây là phần RAM giữ lại không trả. Warmup LaMa giữ 2 shape OV resident (~0,2GB/shape theo
  comment `app/parameters.py:90-104`) **[code]**.

### 1.3 Bằng chứng tranh chấp/OOM sẵn có

- Log app có `RuntimeError: Failed to allocate memory: bad_alloc` và `RuntimeError: out of memory`
  **[đo: grep `logs/app.log`]** — khớp bối cảnh từng OOM khi clean liền 26 lát.
- Docstring parallel-clean ghi sự cố thật 2026-12-27: RSS 5,48GB, IO pressure 98%, API chết 20+ phút
  trên cell 6GB khi clean chồng Pass 2 (`app/ai_mode/job.py:444-450`) **[code ghi lại sự cố]**.
- Manifest clean (57 run ≥30 lát, workers=2): wall trung vị 4,73 giây/lát (p25 3,41; p75 8,1);
  LaMa ~0,55 run/lát, ~7,0 giây/run tính cả chờ hàng OV + tranh CPU; tổng `lama_model_ms`/wall
  trung vị 0,85, cực trị 1,44 **[đo]**. Tức clean đang bị chi phối bởi LaMa và mức chồng chéo
  hiện tại đã gần bão hòa 1 stream — thêm worker gần như không còn trần.
- 475 dòng "ORT session" trong log hiện tại **[đo]** — session bị tạo lại nhiều lần qua các lần
  restart/fallback; mỗi lần tạo session OV + compile shape là chi phí cố định (đã có `.ov-cache`
  trên đĩa, `ort_utils.py:463-478`).

### 1.4 Pipeline overlap hiện có / chưa có

Đã có:
- **Clean ∥ Pass 2**: sau Pass 1, `_on_pass1_complete` khởi động clean nền rồi Pass 2 dịch tiếp;
  stage `clean` sau đó chỉ attach vào job đang chạy (`app/ai_mode/job.py:441-480,528-560`;
  `chapter_flow.py:431-500`). Đây là overlap đúng chỗ nhất vì Pass 2 chờ API.
  Tắt được bằng `MANGA_PARALLEL_CLEAN=0`. Rủi ro RAM như 1.3.
- **OCR nền ∥ Pass 1**: 1 thread OCR chạy trong lúc Pass 1 gọi API (`reader_first.py:261-293`).
  Nhưng khi clean song song cũng chạy (sau Pass 1), OCR nền + 2 page-worker clean + encode sheet
  Pass 2 cùng tranh CPU **[code]**.
- Download 4 thread ∥ nhau; detect/clean/render song song theo lát/group như bảng 1.1.

Chưa có (tuần tự mà chồng được):
- **Chapter kế tiếp**: queue chạy hết chapter này mới sang chapter sau, 1 job active
  (`queue.py:92-140`, `job.py:838`). Trong lúc chapter hiện tại ở Pass 1/Pass 2 (chờ API, CPU
  phần lớn rảnh trừ clean song song), download+slice+detect nhanh của chapter kế tiếp hoàn toàn
  đứng yên. Đây là khoảng trống overlap lớn nhất ở mức chapter.
- **Barrier seam → detect → translate**: seam-detect xong hết mới detect lát, detect xong hết
  mới Pass 1 (`pipeline.py:635-688`; stage tuần tự `job.py:39-47`). Về lý thuyết Pass 1 turn đầu
  chỉ cần vài lát đầu, nhưng session/context và skip-clean theo Pass 1 khiến việc pipelinize
  theo lát rủi ro lệch thoại — không khuyến nghị đụng vào nếu không có gate riêng.
- **Slice/ingest tuần tự** sau download: download xong hết mới slice (`pipeline.py:163-180`).
  Slice có gọi detector guard (Kiuyha) nên không thuần IO; chồng slice với download các raw còn
  lại được về mặt kỹ thuật nhưng thứ tự stitch liên raw (`slice_webtoon_sequence` giữ carry)
  làm nó không song song hóa đơn giản được **[code]**.
- **Export**: stitch+encode PNG từng source-page tuần tự; encode PNG là CPU thuần, song song theo
  source-page được (mỗi chunk độc lập, chỉ khâu ghi zip cần thứ tự). Render trước export cũng
  serialize khi global-seam (1 worker) — nếu render đã xong từ AI mode thì export chỉ còn stitch/encode.
- **Render group lớn**: 1 group global-seam (cả source strip) render trong 1 thread chính
  (layout PIL tuần tự), chỉ khâu lưu PNG lát mới song song 6–8 thread (`global_seam.py:324-410`).
  Gate `workers` group không giúp gì khi chapter chỉ có 1–2 group lớn **[code]**.

### 1.5 Hàng đợi / backpressure

- Mức chapter: cứng và tốt — 1 AI job, queue ≤500 URL, giữ ≤8 queue/16 job (`queue.py:15-16`,
  `job.py:49`).
- Mức lát trong detect/clean: **submit toàn bộ lát vào ThreadPoolExecutor ngay từ đầu**
  (`pipeline.py:663-665,818-822`), không có giới hạn hàng đợi/bounded semaphore. Số lát chạy
  đồng thời bị kẹp bởi workers nên RAM theo lát đang chạy là hữu hạn, nhưng: (a) mọi future +
  kết quả `page_data` của lát đã xong bị giữ tới khi `as_completed` tiêu thụ; (b) không có cơ chế
  giảm workers khi RAM căng; (c) hủy job vẫn phải chờ các lát đang chạy dở. Với workers=8 từ UI
  thì 8 lát clean đồng thời trên cell 6GB là kịch bản OOM đã thấy.
- Render AI mode: `asyncio.gather` tạo coroutine cho **mọi** group ngay, semaphore kẹp phần chạy
  (`job_rendering.py:80,181`) — backpressure đúng ở mức chạy, nhưng mỗi group chờ vẫn giữ
  members/manifest snapshot nhẹ.
- Download: submit hết URL, 4 thread; retry 4 lần backoff (`downloader/base.py:81-140`) — ổn.
- Poll trạng thái: UI poll 1,5s (`ai-mode.js:3,679`); clean job poll 1s phía server
  (`job.py:48,482-510`). Không đáng kể so với chi phí ảnh/manifest ở mục 3.

### 1.6 Trần tăng tốc nếu chỉnh worker đúng **[ước, dựa trên số đo 1.3]**

- Clean đang bão hòa 1 OV stream LaMa (tổng LaMa/wall ~0,85–1,44 ở workers=2). Tăng workers
  2→4/8: trần lý thuyết gần như **0%** cho phần model, chỉ chồng thêm việc ngoài model;
  thực tế trên 1,5 CPU nhiều khả năng **chậm hơn + OOM**. Giảm workers 2→1: mất phần chồng
  việc ngoài model, ước chậm clean ~10–25% nhưng RAM đỉnh giảm mạnh và mỗi run LaMa không bị
  chia CPU — cần A/B đo thật trên cùng chapter mới chốt được.
- Chỉnh OV threads LaMa/CTD 4→2 trên 1,5 CPU: không mất thông lượng thật (CPU không có 4 core để
  chạy), giảm tranh chấp với cv2/OCR/encode; ước 0 đến +10% wall clean và ổn định hơn. Trên máy
  user thật nhiều core thì 4 vẫn đúng — nên suy từ CPU thật/quota chứ không hardcode.
- Cap cv2 threads =1–2 khi page-worker ≥2: tránh 2 worker × 4 thread cv2; ước giảm nhiễu wall,
  khó hứa % nếu chưa đo.
- Overlap download+detect chapter kế tiếp ∥ translate chapter hiện tại: tiết kiệm đúng phần
  download+slice+detect của mỗi chapter khỏi đường tới hạn khi chạy queue/Project nhiều chapter.
  Detect là CPU thật nên chỉ nên chạy khi clean song song đã xong hoặc giới hạn 1 worker;
  nếu không sẽ tranh CPU với clean và làm chậm cả hai.

---

## 2. UI/PREVIEW trên a14df763

### 2.1 Tab chỉnh sửa còn overlay HTML/CSS không? — Còn, nguyên trạng

- `renderEditor()` ủy quyền cho review workspace (`app/static/js/editor.js:485-493`), dựng strip
  ghép mọi lát: nền là ảnh **clean** (lát skipped dùng original), chữ dịch vẽ bằng overlay
  HTML/CSS (`.review-overlay-preview`, `app/static/css/app.css:331-333`;
  `app/static/js/review-stitch/overlays.js:64-178`).
- Variant `rendered`: **vẫn chết, không có UI bật**. `state.variant` khởi tạo `"clean"`
  (`state.js:2`), `syncVariant()` ép cứng `state.variant = "clean"` (`index.js:517-518,830`),
  không nút/phím nào gán `"rendered"` hay `"original"` làm variant; `imageUrl(page,"rendered")`
  không có caller nào (chỉ có caller `"original"` cho peek giữ phím `\` và `"clean"` cho thumbnail).
  Nhánh rendered trong `strip.js:21-23` còn dựa vào `page.rendered` là string URL, trong khi
  backend đặt `page["rendered"] = False` (bool, `app/manifest_utils.py:502-505`) và `urlify_manifest`
  không hề tạo URL rendered (`manifest_utils.py:475-499`) ⇒ kể cả ép variant bằng console cũng
  rơi về clean. Endpoint ảnh rendered thì có thật và kiểm tra độ tươi
  (`GET /api/image/{id}/{i}/rendered`, 409 nếu stale — `app/routers/image.py:52-101`) nhưng UI
  không gọi.
- Peek original (giữ `\`/nút) đổi `src` mọi lát sang original rồi đổi lại (`index.js:474-500`):
  mỗi lần peek là một vòng request ảnh full-res cho mọi lát đang nạp.

### 2.2 Preview lệch rendered thật ở đâu

| Khía cạnh | Preview overlay | Render backend | Lệch |
|---|---|---|---|
| Cỡ chữ auto | Heuristic `min(h*0.34, sqrt(w*h/(len*1.4)))` kẹp **11–34px** (`overlays.js:109`) | Binary-search cỡ lớn nhất vừa hộp thật, cap theo cỡ chữ gốc (`source_cap_px`), sàn 8px, trần tới 96px (`app/render/page_renderer.py:298-380`) | Bubble lớn/chữ ngắn: preview nhỏ hơn thật rõ rệt (kẹp 34); bubble chật: preview có thể tràn vì không kiểm tra vừa hộp |
| Xuống dòng | CSS `pre-wrap; word-break:break-word; overflow-wrap:anywhere`, line-height 1.18 (`app.css:332`) | Balanced wrap theo đo ink thật từng dòng, line-height 1.18 + stroke (`page_renderer.py:78-147,375-382` vùng font_metrics) | Điểm ngắt dòng khác nhau ⇒ số dòng/chiều cao khối khác; preview không báo tràn, backend ghi blocker khi không vừa |
| Vị trí/khung | Đúng region của text object, padding CSS 6px ngang (`app.css:331`), flex căn giữa | Placement có thể nới/dịch khung theo bubble mask, seam owner, safe caption expansion (`app/render/placement.py`, parameters `RENDER_SAFE_CAPTION_EXPANSION`) | Chữ thật có thể nằm lệch khỏi khung overlay, nhất là bubble méo/seam |
| Font | Font thường: nạp đúng file qua FontFace (`overlays.js:47-62`); `default`/zero-font: rơi về "Comic Neue"/font UI (`overlays.js:104-106`) | Zero-Font procedural hoặc font file thật qua PIL/Kiuyha | Mặc định là trường hợp lệch font nặng nhất: bề rộng chữ preview ≠ thật |
| Stroke/màu | text-shadow 4 hướng, stroke kẹp ≤3px (`overlays.js:140-177`) | Stroke PIL thật 0 hoặc 3px auto theo độ rối nền, màu theo profile (`page_renderer.py:280-296`) | Gần đúng về ý, khác về độ dày/độ sắc |
| Chữ bị bỏ qua | Mọi object có translation đều vẽ | Object không vừa bị skip + ghi render blocker | Preview hiện chữ mà bản xuất không có — nguy hiểm nhất về mặt tin cậy |

Kết luận: preview hiện tại chỉ nên coi là **sơ đồ vị trí**, không phải bản proof. Muốn proof thật
thì phải hiển thị ảnh rendered backend (đã có endpoint + kiểm tra stale) hoặc đưa layout backend
(cỡ chữ/dòng đã fit) xuống cho overlay vẽ lại đúng số đó. Cả hai đều ngoài phạm vi audit này,
chỉ ghi nhận.

### 2.3 Tải/ghép lát dài tốn gì **[đo]**

Chapter mẫu gần nhất có clean đầy đủ (`7ed7ad10`, 67 lát):
- Tổng clean PNG **73,4MB**, trung bình ~1,1MB/lát, 126,4Mpx, strip cao **157.579px**,
  decode RGB ~379MB nếu trình duyệt giữ hết. Lát điển hình 800×~2400.
- Strip dựng **một DOM node cho mọi lát** ngay từ đầu (`strip.js:146-178`), `loading="lazy"`
  trừ lát đầu, `decoding="async"` — lazy giúp không tải hết ngay, nhưng cuộn tới đâu tải+decode
  full-res tới đó, và zoom là `transform: scale()` trên toàn strip 157k px (`zoom.js:64-66`)
  nên trình duyệt phải raster một layer cực cao (thường bị kẹp texture/raster theo tile,
  gây mờ/nhảy khi zoom sâu).
- Brush canvas chia chunk theo chiều cao, chỉ tạo khi vẽ (`brush.js:3-26`) — phần này đã gọt tốt.
- Mỗi request `/api/image/...` phía server: parse toàn bộ manifest (1,6–3,0MB, **130–310ms CPU**)
  rồi mới trả FileResponse (`image.py:61-101`). 67 lát ⇒ ~14 CPU-giây parse manifest lặp cho một
  lần mở chapter (nếu cuộn hết), tranh CPU với job đang chạy trên cùng VM. Không có resize/thumbnail
  phía server, không `Cache-Control` tường minh (chỉ ETag/Last-Modified mặc định của FileResponse,
  mà revalidate 304 vẫn phải parse manifest trước).
- Manifest trả cho UI cũng nặng: `urlify_manifest` bỏ mask nhưng vẫn gửi toàn bộ boxes/text_objects
  mọi lát (`manifest_utils.py:475-499`); poll job 1,5s thì nhẹ, nhưng mỗi lần apply manifest
  response là parse JSON vài MB phía client.

### 2.4 Export ZIP/CBZ từ UI

- Nút "Xuất chương" (`editor.js:340-483`): flush persist → `POST /api/render/chapter`
  (render các lát stale; global-seam ⇒ 1 worker) → tải `/api/export/{id}.zip?...` với tùy chọn
  format png/jpg/webp, quality, width, split, prefix, archive zip/cbz lưu localStorage.
- Backend export: refresh render stale tuần tự từng lát (`export.py:732-778`), stitch từng
  source-page vào canvas rồi **encode PNG lại từ đầu** kể cả khi không đổi gì, ghi `ZIP_STORED`
  (`export.py:790-862`). Với chapter 67 lát/73MB clean, export mặc định là một vòng decode+encode
  PNG toàn chapter trên 1 thread — ước hàng chục giây trên VM 1,5 CPU **[ước]**; đổi lại file
  xuất là strip đã ghép đúng core, không phải lát vụn.
- Không xuất PDF trực tiếp (vẫn như ghi nhận cũ); CBZ chỉ khác đuôi + media type, ruột vẫn zip.

---

## 3. Đề xuất tối ưu (lợi ích ước tính + rủi ro)

Thứ tự = rẻ/an toàn trước. Không đề xuất nào đụng chính sách SFX/credit hay thuật toán dịch.

| # | Việc | Lợi ích | Rủi ro | Loại |
|---|---|---|---|---|
| 1 | Server kẹp `workers` theo `recommended_workers()` (min với số client gửi), bỏ `hardwareConcurrency` phía UI hoặc chỉ để hiển thị | Chặn kịch bản 8 worker trên VM 1,5 CPU: tránh OOM/chậm do tranh chấp; lợi ích lớn nhất khi mở UI từ PC mạnh | Máy user thật nhiều core bị kẹp nếu công thức sai — cần env override giữ nguyên đường thoát | [code] chắc chắn về cơ chế; % chưa đo |
| 2 | Cho phép khai báo CPU/RAM thật qua env (vd `MANGA_CPU_BUDGET=1.5`, `MANGA_RAM_BUDGET_GB=6`) để profile không tin `cpu_count=4`/7,8GB; từ đó suy workers/OV threads/arena | Mọi mặc định hết oversubscribe ~2,7×; arena tắt đúng lúc low-mem | Khai sai thì chậm oan; mặc định giữ nguyên khi không khai | [đo] lệch nền; lợi ích [ước] |
| 3 | OV threads LaMa/CTD suy từ CPU budget (1,5 CPU ⇒ 2) thay vì cố định 4; cap `cv2.setNumThreads(1–2)` khi workers≥2 | Ít tranh chấp, wall clean ổn định hơn; ước 0–10% | Trên máy nhiều core phải giữ 4 — chỉ đổi khi budget thấp | [ước], cần A/B 1 chapter |
| 4 | Bounded submit cho detect/clean (chỉ nạp trước ~2×workers lát) + tự hạ workers khi RSS vượt ngưỡng | RAM đỉnh dự đoán được; hủy job nhanh hơn | Thêm code điều phối; phải giữ nguyên thứ tự commit/manifest lock | [code] |
| 5 | Cache manifest đã parse theo (chapter, mtime/size) cho endpoint ảnh; hoặc endpoint ảnh không cần manifest đầy đủ (chỉ cần path theo kind) | Bỏ ~130–310ms CPU/request ảnh; mở chapter 67 lát tiết kiệm ~14 CPU-giây phía server **[đo nền]** | Cache stale nếu manifest đổi mà mtime không đổi — khóa theo size+mtime_ns và vẫn validate path | [đo] chi phí hiện tại |
| 6 | Ảnh preview bản nhỏ (webp/jpeg resize theo bề rộng hiển thị) cho strip + thumbnail, full-res chỉ khi zoom sâu/peek | Giảm 73MB/chapter xuống còn vài MB khi mở; decode nhẹ; cuộn mượt | Thêm cache đĩa + code resize; phải giữ overlay tọa độ theo hệ full-res (đã có sẵn) | [đo] dung lượng hiện tại; mức giảm [ước] |
| 7 | Bật variant rendered thật trong UI (nút Clean/Rendered/Original) dùng endpoint sẵn có, hoặc ít nhất nút "proof" hiện rendered của lát đang xem | Hết cảnh preview một đằng xuất một nẻo; phát hiện skip/overflow bằng mắt | Rendered stale trả 409 — UI phải hiện trạng thái stale rõ ràng, không rơi âm thầm về clean như hiện tại | [code] endpoint đã có |
| 8 | Overlay dùng cỡ chữ/dòng backend đã fit (trả kèm manifest khi render) thay heuristic 11–34px | Preview gần rendered thật mà không cần tải ảnh rendered | Phải đồng bộ khi user sửa chữ (fit lại phía client hoặc đánh dấu "chưa fit") | [code] |
| 9 | Prefetch chapter kế tiếp (download+slice, detect 1 worker khi clean đã xong) trong lúc chapter hiện tại translate | Bỏ download+detect khỏi đường tới hạn mỗi chapter khi chạy queue/Project | Tranh CPU/RAM/disk với job hiện tại; cần gate RAM và hủy sạch khi queue dừng | [ước] |
| 10 | Song song encode PNG khi export theo source-page (ghi zip theo thứ tự sau) | Export nhanh gần tuyến tính theo CPU thật (trần ~1,5× trên VM này) | RAM canvas nhiều strip cùng lúc — kẹp 2 và theo pixel budget | [ước] |
| 11 | Gọt dead code variant rendered trong strip.js nếu không làm #7 (nhánh `mode==="rendered"`, `_reviewRenderedUrl` không ai gán) | Bớt đường chết gây hiểu nhầm "đã có preview rendered" | Không có nếu chỉ xóa nhánh không caller | [code] |

Không khuyến nghị: tăng page-workers để "nhanh hơn" trên VM này (bão hòa 1 OV stream, mục 1.6);
song song Pass 1/Pass 2 session (phá context/cache, rủi ro chất lượng dịch); nhân uvicorn worker
(nhân session model + RAM); NUM_STREAMS=2 cho LaMa khi CPU thật 1,5 (hai run cùng chia CPU,
RAM arena nhân đôi).

## 4. Giới hạn của audit này

- Không chạy A/B worker/thread thật (ngoài phạm vi: không chạy chapter, VM đang có việc khác,
  RAM trống lúc đo chỉ ~455MB) ⇒ mọi % tăng tốc là ước tính từ số manifest/log, cần một chapter
  mẫu cố định đo 3 cấu hình (workers 1/2, OV threads 2/4, cv2 cap) mới chốt.
- Số clean lấy từ `last_processing_run` trong manifest sẵn có (57 run ≥30 lát, đều workers=2);
  không có run workers=1/4/8 để so trực tiếp.
- UI đo ở mức code + dung lượng file thật; không mở trình duyệt đo FPS/decode thật.
