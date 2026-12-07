# Sơ đồ luồng & Kiến trúc — Manga Translator

> Các sơ đồ dùng [Mermaid](https://mermaid.js.org/) — xem trực tiếp trên GitHub hoặc dán vào editor có hỗ trợ Mermaid preview (VS Code + extension "Markdown Preview Mermaid Support", Typora, ...).

## 1. Tổng quan kiến trúc

```mermaid
flowchart TB
    subgraph Client["Trình duyệt (SPA vanilla JS)"]
        UI["templates/index.html<br/>static/js/*: shell + stage modules + editor core/inspector/persistence"]
    end

    subgraph Server["FastAPI (app/main.py)"]
        MW["RequestSizeLimitMiddleware"]
        RTR["Routers (15)<br/>chapters · automation · translation · ocr · editor<br/>render_commit · render · image · export · visual_qc<br/>ai_mode · account · agent · api_proxy · extension"]
    end

    subgraph Core["Core business"]
        DEP["dependencies.py — singleton"]
        PL["pipeline.py — ChapterPipeline (orchestrator)"]
        PAGE["page_processing.py — detection/inpaint per page"]
        EDIT["pipeline_editing.py — review/editor mutations"]
        OCR["ocr/multi_lang_ocr.py — MultiLangOCR"]
        PRX["api_proxy.py — error rescue & auto-wrap"]
        AGT["agent/ — Chaos sandboxed local agent"]
        MAN["manifest_utils.py — manifest.json + file locks"]
        SEC["security.py — SSRF / path traversal / size limits"]
    end

    subgraph AI["AI modules (ONNX Runtime: CPU / DirectML GPU / OpenVINO)"]
        DET["detector/kiuyha_detector.py — KiuyhaTextDetector<br/>(16-spike OBB · waist split · multi-pass recall)"]
        CTD["detector/ctd_mask.py + bubble_mask.py<br/>(adaptive CTD · bubble_mask_crop)"]
        MC["model_contracts.py — LaMa & Kiuyha I/O contracts"]
        BOX["detector/boxes.py — BubbleBox (angle_deg, obb), NMS"]
        MB["detector/mask_builder.py"]
        LAMA["inpaint/lama_inpainter.py — Inpainter (640px FFT + smart_fill)"]
    end

    subgraph DL["Downloader"]
        REG["downloader/registry.py"]
        BASE["downloader/base.py — BaseAdapter"]
        JS["downloader/generic_js.py — Playwright"]
        SL["downloader/slicer.py"]
    end

    subgraph RD["Render / Typeset"]
        TR["render/text_renderer.py"]
    end

    subgraph Data["Dữ liệu trên đĩa"]
        RAW["data/raw/{chapter}/sliced/"]
        PROC["data/processed/{chapter}/<br/>manifest.json · clean_*.png · manual_mask_*"]
        OUT["data/output/{chapter}/page_XXX.png"]
        MOD["models/ — Kiuyha + LaMa ONNX"]
    end

    UI -->|HTTP /api/*| MW --> RTR
    RTR --> DEP
    DEP --> PL
    PL --> PAGE
    PL --> EDIT
    DEP --> OCR
    PL --> DET --> BOX
    DET --> MB
    PL --> LAMA --> MB
    PL --> REG --> BASE
    REG --> JS
    PL --> SL
    RTR --> TR
    PL <--> MAN
    MAN --> PROC
    RTR --> PROC
    REG --> RAW
    SL --> RAW
    PL --> PROC
    TR --> OUT
    RTR --> OUT
    DET --> MOD
    LAMA --> MOD
```

## 2. Khởi động (startup)

```mermaid
flowchart TD
    A["run.py"] --> B["config.ensure_directories() — tạo data/, models/, logs/"]
    A --> C["config.check_models() — cảnh báo nếu thiếu 3 model ONNX"]
    A --> D["uvicorn.run('app.main:app')"]
    D --> E["main.py: lifespan"]
    E --> F["check_models() → log trạng thái"]
    E --> G["mount /static → app/static/"]
    E --> H["include_router × 15: chapters · automation · translation · ocr · editor · render_commit · render · image · export · visual_qc · ai_mode · account · agent · api_proxy · extension"]
    E --> I["thêm RequestSizeLimitMiddleware"]
    E --> J["GET /health → {status, models_missing}"]
    E --> K["GET / → app/templates/index.html"]
```

## 3. Tạo chapter từ URL (Import / Crawl)

```mermaid
sequenceDiagram
    participant UI as Frontend — api.js loadChapter()
    participant RT as POST /api/chapter (chapters.py)
    participant SEC as security.validate_url
    participant PL as pipeline.download_chapter()
    participant REG as registry.download_chapter()
    participant ST as GenericStaticAdapter (bs4)
    participant JS as GenericJsAdapter (Playwright)
    participant SL as slicer.slice_image()
    participant MAN as manifest_utils (locks)

    UI->>RT: {url, workers}
    RT->>SEC: chặn SSRF: scheme http(s), private/loopback/link-local IP
    RT->>PL: download_chapter(url, chapter_id = os.urandom(4).hex())
    PL->>REG: tải ảnh → data/raw/{id}/
    alt static parse được ảnh
        REG->>ST: đọc <img> (data-src/src) → tải từng ảnh
    else static thất bại / rỗng
        REG->>JS: Playwright: mở trang, cuộn, lọc ảnh ≥ 400px → tải
    end
    PL->>SL: slice_image từng ảnh → data/raw/{id}/sliced/ (chia webtoon dài)
    PL->>MAN: get_manifest_lock → save_manifest_raw(manifest khởi tạo)
    RT-->>UI: manifest (urlify_manifest: đường ảnh → /api/image/...)
    UI->>UI: renderPreview()
```

## 4. Tạo chapter từ upload (ảnh / ZIP / CBZ)

```mermaid
flowchart TD
    A["POST /api/chapter/upload — multipart"] --> B["RequestSizeLimitMiddleware: tổng ≤ 500MB"]
    B --> C["≤ 300 file, mỗi file ≤ 100MB"]
    C --> D{"File có phải ZIP/CBZ?"}
    D -->|"có"| E["Giải nén, tự nhiên-sort tên, bỏ __MACOSX/, file ẩn"]
    D -->|"không"| F["Giữ nguyên"]
    E --> G["validate_upload_image: PIL verify + format PNG/JPEG/WEBP/BMP"]
    F --> G
    G --> H["Ghi ảnh ra data/raw/{id}/000.ext ... (rename theo thứ tự)"]
    H --> I["_build_chapter_from_raw_paths: slice + tạo manifest"]
    I --> J["urlify_manifest → trả về cho UI"]
```

## 5. Xử lý trang — process_pages (luồng chính)

```mermaid
sequenceDiagram
    participant UI as Frontend — processSelectedPages()
    participant RT as POST /api/process_pages
    participant PL as pipeline.process_pages()
    participant LK as manifest_utils (lock + snapshot)
    participant PP as _process_page() (worker thread ×2–8)
    participant DET as KiuyhaTextDetector
    participant LAMA as Inpainter (LaMa)
    participant MAN as save_manifest_raw

    UI->>RT: {chapter_id, page_indices, workers}
    RT->>RT: validate_chapter_id + kiểm tra index hợp lệ
    RT->>PL: process_pages()
    PL->>LK: get_manifest_lock → load manifest
    PL->>LK: capture_processing_state() — snapshot từng page (original, excluded, boxes, manual_mask)
    PL->>PP: ThreadPoolExecutor(max 2–8)
    PP->>PP: read_image (chống ảnh quá lớn)
    PP->>DET: detect(image) → list[BubbleBox]
    PP->>PP: lọc bỏ box nằm trong excluded_regions
    PP->>LAMA: inpaint(image, boxes)
    PP->>LAMA: nếu có manual_mask → inpaint_mask() bổ sung
    PP-->>PL: {tmp_clean, boxes (kèm mask base64), manual_mask}
    PL->>LK: is_processing_state_current() — chống ghi đè stale
    alt state không đổi
        PL->>MAN: os.replace(tmp → clean_{name}.png), merge boxes mới + manual boxes
        PL->>MAN: invalidate_page_render (rendered = false) → save manifest
        PL->>PL: _sync_output_dir → copy ảnh sạch ra data/output
    else state đã đổi trong lúc xử lý
        PL-->>PL: hủy output cũ (discard), giữ nguyên manifest
    end
    RT-->>UI: manifest mới → renderReview()
```

## 6. Detection chi tiết

```mermaid
flowchart TD
    A["Ảnh page (BGR)"] --> B["KiuyhaTextDetector.detect()"]
    B --> C["Đa pass kiuyha-tuned-1023.onnx (DirectML/CPU)<br/>(bỏ ô trống, tối ưu single-window, đảo nền tối, UI braille)"]
    C --> D["CTD mask (ctd_seg.onnx, adaptive scale, INTER_CUBIC,<br/>BORDER_REPLICATE, coarse prob >= 0.32) + fallback ±45°/90°"]
    D --> E["Tách đệ quy bong bóng đôi/ba (find_waist, 19 shape)<br/>+ gộp 16-spike star theo PCA gắn OBB & angle_deg"]
    E --> F["page_processing: bỏ box trong vùng giữ nguyên,<br/>lưu angle_deg/obb, apply_final_nms (IoU 0.35)"]
    F --> G["Inpaint"]
    G --> H["leftover_boxes: CTD đọc lại từng box đã xóa +<br/>bubble_mask_crop (shout bubble) → xóa nốt nét sót"]
```

## 7. Inpaint chi tiết

```mermaid
flowchart TD
    A["Inpainter.inpaint(image, boxes)"] --> B["clustering.cluster_boxes: gom box gần nhau<br/>(padding 35px, giới hạn cluster ≤600px)"]
    B --> C["clustering.compute_crop_region: padding 35, ẩn lỗ hàng xóm"]
    C --> D["mask_builder.build_mask: mask học được từng box,<br/>dilate thích nghi (1–2px nền texture, 1–4px nền mịn)"]
    D --> E["_smart_paint_region"]
    E --> F{"Nền đơn sắc / gradient?"}
    F -->|"phẳng / gradient sạch"| G["smart_fill (màu phẳng kể cả nền khác trắng / mặt bậc 2)"]
    F -->|"phức tạp"| H["_lama_fill → Dynamic LaMa ≤640px (5-smooth FFT,<br/>DirectML GPU / CPU, seam band 24px, khôi phục độ nét)"]
    G --> I["Ảnh sạch (clean)"]
    H --> I
```

## 8. OCR

```mermaid
flowchart TD
    A["POST /api/ocr_box hoặc chapter OCR job"] --> B["OCRService: snapshot source/file/box geometry<br/>+ kiểm machine cache"]
    B -->|"cache hợp lệ"| C["trả ocr_text + confidence/model/orientation/<br/>region_count/quality metadata"]
    B -->|"cache miss"| D["_ocr_crop_bounds: page context quanh segmentation mask<br/>fallback bbox + padding"]
    D --> E["MultiLangOCR.read_detailed(image, lang)"]
    E --> F{"lang?"}
    F -->|"ja"| G["MangaOCR primary<br/>lazy load + lock"]
    F -->|"en / ch / zh"| H["PaddleOCR 3.x<br/>PP-OCRv6 small/medium det + rec"]
    F -->|"ko / korean"| I["PP-OCRv6 detector +<br/>korean_PP-OCRv5_mobile_rec"]
    H --> J["reconstruct_reading_order"]
    I --> J
    J --> K["centered target selection mặc định<br/>rollback: MANGA_OCR_TARGET_SELECTION=all"]
    G --> L["classify_ocr_quality"]
    K --> L
    L --> M["OCRService commit dưới manifest lock:<br/>kiểm lại source/file/geometry stale"]
    M --> N["stamp machine cache + metadata<br/>sync auto text object + translation ownership"]
    N --> O["invalidate render → save manifest → sync output"]
```

Production routing và knobs:

- Japanese luôn đi MangaOCR primary; không dùng confidence để fallback sang MangaOCR.
- English/Chinese dùng PP-OCRv6; Korean dùng recognizer Korean PP-OCRv5 mobile với detector PP-OCRv6.
- `MANGA_PPOCRV6_TIER=small|medium`, mặc định `small`.
- `MANGA_PPOCRV6_TEXTLINE_ORIENTATION=1` bật model orientation bổ sung; mặc định tắt để giảm cold-start/CPU/memory.
- `MANGA_OCR_TARGET_SELECTION=centered|all`, mặc định `centered`; `all` là rollback nhanh nếu crop đặc biệt cần toàn bộ region.
- OCR `review` vẫn được phép dịch; chỉ kết quả machine OCR `reject` chưa bị người dùng sửa mới bị chặn translation.
- Paddle detector polygon chỉ phục vụ localization/reading order OCR, không trở thành erase/inpaint mask.

## 9. Render / Typeset

```mermaid
sequenceDiagram
    participant UI as Frontend — renderTranslations()
    participant RT as POST /api/render (render.py)
    participant LK as manifest lock
    participant TR as text_renderer.render_text_in_box()
    participant OUT as data/output/{id}/page_{n}.png

    UI->>RT: translations + styles (per text_object hoặc per box + drafts)
    RT->>LK: snapshot: boxes, text_objects, clean, drafts
    RT->>RT: mở ảnh base (clean → original nếu skip)
    alt page có text_objects
        RT->>TR: _render_text_objects — shape (rect/ellipse), align, style từng object
    else legacy (chỉ có boxes)
        RT->>TR: _render_boxes_legacy — translations + drafts theo box index
    end
    TR->>TR: auto font-size (binary search 6–48px), màu tự động theo nền,
    TR->>TR: stroke, bg, corner radius, wrap text, align, xoay BICUBIC theo OBB angle_deg (2°–75°)
    RT->>OUT: lưu tmp → kiểm tra state → os.replace → rendered = true
    RT->>RT: ghi lại drafts / translations vào manifest
    RT-->>UI: {output: "/api/image/{id}/{page}/rendered"}
```

## 10. Sửa tay (Manual repair) — brush / magic wand

```mermaid
sequenceDiagram
    participant UI as review.js — setupBrush / floodFillSelect
    participant RT as POST /api/repaint_mask
    participant PL as pipeline.repaint_mask()
    participant LK as page_lock + manifest_lock
    participant LAMA as Inpainter.inpaint_mask()

    UI->>UI: người dùng tô vùng cần xóa trên canvas
    UI->>RT: form-data {chapter_id, page_index, mask PNG}
    RT->>RT: decode mask (kênh alpha / gray), resize đúng kích thước page
    RT->>PL: repaint_mask()
    PL->>LK: page lock (chống 2 người sửa cùng trang) + manifest lock
    PL->>PL: gộp mask mới + manual_mask cũ (accumulate, resize nếu lệch)
    PL->>LAMA: connectedComponents → dilate từng cụm (kernel 9–15)
    PL->>LAMA: crop quanh cụm (padding 72) → LaMa → blend feather
    PL->>LK: lưu manual_mask_{name}.png, cập nhật clean, invalidate render
    RT-->>UI: manifest mới (ảnh clean mới)
```

## 11. Frontend — luồng màn hình

```mermaid
flowchart LR
    A["index.html — nạp 4 CSS + 34 JS:<br/>icons · toast · theme · api · ui-shell · upload · preview · brush<br/>review · review-workspace · editor* · ai-mode · agent* · proxy-monitor · i18n · main"] --> B["main.js bootstrap:<br/>gán nút Tải chapter, initUpload, loadRecentChapters, loadFonts"]
    B --> C["api.js — lớp gọi /api/*"]
    C --> D["preview.js — renderPreview():<br/>xem các trang sau slice, chọn trang để xử lý"]
    D --> E["review.js — renderReview():<br/>kiểm tra/điều chỉnh box + brush/magic wand"]
    E --> F["editor.js — renderEditor():<br/>dịch + chỉnh font/size/màu/stroke/align"]
    F --> G["editor-geometry.js —<br/>kéo/thả, resize text object"]
    G -->|"flush → /api/text_object/*"| C
    C -->|"/api/process_pages"| D
    C -->|"/api/repaint_mask / reset_manual_mask"| E
    C -->|"/api/render"| F
    F --> H["preview.js — showRenderResult():<br/>hiển thị ảnh đã chèn chữ"]
    C -->|"GET /api/chapters — hồi phục chapter dở"| B
```

## 12. Concurrency & an toàn dữ liệu

```mermaid
flowchart TD
    A["Nhiều request cùng chapter/page"] --> B["get_manifest_lock()<br/>filelock: manifest.lock (timeout 30s)"]
    A --> C["get_page_lock()<br/>filelock: page_XXX.lock (timeout 60s)"]
    B --> D["save_manifest_raw: ghi tmp + os.replace (atomic)"]
    C --> D
    A --> E["capture_processing_state → snapshot canonical inputs<br/>(original, skipped, excluded_regions, boxes, manual_mask)"]
    E --> F["is_processing_state_current: sau khi xử lý xong<br/>so lại snapshot → discard nếu stale"]
```

## 13. A.I Mode (Contact Sheet 2-stage & Checkpoints), API Rescue Proxy, Chaos Agent & i18n

- **A.I Mode (`app/ai_mode/*`, `app/routers/ai_mode.py`)**: Hỗ trợ 3 chế độ (`contact_sheet`, `chapter`, `legacy`) và hàng đợi đa chap (`queue.py`, tới 500 chương, dùng `_START_LOCK`). Luồng `contact_sheet` chạy 2 tầng: **Stage 1** gom ảnh thành Contact Sheet (Image-First prefix + prompt cache telemetry + tự split-retry khi 502) để Vision đọc thoại & style, lưu cache; **Stage 2** dịch trọn kịch bản cả chap theo `cast_bible` đa ngôn ngữ (hỗ trợ cả KO/JA/ZH với register và CJK fallback) kèm `_run_chapter_consistency_pass`, sau đó qua `clean_review.py`, `seams.py`, `polish.py` và `job_rendering.py`. Toàn bộ tiến độ được lưu qua **crash-safe disk checkpoints** (`checkpoint.py`) để resume 1 cú click xuyên restart.
- **ONNX Runtime & DirectML (`app/ort_utils.py`, `app/runtime_responsiveness.py`)**: Tự nhận diện CPU/RAM để chọn worker, số thread và memory arena; khi có `onnxruntime-directml` trên Windows sẽ tự bật `DmlExecutionProvider` (tắt `mem_pattern` cho dynamic shape và serialize GPU queue) và fallback êm về OpenVINO/CPU trên máy khác.
- **API Rescue Proxy (`app/api_proxy.py`, `app/routers/api_proxy.py`, `proxy-monitor.js`)**: Mọi lời gọi AI nội bộ và endpoint local `/api/proxy/v1/chat/completions` đều đi qua `proxy_post()`. Khi gặp lỗi (rate limit 429/quota bỏ qua ngay, vượt số tool/ảnh, 413 nén ảnh, stream không hỗ trợ, context overflow, trường tùy chọn bị từ chối, 404/405 endpoint chat, JSON lỗi), proxy tự phục hồi và chỉ ghi nhớ quy tắc auto-wrap per `(api_base, model)` sau khi retry đạt HTTP 2xx (`MAX_LEARNED_ENTRIES = 256`). Non-local request dùng `_PublicOnlyAdapter` pin IP chống DNS rebinding; target tường minh (`X-Target-Base-URL` / `base_url`) bắt buộc `Authorization: Bearer` của caller và không bao giờ đọc keyring nội bộ; các route `/api/proxy/*` chặn cross-origin (`Origin`/`Referer`/`Sec-Fetch-Site`/JSON `Content-Type`) và redacting secret trước khi log.
- **Chaos Agent (`app/agent/*`, `app/routers/agent.py`)**: Agent viết/kiểm thử code cục bộ trong sandbox (`read-only`, `workspace-write`, `full-access` qua OS hoặc Docker), lưu/khôi phục phiên nguyên tử kèm kiểm tra symlink và khóa resume theo phiên.
- **Đa ngôn ngữ giao diện (`app/static/js/i18n.js`)**: Hỗ trợ chuyển `VI` ↔ `EN` trực tiếp cho toàn bộ chrome, Settings, AI Mode, Proxy Monitor và Chaos UI qua `MutationObserver` (tự ngắt khi ở `VI`) mà không làm biến đổi nội dung truyện/ô soát chữ.

## Ghi chú phát hiện khi rà soát

- Luồng ảnh: `data/raw/{id}` (gốc + sliced) → `data/processed/{id}` (clean, manifest) → `data/output/{id}` (render cuối). Tất cả đều git-ignored.
- Bộ kiểm thử tự động hiện tại gồm **1.672 test** phủ detector, inpainting, render (gồm chữ nghiêng OBB), balloon splitting (19 dạng), AI Mode checkpoints, ORT/DirectML và bảo mật.
