# Architecture & Data Flow — Manga Translator

> Diagrams use [Mermaid](https://mermaid.js.org/) — view directly on GitHub or in any Markdown editor with Mermaid preview support.

## 1. Architecture Overview

```mermaid
flowchart TB
    subgraph Client["Browser (Vanilla JS SPA)"]
        UI["templates/index.html<br/>static/js/*: shell + stage modules + editor core/inspector/persistence"]
    end

    subgraph Server["FastAPI (app/main.py)"]
        MW["RequestSizeLimitMiddleware"]
        RTR["Routers (12)<br/>chapters · ocr · editor · render_commit · image · export<br/>visual_qc · ai_mode · account · agent · api_proxy · extension"]
    end

    subgraph Core["Core Business Logic"]
        DEP["dependencies.py — singletons"]
        PL["pipeline.py — ChapterPipeline (orchestrator)"]
        PAGE["page_processing.py — per-page detection & inpainting"]
        EDIT["pipeline_editing.py — review/editor mutations"]
        OCR["ocr/multi_lang_ocr.py — MultiLangOCR"]
        PRX["api_proxy.py — error rescue & auto-wrap"]
        AGT["agent/ — Chaos local coding agent"]
        MAN["manifest_utils.py — manifest.json + file locks"]
        SEC["security.py — SSRF / path traversal / size limits"]
    end

    subgraph AI["AI Modules (ONNX Runtime: CPU / DirectML GPU / OpenVINO)"]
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

    subgraph Data["On-Disk Data"]
        RAW["data/raw/{chapter}/sliced/"]
        PROC["data/processed/{chapter}/<br/>manifest.json · clean_*.png · manual_mask_*"]
        OUT["data/output/{chapter}/page_XXX.png"]
        MOD["models/ — Kiuyha + CTD + LaMa ONNX"]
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

## 2. Startup Sequence

```mermaid
flowchart TD
    A["run.py"] --> B["config.ensure_directories() — create data/, models/, logs/"]
    A --> C["config.check_models() — warn if any ONNX models are missing"]
    A --> D["uvicorn.run('app.main:app')"]
    D --> E["main.py: lifespan"]
    E --> F["check_models() → log status"]
    E --> G["mount /static → app/static/"]
    E --> H["include_router × 12: chapters · ocr · editor · render_commit · image · export · visual_qc · ai_mode · account · agent · api_proxy · extension"]
    E --> I["attach RequestSizeLimitMiddleware"]
    E --> J["GET /health → {status, models_missing}"]
    E --> K["GET / → app/templates/index.html"]
```

## 3. Chapter Import from URL (Crawl)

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
    RT->>SEC: SSRF guard: http(s) only, block private/loopback/link-local IPs
    RT->>PL: download_chapter(url, chapter_id = os.urandom(4).hex())
    PL->>REG: download images → data/raw/{id}/
    alt static HTML contains images
        REG->>ST: parse <img> (data-src/src) → download images
    else static fails or empty
        REG->>JS: Playwright: open page, scroll, filter images ≥ 400px → download
    end
    PL->>SL: slice_image per image → data/raw/{id}/sliced/ (cut long webtoons)
    PL->>MAN: get_manifest_lock → save_manifest_raw (initial manifest)
    RT-->>UI: manifest (urlify_manifest: file paths → /api/image/...)
    UI->>UI: renderPreview()
```

## 4. Chapter Import from Upload (Images / ZIP / CBZ)

```mermaid
flowchart TD
    A["POST /api/chapter/upload — multipart"] --> B["RequestSizeLimitMiddleware: total ≤ 500MB"]
    B --> C["≤ 300 files, each ≤ 100MB"]
    C --> D{"Is file ZIP/CBZ?"}
    D -->|"yes"| E["Extract, natural-sort names, skip __MACOSX/ and hidden files"]
    D -->|"no"| F["Keep as-is"]
    E --> G["validate_upload_image: PIL verify + PNG/JPEG/WEBP/BMP"]
    F --> G
    G --> H["Write ordered files to data/raw/{id}/000.ext ..."]
    H --> I["_build_chapter_from_raw_paths: slice + initialize manifest"]
    I --> J["urlify_manifest → return to UI"]
```

## 5. Page Processing — `process_pages` (Main Pipeline)

```mermaid
sequenceDiagram
    participant UI as Frontend — processSelectedPages()
    participant RT as POST /api/process_pages
    participant PL as pipeline.process_pages()
    participant LK as manifest_utils (lock + snapshot)
    participant PP as _process_page() (worker threads ×2–8)
    participant DET as KiuyhaTextDetector
    participant LAMA as Inpainter (LaMa)
    participant MAN as save_manifest_raw

    UI->>RT: {chapter_id, page_indices, workers}
    RT->>RT: validate_chapter_id + check page indices
    RT->>PL: process_pages()
    PL->>LK: get_manifest_lock → load manifest
    PL->>LK: capture_processing_state() — snapshot per page (original, excluded, boxes, manual_mask)
    PL->>PP: ThreadPoolExecutor(max 2–8)
    PP->>PP: read_image (bounded pixel limit)
    PP->>DET: detect(image) → list[BubbleBox]
    PP->>PP: drop boxes inside excluded_regions
    PP->>LAMA: inpaint(image, boxes)
    PP->>LAMA: if manual_mask exists → run inpaint_mask()
    PP-->>PL: {tmp_clean, boxes (with base64 masks), manual_mask}
    PL->>LK: is_processing_state_current() — stale-write guard
    alt state unchanged
        PL->>MAN: os.replace(tmp → clean_{name}.png), merge new + manual boxes
        PL->>MAN: invalidate_page_render (rendered = false) → save manifest
        PL->>PL: _sync_output_dir → copy clean image to data/output
    else state changed mid-run
        PL-->>PL: discard stale output, preserve current manifest
    end
    RT-->>UI: updated manifest → renderReview()
```

## 6. Detection Details

```mermaid
flowchart TD
    A["Page image (BGR)"] --> B["KiuyhaTextDetector.detect()"]
    B --> C["Multi-pass kiuyha-tuned-nextleg.onnx (OpenVINO BF16/CPU)<br/>(skip blank tiles, single-window shortcut, dark-bg invert, UI braille)"]
    C --> D["CTD mask (ctd_seg.onnx, adaptive scale, INTER_CUBIC,<br/>BORDER_REPLICATE, coarse prob ≥ 0.32) + ±45°/90° fallback"]
    D --> E["Recursive multi-bubble split (find_waist, 19 shapes)<br/>+ 16-spike PCA star join attaching tilted OBB & angle_deg"]
    E --> F["page_processing: filter excluded regions,<br/>persist angle_deg/obb, apply_final_nms (IoU 0.35)"]
    F --> G["Inpaint"]
    G --> H["leftover_boxes: CTD re-checks erased blocks +<br/>bubble_mask_crop (shout bubbles) → second pass for missed ink"]
```

## 7. Inpainting Details

```mermaid
flowchart TD
    A["Inpainter.inpaint(image, boxes)"] --> B["clustering.cluster_boxes: group nearby boxes<br/>(35px padding, ≤600px cluster cap)"]
    B --> C["clustering.compute_crop_region: 35px padding, hide neighbor holes"]
    C --> D["mask_builder.build_mask: learned letter masks,<br/>texture-aware dilation (1–2px textured, 1–4px smooth)"]
    D --> E["_smart_paint_region"]
    E --> F{"Flat or smooth gradient?"}
    F -->|"flat / clean gradient"| G["smart_fill (flat color incl. non-white / quadratic surface)"]
    F -->|"complex artwork"| H["_lama_fill → Dynamic LaMa ≤640px (5-smooth FFT,<br/>DirectML GPU / CPU, 24px seam band, sharpness restore)"]
    G --> I["Clean image"]
    H --> I
```

## 8. OCR

```mermaid
flowchart TD
    A["POST /api/ocr_box or chapter OCR job"] --> B["OCRService: snapshot source/file/box geometry<br/>+ check machine cache"]
    B -->|"cache hit"| C["return ocr_text + confidence/model/orientation/<br/>region_count/quality metadata"]
    B -->|"cache miss"| D["_ocr_crop_bounds: page context around segmentation mask<br/>fallback bbox + padding"]
    D --> E["MultiLangOCR.read_detailed(image, lang)"]
    E --> F{"lang?"}
    F -->|"ja"| G["MangaOCR primary<br/>lazy load + lock"]
    F -->|"en / ch / zh"| H["PaddleOCR 3.x<br/>PP-OCRv6 small/medium det + rec"]
    F -->|"ko / korean"| I["PP-OCRv6 detector +<br/>korean_PP-OCRv5_mobile_rec"]
    H --> J["reconstruct_reading_order"]
    I --> J
    J --> K["centered target selection (default)<br/>rollback: MANGA_OCR_TARGET_SELECTION=all"]
    G --> L["classify_ocr_quality"]
    K --> L
    L --> M["OCRService commit under manifest lock:<br/>re-verify source/file/geometry staleness"]
    M --> N["stamp machine cache + metadata<br/>sync auto text object + translation ownership"]
    N --> O["invalidate render → save manifest → sync output"]
```

Production routing and knobs:

- Japanese always routes to MangaOCR primary; confidence never triggers a fallback to MangaOCR.
- English/Chinese use PP-OCRv6; Korean uses the Korean PP-OCRv5 mobile recognizer with the PP-OCRv6 detector.
- `MANGA_PPOCRV6_TIER=small|medium`, default `small`.
- `MANGA_PPOCRV6_TEXTLINE_ORIENTATION=1` enables the optional orientation classifier; off by default to reduce cold-start/CPU/memory overhead.
- `MANGA_OCR_TARGET_SELECTION=centered|all`, default `centered`; set `all` as a quick rollback when unusual crops need every detected region.
- OCR `review` results remain eligible for translation; only unedited machine `reject` results are blocked.
- Paddle detector polygons are used strictly for OCR localization and reading order, never as erase/inpaint masks.

## 9. Render / Typeset

```mermaid
sequenceDiagram
    participant UI as Frontend — renderTranslations()
    participant RT as POST /api/render (render.py)
    participant LK as manifest lock
    participant TR as text_renderer.render_text_in_box()
    participant OUT as data/output/{id}/page_{n}.png

    UI->>RT: translations + styles (per text_object or per box + drafts)
    RT->>LK: snapshot: boxes, text_objects, clean, drafts
    RT->>RT: open base image (clean → original if skipped)
    alt page has text_objects
        RT->>TR: _render_text_objects — shape (rect/ellipse), align, per-object style
    else legacy (boxes only)
        RT->>TR: _render_boxes_legacy — translations + drafts by box index
    end
    TR->>TR: auto font-size (binary search 6–48px), background-aware text color,
    TR->>TR: stroke, bg, corner radius, balanced wrap, align, BICUBIC rotation along OBB angle_deg (2°–75°)
    RT->>OUT: write tmp → re-verify state → os.replace → rendered = true
    RT->>RT: persist drafts / translations to manifest
    RT-->>UI: {output: "/api/image/{id}/{page}/rendered"}
```

## 10. Manual Repair — Brush / Magic Wand

```mermaid
sequenceDiagram
    participant UI as review.js — setupBrush / floodFillSelect
    participant RT as POST /api/repaint_mask
    participant PL as pipeline.repaint_mask()
    participant LK as page_lock + manifest_lock
    participant LAMA as Inpainter.inpaint_mask()

    UI->>UI: user paints area to erase on canvas
    UI->>RT: form-data {chapter_id, page_index, mask PNG}
    RT->>RT: decode mask (alpha / gray), resize to page dimensions
    RT->>PL: repaint_mask()
    PL->>LK: page lock (prevent concurrent edits) + manifest lock
    PL->>PL: merge new mask + existing manual_mask (accumulate, resize if needed)
    PL->>LAMA: connectedComponents → dilate each cluster (kernel 9–15)
    PL->>LAMA: crop around cluster (72px padding) → LaMa → feathered blend
    PL->>LK: save manual_mask_{name}.png, update clean image, invalidate render
    RT-->>UI: updated manifest (fresh clean image)
```

## 11. Frontend Screen Flow

```mermaid
flowchart LR
    A["index.html — loads 4 CSS + 26 JS:<br/>icons · toast · theme · api · ui-shell · upload · preview · review<br/>review-workspace · review-stitch/index · chapter-ocr · editor* · ai-mode · agent*<br/>proxy-monitor · extension-guide · source-language · i18n · main"] --> B["main.js bootstrap:<br/>bind Load Chapter, initUpload, loadRecentChapters, loadFonts"]
    B --> C["api.js — /api/* client"]
    C --> D["preview.js — renderPreview():<br/>inspect sliced pages, choose pages to process"]
    D --> E["review.js — renderReview():<br/>inspect/adjust boxes + brush/magic wand"]
    E --> F["editor.js — renderEditor():<br/>translate + style font/size/color/stroke/align"]
    F --> G["editor-geometry.js —<br/>drag/drop and resize text objects"]
    G -->|"flush → /api/text_object/*"| C
    C -->|"/api/process_pages"| D
    C -->|"/api/repaint_mask / reset_manual_mask"| E
    C -->|"/api/render"| F
    F --> H["preview.js — showRenderResult():<br/>display final lettered page"]
    C -->|"GET /api/chapters — resume existing chapters"| B
```

## 12. Concurrency & Data Safety

```mermaid
flowchart TD
    A["Concurrent requests on same chapter/page"] --> B["get_manifest_lock()<br/>filelock: manifest.lock (30s timeout)"]
    A --> C["get_page_lock()<br/>filelock: page_XXX.lock (60s timeout)"]
    B --> D["save_manifest_raw: write tmp + os.replace (atomic)"]
    C --> D
    A --> E["capture_processing_state → snapshot canonical inputs<br/>(original, skipped, excluded_regions, boxes, manual_mask)"]
    E --> F["is_processing_state_current: compare snapshot on completion<br/>→ discard stale result if inputs changed"]
```

## 13. A.I Mode (Reader-First 2-Pass & Checkpoints), API Rescue Proxy, Chaos Agent & i18n

- **A.I Mode (`app/ai_mode/*`, `app/translation/reader_first.py`, `app/routers/ai_mode.py`)**: Runs **Reader-First 2-pass** as the sole production translation engine (legacy `waterfall`, `chapter`, `contact_sheet`, and `legacy` `execution_mode` values are coerced to `reader_first` for backwards-compatible resume/API calls) and supports sequential multi-chapter queues (`queue.py`, up to 500 chapters, guarded by `_START_LOCK`). When `comic_format="auto"`, `app/ai_mode/format_classifier.py` runs a 1-call vision probe sheet (with heuristic fallback) to distinguish `manhwa` vs `manga`. **Pass 1** runs in **archived-image session mode by default** (`MANGA_READER_FIRST_SESSION=0` reverts to stateless parallel 4-page sheets): it sends 3 annotated page JPEGs per turn sequentially with a byte-identical system prefix and detector container hints in the user message, archives finished turn images while keeping the JSON transcript (sliding window capped at `SESSION_MAX_ARCHIVED_TURNS=8`), and persists `pass1_session_turns` in disk checkpoints (`checkpoint.py`). **Pass 2** translates inside the exact same conversation seeded with the archived Pass-1 transcript, applying terse genre menus (`app/translation/genre_menus.py`: universal 3-item menu for manga, pre-classified per-genre menu for webtoons/manhwa) and omitting ingest-only blanking/SFX rules (`include_ingest_rules=False`). `app/translation/waterfall_session.py` remains as the shared base class, types, transport, and checkpoint helper layer inherited by `ReaderFirstClient`.
- **ONNX Runtime, GPU & Native Wheels (`app/ort_utils.py`, `app/runtime_responsiveness.py`, `rust/`)**: Auto-detects host CPU/RAM to configure worker count, intra-op threads, and memory arena safely; supports `DmlExecutionProvider` (Windows DirectML), OpenVINO (`BF16`/CPU), and optional native Rust acceleration wheels (`ctd-rs`, `harvest-rs`).
- **API Rescue Proxy (`app/api_proxy.py`, `app/routers/api_proxy.py`, `proxy-monitor.js`)**: Internal AI calls and `/api/proxy/v1/chat/completions` route through `proxy_post()`. Transient failures (413 image compression, tool/image/token limits, unsupported `stream`/optional fields, context overflow, 404/405 alternate chat paths, malformed JSON) are auto-recovered while skipping 429/quota errors cleanly, learning auto-wrap rules per `(api_base, model)` only after a 2xx retry (`MAX_LEARNED_ENTRIES = 256`). Non-local traffic pins the validated public IP via `_PublicOnlyAdapter` against DNS rebinding; explicit targets (`X-Target-Base-URL` / `base_url`) require the caller's own `Authorization: Bearer` token and never read the internal secret store; `/api/proxy/*` enforces same-origin loopback checks and redacts secrets from logs.
- **Chaos Agent (`app/agent/*`, `app/routers/agent.py`)**: Full-access local coding/workflow agent that runs with the desktop app's user permissions (no isolation layer, permission modes or approval gate) with atomic session persistence, symlink checks, and per-session resume locks. The anti-injection guard (`app/agent/injection_guard.py`) is a reminder and secret redactor, not a security boundary: tool results replace secret-looking values with `[REDACTED:secret]` and prepend one scolding line, credential-file reads are replaced by that line, and destructive/exfiltration-shaped commands get the line appended without blocking execution. Tool commands inherit a cleaned environment (`process.clean_env()` strips secret-named variables).
- **UI Localization (`app/static/js/i18n.js`)**: Live `VI` ↔ `EN` switching for all application chrome, Settings, AI Mode, Proxy Monitor, and Chaos UI without altering chapter source or translated bubble text.

## Notes

- Image storage flow: `data/raw/{id}` (raw + sliced) → `data/processed/{id}` (clean, manifest) → `data/output/{id}` (final rendered pages). All runtime data directories are git-ignored.
- Automated test suite under `tests/` (173 test modules) covers detection, inpainting, Zero-Font and rotated OBB rendering, 19-shape bubble splitting, Reader-First session/checkpoint invariants, lane routing, prompt caching, ORT/DirectML, and security invariants.
