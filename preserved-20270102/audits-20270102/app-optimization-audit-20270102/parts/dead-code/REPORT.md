# Audit dead code / code thừa toàn app (ngoài cụm QC đã audit) — 2027-01-02

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi: audit tĩnh read-only, repo `~/workspace/manga-main`, nhánh `feat-project`, HEAD `a14df763` (verify đầu lượt, cây sạch). Không sửa/xóa code, không commit/push, không chạy chapter, không gọi API, không import app để đo. Đã đọc `~/workspace/blocker-qc-audit-20270102/REPORT.md` mục 3.7 và loại trừ phần đã liệt kê ở đó (visual QC endpoint 709 dòng, postprocess repair ~2.100 dòng, script/final review, dead producer blocker, counter chết) khỏi tổng "cắt được" của báo cáo này, trừ khi ghi rõ là chồng lấn.

Danh sách máy đọc được: `dead-functions.csv` cùng thư mục (88 hàm/class top-level không reachable, kèm phân loại từng dòng).

## Kết luận trước

- **Cắt được ngay mà không đổi hành vi đường AI/Project: khoảng 1.700–1.800 dòng** Python prod. Gồm cụm module render SFX không ai import (501 dòng), chuỗi vision client cũ (343 + 30 + 11 dòng), facade `text_renderer`/`waterfall_session` (105 + 86 dòng), và ~700 dòng hàm test-only/không caller rải rác. Chi tiết mục 2–3, cộng dồn ở mục 7.
- **Tính năng viết xong nhưng chưa nối dây (CẦN USER PHÁN, không tự cắt): Zero-Font StyleDNA** — extractor 183 dòng + native helper 33 + context manager 9 dòng không caller nào, nên `get_active_zero_font_dna()` luôn trả `None` và mọi nhánh "dna" trong render là dead lúc runtime. Đây là dạng lỗi Pass1.5 cũ: hoặc nối dây thật, hoặc cắt; đừng để nằm im.
- **Hai chỗ không phải dead mà là bug thiếu re-export**: `api_proxy.repair_json_object` và `api_proxy.is_tools_limit_error` được gọi qua `app.api_proxy` nhưng module đó không import hai tên này từ `app.api_proxy_payload`. Đường upstream trả JSON hỏng (router proxy) và đường agent gặp lỗi tools-limit sẽ `AttributeError` thay vì rescue. Đừng cắt hai hàm đó; phải nối import.
- **Phần lớn "code thừa" còn lại không dead, nó là sản phẩm phụ**: agent Chaos 17.605 dòng chỉ-agent + 3.747 dòng JS agent + mermaid lazy 2,57 MB; OCR editor-only 1.493 dòng; hybrid AI inpaint opt-in 1.094 dòng. Cắt hay giữ là quyết định sản phẩm của user, không phải dọn rác. Nhưng cả ba đều đang được import/load ngay từ đầu dù không dùng (mục 6).
- **Route không UI nào gọi: 17 route** (sau khi loại false-negative do template literal). Trong đó 8 route editor cũ, 1 route đổi lane giữa job không UI/test, 2 route deprecated đã đánh dấu, còn lại là API ngoài/editor hợp lệ. Mục 4.
- **Setting/env chết thật: 3 setting AI-mode** (`polish`, `images_per_request`, `execution_mode` — chỉ plumbing, không ai đọc giá trị; `polish` đã nêu ở audit QC), **5 env `MANGA_POSTPROCESS_*`** đọc vào constant không ai dùng, **8 constant render trong `parameters.py`** không ai đọc, **3 prompt constant** không caller. Knobs thì sạch: 36/36 knob đều có `knob()` call. Mục 5.
- `kiuyha_legacy.py` (917 dòng) **không dead**: nó là mixin chứa `text_boxes/page_boxes/_rescue_boxes/_braille_ui_boxes` đang chạy trên đường detect chính. Tên "legacy" gây hiểu lầm, cắt là gãy detect. Tương tự `render_boxes_legacy` còn sống cho manifest cũ không có `text_objects`.

## 1. Phương pháp và số nền

- Import graph tĩnh (AST) trên 233 module prod trong `app/` (loại `app/agent/tests/`, `app/agent/builtin_skills/`), khoảng 85.469 dòng. Reachability từ `app.main`: 229/233 module.
- Function-level reachability: node = hàm/class top-level + method; root = route handler, validator pydantic, module-level code, dispatch động `_tool_*`; cạnh = tham chiếu tên/attribute, có resolve chuỗi re-export qua facade (`manifest_utils`, `seams`, `waterfall_session`, `page_renderer`, `zero_font`, `editorial_gate`, `pipelines/__init__`, `bubble_mask`…). Không resolve được thì coi là sống (bảo thủ), nên số dead là cận dưới.
- Phân vùng theo entry router: AI/Project (ai_mode + project_mode + chapters + export + render_commit + main) reachable 184 module; Editor (editor + image + ocr + chapters + render_commit + export) 156; Agent (router agent) 218 vì app_bridge kéo core app; Settings/proxy/extension 36.
- Module chỉ thuộc một phân vùng: chỉ-AI/Project 5 module/1.660 dòng (project_mode + main); chỉ-Editor 4 module/1.493 dòng (OCR service/jobs/schemas + router ocr); chỉ-Agent 38 module/17.605 dòng; chỉ-Settings/proxy/extension 2 module/503 dòng (router api_proxy + extension).
- Route đối chiếu literal `/api/...` trong toàn bộ JS + template + extension, normalize `${...}`; kiểm tra lại tay các false-negative (query suffix, `/trust/${path}`, `/chapter/${id}/resume-download`, `/text_object/${action}`).
- Env: quét mọi `getenv/environ.get/_env_bool/_env_int/_env_float/_model_path/env_choice` trong prod (87 tên), đối chiếu docs/scripts/run.py/Dockerfile nơi set, và kiểm tra constant đích có ai đọc không.

## 2. Module không ai import / cụm module chết

| Mục | Dòng | Bằng chứng không caller | Rủi ro nếu cắt | Phân loại |
|---|---:|---|---|---|
| `app/render/display_lettering.py` | 314 | Không importer prod nào; chỉ 3 file test import. Không reachable từ `app.main`. `render_source_sfx` không caller prod. | Mất tính năng vẽ lại SFX display chưa từng nối; test liên quan phải xóa/sửa. Luật hiện hành là preserve SFX nguyên, nên không nối là đúng luật. | **CẮT ĐƯỢC** |
| `app/render/layout_plan.py` | 100 | Importer prod duy nhất là `display_lettering`. | Như trên, đi theo cụm. | **CẮT ĐƯỢC** |
| `app/render/lettering_plane.py` | 87 | Importer prod duy nhất là `display_lettering`. | Như trên. | **CẮT ĐƯỢC** |
| `app/vc_runtime.py` | 94 | Không reachable từ `app.main` nhưng `run.py:264,271` và `scripts/install.py:222,232` gọi thật (Windows VC runtime). | Gãy installer/launcher Windows. | **GIỮ** (đường installer, không phải dead) |
| `app/agent/tests/*.py` (21 file) | 4.116 | `pytest.ini` đặt `testpaths = tests`, Makefile/CI chạy `pytest -q` nên thư mục này không được collect mặc định; nằm trong `app/` nên bị đóng gói/compileall cùng prod. | Nếu có quy trình chạy tay riêng thì mất test agent; chuyển ra `tests/` thay vì xóa là an toàn hơn. | **CẦN USER PHÁN** (chuyển chỗ, không tính vào tổng cắt prod) |
| `app/agent/builtin_skills/**/scripts/*.py` | 760 | Không import; là asset của skill mcp-builder/webapp-testing, agent có thể chạy khi dùng skill (`app/agent/skills.py:10` trỏ `BUILTIN_DIR`). | Cắt làm hỏng skill đóng gói sẵn. | **GIỮ CHO AGENT** |

Cụm render SFX cộng lại **501 dòng** cắt trọn module. Đây là cụm module chết duy nhất ngoài agent/tests.

## 3. Hàm/class không reachable (chuỗi chết, không chỉ hàm lẻ)

Tổng thô: 88 hàm/class top-level, 2.166 dòng. Trừ 323 dòng thuộc postprocess (đã audit QC, mục 3.7), trừ 71 dòng false-positive (mục 3.4), còn **1.772 dòng**; trong đó 225 dòng StyleDNA chuyển sang CẦN USER PHÁN (mục 3.3), phần cắt được theo hàm là **1.547 dòng**, cộng phần còn lại của module/facade ở mục 3.1–3.2 thành tổng mục 7. Toàn bộ 88 mục nằm trong `dead-functions.csv`.

### 3.1 Chuỗi chết lớn

| Chuỗi | Dòng | Bằng chứng | Phân loại |
|---|---:|---|---|
| `app/ai_mode/vision_json.py`: `request_vision_json` 159 + `_openai` 81 + `_gemini` 51 + `_merge_json_dicts` 18 + `sum_usage_dicts` 14 + `_merge_vision_results` 13 + `VisionJSONResult` 5 + `_thinking_level` 2 | 343 | Chỉ tự gọi đệ quy; importer prod của module (`flat_format.py:16`, `session_cache.py:15`) chỉ lấy `parse_json_object`. Đường vision hiện hành đi `session_cache`/`lane_routing`. Test còn gọi `request_vision_json` (5 file). | **CẮT ĐƯỢC** (giữ `parse_json_object`, `extract_code_1_marker`) |
| `app/visual_qc/gemini.py`: `encode_image_strips` 17 + `_encode_for_gemini` 13 | 30 | Caller duy nhất là `vision_json.request_vision_json` đã chết ở trên. Phần còn lại của file chỉ re-export `DEFAULT_GEMINI_MODEL` cho router visual_qc. | **CẮT ĐƯỢC** (cả file 49 dòng nếu router import thẳng `gemini_interactions`) |
| `app/api_proxy.py:get_wrapped_image_cap` | 11 | Caller duy nhất `vision_json.py:179` (chuỗi chết). | **CẮT ĐƯỢC** theo chuỗi |
| `app/render/text_renderer.py` toàn file | 105 | `render_text_in_box` 51 + `_parse_color_profile` 22 không caller prod (chỉ test + `display_lettering` đã chết); prod chỉ còn lấy `list_available_fonts` re-export (`routers/render_commit.py:28`). Docstring tự nhận "compatibility facade". | **CẮT ĐƯỢC** (đổi 1 import ở render_commit sang `font_metrics`) |
| `app/translation/waterfall_session.py` toàn file | 86 | Facade re-export thuần, docstring tự nhận engine L1–L5 đã retire. Prod importer duy nhất `chapter_flow.py:183`; 25 file test import qua facade. | **CẮT ĐƯỢC** (đổi import chapter_flow về module gốc; test sửa theo) |
| `app/render/placement.py`: `bubble_mask_is_clean` 94 + `source_ink_bounds` 45 + `free_text_surface` 26 + `_visible_ink` 10 + `ink_window` 6 + `detector_position` 5 | 186 | Không caller prod; chỉ test. Phần sống của file là `user_position`, `ink_cluster_bounds`. | **CẮT ĐƯỢC** |
| `app/inpaint/smart_fill.py`: `try_flat_interior_letters_fill` 95 + `_is_eligible_letter_component` 12 | 107 | Không caller prod; chỉ 2 file test. | **CẮT ĐƯỢC** |
| `app/render/_page_renderer_helpers.py` helper chết: `_candidate_footprint` 18 + `_render_diff` 16 + `_protected_boxes` 16 + `letter_box` 13 + `_ink_inside_placement` 9 + `_mask_bbox` 5 + `_ink_mask` 2 | 79 | Không caller prod. `render_boxes_legacy` 91 dòng trong cùng file **còn sống** (mục 3.5). | **CẮT ĐƯỢC** phần helper |
| `app/detector/bubble_mask_ops.py`: `clip_bubble_mask` 26 + `bubble_mask_crop` 25 | 51 | Chỉ re-export qua `bubble_mask.py:721-729` và test; prod không gọi. `merge/shift_bubble_mask` còn sống. | **CẮT ĐƯỢC** |
| `app/detector/bubble_mask.py:mask_inscribed_rect` | 39 | Chỉ test. | **CẮT ĐƯỢC** |
| `app/render/zero_font_raster.py:_wrap_text` 35, `app/detector/rim_protect.py:protect_bubble_borders` 15, `app/render/font_metrics.py:_line_start_x` 20 + `_light_background_grey` 5, `app/render/source_size.py` 30 (3 hàm), `app/inpaint/inpaint_native.py:cleanup_residual_mask_rs` 23, `app/detector/ctd_native.py:png_bytes` 23, `app/detector/geometry_nms.py` 13, `app/detector/boxes.py:box_iou` 9, `app/render/zero_font_glyphs.py` 4, `app/render/size_bands.py:preferred_dialogue_cap` 2, `app/render/visual_font_matcher.py:rank_fallbacks` 2, `app/translation/types.py:_is_all_caps_alpha` 3, `app/ai_mode/pass1_policy.py:_is_scanlator_watermark` 4 (import vào chapter_flow nhưng không gọi), `app/routers/agent.py:_session` 5, `app/series_memory.py:save` 3, method `SessionMarkdown._packet_index` 20, `ChapterPipeline._map_seam_detection_to_page` 13 | ~257 | Không caller prod theo reachability; một số còn test. | **CẮT ĐƯỢC** |

Lưu ý test: phần lớn hàm trên còn test giữ. Cắt code mà không xóa/sửa test tương ứng thì test đỏ; đó là chi phí thật của việc gọt, không phải lý do giữ code prod.

### 3.2 Facade/re-export còn lại (không dead, nhưng là lớp thừa)

| Facade | Dòng | Tình trạng |
|---|---:|---|
| `app/manifest_utils.py` | 523 | Vừa code thật vừa re-export `manifest_blockers/manifest_transactions/manifest_schema/editorial_coverage`. Nhiều importer. Gọt được phần re-export nếu đổi import hàng loạt, lợi ích thấp, rủi ro churn cao. **GIỮ**, chỉ ghi nhận. |
| `app/ai_mode/seams.py` | 217 | Code thật (`set_letter_bounds` + helper) + re-export seam_mirrors/seam_overlap. **GIỮ** phần code, re-export là tiện ích import. |
| `app/render/page_renderer.py` re-export, `app/editorial_gate.py` re-export, `app/detector/bubble_mask.py` re-export cuối file, `app/translation/context.py` alias `parse_setting` | — | Cùng dạng: không tính dòng cắt, nhưng là lý do grep caller dễ kết luận sai nếu không resolve chuỗi. |
| `app/ai_mode/job_compat.py` | 24 | `_j()` resolve attribute trên `app.ai_mode.job` lúc runtime để giữ monkeypatch của test. 5 importer prod. **GIỮ** chừng nào test còn monkeypatch kiểu đó. |

### 3.3 Chưa nối dây: Zero-Font StyleDNA — CẦN USER PHÁN

- `app/render/zero_font_dna.py:90 extract_source_typography_style` (183 dòng) chỉ được re-export ở `zero_font.py:22,56`, không caller prod nào.
- `app/render/zero_font_native.py:112 extract_typography_geometry_rs` (33 dòng) chỉ được gọi từ extractor trên.
- `app/render/zero_font.py:300 zero_font_style_context` (9 dòng) không caller nào; `_ACTIVE_ZERO_FONT_DNA` không nơi nào set ngoài context manager đó.
- Hệ quả: `get_active_zero_font_dna()` (`font_metrics.py:50`, `source_size.py:205`) luôn `None`; nhánh cached face theo DNA (`zero_font.py:315-368`) không bao giờ chạy với DNA thật. Render hiện hành luôn dùng ZeroFontFace mặc định.
- Phán quyết: hoặc nối extractor → context vào render snapshot (tính năng thật, cần eye-check ảnh), hoặc cắt 225 dòng + nhánh dna. Để nguyên là dead code có dây, đúng dạng đã bị nhắc ở Pass1.5. Không tính vào tổng cắt ngay.

### 3.4 False-positive phải giữ / bug thiếu re-export

| Mục | Bằng chứng |
|---|---|
| `app/api_proxy_payload.py:repair_json_object` 48 + `repair_json_text` 10 | Có caller thật `routers/api_proxy.py:364,383` và `vision_json.py:68` qua `api_proxy.repair_json_object`, nhưng `app/api_proxy.py` không import hai tên này (danh sách import từ payload ở `api_proxy.py:39-57` không có chúng) và không định nghĩa wrapper. **Bug**: upstream trả JSON hỏng sẽ `AttributeError`. Test `test_api_proxy.py:214` cũng gọi `api_proxy.repair_json_object`. Sửa bằng thêm import, không cắt. |
| `app/api_proxy_payload.py:is_tools_limit_error` | Caller `agent/client.py:910` qua `api_proxy.is_tools_limit_error`, cũng không được import vào `app.api_proxy`. Cùng bug, đường agent tools-limit. |
| `app/dependencies.py:__getattr__/__dir__` 8 dòng | Cơ chế lazy `pipeline`/`ocr`, sống. |
| `app/main.py:unhandled_exception_handler` 5 dòng | Decorator `@app.exception_handler`, sống. |

Quét attribute trên module alias toàn prod chỉ ra đúng 4 chỗ gọi thiếu định nghĩa, cả 4 thuộc hai tên trên.

### 3.5 Legacy còn sống, đừng cắt nhầm

| Mục | Dòng | Caller thật |
|---|---:|---|
| `app/detector/kiuyha_legacy.py` `KiuyhaLegacyMixin` | 917 | `kiuyha_detector.py:29,86` kế thừa; `detect()` gọi `text_boxes` (legacy:741), `_raw_slice_boxes` gọi `_coarse_boxes/page_boxes/_overview_boxes/_rotated_boxes`, `detect_fast_boxes` gọi `_braille_ui_boxes`. Đây là lõi detect hiện hành, tên file sai lệch. Đổi tên/gộp file là refactor thẩm mỹ, không giảm dòng. |
| `app/render/_page_renderer_helpers.py:render_boxes_legacy` | 91 | `routers/render_snapshot.py:345` khi page không có `text_objects` (manifest cũ/editor manual). Cắt là mất render manifest cũ. **GIỮ CHO EDITOR/MANIFEST CŨ**, chỉ cắt khi user chốt bỏ manifest cũ. |
| `app/optimized_pipeline.py` `OptimizedChapterPipeline` | 302 | `dependencies.py:29` khởi tạo làm pipeline chính; subclass `ChapterPipeline` + override repaint manual. Không song song thừa, là pipeline thật. |
| `app/pipeline.py` 1.210 + `pipeline_editing.py` 890 + `pipeline_masks.py` 776 + `page_processing.py` 1.092 | 3.968 | Mixin stack của ChapterPipeline, đường detect/clean/editor dùng chung. Không có pipeline cũ thứ hai; `app/pipelines/` (manga 720 + manhwa 378 + spec 72) là profile theo format, `MangaTextDetector` được `pipeline.py:104` gọi cho format manga. |
| Font stack: `glyph_crawler` 635, `visual_font_matcher` 149, `font_cascade` 113, `font_selection` 109, `typography_groups` 110, `balloon_layout` 755 | — | `render_snapshot.py:16,67,68` gọi resolve font/match/groups mỗi render; `font_metrics.py:26` dùng cascade. Sống trên đường AI render. |
| `app/translation/reading_order.py` 67 vs `app/ocr/reading_order.py` 470 | — | Hai bài toán khác nhau (thứ tự item dịch vs reconstruct OCR), đều có caller. Chỉ `rtl_z_order` 3 dòng chết. |
| Downloader `generic_js/asura/registry/series_toc` | — | Registry chọn adapter theo site, generic JS là fallback Playwright. Sống. |

## 4. Route API không UI nào gọi

Tổng 120 route (12 router + main). Sau khi loại false-negative template literal, còn 17 route không literal JS/extension nào khớp:

| Route | Handler | Caller khác | Phân loại |
|---|---|---|---|
| `POST /api/ai_mode/jobs/{job_id}/route` | `routers/ai_mode.py:792` (~17 dòng) + `AIModeRouteRequest` ~50 dòng + `job.route()` | Không UI, không test. Đổi lane giữa job chỉ gọi được bằng tay/API ngoài. | **CẦN USER PHÁN** — tính năng chưa nối UI, dạng StyleDNA |
| `GET /api/ai_mode/series` | `routers/ai_mode.py:842` (3 dòng) | UI dùng `series/read` + `series/save`, không dùng list. Không test. | **CẮT ĐƯỢC** nhỏ |
| `POST /api/process_pages` | `routers/chapters.py:427` (~59 dòng) | UI dùng `/api/process/chapter` async; còn 1 test. Đường sync cũ. | **CẦN USER PHÁN** (bỏ API sync cũ?) |
| `POST /api/save_excluded_regions` + `POST /api/chapters/{id}/pages/{i}/excluded-regions` | `routers/chapters.py:560,565` | Đã đánh `deprecated=True`; UI dùng `save_preserve_regions`. | **CẮT ĐƯỢC** |
| `POST /api/chapters/{id}/pages/{i}/preserve-regions` | `routers/chapters.py:555` | Biến thể REST của `save_preserve_regions`, UI không gọi, 1 test. | **CẮT ĐƯỢC** nếu không giữ API ngoài |
| `POST /api/add_box`, `/api/update_box`, `/api/remove_box` | `routers/editor.py:122,159,201` (~99 dòng) | UI editor hiện dùng `text_object/create/update/update_bulk/delete` qua `/api/text_object/${action}`; agent postprocess gọi thẳng `pipeline.update_box/remove_box`, không qua HTTP. | **GIỮ CHO EDITOR** nếu còn muốn API box cũ; không UI thì là ứng viên cắt khi user chốt |
| `POST /api/review/script`, `/api/review/final`, `/api/review/disposition` | `routers/editor.py:223,250,276` (~81 dòng) | Đã nêu ở audit QC mục 3.7 (script/final review chỉ editor bật). Không UI gọi. | **GIỮ CHO EDITOR** / đã audit, không tính lại |
| `POST /api/repaint_regions` | `routers/editor.py:304` (~25 dòng) | UI dùng `/api/repaint_mask`. | **GIỮ CHO EDITOR** như trên |
| `POST /api/save_draft` | `routers/editor.py:556` (~26 dòng) | UI dùng text_object update_bulk + workflow_checkpoint. | **GIỮ CHO EDITOR** như trên |
| `GET /api/export/{chapter_id}/preflight` | `routers/export.py:474` (6 dòng) | Không UI/test; export gate nội bộ không qua route này. | **CẮT ĐƯỢC** nhỏ / giữ làm API debug |
| `POST /api/extension/open` | `routers/extension.py:48` (30 dòng) | UI dùng `/api/extension` + `/api/extension/download`; mở folder bằng explorer không nút nào gọi. 1 test. | **CẦN USER PHÁN** |
| `GET /api/project_mode/config` | `routers/project_mode.py:45` (13 dòng) | UI project-mode không gọi; 1 test. | **CẮT ĐƯỢC** nhỏ |
| `PATCH /api/project_mode/projects/{id}/chapters/{cid}` | `routers/project_mode.py:468` (11 dòng) | UI không sửa chapter qua PATCH; 1 test. | **GIỮ CHO EDITOR** (API quản trị project) |
| `GET/POST /api/proxy/v1/models`, `POST /api/proxy/v1/chat/completions` | `routers/api_proxy.py:210,276` | Client OpenAI-compatible ngoài gọi; proxy-monitor UI hiển thị base `/api/proxy/v1`. | **GIỮ** (API ngoài, không phải UI) |
| `GET /health`, `/`, `/favicon.ico` | `main.py` | Hạ tầng. | **GIỮ** |

Route agent MCP/trust nhìn như không UI nhưng JS gọi qua `mcpQuery()` suffix và `/trust/${path}` với path `mcp/{name}` — sống, đã kiểm tra tay.

## 5. Setting / env / constant không ai đọc

### 5.1 Setting chết thật

| Setting | Plumbing | Bằng chứng không đọc |
|---|---|---|
| `polish` | `routers/ai_mode.py:36,265,350,484` → `job.py:69` | Không nơi nào đọc `settings.polish`. Đã nêu audit QC 3.7. |
| `images_per_request` | `routers/ai_mode.py:38,266,351,464,485` → `job.py:70` | Không nơi nào đọc `settings.images_per_request`; Pass1 tự quyết pages/turn qua env `MANGA_PASS1_PAGES_PER_TURN`. UI cũng không gửi field này. |
| `execution_mode` | `routers/ai_mode.py:37,53-59,267,352,486` → `job.py:74` | Validator chỉ cho phép đúng `"reader_first"`, report hardcode `"reader_first"`. Field không đổi được hành vi. UI gửi hằng số. |

Cắt cả ba: khoảng 30 dòng plumbing + field, không đổi hành vi. Rủi ro: checkpoint/manifest cũ còn field — đọc bằng `.get` nên bỏ field vẫn tương thích nếu giữ tolerant parse.

### 5.2 Env đọc vào constant không ai dùng

| Env | Nơi đọc | Tình trạng |
|---|---|---|
| `MANGA_POSTPROCESS_MAX_TOKENS/TURNS/INSPECT_TURNS/PAGES`, `MANGA_POSTPROCESS_READ_TIMEOUT_S` | `parameters.py:321-325` | Constant `POSTPROCESS_*` không importer nào; postprocess_tools tự định nghĩa `DEFAULT_POSTPROCESS_*` riêng. Comment "single source" sai thực tế. Chồng lấn cụm postprocess đã audit, nhưng phía parameters là phần mới. **CẮT ĐƯỢC** 5 dòng + env. |
| `MANGA_QC_MAX_SIDE` | `parameters.py:326` → `visual_qc/gemini.py:12` | Chỉ nuôi `encode_image_strips` đã chết (mục 3.1). Cắt theo chuỗi. |

### 5.3 Constant không ai đọc

- `parameters.py`: `MIN_FONT_SIZE`, `RENDER_MIN_READABLE_FONT_SIZE`, `RENDER_SAFE_CAPTION_EXPANSION(_RATIO)`, `MAX_FONT_SIZE`, `RENDER_DEFAULT_PADDING`, `RENDER_PADDING_RATIO_MAX`, `RENDER_STROKE_WIDTH_MAX` (dòng 284–295) — không prod nào đọc, render tự dùng hằng số riêng. 8 dòng.
- `translation/prompts.py`: `SCAN_PROMPT` 22 dòng, `STORY` 7 dòng, `DISCOVER_TEXT_PROMPT` 1 dòng — không caller prod, chỉ test. Prompt của engine cũ. 30 dòng.
- `config.py`: `MODELS_DIR/KIUYHA_TEXT_MODELS/REQUIRED_MODELS` chỉ dùng nội bộ file; `RELOAD/WORKERS` chỉ `run.py` đọc — sống, không cắt.
- Knobs: 36/36 có call site. Không có knob chết.

### 5.4 Env flag tắt mặc định, không ai bật trong repo

| Flag | Mặc định | Ai bật được | Phán quyết |
|---|---|---|---|
| `MANGA_PASS15_SAVE` | tắt | Chỉ env tay | Đã audit QC: cắt |
| `MANGA_LOCAL_REVIEW_CTD` | tắt (`"0"`) | Chỉ env tay | Đã audit QC: cắt |
| Hybrid inpaint `enabled` + `hybrid_auto` | `False/False` (`api_inpaint.py:58-65`) | UI inpaint settings (`review.js` gọi `/api/inpaint/settings`) | **GIỮ opt-in** — có UI bật thật, 1.094 dòng `api_inpaint.py` là giá của tính năng tắt |
| `MANGA_FIXED_LAMA_CONCURRENT_INFERENCE` | `False` | Chỉ env tay, không docs | **CẦN USER PHÁN** — nhánh concurrent fixed-LaMa không ai dùng |
| `MANGA_PASS2_STATELESS` | tắt | Chỉ env tay | Giữ làm van thoát cache/session; ghi nhận không docs |
| `MANGA_CACHE_MODE`, `MANGA_NO_CACHE_MISS_STREAK`, lane breaker/probe env (5 tên), Pass1/Pass2 epoch/chunk env (7 tên) | mặc định vận hành | Chỉ env tay, phần lớn không docs | Không dead, là núm vận hành; nhưng 20+ env không tài liệu là gánh nặng cấu hình. Đề xuất ghi docs hoặc gom vào parameters, không cắt mù |
| `MANGA_AGENT_MODE` | **bật** (`"1"`) | Env tắt được | Agent là mặc định bật, xem mục 6 |
| Provider model env (`FPT_*`, `OPENAI_*`, `OPENROUTER_*`, `*_VISUAL_QC_MODEL`…) | có default | Env tay | Sống qua `ai_providers.PROVIDERS`; visual QC model env chỉ còn ý nghĩa khi visual QC thật tồn tại (đã audit QC) |

## 6. Sản phẩm phụ không dead nhưng nặng lúc khởi động/load

Audit tĩnh không import app nên không đo giây khởi động; đo được bằng graph/kích thước:

- `app/main.py:38` import cả 12 router vô điều kiện, gồm agent, ocr, visual_qc, api_proxy, extension. Tắt agent bằng `MANGA_AGENT_MODE=0` chỉ chặn request (`routers/agent.py:33-39`), không giảm import: graph chỉ-agent 38 module/17.605 dòng vẫn nạp, kéo theo browser/MCP/skills.
- `app/main.py:27` `from app.dependencies import ocr as ocr_runtime, pipeline` kích hoạt module `__getattr__` (`dependencies.py:51-56`) nên pipeline + MultiLangOCR được khởi tạo ngay lúc import main, phá ý đồ lazy của chính file đó. Constructor nhẹ (model load lazy theo property), nhưng import graph của pipeline/OCR (cv2/numpy/PIL top-level ở hàng chục module) thì nạp hết.
- Frontend: `index.html` load tĩnh khoảng 971 KB JS/CSS chưa nén, cộng review-stitch submodule import động thêm ~120 KB, tổng ~1,09 MB mỗi lần mở trang. Trong đó agent JS 163 KB (agent.js 122 KB + agent-render 28 KB + agent-panels 14 KB), i18n 128 KB, review-workspace 69 KB. Không có code-splitting theo tab; mở tab AI/Project cũng tải editor + agent + OCR.
- `app/static/vendor/mermaid.min.js` 2,57 MB chỉ load lazy khi agent vẽ diagram (`agent-render.js:263-295`) — đúng cách, không tính vào load đầu; nhưng là asset lớn nhất repo app, chỉ phục vụ agent.
- OCR editor-only: `ocr/service.py` 922 + `jobs.py` 333 + `schemas.py` 32 + router 206 = 1.493 dòng chỉ-Editor, cộng `chapter-ocr.js` 512 dòng load tĩnh. Đường AI/Project dùng OCR nền qua `multi_lang_ocr/paddle_v6/quality` riêng, không qua service này. **GIỮ CHO EDITOR**, nhưng có thể lazy-load JS + router.
- Đề xuất tối ưu không cắt tính năng: lazy import router agent/ocr/visual_qc theo flag/tab, bỏ `from app.dependencies import pipeline, ocr` ở main (dùng `get_pipeline()/get_ocr()` khi cần), tách JS theo tab. Đây là phần "gọt" cho tốc độ khởi động mà không mất tính năng nào.

## 7. Tổng ước lượng cắt được

| Nhóm | Dòng | Điều kiện |
|---|---:|---|
| Cụm module render SFX (`display_lettering+layout_plan+lettering_plane`) | 501 | Xóa/sửa test liên quan |
| Chuỗi vision client cũ (`vision_json` 343 + `gemini` encode 30 + `get_wrapped_image_cap` 11) | 384 | Giữ `parse_json_object`; sửa test vision_json |
| Facade `text_renderer` 105 + `waterfall_session` 86 | 191 | Đổi import ở render_commit/chapter_flow + test |
| Hàm test-only/không caller còn lại (placement 186, smart_fill 107, helpers 79, bubble ops/mask 90, rải rác ~257, trừ phần đã đếm trong cụm trên) | ~640 | Xóa/sửa test giữ chúng |
| Constant/prompt/setting plumbing chết (mục 5.1–5.3) | ~75 | Tolerant parse checkpoint cũ |
| Route nhỏ không UI (`series` list, deprecated excluded x2, preserve REST, preflight, project config) | ~35 | Chấp nhận bỏ API ngoài nhỏ |
| **Tổng cắt được không đổi hành vi AI/Project** | **~1.800** | Khoảng 2,1% prod Python |

Không tính vào tổng trên:

- StyleDNA chưa nối: 225 dòng + nhánh dna — CẦN USER PHÁN nối hay cắt.
- Postprocess/visual QC/script-review: đã tính ở audit QC (~2.800 dòng), tránh đếm trùng.
- Editor route cũ ~230 dòng handler: GIỮ CHO EDITOR trừ khi user chốt bỏ API cũ.
- Agent 17.605 + JS agent 3.747, OCR editor 1.493 + JS 512, hybrid inpaint 1.094: quyết định sản phẩm, không phải rác.
- `app/agent/tests` 4.116 dòng: chuyển chỗ khỏi `app/` thay vì xóa.

## 8. Thứ tự gọt đề xuất (chờ user phán, chưa sửa code)

1. Sửa bug thiếu re-export `repair_json_object`/`is_tools_limit_error` trước mọi việc cắt — đây là lỗi sống, không phải rác.
2. Cắt cụm module render SFX + chuỗi vision client cũ + facade text_renderer/waterfall: ~1.076 dòng, ít chạm đường chính nhất.
3. User phán StyleDNA: nối dây thật kèm eye-check, hoặc cắt 225 dòng.
4. Cắt hàm test-only rải rác theo từng file kèm test của chúng; cắt setting/env/constant chết.
5. User phán route editor cũ + `process_pages` + route đổi lane giữa job: nối UI, giữ API, hay cắt.
6. Lazy-load agent/OCR/editor JS + router theo tab; bỏ import pipeline/ocr ở main. Không mất tính năng, giảm khởi động/load.
7. Chuyển `app/agent/tests` ra khỏi `app/` hoặc thêm vào testpaths để nó được chạy thật.
