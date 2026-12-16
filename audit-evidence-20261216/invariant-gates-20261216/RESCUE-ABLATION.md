# Kiểm kê + Ablation Rescue — manga-translator (2026-12-16)

**Leg:** đo + đề xuất xoá kèm số. Không sửa app code, không chạy chapter thật, không LLM trả phí.
**Nguyên tắc (user, 2026-12-16 15:16 +07):** đóng băng rescue — không heuristic mới theo genre; xoá cái không chứng minh được lợi ích qua ablation trên registry; giữ 4–5 invariant gate tối thiểu (I-M1, I-C1, I-T2, I-R3, I-J1); registry xanh trước mọi chapter thật.
**Code đo:** `~/workspace/main-fresh-wt/app/` tại HEAD `19cb82b87` (2026-12-16). Lưu ý trôi mốc: arm "app" trong raw-trio là artifact chapter 2026-12-15 (trước bubble-border fix `19cb82b87` và trước Zero-Font render `20c54564b`) — số app-vs-raw ở kênh viền/render một phần đã bị fix sau đó vượt qua; ablation ở mục 4 đo lại trên code hiện tại.
**Nguồn số:** `safety-net-design-20261216/existing-net.md` (66 cơ chế), `raw-trio/` CSV paired (tính lại trong leg này), `harness-research-20261215/` vòng 1–4, `data-phe-20261212/REPORT-{kiuyha-ablation,ctd-ablation,lama-ablation,lama-x3-gate}.md`, border gate `bubble-border-fix-20261216/gate/*.json`, DM10G B/W gate, registry `invariant-gates-20261216/registry.json` (1.519 entry: P0 367, census 163, raw-trio 914, gate 75; 498 control sạch).

---

## 1. Headline số (tính lại từ CSV raw-trio, loại 143 bubble preserve)

- Rescue tổng (app − thô, slice-clean paired, 112 lát): **+4,46pp CI [−0,89, +9,82]** — CI chứa 0 (bootstrap trong leg này tái lập đúng CI). Bubble: app cứu 38, hại 14, giữ nguyên 315/367.
- **Kênh ghost bị một cơ chế ngoài danh sách rescue chi phối:** 49/367 bubble có `app_ghost ≥ 99` (app không clean box đó: Aoashi 29, Moonlight 16, MLR 2, Star 2) — đây là hệ defer/authorization (#11/#22 VERIFY) chặn clean, không phải rescue. Loại 49 ca này: Δghost(app−raw) = **−4,90** (tốt hơn 40 / tệ hơn 11), Δfringe −6,14. Tức mask/clean rescue **có gánh ghost thật trên box app thực sự clean** (MLR −26,44 với 17/0; Star −6,71 với 11/3; Aoashi −0,41; Moonlight +0,73 với 8/7). Số gộp +2,72 CI [−0,17, +5,69] là artifact của defer + kênh viền.
- **Kênh viền: app tệ hơn thô (số pre-fix).** Trên 303 bubble đo được viền (loại preserve): hỏng viền thô 28 / app 43 / net 14; nặng (surv < 0,8): thô 13 / app 21 / net 12. App-only damaged = 24 (Aoashi 9, Moonlight 13, MLR 2, **Star 0**); app sửa được 9 ca thô hỏng. Phần lớn app-only damaged có `pred_surv_union = 1,0` (mask thô không chạm viền) → hại sinh ở **lắp mask phía app** (repair/dilate/manual/trim/smart-fill repaint), tập trung manga 22/24. Post-fix gate (27 + 19 box) cho hư viền 9→0 và 6→0 — ablation B1 (mục 4) xác nhận lại trên registry bằng code hiện tại.
- **Phân rã oracle P0 (gánh theo bó, không tách từng cơ chế được từ CSV):** Δghost do frame Kiuyha +4,24 CI [1,77, 6,76]; do mask CTD +10,64 CI [8,11, 13,21]; halo coverage 0,078. CSV raw-trio chỉ có 4 arm (raw/oracle-frame/oracle-mask/net) — **không tách được 37 cơ chế**; số từng cơ chế lấy từ ablation lịch sử (Tier-1/2 CTD, F2 Kiuyha, LaMa X3, H4) và kế hoạch đo ở mục 4.
- Kênh detect **không đo được từ `per_bubble.csv`** (box app là GT của bảng paired → vòng tròn). Số detect dùng P0 (raw lost 12/133 loại raw-crop) + F2 gate (lost 14/331).
- Net mô phỏng (mở mask mù + cắt viền): hỏng viền 14 (thắng app 29 bubble) nhưng hại ghost flat +20,86 — bản residual-gated trong registry runner: hurt 5 vs blind 40 (RESULTS.md I-C1). Đây là ứng viên thay thế cho #37 và một phần lắp-mask, không phải lý do giữ rescue cũ.

---

## 2. Bảng 37 RESCUE (số # theo existing-net.md; file:hàm tại HEAD `19cb82b87`)

Cột Flag: `env` = tắt được bằng biến môi trường/settings ngay · `const` = hằng số/knob trong code, ablation cần flag mới hoặc rig monkeypatch (tiền lệ rig lịch sử ghi ở mục 4) · `—` = không có đường tắt.
Cột Bằng chứng: số paired/gate hiện có; "chưa có bằng chứng" = chưa từng đo paired riêng.

### Tầng detect (10)

| # | Cơ chế | File:hàm | Flag | Bằng chứng lợi ích hiện có |
|---|---|---|---|---|
| 1 | S0 multi-pass (coarse + page 400px + overview 440/315/225 + native aux + packed-rotated; rỗng → rotated ±90°) | `detector/kiuyha_detector.py:_raw_slice_boxes:1954, _coarse_boxes:1999, _rotated_boxes:1985` | const (page_boxes tự bỏ qua khi `single_page_window`) | F2 gate (full S0): lost 14/331. TTA 1.5× thêm vào S0: lost 10→10, t_detect +27% → đã xoá TTA (vòng 1–2). Chưa có leave-one-pass-out cho từng lượt S0. Wall: t_detect wudang 1078s |
| 2 | `_union_coherent` merge raw tuples | `kiuyha_detector.py:1488` | const | Contract dedupe/NMS (CTD ablation: GIỮ-contract). Overshoot +0,097 ở F2 gate là giá đã đo. Chưa có ablation union-off trên production |
| 3 | `_braille_ui_boxes` (opponent canvas UI/hologram) | `kiuyha_detector.py:2301` | const | **Mâu thuẫn rig:** F2 R7 inert trên nền F1; CTD T2-3 (opponent/braille) GIỮ vì chặn art-box tóc/lửa 001_53. Chưa có mẫu UI màu để chốt |
| 4 | White-bubble display protected mask | `kiuyha_detector.py:_is_white_bubble_display:742, _white_bubble_display_mask:796` | const | **Mâu thuẫn rig:** F2 R7 inert; CTD T2-1 GIỮ (tắt → mask +225k px ăn chân nhân vật ch124 001_04, box chết sm 019_03) |
| 5 | Rotated letter mask fallback | `kiuyha_detector.py:_rotated_letter_mask:1377` | const | CTD T2-2 GIỮ: tắt → mask sụp sm 019_02 195k→69k px, junk +1 |
| 6 | Opponent-channel letter mask | `kiuyha_detector.py:_opponent_letter_mask:1324` | const | CTD T2-3 GIỮ (chung arm với #3). Bright-on-white 001_47 vẫn mù mọi arm — ngoài khả năng cơ chế |
| 7 | Enhanced CTD (invert/CLAHE nền tối) | `kiuyha_detector.py:_enhanced_letter_mask:1147` | const | CTD T2-4 GIỮ: tắt → ghost −12844 là ảo phủ art (035_01 ăn tia sét), mất glyph SFX tối 019_02 (eye) |
| 8 | Local-ink fallback (`flat_background_ink` + `expand_local_ink`) | `detector/ink_mask.py:23`; gọi từ `kiuyha_detector.py:2529`, `mask_builder.py:8` | const | Chưa có bằng chứng paired riêng |
| 12 | Split + clamp (`_split_blocks/_split_sideways/_clamp_to_core/_split_shared_union_masks`) | `kiuyha_detector.py:589, 638, 1182, 173` | const | CTD T2-11 split GIỮ (tắt → halo +9891, mất 8 alive); Kiuyha R5 clamp load-bearing (clamp-off → letters sụp 42/260). Lỗi chia text double-bubble (MLR 53, Star 41) nằm ở tầng gán dịch, không phải split |
| 13 | Rescue boxes (rà vùng chưa phủ) | `kiuyha_detector.py:_rescue_boxes:2174` | const | CTD T2-13 GIỮ (tắt → alive sụt 29 box/4 unit); F2 R7 rescue-off: churn retained Kowloon 0,926→0,894, ch124 net +68→+60 |

### Tầng CTD mask (6) — decode trong `detector/ctd_mask.py:letter_mask`

| # | Cơ chế | File:hàm | Flag | Bằng chứng lợi ích hiện có |
|---|---|---|---|---|
| 15 | Multi-scale prob fusion V6-fixed | `ctd_mask.py:probability:76` | const (nhánh 1.5×/0.5×/0.25× theo kích thước) | CTD Tier-1 GIỮ mọi nhánh: 1.0-only → seed0 +19/+8, resid +26,4%, collapse 30 glyph thật; 1.5-off → collapse 2 thật; 0.25-off → halo +14,3%. Raw-trio: CTD raw **dùng** `probability()` (fusion là wrapper suy luận) nên Δmask +10,64 là phần còn lại sau fusion |
| 16 | `_faint_letters` | `ctd_mask.py:262` | const | Tier-1 GIỮ: tắt → halo +21,6%, collapse glyph SFX 001_72#0 (eye) |
| 17 | `grow` (Lab spread + prune) | `ctd_mask.py:171` | const (knob `mask.reach/outline`) | Tier-1 GIỮ: tắt → resid +6,6%, halo +8,9%; REACH 0.6/0.3 đều halo +13–20%. P0: hình dạng mask là đòn bẩy ghost (−8,90 oracle) — grow gánh một phần, chưa đủ (halo coverage 0,078) |
| 18 | `_fringe` | `ctd_mask.py:221` | const (knob `mask.fringe*`) | Tier-1 CLEAR nhưng Tier-2 GIỮ: tắt → mất thật "Nooo!!" wudang 001_24 (eye) |
| 19 | `_edge_fragments` | `ctd_mask.py:276` | const | Tier-1: **fire 0/604** trên rig fixed-box → GIỮ-chưa đo (mẫu strip cắt mép G1–G7 tồn tại, chưa chạy app-stage). Chưa có bằng chứng lợi ích |
| 20 | `_plate` | `ctd_mask.py:136` | const | Tier-1: fire 3/60, grown −0,25% khi tắt, eye CLEAR → GIỮ vì không gain khi gỡ. Lợi ích ≈ 0 đã đo trên rig đó |

### Tầng lắp mask (7) — `detector/mask_builder.py:build_mask`, `pipelines/manga.py`, `page_processing.py`

| # | Cơ chế | File:hàm | Flag | Bằng chứng lợi ích hiện có |
|---|---|---|---|---|
| 23 | `_repair_mask_from_ink` | `mask_builder.py:84` (gọi :619) | const (`repair_ink` param nội bộ) | CTD T2-16 GIỮ: fire 22 box, tắt → ghost +1279, halo +1208; combo halo+repair FAIL ngưỡng khi gỡ repair |
| 24 | `adaptive_dilate_mask` | `mask_builder.py:38` (gọi :621) | const (kernel 7/9 trong `parameters.py`) | CTD T2-16 GIỮ: tắt → halo +18394, mask −1,17M px |
| 25 | Rim guard clamp trong `build_mask` (không gate inside_share; core_share ≥ 0,5) | `mask_builder.py:~550` | **env `MANGA_HARNESS_BUBBLE_RIM_GUARD`** (chung họ viền) | Border gate: hư viền 9→0 (27 box) và 6→0 (19 box) sau fix; giá: ghost tệ hơn >0,01 ở 8/27 box, max +0,163. Registry I-M1: dự báo hỏng viền từ mask 37/37 |
| 26 | `protect_bubble_borders` (barrier cuối) | `mask_builder.py:450` (gọi :638) | **env** (cùng flag #25) | Cùng gate #25: survival ca nặng Star 49/67/68: 0,066–0,61 → 1,0. Còn 5 lát Star viền ăn nhẹ/trung sau fix (outline mờ/gai dài) |
| 27 | Manga `_trim_compact_bubble_masks` (**vẫn gate `inside_share < 0,72` + `core_share < 0,85` → skip**) | `pipelines/manga.py:304` (gọi :593) | **env** (cùng flag #25, qua `bubble_rim_guard_enabled(True)`) | Không có gate riêng. Gate inside_share là đúng kiểu gate mà comment ở `mask_builder.py:~565` ghi đã gây mất viền Star 24/68 ở đường manhwa. Raw-trio: app-only border damage manga 22/24, Star 0 (số pre-fix, nhưng trim là ứng viên cơ chế duy nhất khác biệt manga/manhwa ở tầng này) |
| 28 | Manual-mask rim protect (`bubble_border_protect_mask` + `_border_ink_components` trên manual mask) | `page_processing.py:~201-246`; `mask_builder.py:386` | **env** (cùng flag #25) | gate3: 2 ca manual nặng nhất survival → 1,0. Census M02: 6 manual mask phủ cả bubble (Star 2: 0,206; 49: 0,066; 51: 0,545; 68 ×3) — cơ chế **gây hại là manual mask rect/ellipse**, #28 là barrier chống nó |
| 29 | Preserve subtract + restore preserve pixels | `region_policy.py:subtract_regions_from_mask:135`; `page_processing.py:_restore_preserve_pixels:135` | const | Cơ chế chính sách (contract), không có số chất lượng riêng. Hại khi phân loại preserve sai (census T04/T05/CL05) — lỗi phân loại, không phải lỗi cơ chế subtract |

### Tầng clean (7) — `inpaint/`

| # | Cơ chế | File:hàm | Flag | Bằng chứng lợi ích hiện có |
|---|---|---|---|---|
| 30 | Smart-fill routing (flat → gradient → screentone → LaMa; `force_lama` bypass) | `lama_inpainter.py:_smart_paint_region` (gọi :780); `smart_fill.py:smart_fill_color:45` | param `force_lama` (rig dùng được) | LaMa ablation D2 GIỮ-LỚP: tắt flat/ring/tight → chất lượng y hệt, +11 forward/+12% time (lớp tiết kiệm thuần). D3 gradient KHÔI PHỤC (W−L −3). Hại đã đo: hộp đen Moonlight 7+ bị lấp gradient xám (census CL03 = 5 primary) — routing không có nhánh hộp-đen được verify |
| 31 | Screentone fill | `screentone.py:try_screentone_fill:157` | const | LaMa D4 GIỮ-LỚP: chỉ 2 region/102 slice Wudang chạm fill (thiếu mẫu), nhưng ép-model tone tuần hoàn MAE 0 vs LaMa 24,41 → đường đúng-từng-pixel cho manga B/W. DM10G gate: band_grad_ratio 0,908→0,924 |
| 32 | DM10G dilation radius 10 + brightness guard | `lama_inpainter.py:_dm10g_enabled:79`, nhánh :1306 | **env `MANGA_LAMA_DM10G`** (0 = rollback) | B/W gate 4/4 PASS: ghost 6,55→5,64 (−0,905), fringe 10,01→8,43; 001_64 ghost 61,88→32,06; wall ×1,012. Giá: seam_out +1,16 |
| 33 | Legacy rim guard rollback (collar std ≥ 55 → bỏ dilation; chỉ khi DM10G tắt) | `lama_inpainter.py:~1332` (nhánh else) | **env** (nghịch đảo #32) | Phase 2a: rim-guard cũ chặn đúng các slice glow (lý do bị thay bằng DM10G). Bật rollback = glow quay lại — đường này giữ hành vi đã biết là tệ |
| 34 | LaMa 2-pass coarse-to-fine refine | `lama_inpainter.py:1420` (metric `lama_refine_passes`) | const | LaMa A1 KHÔI PHỤC: tắt → ghost W/L 0/3 (W−L −4), stack 001_25 +1,56; giá +10,6% time khi bật. Cổng kích hoạt hẹp (mh,mw ≥ 96, textured, inner Lap < 40% context) |
| 35 | Finishing: `restore_inpaint_sharpness` (sống) + X3 đã gỡ (tone/grain/linework/trim/zero-out) | `smart_fill.py:428`; tone/grain còn ở `api_inpaint.py:699-700` (harmonize API path) | const; X3 flags đã bị xoá ở commit `256e5584b` | X3 gate THẮNG 2 chapter: tắt tone+grain+linework+trim+zero-out → ghost W53/L7 (Wudang), s40 40,58→24,41. Sharpness A3 KHÔI PHỤC (tắt → s40/s80 +0,64). Trim B1 dead-knob ở pad48 (Δ=0 mọi metric, 2 lần chứng minh) — branch trim còn sống chỉ ở feather/manual path (`lama_inpainter.py:~1366`). Zero-out B5 pixel-identical trên dynamic (md5 trùng); còn ở fixed-512 (`:1615`). Linework đã xoá file; tone/grain chỉ còn trên API harmonize path |
| 36 | Hybrid AI rescue (`needs_ai_rescue` ≥ 0,34 → API inpaint) | `api_inpaint.py:278`; gate `lama_inpainter.py:690` | **settings** `enabled + hybrid_auto` (mặc định `hybrid_auto: False`, `api_inpaint.py:61`), max 3 calls/chapter | Chưa có bằng chứng: chưa từng bật production, không có số gate. Khi tắt: chi phí 0 (score chỉ tính khi `use_hybrid_api`) |

### Tầng hậu-clean / job / dịch (4)

| # | Cơ chế | File:hàm | Flag | Bằng chứng lợi ích hiện có |
|---|---|---|---|---|
| 37 | Leftover loop ×3 (`still_reads` → re-mask giới hạn trong support dilate 9×9 của mask cũ + eroded bubble interior → re-inpaint) | `page_processing.py:LEFTOVER_PASSES=3:94`, loop :527; `kiuyha_detector.py:leftover_boxes:2581`; bản manga `pipelines/manga.py:612` | const (hằng số; rig lịch sử có arm leftover0/1) | **Hai bằng chứng ngược nhau:** CTD T2-17 GIỮ 3 pass (giảm pass → blocked 30→32, metric blocked dựa still_reads); H4 vòng 3–4: re-clean mask cũ Δghost +0,45 (helped 4/hurt 14), A1 arm +0,25 ≈ 0, trong khi re-mask residual A2 −30,30 CI [−39,61, −21,55] (helped 27/hurt 5). Loop hiện tại re-mask nhưng **kẹp trong support mask cũ** → không sửa được coverage hụt xa mask cũ. Trần recall still_reads 0,235 (H4) |
| 41 | `CLEAN_REVIEW_PROMPT` (VLM judge residue) | `translation/prompts.py:222` | — (dormant) | **0 caller toàn repo** (grep HEAD: chỉ định nghĩa). Chưa từng đo. Đây là verify độc lập duy nhất có khả năng bắt cả ghost lẫn art-damage — đang chết |
| 44 | Seam dedup (`drop_duplicated_leading_text`, `drop_overlapping_letters`, `sync_seam_mirrors`) | `ai_mode/seams.py:415`; wiring `ai_mode/job_seams.py:59` | const | Chưa có bằng chứng paired riêng. Census T03: 4 ca nhân đôi (Star 41, MLR 53, Moonlight ×2) đều **không qua đường seam** (2 box chồng trong cùng slice) → cơ chế không chạm họ lỗi nhân đôi chính |
| 45 | Proposal re-inpaint sau dịch | `ai_mode/chapter_flow.py:_inpaint_proposal_regions:159`; caller :592 | const | Chưa có số fire/fail. Caller nuốt lỗi im lặng (`except (ValueError, RuntimeError, OSError): pass` :592-595). Đã có `invalidate_page_render` sau re-inpaint (:206) nhưng finish không có invariant revision (registry I-J1: 40 trang clean_rev > render_rev trên 4 chapter) |

### Tầng render (3) — lưu ý: render đã đổi Zero-Font tại `20c54564b`, mọi số render cũ phải re-baseline

| # | Cơ chế | File:hàm | Flag | Bằng chứng lợi ích hiện có |
|---|---|---|---|---|
| 47 | Fit engine (`fit_attempts` + `_fit_text` + fit theo bubble_mask/chamber; **has_outline → chỉ 1 attempt**) | `render/page_renderer.py:fit_attempts:595`, nhánh 1-attempt :1326; `render/text_fitting.py:_fit_text:701` | const | Chưa có bằng chứng paired riêng. Census: overset R01 = 9, undersized R02 = 10 — fit theo region sai/rộng hơn bubble thật vẫn "vừa region". Nhánh 1-attempt khi có outline là ứng viên ablation cụ thể |
| 50 | Collision repair (`_fit_around_ink`, `_clearing_shift`, stacked, retry ≤ 4 trong budget 12s) | `render/page_renderer.py:243, 260`; `_RETRY_TIME_BUDGET_S=12.0:37` | const | Chưa có bằng chứng paired riêng (fire rate, số ca cứu khỏi skipped_collision chưa đo) |
| 51 | Typography/size-band + chamber ownership | `render/size_bands.py`; `render/balloon_layout.py:balloon_chambers:303, owning_chamber:365` | const | Chưa có bằng chứng paired riêng. Census T03/R04: gán sai thùy double-bubble vẫn xảy ra khi outline không verify được |

**Đếm theo tầng:** detect 10 · CTD mask 6 · lắp mask 7 · clean 7 · hậu-clean/job/dịch 4 · render 3 = **37**.
**Flag sẵn:** env/settings tắt được ngay: #25, #26, #27, #28 (1 env chung), #32/#33 (1 env), #36 (settings, mặc định tắt) = 7 cơ chế / 3 công tắc. Dormant không caller: #41. Còn lại 29 cơ chế là const/knob — ablation cần flag mới hoặc rig monkeypatch.

---

## 3. Ablation đo được ngay bằng dữ liệu sẵn có (đã chạy trong leg này)

CSV raw-trio tách được **kênh**, không tách được **cơ chế**. Bốn phép tách kênh đã chạy:

| Kênh | Phép tách | Số | Kết luận ablation |
|---|---|---|---|
| Tổng rescue | slice-clean paired bootstrap (112 lát) | +4,46pp CI [−0,89, +9,82]; bubble cứu 38 / hại 14 | 37 cơ chế cộng lại không chứng minh > thô. Không cơ chế đơn lẻ nào được giữ chỉ bằng số tổng này |
| Ghost — defer vs rescue | tách `app_ghost ≥ 99` (49 bubble) khỏi Δghost | Loại defer: Δghost −4,90 (40/11), fringe −6,14; MLR −26,44 (17/0), Star −6,71 (11/3), Moonlight +0,73 (8/7), Aoashi −0,41 (4/1) | Hại ghost gộp nằm ở defer (#11/#22, ngoài danh sách rescue) + Moonlight. Rescue mask/clean gánh ghost thật ở manhwa; manga ≈ 0 → ưu tiên ablation lắp-mask manga (#27, #23/#24 phía manga) và defer-path, không xoá bừa rescue manhwa |
| Viền — lắp mask app | app-only damaged + `pred_surv_union` | App-only 24 (manga 22, Star 0), app sửa 9, cả hai hỏng 19; severe app 21 vs thô 13 | Hại viền sinh ở lắp mask app phía manga. Ứng viên: #27 trim gates, manual-mask path, repair/dilate phía manga. Số pre-fix — B1 đo lại |
| Bó detect vs bó CTD | oracle-frame / oracle-mask (P0) | Frame +4,24 [1,77, 6,76]; mask +10,64 [8,11, 13,21]; net cứu: ctd_mask 5/7, frame_induced 4/9, lama_prior 18/172, lost 0/45, FP 0/36 | Bó CTD decode (#15–#20) là đòn bẩy ghost lớn nhất nhưng vẫn hụt thân chữ (halo 0,078; SFX thân chữ ngoài mọi mask) → giữ bó, đầu tư model/data (D6), không xoá cơ chế trong bó khi chưa có arm thay thế thắng |

Chỗ CSV **không** tách được (không bịa số): từng cơ chế trong bó CTD (#15–#20), từng lượt S0 (#1), repair vs dilate vs trim (#23/#24/#27), smart-fill vs screentone vs DM10G trong clean app, toàn bộ render/dịch (#44/#45/#47/#50/#51 — raw-trio không đo render/dịch). Các phép đo này nằm ở bảng kế hoạch mục 4, dùng rig lịch sử đã có arm sẵn (CTD Tier-1/2, Kiuyha monkeypatch, LaMa 22 gates) chạy trên registry thay vì rig cũ.

---

## 4. Phân loại ứng viên xoá + kế hoạch ablation

Quy ước ngưỡng giữ/xoá (đăng ký trước, áp mọi phép đo): **xoá** khi arm-off không tệ hơn arm-on ở metric đích (CI paired chứa ≤ 0 cho Δhại) **và** không case registry nào trong subset đích chuyển sạch→bẩn **và** metric đối nghịch không vỡ; **giữ** khi arm-off làm ≥ 1 case registry sạch→bẩn hoặc Δhại CI loại 0. Mọi phép đo chạy trên registry (`registry.json`, runner 1,44s offline cho invariant; arm model chạy rig GitHub như tiền lệ) — không chapter thật.

### (a) Đã tắt/dormant + không số gánh → xoá code

| ID | Ứng viên | Số gánh hiện tại | Rủi ro khi xoá | Điều kiện xoá an toàn |
|---|---|---|---|---|
| A1 | #41 `CLEAN_REVIEW_PROMPT` (dormant) | 0 caller, 0 lần chạy, 0 số đo | ≈ 0 (chỉ mất text prompt; invariant leg viết judge riêng theo I-C1/I-C2 nếu cần) | Grep 0 caller tại commit xoá (đã verify tại HEAD `19cb82b87`) |
| A2 | X3 tone/grain trên API harmonize path (`match_boundary_tone` + `restore_ambient_grain` tại `api_inpaint.py:699`) | Chỉ tới được khi hybrid bật (mặc định tắt); trên LaMa path đã chứng minh hại: tắt tone+grain ghost W51/L8, tổ hợp X3 s40 40,58→24,41 | Nếu hybrid được giữ, harmonize chưa đo trên API output — xoá mù có thể mất lớp khớp tone cho API crop | Ablate harmonize on/off trên subset smudge của B9; xoá nếu Δ ≤ 0. Nếu A3 xoá hybrid thì xoá theo không cần đo |
| A3 | #36 Hybrid AI rescue (settings off) | 0 số gate; chưa từng bật production | Là tính năng opt-in tốn API — xoá là quyết định sản phẩm, không phải quyết định số học thuần | **Không xoá lặng.** Chạy B9: bật trên registry subset smudge/art (CL04 + Hayai-smudge cases); xoá code nếu không thắng LaMa-only, giữ nếu thắng — user chốt sau số |
| A4 | #33 Legacy rim rollback branch | Chỉ chạy khi `MANGA_LAMA_DM10G=0`; hành vi đã biết tệ (chặn slice glow, Phase 2a) | Mất đường rollback env nếu DM10G phát sinh bệnh mới trên registry | B2 pass (DM10G thắng trên glow subset) → xoá branch + env trong cùng commit consolidated |
| A5 | Trim dead-margin, nhánh feather (`lama_inpainter.py:~1366`) | B1: Δ = 0 mọi metric ở pad48 (chứng minh 2 lần, crop160 + pad48); nhánh feather/manual chưa đo riêng | Manual path crop rộng hơn — trim có thể còn tác dụng ở đó | Arm feather-trim on/off trên manual-mask subset B4; Δ = 0 → xoá branch |

Đã xoá trước leg này (không đề xuất lại): X3 linework file + rollback flags, CTD `_line_art/_reach_cut_letters/chromatic/waist/halo-expand`, Kiuyha dedupe/tighten/jigsaw/periodic/largetext gates + `bubble_refine.py` (commit `256e5584b`); cascade/TTA/re-decode (harness vòng 2). Halo-expand là tiền lệ chuẩn: fire > 0 mà Δ = 0 (ghost +25 trong nhiễu ±24, mask −49k px) → gỡ.

### (b) Có flag/rig sẵn → ablation ngay trên registry

| ID | Cơ chế | Flag / arm | Registry subset | Metric (đích + đối nghịch) | Ngưỡng quyết định |
|---|---|---|---|---|---|
| B1 | Họ viền #25 + #26 + #28 + #27 | Env `MANGA_HARNESS_BUBBLE_RIM_GUARD`: arm ON (hiện tại) / OFF / ON-trừ-#27 (cần flag phụ `MANGA_HARNESS_MANGA_TRIM` — thêm flag là việc của commit consolidated, rig dùng monkeypatch trước) | Gate 75 entry + I-M1 425 + P0 flat rim-measurable 43 + chapter 303 bubble đo viền | Hỏng viền (surv < 0,95), severe (< 0,8), Δghost paired | Xoá #27 nếu arm ON-trừ-trim: hỏng viền ≤ ON và Δghost CI ≤ 0. Giữ #25/#26/#28 nếu OFF làm hỏng viền tăng (kỳ vọng quay về mức gate pre-fix 9/27, 6/19) |
| B2 | #32 DM10G (+ #33) | Env `MANGA_LAMA_DM10G` 1/0 | P0 glow 40 + B/W 31 trang + ca 001_64 | Ghost, fringe, seam_out | Giữ #32 nếu Δghost < 0 CI loại 0 (gate cũ −0,905); pass → kích hoạt A4 |
| B3 | #37 Leftover loop | Rig arms leftover0/1/3 (tiền lệ T2-17) + arm residual-gated (re-mask theo dư ink, không kẹp support cũ — cơ chế A2 của H4); thêm env `MANGA_LEFTOVER_PASSES` trong commit consolidated | P0 ca ghost (lama_prior 172 + ctd_mask 7) + chapter 367 bubble | Ghost paired (metric chính; **không** dùng blocked/still_reads làm metric duy nhất — vòng tròn), fire count (`second_pass_boxes` đã có trong job metrics), wall | Xoá loop hiện tại nếu passes0 không tệ hơn passes3 (CI chứa 0) **hoặc** residual-arm thắng cả hai (kỳ vọng theo H4: −30,30 vs +0,25). Giữ dạng residual làm vòng sửa của I-C1, tối đa 2 vòng |
| B4 | Manual-mask path (rect/ellipse phủ cả bubble) + #28 | Arms: hiện tại / clip-to-ink (manual mask ∩ dilate(letter_mask)) / protect-only | Census M02 = 6 + gate3 manual + Star lát 2/49/51/68 | Survival viền, Δghost | Nhận clip-to-ink nếu surv → 1,0 trên M02 và Δghost ≤ 0; khi đó rectangle-painting bị xoá, #28 giữ làm barrier |
| B5 | #1 S0 từng lượt (leave-one-pass-out) | Rig Kiuyha monkeypatch (tiền lệ `kiuyha-ablation`) | GT604 + P0 lost/FP (D01 94, D02 36 entry) | Lost dialogue, FP hard-negative, t_detect | Xoá 1 lượt nếu lost Δ = 0, FP không tăng, t_detect giảm |
| B6 | #19 edge_fragments, #20 plate, #8 local-ink, #3 braille, #4 white-display | Rig CTD Tier-1/2 arms (tiền lệ có sẵn) | #19: strip cắt mép G1–G7 + census M03 20; #20: M06 3 + CL03 5 (hộp đen); #3/#4: P0 SFX 135 + display cases; #8: seed-rỗng nền phẳng | Fire count, seed0/collapse, ghost/halo | Xoá nếu fire > 0 trên subset đúng stratum mà Δ = 0 mọi metric (tiền lệ halo-expand), hoặc fire = 0 trên subset đó. #3/#4: phép đo này chốt mâu thuẫn F2-inert vs T2-GIỮ |
| B7 | Render #47 (nhánh 1-attempt khi has_outline), #50 collision repair, #51 chambers/size-bands | Rig render offline trên artifact đã có (re-baseline sau Zero-Font `20c54564b`) | Census R01 9 + R02 10 + R03 7 + R04 1 + R05 2 + R06 2; I-R3 21; I-T2 5 | Overset/undersized/duplicate count, fire count của repair, eye trên ca lật trạng thái | Xoá branch nếu Δ = 0; giữ nếu cứu ≥ 1 case và hại 0 case. Nhánh 1-attempt: thử multi-attempt trên R01 subset |
| B8 | #44 Seam dedup | Arm seam-off trên manifest đã có | Ca seam-mirror thật (slice-boundary) tách khỏi T03 4 ca non-seam | Duplicate count, fire count | Xoá nếu fire = 0 trên seam subset thật; giữ nếu cứu ≥ 1 ca seam. Họ nhân đôi chính (T03) thuộc I-T2, không thuộc cơ chế này |
| B9 | #36 Hybrid + A2 harmonize | Settings `hybrid_auto` on/off (rig, API mock/recorded — không gọi API trả phí trong leg đo: dùng artifact API đã ghi hoặc LaMa-smudge subset làm proxy, ghi rõ giới hạn) | CL04 5 + smudge cases (Busybody Hayai-smudge, census) | Ghost/smudge score, art_grad_ratio | Xoá #36 (+A2) nếu không thắng LaMa-only; giữ nếu thắng — user chốt (A3) |

### (c) Chưa có flag → thêm flag trước, số lịch sử làm prior

Các cơ chế dưới đây đều có arm lịch sử trong rig cũ (monkeypatch), nhưng rig cũ đo trên pin/model cũ (CTD champion `phe_hn06v2_s0` + appcopy pin; Kiuyha dm5-s2). Production hiện tại: CTD V2 combo `e24c2d17`, Kiuyha nextleg s2-epoch4+F2, LaMa winner opset18 + DM10G. **Số lịch sử là prior, không tự chuyển** — mỗi cơ chế cần 1 arm registry re-confirm trên production pin trước khi quyết xoá/giữ vĩnh viễn. Flag đề xuất (thêm trong commit consolidated, mặc định = hành vi hiện tại):

| Cơ chế | Flag đề xuất | Prior lịch sử | Registry subset re-confirm | Kỳ vọng |
|---|---|---|---|---|
| #15 fusion từng nhánh (0.5×/0.25×/1.5×) | `MANGA_CTD_PROB_BRANCHES` | Tier-1 GIỮ mọi nhánh (collapse khi tắt) | P0 367 theo stratum | Giữ; chỉ re-confirm transfer |
| #16 faint, #17 grow (reach/outline), #18 fringe | `MANGA_CTD_FAINT/GROW/FRINGE` | Tier-1/2 GIỮ (halo +21,6% / +8,9% / mất "Nooo!!") | P0 glow 40 + SFX 135 | Giữ; grow là nút thắt hình dạng — thay bằng model mạnh hơn (D6) mới xoá được |
| #23 repair, #24 adaptive dilate | `MANGA_MASK_REPAIR/DILATE` | T2-16 GIỮ (ghost +1279 / halo +18394 khi tắt) | Chapter 367 + P0 flat/glow | Giữ; re-confirm phía manga (kênh viền app-only) |
| #5 rotated, #6 opponent, #7 enhanced | `MANGA_MASK_PROBES` (từng probe) | T2-2/3/4 GIỮ (collapse/mất glyph khi tắt) | P0 SFX 135 + nền tối/màu cases | Giữ |
| #2 union, #12 split/clamp | `MANGA_DETECT_UNION/SPLIT/CLAMP` | Split GIỮ (mất 8 alive), clamp load-bearing, union contract | GT604 + P0 D01/D02 | Giữ; union-off chỉ để đo giá overshoot |
| #30 smart-fill routing, #31 screentone | `force_lama` toàn cục cho rig (param đã có) | D2: tắt → chất lượng Δ=0, time +12% (speed layer); D4 screentone GIỮ | M06/CL03 hộp đen (routing sai) + screentone 22 | Giữ #31; #30 giữ làm speed layer, sửa routing hộp đen bằng I-C2 verify thay vì xoá |
| #34 refine | `MANGA_LAMA_REFINE` | A1 KHÔI PHỤC (W−L −4 khi tắt), time +10,6% | Hole lớn textured (Wudang hard-20 + registry CL04) | Giữ; đo fire rate để siết cổng (OPEN cũ) |
| #29 preserve | — (không xoá) | Contract chính sách | T04/T05/CL05 audit phân loại | Giữ; lỗi nằm ở phân loại, sửa bằng I-M3/I-T3 |
| #45 proposal re-inpaint | — (sửa, không xoá) | Fire/fail chưa đo; caller nuốt lỗi | Deferred-có-dịch cases (gắn kênh 49 bubble app_ghost ≥ 99) | Giữ cơ chế, bỏ nuốt lỗi (log + blocker), gắn I-J1 |
| F2 cross-group NMS (#14 VERIFY, ngoài 37) | Env threshold đã có `MANGA_KIUYHA_F2_ALLNMS_*` | F2 là cấu hình chốt (lost 14/331) | GT604 | Sweep threshold nếu cần; không xoá cơ chế |

---

## 5. Ứng viên xoá — số gánh, rủi ro, điều kiện (tổng hợp)

| Ứng viên | Số gánh hiện tại (cứu / hại) | Rủi ro khi xoá | Điều kiện xoá an toàn |
|---|---|---|---|
| #41 CLEAN_REVIEW_PROMPT | Cứu 0 (không caller) / hại 0 | ≈ 0 | Grep 0 caller (đã có) → xoá ngay trong commit consolidated |
| X3 tone/grain API harmonize | Cứu chưa đo (API path) / hại đã đo trên LaMa path (ghost W51/L8 khi tắt) | Mất khớp tone cho API crop nếu hybrid giữ | B9 Δ ≤ 0, hoặc xoá cùng #36 |
| #36 Hybrid AI rescue | Cứu 0 đã đo / hại 0 khi tắt (chi phí 0) | Xoá tính năng opt-in của user | B9 không thắng + user chốt |
| #33 Legacy rim rollback | Cứu: là đường lui khi DM10G=0 / hại: chặn slice glow (Phase 2a) | Mất rollback nếu DM10G bệnh mới | B2 pass trên registry |
| Trim feather branch | Cứu Δ=0 ở pad48 / hại 0 | Manual crop rộng chưa đo | B4 arm Δ=0 |
| #27 Manga trim (gate inside_share) | Cứu chưa đo riêng / hại: gate loại đúng ca text-dính-viền cần trim nhất (bài học Star 24/68); manga app-only border damage 22/24 | Nếu trim đang cứu ca mà #25 clamp không phủ (mask ở tầng box trước build_mask), xoá làm viền manga tệ thêm | B1 arm ON-trừ-trim: hỏng viền ≤ ON và ghost không tệ hơn |
| Manual rectangle-painting (thay bằng clip-to-ink) | Cứu: vẽ tay cứu box detector miss / hại: M02 6 ca, survival tới 0,066 | Clip-to-ink có thể hụt glyph mà CTD cũng hụt (manual mask tồn tại vì detector miss) | B4: surv → 1,0 trên M02 và ghost Δ ≤ 0; giữ #28 barrier |
| #37 Leftover loop dạng hiện tại | Cứu: blocked 32→30 (metric still_reads) / hại: H4 re-clean support-cũ +0,45 (4/14), trần recall 0,235, wall +1–3 inpaint/box | Bỏ loop mà chưa có residual-arm thay thế → ghost còn đọc được lọt render | B3: residual-arm thắng hoặc passes0 ≈ passes3 trên ghost paired; vòng sửa I-C1 thay thế đã registry-green |
| #19 edge_fragments | Cứu: fire 0/604 (chưa đo đúng stratum) / hại 0 | Chữ cắt mép slice thật mất đường cứu | B6 trên strip-edge subset: fire=0 hoặc Δ=0 |
| #20 plate | Cứu: fire 3/60, Δ≈0 / hại 0 | Plate lớn/sáng vốn đã bị reject — xoá ít đổi | B6 trên hộp đen/plate subset: Δ=0 |
| #3 braille / #4 white-display | Cứu: T2 chặn art-box, mask +225k khi tắt #4 / hại: F2 inert (đo trên nền khác) | UI/display stratum mất đường cứu | B6 chốt mâu thuẫn trên display subset |
| #44 seam dedup | Cứu chưa đo / hại 0 đã đo; không chạm T03 | Seam-mirror duplicate quay lại nếu có ca thật | B8 fire=0 trên seam subset |
| #47 nhánh 1-attempt (has_outline) | Cứu: tránh thu nhỏ oan? chưa đo / hại: R01 overset 9 ca fit theo region rộng | Multi-attempt có thể thu chữ nhỏ oan (R02) | B7: multi-attempt giảm R01 mà không tăng R02 |
| #50 collision repair, #51 chambers | Cứu chưa đo (fire rate chưa có) / hại: repair dời chữ lên art (không guard art), budget 12s cắt retry | Mất thoại do skipped_collision quay lại | B7 fire/ cứu/hại từng ca; xoá nếu cứu 0 |

**Giữ lại (số gánh đã chứng minh, không đưa vào diện xoá):** #15, #16, #17, #18 (Tier-1/2 collapse/halo khi tắt), #23, #24 (ghost/halo tăng khi tắt), #25, #26, #28 (gate viền 9→0, 6→0 — giữ tới khi I-M1 thay thế registry-green), #5, #7, #12, #13 (collapse/mất alive khi tắt), #31, #32 (gate 4/4), #34, #35-sharpness (KHÔI PHỤC trong ablation), #2, #29 (contract), #30 (speed layer, chất lượng Δ=0 khi tắt nhưng +12% time), #6 (giữ chờ mẫu UI), #45 (sửa lỗi nuốt, không xoá).

**Phát hiện ngoài danh sách rescue (chi phối số tổng):** kênh defer 49 bubble `app_ghost ≥ 99` — sửa bằng #45 đáng tin cậy + I-D2/I-T1, không phải bằng thêm rescue. Đây là lý do số gộp rescue "+4,46pp CI chứa 0" không được dùng để xoá rescue mask/clean manhwa (MLR −26,44 ghost, Star −6,71 khi loại defer).

---

## 6. Obstacles + OPEN

- **CSV không tách cơ chế:** raw-trio chỉ có arm raw/oracle/net/app gộp. Mọi số từng cơ chế trong file này hoặc từ ablation lịch sử (pin cũ — transfer gap ghi ở mục 4c) hoặc là kế hoạch đo. Không số nào bịa.
- **Trôi mốc app arm:** số app-vs-raw (viền 43 vs 28, ghost gộp) là pre-border-fix và pre-Zero-Font. B1/B7 đo lại trên HEAD hiện tại là điều kiện trước mọi quyết xoá ở hai tầng đó.
- **Metric vòng tròn:** blocked/still_reads không dùng làm metric quyết định cho #37 (cùng prob sinh mask); ghost_pct bão hoà trên nền ch124 (P0 OPEN) — B3/B6 dùng ghost paired + eye subset, registry I-C1 đã có gated-sim hurt=5 làm mốc.
- **B9 không gọi API trả phí:** hybrid ablation cần artifact API ghi sẵn hoặc proxy smudge; nếu không có artifact, B9 ghi "chưa đo được" thay vì gọi API.
- **Flag phụ cho #27** (`MANGA_HARNESS_MANGA_TRIM`) và env cho #37/#34/CTD branches chưa tồn tại — thêm flag thuộc commit consolidated sau khi registry xác nhận, leg này chỉ ghi rõ.
- **Manga routing caveat:** Aoashi/Moonlight trong raw-trio đo bằng Kiuyha manhwa nextleg; production manga route khác — số detect manga (#1/#13 phía manga) cần đo lại đúng route trong B5.
- Villainous/Kunon không paired app được (data processed mất) — registry census vẫn phủ ca của hai chapter này ở tầng defect, nhưng arm app paired thiếu; rerun cần quyết định user (OPEN cũ).
- Registry I-T2 detection FAIL (duplicate pairs trong manifest = 0 theo runner) trong khi census có T03 = 4 — B8 phải đối chiếu định nghĩa duplicate của runner với ca census trước khi kết luận #44.

**Deliverable của leg:** file này. Việc xoá thật (A1–A5, B1–B9) đi qua commit consolidated riêng sau khi các arm registry tương ứng xanh, theo nguyên tắc đóng băng rescue của user.
