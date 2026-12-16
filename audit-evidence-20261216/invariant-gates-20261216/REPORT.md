# 3 NGUYÊN TẮC CỨNG — Triển khai (2026-12-16)

Lệnh user 2026-12-16 15:16 +07. Nền nghiên cứu: `~/workspace/safety-net-design-20261216/REPORT.md`.

## Headline

Cả 3 nguyên tắc đã thành hiện thực đo được, **chưa push** (chờ lệnh user):

1. **Defect Registry offline chạy 1,22 giây**: 1.519 ca từ 4 nguồn, census khớp 139/139. Registry chứng minh I-M1 bắt hỏng viền 42/42 (FN=0, FP=0) và phơi bày 40 trang stale-render còn sống trong artifact hiện tại — đúng bệnh I-J1 sinh ra để chặn.
2. **5 cổng bất biến đã cài vào app**, một commit consolidated `6874b5a32` trên branch `invariant-gates` (worktree `~/workspace/main-fresh-wt`), nền `77d5226d8` (bubble-border fix đã push lên main 15:20 +07). 27/27 test invariant pass (coordinator chạy lại độc lập: 27 passed, 9,73s). Wall-cost **+12,7%** (ngân sách ≤+25%).
3. **Rescue freeze có hiệu lực**: không heuristic vá theo kiểu truyện nào được thêm. Kiểm kê 37 RESCUE xong; ứng viên xoá-ngay và kế hoạch ablation B1–B9 kèm ngưỡng giữ/xoá đã đăng ký trước (`RESCUE-ABLATION.md`). Chưa xoá code rescue nào trong leg này ngoài việc thay vòng leftover mask-cũ bằng vòng residual-gated của I-C1 (đúng thiết kế cổng, không phải vá).

Phát hiện trong lúc cài (đã sửa trong phạm vi cổng): manual-mask path ở `pipeline_masks.py` trước đây **không có border protect** (lỗ I-M1 thật); cổng `any()` ở manga path nuốt `clamp_compact_bubbles`; band viền cũ chỉ phủ 36% rim trên fixture ellipse (2263/6362 px) — bản mới phủ 6362/6362.

## Registry (số ca, pass/fail, thời gian chạy)

Build bằng script từ nguồn (`build_registry.py`, 0,27s), runner `run_registry.py` chạy **1,22s**, không model nặng, không chapter thật, không LLM trả phí. Coordinator chạy lại runner độc lập: số khớp.

- Tổng **1.519 entry**: P0=367, census=163 (139 primary khớp công bố + 24 occurrence phụ), raw-trio=914 (510 bubble + 404 slice), gate=75. Ground-truth: hỏng=1.021, sạch/control=498.
- Theo invariant kỳ vọng: I-C1=712, I-M1=425, I-R3=21, I-T2=5, I-J1=1; ngoài phạm vi 5 cổng=659 (mỗi ca kèm lý do: detect miss, chính sách SFX/credits, dịch sai, font, hạ tầng — lưới bắt và chặn xuất bản, không tự sửa các class này).

| Invariant | Detection (bắt defect đã biết) | App state (defect còn trong artifact) | Số chính |
|---|---|---|---|
| I-M1 | **PASS** | **PASS** | P0 mask∩rim>0 dự báo hỏng viền 42/42 FN=0 FP=0; ngưỡng vật chất tái lập 37/37; sau fix surv_new=1.0 toàn bộ gate+gate3, gate_extended 22/22. Đánh đổi ghost tăng >0,01 ở 8 box gate + 2 box gate3 (nặng nhất slice 32: 0,003→0,163) |
| I-C1 | **PASS** (mô phỏng) | Cần app-gate test | Ghost P0: raw 55,86 → blind-net 33,16; blind-net hại 40/194 ca, mô phỏng residual-gated giảm hại còn 5 (proxy giới hạn: repair chính là blind-net, không mô phỏng được pixel-level từ CSV). Chapter: app cũ hại 128 vs giúp 54 bubble, hại 13 bubble raw-clean |
| I-T2 | PARTIAL | FAIL | 23 cặp trùng trong manifest hiện tại (16 object rỗng stale trùng region + 7 cặp text trùng kề nhau); cụm Moonlight R04 bắt được; Star 41/MLR 53 không còn trong manifest sau sửa viền → cần fixture gốc. Cổng I-T2 trong app có test mô phỏng 2 ca này |
| I-R3 | Cần app-gate test | Cần app-gate test | Manifest không có trường overset/restore (quét keyword=0); restore-signature (translation==ocr_text)=0. Cổng I-R3 nay ghi `render_blockers` vào manifest — registry đo trực tiếp được từ lần chạy sau |
| I-J1 | **PASS** | FAIL | **40 trang clean_revision > render_revision** còn trong artifact 4 chapter (Star 22/74, Moonlight 10/17, Aoashi 6/19, MLR 2/57), tất cả kèm rendered=true (output stale). Đây là trạng thái trước cổng; cổng I-J1 trong app cấm finish ở trạng thái này |

**FP trên ca sạch (498 control):** I-M1 FP thật=0 (4/84 ca gắn cờ đều mất viền nhẹ thật, raw_surv 0,9618–0,9995). I-C1: blind-net chạm ca sạch P0=0 theo cấu trúc; FP thật ở chapter là app cũ hại 13 bubble raw-clean — chính là hành vi I-C1 cấm (vùng sạch cấm đụng). I-T2: cặp chồng nhau hợp lệ không bị gắn cờ (Star 1, MLR 1). Slice sạch: raw 134 / net 152 / app 44 trên 404 lát.

Eye-check coordinator (full-res): Star p67 sau fix — viền bubble gai nguyên vẹn toàn chu vi, ruột trắng thuần, 0 ghost đọc được (`gate2_star_p67.jpg`).

File: `registry.json`, `registry_result.json`, `RESULTS.md`, `REGISTRY.md`, `build_registry.py`, `run_registry.py` (cùng thư mục này). Registry chưa cài vào repo; đề xuất đường dẫn khi tích hợp: `tools/defect_registry/` + gate CI chạy runner (1,2s) trên mọi PR chạm app.

## 5 cổng (cài ở đâu, số bắt được, wall-cost)

Commit `6874b5a32d806aad81c688277058a5ac97d2cb79` — 22 files, +1926/−286 (12 file app, 5 test invariant mới, 5 test cũ chuyển semantics). Branch `invariant-gates`, nền `77d5226d8`. Main live hiện ở `c03b719ae` (1 commit ZeroFont perf phía trước, chưa có object local) — khi push cần rebase 1 commit này lên, chú ý test stub `test_ai_render_restore.py`/`test_repaint_original_context.py`.

- **I-M1 — mask∩viền=0 trước clean.** `app/detector/mask_builder.py`: viết lại `bubble_border_band` (contrast hai phía + geodesic từ ring-ink, phủ 6362/6362 px rim fixture), thêm `manual_mask_protect_mask()`, `clip_mask_to_bubble_borders()`, `mask_border_intersection()`; tính toán crop vào bbox+margin (kết quả giống hệt, nhanh hơn). `app/page_processing.py`: manual-mask qua clip, `inpaint_opts` luôn lấy profile kwargs (bỏ cổng `any()` nuốt clamp ở manga). `app/pipeline_masks.py`: manual passes nay có protect + truyền `protect_mask` (trước đây không có). `app/ai_mode/chapter_flow.py`: truyền profile kwargs. Rollback: `MANGA_HARNESS_BUBBLE_RIM_GUARD=0`. Registry: bắt 42/42, app state PASS.
- **I-C1 — residual-gated.** `app/inpaint/cleanup_verification.py`: `residual_ink_mask()` (tín hiệu pixel độc lập CTD prob, component ≥4px, ngưỡng 12px/3%) + `residual_gated_reclean_boxes()` (mask = residual đo được, không dùng mask cũ; clip I-M1 sau re-mask). `app/page_processing.py`: vòng leftover 3→2 vòng, chỉ re-clean khi có residual thật, vùng sạch không sinh box. Registry mô phỏng: ca bị hại 40→5.
- **I-T2 — no duplicate.** `app/ai_mode/seams.py`: `enforce_overlap_text_invariant()` (IoU>0 hoặc cùng bubble; exact/tail-dup gồm token lặp HAHAHAHA; loser nhận disposition `i_t2_*_duplicate` + keeper hấp thụ geometry). `app/ai_mode/job_seams.py` gọi cổng trong `_sync_seams`. Test mô phỏng MLR duplicate + Star HAHAHAHA split pass.
- **I-R3 — fit fail → blocker.** `app/manifest_utils.py`: `record_render_fit_blockers()`/`clear_render_fit_blockers()`. `app/routers/render_commit.py`, `app/ai_mode/job_rendering.py` (bỏ vòng restore-repaint, render một lần + ghi blocker), `app/routers/export.py` (`restored_regions=0`, snapshot export raise 409 khi có gate blocker trừ force). Caller preserve chủ đích (art-preserve, postprocess tool) giữ nguyên — ngoài scope.
- **I-J1 — finish gate + manifest retry.** `app/manifest_utils.py`: `stamp_render_revision()`, `finish_blockers()` (render_stale/process_required/render_fit/stage_count_mismatch), `enforce_finish_gate()` (re-render trang stale đúng 1 vòng). `app/ai_mode/job_rendering.py`/`job.py`: finish chạy gate, job có blocker → `completed_with_blockers`. Manifest write: retry 3 lần, JSON rút gọn khi ENOSPC 28/EDQUOT 122, fsync; thất bại hẳn → ghi `translations_checkpoint.json` tách riêng rồi raise lỗi gốc; load fallback .bak merge checkpoint.

**Wall-cost** (fixture 4 trang 800×1200 ×30 vòng, cùng input baseline): core cũ 30,7s → core mới 18,1s (−41%, crop band thắng chi phí contrast) → core + 5 cổng (worst-case residual gate 2 lần/trang) 34,6s = **+12,7%** so baseline, trong ngân sách ≤+25%. Cổng mới ≈0,14s/trang worst-case.

## Ablation rescue (xoá gì, giữ gì, số)

Chi tiết: `RESCUE-ABLATION.md`. Kiểm kê: 37 RESCUE còn sống (detect 10, CTD mask 6, lắp mask 7, clean 7, hậu-clean/job 4, render 3). Flag tắt ngay được: 7 cơ chế/3 công tắc (họ viền `MANGA_HARNESS_BUBBLE_RIM_GUARD`, DM10G `MANGA_LAMA_DM10G`, hybrid `hybrid_auto` mặc định tắt). 29 cơ chế còn lại là const/knob — cần flag mới hoặc rig monkeypatch trước khi ablation.

Số tách kênh từ raw-trio CSV (loại 143 preserve): rescue tổng +4,46pp CI [−0,89, +9,82] chứa 0, nhưng hại ghost gộp nằm ở **defer** chứ không ở rescue: 49/367 bubble app không clean do defer; loại 49 ca này Δghost = −4,90 (tốt hơn 40/tệ hơn 11). Kênh viền pre-fix: hỏng viền thô 28/app 43/net 14 trên 303 bubble; app-only damage 24, manga chiếm 22, Star 0 → hại sinh ở lắp mask phía manga (đúng chỗ I-M1 vừa sửa).

- **Xoá ngay (rủi ro ≈0, chờ commit dọn dẹp sau registry-green):** #41 `CLEAN_REVIEW_PROMPT` (0 caller toàn repo); X3 tone/grain trên API harmonize path (LaMa path đã chứng minh hại: tắt tone+grain ghost W51/L8); #33 legacy rim rollback (chỉ chạy khi DM10G=0, hành vi đã biết tệ) sau B2 pass; trim feather branch (Δ=0 mọi metric, 2 lần chứng minh).
- **Ba ứng viên hại ưu tiên thay thế bằng cổng:** #27 manga trim gate `inside_share<0,72` (đúng bệnh Star 24/68; manga app-only border damage 22/24) → dựa #25 clamp của I-M1; manual rectangle-painting (M02: 6 ca, survival tới 0,066) → clip-to-ink, giữ #28 barrier; #37 leftover re-mask kẹp support cũ (H4: mask cũ +0,45 hại 4/14) → **đã thay bằng vòng residual-gated I-C1 trong commit này**.
- **Ablation tiếp B1–B9** (ngưỡng giữ/xoá đăng ký trước trong RESCUE-ABLATION.md mục 4): B1 họ viền 3 arm trên gate 75 + I-M1 425 ca; B2 DM10G on/off trên glow 40; B3 leftover 0/1/3/residual; B4 manual clip-to-ink trên M02; B5 S0 leave-one-pass-out; B6 CTD branches theo stratum; B7 render re-baseline sau Zero-Font; B8 seam #44; B9 hybrid/harmonize (không gọi API trả phí). Điều kiện tiên quyết: B1/B7 đo lại trên nền sau-fix (số app-vs-raw hiện là pre-border-fix, pre-Zero-Font).
- **Giữ lại (số gánh):** #15 fusion (tắt: seed0 +19/+8, collapse 30 glyph), #16 faint (halo +21,6% khi tắt), #17 grow, #18 fringe, #23 repair (ghost +1279 khi tắt), #24 dilate (halo +18394), #25/#26/#28 họ viền (gate 9→0, 6→0 — giữ tới khi I-M1 thay thế registry-green qua B1), #5/#7/#12/#13, #31 screentone, #32 DM10G (gate 4/4, ghost −0,905), #34 refine, #35 sharpness, #30 smart-fill (speed: tắt +12% time, chất lượng Δ=0), #2/#29 contract, #45.

## Tests

- 27 test invariant mới (`test_invariant_m1/c1/t2/r3/j1.py`): **27/27 pass** (coordinator chạy lại độc lập).
- Toàn vùng chạm (34 file: mask/inpaint/seam/render/jobs/manifest/export): **357 passed, 5 failed**. Cả 5 failure là baseline có sẵn trên `19cb82b87` (verify bằng stash + chạy lại, fail y hệt): narration font unify (Zero-Font), repaint preserve-boxes (CTD trên ảnh phẳng), render identity pins, caption shrink, dialogue style flip. Không failure nào thuộc 5 cổng.
- Registry runner: 1,22s, số khớp khi chạy lại. Ca sạch control không bị phá: I-M1 FP=0, I-T2 không gắn cờ cặp hợp lệ.

## Obstacles + OPEN items

- **OPEN-1 (tích hợp/push):** commit `6874b5a32` nằm trên `77d5226d8`; main live đã ở `c03b719ae`. Push cần rebase 1 commit lên main mới + chạy lại test vùng chạm. Chưa push theo lệnh giữ quyền duyệt của user.
- **OPEN-2 (I-R3 đo trực tiếp):** registry chưa đo được I-R3 trên artifact cũ (manifest thiếu trường overset). Cổng nay ghi `render_blockers` — lần chạy job tiếp theo registry đo được. App-gate test đã phủ semantics blocker.
- **OPEN-3 (I-C1 verdict thật):** proxy registry chứng minh cổng residual giảm ca bị hại (40→5), chưa chứng minh chất lượng repair pixel-level. Verdict thật cần đo trên rig residual-gated (G1 của safety-net) hoặc job thật đầu tiên qua cổng — registry là thước kiểm chứng.
- **OPEN-4 (I-T2 fixture):** Star 41/MLR 53 không còn trong manifest hiện tại; detection 2 ca này xác nhận bằng test mô phỏng, chưa bằng fixture gốc. Nên đóng băng manifest gốc vào registry khi có chapter mới.
- **OPEN-5 (ablation B1–B9):** xoá rescue thật chờ số B1–B9 trên registry; 29 cơ chế cần flag mới trước khi ablation (thêm flag thuộc commit dọn dẹp sau, không thêm heuristic).
- **OPEN-6 (defer 49 bubble):** phát hiện ngoài danh sách rescue — defer/authorization chi phối số tổng; sửa bằng #45 + invariant detect/translate (ngoài 5 cổng tối giản), không phải thêm rescue.
- **OPEN-7:** 5 test baseline fail có sẵn (Zero-Font/CTD phẳng) — leg riêng nếu muốn sửa, không thuộc 5 cổng.
- **OPEN-8:** `RENDER_RESTORE_ATTEMPTS` còn trong `job.py` (hằng public, test còn tham chiếu) — vô hại, xoá ở leg dọn dẹp.
- **OPEN-9:** registry chưa cài vào repo/CI. Đề xuất: `tools/defect_registry/` + CI gate chạy runner 1,2s; mọi thay đổi code/model phải giữ registry xanh mới chạy chapter thật (nguyên tắc 3).

## Nguồn

- Registry + runner + kết quả: thư mục này (`registry.json`, `registry_result.json`, `RESULTS.md`, `REGISTRY.md`, `RESCUE-ABLATION.md`)
- Commit: `6874b5a32` branch `invariant-gates`, worktree `~/workspace/main-fresh-wt`
- Nghiên cứu nền: `~/workspace/safety-net-design-20261216/REPORT.md`
