# Rig hooks — 3 thí nghiệm harness đo được (baseline vs harness, cùng input/metric)

- Repo: `tuantran00541-spec/manga-translator`, main `13eda218a` (xác minh qua `gh api .../commits/main`).
- Phương pháp: đọc code qua `gh api` (contents/search/run list/release list). Không checkout worktree mới, không sửa code.
- Ngày: 2026-12-15.

## 0. Bản đồ rig hiện có (điểm xuất phát của cả 3 thí nghiệm)

| Rig | File chính | Input | Metric sẵn có | Workflow / thời gian thật |
|---|---|---|---|---|
| CTD A1 e2e | `tools/ctd-a1-e2e/e2e_rig.py` (312 dòng) + `appcopy/` pin (ctd_mask md5 `06117f9a…`, REACH_ROUNDS=0) | 604 box Kiuyha k2dark-s2 cố định; prob cache theo component (champ `phe_hn06v2_s0`, v3 `glow_hn06v3_s0`); LaMa stack `lama-stack-a125-b2.onnx` | `seed_px`, `grown_px`, `seed0`, rescued/suppressed; merge verify gate totals (champ chapters grown 13,703,708 / seed0 15; v3+A1 11,983,987 / 13…) | `ctd-a1-e2e.yml`, matrix 3 config × 4 chapter = 12 cell, timeout 300′/cell; run thành công gần nhất **9.8′ wall** (12 cell song song) |
| Kiuyha F2 e2e | `tools/kiuyha-f2-e2e/e2e_gate_rig.py` (366 dòng) + `run_ablation.py` (Gates monkeypatch) | Slice thật 4 chapter; GT `gt604.json` (wudang 192, sm 118, kowloon 114, ch124 180); CTD champ live; LaMa stack | **lost_dialogue, seed0_text/art, partial, mask_ghost_px, ghost_risk (ghost_v3), cover_retained, t_detect/t_ctd/t_clean** | `kiuyha-f2-e2e.yml`, APP_REF pin `f4f39e792`; run full gần nhất **33.7′ wall** (8 cell) |
| Hayai eval | `train/hayai-bulk/eval_full.py` + `app_gates.py` (713 dòng) + `eval.py` | ckpt `.pt` → export ONNX trong run; eval_cases vendored (screentone s40/s80…); slices_pkg Wudang 102 + ch124 46 | raw MAE s40/s80 (ft2: 28.79/29.09), val MAE, app MAE pad48/160 (ft2: 25.83/28.77), **ghost_pct/resid_mean/fringe_pct/art_grad_ratio/fill_dev** | `hayai-bulk-train.yml` (train+eval cùng run, 46′ wall cho leg gần nhất; eval-only mode có sẵn) |
| LaMa gate | `tools/lama-github-train/eval_gate.py` (torch rig, 1088 dòng) + pkg `pkg-code-x3.zip` trong release `lama-ablation-assets` (rig chapter, **code không nằm trong repo tree**) | synth cases + LO09 + Wudang 5 case (vendored `tools/lama-github-train/eval_cases/`); chapter gate: Wudang 102 saved-mask + ch124 46 fresh-detect | synth MAE/pt_mae/fft, **template_corr + dark_frac** (gate: s40 < GATE_S40 và LO09 \|t\| ≤ GATE_TCORR), ghost/fringe/leftover/wall | `lama-nextleg-gate.yml` **5–6.5′ wall** (8 shard), `lama-ablation-eval.yml` 2.6–24′ |

Release assets liên quan (đã xác minh tồn tại): `ctd-eval-v1`, `ctd-a1-e2e-assets`, `kiuyha-f2-e2e-assets` (`kiuyha-f2-appcopy.zip`), `kiuyha-ablation-assets`, `lama-ablation-assets`, `lama-glow-surgery-v1`, `hayai-eval-v1`, `hayai-crop160-ch124-v1`, `models-v1` (chỉ có `ctd_seg.onnx` 100MB + `lama-winner-a125-opset18.onnx` 206MB — **không có Hayai ONNX production**).

---

## 1. CTD verifier loop — mask tự kiểm tra glyph-core coverage rồi retry

### 1.1 Mask sinh ra ở đâu (chuỗi chính xác)

Hai bản `ctd_mask.py` khác nhau — điểm này quyết định tính hợp lệ của thí nghiệm:

- **Bản pin trong rig** `tools/ctd-a1-e2e/appcopy/app/detector/ctd_mask.py` (577 dòng): `letter_mask(image, box, with_letters)` L545 → `_reach_cut_letters` L403 (prob → seed, vòng mở rộng rect khi seed chạm biên, `_cut`/`_chained`; **REACH_ROUNDS=0 nên vòng này tắt**) → `_faint_letters` L438 (prob > FAINT=0.12, gần seed, size ≤ 2×text_size) → `_line_art` L460 (xoá seed component trùng line-art) → `text_size` → `grow(crop, seed, bg, size*REACH)` L260 (Lab distance tới bg centres + smooth spread + `_fringe`) → `_edge_fragments` → `_plate`.
- **Bản main hiện tại** `app/detector/ctd_mask.py` (336 dòng): `letter_mask` L305 đơn giản hơn — pad cố định `min(48, max(8, h*PAD_SHARE))`, `probability(crop)` → `seed = _faint_letters(prob > THRESHOLD, prob)` → `grow` → `_edge_fragments` → `_plate`. **Không còn `_reach_cut_letters` và `_line_art`** (đã bị restructure gỡ). Knobs (`appcopy/app/knobs.py`): `mask.ink_threshold=0.3`, `mask.pad_share=0.25`, `mask.reach=1.0`, `mask.reach_rounds=0`, `mask.ring=6`, `mask.left_share=0.004`.

Trong rig, mask không đi qua `letter_mask` mà qua cache: `Rig.box_data` nạp `cache/<model>/box_XXXX.npz` (component probs theo scale `s1.0/s1.5/s0.5/s0.25` + `branch` + `first` rect), `Rig.merged_prob` L106 ghép theo branch (strip/strip15/huge/clear/midlarge/small15 qua `_merge_coarse_prob`), `Rig.final_seed` L140: `temp(pm,T)` → `p>thr` → `_faint_letters` → `_line_art` → suppressor S3 → rescue Rb khi seed rỗng; `Rig.grown_from_seed` L170: `text_size` → `grow` → `_edge_fragments` → `_plate`. Clean: `make_inpainter` L189 ép `force_lama=True`, `Inpainter.inpaint` với `BubbleBox(rect=first, mask=grown)`.

### 1.2 Metric hiện có tính thế nào

- Rig CTD A1 chỉ có proxy mask: `seed0` = box có `seed_px==0` (mất chữ hoàn toàn ở tầng seed), `grown_px` tổng (phình mask), rescued/suppressed count. **Chưa có lost-dialogue/residue thật trong rig này** — chúng nằm ở rig Kiuyha F2:
  - `lost_dialogue` (`e2e_gate_rig.py` L293–294): GT dialogue/narration có `cover_frac < 0.5` **hoặc** pred khớp nhất có `seed_px==0`. `cover_frac` L59: diện tích GT được union các pred phủ.
  - `mask_ghost_px` L287–292: pixel "ink" trong GT box (`|gray − median| > 40`) **không** nằm trong grown union → residue ở tầng mask (chữ sẽ còn sót sau clean vì không bị mask).
  - `ghost_risk` L80–110 (ghost_v3, sau clean): `edge_tcorr > 0.15` hoặc (`|tcorr| > 0.3` và `residual > 0.5`) trên grown mask.
- "Swelling" chưa có metric tên đó trong 2 rig trên (chỉ có trong `tools/ctd-distill/eval_distill.py` / `ctd-v4-twoheads`). Proxy dùng được ngay: `grown_px / seed_px` theo box + Δgrown so với baseline cùng box; và guard cứng: grown tăng phải trả bằng mask_ghost giảm.

### 1.3 Verifier khả thi (không cần model mới)

Ba tín hiệu đã có sẵn trong code, rẻ:

1. **Glyph-core coverage (chính)**: core = `p > CORE (0.8)` (hằng số sẵn trong ctd_mask, cũng là `core_frac` trong `feats2` của rig). `coverage = |core ∩ grown| / |core|`. Grown ⊇ seed theo cấu tạo nên coverage của seed gần 1; phần hụt thật nằm ở (a) seed0, (b) component prob trung bình (0.12–0.3) bị `_faint_letters` bỏ vì xa seed, (c) component bị `_line_art`/suppressor xoá nhầm. Verifier đúng nghĩa: liệt kê **component của `pm > FAINT` không giao grown** (uncovered components), chấm từng component bằng chính `feats2` sẵn có (area, mean_p, core_frac, grad_frac) — component "glyph-like" (area ≥ 30, grad_frac ≥ 0.10 — đúng ngưỡng rescue Rb) mà không được phủ = fail.
2. **Ink độc lập với CTD prob**: `ink_mask.flat_background_ink` / `_foreground_ink` (dùng trong `cleanup_verification.retained_source_ink_stats`: ink = foreground, retained = `delta ≤ 8` sau clean). Dùng làm verifier chéo: ink component trong box không giao grown (dilate nhẹ) = residue dự báo. Đây là tín hiệu không phụ thuộc prob nên bắt được cả ca CTD mù hoàn toàn.
3. **Sau clean**: `ctd_mask.still_reads(clean, box)` L571/330 (`_prob > THRESHOLD`, ngưỡng `max(40, LEFT_SHARE*size)`) — verifier hậu kiểm đã chạy production qua `leftover_boxes`.

### 1.4 Retry thao tác cụ thể — xếp theo chi phí tăng dần

| Retry | Thao tác | Cần CTD forward mới? | Ghi chú |
|---|---|---|---|
| R1 | Hạ thr / đổi T trên **cùng prob cache** (vd thr 0.35→0.22, hoặc T 0.75→0.6), chạy lại `_faint_letters`+`_line_art`+grow | Không | Rẻ nhất; rig đã có sẵn `temp()` + CONFIGS. Chỉ áp cho box fail verifier |
| R2 | Cộng uncovered glyph-like components vào seed rồi grow lại (union có chọn lọc, giữ suppressor cho component art-like) | Không | Đây là "rescue Rb tổng quát hoá": Rb hiện chỉ chạy khi `sp==0`; verifier loop chạy khi coverage < ngưỡng dù seed ≠ 0 |
| R3 | Tăng reach: `grow(..., size*REACH*k)`, k=1.3–1.5, hoặc dilate grown quanh uncovered comps | Không | Trị fringe/halo; rủi ro swelling — phải có budget cap Δgrown |
| R4 | Mở rộng crop context (`first` rect lớn hơn / REACH_ROUNDS>0 kiểu `_reach_cut_letters`) | **Có** — cache không có prob ngoài `first` | Cần live forward bằng ONNX trong `ctd-eval-v1` (champ) — làm được nhưng rời khỏi cache; chỉ dành cho box bị `_cut` (seed chạm biên) |

### 1.5 Hook ít dòng nhất

- **File sửa**: `tools/ctd-a1-e2e/e2e_rig.py` — thêm config `d_v3_verifier` (và `d_champ_verifier`) vào `CONFIGS`, thêm hàm `verify_and_retry(rig, b, seed, p, grown)` (~35–50 dòng) gọi giữa `final_seed` và `grown_from_seed` trong vòng lặp box của `main()` L228–240. Verifier dùng `feats2` sẵn có; retry R1+R2 tối đa 2 vòng; ghi thêm cột `verifier_fail`, `retry_rounds`, `coverage_core`, `uncovered_px` vào `per_box.csv`.
- **Không sửa** `appcopy/` (workflow verify md5 pin — sửa là fail cứng). Muốn thử trên code main hiện tại thì tạo rig biến thể import `app/` main + live `letter_mask`, nhưng mất tính so sánh với gate totals A1 — khuyến nghị giữ pin cho vòng đo đầu.
- Metric quyết định: Δseed0 (604 box), Δgrown_px, Δmask_ghost_px (cần port công thức từ `e2e_gate_rig.py` L287 vào rig này — GT box = chính 604 box cố định nên tính được ngay), ghost_risk sau clean (port `ghost_metrics` L80). Baseline = `b_v3_a1` (và `a_champ_old`) trên cùng cache.

### 1.6 Dữ liệu, thời gian, rủi ro

- Dữ liệu: release `ctd-eval-v1` (slice + 604 box + champ ONNX) + `ctd-a1-e2e-assets` (prob cache 2 model, v3 ONNX, LaMa stack, wudang_extra). Đã có sẵn trong workflow.
- Thời gian 1 cell: baseline cell hiện tại chạy trong tổng 9.8′/12 cell song song → ~5–9′/cell gồm download+clean. Verifier trên cache: không thêm CTD forward; grow lại chỉ trên box fail (ước 5–15% box) → **+5–15% thời gian mask stage**, tổng cell ~6–11′. R4 (live forward) cộng ~1 forward/box fail — vẫn nhỏ.
- Rủi ro: (1) appcopy ≠ main (thiếu `_line_art`/`_reach_cut_letters` trên main) — kết quả verifier trên pin không tự động chuyển sang production; cần vòng 2 trên main `letter_mask` trước khi đề xuất deploy. (2) Swelling: retry dễ phình grown — gate phải là "seed0/mask_ghost giảm và grown tăng ≤ X%" chứ không chỉ seed0. (3) Cache branch `huge/midlarge` ghép coarse prob — coverage tính trên `pm` đã ghép, phải dùng đúng `pm` của `merged_prob` để không tự lừa. (4) Merge job verify gate totals cố định cho 3 config cũ — config mới phải được merge job bỏ qua totals (chỉ so paired per-box).

**Khả thi: cao nhất trong 3.** Không cần asset mới, không cần forward mới cho R1–R3, hook ~50 dòng trong 1 file.

---

## 2. LaMa/Hayai cascade — Hayai clean trước, verifier chấm, fail thì LaMa clean lại

### 2.1 Hayai lấy từ đâu, gọi thế nào

- Checkpoint production ft2: `train/hayai-bulk/ft2_step4000.pt` **nằm trong repo**. ONNX sinh trong run bởi `train/hayai-bulk/export_onnx.py` (bước EXPORT của `eval_full.py`, kèm parity check). Không có Hayai ONNX trong `models-v1`.
- Adapter vào app: `train/hayai-bulk/app_gates.py` — `HayaiNoStretchWrapper` L121 (aspect-preserving → 512, replicate-pad ảnh / zero-pad mask) và `HayaiStretchWrapper` L171 (square-stretch 512, rig Wudang cũ). Cả hai expose `run(output_names, feed)` đúng giao diện ORT session: nhận `feed["image"]`/`feed["mask"]`, gọi ONNX thật với `{"img", "hole_mask"}` → output `rgb_comp`.
- `make_inpainter(onnx_path, wrapper_cls)` L204: tạo `Inpainter()` rồi thay `inp.session = wrapper`, set `LamaModelContract(dynamic=True, image→mask→inpainted, zero_to_one)`. Từ đó Hayai chạy qua **toàn bộ đường production** của `Inpainter.inpaint`.
- `run_clean(inp, detector, image, boxes)` L218: inpaint effective boxes → **leftover ×3** (`detector.leftover_boxes` → inpaint lại) — đây đã là một verifier loop sẵn có (qua `still_reads`).

### 2.2 LaMa clean gọi thế nào

`app/inpaint/lama_inpainter.py`: `Inpainter.inpaint(image, boxes)` L652 → cluster hoá (`cluster_boxes`, `split_oversized_cluster_area`) → `compute_crop_region` (padding `fill.crop_padding=48`, bản crop160 dùng 160) → `build_mask` → `_smart_paint_region(force_lama=…)` L1132 → (smart-fill/screentone/telea bị bỏ qua khi force_lama) → `_lama_fill` L1245 → `_lama_fill_single_dynamic/fixed/tiled` → `_run_lama` L1531. Model: `lama-stack-a125-b2.onnx` (release `ctd-a1-e2e-assets`), `lama-winner-a125-opset18.onnx` (release `models-v1`, production hiện tại), `lama-stack.onnx`/`lama-winner.onnx` (release `lama-ablation-assets`). Rig đều ép model bằng cách gán `li.LAMA_MODEL/LAMA_DYNAMIC_MODEL` + wrap `_smart_paint_region(force_lama=True)` (`make_inpainter` trong cả 2 rig e2e).

### 2.3 Verifier chấm clean — 3 bộ metric đã có, chọn 1 làm cổng cascade

1. **`slice_metrics` (app_gates L345)** — phù hợp nhất cho cascade theo box/region: theo từng mask component, `ink = comp & (dev_o > 40)` (dev so với median ring), `ghost = dev_c/dev_o > 0.45` → `ghost_pct`, `resid_mean`, `fringe_pct` (band trong), cộng guard hư hại art: `art_grad_ratio` (Laplacian trên non-ink), `fill_dev`, `seam_out`. Chạy được **per-box** bằng cách truyền mask của riêng box đó.
2. **ghost_v3 (`e2e_gate_rig.ghost_metrics` L80)**: nhị phân `ghost_risk` theo edge/tcorr/residual — hợp làm cổng fail/pass, đã dùng làm metric chapter.
3. **eval_gate `ghost_metrics` L261**: `template_corr` (Pearson giữa darkness của output và glyph-core template) + `dark_frac_pct` — hợp cho synth/LO09, gate cứng s40 + LO09 |t|.

Cổng cascade đề xuất: per-box `ghost_pct > τ` **hoặc** `still_reads(clean, box)` (rẻ, đã production) → fail. τ hiệu chuẩn từ phân bố baseline Hayai trên Wudang (có sẵn CSV per-slice trong artifact các leg trước).

### 2.4 Cascade cài ở đâu

Thiết kế đo được (3 arm, cùng boxes/masks):

- **Arm A (baseline Hayai)**: `run_clean(hayai_inp)` như hiện tại.
- **Arm B (baseline LaMa)**: `run_clean(lama_inp)` cùng boxes/masks.
- **Arm C (cascade)**: Hayai clean → verifier per-box → box fail được LaMa clean lại **trên crop gốc** với cùng grown mask (không clean chồng lên output Hayai để tránh tích luỹ lỗi; biến thể C2: mask dilate +4px cho box fail) → ghép lại. Metric: ghost_pct/fringe/resid ink-weighted (Wudang), MAE s40/s80 (screentone, có GT thật), art_grad_ratio/fill_dev (guard), `lama_regions` + wall time (chi phí: cascade chỉ trả LaMa cho box fail).

Hook ít dòng nhất: **file rig mới** `tools/hayai-lama-cascade/cascade_rig.py` (~120–160 dòng) tái dùng nguyên `app_gates.py` (`make_inpainter`, wrappers, `slice_metrics`, `boxes_from_rec`, `line_boxes`) và `make_inpainter` kiểu e2e cho LaMa; vòng cascade nằm trong một hàm `run_cascade(hayai_inp, lama_inp, detector, image, boxes)` thay cho `run_clean`. Dữ liệu: slices_pkg của `hayai-eval-v1` (Wudang `boxes.jsonl`+masks đã đóng gói — boxes/masks **cố định** nên 3 arm paired tuyệt đối) + screentone vendored. Workflow mới copy khung `lama-nextleg-gate.yml` (shard 4, direct-URL download, concurrency group) hoặc thêm mode vào workflow hayai eval-only.

Không cài vào pkg `pkg-code-x3.zip` của lama-nextleg (code ngoài repo, không review được diff) — chỉ dùng nó làm nguồn số baseline đối chiếu.

### 2.5 Thời gian, rủi ro

- Thời gian: lama-nextleg gate 2 arm × (Wudang 102 + ch124 46) chạy 5–6.5′ wall / 8 shard → ~5′/shard cho 2 arm. Cascade 3 arm (Hayai nhanh hơn LaMa; LaMa chỉ chạy box fail, ước 15–35% box) → **~8–14′/shard**, toàn gate ~15′ wall. Screentone gate gần như miễn phí (8 case).
- Rủi ro: (1) Hayai ONNX phải export từ `.pt` mỗi run (thêm bước export+parity ~1–2′) hoặc đóng gói ONNX ft2 vào release mới — chọn export trong run để khỏi thêm asset. (2) Adapter stretch vs nostretch cho số khác nhau — cố định **NoStretch** cho mọi arm Hayai (bản production-intended), ghi rõ trong report. (3) `split_waist_boxes` đã bị gỡ khỏi main nhưng còn được tham chiếu trong `train/hayai-bulk/app_gates.py` và các appcopy-pin/shadow (search code: 6 file) — gate ch124 của app_gates có nguy cơ vỡ trên main hiện tại; vòng đo đầu nên chạy **Wudang saved-mask + screentone** (không cần detect mới), ch124 để vòng 2 sau khi xác minh app_gates chạy được trên main `13eda218a`. (4) Rate limit: `lama-nextleg-gate.yml` ghi rõ installation secondary rate limit giết `gh release download` khi dispatch song song — dùng direct asset URL + `concurrency` group như workflow đó. (5) X3 finishing: main hiện X3 off-by-default — cả 3 arm phải cùng cấu hình finishing (tắt) để paired.

**Khả thi: cao.** Mọi mảnh (adapter, verifier, boxes cố định, 2 baseline) đã tồn tại; việc mới chỉ là vòng route per-box.

---

## 3. Kiuyha TTA/context — detect 2 scale/context-pad rồi merge

### 3.1 Detector chạy thế nào (điểm móc theo tầng)

`app/detector/kiuyha_detector.py` (2625 dòng):

- `detect(image) -> list[BubbleBox]` L2618 = `text_boxes` L2359 + metrics. `text_boxes`: `_raw_slice_boxes` → `_braille_ui_boxes` → mỗi raw box: `letter_mask(image, core, with_letters=True)` L2413 → chuỗi gate (white_display, rotated/opponent mask, glyph, anti-junk, coverage…) → `_rescue_boxes`, refine, NMS.
- `_raw_slice_boxes(image)` L1931 (tầng S0): `_coarse_boxes` (halves-plan 2 cột khi slice cao, chunking khi quá cao, spread 2 nửa khi quá rộng) + `page_boxes` (cửa sổ 400px) + `_overview_boxes` (aux model, widths 440/315/225) + `_native_aux_boxes` + `_packed_rotated_aux_boxes`; rỗng thì `_rotated_boxes` (±90°). Kết quả qua `_union_coherent` trong `detect_slice` L1954.
- `raw_boxes(image, conf)` L1628 → `_run_raw_boxes` L1593: letterbox về input cố định của ONNX (`self.fixed` từ session shape), decode `_rows`. Đây là forward YOLO duy nhất.
- Merge sẵn có: `_dedupe_raw_boxes`, `_union_coherent` L1485, `_cross_group_nms` L1514, `apply_final_nms` (boxes.py). Rig ablation đã có sẵn pattern wrap `det.detect` (allnms) và monkeypatch từng gate (`run_ablation.Gates.apply`).

### 3.2 TTA cài ở đâu — 2 lựa chọn, chọn tầng S0

- **Tầng detect (đơn giản nhất, đắt nhất)**: wrap `det.detect`: chạy detect trên ảnh gốc + ảnh pad-context (replicate-pad 96–160px quanh, box trừ offset) và/hoặc ảnh upscale 1.25× (box chia scale), merge BubbleBox bằng IoU/cover + giữ box có seed lớn hơn. Nhược: `text_boxes` chạy CTD `letter_mask` cho **mỗi** raw box ở **mỗi** pass → chi phí CTD nhân đôi, và 2 pass có thể cho mask khác nhau cho cùng box.
- **Tầng S0 (khuyến nghị)**: wrap `det._raw_slice_boxes`: chạy S0 trên ảnh gốc + ảnh pad + ảnh 1.25×, dồn raw tuples `(x1,y1,x2,y2,score)` về toạ độ gốc, để `_union_coherent`/dedupe sẵn có trong `text_boxes`/`detect_slice` merge, CTD chỉ chạy 1 lần trên box đã merge. Hook ~25–35 dòng trong `e2e_gate_rig.py` (thêm `--tta pad,scale` + wrapper), đúng pattern `Gates.apply("allnms…")` đã có. Lưu ý reset `_low_cache/_medium_aux_cache` (thread-local) giữa các pass và giữ nguyên `conf=0.25`.
- Arm đề xuất: `base` (F2 như hiện tại), `tta_pad` (+pad 128), `tta_scale` (+1.25×), `tta_both`. Model cố định: nextleg production (`models/kiuyha-tuned-nextleg.onnx` trong repo) hoặc dm5-s2 của rig — chọn 1, ghi md5.

### 3.3 Metric và chi phí thời gian đo ra sao

Rig F2 đã đo sẵn mọi thứ cần: `lost_dialogue` (cover<0.5 hoặc seed0), `seed0_text/art`, `partial_dialogue`, `n_pred` (proxy FP — TTA dễ đẻ box thừa, phải canh `seed0_art` + n_pred), `cover_retained` vs ref k2dark, `mask_ghost_px`, `ghost_risk_boxes`, và **wall time tách stage** `t_detect/t_ctd/t_clean` per-slice (`per_slice.csv`, `summary.json`). Chi phí TTA đọc trực tiếp từ Δ`t_detect` (S0 thêm 1–2 forward YOLO/slice; forward 640px CPU ~0.1–0.4s) trong khi `t_ctd` chỉ tăng theo số box merge thêm. Ngưỡng chấp nhận đề xuất: lost_dialogue giảm ≥1 box/604 **và** seed0_art không tăng, t_detect tăng ≤ 2.2×.

### 3.4 Dữ liệu, thời gian, rủi ro

- Dữ liệu: như rig F2 hiện tại — slices từ `kiuyha-ablation-assets` + `ctd-eval-v1` (champ CTD) + `ctd-a1-e2e-assets` (LaMa stack) + GT/ref trong repo (`tools/kiuyha-f2-e2e/gt604.json`, `ref_*.jsonl`).
- Thời gian: full gate 8 cell = 33.7′ wall → ~17–30′/cell (detect+CTD+clean). TTA S0 thêm ước **+25–50% t_detect** → cell ~22–40′; chạy 4 arm × 4 chapter = 16 cell song song ~35–50′ wall. Smoke `--limit 1 --gt-first` có sẵn để kiểm tra hook trước.
- Rủi ro: (1) **Pin drift**: workflow pin app `f4f39e792`, main nay `13eda218a` (detector đã qua restructure/nextleg) — TTA đo trên pin cũ chỉ kết luận cho pin cũ; muốn kết luận production phải re-pin APP_REF về main và chạy lại baseline F2 (churn anchor trong `merge_cells.py` sẽ lệch — merge verify V3 phải nới/ghi lại anchor). Đây là rủi ro lớn nhất của thí nghiệm 3. (2) S0 đã có sẵn nhiều pass phụ (overview 3 widths, page_boxes, halves) — pad-TTA có thể trùng lặp lợi ích của aux passes; arm `tta_pad` với aux tắt (`--aux off` trong run_ablation) là control cần thiết để tách hiệu ứng. (3) Pad replicate ở biên slice tạo "chữ ma" từ mép replicate — dùng pad bằng màu nền ước lượng (median biên) thay vì replicate thô, hoặc chỉ nhận box TTA có tâm nằm trong vùng gốc. (4) Box merge sai (union coherent nuốt 2 dialogue kề nhau) — theo dõi `partial_dialogue` + eye-check các box mới xuất hiện.

**Khả thi: trung bình-cao.** Hook nhỏ và metric sẵn, nhưng re-pin + baseline lại là việc bắt buộc trước khi số có ý nghĩa production.

---

## 4. Thứ tự khuyến nghị + khung chung

1. **CTD verifier loop trước** — rẻ nhất, không asset mới, trả lời trực tiếp câu hỏi "mask có tự sửa được không" và cho ra verifier dùng lại được ở cả 2 thí nghiệm sau (coverage/still_reads).
2. **LaMa/Hayai cascade thứ hai** — boxes/masks cố định nên paired sạch nhất; verifier per-box từ thí nghiệm 1 (ghost_pct) tái dùng nguyên.
3. **Kiuyha TTA thứ ba** — cần re-pin app về main + baseline F2 mới; làm sau khi 2 thí nghiệm trên chốt verifier để đo TTA bằng cùng metric lost/ghost.

Khung chung cho cả 3: mỗi thí nghiệm 1 workflow dispatch riêng (copy workflow rig tương ứng, thêm arm/config), matrix arm × chapter, merge job so **paired per-box/per-slice** (không chỉ tổng), artifact giữ orig/mask/clean cho eye-check, verdict rule ghi trước khi chạy (lost không tăng + metric chính cải thiện + chi phí trong ngân sách). Mọi download release dùng direct URL + retry như `lama-nextleg-gate.yml` để tránh secondary rate limit; không dispatch 3 workflow cùng lúc.

### OPEN / cần xác minh khi cài đặt

- app_gates ch124 trên main hiện tại còn chạy được không (tham chiếu `split_waist_boxes` đã gỡ) — kiểm tra bằng smoke eval-only trước thí nghiệm 2 vòng ch124.
- Anchor churn/gate totals sau khi re-pin Kiuyha về main (thí nghiệm 3) — cần 1 run baseline thuần để ghi anchor mới.
- Ngưỡng τ của verifier cascade (thí nghiệm 2) — hiệu chuẩn từ CSV baseline Hayai Wudang của leg gần nhất, không đoán.
