# Harness cho Kiuyha / CTD / LaMa / Hayai — những gì đã mò ra

**Ngày:** 2026-12-15 · **Phạm vi:** 4 vòng nghiên cứu + test thực tế hoàn tất (vòng 4 xong 2026-12-15 16:08 +07).
**Định nghĩa:** harness = lớp scaffolding quanh model (chuẩn bị input, routing/leo thang, vòng kiểm chứng, retry có phản hồi, TTA/voting, detector-in-the-loop, phân bổ compute) khiến model làm việc tốt hơn mà không sửa weights. Khác rescue code cũ: harness phải chứng minh bằng số là nó nâng chất lượng/tốc độ thật, và theo GOAT goal nó là **máy đo + máy đào hard-case** — model mạnh lên thì harness tắt dần được bằng ablation.

## 1. Nghiên cứu: 12 pattern, xếp theo giá trị kỳ vọng

| # | Pattern | Bằng chứng chính | Ưu tiên |
|---|---|---|---|
| 1 | Detector-in-the-loop (ghost hunt) | Bear manga cleaner reject→leo thang; Self-Correcting IDP +29pp | ★★★★★ |
| 2 | Cascade rẻ → đắt | FrugalGPT −98% chi phí; Trust or Escalate (ICLR 2025) | ★★★★★ |
| 3 | Input conditioning (crop/pad, SAHI tiling) | SAHI AP +5,1–6,8% chỉ inference | ★★★★★ |
| 4 | Feedback-guided retry ≤2 vòng | Towards the Unseen +10,5%, đỉnh vòng 2 | ★★★★★ |
| 5 | TTA + WBF voting | WBF ensemble +10% mAP | ★★★★ |
| 6 | Self-consistency / multi-checkpoint voting | Đồng thuận ≥7/8 → 85% acc | ★★★★ |
| 7 | Critic/verifier ngoài (VLM judge) | OmniVerifier-TTS +3,7/+4,3 điểm | ★★★ |
| 8 | Best-of-N + reranking | OmniVerifier sequential thắng Best-of-10 | ★★★ |
| 9 | Selective prediction / abstention | Lỗi 2% @ ~60% coverage | ★★★★ |
| 10 | Conformal / uncertainty routing | AUROC +22,19% | ★★★★ |
| 11 | Chapter-level memory | Tent: ImageNet-C 44,0% vs 49,9% | ★★★ |
| 12 | Budget-aware scheduling | MSDNet budgeted classification | ★★★ |

## 2. Vòng 1 — 3 thí nghiệm đo thật (run 49451254960, 9/9 success)

### E1 — CTD verifier loop: hiệu quả nhỏ nhưng thật, verifier quá ồn
- Residue **−4,1%** (9,46M→9,06M px), ghost_risk **61→56** (paired: sửa 12, phát sinh 7), grown +3,7%, seed0 18→18, wall +~5%.
- Verifier ink bắn ở **77% box** — nó đếm cả ink của art nên bắn thừa. Hướng đúng, bộ đo sai: cần verifier theo component + ngân sách Δgrown.

### E2 — Cascade Hayai→LaMa stack: âm
- **Hayai ft2 thắng LaMa stack** trên Wudang: ghost 22,99 vs 24,05; fringe 51,67 vs 58,37; nhanh **4,3×** (90s vs 391s).
- Cascade leo thang 48% box lên LaMa stack cho kết quả **tệ hơn Hayai-only** (ghost 23,63, 327s; giúp 19 slice, hại 32).
- Bài học: leo thang lên engine yếu hơn là đốt compute để tệ đi. Cascade chỉ có nghĩa khi engine leo thang mạnh hơn hẳn và ngưỡng được hiệu chuẩn.

### E3 — Kiuyha TTA 1.5× tại S0: trung tính
- Lost dialogue **10→10** (sửa 1, phát sinh 1), mask_ghost +1,0%, t_detect **+27%**.
- S0 vốn đã đa lượt — thêm 1 lượt scale không thêm thông tin. TTA chỉ đáng khi thang đo lệch thang train.

## 3. Cố vấn 1214 phán (session 5, Gemini chấm)

- **H2 (0,848):** xóa cascade cũ; leo thang theo dự đoán delta cặp (Δghost < −0,5), ngân sách 10–15%; không có lợi ích cặp ròng thì xóa cascade.
- **H3 (0,786):** thay TTA bằng disagreement shadow trên các lượt S0 sẵn có + re-decode chọn lọc <5% box; đào hard-case.
- **H1 (0,773):** verifier v2 phải chấm component bằng hỗ trợ xác suất CTD ngưỡng thấp + hình học glyph; mục tiêu fire 77%→20–30%, giữ ≥80% lợi ích residue, ghost 61→53–56.
- **H4 (0,659):** ghost-hunt shadow trên slice rủi ro cao; cần precision ≥0,7 và leo thang <10%.
- Nguyên tắc xuyên suốt: mọi ngưỡng/ngân sách là **harness control, không phải production logic**; deliverable = kết quả usability cặp + hard case xuất ra; xóa scaffold khi model train lại không còn cần nó.

## 4. Vòng 2 — verdict giữ/xóa (run 49462907178, 8/8 success, đo trên main hiện tại)

| Scaffold | Verdict | Bằng chứng |
|---|---|---|
| Hayai ft2 lane clean chính manhwa | **GIỮ (mặc định)** | Thắng LaMa winner ghost 22,88 vs 24,29, fringe 53,14 vs 61,23, nhanh 3,8× |
| Cascade Hayai→LaMa winner | **XOÁ** | Oracle chỉ mua −0,80 ghost; predictor R²=0,10, 0/127 box qua cổng |
| Kiuyha TTA 1.5× | **XOÁ** | Baseline trên main tái lập đúng số vòng 1; TTA trung tính |
| S0 disagreement miner | **GIỮ (shadow)** | 1.131 cluster hard-case xuất ra kèm GT overlap, ~0 compute thêm |
| Targeted native-crop re-decode | **XOÁ dạng hiện tại** | 27 box, 0 accept (11 crop rỗng, 16 không confirm) |
| CTD verifier v1/v2 | **Không ship** | v1 fire 77%; v2 fire 20–30% ✓ nhưng accept 2/604, precision 0,05–0,24 |
| Ghost-hunt (H4) | **Vòng 3, shadow** | Tín hiệu chọn leo thang duy nhất còn hứa hẹn |

### Phát hiện đắt nhất của vòng 2
**11/18 ca seed0 là box Kiuyha giả**, chỉ 2 ca mất chữ thật, 5 ca tương phản thấp. Bệnh seed0 phần lớn nằm ở detector, không phải CTD — cái này đổi hướng chữa: sửa box giả ở Kiuyha rẻ hơn cứu mask ở CTD.

### Số chi tiết vòng 2
- **H2:** eval 51 slice/127 box. Oracle escalation: ghost 22,08 (−0,80) với 10/127 box. Vùng Hayai tệ nhất (top15 ghost) winner cũng không cứu được — oracle leo thang 0 box ở đó.
- **H3:** disagreement rate 79–86% (bão hoà: các lượt S0 là chuyên gia rời nhau, singleton chiếm đa số — metric đo chuyên môn hoá lượt, không đo uncertainty). Re-decode 0/27: crop native đơn không tái lập ngữ cảnh đa lượt.
- **H1:** verifier v2 shadow accept 2/604, residue −0,01% (v1: −4,1%), ghost 62 vs baseline 61. Would-accept ở precision ≥0,25 vẫn chỉ 22 box. Eye-check 20 JPG: ghost flip chủ yếu nhiễu mép art, không phải thoại. Giá trị thật: **619 rejected high-score components** + seed0 split — hard-case cho leg sau.

## 5. Bài học chung

1. **Harness cấu hình sai đốt compute mà không mua chất lượng.** Ba điều kiện để harness có giá trị: verifier độc lập với lỗi của bước trước; engine leo thang mạnh hơn thật; compute thừa đi vào chỗ model thiếu thông tin.
2. **Scaffold đo được thì xóa được.** Mọi cơ chế giữ lại đều có đường ablation: tắt mà gate không tụt thì xóa. Đây là harness phục vụ GOAT goal, không phải rescue code mới.
3. **Hard-case là sản phẩm phụ quý nhất.** Verifier và disagreement không ship được vẫn đào ra dữ liệu train có nhãn GT — harness trả tiền bằng dữ liệu kể cả khi nó thua.
4. **Bệnh hay nằm ở bước trước.** Seed0 tưởng bệnh CTD, hóa ra 61% là box giả của Kiuyha. Đo cặp từng bước mới thấy.

## 6. Vòng 3 — H4 ghost-hunt + scorer fit (xong 2026-12-15)

- **H4 ghost-hunt: tín hiệu thật, escalation không ship.** Precision pooled (eye-audit) **0,91** — qua cổng cố vấn ≥0,7; escalation 7,9% (<10% ✓). Nhưng paired gain FAIL: re-clean bằng LaMa winner làm ghost +0,45 (helped 4/hurt 14). Gốc ghost là **mask hụt glyph**, không phải inpaint yếu — đổi engine cùng mask không sửa được. Recall 16% (trần ở CTD prob mù với residue mờ); wall +1.197% dạng full S0 không khả thi. Verdict: ghost-hunt giữ làm máy đào hard-case; arm quyết định còn thiếu là **re-mask theo residual component + Hayai re-clean** (vòng sau).
- **Scorer fit: học được thắng prior, acceptance là nút thắt.** GBM AUC 0,828, P@0,5=0,434 vs prior 0,155 (LOCO). Paired thật: accept 12/604 (prior 1) nhưng residue chỉ −0,11% so với v1 −4,15%. Gốc: acceptance đo precision so với `textlike_mask` suy từ chính prior score — cổng tự tham chiếu. Verdict: chưa ship; cần nhãn GT thật (`v1_overlap_frac` đã export) + acceptance định nghĩa lại theo GT/eye-audit.

## 6b. Quyết định mỏ hard-case (user, 2026-12-15 14:36 +07)

Giữ **H4 ghost-hunt + S0 disagreement + seed0 split** làm mỏ hard-case chính thức cho các leg Kiuyha/CTD/LaMa-Engram:

- **H4** (`round3-results/h4/`): candidate + missed-GT + eye_audit 32 nhãn — mỏ mask-coverage cho CTD (25 advisor-A), mỏ glow-SFX cho LaMa.
- **S0 disagreement** (`round2-results/harness2-h3-*/hard_cases.json`): 1.131 cluster + GT overlap — mỏ cho Kiuyha.
- **Seed0 split** (`round2-results/harness2-h1-*/hard_cases.json`): 619 rejected components + 18 seed0 (2 true-missed / 5 low-contrast / 11 false-box) — 11 false-box là mỏ Kiuyha, 2 true-missed là mỏ CTD.

Mọi leg train sau này khai thác các mỏ này trước khi đào dữ liệu mới; hard case mới từ vòng 4 xuất ra cùng định dạng.

## 6c. Vòng 4 — re-mask + Hayai re-clean (xong 2026-12-15)

- **Cơ chế A2 được chứng minh; chưa ship vì chi phí hunt.** Wudang: ghost 24,52→22,65, paired Δ −30,30 [CI −39,61…−21,55], helped 27/hurt 5. A1 (re-clean mask cũ) ≈ 0 → **mask mới là thành phần hoạt tính**. A3 (LaMa mask cũ) +3,08 lặp lại FAIL vòng 3.
- **Cổng ship chưa qua:** wall +292% Wudang / +95% ch124 / +156% Villainous (Kiuyha chạy mọi box thay vì gate sau CTD-comp); precision eye ch124 0,417, Villainous 0/2 (FP thật là speed-lines + credit marks; lọc viền bubble gần như trơ). Vòng sau: gated variant + scope slice rủi ro — cơ chế A2 không cần đo lại.
- **Villainous ch6:** Hayai gần như không để ghost (slice ghost 10,84); slice 43 bản tái tạo clean sạch — lost cluster production nhiều khả năng rớt ở downstream (seam dedup/deferred), OPEN.
- **MANHWA_PROFILE:** Hayai ft2 thắng LaMa winner trên cả hai chapter ngoài Wudang (ch124 74 vs 26 box, 3,48×; Villainous 74 vs 14, 5,21×). Đề xuất: Hayai ft2 lane clean mặc định manhwa; leo thang = re-mask + Hayai re-clean; hunt thường trực chỉ sau khi cắt wall + sửa precision. Adoption chờ lệnh user.
- Mỏ vòng 4: `round4-results/hard_cases_mine_round4.json` (223 case) + `eye_audit_round4.csv`.

## 7. Chưa đo
- **Chưa đo:** CTD multi-threshold voting, chapter memory, budget scheduling, Agnes làm engine leo thang (rig GitHub chưa có đường Agnes).
- **Adoption vào app:** chỉ khi có lệnh — Hayai mặc định manhwa là ứng viên đầu tiên; mọi scaffold còn lại ở dạng shadow/miner cho đến khi số chứng minh ngược lại.

## Nguồn

- Vòng 1: `REPORT.md`, `research-patterns.md`, `rig-hooks.md` (cùng thư mục này); run 49451254960.
- Cố vấn: `~/workspace/inkling-small-advisor/session5-harness-1214.txt` + `session5-scores.json`.
- Vòng 2: `REPORT-round2.md`; run 49462907178; hard case tại `round2-results/`.
- Vòng 3: `REPORT-round3.md`; run 49474741294 (H4), 49476969052 (scorer); hard case tại `round3-results/`.
- Vòng 4: `REPORT-round4.md`; run 49491250151 + 49500534017; hard case tại `round4-results/`.

---

# Phụ lục A — REPORT.md (vòng 1, nguyên văn)

# Harness Research + Test thực tế — Kiuyha / CTD / LaMa / Hayai

**Ngày:** 2026-12-15 · **Order:** user 2026-12-15 09:48 +07 — model càng mạnh, harness quanh nó càng phải tốt; bắt đầu một đợt nghiên cứu và test thực tế.
**Định nghĩa harness:** lớp scaffolding quanh model khiến model làm việc tốt hơn mà không sửa weights (chuẩn bị input, routing/escalation, vòng kiểm chứng, retry có phản hồi, TTA/voting, detector-in-the-loop, phân bổ compute theo độ khó, ghi nhớ ngữ cảnh). Phân biệt với rescue code cũ: harness phải chứng minh bằng số là nó nâng chất lượng/tốc độ thật, và theo GOAT goal nó là máy đo + máy sinh dữ liệu khó — khi model mạnh lên, harness phải tắt dần được bằng ablation.

## TL;DR

Ba thí nghiệm harness đo thật trên gate chapter (run `49451254960`, 9/9 job success; smoke `49450775353` trước đó):

1. **CTD verifier loop: hiệu quả nhỏ nhưng thật, verifier hiện tại quá ồn.** Residue −4.1%, ghost_risk 61→56 box (paired: sửa 12, phát sinh 7), đổi lại grown +3.7% và seed0 không đổi (18→18). Verifier ink kích hoạt retry ở 77% box — nó đếm cả ink của art nên bắn thừa. Bản production cần verifier theo component (glyph-like uncovered components) + ngân sách Δgrown, và retry kiểu cộng component (R2) cho seed0 chứ không chỉ hạ threshold.
2. **Cascade Hayai→LaMa-stack: âm.** Hayai ft2 thắng LaMa stack ngay trên gate Wudang (ghost 22.99 vs 24.05, fringe 51.67 vs 58.37) ở tốc độ 4.3× (90s vs 391s/102 slice). Cascade leo thang 48% box lên LaMa stack cho kết quả tệ hơn Hayai-only (ghost 23.63, 327s; paired: leo thang giúp 19 slice, hại 32). Cascade chỉ có nghĩa khi engine leo thang mạnh hơn hẳn (LaMa winner production / Agnes) và ngưỡng τ được hiệu chuẩn — leo thang lên engine yếu hơn là đốt compute để tệ đi.
3. **Kiuyha TTA 1.5× tại S0: trung tính.** Lost dialogue 10→10 (Kowloon −1, Wudang +1; paired 1 sửa/1 phát sinh), mask_ghost +1.0%, t_detect +27%. S0 của Kiuyha vốn đã đa lượt (overview 3 widths + page windows + aux) nên thêm 1 lượt scale gần như không thêm thông tin — đúng cảnh báo của SAHI literature: tiling/TTA chỉ đáng khi thang đo lệch thang train. Không đáng bật thường trực; nếu dùng thì chỉ trên slice text nhỏ.

**Pattern đáng đưa vào app nhất từ đợt này:** (a) verifier loop cho CTD nhưng với verifier component-level + budget cap; (b) Hayai làm lane clean chính trên manhwa màu (nhanh 4.3×, ghost/fringe tốt hơn LaMa stack trên gate này) với ghost-hunt detector-in-the-loop làm cổng leo thang lên LaMa winner/Agnes cho vùng fail — cần đo lại với LaMa winner làm engine leo thang; (c) detector-in-the-loop ghost hunt (pattern 1) là vòng kiểm chứng chung cho cả hai, đồng thời sinh hard-case data cho leg train tiếp theo.

## Phần 1 — Nghiên cứu: 12 pattern

Chi tiết đầy đủ + 30+ nguồn: [research-patterns.md](research-patterns.md). Bảng rút gọn:

| # | Pattern | Bằng chứng chính | Áp vào stack | Chi phí thêm (ước lượng) | Ưu tiên |
|---|---------|------------------|--------------|--------------------------|---------|
| 1 | Detector-in-the-loop (ghost hunt) | Bear manga cleaner: quality-check reject → leo thang engine, fail hết → giữ gốc + review list; Self-Correcting IDP +29pp auto-advance | Chạy lại Kiuyha+CTD trên ảnh đã clean; còn text → retry/escalate; log fail thành hard-case data | +10–20% thời gian slice | ★★★★★ |
| 2 | Cascade rẻ → đắt | FrugalGPT khớp model tốt nhất, chi phí −98%; Trust or Escalate (ICLR 2025): 88.1% case model rẻ xử lý | smart-fill → Hayai → LaMa → Agnes chỉ khi fail verifier | Âm: −40–70% lượt LaMa (ước lượng) | ★★★★★ |
| 3 | Input conditioning (crop/pad, SAHI tiling) | SAHI AP +5.1–6.8% chỉ inference; LaMa trên crop ~2s/trang vs 8–10s full-page | LaMa crop vuông + context pad chuẩn hoá; Kiuyha tiling chỉ khi thang đo lệch thang train | Crop giảm LaMa 2–4×; tiling ×3–6 lượt Kiuyha chọn lọc | ★★★★★ |
| 4 | Feedback-guided retry (≤2 vòng, đổi 1 biến/vòng) | Towards the Unseen +10.5%, đỉnh vòng 2; Self-Refine ~+20% trung bình | Fail verifier → hạ thr / tăng dilation / mở crop, clean lại đúng vùng | +5–15% tổng (chỉ vùng fail) | ★★★★★ |
| 5 | TTA + WBF voting | Moshkov 2020: DSB 0.633→0.644; WBF ensemble +10% mAP | Kiuyha multi-scale/flip + WBF; CTD multi-threshold voting ~miễn phí; consensus = tín hiệu uncertainty | ×2–4 lượt model rẻ | ★★★★ |
| 6 | Self-consistency / multi-checkpoint voting | CascadeMind: đồng thuận ≥7/8 → 85% acc, chia rẽ 67% | nextleg+dm5s2 voting trên slice khó; chia rẽ → đường kiểm tra kỹ | ×2 Kiuyha chọn lọc | ★★★★ |
| 7 | Critic/verifier model ngoài (VLM judge) | OmniVerifier-TTS +3.7/+4.3 điểm ở 47% thời gian Best-of-10 | VLM chấm vùng glow/SFX khó; scorer nhẹ chấm mọi vùng | VLM đắt, chỉ 5–10% vùng | ★★★ |
| 8 | Best-of-N + reranking | OmniVerifier sequential thắng Best-of-10 | 3 ứng viên LaMa cho vùng khó, verifier chọn | ×3 LaMa trên ~10% vùng | ★★★ |
| 9 | Selective prediction / abstention | Geifman & El-Yaniv: lỗi 2% @ ~60% coverage | Vùng không chắc → giữ gốc + review list thay vì clean bừa | ~0 compute | ★★★★ |
| 10 | Conformal / uncertainty routing | Tayebati: AUROC +22.19%; dual-threshold AUC 0.995 | Hiệu chỉnh ngưỡng verifier/cascade trên gate set | ~0 lúc chạy | ★★★★ |
| 11 | Chapter-level memory | Tent: ImageNet-C 44.0% vs 49.9% | Hồ sơ style/chapter: ngưỡng tự chỉnh theo slice đầu; nhớ screentone | ~0–2% | ★★★ |
| 12 | Budget-aware scheduling | MSDNet budgeted classification; EcoFrame entropy-gated | Ngân sách/chapter: slice dễ chạy nhanh, khó dồn LaMa+retry | Trung tính–âm | ★★★ |

**Quan hệ với GOAT:** harness không phải rescue code vĩnh viễn. Mỗi pattern phải (a) sinh bằng chứng định lượng + hard-case data cho leg train tiếp, (b) có gate ON/OFF đo được — tắt pattern mà gate không tụt thì xoá pattern. Ưu tiên pattern dùng chính model sẵn có (Kiuyha/CTD tự kiểm tra) hơn model ngoài trả phí.

## Phần 2 — Test thực tế (GitHub runners, baseline vs harness cùng input/metric)

Rig + workflow: commit `3d8ec069f` (`tools/harness-exp/` + `.github/workflows/harness-exp.yml`, workflow_dispatch only, không sửa app, không deploy). Ba thí nghiệm chốt theo nghiên cứu (pattern 4+1, 2, 5+3):

### E1 — CTD verifier loop (pattern 4 feedback-retry + verifier độc lập)

- **Baseline:** v3_s0 + A1 decode (thr 0.35, T 0.75, rescue Rb, suppressor S3) trên prob cache ctd-a1-e2e (604 box cố định, 4 chapter).
- **Harness:** verifier ink độc lập với CTD prob (`|gray − median| > 40`, cùng định nghĩa mask-ghost proxy của gate Kiuyha F2): residue = ink không được grown mask phủ. Box residue > max(30, 2% ink) → retry đổi 1 biến (thr 0.22, rồi 0.14; T giữ 0.75; suppressor giữ), chỉ chấp nhận retry khi residue giảm (verifier-guided acceptance), tối đa 2 vòng.
- **Metric:** seed0, residue_px tổng, box residue>30, grown_px (swelling proxy), ghost_risk sau LaMa clean (ghost_v3), retries, wall.

### E2 — Hayai → LaMa cascade (pattern 2 + verifier pattern 1)

- **Dữ liệu:** hayai-eval Wudang 102 slice, boxes/masks cố định (paired tuyệt đối 3 arm).
- **Arm:** `hayai_only` (ft2 NoStretch, leftover×3) · `lama_only` (LaMa stack force_lama, leftover×3) · `cascade` (Hayai → verifier per-box ghost_pct > 8 → LaMa clean lại box fail trên ảnh gốc + composite + leftover×3).
- **Metric:** ghost_pct/resid/fringe ink-weighted (slice_metrics), clean_sec, model runs, tỉ lệ escalate.

### E3 — Kiuyha multi-scale TTA tại tầng S0 (pattern 5 + 3)

- **Baseline:** nextleg s2-epoch4 + F2 (monkeypatch, rig kiuyha-f2-e2e, app pin f4f39e792), wudang + kowloon.
- **Harness:** thêm 1 lượt `_raw_slice_boxes` ở scale 1.5×, tuple map về toạ độ gốc, merge bằng `_union_coherent` sẵn có (CTD chỉ chạy 1 lần/box đã merge).
- **Metric:** lost_dialogue, seed0_text/art, partial, mask_ghost_px, ghost_risk, n_pred, t_detect/t_ctd/t_clean, wall.

### Kết quả (run full `49451254960`; số recompute từ CSV/summary gốc của từng cell)

**E1 — CTD verifier loop** (604 box, 4 chapter):

| Chapter | Arm | seed0 | residue_px | grown_px | ghost_risk | retries | wall_s |
|---|---|---|---|---|---|---|---|
| wudang (192) | baseline | 8 | 3,526,982 | 6,316,867 | 23 | 0 | 495 |
| | verifier | 8 | 3,342,988 (−5.2%) | 6,637,062 (+5.1%) | **18** | 300 | 531 |
| kowloon (114) | baseline | 0 | 589,576 | 1,123,224 | 13 | 0 | 86 |
| | verifier | 0 | 560,085 (−5.0%) | 1,160,920 (+3.4%) | **11** | 172 | 89 |
| ch124 (180) | baseline | 5 | 1,775,375 | 6,840,663 | 16 | 0 | 420 |
| | verifier | 5 | 1,704,829 (−4.0%) | 6,973,496 (+1.9%) | 17 | 254 | 446 |
| sm (118) | baseline | 5 | 3,564,500 | 4,543,896 | 9 | 0 | 212 |
| | verifier | 5 | 3,456,395 (−3.0%) | 4,740,535 (+4.3%) | 10 | 195 | 231 |
| **Tổng** | baseline | 18 | 9,456,433 | 18,824,650 | 61 | 0 | — |
| | verifier | 18 | **9,064,297 (−4.1%)** | 19,512,013 (+3.7%) | **56** | 921 | +~5% |

Paired per-box: residue giảm ở 259/604 box; ghost sửa 12 box, phát sinh 7. Mask stage chậm hơn 2.3× (retry grow lại) nhưng clean chiếm phần lớn wall nên tổng chỉ +~5%. Seed0 không đổi: 18 box seed-rỗng không được cứu bởi hạ threshold (rescue Rb của A1 đã chạy trước; các box này cần cộng component hoặc mở context — R2/R4 trong rig-hooks). Verifier ink bắn ở 463/604 box (77%): định nghĩa ink `|gray−median|>40` đếm cả nét art trong box, nên residue tuyệt đối lớn (9.5M px) và ngưỡng kích hoạt gần như luôn chạm — verifier này đo được hướng nhưng không phân biệt được glyph sót với art.

**E2 — Cascade Hayai→LaMa** (Wudang 102 slice, 252 box, paired):

| Arm | ghost_pct (ink-w) | resid | fringe_pct | clean_s | model runs | escalated |
|---|---|---|---|---|---|---|
| hayai_only | **22.99** | 0.291 | **51.67** | **90.1** | 172 | — |
| lama_only (stack a125-b2) | 24.05 | 0.287 | 58.37 | 390.9 | 260 | — |
| cascade (τ=8) | 23.63 | 0.283 | 56.34 | 326.8 | 300 | 122/252 (48%) |

Paired per-slice: Hayai ghost thấp hơn LaMa stack ở 44 slice, LaMa thấp hơn ở 17, hoà 41. Leo thang trong cascade: giúp 19 slice, hại 32 slice. Phân bố ghost_pct của Hayai: median 9.57, p75 32.03, p90 45.59 — τ=8 nằm dưới median nên leo thang gần nửa số box, và vì LaMa stack yếu hơn Hayai trên gate này, leo thang kéo kết quả xuống. Lưu ý phạm vi: LaMa ở đây là stack a125-b2 (chuẩn rig), không phải winner opset18 production; nhưng winner khi deploy cũng được ghi nhận ghost tệ hơn stack+X3 trên Wudang, nên kết luận "Hayai ≥ LaMa trên ghost/fringe của gate Wudang, nhanh 4.3×" không bị đảo bởi việc đổi sang winner — cần một vòng đo trực tiếp Hayai vs winner để chốt.

**E3 — Kiuyha TTA 1.5× S0** (nextleg s2-epoch4 + F2, app pin f4f39e792):

| Chapter | Arm | lost | partial | seed0_text | mask_ghost_px | ghost_risk | n_pred | t_detect | wall_s |
|---|---|---|---|---|---|---|---|---|---|
| wudang | base | 3 | 3 | 7 | 1,654,052 | 37 | 313 | 1078 | 2709 |
| | tta | 4 | 3 | 8 | 1,674,460 | 37 | 304 | 1399 (+30%) | 2688 |
| kowloon | base | 7 | 6 | 6 | 182,882 | 35 | 241 | 144 | 501 |
| | tta | 6 | 5 | 5 | 180,806 | 36 | 233 | 154 (+7%) | 447 |
| **Tổng** | base | 10 | 9 | 13 | 1,836,934 | 72 | 554 | 1223 | — |
| | tta | 10 | 8 | 13 | 1,855,266 (+1.0%) | 73 | 537 | 1553 (+27%) | — |

Paired per-GT: TTA sửa 1 lost (Kowloon page-06 #337), phát sinh 1 lost (Wudang 001_26 #44). n_pred giảm (union merge chặt hơn) nhưng lost không giảm. S0 hiện tại đã chạy coarse + page windows + overview 3 widths + native/packed-rotated aux — thêm một lượt scale 1.5× chủ yếu trùng lặp thông tin đã có.

## Verdict — pattern nào đáng đưa vào app, giá compute

| Pattern | Verdict từ số đo | Giá compute đo được | Điều kiện đưa vào app |
|---|---|---|---|
| CTD verifier loop (feedback retry) | **Đáng làm, nhưng phải đổi verifier.** Hướng đúng (residue −4.1%, ghost net −5 box) nhưng verifier ink quá ồn (77% box retry, seed0 không cứu được) | Mask stage ×2.3, tổng wall +~5%; grown +3.7% | Verifier component-level (uncovered glyph-like components bằng feats2 sẵn có) + budget cap Δgrown/box + retry R2 cộng component cho seed0; đo lại trên `letter_mask` main |
| Cascade Hayai→LaMa | **Không với LaMa stack; có điều kiện với engine mạnh hơn.** Hayai thắng stack trên gate này; cascade leo thang lên engine yếu hơn = âm | Hayai 90s vs LaMa 391s/102 slice; cascade 327s | Đưa Hayai thành lane clean chính cho manhwa; leo thang chỉ lên LaMa winner/Agnes sau khi đo trực tiếp Hayai vs winner và hiệu chuẩn τ từ phân bố ghost (median 9.57 → τ quanh p75) |
| Kiuyha TTA 1.5× S0 | **Không đáng bật thường trực.** Lost 10→10, mask_ghost +1.0% | t_detect +27% | Chỉ cân nhắc TTA chọn lọc trên slice text nhỏ/thang lệch (điều kiện SAHI), hoặc TTA cho lượt ghost-hunt kiểm chứng (pattern 1) thay vì lượt detect chính |
| Detector-in-the-loop ghost hunt (pattern 1, chưa đo trực tiếp đợt này) | **Khuyến nghị làm vòng tiếp theo.** E1/E2 đều cho thấy verifier độc lập bắt được lỗi thật; ghost hunt dùng chính Kiuyha+CTD trên ảnh clean là verifier độc lập nhất và sinh hard-case data | Ước lượng +10–20% thời gian slice (chưa đo) | Đo trên gate chapter: chạy Kiuyha+CTD trên clean của E2, đếm frame/mask còn sót vs ghost_risk hiện tại |

**Bài học chung:** harness không tự động tốt — cả 3 thí nghiệm đều cho thấy harness sai cấu hình (verifier ồn, leo thang lên engine yếu, TTA trùng lặp) đốt compute mà không mua được chất lượng. Harness đúng phải có verifier độc lập với lỗi của bước trước, engine leo thang mạnh hơn thật, và compute thêm đặt đúng chỗ model còn thiếu thông tin. Đó cũng là cách harness phục vụ GOAT: mỗi vòng verifier fail là một hard case có nhãn miễn phí cho leg train tiếp theo; khi model học được, verifier tự nhiên hết việc và bị ablation xoá.

## Obstacles / OPEN

- E3 đo trên app pin f4f39e792 (anchor gate F2) — kết luận production cần re-pin về main hiện tại + baseline lại (rig-hooks §3.4).
- E1 verifier trên appcopy pin của ctd-a1-e2e (ctd_mask bản pin có `_line_art`/`_reach_cut_letters` mà main đã gỡ) — vòng 2 cần đo trên `letter_mask` main trước khi đề xuất deploy.
- E2 ngưỡng ghost τ=8 chưa hiệu chuẩn từ phân bố baseline — số cascade là cận dưới của lợi ích; hiệu chuẩn τ là việc tiếp theo.
- Nghiên cứu: 1 truy vấn conformal-cho-detection fail do disk quota của worker; pattern conformal dựa trên nguồn VLM/perception. Chi phí compute trong phần nghiên cứu là ước lượng, phần test thay bằng số đo thật.
- Smoke run `49450775353`: 2 cell E3 Kowloon fail ở bước tải asset (`while read` bỏ dòng cuối không có newline → churn zip không tải) — đã chẩn đoán gốc, fix 1 commit `81f46555e`, full run `49451254960` 9/9 success. Không có ai-cost/chapter-run nào bị kích hoạt bởi 2 push này (chỉ Release gate check chạy).
- Rig đợt này đo metric-only (E3 chạy `--no-images`, E1/E2 không xuất ảnh clean) nên chưa có eye-check full-res cho các box lật trạng thái (E3: Kowloon page-06 #337 sửa, Wudang 001_26 #44 phát sinh; E1: 12 box ghost sửa). Vòng tiếp theo cần xuất ảnh các box này để mắt kiểm chứng trước khi kết luận production.
- E2 chưa đo Hayai vs LaMa winner opset18 (production) trực tiếp; kết luận cascade dựa trên LaMa stack của rig. Ngưỡng τ=8 chưa hiệu chuẩn (nằm dưới median ghost của Hayai).
- Chưa đo trực tiếp: ghost hunt detector-in-the-loop (pattern 1), CTD multi-threshold voting, chapter-level memory, budget scheduling — các pattern còn lại trong phần nghiên cứu chờ vòng test sau.

---

# Phụ lục B — research-patterns.md (nguyên văn)

# Harness Research — Patterns cho Vision Pipeline (Kiuyha / CTD / LaMa / Hayai)

**Ngày:** 2026-12-15 · **Phạm vi:** scaffolding quanh model (không sửa weights) cho manga translator: Kiuyha (frame detector) → CTD (mask) → LaMa/Hayai (clean). **Nguyên tắc:** mọi con số hiệu quả đều kèm nguồn; ước lượng chi phí compute là ước lượng của báo cáo này dựa trên chi phí tương đối của 4 model trong stack, không phải số của paper (được ghi rõ "ước lượng").

## Quan hệ với GOAT goal (đọc trước)

GOAT goal của dự án: 1 slice vào → chỉ Kiuyha tìm khung → CTD tạo mask → LaMa clean, **không code cứu model**. Harness patterns dưới đây đi ngược chiều đó nếu triển khai như lớp cứu vĩnh viễn. Cách dùng đúng theo GOAT:

1. **Harness = máy đo + máy sinh dữ liệu khó**, không phải lớp cứu vĩnh viễn. Mỗi pattern phải sinh ra bằng chứng định lượng (pattern bắt được bao nhiêu lỗi, ở slice nào) để biến thành dữ liệu train cho leg tiếp theo; khi model mạnh lên, pattern phải **tự tắt được bằng ablation** (tắt pattern, gate không tụt → xoá pattern).
2. **Ưu tiên pattern dùng chính model sẵn có** (Kiuyha/CTD tự kiểm tra) hơn pattern thêm model ngoài (VLM judge trả phí) — rẻ hơn và không tạo phụ thuộc mới.
3. Mọi pattern thêm vào đều cần **gate tắt/mở đo được**: chạy gate với pattern ON vs OFF trên cùng bộ slice; chỉ giữ pattern khi số liệu chứng minh nó còn cần.

## Bảng tổng hợp 12 pattern

| # | Pattern | Bằng chứng mạnh nhất (nguồn) | Áp vào stack | Chi phí thêm (ước lượng) | Mức hứa hẹn |
|---|---------|------------------------------|--------------|--------------------------|-------------|
| 1 | Detector-in-the-loop verification (ghost hunt) | Bear manga cleaner: quality check reject → leo thang engine, fail hết → giữ gốc + review list [S17]; Self-Correcting IDP +29pp auto-advance [S10] | Chạy lại Kiuyha+CTD trên ảnh đã clean; còn text → retry/escalate | +1 lượt Kiuyha + 1 lượt CTD/slice (~+10–20% thời gian slice) | ★★★★★ |
| 2 | Cascade rẻ → đắt (smart-fill/Hayai → LaMa → VLM/Agnes) | FrugalGPT: khớp GPT-4 với chi phí giảm tới 98% [S7]; Trust or Escalate: 88.1% case do model rẻ xử lý, tiết kiệm 78.5–87.4% chi phí [S8] | Vùng phẳng → smart-fill; screentone/chi tiết → LaMa; fail gate → Agnes/VLM | Âm: tiết kiệm 40–70% lượt LaMa (ước lượng theo tỉ lệ vùng phẳng) | ★★★★★ |
| 3 | Input conditioning: crop + context padding (LaMa) & SAHI tiling (Kiuyha) | SAHI: AP +5.1–6.8% chỉ inference [S4]; LaMa trên crop ~2s/trang vs 8–10s full-page [S16] | LaMa luôn chạy trên crop vuông + pad context; Kiuyha tiling chọn lọc trên slice cao | Crop: giảm chi phí LaMa 2–4×; SAHI: ×3–6 lượt Kiuyha trên slice được tiling | ★★★★★ |
| 4 | TTA (test-time augmentation) cho Kiuyha + CTD | Moshkov et al. 2020: DSB 0.633→0.644; Mask R-CNN mAP +0.01–0.02 [S1] | Flip ngang/dọc cho Kiuyha (WBF gộp), trung bình soft-mask CTD qua flip | ×2–4 lượt Kiuyha/CTD (2 model rẻ) | ★★★★ |
| 5 | Self-consistency voting / WBF ensemble | WBF ensemble +10% mAP vs single YOLOv7 [S6]; vote agreement 85%/67%/61% theo mức đồng thuận [S13] | Voting giữa các checkpoint Kiuyha (nextleg/dm5s2/NEW5) qua WBF; CTD voting đa ngưỡng | ×N lượt detector (N=2–3); gộp WBF ~0 | ★★★★ |
| 6 | Feedback-guided retry (đổi 1 biến/vòng, tối đa 2 vòng) | Self-Refine: ~+20% tuyệt đối trung bình 7 task [S11]; Towards the Unseen: +10.5% WRA, đỉnh ở vòng 2 [S12] | Fail ghost-check → tăng dilation / hạ mask-threshold / mở crop → clean lại đúng vùng đó | Chỉ vùng fail chạy lại: +5–15% tổng (ước lượng) | ★★★★★ |
| 7 | Critic/verifier model ngoài (VLM judge, quality scorer) | OmniVerifier-TTS: +3.7/+4.3 điểm, 47% thời gian của Best-of-10 [S9] | VLM chấm vùng clean khó (glow/SFX trắng); scorer nhẹ chấm mọi vùng | VLM: đắt, chỉ 5–10% vùng; scorer nhẹ: ~+2–5% | ★★★ |
| 8 | Best-of-N + verifier reranking (LaMa) | OmniVerifier: sequential thắng Best-of-10 với 47% thời gian [S9] | 3 ứng viên LaMa (dilation/crop khác nhau) cho vùng khó, verifier chọn | ×3 LaMa chỉ trên vùng khó (~10% vùng → +20% LaMa tổng) | ★★★ |
| 9 | Selective prediction / abstention (giữ gốc + flag) | Geifman & El-Yaniv: lỗi 2% bảo đảm 99.9% ở ~60% coverage [S14]; EXTRACTCONF: selective risk −70% [S15] | Vùng không chắc → không clean, giữ text gốc + đưa vào review list thay vì clean bừa | ~0 compute; tốn công review người | ★★★★ |
| 10 | Conformal / uncertainty routing (hiệu chỉnh ngưỡng có bảo đảm) | Tayebati et al.: AUROC phát hiện hallucination +22.19%, lỗi hiệu chỉnh −70–85% [S18]; dual-threshold conformal AUC 0.995, coverage >90% [S19] | Hiệu chỉnh ngưỡng ghost-check/cascade bằng calibration set của chapter gate | ~0 lúc chạy (chỉ tốn công hiệu chỉnh offline) | ★★★★ |
| 11 | Chapter-level memory / test-time adaptation nhẹ | Tent: ImageNet-C error 44.0% vs 49.9% baseline [S20]; level-wise multimodal memory cho document dài [S21] | Hồ sơ style/chapter: ngưỡng Kiuyha/CTD tự chỉnh theo phân bố slice đầu chapter; nhớ screentone/font | ~0–2% (thống kê nhẹ); Tent đầy đủ cần backward — không khuyến nghị cho ONNX | ★★★ |
| 12 | Budget-aware scheduling (phân bổ compute theo độ khó) | MSDNet budgeted batch classification [S22]; EcoFrame entropy-gated scheduling [S23] | Ngân sách thời gian/chapter: slice dễ chạy nhanh (Hayai), slice khó dồn LaMa+retry | Âm đến trung tính: tái phân bổ, không tăng tổng | ★★★ |

---

## Chi tiết từng pattern

### 1. Detector-in-the-loop verification — "ghost hunt" sau clean

**Cơ chế:** Sau khi LaMa/Hayai clean xong, chạy lại chính Kiuyha + CTD trên ảnh kết quả. Bất kỳ frame/mask nào còn detect được trong vùng đã clean = ghost text hoặc missed text. Kết quả kiểm tra quyết định: pass → đi tiếp; fail → retry (pattern 6) hoặc escalate (pattern 2) hoặc abstain (pattern 9).

**Bằng chứng:**
- Hệ manga cleaner mã nguồn mở **Bear** (k-omiq/Bear) mô tả đúng vòng này trong production: "An automatic run climbs from Fill to LaMa if the quality check rejects a result. A region no engine passes is left exactly as it was and listed for review" — tức quality-check sau clean là cổng quyết định leo thang engine và abstention [S17].
- **Self-Correcting IDP** (arXiv:2612.09404, pilot production thật trên 172 tài liệu khó, hệ thống tra cứu >2 triệu record): dùng verifier bên ngoài làm feedback để đọc lại field fail — auto-advance tăng **29 điểm phần trăm (88% tương đối)**, anchor exact match tăng **28%** so với cùng reader một lượt [S10]. Bài học chuyển giao: verifier không cần thông minh hơn model chính; nó cần **độc lập** với lỗi của bước trước.
- Thực hành OCR pipeline: confidence của bước downstream thấp hoặc validation fail → tín hiệu quay lại OCR với preprocessing/crop khác, với retry có giới hạn và luật quyết định xác định [S24].

**Áp vào stack (cụ thể):**
- Sau clean mỗi slice: chạy Kiuyha (cùng checkpoint production) + CTD trên ảnh đã clean, giới hạn trong ROI = hợp của các frame đã xử lý, nới thêm biên 16px.
- Tiêu chí fail: (a) Kiuyha tìm thấy frame mới có IoU < 0.3 với mọi frame gốc (missed dialogue/SFX), hoặc (b) CTD mask trong vùng đã clean có diện tích > ngưỡng (ví dụ >0.5% diện tích vùng, hiệu chỉnh bằng pattern 10) — đây là tín hiệu ghost.
- Log mọi fail kèm crop trước/sau → tự động thành hard-case dataset cho leg train Kiuyha/CTD tiếp theo (đúng vòng lặp GOAT: harness sinh dữ liệu, model mạnh lên, harness tắt dần).
- Kiểm tra cả chiều ngược: vùng **ngoài** mask mà pixel thay đổi (ink ngoài frame) — so ảnh gốc vs clean ngoài mask phải giống hệt; lệch = LaMa phá art, fail ngay không cần model.

**Chi phí (ước lượng):** +1 lượt Kiuyha + 1 lượt CTD trên ROI (ROI thường nhỏ hơn slice đầy đủ nên rẻ hơn lượt đầu). Kiuyha/CTD là 2 model rẻ nhất stack; LaMa mới là nút thắt. Ước lượng +10–20% thời gian/slice.

**Rủi ro/giới hạn:** Detector tự kiểm tra chính nó có điểm mù chung: text Kiuyha bỏ sót ở lượt 1 vì lý do cấu trúc (SFX trắng trên nền sáng) có thể vẫn bỏ sót ở lượt kiểm tra. Giảm thiểu: lượt kiểm tra dùng **cấu hình khác** lượt đầu (ngưỡng thấp hơn, TTA flip, hoặc checkpoint khác trong chuỗi nextleg/dm5s2/NEW5) để lỗi không tương quan hoàn toàn. Ghost mờ (glow) có thể dưới ngưỡng CTD — cần ngưỡng hiệu chỉnh riêng cho ghost, chấp nhận false-positive cao hơn ở vòng kiểm tra vì chi phí false-positive chỉ là 1 lượt retry.

### 2. Cascade rẻ → đắt (cost-aware escalation)

**Cơ chế:** Chạy engine rẻ nhất trước; chỉ leo thang khi bằng chứng cho thấy engine rẻ không đủ. Thứ tự trong stack này: smart-fill (vùng phẳng) → Hayai (nhanh) → LaMa (chất lượng) → Agnes/VLM (đắt, hiếm).

**Bằng chứng:**
- **FrugalGPT** (Chen, Zaharia, Zou, arXiv:2305.05176, 2023): cascade học được thứ tự model + ngưỡng chấp nhận theo scorer; khớp hiệu năng model tốt nhất (GPT-4) với **chi phí giảm tới 98%**, hoặc **+4% accuracy cùng chi phí** [S7].
- **Trust or Escalate** (Jung et al., ICLR 2025, arXiv:2407.18370): Cascaded Selective Evaluation bắt đầu bằng model rẻ (Mistral-7B), leo thang khi thiếu tự tin; đạt >80% đồng thuận với người ở ~80% coverage, trong đó **88.1% case do model rẻ xử lý** thay vì GPT-4; tiết kiệm **78.5–87.4%** chi phí API ở cùng mục tiêu đồng thuận [S8].
- **Cascaded Language Models** (Fanconi & van der Schaar, NeurIPS 2025): deferral policy theo confidence + abstention policy leo thang lên người; thắng baseline đơn model ở hầu hết benchmark trong khi giảm chi phí [S25].
- Trong chính domain manga: Bear dùng nguyên tắc "use the lightest engine that can do the job" — Fill cho giấy phẳng, Manga-LaMa khi có screentone/line art, FLUX chỉ cho vùng hiếm không engine nào khôi phục được; lý do ghi rõ: model nặng trên balloon đơn giản "slower and often worse, because it can hallucinate marks where there was only paper" [S17].

**Áp vào stack (cụ thể):**
- Phân loại vùng trước clean bằng thống kê rẻ trên vành ngoài mask (ring 4–8px quanh mask): phương sai màu thấp + không có cạnh (Sobel density thấp) → smart-fill. Có screentone (năng lượng tần số cao đều) hoặc line art → LaMa. Vùng còn lại → Hayai trước, ghost-check (pattern 1) fail thì LaMa.
- Ngưỡng phân loại hiệu chỉnh trên gate set hiện có; ghi lại tỉ lệ vùng theo từng engine để dự báo thời gian chapter.
- Agnes/VLM chỉ nhận vùng đã fail LaMa + retry (pattern 6), dự kiến <5% vùng — khớp ràng buộc quota Agnes đã biết của dự án.

**Chi phí (ước lượng):** Âm. Nếu ~50–60% vùng dialogue nằm trên nền phẳng (balloon trắng — cần đo trên chapter thật để xác nhận), lượt LaMa giảm tương ứng; tổng thời gian clean giảm 40–70% so với LaMa-mọi-vùng. Con số này phải đo, không mặc định.

**Rủi ro/giới hạn:** Bộ phân loại vùng sai → vùng screentone bị smart-fill (lỗi nhìn thấy ngay) hoặc vùng phẳng bị LaMa (chậm + nguy cơ hallucinate vết). Ghost-check sau clean là lưới đỡ cho cả hai chiều. Cascade chỉ tốt bằng scorer/ngưỡng leo thang — ngưỡng đặt tay không hiệu chỉnh sẽ trôi theo từng series; dùng pattern 10 để hiệu chỉnh.

### 3. Input conditioning — crop/context cho LaMa, tiling/multi-scale cho Kiuyha

**Cơ chế:** Không đổi model, đổi **cách đưa ảnh vào model**: cắt đúng vùng + đủ context, đúng thang đo model được train.

**Bằng chứng:**
- **SAHI** (Akyon et al., ICIP 2022, arXiv:2202.06934): cắt ảnh độ phân giải cao thành slice chồng lấp, detect từng slice, gộp toàn cục. Chỉ riêng sliced inference (không fine-tune) tăng AP **6.8% (FCOS), 5.1% (VFNet), 5.3% (TOOD)** trên VisDrone/xView; cộng sliced fine-tuning tăng tích lũy 12.7–14.5% [S4]. Nghiên cứu 2026 về khi nào sliced inference đáng giá (arXiv:2611.12657): trên DOTA (ảnh vượt xa độ phân giải train được), tiles thắng single-pass tốt nhất **4.3–5.6 mAP50**; nhưng trên VisDrone, single-pass train ở độ phân giải cao thắng tiling+gộp box — tức tiling chỉ đáng khi ảnh lớn hơn thang train của model [S5]. ASAHI (arXiv:2604.19233) giảm thời gian inference **20–25%** so với SAHI bằng cách thích ứng số slice theo độ phân giải, đạt mAP50 56.8% VisDrone2019 [S26].
- **LaMa** (Suvorov et al., WACV 2022, arXiv:2109.07161): kiến trúc FFC có receptive field toàn ảnh, train ở 256×256 nhưng generalize lên độ phân giải cao [S27] — nghĩa là LaMa hưởng lợi từ context rộng nhưng không cần toàn trang.
- Thực hành manga cleaner: LaMa chạy trên crop quanh vùng text **~2s/trang vs 8–10s full-page** trên laptop 12-core; webtoon strip cao hưởng lợi nhiều hơn nữa [S16]. Pipeline SAM–LaMa (MDPI AI 2026): crop được pad thành vuông trước khi vào Big-LaMa, mask qua closing + dilation + feathering, kết quả composite lại; pipeline LaMa 1.31s/ảnh so với diffusion 29.60s [S28]. Công cụ Bubble-Text-Remover-GPU: dilation mặc định 5px, tăng 9–13px khi còn viền glyph mờ [S29].

**Áp vào stack (cụ thể):**
- **LaMa/Hayai:** chuẩn hoá một đường crop duy nhất — bounding box của mask + context pad tỉ lệ theo kích thước vùng (ví dụ pad = max(32px, 0.5× cạnh dài vùng), cap 256px), pad thành vuông bằng reflect, chạy model, chỉ composite pixel trong mask đã feather. Sweep pad trên gate set (32/64/128/256) đo ghost + phá art để chọn mặc định theo loại vùng (balloon vs free text vs SFX).
- **Kiuyha:** slice webtoon cao (ví dụ >4000px) hoặc slice có text nhỏ (ước lượng chiều cao glyph < 20px sau resize về imgsz của Kiuyha): chạy thêm lượt tiling 640px overlap 0.25, gộp bằng WBF (pattern 5) với lượt full-slice. Chỉ bật tiling khi thang đo thực tế lệch thang train — đo bằng phân bố kích thước frame trên gate set, đúng bài học của [S5]: tiling bừa trên ảnh vừa thang chỉ tốn compute.
- **CTD:** chạy trên crop quanh frame Kiuyha + pad 15% thay vì toàn slice khi frame nhỏ — mask nét hơn ở cùng ngân sách pixel (cần đo A/B trên gate).

**Chi phí (ước lượng):** Crop LaMa: giảm 2–4× thời gian LaMa so với full-slice (theo [S16] ~4–5×, lấy bảo thủ). Tiling Kiuyha: ×3–6 lượt Kiuyha chỉ trên slice được chọn (Kiuyha rẻ; tổng chapter +5–10%).

**Rủi ro/giới hạn:** Crop quá chặt → LaMa thiếu context, screentone đứt đoạn ở biên mask; crop quá rộng → quay lại chi phí full-page. Tiling sinh box trùng/cắt đôi frame ở biên tile — bắt buộc overlap + gộp WBF/NMS toàn cục, và frame lớn hơn tile sẽ bị cắt (SAHI gốc cảnh báo điều này [S4]) nên luôn giữ lượt full-slice làm nền.

### 4. TTA — test-time augmentation

**Cơ chế:** Chạy model trên nhiều biến đổi của cùng ảnh (flip, xoay, đa thang), biến đổi ngược kết quả rồi gộp (trung bình xác suất / bỏ phiếu).

**Bằng chứng:**
- **Moshkov et al., Scientific Reports 2020** (PMC7081314): TTA đơn giản (flip/xoay + gộp đúng cách) cải thiện đáng kể cả U-Net lẫn Mask R-CNN; đẩy điểm tốt nhất của Data Science Bowl 2018 từ **0.633 lên 0.644**; với Mask R-CNN, delta mAP trung bình **~0.01–0.02** trên mọi split/checkpoint [S1]. Paper cũng ghi nhận TTA chủ yếu sửa biên đối tượng và cứu case không chắc (xoá false positive / thêm true positive còn thiếu), đổi lại tốn thời gian dự đoán theo số augmentation [S1].
- TTA còn cho **ước lượng uncertainty miễn phí**: mức bất đồng giữa các lượt TTA là tín hiệu độ khó dùng cho pattern 10/12 (cùng họ ý tưởng với vote agreement ở [S13]).

**Áp vào stack (cụ thể):**
- **Kiuyha:** flip ngang + flip dọc (2 lượt thêm) — text manga không bất biến theo xoay 90° nên tránh xoay; flip giữ nguyên tính đọc được của khung chữ ở mức hình học (detector tìm khung, không đọc chữ). Gộp 3 lượt bằng WBF (pattern 5). Ưu tiên bật TTA cho lượt **kiểm tra** (pattern 1) và slice khó, không nhất thiết mọi slice.
- **CTD:** trung bình soft-mask qua flip ngang/dọc trước khi threshold — mask biên ổn định hơn, giảm răng cưa; đo bằng mask coverage trên gate (case p17 letter-box đã biết của dự án là ứng viên đo trực tiếp).
- **LaMa:** TTA cho inpainting ít giá trị (đầu ra là ảnh, trung bình nhiều lượt làm mờ screentone) — không khuyến nghị; thay bằng Best-of-N (pattern 8) cho vùng khó.

**Chi phí (ước lượng):** ×3 lượt Kiuyha + ×3 lượt CTD nếu bật toàn bộ; vì 2 model này rẻ hơn LaMa nhiều, tổng chapter +15–30% (ước lượng). Bật chọn lọc (chỉ lượt kiểm tra + slice khó) giảm còn +5–10%.

**Rủi ro/giới hạn:** TTA chỉ giúp khi model gần đúng — lỗi hệ thống (thiếu hẳn lớp SFX trắng trong dữ liệu train) không được cứu bởi flip. Gộp sai cách (NMS thay vì WBF/trung bình) có thể làm tệ hơn single-pass. Mỗi augmentation thêm là chi phí tuyến tính; 8 lượt TTA kiểu D4 đầy đủ là lãng phí cho detector YOLO nhanh nhưng vẫn nhân thời gian.

### 5. Self-consistency voting / ensemble WBF

**Cơ chế:** Nhiều lượt dự đoán độc lập (khác checkpoint, khác augmentation, khác ngưỡng) bỏ phiếu; đồng thuận cao = tin được, chia rẽ = tín hiệu leo thang.

**Bằng chứng:**
- **Weighted Boxes Fusion** (Solovyev et al., arXiv:1910.13302): thay vì loại box như NMS, WBF dùng mọi box đề xuất, tọa độ gộp = trung bình có trọng số confidence; đạt kết quả top ở Open Images/COCO challenge tracks [S6]. Ứng dụng độc lập: ensemble YOLOv7 + WBF cải thiện **10% mAP** so với single model mặc định trên bài toán defect detection [S6b].
- **Self-consistency** gốc (Wang et al., ICLR 2023) cho LLM reasoning; chuyển sang vision: **EvoQuality** (arXiv:2509.25787) dùng pairwise majority voting tự nhất quán để tạo pseudo-label chất lượng ảnh, tăng **31.8% PLCC** zero-shot [S30]. **CascadeMind** (arXiv:2601.19931) đo trực tiếp: case đồng thuận ≥7/8 phiếu đạt **85%** accuracy, phiếu chia rẽ **67%**, hoà phiếu **61%** — mức đồng thuận là tín hiệu độ khó đơn điệu, dùng để route: đồng thuận cao chốt nhanh, chia rẽ leo thang thêm lượt lấy mẫu [S13].

**Áp vào stack (cụ thể):**
- **Kiuyha multi-checkpoint voting:** production đã có chuỗi nextleg → dm5s2 → NEW5. Chạy 2 checkpoint (nextleg + dm5s2) trên slice khó, gộp WBF; frame chỉ 1 checkpoint thấy với confidence thấp → đánh dấu không chắc, đưa vào đường kiểm tra kỹ (CTD crop zoom). Frame cả hai đồng thuận → chốt ngay.
- **CTD multi-threshold voting:** soft-mask threshold ở 3 mức (ví dụ 0.3/0.5/0.7); pixel chỉ vào mask cuối khi ≥2/3 mức đồng ý cho vùng thường, nhưng vùng SFX/glow dùng luật union có kiểm soát — hai luật này phải đo riêng trên gate, không trộn.
- Điểm đồng thuận (số phiếu/3, độ lệch IoU giữa các lượt) ghi vào metadata vùng → đầu vào cho pattern 10 (hiệu chỉnh ngưỡng) và pattern 12 (phân bổ ngân sách).

**Chi phí (ước lượng):** ×2 lượt Kiuyha (checkpoint thứ hai) trên slice chọn lọc; WBF gộp gần như miễn phí. CTD multi-threshold: 0 lượt model thêm (chỉ threshold lại soft-mask đã có) — voting rẻ nhất trong báo cáo này.

**Rủi ro/giới hạn:** Ensemble các checkpoint cùng họ dữ liệu train có lỗi tương quan — voting không cứu điểm mù chung của dữ liệu. WBF cần tune ngưỡng IoU gộp (paper gốc thấy ~0.55 gần tối ưu [S6]); gộp sai làm frame phình (overshoot — chỉ số dự án đã theo dõi). Voting làm tăng recall nhưng có thể giảm precision nếu luật union lỏng.

### 6. Feedback-guided retry — thử lại có định hướng, có giới hạn

**Cơ chế:** Khi verifier báo fail, không chạy lại y hệt; mỗi vòng retry đổi **một biến có tên** dựa trên loại fail, tối đa 2 vòng, hết vòng thì abstain/escalate.

**Bằng chứng:**
- **Self-Refine** (Madaan et al., NeurIPS 2023, arXiv:2303.17651): vòng generate → feedback → refine bằng cùng một model, không train thêm; cải thiện **~20% tuyệt đối trung bình** trên 7 task so với one-step generation [S11]. Bài học chuyển giao không phải con số mà là cấu trúc: feedback phải **chỉ đích danh khuyết điểm + hành động sửa**, và có điều kiện dừng.
- **Towards the Unseen** (ICCV 2021): iterative text recognition với feedback module học từ phân bố lỗi thật; **+10.5% Word Recognition Accuracy** trên IAM ở setup disjoint (từ chưa từng thấy), accuracy đạt đỉnh ở **vòng lặp thứ 2**, chi phí feedback chỉ ~2.19ms/vòng [S12] — bằng chứng trực tiếp trong domain text recognition rằng 1–2 vòng sửa có định hướng là đủ, vòng thêm không còn lợi.
- Self-Correcting IDP giới hạn **3 vòng sửa**, mỗi vòng model thấy lịch sử ứng viên đã thử + verdict để không lặp lại guess đã fail [S10] — nguyên tắc "không thử lại cùng một cấu hình" nên sao chép nguyên văn.

**Áp vào stack (cụ thể):** Bảng luật retry xác định (không dùng LLM quyết định):
- Ghost còn sót (CTD mask trong vùng clean > ngưỡng) → vòng 1: dilation +4px và mask-threshold −0.1, clean lại **chỉ vùng đó** bằng LaMa. Vòng 2: dilation +8px, crop pad ×1.5.
- Frame bị bỏ sót ở lượt kiểm tra (Kiuyha thấy frame mới) → thêm frame đó vào danh sách, chạy CTD + clean như vùng thường.
- Art bị phá ngoài mask (pixel ngoài mask lệch) → thu hẹp mask (erosion 2px), chuyển engine xuống smart-fill nếu vùng phẳng, hoặc giữ gốc + flag nếu vẫn fail.
- Screentone đứt/gãy (heuristic: năng lượng tần số cao trong vùng clean lệch mạnh so với vành ngoài) → đổi crop pad lớn hơn, hoặc chuyển Hayai → LaMa.
- Mọi vòng ghi log: loại fail, biến đã đổi, kết quả — đây là dữ liệu để biết biến nào thật sự cứu được loại lỗi nào, và khi một luật retry không còn cứu được case nào trên gate nữa thì xoá luật (GOAT).

**Chi phí (ước lượng):** Chỉ vùng fail chạy lại; nếu tỉ lệ fail vòng 1 là 10–20% vùng (cần đo), chi phí thêm ~5–15% tổng thời gian clean.

**Rủi ro/giới hạn:** Retry mù (đổi nhiều biến cùng lúc, không giới hạn vòng) biến thành rescue code phình to — đúng thứ GOAT muốn xoá. Kỷ luật bắt buộc: tối đa 2 vòng, 1 biến/vòng, mọi luật retry phải có số liệu cứu-case trên gate; luật không cứu được case nào sau 2 đợt gate thì bị xoá.

### 7. Critic/verifier model ngoài (VLM judge / quality scorer)

**Cơ chế:** Model riêng (không phải model sinh kết quả) chấm chất lượng đầu ra và/hoặc chỉ ra lỗi cụ thể; điểm số điều khiển retry/escalate/abstain.

**Bằng chứng:**
- **OmniVerifier** (ICLR 2026 Oral): verifier generative 7B đạt **0.653 trên ViVerBench, vượt GPT-4o (0.645)**, +8.3 điểm so với base model; vòng lặp sequential verifier→edit (OmniVerifier-TTS) tăng **+3.7 điểm T2I-ReasonBench, +4.3 điểm GenEval++** và thắng Best-of-10 song song trong khi chỉ tốn **47% thời gian** [S9]. Điểm mấu chốt: verifier **sinh ra lời phê bình + chỉ dẫn sửa cụ thể**, không chỉ cho điểm — và sequential sửa-có-định-hướng thắng sinh-nhiều-rồi-chọn.
- **EXTRACTCONF** (document extraction): scorer đa tín hiệu (bất đồng giữa 2 lượt đọc cấu trúc khác nhau + OCR + chất lượng ảnh + layout) đạt **0.928 ROC AUC**, giảm selective risk **70%** so với logprob-mean; dải confidence cao nhất đạt 99.1% accuracy [S15] — mẫu cho scorer nhẹ không cần VLM.

**Áp vào stack (cụ thể):**
- **Scorer nhẹ trước (khuyến nghị):** hàm chấm vùng clean từ tín hiệu đã có sẵn — diện tích ghost-mask (pattern 1), độ lệch pixel ngoài mask, độ lệch thống kê screentone trong/ngoài vùng, điểm đồng thuận voting (pattern 5). Không thêm model nào; đây là verifier "miễn phí" và nên làm trước mọi VLM judge.
- **VLM judge chọn lọc:** chỉ cho vùng mà scorer nhẹ ở vùng xám (không pass rõ, không fail rõ) — dự kiến 5–10% vùng, tập trung ở glow/SFX trắng/free-text trên art phức tạp. VLM nhận crop trước/sau + mask, trả verdict có cấu trúc (pass / ghost / phá-art / tone-gãy) + vị trí lỗi. Verdict điều khiển retry (pattern 6) hoặc Agnes.
- Không dùng VLM chấm mọi vùng: chi phí API + độ trễ phá vỡ ngân sách ~$0.19–0.39/chapter hiện tại của dự án.

**Chi phí (ước lượng):** Scorer nhẹ +2–5% (toàn phép toán ảnh rẻ). VLM judge: 5–10% vùng × 1 call/vùng; cần đo giá thực tế theo lane đang dùng trước khi bật.

**Rủi ro/giới hạn:** VLM judge có điểm mù riêng với screentone manga B/W và SFX stylized (dự án đã ghi nhận lane vision yếu ở SFX stylized khó). Judge sai tự tin nguy hiểm hơn không có judge. Mọi verdict VLM phải được kiểm chứng bằng gate có nhãn người trước khi tin — đo độ đồng thuận judge-vs-người trên mẫu vùng thật, đúng tinh thần Trust or Escalate [S8].

### 8. Best-of-N + verifier reranking cho LaMa

**Cơ chế:** Sinh N ứng viên clean khác nhau cho cùng vùng, verifier (pattern 7) chọn ứng viên tốt nhất thay vì lấy ứng viên đầu tiên.

**Bằng chứng:** OmniVerifier-TTS cho thấy sequential sửa-có-phê-bình thắng Best-of-10 song song với 47% thời gian [S9] — tức Best-of-N thuần là phương án dự phòng khi không có phê bình cụ thể; khi verifier chỉ chấm điểm được (không chỉ được cách sửa), Best-of-N + rerank là cách dùng điểm số đó. Trong inpainting, "ứng viên khác nhau" tạo bằng cách đổi dilation/crop/engine — rẻ và đa dạng thật, không cần sampling ngẫu nhiên.

**Áp vào stack (cụ thể):** Chỉ cho vùng đã fail retry vòng 1 (pattern 6): sinh 3 ứng viên — (a) LaMa dilation+4, (b) LaMa crop pad ×2, (c) Hayai (engine khác hẳn). Scorer nhẹ chấm cả 3 (ghost, phá-art, tone), chọn điểm tốt nhất; cả 3 đều dưới ngưỡng → abstain (pattern 9) hoặc Agnes.

**Chi phí (ước lượng):** ×3 LaMa trên ~5–10% vùng khó → +10–20% tổng thời gian LaMa. Không áp cho vùng thường.

**Rủi ro/giới hạn:** Reranking chỉ tốt bằng scorer; scorer lệch (ví dụ thưởng vùng quá mịn) sẽ chọn ứng viên mờ tone. Đa dạng ứng viên thấp (3 ứng viên gần giống nhau) thì Best-of-N chỉ tốn compute. Cần đo: trên gate, ứng viên được chọn có thật sự tốt hơn ứng viên mặc định không (win-rate), nếu win-rate <60% thì tắt pattern.

### 9. Selective prediction / abstention — giữ gốc thay vì clean bừa

**Cơ chế:** Hệ thống được phép nói "không chắc" ở mức **từng vùng**: vùng không đạt ngưỡng tin cậy thì không clean, giữ nguyên text gốc và đưa vào review list. Thà để text gốc nhìn thấy được còn hơn clean sai phá art hoặc để ghost nửa vời.

**Bằng chứng:**
- **Geifman & El-Yaniv (NeurIPS 2017, arXiv:1705.08500):** selective classifier cho phép đặt mức rủi ro mục tiêu; trên ImageNet đạt **lỗi top-5 2% được bảo đảm với xác suất 99.9% ở ~60% coverage** [S14] — định lượng hoá đánh đổi coverage/risk bằng đường cong risk–coverage.
- Thực hành document AI: quyết định ở mức từng field/vùng (không phải cả tài liệu), coverage = tỉ lệ tự động duyệt, selective risk = tỉ lệ sai trong phần đã duyệt; ngưỡng chọn từ đường cong risk–coverage trên dữ liệu held-out [S31]. Bear áp đúng nguyên tắc này cho manga: vùng không engine nào pass thì "left exactly as it was and listed for review" [S17].

**Áp vào stack (cụ thể):**
- Mỗi vùng có điểm tin cậy tổng hợp (từ pattern 5/7/10). Dưới ngưỡng: giữ gốc, ghi vào review list của chapter kèm lý do (ghost-không-sửa-được / phá-art / tone-gãy / frame-không-chắc).
- Review list là sản phẩm bàn giao thật: người dùng duyệt đúng các vùng máy không chắc thay vì rà cả chapter. Đồng thời review list = hard-case dataset có nhãn (người sửa → nhãn train).
- Báo cáo chapter phải nêu coverage (tỉ lệ vùng tự động clean đạt gate) bên cạnh số vùng abstain — không báo "clean xong 100%" khi thực chất đã abstain.

**Chi phí:** ~0 compute. Chi phí thật là công người duyệt review list — phải giữ abstention rate thấp (mục tiêu <5% vùng) bằng cascade+retry trước khi abstain.

**Rủi ro/giới hạn:** Abstention quá tay biến app thành máy sinh việc cho người. Ngưỡng abstain đặt theo cảm tính sẽ trôi; bắt buộc chọn ngưỡng từ đường cong risk–coverage đo trên gate set (pattern 10). Vùng abstain giữ text gốc nghĩa là bản dịch thiếu vùng đó — render phải biết vùng abstain để không đặt chữ dịch chồng lên text gốc chưa xoá.

### 10. Conformal / uncertainty routing — hiệu chỉnh ngưỡng có bảo đảm thống kê

**Cơ chế:** Dùng một calibration set có nhãn để biến điểm số thô (confidence, diện tích ghost, điểm đồng thuận) thành ngưỡng quyết định có bảo đảm bao phủ (coverage guarantee), thay vì ngưỡng đặt tay.

**Bằng chứng:**
- **Tayebati et al. (arXiv:2502.06884):** learnable conformal abstention cho LLM/VLM — accuracy **+3.2%**, AUROC phát hiện hallucination **+22.19%**, AUARC selective generation **+21.17%**, lỗi hiệu chỉnh giảm **70–85%** so với conformal tĩnh [S18].
- **Dual-threshold conformal** (Kumar et al., arXiv:2502.07255): kết hợp ngưỡng conformal (bảo đảm coverage ≥1−α) với ngưỡng abstention tối ưu theo ROC; AUC **0.993→0.995** dưới nhiễu nặng, coverage **>90%**, abstention tự thích ứng **13.5%→63.4%** theo độ khó môi trường [S19].
- Nền tảng: conformal prediction cho prediction set chứa đáp án đúng với xác suất ≥1−α mà không giả định phân bố (Angelopoulos & Bates, arXiv:2107.07511) [S32]; conformal risk control mở rộng bảo đảm sang loss tuỳ chọn như tỉ lệ false-negative (arXiv:2208.02814) [S33] — đúng dạng bảo đảm dự án cần: "tỉ lệ lost-dialogue ≤ x% với xác suất cao".

**Áp vào stack (cụ thể):**
- Xây calibration set từ gate set hiện có: mỗi vùng có điểm số (ghost-area, vote-agreement, scorer) + nhãn đúng/sai theo gate người. Hiệu chỉnh 3 ngưỡng: (a) ngưỡng ghost-fail cho pattern 1, (b) ngưỡng leo thang cascade pattern 2, (c) ngưỡng abstain pattern 9 — mỗi ngưỡng chọn để đạt mục tiêu rủi ro định trước (ví dụ lost-dialogue ≤1%).
- Hiệu chỉnh lại mỗi khi đổi checkpoint Kiuyha/CTD/LaMa (ngưỡng cũ mất hiệu lực khi model đổi — đây là chi phí vận hành thật của pattern).
- Uncertainty routing: vùng có điểm số nằm trong dải không chắc của conformal set → route sang đường đắt hơn (TTA, Best-of-N, VLM judge) thay vì quyết định cứng.

**Chi phí:** ~0 lúc chạy. Chi phí offline: duy trì calibration set có nhãn (dùng chính gate set + review list đã sửa của pattern 9 — vòng lặp tự nuôi).

**Rủi ro/giới hạn:** Bảo đảm conformal giả định calibration set và dữ liệu chạy **cùng phân bố**; series mới/style mới phá giả định này — cần hiệu chỉnh theo nhóm (manga B/W riêng, manhwa màu riêng, đúng hướng tách pipeline hiện tại của dự án). Calibration set nhỏ (<200 vùng) cho ngưỡng nhiễu. Conformal không sửa được điểm số tệ: nếu scorer không tương quan với lỗi thật, ngưỡng nào cũng vô nghĩa — đo AUC của scorer trước.

### 11. Chapter-level memory / test-time adaptation nhẹ

**Cơ chế:** Chapter là một miền (domain) nhất quán: cùng artist, cùng font, cùng screentone, cùng palette. Tận dụng tính nhất quán đó: học thống kê của chapter từ các slice đầu để chỉnh ngưỡng/route cho các slice sau, thay vì xử lý mỗi slice độc lập như nhau.

**Bằng chứng:**
- **Tent** (Wang et al., ICLR 2021, arXiv:2006.10726): fully test-time adaptation bằng entropy minimization, chỉ cập nhật <1% tham số (thống kê norm + affine); ImageNet-C error **44.0%** so với 49.9% test-time normalization và 50.2% robust training [S20]. Tent đầy đủ cần backward pass — không áp trực tiếp cho ONNX inference; nhưng nguyên tắc "thống kê của miền test tự nó là tín hiệu" chuyển giao được ở dạng nhẹ hơn (xem dưới).
- **Level-wise multimodal memory** (arXiv:2610.18238): cho document dài, giữ một tập compact các trang đại diện đã xử lý làm bộ nhớ để giữ nhất quán toàn cục thay vì xử lý từng trang độc lập; benchmark 250 tài liệu / 11,212 trang [S21]. Thực hành OCR đa trang tương tự: rolling context (1,500 ký tự trang trước + summary cô đọng mỗi 10 trang) giúp trang sau hiểu viết tắt/bảng nối tiếp [S34].

**Áp vào stack (cụ thể — dạng nhẹ, không backward):**
- **Hồ sơ chapter (chapter profile)** tính sau 5 slice đầu: phân bố kích thước frame Kiuyha, tỉ lệ vùng phẳng/screentone, tần số screentone chủ đạo (FFT peak), mức confidence trung bình CTD. Dùng hồ sơ để: (a) chọn ngưỡng ghost/cascade khởi đầu cho chapter thay vì ngưỡng toàn cục, (b) dự báo ngân sách (pattern 12), (c) phát hiện slice lệch miền (flashback đổi style) để route sang đường kỹ hơn.
- **Style memory cho LaMa:** nhớ crop-pad/dilation đã thắng ở các vùng tương tự trong chapter (theo loại vùng) làm mặc định cho vùng sau — giảm số vòng retry.
- **Không** làm Tent-style cập nhật trọng số lúc chạy: stack ONNX + yêu cầu output-equivalence của dự án khiến backward lúc inference là rủi ro không đáng; mọi "học" ở mức thống kê/ngưỡng, tắt được bằng một cờ.

**Chi phí (ước lượng):** +0–2% (thống kê FFT/histogram rẻ). Chi phí thật là độ phức tạp trạng thái: chapter profile phải reset đúng biên chapter, log đầy đủ để tái lập kết quả.

**Rủi ro/giới hạn:** Chapter đổi style giữa chừng (flashback, đổi artist) làm hồ sơ đầu chapter gây hại cho phần sau — cần phát hiện drift và reset hồ sơ. Học ngưỡng từ chính đầu ra của model (không nhãn) có thể tự củng cố lỗi (confirmation bias): hồ sơ chỉ được chỉnh ngưỡng trong biên hẹp quanh ngưỡng đã hiệu chỉnh bằng pattern 10, không tự do.

### 12. Budget-aware scheduling — phân bổ compute theo độ khó

**Cơ chế:** Ngân sách thời gian/compute của chapter là hữu hạn; phân bổ không đều: slice dễ chạy đường rẻ, slice khó nhận phần ngân sách tiết kiệm được (TTA, retry, Best-of-N).

**Bằng chứng:**
- **MSDNet** (Huang et al., arXiv:1703.09844) đặt nền cho **budgeted batch classification**: một ngân sách tính toán cố định cho cả batch được tiêu không đều giữa case dễ/khó để tối đa hoá accuracy trung bình, và anytime classification cho phép xuất kết quả tại bất kỳ thời điểm nào [S22].
- **EcoFrame** (arXiv:2608.03918): entropy-gated budget scheduling — entropy đầu ra dưới ngưỡng thì dừng sớm, trên ngưỡng mới mở rộng ngân sách bằng chứng; case dễ exit ở end-to-end **0.51s** so với **3.47s** cho case cần mở rộng [S23] — định lượng hoá lợi ích dừng sớm theo độ không chắc.
- Early-exit networks nói chung: case tự tin thoát sớm giảm thời gian inference trung bình mà không mất accuracy tương ứng [S35].

**Áp vào stack (cụ thể):**
- Hai lượt chạy chapter: lượt 1 chạy đường rẻ cho mọi slice (Kiuyha single-pass, cascade mặc định, ghost-check). Tính điểm độ khó/slice từ tín hiệu lượt 1 (tỉ lệ vùng fail, vote disagreement, mật độ SFX). Lượt 2 phân bổ ngân sách còn lại cho slice khó nhất trước: TTA + retry sâu + Best-of-N; dừng khi hết ngân sách thời gian chapter (ví dụ mục tiêu 15–20 phút/chapter hiện tại của dự án).
- Slice không có text (Kiuyha 0 frame, confidence cao) bỏ qua toàn bộ clean — early-exit ở mức slice.
- Báo cáo chapter ghi ngân sách đã tiêu theo slice để lần chạy sau dự báo được.

**Chi phí:** Trung tính đến âm: tái phân bổ ngân sách cố định, không tăng tổng. Chi phí là độ phức tạp điều phối 2 lượt + cần điểm độ khó đáng tin (từ pattern 5/10).

**Rủi ro/giới hạn:** Điểm độ khó sai → ngân sách dồn nhầm slice. Lịch 2 lượt làm tăng độ trễ cảm nhận (slice khó xong muộn) — không vấn đề cho batch chapter nhưng không hợp nếu sau này cần preview tương tác. Ngân sách cứng có thể cắt đúng lúc slice cuối khó bất thường; giữ quỹ dự phòng 10%.

---

## Thứ tự triển khai đề xuất (theo giá trị/chi phí)

1. **Pattern 1 + 6 + 9 (vòng kiểm tra–sửa–abstain):** một cụm duy nhất, dùng model sẵn có, bắt lỗi đắt nhất (ghost/missed dialogue), sinh hard-case data. Đây là nền cho mọi pattern khác.
2. **Pattern 2 (cascade):** tiết kiệm compute lớn nhất, mở ngân sách cho các pattern đắt hơn.
3. **Pattern 3 (input conditioning):** chuẩn hoá crop LaMa + tiling chọn lọc Kiuyha — rẻ, hiệu quả đã có số liệu domain.
4. **Pattern 4 + 5 (TTA + WBF voting):** tăng recall Kiuyha/CTD không đụng weights; đồng thời sinh tín hiệu uncertainty.
5. **Pattern 10 (conformal):** hiệu chỉnh mọi ngưỡng ở trên bằng gate set — làm ngay khi có calibration set đủ lớn, không đợi.
6. **Pattern 7/8/11/12:** lớp thứ hai — scorer nhẹ trước VLM; Best-of-N chỉ cho vùng fail; chapter profile dạng nhẹ; scheduling khi thời gian chapter thành nút thắt.

Mỗi pattern khi bật phải qua ablation ON/OFF trên gate: giữ lại chỉ khi số liệu chứng minh còn cần — và mục tiêu dài hạn là tắt dần từng pattern khi leg train tương ứng làm model đủ mạnh (GOAT).

## Nguồn

- [S1] Moshkov et al., "Test-time augmentation for deep learning-based cell segmentation on microscopy images", Scientific Reports 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7081314/
- [S4] Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022, arXiv:2202.06934. https://arxiv.org/abs/2202.06934v4
- [S5] Becker et al., "When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion for Small Object Detection", arXiv:2611.12657. https://arxiv.org/html/2611.12657v3
- [S6] Solovyev, Wang, Gabruseva, "Weighted boxes fusion: Ensembling boxes from different object detection models", arXiv:1910.13302. https://ar5iv.labs.arxiv.org/html/1910.13302
- [S6b] Dehaerne & Dey, "Optimizing YOLOv7 for Semiconductor Defect Detection", arXiv:2302.09565. https://arxiv.org/pdf/2302.09565
- [S7] Chen, Zaharia, Zou, "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance", arXiv:2305.05176 (2023). https://arxiv.org/abs/2305.05176?context=cs.AI
- [S8] Jung, Brahman, Choi, "Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement", ICLR 2025, arXiv:2407.18370. https://proceedings.iclr.cc/paper_files/paper/2025/file/08dabd5345b37fffcbe335bd578b15a0-Paper-Conference.pdf
- [S9] "Generative Universal Verifier as Multimodal Meta-Reasoner" (OmniVerifier), ICLR 2026 Oral. https://en.papernotes.org/ICLR2026/vlm_reasoning/generative_universal_verifier_as_multimodal_meta-reasoner/
- [S10] "Self-Correcting Extraction from Handwritten Forms via External Verifiers" (Self-Correcting IDP), arXiv:2612.09404. https://arxiv.org/html/2612.09404v1 ; bài viết production: https://nttdata-aivista.com/blog/part-2-inside-the-self-correcting-agent
- [S11] Madaan et al., "Self-Refine: Iterative Refinement with Self-Feedback", NeurIPS 2023, arXiv:2303.17651. https://arxiv.org/html/2303.17651
- [S12] "Towards the Unseen: Iterative Text Recognition by Distilling from Errors", ICCV 2021. https://lacuna.tiptreesystems.com/work/towards-the-unseen-iterative-text-recognition-by-distilling
- [S13] Kawada, "CascadeMind at SemEval-2026 Task 4: A Hybrid Neuro-Symbolic Cascade for Narrative Similarity", arXiv:2601.19931. https://arxiv.org/pdf/2601.19931
- [S14] Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS 2017, arXiv:1705.08500. https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/1705/1705.08500v2.pdf
- [S15] Kumar, "Beyond Logprobs: A Multi-Signal Confidence Engine for LLM-Based Document Field Extraction" (EXTRACTCONF), RobustifAI Workshop IJCAI-ECAI 2026. https://pub-fad10fba280c45dba0823fd585acc08c.r2.dev/pdf/2606.24420.pdf?v=1789260032
- [S16] BulganRdn/manga-text-cleaner (GitHub README: LaMa trên crop ~2s/trang vs 8–10s full-page; ngưỡng CTD thực hành). https://@github.com/BulganRdn/manga-text-cleaner
- [S17] k-omiq/Bear — Manga Cleaner (GitHub README: lightest-engine routing, quality check leo thang Fill→LaMa, vùng fail giữ gốc + review). http://github.com:443/k-omiq/Bear
- [S18] Tayebati et al., "Learning Conformal Abstention Policies for Adaptive Risk Management in Large Language and Vision-Language Models", arXiv:2502.06884. https://ar5iv.labs.arxiv.org/html/2502.06884
- [S19] Kumar et al., "Beyond Confidence: Adaptive Abstention in Dual-Threshold Conformal Prediction for Autonomous System Perception", arXiv:2502.07255. https://arxiv.org/pdf/2502.07255
- [S20] Wang et al., "Tent: Fully Test-Time Adaptation by Entropy Minimization", ICLR 2021, arXiv:2006.10726. https://openreview.net/pdf/4de0af9691a5dcc52de7de756676fded33d037ef.pdf
- [S21] Chen et al., "Heading Hierarchy Reconstruction for Complex and Long Documents with Level-Wise Multimodal Memory", arXiv:2610.18238. https://arxiv.org/html/2610.18238
- [S22] Huang et al., "Multi-Scale Dense Networks for Resource Efficient Image Classification" (MSDNet), arXiv:1703.09844. https://ar5iv.labs.arxiv.org/html/1703.09844
- [S23] Li et al., "When and Where to Look: Adaptive Visual Evidence Scheduling for Efficient Long Video Understanding" (EcoFrame), arXiv:2608.03918. https://arxiv.org/pdf/2608.03918.pdf
- [S24] "Feedback loop from AI to OCR" (thực hành OCR pipeline: confidence/validation fail → re-OCR có giới hạn). https://theneuralbase.com/ocr-for-ai/learn/advanced/feedback-loop-from-ai-to-ocr/
- [S25] Fanconi & van der Schaar, "Cascaded Language Models for Cost-Effective Human–AI Decision-Making", NeurIPS 2025. https://www.proceedings.com/content/085/085713-0388open.pdf
- [S26] Moretti & Jin, "Adaptive Slicing-Assisted Hyper Inference for Enhanced Small Object Detection in High-Resolution Imagery" (ASAHI), arXiv:2604.19233. https://arxiv.org/html/2604.19233v1
- [S27] Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions" (LaMa), WACV 2022, arXiv:2109.07161. http://arxiv.cnoctave.top/pdf/2109.07161
- [S28] "Maskless Selective Object Removal via a Dual-Pipeline Framework with SAM–SDXL and LaMa", AI 2026, 7, 284 (crop vuông + closing/dilation/feathering; LaMa 1.31s vs diffusion 29.60s). https://mdpi-res.com/d_attachment/ai/ai-07-00284/article_deploy/ai-07-00284.pdf?version=1785229621
- [S29] Dharshan-J/Bubble-Text-Remover-GPU (GitHub README: dilation mặc định 5px, 9–13px khi còn viền mờ; crop-inpaint). https://github.com/Dharshan-J/Bubble-Text-Remover-GPU
- [S30] Wen et al., "Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking" (EvoQuality), arXiv:2509.25787. https://arxiv.org/pdf/2509.25787
- [S31] Arize AI, "What Is Abstention" (selective prediction, coverage/selective risk, risk–coverage curve trong production). https://arize.com/glossary/abstention/
- [S32] Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", arXiv:2107.07511 (trích qua [S33] survey selective decisions). https://thakur-nandan.github.io/learning-stack/decisions/evaluation/selective-decisions/
- [S33] Angelopoulos et al., "Conformal Risk Control", arXiv:2208.02814 (trích qua survey trên). https://thakur-nandan.github.io/learning-stack/decisions/evaluation/selective-decisions/
- [S34] Paperless OCR Enhanced (multi-page rolling context thực hành). https://www.blakemccarn.dev/work/paperless-ocr-enhanced
- [S35] Sixdenier et al., "Early-Exit Neural Architecture Search for Energy-Harvesting Edge Computing" (early-exit giảm compute cho case tự tin). https://markdeutel.github.io/files/paper_mcsoc25_ee.pdf

**Ghi chú trung thực:** Một số nguồn 2026 (arXiv:26xx) là preprint/pilot gần đây, chưa qua kiểm chứng dài hạn như các paper 2017–2023; các con số của chúng được báo cáo nguyên văn từ abstract/kết quả của chính paper, không suy rộng sang manga. Mọi con số "ước lượng" về chi phí trong báo cáo này cần được đo lại trên gate set của dự án trước khi dùng để quyết định.

---

# Phụ lục C — rig-hooks.md (nguyên văn)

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

---

# Phụ lục D — REPORT-round2.md (vòng 2, nguyên văn)

# Harness vòng 2 — H2 cascade hiệu chuẩn / H3 disagreement / H1 CTD-logit verifier (shadow)

**Ngày:** 2026-12-15 · **Order:** user 11:03 +07 — chạy vòng harness 2 theo cố vấn 1214 (session 5) + Gemini scoring (H2 0.848 · H3 0.786 · H1 0.773).
**Run:** smoke `49460639284` (fail H2: guard min-box) → fix 1 commit `393b280cb` → smoke `49461870098` 8/8 success → full `49462907178` **8/8 success**. Rig: `tools/harness-exp2/` + `.github/workflows/harness-exp2.yml` trên main `393b280cb`. Số dưới đây recompute từ summary/CSV gốc của run full.
**Nguyên tắc cố vấn:** harness = máy đo + máy đào hard-case, không ship rescue mới; mỗi scaffold phải có đường ablation xoá.

## TL;DR

1. **H2 — Hayai mặc định được xác nhận; cascade lên LaMa winner không đáng giữ.** Eval 51 slice/127 box: Hayai ghost 22.88 / fringe 53.14 / 36.7s; LaMa winner-only 24.29 / 61.23 / 140.6s (thua cả hai metric, chậm 3.8×). Oracle escalation chỉ mua ghost −0.80 (22.08) với 10/127 box. Predictor ridge R²=0.10, dự đoán min −0.389 không qua cổng −0.5 → cascade_pred leo thang 0 box. **Verdict: xoá cascade; Hayai ft2 là lane clean chính manhwa.**
2. **H3 — disagreement đo được nhưng re-decode mua 0.** Baseline trên main tái lập đúng số vòng 1 (lost 3/7). Disagreement rate 79–86% (bão hoà: lượt S0 là chuyên gia rời nhau). Targeted re-decode 27 box: **0 accept**. **Verdict: giữ disagreement làm máy đào hard-case (1.131 cluster), xoá targeted re-decode dạng hiện tại; TTA vẫn xoá.**
3. **H1 — verifier v2 đạt fire rate nhưng accept gần như 0.** Fire 77%→20–30% ✓, nhưng accept 2/604 box, residue −0.01% (v1: −4.1%), ghost 62 vs baseline 61. Component precision 0.05–0.24. **Verdict: không ship; giá trị thật là hard-case: 619 rejected high-score components + seed0 split (2 true-missed / 5 low-contrast / 11 false-box).**

## H2 — Hayai mặc định + cascade hiệu chuẩn (Wudang 102 slice, split 50/50 seed 42)

| Arm (eval 51 slice) | ghost_pct | fringe_pct | resid | clean_s | escalated |
|---|---|---|---|---|---|
| hayai_only | **22.88** | **53.14** | 0.289 | **36.7** | 0 |
| lama_winner_only | 24.29 | 61.23 | 0.289 | 140.6 | 0 |
| cascade_pred | 22.88 | 53.14 | 0.289 | 36.7 | **0** |
| cascade_oracle | **22.08** | 52.96 | 0.278 | 46.7 | 10/127 |

- Predictor ridge 6 features: calib R² ghost 0.100 / fringe 0.094; eval corr 0.236. Delta_ghost thật: mean +4.38, median 0.0, min −29.2; chỉ 10/127 box thoả (delta_ghost<−0.5 ∧ delta_fringe≤0). Ridge co dự đoán về mean → min pred −0.389, cổng −0.5 không bao giờ chạm (B_candidates=0; cap 12.5% không bị chạm).
- Oracle = cận trên thật: −0.80 ghost, −0.18 fringe, +10s. Không đáng chi phí duy trì cascade.
- Subset top15_ghost: oracle cũng leo thang 0 box (ghost 57.0 giữ nguyên) — vùng Hayai tệ nhất không phải vùng winner cứu được. top15_fringe: oracle 37.11→36.68 (2 box).
- Agnes arm chưa chạy (không có đường Agnes trong rig GitHub) — OPEN.
- Hard case: 10 oracle-helped box trong `per_box.csv` (delta đo thật) cho Hayai leg sau.

## H3 — S0 disagreement harness (main `393b280cb`, F2 in-app)

| Chapter | Arm | lost | partial | seed0_text | mask_ghost | ghost_risk | t_detect |
|---|---|---|---|---|---|---|---|
| wudang | s0_base | 3 | 3 | 7 | 1,654,052 | 37 | 1080.9 |
| | s0_target | 3 | 3 | 7 | 1,654,052 | 37 | 1083.8 |
| kowloon | s0_base | 7 | 6 | 6 | 182,882 | 35 | 196.7 |
| | s0_target | 7 | 6 | 6 | 182,882 | 35 | 198.8 |

- Baseline tái lập chính xác số vòng 1 (pin cũ) → kết luận TTA trung tính đứng vững trên main.
- Pass capture: 6/6 lượt S0 wrap được trên main, missing=[].
- Disagreement: wudang 1072 cluster/846 high (78.9%); kowloon 332/285 (85.8%). Singleton chiếm đa số high — metric đo chuyên môn hoá lượt, không đo uncertainty.
- Targeted re-decode (ngân sách chapter ≤5%): 27 box, **0 accept**; reject: 11 crop rỗng, 16 không confirm/add. Crop native đơn không tái lập ngữ cảnh đa lượt.
- Không lost flip → không ảnh eye-check H3 (đúng kỳ vọng).

## H1 — CTD-logit component verifier, SHADOW (604 box, 4 chapter)

| Arm | residue_px | Δresidue | grown Δ | ghost | fire | accepted |
|---|---|---|---|---|---|---|
| baseline A1 | 9,456,433 | — | — | 61 | 0% | — |
| verifier_v1 | 9,064,297 | −4.1% | +3.7% | **56** | 76.7% | — |
| shadow_tau30 | 9,455,676 | −0.01% | +0.05% | 62 | 30.1% | 2 |
| shadow_tau25 | 9,455,960 | −0.01% | +0.04% | 62 | 25.2% | 1 |
| shadow_tau20 | 9,455,960 | −0.01% | +0.04% | 62 | 20.2% | 1 |

- Mục tiêu cố vấn: fire 20–30% ✓; giữ ≥80% giảm residue ✗; ghost 53–56 ✗ (62); grown +2–3% ✓; wall ✓.
- Gốc: component precision pooled 0.049–0.244. Retry hạ threshold cộng component scorer không công nhận text-like; would-accept sweep: ≥0.6→9 box, ≥0.4→16, ≥0.25→22/604 — hạ cổng không cứu (coverage/matched cũng fail). Reject chủ đạo: no_added_pixels.
- Seed0 split (18): true_missed_text 2 · low_contrast 5 · false_box 11 — đa số seed0 là box Kiuyha giả; nhãn heuristic, cần eye-audit trước khi làm nhãn train.
- Eye-check 20 JPG (đã xem): flip ghost của cả hai verifier chủ yếu là nhiễu mép art (box0072 vệt lưỡi kiếm, box0094 residue mép nhỏ), không phải thoại đọc được — tác động usability của ±5 ghost box nhỏ.

## Verdict giữ/xoá

| Scaffold | Verdict | Bằng chứng |
|---|---|---|
| Hayai ft2 lane clean chính manhwa | **GIỮ (mặc định)** | Thắng winner ghost/fringe, nhanh 3.8× |
| Cascade Hayai→LaMa winner | **XOÁ** | Oracle −0.80 ghost; predictor R²=0.10, 0 box qua cổng |
| Kiuyha TTA 1.5× | **XOÁ (giữ vòng 1)** | Baseline main = số pin cũ; TTA trung tính |
| S0 disagreement miner | **GIỮ shadow/hard-case** | 1.131 cluster xuất ra, ~0 compute thêm |
| Targeted native-crop re-decode | **XOÁ dạng hiện tại** | 27/27 reject |
| CTD verifier v1/v2 | **Không ship; v2 giữ làm máy đào hard-case** | v1 fire 77%; v2 accept 2/604, precision 0.05–0.24 |
| Ghost-hunt (H4) | **Vòng sau, shadow** | Tín hiệu chọn leo thang duy nhất còn hứa hẹn |

## Obstacles / OPEN

- H2 calibration 50/50 cùng chapter (LOCO không làm được, package 1 chapter); Agnes arm chưa chạy; screentone-heavy là proxy Laplacian; eye/ rỗng (selection keyed trên B flips, B=0 — oracle flips chưa xuất ảnh).
- H3 disagreement metric bão hoà — cần chuẩn hoá theo vai trò lượt trước khi làm cổng.
- H1 đo trên appcopy pin ctd-a1-e2e (prob cache gắn decode đó), chưa trên `letter_mask` main; scorer weights là prior chưa fit; nhãn seed0 heuristic.
- VM disk quota chạm trần khi copy artifact — workspace giữ summary/hard_cases/per_box H2; CSV đầy đủ + eye JPG còn trong artifact run `49462907178` (retention 14 ngày).
- Chưa đo: ghost-hunt shadow (H4), CTD multi-threshold voting, chapter memory, budget scheduling.

## Hard cases ở đâu

- H1: `round2-results/harness2-h1-*/h1-*/hard_cases.json` (619 rejected high-score components, 18 seed0 + evidence, ghost flips); `components.csv` trong artifact run.
- H2: `round2-results/harness2-h2-cascade2/h2/per_box.csv` (10 oracle-helped box).
- H3: `round2-results/harness2-h3-*/h3-*/hard_cases.json` (1.131 high-disagreement cluster + quyết định + GT overlap).

---

# Phụ lục E — REPORT-round3.md (vòng 3, nguyên văn)

# Harness vòng 3 — H4 ghost-hunt shadow + CTD scorer fit

**Ngày:** 2026-12-15 · **Order:** user 12:41 +07 — chạy H4 ghost-hunt shadow + fit scorer CTD từ components.csv.
**Runs:** H4 full `49474741294` success 3/3 (rig `tools/harness-exp3/ghost_hunt_rig.py`, main `b77e26e0e`); Scorer full `49476969052` success 4/4 (rig `tools/harness-exp3/ctd_scorer_verifier_rig.py`, smoke `49475731063` lộ KeyError baseline → fix 1 commit `9e572d0d0` → smoke `49476372369` 4/4 → full). Artifact vòng 2 (`49462907178`) đã tải về `round3-artifacts/` trước khi hết retention.
**Nguyên tắc cố vấn (session 5):** harness = máy đo + máy đào hard-case; ship chỉ khi paired chapter-usability chứng minh được; mỗi scaffold có đường ablation xoá.

## TL;DR

1. **H4 — tín hiệu ghost-hunt CÓ THẬT và qua cổng precision/escalation, nhưng leo thang bằng LaMa winner làm tệ hơn → không ship escalation.** Định nghĩa cố vấn (Kiuyha∧CTD trên ảnh clean): Wudang precision GT 1.00 / eye-audit 17/19, escalation 7.9%; ch124 eye-audit 4/5 là ghost thật (kể cả 1 ca glow GT mù). Re-clean box A bằng LaMa winner: ghost +0.45 slice-level, per-box +10.36, helped 4/hurt 14 — gốc ghost là **mask hụt**, không phải inpaint yếu. Recall chỉ 16% (trần ở CTD prob mù với residue mờ). Wall full re-run +1.197% — chỉ khả thi dạng shadow hẹp. **Giữ ghost-hunt làm máy đào hard-case; đường leo thang đúng là re-mask + Hayai re-clean (chưa đo).**
2. **Scorer — scorer học được thắng prior ở mức component nhưng acceptance vẫn là nút thắt → chưa ship.** LOCO: GBM AUC 0.83, P@0.5=0.43 vs prior P@0.45=0.155. Paired run thật (604 box): GBM accept 12/604 (prior 1, vòng 2 là 2), nhưng residue chỉ −0.11% (v1: −4.15%), ghost 61 = baseline. Component precision pooled vẫn 0.04–0.20 vì acceptance đo precision **so với textlike_mask của chính prior** — scorer học được không sửa được định nghĩa acceptance tự tham chiếu. **Verdict: chưa ship; thiếu nhãn GT thật + acceptance định nghĩa lại theo GT/eye-audit.**

## H4 — Ghost-hunt shadow (Wudang 102 slice + ch124 46 slice)

Định nghĩa cố vấn: candidate = detection sau clean overlap box gốc (IoU>0.3 hoặc tâm trong box nới 12px) VÀ ≥1 CTD residual component text-like. GT ghost thật = ghost_pct/box ≥10 hoặc ghost_v3 risk (proxy vòng 1–2, nhiễu hai chiều — eye-audit là số đáng tin hơn).

| Chapter | Định nghĩa | Cand | Precision (GT) | Precision (mắt) | Recall | Escalation |
|---|---|---|---|---|---|---|
| Wudang (242 box, 119 GT) | **cố vấn Kiuyha∧CTD** | 19 | **1.000** | 17/19 | 0.160 | **7.9%** |
| | CTD-only | 59 | 0.797 | 1/9 | 0.395 | 19.4% |
| ch124 (128 box, 61 GT) | **cố vấn** | 6 | 0.667 | 4/5 audited | 0.066 | **3.1%** |
| | CTD-only | 92 | 0.576 | — | 0.869 | 41.4% |

Eye-audit 32 candidate: advisor def **0.91 pooled (21/23)**; CTD-only 0.11 (FP chủ đạo là viền bubble/mép panel). Advisor-A gần như toàn SFX khổng lồ mask hụt glyph hoặc chữ smeared còn đọc được. Ca giá trị nhất: glow SFX ch124 001_47 còn nguyên mà GT metric mù (ghost 1.95%) — ghost-hunt bắt được ca metric bỏ sót.

**Paired gain khi leo thang (re-clean A bằng LaMa winner): FAIL.** Wudang ghost 22.99→23.44 (+0.45), per-box trên tập A +10.36, helped 4/hurt 14; ch124 +5.37, helped 0/hurt 4. Mọi tập leo thang đều tệ hơn khi đổi engine — khớp vòng 2 (LaMa winner yếu hơn Hayai trên box ghost). Gốc: mask không phủ glyph → cùng mask đổi engine không sửa được.

**Recall/wall:** 72/119 GT-ghost Wudang bị sót, 71/72 không có nổi 1 residual component (CTD prob không cháy trên residue mờ). Hunt wall 1.196s vs Hayai clean 100s (+1.197%, full S0 detect) — dạng full không khả thi; shadow trên slice rủi ro cao + detector nhẹ (crop quanh box gốc) chưa đo.

**Verdict H4 theo cổng cố vấn:** precision ≥0.7 PASS · escalation <10% PASS · paired gain FAIL · wall FAIL dạng full. **Không ship escalation.** Ghost-hunt giữ làm máy đào hard-case (25 advisor-A = data trực tiếp cho CTD mask-coverage + Hayai SFX). Ablation xoá: khi retrain trên hard-case này làm advisor-A rate <2% và ghost paired không đổi khi tắt hunt.

## Scorer — fit từ components.csv vòng 2 (7.420 component, 4 chapter)

**Nhãn (khai báo rõ):** components.csv không có GT; `textlike` = prior score ≥0.45. Nhãn supervised = distill-v1: box POS nếu gain residue ≥30px ∧ không ghost-induced (234 box); component dương theo ink-mass tới cap 2×gain+200px (variant C: 208 pos / 2.021 neg). Sanity: prior precision trên nhãn C = 0.155, khớp dải thật 0.05–0.24 vòng 2. Rò rỉ nhẹ area/ink_frac đã khai báo trong RESULT scorer.

**LOCO (fit 3 chapter → đo chapter còn lại):** prior AUC 0.726, P@0.45=0.155 · logreg AUC 0.831, P@0.5=0.277 · GBM AUC 0.828, P@0.5=0.434. Scorer học được thắng prior rõ ở mức component.

**Paired run thật `49476969052` (604 box, weights LOCO theo chapter, acceptance giữ nguyên vòng 2):**

| Arm | residue Δ | ghost | fire | accepted | ghost fixed/induced |
|---|---|---|---|---|---|
| baseline A1 | — | 61 | 0% | — | — |
| verifier_v1 | −4.15% | 56 | 76.7% | — | 12/7 |
| prior_tau25 (v2) | −0.01% | 62 | 25.2% | 1 | 0/1 |
| lr_tau25 | −0.04% | 61 | 25.2% | 6 | 1/1 |
| **gbm_tau25** | −0.11% | 61 | 23.5% | **12** | 1/1 |
| gbm_tau20 | −0.11% | 61 | 19.5% | 11 | 1/1 |

GBM accept 12/604 (×12 prior) nhưng residue chỉ −0.11% so với −4.15% của v1 — gain usability gần như 0. Component precision pooled vẫn 0.04–0.20 theo chapter.

**Gốc nút thắt (mới, vòng 3 làm rõ):** acceptance vòng 2 đo component precision **so với textlike_mask suy từ chính prior score** và đòi ≥0.60. Retry cộng component đúng-text-thật nhưng không trùng textlike của prior vẫn bị reject. Scorer học được cải thiện ranking component (LOCO chứng minh) nhưng không thể thắng một cổng acceptance tự tham chiếu. Offline fire-gate sim (cận trên) từng hứa −3.3%/ghost 56 — run thật cho thấy acceptance ăn hết gain đó.

**Verdict scorer: CHƯA SHIP.** Thiếu hai thứ: (1) nhãn GT thật cho component (eye-audit hoặc GT mask — rig nay đã export `v1_overlap_frac` per component để fit lại bằng nhãn distill chính xác thay variant C); (2) acceptance định nghĩa lại theo GT/eye-audit thay vì textlike của prior. Trần teacher v1 (−4.15%/ghost 56) cũng là trần của đường distill này; 26 box ghost thật v1 không cứu được cần GT/eye-audit riêng.

## Verdict giữ/xoá vòng 3

| Cơ chế | Verdict | Bằng chứng |
|---|---|---|
| Ghost-hunt escalation (LaMa re-clean) | **KHÔNG SHIP** | Precision/escalation PASS nhưng paired gain FAIL (+0.45 ghost) |
| Ghost-hunt shadow/miner | **GIỮ** | Eye precision 0.91; bắt cả ca GT mù (glow 001_47) |
| CTD verifier scorer học được | **CHƯA SHIP** | Accept 12/604 nhưng residue −0.11%; acceptance tự tham chiếu là nút thắt |
| CTD verifier v1 (ink) | Giữ làm teacher/miner | −4.15%/ghost 56 nhưng fire 77% — không ship production |
| Re-mask + Hayai re-clean (leo thang H4) | **Chưa đo — vòng sau** | Gốc ghost là mask hụt; đây là arm quyết định còn thiếu |

## Obstacles / OPEN

- **Arm re-mask + Hayai re-clean chưa đo** — arm quyết định ship/không-ship của H4 còn thiếu. Rig cần: nới mask theo residual component của candidate A → Hayai clean lại → paired ghost/fringe.
- **Hunt wall:** bản detector nhẹ (single-pass crop quanh box gốc) chưa đo; full S0 +1.197% không khả thi. CTD-prob-only rẻ nhưng eye precision 0.11 — cần lọc component dính viền bubble trước.
- **Scorer:** fit lại bằng `v1_overlap_frac` (đã export trong run full) + acceptance theo GT/eye-audit; eye-audit nhãn cho mẫu component để phá vòng tròn textlike.
- **ch124 slice-level metrics vacuous** trong rig H4 (comp mask thang 0/1 không ×255) — per-box paired vẫn hợp lệ; fix nếu chạy lại.
- **Showcase chapter (Villainous ch6/Kunon ch31) chưa chạy H4** — không tạo release mới để đóng gói; ch124 đóng vai chapter 2. Muốn số trên showcase thật: đóng gói vào release sẵn có + thêm matrix cell.
- GT proxy nhiễu hai chiều (overcall panel tối, undercall glow) — precision GT là ước lượng; eye-audit mới phủ 32/151 candidate.
- GitHub API rate-limit (403) chặn `gh run watch` giữa chừng — run vẫn hoàn tất; đã verify bằng lần đọc thưa sau khi limit reset. Không deploy production, không ai-cost; mọi push chỉ kích Release gate.

## Hard cases ở đâu

- H4: `round3-results/h4/{wudang,ch124}/h4-*/hard_cases.json` (candidate + 72+8 missed-GT), `eye_audit.csv` (32 nhãn mắt), eye JPG 59+80. Ca đáng giá: glow 001_47 ch124, SFX mask-hụt 001_11/001_40/001_82 Wudang.
- Scorer: `round3-results/scorer/{RESULT.md,scorer_weights.json,fit_scorer.py,train_final.py,loco_results.json}` + `run-full/` (summary/per_box/components có `v1_overlap_frac`/eye 4 chapter).
- Rig trên main: `tools/harness-exp3/{ghost_hunt_rig.py,ctd_scorer_verifier_rig.py,scorer_weights.json}` + workflows `harness-exp3.yml`, `harness-exp3-scorer.yml`.

---

# Phụ lục F — REPORT-round4.md (vòng 4, nguyên văn)

# Harness vòng 4 — H4 crop-ROI + re-mask + Hayai re-clean

**Ngày:** 2026-12-15 · **Order:** user 14:31 +07 — thí nghiệm duy nhất đáng làm: H4 crop-ROI nhẹ (có lọc viền bubble) → re-mask theo residual → Hayai re-clean, chạy kèm chapter ngoài Wudang (Villainous ch6) để chốt điều kiện đưa Hayai ft2 vào MANHWA_PROFILE. Bổ sung 14:36 +07: H4 + S0 disagreement + seed0 split là mỏ hard-case chính thức — vòng 4 xuất hard case theo cùng định dạng mỏ.
**Runs:** rig commit `ad8e4e3c5` + mỏ schema `4c17954fb` (git-trees API, batch); smoke `49489384811` 4/4, smoke 2 `49490592897` 4/4; **full `49491250151` success 4/4** (wudang, ch124, villainous-skip, merge); **cell Villainous re-dispatch `49500534017` success** (asset `data-train-v1/harness-exp4-villainous.zip`, md5 `d9e320fe…`). Pre-flight: push chỉ kích Release gate.
**Nguyên tắc:** harness = máy đo + máy đào hard-case; ship chỉ khi mọi cổng đăng ký trước đều PASS; verdict adoption là đề xuất, user quyết.

## TL;DR

1. **Cơ chế leo thang ĐÃ ĐƯỢC CHỨNG MINH trên Wudang:** A2 (re-mask + Hayai re-clean) paired Δghost **−30,30** [CI95 −39,61…−21,55], helped 27/hurt 5; A1 (re-clean mask cũ) Δ +0,25 ≈ 0 → **mask mới là thành phần hoạt tính**, đúng chẩn đoán vòng 3 (gốc ghost là mask hụt glyph). A3 (LaMa mask cũ) +3,08 lặp lại FAIL vòng 3.
2. **Chưa ship — chi phí hunt là nút thắt:** wall overhead +292% (Wudang) / +95% (ch124) so với cổng ≤25% FAIL; escalation Wudang 13,2% FAIL cổng <10%; precision eye ch124 0,42 (strict) FAIL. Precision eye Wudang 0,72 strict / 0,88 lenient PASS.
3. **ch124 yếu hơn:** A2 thắng A0 (CI [−12,56…−0,41]) nhưng **không thắng A1** (CI [−7,55…+0,98]) — trên ch124 chưa tách được đóng góp của re-mask khỏi re-clean.
4. **Lọc viền bubble gần như trơ:** loại 1/207 comp (Wudang), 6/438 (ch124). Việc cắt FP do giới hạn "ngoài grown mask" + Kiuyha confirm đảm nhiệm. Eye-audit cho thấy FP còn lại chủ yếu là art speed-lines + credit/edge marks — không khớp 4 rule hiện tại.
5. **MANHWA_PROFILE:** LaMa winner thua Hayai ft2 trên cả hai chapter ngoài Wudang — ch124 (Δghost +1,58, Δfringe +9,66, thắng 74 vs 26 box, nhanh 3,48×) và **Villainous ch6 (Δghost +3,83, Δfringe +15,49, thắng 74 vs 14 box, nhanh 5,21×; slice ghost 10,84 vs 12,33, fringe 37,5 vs 54,38)**. Trên Villainous, Hayai clean gần như không để ghost (hunt chỉ flag 2/171 box, cả hai là edge mark theo eye-audit; A2 vẫn giúp fringe −36,91) — GT proxy báo 35 gt_ghost là overcall trên trang credit (eye-check: A0 đã clean), không phải ghost thật.

## Thí nghiệm

- **Hunt crop-ROI:** mỗi box gốc → crop ảnh clean quanh box → CTD prob 1 lượt trên crop → residual components ngoài grown mask → lọc viền bubble (4 rule hình học) → Kiuyha 1 lượt trên crop xác nhận. Không S0 đa lượt.
- **Arms trên box flagged:** A0 không can thiệp · A1 Hayai re-clean mask cũ · **A2 Hayai re-clean mask mới (mask cũ ∪ residual components)** · A3 LaMa winner re-clean mask cũ.
- **Cổng ship đăng ký trước:** precision eye ≥0,7 · escalation <10% · wall overhead ≤25% clean stage · A2 thắng A0 và A1 (bootstrap CI95 không chứa 0) · hurt ≤ helped · fringe Δ ≤ +0,5.
- **Chapters:** Wudang (102 slice, 242 box), ch124 (46 slice, 128 box), Villainous ch6 (55 slice, 171 box; dữ liệu tái tạo đúng đường production vì processed gốc đã bị xoá vì quota đĩa — detect trần bắt được box slice 43 và clean sạch, nên lost cluster production không tái hiện thành box sót; xem OPEN 4).

## Kết quả paired

**Wudang** (flagged 32):

| Arm | ghost | fringe | resid | residue_px | Δghost/box | helped/hurt |
|---|---|---|---|---|---|---|
| A0 | 24,52 | 53,29 | 0,305 | 1.318.187 | — | — |
| A1 Hayai mask cũ | 24,53 | 53,31 | 0,305 | 1.318.446 | +0,25 | 1/2 |
| **A2 Hayai mask mới** | **22,65** | **49,95** | **0,287** | **1.217.818** | **−30,30** | **27/5** |
| A3 LaMa mask cũ | 24,56 | 53,99 | 0,303 | 1.320.143 | +3,08 | 9/15 |

Bootstrap: A2−A0 −30,30 [−39,61…−21,55] · A2−A1 −30,54 [−39,69…−21,98] · A1−A0 +0,25 [−0,08…+0,81].

**ch124** (flagged 12): A0 ghost 38,86 → A2 39,00 slice-level (flat); paired Δghost −6,10; A2−A0 CI [−12,56…−0,41] PASS; A2−A1 CI [−7,55…+0,98] FAIL; helped 7/hurt 5.

**Villainous ch6** (flagged 2/171, escalation 1,17%):

| Arm | ghost | fringe | resid | residue_px | Δghost/box | helped/hurt |
|---|---|---|---|---|---|---|
| A0 | 10,84 | 37,50 | 0,133 | 282.874 | — | — |
| A1 Hayai mask cũ | 10,84 | 37,50 | 0,133 | 282.874 | 0,00 | 0/0 |
| **A2 Hayai mask mới** | **10,82** | **37,12** | 0,133 | **282.452** | **−1,67** | **2/0** |
| A3 LaMa mask cũ | 10,85 | 37,70 | 0,133 | 283.138 | +1,01 | 0/1 |
| LAMA_FULL | 12,33 | 54,38 | 0,138 | 321.746 | — | — |

n=2 nên CI chỉ mang tính hình thức ([−2,63…−0,71]); ý nghĩa thật: chapter này Hayai clean đã gần sạch (ghost slice 10,84 so với Wudang 24,52), hunt gần như không còn việc — 2 flag đều là edge mark theo eye-audit, A2 giúp ở fringe (−36,91/box). GT proxy báo precision/recall 0,0 với 35 gt_ghost: eye-check 8 mẫu missed cho thấy đó là box trang credit mà A0 đã clean (proxy overcall vì ghost_pct đo trên ink gốc), không phải ghost sót thật. Slice 43: box bong bóng được detect và clean sạch trong bản tái tạo (CTD prob trong residue rect ≈ 0) — ca lost-cluster production không tái hiện ở tầng detect/clean.

## Hunt: precision / recall / wall

| Định nghĩa | Wudang P/R (GT) | ch124 P/R (GT) |
|---|---|---|
| CTD-raw ngoài mask | 0,830 / 0,328 (47) | 0,505 / 0,862 (99) |
| CTD-filt (lọc viền) | 0,830 / 0,328 | 0,510 / 0,845 |
| **Hunt chính (Kiuyha∧filt)** | **0,875 / 0,235** (32) | **0,583 / 0,121** (12) |

- Recall Wudang 0,16 (vòng 3) → **0,235**; trần vẫn ở CTD prob mù với residue mờ (142 missed-GT vào mỏ).
- **Eye-audit coordinator (44/44 candidate, ảnh 4-panel ORIG|A0|A2|HUNT):** nhãn A = remnant chữ rõ, B = smear/vệt glyph mờ, C = art/edge/không remnant.
  - Wudang: A23 B5 C4 → precision strict **0,719**, lenient (A+B) **0,875**.
  - ch124: A5 B2 C5 → strict **0,417**, lenient **0,583**.
  - Pooled: strict 0,636, lenient 0,795.
  - FP (C) điển hình: art speed-lines (wudang 001_53 b2/b4, 001_39 b4), credit/edge marks (ch124 001_81 b6/b7, 001_52 b1) — lọc viền hiện tại không bắt được các dạng này.
- **Wall:** hunt 183,4s vs Hayai clean 67,9s Wudang (+270%; hunt+A2 +292%); ch124 +95%. Chẩn đoán: `detect_slice` chạy Kiuyha trên **mọi** box (242) trong khi chỉ 47 box có raw comp. Đường cắt rõ nhất cho vòng sau: gate Kiuyha sau CTD-comp + scope hunt theo slice rủi ro cao (đề xuất cố vấn vòng 3). Vòng này giữ nguyên phép đo đã đăng ký, không sửa giữa chừng.
- **Mask growth:** Wudang mean 6.193px/box, ratio 4,32×, 7 box swelling >3× (SFX mask gốc quá nhỏ); ch124 mean 2.612px, ratio 0,14×.

## Cổng ship

| Cổng | Wudang | ch124 | Villainous |
|---|---|---|---|
| Precision eye ≥0,7 | **PASS** 0,719 strict | **FAIL** 0,417 strict | **FAIL** 0/2 (edge marks; n=2) |
| Escalation <10% | **FAIL** 13,2% | PASS 9,4% | PASS 1,17% |
| Wall ≤25% | **FAIL** +292% | **FAIL** +95% | **FAIL** +156% |
| A2 > A0 và A1 (CI) | PASS/PASS | PASS/**FAIL** | PASS/PASS (n=2, hình thức) |
| hurt ≤ helped | PASS 5≤27 | PASS 5≤7 | PASS 0≤2 |
| Fringe Δ ≤+0,5 | PASS | PASS | PASS |

**Verdict ship: KHÔNG SHIP dạng hiện tại.** Cơ chế A2 đã chứng minh (Wudang); ba cổng chặn là wall, escalation Wudang, precision ch124 — cả ba thuộc phía hunt (chi phí + chọn lọc), không thuộc phía re-mask/re-clean.

## MANHWA_PROFILE — điều kiện Hayai ft2

Bằng chứng ngoài Wudang (paired cùng boxes/masks): ch124 — Hayai thắng 74 vs 26 box, nhanh 3,48×; Villainous ch6 — Hayai thắng 74 vs 14 box, Δghost LaMa−Hayai +3,83, Δfringe +15,49, nhanh 5,21× (146,6s vs 763,6s), residue thấp hơn (282.874 vs 321.746px). Cộng vòng 2 (Wudang: Hayai thắng winner cả hai metric, nhanh 3,8×) và chapter test manga (Hayai smudge trên SFX screentone → không phải lane manga).

**Verdict đề xuất (user quyết): Hayai ft2 ĐỦ ĐIỀU KIỆN làm lane clean mặc định của MANHWA_PROFILE.** Điều kiện kèm: (1) đường leo thang cho box ghost của Hayai là re-mask + Hayai re-clean (A2) — đổi engine sang LaMa (A3) đã FAIL cả hai vòng; (2) hunt chỉ bật thường trực sau khi cắt wall (gate Kiuyha sau CTD-comp + scope slice rủi ro cao) và cải thiện precision trên chapter kiểu ch124 (lọc FP art speed-lines/credit marks); trong lúc chờ, Hayai mặc định không leo thang vẫn thắng LaMa winner trên cả ba chapter đã đo (Wudang, ch124, Villainous).

## Mỏ hard-case (chính thức, quyết định user 14:36)

- [hard_cases_mine_round4.json](sandbox://workspace/harness-research-20261215/round4-results/hard_cases_mine_round4.json) — 223 case: 46 candidates (remask_helped 36, remask_hurt 10) + 177 missed_gt (Wudang 142, Villainous 35). Schema vòng 3 nguyên vẹn + `case_type`, `gt_overlap_frac/iou`, ghost/fringe A0–A3, `mask_growth_px`, `bubble_edge_filtered` + reasons.
- [eye_audit_round4.csv](sandbox://workspace/harness-research-20261215/round4-results/eye_audit_round4.csv) — 223 dòng; 46 candidate đã có nhãn mắt A/B/C + note của coordinator (Wudang A23/B5/C4 · ch124 A5/B2/C5 · Villainous C2); missed_gt để trống cho leg train/eye-audit sau (8 mẫu Villainous đã mắt-kiểm: GT proxy overcall trên trang credit).
- Eye JPG 4-panel (ORIG|A0|A2|HUNT): `round4-results/harness4-{wudang,ch124,villainous}/r4-{chapter}/eye/`; contact sheets audit: `round4-results/audit_sheets/` + `harness4-villainous/r4-villainous/audit_villainous.jpg`.
- Per-cell đầy đủ: `round4-results/harness4-wudang/r4-wudang/`, `round4-results/harness4-ch124/r4-ch124/`, `round4-results/harness4-villainous/r4-villainous/` (summary/per_box/per_slice/components/candidates/hard_cases/eye_audit); [HARNESS4_SUMMARY.md](sandbox://workspace/harness-research-20261215/round4-results/HARNESS4_SUMMARY.md). Artifact GitHub `harness4-*` retention 14 ngày, `harness4-summary` 30 ngày.
- Mỏ các vòng trước (cùng hệ): H4 vòng 3 `round3-results/h4/` · S0 disagreement vòng 2 `round2-results/` (1.131 cluster) · seed0 split vòng 2/3 (2 true-missed / 5 low-contrast / 11 false-box).

## Obstacles / OPEN

1. **Wall là cổng chặn cấu trúc duy nhất của phía hunt** — vòng sau đo biến thể gated (Kiuyha chỉ khi có raw comp) + scope slice rủi ro cao; cơ chế A2 không cần đo lại. Escalation trong scope phải đo lại sau khi cắt wall.
2. **Lọc viền bubble cần định nghĩa lại hoặc bỏ** — dạng hiện tại loại <1,5% comp; FP thật theo eye-audit là art speed-lines + credit/edge marks. `components.csv` đã export đủ feature để fit lại rule từ nhãn eye vòng 4.
3. **ch124 A2 chưa tách khỏi A1** và Villainous chỉ có n=2 flagged — đóng góp re-mask ngoài Wudang cần chapter có nhiều ghost hơn hoặc gộp n qua nhiều chapter để chốt.
4. **Slice 43 không tái hiện ở tầng detect/clean** — bản tái tạo bắt được box và clean sạch; lost cluster production nhiều khả năng rớt ở downstream (seam dedup/deferred). Muốn tái hiện đúng ca "box bị sót" cần biến thể package bỏ box đó; đồng thời đây là manh mối mới cho bug downstream, ngoài phạm vi harness.
5. GT proxy nhiễu hai chiều (Villainous: 35 gt_ghost chủ yếu là overcall trang credit theo eye-check); precision GT là ước lượng, eye-audit là số quyết định (đã phủ 46/46 candidate vòng 4; 177 missed_gt chưa eye-audit toàn bộ).
6. Dữ liệu Villainous là bản tái tạo (processed gốc bị xoá vì quota đĩa; zip chính thức tại release `data-train-v1/harness-exp4-villainous.zip`, script `~/workspace/harness-exp4-data/regen2.py`).
7. Không deploy app, không ai-cost; mọi push chỉ kích Release gate.
