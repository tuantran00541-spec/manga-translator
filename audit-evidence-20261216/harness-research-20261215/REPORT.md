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
