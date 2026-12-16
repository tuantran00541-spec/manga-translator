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
