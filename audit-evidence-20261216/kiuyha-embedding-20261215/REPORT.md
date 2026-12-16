# Kiuyha-Embedding — REPORT (leg 2026-12-15)

**Verdict: BỎ (KILL theo gate đăng ký trước).** Embedding neck-ROI (MLP 64-d, SupCon + null-prototype) làm lost dialogue **14 → 21/331** và false-box giảm **0%**; control xáo trộn (Eshuffle) còn tốt hơn E — affinity học được không thắng pipeline hình học/S4 hiện tại, và tác hại của E không quy được cho affinity thật.

## Số paired (full run 49547923569, harness F2 pin f4f39e792; A tái lập đúng production 14/331)

| Arm | lost/331 | wudang/sm/kowloon/ch124 | seed0-false S4 | FP S4 | frag S4 (S0) | audit S4 r50 |
|---|---|---|---|---|---|---|
| A production nextleg+F2 | **14** | 3/2/7/2 | 5/11 | 651 | 6 (1020) | 133/371 |
| E embedding | **21** | 6/3/7/5 | 5/11 | 666 | 4 (566) | 121/371 |
| Eoff (ablation) | 14 | 3/2/7/2 | 5/11 | 651 | 6 (1020) | 133/371 |
| Eshuffle (control) | 15 | 6/2/3/4 | 2/11 | 639 | 8 (830) | 98/371 |

## Gate

- Lost ≤16: **FAIL** (+7; Kowloon 7=7 nhưng wudang +3, ch124 +3).
- False-box giảm ≥30%: **FAIL** (0%; IoU-survival thuần 0/11 ở cả hai arm — bệnh seed0 tại S4 đã được nextleg+F2 chữa phần lớn, gate gần bão hoà).
- Fragmentation S4 paired CI (−0,021, +0,006) chứa 0: **FAIL** (S0 frag 1020→566 nhưng S4 đã tự giải quyết).
- Wall 1,023×: PASS. ONNX parity 2,5e-07: PASS.
- Ablation: Eoff khớp A mọi metric (1/354 slice lệch 1px do ORT session) — harness hợp lệ. **Eshuffle thắng E ở lost lẫn seed0 → bằng chứng kill mạnh nhất: nhiễu loạn S0 + rescue S4 tự dao động cỡ này.**

## Cơ chế hỏng (coordinator eye-check độc lập, ch124-001_20 full-res)

Ảnh `eye/ch124-001_20.jpg`: A (đỏ) giữ khung bubble tròn đầy đủ cả hai bubble; E (xanh) vỡ khung trên thành mảnh (box cắt mất dòng "WHATEVER I") và bubble dưới "...WHO CAN SAY?" mất hẳn box. Union-merge tạo box quá khổ → S4 loại; suppress cắt candidate đỡ duy nhất. 7 lost flip cover 1.0→0.0. Diagnostics: same-GT sim 0,958 vs diff-GT −0,03 (affinity tách được) nhưng ~15% candidate thật có cos_null ≥0,975 — sweep không có config nào giữ cover mà giảm false; config chọn (τ_aff=0,5, τ_sup=0,975) vẫn mất cover 5,7%.

## Thiết kế đã chạy

Feature: neck P3/P4/P5 của `kiuyha-tuned-nextleg.onnx` (expose qua onnx helper, weights nguyên vẹn, parity 0.0), ROI mean+max → 896-d. Candidate tiền-NMS conf≥0,25 topK=300. MLP 896→128→64, SupCon + null-prototype học được; train darkmix6 train 1.160 ảnh (37 series-holdout + 45 val chỉ sweep), 45.532 candidate. Suy luận: suppress theo cos_null + neighbour; merge complete-linkage cos≥τ_aff + spatial guard; sau đó NMS/F2 y hệt production. Mỏ hard-case eval-only, không nạp train.

## Runs & commits

Rig `tools/kiuyha-embedding/` + `.github/workflows/kiuyha-embedding.yml` trên main, commits `8ba6203f6`→`129072bba` (chỉ tools/+workflow; không ai-cost, không tag/release/branch, không deploy). Smoke 49537764416 PASS; full 49545096102 cancel sau diagnosis sweep; full **49547923569** completed/success = verdict KILL. Model artifact `kiuyha-embedding-model` (τ_aff=0,5, τ_sup=0,975).

## Obstacles / OPEN

1. Gate false-box seed0 S4 đã bão hoà ở production — leg sau đo FP S4 + seed0 S0.
2. Đuôi real cos_null cao (~15%) chưa rõ mislabel fragment hay giới hạn feature neck mean+max. Thử lại (cần order mới): ROI 2×2 grid, merge chỉ khi union IoU với box lớn nhất ≥0,5, suppress chỉ candidate conf thấp.
3. Eye JPGs chỉ 24 slice ch124; wudang/kowloon kiểm qua per_gt flips + emb_log (`cells/`).

Artifacts: `artifacts/{verdict.json,paired.csv,sweep.csv,emb_meta.json,SUMMARY.md}`, `eye/*.jpg` (24). Chi tiết worker: `WORKER-REPORT.md`.
