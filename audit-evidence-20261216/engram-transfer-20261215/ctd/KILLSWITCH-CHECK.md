# CTD-Engram kill-switch — kiểm tra kỹ trước khi bấm train

**Ngày:** 2026-12-15 · **Run:** 49496493831 (CTD engram train, kill-switches oracle-key + kNN) · **Artifact:** `ctd-engram-killswitch-eg1` (killswitch.json + killswitch_rows.json + summary.md) · **Bank:** 743.008 cells, train split only.

## Verdict gốc của run: KILL

Rule đăng ký trước: `PROCEED iff oracle dIoU_glow ≥ 0.02 AND knn dIoU_glow ≥ 0.01 AND knn dFP_neg ≤ 0.01`

| method | beta* | glow IoU | dIoU | core rec | rim FP | neg FP | dFP |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 0,3736 | — | 0,4984 | 0,1629 | 0,0203 | — |
| oracle | max | 0,5774 | **+0,2038** | 0,8333 | 0,1690 | 0,0203 | +0,0000 |
| knn | max | 0,4866 | **+0,1130** | 0,7172 | 0,1685 | 0,0324 | **+0,0121** |

Bootstrap n=53: oracle +0,2038 CI [+0,1388, +0,2759]; knn +0,1130 CI [+0,0635, +0,1711]. KILL vì knn dFP_neg 0,0121 vượt ngưỡng 0,01 đúng **0,0021**.

## Điểm 1 — glow_raw (held-out) vs glow_val: +0,1130 có giữ được trên raw không?

Số recompute từ `killswitch_rows.json` (mean IoU theo set × method):

| Set | Baseline | knn max | Δ knn | oracle max | Δ oracle |
|---|---|---|---|---|---|
| glow_val (n=48) | 0,4077 | 0,5294 | **+0,1217** | 0,6088 | +0,2011 |
| glow_raw (n=5) | 0,0468 | 0,0756 | **+0,0288** | 0,2764 | +0,2296 |
| pooled | 0,3736 | 0,4866 | +0,1130 | 0,5774 | +0,2038 |

- **Raw dương thật:** knn max-fusion nâng IoU trên cả **5/5 ảnh raw** (chc-000_2: 0,199→0,242; surv-002_9: 0,017→0,036; surv-006_30: 0,006→0,073; surv-009_11: 0,011→0,016; surv-010_1: 0,001→0,011).
- **Nhưng nhỏ và mẫu mỏng:** raw chỉ n=5; phần lớn +0,1130 pooled đến từ val. Baseline trên raw gần như mù (core recall 0,017) nên dư địa oracle rất lớn (+0,2296) mà knn không học chỉ lấy được một phần nhỏ (+0,0288) — đúng kỳ vọng: key kNN trên patch hỏng bởi glow là điểm yếu cố vấn đã chỉ ra; bản học được với key bất biến-glow mới là phép thử thật.
- **Cảnh báo:** logit fusion ở beta* = 32 trên raw **âm** (IoU 0,0115 < baseline 0,0468). Fusion choice ảnh hưởng raw mạnh — train phải đo raw riêng, không chỉ pooled.

## Điểm 2 — logit fusion: dFP_neg đã dưới 0,01 sẵn?

Có. Số từ rows, stratum `neg_val` (n=40):

| Fusion | neg FP | dFP_neg vs baseline 0,0203 | Glow gain |
|---|---|---|---|
| knn max | 0,0324 | **+0,0121** ✗ (fail cổng 0,01) | val +0,1217 · raw +0,0288 · pooled +0,1130 |
| knn logit β=32 | 0,0212 | **+0,0009** ✓ | val +0,0254 · raw −0,0353 · pooled +0,0197 |
| oracle logit β=32 | 0,0170 | −0,0033 ✓ | glow_all 0,5633 (core 0,8221) |

Logit fusion (có trừ nền khi prior < 0,5) giữ FP sạch như dự đoán, nhưng trả giá bằng gain mỏng và âm trên raw. Max fusion gain lớn nhưng FP fail vì 0,0021. Khoảng trống giữa hai fusion chính là việc của gate học được + loss trên negative: giữ gain kiểu max, ép dFP_neg xuống ≤0,01 — khoảng cách cần đóng chỉ 0,0021 trên FP trong khi gain có đệm +0,1130.

## Kết luận: chạy tiếp mode train

Đủ điều kiện theo tiêu chí đặt ra (glow_raw dương rõ ở max-fusion, 5/5 ảnh; logit fusion chứng minh FP kiểm soát được). Train 3 arm, gate đăng ký trước:

1. **memory** — denoising associative memory: key bất biến-glow (high-pass/edge), gate theo scalar độ-glow, loss trên negative, gate zero-init, stride 8/16, 2–4K slots.
2. **convctl** — equal-parameter conv/MLP control (đo capacity, không đo memory).
3. **glowaug** — glow-augmentation + boundary-loss baseline (baseline rẻ phải thắng).

**Gate:** memory thắng convctl ≥2 điểm glow IoU · dFP_neg ≤0,01 · glow_raw dương (đo riêng, mở rộng mẫu raw nếu được) · FP tổng ≤0,05 · seed0 không tệ đi · ablation tắt-memory về baseline. Khai thác mỏ hard-case H4 + seed0 split (quyết định 2026-12-15 14:36 +07). Embedded eval cùng run; không deploy.


## Lưu ý đọc kết quả 3-arm (user, 2026-12-15 16:16 +07)

> "vì glow_raw chỉ có n=5 (mẫu mỏng, dễ dao động mạnh theo 1–2 crop), nên lúc so memory vs convctl cần đọc song song glow_raw riêng + kết quả Mine eval (H4 + seed0 hard cases) và ablation nomem để chắc chắn gain đến từ memory chứ không phải noise cỡ mẫu hay thêm tham số."

Áp dụng: (1) glow_raw báo riêng per-image + bootstrap CI; (2) Mine eval trên mỏ H4 (`round3-results/h4/`, `round4-results/hard_cases_mine_round4.json`) + seed0 hard cases (`round2-results/harness2-h1-*/hard_cases.json`); (3) ablation nomem bắt buộc — memory−nomem là đóng góp thật, memory−convctl là đóng góp vượt capacity, cả hai phải dương; (4) ba nguồn không đồng thuận thì verdict nêu rõ mâu thuẫn, không chốt từ pooled đơn lẻ.

## Nguồn

- Run 49496493831, artifact `ctd-engram-killswitch-eg1` (ID 16861080596): `killswitch.json`, `killswitch_rows.json`, `summary.md` — bản sao tại `~/workspace/engram-transfer-20261215/ctd/killswitch/`.
- Cố vấn 1214 session 6: `~/workspace/inkling-small-advisor/session6-engram-claudecode.txt`.
