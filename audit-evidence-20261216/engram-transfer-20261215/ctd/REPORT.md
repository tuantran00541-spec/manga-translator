# ENGRAM-CTD — báo cáo prototype Engram-analog cho CTD glyph-mask

**Ngày:** 2026-12-15 · **Worker:** ENGRAM-CTD (ENGRAM-TRANSFER, user order 2026-12-15)
**Thiết kế:** cố vấn 1214 session 6 (`~/workspace/inkling-small-advisor/session6-engram-claudecode.txt`) — CTD hạng 1, EV trung bình, chỉ hợp bệnh nếu key bất biến-glow + denoising associative memory + kill-switches rẻ trước.
**Rig:** `tools/ctd-engram/` trên main (commit `2583ed10f`), workflow `.github/workflows/ctd-engram-train.yml` (workflow_dispatch only). Copies only, KHÔNG deploy, dataset-v4 sẵn có trên release `ctd-aft-precision-v1` (md5 `b62d873a…`), champion `phe_hn06v2_s0` (md5 `b25bb553…`).

## 1. Cơ chế (đúng ràng buộc cố vấn)

- **Điểm chèn:** sau `c425` (256ch @H/8, stride 8) — điểm giao thoa e1-fusion mà v4 two-heads đã xác định.
- **Key bất biến-glow:** high-pass trunk features (`f − blur3(f)`; halo glow là luminance tần số thấp) + kênh edge/contrast từ ảnh (Sobel + local contrast, pool stride 8) → key 128d L2-normalized. Không key trên raw patch.
- **Memory:** codebook 2048 slot × 128d (keys + values, mỗi bảng 1MB fp32). Retrieval = MatMul (cosine) + TopK tĩnh k=4 + Gather — không hash trong graph (export audit: TopK+Gather có mặt, không BitShift/Bitwise*).
- **Gate theo độ-glow:** scalar glowness map (luminance − background cục bộ, clamp /0.25) → `gate = sigmoid(a·glowness + conv1x1([x,m]))`; value projection **zero-init** → tại init model bằng champion tuyệt đối (parity maxdiff = 0.00e+00, self-test).
- **Denoising training:** glow augmentation (halo sáng tổng hợp quanh lõi glyph, GT sạch giữ nguyên, p=0.35) + dữ liệu synth-glow sẵn có → bảng học ánh xạ patch-hỏng → prior lõi-sạch.
- **Ablation bắt buộc:** buffer `gate_scale`; export twin `nomem` (gate=0 bake vào ONNX, cùng weights). Ablation parity vs bare trunk: maxdiff = 0.00e+00.
- **Controls (cố vấn bắt buộc):** (i) `convctl` — conv block equal-parameter (504,544 vs 524,288 params bảng, lệch 3.8%; tổng block 562,722 vs 582,466), cùng key branch + cùng glowness gate, không bảng; (ii) `glowaug` — không block, chỉ glow-augmentation + boundary-loss. Cả 3 arm dùng chung recipe (sampling POS 70/NEG 30, anneal synth-glow 1.0→0.55, cap 0.7, boundary ×3, freeze trunk 200 step, 1500 steps, batch 4×gacc2, lr 5e-5/block ×3) → mem-vs-ctl cô lập bảng, mem-vs-aug cô lập block+bảng.
- **Kill criterion (cố vấn):** glow IoU (raw GT glow crops, pooled) mem − ctl < 2 điểm → giết hướng.

## 2. Kill-switches (chạy TRƯỚC train memory học)

Quy tắc verdict đặt trước: PROCEED iff oracle ΔIoU_glow ≥ +0.02 **và** kNN ΔIoU_glow ≥ +0.01 **và** kNN ΔFP_neg ≤ +0.01. Fusion chọn trên val-glow (lưới β logit-fusion + max-fusion, cả hai khai báo trước), đóng băng rồi đo raw. Bank chỉ từ train split. Bootstrap paired 2000 mẫu trên per-crop IoU delta (strata glow: raw 5 crops + val glow/glow_real).

### 2a. Smoke (bank 120 entries / 24,649 cells; val cap 6/type — plumbing, không quyết định)

| method | fusion* | glow IoU | ΔIoU | core rec | rim FP | neg FP | ΔFP |
|---|---|---|---|---|---|---|---|
| baseline (champion) | 0 | 0.2864 | — | 0.4553 | 0.2371 | 0.0437 | — |
| oracle-key (GT) | β=16 | 0.3613 | **+0.0749** | 0.5873 | 0.2264 | 0.0395 | −0.0042 |
| kNN (frozen) | β=0 (logit) | 0.2864 | +0.0000 | 0.4553 | 0.2371 | 0.0437 | +0.0000 |
| kNN max-fusion | max | 0.3090 | +0.0226 | 0.5369 | 0.2422 | 0.1053 (fp glow) | — |

Oracle bootstrap: mean +0.0749, 95% CI [+0.0326, +0.1434], n=17. Lưới val oracle đơn điệu tăng theo β (0.386→0.468) — prior truy hồi có headroom thật. kNN logit-fusion đơn điệu giảm theo β (prior thưa/nhiễu, phép trừ prior<0.5 gây hại), nhưng max-fusion (chỉ cộng) cho +2.3 điểm IoU + core recall +8 điểm. Bank smoke chỉ 3% bank đầy đủ → kNN smoke là cận dưới; verdict quyết định lấy từ full run (§2b).

### 2b. Full kill-switch — GH run `49496493831` (success, 08:21–08:57 UTC)

Bank 743,008 cells (train split only). Glow strata n=53 (val glow/glow_real cap 40/type + raw 5), neg n=40.

| method | fusion* | glow IoU | ΔIoU | core rec | rim FP | neg FP | ΔFP_neg |
|---|---|---|---|---|---|---|---|
| baseline (champion) | — | 0.3736 | — | 0.4984 | 0.1629 | 0.0203 | — |
| oracle-key (GT) | max | 0.5774 | **+0.2038** | 0.8333 | 0.1690 | 0.0203 | +0.0000 |
| kNN (frozen) | max | 0.4866 | **+0.1130** | 0.7172 | 0.1685 | 0.0324 | **+0.0121** |

Bootstrap paired (n=53): oracle mean +0.2038, 95% CI [+0.1388, +0.2759]; kNN mean +0.1130, CI [+0.0635, +0.1711]. Lưới val oracle đơn điệu (0.408→0.601 theo β 0→32); kNN logit-fusion cũng đơn điệu nhưng nông (0.408→0.433), max-fusion nhảy vọt (val 0.529).

**Verdict theo quy tắc đặt trước: KILL.** Oracle PASS (≥+0.02, vượt 10×), kNN ΔIoU PASS (≥+0.01, vượt 11×), nhưng **kNN ΔFP_neg = +0.0121 > ngưỡng +0.01** — vi phạm duy nhất, biên độ 0.21 điểm (neg FP 0.0203→0.0324). Ngưỡng không đổi sau khi thấy số.

### 2c. Đường cong trade-off kNN (từ rows của run 49496493831, không cần bank mới)

| fusion kNN | ΔIoU glow (val+raw) | ΔFP_neg |
|---|---|---|
| logit β=8 | +0.0058 | −0.0005 |
| logit β=16 | +0.0124 | −0.0003 |
| logit β=32 | +0.0197 | +0.0009 |
| max | +0.1130 | +0.0121 |

Logit-fusion an toàn FP nhưng gain nhỏ; max-fusion gain lớn nhưng vỡ FP. Khoảng trống giữa hai điểm này là nơi fusion ràng buộc-FP (ngưỡng prior / gate glowness / max có trần) phải chứng minh tồn tại điểm ΔIoU ≥ +0.05 tại ΔFP ≤ +0.01 — retest §2d.

### 2d. Retest fusion ràng buộc-FP — superseded bởi bằng chứng train

Sweep fusion ràng buộc (`fp_sweep.py`, họ fusion: logit β≤128, max ngưỡng-prior τ, gate-glowness γ, max có hệ số α) đã khởi chạy local nhưng bị hủy giữa chừng vì disk quota workspace cạn (bank cache 158MB không ghi nổi; 3 lần rebuild bank chết vì quota/restart). Câu hỏi của retest — *fusion có giữ được gain tại ΔFP ≤ 0.01 không* — đã được trả lời mạnh hơn bởi chính train 3-arm (§3): gate **học được** + loss phạt FP trên negative (NEG 30% + far-neg ×2.5) vẫn cho FP_raw 0.069 (mem) và mem ≤ ctl trên glow IoU. Nếu fusion tay-crafted của kNN có điểm khả thi, nó cũng không vượt được bằng chứng âm từ cơ chế học đầy đủ. Đường cong từ rows (§2c) đứng làm bằng chứng trade-off: logit β=32 đạt ΔFP +0.0009 nhưng ΔIoU chỉ +0.0197 (< +0.05); max đạt +0.1130 tại +0.0121. Không tồn tại điểm đã đo nào thỏa cả hai ngưỡng cùng lúc ngoài vùng logit nông.

## 3. Train + paired gate (champion+A1 baseline)

**User override 2026-12-15 16:11 +07:** KILL theo luật kill-switch được ghi nhận (§2b), user quyết chạy tiếp 3 arm train dựa trên số đã verify: glow_raw (n=5) baseline 0.0468 → kNN max 0.0756 (+0.0288, dương 5/5) → oracle 0.2764; logit β=32 dFP_neg +0.0009 đã dưới ngưỡng nhưng gain mỏng (val +0.0254, raw −0.0353). Cơ chế train phải chứng minh: gate học + loss trên negative ép dFP_neg ≤ 0.01 trong khi giữ gain kiểu max-fusion, đặc biệt trên raw.

**GATE TRAIN đăng ký trước (không đổi sau khi thấy số):** memory thắng convctl ≥ 2 điểm glow IoU; dFP_neg ≤ 0.01; glow_raw dương (mem > champ); FP tổng ≤ 0.05; seed0 không tệ đi; ablation tắt-memory về baseline. Runs: memory `49505260710`, convctl `49505279204`, glowaug `49505296967` (dispatch 09:12–09:13 UTC, name=eg1, seed=0, steps=1500).

Baseline paired (run 49124662833 / v4 gate): champ_a1 seed0-text 0–2/382, ch124 seed0-text 1/170, FP 0.0423–0.0574, glow 0.0123–0.0548 (tùy decode/run), swelling 58–73, SFX agg 0.4003 (A1) / 0.4743 (old), lost dialogue 0/331. Eval Engram tái dùng nguyên gate distill (seed0 bar1 ≤1 cho raw arms, ch124-text ≤1, FP ≤0.05, glow ≥0.05, swelling ≤80, SFX agg ≥0.40, frac03 ≥0.95, P10 ≥0.25, R29 ≥28/29, Rb ≥0.97, gate60 ≥25/26, tail ≤2pp, eye core/rim gồm glow_001_60) + glow IoU pooled cho kill criterion.

| arm | lost_dia | seed0_text | ch124_text | swelling | FP_raw | glow_cov | glow_IoU | SFX_agg | SFX_frac03 | SFX_P10 |
|---|---|---|---|---|---|---|---|---|---|---|
| champ_old | 0 | 1 | 0 | 116 | 0.0783 | 0.0180 | 0.0163 | 0.4743 | 0.9186 | 0.5403 |
| champ_a1 | 0 | 2 | 0 | 73 | 0.0574 | 0.0123 | 0.0115 | 0.4003 | 0.9186 | 0.5236 |
| mem_raw | 0 | 4 | 1 | 156 | 0.0690 | 0.0410 | 0.0368 | 0.3909 | 0.8824 | 0.2470 |
| nomem_raw (ablation) | 0 | 4 | 2 | 141 | 0.0634 | 0.0330 | 0.0297 | 0.3845 | 0.8733 | 0.1842 |
| ctl_raw (equal-param) | 0 | 4 | 2 | 155 | 0.0697 | 0.0458 | 0.0408 | 0.3817 | 0.8824 | 0.2448 |
| aug_raw (glow-aug baseline) | 0 | 4 | 3 | 140 | 0.0552 | 0.0336 | 0.0305 | 0.3615 | 0.8597 | 0.1770 |
| ctl_a1 | 0 | 0 | 0 | 155 | 0.0923 | 0.0567 | 0.0493 | 0.4223 | 0.9502 | 0.4697 |
| aug_a1 | 0 | 0 | 0 | 172 | 0.0974 | 0.0524 | 0.0453 | 0.4392 | 0.9321 | 0.5003 |

Paired in-run từ embedded eval của từng train run (champ_old/champ_a1 giống hệt giữa 3 run). mem_a1: seed0 0, swelling 168, glow_cov 0.0330 (axes vs champ_a1).

**Đọc theo gate đăng ký trước:**
- **Kill criterion (mem − ctl ≥ +2pt glow IoU): FAIL** — 0.0368 − 0.0408 = **−0.0040**. Equal-param conv thắng memory.
- **Hard gates: cả 3 arm FAIL** (swelling 140–156 > 80; FP_raw mem/ctl ~0.069 > 0.05; seed0_text raw 4 > 1; retention R29/Rb, gate60 FAIL). Shared recipe retrain làm trunk trôi khỏi champion ở mọi arm kể cả aug (không block).
- **glow_raw dương: PASS hẹp** (mọi arm > champ_a1 0.0123; n=5 — per-image ở §3c).
- **seed0 không tệ đi: FAIL raw** (4 vs 1), PASS A1 (0 vs 2).
- **Mine (112 box round3, embedded):** mem +0.146/+0.147/+0.110 (advisorA/missedGT/seed0 ink-cov), ctl +0.145/+0.145/+0.092, aug +0.150/+0.149/+0.094 — **ba arm bằng nhau**; gain đến từ shared recipe (glow-aug + boundary-loss + retrain), không phải memory hay capacity. mem−nomem chỉ +0.056/+0.037/+0.041 và nomem tự nó đã +0.09–0.11.
- **Codebook không được dùng:** slot_usage_active ~30–43/2048 suốt train, gate_mean ~0.06–0.08 (gate gần đóng) — bảng gần như không tham gia; mem≈nomem≈ctl là hệ quả.

### 3c. Eval-all paired (run `49519717395`, success) — 3 nguồn đồng thuận

**glow_raw per-image (IoU, 5 crop GT):**

| crop | champ_old | mem_raw | nomem_raw | ctl_raw | aug_raw |
|---|---|---|---|---|---|
| chc-000_2 | 0.2265 | 0.2720 | 0.2669 | 0.2683 | 0.2677 |
| surv-002_9 | 0.0204 | 0.0538 | 0.0413 | 0.0605 | 0.0477 |
| surv-006_30 | 0.0866 | 0.1505 | 0.1321 | 0.1533 | 0.1302 |
| surv-009_11 | 0.0126 | 0.0513 | 0.0465 | 0.0482 | 0.0415 |
| surv-010_1 | 0.0046 | 0.0102 | 0.0056 | 0.0156 | 0.0074 |

Bootstrap paired (n=5, 2000 mẫu): mem−champ_old **+0.0374** CI [+0.0191, +0.0528], dương 5/5; ctl−champ_old **+0.0390** CI [+0.0230, +0.0551], 5/5; **mem−ctl −0.0017** CI [−0.0054, +0.0021], dương 2/5; mem−nomem +0.0090 CI [+0.0047, +0.0144], 5/5. Gain glow_raw thật và nhất quán theo từng ảnh — nhưng ctl bằng hoặc hơn mem trên chính các ảnh đó.

**FP:** FP_raw paired mem 0.0690 / ctl 0.0697 / aug 0.0552 vs champ_a1 0.0574 (Δ mem +0.0116) — gate FP ≤ 0.05 FAIL cho mem/ctl raw; dFP_neg kiểu kill-switch không đo lại trong train eval (val glow_neg không thuộc eval gate), FP_raw là mốc paired thay thế và nó không đạt ngưỡng tuyệt đối.

**Mine v2 (194 box, Δ ink-cov vs champ):**

| stratum | n | mem | nomem | ctl | aug |
|---|---|---|---|---|---|
| h4_advisorA | 25 | +0.146 | +0.091 | +0.145 | +0.150 |
| h4_missedGT | 80 | +0.147 | +0.110 | +0.145 | +0.149 |
| h4r4_advisor | 24 | +0.172 | +0.091 | +0.179 | +0.152 |
| h4r4_missed | 58 | +0.137 | +0.110 | +0.133 | +0.138 |
| seed0_ctd | 7 | +0.110 | +0.069 | +0.092 | +0.094 |

mem≈ctl≈aug mọi strata (chênh lệch ≤0.02, trong nhiễu n nhỏ); stratum duy nhất mem dẫn là seed0_ctd (+0.018 so ctl, n=7). fp_frac mine tăng song song ở mọi arm (advisorA 0.31–0.35 vs champ 0.25) — coverage mua một phần bằng khối FP. Eye sheet glow_001_60 (đã xem full-res): seed của mem/nomem/ctl/aug đều là mảnh rời trên đầu glyph, không arm nào phủ lõi; mem grown core 0.603.

**Đồng thuận 3 nguồn:** glow_raw per-image, mine 194 box, và ablation đều nói cùng một điều — retrain recipe (glow-aug + boundary-loss + trunk fine-tune) tạo gain thật trên glow/mask-coverage, nhưng **bảng nhớ không đóng góp vượt capacity**: mem−ctl ≈ 0 ở cả 3 nguồn, mem−nomem dương nhỏ (+0.7–0.9pt IoU) và nomem tự nó giữ phần lớn gain. Không có mâu thuẫn giữa các nguồn; pooled không che giấu gì — per-image xác nhận pooled.

### 3b. Mỏ hard-case chính thức (user decision 2026-12-15 14:36)

- **Mỏ chính H4:** 25 advisor-A (19 Wudang + 6 ch124, mask-coverage hard cases; eye-audit 21/23 A thật) + 80 missed-GT (72+8) làm strata phụ. Nguồn: `~/workspace/harness-research-20261215/round3-results/h4/{wudang,ch124}/h4-*/hard_cases.json` + `per_box.csv` (tọa độ) + `eye_audit.csv` (32 nhãn).
- **Mỏ phụ seed0:** 18 box round2-H1 → 7 box bệnh CTD vào eval (2 true_missed_text + 5 low_contrast), **11 false_box loại khỏi đánh giá CTD** (bệnh Kiuyha). 619 rejected components ghi nhận, không vào CTD eval (component-level, không có box GT).
- **Phân bổ:** cả 112 box scored (25+80+7) vào **eval** (không vào train — tránh rò rỉ mỏ vào bảng nhớ rồi tự chấm); train giữ nguyên dataset-v4. File mỏ: `tools/ctd-engram/mine.json` (kèm danh sách 11 false_box excluded). Metric: ink-coverage paired (|lum − median| > 40 trong box; coverage = frac ink px prob>0.3), prob protocol pmax 1.0/0.5 như eval package. 17 slice Wudang thiếu trong ctd-eval pkg đã bổ sung từ `hayai-eval-slices-v1.zip`.
- **Baseline champion trên mỏ (local, `mine_eval.py`):** advisor-A ink-cov mean 0.391 / px-weighted **0.206** (mask chỉ phủ ~21% pixel mực trên các box SFX khó — bệnh mask-hụt đo được), missed-GT 0.420 / 0.326, seed0_ctd 0.147 / 0.368, max_p mean seed0 0.463. Đây là mốc paired cho mem/ctl/aug khi có train.

## 4. Ablation tắt-memory (gate=0)

Plumbing: gate=0 → output bằng bare trunk tuyệt đối (maxdiff 0.00e+00). Trên gate (paired, cùng weights): mem_raw vs nomem_raw — glow IoU 0.0368 vs 0.0297 (**mem−nomem = +0.0071**), glow_cov 0.0410 vs 0.0330, FP 0.0690 vs 0.0634, swelling 156 vs 141, seed0 4 vs 4. Mine: mem−nomem +0.056/+0.037/+0.041 ink-cov. Ablation **không** về baseline champion (nomem vẫn mang phần lớn gain của recipe retrain) và đóng góp thật của bảng chỉ ~+0.7pt glow IoU — dưới kill criterion 2pt và dưới ctl. Cả hai điều kiện "gain đến từ memory" đều không đạt: mem−nomem dương nhưng nhỏ, mem−ctl âm.

## 5. Chi phí compute

| việc | nơi | thời gian |
|---|---|---|
| self-test (parity/ablation/param/grad) | local | PASS (champion parity 0.00e+00) |
| train smoke 12 steps + export mem/nomem | local | 114s train; export ORT diff 1.3e-07 PASS |
| kill-switch smoke | local | ~3.5 min |
| eval smoke (24 boxes, mem+nomem) | local | PASS end-to-end (gates/sheets/summary) |
| kill-switch full | local ×2 | chết giữa chừng (runtime restart + proc biến mất ở bank 1800/3645) — thay bằng GH run |
| GH smoke `49494055644` | GH | FAIL 1m10s (DS_DIR/PKG_DIR='.' — cd work rồi find work) |
| GH smoke `49494895962` | GH | **success 6m41s** (killswitch smoke + train 24 steps + export + eval smoke + mine) |
| GH killswitch `49496493831` | GH | **success** 08:21–08:57 UTC (~36 min) — verdict KILL (§2b) |
| mine baseline champion | local | 112 box, ~5.5 min |
| FP sweep retest | local | hủy giữa chừng (quota) — superseded §2d |
| GH train memory `49505260710` | GH | success (09:12–10:09 UTC, ~57 min) |
| GH train convctl `49505279204` | GH | success |
| GH train glowaug `49505296967` | GH | success (1h16m) |
| GH eval-all `49519717395` | GH | success (10:33–11:05 UTC) — paired 10 arm + mine v2 |

## 6. OPEN / obstacles

1. **Verdict BỎ đã chốt (§7)** — không còn quyết định mở trong chương trình Engram-CTD. Hướng recipe-giữ-trunk (khai thác glow-aug gain mà không trôi swelling/FP) là chương trình khác, cần user order riêng.
2. Rig trên main: `2583ed10f` + `357462b48` + `65f21e638` + `3f20e73a6` (mine v2 + fp_sweep.py). Không deploy, không tag/release mới (chỉ Release gate check-run từ push).
3. 37 box villainous của mỏ round4 chưa chấm được (slice showcase chưa đóng gói lên release) — OPEN cho mine v3 nếu cần.
4. Slot usage: 30–43/2048 active suốt 1500 steps (train log run 49505260710) — bảng không được dùng thật; đây là một trụ của verdict BỎ.
5. E2E clean (LaMa ghost sau clean) chưa đo — không cần nữa vì không arm nào qua gate.
6. Disk quota VM cạn nhiều lần 2026-12-15: đã giải phóng regenerable (2 worktree sạch, checkpoint trung gian aft-precision, models/eval_smoke/v3 local, chapters/ch124 local, pylibs 877M sau khi hủy sweep). Mọi thứ đã xóa đều regenerable từ release/repo; giữ nguyên final ONNX variants + checkpoint_latest của aft-precision.

## 7. Verdict — BỎ (memory bị giết theo gate đăng ký trước)

**Engram-memory cho CTD: không đáng.** Theo gate train đăng ký trước (user override 16:11):
- Kill criterion **FAIL**: mem−ctl glow IoU = **−0.0040** (cần ≥ +0.02). Equal-param conv thắng memory.
- Hard gates **FAIL cả 3 arm** (swelling, FP, seed0 raw, retention, gate60) — shared recipe retrain làm mọi arm trôi khỏi champion; không arm nào deployable.
- Codebook **không được dùng**: 30–43/2048 slot active, gate_mean ~0.07 suốt train. Cơ chế truy hồi không học được vai trò denoising trong 1500 steps với recipe này; mem−nomem chỉ +0.0071 glow IoU.
- 3 nguồn (glow_raw per-image CI, mine 194 box, ablation) đồng thuận: gain glow/mask-coverage là của **shared recipe** (glow-augmentation + boundary-loss + retrain), không phải bảng nhớ và không phải capacity thêm (aug không-block bằng mem/ctl trên mine).

Điều còn giá trị từ chương trình này: (1) oracle kill-switch chứng minh headroom truy hồi tồn tại (+0.2038) — nhưng frozen-feature kNN và learned codebook đều không khai thác được nó trong ngân sách này; (2) glow-aug+boundary recipe cải thiện glow_raw thật (+0.037 IoU, 5/5 ảnh) và mine ink-cov +0.15 — nhưng đi kèm swelling/FP/retention regression, cần recipe giữ trunk (freeze sâu hơn / lr thấp hơn / distill từ champion) nếu muốn khai thác, đó là hướng khác ngoài Engram; (3) mỏ H4+seed0 (194 box) + mine_eval là hạ tầng đo tái dùng được.

Không deploy. Không train thêm arm memory trong chương trình này. Nếu mở lại Engram-CTD sau này, điều kiện tiên quyết: chứng minh codebook được dùng (slot active ≫ 43, gate mở trên glow) ở smoke ngắn trước khi đốt full train.
test
