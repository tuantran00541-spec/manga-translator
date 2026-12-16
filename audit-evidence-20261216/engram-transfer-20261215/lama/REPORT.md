# ENGRAM-LAMA — Engram-analog cho LaMa inpainting: verdict

Ngày: 2026-12-15. Worker ENGRAM-LAMA, chương trình ENGRAM-TRANSFER.
Cố vấn 1214 (session6) xếp LaMa EV thấp nhất: retrieval theo context sẽ
khuếch đại ghost-glow. Thứ tự bắt buộc đã tuân thủ: (1) mask-dilation
ablation trước, (2) chỉ khi dilation chưa đủ mới thử memory với key
sạch/bất biến-glow, (3) control equal-parameter bắt buộc. Mỏ hard-case
chính thức theo quyết định user 2026-12-15: H4 ghost-hunt (mục 5).

## TL;DR / Verdict

- **Memory: BỎ.** Kill criterion cố vấn kích hoạt cả hai trục:
  - Ghost: MEM vs BSTAR ch124 meanΔ −0.000 (W/L 7/13 — thua nhiều hơn
    thắng), Wudang +0.142 (tệ hơn). MEM vs CTL −0.008/−0.011 = nhiễu.
  - Tone: memory-on ≈ memory-shuffled ở mọi checkpoint (Δ ≤ 0.02 s40) —
    nội dung tra cứu đóng góp ~0; attention entropy 1.36 ≈ ln4 (gần đều,
    codebook không chuyên hoá). Lợi thế −0.28 s40 so với control ở
    step900 không quy được cho lookup (shuffled cũng đạt).
  - Memory không khuếch đại glow như cố vấn lo (glow slices MEM≈CTL≈BSTAR),
    nhưng cũng không cứu được ca khuếch đại của dilation (001_64).
- **Ghost-glow của winner là bệnh mask-coverage, chữa bằng mask-side:**
  model-side dilation radius 10 bỏ rim-guard (**DM10NG = B\***) đưa Wudang
  ghost meanΔ +1.263 → −3.625 (thắng cả stack), glow 001_46/60/93
  +19/+20/+11 → −4.8/−17.0/−3.4, ch124 ghost −0.875 (thắng stack),
  LO09 |t| 0.127 → 0.038. Cái giá: fill_dev +1.1/+1.3, seam +2.5/+3.6,
  và 1 ca khuếch đại glow trắng-trên-tối (001_64, +33.4).
- DM10NG là candidate production (deploy = quyết định user, chưa deploy).
  Memory ONNX/checkpoint giữ làm bằng chứng âm; không ship.

## 1. Phase 1 — Dilation ablation (run 49474205482, 12 phút)

Rig `tools/lama-engram/dilation_gate.py` + `lama-engram-dilation.yml`
(commit 35bed49f). Arms X3, paired per-slice, ghost chấm trên composite
mask cố định: winner opset18 + extra dilation build-side k∈{0,3,6,10,16},
stack S0/S6. Wudang 102 slice + ch124 35 slice (subset) + raw tone/LO09.

Kiểm chứng rig: W0 tái lập đúng gate cũ (Wudang meanΔ +1.263, glow
+19.07/+20.04/+10.59, drift 0.0); tone k=0: s40 24.33, s80 23.70, LO09 0.1273.

| arm | Wudang ghost meanΔ | W/L/T | fringe | ch124 ghost meanΔ | leftover W |
|---|---|---|---|---|---|
| W0 | +1.263 | 17/42/43 | +1.788 | +0.800 | 7/2 |
| W3 | −0.866 | 36/27/39 | −2.893 | +2.557 | 5/2 |
| W6 | −2.399 | 46/19/37 | −5.767 | +2.572 | 11/2 |
| W10 | −3.376 | 45/20/37 | −8.254 | +2.637 | 1/2 |
| W16 | −4.515 | 51/14/37 | −11.352 | +3.559 | 2/2 |
| S6 | −3.477 | 48/13/41 | −7.806 | +2.440 | 2/2 |

Glow slices: k3 đã chữa (Δ +1.75/−5.73/−1.68), k16 −14.91/−23.27/−17.79.
Stack+dilate cũng tốt lên (S6 −3.477) → bệnh mask-coverage cho cả hai
model; winner nhạy hơn. Raw tone (chấm trên hole gốc): s40 24.33→22.37
(k6)→23.63 (k16); s80 23.70→24.66 (k16); LO09 0.1273→0.0071 (k16). Band
MAE ~25 (vùng giãn vẽ lại). Halo: luminance mean giảm 123→35 (001_46,
d3→d18) → thang halo ~10–16px, khớp dose-response.

**Verdict Phase 1 (rule đăng ký trước): PARTIAL.** Wudang chữa dứt ở mọi
k≥3 nhưng ch124 ghost xấu đi (+0.80→+2.64 k10). Đào sâu: ch124 median
Δ≈0, mean bị kéo bởi 001_10/001_50/001_42 — mask giãn build-side làm
region bị route sang screentone-fill (stfill 0→1) → ghost vọt. Tác dụng
phụ routing, không phải fill kém. → Phase 2a: dilation xuống model-side
(routing đọc mask trước model-side dilation nên nguyên vẹn).

## 2. Phase 2a — Mask-side fixes (run 49479432019, 13 phút)

Arms: DM6/DM10 (model-side radius 6/10, rim-guard giữ), DM10NG (bỏ
rim-guard), DM10GG (guard chỉ chặn khi collar sắc cạnh Sobel), DG
(build-side base3+glow-boost10), W10, S0/W0. Paired vs S0:

| arm | Wud ghost | glow Δ | Wud seam | Wud fill | ch124 ghost | ch124 fringe | ch124 seam |
|---|---|---|---|---|---|---|---|
| DM6 | +0.914 | +19/+20/+11 | −0.249 | +0.360 | +0.326 | −1.023 | −0.336 |
| DM10 | +0.582 | +19/+20/+11 | +0.139 | +0.198 | +0.063 | −2.158 | −0.272 |
| DM10NG | −3.625 | −4.8/−17.0/−3.4 | +2.476 | +1.103 | −0.875 | −5.728 | +3.617 |
| DM10GG | −2.870 | −4.8/−17.0/−3.4 | +2.216 | +0.968 | −0.690 | −5.298 | +3.226 |
| DG | −3.428 | −4.6/−17.2/−2.1 | +7.599 | +1.161 | +2.050 | −1.730 | +6.792 |
| W10 | −3.376 | −4.6/−17.3/−3.3 | +8.508 | +1.589 | +2.637 | −2.158* | — |

Cơ chế: rim-guard (collar std≥55 → cấm giãn) chặn đúng các slice glow
(collar chứa halo+art → std cao) nên DM6/DM10 không chữa được glow. Bỏ
guard (DM10NG): chữa glow, routing nguyên (stfill ch124 3/3 như S0), seam
chỉ +2.48 (vs W10 +8.51). Giá: 001_64 (SFX trắng "HAHAHA" trên trời đêm)
ghost +33.37 — hole trắng khổng lồ được fill sáng tiếp, glyph còn đọc
được (eye-check xác nhận; đúng bẫy khuếch đại glow của cố vấn, ở phía
mask). DM10GG không cứu 001_64 (collar không sắc cạnh theo Sobel-x) và
thua DM10NG ở Wudang ghost.

**B\* = DM10NG.** Analyzer tự động chọn DG theo rule leftover≤S0+2
(DM10NG leftover 6 vs S0 2); leftover là proxy yếu — ghost cuối đã gồm 3
vòng leftover-clean và DM10NG (6) vẫn tốt hơn W0 (7). DM10NG thắng DG ở
ghost cả hai chương, seam, stfill.

## 3. Phase 2b — Clean-key memory vs equal-param control

### Cơ chế (đúng ràng buộc cố vấn)

Chèn sau ConcatTupleLayer (stride 8, C=512): key = high-pass
`F−avgpool3(F)` pool trên vành biên + vùng valid, **pixel glow bị loại
khỏi key/query** (glow map từ input: lum>0.70 & saturation thấp, pool /8);
codebook K=512, key_dim 128, q_dim 256, TopK k=4 tĩnh + Gather values
(512×512), bảng ~1.3MB fp32; gate sigmoid per-channel (bias −2) nhận
glow_frac; injection `F + hole8·g·(r + Wloc(F))`, r_proj & Wloc zero-init
→ identity tại init, ablation gate=0 bit-exact. Control: cùng plumbing,
MLP 256→810→512 thay retrieval. Params: memory 1,542,528 vs control
1,542,698 (Δ 0.01%). ONNX opset18: Gather int64, MatMul+TopK tĩnh, không
hash; parity 7.1e-06/4.0e-06 (512²), ORT 320×448: MEM 979ms, CTL 1324ms
(winner graph ~870ms cùng rig đo).

Train: winner đóng băng (bake α1.25 + B-combo), chỉ train memory/control,
AdamW lr 5e-4 warmup 50 cosine→5e-5, 1200 steps, mask train uniform k10
(hình học B\*), dataset lama-agnes-train-v1 (556 train/67 val), embedded
eval mỗi 300 steps (off/on/shuffled × raw/B\*). Runs: memory 49485321100
(100 phút), control 49485328873 (138 phút). Best checkpoint cả hai: step900.

### Embedded eval paired (s40/s80/LO09, thấp = tốt)

| suite | off | MEM on | MEM shuffled | CTL on |
|---|---|---|---|---|
| bstar step900 | 22.87/24.28/0.0378 | **22.54/23.85/0.0344** | 22.56/23.88/0.0345 | 22.82/24.21/0.0343 |
| bstar step1200 | 22.87/24.28/0.0378 | 22.86/24.26/0.0344 | 22.86/24.26/0.0344 | 23.05/24.54/0.0338 |
| raw step900 | 24.33/23.70/0.1273 | 24.21/23.33/0.1221 | 24.22/23.35/0.1221 | 24.32/23.55/0.1218 |

Đọc số: on≈shuffled ở **mọi** checkpoint (Δ≤0.02) → retrieval không đóng
góp; gain step900 là plumbing (Wloc/gate) + nhiễu chọn checkpoint. Attention
entropy 1.36 (ln4=1.386), top1 0.33 — codebook hoạt động như bias hằng
học được, không phải tra cứu theo ngữ cảnh. Gate=0 ablation về đúng
baseline (off = winner bit-exact ở init, maxdiff 0.0).

Lưu ý đính chính: run 49479443089 mà parent nhắc là smoke 6 steps kiểm
parity (shuffled=on ở đó là hiển nhiên vì chưa train) — verdict ở đây dựa
trên train 1200 steps + gate chương, không dựa smoke.

### Chapter gate (run 49509862564; lần 1 49507855009 fail ở analyze do
CSV fieldnames, đã fix 1 commit d9a4e2e và chạy lại)

Arms S0 / BSTAR (winner+DM10NG) / MEM / CTL, X3, Wudang 102 + ch124 46,
paired vs S0 trừ khi ghi khác:

| cặp | Wudang ghost meanΔ (W/L) | ch124 ghost meanΔ (W/L) | fringe W/C | filldev W/C |
|---|---|---|---|---|
| BSTAR vs S0 | −3.627 (48/14) | −0.875 (20/11) | −7.575/−5.728 | +1.103/+1.270 |
| MEM vs BSTAR | +0.142 (14/30) | −0.000 (7/13) | +0.087/+0.030 | +0.063/+0.041 |
| CTL vs BSTAR | +0.154 (13/30) | +0.008 (8/14) | +0.117/+0.075 | +0.053/+0.040 |
| MEM vs CTL | −0.011 (7/12) | −0.008 (5/3) | −0.030/−0.046 | +0.011/+0.001 |
| MEM vs S0 | −3.484 (46/15) | −0.875 (21/11) | −7.488/−5.698 | +1.166/+1.311 |

Glow slices (ghost %): 001_46 S0 38.02 → BSTAR 33.26, MEM 33.83, CTL
33.77; 001_60 35.89 → 18.85/18.94/18.89; 001_93 24.93 → 21.55/21.59/21.59.
model_ms median ch124: S0 1474, BSTAR 1441, MEM 1464, CTL 1474 (chênh
<2% ở thang slice; ORT thuần +12% cho MEM). Leftover Wudang: S0 2,
BSTAR 6, MEM 7, CTL 7.

Checks đăng ký trước: (a) MEM<CTL ch124: True về dấu (−0.008) nhưng độ
lớn = nhiễu; (b) MEM<BSTAR ch124: **False** (−0.000, W/L 7/13); (c) cure
Wudang giữ: True; (d) H4 glow không khuếch đại: **False** (MEM glow_dev
+0.202 vs BSTAR, từ 001_64 +2.42). → memory_worth_it_ghost = False.

Eye-check (sheet S0|BSTAR|MEM|CTL, xem trực tiếp): 001_47 glow SFX "Ah"
còn nguyên ở cả 4 arm — mask không hề phủ (CTD mù bright-on-white; bệnh
mask-coverage phía CTD, dilation/memory đều vô can vì không có hole).
001_64: BSTAR/MEM/CTL để lại glyph "HAHAHA.." đọc được, tệ hơn S0 (vệt
mờ) — memory không cứu. 001_46/60/93: MEM≈BSTAR bằng mắt.

## 4. Verdict cuối theo kill criterion cố vấn

- "Dilation hết ghost-glow → memory hết việc": **đúng phần lớn.** DM10NG
  chữa ghost-glow Wudang + ch124 và thắng stack ở cả hai; phần còn lại
  (001_64 khuếch đại, 001_47 mask-miss) memory không sửa được.
- "Codebook không thắng equal-param control ở ghost+tone → kill":
  **kích hoạt.** Ghost: MEM≈CTL (Δ≤0.011). Tone: shuffled tie on.
- **Kết luận: BỎ memory cho LaMa.** Sản phẩm của chương trình là DM10NG
  (model-side radius 10 + bỏ rim-guard) — candidate deploy, cần user
  duyệt + gate B/W manga trước khi lên production. Hướng còn lại cho
  001_64/001_47 nằm ở CTD mask-coverage (H4 mine), không ở LaMa memory.
  PatchMatch-NN comparator của cố vấn không chạy (memory đã fail ở
  shuffled ablation rẻ hơn; ghi rõ là chưa đo).

## 5. Mỏ hard-case H4 (quyết định user 2026-12-15)

Mỏ chính: glow SFX H4 ch124 tại
`~/workspace/harness-research-20261215/round3-results/h4/` — vào eval
per-box: 8 box ch124 (advisor candidates 001_37 b1, 001_38 b0, 001_47 b0,
001_76 b1/b2, 001_81 b7 + eye-A 001_36 b2 + ca khuếch đại 001_64 b0).
Mỏ phụ: 19 advisor boxes Wudang. Chấm per-box ghost/fringe/glow_dev
(mask = composite ∩ box), paired 4 arm trong gate 49509862564
(`h4_boxes.json` trong repo).

| cặp (H4) | ch124 ghost meanΔ | ch124 glow_dev | Wudang ghost | Wudang glow_dev |
|---|---|---|---|---|
| BSTAR vs S0 | +3.366 (001_64 +33.4 kéo) | +6.330 | −16.705 | −12.381 |
| MEM vs BSTAR | +0.009 | +0.202 | +0.146 | +0.074 |
| MEM vs CTL | +0.005 | +0.017 | — | — |

Per-box ch124 BSTAR vs S0: 001_38 −2.32, 001_76 b1 −2.59, b2 −3.63,
001_37 +0.15, 001_36 +1.95, 001_47 0.0 (mask-miss, mọi arm 5.66),
001_64 +33.37. Dilation chữa H4 Wudang dứt khoát (−16.7 ghost, −22.3
fringe); ch124 trừ 001_64 đều ≤0. Missed-GT H4 (72 Wudang + 8 ch124)
không vào eval per-box (không có box ứng viên) — chúng thuộc CTD
recall, ngoài phạm vi LaMa.

## 6. Chi phí compute

| run | việc | wall |
|---|---|---|
| 49473750500 + 49474205482 | Phase 1 smoke + full | ~16 phút |
| 49477190787 + 49479432019 | Phase 2a smoke + full | ~17 phút |
| 49477983011/49478294119/49479443089 | Phase 2b smokes (2 fail-fix) | ~15 phút |
| 49480437996/49480445819 | train attempt 1 (crash real.rows, ~2 phút) | ~4 phút |
| 49485321100 | train memory 1200 steps | 100 phút |
| 49485328873 | train control 1200 steps | 138 phút |
| 49507855009 + 49509862564 | chapter gate ×2 (1 fail analyze) | ~14 phút |

Tổng ~5 giờ runner (song song hoá một phần). Không ai-cost, không
deploy, copies only. Commits rig trên main: 35bed49f (P1), 041aad03 +
eb2f8e6b + fde6f8dd + aa98d9d6 (P2a), b457713c + 9cf199fc (P2b train),
1204d08b (H4 gate), d9a4e2e (fix H4 csv). Chỉ file dưới
`tools/lama-engram/` + workflow dispatch-only; không đụng app code.

## 7. Obstacles / OPEN

- Disk: quota workspace + /tmp 512MB tranh với worker khác (artifact
  218MB không tải local được; số lấy từ log/analysis JSON, ONNX nằm ở
  artifact run 49485321100/49485328873). /tmp bị reset giữa session —
  mirror repo mất, khôi phục từ GitHub.
- Halo-width metric dev-vs-median bị art texture nhiễu; dùng luminance
  decay thay thế. Ghost metric mù ở 001_47 (bright-on-white) và top
  bubble 001_10 — paired Δ vẫn hợp lệ, eye-check bù.
- OPEN (cần user quyết): deploy DM10NG? Cần gate chapter B/W manga thật
  (screentone-fill tương tác chưa đo ở B/W; routing không đổi dưới DM
  nhưng band repaint ~25 trên screentone là chi phí thật).
- OPEN: 001_64 — guard chọn lọc theo "hole trắng lớn trên nền tối" chưa
  có (DM10GG Sobel-x fail); hướng: guard theo tỉ lệ pixel sáng-trên-tối
  trong hole, hoặc cap radius theo độ sáng hole. Chưa đo.
- OPEN: leftover Wudang DM10NG 6 vs stack 2 — detector nhạy hơn trên
  output sạch; chưa rõ ý nghĩa thị giác (ghost cuối đã gồm leftover pass).
- OPEN: PatchMatch-NN (comparator cố vấn) chưa chạy; memory fail ở
  shuffled nên không còn lý do chạy cho LaMa.
- OPEN: train 1 seed, 1200 steps — kết luận "retrieval đóng góp 0" dựa
  shuffled-tie ở 4 checkpoint + entropy≈ln4; seed thứ hai khó đảo ngược
  nhưng chưa chạy.
