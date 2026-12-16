# LAMA-EMBEDDING probe — verdict

Ngày: 2026-12-15. Lệnh user 18:56 +07 ("Lama với ctd luôn test thử 1 tí
xem"). Probe rẻ, gate giết rõ. Rig: `tools/lama-embedding/` +
`lama-embedding-probe.yml` (workflow_dispatch only), commits 048120d +
055cd28 trên main. Runs: smoke 49535465395, smoke-fix 49537837914,
full 49540575237 (train emb/ctl song song + gate + analyze, success).

## Verdict: GIẾT (kill)

Embedding-attention liên tục KHÔNG thắng DM10G ở gate chính và
retrieval đóng góp 0 — đúng chữ ký của Engram codebook rời rạc trước
đó (on ≈ uniform ≈ flip). Cơ chế tra cứu theo độ giống patch, dù rời
rạc hay liên tục, không mua được gì trên nền winner + mask DM10G.

## Cơ chế đã test

PatchRetrieval chèn sau ConcatTupleLayer (stride 8, C=512), winner
đóng băng, chỉ module train (1.313.536 params):

- **EMB** (`sim`): embedding 1×1 conv trên feature high-pass
  (bất biến-glow); ứng viên = patch 16px từ vùng valid cùng crop
  (pool 2×2 ở bottleneck); attention softmax liên tục theo
  Q·K/√128 + mask-bias; value trộn vào hole qua out-proj zero-init +
  gate per-channel. Identity tại init (maxdiff 0.0, assert).
- **CTL** (`flip`): cùng module, cùng params/FLOPs, K bị đảo trục
  ứng viên trước khi chấm điểm — tương ứng Q-K-V bị phá (conv 1×1
  không mang thông tin vị trí nên không học ngược được). Mọi param
  vẫn train được.
- **ABL**: trọng số EMB đã train, attention đều trên ứng viên valid
  (export ONNX riêng, cùng weights).
- **DM10G / W0**: winner + patch mask DM10G (radius 10, guard
  collar-sáng/far-tối cap r=2 thr=80) / winner gốc. DM10G, EMB, CTL,
  ABL dùng **cùng mask DM10G** (train cũng dùng hình học DM10G) —
  paired công bằng.
- Train 900 steps, AdamW 5e-4 cosine, seed 0, data lama-agnes-train-v1
  + synth (real-frac 0.65), checkpoint mỗi 300, chọn best theo
  s40_dm10g + 10·LO09_dm10g. ONNX opset18 parity ≤3e-6 ở 3 shape
  (512², 320×448, 256×320).

## Số gate chương (run 49540575237, paired)

### Ghost glow set (13 slice: ch124 ×10 + Wudang 001_46/60/93)

| slice | W0 | DM10G | EMB | CTL | ABL | EMB−DM10G |
|---|---|---|---|---|---|---|
| ch124/001_10 | 4.10 | 5.87 | 5.54 | 5.55 | 5.54 | −0.33 |
| ch124/001_36 | 11.70 | 11.63 | 11.63 | 11.62 | 11.63 | +0.00 |
| ch124/001_37 | 89.52 | 85.76 | 85.78 | 85.81 | 85.77 | +0.02 |
| ch124/001_38 | 43.15 | 35.32 | 35.19 | 35.39 | 35.18 | −0.13 |
| ch124/001_46 | 11.71 | 7.86 | 8.09 | 8.05 | 8.07 | +0.23 |
| ch124/001_47 | 5.66 | 5.66 | 5.66 | 5.66 | 5.66 | +0.00 |
| ch124/001_50 | 30.11 | 28.61 | 28.43 | 28.29 | 28.43 | −0.18 |
| ch124/001_64 | 31.92 | 32.06 | 32.15 | 32.30 | 32.16 | +0.09 |
| ch124/001_76 | 23.22 | 20.54 | 20.39 | 20.37 | 20.40 | −0.15 |
| ch124/001_81 | 18.40 | 11.07 | 11.05 | 11.27 | 11.05 | −0.02 |
| wudang/001_46 | 57.09 | 33.26 | 33.73 | 33.96 | 33.75 | +0.47 |
| wudang/001_60 | 55.93 | 18.85 | 18.80 | 18.93 | 18.80 | −0.05 |
| wudang/001_93 | 35.52 | 21.55 | 21.61 | 21.66 | 21.59 | +0.06 |
| **mean Δ** | | | | | | **+0.001 (W/L 6/5)** |

- EMB−CTL ghost mean **−0.062** (W/L 8/4) — nhiễu.
- ABL−EMB **−0.002**, ABL−CTL −0.064 — tắt retrieval không tụt gì.
- Wudang-3 EMB−DM10G **+0.160** (tệ hơn); 001_64 +0.09.
- Rig sanity: DM10G/W0 tái lập đúng số DM10NG-gate cũ từng slice
  (001_64 31.92/32.06; wudang60 55.93/18.85; s40 24.41/23.77;
  Busybody seam 5.510/10.455) — harness paired hợp lệ.

### Gate đăng ký trước

| gate | ngưỡng | đo | kết quả |
|---|---|---|---|
| G1 ghost EMB−DM10G | ≤ −0.5 | **+0.001** | **FAIL** |
| G2 seam/band Δ | ≤ +0.5/+0.5 | +0.035 / +0.024 | PASS |
| G3 s40 EMB−DM10G | ≤ +0.3 | −2.13 (21.64 vs 23.77) | PASS |
| G4 wall EMB/DM10G | ≤ 1.5× | ×1.026 | PASS |
| G5 ablation ABL→CTL | \|ABL−CTL\|≤0.5 & ABL−EMB≥0.3 | 0.064 & **−0.002** | **FAIL** |

G3 lưu ý: s40 EMB 21.64 nhưng ABL (uniform) 21.61 và CTL 22.24 —
gain screentone là plumbing (wloc+gate+mean-V), không phải retrieval.
s80: EMB 27.08 / ABL 27.09 / CTL 27.52 / DM10G 27.74.

### Embedded eval (torch suite, dm10g geom, s40/LO09)

| arm | off | on@900 | uniform@900 | flip@900 |
|---|---|---|---|---|
| EMB | 22.87/0.0378 | 22.98/0.0365 | 23.05/0.0361 | 23.05/0.0360 |
| CTL | 22.87/0.0378 | 22.43/0.0351 | — | — |

EMB on≈uniform≈flip ở mọi checkpoint (Δ≤0.09); best EMB score 23.345
tệ hơn init 23.248. Attention entropy ~6.25 (nvalid ~925, ln≈6.83),
top1 ~0.07 — attention khuếch tán, không chuyên hoá theo patch.
Gate_mean EMB 0.073 vs CTL 0.128.

(Lệch embedded vs gate-tone: embedded chấm hole-MAE trên mask tight
bằng torch trực tiếp; gate-tone chạy pipeline app đầy đủ + gt_metrics.
Hai harness khác thang — kết luận retrieval=0 đến từ ablation paired
trong cùng harness, không từ so chéo harness.)

### Eye-check full-res (đã xem trực tiếp)

- **001_64**: DM10G và EMB không phân biệt được bằng mắt — blob glyph
  trắng còn nguyên ở cả hai (ca guard-cap/mask, embedding không cứu).
- **Wudang 001_60**: orig còn SFX glow xanh; DM10G và EMB sạch như
  nhau ở band quyết định.
- **Busybody p001 seam**: crop EMB và DM10G pixel-identical (cùng
  sha256 trên crop 900×900) — seam screentone không đổi.
Sheets: `eye/eye_*.jpg`, crops trong `full/eye-crops/`.

## Đọc kết quả

1. Ghost-glow trên nền DM10G là bệnh đã chữa bằng mask; phần còn lại
   (001_64 guard-cap, 001_47 mask-miss, fringe band) không phải bệnh
   "thiếu texture ứng viên" mà embedding sửa được — retrieval không
   có việc, giống hệt kết luận Engram.
2. Module plumbing (wloc 1×1 + gate + trộn mean-V toàn cục) cho gain
   screentone thật ở gate-tone (−2.13 s40) nhưng gain này không cần
   similarity: uniform đạt y hệt. Nếu muốn khai thác, đó là một leg
   "adapter conv rẻ" riêng — không phải embedding retrieval, và cần
   gate riêng (embedded suite lại cho EMB tệ hơn off; hai harness
   chưa thống nhất về plumbing gain).
3. Attention không chuyên hoá (entropy gần ln Nvalid) ở cả hai arm —
   gradient không tìm thấy tín hiệu "patch giống nhau thì tốt hơn"
   trong 900 steps trên data này.

## Obstacles / OPEN

- Smoke 1 (49535465395) lộ bug export: ablation ONNX fold B-combo hai
  lần (export_onnx sửa act_g tại chỗ) — ABL s40 29.27 bất thường. Đã
  fix snapshot/restore act_g (055cd28), smoke 2 xác nhận ABL=EMB ở
  6 steps. Bài học: mọi rig export 2 ONNX từ cùng model phải restore
  act_g giữa các export.
- Disk quota VM: clone repo full fail "Disk quota exceeded" — push
  bằng Git Data API (blob/tree/commit), không dùng local checkout.
  Một sparse-clone dở bị execution-risk flag, đã xoá, không dùng.
- OPEN (không chạy, kill đã rõ): seed 2 / train dài hơn khó đảo
  ngược (on≈uniform≈flip ở 3 checkpoint + entropy gần đều, cùng
  bằng chứng 3 nguồn như Engram). Plumbing-gain screentone (−2.13
  s40 ở gate-tone) là ứng viên leg riêng nếu user muốn — cần hoà
  giải với embedded suite trước.
- DM10G vẫn là candidate production; probe này không đổi quyết định
  deploy DM10G (chờ user).

## File

- `paired_glow.csv`, `glow_gate.csv`, `tone_gate.csv`, `bw_gate.csv`,
  `emb_analysis.json` (cùng thư mục), `eye/` sheets.
- Artifacts run 49540575237: lama-emb-emb/ctl (ONNX + checkpoints),
  lama-emb-gate (CSVs + cleans), lama-emb-analysis.
- Rig trên main: `tools/lama-embedding/{emb_model,emb_train,emb_gate,analyze_emb}.py`,
  `.github/workflows/lama-embedding-probe.yml`. Copies only, không
  deploy, không ai-cost.
