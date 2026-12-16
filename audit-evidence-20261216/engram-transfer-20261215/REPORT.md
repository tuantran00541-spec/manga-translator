# ENGRAM-TRANSFER — báo cáo tổng hợp

**Ngày:** 2026-12-15 · **User order:** 12:34 +07 ("Engram à thử áp dụng nó cho kiuyha lama ctd xem")
**Thiết kế theo cố vấn 1214 session 6** (`~/workspace/inkling-small-advisor/session6-engram-claudecode.txt`): CTD hạng 1 (key bất biến-glow + denoising associative memory + kill-switches), Kiuyha EV thấp-trung bình (baseline rẻ trước), LaMa EV thấp (dilation trước, memory dễ khuếch đại ghost). Mỏ hard-case chính thức (user 14:36 +07): H4 ghost-hunt + S0 disagreement + seed0 split.

## Verdict tổng

| Model | Verdict memory | Bằng chứng quyết định | Sản phẩm phụ có giá trị |
|---|---|---|---|
| **CTD** | **GIẾT** | Kill-switch KILL theo luật (kNN ΔFP +0,0121 > 0,01); train 3-arm: mem−ctl glow IoU **−0,0040** (kill criterion cần ≥+0,02); codebook 30–43/2048 slot, gate 0,06–0,08 — bảng không được dùng | Shared recipe (glow-aug + boundary-loss) cho +0,15 ink-cov trên mỏ H4 ở cả 3 arm — ứng viên leg CTD thường, không cần memory |
| **LaMa** | **BỎ** | MEM ≈ shuffled (Δ≤0,02), MEM−CTL ghost −0,008/−0,011 (nhiễu); retrieval đóng góp 0 | **DM10NG** (model-side dilation radius 10, bỏ rim-guard): Wudang ghost +1,263→−3,625, glow slices →−4,8/−17,0/−3,4, LO09 0,127→0,038 — candidate production |
| **Kiuyha** | **NGƯNG theo lệnh user 18:19 +07** | Sau 4 lần fail rig p2; cơ chế frame-prototypes EV thấp theo cố vấn; **chưa có số paired** | Stage A: box-merge FAIL bằng oracle (ceiling 6/88, 9/82) — bệnh là lệch hình học box đơn + thiếu candidate ss (9/13 cover=0), không phải vỡ mảnh |

## CTD — chi tiết

Report đầy đủ: [ctd/REPORT.md](sandbox://workspace/engram-transfer-20261215/ctd/REPORT.md)

**Kill-switches (run 49496493831, bank 743.008 cells):** oracle glow IoU +0,2038 (CI [+0,139,+0,276], dFP 0,0000, core rec 0,498→0,833); kNN +0,1130 (CI [+0,064,+0,171]) nhưng ΔFP_neg +0,0121 vượt ngưỡng đặt trước +0,01 đúng 0,21 điểm → **KILL theo luật**. Trade-off từ rows: logit β=32 ΔFP +0,0009 nhưng ΔIoU chỉ +0,0197; max +0,1130 tại +0,0121 — không điểm đã đo nào thỏa cả hai ngưỡng ngoài vùng logit nông. glow_raw (n=5): 0,0468→kNN max 0,0756 (+0,0288, dương 5/5)→oracle 0,2764.

**Train 3-arm (user override 16:11 +07; runs 49505260710/49505279204/49505296967; eval-all 49519717395):**

| arm | seed0_text | swelling | FP_raw | glow_IoU | SFX_agg |
|---|---|---|---|---|---|
| champ_a1 | 2 | 73 | 0,0574 | 0,0115 | 0,4003 |
| mem_raw | 4 | 156 | 0,0690 | 0,0368 | 0,3909 |
| nomem_raw | 4 | 141 | 0,0634 | 0,0297 | 0,3845 |
| ctl_raw | 4 | 155 | 0,0697 | 0,0408 | 0,3817 |
| aug_raw | 4 | 140 | 0,0552 | 0,0305 | 0,3615 |

- **Kill criterion FAIL:** mem−ctl = −0,0040. **Hard gates cả 3 arm FAIL** (swelling >80, FP >0,05, seed0 raw 4>1) — shared recipe làm trunk trôi.
- **Mine eval (194 box, H4+seed0):** mem/ctl/aug bằng nhau (advisor-A +0,146/+0,145/+0,150; missed-GT +0,147/+0,145/+0,148) — gain là recipe.
- **Ablation:** mem−nomem +0,0071 glow IoU (dương nhỏ), mem−ctl âm → cả hai điều kiện "gain đến từ memory" không đạt. Ba nguồn (glow_raw/mine/ablation) đồng thuận: memory không đóng góp vượt capacity.
- **Codebook chết:** 30–43/2048 slot active, gate_mean 0,06–0,08 — gate học tự đóng. Oracle headroom có thật nhưng cơ chế học không khai thác được ở prototype này.

## LaMa — chi tiết

Report đầy đủ: [lama/REPORT.md](sandbox://workspace/engram-transfer-20261215/lama/REPORT.md)

- **Memory:** clean-key codebook, train 1200 steps (runs 49485321100/49485328873), gate chương 49509862564: MEM vs BSTAR ch124 ghost −0,000 (W/L 7/13), Wudang +0,142; MEM vs CTL −0,008/−0,011. MEM-on ≈ MEM-shuffled mọi checkpoint → retrieval đóng góp 0. H4-glow check False → worth_it=False.
- **Dilation:** build-side giãn mask chữa Wudang nhưng hỏng ch124 (flip routing); **model-side DM10NG chữa cả hai** (số ở bảng tổng). Giá: fill_dev +1,1/+1,3, seam +2,5/+3,6, ca 001_64 khuếch đại +33,4 (trắng-trên-tối, chưa có guard). H4 mine: 8 box glow ch124 + 19 Wudang; 001_47 mask-miss là bệnh CTD.
- **OPEN:** deploy DM10NG cần gate B/W manga thật (band repaint screentone chưa đo); guard cap-radius theo độ sáng hole cho ca 001_64 chưa đo; seed 2 chưa chạy.

## Kiuyha — ngưng

Report nhánh: [kiuyha/REPORT.md](sandbox://workspace/engram-transfer-20261215/kiuyha/REPORT.md)

- **Stage A box-merge: FAIL oracle-proven** — oracle-merge biết GT chỉ cứu 6/88 (S4) / 9/82 (S0); 74/88 ca là box đơn lệch hình học (IoU<0,5), frags/GT 0,833. ss: 9/13 GT cover=0 ở S0 raw — thiếu candidate tầng detector.
- **Stage B resolution:** run 49473742523 (res1024 vs res1280) — artifacts res1024 epoch 0–6 + eval có local; verdict paired chưa chốt khi ngưng.
- **Stage B2 P2 fail 4 lần:** 49509014008 `KeyError: 'Upsample'` (build P2 start weights); 49510048839 `TypeError: Detect.__init__() takes 1–5 args, 8 given`; 49511101984 + 49512294706 **exit 143** (runner bị kill/OOM trong train, job batch 4→2 vẫn chết). Run 49513668838 bị user cancel 18:19 +07 (conclusion: cancelled).
- **Verdict:** ngưng theo lệnh user 18:19 +07 sau 4 lần fail rig p2; cơ chế frame-prototypes EV thấp theo cố vấn; chưa có số paired. Stage C set-level completion không chạy. Mỏ đã ghi nhận eval-only: 11 false-box seed0, 1.131 S0 disagreement clusters, H4 missed-GT 80.

## Chi phí compute

CTD: kill-switch ~36′ + 3 train + eval-all (GH). LaMa: ~5 giờ runner. Kiuyha: Stage A ~1′ local + Stage B run dài + 4 run p2 fail ngắn. Không ai-cost, không deploy, copies only. Rig: `tools/ctd-engram/`, `tools/lama-engram/`, `tools/kiuyha-engram/` (workflow_dispatch only).

## OPEN / quyết định cần user

1. **DM10NG deploy?** Candidate production cho ghost-glow; cần gate B/W manga thật trước deploy.
2. **CTD recipe gain (+0,15 mỏ H4):** đưa glow-aug+boundary-loss vào leg CTD thường (D6/D2 advisor session 4 đang chờ chọn) hay bỏ vì hard gates fail do trunk trôi?
3. **Kiuyha:** nhánh đóng; bệnh ss/fragmentation vẫn mở — thuốc theo chẩn đoán là P2/assignment/data, rig P2 cần fix build (Upsample/Detect signature) + OOM trước khi thử lại, chỉ khi user mở lại.
4. Guard 001_64 (cap radius theo độ sáng hole) chưa đo.
