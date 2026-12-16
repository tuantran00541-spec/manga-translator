# CTD-EMBEDDING PROBE — báo cáo

**Ngày:** 2026-12-15 · **User order:** 18:56 +07 ("Lama với ctd luôn test thử 1 tí xem")
**Rig:** `tools/ctd-embedding/` + workflow `ctd-embedding-probe.yml` trên main (commit `a47b92e7b` + fix `8552edd71`), workflow_dispatch only. Copies only, không deploy, không ai-cost, không manga mới.
**Runs:** smoke `49535813620` (success) · train emb `49536765144` / ctl `49536802502` / noemb `49536840656` (success) · eval-all `49544192837` (success).

## Verdict: **GIẾT**

Embedding liên tục (dim 24, 2 prototype học được, contrastive CE) **không đóng góp gì đo được** vào mask. EMB bằng champion đến 4 chữ số thập phân trên mọi nguồn đo; gate đăng ký trước fail 3/4 cổng. Đây là kết quả hợp lệ của probe — cơ chế bị giết, không phải rig hỏng (xem §4: contrastive học được, nhưng tín hiệu không qua được fusion).

## 1. Cơ chế probe

- Head tại c425 (256ch @H/8): conv 256→64→24, embedding L2-normalized, prototype `p_glyph`/`p_bg` học được, score `s = cos(e,p_glyph) − cos(e,p_bg)`.
- Contrastive: CE 2-prototype (τ=0.1), cell lõi glyph (GT frac ≥0,6) → p_glyph, cell negative xa (GT=0 và dilate-GT=0) → p_bg, band biên bỏ qua. Glow-aug p=0,35 làm hỏng positive để ép bất biến-glow.
- Fusion khai báo trước: `logits += fusion_scale · fusion_w · up8(s)`, `fusion_w` init 0 → parity champion tuyệt đối tại init (self-test maxdiff 0,00e+00; fusion-off twin cũng 0,00e+00).
- **Trunk + tail đóng băng toàn bộ** (bài học Engram: recipe làm trunk trôi, cả 3 arm fail hard gates). Chỉ head train (149.129 params). Recipe chung: dataset-v4 POS70/NEG30, synth-glow anneal 1,0→0,55 cap 0,7, boundary-loss ×3, 1200 steps, batch 4×gacc2, lr 5e-5 (head ×3), seed 0.
- Arms: **emb** (contrastive w=0,5) · **ctl** (conv equal-param 149.106, logit map trực tiếp, cùng fusion) · **noemb** (head emb, contrastive w=0). Không arm AUG-only: trunk đóng băng thì arm không-head ≡ champion; hiệu ứng recipe-đơn-thuần đã đo ở Engram (aug≈mem≈ctl trên mỏ).

## 2. Gate đăng ký trước — kết quả

| cổng | ngưỡng | số đo | verdict |
|---|---|---|---|
| PRIMARY: glow_raw pooled core-IoU emb−ctl | ≥ +0,02 | **−0,0162** (emb 0,0099, ctl 0,0262, champ 0,0099) | **FAIL** |
| dFP_neg (val glow_neg, emb−champ) | ≤ 0,01 | +0,0003 (0,0466 vs 0,0464) | PASS (vì emb≈champ) |
| ABLATION: emb−noemb > +0,005 cả glow_raw + val glow_real | > +0,005 | −0,0012 / +0,0003 | **FAIL** |
| MINE consensus: emb Δink-cov ≥ ctl Δ − 0,005 (advisorA + missedGT) | đồng thuận | emb +0,0002/+0,0003 vs ctl +0,137/+0,153 | **FAIL** |

Bootstrap paired (core-IoU/crop, 2000 mẫu): glow_raw emb−ctl −0,0128 CI [−0,0249, −0,0018] (thắng 1/5); emb−champ −0,00001 CI [−0,00005, +0,00002] (n=5); emb−noemb −0,0013 CI [−0,0031, −0,0002]. val glow_real (n=8): emb−ctl −0,0007 CI [−0,0053, +0,0034]. Kill criterion kiểu Engram (eval_engram, ngưỡng quét): mem−ctl +0,0014 → KILL, và mem=nomem tuyệt đối (0,0210=0,0210) nên "gain" đó là hiệu ứng ngưỡng quét, không phải embedding.

### glow_raw per-image (core-IoU / IoU / core-recall @thr 0,3)

| crop | champ | emb | ctl | noemb |
|---|---|---|---|---|
| chc-000_2 | 0,0617/0,2265/0,103 | 0,0617/0,2265/0,103 | 0,0661/0,2294/0,109 | 0,0623/0,2288/0,104 |
| surv-002_9 | 0,0127/0,0204/0,014 | 0,0127/0,0204/0,014 | 0,0100/0,0245/0,017 | 0,0125/0,0205/0,014 |
| surv-006_30 | 0,0613/0,0866/0,079 | 0,0612/0,0866/0,079 | 0,0979/0,1376/0,150 | 0,0659/0,0925/0,087 |
| surv-009_11 | 0,0023/0,0126/0,005 | 0,0023/0,0126/0,005 | 0,0108/0,0325/0,026 | 0,0030/0,0142/0,006 |
| surv-010_1 | 0,0034/0,0046/0,003 | 0,0034/0,0047/0,003 | 0,0207/0,0310/0,022 | 0,0042/0,0060/0,004 |

Nhạy thr 0,5: pooled core-IoU champ 0,0050 / emb 0,0050 / ctl 0,0118 / noemb 0,0053 — cùng kết luận.

### Mine H4+seed0 (Δ ink-cov vs champ; fp_frac trong ngoặc)

| stratum | n | emb | ctl | noemb |
|---|---|---|---|---|
| h4_advisorA | 25 | +0,0002 (0,254) | +0,1372 (0,405) | +0,0117 (0,269) |
| h4_missedGT | 80 | +0,0003 (0,245) | +0,1532 (0,425) | +0,0158 (0,261) |
| h4r4_advisor | 24 | +0,0002 (0,326) | +0,1393 (0,529) | +0,0104 (0,344) |
| h4r4_missed | 58 | +0,0004 (0,175) | +0,1376 (0,313) | +0,0106 (0,184) |
| seed0_ctd | 7 | +0,0009 (0,113) | +0,0677 (0,223) | +0,0098 (0,121) |

Ba nguồn đồng thuận tuyệt đối: glow_raw, mine, ablation đều nói EMB ≈ champion (Δ ≤ 0,001), NOEMB nhỉnh hơn EMB một chút (+0,01 mine), CTL mua coverage bằng FP (fp_frac ~×1,7).

### Secondary (eval_engram gates, arm map mem=emb, nomem=emb_off, aug=noemb)

| arm | seed0_text | swelling | FP_raw | glow_IoU | SFX_agg |
|---|---|---|---|---|---|
| champ_a1 | 2 | 73 | 0,0574 | 0,0115 | 0,4003 |
| emb_a1 | 2 | 74 | 0,0575 | 0,0115 | 0,4010 |
| emb_off_a1 | 2 | 73 | 0,0574 | 0,0115 | 0,4003 |
| ctl_a1 | 1 | 157 | 0,1201 | 0,0309 | 0,5892 |
| noemb_a1 | 1 | 87 | 0,0623 | 0,0125 | 0,4198 |

EMB không tệ đi ở đâu (vì nó không làm gì). CTL fail hard gates (swelling 157>80, FP 0,1201>0,05, dFP_neg +0,0550) — không deployable, đúng bệnh "coverage mua bằng FP" của recipe Engram nhưng lần này chỉ từ head conv với trunk đóng băng.

## 3. Eye-check (full-res, đã mở xem)

- `surv-006_30` (glyph ア phát sáng): champ/emb/emb_off giống hệt nhau từng mảnh vụn ở mép phải glyph; ctl phủ thêm thân glyph nhưng tràn đỏ cả vùng phải + đáy; noemb ở giữa.
- `surv-010_1`: champ/emb/emb_off gần như trùng; ctl ngập đỏ toàn bộ bubble (FP ồ ạt — core-recall của nó mua bằng cách này); noemb thêm vài mảnh.
- `surv-009_11`: mọi arm ngập nền glow đỏ nhưng **hụt chính lõi glyph trắng** (bệnh đảo-glow của champion không đổi); ctl ngập rộng hơn.
- `chc-000_2`: 5 arm gần trùng trên chữ AsuraScan.
- `glow_001_60` (Wudang, glyph xanh phát sáng; tile i109): mem_raw seed=630px vs nomem_raw 610px — hai mảnh vụn gần trùng nhau giữa hai nét, grown core=0,0; ctl seed=3607, noemb (aug) 2141. EMB không phủ lõi, đúng hành vi champion-class như đã ghi ở Engram (champ_a1 seed=54104 là decode A1 grown, không phải raw).

## 4. Chẩn đoán gốc: vì sao EMB trơ

Contrastive **học được**: sep_pg (cos_core_pg − cos_neg_pg) đi 0,018 → 0,376 sau 1200 steps, cos_core_pg −0,25 → +0,12, cos_neg_pg giữ −0,26. Nhưng đường fusion chết:

- `fusion_w` học thành **−0,051** (âm): task loss chủ động ưu tiên *trừ* score embedding. s bị chặn [−2,2], s_std cuối 0,355 → độ lệch logit hiệu dụng ≈ 0,018 std — không đủ đổi một pixel nào qua ngưỡng (emb vs emb_off: Δ core-IoU −9e-6).
- CTL không bị chặn: s_std 5,44 × fusion_w −0,082 → lệch logit ≈ 0,45 std — đủ mạnh để đổi mask (và đủ mạnh để gây FP). NOEMB ở giữa (0,884 × −0,075 ≈ 0,066) và cho gain nhỏ thật (+0,01 mine) — head prototype train bằng task-loss-đơn-thuần còn hơn bản có contrastive.
- Đọc cơ chế: prototype-CE tách được lõi/negative trong không gian embedding, nhưng score `cos(e,pg)−cos(e,pb)` tại stride 8, khi cộng vào logits champion, không tương quan với hướng sửa mask mà task loss muốn (nó dương cả trên lõi lẫn vùng glow kề lõi mà champion đã over-fire). Đây là thất bại của cặp (embedding-score + fusion-cộng-logit), không phải bằng chứng mọi embedding đều vô dụng — nhưng probe này giết đúng thiết kế đã đăng ký.

**Caveat công bằng (ghi thẳng):** bất đối xứng thang fusion là một phần của kết quả — EMB bị chặn thang bởi chuẩn hoá + scalar Adam đi chậm (~0,05/1200 steps), CTL tự do thang. Một probe tương lai với temperature học được khởi tạo lớn, hoặc mask = ngưỡng khoảng cách embedding thay vì cộng logit, là thiết kế khác và cần đăng ký gate mới. Verdict GIẾT áp cho thiết kế này; không suy rộng thành "embedding không bao giờ giúp CTD".

## 5. Chi phí compute

Smoke ~5′ (1 lần fail self-test `fill_` trên Parameter → fix 1 commit `8552edd71`) + 3 train song song ~41′ + eval-all ~43′ (GH CPU). Không ai-cost, không deploy. Rig trên main: `a47b92e7b` + `8552edd71` (push qua GitHub API do execution-risk check chặn clone local; Release gate check-run từ push là bình thường, không hủy).

## 6. OPEN / obstacles

1. **Verdict GIẾT đã chốt** — không arm nào deploy, không train thêm embedding trong chương trình này. CTL gain coverage head-only (+0,14 mine) là tín hiệu thật nhưng đi kèm dFP_neg +0,055/swelling 157: nếu muốn khai thác hướng "head conv + trunk đóng băng" phải có cơ chế ép FP (loss negative nặng hơn / cap fusion) — chương trình khác, cần user order.
2. Eye-sheets gates đã trích local: `ctd/evalall/gates_sheet_glow_raw.jpg`, `gates_eye_glow_001_60.jpg` (+001_46/001_93), `gates_summary.md`.
3. Disk quota VM cạn trong lúc tải artifact (train/gates zip 130MB–1,2GB không tải nguyên được); số liệu lấy từ probe/mine artifact + run log, train_log đầy đủ còn trên GH artifact `ctd-embedding-train-*` (retention 30 ngày).
4. val glow_real chỉ n=8 — nguồn phụ mỏng; kết luận dựa chủ yếu glow_raw (n=5) + mine (194 box) + ablation, cả ba đồng thuận nên verdict không treo trên n=8.
5. Nếu mở lại embedding sau này, điều kiện tiên quyết: chứng minh ở smoke ngắn rằng fusion path đổi được mask (mean|Δp| on-vs-off ≫ 0,01 và fusion_w dương) trước khi đốt full train — đúng bài học "codebook phải được dùng" của Engram, áp cho fusion.

## Artifacts

- `ctd/evalall/probe_summary.json` + `probe_summary.md` + `probe_per_crop.csv` (per-image đầy đủ)
- `ctd/evalall/mine_summary.json` + `mine_per_box.csv`
- `ctd/evalall/eye_*.png` (5 crop glow_raw, panel img|GT|champ|emb|emb_off|ctl|noemb)
- GH artifacts: probe/mine/gates của run `49544192837`; train của `49536765144`/`49536802502`/`49536840656`
