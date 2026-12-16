# EMBEDDING-PROBE (CTD + LaMa) — báo cáo tổng hợp

**Ngày:** 2026-12-15 · **User order:** 18:56 +07 ("Lama với ctd luôn test thử 1 tí xem")
**Thiết kế:** probe rẻ, gate giết đăng ký trước, embedding liên tục học được (khác Engram slot rời rạc vừa thua ở cả hai model), control equal-parameter bắt buộc. Copies only, không deploy, không ai-cost, không manga mới.

## Verdict tổng

| Model | Verdict | Bằng chứng quyết định | Sản phẩm phụ |
|---|---|---|---|
| **CTD** | **GIẾT** | EMB−CTL glow_raw core-IoU **−0,0162** (cần ≥+0,02); EMB = champion đến 4 chữ số thập phân trên cả ba nguồn (glow_raw/mine/ablation); fusion_w học thành −0,051, lệch logit hiệu dụng ~0,018 std | CTL head-only (trunk đóng băng) cho coverage +0,14 mine nhưng dFP_neg +0,055, swelling 157 — tín hiệu thật, cần chương trình ép FP riêng |
| **LaMa** | **GIẾT** | Ghost EMB−DM10G **+0,001** (cần ≤−0,5); ablation ABL−EMB **−0,002** (cần ≥0,3); on≈uniform≈flip mọi checkpoint, attention entropy ~6,25 ≈ ln(Nvalid) | Plumbing gain screentone s40 −2,13 (uniform đạt y hệt — không phải retrieval); DM10G giữ nguyên vị thế candidate |

**Kết luận chung:** tra cứu theo độ giống — rời rạc (Engram) hay liên tục (embedding) — đều đóng góp 0 đo được ở cả hai model. CTD chết ở fusion (score embedding không qua được cổng cộng-logit), LaMa chết ở retrieval (không có việc cho patch giống nhau trên nền mask DM10G). Hai cơ chế chết khác nhau, cùng một kết luận: hướng "memory/retrieval" đóng lại ở cả hai model; trần còn lại là data (D6) và mask coverage.

## CTD — chi tiết

Report đầy đủ: [ctd/REPORT.md](sandbox://workspace/embedding-probe-20261215/ctd/REPORT.md)

- **Cơ chế:** head tại c425, embedding dim 24 + 2 prototype học được (p_glyph/p_bg), contrastive CE τ=0,1, fusion khai báo trước `logits += fusion_w·up8(cos(e,pg)−cos(e,pb))`, fusion_w init 0 (parity champion 0,00e+00). Trunk+tail đóng băng toàn bộ; arms emb / ctl (equal-param 149.106 vs 149.129) / noemb; 1200 steps. Runs: smoke `49535813620`, train `49536765144`/`49536802502`/`49536840656`, eval-all `49544192837` — tất cả success.
- **Gate:** PRIMARY emb−ctl −0,0162 FAIL (emb 0,0099 = champ 0,0099; ctl 0,0262); dFP_neg +0,0003 PASS (vì emb≈champ); ABLATION emb−noemb −0,0012/+0,0003 FAIL; MINE emb +0,0002/+0,0003 vs ctl +0,137/+0,153 FAIL. Bootstrap glow_raw emb−ctl −0,0128 CI [−0,0249,−0,0018]; emb−champ −0,00001 CI [−0,00005,+0,00002].
- **Chẩn đoán gốc:** contrastive học được (sep_pg 0,018→0,376) nhưng fusion chết — task loss chủ động trừ score embedding (fusion_w −0,051); CTL không bị chặn thang (~0,45 std) nên đổi được mask nhưng mua coverage bằng FP (fp_frac ×~1,7, surv-010_1 ngập cả bubble). Eye-check full-res 5 crop glow_raw + glow_001_60 xác nhận EMB trùng champion từng mảnh vụn.
- **Caveat công bằng:** bất đối xứng thang fusion là một phần kết quả — verdict giết đúng thiết kế đã đăng ký, không suy rộng "mọi embedding đều vô dụng". Probe tương lai phải chứng minh ở smoke rằng fusion path đổi được mask (mean|Δp| ≫ 0,01, fusion_w dương) trước khi đốt full train.

## LaMa — chi tiết

Report đầy đủ: [lama/REPORT.md](sandbox://workspace/embedding-probe-20261215/lama/REPORT.md)

- **Cơ chế:** PatchRetrieval tại bottleneck stride-8 (embedding high-pass 1×1, ứng viên patch 16px vùng valid cùng crop, softmax liên tục Q·K, 1.313.536 params, winner đóng băng, 900 steps trên hình học mask DM10G). Arms: EMB / CTL (flipped-K) / ABL (attention đều) / DM10G / W0, cùng mask DM10G. Runs: smoke `49535465395` + `49537837914`, full `49540575237` success.
- **Gate:** G1 ghost EMB−DM10G +0,001 (W/L 6/5) FAIL; G2 seam/band +0,035/+0,024 PASS; G3 s40 21,64 vs 23,77 (−2,13) PASS nhưng ABL 21,61 ≈ EMB → gain là plumbing; G4 wall ×1,026 PASS; G5 ablation ABL−EMB −0,002 FAIL. EMB−CTL −0,062 (nhiễu). Rig sanity: DM10G/W0 tái lập đúng số gate cũ từng slice.
- **Eye-check full-res:** 001_64 DM10G≈EMB (blob glyph trắng còn nguyên cả hai); Wudang 001_60 sạch như nhau; Busybody p001 crop EMB/DM10G pixel-identical.
- **Đọc kết quả:** ghost-glow trên nền DM10G là bệnh đã chữa bằng mask; phần còn lại (001_64 guard-cap, 001_47 mask-miss, fringe band) không phải bệnh thiếu texture ứng viên. Plumbing-gain screentone là ứng viên leg "adapter conv rẻ" riêng, cần hoà giải hai harness trước khi theo đuổi.

## OPEN / quyết định cần user

1. **CTD CTL head-only:** gain coverage +0,14 mine là tín hiệu thật nhưng FP/swelling fail — khai thác cần chương trình riêng ép FP (loss negative nặng / cap fusion), cần user order.
2. **LaMa plumbing-gain:** s40 −2,13 ở gate-tone nhưng embedded suite cho EMB tệ hơn off — hai harness chưa thống nhất; leg adapter rẻ chỉ đáng nếu hoà giải xong.
3. **Hướng memory/retrieval đóng lại** ở cả hai model (Engram rời rạc + embedding liên tục đều 0). Trần còn lại: data D6 exact-alpha + mask coverage (DM10G), theo P0/oracle-mask đang chạy song song.
4. DM10G giữ nguyên vị thế candidate production; probe này không đổi quyết định deploy.

## Artifacts

- CTD: [probe_summary.json](sandbox://workspace/embedding-probe-20261215/ctd/evalall/probe_summary.json) · [probe_per_crop.csv](sandbox://workspace/embedding-probe-20261215/ctd/evalall/probe_per_crop.csv) · [mine_summary.json](sandbox://workspace/embedding-probe-20261215/ctd/evalall/mine_summary.json) · eye sheets `ctd/evalall/eye_*.png`, `gates_eye_glow_001_60.jpg`. Rig main: `a47b92e7b` + `8552edd71`.
- LaMa: [paired_glow.csv](sandbox://workspace/embedding-probe-20261215/lama/paired_glow.csv) · [glow_gate.csv](sandbox://workspace/embedding-probe-20261215/lama/glow_gate.csv) · [tone_gate.csv](sandbox://workspace/embedding-probe-20261215/lama/tone_gate.csv) · [bw_gate.csv](sandbox://workspace/embedding-probe-20261215/lama/bw_gate.csv) · eye `lama/eye/`. Rig main: `048120d` + `055cd28`.
- Obstacles đã xử lý: smoke fail 1 lần mỗi nhánh (CTD `fill_` trên Parameter; LaMa export fold B-combo hai lần) → fix gộp 1 commit → pass. Disk quota VM chặn clone/tải artifact lớn — push qua GitHub API, số liệu từ artifact nhỏ + run log; artifact lớn còn trên GH (retention 30 ngày).
