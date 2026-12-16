# CTD-D6 — Báo cáo cuối (Worker B2, 2026-12-16)

Leg: fine-tune champion `phe_hn06v2_s0` trên D6 exact-alpha. Copies only,
không deploy. Thước: P0 lock (`~/workspace/p0-eval-lock-20261215/`,
EVAL-SPEC §5–6), decode raw prob>0.35 cho mọi model (rig khai báo: A1
rescue/suppressor tác động box-acceptance, không đổi per-pixel core
metric — không có A1 decode riêng trong rig; mọi số dưới đây là raw
0.35, paired). 3 seed/arm, bootstrap paired 2000× theo ca. Gate đăng ký
trước: mix−real glow core IoU ≥ +0.10 (hoặc >2σ); mask trong halo
(oracle∖core) −50% vs champ; retention R29 ≥12/29; không stratum thật
nào hồi quy ≥1σ (σ = lệch chuẩn giữa seed). Kill D6-cho-CTD nếu
mix ≤ real trên P0. Hồi quy >1σ → tối đa 2 vòng reweight.

## 1. Kết quả P0 theo arm (IoU trung bình 3 seed ± σ; champ = 1 model)

| Stratum | n | champ | real | mix (d6v3) | synth | r2mix | r3real | r3mix |
|---|---|---|---|---|---|---|---|---|
| glow | 40 | 0.239 | 0.221±0.006 | 0.252±0.034 | 0.221±0.008 | 0.240±0.025 | 0.250±0.013 | 0.282±0.016 |
| flat_dialogue | 70 | 0.854 | 0.799±0.005 | 0.787±0.003 | 0.785±0.002 | 0.789±0.004 | 0.809±0.004 | 0.782±0.004 |
| screentone | 22 | 0.720 | 0.608±0.012 | 0.557±0.010 | 0.510±0.009 | 0.561±0.009 | 0.631±0.006 | 0.579±0.013 |
| sfx_nonglow | 122 | 0.339 | 0.222±0.010 | 0.277±0.015 | 0.280±0.019 | 0.283±0.019 | 0.246±0.012 | 0.300±0.009 |
| hard_negative | 75 | 0.565 | 0.422±0.011 | 0.349±0.005 | 0.298±0.008 | 0.350±0.012 | 0.452±0.008 | 0.396±0.006 |
| ALL | 329 | 0.513 | 0.416±0.007 | 0.418±0.010 | 0.400±0.006 | 0.419±0.012 | 0.439±0.009 | 0.441±0.008 |

Per-seed glow IoU: real 0.227/0.216/0.220; mix 0.244/0.223/0.290;
synth 0.220/0.213/0.229; r2mix 0.238/0.216/0.266; r3real 0.264/0.239/0.246; r3mix 0.299/0.268/0.279.

FP rate (hard_negative): champ 0.056; real 0.037; mix 0.062;
synth 0.096; r2mix 0.060; r3real 0.047; r3mix 0.085. Core recall screentone: champ 0.893;
real 0.761; mix 0.756; r2mix 0.756; r3real 0.761; r3mix 0.778 — hồi quy screentone là
precision-driven (FP tăng), không phải recall.

## 2. Δ paired + CI95 (bootstrap 2000×, arm case-mean)

| So sánh | glow Δ [CI] | screentone Δ [CI] | hard_neg Δ [CI] | flat Δ [CI] | sfx Δ [CI] |
|---|---|---|---|---|---|
| mix−real (d6v3) | +0.031 [−0.003,+0.069] | −0.051 | −0.073 | −0.012 | +0.054 |
| r2mix−real | +0.019 [−0.015,+0.055] | −0.047 [−0.087,−0.007] | −0.073 [−0.112,−0.041] | −0.010 [−0.024,+0.006] | +0.061 [+0.037,+0.082] |
| r2mix−mix | −0.013 [−0.019,−0.007] | +0.004 | +0.000 | +0.002 | +0.006 |
| r3mix−r3real | +0.033 [−0.007,+0.073] | −0.052 [−0.080,−0.024] | −0.056 [−0.101,−0.017] | −0.027 [−0.037,−0.015] | +0.055 [+0.036,+0.073] |

Per-series glow (bắt buộc đọc theo KILLSWITCH-CHECK §1): wudang
(n=20) champ 0.309, real 0.315, mix 0.394, r2mix 0.383, r3real 0.326, r3mix 0.423;
ch124 (n=18) champ 0.164, real 0.115, mix 0.092, r2mix 0.076, r3real 0.165, r3mix 0.123;
chc (n=1) 0.42–0.48 mọi arm; surv (n=1) champ 0.021, real 0.002,
mix 0.084, r2mix 0.069.
r2mix−real: wudang +0.069 [+0.022,+0.123]; ch124 −0.038 [−0.075,+0.006].
r3mix−r3real: wudang +0.097 [+0.046,+0.159]; ch124 −0.042 [−0.086,+0.001];
loại pass-weak: pooled +0.020 [−0.028,+0.074], wudang +0.087 [+0.032,+0.157],
ch124 −0.081 [−0.133,−0.041]. Anti-drift giữ ch124 của real ở mức champ
(0.165 vs 0.164) nhưng D6 vẫn kéo xuống 0.123 — subtype viền rỗng bị
D6 dạy đè, không phải drift.
Loại 11 ca glow pass-weak (độ nhạy §3): pooled +0.010 [−0.028,+0.053];
wudang +0.064 [+0.013,+0.122]; ch124 −0.071 [−0.108,−0.040] — mâu
thuẫn per-series là thật, không phải artifact GT yếu.

## 3. Halo, retention, mine

Halo mask-area reduction vs champ (px-weighted): real +28/+42/+30%;
mix +14/+50/−84%; synth +57/+63/+41%; r2mix +43/+42/−34%;
r3real −22/+13/+10%; r3mix −114/−53/−50% (bắn halo 1.5–2.1× champ).
Erode core glow 2px ở r3 không cứu được halo: recall lõi tăng thì
firing tràn fringe tăng theo — frontier recall/halo không tách được
bằng reweight.
Seed glow-IoU cao nhất luôn là seed bắn halo nhiều nhất (mix2, r2mix2):
recall lõi được mua bằng firing vào fringe.

R29 surrogate (covered/29): champ 14; real 13/12/12; mix 11/11/12;
synth 11/12/12; r2mix 11/11/11; r3real 15/13/14; r3mix 16/15/14.
P0 retention (core_recall≥0.5, n=254): champ 0.591; real
0.476/0.457/0.449; mix 0.524/0.512/0.555; r2mix 0.559/0.512/0.535;
r3real 0.496/0.461/0.469; r3mix 0.591/0.563/0.563.

Mine H4+seed0 (ink_cov_mean; champ là baseline): h4_advisorA (n=25)
champ 0.391, real ~0.21, mix 0.33–0.41, r2mix 0.42/0.35/0.37,
r3real ~0.28, r3mix 0.42/0.40/0.37; h4_missedGT (n=80) champ 0.420,
r3mix 0.457/0.439/0.423; seed0_ctd (n=7) champ 0.147, r3mix ~0.26.
seed0_ctd (n=7) champ 0.147, real ~0.094, mix/r2mix ~0.239. D6 giúp
thật ở hard-case ink coverage, nhưng gate quyết định là P0.

glow_raw per-image (ca raw trong P0, n=2; bộ engram glow_raw n=5 nằm
trong mine): raw-chc-007_2 champ 0.417, real ~0.476, mix ~0.474,
r2mix ~0.476; raw-surv-002_9 champ 0.021, real ~0.002, mix 0.084,
r2mix 0.069, r3real 0.026, r3mix 0.140.

## 4. Eye-check (mở ảnh full-res, overlay img|core|champ|cand)

Ảnh: `ctd-work/r2-results/eyecheck/`, `ctd-work/r3-results/eyecheck/`.

- wudang-001_91-b04 (thắng rõ nhất, +0.361): chữ trắng lõi đặc + halo
  đỏ trên nền tối — champ gần như không bắn, r2mix0 phủ đầy glyph.
  D6 dạy đúng subtype này.
- wudang-001_46-b00: chữ trắng halo cam trên nền đỏ tối — cand bắn
  gần như không; core GT bạc là khối đặc. Miss.
- wudang-001_60-b00 (s0 và s2 giống nhau): glyph gradient xanh viền
  trắng — cand chỉ bắn viền sáng, ruột gradient không bắn → mask
  để lại ruột glyph, clean sẽ ghost. Partial, không dùng được sạch.
- wudang-001_93-b02: glyph brush đỏ sẫm trên trắng, bóng hồng —
  champ và cand đều bắn lấm tấm thân glyph; cand có FP nhỏ trên
  bóng xám. Hòa yếu.
- ch124-001_45-b00 (thua rõ, −0.144): glyph viền vàng rỗng ruột trên
  trắng — champ bắn viền khá, cand bắn 0. Đây là failure mode ch124:
  D6 glow 100% lõi đặc (hollow_outline 0/1920) dạy model bỏ subtype
  viền rỗng.
- ch124-001_36-b02: glyph cyan trên speedline đỏ; core GT bạc tràn
  speedline (nhiễu GT), cả hai model ~0. Ca nhiễu-GT, không kết luận.
- r3 (mix0): 001_46 sửa được (bắn đầy, IoU 0.591; nhưng mask béo,
  tràn vào vùng halo cam — khớp số halo −114%). 001_60 vẫn chỉ bắn
  viền, ruột gradient xanh không bắn (0.136) — failure không đổi.
  001_93 bắn thân glyph + blob FP hồng trên bóng/halo (0.147 ≈ champ
  0.145). ch124-001_45 bắn viền chắp vá (0.298; seed1/2 chỉ 0.12–0.13)
  so với champ bắn viền liên tục sạch hơn. 001_91 thắng sạch (0.568).
  Mắt khớp số: D6 thắng lõi đặc, thua viền rỗng + ruột gradient, và
  recall mua bằng halo firing.

## 5. Learning curves (val probe mỗi 250 step, n=48)

val_real IoU step0→1500: real 0.366→0.807–0.809; mix 0.366→0.769–0.777;
r2mix 0.366→0.760–0.771; r3real 0.366→0.763; r3mix 0.366→0.692–0.700
(val_d6 0.705→0.760–0.764). Recipe anti-drift học chậm hơn trên val
probe (lr thấp + freeze dài) nhưng P0 thật tốt hơn — val probe n=48
không phải thước quyết định. Mix trả ~0.04–0.07 val_real IoU cho D6
suốt quá trình, không crossover muộn; curve phẳng sau ~1250 step. Chi tiết: `ctd-work/r3-results/analysis-r3.json` (`curves`).

## 6. Gate từng mục

| Gate | d6v3 mix | r2mix | r3mix |
|---|---|---|---|
| glow Δ vs real ≥+0.10 hoặc >2σ | +0.031, 2σ=0.069 FAIL | +0.019, 2σ=0.050 FAIL | +0.033, 2σ_mix=0.032 (CI chứa 0; no-weak +0.020; per-series mâu thuẫn) FAIL |
| halo −50% vs champ | TB −7% FAIL | TB +17% FAIL | TB −72% FAIL |
| R29 ≥12/29 | 11/11/12 FAIL | 11/11/11 FAIL | 16/15/14 PASS |
| hồi quy stratum <1σ | screentone −0.051 (4.4σ), HN −0.073 FAIL | screentone −0.047, HN −0.073 FAIL | screentone −0.052 (9σ), HN −0.056, flat −0.027 FAIL |

r2 (reweight vòng 1: lọc 50% flat, HN×2.0, screentone×1.5) gần như
không đổi số nào so với d6v3 mix (glow Δ −0.013 [−0.019,−0.007] —
thậm chí thấp hơn có ý nghĩa). Chẩn đoán vòng 2 (r3, khai báo trước
khi dispatch trong `tools/ctd-d6/README.md`, commit 3f5e7c2e7):
drift recipe (mọi arm mất 0.05–0.11 vs champ ở flat/screentone) +
D6 thiếu subtype viền rỗng + FP precision-driven. r3: lr 3e-5,
trunk freeze 600, trunk_lr_mult 0.25; dataset r3 (glow low-contrast
×1.5, screentone ×0.5, HN ×3.0, core glow erode 2px); arm real-r3
đối chứng cùng recipe.

## 7. Verdict

**KILL D6-cho-CTD** (dataset d6-v2 + họ recipe hiện tại). Hai vòng
reweight đã dùng hết (r2, r3). r3mix qua duy nhất gate R29; glow Δ
+0.033 không đạt +0.10, CI chứa 0, loại pass-weak còn +0.020, và
per-series mâu thuẫn (wudang +0.097 vs ch124 −0.081 no-weak) nên
pooled không được dùng để chốt (§1 KILLSWITCH-CHECK); halo −72%
trung bình (cần +50% reduction); screentone/HN/flat hồi quy 7–9σ.
Hiệu ứng D6 là thật nhưng hẹp: glow lõi đặc (wudang), sfx_nonglow
+0.055, mine hard-case ink coverage trên champ. Giá phải trả: bắn
halo 1.5–2.1× champ, phá glow viền rỗng ch124, FP precision-driven
trên screentone/HN. Không arm nào đủ gate để thay champ; không deploy.

Giữ lại được (không phải deploy D6): **recipe anti-drift** (lr 3e-5,
trunk freeze 600, trunk_lr_mult 0.25) cải thiện chính arm real:
r3real−real glow +0.029 [+0.016,+0.043], screentone +0.023
[+0.010,+0.038], flat +0.011, R29 15/13/14 vs 13/12/12, ch124 giữ
ở mức champ. Recipe này nên thành mặc định cho mọi fine-tune CTD
sau, độc lập với D6.

Điều kiện mở lại D6-cho-CTD (dataset mới + pre-registration mới,
không phải reweight nữa): (1) D6 có subtype glow viền rỗng/hollow
(hiện 0/1920) và ruột gradient; (2) định nghĩa core tách fringe
mạnh hơn erode 2px (alpha-threshold cao hơn) để phá frontier
recall/halo; (3) negative mining trên screentone thật. Thiếu (1)
thì ch124-type glow tiếp tục bị dạy đè bất kể weight.

## 8. Khuyến nghị arm LaMa phụ

**Không mở arm LaMa phụ vì CTD-D6.** P0 đã chốt bệnh chính là mask
coverage; CTD-D6 không giao được mask đủ gate (arm tốt nhất r3mix:
glow core recall 0.290 vs champ 0.248 và retention ngang champ,
nhưng FP hard_negative 0.085 vs champ 0.056 và halo firing 1.5–2.1×
— mask tràn art sẽ làm LaMa smear art, đổi ghost lấy artifact).
Quyết định LaMa vẫn theo thí nghiệm oracle-mask của P0 (ghost dưới
oracle mask > +0.6 mới mở kiến trúc LaMa), không theo kết quả leg
này. Coverage gain rẻ nhất hiện có là recipe anti-drift trên real
(r3real), không cần LaMa arm để bù. Nếu một leg CTD tương lai qua
đủ gate glow+halo, đánh giá lại nhu cầu LaMa lúc đó.

## 9. Manifest ∩ holdout

Mọi run: `train_manifest.json` ghi `holdout_intersection: []` (loader
assert lúc train) cho cả real (dataset-v4 allowlist, kept 2153/dropped
1722) và D6 (6720 entries, series real_plate/synthetic). Kiểm chứng
độc lập: quét token holdout {wudang,ch124,villainous,kunon,busybody,
surv,chc,cha,mta,sm} trên id/plate_id/canvas_source của
manifest.jsonl r2 và r3 → 0 hit. Manifests:
`ctd-work/d6v3-results/manifests/` (thiếu synth2 — xem OPEN),
`ctd-work/r2-results/manifests/`, `ctd-work/r3-results/manifests/`.
Caveat legacy (README amendment 2026-12-15): synth_glow2/synth_phe
trong real arm không chứng minh được provenance per-crop; dhash audit
0/3185 near-match vs holdout slices. Rò rỉ nền nếu có thổi phồng real
và champ như nhau — bảo thủ cho verdict giữ D6.

## 10. Obstacles / OPEN

- OPEN-1: synth2 train manifest + train log vắng trong
  d6v3-results (artifact vòng d6v3 synth2 chưa được Worker B thu;
  số eval synth2 có đủ trong per_case). Không chặn verdict (synth là
  arm chẩn đoán, không phải arm gate).
- OPEN-2: R29 là surrogate fixed-box raw-decode, không phải app-stage
  R29 đầy đủ (distill gate chặt hơn). Gate ở đây dùng surrogate ≥12/29
  theo khai báo rig.
- OPEN-3: core GT là silver (dựng từ CTD prob + ink evidence); ca
  ch124-001_36-b02 cho thấy core tràn speedline. Độ nhạy pass-weak đã
  báo ở §2; kết luận per-series không đổi.
- Worker B chết restart drain 09:11 +07 giữa lúc tải artifact r2;
  B2 thu lại đủ 3 run r2 (49694082439/49694103995/49694124710 success)
  và chạy tiếp. Không mất số.
- OPEN-4: σ trong gate ">2σ" đọc theo σ của arm mix (0.016 → 2σ
  0.032); theo σ gộp hai arm (0.021 → 2σ 0.041) thì Δ +0.033 cũng
  không qua. Verdict kill không phụ thuộc cách đọc này (halo +
  hồi quy + per-series đều FAIL độc lập).
- OPEN-5: synth0/synth1 train log trong d6v3-results không có val
  probe rows (synth arm log khác schema); curves §5 thiếu synth —
  không chặn verdict.

## 11. Tái lập

Runs: `ctd-work/d6v3-runs.json`. Số liệu: `ctd-work/r3-results/
analysis-r3.json` + `final_per_case.csv` + `final_r29.csv` (merge
d6v3+r2+r3, champ rows kiểm chứng identical giữa các eval). Script:
`ctd-work/r3-results/analyze_r3.py`. Rig: workflow ctd-d6-train.yml,
`tools/ctd-d6/` (commit 3f5e7c2e7 thêm input lr/trunk_freeze_steps/
trunk_lr_mult, mặc định giữ recipe r2). Dataset r3:
release data-train-v1 asset d6-dataset-a2v2-r3.zip md5
688844d9986033ae7c7a030f6b8c00fb. Smoke r3: run 49701425798 success.
