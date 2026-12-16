# RAW TRIO BENCHMARK — Kiuyha → CTD → LaMa chạy thô (2026-12-16)

Lệnh user 2026-12-16 10:53 +07: "đo 3 model khi kết hợp với nhau nhưng chạy thô trước".
Chỉ đo + báo số. Không sửa production config, không deploy.

## Headline

| Chỉ số | Số |
|---|---|
| Lát sạch end-to-end chạy THÔ — P0 lock (161 lát, 367 ca) | **9.94%** (16/161); case-clean 22.89% |
| Lát sạch THÔ — chapter thật, paired (151 lát, 510 bubble) | **27.81%**; bubble-clean 44.71% |
| Rescue hiện tại gánh (app − thô, slice-clean paired, loại bubble preserve) | **+4.46pp** CI [−0.89, +9.82] (n=112 lát) — CI chứa 0 |
| Lưới bất biến mô phỏng (net − thô, cùng điều kiện) | **+4.46pp** CI [+0.89, +8.04] — bằng rescue, có ý nghĩa thống kê |
| P0: net − thô slice-clean | **+5.59pp** CI [+2.48, +9.32] (9.94% → 15.53%) |

Điểm gãy tương tác lớn nhất: **mask của CTD phủ thiếu thân chữ** (glow halo coverage 0.078; SFX mask chỉ ăn viền nét, thân chữ còn nguyên sau clean — mắt xác nhận wudang-001_67-b01). Điểm gãy tương tác thứ hai: **chuỗi frame sát viền → mask chạm viền → LaMa ăn viền** — 100% ca hỏng viền ở P0 (37/37) và 33/34 ở chapter đều có mask∩viền > 0, và dự báo được từ mask trước khi clean (P0: 37/37 đúng, 0 ca bất ngờ).

## Cách đo (định nghĩa THÔ, khóa trước khi chạy)

- **Kiuyha RAW**: `kiuyha-tuned-nextleg.onnx` (md5 `01026e2082a6717a9a1b232313533e01`), decode+NMS conf 0.25, 1 model duy nhất. Không aux model, không overview/halves, không pad box, không merge/split/anti-junk.
- **CTD RAW**: `ctd_seg.onnx` V2 combo (md5 `c06e98fd6c3ba380f8dd7aaab36f6f2c`) qua `ctd_mask.probability()` của app (fusion đa scale là wrapper suy luận của model), mask = prob > 0.3 trên crop có context pad, cắt trong frame. Không faint-letter/grow/fringe/plate, không rim guard, không A1.
- **LaMa RAW**: `lama-winner-a125-opset18.onnx` (md5 `f6066a53e9907c2a4b2284ac71b69cde`), 1 lượt theo nhóm mask, crop = bbox mask + 48, mask giữ nguyên (không DM10G dilation), dán đúng pixel mask (không smart-fill/feather/re-clean).
- **4 arm/ca P0**: raw / oracle_frame (CTD chạy trong bbox(core∪oracle)+8) / oracle_mask (file oracle cho glow; core+halo dilate3+close cắt GT+24 cho phần còn lại) / net (không dùng GT: mở mask tới ink lệch nền >25 + prob CTD ≥0.08 trong dải ≤19px quanh mask thô, cắt dải viền bubble, clean lại 1 lần).
- **Bất biến "sạch"**: không lost; glyph nằm trong frame (core ngoài frame = 0); border survival ≥0.95 và sector xấu nhất ≥0.8 (khi đo được viền); ghost_pct ≤5 trên eval mask neo GT (core∪oracle + thành phần mask chạm dilate(GT,16); chapter: letters ∪ mask∩dilate(letters,16)). Hard-negative sạch = không frame khớp nào vẽ ≥100px mask.
- **Taxonomy** (ưu tiên): lost_kiuyha / frame_induced (raw bẩn, oracle-frame sạch) / ctd_mask (oracle-frame bẩn, oracle-mask sạch) / lama_prior (oracle-mask vẫn bẩn) / fp_hardneg / clean / unclassified_no_oracle (villainous, không có core GT).
- Rig assert md5 3 model mỗi run. Run full cuối: GitHub Actions `49722252987` (main `b8915a0a7`), 6 shard success, 0 lỗi ca. Số local mini-run 5 ca khớp từng số với CI.

## P0 lock — kết quả paired (367 ca, 161 lát)

Taxonomy: lama_prior 172, clean 84, lost_kiuyha 45, fp_hardneg 36, unclassified_no_oracle 14, frame_induced 9, ctd_mask 7.

| Stratum | n | raw clean | net clean | lost | CTD IoU raw → oracle-frame | ghost raw / of / om |
|---|---|---|---|---|---|---|
| flat_dialogue | 78 | 26.92% | 35.90% | 5 | 0.5506 → 0.6172 | 11.72 / 7.80 / 8.93 |
| glow | 40 | 0% | 12.50% | 5 | 0.3054 → 0.3090 | 82.73 / 79.69 / 43.12 |
| sfx_nonglow | 135 | 4.44% | 18.52% | 27 | 0.2862 → 0.4057 | 70.65 / 73.81 / 65.86 |
| screentone | 22 | 4.55% | 9.09% | 8 | 0.3027 → 0.4608 | 59.49 / 42.90 / 39.58 |
| hard_negative | 92 | 60.87% (FP 36/92 = 39.13%) | — | 0 | — | — |

Phân rã ghost (paired, bootstrap CI):
- Δ(oracle-frame − raw) = **−4.24** CI [−6.76, −1.77] (n=326) → frame của Kiuyha gây +4.24 điểm ghost so với frame oracle.
- Δ(oracle-mask − oracle-frame) = **−10.64** CI [−13.21, −8.11] → mask của CTD gây +10.64 điểm ghost so với mask oracle.
- Phần còn lại (ghost với mask oracle = 45.25 trung bình) nằm ở khâu clean/mask-oracle — xem phân rã lama_prior bên dưới, không gán hết cho LaMa.

### Tầng Kiuyha

- Lost dialogue 18/140 (12.86%); loại raw-crop series (surv/chc/cha/mta/sm, spec OPEN-1 loại khỏi kết luận Kiuyha): lost 12/133 (9.02%) — flat 1, glow 4, screentone 7.
- Core nằm ngoài frame ở 166 ca (đa số phần ngoài rất nhỏ: chỉ 4 ca rớt sạch *duy nhất* vì containment, 2 ca trong số đó phần ngoài ≤1%).
- Match IoU trung vị (ca khớp) 0.5416 — frame thô lỏng, là nguồn của ΔIoU CTD bên dưới.
- Frame cách viền bubble ≤8px: 33 ca (P0 đo được viền).

### Tầng CTD

- IoU raw 0.3285 vs oracle-frame 0.4203; Δ paired **+0.1035** CI [+0.0835, +0.1245] (n=316) → khoảng 1/4 chất lượng mask mất vì frame, phần còn lại là bản thân CTD.
- **Glow halo coverage 0.0783** — mask chỉ phủ 7.8% quầng sáng. Đây là điểm gãy lớn nhất: mắt thấy halo cháy xuyên qua fill của LaMa (wudang-001_05-b00: ghost 78.48 → net 6.22 khi mask phủ halo).
- Core-miss share trung bình 0.4347 (43% ink core không nằm trong mask — bị kéo bởi SFX/glow).
- CTD im lặng hoàn toàn (mask 0px dù có frame): 64 ca; với frame oracle vẫn 23 ca.
- Overflow neo GT: 51 ca, tổng 46,634px mask tràn ngoài frame chạm vùng GT.
- Mask chạm viền bubble: 42 ca; dự báo survival <0.95 từ mask: 37 ca.

### Tầng LaMa + phân rã lama_prior (172 ca)

lama_prior không phải một khối "LaMa yếu". Phân rã theo kiểu hỏng của arm oracle-mask:

| Nhóm | n | Cơ chế |
|---|---|---|
| flat_dialogue hỏng viền (om_surv <0.95, ghost ok) | 31 (+1 both) | Mask oracle (core+halo) cũng chạm viền → LaMa dán đè viền. Tương tác mask×viền, net cắt viền sửa được (net_surv = 1.0 ở các ca mẫu). Không phải prior của LaMa. |
| sfx_nonglow hỏng ghost | 89 | Mắt xác nhận (wudang-001_67-b01): mask CTD + mask oracle (core bạc 541px) chỉ phủ viền nét, **thân chữ SFX không nằm trong mask nào** → LaMa không có gì để xóa. gv3 residual >0.6 ở 67/89 (dư cấu trúc thật) nhưng nguyên nhân là coverage của mask/core GT, không phải LaMa từ chối xóa. Net mở mask theo ink lệch nền: Δghost −37.91 CI [−42.18, −33.22], vẫn còn viền trắng sót. |
| glow hỏng ghost | 29 | Mask oracle (file) đưa ghost 79.69 → 43.12 (Δ −36.57 CI [−44.52, −28.49]) nhưng vẫn >5: LaMa fill trên quầng sáng còn dư sáng. Đây là phần prior thật của LaMa trên glow. |
| flat ghost | 11 | Dư ink thật sau mask oracle (gv3>0.6: 7 ca flat). |
| screentone | 10 | Δghost oracle-frame −16.60 (frame là nút thắt chính ở screentone), oracle-mask thêm −3.32 CI chứa 0. |

Screentone damage: art_grad_ratio raw 0.613 vs oracle-mask 0.423 (lý tưởng 1.0) — clean thô làm phẳng screentone mạnh; mask oracle giảm một phần.

### Chuỗi viền bubble (tương tác 3 model)

- P0 (43 ca đo được viền): hỏng viền 37; **cả 37 đều có mask∩viền >0 và pred_surv <0.95**; 0 ca pred-ok-mà-hỏng. Δ(actual − pred) = −0.0143 CI [−0.0487, +0.0048] → LaMa thô **không dựng lại viền**: survival thực = survival dự báo từ mask. Hỏng viền là quyết định ở tầng mask, dự báo được trước clean.
- Chapter (418 bubble đo được viền): hỏng 34; 33/34 có mask∩viền >0; pred bắt 33/34, báo động giả 16, bất ngờ 1. Chuỗi đầy đủ (frame→viền ≤8px + mask∩viền >0 + hỏng): 20 bubble; frame xa >8px vẫn hỏng: 13 (mask tự bò tới viền); mask∩viền =0 mà hỏng: 1.
- Phân bố survival khi hỏng: P0 16/37 dưới 0.80 (hỏng thật), 9/37 trong [0.90, 0.95) (sát ngưỡng — mắt thấy viền còn nguyên ở ch124-001_20-b01, surv 0.89: LaMa vẽ lại viền nhạt hơn ngưỡng ink 110). Ngưỡng surv ≥0.90 thay 0.95: slice-clean P0 9.94% → 10.56% (không đổi kết luận).

### Lưới bất biến mô phỏng (net) trên P0

- Bắt (flag): 283 ca raw bẩn. Cứu về sạch: **32 (11.31%)** — lama_prior 18, ctd_mask 5, unclassified 5, frame_induced 4. Slice-clean +5.59pp CI [+2.48, +9.32].
- Không cứu được: lama_prior 154, lost 45, fp 36 — lưới không sửa được lost/FP (không có frame/mask để sửa) và phần lớn dư ghost SFX/glow sau 1 vòng mở mask.
- **Net gây hại ghost ở flat_dialogue**: Δghost(net−raw) = **+20.86** CI [+12.23, +29.76] (n=52); 36/40 ca net-hại-ghost là flat. Mắt xác nhận cơ chế (ch124-001_06-b02, ch124-001_20-b01): raw đã sạch, mask mở rộng mù → LaMa **tái sinh nét chữ** ("SPLAK" đọc được). Net không biến ca sạch thành bẩn ở P0 (0 ca) vì các ca bị hại vốn đã bẩn viền, nhưng ghost tăng thật.
- Kết luận thiết kế: lưới đúng phải là **kiểm chứng rồi mới sửa** — chỉ mở mask vào vùng còn dư ink sau clean thô (residual-gated), cắt viền luôn khi đo được viền. Mở mask mù như bản mô phỏng này hại flat và vẫn thiếu ở glow/SFX.

## Chapter thật — paired thô vs app vs net (510 bubble, 151 lát paired)

Bubble preserve (app cố ý không clean: credits/watermark) = 143/510 (MLR 117, Star 21, Aoashi 5, Moonlight 0) — loại khỏi so sánh app cho công bằng; số thô gồm cả preserve nằm trong `aggregate.json`.

Loại preserve (367 bubble, 112 lát):

| Arm | Bubble-clean | Slice-clean |
|---|---|---|
| Thô | 58.04% | 48.21% |
| App hiện tại (rescue) | 64.58% | 52.68% |
| Thô + net | 70.57% | 52.68% |

- Rescue gánh slice: **+4.46pp** CI [−0.89, +9.82]. Net gánh slice: **+4.46pp** CI [+0.89, +8.04].
- Δghost(app − raw) = +2.72 CI [−0.17, +5.69] (app tốt hơn 54 bubble, tệ hơn 62, hòa 251) → rescue hiện tại **không** thắng thô ở ghost trên bubble nó clean.
- Δsurv(app − raw) = −0.0150 CI [−0.0312, −0.0003] → viền app tệ hơn thô một chút (mask tay phủ cả bubble — đúng nguyên nhân đội chẩn đoán đã kết luận 2026-12-16). Hỏng viền: app 46 vs thô 34 (418 bubble đo được viền).
- Net chapter: flag 282 bubble bẩn, cứu 59; biến sạch→bẩn 3 bubble; hại ghost >5 ở 24 bubble.
- Lost box thô: 47/510 (MLR 25/157 nặng nhất). FP frame thô: 35 (sau guard letters; bản đo đầu 326 là đếm trùng frame tách của cùng chữ).
- Showcase không paired app (data processed đã mất): villainous-ch slice-clean thô 81.82% (55 lát), kunon-ch 76.19% (21 trang) — chỉ đo ghost trên union mask, không so app được.

Theo chapter (loại preserve, slice-clean thô/app/net): Star 69.64/76.79/75.00 (56 lát); MLR 55.00/60.00/55.00 (20 lát); Moonlight 11.76/11.76/17.65 (17 lát, 124 bubble — lát dày, 1 bubble hỏng giết cả lát); Aoashi 10.53/10.53/15.79 (19 lát).

Đối chiếu mắt (scan đội bubble-border-fix 2026-12-16, trang render cuối gồm cả lỗi render/dịch ngoài phạm vi trio): Star eye-clean 70.3%, MLR 78.9%, Aoashi 57.9%, Moonlight 11.8%. Số metric ở đây chặt hơn mắt (ghost ≤5, surv ≥0.95, sector ≥0.8 trên tầng clean): Moonlight khớp mắt (11.76% cả hai), Aoashi metric thấp hơn mắt rõ (10.53% vs 57.9%) — một phần do ngưỡng ghost/viền chặt, một phần render che được dư mờ. Độ nhạy ghost ≤9/≤15: chapter slice-clean thô 27.81% → 31.13% → 33.11% (paired gồm preserve); thứ hạng arm không đổi.

## Trả lời 3 câu hỏi của lệnh đo

1. **Tỉ lệ lát sạch thô end-to-end**: P0 **9.94%** (16/161); chapter thật paired **27.81%** (gồm preserve) / 48.21% (loại preserve, 112 lát). Bubble-clean thô 44.71% (510 bubble).
2. **Điểm gãy tương tác lớn nhất**: coverage của mask CTD trên thân chữ không-phẳng — glow halo 7.8% được phủ, SFX thân chữ nằm ngoài mask (ghost om vẫn 65.86 vì mask oracle bạc cũng hụt thân chữ). Δghost do mask = +10.64 CI [8.11, 13.21], do frame = +4.24 CI [1.77, 6.76]. Chuỗi viền là điểm gãy tương tác thuần túy nhất: hỏng viền 100% qua mask∩viền và dự báo được 100% ở P0 trước clean.
3. **Rescue gánh bao nhiêu / lưới bắt bao nhiêu**: rescue hiện tại +4.46pp slice-clean (CI chứa 0 — không chứng minh được >0 trên 112 lát); lưới mô phỏng +4.46pp (CI [+0.89, +8.04]) và cứu 32/283 ca P0 bị bắt, 59/282 bubble chapter. Lưới hiện tại còn hại flat (+20.86 ghost) — bản lưới đúng (residual-gated + cắt viền) chưa được đo, đây là việc thiết kế tiếp theo.

## Giới hạn + OPEN

- **Manga routing**: Aoashi/Moonlight đo bằng Kiuyha manhwa nextleg theo danh sách model của lệnh đo; production manga route `kiuyha-manga-yolo26s`. Số manga gồm cả khác biệt routing — không tách được trong run này.
- **Oracle SFX yếu**: core bạc (prob/ink) hụt thân chữ SFX → taxonomy lama_prior cho SFX là cận trên của lỗi LaMa, cận dưới của lỗi coverage. Cần oracle thân chữ SFX để tách dứt điểm (OPEN).
- **Villainous P0** không có core GT (12-14 ca unclassified); villainous-ch/kunon-ch không paired app (data processed mất — OPEN từ trước, cần rerun + quyết định của user).
- **Ngưỡng ghost ≤5 / surv ≥0.95 chặt hơn mắt**: đã báo độ nhạy ≤9/≤15 và surv 0.90; thứ hạng arm và các Δ paired không đổi dấu.
- **Rim đo được**: P0 43/78 flat + 3/22 screentone (flood-interior); caption không viền kín không đo được viền — chapter mang phần đo viền chính (418/510).
- **Net chưa tối ưu**: 1 vòng mở mask mù. Thiết kế lưới residual-gated + vòng kiểm chứng lặp là việc của đội safety-net, số ở đây là baseline của lưới mù.
- Gate đỏ có từ trước, ngoài phạm vi: Release gate fail trên commit lama-d6 trước các push raw-trio (run `49715015571`); `ctd-aft-precision-train` fail 0s không log. Push raw-trio chỉ chạm `tools/` + workflow (không app/**, không kích ai-cost).

## File số liệu

- `aggregate.json` — tổng hợp chính (P0/chapter, taxonomy, Δ paired + CI)
- `analysis2.json` — độ nhạy ngưỡng, phân rã ghost theo stratum, pred-vs-actual viền, helped/hurt app-vs-raw
- `per_case.csv` (367 ca), `per_bubble.csv` (510 bubble), `per_slice.csv` (404 lát) — paired theo ca/bubble/lát
- `paired_p0.csv`, `paired_chapters.csv` — bảng paired rút gọn
- `preserve_flags.json` — cờ bubble preserve theo (chapter, slice, box_id)
- `eye/` — sheet mắt quyết định: wudang-001_05-b00 (glow halo), wudang-001_67-b01 (SFX thân chữ ngoài mask), ch124-001_06-b02 + ch124-001_20-b01 (net tái sinh chữ trên flat), mlr-page_002 (SFX chapter: raw sót bóng trắng, net sạch)
- Rig: `rig/raw_trio_rig.py` (+ bản trên main `tools/raw-trio/`), `rig/aggregate.py`, `rig/analyze2.py`, `rig/prep_data.py`. Artifact run `49722252987` trong `full2/`.
