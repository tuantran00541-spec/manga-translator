# Harness vòng 4 — H4 crop-ROI + re-mask + Hayai re-clean

**Ngày:** 2026-12-15 · **Order:** user 14:31 +07 — thí nghiệm duy nhất đáng làm: H4 crop-ROI nhẹ (có lọc viền bubble) → re-mask theo residual → Hayai re-clean, chạy kèm chapter ngoài Wudang (Villainous ch6) để chốt điều kiện đưa Hayai ft2 vào MANHWA_PROFILE. Bổ sung 14:36 +07: H4 + S0 disagreement + seed0 split là mỏ hard-case chính thức — vòng 4 xuất hard case theo cùng định dạng mỏ.
**Runs:** rig commit `ad8e4e3c5` + mỏ schema `4c17954fb` (git-trees API, batch); smoke `49489384811` 4/4, smoke 2 `49490592897` 4/4; **full `49491250151` success 4/4** (wudang, ch124, villainous-skip, merge); **cell Villainous re-dispatch `49500534017` success** (asset `data-train-v1/harness-exp4-villainous.zip`, md5 `d9e320fe…`). Pre-flight: push chỉ kích Release gate.
**Nguyên tắc:** harness = máy đo + máy đào hard-case; ship chỉ khi mọi cổng đăng ký trước đều PASS; verdict adoption là đề xuất, user quyết.

## TL;DR

1. **Cơ chế leo thang ĐÃ ĐƯỢC CHỨNG MINH trên Wudang:** A2 (re-mask + Hayai re-clean) paired Δghost **−30,30** [CI95 −39,61…−21,55], helped 27/hurt 5; A1 (re-clean mask cũ) Δ +0,25 ≈ 0 → **mask mới là thành phần hoạt tính**, đúng chẩn đoán vòng 3 (gốc ghost là mask hụt glyph). A3 (LaMa mask cũ) +3,08 lặp lại FAIL vòng 3.
2. **Chưa ship — chi phí hunt là nút thắt:** wall overhead +292% (Wudang) / +95% (ch124) so với cổng ≤25% FAIL; escalation Wudang 13,2% FAIL cổng <10%; precision eye ch124 0,42 (strict) FAIL. Precision eye Wudang 0,72 strict / 0,88 lenient PASS.
3. **ch124 yếu hơn:** A2 thắng A0 (CI [−12,56…−0,41]) nhưng **không thắng A1** (CI [−7,55…+0,98]) — trên ch124 chưa tách được đóng góp của re-mask khỏi re-clean.
4. **Lọc viền bubble gần như trơ:** loại 1/207 comp (Wudang), 6/438 (ch124). Việc cắt FP do giới hạn "ngoài grown mask" + Kiuyha confirm đảm nhiệm. Eye-audit cho thấy FP còn lại chủ yếu là art speed-lines + credit/edge marks — không khớp 4 rule hiện tại.
5. **MANHWA_PROFILE:** LaMa winner thua Hayai ft2 trên cả hai chapter ngoài Wudang — ch124 (Δghost +1,58, Δfringe +9,66, thắng 74 vs 26 box, nhanh 3,48×) và **Villainous ch6 (Δghost +3,83, Δfringe +15,49, thắng 74 vs 14 box, nhanh 5,21×; slice ghost 10,84 vs 12,33, fringe 37,5 vs 54,38)**. Trên Villainous, Hayai clean gần như không để ghost (hunt chỉ flag 2/171 box, cả hai là edge mark theo eye-audit; A2 vẫn giúp fringe −36,91) — GT proxy báo 35 gt_ghost là overcall trên trang credit (eye-check: A0 đã clean), không phải ghost thật.

## Thí nghiệm

- **Hunt crop-ROI:** mỗi box gốc → crop ảnh clean quanh box → CTD prob 1 lượt trên crop → residual components ngoài grown mask → lọc viền bubble (4 rule hình học) → Kiuyha 1 lượt trên crop xác nhận. Không S0 đa lượt.
- **Arms trên box flagged:** A0 không can thiệp · A1 Hayai re-clean mask cũ · **A2 Hayai re-clean mask mới (mask cũ ∪ residual components)** · A3 LaMa winner re-clean mask cũ.
- **Cổng ship đăng ký trước:** precision eye ≥0,7 · escalation <10% · wall overhead ≤25% clean stage · A2 thắng A0 và A1 (bootstrap CI95 không chứa 0) · hurt ≤ helped · fringe Δ ≤ +0,5.
- **Chapters:** Wudang (102 slice, 242 box), ch124 (46 slice, 128 box), Villainous ch6 (55 slice, 171 box; dữ liệu tái tạo đúng đường production vì processed gốc đã bị xoá vì quota đĩa — detect trần bắt được box slice 43 và clean sạch, nên lost cluster production không tái hiện thành box sót; xem OPEN 4).

## Kết quả paired

**Wudang** (flagged 32):

| Arm | ghost | fringe | resid | residue_px | Δghost/box | helped/hurt |
|---|---|---|---|---|---|---|
| A0 | 24,52 | 53,29 | 0,305 | 1.318.187 | — | — |
| A1 Hayai mask cũ | 24,53 | 53,31 | 0,305 | 1.318.446 | +0,25 | 1/2 |
| **A2 Hayai mask mới** | **22,65** | **49,95** | **0,287** | **1.217.818** | **−30,30** | **27/5** |
| A3 LaMa mask cũ | 24,56 | 53,99 | 0,303 | 1.320.143 | +3,08 | 9/15 |

Bootstrap: A2−A0 −30,30 [−39,61…−21,55] · A2−A1 −30,54 [−39,69…−21,98] · A1−A0 +0,25 [−0,08…+0,81].

**ch124** (flagged 12): A0 ghost 38,86 → A2 39,00 slice-level (flat); paired Δghost −6,10; A2−A0 CI [−12,56…−0,41] PASS; A2−A1 CI [−7,55…+0,98] FAIL; helped 7/hurt 5.

**Villainous ch6** (flagged 2/171, escalation 1,17%):

| Arm | ghost | fringe | resid | residue_px | Δghost/box | helped/hurt |
|---|---|---|---|---|---|---|
| A0 | 10,84 | 37,50 | 0,133 | 282.874 | — | — |
| A1 Hayai mask cũ | 10,84 | 37,50 | 0,133 | 282.874 | 0,00 | 0/0 |
| **A2 Hayai mask mới** | **10,82** | **37,12** | 0,133 | **282.452** | **−1,67** | **2/0** |
| A3 LaMa mask cũ | 10,85 | 37,70 | 0,133 | 283.138 | +1,01 | 0/1 |
| LAMA_FULL | 12,33 | 54,38 | 0,138 | 321.746 | — | — |

n=2 nên CI chỉ mang tính hình thức ([−2,63…−0,71]); ý nghĩa thật: chapter này Hayai clean đã gần sạch (ghost slice 10,84 so với Wudang 24,52), hunt gần như không còn việc — 2 flag đều là edge mark theo eye-audit, A2 giúp ở fringe (−36,91/box). GT proxy báo precision/recall 0,0 với 35 gt_ghost: eye-check 8 mẫu missed cho thấy đó là box trang credit mà A0 đã clean (proxy overcall vì ghost_pct đo trên ink gốc), không phải ghost sót thật. Slice 43: box bong bóng được detect và clean sạch trong bản tái tạo (CTD prob trong residue rect ≈ 0) — ca lost-cluster production không tái hiện ở tầng detect/clean.

## Hunt: precision / recall / wall

| Định nghĩa | Wudang P/R (GT) | ch124 P/R (GT) |
|---|---|---|
| CTD-raw ngoài mask | 0,830 / 0,328 (47) | 0,505 / 0,862 (99) |
| CTD-filt (lọc viền) | 0,830 / 0,328 | 0,510 / 0,845 |
| **Hunt chính (Kiuyha∧filt)** | **0,875 / 0,235** (32) | **0,583 / 0,121** (12) |

- Recall Wudang 0,16 (vòng 3) → **0,235**; trần vẫn ở CTD prob mù với residue mờ (142 missed-GT vào mỏ).
- **Eye-audit coordinator (44/44 candidate, ảnh 4-panel ORIG|A0|A2|HUNT):** nhãn A = remnant chữ rõ, B = smear/vệt glyph mờ, C = art/edge/không remnant.
  - Wudang: A23 B5 C4 → precision strict **0,719**, lenient (A+B) **0,875**.
  - ch124: A5 B2 C5 → strict **0,417**, lenient **0,583**.
  - Pooled: strict 0,636, lenient 0,795.
  - FP (C) điển hình: art speed-lines (wudang 001_53 b2/b4, 001_39 b4), credit/edge marks (ch124 001_81 b6/b7, 001_52 b1) — lọc viền hiện tại không bắt được các dạng này.
- **Wall:** hunt 183,4s vs Hayai clean 67,9s Wudang (+270%; hunt+A2 +292%); ch124 +95%. Chẩn đoán: `detect_slice` chạy Kiuyha trên **mọi** box (242) trong khi chỉ 47 box có raw comp. Đường cắt rõ nhất cho vòng sau: gate Kiuyha sau CTD-comp + scope hunt theo slice rủi ro cao (đề xuất cố vấn vòng 3). Vòng này giữ nguyên phép đo đã đăng ký, không sửa giữa chừng.
- **Mask growth:** Wudang mean 6.193px/box, ratio 4,32×, 7 box swelling >3× (SFX mask gốc quá nhỏ); ch124 mean 2.612px, ratio 0,14×.

## Cổng ship

| Cổng | Wudang | ch124 | Villainous |
|---|---|---|---|
| Precision eye ≥0,7 | **PASS** 0,719 strict | **FAIL** 0,417 strict | **FAIL** 0/2 (edge marks; n=2) |
| Escalation <10% | **FAIL** 13,2% | PASS 9,4% | PASS 1,17% |
| Wall ≤25% | **FAIL** +292% | **FAIL** +95% | **FAIL** +156% |
| A2 > A0 và A1 (CI) | PASS/PASS | PASS/**FAIL** | PASS/PASS (n=2, hình thức) |
| hurt ≤ helped | PASS 5≤27 | PASS 5≤7 | PASS 0≤2 |
| Fringe Δ ≤+0,5 | PASS | PASS | PASS |

**Verdict ship: KHÔNG SHIP dạng hiện tại.** Cơ chế A2 đã chứng minh (Wudang); ba cổng chặn là wall, escalation Wudang, precision ch124 — cả ba thuộc phía hunt (chi phí + chọn lọc), không thuộc phía re-mask/re-clean.

## MANHWA_PROFILE — điều kiện Hayai ft2

Bằng chứng ngoài Wudang (paired cùng boxes/masks): ch124 — Hayai thắng 74 vs 26 box, nhanh 3,48×; Villainous ch6 — Hayai thắng 74 vs 14 box, Δghost LaMa−Hayai +3,83, Δfringe +15,49, nhanh 5,21× (146,6s vs 763,6s), residue thấp hơn (282.874 vs 321.746px). Cộng vòng 2 (Wudang: Hayai thắng winner cả hai metric, nhanh 3,8×) và chapter test manga (Hayai smudge trên SFX screentone → không phải lane manga).

**Verdict đề xuất (user quyết): Hayai ft2 ĐỦ ĐIỀU KIỆN làm lane clean mặc định của MANHWA_PROFILE.** Điều kiện kèm: (1) đường leo thang cho box ghost của Hayai là re-mask + Hayai re-clean (A2) — đổi engine sang LaMa (A3) đã FAIL cả hai vòng; (2) hunt chỉ bật thường trực sau khi cắt wall (gate Kiuyha sau CTD-comp + scope slice rủi ro cao) và cải thiện precision trên chapter kiểu ch124 (lọc FP art speed-lines/credit marks); trong lúc chờ, Hayai mặc định không leo thang vẫn thắng LaMa winner trên cả ba chapter đã đo (Wudang, ch124, Villainous).

## Mỏ hard-case (chính thức, quyết định user 14:36)

- [hard_cases_mine_round4.json](sandbox://workspace/harness-research-20261215/round4-results/hard_cases_mine_round4.json) — 223 case: 46 candidates (remask_helped 36, remask_hurt 10) + 177 missed_gt (Wudang 142, Villainous 35). Schema vòng 3 nguyên vẹn + `case_type`, `gt_overlap_frac/iou`, ghost/fringe A0–A3, `mask_growth_px`, `bubble_edge_filtered` + reasons.
- [eye_audit_round4.csv](sandbox://workspace/harness-research-20261215/round4-results/eye_audit_round4.csv) — 223 dòng; 46 candidate đã có nhãn mắt A/B/C + note của coordinator (Wudang A23/B5/C4 · ch124 A5/B2/C5 · Villainous C2); missed_gt để trống cho leg train/eye-audit sau (8 mẫu Villainous đã mắt-kiểm: GT proxy overcall trên trang credit).
- Eye JPG 4-panel (ORIG|A0|A2|HUNT): `round4-results/harness4-{wudang,ch124,villainous}/r4-{chapter}/eye/`; contact sheets audit: `round4-results/audit_sheets/` + `harness4-villainous/r4-villainous/audit_villainous.jpg`.
- Per-cell đầy đủ: `round4-results/harness4-wudang/r4-wudang/`, `round4-results/harness4-ch124/r4-ch124/`, `round4-results/harness4-villainous/r4-villainous/` (summary/per_box/per_slice/components/candidates/hard_cases/eye_audit); [HARNESS4_SUMMARY.md](sandbox://workspace/harness-research-20261215/round4-results/HARNESS4_SUMMARY.md). Artifact GitHub `harness4-*` retention 14 ngày, `harness4-summary` 30 ngày.
- Mỏ các vòng trước (cùng hệ): H4 vòng 3 `round3-results/h4/` · S0 disagreement vòng 2 `round2-results/` (1.131 cluster) · seed0 split vòng 2/3 (2 true-missed / 5 low-contrast / 11 false-box).

## Obstacles / OPEN

1. **Wall là cổng chặn cấu trúc duy nhất của phía hunt** — vòng sau đo biến thể gated (Kiuyha chỉ khi có raw comp) + scope slice rủi ro cao; cơ chế A2 không cần đo lại. Escalation trong scope phải đo lại sau khi cắt wall.
2. **Lọc viền bubble cần định nghĩa lại hoặc bỏ** — dạng hiện tại loại <1,5% comp; FP thật theo eye-audit là art speed-lines + credit/edge marks. `components.csv` đã export đủ feature để fit lại rule từ nhãn eye vòng 4.
3. **ch124 A2 chưa tách khỏi A1** và Villainous chỉ có n=2 flagged — đóng góp re-mask ngoài Wudang cần chapter có nhiều ghost hơn hoặc gộp n qua nhiều chapter để chốt.
4. **Slice 43 không tái hiện ở tầng detect/clean** — bản tái tạo bắt được box và clean sạch; lost cluster production nhiều khả năng rớt ở downstream (seam dedup/deferred). Muốn tái hiện đúng ca "box bị sót" cần biến thể package bỏ box đó; đồng thời đây là manh mối mới cho bug downstream, ngoài phạm vi harness.
5. GT proxy nhiễu hai chiều (Villainous: 35 gt_ghost chủ yếu là overcall trang credit theo eye-check); precision GT là ước lượng, eye-audit là số quyết định (đã phủ 46/46 candidate vòng 4; 177 missed_gt chưa eye-audit toàn bộ).
6. Dữ liệu Villainous là bản tái tạo (processed gốc bị xoá vì quota đĩa; zip chính thức tại release `data-train-v1/harness-exp4-villainous.zip`, script `~/workspace/harness-exp4-data/regen2.py`).
7. Không deploy app, không ai-cost; mọi push chỉ kích Release gate.
