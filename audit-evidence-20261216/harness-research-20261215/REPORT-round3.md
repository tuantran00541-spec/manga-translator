# Harness vòng 3 — H4 ghost-hunt shadow + CTD scorer fit

**Ngày:** 2026-12-15 · **Order:** user 12:41 +07 — chạy H4 ghost-hunt shadow + fit scorer CTD từ components.csv.
**Runs:** H4 full `49474741294` success 3/3 (rig `tools/harness-exp3/ghost_hunt_rig.py`, main `b77e26e0e`); Scorer full `49476969052` success 4/4 (rig `tools/harness-exp3/ctd_scorer_verifier_rig.py`, smoke `49475731063` lộ KeyError baseline → fix 1 commit `9e572d0d0` → smoke `49476372369` 4/4 → full). Artifact vòng 2 (`49462907178`) đã tải về `round3-artifacts/` trước khi hết retention.
**Nguyên tắc cố vấn (session 5):** harness = máy đo + máy đào hard-case; ship chỉ khi paired chapter-usability chứng minh được; mỗi scaffold có đường ablation xoá.

## TL;DR

1. **H4 — tín hiệu ghost-hunt CÓ THẬT và qua cổng precision/escalation, nhưng leo thang bằng LaMa winner làm tệ hơn → không ship escalation.** Định nghĩa cố vấn (Kiuyha∧CTD trên ảnh clean): Wudang precision GT 1.00 / eye-audit 17/19, escalation 7.9%; ch124 eye-audit 4/5 là ghost thật (kể cả 1 ca glow GT mù). Re-clean box A bằng LaMa winner: ghost +0.45 slice-level, per-box +10.36, helped 4/hurt 14 — gốc ghost là **mask hụt**, không phải inpaint yếu. Recall chỉ 16% (trần ở CTD prob mù với residue mờ). Wall full re-run +1.197% — chỉ khả thi dạng shadow hẹp. **Giữ ghost-hunt làm máy đào hard-case; đường leo thang đúng là re-mask + Hayai re-clean (chưa đo).**
2. **Scorer — scorer học được thắng prior ở mức component nhưng acceptance vẫn là nút thắt → chưa ship.** LOCO: GBM AUC 0.83, P@0.5=0.43 vs prior P@0.45=0.155. Paired run thật (604 box): GBM accept 12/604 (prior 1, vòng 2 là 2), nhưng residue chỉ −0.11% (v1: −4.15%), ghost 61 = baseline. Component precision pooled vẫn 0.04–0.20 vì acceptance đo precision **so với textlike_mask của chính prior** — scorer học được không sửa được định nghĩa acceptance tự tham chiếu. **Verdict: chưa ship; thiếu nhãn GT thật + acceptance định nghĩa lại theo GT/eye-audit.**

## H4 — Ghost-hunt shadow (Wudang 102 slice + ch124 46 slice)

Định nghĩa cố vấn: candidate = detection sau clean overlap box gốc (IoU>0.3 hoặc tâm trong box nới 12px) VÀ ≥1 CTD residual component text-like. GT ghost thật = ghost_pct/box ≥10 hoặc ghost_v3 risk (proxy vòng 1–2, nhiễu hai chiều — eye-audit là số đáng tin hơn).

| Chapter | Định nghĩa | Cand | Precision (GT) | Precision (mắt) | Recall | Escalation |
|---|---|---|---|---|---|---|
| Wudang (242 box, 119 GT) | **cố vấn Kiuyha∧CTD** | 19 | **1.000** | 17/19 | 0.160 | **7.9%** |
| | CTD-only | 59 | 0.797 | 1/9 | 0.395 | 19.4% |
| ch124 (128 box, 61 GT) | **cố vấn** | 6 | 0.667 | 4/5 audited | 0.066 | **3.1%** |
| | CTD-only | 92 | 0.576 | — | 0.869 | 41.4% |

Eye-audit 32 candidate: advisor def **0.91 pooled (21/23)**; CTD-only 0.11 (FP chủ đạo là viền bubble/mép panel). Advisor-A gần như toàn SFX khổng lồ mask hụt glyph hoặc chữ smeared còn đọc được. Ca giá trị nhất: glow SFX ch124 001_47 còn nguyên mà GT metric mù (ghost 1.95%) — ghost-hunt bắt được ca metric bỏ sót.

**Paired gain khi leo thang (re-clean A bằng LaMa winner): FAIL.** Wudang ghost 22.99→23.44 (+0.45), per-box trên tập A +10.36, helped 4/hurt 14; ch124 +5.37, helped 0/hurt 4. Mọi tập leo thang đều tệ hơn khi đổi engine — khớp vòng 2 (LaMa winner yếu hơn Hayai trên box ghost). Gốc: mask không phủ glyph → cùng mask đổi engine không sửa được.

**Recall/wall:** 72/119 GT-ghost Wudang bị sót, 71/72 không có nổi 1 residual component (CTD prob không cháy trên residue mờ). Hunt wall 1.196s vs Hayai clean 100s (+1.197%, full S0 detect) — dạng full không khả thi; shadow trên slice rủi ro cao + detector nhẹ (crop quanh box gốc) chưa đo.

**Verdict H4 theo cổng cố vấn:** precision ≥0.7 PASS · escalation <10% PASS · paired gain FAIL · wall FAIL dạng full. **Không ship escalation.** Ghost-hunt giữ làm máy đào hard-case (25 advisor-A = data trực tiếp cho CTD mask-coverage + Hayai SFX). Ablation xoá: khi retrain trên hard-case này làm advisor-A rate <2% và ghost paired không đổi khi tắt hunt.

## Scorer — fit từ components.csv vòng 2 (7.420 component, 4 chapter)

**Nhãn (khai báo rõ):** components.csv không có GT; `textlike` = prior score ≥0.45. Nhãn supervised = distill-v1: box POS nếu gain residue ≥30px ∧ không ghost-induced (234 box); component dương theo ink-mass tới cap 2×gain+200px (variant C: 208 pos / 2.021 neg). Sanity: prior precision trên nhãn C = 0.155, khớp dải thật 0.05–0.24 vòng 2. Rò rỉ nhẹ area/ink_frac đã khai báo trong RESULT scorer.

**LOCO (fit 3 chapter → đo chapter còn lại):** prior AUC 0.726, P@0.45=0.155 · logreg AUC 0.831, P@0.5=0.277 · GBM AUC 0.828, P@0.5=0.434. Scorer học được thắng prior rõ ở mức component.

**Paired run thật `49476969052` (604 box, weights LOCO theo chapter, acceptance giữ nguyên vòng 2):**

| Arm | residue Δ | ghost | fire | accepted | ghost fixed/induced |
|---|---|---|---|---|---|
| baseline A1 | — | 61 | 0% | — | — |
| verifier_v1 | −4.15% | 56 | 76.7% | — | 12/7 |
| prior_tau25 (v2) | −0.01% | 62 | 25.2% | 1 | 0/1 |
| lr_tau25 | −0.04% | 61 | 25.2% | 6 | 1/1 |
| **gbm_tau25** | −0.11% | 61 | 23.5% | **12** | 1/1 |
| gbm_tau20 | −0.11% | 61 | 19.5% | 11 | 1/1 |

GBM accept 12/604 (×12 prior) nhưng residue chỉ −0.11% so với −4.15% của v1 — gain usability gần như 0. Component precision pooled vẫn 0.04–0.20 theo chapter.

**Gốc nút thắt (mới, vòng 3 làm rõ):** acceptance vòng 2 đo component precision **so với textlike_mask suy từ chính prior score** và đòi ≥0.60. Retry cộng component đúng-text-thật nhưng không trùng textlike của prior vẫn bị reject. Scorer học được cải thiện ranking component (LOCO chứng minh) nhưng không thể thắng một cổng acceptance tự tham chiếu. Offline fire-gate sim (cận trên) từng hứa −3.3%/ghost 56 — run thật cho thấy acceptance ăn hết gain đó.

**Verdict scorer: CHƯA SHIP.** Thiếu hai thứ: (1) nhãn GT thật cho component (eye-audit hoặc GT mask — rig nay đã export `v1_overlap_frac` per component để fit lại bằng nhãn distill chính xác thay variant C); (2) acceptance định nghĩa lại theo GT/eye-audit thay vì textlike của prior. Trần teacher v1 (−4.15%/ghost 56) cũng là trần của đường distill này; 26 box ghost thật v1 không cứu được cần GT/eye-audit riêng.

## Verdict giữ/xoá vòng 3

| Cơ chế | Verdict | Bằng chứng |
|---|---|---|
| Ghost-hunt escalation (LaMa re-clean) | **KHÔNG SHIP** | Precision/escalation PASS nhưng paired gain FAIL (+0.45 ghost) |
| Ghost-hunt shadow/miner | **GIỮ** | Eye precision 0.91; bắt cả ca GT mù (glow 001_47) |
| CTD verifier scorer học được | **CHƯA SHIP** | Accept 12/604 nhưng residue −0.11%; acceptance tự tham chiếu là nút thắt |
| CTD verifier v1 (ink) | Giữ làm teacher/miner | −4.15%/ghost 56 nhưng fire 77% — không ship production |
| Re-mask + Hayai re-clean (leo thang H4) | **Chưa đo — vòng sau** | Gốc ghost là mask hụt; đây là arm quyết định còn thiếu |

## Obstacles / OPEN

- **Arm re-mask + Hayai re-clean chưa đo** — arm quyết định ship/không-ship của H4 còn thiếu. Rig cần: nới mask theo residual component của candidate A → Hayai clean lại → paired ghost/fringe.
- **Hunt wall:** bản detector nhẹ (single-pass crop quanh box gốc) chưa đo; full S0 +1.197% không khả thi. CTD-prob-only rẻ nhưng eye precision 0.11 — cần lọc component dính viền bubble trước.
- **Scorer:** fit lại bằng `v1_overlap_frac` (đã export trong run full) + acceptance theo GT/eye-audit; eye-audit nhãn cho mẫu component để phá vòng tròn textlike.
- **ch124 slice-level metrics vacuous** trong rig H4 (comp mask thang 0/1 không ×255) — per-box paired vẫn hợp lệ; fix nếu chạy lại.
- **Showcase chapter (Villainous ch6/Kunon ch31) chưa chạy H4** — không tạo release mới để đóng gói; ch124 đóng vai chapter 2. Muốn số trên showcase thật: đóng gói vào release sẵn có + thêm matrix cell.
- GT proxy nhiễu hai chiều (overcall panel tối, undercall glow) — precision GT là ước lượng; eye-audit mới phủ 32/151 candidate.
- GitHub API rate-limit (403) chặn `gh run watch` giữa chừng — run vẫn hoàn tất; đã verify bằng lần đọc thưa sau khi limit reset. Không deploy production, không ai-cost; mọi push chỉ kích Release gate.

## Hard cases ở đâu

- H4: `round3-results/h4/{wudang,ch124}/h4-*/hard_cases.json` (candidate + 72+8 missed-GT), `eye_audit.csv` (32 nhãn mắt), eye JPG 59+80. Ca đáng giá: glow 001_47 ch124, SFX mask-hụt 001_11/001_40/001_82 Wudang.
- Scorer: `round3-results/scorer/{RESULT.md,scorer_weights.json,fit_scorer.py,train_final.py,loco_results.json}` + `run-full/` (summary/per_box/components có `v1_overlap_frac`/eye 4 chapter).
- Rig trên main: `tools/harness-exp3/{ghost_hunt_rig.py,ctd_scorer_verifier_rig.py,scorer_weights.json}` + workflows `harness-exp3.yml`, `harness-exp3-scorer.yml`.
