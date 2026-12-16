# P0 — Khóa eval series-holdout + Oracle-mask diagnosis: HOÀN TẤT

**Lệnh:** user 2026-12-15 17:40 +07 (cố vấn 1214 phiên 7, Gemini 0,929) · **Run quyết định:** `49539412060` success @ main `055cd28a`

## Verdict một dòng

**Ghost-glow của LaMa là bệnh COVERAGE (dominant) — sửa CTD/D6 (mask coverage + precision), KHÔNG đụng kiến trúc LaMa.** Residual-in-mask loss / glow channel không có căn cứ làm leg chính. Bộ eval series-holdout đã khóa (367 ca, glow 40) làm thước đo bắt buộc cho mọi leg sau.

## Việc 2 — Oracle-mask diagnosis (full run, 62 ca: glow 40 + screentone 22, usable 61)

LaMa winner (md5 `f6066a53e…` ✓) chạy dưới 3 mask: (i) CTD hiện tại, (ii) dilated 8/16px, (iii) oracle = core ∪ halo đã eye-validate. Paired bootstrap 2000×.

| Tập | (iii)−(i) ghost | CI 95% | rel | Đọc |
|---|---|---|---|---|
| Wudang n=20 | **−8,90** | [−15,16, −3,43] | **−34,7%** | COVERAGE theo rule đăng ký trước; gv3(iii)=0,144 ≪ 0,6 |
| Wudang loại pass-weak n=17 | — | — | −32,0% | vẫn COVERAGE |
| ch124 n=18 (loại 5 ca M1-flood) | **−20,45** | [−31,49, −10,84] | — | helped 12/13; ghost_pct bão hòa/đảo ngược trên nền ch124 |
| Pooled n=39 | −10,06 | [−16,22, −3,86] | −15,5% | rig rule INCONCLUSIVE — artifact của per-series mâu thuẫn + ghost_pct đảo ngược, không phải bằng chứng PRIOR |
| Pooled pass-only n=29 | −8,24 | [−15,27, −0,65] | — | verdict không phụ thuộc nhóm pass-weak |

- **PRIOR không bắn ở series nào:** gv3(iii) pooled 0,459 ≤ 0,6 (median 0,184); in-mask residual frac(iii) = 0,30 < 50%. Dưới oracle mask, LaMa xóa glyph chứ không tái sinh ghost.
- **Oracle ≫ dilation:** (ii16)−(i) chỉ −3,31 (CI chứa 0), hurt 11/39 — hình dạng mask là đòn bẩy, giãn đều không thay được.
- **Residual arm (i):** in-mask 0,273 / vành 0–16px 0,189 / far 0,539 — "far" chủ yếu hình học (oracle vượt box tới ~48px trên ch124) + lệch texture nền.
- **CTD letter_mask bệnh cả hai phía trên ch124:** M3/M1 tới 4,55 (miss glyph nhạt) và 5/18 ca flood (M1 lớn gấp 2–3× oracle, quét smear art).
- **Gate cố vấn:** Wudang Δ gv3 0,144 ≤ +0,6 ✓ · screentone Δgv3 −0,148 trong ±0,3 ✓ (n=22, silver-oracle, directional) · slice-glow ≤ +9 trên thang ghost_pct: wudang(iii) 13,8 ✗ — smudge còn lại thật nhưng hạng hai (21,1→13,8 chỉ từ mask).
- **Eye-check 9 ca quyết định (full-res):** mọi ca "hurt" ch124 đều là oracle thắng bằng mắt (`001_36-b02`: CTD flood bôi đen cả box, oracle giữ speedline; `001_47-b00` gv3=6,0 là artifact mẫu số nền trắng). `wudang-001_16-b05` là ca coverage sách giáo khoa. Ca prior-flavored duy nhất: `wudang-001_15-b06` (fragment glyph khổng lồ bị box cắt).

**Hệ quả:** leg tiếp theo cho ghost-glow là CTD/D6 — mask phủ lõi + halo đúng hình dạng và không flood — không phải kiến trúc LaMa, không residual-in-mask loss làm leg chính. Smoke trước đó (run `49523306658`, n=5) cùng hướng: ghost 50,6 → 13,5 (dilated) → 30,1 (silver-oracle).

## Việc 1 — Eval series-holdout đã khóa

- **367 ca** (glow 40 · screentone 22 · flat_dialogue 78 · sfx_nonglow 135 · hard_negative 92); glow từ 4 series (wudang 20, ch124 18, chc 1, surv 1) — đạt ngưỡng n≥30 của cố vấn. 50 ca glow ứng viên → 40 đạt sau eye-validate oracle (pass 29, pass-weak 11, drop 10 có lý do).
- **Series holdout cấm train mọi leg sau:** `wudang`, `ch124`, `villainous`, `kunon`, `busybody`, `surv/chc/cha`, `mta/sm` (+ `synthetic-tone` control). Mọi leg train nộp manifest series giao holdout = ∅.
- **Metric đăng ký trước:** CTD glyph-core IoU/F1 + retention (mục tiêu ≥12/29); LaMa ghost Δ/fringe/screentone Δ; Kiuyha lost dialogue. Ngưỡng nhiễu: 3 seed, cải thiện >2σ, hồi quy <1σ; báo per-series + pooled kèm bootstrap CI, không chốt từ pooled khi per-series mâu thuẫn.
- File: `EVAL-SPEC.md` · `cases.json` (367 ca + 10 dropped kèm lý do) · mask tại `oracle/` · script tái lập `scripts/`.

## Obstacles / OPEN

1. **ghost_pct không dùng được trên nền kiểu ch124** (bão hòa + đảo ngược flood: mask flood quét smear được điểm thấp). Leg sau dẫn bằng gv3 + mắt, hoặc đăng ký lại verdict rule ở spec version mới. Không trích pooled INCONCLUSIVE mà không kèm per-series.
2. **Nhiễm legacy:** `surv/chc/cha` từng vào slice train Kiuyha r7 → không dùng kết luận Kiuyha; CTD/LaMa phải chứng minh manifest không chứa chúng. Glow dựa phần lớn vào wudang+ch124 (chapter-level holdout, đã khai báo).
3. **Không có Agnes clean plate** cho các slice → oracle là silver từ CTD prob + ink-evidence + halo (eye-validated), không phải GT alpha thật. D6 exact-alpha vẫn là đường cho GT thật.
4. Arm (i) khác định nghĩa theo series (wudang packaged comp vs ch124 live letter_mask) — đã ghi per-case; screentone arm (iii) silver-oracle, M1 dùng CTD manhwa trên manga — gate pass nhưng directional.
5. `raw-surv-002_9_glow_x2` lỗi letter_mask rỗng → glow usable 39/40, series surv không có ca dùng được. `wudang-001_16-b02` core dựng thất bại → chỉ dùng eval detection. Villainous slices chỉ có phía runner (không chặn oracle-mask vì villainous không có glow).
6. 7 ca glow dùng chung pixel oracle với ca kề cùng slice — sensitivity loại chúng không đổi kết luận (−6,70 CI [−12,73, −0,71]).

## Nguồn

- Full run `49539412060` · artifact: `full-run/p0-full/{SUMMARY.md,per_case.csv,eye/}` · phân tích: `full-run/{REPORT.md,analysis.json}` · rig `tools/p0-oracle-mask/` (commits `b68c78942`, `45e686a4c`) · cases asset `p0-oracle-cases-full-v1.zip` trên tag cũ `hayai-eval-v1` (không tag/release mới, không ai-cost, không deploy).
- Cố vấn: `~/workspace/inkling-small-advisor/session7-data-strategy.txt` (mục B) · kill-switch: `~/workspace/engram-transfer-20261215/ctd/KILLSWITCH-CHECK.md`.
