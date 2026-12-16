# P0 EVAL LOCK — series-holdout eval thật (khóa 2026-12-15)

Worker A, leg P0. Nguồn yêu cầu: cố vấn 1214 phiên 7, mục P0/A/B/C
(`~/workspace/inkling-small-advisor/session7-data-strategy.txt`).
Bộ ca: `cases.json` (cùng thư mục). Oracle/core mask: `oracle/`.
Ảnh overlay kiểm chứng mắt: `overlays/`. Script dựng lại: `scripts/`.

## 1. Nguyên tắc khóa

- **Chia theo series/artist, không theo trang.** Mọi series trong §2 là HOLDOUT:
  cấm dùng làm dữ liệu train cho mọi leg sau (CTD D6/D2/Engram, LaMa, Hayai,
  Kiuyha, kể cả canvas nền D6 và Agnes plate làm nền train).
- Bộ này là thước đo duy nhất để so arm. Không đổi ca/metric/ngưỡng sau khi
  đã xem kết quả của một arm (pre-registration). Thêm ca mới = phiên bản mới
  của spec, ghi rõ diff.
- Mọi số báo cáo: **per-series + pooled**, kèm bootstrap CI (§6). Không chốt
  verdict từ pooled đơn lẻ khi per-series mâu thuẫn (quy tắc KILLSWITCH-CHECK).

## 2. Series holdout (cấm train) vs được phép train

### HOLDOUT (eval-only)
| Series (mã trong cases.json) | Nguồn | Loại |
|---|---|---|
| `wudang` | Wudang ch1, 102 slice, hayai-eval-slices-v1 | manhwa màu |
| `ch124` | ch124, 46 slice, hayai-eval-slices-v1 | manhwa màu |
| `villainous` | I've Become the Villainous Empress of a Novel ch6 (showcase-20261214) | manhwa màu |
| `kunon` | Kunon ch31 (showcase-manga-20261214) | manga B/W screentone |
| `busybody` | Busybody ch29 (showcase-hayai-20261215) | manga B/W screentone |
| `surv`, `chc`, `cha` | crop thô ctd-eval-v1 `raw/` (newGT24) | manhwa/manga màu (crop) |
| `mta`, `sm` | crop hay_a_* trong ctd-eval-v1 `raw/` | manhwa (crop) |
| `synthetic-tone` | tone_*/control_* ctd-eval-v1 (orig54) | tổng hợp, chỉ làm control |

**Cảnh báo nhiễm legacy (OPEN-1):** series `surv/chc/cha` từng xuất hiện trong
slice train Kiuyha vòng r7 (`kiuyha-single-char-round7/work/r7-tmp/slices-*`).
Vì vậy ca `surv/chc/cha` **không** dùng để kết luận Kiuyha; chỉ dùng cho
CTD/LaMa sau khi leg đó chứng minh manifest train của nó không chứa các
series này. Tương tự, `wudang/ch124` là gói eval Hayai (app_gates) — leg
Hayai/CTD phải khai báo manifest train không giao với holdout trước khi đọc
kết quả (OPEN-2). Ca vi phạm bị loại khỏi pooled của model đó, không loại
khỏi bộ.

### Được phép train
Mọi series khác trong các mỏ train hiện có (kiuyha slices các mã còn lại,
data-train-v1, D6 canvas từ series ngoài holdout, Agnes plate từ series
ngoài holdout), với điều kiện leg train nộp manifest series và giao với
holdout = ∅.

## 3. Stratum (định nghĩa thao tác)

Gán nhãn bằng mắt trên contact sheet (pool/rest/vill/raw/kunon/busy), không
bằng ghost proxy. Một ca thuộc đúng một stratum chính; `subtype` ghi biến thể.

- **glow**: glyph có quầng sáng mềm (outer-glow/blur luminous) quanh lõi chữ:
  lõi sáng + halo, lõi tối + halo sáng, hoặc chữ nhạt tương phản thấp trên
  nền sáng (pale-on-white). Outline cứng (viền trắng/sắc nét, không blur)
  KHÔNG tính glow.
- **sfx_nonglow**: SFX/lettering ngoài bubble, cạnh cứng (outline, gradient,
  texture), không halo mềm.
- **flat_dialogue**: chữ trong bubble/caption trên nền phẳng (trắng/đơn sắc).
- **screentone**: chữ trên nền screentone/pattern chấm hoặc nền xám có cấu
  trúc tone (manga B/W; gồm dialogue trên bubble tone tối). Ca synthetic-tone
  là control, không tính vào n thật.
- **hard_negative**: box không chứa chữ truyện cần xóa: box giả trên art
  (đèn chùm, tóc, nơ, đuôi bubble, hoa văn), watermark/credits/logo (chữ
  không phải nội dung truyện), pattern không chữ. Dùng đo FP của Kiuyha/CTD.
- Box cắt cụt glyph khổng lồ (fragment) bị loại khỏi bộ (ghi trong báo cáo),
  vì IoU trên fragment không đo được chất lượng mask của glyph nguyên.

Số ca khóa (367 ca giữ, 10 ca glow bị loại ở bước eye-validate oracle —
danh sách + lý do trong `cases.json.dropped`):

| Stratum | Tổng | Theo series |
|---|---|---|
| glow | 40 | wudang 20, ch124 18, chc 1, surv 1 (4 series ✓ ≥30) |
| screentone | 22 | busybody 12, kunon 9, mta 1 |
| flat_dialogue | 78 | ch124 27, kunon 15, busybody 15, wudang 9, villainous 8, mta 2, cha 1, chc 1 |
| sfx_nonglow | 135 | wudang 83, ch124 19, villainous 12, busybody 7, kunon 6, chc 3, surv 3, cha 1, sm 1 |
| hard_negative | 92 | busybody 20, ch124 19, kunon 19, villainous 17, wudang 12, synthetic-tone 5 |

Mọi stratum đạt ≥20; glow đạt ≥30 từ 4 series. Ca glow `pass-weak`
(oracle hào phóng trên nền speedline / artifact nhỏ) được ghi rõ trong
`eye_label` từng ca — khi đọc kết quả oracle-mask, báo thêm độ nhạy
loại nhóm pass-weak.

## 4. GT và oracle mask

Không có GT alpha thật cho ca glow. Hai lớp nhãn bạc (silver), dựng bằng
`scripts/oracle.py`, kiểm chứng mắt từng ca (`overlays/`, trường `eye_label`):

- **core GT** (`core_gt_path`): lõi glyph bạc. Slice: component CTD prob>0.5
  neo trong box (model đóng gói theo chapter: ctd_wudang/ctd_ch124) ∪
  component ink-evidence (độ lệch màu so với nền blur cục bộ, fill holes
  từng component — bắt glyph khổng lồ mà CTD prob bỏ sót). Crop raw: GT
  mask đóng gói tinh lọc (GT ∩ lân cận prob>0.15) ∪ core ∪ ink. Crop
  synthetic-tone: GT mask đóng gói là exact (rỗng = không chữ). Một ca
  (`wudang-001_16-b02`) core dựng thất bại → `core_gt_path=null`, chỉ dùng
  cho eval detection Kiuyha.
- **oracle mask** (`oracle_mask_path`, chỉ stratum glow): alpha_lõi ∪ quầng
  glow = core ∪ halo, halo = pixel cách core ≤ R (R từ profile suy giảm
  độ lệch theo khoảng cách, cap 12px) có bằng chứng prob>0.08 hoặc độ lệch
  cục bộ > ngưỡng; closing 1px + dilation 2px, chặn cứng dist ≤ R+3 chống
  tràn. Riêng ch124 (nền speedline làm ink-evidence tràn): core = prob>0.5
  ∪ ink sáng/cyan gần bằng chứng prob, R=8 (`scripts/rebuild_ch124.py`).
  Agnes clean plate không có cho các slice này nên nhánh
  diff(original, plate) không dùng (OPEN-3); khi có plate, oracle cộng
  thêm vùng diff ở phiên bản spec sau.
- Ca glow nào oracle không phủ hết glyph+glow hoặc ăn art quá mức khi soi
  overlay thì bị loại (liệt kê trong báo cáo), không sửa tay im lặng.
- Mask CTD đóng gói sẵn (wudang `data/wudang/masks/`, raw `*_mask.png`) được
  ghi ở `ctd_mask_packaged` để đối chiếu, không thay core GT.

Oracle mask là đầu vào của thí nghiệm oracle-mask (worker B): so ghost dưới
(i) mask CTD hiện tại, (ii) CTD dilated 8/16px, (iii) oracle mask này.

## 5. Metric chính (khai báo trước)

### CTD
- **Primary: glyph-core IoU và F1** trên core GT, per-case rồi trung bình
  per-series + pooled. Báo riêng glow (không gộp glow vào pooled chính).
- Secondary: diện tích mask dự đoán trong vùng glow-halo (oracle ∖ core),
  phải giảm; **app-stage retention** (tỉ lệ ca còn dùng được sau pipeline,
  mốc lịch sử 1/29 → mục tiêu ≥12/29); precision trên hard_negative
  (FP rate); core recall trên flat/screentone (không được rơi).

### LaMa/Hayai clean
- **ghost Δ** (ink-weighted ghost % trong box, định nghĩa vòng 1–2: residual
  ink sau clean / ink gốc), **fringe Δ**, **screentone Δ** (độ lệch tone
  trong mask so với nền tone quanh box), per-box paired.
- Định vị residual: tỉ lệ năng lượng residual trong mask / vành 0–16px
  ngoài mask / xa hơn (cho thí nghiệm oracle-mask).
- Gate tham chiếu cố vấn B: glow slice ghost ≤ +9; Wudang Δ ≤ +0.6;
  screentone Δ trong ±0.3; flat ±0.2.

### Kiuyha
- **lost dialogue**: số box dialogue thật (flat_dialogue + screentone +
  glow-dialogue) không có detection IoU>0.3 hoặc tâm-trong-box; báo
  per-series. FP trên hard_negative.

## 6. Ngưỡng nhiễu và quy tắc đọc kết quả

- Mọi arm train chạy **3 seed**. σ = độ lệch chuẩn giữa các seed của metric
  pooled (và per-series khi n cho phép).
- **Gate cải thiện: Δ > 2σ. Hồi quy cho phép: < 1σ** trên bất kỳ stratum
  thật nào; hồi quy >1σ ở một stratum = arm không qua, dù pooled thắng.
- Bootstrap CI 95% theo ca (resample case, 2000 lần) cho mọi Δ chính;
  báo CI cùng điểm ước lượng. n nhỏ (glow từng series) phải báo per-case.
- So sánh paired trên cùng ca (cùng box/mask đầu vào) khi đo clean; không
  so hai arm trên hai tập ca khác nhau.
- Green run ≠ pass: verdict chỉ từ số metric trên bộ này, không từ trạng
  thái job.
- Kill/gate riêng từng hướng theo cố vấn mục B/C (memory: gain holdout thật
  < +0.05 core IoU so với convctl → kill; D6/D2: core IoU +0.10, mask-glow
  −50%, retention ≥12/29; LaMa prior: ghost > +0.6 dưới oracle mask mới mở
  kiến trúc).

## 7. Tái lập

- Dữ liệu: `data/` (hayai-eval-slices-v1 đã giải nén; ctd-eval-v1 phần
  `raw/` + manifest; zip gốc ở release hayai-eval-v1 / ctd-eval-v1 của repo
  tuantran00541-spec/manga-translator).
- Villainous: slice chưa có local (đóng gói phía runner vòng 4); ca dùng box
  từ per_box vòng 4 + trang showcase-20261214/chapter; worker B cần re-slice
  bằng app slicer trước khi chạy oracle-mask trên villainous (hiện stratum
  villainous không có glow nên không chặn thí nghiệm oracle).
- Script: `scripts/make_sheets.py`, `make_sheets2.py`, `mine_manga.py`,
  `labels.py`, `oracle.py` (v1, lịch sử), `oracle_v2.py` (v2/v3 core+oracle),
  `build_cases.py`, `rebuild_v2.py`, `rebuild_ch124.py`, `finalize.py`.
  Chuỗi tái lập: build_cases → rebuild_v2 → rebuild_ch124 → finalize.
- OPEN còn lại: (1) nhiễm legacy surv/chc/cha với Kiuyha r7 (§2); (2) leg
  Hayai/CTD phải nộp manifest train chứng minh không giao holdout; (3)
  không có Agnes plate cho nhánh diff oracle; (4) villainous cần re-slice
  phía runner trước eval mask; (5) contact sheet gán nhãn stratum
  (sheets/*.jpg) mất khi VM restart — nhãn đã đóng băng trong
  `scripts/labels.py`, sheet dựng lại được bằng make_sheets/mine_manga;
  overlay eye-validate oracle (`overlays2/`) còn nguyên.
