# Defect Registry — manga-translator (2026-12-16)

Registry offline phục vụ "3 nguyên tắc cứng": đóng băng rescue code, chỉ giữ 4–5 cổng
invariant tối thiểu, và đo offline trên Defect Registry cố định trước mọi chapter thật.
Registry này là thước đo của nguyên tắc 3: mọi thay đổi code/model phải giữ registry
xanh và không phá ca sạch trước khi chạy chapter thật.

## 5 cổng invariant

| Cổng | Phát biểu |
|---|---|
| I-M1 | mask ∩ viền bubble = 0 trước clean |
| I-C1 | chỉ repair khi có residual (residual-gated); vùng sạch bất khả xâm phạm |
| I-T2 | không nhân đôi text trên box chồng nhau |
| I-R3 | fit fail phải báo blocker, không restore chữ gốc |
| I-J1 | cấm finish khi còn trang clean_revision > render_revision |

## Nguồn (registry build bằng script từ nguồn, không chép tay số)

- `~/workspace/p0-eval-lock-20261215/cases.json` — 367 ca P0 (series-holdout eval lock).
- `~/workspace/safety-net-design-20261216/census.md` — 139 primary instances, 38 defect class.
- `~/workspace/safety-net-design-20261216/raw-trio/*.csv` — số đo raw/app/net từng ca/bubble/lát
  (`per_case.csv` 367, `per_bubble.csv` 510, `per_slice.csv` 404; `paired_*.csv` là bản paired
  của cùng số đo nên không tạo entry riêng, tránh đếm trùng).
- `~/workspace/bubble-border-fix-20261216/gate/{gate,gate3,gate_extended}.json` — border survival trước/sau fix.
- Ca sạch control: ca/bubble/lát `raw_clean=1` trong raw-trio + box `kind=control` trong gate.json
  (gate3 không có trường kind: control suy ra từ surv_old=1.0 và ghost_old=0).
- Artifact app còn trên đĩa cho I-T2/I-R3/I-J1: `~/workspace/main-fresh-wt/data/processed/*/manifest.json`
  (Aoashi `dbb55310` 19 lát, Star `096c90b2` 74 lát, MLR `8fcd491f` 57 lát, Moonlight `bc5e1fb1` 17 trang —
  khớp mẫu số census và `qa.json` của chapter-overnight).

## Schema registry.json

`{meta, entries[]}`. Mỗi entry:

| Trường | Ý nghĩa |
|---|---|
| `id` | `p0:<case-id>` / `census:<CLASS>-<nn>` / `raw-trio:bubble|slice:...` / `gate:<file>:...` |
| `source` | `p0` / `census` / `raw-trio` / `gate` |
| `granularity` | `case` / `instance` / `occurrence` / `chapter-instance` / `bubble` / `slice` / `gate-box` |
| `chapter`, `slice`, `box` | định vị ca (null khi census không tách được) |
| `defect_class` | class census (D01…A07) hoặc `CLEAN` |
| `invariants_expected` | cổng kỳ vọng bắt ca này (rỗng = ngoài phạm vi 5 cổng) |
| `out_of_scope_reason` | lý do ngoài phạm vi (bắt buộc khi invariants rỗng) |
| `gt_status` | `hong` / `sach` (ground-truth trạng thái) |
| `control` | true nếu ca sạch dùng đo FP |
| `baseline` | số đo nền raw/app/net trích từ CSV/gate (không chép tay) |
| `evidence_ref` | file + khóa nguồn để truy vết |
| `notes` | ghi chú trích từ nguồn / cách suy ra |

Quy tắc gán class cho ca P0/bubble: từ `taxonomy` đã đo trong raw-trio
(`lost_kiuyha`→D01, `fp_hardneg`→D02/control, `ctd_mask`→M03/M04 theo stratum glow,
`frame_induced`→M01 nếu mask∩rim>0, `lama_prior`→CL01/CL02 theo gv3 risk,
`clean`→CLEAN). Ca hỏng viền vật chất (mask∩rim>0 và raw_surv<0.95) luôn cộng thêm
I-M1 vào `invariants_expected` bất kể class chính.

Census: primary count parse từ bảng §3.1–3.5 (tổng 138) + 1 chapter-instance A01 = 139,
khớp tổng census công bố (kiểm chứng tự động trong `meta.census_check`). Instance tách
chapter/lát bằng regex trên ô bằng chứng; phần không tách được giữ entry gộp với
chapter=null và ghi rõ — không bịa lát. Class A02–A07 đếm theo occurrence (§3.6),
không cộng vào 139.

Map class→invariant nằm trong `CLASS_MAP` của `build_registry.py` kèm lý do
ngoài-phạm-vi cho từng class không thuộc 5 cổng (detect, chính sách SFX/credits,
chất lượng dịch, font, hạ tầng…).

## Cách tái lập

```bash
cd ~/workspace/invariant-gates-20261216
python3 build_registry.py   # sinh registry.json (in bảng đếm + census_check)
python3 run_registry.py     # sinh registry_result.json + RESULTS.md, in bảng tóm tắt
```

Cả hai chạy vài giây, không cần model nặng, không chạy chapter thật, không gọi LLM.
Runner đọc lại CSV/gate/manifest từ nguồn gốc (không chỉ registry.json) để số đo
luôn truy vết được về artifact.

## Runner đo gì

Verdict tách hai mặt: **detection** (kiểm tra offline có bắt được defect đã biết không)
và **app_state** (defect còn trong artifact đã đo không). FP đo trên ca sạch control.

- **I-M1**: dự báo `mask_rim_px>0` → hỏng viền trên per_case/per_bubble (confusion ở hai
  ngưỡng truth: any-loss raw_surv<1.0 và vật chất raw_surv<0.95 — ngưỡng vật chất tái lập
  đúng "37/37" của safety-net REPORT); survival sau fix từ gate/gate3/gate_extended;
  đánh đổi ghost sau fix viền (`ghost_new>ghost_old+0.01`).
- **I-C1**: ghost theo arm raw/oracle-frame/oracle-mask/blind-net; blind-net hurt/helped;
  mô phỏng residual-gated (repair chỉ khi `raw_gv3_risk=1` hoặc raw_ghost≥ngưỡng, kết quả
  repair lấy từ arm net đã đo); app vs raw trên chapter bubbles.
- **I-T2**: ba tier trên manifest — A1 box chồng nhau + text trùng/chứa nhau (phát biểu
  literal), A2 object trùng region, B text trùng hệt kề nhau (gap≤150px, mẫu Moonlight #36).
  Cặp chồng nhau nhưng text khác nhau không bị gắn cờ (FP control).
- **I-R3**: quét manifest tìm trường overset/restore/fit-fail + proxy
  (needs_review, source_missing, translation==ocr_text). Không có trường đo trực tiếp
  và 2 ca census R05 (Kunon p10, Busybody trang 6) không có manifest trên đĩa →
  đánh dấu `CAN_APP_GATE_TEST`, không bịa số.
- **I-J1**: mọi trang `clean_revision>render_revision` trong 4 manifest; phân biệt
  violation kèm `rendered=true` (output stale vẫn coi như đã render — cơ chế render-loss A01).

## Giới hạn đo (đọc trước khi dùng số)

1. **I-C1 là mô phỏng proxy, không phải repair thật.** CSV không có residual map
   pixel-level hay arm repair residual-gated; proxy chỉ "giữ lại" kết quả blind-net ở ca
   không có tín hiệu residual. Nó chứng minh cổng residual giảm ca bị hại, nhưng mean
   ghost của proxy cao hơn blind-net vì repair proxy chính là blind-net. Verdict thật cho
   I-C1 cần app-gate test khi repair residual-gated được cài vào app.
2. **I-R3 chưa đo trực tiếp được.** Manifest không ghi overset/restore; cần app-gate
   test chạy fit trên ca R01/R02/R05 và kiểm tra app báo blocker.
3. **I-T2 detection PARTIAL.** Cụm Moonlight R04 còn trong manifest và bị bắt; nhân đôi
   Star slice 41 / MLR lát 53 không còn trong manifest hiện tại (đã bị chỉnh sau census
   hoặc lệch đánh số lát) — xác nhận detection trên 2 ca đó cần fixture gốc.
4. **Manifest là trạng thái hiện tại, không phải trạng thái lúc census.** Đội sửa viền
   đã chỉnh manifest/PDF sau census; số I-J1/I-T2 đo trên manifest hôm nay, không phải
   snapshot 2026-12-15/16. Đây là số đúng cho cổng "trước chapter thật tiếp theo",
   nhưng không dùng để kết luận về job cũ.
5. **Nhãn gt của P0 là composite.** `raw_clean=1` vẫn chứa 4 ca mất viền nhẹ
   (raw_surv 0.9618–0.9995); runner báo riêng FP theo truth any-loss (=0) và theo
   nhãn composite để không trộn hai định nghĩa.
6. **Chapter bubbles:** dự báo viền bằng `mask_rim_px` đơn lẻ bỏ sót ca mask hợp
   (union) chạm viền; `union_mask_rim_px` cho recall cao hơn (xem registry_result.json).
   Cổng I-M1 trong app phải kiểm trên union mask cuối, không phải mask từng box.
7. **Census instance gộp:** một phần instance census không tách được lát/chapter từ
   ô bằng chứng (chapter=null). Chúng vẫn đếm trong tổng theo class/invariant nhưng
   không dùng làm fixture định vị được cho app-gate test.
8. Registry đo defect đã biết; defect class mới ngoài 38 class census + strata P0
   sẽ không bị bắt cho tới khi được thêm vào registry (đó là bản chất của thước cố định —
   thêm ca = phiên bản registry mới, ghi diff).

## File

- `build_registry.py`, `run_registry.py` — script build + runner.
- `registry.json` — registry (meta + entries).
- `registry_result.json` — kết quả đầy đủ từng invariant.
- `RESULTS.md` — bảng tóm tắt + FP ca sạch (runner sinh).
- `REGISTRY.md` — tài liệu này.
