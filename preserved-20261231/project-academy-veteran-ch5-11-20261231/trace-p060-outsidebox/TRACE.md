# Trace p060 residue + outside_box over-flag (2026-12-30, worker B)

Không commit, không apply patch, không chạy chapter. Code `feat-project 32ec4e3`,
chapter `5d5ae09b`. Diff đề xuất: `patch1-halo-exempt.diff`,
`patch2-outside-box.diff` (cùng thư mục). Script đo: `trace_outside.py`,
`analyze_outside.py`, `sim_filters.py`, `sim_halo.py`, `sim_patch_p060.py`.
Ảnh: `p060_box{1,2}_raw_clean_mask.jpg`, `outside_p{010,059,078,086}_*.jpg`.

## 1. p060#2 "Rụp" residue — gốc: rim-barrier bảo vệ chính viền trắng SFX

SFX Hàn = lõi navy đậm + viền/halo trắng dày. Chuỗi mask đo trên crop native
(box2 rect 503,2515–660,2769; box1 "Mò" 197,1578–395,1870):

| tầng | box1 | box2 |
|---|---|---|
| letters (CTD/segmenter) | 11.630 px | 9.025 px |
| stored mask | 14.680 | 11.534 |
| bright-retained (raw gray≥190, delta≤16) tổng | 792 | 2.037 |
| bright-retained trong stored mask | 160 | 671 |
| sau `_repair_mask_from_ink` | 788/792 | 1.200/2.037 |
| sau `adaptive_dilate_mask` | 788/792 | 1.727/2.037 |
| **sau `protect_bubble_borders` (final)** | **162/792** | **677/2.037** |
| protect mask phủ bright-retained | 630/792 | 1.360/2.037 |

Tức clean mask KHÔNG thiếu ở tầng letters/dilate/repair: repair+dilate phủ
99,5% (box1) và 84,8% (box2) halo còn sót. Tầng cuối
`protect_bubble_borders` (`app/detector/mask_builder.py:945-947` trong
`build_mask`, gọi `bubble_border_protect_mask:521`) trừ mất gần hết phần đó:

- Box SFX có `bubble_mask.kind="rect"` (không phải bubble đã verify) →
  `bubble_border_protect_mask:583` đưa cả rect±12px vào `rect_region`.
- `_border_ink_components_cropped:430-485`: region median 66 (art tối) →
  "ink" = gray > med+60 = halo trắng; component halo (3.035 / 3.085 / 9.198 px)
  không chạm border band nhưng `ring_like=True` (w,h≥16, fill≤0,4, ≥3 cạnh
  bbox — viền chữ là ring theo cấu trúc) → được bảo vệ như viền bubble,
  trừ letter_core dilate5, rồi dilate13 (`protect_dilate_k`).
- `build_mask` trừ protect khỏi mask đã dilate → LaMa/smart-fill không bao
  giờ thấy halo → nét trắng còn nguyên quanh "Rụp"/"Mò". Forensic retained
  0,06 đo trên ink đậm nên understates lỗi nhìn thấy (halo trắng).

Phân biệt halo vs viền bubble thật (đo component ink trong rect_region p060):
halo share trong `dilate(letters,13)` = 0,683 / 0,983 / 1,000; component art
còn lại 0,000–0,087. Viền bubble thật là ring lớn bao quanh, phần lớn nằm xa
letters. Mô phỏng patch1 (exempt component không chạm border band mà
≥50% nằm trong dilate(letters,13)): final mask phủ bright-retained
box1 162→**788/792**, box2 677→**1.727/2.037** (gần bằng tắt protect hẳn:
788 / 1.727; phần còn lại 310px box2 nằm ngoài cả repair+dilate, gồm nét
chạm mép trên box). Không hạ ngưỡng guard nào.

Rủi ro patch1: bubble rect-kind mà chữ sát viền khắp nơi → component viền có
thể ≥50% trong dilate(letters,13) và mất bảo vệ. Giảm rủi ro: chỉ exempt khi
KHÔNG chạm border band (viền bubble thật thường chạm band ngoài của
rect_region; halo p060 cả 3 component đều không chạm). Cần test: fixture SFX
halo rect-kind (mask phủ halo), fixture bubble rect-kind chữ sát viền (viền
còn protected), chạy lại invariant M1 (`tests/test_invariant_m1.py`) +
gate ch5/ch4 đếm residue/smear trước khi nhận.

## 2. outside_box over-flag — gốc: annulus đo art/viền/neighbor, không đo glyph bị cắt

Verify lại ch5 đủ 87 slice: không preserve = 30 entry (khớp gate), có
preserve (đường production) = **31 entry**, retained tổng 77.043 px.
Replicate annulus logic khớp 30/31 entry từng pixel. Eye-check mẫu nặng:
p078 right 10.517px = speed-line art ngoài bubble; p086 bottom 32.046px =
splash tím credit; p059 top 8.940px = nước/art; p010 bottom 548px = viền
panel + tóc + đuôi bubble. Không entry nào là glyph bị cắt qua mép box.

Bốn lỗ hổng trong `verify_cleanup` annulus (`cleanup_verification.py:540-657`):

1. **Trigger bằng seed, không bằng ink** (`:551-556`): `_near` lấy từ
   `seed_only` (letters mask gồm pixel nền/halo) trong band 24px, chỉ cần
   ≥8px. 11/31 entry có **0 dòng seed-ink trong 8px sát mép**; seed_edge_dist
   ≥8px ở 8/31 (tới 17px). Box ôm sát glyph/bubble là chuyện thường, không
   phải bằng chứng glyph bị cắt.
2. **Không giới hạn trong bubble**: 19/31 entry thuộc box `kind="bubble"` và
   **cả 19 có bubble_interior_share của keep = 0,000** — annulus nằm hoàn
   toàn ngoài interior đã verify, tức art/viền, không thể là glyph trong
   bubble bị cắt. Glyph bị cắt thật mà còn trong bubble sẽ có keep trong
   interior.
3. **Không đòi liên tục qua mép**: keep component chỉ cần chạm edge band 8px
   phía ngoài (`:622-642`); không đối chiếu dòng/cột với seed-ink phía trong.
   Row/col overlap với seed-ink sát mép: đa số ≤0,375, nhiều entry 0,000.
   Strip sâu tới 160px (`ANNULUS_STRIP_MAX_PX`) quét cả art xa box;
   near24_share của entry lớn chỉ 0,048–0,355.
4. **Không loại box khác**: annulus chồng rect box khác ở 13/31 entry
   (p072 top: keep 199px nằm trong vùng box0 phía trên; p000/p030/p080
   annulus chứa letters box neighbor 5.451–31.859px). `_retained_deviation_mask`
   cũng không check delta: art không đổi ngoài box đương nhiên "retained"
   (unchanged_share annulus median 1,000, min 0,753).

Patch2 tối thiểu (4 chốt, giữ nguyên ngưỡng 150/24px và band 24 cho ca
murim3 letters dừng 15px trước mép):
(a) trigger `_near` từ `raw_ink` thay `seed_only`;
(b) box bubble đã verify → keep chỉ tính trong bubble interior;
(c) xoá keep trong rect của box khác trên cùng page;
(d) đòi ≥50% dòng/cột edge của keep trùng dòng/cột seed-ink sát mép trong.
Mô phỏng trên 31 entry ch5: (b) loại 19, (a) loại tiếp 8 entry
seed_edge_lines=0, (d) loại p000-top/p010-top/p059-top/p086-bottom
(overlap 0,000–0,047), (c) loại nốt p072-top → **31→0**, không đổi ngưỡng.

Rủi ro patch2: glyph bị cắt thật mà (i) nằm ngoài bubble interior đã verify
(bubble geometry sai), (ii) letters seed không có ink trong 24px sát mép
(seed sparse), hoặc (iii) overlap dòng <50% do glyph chéo — sẽ bị bỏ sót.
Ca murim3/manga p5 gốc phải có fixture hồi quy: dựng synthetic box cắt qua
glyph (ink chạm mép, keep trong interior/không bubble, overlap cao) và
assert vẫn flag; cộng fixture art ngoài bubble + neighbor box assert không
flag. Chạy gate ch5+ch4 (183 slice) đếm outside_box trước/sau và eye-check
entry nào còn sót. Lưu ý (d) với glyph chéo: cân nhắc nới overlap ±4px dòng
kề nếu fixture chéo trượt — chưa đo, không tự nới trong diff.

## 3. Việc còn lại ngoài 2 patch

- p060 box2 còn 310/2.037 bright-retained ngoài repair+dilate (nét chạm mép
  trên box y=2515, component 169+110px ở mép) — sau patch1 vẫn có thể còn
  vệt mảnh ở mép trên; đo lại sau khi apply + re-clean thật mới kết luận.
- Ch4 outside_box 43 entry chưa triage từng box; patch2 mô phỏng mới trên ch5.
