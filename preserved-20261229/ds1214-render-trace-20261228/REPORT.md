# DS1214 render outlier trace + fix — 2026-12-28

## Verdict
Chưa sạch, nhưng cơ chế tràn chính đã bị xóa. Gate cùng 693 lát / 2.551 object:
webtoon ink ngoài bubble 143.390px → 31.709px (−78%), manga 20.131px → 10.907px (−46%).
Còn 35 object outside >5% (manga 26, webtoon 9), ghost không đổi, 1 skipped_collision mới.
Không claim 0 bug.

## DS1214 (Claude Code + TokenRouter)
- Launcher `~/workspace/claude-code-1214/claude1214.sh`, proxy TokenRouter,
  model `deepseek/deepseek-v4.1-flash-1214-free`. PONG + Read tool verified, không MiniRouter.
- Đưa: contact baseline/after3/after4 (cùng 24 outlier/crop), p9 before/after,
  REPORT/INPUT-AUDIT/summary gate 693, outlier table pixel, patch `a6d957890`.
- Lần 1 timeout 1.200s (evidence quá lớn, rows JSON). Lần 2 brief gọn: xong ~690s.
  Transcript: `ds1214-trace2.md`; brief: `evidence/DS1214-BRIEF2.md`;
  bảng pixel: `evidence/outlier-table.md`.
- DS1214 mở contact-after4 nhưng tự nhận contact scale không verify từng pixel;
  mọi kết luận dưới đây coordinator đối chiếu code + pixel + mắt full-res, không tin mô tả ảnh.

## Lỗi thật (DS1214 trace, coordinator verify)
1. **Outline reject → mất containment.** `_placement_outline`/`bubble_mask_is_clean`
   reject mask spiky/shout; fallback `region_no_frame` fit theo detector region,
   không containment bubble, guard vẫn `clear`. Nhóm này = 43/62 object outside >5%
   nhưng ~95% tổng outside pixel (after4).
2. **Anchor sai.** `_frame_anchor_center` chỉ dùng letter centre khi lệch region
   centre ≤3–9px — tức chỉ khi gần như không quan trọng. Region webtoon chứa art/spike
   (region/letter area >2: 510/1.094) nên anchor theo region centre, chữ vẽ trên art.
   Worst: genius4 p36 size 112, outside 50.375px/73,4%.
3. **Compose mù.** `_compose_anchored` floor-spill im lặng (không flag), chỉ 7 centre,
   binary search giả định feasibility đơn điệu theo size (line-break làm nó không đơn điệu)
   → ant-shrink oan (webtoon cap_ratio<0,75: 36).
4. **Bypass sau compose.** `frame_anchored` bỏ qua một số containment check;
   `_rerender_non_colliding` giữ `anchor_center` cũ nên stacked/shifted fallback
   render lại đúng chỗ va chạm rồi force-paint.
5. **Ghost chủ yếu metric artifact**: 46 object ghost >200px, chỉ ~8 case clean hỏng
   thật (retained source-dark >0,5); còn lại mask chưa verify ôm art/screentone.
6. **Measure artifact mới phát hiện**: capture assignment trong `measure_gate100.py`
   chọn attempt theo region-overlap nên vớ attempt anchored chưa paint mà
   stacked/recomposed đã thay — phantom overlap genius2 p72 7.422px, trang thật sạch
   (eye-check full-res). Đã sửa assignment ưu tiên verdict frame/size.

## Fix (commit de8e13308, merge 9288d3142 trên feat-project; main nguyên 25cd5b8ea)
- `_frame_anchor_center`: letter box coherent nằm trong region → anchor letter centre
  (bỏ rule 3–9px). Anchor dùng `letter_block` trước `source_letter_box`.
- `_stored_containment_mask` mới: outline bị reject thì giữ stored bubble mask làm
  containment surface nếu cover ≥80% letter và bbox ≤4,5× letter area (panel mask bị loại).
  `verified_balloon` vẫn theo outline thật, không tự chứng nhận.
- `_compose_anchored`: thêm centre search ±9% quanh anchor/centroid; scan upward sau
  binary search tìm size lớn hơn còn fit; floor-spill đặt `contained=False` →
  verdict `mask_overflow=True` + review, không còn clear im lặng.
- `_rerender_non_colliding`: xóa `anchor_center`/`letter_block` trong sub-style.

## Gate 693 lát (baseline ed3d3a619 → after4 a6d957890 → fix5 de8e13308)
| Metric | Manga base→after4→fix | Webtoon base→after4→fix |
|---|---|---|
| outside >5% | 109 → 38 → **26** | 129 → 24 → **9** |
| outside >50px | 265 → 38 → **27** | 267 → 29 → **11** |
| outside pixel tổng | — → 20.131 → **10.907** | — → 143.390 → **31.709** |
| size median | 32 → 31 → 31 | 68 → 66 → **68** |
| ant ≤38 | 980 → 1.114 → 1.105 | 50 → 67 → **62** |
| cap_ratio<0,75 | 4 → 4 → 4 | 14 → 36 → **20** |
| offset letter \|y\|>50 | 0 → 1 → 3 | 135 → 139 → **89** |
| ghost >200px | 24 → 24 → 24 | 21 → 22 → 22 |
| overlap obj | 12 → 0 → 2* | 4 → 0 → 2* |
| skipped guard | 2 → 2 → 2 | 21 → 20 → 21 |

\* Overlap còn lại là footprint halo, eye-check full-res không glyph chồng glyph
(manga-62826b2f p75 55px; murim2 p66 1.034px — chữ xếp dọc sạch).
Offset median |y|: webtoon 9,0 → 0,5px; manga 1,0 → 0,5px.
Mask_overflow tăng (manga 68→89, webtoon 17→22) một phần do flag `contained=False`
mới — spill cũ im lặng nay bị đếm, không so trực tiếp được với after4.
Regression thật còn: 2 object outside >5% mới (manga-d04b98ab p64 124px;
genius1 p2 357px), 1 skipped_collision mới (genius2 p73, worst outside còn lại
13.719px — force-paint cũ nay bị chặn, để review thay vì tràn).
Wall gate: after4 1.052,8s → fix5 1.242,6s (+18%, centre search).

## Eye-check
- `gate/contact-ds1214fix5.jpg` vs `../p9-render-gate-20261228/contact-after4-p9fix.jpg`
  cùng 24 pick: genius4 p36 chữ về trong bubble spiky; genius2 p73 trong bubble;
  murim spiky căn giữa, nhỏ lại vừa khung. Còn tràn mép: murim1 p88, murim3 p26,
  murim2 p44; manga ghost/ant gần như nguyên (artifact thang đo + clean thật ~8 case).
- Contact fix5 render bằng code fix, box/label lấy từ after4 rows (rows fix5 đã xóa vì quota).

## Tests
- Mới `tests/test_render_outlier_trace_20261228.py` (5 test: anchor tall region,
  stored spiky mask, panel mask reject, floor-spill flag, …).
- Liên quan: 41 passed, 2 skipped, 1 failed pre-existing
  `test_frame_anchor_sizing.py::test_frame_derived_size_is_a_ceiling_and_shrinks_for_overflow`
  (fail cả trước fix, stash-verified vòng trước).

## Obstacles / OPEN
- Quota workspace sát trần: contact gate fail Errno 122 nhiều lần; rows/pages fix5 đã xóa
  (summary giữ), evidence contact trùng đã xóa (bản gốc ở p9-render-gate), ~/.cache đã xóa.
  Cần lệnh dọn dữ liệu lớn riêng.
- Còn 35 object outside >5%: frame_source mask 20 / region_no_frame 14 / None 1 —
  mask sai/thiếu ở tầng detect/container (container None 644/2.551, source_cap thiếu 667)
  là nợ đầu vào, render không tự sửa được.
- Ghost thật ~8 case clean; cleanup chưa verify 309/693 lát.
- Chưa rerun Decision 2; chưa lên main (cần gate + lệnh deploy riêng).
- Remote feat-project đã tiến thêm 4 commit agent trong lúc gate; fix merge lên trên
  (9288d3142), không conflict render.
