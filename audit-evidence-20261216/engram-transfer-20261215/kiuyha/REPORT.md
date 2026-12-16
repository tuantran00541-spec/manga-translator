# ENGRAM-KIUYHA — Engram-transfer cho Kiuyha frame detector

Ngày: 2026-12-15. Worker ENGRAM-KIUYHA, chương trình ENGRAM-TRANSFER (user order 2026-12-15).
Thứ tự thí nghiệm theo cố vấn 1214 (`~/workspace/inkling-small-advisor/session6-engram-claudecode.txt`):
(1) hai baseline rẻ trước — box-merge postprocessing + resolution/P2; (2) memory chỉ khi cả hai fail,
và khi đó ở dạng set-level completion tại proposal stage; (3) mọi so sánh có control equal-parameter.
Production tham chiếu: nextleg s2-epoch4 + F2 (lost dialogue 14/331, gate v2-fixed 6/6, S4 body 135/371,
ssS4 0/13). Copies only, không deploy, không tải manga mới, không ai-cost.

## Mỏ hard-case chính thức (quyết định user 2026-12-15 14:36 +07)

| Mỏ | Nguồn | Mẫu | Dùng cho | Phân bổ |
|---|---|---|---|---|
| seed0 false-box | `harness-research-20261215/round2-results/harness2-h1-*/hard_cases.json` (`seed0_boxes`) | 18 seed0 = **11 false-box** (ch124 4, sm 2, wudang 5; box nhỏ ~20–100px, không chữ thật) + 2 true-missed + 5 low-contrast | Đánh giá box-merge/P2/memory: candidate không được tăng false-box; merge/P2 có hấp thụ hay nhân false-box | **Eval-only** |
| S0 disagreement | `round2-results/harness2-h3-*/hard_cases.json` | 1.131 cluster (kowloon 285 + wudang 846); 491 có GT-overlap text (wudang: dialogue 174 + sfx_sign 190; kowloon 127) | Slice fragmented/single-small: lost-rate của candidate trên GT mà các pass S0 bất đồng | **Eval-only** |
| H4 ghost-hunt | `round3-results/h4/*/hard_cases.json` (`missed_gt_ghost`) | wudang 72 + ch124 8 missed-GT ghost | Cross-ref lost-dialogue của F2 gate: candidate cứu được bao nhiêu ca H4 | **Eval-only** |

Phân bổ train/eval: **train = darkmix6 nguyên trạng (1197/45), không nạp mẫu mỏ nào vào train** —
mỏ đào từ chính các chapter của F2 gate (wudang/kowloon/ch124/sm) nên nạp vào train sẽ leak gate;
mỏ dùng làm slice chẩn đoán khi chấm F2 gate (false-box overlap count, lost-rate trên H3 GT-overlap,
cứu-ca trên H4 missed). Caveat: mỏ không phải test độc lập — chúng là lát cắt khó của cùng gate.

## Stage A — box-merge postprocessing: FAIL (oracle-proven)

Sweep 108 cấu hình merge (IoU/overlap/gap/growth) trên boxes S4+S0 đã lưu của nextleg-s2-epoch4
(371 body GT), cộng oracle-merge ceiling (gộp đúng các box đóng góp theo GT):

| stage | frag slice (cover≥0.5, bestIoU<0.5) | ≥2 box đóng góp | oracle ceiling | merge tốt nhất | baseline r50 → merge r50 |
|---|---|---|---|---|---|
| S4 | 88 | 14 | **6/88** | cứu 5/88 (gap16 g1.6) | 135 → 111 |
| S0 | 82 | 42 | **9/82** | cứu 6/82 (gap32 g2.5) | 155 → 110 |

Kết luận: slice "vỡ" chủ yếu không phải vỡ mảnh — 74/88 ca S4 là một box duy nhất phủ GT nhưng IoU<0.5
(lệch hình học/overshoot so với body GT), frags/GT trung bình 0,833 (<1). Ngay cả oracle-merge biết GT
cũng chỉ đạt 6/88. Merge postprocessing bị loại bằng số; set-level completion memory thừa hưởng cùng
trần này nếu nó chỉ gộp box (completion phải *sửa hình học* box, không chỉ gộp — xem Stage C điều kiện).
Chi tiết: `merge_s4.json`, `merge_s0.json`, script `merge_sweep.py` (repo: `tools/kiuyha-engram/`).

Diagnostic single/small (13 GT): 9/13 có cover = 0,0 ngay ở S0 raw conf 0.45 (detector không bắn box nào
chạm tới); 3 ca cha-029 bị nuốt trong box khung lớn (IoU 0,06–0,25, cover ~1,0); 1 ca cha-006 IoU 0,595 ở
S0 nhưng bị S4 lọc mất. Bệnh ss là thiếu candidate ở tầng detector (stride/resolution/assignment) +
một phần post-detector S4 — đúng chẩn đoán cố vấn, không phải thiếu prototype.

## Stage B — resolution paired: FAIL tiêu chí khai trước (run 49473742523, success)

Paired cùng seed 2/recipe (body GT 371):

| arm/ckpt | S0 | S4 | ssS0/ssS4 | gate v2 | meanIoU | ss_r50 raw@0.25 | bucket <20k r50 |
|---|---|---|---|---|---|---|---|
| res1024-best | 140 | 122 | 1/13 · 0/13 | 3/6 | 0,494 | 1/13 | 5/83 |
| res1024-last | 135 | 105 | 1/13 · 0/13 | 4/6 | 0,563 | 1/13 | 5/83 |
| res1280-best | 137 | 123 | 1/13 · 0/13 | 5/6 | 0,612 | 1/13 | 6/83 |
| res1280-last | 135 | 121 | 1/13 · 0/13 | 4/6 | 0,539 | 1/13 | 6/83 |

Verdict B: resolution **không chữa single/small** — ssS4 0=0, ssS0 1=1, bucket <20k +1,2 điểm
(< ngưỡng 2 điểm khai trước); S4 +1 box, gate tốt hơn (5/6 vs 3/6 ở best) nhưng bệnh đích không
động. ss_probe res1280-best: 8/13 ss vẫn cover 0,0 (không candidate nào chạm tới ngay ở raw
conf 0.25), 3 ca cha-029 bị nuốt trong box khung, 1 ca đạt IoU 0,568. Merge sweep trên res1280-last:
frag 83, oracle ceiling 6/83 — Stage A fail tái lập lần 3. Theo thứ tự cố vấn: B fail → **Stage B2
P2 head** (stride-4) trước khi xét memory. Run B2: `49509014008` (rig `kiuyha-engram-p2-train.yml`,
prep `tools/kiuyha-engram/p2_prep.py`), paired vs res1024 control; tiêu chí thắng khai trước:
ssS4 > 0 hoặc ssS0 ≥ 3/13 hoặc bucket <5k r50 ≥ 3/15, không tụt S4 quá 5 box so với control-best.
Caveat B2: bottom-up/Detect scale mới khởi tạo ngẫu nhiên một phần (shape-filtered reuse) — P2 chịu
handicap so với control; ss động đậy dù handicap mới là tín hiệu mạnh.

Số res1024 control (body GT 371; tham chiếu nextleg s2e4: S4 135, gate 6/6, ss 0/13 — control ngắn
hơn nên thấp hơn là kỳ vọng, phép so paired là res1280 cùng recipe):

| ckpt | S0 | S4 | ssS0/ssS4 | gate v2-fixed | meanIoU | sae |
|---|---|---|---|---|---|---|
| best | 140 | 122 | 1/13 · 0/13 | 3/6 | 0,494 | −0,368 |
| epoch2 | 130 | 111 | 1/13 · 0/13 | 5/6 | 0,628 | +0,115 |
| epoch4 | 127 | 105 | 1/13 · 0/13 | 4/6 | 0,574 | −0,136 |
| last | 135 | 105 | 1/13 · 0/13 | 4/6 | 0,563 | −0,103 |

ss_probe res1024-last (raw conf 0.25): ss_r50 = 1/13 (cha-006 small, IoU 0,526), weak candidate
(IoU≥0,05) = 5/13 — 3 ca cha-029 bị nuốt trong box khung (cover ~1,0, IoU 0,08–0,28), còn lại
8/13 cover 0,0 (không candidate nào chạm tới). Merge sweep trên res1024-last: frag slice 83,
oracle ceiling 9/83, merge tốt nhất cứu 7/83 nhưng r50 tụt 105→94 — Stage A fail tái lập trên
checkpoint mới.

Rig `kiuyha-engram-train.yml` (commit `79f6de174` + fix `cd134348f`), run `49473742523`: hai arm cùng
seed 2, darkmix6 (md5 `c026c4e6…`, 1197/45), SPPF-cut start, EIoU, 6 epochs, batch 4 cả hai arm,
multi-scale + complex aug như nextleg: `engram-res1024` (control) vs `engram-res1280`. Embedded eval
+ body metrics + merge sweep + ss_probe conf 0.25 (weak-candidate evidence cho Stage C) trong cùng run.
Run đầu `49472924134` bị hủy: arm 1280 batch8×multi-scale (1920px) làm runner nhận shutdown signal
(OOM, exit 143) sau ~1 phút train — fix gom một commit batch4 hai arm, dispatch lại.

Tiêu chí thắng của B (khai trước): ssS4 > 0 hoặc ssS0 ≥ 3/13, hoặc recall bucket nhỏ (<20k px) tăng
≥2 điểm so với control cùng seed, mà không tụt S4 body quá 3 box. Nếu B thắng → F2 e2e gate
(candf2 vs dm5f2, f2_mode=app) đo lost dialogue/331 paired vs nextleg+F2 (14/331), verdict bỏ memory.
Nếu B fail → Stage B2 P2 head (stride-4 detection scale) trước khi xét memory.

## Stage C — set-level completion memory (chỉ khi A+B(+B2) fail)

Thiết kế dự phòng theo cố vấn: candidates tiền-NMS (top-K tĩnh) attend vào bank prototype khung +
lẫn nhau, đề xuất merged snap box đã sửa hình học, train bằng merge/assignment loss; key trên global
page context + crop độ phân giải cao. ONNX: MatMul + ArgMin/TopK tĩnh + Gather int64, không hash
trong graph, bảng ≤ vài MB, gate zero-init, ablation tắt-memory về baseline, control equal-parameter
(set-MLP không bank / learned anchors). Điều kiện tiên quyết từ ss_probe: phải tồn tại weak candidate
gần GT ss; nếu evidence vắng mặt hoàn toàn, completion không có gì để hoàn thiện → memory bị loại
bằng oracle argument, thuốc là P2/assignment/data.

## Verdict

(chờ Stage B)

## Chi phí compute

- Stage A: local CPU ~1 phút (sweep 108 cfg × 2 stage trên boxes đã lưu).
- Stage B: GitHub Actions run 49473742523, 2 job CPU song song (đang chạy); run 49472924134 hủy sau ~6 phút (OOM 1280).

## Obstacles / OPEN

1. Disk quota VM chập chờn (Errno 122 thoáng qua khi tạo worktree; tái dùng worktree sẵn có ở main head).
2. Execution-risk check re-fire sau git fetch (đã biết) — theo dõi run bằng GitHub API, không fetch thêm.
3. Kowloon fragmentation ở tầng chapter (F2 gate) chưa đo trực tiếp cho merge — audit-slice + oracle
   ceiling là proxy quyết định; nếu B thắng, F2 gate đo Kowloon lost-dialogue trực tiếp.
