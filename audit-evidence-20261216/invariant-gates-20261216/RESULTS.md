# Defect Registry — kết quả chạy offline (2026-12-16)

Thời gian chạy: 1.05s (không model nặng, không chapter thật, không LLM trả phí).

## Bảng tóm tắt theo invariant

| Invariant | Detection (runner bắt được defect đã biết) | App state (defect còn trong artifact) | Số chính |
|---|---|---|---|
| I-M1 | PASS | PASS | P0 any-loss 42/42 FN=0 FP=0; material(37/37) TP=37 FN=0; post-fix surv_new=1.0 gate+gate3 |
| I-C1 | PASS | CAN_APP_GATE_TEST | P0 blind-net hurt=40/194 applied, gated-sim hurt=5; mean ghost raw=55.8562 blind-net=33.1585 gated-sim=43.0559; chapter app hurt raw-clean bubbles=13 |
| I-T2 | PARTIAL | FAIL | duplicate pairs=23 by kind={'A2_duplicate_object_same_region': 16, 'B_adjacent_identical_translation': 7}; rendered-duplicate pairs=7, stale empty-object pairs=16; Moonlight R04 found=True, Star41/MLR53 absent in current manifests |
| I-R3 | CAN_APP_GATE_TEST | CAN_APP_GATE_TEST | restore-signature objects=0; no overset field in manifests |
| I-J1 | PASS | FAIL | pages clean_rev>render_rev=40 across 4 chapters |

## FP trên ca sạch control

- Registry controls (gt sach): 498
- I-M1: P0 clean (composite) bị gắn cờ mask∩rim>0: 4/84 — các ca này raw_surv=[0.9618, 0.9688, 0.9963, 0.9995] (<1, TP theo truth any-loss); FP thật any-loss = 0
- I-C1: P0 blind-net chỉ applied trên 194 ca không-sạch nên chạm ca sạch P0 = 0 theo cấu trúc; bằng chứng FP thật ở chapter: app làm hại 13 bubble raw-clean (ghost tăng >1pp), app hurt tổng 128 vs helped 54
- I-T2: cặp box chồng nhau hợp lệ không bị gắn cờ: {'aoashi': 0, 'star': 1, 'mlr': 1, 'moonlight': 0}
- Slice sạch: raw 134 / net 152 / app 44 trên 404 lát

Chi tiết đầy đủ: registry_result.json. Schema + giới hạn đo: REGISTRY.md.
