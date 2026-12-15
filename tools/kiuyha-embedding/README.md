# Kiuyha embedding head (leg 2026-12-15)

Embedding head on production `kiuyha-tuned-nextleg.onnx`: neck tensors
(P3/P4/P5) exposed as extra ONNX outputs (weights untouched) → pre-NMS
candidates (conf ≥ 0.25, top-K 300) → ROI mean+max features (896-d) →
MLP embedding (dim 64, SupCon + learned null prototype, trained on
darkmix6 train) → affinity merge (cosine ≥ τ_aff + spatial guard, union)
+ null-prototype false suppression (cos ≥ τ_sup, partner-protected) →
app-identical NMS → unchanged F2 S4 pipeline.

Arms (paired, same run): A production nextleg+F2 · E embedding on ·
Eoff identity ablation (box-identical to A, asserted) · Eshuffle
permuted-embedding control. Thresholds swept on darkmix6 val (45) +
series holdout only — never on F2 gate chapters.

Gate (pre-registered): lost ≤ 16/331 with Kowloon not up · seed0
false-box reduction ≥ 30% vs A · fragmentation paired CI < 0 ·
wall ≤ 1.2× · Eoff == A · Eshuffle ≈ A. KILL if false reduction < 30%
or lost up > 2.

Files: `emb_common.py` (decode/ROI/merge/metrics), `extract.py`
(darkmix6 candidates), `train_emb.py` (MLP + sweep + ONNX export/parity),
`hook.py` (detector wrapper), `e2e_emb_rig.py` (F2 e2e cells),
`audit_emb.py` (audit-371 body r50), `merge_emb.py` (paired verdict +
eye JPGs), `seed0_boxes.json` (18 seed0 cases, eval-only).
Workflow: `.github/workflows/kiuyha-embedding.yml` (dispatch only).
