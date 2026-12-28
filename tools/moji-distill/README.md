# Moji RF-DETR -> Kiuyha distillation

Candidate only. Workflow: `.github/workflows/kiuyha-moji-distill.yml`
(label 8 shards -> merge stats gate -> train 3 seeds + embedded
audit371/Wudang eval + CPU timing). Teacher boxes are containers and
never enter training raw: Moji proposes ROIs on train crops only, the
label is the tight bbox of CTD letter-mask ink minus existing-label ink.
Added positives capped at 15% (v2 anti-fragment; 30% ceiling) of final positives; hard negatives are
high-confidence ROIs with an essentially empty letter mask, saved as
background crops. Base: `kiuyha-sfx-hard-v4-geo-clean` (train 4574 /
val 234, chapter-disjoint; val untouched). Moji model:
`adambarbato/moji-detect-rfdetr` model.onnx, Apache-2.0, sha256 pinned
in the workflow. Local check: `python3 distill.py selftest`.
