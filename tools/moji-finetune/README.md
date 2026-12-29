# Moji RF-DETR light fine-tune

Candidate only. Workflow: `.github/workflows/moji-finetune.yml`
(name: `Moji RF-DETR light finetune` — cleanup-cron allowlist must carry
this exact name). Push to `exp/moji-finetune-20261229` is the dispatch.

Recipe: 1-class `text` merged tight labels (base
`kiuyha-sfx-hard-v4-geo-clean` old positives + delta v3 added tight
boxes from run 52334016600, HN as zero-annotation crops; val234
untouched). Head surgery 5+bg -> 1+bg on the Moji checkpoint file
(text row = mean of 5 class rows, bg row preserved — the rfdetr
package's own head trim would truncate to bubble+box and lose bg).
Encoder frozen truly (`freeze_encoder=True`, `lr_encoder=0`);
projector/decoder/heads train at lr 1e-4 (decoder 0.7x). No flips
(`aug_config={}`), direct square resize (Moji inference geometry).

Smoke gate before train: strict load, epoch0 parity vs released ONNX,
surgery tensor audit, measured batch2 train-step timing @704/576/512,
deterministic arm choice vs 240m train budget (full@704x1 only if it
fits, else touched-subset 1188+HN probe). Eval: val234 threshold sweep
pre-registered, then audit371 + Wudang gate whole/sliced candidate vs
original in the same rig, CPU ms/page. Bars: Wudang >=4/6,
single/small >0, precision >0.174 at matched >= orig, area median
near 1. Local check: `python3 finetune.py selftest`.
