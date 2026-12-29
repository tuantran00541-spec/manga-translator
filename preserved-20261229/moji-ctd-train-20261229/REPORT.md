# Moji RF-DETR light fine-tune leg — dispatch report (2026-12-29)

Candidate only. No deploy, no main change (main still 25cd5b8ea), no new repo.

## Branch / commit / run
- Branch: `exp/moji-finetune-20261229` (from main 25cd5b8eab483cae2e8eeb683d6a4782eb6046ce)
- Commits (Muse Agent <muse-agent@manga-translator.local>, via Git Data API):
  - dde5e892 implement workflow+script+README
  - 4b017bc1 fix PE pin in smoke timing
  - 634798cc fix absolute pretrain path + pipefail
- Workflow name (cleanup-cron allowlist must carry exactly): `Moji RF-DETR light finetune`
- Runs: 52414143991 (smoke fail: PE strict-load at 576), 52414987064
  (train fail: relative pretrain path -> cache dir; tee masked exit),
  **52415651436 live**: https://github.com/tuantran00541-spec/manga-translator/actions/runs/52415651436
  convert+smoke PASS, train step in progress since 2026-12-29T00:20:30Z.
- Artifact on completion: `moji-finetune-52415651436` (ONNX best/last,
  best/last checkpoints, surgery ckpt, convert stats+overlay, smoke.json,
  eval-best/last json+md, logs, md5.txt; retention 30d).

## Design as implemented
- 1-class `text` merged TIGHT labels. Converter COCO roboflow layout:
  full train 4702 imgs/9775 anns (4574 base + 128 HN zero-ann; 8309 old +
  1466 added), valid 234/347 untouched; subset train 1316/3686 (1188
  touched crops with ALL old 2220 + added 1466 labels + 128 HN), valid same.
  Added by Moji class bubble850/free258/sfx221/box101/diegetic36;
  added single_small 163, w/h med 161x90; old w/h med 229x141.
  Leak: chapter (49 train/3 val) overlap [], filename/hash overlap 0,
  banned tokens 0, val unmodified. Category id=1 -> label index 0.
  Overlay contact sheet in artifact (old green, added red, HN tiles).
- Head surgery on checkpoint file: class_embed + 13 enc_out_class_embed
  groups, 28 tensors; text row = mean of 5 class rows, bg row = original
  bg. (rfdetr 1.14.2 own head-trim truncates to bubble+box, loses bg —
  avoided. train() restarts from pretrain_weights, so surgery must be in
  the file; relative pretrain paths resolve into ~/.cache/roboflow — use
  absolute.)
- Encoder frozen truly: freeze_encoder=True (22.3M params, 0 trainable,
  excluded from optimizer) + lr_encoder=0. Projector 1.44M + decoder/heads
  train; total trainable 11.27M. lr 1e-4, decoder 0.7x, warmup 0.25ep,
  batch2 x grad_accum4 (eff 8), EMA 0.993, checkpoint each epoch.
- Aug: aug_config={} (no flips, no albumentations), multi_scale off,
  scale_jitter off, direct square resize = Moji inference geometry.

## Smoke (measured, run 52414987064/52415651436)
- Strict load 5-class PASS: 33.63M params, enc_groups=13, query_rows=3900.
- Epoch0 parity vs released ONNX (val image 7e9a22e3_005...): max box diff
  4.35e-04, max logit diff 4.92e-04; ONNX fwd 0.72s, torch fwd 1.04s.
- Surgery strict load 1-class PASS; encoder trainable 0 asserted.
- Train-step timing batch2 (real criterion, train mode): 704 median
  5.18s, 576 4.32s, 512 4.01s.
- Projections (steps x step_s x 1.25 overhead, budget 240m):
  full@704x1 253.7m NO; subset@704x2 142.0m YES; subset@704x1 71.0m;
  full@576x1 211.8m; subset@576x2 118.5m; subset@512x2 110.0m.
- CHOSEN: subset@704 x2 epochs (native geometry kept; full@704 did not
  fit budget at measured timing). Projected train 142m, job cap 360m.

## Eval rig (in workflow, after train)
Export best+last ONNX fp16 off + torch parity; val234 threshold sweep
per model pre-registered before audit; audit371 whole+sliced and Wudang
gate whole+sliced candidate vs orig same rig (matched IoU>=0.5 greedy,
covered = pred covers >=50% GT, precision, SFX/dialogue/single-small,
area-ratio median, unseen FP, CPU ms/page); val AP50/AP50:95 approx.
Bars: Wudang>=4/6, single/small>0, precision>0.174 at matched>=orig,
area median 0.7-1.4. Audit diagnostic, candidate only.

## OPEN / obstacles
- Train+eval numbers pending run 52415651436 completion (~142m train
  projected + export/eval). Watchdog: parent to watch run link above /
  add cleanup allowlist entry `Moji RF-DETR light finetune`.
- If train step dies mid-run: artifact still uploads (always()); epoch
  checkpoints .ckpt not in artifact list (optimizer-heavy), best/last
  .pth are.
- Geometry note: subset crops are train crops (h/w median 1.0), direct
  square resize matches Moji sliced inference windows; no resolution
  downscale in chosen arm, so no PE-interpolation risk.

---

# CTD leg — build gate PASS, train running (2026-12-29)

Branch `exp/moji-ctd-20261229`, commit `e0289e737845364a89fbb18522cc5c89adb7cbca`, run https://github.com/tuantran00541-spec/manga-translator/actions/runs/52414391471, workflow `CTD Moji distill train`. Main untouched 25cd5b8ea, no new repo, no VM train, candidate only.

Dataset: v5 base train/val 6233/332 + Moji kept 1421/1466 (45 dropped pad_ring_text; bubble827 sfx204 free256 box98 diegetic36; single_small154) + HN kept 1/127 (independent ink could not verify text-free on busy art). Merged 7655/332, val byte-identical, leak 0, chapter-disjoint validator PASS. Mask GT independent stroke ink (reimplemented ink_v2 spec; original code lost, not claimed identical), no CTD mask/filled box. Coverage mean/median/p90 0.1895/0.1827/0.2575, solid-fill kept 0. Overlay 84 picks eye-check PASS for light try: letter strokes, zero solid bubble fill; partial huge glyphs/gradient system_ui noted.
Type map sfx->sfx bubble->dialogue free->free_text box->system_ui diegetic->unknown; repeat sfx2/free1.5/bubble0.5, single/small x1.5 cap3.
Train: 1 seed init production pruned sha-pinned, freeze stem+E1, lr5e-5 cosine, 3000 steps eff8, checkpoints 1500/2250/3000, val332 paired gate + eval_full + CPU timing pending.
OPEN: eval numbers pending; watchdog cron not created (scheduled budget exhausted) parent must watch; cleanup allowlist add `CTD Moji distill train`.

---

# FINAL eval — 2026-12-29 (artifact-verified)

Candidate only. No deploy, main untouched.

## Moji RF-DETR fine-tune — run 52415651436 SUCCESS
https://github.com/tuantran00541-spec/manga-translator/actions/runs/52415651436
Artifact `moji-finetune-52415651436` (725,039,785 B). Eval files extracted
by HTTP range (full zip exceeds VM /tmp + workspace quota); weights stay in
GitHub artifact. best == last ONNX md5 `7677c9aa03dfaec29fb34ade485063d3`.
Train actually 1 epoch / 158.5m (log: max_epochs=1), val EMA mAP50 0.6519,
mAP50:95 0.4099. Thresholds pre-registered from val234: cand 0.45, orig 0.40.
Val AP50~ cand 0.6526 vs orig 0.1501; AP50:95~ 0.4085 vs 0.0647
(orig 5-class scored as 1-class tight text, so val gap is partly label-space).

Audit371 sliced (same rig):
- cand: matched 120/371, covered 220, preds 335, precision 0.3582,
  SFX matched/covered 32/62 of 89, dialogue 56/100 of 130,
  single/small 0/13, area_ratio median 1.214, unseen_fp 215,
  CPU 3828.7 ms/page (forward median 318.1 ms)
- orig: matched 88/371, covered 261, preds 462, precision 0.1905,
  SFX 38/63, dialogue 5/124, single/small 1/13, area median 1.023,
  unseen_fp 374, CPU 3800.9 ms/page
Audit371 whole-page: cand matched 9, covered 67, precision 0.1552,
SFX 3/8, dialogue 4/42, single/small 0/13, CPU 338.4 ms/page;
orig matched 16, covered 111, precision 0.1333, CPU 330.1 ms/page.
Wudang: cand sliced 6/6, whole 5/6; orig sliced 4/6, whole 2/6.
Bars: Wudang sliced/whole PASS, precision>0.174 PASS,
matched>=orig sliced PASS, area median PASS, single/small>0 FAIL
=> all-bars FAIL. Verdict: fine-tune fixes tight-box geometry/dialogue/
precision/Wudang in sliced mode, but single/small still 0/13, whole-page
matched regresses 16->9, covered drops 261->220 sliced, SFX matched
38->32, and CPU ~3.83 s/page sliced is far too slow vs Kiuyha-class
detectors. Candidate only, not deployable as app detector.

## CTD Moji distill — run 52414391471 FAILURE (eval step only)
https://github.com/tuantran00541-spec/manga-translator/actions/runs/52414391471
Build success; train job failed only at step
`eval_full downstream (final checkpoint, champion paired)`:
`ModuleNotFoundError: No module named 'app'` in eval_full.py run_boxes
(import app.config). Train + val gates completed; artifacts gate/build/
train/dataset present. Gate artifact downloaded and read.
Val332 ink-mask @0.3, init microF1 0.4942 / precision 0.502 /
recall 0.4867 / ghost 0.1591 / SFX F1 0.4316:
- step1500: microF1 0.6940, precision 0.7137, recall 0.6753,
  ghost 0.1682, SFX F1 0.6867, dialogue F1 0.7254
- step2250: microF1 0.6842, precision 0.6774, recall 0.6912,
  ghost 0.1966, SFX F1 0.6550, dialogue F1 0.7174
- step3000: microF1 0.6958, precision 0.6760, recall 0.7168,
  ghost 0.2007, SFX F1 0.6917, dialogue F1 0.7140
Vs v5clean_s1 reference microF1 0.7052 / ghost 0.1808: Moji CTD does not
beat it (best 0.6958, ghost worse at 2250/3000; step1500 ghost 0.1682
but F1 0.6940). Downstream eval_full incomplete: raw candidate rows only,
chapters/ch124/val_glow empty, no audit371/Wudang/CPU downstream numbers
for CTD. Candidate only, not deployable; rerun needs eval_full import fix
(PYTHONPATH/app package) before any downstream claim.

## Obstacles / OPEN
- Moji single/small 0/13 and whole-page regression; sliced CPU 3.83 s/page.
- CTD downstream eval missing due to import bug; no CTD audit371/Wudang/CPU.
- Full Moji artifact 725 MB not stored locally (quota); eval extracted to
  dl-ft-eval/, CTD gate to dl-ctd-gate/ beside this report.
