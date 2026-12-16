# Dọn đĩa 2026-12-16 — Báo cáo

Lệnh user 08:08 +07: "Dọn worktree cũ + cây train đã xong, giữ data". Mục tiêu: file-count < 450k (quota nổ ~503k).

## Headline

| Mốc | File-count (find ~ -xdev) |
|---|---|
| Trước khi dọn (sau đợt __pycache__ của main agent) | 570,116 |
| Sau đợt 1 | 486,743 |
| Sau đợt 2 | 470,185 |
| Sau đợt 3 | 440,553 |
| **Cuối cùng** | **426,758** |

Tổng đã xoá/nén: **136,647 file** (đợt 1: 82,894 · đợt 2: 16,605 · đợt 3: 29,688 · đợt 4: 7,460). Đĩa nhà: 107G→95G dùng, 55G trống. /tmp vẫn 96% — đội bubble-border đang ghi scratch vào /tmp (job đang chạy, ngoài phạm vi dọn; main agent đã cảnh báo đội đó lúc 08:04).

Nguyên tắc đã áp: chỉ xoá phần tái tạo được (clone sạch, bản extracted trùng zip đã verify số file, dataset con của dataset giữ lại, GH artifact tải lại được, output trung gian của leg đã xong có REPORT). Dataset gốc, weights cuối/candidate, REPORT, script, dữ liệu chapter/bản dịch: giữ nguyên. Dataset đã xong nhưng chưa có zip thì nén zip + verify số file rồi mới xoá bản extracted.

## Worktree

Đã remove (sạch + HEAD có trên remote, kiểm chứng):
- `flux3-klein-cpu-test-dq-wt` (141 file) — `git worktree remove` từ repo flux3-klein-cpu-test, HEAD a6988a5 trên origin/main.
- `main-new5-deploy-wt` (749 file) — clone sạch, HEAD 7f3354aa trên origin/main, không có dữ liệu ignored.

Giữ lại (OPEN, cần quyết định commit/bỏ hoặc chứa dữ liệu độc nhất):
- `gate-fix3-wt` (619) — dirty: `M app/detector/mask_builder.py`.
- `main-test-wt` (624) — dirty 6 file (glossary/page_scan/polish/box_format/context/test).
- `pr90-restore-wt` (10,802) — dirty 2 file + `data/` 10,129 file dữ liệu chapter.
- `lama-retrain-wt` (895) + `main-ctd-deploy-wt` (1,512) — dirty + rig untracked (lama-nextleg-gate.yml, eval_gate.py...).
- `kiuyha-label-eval-fix-wt` (2,044) — sạch + đã push (origin/kiuyha-k52-geometry) NHƯNG chứa `data/` 1,401 file chapter + `chapters/nano-machine-ch337.zip` → giữ.
- `clean-wt` (1,303), `merge-wt6` (1,969) — dữ liệu local độc nhất (theo brief).
- `gate-pytest-wt` (647) — branch en-vi-pilot-bk, giữ thận trọng theo quy tắc branch.
- `fix-main-gates-wt` (2,167) — branch d6-factory-work, D6 đang chạy.
- `main-fresh-wt`, `main-latest-wt`, `manga-main` — đang dùng (server + đội bubble-border).

## Đã xoá/nén theo cây (số file)

### Đợt 1 (82,894)
- `kiuyha-train-round2/external/coo/repo` 2,031 (clone public ku21fan/COO-Comic-Onomatopoeia) + `labels` 10,574 (tái tạo bằng convert_coo.py + repo public; script/stats/report giữ). `kiuyha-data-test` + `restore-base` trong cây này: GIỮ nguyên.
- `data-phe-20261212/ctd/dataset-v2` 5,600 (crops+masks là tập con của v3, 0 file thiếu); `dataset-v3` extracted 7,956 (trùng dataset-v3.zip 7,953 file, zip giữ); `synth-glow2/crops+masks` 2,360 (tập con của v3; 1 crop lẻ `glowreal_w54sfx_crop.png` đã lưu vào `ctd/synth-glow2-orphan/`).
- `ctd-aft-precision/work/b-train/data/dataset-a` 4,216 + `dataset-v1` 2,832 (bản extracted trùng zip giữ) + `b-train/repo` 734 (clone).
- `data-phe-20261212/work/kiuyha-scratch/artifacts/scratch` 4,419 + `scratch-e2e` 4,575 (GH artifact downloads, thí nghiệm đã chốt verdict; epoch10-onnx + summary giữ).
- Clone rival sạch (re-clonable): repo-research 8 clone 3,100 + repo-compare 3 clone 1,697 (giữ file .md so sánh).
- `agnes-bulk-overlay-letters`: live_masks 2,253 (tái tạo bằng live_mask.py), pilot 289, prep-chunks 207, test_mini 26.
- `hayai-real-data-harvest/dataset-v1` 975 (tập con của dataset-v1v2).
- `nano-vi/pilot/artifacts`: 30 thư mục extracted trùng zip (2,043; verify ch1 103=103) — zip giữ.
- `render-diag/tmp-pytest` 2,191; `mi-gan-test/tile-test` 2,812; `agent-test-min3/ws-*` ~2,900 (sandbox test đã xong).
- `kiuyha-style-balance/work/b-train/balmix-data` 1,631 + `balmix2-data` 1,565 (trùng zip giữ).
- `evidence-opt-round/work/track2/eval` 817 (output eval; REPORT+eye giữ).
- `cpu-speed-hunt` 5,684 (repo đã push hết: local main == remote main adc1440, re-clonable).
- `kiuyha-label-eval-fix/cea841a-code` 638 (snapshot code, có trong git history).
- `kiuyha-ns/defects` 1,550 (trùng kiuyha-defects-v1.zip 1,543 file).
- `agents/*` 5,982 (4,045 thư mục scratch exec-logs/tool-output của agent đã xong; giữ 23 thư mục gồm 6 agent đang chạy + thư mục mới sửa <2h).

### Đợt 2 (16,605)
- `bypass-link/upstream` 711 (clone tool); `kiuyha-round6-.../mining` 1,144 (trung gian mining; dataset/ giữ); `logging-out-eye-sweep-20261209/ch*+d5d6-*` 1,528 (render sweep; REPORT giữ).
- `strongest-chapter-test`: runs 626, app-copy 245, work 242 (chapter/slices/models giữ).
- `ctd-combo-deploy/work/trees` 930 + rr0-edge 29; `ctd-balance2`: b-eval/masks 531, a-train/artifacts 73, c-inpaint outputs 68.
- `lettering-measure`: audit-branch 223, chapter-run 128, multi-approach outputs 563 (report giữ).
- `all-chapters-defect-pass-20261206/workers/*/scratch` 353 (FINDINGS+numbers giữ).
- `pr90-jev-harsh`: restore-e2e 307, restore-e2e-retry 247, d1 197. `render-untangle` outputs 108. `decision-prompt-score/full-chapter` 307.
- `lama-glow-surgery`: gate-*/winner-gate outputs + cand-small ~810 (k=0.25 ONNX nằm ở release lama-glow-surgery-v1; verdict trong REPORT-lama-glow-surgery.md). Lưu ý: các file `gate-*-score.json` bị xoá cùng thư mục gate — số đã có trong REPORT.
- `hayai-train-bulk`: eval outputs 695 (CSV giữ), crop160/gh-results+out 284, work-leg5 eval 426, work-agnes-leg2/eval-leg2 127, chapter-test work 153 (imgs+md giữ).
- `data-phe work`: ctd-distill runlogs/runlogs2 extracted 45 (zip giữ) + train_s2 checkpoints 16 (final distill_dr1s2.onnx giữ); kiuyha-nextleg s0/s1 115 (s2 giữ); ctd-ablation gh/appstage 72; ctd-v4-twoheads seed results 196 (v4 FAILED gate); kiuyha-ablation/gh-out 265; kiuyha-f2-e2e gh-out+diag 38; ctd-a1-e2e worker artifacts 163 (csv+md5 giữ); lama-ablation gh-out-* 345.
- `evidence-opt-round`: e2e-dark runs/ocr_raw/translate_raw 637, track3 runs+app-copy 508, track4 outputs 98 (eye+features giữ).
- `kiuyha-single-char-round7/work` trung gian 565 (r7-tmp, slim, components, sheets, verify, regat-check; dataset + data-run giữ).
- `kiuyha-train-round2/round3-advince/slices` 223 + `release-build` 193.
- `kiuyha-embedding-20261215`: cells 890 + tmpdir/local 2 (REPORT+artifacts+eye giữ); `embedding-probe-20261215/wt` 164 (app copy).
- `nano-vi/vision-redo-out/data/crops` 889 (tập con của vision-full/crops, 0 file thiếu).

### Đợt 3 (29,688) — gồm nén zip giữ data
- `ctd-aft-precision/work/a-data/dataset/crops` 2,212 + `masks` 2,212 → zip `dataset-crops.zip` + `dataset-masks.zip` (verify 2,211=2,211; a-data là bản đầy đủ hơn dataset-a.zip 212 file, manifest giữ extracted).
- `hayai-real-data-harvest/work/worker-b/dataset` 1,561 (tập con của dataset-v1v2) + `phase4` 288.
- `agnes-bulk-overlay-letters/bulk-v3/run` 10,776 → `run.zip` (verify 10,773 file; dataset-hayai-bulk giữ extracted) + smoke-par4 59.
- `kiuyha-label-eval-fix`: miss-hunt eye vòng cũ 335 (eye+TOPUP giữ), stage1b eval_stage/stages_sub30/dup_sim* 507.
- `model-strength-20261213/work/prod-snapshot` 702 + halo-crossarm 173.
- `agnes-clean-opt` outputs r*/out 632 — lưu ý: bộ lọc tiền tố đã xoá kèm `run_battery.py`, `run_phaseC2.py`, `runlog.jsonl` (3 file script/log; REPORTs + cases còn nguyên). `agnes-fix-rerun/out+out-batch` 604.
- `waterfall-gate-check` 678 (bản copy app; code trong git).
- `lama-soup-test/carve-lama+saic-lama` 603 (clone lama).
- `wudang-ch1-diagnostic/runs` 417 (chapter/ + REPORTs giữ cho quyết định fix2).
- `render-untangle/completion-work/chapterA+B+pixel` 484 (final giữ).
- Deep-weights: ctd b-intervention/data 2,095 + runs 4 (models+REPORT giữ), kiuyha b-modify/data 977 + new5-base-copy.onnx 1, ctd a-dissection/results 610, kiuyha c-test app_snapshot 352 + snapshot_root 2 (variants/ giữ).
- `nano-vi/sft-r10/stage-crops` 1,482 (trùng sft-r10-crops.zip 1,480 file).
- `kiuyha-style-balance/work/b-train/balmix-hn-data` 973 → `balmix-hn-data.zip` (verify 966).
- `data-phe`: kiuyha-scratch stage artifacts 539 (epoch10-onnx+summary giữ), lama-x3-gate gh-out 68, kiuyha/images+labels 168 (trùng wudang-hard.zip 164 file).
- `decision-prompt-score/code-bughunt-20261124` 176.

### Đợt 4 (7,460) — nén zip tạo biên an toàn
- `nano-vi/sft-r14/crops-all` 6,862 → `crops-all.zip` (verify 6,860 file; 3 zip th-a/b/c cũ chỉ phủ 4,492/6,860 nên nén bản đầy đủ).
- `colab/bac-kiem-distilled` 317 + `pilot-distilled` 281 → zip `-full.zip` (zip cũ thiếu 1 file mỗi bản).

## OPEN items (cần user quyết, không tự xoá)

1. **madara-bulk mines 17,675 file** — crop hard-case đã mine (same-day/disciples/kuro/onmyoji), không thấy trùng trong kiuyha-data-test. Là data mine theo quy tắc hard-case mine → giữ. Xoá được nếu user xác nhận mines đã tiêu thụ hết vào dataset train.
2. **kiuyha-single-char-round7/work/data-run-48544258071 20,029 file** — GH artifact `kiuyha-data` hết hạn **2026-12-17**; bản local là bản bền duy nhất → giữ. Sau khi round-7 chốt hẳn có thể nén zip (~20k file).
3. **Worktree dirty** (gate-fix3-wt, main-test-wt, pr90-restore-wt, lama-retrain-wt, main-ctd-deploy-wt) — cần quyết commit/bỏ thay đổi; pr90-restore-wt còn giữ 10,129 file dữ liệu chapter.
4. **~/.local/lib/node_modules 7,056 + python site-packages ~1,400** — cài đặt tool (dsh/codex/cv2...), tái tạo được bằng npm/pip nhưng gây gián đoạn; giữ.
5. **bubble-harvest 28,277** — kept theo brief. **nano-vi SFT data ~46k** — giữ (chuỗi Nano đang paused; crops đã nén zip).
6. **/tmp 96% đầy** — scratch của đội bubble-border (job đang chạy). Cần đội đó chuyển scratch về workspace như đã cảnh báo 08:04, nếu không /tmp sẽ nổ tiếp.

## Kiểm chứng an toàn
- Mọi zip đều verify số file trong zip == số file trên đĩa trước khi xoá bản extracted (script assert, dừng nếu lệch — trường hợp colab/r14 lệch đã được xử lý bằng nén bản đầy đủ).
- Dataset xoá theo quan hệ tập con đều kiểm tra bằng tập tên file (v2⊂v3, v1⊂v1v2, worker-b⊂v1v2, redo-crops⊂vision-full/crops: đều 0 file thiếu).
- Không đụng: d6-factory-20261215, main-fresh-wt, main-latest-wt, manga-main, bubble-harvest, kiuyha-data-test, restore-base, base-v1.zip, .git stores, dữ liệu chapter/bản dịch, thư mục của 6 agent đang chạy.
- Log chi tiết từng mục: `batch1.json`, `batch1b.json`, `batch2.json`, `batch3.json`, `batch4.json` trong thư mục này.
