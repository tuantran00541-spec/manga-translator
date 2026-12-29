# Moji RF-DETR → Kiuyha distillation — implement + dispatch (2026-12-28)

**HEADLINE: ĐÃ DISPATCH trên GitHub Actions, candidate only, không train VM, không repo mới, không đụng main/deploy. Run `52328281888` (https://github.com/tuantran00541-spec/manga-translator/actions/runs/52328281888), branch `exp/moji-kiuyha-distill-20261228`, commit `7138bc268292a883a04986b582393fe898081b1e` (parent `f939e53b`, base main `25cd5b8ea`). Label 8 shard đang chạy lúc viết; merge stats gate + train 3 seed nằm cùng workflow, train chỉ chạy nếu gate PASS. Số added/SFX/single-small + eval audit371/Wudang + CPU timing là OPEN chờ run — chưa có số thì chưa kết luận candidate.**

## Thiết kế (theo đúng contract teacher)

- Moji sliced coverage 61/90, SFX 12/26, dialogue 2/20, precision 0.174, single/small 0/13 → Moji chỉ đề xuất ROI, **box container thô cấm vào train**. Label train = tight bbox của CTD letter-mask ink (prob > 0.30, knob app `mask.ink_threshold`) trong ROI, trừ ink thuộc nhãn cũ; bubble/box ROI mà tight_ratio > 0.95 (không siết được) bị loại; solid-fill density > 0.85 / rỗng < 0.03 bị loại.
- Teacher: `adambarbato/moji-detect-rfdetr` model.onnx, Apache-2.0, tải từ HuggingFace trên runner, verify sha256 `54f73a1424c4e8a1bc1b31b88fe11f50de1cab87af54f43452e78fa4b48e18f1` (khớp SHA256SUMS vòng test 2026-12-27). Sliced: window `max(900, W*4/3)`, overlap 25%, NMS class-agnostic 0.60 (rig cũ). Threshold chặt hơn recommended 0.25 vì precision 0.174: sfx 0.35 / free 0.40 / bubble 0.45 / box 0.45 / diegetic 0.60.
- Dataset base: `kiuyha-sfx-hard-v4-geo-clean` / `sfx-hard-geo-v4-clean.zip` (516.563.600 B, md5 `e78ca8f463d80e6e9781cf4d22099ea2`, train 4.574 / val 234, geo clean, chapter-disjoint đã validate ở SFX-DATA-V4). Không dùng mix hardcase×4 làm base vì oversample ×4 đã hại (run 51909037395 S4 112/SFX 19). Dataset là crop quanh box, 1 class `0: text`; Moji class chỉ để lọc/stats/priority.
- Chỉ teacher trên **train**; guard loại filename chứa audit/wudang/`7031f67e`/`68c64ed5` (unseen) và chapter thuộc val. Val không đụng (merge assert val_modified=false, apply assert val count nguyên).
- Dedup: tight box IoU ≥ 0.50 vs nhãn cũ / vs candidate đã giữ thì loại; ink của nhãn cũ bị trừ trước khi cluster nên ROI container quanh dialogue cũ không sinh duplicate.
- Cap: Moji positives ≤ 30% tổng positives cuối (`added ≤ 0.30/0.70 × old`), ≤ 3/image, ≤ 15% cap/chapter; priority = conf × class weight (sfx 1.2, free 1.1, diegetic 0.8) × bonus single/small (≤64px: 1.3).
- Hard negatives: ROI conf ≥ 0.55 mà CTD ink_frac < 0.003, ≥ 96×96, không phủ nhãn cũ → crop background label rỗng, cap ≤ 8% train images (≤ 200), ≤ 1/image.
- Stats gate trước train (merge job, fail = train không chạy): teacher xử lý ≥ 98% train, added ≥ 80, added SFX ≥ 20, ratio ≤ 30%, leak chapter/filename/content-hash train↔val = 0. Stats đầy đủ counts/class/SFX/single-small/split/leak ghi `stats.json`/`stats.md` trong artifact `moji-delta-52328281888` + step summary; overlay mẫu 24 ảnh (xanh = nhãn cũ, vàng = ROI Moji, đỏ = tight box) trong `delta/overlays/`.
- Train candidate: 3 seed song song, recipe kiuyha-sfx-train (start new5-start.pt md5-checked, freeze=2, lr0 0.0003, eiou, imgsz 1280, batch 2, complex aug), epochs 5 (5×4.574 ≈ image-epochs của mix run 10×2.476), warmup 1. Export best+last ONNX, embedded eval audit371 S0/S4 + Wudang gate + body metrics, control NEW5 ở moji-s0-best, CPU timing raw forward 1280² 4 thread (best+last) trong artifact `moji-train-moji-s{0,1,2}-52328281888`.

## File / commit

- `.github/workflows/kiuyha-moji-distill.yml` (name: `Kiuyha Moji distill train`), `tools/moji-distill/distill.py` (shard/merge/apply/timing/selftest), `tools/moji-distill/README.md` — chỉ 3 file, branch riêng, main nguyên `25cd5b8ea`.
- Commit identity: Muse Agent <muse-agent@manga-translator.local>.
- `workflow_dispatch` không đăng ký được từ branch (GitHub đòi workflow file trên default branch; dispatch thử trả 404 "not found on the default branch") và main cấm đụng → workflow thêm push trigger đúng branch experiment + paths; push commit `7138bc26` là dispatch. Inputs có fallback `|| 5` / `|| 1` cho push event.
- Selftest local VM: PASS phần pure (IoU/cover/cap/chapter); tighten chạy trong runner ở bước install (cv2 có mặt) trước khi label.

## Watchdog

- Run: 52328281888 — https://github.com/tuantran00541-spec/manga-translator/actions/runs/52328281888 — tạo 2026-12-28T15:40:20Z, event push, branch exp/moji-kiuyha-distill-20261228.
- 15:42Z: 8/8 label shard in_progress, đã qua checkout/deps/fetch (dataset md5 + Moji sha256 verify trong bước fetch) và vào bước teacher.
- Trạng thái merge/train + số stats/eval: cập nhật khi run tiến triển; artifact delta chứa stats/overlay kể cả khi gate FAIL (upload if: always).

## Obstacles / OPEN

1. **Quota đĩa VM chạm trần file-count**: checkout worktree sạch có sẵn (quant-sweep wt, dirty=0) fail `index.lock: Disk quota exceeded`; night4b-wt đang bị agent khác sửa dở (3 file UI dirty lúc 22:34 +07) nên không đụng; merge-wt6 giữ data duy nhất theo AGENTS.md. Giải pháp: viết file ở /tmp, commit qua GitHub Git Data API (blob/tree/commit/ref) lên branch trong repo hiện có — không worktree mới, không repo mới. Report này cũng phải chờ quota để ghi vào `~/workspace/moji-kiuyha-distill-20261228/REPORT.md` nếu ghi trực tiếp fail.
2. Cleanup-cron allowlist match theo workflow `name:` (AGENTS.md 2026-10-22): tên mới `Kiuyha Moji distill train` chưa có trong allowlist nào tôi kiểm được từ repo — nếu cron cleanup ngoài repo đang chạy, cần thêm tên này, không thì run có thể bị cancel giữa chừng.
3. Chưa biết added count/SFX/single-small thật: nếu gate FAIL (added < 80 hoặc SFX < 20) thì train không chạy, cần hạ threshold hoặc nới tighten rồi push lại branch (push trigger chạy lại toàn bộ).
4. CTD tightening dùng `models/ctd_seg.onnx` trên main (sha256 ghi trong log label); identity checkpoint của file này chưa xác định từ evidence cũ — ghi nhận, không chặn candidate.
5. Epochs 5/3 seed là lựa chọn cân bằng thời gian runner; chưa có control arm train geo-clean không-MoJi cùng recipe trong run này, nên so sánh phải dựa control NEW5 + số lịch sử (prod S4 110, candA 117, mix×4 112) — attribution MoJi yếu hơn A/B cùng base. OPEN nếu candidate hứa hẹn.
6. Single/small: Moji 0/13 ở audit, priority bonus chỉ ưu tiên box nhỏ nếu teacher bắt được; kỳ vọng chính là SFX/coverage, không hứa single/small.

## Interim update 2026-12-28 15:48Z (22:48 +07)

- Label: 2/8 shard completed success (shard 1, 7), 6 in_progress. Chưa có merge stats — số added/SFX/single-small chưa verify, không suy từ shard lẻ.
- Watchdog plan: poll run/jobs mỗi ~2 phút tới khi 8/8 label xong → merge job chạy stats gate → đọc `stats.md` từ artifact `moji-delta-52328281888` (upload kể cả gate FAIL) + overlay mẫu → cập nhật report này với số thật; nếu label/merge lỗi rõ thì ghi step lỗi + log trích và dừng ở đó (không tự dispatch lại vòng 2 khi chưa rõ nguyên nhân). Train 3 seed (~vài giờ) không chờ trong lượt báo đầu; trạng thái train ghi run link + job status để parent/user theo dõi tiếp.
- Dataset stats dự kiến (gate): train 4.574 / val 234, teacher processed ≥ 98% train (≥ 4.483 ảnh), added ≥ 80 và ≤ 30% positives cuối, added SFX ≥ 20, hard negatives ≤ 200, leak chapter/filename/hash = 0, overlay 24 ảnh.

## V1 stats verified → POISON, train cancelled (2026-12-28 ~15:58Z)

Merge v1 PASS gate cũ nhưng eye-check overlay FAIL: red tight box phần lớn là fragment ink tí hon ở mép nhãn cũ, không phải tight text box.

- Base train/val 4.574/234, old positives train 8.309 / val 347; teacher processed 4.574/4.574, ROIs 10.382, pos raw 7.848 → dedup 7.629.
- Added 3.561 = chạm cap 30,0%; class sfx 596 / free 386 / bubble 2.383 / box 164 / diegetic 32; size single_small 2.439, small 394, medium 334, large 394; w/h median 28×27, maxdim≤32: 1.747/3.561 (49%), tight_ratio median 0.0111 (p25 0.0022).
- Hard negatives 108/200; leak chapter/filename/hash = 0, val không đổi. Leak sạch nhưng label poison.
- Nguyên nhân: cluster kernel nhỏ (5–25 theo median component height) vỡ chữ thành stroke/word fragment; dedup chỉ chặn IoU≥0,35/cover(old,candidate)≥0,5 nên fragment ink tràn ngoài box cũ lọt; priority bonus box nhỏ đẩy fragment lên đầu cap.
- Hành động: cancel run 52328281888 khi train 3 seed vừa vào bước train — cả 3 train job `cancelled`, không candidate nào sinh ra. Bằng chứng: `overlays-v1-cancelled/` (3 mẫu), `stats-v1-cancelled.json`, overlay-contact của coordinator.

## V2 anti-fragment (commit 1a45c9d, run 52331336603)

- Cluster kernel scale theo ROI: `clamp(ROI_min/10, 15, 45)` để gom letter/word/line thành cụm chữ.
- Reject fragment: w<20 hoặc h<20, area<600, ink_px<120, density<0,04, tight_ratio<0,03; reject mọi candidate chạm nhãn cũ mở rộng 10px; component ink của nhãn cũ trừ với ngưỡng cover>0,30, centroid mở rộng 6px.
- Priority bỏ bonus box nhỏ (bonus chỉ 32–160px); cap hạ 30% → **15% positives cuối** (≤1.466), ≤2/image, chapter cap 10% cap.
- Stats gate mới trước train: tight_ratio median ≥0,05, fragment share (maxdim≤32) ≤15%, w/h median ≥24 — v1 (0,011 / 49% / 28×27) sẽ FAIL gate này ở tight_ratio+fragment. Overlay sample stratified random thay top-priority.
- Run v2: https://github.com/tuantran00541-spec/manga-translator/actions/runs/52331336603 (push 15:57:30Z). Watchdog: chờ label 8 shard + merge stats, tải delta artifact, eye-check overlay v2; overlay còn fragment thì cancel train ngay như v1, không để train dài trên label chưa duyệt mắt.

## V2 stats + V3 purple watermark filter (watchdog 2026-12-28 16:28Z / 23:28 +07)

- V2 stats verified (`stats-v2.json/.md`): added 1.466 = cap 15,0%; class sfx 220 / free 256 / bubble 838 / box 128 / diegetic 24; single/small 155, small 372, medium 437, large 502; tight_ratio median 0,3186, w/h median 164×87, fragment share (maxdim≤32) 0,89%; hard negatives 128; leak chapter/filename/hash = 0, val không đổi. Gate anti-fragment PASS rõ (v1: tight_ratio 0,011 / fragment 49%).
- V2 run 52331336603 `completed/cancelled` (updated 16:12:14Z) — train bị cancel để lên v3 lọc purple watermark (theo title v3), không candidate từ v2.
- V3 run 52334016600 (https://github.com/tuantran00541-spec/manga-translator/actions/runs/52334016600), commit `5e509cd2`, push 16:12:14Z, `in_progress` lúc watchdog check 16:28Z.
- Label v3: 7/8 shard `completed/success` (0,2,3,4,5,6,7 xong 16:17–16:25Z); shard 1 `in_progress` kẹt ở step `actions/checkout@v4` từ 16:12:22Z (~16 phút, các shard khác checkout xong trong ~1 phút) — dấu hiệu runner/checkout stall, chưa fail. Merge/stats gate/train chưa start (chưa có job merge trong run).
- OPEN: chờ shard 1 xong/timeout → merge stats gate v3 → tải artifact `moji-delta-52334016600`, eye-check overlay (purple watermark còn lọt không) trước khi tin train; eval audit371/Wudang/CPU vẫn chưa có số, candidate only, không deploy/main.

## V2 stats + overlay eye-gate → cancel tiếp vì watermark (run 52331336603)

- Stats v2: pos raw 2.429 → dedup 2.305; added 1.466 = cap 15,0%; class sfx 220 / free 256 / bubble 838 / box 128 / diegetic 24; size single_small 155, small 372, medium 437, large 502; tight_ratio median 0,3186; w/h median 164×87; fragment share 0,89%; HN 128; leak 0. Anti-fragment gate PASS thật.
- Eye-check contact 24 overlay stratified: đa số red box là tight text thật bị nhãn cũ sót (dialogue "THIS PILLAR?", "SURE... THE CERTIFICATION", system box, title) — clustering đã đúng. Nhưng ~3/24 là watermark ASURASCANS/"Read at" (role-noise mà dataset v4 đã lọc purple-frac, loại 334), 1 FP art chainmail, vài box cụt mép crop.
- Hành động: cancel v2 train, thêm filter purple-frac > 0,30 (HSV H125–165, S>70, V>40 — đúng rule đo của SFX-DATA-V4) vào shard, đếm `rejected_purple_watermark`. Commit `5e509cd`, run v3 `52334016600` https://github.com/tuantran00541-spec/manga-translator/actions/runs/52334016600 (push 16:12:14Z).
- Watchdog v3: chờ label+merge, verify stats (kỳ vọng added vẫn chạm cap 1.466 vì raw 2.305 > cap, class mix đổi nhẹ) + eye overlay không còn watermark tím; đạt thì để train 3 seed chạy, báo trạng thái train + OPEN eval/timing, không chờ 4–5h.

## V3 stats + overlay verified → train đang chạy (run 52334016600)

- Label 8/8 success (shard 1 chậm nhất ~25 phút), merge success, stats gate PASS, train moji-s0/s1/s2 in_progress.
- Teacher processed 4.574/4.574, ROIs 10.382, pos raw 2.272 → dedup 2.169; **rejected_purple_watermark 157**.
- Added **1.466 = 15,0% positives cuối** (cap 1.466, dưới trần 30%); class sfx 221 / free 258 / bubble 850 / box 101 / diegetic 36; size single_small 163, small 375, medium 423, large 505; SFX 221.
- tight_ratio median 0,3164; w/h median 161×90; fragment share 0,95%; hard negatives 128/200; leak chapter/filename/content-hash = 0; val 234 ảnh / 347 positives không đổi.
- Eye-check contact 24 overlay stratified v3: không còn watermark tím; red box đa số tight text thật nhãn cũ sót (dialogue, system, SFX "GLANCE"), còn ít box cụt mép crop + 1 FP nhỏ ở đuôi bubble — chấp nhận cho candidate cap 15%.
- Train: 3 seed, epochs 5, freeze=2, eiou, imgsz1280, batch2, complex aug, start new5; embedded eval audit371 S0/S4 + Wudang + body metrics + CPU timing trong cùng run. Artifact: `moji-delta-52334016600`, `moji-train-moji-s{0,1,2}-52334016600`.
- OPEN: kết quả train/eval/timing chờ run xong (không chờ 4–5h trong lượt này); candidate only, không deploy/main; attribution yếu vì không có control arm geo-clean không-MoJi cùng recipe; cleanup-cron allowlist cần tên `Kiuyha Moji distill train` nếu cron ngoài repo đang chạy.

## Watchdog 2026-12-29 01:28 +07 (18:28Z)

- Run mới nhất trên branch vẫn `52334016600` v3, `in_progress`, commit `5e509cd2`. Label 8/8 success, merge success; train moji-s0/s1/s2 đều `in_progress` ở step "Train candidate" từ 16:39Z (~1h49), export ONNX/CPU timing + embedded eval audit371/Wudang còn pending — chưa có artifact train/eval để đọc, chưa có số mới. Candidate only, không deploy/main. Watchdog giữ nguyên chờ run xong/lỗi.

## Watchdog 2026-12-29 03:28 +07 (20:28Z)

- Run mới nhất trên branch vẫn `52334016600` v3, `in_progress`, commit `5e509cd2`. Label 8/8 success, merge success; train moji-s0/s1/s2 đều `in_progress` ở step "Train candidate" từ 16:38Z (~3h50), export ONNX/CPU timing + embedded eval audit371/Wudang còn pending — artifact hiện có chỉ shard + `moji-delta-52334016600`, chưa có artifact train/eval, chưa có số mới. Candidate only, không deploy/main. Watchdog giữ nguyên chờ run xong/lỗi.

## Watchdog 2026-12-29 03:58 +07 (20:58Z) — s0 xong, s1/s2 còn train

- Run mới nhất trên branch vẫn `52334016600` v3, `in_progress`, commit `5e509cd2`. Label 8/8 + merge success (stats v3 ở mục trên: added 1.466 = 15,0%, SFX 221, single_small 163, leak 0, overlay không còn watermark tím).
- **Thay đổi đáng kể: train moji-s0 `completed/success` 20:40:35Z** (bắt đầu 16:38:43Z, ~4h02); moji-s1 + moji-s2 vẫn `in_progress` ở step "Train candidate" từ 16:38:44Z (~4h22 lúc check 21:00Z). Artifact `moji-train-moji-s0-52334016600` (26.990.715 B) đã tải về `/tmp/moji-s0-52334016600` để đọc (ghi vào workspace fail `Disk quota exceeded` khi tạo thư mục mới — quota file-count VM; artifact gốc vẫn trên GitHub).
- s0 eval thật (audit371, conf 0.45, aux=on; best và last cho số **giống hệt nhau**, best epoch 5/5 mAP50 0,59449 / mAP50-95 0,33331; best.onnx md5 `0b01e1246c7ece42bbe98d87669f2692`, last.onnx md5 `5dbbe3ff013afe194dbe2abe5e445ed8`):
  - S0 raw recall **122/371** (bar ≥129 FAIL; control NEW5 cùng rig 117 → +5), S4 app recall **112/371** (bar ≥112 PASS; control 110 → +2), S4 covered 237/371, S4 boxes 387.
  - single/small S4 **0/13** FAIL, S0 1/13 FAIL; SFX S4 **18** (bar ≥22 FAIL); dialogue S4 **56** (bar ≥54 PASS); S4 precision **0,2894** (bar ≥0,336 FAIL).
  - Wudang gate IoU≥0.5 **2/6** (bar ≥5/6 FAIL; baseline new5/k2dark-s2 đều 4/6), gate meanIoU 0,436, shout IoU [0,506, 0,061], signed area err mean 3,374 (shout 8,191 — box shout `B-BROTHER!!` phình area ×16,4). Body metrics: S0 body 73/371, S4 body 71/371, Wudang v2-fixed 2/6 meanIoU 0,412.
  - CPU timing raw forward 1280² 4 thread (runner): best mean 117,3ms / median 117,0ms, last mean 116,5ms / median 116,1ms (n=10 dummy).
- Đọc s0: recall nhích +5 S0/+2 S4 so control nhưng SFX/single-small/precision/Wudang đều dưới bar — **chưa deployable, candidate only, không deploy/main**. Chờ s1/s2 xong mới kết luận 3 seed (variance seed có thể đổi SFX/Wudang); watchdog giữ nguyên, chưa tắt.

## Watchdog 2026-12-29 04:28 +07 (21:28Z)

- Run mới nhất trên branch vẫn `52334016600` v3, `in_progress`, commit `5e509cd2`. Label 8/8 + merge success; train moji-s0 `completed/success` 20:40:35Z (số eval ở mục 03:58), moji-s1 + moji-s2 vẫn `in_progress` ở step "Train candidate" từ 16:38:44Z (~4h50, lâu hơn s0 ~4h02 — runner chậm hơn, chưa fail). Artifact hiện có vẫn chỉ shard + `moji-delta-52334016600` + `moji-train-moji-s0-52334016600`, chưa có artifact s1/s2/eval mới. Candidate only, không deploy/main. Watchdog giữ nguyên chờ s1/s2 xong/lỗi.

## Watchdog FINAL 2026-12-29 05:28–05:40 +07 (22:28–22:40Z) — run kết thúc cancelled do timeout 360 phút, s1-best có eval, s2 mất

- Run mới nhất trên branch vẫn `52334016600` v3, commit `5e509cd2`. Lúc check 22:28Z: label 8/8 + merge success, moji-s0 success, moji-s1/s2 còn train ~5h50; workflow train `timeout-minutes: 360` nên mốc hủy ~22:38Z. Chờ xác nhận: run `completed/cancelled` 22:39:02Z, cả s1 và s2 job `cancelled` 22:39:01Z. Không phải lỗi code/label — runner s1/s2 chậm hơn s0 (~4h02) và chạm trần job.
- Stats/overlay v3 (đã verify mục trên, không đổi): teacher 4.574/4.574, added 1.466 = 15,0% positives cuối, class sfx 221 / free 258 / bubble 850 / box 101 / diegetic 36, single_small 163, tight_ratio median 0,3164, fragment 0,95%, rejected_purple_watermark 157, hard negatives 128, leak chapter/filename/hash = 0, val không đổi; overlay 24 stratified không còn watermark tím.
- **moji-s0** (success 20:40:35Z, số đầy đủ mục 03:58): S0 122/371 FAIL bar 129 (control NEW5 117), S4 112/371 PASS bar 112 (control 110), single/small S4 0/13, SFX S4 18 FAIL 22, dialogue 56 PASS, precision 0,2894 FAIL 0,336, Wudang 2/6 FAIL 5/6 (baseline 4/6), CPU best mean 117,3ms / last 116,5ms.
- **moji-s1**: train đủ 5/5 epoch (5,817 giờ, best epoch 5 mAP50 0,60917 / mAP50-95 0,34647), export best+last ONNX xong (best md5 `3727ab2f1c7b23a60fd471a3ec35cf76`, last `def3a00983efb41e0a5bb29ef475e96c`), artifact `moji-train-moji-s1-52334016600` 26.966.476 B đã tải + đọc. Eval **best hoàn chỉnh** (audit371 conf 0,45 aux=on, `eval-s1-best.md`): S0 **126/371** FAIL 129 (control 117, +9; hơn s0 +4), S4 **104/371** FAIL 112 (control 110, −6; kém s0 −8), S0 covered 228, S4 covered 234, S4 boxes 391; single/small S4 **0/13**, S0 1/13; SFX S4 **16** FAIL 22; dialogue S4 **56** PASS 54; S4 precision **0,266** FAIL 0,336; Wudang **2/6** FAIL 5/6, meanIoU 0,362, shout IoU [0,465, 0,059], signed area err mean 4,566 (shout 8,514, `B-BROTHER!!` area ×16,9). CPU timing raw 1280² 4 thread: best mean 146,6ms/median 146,4ms, last mean 146,7ms/median 146,1ms (runner chậm hơn s0, không so trực tiếp tuyệt đối). Eval **last bị cancel giữa audit** (tới surv-002) — không có số last, không suy.
- **moji-s2**: cancelled ngay trong step Train ở epoch 5/5 (epoch 4 mAP50 0,592 / mAP50-95 0,346 trong `train-s2-partial.log`); artifact `moji-train-moji-s2-52334016600` chỉ 2.762 B = train log, **không weights/ONNX/eval**. Seed 2 mất do timeout, không kết luận được.
- **Verdict 2 seed có eval (s0+s1): KHÔNG deployable, candidate only, không deploy/main.** Cả hai đều FAIL S0 bar, SFX, single/small, precision, Wudang; chỉ dialogue PASS cả hai, S4 chỉ s0 chạm bar còn s1 dưới control. Recall S0 nhích so control (+5/+9) nhưng SFX tụt (18/16 < 22), Wudang shout phình nặng (2/6 cả hai vs baseline 4/6) — Moji delta 15% không cứu được các bệnh đích, còn làm geometry shout tệ hơn. Variance seed lớn ở S4 (112 vs 104) nên n=2 chưa đủ attribution, và thiếu control arm geo-clean không-MoJi cùng recipe (OPEN cũ).
- Watchdog: run đã kết thúc nên tắt/xóa watchdog `moji-kiuyha-distill-watchdog` sau lượt này theo contract. Muốn chạy tiếp (seed 2 lại / control arm / giảm epochs-tăng timeout) cần lệnh user riêng — không tự dispatch, không train VM, không repo mới.
