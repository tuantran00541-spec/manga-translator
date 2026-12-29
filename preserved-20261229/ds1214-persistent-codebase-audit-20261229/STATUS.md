# DS1214 persistent codebase audit — STATUS

- Bắt đầu: 2026-12-29 08:05 +07 (lệnh user qua parent)
- Model dự kiến: `deepseek/deepseek-v4.1-flash-1214-free` qua TokenRouter, reasoning MAX, `/persistent` on, full access trong workspace cô lập
- Verify remote (trước khi bị gắn cờ): `feat-project` = `75852586671fe21fc524c7f47760a30dd9678f55`, `main` = `25cd5b8eab483cae2e8eeb683d6a4782eb6046ce` — khớp brief. `~/workspace/night4b-wt` dirty đúng 6 file slash-chip đã nêu, HEAD detached `55a47caa6`; không đụng các file đó.
- Prior: `~/workspace/qwen4-read-showcase-20261229/REPORT.md` — read 7 req/cache 76,4%; persistent 38 req/cache 94,5%, sửa 4/4, verify loop 30 create intra-round.

## BLOCKER (cần user phê duyệt rõ ràng để đi tiếp)

Kết quả `git fetch origin feat-project main` bị hệ thống gắn cờ execution-risk. Theo quy tắc an toàn, worker không được tự ý checkout/chạy/test/import code từ nội dung bị gắn cờ, cũng không chạy thêm git trong repo đó, cho tới khi user xác nhận cho phép tiếp tục với repo manga-translator của chính user (export/checkout cô lập từ `758525866`, chạy harness app thật, audit full codebase) dù có cờ này.

Chưa chạy request model nào trong test này; chưa sửa code; chưa push/deploy; không chapter trả phí.

## Kế hoạch khi được duyệt

1. Export cô lập sạch từ `758525866` vào thư mục audit (không đụng night4b-wt dirty).
2. Server wrapper inject surrogate `custom.tokenrouter` như prior test, reasoning MAX, `/persistent` on, full access chỉ trong workspace cô lập.
3. Một session audit dài: phủ agent/harness, translator pipeline, detect/clean/render, project, import/export, UI/i18n, security/access, session/cache/compact/subagent/browser; repro/test nhỏ cho mỗi bug.
4. Checkpoint `checkpoints.jsonl` + `metrics.jsonl` (request/attempts/429, tool theo loại + parallel burst, prompt/completion/cached/cache-hit per-request + aggregate, latency, context growth, persistent rounds/verdict, loop).
5. Spot-check độc lập finding nặng, loại false-positive; deliver `REPORT.md` + `findings.csv` + `findings.json` + metrics + ảnh/video nếu khả thi.

## RUN 2026-12-29 (user duyệt 08:09)
- Export sạch 758525866 -> /tmp/ds1214-audit/repo (949 file, 94MB). Không đụng night4b-wt.
- Harness: AgentSession thật (session/tool/gate/persistent app) + transport wrapper surrogate custom.tokenrouter (pinned transport không qua proxy VM, như prior). Không lớp HTTP/UI vì thiếu deps server trong python hệ thống; venv manga-main dùng để import.
- /persistent on, effort xhigh (MAX app hỗ trợ; EFFORTS không có "max"), full_access trong checkout cô lập, max_output 16384, model deepseek/deepseek-v4.1-flash-1214-free TokenRouter, retry 429 backoff.
- Metrics per-request: metrics.jsonl. Log: /tmp/ds1214-audit/run.log
- Req1 400: app xhigh bi TokenRouter tu choi (must none/low/high/max). Wrapper map xhigh->max, medium->high. Day la finding that dau tien (effort mapping).
- checkpoint t~900s: reqs~58, root prompt 339558 cached 298752, findings file scaffold only, subagents running
- checkpoint t~1660s: reqs~102, findings scaffold, subagents still auditing
- checkpoint t~2440s: reqs~142 root prompt 1.09M cached 938k, findings chua ghi (subagent wave 2)
- STREAM (user 09:02): dashboard live tu metrics/log that cua run (AgentSession that, khong lop HTTP/UI server), screenshot Playwright 1280x800 jpeg q62 moi 90s vao shots/, timelapse stream-timelapse.mp4 cap nhat moi 5 shot.
- STREAM 09:04:42 +07: shots/shot-090442.jpg req_ok=164 attempts=690 429=525 cache=79.8% tools=263
- STREAM 09:06:13 +07: shots/shot-090613.jpg req_ok=170 attempts=712 429=541 cache=80.5% tools=270
- STREAM 09:07:43 +07: shots/shot-090743.jpg req_ok=176 attempts=737 429=560 cache=81.2% tools=278
- STREAM 09:09:14 +07: shots/shot-090914.jpg req_ok=184 attempts=768 429=583 cache=80.2% tools=287
- STREAM 09:10:44 +07: shots/shot-091044.jpg req_ok=188 attempts=781 429=592 cache=80.6% tools=291
- STREAM 09:12:15 +07: shots/shot-091215.jpg req_ok=194 attempts=812 429=615 cache=80.8% tools=299
- STREAM 09:13:46 +07: shots/shot-091346.jpg req_ok=201 attempts=836 429=632 cache=81.0% tools=307
- STREAM 09:15:16 +07: shots/shot-091516.jpg req_ok=206 attempts=848 429=639 cache=81.1% tools=312
- STREAM 09:16:47 +07: shots/shot-091647.jpg req_ok=211 attempts=863 429=648 cache=81.2% tools=319
- STREAM 09:18:18 +07: shots/shot-091818.jpg req_ok=218 attempts=874 429=652 cache=82.0% tools=327
- STREAM 09:19:52 +07: shots/shot-091951.jpg req_ok=223 attempts=882 429=655 cache=81.9% tools=332
- STREAM 09:21:24 +07: shots/shot-092123.jpg req_ok=229 attempts=895 429=662 cache=82.1% tools=339
- STREAM 09:22:56 +07: shots/shot-092256.jpg req_ok=235 attempts=909 429=670 cache=82.8% tools=347
- STREAM 09:24:28 +07: shots/shot-092427.jpg req_ok=241 attempts=920 429=675 cache=82.9% tools=354
- STREAM 09:25:59 +07: shots/shot-092559.jpg req_ok=246 attempts=928 429=678 cache=83.0% tools=359
- STREAM 09:27:31 +07: shots/shot-092731.jpg req_ok=252 attempts=943 429=687 cache=83.3% tools=366
- STREAM 09:29:02 +07: shots/shot-092902.jpg req_ok=257 attempts=952 429=691 cache=83.8% tools=373
- STREAM 09:30:34 +07: shots/shot-093033.jpg req_ok=262 attempts=964 429=698 cache=84.0% tools=382
- STREAM 09:32:06 +07: shots/shot-093205.jpg req_ok=263 attempts=966 429=698 cache=84.2% tools=385
- STREAM 09:33:37 +07: shots/shot-093337.jpg req_ok=264 attempts=968 429=699 cache=84.4% tools=386
- STREAM 09:35:10 +07: shots/shot-093510.jpg req_ok=265 attempts=970 429=700 cache=84.6% tools=392
- STREAM 09:36:41 +07: shots/shot-093641.jpg req_ok=266 attempts=975 429=704 cache=84.8% tools=394
- STREAM 09:38:11 +07: shots/shot-093811.jpg req_ok=266 attempts=976 429=704 cache=84.8% tools=394
- Run1 ket thuc 85.6 phut: HTTP 524 khong nam trong retry list cua wrapper -> session chet, findings chua ghi (17 dong scaffold). Resume tu session.json, retry them 52x, ep ghi findings.
- STREAM 09:38:49 +07: shots/shot-093849.jpg req_ok=266 attempts=976 429=704 cache=84.8% tools=394
- STREAM 09:40:20 +07: shots/shot-094019.jpg req_ok=266 attempts=976 429=704 cache=84.8% tools=394
- STREAM 09:41:50 +07: shots/shot-094150.jpg req_ok=268 attempts=978 429=704 cache=85.0% tools=397
- STREAM 09:43:21 +07: shots/shot-094321.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:44:52 +07: shots/shot-094452.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:46:26 +07: shots/shot-094625.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:47:59 +07: shots/shot-094758.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:49:29 +07: shots/shot-094929.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:51:02 +07: shots/shot-095102.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:52:34 +07: shots/shot-095234.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:54:07 +07: shots/shot-095407.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- STREAM 09:55:38 +07: shots/shot-095538.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- Run2 req4: 524 lap 5/7 attempts tren context 166k non-streaming. Wrapper chuyen SSE streaming (nhu app client.complete streams), resume lai tu session.json.
- STREAM 09:56:18 +07: shots/shot-095618.jpg req_ok=269 attempts=979 429=704 cache=85.2% tools=400
- VM RESET ~09:57 +07: /tmp mat sach (checkout, session.json, runner). Song: metrics.jsonl 280 dong, shots 36, stream-timelapse.mp4, STATUS. Findings chua tung ghi xong (scaffold 17 dong) -> mat context audit run1/run2.
- RECOVERY RUN: checkout lai 758525866, runner streaming SSE, session store trong workspace, ghi findings tung mang, toi da 2 subagent song song.
- STREAM 09:58:53 +07: shots/shot-095853.jpg req_ok=270 attempts=980 429=704 cache=85.2% tools=400
- STREAM 10:00:23 +07: shots/shot-100023.jpg req_ok=274 attempts=984 429=704 cache=85.1% tools=406
- STREAM 10:01:54 +07: shots/shot-100154.jpg req_ok=277 attempts=988 429=705 cache=85.1% tools=409
- STREAM 10:03:25 +07: shots/shot-100325.jpg req_ok=281 attempts=992 429=705 cache=85.2% tools=413
- STREAM 10:04:55 +07: shots/shot-100455.jpg req_ok=283 attempts=995 429=706 cache=85.3% tools=415
- STREAM 10:06:28 +07: shots/shot-100628.jpg req_ok=288 attempts=1009 429=715 cache=85.4% tools=419
- STREAM 10:07:58 +07: shots/shot-100758.jpg req_ok=290 attempts=1011 429=715 cache=85.5% tools=421
- STREAM 10:09:29 +07: shots/shot-100929.jpg req_ok=292 attempts=1015 429=717 cache=85.5% tools=424
- STREAM 10:11:02 +07: shots/shot-101102.jpg req_ok=297 attempts=1020 429=717 cache=85.7% tools=429
- STREAM 10:12:34 +07: shots/shot-101234.jpg req_ok=301 attempts=1024 429=717 cache=85.9% tools=433
- STREAM 10:14:08 +07: shots/shot-101408.jpg req_ok=305 attempts=1028 429=717 cache=86.1% tools=437
- STREAM 10:15:38 +07: shots/shot-101538.jpg req_ok=309 attempts=1032 429=717 cache=86.3% tools=441
- STREAM 10:17:09 +07: shots/shot-101709.jpg req_ok=312 attempts=1035 429=717 cache=86.4% tools=445
- STREAM 10:18:40 +07: shots/shot-101839.jpg req_ok=314 attempts=1038 429=718 cache=86.6% tools=448
- STREAM 10:20:10 +07: shots/shot-102010.jpg req_ok=316 attempts=1042 429=720 cache=86.6% tools=450
- STREAM 10:21:44 +07: shots/shot-102144.jpg req_ok=318 attempts=1044 429=720 cache=86.8% tools=452
- STREAM 10:23:14 +07: shots/shot-102314.jpg req_ok=321 attempts=1048 429=721 cache=87.0% tools=455
- STREAM 10:24:45 +07: shots/shot-102445.jpg req_ok=322 attempts=1050 429=722 cache=87.0% tools=456
- STREAM 10:26:16 +07: shots/shot-102616.jpg req_ok=325 attempts=1053 429=722 cache=87.2% tools=459
- STREAM 10:27:47 +07: shots/shot-102747.jpg req_ok=327 attempts=1055 429=722 cache=87.4% tools=462
- STREAM 10:29:20 +07: shots/shot-102920.jpg req_ok=328 attempts=1056 429=722 cache=87.4% tools=465
- STREAM 10:30:50 +07: shots/shot-103050.jpg req_ok=330 attempts=1058 429=722 cache=87.6% tools=467
- STREAM 10:32:21 +07: shots/shot-103221.jpg req_ok=332 attempts=1060 429=722 cache=87.7% tools=470
- STREAM 10:33:52 +07: shots/shot-103352.jpg req_ok=333 attempts=1061 429=722 cache=87.8% tools=471
- STREAM 10:35:23 +07: shots/shot-103523.jpg req_ok=335 attempts=1064 429=723 cache=87.9% tools=473
- STREAM 10:36:57 +07: shots/shot-103656.jpg req_ok=337 attempts=1066 429=723 cache=88.1% tools=475
- STREAM 10:38:28 +07: shots/shot-103828.jpg req_ok=339 attempts=1068 429=723 cache=88.3% tools=477
- STREAM 10:39:59 +07: shots/shot-103959.jpg req_ok=342 attempts=1071 429=723 cache=88.5% tools=480
- STREAM 10:41:31 +07: shots/shot-104130.jpg req_ok=343 attempts=1072 429=723 cache=88.6% tools=481
- STREAM 10:43:01 +07: shots/shot-104301.jpg req_ok=345 attempts=1075 429=724 cache=88.7% tools=486
- STREAM 10:44:35 +07: shots/shot-104435.jpg req_ok=347 attempts=1077 429=724 cache=88.9% tools=490
- STREAM 10:46:07 +07: shots/shot-104606.jpg req_ok=350 attempts=1080 429=724 cache=89.1% tools=493
- STREAM 10:47:38 +07: shots/shot-104738.jpg req_ok=353 attempts=1084 429=725 cache=89.4% tools=496
- STREAM 10:49:09 +07: shots/shot-104909.jpg req_ok=356 attempts=1087 429=725 cache=89.7% tools=499
- STREAM 10:50:40 +07: shots/shot-105040.jpg req_ok=357 attempts=1088 429=725 cache=89.7% tools=500
- STREAM 10:52:15 +07: shots/shot-105215.jpg req_ok=359 attempts=1091 429=726 cache=89.9% tools=502
- STREAM 10:53:46 +07: shots/shot-105345.jpg req_ok=360 attempts=1092 429=726 cache=90.0% tools=505
- STREAM 10:55:17 +07: shots/shot-105516.jpg req_ok=362 attempts=1095 429=727 cache=90.1% tools=511
- STREAM 10:56:47 +07: shots/shot-105647.jpg req_ok=363 attempts=1098 429=729 cache=90.2% tools=512
- STREAM 10:58:18 +07: shots/shot-105818.jpg req_ok=365 attempts=1101 429=730 cache=90.3% tools=515
- STREAM 10:59:53 +07: shots/shot-105953.jpg req_ok=366 attempts=1103 429=731 cache=90.4% tools=516
- STREAM 11:01:24 +07: shots/shot-110124.jpg req_ok=367 attempts=1104 429=731 cache=90.5% tools=518
- STREAM 11:02:55 +07: shots/shot-110255.jpg req_ok=369 attempts=1107 429=732 cache=90.7% tools=521
- STREAM 11:04:26 +07: shots/shot-110426.jpg req_ok=370 attempts=1109 429=733 cache=90.8% tools=523
- STREAM 11:05:57 +07: shots/shot-110556.jpg req_ok=372 attempts=1111 429=733 cache=90.9% tools=525
- STREAM 11:07:30 +07: shots/shot-110730.jpg req_ok=373 attempts=1112 429=733 cache=91.0% tools=528
- STREAM 11:09:01 +07: shots/shot-110901.jpg req_ok=375 attempts=1116 429=735 cache=91.1% tools=530
- STREAM 11:10:32 +07: shots/shot-111031.jpg req_ok=376 attempts=1117 429=735 cache=91.2% tools=531
- STREAM 11:12:02 +07: shots/shot-111202.jpg req_ok=378 attempts=1120 429=736 cache=91.4% tools=534
- STREAM 11:13:34 +07: shots/shot-111333.jpg req_ok=380 attempts=1123 429=737 cache=91.5% tools=537
- STREAM 11:15:10 +07: shots/shot-111510.jpg req_ok=380 attempts=1123 429=737 cache=91.5% tools=537
- STREAM 11:16:40 +07: shots/shot-111640.jpg req_ok=381 attempts=1125 429=738 cache=91.6% tools=541
- STREAM 11:18:11 +07: shots/shot-111811.jpg req_ok=382 attempts=1126 429=738 cache=91.7% tools=545
- STREAM 11:19:42 +07: shots/shot-111942.jpg req_ok=383 attempts=1128 429=739 cache=91.7% tools=548
- STREAM 11:21:13 +07: shots/shot-112113.jpg req_ok=384 attempts=1132 429=742 cache=91.8% tools=549
- STREAM 11:22:50 +07: shots/shot-112249.jpg req_ok=385 attempts=1134 429=743 cache=91.9% tools=550
- STREAM 11:24:22 +07: shots/shot-112421.jpg req_ok=386 attempts=1135 429=743 cache=91.9% tools=551
- STREAM 11:25:54 +07: shots/shot-112553.jpg req_ok=387 attempts=1137 429=744 cache=92.0% tools=552
- STREAM 11:27:27 +07: shots/shot-112726.jpg req_ok=388 attempts=1139 429=745 cache=92.1% tools=554
- STREAM 11:28:59 +07: shots/shot-112859.jpg req_ok=389 attempts=1141 429=746 cache=92.2% tools=555
- STREAM 11:30:35 +07: shots/shot-113035.jpg req_ok=389 attempts=1141 429=746 cache=92.2% tools=555
- STREAM 11:32:09 +07: shots/shot-113208.jpg req_ok=390 attempts=1142 429=746 cache=92.2% tools=556
- STREAM 11:33:40 +07: shots/shot-113339.jpg req_ok=392 attempts=1144 429=746 cache=92.4% tools=559
- STREAM 11:35:15 +07: shots/shot-113514.jpg req_ok=393 attempts=1146 429=747 cache=92.5% tools=562
- STREAM 11:36:47 +07: shots/shot-113647.jpg req_ok=394 attempts=1149 429=749 cache=92.5% tools=566
- Recovery dung t=6097s req406: Errno122 quota khi save session (shots 101 anh). Da tia shots, dung stream tam, resume session-recovery.json ep ghi findings.
- VM RESET lan 2 ~12:06 +07: /tmp mat, runner chet. Session-recovery.json song (05:06 UTC), metrics 419 dong, findings checkpoint 35 dong baseline. Req417 compl=16384 max_tokens, text=0 (reasoning an het output).
- RECOVERY3: checkout lai, seed findings tu checkpoint, restore session, ghi findings chunk nho bang write tool truc tiep.
- STREAM 13:08:58 +07: shots/shot-130858.jpg req_ok=448 attempts=1225 429=771 cache=95.4% tools=643
- DONE ~13:09 +07: persistent PASS round 1/3, 36 findings model + W-01 worker, REPORT.md + findings.csv/json + AUDIT_FINDINGS.md + metrics 458 req + shots 13 + stream-timelapse.mp4.
