# Baseline cache/prompt Academy Veteran ch1-4 (để so vòng ch5-8)

Ngày lập: 2026-12-30. Nguồn: `~/workspace/project-academy-veteran-20261230/ledger-external.jsonl`
+ `ledger-analysis.json` + `REPORT.md` §4 của vòng ch1-4. File này = output của
`analyze_ledger_ch58.py` chạy trên ledger cũ (bảng đầy đủ ở dưới) + phần tóm tắt/
cách dùng ở đầu. JSON test: `ledger-analysis-ch1-4-test.json` cùng thư mục.

## Cách chạy cho vòng ch5-8

```bash
python3 ~/workspace/project-academy-veteran-ch5-8-20261230/analyze_ledger_ch58.py \
  <ledger-external.jsonl của vòng ch5-8> \
  --json-out ~/workspace/project-academy-veteran-ch5-8-20261230/ledger-analysis-ch5-8.json \
  --md-out   ~/workspace/project-academy-veteran-ch5-8-20261230/cache-report-ch5-8.md
# kiểm chứng lại script trên baseline cũ bất cứ lúc nào:
python3 ~/workspace/project-academy-veteran-ch5-8-20261230/analyze_ledger_ch58.py \
  ~/workspace/project-academy-veteran-20261230/ledger-external.jsonl \
  --expect req=189,prompt=1589159,completion=194489,cached=937984
```

## Test khớp số đã biết (2026-12-30, chạy thật)

- `--expect req=189,ok=184,err=5,prompt=1589159,completion=194489,reasoning=107897,cached=937984,uncached=651175,uncached_per_req=3445,images=391` → **PASS toàn bộ, exit 0**; test âm `--expect req=999` → exit 1 đúng thiết kế.
- Đối chiếu chương trình với `ledger-analysis.json` cũ: total + 4 stage + 16 ô chapter×stage + 5 ô chapter×lane khớp **mọi field** (req/ok/err/prompt/completion/reasoning/cached/cache%/uncached/uncached-per-req/ảnh/chars/latency). Khác biệt duy nhất là tên: `text_other` cũ → `other` mới (xem phân loại dưới).
- Repair heuristic tái lập đúng cụm REPORT mô tả: ch2 run liên tiếp dài nhất = **15 req seq47–61, prompt 383.971, uncached 6.371** (resend 25.072–26.236/lượt).

## Baseline tóm tắt (số để so ch5-8, per-lane/per-stage, không trộn aggregate)

- Tổng vòng: 189 req end (184 ok/5 err) + 1 dòng phase=error không usage (ch2 pass2 seq37, proxy disconnect 270,9s — không nằm trong 189). Prompt 1.589.159, completion 194.489, reasoning 107.897, cached 937.984 (59,0% aggregate, bị kéo lên bởi repair ch2), uncached 651.175, uncached/req 3.445. **Cost unknown** (usage cả hai provider không có field cost; không phải 0).
- Lane: TokenRouter `moonshotai/kimi-k3.2-flash` chỉ ch1: 16 req (11 ok, 1×400 temperature, 4×429), prompt 59.351, cache 34,9%, uncached/req 2.413. River `deepseek-ai/DeepSeek-V4.1-Flash-1214`: 173 req 0 err, prompt 1.529.808, cache 60,0%, uncached/req 3.541 (aggregate River vẫn chứa repair ch2; so theo chapter×stage).
- Stage: Pass1 131 req (128 ok), prompt 807.080 (50,8%), cache **32,9%**, uncached/req **4.132** — chi phí uncached thật chính. Pass2 50 req (48 ok), prompt 760.912 (47,9%), cache 88,3%, uncached/req 1.773. Genre 4 req/7.652/0%. Other(text_other) 4 req/13.515/0%.
- Chapter×stage đáng so: Pass1 cache ch1 26,1% / ch2 40,8% / ch3 32,1% / ch4 31,7%; Pass2 prompt ch1 63.944 (7 ok req, cache 61,3%) / **ch2 531.974 (26 req, cache 94,6%, uncached/req 1.103)** / ch3 97.112 (8, 80,1%) / ch4 67.882 (7, 76,6%).
- Pass1 mức + slope: mean prompt/turn 6.061–6.484 theo chapter×lane (mức phẳng ~6–8k như REPORT nói), slope OLS trong epoch **+87 đến +580 token/turn** (epoch 12 turn, reset khi messages tụt; slope toàn series gần 0 vì epoch reset). Đây là hai số khác nhau: đừng gọi mức 6–8k là slope.
- Ảnh/text/history Pass1 (ước lượng, hệ số Pass2 0,3995 token/char): text ~56–63% prompt Pass1 River, ảnh+overhead ~37–44% (≈42% như REPORT), history est ~40–47% prompt. Kimi ch1 lệch (ảnh+overhead est 67,4%, n=5 turn ok, hệ số lane riêng) — không so trực tiếp với River.
- Repair-like (heuristic): ch2 18/26 Pass2 req (3 validation lẻ seq36/39/41 + cụm 15 seq47–61), resend median 25.234, tổng repair prompt 406.476, cache 98,3%, uncached chỉ 6.860 — thiệt hại là latency/completion lặp, không phải uncached. Chapter thường chỉ 1–2 validation lẻ (ch1 Kimi 1×8.278, ch3 2×~15–18k, ch4 1×12.975), cache 96–99%.

## Phân loại stage + obstacles/OPEN (field thiếu trong ledger)

- Stage lấy nguyên field `stage` (runner phân loại theo marker prompt): pass1/pass2/genre/memory giữ nguyên; `text_other`/`vision_other`/thiếu → `other` (giữ `stage_raw` trong JSON). Vòng ch1-4 không có dòng `memory` nào: 4 dòng text_other được REPORT gọi là Memory nhưng marker không khớp — script không tự đổi tên. Nếu vòng ch5-8 runner sửa marker, `memory` sẽ xuất hiện thành stage riêng.
- **Không có field**: repair/is_repair, chunk_id, epoch, turn, page/slice range, cost, image_tokens/text_tokens. Hệ quả: repair = heuristic (|Δprompt|≤5% và Δmessages≤1 so với Pass2 ok trước cùng chapter×lane); epoch suy từ messages tụt; tách ảnh/text chỉ ước lượng từ chars; cost = unknown trừ khi usage vòng mới có field cost (script tự cộng nếu có, ghi cost_rows).
- Cached field không đồng nhất: River `prompt_tokens_details.cached_tokens` (173 dòng), Kimi top-level `cached_tokens` trùng details (7 dòng, script lấy max, không cộng đôi), 4 dòng có usage nhưng không báo cached (Kimi, chỉ có cache_write_tokens) tính cached=0 và đếm riêng ở audit; 5 dòng lỗi usage rỗng. Request streaming (nếu app bật) sẽ usage rỗng theo server_runner — ledger không ghi cờ stream, cần để ý nếu vòng mới xuất hiện dòng ok mà usage vắng.
- seq reset theo chapter (seq ch2 trùng seq ch1) — khóa duy nhất là (chapter, seq); script luôn nhóm per chapter×lane trước khi xét thứ tự.

---

# Đo cache/prompt từ ledger (analyze_ledger_ch58.py)

Ledger: `/home/hatch/workspace/project-academy-veteran-20261230/ledger-external.jsonl` — 380 dòng, phases {'start': 190, 'end': 189, 'error': 1}, malformed 0. req = dòng phase=end = **189** (ok 184/err 5); dòng phase=error (không usage/status, không cộng vào prompt): 1 [{'seq': 37, 'chapter': '2', 'stage': 'pass2', 'host': 'api.river.ai', 'model': 'deepseek-ai/DeepSeek-V4.1-Flash-1214', 'latency_s': 270.936}].

**Tổng: prompt 1.589.159, completion 194.489, reasoning 107.897, cached 937.984 (59,0% aggregate — chỉ để đối chiếu, báo cáo chính theo per-lane/per-stage bên dưới), uncached 651.175, uncached/req 3.445, cost: unknown (no cost field in any usage; not 0).**

Cache% = cached/prompt của đúng ô; uncached/req = (prompt−cached)/req (mẫu số gồm request lỗi, khớp định nghĩa vòng ch1-4). Lane = host|model.

### Per-chapter

| chapter | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch1 | 44 | 39/5 | 254.023 | 29.303 | 12.259 | 87.552 | 34,5 | 166.471 | 3.783 | 98 | 472.441 | 345.148 | 301,9 | unknown |
| ch2 | 61 | 61/0 | 752.743 | 78.205 | 45.757 | 590.592 | 78,5 | 162.151 | 2.658 | 99 | 1.701.540 | 1.552.757 | 441,0 | unknown |
| ch3 | 44 | 44/0 | 318.383 | 45.455 | 25.462 | 147.200 | 46,2 | 171.183 | 3.891 | 102 | 567.596 | 436.936 | 326,9 | unknown |
| ch4 | 40 | 40/0 | 264.010 | 41.526 | 24.419 | 112.640 | 42,7 | 151.370 | 3.784 | 92 | 449.886 | 333.474 | 312,4 | unknown |

### Per-lane (không trộn aggregate)

| lane | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 173 | 173/0 | 1.529.808 | 188.301 | 107.186 | 917.248 | 60,0 | 612.560 | 3.541 | 367 | 3.031.552 | 2.562.060 | 1.282,7 | unknown |
| api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 16 | 11/5 | 59.351 | 6.188 | 711 | 20.736 | 34,9 | 38.615 | 2.413 | 24 | 159.911 | 106.255 | 99,6 | unknown |

### Per-stage (repair là tập con của Pass2, bảng riêng dưới)

| stage | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| genre | 4 | 4/0 | 7.652 | 418 | 369 | 0 | 0,0 | 7.652 | 1.913 | 0 | 21.835 | 0 | 8,3 | unknown |
| other | 4 | 4/0 | 13.515 | 10.159 | 8.484 | 0 | 0,0 | 13.515 | 3.379 | 0 | 27.283 | 0 | 43,8 | unknown |
| pass1 | 131 | 128/3 | 807.080 | 104.603 | 60.102 | 265.728 | 32,9 | 541.352 | 4.132 | 391 | 1.186.019 | 850.688 | 976,3 | unknown |
| pass2 | 50 | 48/2 | 760.912 | 79.309 | 38.942 | 672.256 | 88,3 | 88.656 | 1.773 | 0 | 1.956.326 | 1.817.627 | 353,9 | unknown |

### Per-chapter × lane

| chapter|lane | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch1|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 28 | 28/0 | 194.672 | 23.115 | 11.548 | 66.816 | 34,3 | 127.856 | 4.566 | 74 | 312.530 | 238.893 | 202,3 | unknown |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 16 | 11/5 | 59.351 | 6.188 | 711 | 20.736 | 34,9 | 38.615 | 2.413 | 24 | 159.911 | 106.255 | 99,6 | unknown |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 61 | 61/0 | 752.743 | 78.205 | 45.757 | 590.592 | 78,5 | 162.151 | 2.658 | 99 | 1.701.540 | 1.552.757 | 441,0 | unknown |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 44 | 44/0 | 318.383 | 45.455 | 25.462 | 147.200 | 46,2 | 171.183 | 3.891 | 102 | 567.596 | 436.936 | 326,9 | unknown |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 40 | 40/0 | 264.010 | 41.526 | 24.419 | 112.640 | 42,7 | 151.370 | 3.784 | 92 | 449.886 | 333.474 | 312,4 | unknown |

### Per-chapter × stage

| chapter|stage | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch1|genre | 1 | 1/0 | 1.462 | 30 | 8 | 0 | 0,0 | 1.462 | 1.462 | 0 | 3.957 | 0 | 2,1 | unknown |
| ch1|other | 1 | 1/0 | 3.218 | 720 | 52 | 0 | 0,0 | 3.218 | 3.218 | 0 | 5.360 | 0 | 5,5 | unknown |
| ch1|pass1 | 33 | 30/3 | 185.399 | 21.658 | 11.743 | 48.384 | 26,1 | 137.015 | 4.152 | 98 | 258.823 | 174.719 | 250,4 | unknown |
| ch1|pass2 | 9 | 7/2 | 63.944 | 6.895 | 456 | 39.168 | 61,3 | 24.776 | 2.753 | 0 | 204.301 | 170.429 | 43,9 | unknown |
| ch2|genre | 1 | 1/0 | 2.391 | 132 | 123 | 0 | 0,0 | 2.391 | 2.391 | 0 | 7.508 | 0 | 1,9 | unknown |
| ch2|other | 1 | 1/0 | 4.391 | 2.764 | 2.445 | 0 | 0,0 | 4.391 | 4.391 | 0 | 10.013 | 0 | 11,4 | unknown |
| ch2|pass1 | 33 | 33/0 | 213.987 | 29.746 | 17.502 | 87.296 | 40,8 | 126.691 | 3.839 | 99 | 335.887 | 251.435 | 238,7 | unknown |
| ch2|pass2 | 26 | 26/0 | 531.974 | 45.563 | 25.687 | 503.296 | 94,6 | 28.678 | 1.103 | 0 | 1.348.132 | 1.301.322 | 189,1 | unknown |
| ch3|genre | 1 | 1/0 | 2.018 | 129 | 120 | 0 | 0,0 | 2.018 | 2.018 | 0 | 5.471 | 0 | 2,1 | unknown |
| ch3|other | 1 | 1/0 | 3.144 | 1.062 | 734 | 0 | 0,0 | 3.144 | 3.144 | 0 | 6.788 | 0 | 6,5 | unknown |
| ch3|pass1 | 34 | 34/0 | 216.109 | 27.629 | 16.008 | 69.376 | 32,1 | 146.733 | 4.316 | 102 | 317.397 | 230.150 | 245,6 | unknown |
| ch3|pass2 | 8 | 8/0 | 97.112 | 16.635 | 8.600 | 77.824 | 80,1 | 19.288 | 2.411 | 0 | 237.940 | 206.786 | 72,7 | unknown |
| ch4|genre | 1 | 1/0 | 1.781 | 127 | 118 | 0 | 0,0 | 1.781 | 1.781 | 0 | 4.899 | 0 | 2,2 | unknown |
| ch4|other | 1 | 1/0 | 2.762 | 5.613 | 5.253 | 0 | 0,0 | 2.762 | 2.762 | 0 | 5.122 | 0 | 20,3 | unknown |
| ch4|pass1 | 31 | 31/0 | 191.585 | 25.570 | 14.849 | 60.672 | 31,7 | 130.913 | 4.223 | 92 | 273.912 | 194.384 | 241,6 | unknown |
| ch4|pass2 | 7 | 7/0 | 67.882 | 10.216 | 4.199 | 51.968 | 76,6 | 15.914 | 2.273 | 0 | 165.953 | 139.090 | 48,3 | unknown |

### Per-chapter × lane × stage

| chapter|lane|stage | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch1|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass1 | 25 | 25/0 | 155.095 | 19.795 | 11.382 | 43.008 | 27,7 | 112.087 | 4.483 | 74 | 218.174 | 154.253 | 187,0 | unknown |
| ch1|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass2 | 3 | 3/0 | 39.577 | 3.320 | 166 | 23.808 | 60,2 | 15.769 | 5.256 | 0 | 94.356 | 84.640 | 15,3 | unknown |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|genre | 1 | 1/0 | 1.462 | 30 | 8 | 0 | 0,0 | 1.462 | 1.462 | 0 | 3.957 | 0 | 2,1 | unknown |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|other | 1 | 1/0 | 3.218 | 720 | 52 | 0 | 0,0 | 3.218 | 3.218 | 0 | 5.360 | 0 | 5,5 | unknown |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|pass1 | 8 | 5/3 | 30.304 | 1.863 | 361 | 5.376 | 17,7 | 24.928 | 3.116 | 24 | 40.649 | 20.466 | 63,4 | unknown |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|pass2 | 6 | 4/2 | 24.367 | 3.575 | 290 | 15.360 | 63,0 | 9.007 | 1.501 | 0 | 109.945 | 85.789 | 28,6 | unknown |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|genre | 1 | 1/0 | 2.391 | 132 | 123 | 0 | 0,0 | 2.391 | 2.391 | 0 | 7.508 | 0 | 1,9 | unknown |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|other | 1 | 1/0 | 4.391 | 2.764 | 2.445 | 0 | 0,0 | 4.391 | 4.391 | 0 | 10.013 | 0 | 11,4 | unknown |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass1 | 33 | 33/0 | 213.987 | 29.746 | 17.502 | 87.296 | 40,8 | 126.691 | 3.839 | 99 | 335.887 | 251.435 | 238,7 | unknown |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass2 | 26 | 26/0 | 531.974 | 45.563 | 25.687 | 503.296 | 94,6 | 28.678 | 1.103 | 0 | 1.348.132 | 1.301.322 | 189,1 | unknown |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|genre | 1 | 1/0 | 2.018 | 129 | 120 | 0 | 0,0 | 2.018 | 2.018 | 0 | 5.471 | 0 | 2,1 | unknown |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|other | 1 | 1/0 | 3.144 | 1.062 | 734 | 0 | 0,0 | 3.144 | 3.144 | 0 | 6.788 | 0 | 6,5 | unknown |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass1 | 34 | 34/0 | 216.109 | 27.629 | 16.008 | 69.376 | 32,1 | 146.733 | 4.316 | 102 | 317.397 | 230.150 | 245,6 | unknown |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass2 | 8 | 8/0 | 97.112 | 16.635 | 8.600 | 77.824 | 80,1 | 19.288 | 2.411 | 0 | 237.940 | 206.786 | 72,7 | unknown |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|genre | 1 | 1/0 | 1.781 | 127 | 118 | 0 | 0,0 | 1.781 | 1.781 | 0 | 4.899 | 0 | 2,2 | unknown |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|other | 1 | 1/0 | 2.762 | 5.613 | 5.253 | 0 | 0,0 | 2.762 | 2.762 | 0 | 5.122 | 0 | 20,3 | unknown |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass1 | 31 | 31/0 | 191.585 | 25.570 | 14.849 | 60.672 | 31,7 | 130.913 | 4.223 | 92 | 273.912 | 194.384 | 241,6 | unknown |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass2 | 7 | 7/0 | 67.882 | 10.216 | 4.199 | 51.968 | 76,6 | 15.914 | 2.273 | 0 | 165.953 | 139.090 | 48,3 | unknown |

### Repair-like resend (heuristic, tập con Pass2 — ledger không có field repair)

Định nghĩa: Pass2 ok, so với Pass2 ok liền trước cùng chapter×lane: |Δprompt| ≤ 5% và Δmessages ≤ 1 (Pass2 thường: messages +2, prompt +15–30% khi sang chunk mới).

| chapter\|lane | Pass2 req | repair-like req | resend prompt min/median/max | repair prompt tổng | cached | cache% | uncached | run liên tiếp dài nhất |
|---|---:|---:|---|---:|---:|---:|---:|---|
| ch1|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 3 | 0 | —/—/— | — | — | — | — | 0 req (seq None–None, prompt 0, uncached 0) |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 6 | 1 | 8.278/8.278/8.278 | 8.278 | 7.936 | 95,9 | 342 | 1 req (seq 38–38, prompt 8.278, uncached 342) |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 26 | 18 | 3.374/25.234/26.236 | 406.476 | 399.616 | 98,3 | 6.860 | 15 req (seq 47–61, prompt 383.971, uncached 6.371) |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 8 | 2 | 14.984/16.665/18.346 | 33.330 | 33.024 | 99,1 | 306 | 1 req (seq 41–41, prompt 14.984, uncached 136) |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 7 | 1 | 12.975/12.975/12.975 | 12.975 | 12.800 | 98,7 | 175 | 1 req (seq 38–38, prompt 12.975, uncached 175) |

### Pass1 slope theo turn (per chapter×lane, tách epoch khi messages tụt)

Mức prompt/turn (mean) và slope (token/turn, OLS trong epoch) là hai số khác nhau.

| chapter\|lane | turns | prompt first→last (max) | mean/turn | slope toàn series | epoch: turns, prompt first→last, slope/turn, cache% |
|---|---:|---|---:|---:|---|
| ch1|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 25 | 5.606→6.105 (8.599) | 6.204 | 10,4 | e1: 7t, 5.606→7.438, slope 318,5, cache 26,7%; e2: 12t, 4.100→8.599, slope 414,9, cache 31,4%; e3: 6t, 4.638→6.105, slope 336,9, cache 20,8% |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 5 | 6.230→6.574 (6.574) | 6.061 | 87,2 | e1: 5t, 6.230→6.574, slope 87,2, cache 17,7% |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 33 | 3.637→7.453 (10.237) | 6.484 | -22,6 | e1: 12t, 3.637→10.237, slope 579,6, cache 46,2%; e2: 12t, 4.339→7.713, slope 337,8, cache 39,2%; e3: 9t, 4.188→7.453, slope 429,5, cache 33,5% |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 34 | 3.671→8.014 (8.789) | 6.356 | 57,1 | e1: 12t, 3.671→8.370, slope 443,0, cache 26,8%; e2: 12t, 4.270→8.789, slope 412,8, cache 41,7%; e3: 10t, 4.397→8.014, slope 390,6, cache 26,2% |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 31 | 3.674→6.396 (8.489) | 6.180 | 45,7 | e1: 12t, 3.674→8.489, slope 442,2, cache 31,3%; e2: 12t, 4.512→8.182, slope 354,5, cache 30,7%; e3: 7t, 4.480→6.396, slope 393,8, cache 34,1% |

### Pass1: tách ảnh/text/history (ƯỚC LƯỢNG)

text token/char coefficient from ok Pass2 (no images); image+overhead = Pass1 prompt - coeff*text_chars; estimate, provider does not split image tokens. Hệ số Pass2 toàn cục: 0.3995 token/char.

| chapter\|lane | req | prompt | text est (token, %) | ảnh+overhead est (token, %) | history est (token, % prompt) | ảnh | MP |
|---|---:|---:|---|---|---|---:|---:|
| ch1|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 25 | 155.095 | 87.032 (56,1%) | 68.063 (43,9%) | 61.533 (39,7%) | 74 | 214,2 |
| ch1|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 5 | 30.304 | 9.892 (32,6%) | 20.412 (67,4%) | 4.605 (15,2%) | 15 | 36,1 |
| ch2|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 33 | 213.987 | 133.990 (62,6%) | 79.997 (37,4%) | 100.301 (46,9%) | 99 | 256,5 |
| ch3|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 34 | 216.109 | 126.614 (58,6%) | 89.495 (41,4%) | 91.810 (42,5%) | 102 | 270,2 |
| ch4|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 31 | 191.585 | 109.267 (57,0%) | 82.318 (43,0%) | 77.542 (40,5%) | 92 | 263,3 |

### Audit field thiếu

- stage_raw: {'pass1': 131, 'genre': 4, 'pass2': 50, 'text_other': 4}; status: {'400': 1, '200': 184, '429': 4}.
- Nguồn field cached: {'None': 9, 'cached_tokens': 7, 'prompt_tokens_details.cached_tokens': 173} (None = usage có nhưng provider không báo cached, tính 0 và đếm riêng).
- usage vắng (request lỗi): 5 dòng; cached field vắng dù có usage: 4 dòng.
- cost: unknown (no cost field in any usage; not 0) (cost_rows=0).
- Field không tồn tại trong ledger: ['repair', 'is_repair', 'chunk_id', 'epoch', 'turn', 'page_range', 'slice_range', 'cost', 'image_tokens', 'text_tokens'] → repair/epoch/turn/chunk phải suy heuristic; ảnh/text token không tách sẵn, chỉ ước lượng từ chars.
