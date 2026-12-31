# Đo cache/prompt từ ledger (analyze_ledger_ch58.py)

Ledger: `ledger-external.jsonl` — 104 dòng, phases {'start': 52, 'end': 52}, malformed 0. req = dòng phase=end = **52** (ok 47/err 5); dòng phase=error (không usage/status, không cộng vào prompt): 0 [].

**Tổng: prompt 424.952, completion 34.349, reasoning 13.513, cached 270.592 (63,7% aggregate — chỉ để đối chiếu, báo cáo chính theo per-lane/per-stage bên dưới), uncached 154.360, uncached/req 2.968, cost: unknown (no cost field in any usage; not 0).**

Cache% = cached/prompt của đúng ô; uncached/req = (prompt−cached)/req (mẫu số gồm request lỗi, khớp định nghĩa vòng ch1-4). Lane = host|model.

### Per-chapter

| chapter | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch5 | 52 | 47/5 | 424.952 | 34.349 | 13.513 | 270.592 | 63,7 | 154.360 | 2.968 | 93 | 909.051 | 773.372 | 312,3 | unknown |

### Per-lane (không trộn aggregate)

| lane | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 36 | 36/0 | 367.188 | 28.641 | 12.898 | 251.648 | 68,5 | 115.540 | 3.209 | 69 | 755.218 | 676.935 | 216,8 | unknown |
| api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 16 | 11/5 | 57.764 | 5.708 | 615 | 18.944 | 32,8 | 38.820 | 2.426 | 24 | 153.833 | 96.437 | 95,5 | unknown |

### Per-stage (repair là tập con của Pass2, bảng riêng dưới)

| stage | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| genre | 1 | 1/0 | 2.367 | 70 | 47 | 0 | 0,0 | 2.367 | 2.367 | 0 | 6.101 | 0 | 2,2 | unknown |
| other | 1 | 1/0 | 3.828 | 799 | 245 | 0 | 0,0 | 3.828 | 3.828 | 0 | 6.455 | 0 | 6,3 | unknown |
| pass1 | 31 | 28/3 | 176.403 | 19.122 | 10.189 | 57.344 | 32,5 | 119.059 | 3.841 | 93 | 255.578 | 176.082 | 221,8 | unknown |
| pass2 | 19 | 17/2 | 242.354 | 14.358 | 3.032 | 213.248 | 88,0 | 29.106 | 1.532 | 0 | 640.917 | 597.290 | 82,0 | unknown |

### Per-chapter × lane

| chapter|lane | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch5|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 36 | 36/0 | 367.188 | 28.641 | 12.898 | 251.648 | 68,5 | 115.540 | 3.209 | 69 | 755.218 | 676.935 | 216,8 | unknown |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 16 | 11/5 | 57.764 | 5.708 | 615 | 18.944 | 32,8 | 38.820 | 2.426 | 24 | 153.833 | 96.437 | 95,5 | unknown |

### Per-chapter × stage

| chapter|stage | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch5|genre | 1 | 1/0 | 2.367 | 70 | 47 | 0 | 0,0 | 2.367 | 2.367 | 0 | 6.101 | 0 | 2,2 | unknown |
| ch5|other | 1 | 1/0 | 3.828 | 799 | 245 | 0 | 0,0 | 3.828 | 3.828 | 0 | 6.455 | 0 | 6,3 | unknown |
| ch5|pass1 | 31 | 28/3 | 176.403 | 19.122 | 10.189 | 57.344 | 32,5 | 119.059 | 3.841 | 93 | 255.578 | 176.082 | 221,8 | unknown |
| ch5|pass2 | 19 | 17/2 | 242.354 | 14.358 | 3.032 | 213.248 | 88,0 | 29.106 | 1.532 | 0 | 640.917 | 597.290 | 82,0 | unknown |

### Per-chapter × lane × stage

| chapter|lane|stage | req | ok/err | prompt | completion | reasoning | cached | cache% | uncached | uncached/req | ảnh | text_chars | history_chars | latency s | cost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ch5|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass1 | 23 | 23/0 | 145.634 | 17.348 | 10.026 | 51.712 | 35,5 | 93.922 | 4.084 | 69 | 213.042 | 154.012 | 160,2 | unknown |
| ch5|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214|pass2 | 13 | 13/0 | 221.554 | 11.293 | 2.872 | 199.936 | 90,2 | 21.618 | 1.663 | 0 | 542.176 | 522.923 | 56,6 | unknown |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|genre | 1 | 1/0 | 2.367 | 70 | 47 | 0 | 0,0 | 2.367 | 2.367 | 0 | 6.101 | 0 | 2,2 | unknown |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|other | 1 | 1/0 | 3.828 | 799 | 245 | 0 | 0,0 | 3.828 | 3.828 | 0 | 6.455 | 0 | 6,3 | unknown |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|pass1 | 8 | 5/3 | 30.769 | 1.774 | 163 | 5.632 | 18,3 | 25.137 | 3.142 | 24 | 42.536 | 22.070 | 61,6 | unknown |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash|pass2 | 6 | 4/2 | 20.800 | 3.065 | 160 | 13.312 | 64,0 | 7.488 | 1.248 | 0 | 98.741 | 74.367 | 25,4 | unknown |

### Repair-like resend (heuristic, tập con Pass2 — ledger không có field repair)

Định nghĩa: Pass2 ok, so với Pass2 ok liền trước cùng chapter×lane: |Δprompt| ≤ 5% và Δmessages ≤ 1 (Pass2 thường: messages +2, prompt +15–30% khi sang chunk mới).

| chapter\|lane | Pass2 req | repair-like req | resend prompt min/median/max | repair prompt tổng | cached | cache% | uncached | run liên tiếp dài nhất |
|---|---:|---:|---|---:|---:|---:|---:|---|
| ch5|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 13 | 8 | 12.898/19.008/19.204 | 146.150 | 144.128 | 98,6 | 2.022 | 7 req (seq 45–51, prompt 133.252, uncached 1.924) |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 6 | 2 | 3.477/5.238/6.998 | 10.475 | 9.984 | 95,3 | 491 | 1 req (seq 34–34, prompt 3.477, uncached 149) |

### Pass1 slope theo turn (per chapter×lane, tách epoch khi messages tụt)

Mức prompt/turn (mean) và slope (token/turn, OLS trong epoch) là hai số khác nhau.

| chapter\|lane | turns | prompt first→last (max) | mean/turn | slope toàn series | epoch: turns, prompt first→last, slope/turn, cache% |
|---|---:|---|---:|---:|---|
| ch5|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 23 | 5.775→5.334 (8.333) | 6.332 | -32,4 | e1: 7t, 5.775→8.333, slope 423,0, cache 37,9%; e2: 12t, 4.426→7.932, slope 333,0, cache 41,6%; e3: 4t, 4.236→5.334, slope 383,8, cache 5,3% |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 5 | 4.894→7.724 (7.724) | 6.154 | 667,9 | e1: 5t, 4.894→7.724, slope 667,9, cache 18,3% |

### Pass1: tách ảnh/text/history (ƯỚC LƯỢNG)

text token/char coefficient from ok Pass2 (no images); image+overhead = Pass1 prompt - coeff*text_chars; estimate, provider does not split image tokens. Hệ số Pass2 toàn cục: 0.4091 token/char.

| chapter\|lane | req | prompt | text est (token, %) | ảnh+overhead est (token, %) | history est (token, % prompt) | ảnh | MP |
|---|---:|---:|---|---|---|---:|---:|
| ch5|api.river.ai|deepseek-ai/DeepSeek-V4.1-Flash-1214 | 23 | 145.634 | 87.057 (59,8%) | 58.577 (40,2%) | 62.935 (43,2%) | 69 | 186,0 |
| ch5|api.tokenrouter.com|moonshotai/kimi-k3.2-flash | 5 | 30.769 | 10.146 (33,0%) | 20.623 (67,0%) | 4.860 (15,8%) | 15 | 36,6 |

### Audit field thiếu

- stage_raw: {'pass1': 31, 'genre': 1, 'pass2': 19, 'text_other': 1}; status: {'400': 1, '200': 47, '429': 4}.
- Nguồn field cached: {'None': 9, 'cached_tokens': 7, 'prompt_tokens_details.cached_tokens': 36} (None = usage có nhưng provider không báo cached, tính 0 và đếm riêng).
- usage vắng (request lỗi): 5 dòng; cached field vắng dù có usage: 4 dòng.
- cost: unknown (no cost field in any usage; not 0) (cost_rows=0).
- Field không tồn tại trong ledger: ['repair', 'is_repair', 'chunk_id', 'epoch', 'turn', 'page_range', 'slice_range', 'cost', 'image_tokens', 'text_tokens'] → repair/epoch/turn/chunk phải suy heuristic; ảnh/text token không tách sẵn, chỉ ước lượng từ chars.
