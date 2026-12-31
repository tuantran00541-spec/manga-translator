# Academy Veteran ch10 — GPT-6 Luna (Experiential) + Project session

Ngày chạy: 2026-12-31 08:12–08:35 +07. Lệnh user nguyên văn: "Lấy gpt 6 luna chạy dịch ch10 của bộ đó đi sài tính năng project tiếp xem thử ntn".

## Kết quả: chưa xong — đụng trần free 1M token/ngày giữa Pass1

- Source ch10 tải thật từ Asura qua GitHub Actions artifact (run 52876227699): 25 ảnh, upload thành chapter `3660f9c3`, **84 slice**.
- Project session tiếp nối thật: project `2d94ad7dccba`, session trước ch10 có 53 Pass1 turn + 15 Pass2 turn (ch8+ch9), generation 2. Đổi lane River DS1214 → Experiential `gpt-6-luna`: lane_generation 1→2, transcript giữ nguyên, header cập nhật vision/text = experiential/gpt-6-luna. Không cold-reset, không epoch reset.
- Job `be1574cb`: detect 84/84 (714s), translate dừng ở **24/29** (Reader-First 23/28 lượt Pass1 xong, đã append vào session: pass1_turns 53→76). Tôi cancel job sạch khi quota cạn; state ch10 = `todo`, checkpoint + session giữ nguyên, resume được không đọc lại 23 turn đã xong.
- Chưa tới Pass2/clean/review/render/finish. Pass1.5 chưa chạy lượt nào trong ch10 (nó chạy ở clean).

## Số thật per-request (ledger-external.jsonl, chapter=10)

- 23 request Pass1 thành công, tất cả `gpt-6-luna`, status 200, latency 7,5–21,4s/lượt.
- Prompt tổng **965.301 token**, completion 24.526, cached **37.796 = 3,9%**, cost **0.0 USD** mọi request (usage.cost có thật, không phải unknown).
- Prompt/lượt leo 36,6k → 48,5k token: history session (62k chars) + 3 ảnh slice gốc/lượt. Ảnh chiếm phần lớn prompt.
- Cached/lượt đứng yên **1.718 token** từ lượt 2 trở đi (chỉ system prompt). Cache-write ~35–47k/lượt nhưng không đọc lại.
- Probe riêng ngoài chapter: 2 request giống hệt nhau, có và không có `prompt_cache_key`, cached đều **0**. Kết luận: gateway Experiential với gpt-6-luna ghi cache nhưng không hit prefix — append-only của Project session không cứu được cache trên lane này, khác River (ch9 cache 77,4%) và FPT/Chaos (~90%).

## Trần quota free — gốc dừng

- Lượt 15: 429 `class_rate_limit` 250.000 input token/phút (đã dùng 234.827/phút) — tự qua sau khi chờ.
- Lượt 25–26: 429 `org_token_rate_limit_day`: free core models chia nhau **1.000.000 input+output token/UTC day**, đã dùng 987.140, còn ~12.860. Request chapter (prompt ~45k + max_tokens 256.000 tính vào "largest possible size") không lọt nữa.
- Thử đổi route live sang `gpt-6-luna:free`: vẫn 429 cùng pool ngày. Probe chat nhỏ qua được chỉ vì prompt bé lọt phần còn lại — không phải pool riêng.
- Pool reset 00:00 UTC = **07:00 +07 ngày hôm sau**.

## Chất lượng Pass1 phần đã đọc (23/28 lượt)

- 197 item: speech 47, thought 27, shout 1, narration 6, sfx 80, ui 10, title 4, skip 22; empty src 10.
- Chưa eye-check/render nên chưa kết luận chất lượng dịch; Pass2 chưa chạy.

## Muốn chạy tiếp thì sao

1. **Chờ reset quota (07:00 +07 mai) rồi resume nguyên trạng**: còn 5 lượt Pass1 + Pass2 + Pass1.5/clean/render. Phần còn lại ước prompt ~600–900k token — có thể lại đụng trần 1M trong cùng ngày nếu Pass1.5 gọi nhiều.
2. **Giảm prompt để 1 chapter lọt 1M**: compact session ở biên chapter (cắt history 62k chars), hạ max_tokens Pass1 từ 256.000 xuống mức thật cần, và/hoặc co ảnh slice khi provider báo giới hạn token. Chưa làm — cần lệnh riêng vì đụng chính sách ảnh gốc.
3. **Đổi lane khác để xong ch10 hôm nay** (River DS1214 như ch8–ch9): session transcript giữ nguyên, chỉ lane_generation tăng. Chưa làm vì lệnh là chạy Luna.

## File

- Runner lane Luna: `run_chapter_luna.py` (bản sao run_chapter.py + lane experiential, không fallback).
- Log: `run-ch10.log`, `server-ch10.log`, job snapshot `job-ch10.json`.
- Session trước/sau: `session-before-ch10.json`, `session-after-ch10-partial.json`.
- Source: `source/chapter-10/` (25 webp), artifact gốc `source-dl-ch10/`.
- Không commit/push. Working tree giữ nguyên các sửa chưa commit trước đó.
