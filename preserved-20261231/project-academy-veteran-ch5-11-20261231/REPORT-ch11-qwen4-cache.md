# Cache Qwen4 ch11 — đào gốc (2026-12-31)

Lệnh user nguyên văn: “lại lỗi cache à đào xem”

## Kết luận ngắn

Không phải app viết lại prefix. Cache tụt vì **Qwen4-35B-A3B-FP8 trên River không tái dùng text prefix khi ảnh trong request thay đổi** — đúng hình dạng Pass1 (mỗi lượt một ảnh slice mới). DS1214 cùng River, cùng bài test, vẫn hit prefix. Đây là giới hạn serving multimodal của lane Qwen, cùng họ Luna (3,9%).

Nhưng % cache gây hiểu lầm: code mới `c7d5c3e6` đã cắt prompt Pass1 xuống ~3,6k token/request nên tiền input thật vẫn rẻ. Cái đắt thật ở ch11 là **reasoning output 198.497 token**, không phải cache.

## Số thật từ ledger ch11

Nguồn: `~/workspace/project-academy-veteran-ch5-8-20261230/ledger-external.jsonl`, chapter 11, `Qwen/Qwen4-35B-A3B-FP8`, code `c7d5c3e6`.

- 50 request ghi ledger (47 thành công, 3×429 capacity), tất cả Pass1 — job bị ngắt trước Pass2.
- Prompt 180.415, cached 4.032 = **2,2%**, completion 205.755, reasoning 198.497 (96% completion).
- Chỉ 4/47 request có cached > 0: 704 / 832 / 1.344 / 1.152 token. Còn lại 0.
- Prompt trung bình **3.608 token/request**, history trung bình 853 chars, text 3.374 chars, system cố định 2.416 chars mọi request, 1 ảnh/request, 3 messages (system + transcript packet + tail ảnh) — đúng layout Chaos 3-slot.
- Uncached 3.752 token/request.

So sánh Pass1:

| Lane | Prompt/req | Cached | Uncached/req |
|---|---:|---:|---:|
| Qwen4 ch11 (code mới) | 3.608 | 2,2% | 3.752 |
| DS1214 ch10 | 14.896 | 79,5% | 3.056 |
| Luna ch10 | 37.126 | 3,9% | ~35.700 |

Uncached/request của Qwen chỉ hơn DS1214 ~23%, trong khi giá input Qwen bằng nửa DS. % thấp vì mẫu số đã bị code mới cắt nhỏ, không phải vì prompt phình.

## Probe trực tiếp River (2026-12-31 ~14:00 +07)

Gọi thẳng `api.river.ai`, không qua app:

1. **Text-only, prefix giống hệt lặp lại** (~3.393 token): Qwen hit **3.392/3.393** từ lần 2. Cache Qwen sống.
2. **Text-only, prefix ngắn/growing**: hit một phần, ngẫu nhiên theo replica (cùng prefix 295 token lúc hit 128, lúc 256; 1.075 token lúc 512, lúc 1.024). `prompt_cache_key` không cứu rõ rệt ở dạng app (0/0/576).
3. **Ảnh giống hệt lặp lại** (system ~1.100 token + 1 ảnh): Qwen hit 832 token từ lần 2.
4. **Ảnh đổi mỗi lượt, system prefix giống hệt** (đúng dạng Pass1): Qwen **0/4 hit, cached = 0** cả 4 lần.
5. Đối chứng DS1214 cùng bài 4: hit **768 token** prefix từ lần 3. DS tái dùng text prefix trước ảnh mới được, Qwen thì không.

Diễn giải: serving Qwen trên River hash/đặt image tokens sao cho ảnh mới phá toàn bộ prefix cache phía trước, hoặc cache key multimodal gồm ảnh. App không sửa được từ phía prompt layout — prefix đã append-only và system đã đóng băng.

## Tiền thật (giá River gốc: Qwen $0,06/$0,01/$0,36, DS $0,12/$0,01/$0,48 mỗi 1M in/cached/out)

- Qwen ch11 Pass1: input ~$0,0106, output ~$0,0741, tổng ~$0,0847 / 47 request = $0,0018/request.
- DS ch10 Pass1: input ~$0,0446, tổng ~$0,0921 / 92 request = $0,0010/request (có resume đọc lại trong 92 request này).
- Nếu Qwen hit cache 84% như DS, input ch11 chỉ giảm $0,0106 → $0,0032. Tiết kiệm tối đa ~$0,007/chapter phần Pass1 — không đáng đánh đổi.
- Output mới là tiền: reasoning 198.497 token = 96% completion, latency nhiều request 30–121s. Pass1 gửi `reasoning_effort=medium` (`reader_first.py:155`, l1_read mặc định medium) và `max_tokens=256000`, không cap `reasoning.max_tokens` cho Qwen4 (cap chỉ áp khi effort minimal/low trong `ai_providers.py:106-112`). Qwen nghĩ rất dài cho việc đọc thoại.

## Lỗi phụ trong code (không phải gốc cache tụt)

- `_StageCacheMonitor` (`session_cache.py:270-311`): một lần hit ngẫu nhiên là `mode=cached` vĩnh viễn (`hits == 0` mới được chuyển no_cache). Qwen hit 4 lần rời rạc nên monitor không bao giờ chốt no-cache để cắt history. May là epoch 8 turn + packet compact giữ history nhỏ sẵn nên thiệt hại thấp.
- Translation payload không gửi `prompt_cache_key` (chỉ Chaos/FPT có). Probe cho thấy key không cứu được dạng ảnh-đổi trên Qwen River, nên đây không phải fix.
- Cast registry trong no-cache mode được tính lại mỗi turn và đặt trước turn blocks trong packet (`reader_first.py:482-486`, `pass1_read.py:59-76`) — packet gãy prefix ở gần đầu. Nhưng probe 4 cho thấy kể cả prefix hoàn hảo, ảnh đổi vẫn giết cache Qwen, nên đây chỉ là yếu tố phụ.

## Khuyến nghị

1. Đừng đuổi % cache trên lane Qwen Pass1 — không đạt được khi mỗi lượt là ảnh mới, và tiền input đã rẻ nhờ prompt nhỏ.
2. Nếu chạy tiếp Qwen: cap reasoning Pass1 (effort low/minimal hoặc `reasoning.max_tokens` vài trăm) — cắt cả tiền output lẫn latency, đây mới là khoản lớn.
3. Pass2 text-only trên Qwen chưa được đo (job ngắt trước Pass2); probe text-only cho thấy cache sống nên Pass2 nhiều khả năng hit tốt. Cần một chapter chạy tới Pass2 mới kết luận được.
4. DS1214 vẫn là lane duy nhất đã chứng minh cache vision thật (79,5% Pass1, 90,6% Pass2 ở ch10).
