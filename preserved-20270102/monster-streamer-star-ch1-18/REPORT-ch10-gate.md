# Monster's Streamer Star ch10 — gate + prompt/image bloat (SovInfra Qwen3.8-27B)

Lệnh user: "Hmm qwen3.8 27b chạy bên sovinfra ngon rồi vậy chạy tiếp ch10 của bộ gần nhất đi"
+ "Nhận lúc chap 10 đang chạy theo dõi quá trình system prompt chạy cùng với ảnh để xem đang lãng phí ở đây và cái gì bị phình"

- Project `a3fefda2ac63`, chapter `4ed18255`, job `2092c583`, 18 ảnh nguồn → 69 lát
- Lane: SovInfra `qwen3.8-27b` (vision, reasoning mặc định none)
- Kết quả: `completed_with_blockers`, mọi stage 69/69, output 69/69, wall 1.489s (~25 phút)
- Không chạy ch11. Không commit/push.

## Lỗi còn lại (báo đầy đủ, không kèm fix)

- unique_blockers=110: missing_translation 46, preserve_conflict 34, retained_ink 14,
  story_object_missing_ocr 12, coverage_unchecked 2, page_not_processed 1, waterfall_blocker 1,
  policy_pending 2
- Eye-check mẫu p000/p005/p010/p020/p030/p040/p050/p060/p068 (contact-ch10.jpg):
  thoại chính đúng chỗ, credit p000 preserve nguyên, end-card p068 preserve;
  SFX Hàn preserve (p005, p030, p040); p030 sót "I CAN'T" chồng trên chữ Việt (double-text);
  UI chat chữ nhỏ p020 còn chữ li ti chưa sạch. Chưa sạch, không claim đạt cổng.

## Ledger per-request (physical, ledger-external.jsonl)

| Stage | Req | Prompt | Avg/req | Cached | Completion | Latency avg | Lỗi |
|---|---|---|---|---|---|---|---|
| Pass1 | 23 | 170.527 | 7.414 | 0 | 4.408 | 5,6s | 0 |
| Pass2 | 5 | 13.479 | 2.696 | 0 | 2.655 | 4,3s | 0 |
| Genre | 1 | 1.464 | 1.464 | 0 | 13 | 1,4s | 0 |
| Text_other (memory) | 1 | 1.915 | 1.915 | 0 | 214 | 4,2s | 0 |
| Tổng | 30 | 187.385 | | 0 (0%) | 7.290 | | 0 |

Cost: unknown (provider không trả cost; lane free trial). Reasoning tokens = 0 mọi request.

## System prompt + ảnh: phình/lãng phí ở đâu

1. **System prompt KHÔNG phình.** Pass1 system cố định 2.839 chars (~700–800 token),
   Pass2 system cố định 3.518 chars. Messages tối đa 3 (system + user; history nhét trong user).
   History Pass1 tối đa 1.126 chars, Pass2 tối đa 4.501 chars rồi reset — không có
   append-only history phình xuyên chapter trong payload thật.
2. **Ảnh chiếm gần hết prompt.** Pass1 prompt 170.527/187.385 tổng (91%).
   Mỗi request 2–3 lát 900px rộng, cao 1.490–5.245px, tổng upload 81,8MB PNG.
   Text mỗi Pass1 request chỉ ~3,5k chars (~900 token) so với prompt 6.300–8.944
   → ~85–90% token là ảnh (~1 token / ~950 pixel).
3. **Cache = 0% trên SovInfra dù system đóng băng.** Mọi request cached_tokens=0,
   created_cache_tokens gần bằng toàn bộ prompt. Probe riêng: text-only cùng system
   lặp lại thì hit 768/826 token; thêm ảnh (dù system giống hệt) thì 0/3 hit.
   → Prefix cache của SovInfra không ăn khi có ảnh; system ~750 token × 23 request
   (~17k token) + Pass2 system × 5 đều trả full giá mỗi lần. Đây là lãng phí lớn nhất
   phía text, nhưng vẫn nhỏ so với token ảnh.
4. **So với River DS1214 (ch9 xấp xỉ):** Pass1 avg prompt 7.414 vs 4.665 (tokenizer ảnh
   Qwen nặng hơn ~59%/request), nhưng completion 4.408 vs ~49k (reasoning DS1214),
   latency 5,6s vs 11,0s, Pass2 chỉ 5 request vs 17, prompt avg 2.696 vs 4.202.
   Tổng prompt ch10 187k cho 69 lát; đổi lại cache 0% (River Pass1 cached ~30%, Pass2 ~44%).
5. **Lãng phí nhỏ:** genre classify 1 request 1.464 prompt mỗi chapter dù series đã biết;
   max_tokens=65.536 đặt thừa (completion thật tối đa vài trăm) — không tốn token thật,
   chỉ là trần. Ảnh PNG lossless 81,8MB upload: tốn băng thông/thời gian, không tốn token
   thêm so với cùng kích thước pixel.

Kết luận: cái phình là **token ảnh Pass1 + cache 0% của lane**, không phải system prompt
hay history Project. Muốn giảm: giảm pixel/lát gửi Pass1 (rủi ro OCR chữ nhỏ),
gộp nhiều lát/request hơn, hoặc lane có prefix cache ăn cả khi có ảnh.
