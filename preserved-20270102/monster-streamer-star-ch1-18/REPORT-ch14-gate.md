# Monster's Streamer Star ch14 — gate (SovInfra Qwen3.8-27B, code a14df763)

Lệnh user: "Ok chạy tiếp đi vẫn qwen3.8 27b của sovinfra cho nhanh" + "Chạy đến sáng nếu bộ này hết chapter thì mở project manga và tìm 1 bộ mới ra có nhìu chap để chạy"

- Project `a3fefda2ac63`, chapter `fdc50c60`, job `cbd3f5b2`, 20 ảnh nguồn → 67 lát
- Lane: SovInfra `qwen3.8-27b`
- Kết quả: `completed_with_blockers`, mọi stage 67/67, output 67/67, wall 1.034s (~17 phút)
- Text objects 241, translated 122

## Lỗi còn lại (báo đầy đủ, không kèm fix)

- unique_blockers=96: missing_translation 42, preserve_conflict 29, retained_ink 21,
  coverage_unchecked 2, translation_language 2, policy_pending 1
- Forensic raw|detect|clean|render (forensic-ch14/): boxes 241,
  mask_source kiuyha_fast 119 / text_segmenter 116 / closed_flat_island 5 / border_protected_display 1;
  flags no_ctd_letters_mask 119, retained_ink>=0.20 103, empty_translation_with_source 60,
  low_proposal_conf<0.25 59; residue retained_source_ink 19 + outside_box 3; render_blockers 0
- Eye-check mẫu p000/p008/p016/p025/p033/p041/p050/p058/p066 (contact-ch14.jpg):
  thoại chính đúng chỗ; credit p000 preserve nguyên; SFX Hàn p008/p025 preserve (đúng luật giữ SFX/credit);
  p041 SFX "DROOP" còn EN; p066 double-text "I'M GOING..." chồng trên chữ Việt
  "TAO SẼ DẠY MÀY BÀI HỌC!!!"; end-card p066 preserve. Chưa sạch, không claim đạt cổng.

## Ledger per-request (ledger-external.jsonl, slice ch14)

| Stage | Req | Prompt | Avg/req | Cached | Completion | Latency avg | Lỗi |
|---|---|---|---|---|---|---|---|
| Pass1 | 23 | 173.431 | 7.541 | 0 | 4.006 | 5,1s | 0 |
| Pass2 | 5 | 12.076 | 2.415 | 0 | 1.985 | 3,0s | 0 |
| Genre | 1 | 1.310 | 1.310 | 0 | 9 | 1,3s | 0 |
| Text_other (memory) | 1 | 1.459 | 1.459 | 0 | 178 | 2,5s | 0 |
| Tổng | 30 | 188.276 | | 0 (0%) | 6.178 | | 0 |

Cost: unknown (provider không trả cost; lane free). Reasoning tokens = 0 mọi request.
Lưu ý cache: Pass2 chỉ 5 request và cached 0% ở ch14 (ch11–13 Pass2 cache 62–72%),
prompt Pass2 nhỏ hơn nhiều (12k so với 60–380k) trên code a14df763.
