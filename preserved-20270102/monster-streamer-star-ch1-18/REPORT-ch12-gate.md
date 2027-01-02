# Monster's Streamer Star ch12 — gate (SovInfra Qwen3.8-27B)

Lệnh user: "Chạy thêm ch11 12 13 luôn đi"

- Project `a3fefda2ac63`, chapter `87ca93a3`, job cuối `42d37c40` (job đầu `30149f10` bị VM/runtime restart giết ở render 0/70; resume tái dùng detect+clean, translate đọc lại)
- 18 ảnh nguồn → 70 lát, lane SovInfra `qwen3.8-27b`
- Kết quả: `completed_with_blockers`, mọi stage 70/70, output 70/70,
  wall lượt đầu 1.467s tới render + lượt resume 1.003s
- Text objects 325, translated 177

## Lỗi còn lại (báo đầy đủ, không kèm fix)

- unique_blockers=188: missing_translation 73, preserve_conflict 66, retained_ink 34,
  coverage_unchecked 8, story_object_missing_ocr 5, waterfall_blocker 2, policy_pending 2
- Forensic raw|detect|clean|render (forensic-ch12/): boxes 325,
  mask_source kiuyha_fast 146 / text_segmenter 162 / closed_flat_island 16 / border_protected_display 1;
  flags no_ctd_letters_mask 146, retained_ink>=0.20 132, low_proposal_conf<0.25 68,
  empty_translation_with_source 63; residue retained_source_ink 27 + outside_box 17; render_blockers 0
- Eye-check mẫu p000/p008/p017/p026/p035/p043/p052/p061/p069 (contact-ch12.jpg):
  thoại chính đúng chỗ; credit p000 preserve nguyên; p035 SFX "HMM" còn EN,
  p043 SFX Hàn preserve; p061 UI chat còn nguyên EN toàn bộ, username Hàn thành ô tofu;
  end-card p069 preserve. Chưa sạch, không claim đạt cổng.
- Pass2 phình bất thường: 127 request cho cả 2 lượt (ch10: 5, ch11: 15), 1 request error
  không status; prompt Pass2 382.496 gần bằng Pass1 2 lượt.

## Ledger per-request (ledger-external.jsonl, slice ch12 gồm cả 2 lượt)

| Stage | Req | Prompt | Avg/req | Cached | Completion | Latency avg | Lỗi |
|---|---|---|---|---|---|---|---|
| Pass1 | 46 | 348.883 | 7.584 | 0 | 11.789 | 6,2s | 0 |
| Pass2 | 127 | 382.496 | 3.012 | 239.360 (62,6%) | 16.277 | 4,5s | 1 |
| Genre | 1 | 1.353 | 1.353 | 0 | 15 | 1,3s | 0 |
| Text_other (memory) | 1 | 2.414 | 2.414 | 0 | 210 | 3,3s | 0 |
| Tổng | 175 | 735.146 | | 239.360 (32,6%) | 28.291 | | 1 |

Cost: unknown (provider không trả cost; lane free). Reasoning tokens = 0 mọi request.
