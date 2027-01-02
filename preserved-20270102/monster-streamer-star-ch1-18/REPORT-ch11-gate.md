# Monster's Streamer Star ch11 — gate (SovInfra Qwen3.8-27B)

Lệnh user: "Chạy thêm ch11 12 13 luôn đi"

- Project `a3fefda2ac63`, chapter `ccb2068a`, job `004d54b1`, 19 ảnh nguồn → 68 lát
- Lane: SovInfra `qwen3.8-27b`
- Kết quả: `completed_with_blockers`, mọi stage 68/68, output 68/68, wall 2.116s (~35 phút)
- Text objects 281, translated 164

## Lỗi còn lại (báo đầy đủ, không kèm fix)

- unique_blockers=157: missing_translation 59, preserve_conflict 43, retained_ink 37,
  story_object_missing_ocr 16, coverage_unchecked 1, waterfall_blocker 1, policy_pending 1
- Forensic raw|detect|clean|render (forensic-ch11/): boxes 281,
  mask_source kiuyha_fast 124 / text_segmenter 136 / closed_flat_island 19 / border_protected_display 2;
  flags no_ctd_letters_mask 124, retained_ink>=0.20 119, low_proposal_conf<0.25 60,
  empty_translation_with_source 36; residue retained_source_ink 30 + outside_box 20; render_blockers 0
- Eye-check mẫu p000/p008/p017/p025/p034/p042/p051/p059/p067 (contact-ch11.jpg):
  thoại chính đúng chỗ; p000 "TWENTY YEARS AGO" còn EN; p017 logo/title Hàn preserve;
  p042 SFX "QUIVER" còn EN preserve; p067 UI chat chữ nhỏ chồng/double-text ("ALEX?..." );
  end-card/credit p067 preserve nguyên. Chưa sạch, không claim đạt cổng.

## Ledger per-request (ledger-external.jsonl, slice ch11)

| Stage | Req | Prompt | Avg/req | Cached | Completion | Latency avg | Lỗi |
|---|---|---|---|---|---|---|---|
| Pass1 | 23 | 186.688 | 8.117 | 0 | 5.161 | 6,7s | 0 |
| Pass2 | 15 | 64.308 | 4.287 | 46.464 (72,3%) | 3.548 | 2,7s | 0 |
| Genre | 1 | 1.740 | 1.740 | 0 | 15 | 1,6s | 0 |
| Text_other (memory) | 1 | 2.617 | 2.617 | 0 | 219 | 4,0s | 0 |
| Tổng | 40 | 255.353 | | 46.464 (18,2%) | 8.943 | | 0 |

Cost: unknown (provider không trả cost; lane free). Reasoning tokens = 0 mọi request.
