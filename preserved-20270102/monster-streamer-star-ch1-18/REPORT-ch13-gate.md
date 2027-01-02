# Monster's Streamer Star ch13 — gate (SovInfra Qwen3.8-27B)

Lệnh user: "Chạy thêm ch11 12 13 luôn đi"

- Project `a3fefda2ac63`, chapter `3c4a6f65`, job `a9a27d41`, 18 ảnh nguồn → 61 lát
- Lane: SovInfra `qwen3.8-27b`
- Kết quả: `completed_with_blockers`, mọi stage 61/61, output 61/61, wall 1.372s (~23 phút)
- Text objects 299, translated 149
- Dừng tại đây, không chạy ch14. Không commit/push.

## Lỗi còn lại (báo đầy đủ, không kèm fix)

- unique_blockers=116: missing_translation 49, preserve_conflict 36, retained_ink 15,
  story_object_missing_ocr 13, coverage_unchecked 1, waterfall_blocker 2, policy_pending 1
- Forensic raw|detect|clean|render (forensic-ch13/): boxes 299,
  mask_source kiuyha_fast 151 / text_segmenter 128 / closed_flat_island 19 / border_protected_display 1;
  flags no_ctd_letters_mask 151, retained_ink>=0.20 118, low_proposal_conf<0.25 72,
  empty_translation_with_source 51; residue retained_source_ink 12 + outside_box 7; render_blockers 0
- Eye-check mẫu p000/p007/p015/p022/p030/p038/p045/p053/p060 (contact-ch13.jpg):
  thoại chính đúng chỗ; credit p000 preserve nguyên; p015 ghi chú nhỏ còn EN
  ("Jessi? Alexandros II keeps trembling") + SFX "QUIVER"; p030/p038 SFX Hàn preserve;
  end-card p060 preserve. Chưa sạch, không claim đạt cổng.

## Ledger per-request (ledger-external.jsonl, slice ch13)

| Stage | Req | Prompt | Avg/req | Cached | Completion | Latency avg | Lỗi |
|---|---|---|---|---|---|---|---|
| Pass1 | 21 | 164.873 | 7.851 | 0 | 5.115 | 6,8s | 0 |
| Pass2 | 15 | 59.721 | 3.981 | 42.112 (70,5%) | 3.383 | 2,8s | 0 |
| Genre | 1 | 1.455 | 1.455 | 0 | 13 | 1,4s | 0 |
| Text_other (memory) | 1 | 2.410 | 2.410 | 0 | 125 | 2,6s | 0 |
| Tổng | 38 | 228.459 | | 42.112 (18,4%) | 8.636 | | 0 |

Cost: unknown (provider không trả cost; lane free). Reasoning tokens = 0 mọi request.
