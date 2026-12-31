# Academy Veteran ch5 — báo cáo cổng sau fix OPEN (2026-12-30)

> Đây là báo cáo cổng còn thiếu trước khi mở ch6. Worker cũ đã fix OPEN
> (commit `32ec4e3`) rồi tự mở ch6 mà chưa gửi báo cáo này — sai quy trình.
> Coordinator đã dừng ch6; vòng này chỉ verify cổng ch5, **không chạy/resume
> ch6 hay chapter nào**.

## 1. Verdict cổng

**Cổng ch5 QUA về code fix, còn 1 lỗi nhẹ chấp nhận-có-ghi-nhận (p060 residue)
và output ch5 đã lưu trên disk vẫn là bản render cũ.** Điều kiện mở lại ch6:
user duyệt báo cáo này (xem §7). Không tự resume.

- Code: manga-main `feat-project` HEAD = `32ec4e3` = `origin/feat-project`
  (đã push), main nguyên, 11 untracked tests giữ nguyên, không sweep.
- Chapter: `5d5ae09b`, 87 slice, 200 box. Forensic chạy lại đủ 87/87 →
  `forensic-ch5-gate/` (SUMMARY.md, metrics.json/csv, sheets/ 87, crops/ 16,
  after-render/ 87 slice re-render bằng code `32ec4e3`,
  contact_before_after.jpg).
- Gate hồi quy chạy lại độc lập (`gate_verify.py`, re-render + verify_cleanup
  ch5 87 + ch4 96 = **183 slice**): tái lập đúng `gate_open_fixes.log` của
  worker cũ (ch5 residue retained 16 + outside_box 30; guards
  non_story_smear_preserved 3, tiny_fragment_skipped 1, uncleaned_source_box 3,
  below_readable_floor 0; ch4 residue 48+43, uncleaned 25, smear_preserved 1).
  Worker cũ có gate/re-verify thật (`gate_open_fixes.py/.log`,
  `forensic-ch5/open-fix/` crop p000/p024/p048/p086) — chỉ thiếu báo cáo gửi user.
- Test: `tests/test_academy_ch5_open_fixes.py` 5/5 PASS chạy thật bằng
  `.venv/bin/python` (pytest vắng trong venv như đã ghi ở REPORT-ch5.md §5.7).

## 2. Commit 32ec4e3 fix đúng OPEN nào

| OPEN (REPORT-ch5.md §5) | Fix trong 32ec4e3 | Verdict sau verify |
|---|---|---|
| p024 biển nghiêng tràn mép | `page_renderer.py`: ui/system sign không có angle → PCA trên letters mask (wide letter_bounds, eig ratio ≥4, góc 8–35°) → angle_deg | **Hết thật** (§3) |
| p086 credit smear + p000 title below-floor | `seed_retained_share` mới (`cleanup_verification.py`) + non_story half-erased (share ≥0,12) → repaint raw credit (union fragment chồng nhau); tiny skip/fragment ≤72×56 → không vẽ | **Hết thật** (§3) |
| Retained_ink blocker 82 | Delta branch của verify_cleanup đổi sang ink-restricted (trước: unchanged/toàn seed grown gồm nền bubble → bubble trắng sạch ~0,61 > ngưỡng 0,55) | **Phần lớn false, đã triage định lượng** (§4) |
| p060#2 residue nhẹ | Không fix (retained 0,06 dưới mọi ngưỡng guard) | **Còn lỗi nhẹ thật** (§3) |

Fix vòng trước `77433a88` (echo tên riêng p020; SFX uncleaned guard
p048/p059/p071) verify lại trong gate này: uncleaned guard kích đúng 3 box
đó ở ch5, 0 box khác; contact before/after xác nhận hết đè chữ.

## 3. Eye-check full-res + số pixel (before = render đã lưu, after = re-render 32ec4e3)

Ảnh: `forensic-ch5-gate/contact_before_after.jpg` (p024/p086/p000/p060/p048/
p059/p071/p020), crop native `forensic-ch5/open-fix/crop_*.jpg`,
sheet raw|detect|clean|render `forensic-ch5-gate/sheets/page_*.jpg`.

- **p024 biển**: before chữ trục thẳng tràn trái/dưới biển; after xoay theo
  biển (~14,7°), nằm trọn trong panel, đọc rõ (cỡ chữ nhỏ hơn before vì fit
  theo góc — chấp nhận được). Diff before/after 41.252 px (>16). **Hết.**
- **p086 credit**: before smear "A…NS…M"; after "Read at ASURASCANS.COM for
  the fastest releases" nguyên vẹn (seed_retained_share p086 = 0,432 và
  fragment chồng 1,0; ngưỡng preserve 0,12; credit tẩy sạch ≤0,06). Diff
  61.462 px. **Hết** (policy preserve credit thay vì smear).
- **p000**: credit ASURASCANS.COM nguyên vẹn (share 0,159), fragment kiến
  "Học viện" 46×34 bị skip (tiny_fragment_skipped=1), below_readable_floor
  1→0. Title "Thành cao thủ học viện" render đủ; còn vệt glyph Hàn mờ nhỏ sau
  chữ title (retained forensic 0,0855, ink 20.950 px) — nhẹ, ghi nhận.
  Diff 22.527 px. **Hết OPEN, residue title nhẹ còn.**
- **p060#2 "Rụp"**: nét Hàn còn thấy quanh chữ Việt (retained 0,06, ink
  2.798 px; cả "Mò" phía trên cũng còn nét mảnh). Before/after không đổi.
  Hạ ngưỡng guard xuống mức này sẽ preserve cả SFX đã clean đạt
  (p006/p026/p029 retained 0,089–0,11 render đạt bằng mắt) nên không fix
  bằng ngưỡng; gốc là clean mask chưa phủ hết nét. **Còn lỗi nhẹ thật,
  không chặn cổng nếu user chấp nhận; fix tận gốc thuộc clean mask, việc riêng.**
- **p020/p048/p059/p071** (fix 77433a88): tên "Esmeralda Risnerger." render
  đủ trong hộp (after-fix có inject translation — manifest đã lưu vẫn rỗng
  vì fix nằm ở translation guard, chỉ ngăn mất thoại ở run sau); SFX
  p048/p059/p071 preserve raw, hết đè glyph, smear p071 đã gỡ. Diff p048
  16.223 / p059 79.456 / p071 25.910 px.
- **Mẫu sạch**: p040 sheet raw|detect|clean|render — clean trắng sạch, render
  trong bubble, đọc rõ. Forensic flag không đổi so với REPORT-ch5.md §2
  (bubble_rect_only 64, empty_translation 36, no_ctd_mask 26,
  retained≥0,20 chỉ 5 box).

Lưu ý: 24/87 slice ch5 diff >200 px so với render đã lưu — phần lớn là hệ quả
77433a88+32ec4e3 (guard/preserve/angle) cộng re-render từ manifest, không
phải hồi quy mới; guard counts khớp kỳ vọng từng box lỗi đã biết.

## 4. Retained_ink 82 — triage định lượng

- Blocker gốc: unique retained_ink 82 (finish_blockers retained 74).
  Forensic ink-restricted trên 174 box đo được: **median 0,0**; ≥0,20 chỉ
  **5 box**, ≥0,10 là 6, ≥0,05 là 15. Tức đa số blocker là false do delta
  branch đo trên seed grown (nền bubble không đổi bị tính retained).
- Sau fix, verify_cleanup trên ch5 còn **46 residue entry**
  (retained_source_ink 16 + retained_source_ink_outside_box 30). Đối chiếu
  từng entry với forensic ratio: outside_box 30/30 có forensic <0,09
  (đa số ~0,0–0,02, gồm cả box trùng lặp cùng box_id) → false hệ thống
  còn lại của nhánh outside_box, chưa fix trong 32ec4e3. retained 16 entry:
  chỉ 5 box forensic ≥0,20 và cả 5 đã rõ: p059#0 0,747 + p048#3 0,423
  (SFX chưa tẩy → nay preserve), p024#0 0,283 (nền biển tối tính là ink,
  clean sạch bằng mắt), p032#0 0,216 (khung viền thought), p059#3 0,424
  (85 px ink trên art/khói, không chữ). Còn lại 0,0–0,11: p029 SFX 0,11,
  p000 title 0,086, p086 credit 0,075 (nay preserve), p042 0,063, p060 0,06,
  p071 0,058 (nay preserve) — residue nhẹ thật ở vài SFX/title, không phải
  mất thoại/đè chữ.
- **Verdict hệ thống**: retained_ink 82 chủ yếu là false alarm của gate nội
  bộ; fix 32ec4e3 cắt đúng nhánh gây false chính. Nhánh outside_box vẫn
  over-flag (30 entry, forensic ~0) — OPEN kỹ thuật còn lại, không che lỗi
  thật nào trong ch5 theo eye-check mẫu nặng ở trên. Ch4 sau fix residue
  48+43 tương tự (gate 183 slice) — cùng pattern, chưa triage từng box ch4.

## 5. Cache ch5 (nhắc lại, từ ledger-analysis-ch5.md)

52 req (47 ok/5 err), prompt 424.952, cached 270.592 (**63,7%** aggregate),
uncached/req 2.968, cost **unknown** (không field cost). River DS1214 36 req
0 err, prompt 367.188, cached 68,5%. TokenRouter Kimi 16 req (11 ok, 4×429 +
1×400), prompt 57.764, cached 32,8%. Lane switch sang River ghi
2026-12-30T08:51:03Z; project store provider cuối run = River.

## 6. Trạng thái ch6 đã dừng + checkpoint

- Job `05c60e1f`, chapter `3b1caa0c`, 88 slice: detect 88/88 done (562,3s),
  translate 88/88 done (403,8s, 154 vùng đã dịch), clean đang chạy khi dừng
  (coordinator ghi 66/88; disk có 67 file clean_*.png), review/render/finish
  chưa chạy, output 0 file. Ledger job: 37 req River DS1214, prompt 248.490,
  cached 112.640 (**45,3%**), cost unknown. Server 8127 đã tắt;
  `ai_mode_job.json` trên disk còn status "running" (stale, không có process).
- Checkpoint trên disk: `data/processed/3b1caa0c/` có manifest.json (+ .bak),
  masks/, clean từng slice, ai_mode_job.json kèm ledger/settings/story_notes.
  Resume khả thi theo hướng: khởi động lại server cùng XDG/project store,
  để job resume từ stage clean (detect/translate đã persist trong manifest,
  không tốn lại 37 req dịch) — **nhưng chưa verify cơ chế auto-resume của
  server trong vòng này**; trước khi resume cần check job có tự nhặt lại
  stage clean dở hay chạy lại clean từ đầu (clean là local CTD+LaMa, chạy lại
  không tốn API). Không tự resume khi chưa có lệnh user.

## 7. OPEN còn lại + điều kiện mở lại ch6

1. p060 SFX residue nhẹ (+ vệt title p000) — chấp nhận hay fix clean mask
   trước, user chốt.
2. verify_cleanup nhánh outside_box over-flag (30 entry ch5, forensic ~0) —
   fix kỹ thuật riêng, không chặn nội dung.
3. Output ch5 trên disk vẫn là render cũ (trước 77433a88/32ec4e3); bản
   after-render nằm ở `forensic-ch5-gate/after-render/`. Muốn output chính
   thức cập nhật thì re-render/re-run finish cho ch5 — việc riêng, cần lệnh.
4. Artifact thiếu như PROTOCOL (26 box kiuyha_fast không CTD mask, bubble
   rect-only 64/200, anchor không persist); title_policy_pending p035 còn mở.

**Điều kiện mở lại ch6**: user duyệt báo cáo cổng này + chốt mục 1 (chấp nhận
residue nhẹ) và cách resume (§6). Lane hiện tại River DS1214 trực tiếp.
