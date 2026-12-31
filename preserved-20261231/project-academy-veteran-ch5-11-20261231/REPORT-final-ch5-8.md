# Academy Veteran ch5–8 — báo cáo cuối (2026-12-30/31)

> Quy trình đã chạy: xong từng chapter thì dừng, forensic
> raw | detect (Kiuyha+CTD) | clean | render toàn slice, eye-check toàn bộ
> grid, trace/fix lỗi nặng, render lại output chính, rồi mới mở chapter
> tiếp. **Không commit/push.** Working tree còn nhiều sửa đổi song song
> của user (17 file tracked + untracked mới) — báo cáo này chỉ khẳng định
> các fix nêu tên dưới đây, không khẳng định toàn bộ diff là của vòng này.

## 1. Verdict từng cổng

| Chapter | Chapter ID | Slice | Job cuối | Verdict cổng |
|---|---|---:|---|---|
| ch5 | `5d5ae09b` | 87 | `039000f54b54458483129274834254e6` | Qua từ vòng trước (`REPORT-ch5-gate.md`); residue SFX nhẹ p060 + vệt title p000 còn OPEN |
| ch6 | `ef282f25` | 88 | `cf54d655d894424082205830770f1fac` completed_with_blockers | **Qua sau fix**: mất thoại double-bubble p039/p040 hết thật trên output chính; SFX Hàn preserve còn OPEN |
| ch7 | `13b9bc8b` | 93 | `d29b34642cf149c0be0ef3a0e807f945` completed_with_blockers | **Qua sau fix**: dialogue không mất; SFX lớn partial-clean nay preserve thay vì đè chữ; SFX Hàn/fragment còn OPEN |
| ch8 | `5826021d` | 88 | `cc1e6ffa2a6448a3a9bb4f2637ed219b` completed_with_blockers | **Qua sau fix**: 2 bubble trống p013/p038 đã có thoại trên output chính; ant_text p041 + SFX Hàn còn OPEN |

Không chapter nào “sạch”: cả ba job ch6–8 đều `completed_with_blockers`.
Verdict dựa eye-check toàn slice + exact re-render + diff output chính,
không dựa gate nội bộ. Metric `retained_ink` của script forensic flawed
(letters_mask chứa nền bubble trắng, baseline ~0,61; flag ≥0,20 ở
185/229 box ch6, 196/269 ch7, 176/279 ch8) nên **không** dùng làm verdict.

## 2. Request / prompt / cache thật (ledger-external.jsonl + job ledger)

Cost: **unknown** ở mọi chapter — job `cost_usd=null`,
`total_cost_usd=null`, mọi request `unknown_cost_requests`; ledger không
có field cost. Không ghi cost 0 (số 0.0 trong log runner là placeholder).

### ch5 — 52 req, prompt 424.952, cached 270.592 (63,7%), completion 34.349

| Provider/model | Req | Prompt | Cached | Cache % | Completion | Reasoning | Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| River `deepseek-ai/DeepSeek-V4.1-Flash-1214` | 36 | 367.188 | 251.648 | 68,5% | 28.641 | 12.898 | 0 |
| TokenRouter `moonshotai/kimi-k3.2-flash` | 16 | 57.764 | 18.944 | 32,8% | 5.708 | 615 | 5 |

Kimi fallback sang River từ ch5; từ đó lane giữ River DS1214.

### ch6 — tách attempt, không trộn thành một run sạch

| Attempt (River DS1214) | Req | Prompt | Cached | Cache % | Completion |
|---|---:|---:|---:|---:|---:|
| Attempt cũ 09:51–09:56 UTC (archive) | 37 | 248.490 | 112.640 | 45,3% | 47.277 |
| Fresh attempt 11:11–11:19 UTC | 37 | 229.352 | 102.912 | 44,9% | 46.756 |
| **Resume job cuối** 13:05–13:11 UTC | **38** | **270.983** | **133.120** | **49,1%** | **54.359** |
| Memory-chapter sau job | 1 | 3.111 | 0 | 0% | 11.156 |
| Tổng mọi attempt + memory | 113 | 751.936 | 348.672 | 46,4% | 159.548 |

Checkpoint translate resume **không tái dùng** (server log:
`Reader-First checkpoint Pass 1 discarded`, 198 rows discarded) — tốn
lại 38 request thật. Route job cuối: vision 30 req prompt 179.054
cached 63.488; text 8 req prompt 91.929 cached 69.632. Reasoning 35.766.

### ch7 — River DS1214

|  | Req | Prompt | Cached | Cache % | Completion | Reasoning |
|---|---:|---:|---:|---:|---:|---:|
| Job | 40 | 305.040 | 152.320 | 49,9% | 56.530 | 35.059 |
| Memory-chapter | 1 | 2.903 | 0 | 0% | 2.394 | — |
| Tổng ledger ch7 | 41 | 307.943 | 152.320 | 49,5% | 58.924 | 37.075 |

Route job: vision 31 req prompt 195.587 cached 69.120; text 9 req
prompt 109.453 cached 83.200. Stage: detect 377,3s, translate 451,3s
(204 vùng), clean 807,7s, review 995,9s, render 1.217,2s, finish 198,8s;
wall 4.071s. Warning: unique_blockers=103 (missing_translation 26,
render_fit 12, retained_ink 57, page_not_processed 4…), qc_queue 40.

### ch8 — tách attempt (VM/service restart + 1 lần bị stop giữa resume)

| Attempt (River DS1214) | Req | Prompt | Cached | Cache % | Completion |
|---|---:|---:|---:|---:|---:|
| Attempt 1 (killed ở review) | 40 | 379.565 | 224.768 | 59,2% | 64.675 |
| Resume 1 (bị POST /stop, cancelled ở translate) | 1 | 4.864 | 0 | 0% | 13.687 |
| **Resume 2 job cuối** | **36** | **381.956** | **247.296** | **64,7%** | **33.033** |
| Memory-chapter | 1 | 2.061 | 0 | 0% | 4.214 |
| Tổng mọi attempt + memory | 78 | 768.446 | 472.064 | 61,4% | 115.609 |

Checkpoint Pass 1 resume cũng bị discard (241 rows) nên translate tốn
lại; detect/clean checkpoint được giữ (detect 1,3s, clean 141,3s ở job
cuối). Route job cuối: vision 29 req prompt 297.890 cached 183.296;
text 7 req prompt 84.066 cached 64.000. Stage job cuối: translate
424,4s (202 vùng), review 2.500,2s, render 3.770,9s, finish 219,9s;
wall resume2 7.079s. Warning: unique_blockers=194 (render_fit 53,
retained_ink 99, missing_translation 20, page_not_processed 5,
preserve_conflict 5, qc_error 2…), qc_queue 61.

## 3. Ch6 — trace, fix, gate

Eye-check 88/88 slice (`forensic-ch6/grids/`). Dialogue thường tốt;
lỗi nặng:

1. **p039/p040 double-bubble mất thoại thị giác**: translation đủ nhưng
   render một dòng ant-text ở eo bubble (size 25/13, preferred 93/85).
   Gốc: `detector_anchors → ink_cluster_bounds` chỉ lấy dominant ink
   cluster ở một lobe; `_placement_outline` narrow outline xuống lobe
   đó, bỏ lobe còn lại. Fix `_placement_outline(..., letter_bounds)`:
   letter_bounds phủ ≥0,15 ở ≥2 chamber thì giữ union outline; truyền
   letter_bounds chỉ cho container bubble/spiky + role dialogue/thought/
   whisper/shout/dark_threat (SFX không đi đường này). Sau fix exact
   re-render p039 size 63/5 dòng clear, p040 size 77/7 dòng clear,
   chữ đúng lobe, eye-check đọc rõ.
2. **Bug `app.locks`**: pre-render rescue import module không tồn tại,
   manifest update sau LaMa rescue fail lặng (5 lần). Fix import sang
   `app.manifest_utils.get_page_lock` + regression test bắt manifest save.
3. **p080 slide partial-clean smear**: clean biến glyph tím thành blob,
   guard cũ (retained ≥0,75, ink_diff <10) miss (0,567 / 13,3), vẽ
   “Trượt” low-contrast đè blob. Thêm nhánh seed share ≥0,60
   (slide 0,825; SFX đã clean ch6 ≤0,37) → preserve raw + blocker.

Gate: exact re-render ch6 88 + ch5 87 = 175 slice
(`gate-ch6-result.json`): ch6 guards clear 172, ant_text 2
(p025 SFX size 14; p035 size 41 đọc được, preferred 85 inflated),
mask_overflow 2 (contained, size 79/96), uncleaned 4, low_contrast 2,
stacked 1; residue retained 14 + outside 3. Ch5: clear 150,
uncleaned 3, mask_overflow 5, ant_text 1. Render lại output chính ch6
qua global render: **chỉ p039/p040/p080 đổi** (>200px), đúng 3 slice
fix. Contact: `forensic-ch6/contact_main_before_after_worst.jpg`.

OPEN ch6: SFX Hàn preserve p053 FLASH, p079 flash, p080 shhh+slide
(translation không hiển thị); p035 residue “worry/bout” +
process_required/QC error; p062 `?!` lệch góc; sign p050/p056 không
nghiêng; SFX lệch/clip/residue nhẹ rải rác; missing_translation 20
phần lớn fragment/duplicate chồng box, không mất dialogue chính.

## 4. Ch7 — trace, fix, gate

Eye-check 93/93 (`forensic-ch7/grids/`). Dialogue không mất, không ant
double-bubble. Lỗi nặng là SFX lớn partial-clean: p042 fragment
“Trượt-/-t-/-ing”, p044/p048/p056/p063/p073/p077/p080/p081/p084/p086–
p090 vẽ tiếng Việt đè glyph Hàn/smear; p072 SFX preserve toàn bộ.
Trace: CTD letters_mask chỉ phủ fragment glyph; seed share của SFX
hỏng chỉ 0,10–0,45 nên guard ch6 (seed ≥0,60) miss, trong khi retained
ink toàn box ≥0,55 trên ≥40k ink px. Fix nhánh large-display trong
`page_renderer.py`: retained ≥0,55, ink ≥40.000, ink_diff <40 và
(seed ≥0,10 hoặc seed None + retained ≥0,70) → preserve raw + blocker.
SFX lớn đã clean ch5/ch6 ở retained đó có seed ≤0,06 (trừ case đã
preserve). Exact verdict sau fix: p043/p044/p062/p071/p073/p077/p080/
p084/p086/p087/p088/p090 chuyển uncleaned; ch6 p064 cũng chuyển
preserve (trước “Vút” lệch + residue — chấp nhận được), ch5 p048/p059/
p071 giữ nguyên.

Render lại output chính ch7: 13 slice đổi (p041, p043, p044, p062,
p071, p073, p077, p080, p084, p086, p087, p088, p090), tất cả là
preserve raw SFX, hết double-text. Contact:
`forensic-ch7/contact_main_before_after_changed.jpg`.
Gate exact ch7 (`gate-ch7-result.json`, chạy trước fix large-display):
clear 180, ant_text 5 (size 29–91, preferred inflated 200), uncleaned 7,
low_contrast 4, mask_overflow 2, balloon_overset 1, stacked 1.

OPEN ch7: SFX Hàn preserve (kể cả 13 slice vừa chuyển) + fragment
p042; p014 thought nhỏ; p017/p048/p056 residue; p053 phone text không
nghiêng; p055 clean blur blob; p061/p066/p086 SFX lệch/clip;
missing_translation 26 phần lớn fragment/duplicate.

## 5. Ch8 — trace, fix, gate

Eye-check 88/88 (`forensic-ch8/grids/`). Chapter action, SFX Hàn lớn
dày đặc: render_fit 53 gồm uncleaned 50 — phần lớn preserve đúng policy
sau fix ch7, không đè chữ. Lỗi nặng thật:

1. **p013 bubble trống**: “DAMN IT...” → “Chết tiệt...” bị guard
   low_render_contrast reject candidate duy nhất, bubble trắng không chữ.
2. **p038 bubble trống**: “PHEW, THAT WAS CLOSE...” container None,
   region merged với cluster SFX xa → guard merged_source_box drop
   object, mất thoại.
3. p041 double-bubble ant_text size 21 (preferred 66) — đọc được ở
   full-res nhưng nhỏ; p077 “SO,” render tí hon trên output chính
   (exact per-slice size 51 clear — lệch global seam, chưa fix).

Fix `page_renderer.py`: (a) bubble low-contrast không reject nữa —
recolour ink nhìn thấy thành đen/trắng theo tone nền dưới ink, paint
và vẫn flag `low_render_contrast` review; (b) merged_source_box không
drop nữa — shrink region render về letter_bounds anchor + pad 28 rồi
paint ở đó. Exact sau fix: p013 low_contrast size 66 painted
“Chết tiệt...” đen trên bubble trắng; p038 clear size 55
“Phù, suýt nữa thì...” đúng bubble. Render lại output chính ch8:
**chỉ p013/p038 đổi** (6.074 / 3.986 px). Contact:
`forensic-ch8/contact_main_before_after_worst.jpg`.

OPEN ch8: SFX Hàn preserve ~50 object (translation SFX không hiển thị
là chủ yếu); p041 ant_text; p077 “Vậy,” tí hon (global seam);
p032/p034 SFX nhỏ/lệch; p084 footnote tiny; retained_ink 99 +
missing_translation 20 phần lớn false/fragment theo pattern ch5–7
(chưa triage từng box); qc_error 2, policy_pending 3.

## 6. Tests

- Trực tiếp fix: `test_academy_ch5_trace_fixes.py` +
  `test_double_bubble_regression.py` + `test_d4_d5_fixes.py`:
  20 passed (sau fix ch7). Contrast: 3 passed.
- Rộng hơn: double-bubble/academy/d4d5/seam/render-containment/
  preserve-ink: 52 passed.
- `test_ai_render_fixes_batch.py` + 3 file trên: 35 passed, 1 failed —
  `test_set_letter_bounds_preserves_multigroup_rect_and_cuts_double_lobe_only`
  fail **cả trên HEAD sạch** (verify bằng worktree `b41e7645`), cùng
  `test_frame_derived_size_is_a_ceiling_and_shrinks_for_overflow`:
  pre-existing, không do vòng này.
- Chưa chạy full test suite; chưa commit/push theo lệnh user.

## 7. OPEN / obstacles tổng

1. **Clean mask fragment là gốc chung**: CTD letters_mask phủ một phần
   glyph SFX lớn → clean smear/preserve. Guard hiện ngăn double-text
   bằng preserve, nhưng translation SFX không hiển thị ở ch6 (4),
   ch7 (13+), ch8 (~50). Fix tận gốc thuộc clean mask expansion —
   việc riêng, rủi ro art damage, chưa làm.
2. Checkpoint translate không tái dùng khi resume (ch6, ch8 đều
   discard Pass 1) → mỗi resume tốn lại ~36–38 request. Detect/clean
   checkpoint có giữ.
3. Global seam render lệch exact per-slice (ch8 p077 tí hon, ch7 p073
   Bốp nhỏ) — chưa trace/fix.
4. Ant_text preferred_size inflated (ch6 p035, ch7 5 case, ch8 p041)
   và sign/phone không nghiêng, SFX lệch/clip: lỗi vừa/nhẹ còn rải rác.
5. retained_ink/missing_translation blocker nội bộ over-flag
   (fragment/duplicate/nền bubble) — chưa triage từng box ch7/ch8.
6. Output chính ch5 vẫn là render cũ trước fix vòng trước (theo
   REPORT-ch5-gate); ch6/ch7/ch8 output chính đã render lại sau fix
   vòng này. Backup trước render: `backup-ch6/7/8-output-before-fix-render/`.

## 8. Artifact

- Forensic sheets/grids: `forensic-ch6/`, `forensic-ch7/`, `forensic-ch8/`
  (sheets raw|detect|clean|render đủ 88/93/88, grids eye-check).
- Contact/worst: `forensic-ch6/contact_main_before_after_worst.jpg`,
  `forensic-ch7/contact_main_before_after_changed.jpg`,
  `forensic-ch8/contact_main_before_after_worst.jpg`,
  `forensic-ch6/crops/before_after_p039.jpg`, `before_after_p040.jpg`,
  `forensic-ch6/crops/sfx_mask_*.jpg`.
- Job/log: `job-ch6.json`, `job-ch7.json`, `job-ch8.json`,
  `run-ch6-resume-b41e7645.log`, `run-ch7.log`, `run-ch8.log`,
  `run-ch8-resume.log`, `run-ch8-resume2.log`, `server-ch6/7/8.log`,
  `gate-ch6-result.json`, `gate-ch7-result.json`, `state.json`,
  `ledger-external.jsonl`.
- Output chính: `~/workspace/manga-main/data/output/ef282f25/`,
  `13b9bc8b/`, `5826021d/` (page_000… hết chapter).
