# Trace SFX leftover ch5 Academy Veteran — worker D (2026-12-30)

Code: `~/workspace/manga-main` feat-project `32ec4e3`. Chapter `5d5ae09b`, manifest
`data/processed/5d5ae09b/manifest.json` (87 slice, 200 box, 200 object).
Eye-check: sạch 36 / nhẹ 22 / nặng 29, SFX Hàn leftover 24/29 nặng.
**Không commit, không apply patch, không chạy chapter.** Patch đề xuất: `patch.diff` cùng thư mục.
Probe log: `detector-probe.log`, `segment-probe.log`.

## Kết luận đảo ngược giả thuyết ban đầu

Cơ chế (a) **không phải** "kiuyha_fast không có CTD mask nên rơi mất".
Nó là **policy preserve SFX chủ đích, đóng dấu reviewed tự động**, và CTD
segment được 26/26 box đó khi probe lại. Cơ chế (b) là **sàn confidence
0.30 của detect_fast** (cao hơn conf_threshold 0.25 của detector) +
fast path bỏ qua toàn bộ rescue của full detect; 1 slice (p065) detector
+ CTD đều mù thật.

## Số đo manifest ch5

| Hạng mục | Số |
|---|---|
| Box tổng | 200 (text_segmenter 162, kiuyha_fast 26, closed_flat_island 9, border_protected_display 3) |
| kiuyha_fast: safe_to_inpaint=False, mask=None, letters=None | 26/26 |
| kiuyha_fast + pass1_skip_clean=True | 24/26 |
| kiuyha_fast + translation trống | 24/26 |
| kiuyha_fast disposition=preserve (+editorial_reviewed=True) | 21 (đều kind=sfx) |
| Còn lại trong 24 skip | p035 title + fragment credit (2), p059 skip/non_story (1) |
| kiuyha_fast có translation, không skip | 2: p064 `ÁÁ!!`, p083 dialogue — vẫn mask=None/safe=False |
| preserve_regions toàn chapter | 24 = đúng 24 box skip trên |
| Object kind=sfx | 30: dịch+clean 9, preserve trống 21 |
| Empty translation toàn chapter | 40 (24 kiuyha_fast + 12 text_segmenter + 4 closed_flat) |
| Confidence box thấp nhất trong manifest | 0.304 — không box nào <0.30 tồn tại |
| finish_blockers | 81: retained_source_ink 74, dialogue_missing_translation 5, render_fit 1, title_policy_pending 1 — **0 blocker cho 21 SFX preserve** |
| Slice 0 box | p049, p065, p068 (p065 đầy SFX, state=needs_review/content_heavy_zero_box) |

21 SFX preserve: p013 덜컥, p018 음음-, p057 슥, p058 철퍽, p060 주물,
p061 으응, p064 악×2, p066 쿵, p067 팔랑, p069 하아, p070 스윽, p073 뚜뚜,
p074 촤, p075 꿀렁, p076 꿀렁×2, p077 촤악, p080 (src trống), p081 끼익, p086 파링.
9 SFX được dịch: p006 씨익, p026 끼익, p029 슥, p048 삐, p059 스윽, p060 주물+럭,
p071 스륵, p078 주르륵. Cùng một class, hai số phận — quyết định bởi
bubble-evidence/kind lottery ở Pass1, không phải policy nhất quán cho người đọc.

## Cơ chế (a): đường đi từng chặng

1. **Detect fast** `app/detector/kiuyha_detector.py:2937 detect_fast_boxes`:
   box kiuyha_fast, mask=None, safe_to_inpaint=False, class duy nhất
   `text`/free_text (detector không có class SFX). Đúng thiết kế: proposal cho Pass1.
2. **Pass1 prompt** `app/translation/reader_first.py:578`:
   "`sfx`: standalone sound effects drawn on art (**preserve original art**)".
   Cùng policy ở `waterfall_session.py:1075`.
3. **Pass2 loại SFX** `reader_first.py:1831`: kind title/sfx/skip ngoài bubble
   → không vào script dịch → vi_text trống. Waterfall L4
   `waterfall_session.py:2540-2545` y hệt: "never translate/erase".
4. **Skip+preserve** `app/ai_mode/chapter_flow.py:283-286`
   `_collect_pass1_skip_and_preserve`: kind=sfx + `_looks_like_art_text`
   (Hangul/CJK ≤8 ký tự, `chapter_flow.py:155-186` — mọi SFX Hàn ngắn đều qua)
   → `preserve = skip = True`. Đây là chỗ 24 box nhận pass1_skip_clean +
   preserve_region (rect nguyên box).
5. **Write-back** `chapter_flow.py:1098-1176`: kind=sfx không bubble →
   translation="", `editorial_disposition="preserve"`,
   `editorial_reviewed=True`, `clear_resolved_untranslated`. Tức hệ thống
   tự ký duyệt việc để nguyên tiếng Hàn; không blocker nào sinh ra.
6. **Clean** `app/page_processing.py:634-756` (deferred CTD): box trong
   preserve_region chỉ vào `ink_only_indices` — segment chạy để lấy
   `_preserve_letters` bảo vệ mực gốc, mask clean bị vứt
   (`_mask_array=None, safe_to_inpaint=False`); box pass1_skip_clean bị
   `continue` trước segment. Effective inpaint chỉ nhận
   `safe_to_inpaint and not deferred` (`page_processing.py:880-886`).
   Slice toàn SFX/skip: clean = copy raw (`page_processing.py:995-998`).
7. **Render**: translation trống → không vẽ gì. Nếu có translation mà
   chưa clean, guard `app/render/page_renderer.py:915-979` (77433a8)
   paste lại raw + verdict `uncleaned_source_box`, không vẽ đè — đúng
   an toàn, nhưng kết quả vẫn là SFX Hàn nguyên vẹn.
8. **Gate mù**: unverified/deferred loại trừ box trong preserve_region
   (`page_processing.py:1108-1120`); retained-ink finish blocker bỏ qua
   object translation trống (`app/manifest_utils.py:1529-1555`:
   "Residue on preserved SFX with no translation is artwork and does
   not block"). Ba lớp gate đều được dạy rằng preserve = cố ý = sạch.

**Probe segment lại 26/26 kiuyha_fast** (`segment-probe.log`): CTD/flat
segment thành công 26/26, coverage mask 0.13–0.43 cho đa số. Ngoại lệ
mask mảnh: p064 악×2 coverage 0.007/0.015, p086 파링 0.007, p077 촤악
0.034 — cùng họ lỗi p048/p059/p071 (mask chỉ phủ mảnh glyph, clean sót,
render đè/guard chặn). `segment_boxes` (`kiuyha_detector.py:3079-3155`)
thiếu fallback mà `text_boxes` có: enhanced CTD + flat_background_ink
local-ink (`kiuyha_detector.py:2780-2810`); CTD rỗng → trả `[]` →
page_processing gắn deferred missing_glyph_mask. 2 box kiuyha_fast có
translation (p064/p083) probe segment cũng OK — chúng rơi ở chặng
clean/render vì mask không bao giờ được ghi vào manifest (deferred_reason
cuối cùng lại là None, chỉ còn unverified_regions flag ở p064/p083).

Vì sao không fallback/preserve+review? Vì policy hiện tại coi preserve
là **đích đến**, không phải trạng thái chờ: reviewed=True, gate loại trừ,
không queue. Fallback mask tồn tại sẵn (`_proposal_box_ink_mask`
chapter_flow.py:366, `_inpaint_proposal_regions` :440) nhưng chỉ chạy
cho box **có translation** mà safe=False — SFX preserve không bao giờ
có translation nên không bao giờ tới được fallback.

## Cơ chế (b): SFX không detect

Detector 1 class `text`, conf_threshold knob `detect.confidence`=0.25
(`app/knobs.py:20`), nhưng `detect_fast_boxes` lọc cứng **≥0.30**
(`kiuyha_detector.py:2954`) sau `_raw_slice_boxes`, và **không gọi**
`_rescue_boxes` (rescue 0.10–0.25 + CTD/piece gates, chỉ có trong
`text_boxes` full detect :2818-2821). `_low_cache` candidate thấp bị
fast path bỏ rơi. `page_leftover_boxes` (rescue sau clean, 0.10) chết vì
`LEFTOVER_PASSES = 0` (`page_processing.py:262-265`, ablation 2026-12-28:
reclean damage +21062/+4230px) — và nó cũng chỉ clean thêm, không tạo
object/dịch, nên không cứu được SFX undetected về mặt nội dung.

Probe detector thật (model kiuyha-tuned-nextleg, core crop như pipeline
chạy; `detector-probe.log`):

| Slice | SFX eye thấy | Candidate tốt nhất | Chết ở đâu |
|---|---|---|---|
| p009 | 흠 | (32,753,247,948) **0.289** | sàn 0.30 |
| p062 | 덜컥 | (519,82,846,695) **0.277** (+mảnh 0.219/0.176) | sàn 0.30 |
| p063 | 차차 | full-slice 0.569, **core-crop 0.276** | sàn 0.30 (score sụp khi crop core) |
| p065 | 사악/악악 toàn slice | core-crop (316,2124,805,2670) **0.282**; full-slice max 0.085@0.05 | sàn 0.30; CTD peak 0.25 toàn slice — mù cả hai |
| p069 | 하아×3 | box1 0.366 qua; box2 **0.297**; box3 ~0.23 | sàn 0.30 + dưới conf |
| p064 | 촤악 | low-cache 0.168/0.129 | dưới conf 0.25 |
| p025 | mảnh biển 실 | low 0.179/0.128 mép trái | dưới conf |
| p044 | 스 | **không candidate ≥0.05** | model mù hẳn |

Hạ sàn fast xuống conf_threshold 0.25 cứu p009/p062/p063/p065(1 box)/
p069-box2. Candidate 0.10–0.25 (p064 촤악, p025, p069-box3) cần rescue
proposal đưa vào Pass1 để vision lọc — CTD gate của `_rescue_boxes`
không dùng được cho p065 (CTD peak 0.25, frac≥0.3 = 0 mọi tile; slice
sạch p049/p068 peak 0.14–0.23 nên CTD cũng không phân biệt được).
p044 không candidate nào: chỉ vision-coverage (Pass1 báo text ngoài box)
mới bắt được — ngoài scope patch tối thiểu, phải thành blocker rõ ràng
thay vì verified (hiện p044 detection_state=verified, 0 flag).

## Patch đề xuất (patch.diff, chưa apply)

Nguyên tắc: SFX là nội dung người đọc, dịch+clean như 9 box đã dịch;
preserve chỉ còn title/credit/non-story. Không train model.

1. **Policy flip (a)**: Pass1 prompt bỏ "(preserve original art)" cho sfx;
   Pass2/L4 cho sfx vào script dịch; `_collect_pass1_skip_and_preserve`
   không skip/preserve sfx (trừ non_story_pages credit); write-back sfx
   có vi_text đi đường thường, sfx trống → missing_translation blocker,
   không còn disposition=preserve/reviewed tự ký.
2. **Segment fallback**: `segment_boxes` thêm enhanced-CTD + local-ink
   fallback như `text_boxes` khi CTD rỗng hoặc coverage <0.02 (mask mảnh
   p064/p086); vẫn rỗng → piece deferred missing_glyph_mask rõ ràng.
   Ink mask dựng từ raw ink trong box (`flat_background_ink` +
   `expand_local_ink`, đã có sẵn), không rect-fill.
3. **Detect floor (b)**: detect_fast dùng `self.conf_threshold` (0.25)
   thay 0.30 cứng; candidate `_low_cache` 0.10–0.25 không overlap box đã
   giữ (≥0.5 min-area), cap 4/slice, min 15×10 → thêm proposal
   kiuyha_fast cho Pass1 lọc (vision là gate, không CTD). FP tốn token
   Pass1 + rủi ro skip-verdict; cap + dedupe giới hạn.
4. **Blocker honesty**: retained-ink blocker không còn miễn trừ object
   kind=sfx translation trống nếu disposition không phải preserve do
   người duyệt (`human_reviewed`); content_heavy_zero_box giữ blocker
   coverage (đã có). Render guard uncleaned giữ nguyên làm lưới cuối.

## Test plan fail-trước / pass-sau

Fail trước (chạy trên code hiện tại, kỳ vọng đỏ):
- `test_sfx_not_preserved`: item kind=sfx src=덜컥 → `_collect_pass1_skip_and_preserve`
  trả skip/preserve (hiện tại: có → test đỏ).
- `test_sfx_enters_pass2`: script_lines chứa item sfx non-bubble (hiện: bị loại).
- `test_detect_fast_floor`: stub `_raw_slice_boxes` trả box 0.277 →
  detect_fast giữ box (hiện: bị lọc 0.30).
- `test_segment_fallback_ink`: ảnh synthetic glyph trên nền phẳng, CTD
  stub rỗng → segment_boxes trả mask local-ink non-rect (hiện: []).
- `test_sfx_blank_blocks`: object sfx translation trống, không
  human_reviewed → finish_blockers có entry (hiện: 0).

Pass sau: 5 test trên xanh + regression: title readable vẫn
title_policy_pending; credit page non_story vẫn preserve; skip watermark
vẫn non_story; bubble sfx vẫn dịch; `tests/test_chapter_flow.py`,
`test_review3_fixes.py`, `test_deep_audit_20261221.py` xanh.
Đo lại trên ch5 (không chạy chapter mới): re-detect fast 87 slice đếm
box 0.25–0.30 + low-proposal/slice (FP estimate qua Pass1 sample);
segment 21 SFX cũ coverage sau fallback ≥0.02 hoặc deferred rõ.

## Rủi ro / OPEN

- **Quyết định policy là của user**: flip preserve→dịch đổi thẩm mỹ
  (SFX Việt vẽ đè art, font SFX). Eye-check gọi leftover là lỗi nặng và
  9/30 SFX đã dịch sẵn nên flip là nhất quán; nhưng nếu user muốn giữ
  SFX Hàn như art thì patch đúng là ngược lại: giữ preserve nhưng bỏ
  reviewed tự ký + blocker/policy_pending như title. **Chưa chốt — cần
  user xác nhận trước khi apply.**
- Clean SFX trên art phức tạp (p058 철퍽 coverage 0.40, p077 mask mảnh)
  có thể smear art; render guard + retained blocker là lưới, nhưng
  eye-check lại bắt buộc, gate nội bộ không đủ.
- Hạ sàn 0.25 + low-proposal tăng box Pass1 (token + FP art bị đọc
  thành text); chưa đo FP toàn 87 slice.
- p044 스 và SFX tương tự vẫn mù detector; cần vision-coverage pass
  (Pass1 báo unboxed text) — đề xuất phase 2, không nhét vào patch này.
- p059 철퍽 clean-xóa-render-hiện-lại là lỗi composite riêng, ngoài
  scope trace này (đã có trace-p060-outsidebox / forensic riêng).
- Credit p000/p086 bị clean là policy non_story riêng (trace-credit-skip),
  patch này không đụng.
