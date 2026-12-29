# Worst-12 Decision2 — trace tận gốc + fix (2026-12-29)

Base `feat-project 7c1fadac2`, main nguyên `25cd5b8ea`. Evidence đầu vào:
`~/workspace/decision2-after-fix-20261229/` (160 ảnh, contact worst12).
Re-render từ clean + text_objects cũ, font mặc định — nhiều defect nằm sẵn
trong data cũ; fix nhắm cơ chế cho phép chúng im lặng + lỗi render thật.

## Trace từng lỗi thật → gốc

| Case | Gốc rễ | Fix |
|---|---|---|
| genius1 p5: 2 bubble nguyên tiếng Trung | Translation lưu sai ngôn ngữ đích (source EN → `万岁新晋者!`), target vi; gate tin flag `translation_language_issue` (data cũ không flag), finish-gate chỉ kiểm không rỗng | `page_finish_blockers` re-derive `is_untranslated_leak` → blocker `translation_language` |
| genius1 p5: 2 bubble trống | Pass-2 fail (FPT 524), translation rỗng, needs_review | Đã có blocker đúng từ trước (2× dialogue_missing_translation) — giữ nguyên |
| genius2 p27 lobe trống, p11 bubble gai trống | Dialogue verified-balloon bị đóng dấu auto `skip/watermark/non_story`, clean xóa sạch; finish/editorial exempt theo dấu trước khi xét bubble evidence | Exempt chỉ khi không bubble evidence hoặc `human_reviewed`; dấu cũ bị re-validate |
| manga-62826b2f p72 "MY TREASURE" nguyên Anh | Detector miss hoàn toàn: không object/box → không blocker bám vào; coverage không độc lập | **OPEN** — cần discovery pass độc lập (bubble-contour/ink không object cover). Chưa fix vòng này |
| genius1 p27 glyph garble bubble đen | Residue retained ink + object có translation `??!` vẽ chồng; finish-gate không đọc residue | Blocker `retained_source_ink` khi residue + object có translation |
| murim1 p101 text ngoài/trên bubble | Bubble mask flood-fill leak qua notch đuôi lên gutter trắng: mask bbox 0,1192–900,1957 (full page width), frame tâm gutter; `fits()` nhận tâm frame lệch anchor 193px, contained=true | (1) Gutter-leak signature trong `bubble_mask_is_clean`: mask chạm 2 mép trang + rộng >2× anchor → reject (3/2043 object gate set). (2) Drift cap trong `composition.fits`: centre lệch anchor > max(32, 0,08×diag) bị loại, shrink thay vì dời thoại |
| genius3 p38 overflow + ant trùng "Sao ta phải giúp?" | Region mảnh 44×84 lệch khỏi glyph "Why should I?" thật; size 15 vs preferred 68, guard clear không review | Ant verdict: size <0,5×preferred → `ant_text`+review, guard ≠ clear. Glyph sót: annulus verify (dưới). Region lệch upstream OPEN |
| genius2 p38 "Thiếu gia," chạm viền | Size phình 104 (growth), ink cách mép mask trái 3px, edge_clearance báo danh nghĩa 23 | Chưa sửa growth/chord vòng này — OPEN, mild |
| manga-7e9a22e3 p5 ant + Anh sót chồng Việt | Box cắt qua cột chữ (thiếu 96px), letters chạm mép phải 52px; verify chỉ soi trong box; contained=false mà guard clear | Annulus verify + guard truth (mask_overflow/ant → guard ≠ clear) |
| murim3 p29 `] ILLS E` sót | Box dừng x759 cắt qua glyph tới x864; 4.701px ink ngoài box; `cleanup_verified=True` | Annulus verify: seed/mask chạm mép box → đo retained ink ngoài mép, flag `retained_source_ink_outside_box` |
| genius1 p27 viền bubble ăn mất | letters_mask gồm 6.795px viền bubble, rim guard tự xóa protection | OPEN — border-component rule chưa làm vòng này |

## Fix đã land (6 file, +195/−7, test mới 11)

- `app/manifest_utils.py` — finish-gate re-derive: bubble-evidence exempt
  rule, language blocker, residue-under-translation blocker.
  Verify manifest thật: genius1 p5 2→4 blocker, p27 0→residue blocker,
  genius2 p11/p27 0→1, manga p72 vẫn 0 (detector miss, OPEN).
- `app/render/placement.py` — gutter-leak mask reject.
  Murim1 p101 sau fix: size 86/2 dòng, tâm ink 611,1700 = anchor
  (trước: size 68/1 dòng, tâm 450,1574 trong gutter).
- `app/render/composition.py` — anchor drift cap trong fits().
- `app/render/_page_renderer_helpers.py` + `page_renderer.py` — ant_text /
  mask_overflow verdict + review, guard không còn clear giả.
- `app/inpaint/cleanup_verification.py` — annulus flag-only verify
  (không repaint, giữ ablation reclean). Verify page thật: murim3 p29
  verified True→False, retained 5.415px; manga p5 annulus phải 3.350px.

## Gate >100 ảnh độc lập (174 lát, stride 15/chapter, before/after cùng bộ)

54 manga + 120 webtoon, 375 + 274 object, 0 error cả hai phía.

| Metric | Before | After |
|---|---|---|
| Webtoon offset_y>50px | 25 | **9** |
| Manga offset_y>50px | 0 | 0 |
| Ink outside bubble >5% (manga/webtoon) | 5 / 0 | 5 / 0 |
| Ink outside >50px | 5 / 0 | 5 / 0 |
| Ghost bubble >200px | 6 / 3 | 6 / 3 |
| Overlap object | 0 / 2 | 0 / 2 |
| Size median manga/webtoon | 30 / 68 | 30 / 67 |
| Ant size≤38 manga/webtoon | 289 / 15 | 289 / 16 |
| cap_ratio<0,75 manga/webtoon | 1 / 5 | 1 / 7 |
| Guard clear manga/webtoon | 369 / 262 | 293 / 251 (ant 51+7, mask_overflow 25+4 surface thay vì clear giả) |
| Skipped guard | 1 / 1 | 1 / 1 |

Đổi tràn/lệch lấy nhỏ hơn một chút ở webtoon (ant +1, cap +2) — ghi rõ,
không giấu. Contact before/after 12 case: `contact-before-after.jpg`
(murim1 p101 chữ vào trong bubble; các case data cũ không đổi hình —
nay bị blocker/flag chặn finish/export thay vì im lặng).

## Regression

- Test mới `tests/test_worst12_trace_fixes.py`: **11 passed** (repro fail
  trước fix: 3 + 3).
- invariant_j1 + kiuyha_placement + ant_lost_delete: 31 passed, 2 skipped.
- editorial_gate + cleanup audit/safety + render containment/outlier +
  balloon_pipeline: 89 passed, 1 failed pre-existing
  (`test_leftover_passes_only_rescan_prior_leftovers`, fail cả trên HEAD
  sạch 7c1fadac2 — verify bằng git-archive extract).
- chapter_flow + render_core + render_defect_families: 46 passed, 1 skipped.

## Obstacles / OPEN

1. Manga p72 detector miss: cần discovery pass độc lập với detector chính
   đổ vào `chapter_discovered_regions` — việc lớn, tách riêng.
2. Genius3 region mảnh lệch glyph + vision assignment containment chưa sửa;
   ant nay bị flag review thay vì paint lặng.
3. Genius2 p38 growth chạm viền (clearance thật 3px) chưa sửa chord cap.
4. Genius1 viền bubble ăn mất: border-component thắng letters exemption
   chưa làm.
5. Container=None/rect containment hình chữ nhật (644/2.551 object) chưa
   recovery outline — blast radius lớn, cần gate riêng.
6. Annulus trái manga p5 flag cả cột kề (7.053px) — flag-only review,
   chấp nhận false-positive review thay vì sót im lặng.
7. Data cũ không tự lành: chapter cũ chứa các defect trên nay bị blocker
   chặn finish/export/memory; muốn sạch phải re-run dịch/clean chapter đó.
