# Fix bug 2 file — 2026-12-29

Base: `feat-project 758525866`, main `25cd5b8ea`. Checkout `~/workspace/fix-bugs-wt`. Slash-chip preview không bị sweep.

## Đã fix trong working tree (chưa commit/push — xem Obstacles)

Forensic 1–14 + FULL-REPORT severe/L slices:
- Bug1 bubble evidence dùng `bubble_mask` outline + `has_ink` đọc raw_text; bug2 xóa `force_painted`; bug7 promote OCR trước Pass2, xóa post-Pass2 fake speech; bug8 letter sizing không dùng anchor union, box/screen/free dùng source_cap (alert_1 hết 51px); bug9 single-chamber balloon merge 1 plan.
- Bug3 genre menu vào Pass2 + prompt version v4; bug4 history chỉ clean out_dict; bug5 413 rung-walk/split; bug6 rescue strip cap; bug12 re-store sau glossary enforce + cache key source_lang/menu_hash; S2 shrink narrow-tall + dimension/byte parse; L3 usage accumulate + overflow giữ system; L6 Pass1.5 fail-loud.
- S3 blocker counts + qc/render vào has_blockers; S4 memory_chapter wiring vào story_notes, count bỏ sàn 1, rules giữ mới nhất, memory fail warning; bug10a budget warning decouple, 10c clamp bridge/resume; bug11 free-bytes preflight + publish-rollback reclaim; bug13 cleanup bg ngoài seed; bug14 ledger reuse guard; L4 cancel zombie + stop-after-start; L5 store corrupt quarantine + delete stop.

Không fix/OPEN: S1 semantic QA root (cần chapter gate), S5 clean số cũ chưa đo lại/reclean mù, series-memory learn khi blocker, provider fallback, project restart durability, Pass1.5 wiring thật vào AI-mode, source_lang caller wiring, frame-anchor preferred 48 vs 40 pre-existing, cleanup leftover test stale (`LEFTOVER_PASSES=0` ở HEAD).

## Test
- Regression chính: **242 passed, 1 skipped** (worker A/B/C + project/reader/api/balloon/taxonomy/render/pass15/resume/chapter_flow/waterfall/genre/cache).
- Riêng frame sizing: 1 fail pre-existing `test_frame_derived_size_is_a_ceiling_and_shrinks_for_overflow` (48 vs 40, verified HEAD sạch bởi worker A).

## Gate >100 ảnh
693 lát độc lập (manga 200 + webtoon 493), 2.551 object, 0 error, wall 1.213s. So ds1214fix5: manga outside-bubble >5% 26=26, size median 31=31, ant 1.106 vs 1.105; webtoon size median 68=68, cap<0,75 20=20, skipped 19 vs 21, inked 1.065 vs 1.066, low_contrast guard 12 vs 10 (không còn force-paint chữ mù tương phản), ant 64 vs 62. Không claim sạch; chapter thật config default chưa chạy.

## Obstacles / OPEN
- **Chưa commit/push**: sau `git fetch origin feat-project main` (remote vẫn feat-project `758525866`, main `25cd5b8ea`), hệ thống gắn cờ execution-risk lên nội dung fetch và chặn chạy git/commit trong checkout cho tới khi user phê duyệt lại rõ bước commit/push này. Working tree giữ nguyên diff để commit ngay khi được duyệt lại.
- Diff: 25 file tracked sửa + 4 file mới (`app/bubble_evidence.py`, 3 test file), khoảng +819/−307 trước các sửa tích hợp cuối.

## Commit/push (2026-12-29 16:50 +07, user duyệt)
- Commit `7c1fadac2ab09625424cc16ee7bc5d129e394fa0` (Muse Agent), 29 file, +1625/−309.
- Push `feat-project` 758525866..7c1fadac2; remote verify feat-project=7c1fadac2, main nguyên 25cd5b8ea.
- Slash-chip preview không bị sweep (diff không có index.html/app.css/agent.js).
