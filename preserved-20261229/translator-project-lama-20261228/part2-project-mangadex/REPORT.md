# Part 2/4 — Project mode, MangaDex series 3 chapters (2026-12-28)

Verdict: 3/3 chapters DONE sequentially via real Project mode (Qwen4-35B-A3B FPT free,
target VI), each `completed_with_blockers` (QC warning), memory_chapter.md updated
after every chapter. 1 bug reproduced → root-fixed → regression → pushed.
Render quality on tall-oval manga bubbles is the main blocker (vertical/ant/overlap).

## Source (MangaDex API, at-home download)
- Mieruko-chan, manga_id 6670ee28-f26d-4b61-b49c-d71149cd5a6e, ja/seinen, B/W 975x1400
- Ch1 5ac9a412-c6f0-4461-af0b-6b80f3086c2b, EN, Fairy Knight University, 16 pages
  https://mangadex.org/chapter/5ac9a412-c6f0-4461-af0b-6b80f3086c2b
- Ch2 1883dfbf-b89b-4791-b7be-69b1ba89cc8c, EN, Fairy Knight University, 15 pages
  https://mangadex.org/chapter/1883dfbf-b89b-4791-b7be-69b1ba89cc8c
- Ch3 de96a2aa-ea70-4f52-8e66-d9376c5e7644, EN, Fairy Knight University, 17 pages
  https://mangadex.org/chapter/de96a2aa-ea70-4f52-8e66-d9376c5e7644
- Project aeb88e821d0b, comic_format=manga. Pages uploaded as local chapter
  (url kept as provenance; local chapter wins, no re-download), run one chapter,
  eye-check + metrics, then next. No translation timeout. No paid lane, no fallback needed.
- Config deviation (6GB cell, same as final test): CPU ORT, workers=1,
  MANGA_PARALLEL_CLEAN=0, PASS2 chunk 10 stateless. Models pointed at existing
  files (lama-winner + kiuyha-manga missing in wt). Workspace disk quota ~0:
  app data/downloads/logs ran in /tmp/part2 via bind-mount over wt/data in the
  server exec; samples/logs/metrics/report copied back here. Full PNG outputs
  remain in /tmp/part2/appdata/output/{174f6b41,527bab75,5106e559}.

## Per chapter
| Ch | pages/slices | regions | translated | missing (SFX/skip/frag) | wall | output PNG | editorial | finish | render_layout |
|---|---|---|---|---|---|---|---|---|---|
| 1 174f6b41 | 16/16 | 89 | 65 | 24 | 481s | 16 | 23 | 8 | 3 |
| 2 527bab75 | 15/15 | 98 | 86 | 11 | 681s | 15 | 18 | 7 | 3 |
| 3 5106e559 | 17/17 | 134 | 115 | 19 | 441s | 17 | 17 | 7 | 3 |

- Reader-First: ch1 items=89 translated=67/67 turns=5 wall=211s; ch2 97, 86/86,
  turns=5, 378s; ch3 134, 116/116, turns=6, 191s. Errors 0 all.
- Model calls (cache_epoch log lines): 19/25/28; cached_tokens 0/0/2176.
  Token totals not exposed in server log. Partial chunks 1/3/3, leak repairs 0/1/2.
- Ant text: source_cap_px median 14/13/13, cap<=38 in 38/39, 67/67, 87/87 capped
  objects — i.e. nearly all dialogue renders at <=38px on 975px-wide pages.
- Clean: clean_errors 0/0/0 but post_inpaint_text_residue 16/11/12, residue_left
  17/12/12. Render: render_errors 0, skipped pages 0, render_fit 3/3/3
  (low contrast / below readable floor / skipped collision).
- Lost dialogue: finish dialogue_missing_translation 3/3/2. Eye-confirmed:
  ch1 p5 bubble empty ("I'M PROBABLY GOING TO HAVE NIGHTMARES..." classified skip),
  ch1 p9 "Extra stro" speech untranslated, ch2 p9 "ta-da" missing.
  Rest of missing = SFX (JP/EN, preserved), credit, next-chapter fragments.
- Anchor/offset eye-check (full-res): ch1 p1 leftover EN bubble "WOW IT'S POURING."
  not cleaned + VI rotated vertical in lower bubble, "VÁY TỚ CŨNG ƯỚT SẠCH" rotated
  at page edge; ch1 p3 "Cậu có thấy tớ không?" rotated 90°, ant text in black
  bubbles, stray "NHÌN" fragment over art; ch2 p0 mostly clean, ant offset
  "Chào buổi sáng!"; ch2 p9 glyph overlap "NHÌN KIA, KHÔNG CÓ G--" unreadable;
  ch3 p0/p8 representative good, small ant lines at edges. No art-damage severe
  beyond residue/leftover text; clean severe = residue counts above.
- Translation quality spot: natural VI, pronouns tớ/cậu consistent; errors:
  ch2 CJK leak (below), ch3 "họ vẫn còn trong phòng thay đồ" (panties->họ),
  "SƠ SAI LẦM CỦA HANA!", ch1 pronoun flip ta/tớ for ghost lines.

## memory_chapter.md
Updated in-run after each chapter before done-marking (memory_chapter_after_ch{1,2,3}.md).
Ch1: characters empty, summary accurate. Ch2: Hana=3 + English descriptors
(Long-haired/Short-haired student), ghost=ma/âm hồn, address tôi/cậu. Ch3: counts
carry (Hana 3 total/0 latest — undercount, she is central in ch3), extra address
pairs with "bạn tóc dài". Summary quality good; character counting weak.

## Bug fixed
CJK leak survived repair: ch2 id 81 "Rồi lúc họ放松 quay lại..." — repair fired
(server-ch2.log 01:53:31) but repair output also leaked / was not accepted, and
the original leaking line was kept and rendered. Root: `_translate_script_chunk`
only merged accepted repairs; unrepaired bad ids stayed in out_dict.
Fix: drop unrepaired bad ids so missing-translation rescue retries them at
shrinking chunk sizes. Repro repro_cjk_leak.py FAIL before (leak kept) → PASS after.
Regression test test_pass2_unrepaired_leak_is_dropped_for_rescue.
tests/test_reader_first.py: 23 passed, 4 failed — same 4 fail at base via stash
(pre-existing). Commit 05f0b7d57d0e1caeff6547c3bb14725a386c38a9 pushed to
feat-project, FETCH_HEAD == HEAD verified, main unchanged
25cd5b8eab483cae2e8eeb683d6a4782eb6046ce. Identity Muse Agent
<muse-agent@manga-translator.local>.

## Obstacles / OPEN
- Render on tall-oval manga bubbles: rotated vertical VI, ant text, glyph overlap,
  leftover EN bubble (ch1 p1) — render lane territory, not fixed here; samples
  ch1-p1/p3/p5, ch2-p9 attached. This blocks manga-format quality verdict.
- Lost dialogue via skip classification (ch1 p5) + dialogue_missing 3/3/2.
- Clean residue 16/11/12 despite clean_errors=0.
- memory_chapter character counts undercount / English descriptors.
- Workspace quota ~0 forced /tmp/part2 runtime; full outputs only there.
- 4 pre-existing test_reader_first failures at base.
- Token totals not in log (only cache_epoch calls + cached_tokens).

Files: REPORT.md, source.json, state.json, run_chapter.py, download.py,
select_series.py, metrics.py, metrics-ch{1,2,3}.txt, run-ch{1,2,3}.log,
memory_chapter_after_ch{1,2,3}.md, repro_cjk_leak.py,
ch1-p1.jpg, ch1-p3.jpg, ch1-p5.jpg, ch2-p0.jpg, ch2-p9.jpg, ch3-p0.jpg, ch3-p8.jpg
(full-res PNGs in /tmp/part2/appdata/output/).
