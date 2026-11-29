# Benchmark dataset — real manga (Stage 1)

Assembled 2026-11-29 (Asia/Saigon) by the Stage 1 data worker. Read-only on the
repo and all other worktrees; everything below was copied (never moved) into
`~/workspace/manga-benchmark/data/`.

## Chosen series: Nano Machine (Murim)

3 consecutive chapters, **336 + 337 + 338** ("Epilogue" is ch338). Murim manhwa
(martial-arts world + nano-machine system UI), so one series covers the
proposal's Murim priority AND the system/dungeon genre (system windows,
technique names). Chapters 336–338 are the series finale, so long-range
character memory is exercised for real.

Why Nano Machine and not the other candidates (see STAGE1.md for the full
survey):

- Surviving as a Fourth-Class Extra ch1 exists locally (16 pages / 59 slices)
  with a series memory + old translations, but it is a modern apocalypse /
  system series, NOT Murim, and ch2/ch3 raws are NOT obtainable from this VM
  (asurascans.com chapter pages return HTTP 403 to both the browser fetcher
  and proxy curl; the CDN works but ch2/ch3 image hashes are only listed on
  those blocked chapter pages).
- Lookism has the biggest series memory (59 names / 61 terms / 120 address /
  40 characters) but is modern, and only ch622+623 are on disk (ch624 did not
  exist as of 2026-11-24; not re-verified).
- Return of the Mount Hua Sect is the purest Murim on disk but only ch62
  (19 pages) exists — no consecutive neighbours.
- Nano Machine ch336/337/338 are all obtainable and verifiable NOW: ch337 +
  ch338 raw pages were already local, ch336 was downloaded from the AsuraScans
  CDN (16/16 HTTP 200) during this stage.

## Chapters (raw pages copied to `data/raw/`)

| Chapter | Pages (counted) | Slices | Source | Chapter URL |
|---|---|---|---|---|
| 336 | 16 | 59 (counted with the real app slicer, main-latest-wt `cee091974`, cv2 4.10, 2026-11-29) | CDN download this stage, 16/16 HTTP 200 | https://asurascans.com/comics/nano-machine-7ba78ec7/chapter/336 |
| 337 | 25 | 93 (2026-11-14 run manifest) / 89 (local re-slice, current slicer) | local `~/workspace/nano-machine-ch337/` (25 webp) + `nano-machine-full/ch337/urls.txt` (25 URLs) | https://asurascans.com/comics/nano-machine-7ba78ec7/chapter/337 |
| 338 "Epilogue" | 20 | 77 (2026-11-18 runner manifest) / 69 (local re-slice, current slicer) | local `~/workspace/nano-ch338-pages/` (20 webp) | https://asurascans.com/comics/nano-machine-7ba78ec7/chapter/338 |

- **Total: 61 pages, 229 slices (run-manifest basis) / 217 slices
  (current-slicer basis).** Both totals sit inside the proposal's 150–300
  slice window.
- **Slice-count caveat:** slice counts are slicer-version dependent. The
  2026-11-14/18 run manifests give 93/77; re-slicing the same pages with the
  current main slicer (`cee091974`) gives 89/69. The benchmark runner must
  recount slices under the benchmark-branch code (`benchmark/manga-real-ab`
  @ `b2f27f25e`); the numbers above are the pre-run counts, not the final
  ones.
- **URL verification status:** the ch338 URL is verified from a prior run
  record (`~/workspace/qwen-ch338-out/report.md`, which ran that exact URL on
  a GitHub runner). ch336/ch337 URLs use the same slug + chapter-number
  pattern. AsuraScans chapter pages return HTTP 403 from this VM (browser
  fetch AND proxy curl both 403), so the ch336/ch337 pages could NOT be
  HTTP-verified here — the runner must verify them at run time (and will
  download from them if needed; the raw pages are already local, so download
  is a fallback). NOTE: a second AsuraScans listing for the same series exists
  under slug `nano-machine-3ebcc5a9` (pilot manifest, ch1–3 only) — do NOT use
  it for ch336–338.
- **Page dimensions:** 900px wide strips; tall pages up to 16000px
  (e.g. ch338 `002.webp` 900×16000, ch337 same pattern). First page of each
  chapter is a 1532×1024 cover/credit page.
- **Old translations (recorded, NOT copied):**
  - ch337: `~/workspace/nano-ch337-rerun/data/output/a8593c4f/` (rendered
    pages + `ai_mode_report.json`; 139 regions translated, 0 translate
    errors, setting `murim`) and
    `~/workspace/nano-ch337-rerun/data/processed/a8593c4f/` (manifest, 93
    slices).
  - ch338: `~/workspace/qwen-ch338-out/` — PARTIAL old translation only
    (Qwen local run 2026-11-18 died in translate: 59/260 regions translated,
    15 unreadable; artifact at `qwen-ch338-out/artifact/data/output/bd398d0c/`,
    report at `qwen-ch338-out/report.md`).
  - ch336: no prior translation run found on disk.

## series_memory.json (`data/series_memory.json`)

No `series_memory.json` file exists on disk for Nano Machine. The seed below
was built from the Nano ch337 AI-mode run report (2026-11-14,
`~/workspace/nano-ch337-rerun/data/output/a8593c4f/ai_mode_report.json`),
in the app's series-memory schema (`names`/`terms`/`address`/`characters`/
`notes`/`chapters`/`updated_at`):

| Field | Count |
|---|---|
| names | 17 (incl. technique names such as SUPREME SABER DIVINE MARTIAL ARTS FIRST FORM, TRANSIENT HEAVENLY DEMON SWORD, NANO, MUN GYU, DEMON GOD) |
| terms | 4 (nature realm, realm, immortal, god) |
| address (pronoun pairs) | 21 |
| characters | 28 |
| chapters | 1 (ch337 URL) |
| **Total entries** | **70** |

Caveats: this is a ONE-chapter seed, not an accumulated multi-chapter memory
(the proposal's "many terms" ideal). The report's top-level `address` list
has 23 pairs vs 21 inside `glossary.address` — the seed uses the glossary
form (21). Reference copies of the two real on-disk series memories are kept
at `data/reference/series_memory_lookism.json` (59 names / 61 terms /
120 address / 40 characters — biggest on disk, but Lookism, wrong series) and
`data/reference/series_memory_surviving.json` (6 names / 11 terms / 11 address
/ 9 characters, 1 chapter).

## Hard images (`data/hard/`, 30 files, 33.7 MB)

Each file is mapped to ≥1 mandatory edge case. Evidence is either an
eye-check in this stage, a GT/audit record, or a named run record — never a
guess. Full per-image table in `manifest.json` (`hard` array).

| # | Edge case | Coverage | Covering images |
|---|---|---|---|
| 1 | OCR misreads / unreadable text | YES (10) | kiuyha-surv-006 (30/43 GT missed), kiuyha-surv-002 (28/38), kiuyha-cha-000 (0.0 recall, credits), mount-hua-ch62-001 (stylized credits), lookism-ch623-010 (distorted WHA/BA/BAM SFX), harvest-hellogin-ch2-006_02 (split SFX), harvest-sss-class-suicide-hunter-ch1-008_02 (dots bubbles), harvest-damn-reincarnation-ch1-005_03 (0 boxes), harvest-absolute-necromancer-ch3-004_03 (0 boxes), kiuyha-chc-014 (5 single-char, all missed) |
| 2 | Character changes pronouns mid-chapter | **ZERO — OPEN** | None on disk. Nano ch337 address list checked: no character uses >1 self-pronoun. |
| 3 | Old character returns after many chapters | YES, with caveat (2) | lookism-ch623-010 ("…CHILBOK KANG?", "THEY WERE ON THE LIST OF EXECUTIVES! LIGHTNING CHOI AND THE GENTLEMAN…", shocked reintroduction beat); mount-hua-ch62-010 ("CHUNG MYUNG." named as the returning figure). Caveat: the gap length (chapters since last appearance) is NOT verified on disk. |
| 4 | Dialogue spanning many bubbles / slices | YES (6) | kiuyha-surv-002 (38 GT boxes), kiuyha-chc-018 (18 dialogue), kiuyha-cha-006 (16000px page), lookism-ch623-010 (9+ bubbles down one page), kiuyha-surv-004 (34 boxes), kiuyha-chc-003 (13000px) |
| 5 | Small text, colored text, out-of-bubble text | YES (11) | kiuyha-chc-014 (5 single-char), kiuyha-cha-029 (3 small), harvest-damn-reincarnation-ch1-005_03 (pink SFX x4), harvest-absolute-necromancer-ch3-004_03 (big blue/black SFX), harvest-echoes-of-the-reverse-planet-ch2-005_00 (big black SFX), harvest-my-slain-dragon-bride-ch2-007_01 (small teal SFX), harvest-murim-login-ch2-010_01 (small SFX), mount-hua-ch62-005/-010 (Korean SFX over art), surviving-ch1-000_00 (tiny grey text in large bubble), lookism-ch623-000 (SFX 'XOẸT', oversized box) |
| 6 | Watermark near / over dialogue | YES (8) | kiuyha-cha-012 (ASURASCANS.COM watermark), kiuyha-cha-000 (AsuraScans logo), mount-hua-ch62-001 (AsuraScans logo + discord text), mount-hua-ch62-010 (ASURASCANS.COM), kiuyha-surv-002/-004/-006/-008/-010 (scanlation watermark) |
| 7 | One slice with >8 detector-missed regions | YES (1) | kiuyha-surv-006: y-band 4800–7200 (≈ one slice height) holds **9** GT boxes missed by kiuyha-tuned-1023 at conf 0.25 (final_sweep S4 boxes vs eye GT, IoU ≥ 0.5). Caveat: bands are fixed 2400px windows, not the app's content-aware slice cuts — the runner should confirm the count on the actual slice. |
| 8 | Chapter longer than 64 slices | YES | The benchmark chapters themselves: ch337 (93/89) and ch338 (77/69); plus Lookism ch623 (99 slices) as the hard-set anchor. |
| 9 | Story switching between modern and ancient settings | **PARTIAL — OPEN** | No verified modern↔ancient switch on disk. Closest vehicle: Nano Machine itself — ancient Murim setting + futuristic nano-system UI in the same chapters. Needs eye-confirmation during the run; no pre-labeled hard image covers it. |

**Coverage: 7/9 fully covered, #3 covered with a caveat, #2 zero coverage,
#9 partial. OPEN items: #2 (pronoun change — no source on disk) and #9
(setting switch — needs eye-confirmation on the Nano chapters).**

Hard-set composition: 12 Kiuyha recall-audit pages (eye-labeled GT, 371 boxes
total across 24 pages) + 12 bubble-harvest raw slices (miss-hunt notes) +
1 Surviving ch1 raw slice + 3 Mount Hua ch62 pages (viewed) + 2 Lookism
ch623 source pages (1 viewed, 1 via run flags).

## What is local vs what the runner must fetch

- LOCAL (in this dataset, verified): all 61 raw pages for ch336/337/338;
  30 hard images; series-memory seed (70 entries); reference memories.
- RUNNER must fetch/verify: NOTHING for the raw images (already local).
  The runner must VERIFY the three chapter URLs return the chapter pages
  (HTTP 200) at run time — this VM cannot (asurascans.com 403s VM traffic);
  if a URL fails, the raw pages here are the fallback. The runner must also
  recount slices under benchmark-branch code, and run the app's AI-mode
  pipeline to produce the `benchmark/` artifacts (detected/masks/cleaned/ocr/
  rendered/manifest/glossary/translation_responses/api_usage).
- NOT in this dataset (by design): no API keys anywhere in these files.

## Total size

`data/` total ≈ **76 MB** (raw 42.1 MB + hard 33.7 MB + memories < 0.1 MB).
All 91 image files decode cleanly (PIL verify, 2026-11-29).
