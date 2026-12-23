# Features

What the app does, how well, and where it still needs a person.

## What it does well

### It erases text without wrecking the art

Cleanup runs on a mask of the letters themselves, not on detector rectangles. A comic-text-detector mask head reads the letters; the app adds a thin outline round every letter, then grows into the glow and shadow round it. Art that touches the letters stays.

Two whole webtoon chapters on a 4-core GitHub runner, real models, 2 page workers (evidence on the `audit-evidence` branch):

| Chapter | Slices | Text blocks | Time | Text left |
| --- | --- | --- | --- | --- |
| The World After the End, ch. 254 | 68 | 167 | 418 s | **0** |
| Youngest Scion of the Mages, ch. 137 | 52 | 145 | 332 s | **0** |

Times move with the runner's CPU: the first chapter took 418 s and 446 s on two different CPU models.

On labelled synthetic text, the mask erases 73.7 % of what has to go at 73.1 % precision; the hand-tuned rules it replaced managed 65.4 % at 43.1 %.

### The same image always gives the same result

A page cleaned twice gives the same pixels, on any CPU: the sampled slices of a whole chapter came out pixel-identical on two different CPU models. The one source of run-to-run drift, a random seed in the background-colour clustering, is fixed.

### It is fast where it matters

- A 2.4 M-parameter detector finds the text of a slice in packed passes (skipping blank tiles and redundant single-window passes), running on DirectML GPU (Windows) or OpenVINO/CPU when available.
- The letter-mask model runs about 40× faster than the released one with identical masks, using adaptive scale gating (`INTER_CUBIC` upscale + `BORDER_REPLICATE`) and coarse-probability preservation for faded SFX strokes.
- LaMa fills each region in one dynamic pass (up to **640 px** long side with 5-smooth FFT dimension bucketing and texture-aware dilation), and only where a fill is needed: a hole ringed by one colour, of any shade, is filled flat with no model run.

### The whole chapter runs on a laptop

Everything on the cleanup path is a small ONNX model that runs on any laptop CPU out of the box — and automatically accelerates **1.7–3.2×** with pixel-identical FP32 output when `onnxruntime-directml` is installed on a DirectX 12 Windows GPU/iGPU. Nothing requires a cloud account; OCR and AI translation are optional layers around that.

## Two ways to work

**By hand.** Import a chapter and clean it, then correct, OCR, translate and letter it in the browser workbench. Every step can be redone.

**A.I mode.** Paste a single chapter URL or scan a series table of contents to run a sequential multi-chapter queue (up to 500 chapters, with skip-on-error) using your own AI key or Manga Cloud, choosing any supported vision model from a searchable per-provider picker and target language (**Vietnamese, English, Korean, Japanese, Chinese, Indonesian, Spanish, Portuguese, French, or German**, with JA/ZH registers and CJK font fallback). **Crash-safe disk checkpoints** persist progress across restarts for 1-click resume. Four main phases run the chapter, and the lettered result opens in the same editor:

1. **Scan** the raw slices: skip credit and textless slices, keep series logos untouched.
2. **Clean** the text (Kiuyha + CTD + LaMa, with seam handling across webtoon cuts and shout-bubble leftover ink recovery).
3. **Review** each raw and clean slice pair: erase missed text, repaint leftovers, restore art erased by mistake.
4. **Translate** via **Reader-First 2-pass** (sole production engine; archived-image session mode on by default: reads 3 annotated pages per turn sequentially with detector container hints, archives finished images while keeping the JSON transcript, then translates Pass 2 inside the same session using terse genre menus and neutral gender inference for back views/long hair). When `comic_format="auto"`, a 1-call vision probe sheet classifies `manhwa` vs `manga` before slicing/reading.

The selected vision model checks candidate regions before cleaning. Inconclusive regions stay available for review. Optional translation polish uses the selected model for direct providers. Manga Cloud uses its configured text judge when available.

Across five chapters of five series, A.I mode cost about **$0.07** of model calls per chapter.

## The workflow

| Stage | What happens |
| --- | --- |
| **1. Import** | Images, ZIP/CBZ archives, or chapter URLs |
| **2. Slice** | Long webtoon pages become processing-friendly slices |
| **3. Detect** | Text blocks and a letter mask for each (letters, outlines, glow) |
| **4. Clean** | LaMa inpainting on letter masks, leftover passes, manual repair |
| **5. Review** | Unified canvas workspace and editorial corrections |
| **6. OCR** | MangaOCR + PP-OCRv6 hybrid recognition |
| **7. Translate** | Batch text translation or two-image vision translation |
| **8. Letter** | Text objects, geometry, typography, fonts by text role |
| **9. Render** | Revision-safe page publication |
| **10. Export** | Stitched chapter ZIP |

## Feature list

### Import and slicing

- PNG, JPEG, WEBP and BMP; ZIP and CBZ chapters
- The browser extension: open the chapter in your own Chrome or Edge, click once, and its images go into the app. Sites behind Cloudflare that block Playwright work, because your browser has already loaded the pages.
- Chapter URLs through HTTP and Playwright: relative URLs, srcset, lazy-load attributes and scroll-based discovery, with site adapters where a fast path is stable
- Bounded downloads and upload validation
- Long pages are cut in low-content bands, never at a fixed height. Source-page identity and stitch ownership are recorded, so the chapter is rebuilt with no duplicated or missing pixels.

### Detection

The Kiuyha ONNX text detector (`models/kiuyha-tuned-nextleg.onnx` by default; `kiuyha-tuned-new5.onnx` selectable via `MANGA_KIUYHA_MODEL` and validated against the `[1, 3, 1280, 1280]` → `[1, 5, anchors]` contract) finds the text blocks of a slice. Each block gets an erase mask:

- letters read by the mask head of comic-text-detector (`models/ctd_seg.onnx`), with adaptive scale gating, `INTER_CUBIC` upscaling, `BORDER_REPLICATE` padding, and coarse-probability preservation for faded SFX strokes
- proactive recall probes for hard regions: dark-background inversion, UI braille canvas and opponent-color masking for white text on cyan/hologram cards, and ±45°/90° rotated-letter masks
- a thin outline round every letter, even one the same colour as the background
- glow and shadow: smooth pixels unlike the colours round the block, grown out from the letters
- art touching the letters stays: growth that runs off the block is dropped
- recursive waist splitting (`find_waist`) separates connected double/triple speech bubbles and stepped rectangular boxes (verified across 19 bubble shapes)
- 16-spike PCA-oriented star joining merges collinear slanted segments and computes tilted OBBs (`angle_deg`) for rotated lettering
- text across a slice seam is detected once on a strip over the cut and joins the block it belongs to

Detection records keep their source model and review state. [detection.md](detection.md) explains how and why.

### Artwork-safe cleanup

- Dynamic LaMa inpainting up to **640 px** long side (5-smooth FFT dimension bucketing, texture-aware dilation, 24 px seam feathering), with a zeroed hole and nearby unerased text hidden from its context
- leftover passes only where the letter model still reads text after cleanup, including eroded bubble-interior recovery (`bubble_mask_crop`) for shout bubbles
- flat/gradient fill instead of LaMa where a hole is ringed by one colour (including non-white flat backgrounds)
- dynamic and fixed LaMa backends, with tiling for the fixed 512 model
- manual repaint, mask reset, and preserve/skip regions
- a restore brush that puts the original page back where the cleanup went too far; the page keeps it through later repaints

Uncertain detections, watermarks and review-only regions are not silently promoted to destructive cleanup.

### OCR

- **PP-OCRv6 / PaddleOCR** for Japanese, Chinese, Korean and English. On 110 Black Jack text boxes it missed 3.2% of the dialogue characters, against 13% for MangaOCR, which the app used before.

OCR is chapter-aware and revision-safe, and keeps the source lettering's colour, position and size as hints for typesetting.

### Translation

**Text translation.** Batch existing text objects through configured OpenAI-compatible providers, with stable IDs, stale-write protection and budget controls where pricing is known.

**Vision translation.** Send the **ORIGINAL** and **CLEAN** versions of a slice together with the existing text-object IDs and their regions. The model translates only objects that already exist; geometry, placement, colour and size stay editor-owned.

### Lettering and fonts

The browser workbench edits translated text, font, size, weight, stroke, background, alignment, region geometry and manual text objects in one Review workspace.

- **Undo and redo** (Ctrl+Z, Ctrl+Y) for text edits, moves, resizes, styles, new and deleted text objects, and whole find-and-replace or preset runs.
- **Keyboard proofreading**: A/D move between slices, Alt+Up/Down between text objects, Enter edits the translation, Ctrl+Enter saves and goes to the next one, Esc returns to the page; `?` lists every shortcut.
- **Proofreading panel** (Ctrl+F, Ctrl+H): every source line and translation of the chapter in reading order, editable in place, with find, replace-all and an untranslated-only filter.
- **Style presets**: save a text object's look as "Dialogue", "Narration" or "SFX", apply it with keys 1-9 or to many checked rows at once. Presets are kept in `data/style_presets.json`.

The renderer uses the **Zero-Font procedural typography engine** (`app/render/zero_font.py`, `font_catalog.json` v2 with `"zero_font": true` and 0 bundled `.ttf` files), synthesizing Latin/Vietnamese, Hangul, Cyrillic, Arabic, and CJK glyphs directly from spline strokes and StyleDNA nib rendering while keeping compatibility with legacy/custom font IDs validated against the catalog. A.I mode assigns each text's role and container (speech, narration, shouts, screens, SFX). Tilted detections with a valid OBB (`2° < |angle_deg| <= 75°`) render upright into a rotated virtual frame and composite back along the source reading angle. Wrapped lines are balanced so a line never leaves one word alone. See [comic-fonts.md](comic-fonts.md).

### AI providers, API Rescue Proxy & Chaos Agent

Built in: Google Gemini, DeepSeek, OpenAI and OpenRouter. The settings layer also registers custom **OpenAI-compatible** providers on validated HTTPS API bases. Each provider advertises its capabilities separately, so one registry serves model discovery, A.I mode and Chaos Agent.

- **Built-in API Rescue Proxy (`/api/proxy/v1`)**: inspects HTTP failures from upstream models and automatically recovers from oversized images/413s, tool/image/token limits, context overflows, unsupported optional parameters or endpoints, and malformed JSON while skipping 429/quota limits. Successful recoveries are auto-wrapped per `(api_base, model)` and visible in **Settings → Proxy API**.
- **Chaos Agent**: a full-access local assistant that runs with your user permissions, with saved/resumable sessions, user question cards, MCP servers and workspace skills. It has no isolation layer, permission modes, or approval gate: the anti-injection guard is a reminder and secret redactor, not a security boundary, and destructive/exfiltration-shaped commands get a warning appended rather than being blocked. Review plugins, skills and MCP servers as you would any local tool before enabling them.
- **Full-app UI language switch (`VI` / `EN`)**: toggle the entire workbench interface cleanly between Vietnamese and English from the header button or Settings → General without altering chapter source or translated bubble text.

### Revision-safe render and export

Rendered pages and chapter exports are tied to the canonical editorial state. If the editor changes relevant content while a render or export runs, the stale artifact is rejected instead of becoming the published result. Long webtoon slices are stitched back into their source pages on export.

## CPU-first design & optional GPU acceleration

The supported baseline is CPU execution, tuned automatically via hardware profiling (`detect_hardware_profile`) for bounded desktop-class and low-RAM workloads:

- automatic worker count, intra-op thread count, and memory arena tuning based on host CPU cores and RAM (protecting low-RAM hosts from OOM)
- **DirectML GPU/iGPU auto-acceleration** on Windows when `onnxruntime-directml` is installed (1.7–3.2× faster across Kiuyha, CTD, and LaMa on NVIDIA, AMD, and Intel Iris Xe/Arc with pixel-identical FP32 output, dynamic-shape safe, and automatic fallback to CPU)
- OpenVINO support (incl. BF16) for detectors when available on x86-64 Windows and Linux, plus optional native Rust acceleration wheels (`ctd-rs`, `harvest-rs`)
- decoded-page caching for repeated OCR work
- bounded downloads with transient retries
- short manifest lock windows

## Safety by design

Safety is part of the processing model, not only of deployment. The app protects:

- remote URL imports and proxy/provider calls against SSRF, DNS rebinding (socket-time public-IP pinning), and cross-origin CSRF (`Origin`/`Sec-Fetch-Site`/loopback checks)
- explicit proxy targets against reading stored provider keys (`Authorization: Bearer` required per call), with API secrets redacted from error logs
- managed files, extension packaging and agent session stores against symlink and path escape
- uploads and archives against oversized payloads
- decoded images against excessive pixel counts
- browser requests against unsafe remote targets
- custom AI endpoints against invalid or untrusted URLs
- rendered and exported artifacts against stale editor state

A deployment that faces the network still needs normal firewall and authentication controls.

## Current limitations

The project speeds up chapter production; it does not replace professional redraw and lettering.

- **Stylised sound effects are mostly left as art**: the letter model reads story lettering, not drawn SFX, and Korean SFX and props text can stay in a machine-only run.
- **A glowing title can leave a faint smear** where the glow was erased.
- **Text painted into the art** (signs, screens) may be translated as plain text and lettered over it.
- **Vietnamese compound words** can split across two lines.
- **Watermarks and site banners** are only partly erased.
- On large manga pages with heavy black art, the cleanup can take a stroke of art that the detector boxed as text; the restore brush puts it back.
- **Western comic pages are not the target**: the tool is tuned for webtoons. Small balloons that hug their text can be erased whole, and the text of balloons standing close together is joined into one block, so its translation runs over the art.
- Perspective or warped lettering, curved text, hand-drawn SFX recreation, ambiguous OCR, heavily protected reader sites and typography that needs artistic judgment still need a person.

The strongest use is a **reviewable production workstation with automation**, not a black-box batch converter.

## Philosophy

Detection, cleanup, OCR, translation, typography and AI help are all allowed to make mistakes. The editor can inspect, correct, reject, repaint, resize, retranslate or restyle any of them before anything becomes the published chapter.

> **The page belongs to the editor.**
