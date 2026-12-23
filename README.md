<div align="center">
  <h1>Manga Translator</h1>
  <p><strong>Translate a manga, manhwa or webtoon chapter on your own computer. No GPU, no account.</strong></p>
  <p>
    <a href="https://github.com/tuantran00541-spec/manga-translator/releases/latest">Download</a> ·
    <a href="#install">Install</a> ·
    <a href="docs/FEATURES.md">Features</a> ·
    <a href="docs/INSTALL.md">Install guide</a> ·
    <a href="docs/CONFIGURATION.md">A.I setup</a> ·
    <a href="docs/DEVELOPMENT.md">Development</a>
  </p>
  <p>
    <a href="https://github.com/tuantran00541-spec/manga-translator/actions/workflows/release-gate.yml"><img src="https://github.com/tuantran00541-spec/manga-translator/actions/workflows/release-gate.yml/badge.svg" alt="Release gate"></a>
    <a href="https://github.com/tuantran00541-spec/manga-translator/releases/latest"><img src="https://img.shields.io/github/v/release/tuantran00541-spec/manga-translator" alt="Latest release"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="AGPL-3.0"></a>
  </p>
</div>

<p align="center">
  <img src="docs/images/demo-raw.jpg" alt="Original English page with two speech balloons" width="32%">
  <img src="docs/images/demo-clean.jpg" alt="The same page after cleanup, balloons empty" width="32%">
  <img src="docs/images/demo-translated.jpg" alt="The page translated to Vietnamese by A.I mode" width="32%">
</p>
<p align="center"><sub>Raw → cleaned → translated to Vietnamese, all by this app. From <a href="https://www.peppercarrot.com/en/webcomic/ep38_The-Healer.html">Pepper&amp;Carrot ep. 38</a> by David Revoy, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</sub></p>

Give it a chapter link, a ZIP/CBZ or a folder of images. It erases the original lettering, translates it and letters the translation back, and every step stays editable before you export.

| Clean | Translate | Edit |
| :--- | :--- | :--- |
| Erases letters, outlines and glow with sharp **640 px dynamic LaMa**, keeps the art | **A.I mode** runs single or multi-chapter queues with **Reader-First 2-pass** (archived-image session mode by default), genre menus, 1-call vision `auto` format detection & **crash-safe 1-click resume** | Undo/redo, brush, restore, find & replace |
| Splits connected multi-bubbles (19 shapes) and renders **tilted text along OBB angles** | VI, EN, KO, JA, ZH, ID, ES, PT, FR, DE + continuous session speaker/address tracking & **VI/EN UI switcher** | **Zero-Font** procedural renderer (0 bundled `.ttf`), style presets, keyboard proofreading |
| Small ONNX models: runs on any laptop CPU, auto-accelerates on **OpenVINO / DirectML GPU** + optional Rust wheels (`ctd-rs`, `harvest-rs`) | Built-in **API rescue proxy** (`/api/proxy/v1`) & full-access **Chaos Agent** | Exports the stitched chapter as a ZIP |

[All features, benchmarks and limitations →](docs/FEATURES.md)

## Install

**Windows:** download [MangaTranslator-Setup.exe](https://github.com/tuantran00541-spec/manga-translator/releases/latest/download/MangaTranslator-Setup.exe) and double-click it. If SmartScreen says "Windows protected your PC", click **More info → Run anyway** (the setup is not code-signed yet).

**Or one command**, nothing else needed first:

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/tuantran00541-spec/manga-translator/main/install.ps1 | iex"
```

```bash
# Linux / macOS
curl -LsSf https://raw.githubusercontent.com/tuantran00541-spec/manga-translator/main/install.sh | sh
```

The first install takes 5–15 minutes and about 5 GB free. Then open the **Manga Translator** icon (Windows), or type in a new terminal:

```bash
manga           # open the app
manga update    # get the latest version; models, chapters and settings stay
```

Manual install, Docker, the browser extension and uninstalling: [docs/INSTALL.md](docs/INSTALL.md).

## How it works

**By hand:** import a chapter, clean it, then fix, OCR, translate and letter it in the editor.

**A.I mode:** paste a chapter or series URL, pick a target language and add an A.I key. It auto-classifies `comic_format=auto` (1-call vision probe with heuristic fallback), scans, cleans, reviews and translates single chapters or queues via **Reader-First 2-pass** (archived-image session mode by default: reads 3 annotated pages per turn, archives finished images while keeping the JSON transcript, and translates Pass 2 inside the same conversation with terse genre menus), persists crash-safe disk checkpoints for 1-click resume across restarts, auto-rescues provider limits via the built-in proxy, and opens the result in the same editor. Keys, proxy and providers: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**UI language & workspace:** switch the entire app UI between **Vietnamese (`VI`)** and **English (`EN`)** from the top bar or Settings, or open **Chaos Agent** inside the app for full-access local scripting and workflow automation (it runs with your user permissions, with no isolation layer or approval gate).

Hand-drawn sound effects, text painted into the art and warped lettering still need a person; [the full list](docs/FEATURES.md#current-limitations).

## License

[AGPL-3.0](LICENSE). Fonts (OFL-1.1), the Vietnamese word list (MIT) and the downloaded models keep their own licenses.
