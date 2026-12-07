# Security Changelog

Security hardening history for `manga-translator`. If you forked from a commit prior to these patches, **apply all fixes below** before exposing the repository publicly or deploying on a VPS.

## [security-1] — 2026-07-31

### Critical Issues Patched

| Ref (informal) | Description | Files |
|---|---|---|
| SSRF | `POST /api/chapter` accepted arbitrary URLs → could fetch `file://`, `http://169.254.169.254/`, private IPs, or scan internal networks | `app/security.py` (new), `app/main.py`, `app/downloader/registry.py` |
| Path Traversal | `chapter_id` was joined directly into `Path / chapter_id` → `..%2F..%2Fetc%2Fpasswd` could read files outside the project directory | `app/security.py` (new), `app/main.py` |
| Race Condition | Concurrent requests mutating `manifest.json` could overwrite each other and lose translation data | `app/pipeline.py` (using `filelock`) |
| Thread-Unsafe OCR Init | Concurrent threads initializing PaddleOCR/MangaOCR caused memory leaks and race conditions | `app/ocr/multi_lang_ocr.py` |
| Upload DoS | `/api/repaint_mask` had no PNG upload size cap → a 500 MB payload could crash the server | `app/main.py` (`RequestSizeLimitMiddleware`) |

### New Files

- `app/security.py` — Centralized validation module:
  - `validate_url(url)` — blocks disallowed schemes and private/loopback/link-local/CGNAT/multicast IPs
  - `validate_chapter_id(id)` — enforces `^[a-f0-9]{8}$`
  - `MAX_REQUEST_BYTES = 50 MB` — upload size limit constant

### Modified Files

- `app/main.py` — request size middleware, `chapter_id`/URL validation, safe image endpoints, generic 500 error handler
- `app/downloader/registry.py` — defense-in-depth URL checks
- `app/pipeline.py` — per-chapter `filelock`, atomic manifest writes
- `app/ocr/multi_lang_ocr.py` — thread-safe OCR initialization

### Verification

```bash
curl "http://127.0.0.1:8000/api/chapter/..%2F..%2Fetc%2Fpasswd"
# Expected: 400 Invalid chapter_id

curl -X POST http://127.0.0.1:8000/api/chapter \
  -H "Content-Type: application/json" \
  -d '{"url": "http://169.254.169.254/latest/meta-data/"}'
# Expected: 400 blocked IP
```

## [security-2] — 2026-07-31

### Remaining P0 Issues Patched

| Ref | Description | Files |
|---|---|---|
| A3 | `cv2.imdecode` did not enforce `PIL.MAX_IMAGE_PIXELS` | `app/pipeline.py` |
| A4 | `RenderRequest.translations` had no size limit | `app/main.py` (Pydantic validators) |
| A5 | Direct writes to `manifest.json` risked corruption on crash | atomic write `*.tmp` + `os.replace()` |
| A6 | `uvicorn.run(reload=True)` was hardcoded | `run.py` reads `RELOAD` env var |
| A7 | Playwright Chromium sandbox hardening | `generic_js.py` |
| A8 | `StaticFiles` mounting `/data` exposed path traversal | removed mount, serve via `/api/image/...` |
| A10 | Stack trace leaked on HTTP 500 | generic 500 exception handler |

### Follow-ups (P1/P2)

- [x] Dockerfile + docker-compose
- [ ] Auth (if exposed publicly): HTTP Basic Auth via reverse proxy or JWT

> Note: At the time of this 2026-07-31 audit, inference was CPU-only (`CPUExecutionProvider`). Optional Windows DirectML GPU/iGPU acceleration (`onnxruntime-directml`) was added later with automatic CPU fallback.

## [quality-1] — 2026-07-31

### Code Quality Improvements

- Structured logging (`loguru`), toast UX, modularized editor scripts, type hints
- New dependencies: `loguru`, `filelock`

---

Author: security audit  
Date: 2026-07-31
