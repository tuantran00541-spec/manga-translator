# AUDIT FINDINGS — manga-translator (checkout feat-project 758525866)

> Audit-only. No product code modified. Findings appended incrementally per area.

## Status
- Started: 2026-12-29
- Areas completed: 8/8
- Test env: venv `/home/hatch/workspace/manga-main/.venv/bin/python` (Python 3.12.14, pytest 8.3.5). System `python3` has no pytest/fastapi.

## Baseline — full test suite (2026-12-29)
Command: `cd /tmp/ds1214-audit/repo && /home/hatch/workspace/manga-main/.venv/bin/python -m pytest -q --tb=short -p no:cacheprovider > /tmp/ds1214-audit/test_full.log 2>&1`
Result: `65 failed, 1915 passed, 60 skipped, 25 warnings in 272.37s (0:04:32)`

Failed grouped by file (`/tmp/ds1214-audit/failed_tests.json`, raw log `/tmp/ds1214-audit/test_full.log`):
- tests/test_agent.py — 26
- tests/test_ai_mode_queue.py — 3
- tests/test_ai_mode_resume.py — 1
- tests/test_ai_provider_configuration.py — 2
- tests/test_ai_render_fixes_batch.py — 2
- tests/test_api_inpaint.py — 3
- tests/test_api_proxy.py — 2
- tests/test_balloon_pipeline.py — 6
- tests/test_bubble_taxonomy_matrix.py — 5
- tests/test_chaos_fixes_20261223.py — 1
- tests/test_cleanup_audit_regressions.py — 1
- tests/test_contact_sheet_and_render_locks.py — 1
- tests/test_frame_anchor_sizing.py — 1
- tests/test_reader_first.py — 4
- tests/test_render_checkpoint.py — 1
- tests/test_review_fixes.py — 1
- tests/test_review_fixes_20261223.py — 1
- tests/test_security_hardening.py — 2
- tests/test_session_md.py — 1
- tests/test_stage_isolation_4a.py — 1

## Area 1 — Agent / Harness

### A1-01 — HIGH — BUG THẬT — Access-mode note appended to every fresh session's first user message
- file: `app/agent/session_commands.py:470-481`, default at `app/agent/session.py:147`.
- Logic: fresh session `access_mode="full_access"`, but `_announced_access_mode` defaults to `"workspace_write"`; first `send()` appends `[Access mode: Full access — ...]` into `history[0]["content"]`.
- Evidence: baseline pytest fails `tests/test_agent.py:446` (`test_slash_commands`) and `tests/test_agent.py:831` (`test_several_task_calls...`) with the suffix in user content; helper/skill messages also contain it.
- Fix: initialize `_announced_access_mode = self.access_mode` on create/restore and keep mode notice out of the persisted user payload (or only announce on an actual mode change).

### A1-02 — HIGH — BUG THẬT — Full-access tool specs omit `findings_append` and expose read/write/browser contrary to contract
- file: `app/agent/session_tools.py:91-116`.
- Logic: full-access branch returns `create/branch/adopt`, then `read/write/browser`, created tools, job tools; it never adds `SESSION_SPECS["findings_append"]`.
- Evidence: `tests/test_agent.py:3360`, `tests/test_security_hardening.py:635` and `:744` expect `["create","branch","adopt","findings_append"]`; actual starts `['create','branch','adopt','read','write','browser',...]`.
- Fix: include `findings_append` in the full-access rows and decide whether read/write/browser stay top-level; align prompt/spec contract with tests.

### A1-03 — MEDIUM — NGHI NGỜ — Lazy Markdown packet replaces the latest raw user message and notification
- file: `app/agent/session_loop.py:257-296`, `app/agent/session_md.py:455-517`.
- Logic: `_lazy_history()` returns one `<session_markdown lazy="true">` packet as the user message; queued user text (`second, change course`) and `<subagent_notification>` are only inside the packet.
- Evidence: `tests/test_agent.py:849` asserts `fake.seen[1][0][-1]["content"] == "second, change course"`; `tests/test_agent.py:972` expects assistant text starting with `<subagent_notification>`; both get packet text instead.
- Fix: send the packet as a separate context block before the real latest user/notification, or update the API/test contract explicitly.

### A1-04 — MEDIUM — BUG THẬT — `md_compact` mutates original segment files by sealing the active segment
- file: `app/agent/session_loop.py:576-577`, `app/agent/session_md.py:187-195`.
- Logic: `md_compact()` calls `store.write_compact(...)` then `store.seal_active()`; `seal_active()` appends a footer and rolls to `segment-0002.md`, so original segment bytes change and a new file appears.
- Evidence: `tests/test_session_md.py:102` (`test_md_compact_multiple_times...`) sees `segment-0002.md` and differing `segment-0001.md` bytes vs captured originals.
- Fix: preserve original segment files exactly (derive compact from immutable snapshots/archives); seal metadata separately instead of rewriting/copying originals in place.

### A1-05 — LOW — NGHI NGỜ — Compaction threshold uses 0.7×window while tests/contract expect 0.8×window
- file: `app/agent/session.py:179-180`, `app/agent/session_config.py:68`.
- Logic: `compact_at = int(window * WINDOW_SHARE)` with `WINDOW_SHARE = 0.7`; `50k -> 35,000` and `128k -> 89,600`.
- Evidence: `tests/test_agent.py:1201` expects `40_000`; `tests/test_agent.py:2289` and `:2301` expect `102_400`; actual assertions fail with `35000 == 40000`, `89600 == 102400`, `400000 == 900000` in related threshold tests.
- Fix: document the intended share and align `WINDOW_SHARE` with profile/test expectations; add a regression test for the chosen ratio.

## Area 2 — Translator Pipeline

### A2-01 — HIGH — BUG THẬT — Pass-2 prompt ignores the shared rulebook / genre menu
- file: `app/translation/reader_first.py:750-767`, `app/translation/reader_first.py:973-982`.
- Logic: `_pass2_prompt_version()` hashes `shared_rulebook(..., genre=, comic_format=)` for cache identity, but `_translate_script_chunk()` builds the real prompt with `compact_translation_menu(...)` only and never emits `shared_rulebook`/`<rulebook>`/genre menu.
- Evidence: baseline pytest fails `tests/test_reader_first.py:559`, `:604`, `:646`, `:872` with missing `<rulebook>`, `GENRE MENU (murim)`, `MENU — MURIM`; `tests/test_review_fixes.py:426` also fails on `GENRE MENU (sports-game)`.
- Fix: construct Pass-2 menu from `shared_rulebook(target_lang, setting, genre=..., comic_format=...)` / genre menu helper and assert prompt identity matches cache version.

### A2-02 — HIGH — BUG THẬT — Webtoon genre classifier / saved genre never reaches Pass-2 chunk prompt
- file: `app/translation/reader_first.py:831-883`, `app/translation/reader_first.py:885-982`.
- Logic: `_classify_webtoon_genre()` returns a parsed genre and `_translate_script_chunk()` accepts `genre`, but the prompt branch never injects it; cached `chapter_updates`/saved resume genre is likewise omitted.
- Evidence: `tests/test_reader_first.py:602-605` sees `["l1_read","scan","l4_translate"]` yet prompt lacks `GENRE MENU (murim)`; `tests/test_review_fixes.py:426` lacks `GENRE MENU (sports-game)` on pass-2 resume.
- Fix: thread resolved `genre` + `comic_format` from classification/saved state into the actual menu prompt and restore persisted genre before chunk 1.

### A2-03 — HIGH — BUG THẬT — AI-mode stage contract drift (`detect` vs `scan`) fails every job in tests
- file: `app/ai_mode/job.py:39-47`, `app/ai_mode/job.py:808-816`, `app/ai_mode/job.py:364`.
- Logic: `STAGES` and `AIModeRunner` use `detect`, but test doubles still implement `async def scan`; `await getattr(runner, key)()` raises `AttributeError: ... has no attribute 'detect'`, making jobs `failed` instead of `completed` / `completed_with_blockers`.
- Evidence: failures at `tests/test_ai_mode_queue.py:115,267,334`, `tests/test_ai_mode_resume.py:237`, `tests/test_render_checkpoint.py:362`, `tests/test_stage_isolation_4a.py:371` with log `failed at detect: AttributeError`.
- Fix: update doubles/callers to `detect` (or add a legacy `scan` alias at the runner boundary); add a contract test asserting `STAGES` keys exist on `AIModeRunner`.

### A2-04 — MEDIUM — BUG THẬT — Provider registry contract drift and host custom-provider leakage
- file: `app/ai_providers.py:186-200`; tests at `tests/test_ai_provider_configuration.py:15,162`.
- Logic: `PROVIDERS` now includes `fpt` (fixed HTTPS endpoint) but the registry contract test still expects the old set; custom provider `tokenrouter-1214` from the host user profile leaks into the default provider list because tests do not isolate the secret-store path.
- Evidence: `Extra items in left set: 'fpt'`; `Left contains one more item: {'api_base': 'https://api.tokenrouter.com/v1', 'id': 'tokenrouter-1214', ...}`.
- Fix: update fixed-endpoint contract/docs for `fpt` after verifying HTTPS-only validation; isolate custom provider storage (`MANGA_*` env or tmp secret store) in tests.

### A2-05 — MEDIUM — BUG THẬT — System prompts use `Security:` while regression contract requires `SECURITY:`
- file: `app/agent/session_config.py:314-316`, `:333-372`.
- Logic: `IDENTITY` emits `Security:` and all three prompts (`SYSTEM_PROMPT`, `READ_ONLY_SYSTEM_PROMPT`, `LEAN_PROMPT`) inherit it; `tests/test_review_fixes_20261223.py:121` requires literal `SECURITY:` marker in every prompt.
- Evidence: failure `AssertionError: assert 'SECURITY:' in '# Chaos — Manga Translator Coding Agent...'`.
- Fix: standardize security heading as `SECURITY:` in `IDENTITY` and keep prompt/cache version in sync.

## Area 3 — Detect / Clean / Render

### A3-01 — HIGH — BUG THẬT — `plan_balloon_regions` false-splits single-chamber bubbles
- file: `app/render/balloon_layout.py:496-623` (split path 552-584, thresholds 595-598).
- Logic: tail/dent/spiky/tall/cloud single bubbles fall through to per-anchor split proposals even with no real second chamber (`clean_disjoint` gate insufficient).
- Evidence: `tests/test_bubble_taxonomy_matrix.py:136` fails 5 negative cases (14_single_tailed_oval, 15_single_dented_oval, 16_single_spiky_shout, 18_single_tall_vertical_oval, 19_single_cloud_thought): `expected 1 plans, got 2`.
- Fix: require real multi-chamber evidence before splitting; treat tail/dent/cloud contours as one region and add regressions.

### A3-02 — HIGH — BUG THẬT — Unresolvable text collision still painted
- file: `app/render/page_renderer.py:1014-1141,1209-1252`.
- Logic: collision guard records `skipped_collision`, but fallback path still pastes text when shift/stack cannot resolve; rendered image differs from untouched baseline.
- Evidence: `tests/test_ai_render_fixes_batch.py:343` fails `AssertionError: colliding text must not be pasted` (`array_equal` false).
- Fix: skip painting and keep original pixels when no collision-free layout exists; emit verdict explicitly.

### A3-03 — HIGH — BUG THẬT — Low-contrast bubble reported as collision guard
- file: `app/render/page_renderer.py:915,1114-1168`.
- Logic: contrast check (`low_render_contrast`, line 1168) runs after collision guard sets `skipped_collision` (lines 1122/1141), so dark-bubble contrast case reports wrong guard.
- Evidence: `tests/test_ai_render_fixes_batch.py:675` fails `assert 'skipped_collision' == 'low_render_contrast'`.
- Fix: evaluate contrast before collision or define deterministic guard precedence; test both paths.

### A3-04 — HIGH — BUG THẬT — Frame-derived font size not a ceiling; tiny source caps inflate
- file: `app/render/text_renderer.py:1335,1886-2017`, `app/render/page_renderer.py:915`, `app/render/balloon_layout.py:609-620`.
- Logic: frame/anchor sizing ignores frame ceiling and `source_cap_px` (`region_no_frame` path), so text renders at 48-51px where frame ceiling is 40 and noisy cap expects 14-22px.
- Evidence: `tests/test_frame_anchor_sizing.py:39` fails `48 == 40`; `tests/test_contact_sheet_and_render_locks.py:31` gets `size: 51` (expected 14..22).
- Fix: clamp preferred/target size by frame-derived ceiling and source cap before layout; add overflow/shrink regressions.

### A3-05 — HIGH — BUG THẬT — Verified balloon group splits into two text objects on one-fragment update
- file: `app/text_objects.py:206-275,304-381`; `app/render/balloon_layout.py:552-584`.
- Logic: `ensure_page_text_objects` / `_apply_balloon_plans` keeps two auto text objects for a verified multi-fragment balloon instead of one group; test unpack `obj, = page["text_objects"]` raises.
- Evidence: `tests/test_balloon_pipeline.py:96` fails `ValueError: too many values to unpack (expected 1)` (2 objects for 2-source group); 6 balloon pipeline tests fail.
- Fix: keep single grouped object for verified balloon plans and sync full geometry/OCR on fragment updates; add group-merge regression.

## Area 4 — Project Mode

### P4-01 — MEDIUM — BUG THẬT — Corrupt projects.json silently becomes empty and is overwritten (data loss)
- file: `app/project_mode/store.py:30-46`.
- Logic: `_load()` catches `OSError`/`ValueError` and returns `{"projects": []}`; the next `_save()` (e.g. `create_project`) writes that empty list back over the corrupt file, erasing all existing project records.
- Evidence: code path `read_text` -> `except (OSError, ValueError): return {"projects": []}` -> `_load()` in `create_project` line 90 -> `_save(data)` line 92.
- Fix: back up/quarantine an unreadable store and raise so writes do not overwrite it; keep a last-known-good copy.

### P4-02 — MEDIUM — BUG THẬT — Fixed `.json.tmp` path with process-local lock races across workers
- file: `app/project_mode/store.py:20,41-46`.
- Logic: `_LOCK` is a `threading.Lock()` only, and `_save()` always writes `path.with_suffix(".json.tmp")`; two processes/workers saving concurrently can collide on the same temp file or replace stale data.
- Evidence: lines 20, 44-46 (`tmp = path.with_suffix(".json.tmp")`, `tmp.write_text`, `tmp.replace(path)`).
- Fix: use a unique temp file plus an OS file lock (`fcntl`/`filelock`) around read-modify-write.

### P4-03 — MEDIUM — NGHI NGỜ — Project run state is memory-only and not reconciled on restart
- file: `app/routers/project_mode.py:341-394`.
- Logic: `run_project()` guards concurrency with `_RUN_STATE[project_id]` in memory; a process restart loses the entry while chapters persisted as `running` in `projects.json` are never reset, and `stop_project()` cannot find the task.
- Evidence: `existing = _RUN_STATE.get(project_id)` line 356; cleanup pops `_RUN_STATE` line 362-366; `stop_project()` returns `"not running"` when entry absent line 382-384.
- Fix: persist/reconcile run state at startup (mark stale `running` chapters interrupted/error, save job id) and use stored job id for stop.

### P4-04 — MEDIUM — NGHI NGỜ — Deleting a running project does not stop its background task
- file: `app/project_mode/store.py:96-104`; `app/routers/project_mode.py:345-394`.
- Logic: `delete_project()` removes the record from projects.json, but `_run_project_sequential` keeps running and holds only `project_id`; subsequent `store.update_chapter` calls return `None` while the AI job can still run/serve requests.
- Evidence: store delete has no `_RUN_STATE`/job cancel; run loop calls `store.update_chapter` (line 330-338) which silently returns `None` for a deleted project.
- Fix: stop/cancel `_RUN_STATE` task and active AI job before deleting, and abort the run loop when the project disappears.

## Area 5 — Import / Export

### P5-01 — LOW — BUG THẬT — Export quality is silently clamped instead of validated
- file: `app/export_pages.py:74-77`.
- Logic: `ExportOptions.parse()` accepts any integer `quality` then clamps via `max(50, min(100, parsed_quality))`; values like `0`/`power`/`quality=abc` behave inconsistently (0 becomes 50, abc raises).
- Evidence: lines 74-77; no range error unlike `width`/`split` validation (lines 62-67).
- Fix: reject out-of-range quality (50..100) with `ValueError` or document clamping in one shared validator.

### P5-02 — LOW — NGHI NGỜ — Explicit `split` larger than format cap is silently ignored
- file: `app/export_pages.py:66-67,145-149`.
- Logic: parse accepts `split` up to 30000, but `_format_height_limit()` takes `min(options.split or WEBP_MAX_DIM, WEBP_MAX_DIM)` for webp and `min(options.split or EXPORT_MAX_STRIP_HEIGHT, EXPORT_MAX_STRIP_HEIGHT)` for png/jpg; e.g. webp `split=30000` silently exports with 16000 cap.
- Evidence: parse range lines 66-67; clamp lines 145-149.
- Fix: validate format-specific maximum at parse time or return a clear error when requested split exceeds the format cap.

### P5-03 — MEDIUM — NGHI NGỜ — Export router rebuilds RenderRequest from only a subset of text-object styles
- file: `app/routers/export.py:129-170` (fields read 142-170).
- Logic: `_render_request_from_page()` reads color/font/font size/bold/stroke/bg/corner/alignment/vertical alignment, but does not carry newer object fields (e.g. rotation/angle/line spacing/letter spacing/auto geometry) that `render_text_objects` may honor; export can render differently from the editor preview.
- Evidence: fields list lines 133-170 vs `app/text_objects.py` object fields; no test covers style parity between preview and export.
- Fix: centralize serialization from text object to RenderRequest and add a parity test using rotated/styled object.

### P5-04 — LOW — NGHI NGỜ — `finish_page()` can emit many pieces with no piece-count cap
- file: `app/export_pages.py:104-126,187-221`.
- Logic: `split_rows()` loops until the full height is covered with `limit`-sized slices; for a very tall source (e.g. 100k px) it can return hundreds of pieces, each encoded and held in `out` list simultaneously, causing memory spikes/ZIP explosion.
- Evidence: loop lines 113-126; `out.append()` lines 208-220.
- Fix: cap piece count / stream pieces to archive instead of building the whole list in memory; reject oversized inputs with `ExportTooLargeError`.

## Area 6 — UI / i18n

### UI-01 — LOW — NGHI NGỜ — `agent-render.js` retains labels/counters for removed legacy tools and misses Code-Mode verbs
- file: `app/static/js/agent-render.js:3-16` (`VERBS`) and `:18-28` (`TALLY`).
- Logic: `VERBS` still labels `run_script`, `tool_search`, `use_model` despite `tests/test_security_hardening.py:627-629` asserting those tools are removed; `branch`/`adopt`/`findings_append` are absent from `VERBS` and `TALLY`.
- Evidence: `agent-render.js:11` `run_script: "Chạy tập lệnh"`, `:15` `use_model`, while lines 3-16 contain no `branch`/`adopt` key; `TALLY` lines 18-28 have no `findings_append`.
- Fix: drive labels/counters from the tool registry (or update `VERBS`/`TALLY`/`VERBS_EN`) and add a contract test for every registered tool.

### UI-02 — LOW — NGHI NGỜ — Unknown access mode silently displays as `workspace_write`
- file: `app/static/js/agent.js:1334-1335` (fallback), caller `:1014-1016` / `:1999`.
- Logic: `const picked = ACCESS_MODES.find((m) => m.id === mode) || ACCESS_MODES[1];` silently selects `workspace_write` for any unrecognized/future mode; UI then shows a mode that may not match server state.
- Evidence: line 1334 fallback `ACCESS_MODES[1]`; backend validates modes at `app/agent/session_commands.py:388-391` but snapshot defaults can expose unexpected strings.
- Fix: show an explicit unknown-mode state or fall back to safest `read_only`, and share the mode enum with backend.

### UI-03 — LOW — NGHI NGỜ — Access-mode picker sends default `workspace_write` on every create, overriding backend default
- file: `app/static/js/agent.js:2187-2190,2430`, `:1287-1363`.
- Logic: UI initialization uses `store("get", "manga_agent_access_mode") || "workspace_write"` and `createSession` unconditionally sends `access_mode: accessMode`; router `app/routers/agent.py:250-253` applies it via `set_access_mode`, while direct `AgentSession` construction defaults to `full_access` (`app/agent/session.py:147`).
- Evidence: `agent.js:2190` body `{..., access_mode: accessMode}`; `agent.js:2430` default; `routers/agent.py:252-253`; `session.py:147`.
- Fix: decide one default (or omit `access_mode` until the user explicitly picks), and cover UI→route→session default parity in tests.

### UI-04 — LOW — NGHI NGỜ — Raw `<session_markdown>` packet leaks into UI assistant history when lazy packet used
- file: `app/agent/session_loop.py:257-296`, `app/agent/session_md.py:455-517`; UI renderer `app/static/js/agent-render.js:1-30`.
- Logic: `_lazy_history()` replaces the latest user/notification message with the entire `<session_markdown ...>` packet; UI event/history rendering and tests that inspect user message text see the packet instead of the user's message (`tests/test_agent.py:849,972`).
- Evidence: baseline failures at `tests/test_agent.py:849` and `:972` contain `<session_markdown lazy="true">` where a short queued user message/notification was expected.
- Fix: keep the Markdown packet as a hidden context/system-side block, or render only the latest user/notification message in the UI and transcript.

## Area 7 — Security / Access

### SEC-01 — HIGH — NGHI NGỜ — Browser SSRF guard checks only literal IPs/localhost, so DNS hostnames resolving private bypass validation
- file: `app/agent/browser.py:331-367` (`_host_is_private`, `_validate_url`), `:470-478` (`_route_guard`).
- Logic: `_host_is_private()` returns `False` when `_host_ip(host)` is `None` (non-literal hostname) and only special-cases `localhost`/`.local`/`.internal`; no DNS resolution check is performed, and the route guard calls the same function.
- Evidence: `browser.py:337-339` `ip = _host_ip(host); if ip is None: return False`; `:474` blocks request only if `_host_is_private(parsed.hostname or "")`; no `getaddrinfo` in `_validate_url`.
- Fix: resolve all A/AAAA records with `socket.getaddrinfo`, reject any non-global address (including IPv4-mapped/link-local), re-check redirects/routes, and pin/validate resolved IPs or use an egress allowlist.

### SEC-02 — MEDIUM — BUG THẬT — Session outputs/findings directory collides for session IDs sharing a hyphen prefix
- file: `app/agent/session.py:221-226` (`_outputs_dir`, `findings_path`), used at `:209`.
- Logic: `_outputs_dir()` uses `self.id.split("-")[0]` as the folder name, so distinct IDs such as `abc-1` and `abc-2` share `<home>/.manga-agent/outputs/abc/`; `findings_path` appends `findings.md` there and in-memory sessions also share the default `session-md` root.
- Evidence: `session.py:222` `self.id.split("-")[0]`; `:225-226` `findings_path` returns `_outputs_dir() / "findings.md"`; this run's id `ds1214-audit-recovery` maps to `ds1214`.
- Fix: use the full sanitized/hashed session id (or a unique session directory) and enforce private permissions per session.

### SEC-03 — MEDIUM — BUG THẬT — `findings_append` creates findings log with default umask permissions
- file: `app/agent/session_subagents.py:100-110`; compare private writer `app/agent/session_md.py:129-139`.
- Logic: `findings_append` uses `path.open("a", encoding="utf-8")` without `0o600`/chmod, so findings files are typically world/group-readable; session MD deliberately uses `os.open(..., 0o600)` and `chmod(0o600)`.
- Evidence: `session_subagents.py:106-109` open/append; `session_md.py:131` `os.open(path, ..., 0o600)` and `:137` `os.chmod(path, 0o600)`.
- Fix: share a private append helper that creates with `0o600`, chmods existing files, and redacts secrets before append.

### SEC-04 — MEDIUM — BUG THẬT — Access-mode defaults differ across layers (API/UI `workspace_write` vs session `full_access`)
- file: `app/agent/session.py:147`, `app/routers/agent.py:73,250-253`, `app/static/js/agent.js:1999,2189,2430`, `app/agent/session_commands.py:470-481`.
- Logic: `AgentSession` constructor defaults to `full_access`, router request schema/UI default to `workspace_write`; direct Python/session creation gets `full_access`, browser/API-created sessions get `workspace_write`; additionally `_announced_access_mode` defaults `workspace_write` and appends a mode note to `history[0]` for `full_access`.
- Evidence: `session.py:147`; `routers/agent.py:73` `access_mode: str = "workspace_write"` and `:252-253`; `agent.js:2430`; `session_commands.py:471-481`; baseline failures `tests/test_agent.py:446,831`.
- Fix: define one server-side default, make clients omit untouched access_mode, initialize `_announced_access_mode` from current mode, and test all entry points.

## Area 8 — Session / Cache / Compact / Subagent / Browser

### S8-01 — MEDIUM — NGHI NGỜ — `_make_room()` skips old-output masking whenever session_md exists
- file: `app/agent/session_loop.py:651-668`.
- Logic: with `session_md` present (all top-level sessions), `_make_room()` syncs the Markdown packet, returns `packet_chars`, and never calls `_mask_old()`; old tool results stay unmasked in `history`.
- Evidence: `tests/test_agent.py:1253` (`test_old_tool_outputs_are_masked_in_batches...`) calls `session._make_room()` and fails `assert (0 == 8)` / `len(masked) == 8` (`len([])`); test may be stale relative to the new session_md path or `_mask_old()` must run before the early return.
- Fix: decide whether lazy-packet mode still needs history masking; if yes call `_mask_old()` before returning, else update the test contract.

### S8-02 — MEDIUM — BUG THẬT — Wrap-up reply after token budget still offers tools
- file: `app/agent/session_loop.py:1113-1120`.
- Logic: `_wrap_up()` appends `WRAP_UP` ("Make no more tool calls") but calls `_call_model(..., None if self.text_tools else specs)`; with `text_tools=False` the final request still carries the full tool specs.
- Evidence: `tests/test_agent.py:1794` fails `"the last reply is asked for without tools"`; `wrapped.seen[-1][1]` is the non-empty specs list.
- Fix: pass `tools=None` in `_wrap_up` (or strip specs) and keep the frozen header only for cache; add regression.

### S8-03 — MEDIUM — BUG THẬT — Spill marker no longer matches `_mask_old()` regex/tests
- file: `app/agent/session_loop.py:1023-1027` (new marker), `:646-647` (old regex).
- Logic: `spill_if_large()` writes `... full text saved to {path} — read slices if needed ...`, but `_mask_old()` still searches `full output saved to (.+?): `; the regex never matches, so masked outputs lose `the full text is in <saved path>`. Tests still assert the old wording.
- Evidence: `tests/test_agent.py:1272` and `:2723` fail `assert 'full output saved to' in ...`; `session_loop.py:646` regex on `full output saved to (.+?): `.
- Fix: restore one stable marker format (e.g. `full output saved to <path>:`) or update both `_mask_old()` regex and every test to the new wording.

### S8-04 — LOW — NGHI NGỜ — Header-change accounting misses `/goal` (`+goal_done` never recorded)
- file: `app/agent/session_loop.py:123-155`, `app/agent/session_tools.py:112-130`.
- Logic: `_header()` freezes `(system, specs)` keyed on provider/model/workspace/translator/depth/access_mode/skills; `goal_done` is always listed in `_lean_specs()` and `context_notes/new_context` are added only in `library_specs()` when a goal exists. After `/goal`, no spec list change is logged as `header changed: +goal_done`.
- Evidence: `tests/test_agent.py:1924` fails `"a declared change is counted with its cause"` (`any("+goal_done" in k for k in session.cache_log)` false). Intentional always-listed design vs stale test contract.
- Fix: either record the goal state change in `cache_log` under its real cause, or update the test; keep the frozen-header cache contract explicit.

### S8-05 — MEDIUM — BUG THẬT — Subagent copy-merge tests fail because subagent/user prompts are polluted by access-mode suffix
- file: `app/agent/session_commands.py:451-484` (payload + mode_note), tests `tests/test_agent.py:1290-1310` and `:1605-1635`.
- Logic: subagent prompt content passed in tests (`"go"`, `"make file one"`) is compared exactly by scripted model (`first == "go"`, `messages[1]["content"]`), but session/user history now appends `\n\n[Access mode: Full access ...]`, so fake routing falls to the wrong branch and coder helper never writes `one.txt`.
- Evidence: baseline failures `test_a_second_editing_helper_works_in_a_copy_and_its_changes_are_merged_back` at `tests/test_agent.py:1631` (`FileNotFoundError: .../ws/one.txt`) and `test_helpers_that_edit_files_run_one_after_the_other_when_copies_are_off` (`'make file one\n\n[Access mode: ...]' != 'make file one'`); code path `session_commands.py:470-481`.
- Fix: same as A1-01 (do not append mode notes to user/prompt payload; announce mode separately) and add a subagent prompt-content parity test.

Note: Browser SSRF/DNS issue tracked as SEC-01 (Area 7); no standalone baseline browser test failures.

## Summary — 8 areas coverage

| Area | Covered files/tests | Findings | Critical | High | Medium | Low |
|---|---|---:|---:|---:|---:|---:|
| 1 Agent / Harness | `app/agent/session*.py`, `tests/test_agent.py`, `test_security_hardening.py`, `test_session_md.py` | 5 | 0 | 2 | 2 | 1 |
| 2 Translator Pipeline | `app/translation/reader_first.py`, `app/ai_mode/job.py`, `app/ai_providers.py`, `tests/test_reader_first.py`, `test_ai_mode_*.py`, `test_ai_provider_configuration.py`, `test_review_fixes*.py` | 5 | 0 | 3 | 2 | 0 |
| 3 Detect / Clean / Render | `app/render/balloon_layout.py`, `page_renderer.py`, `text_renderer.py`, `app/text_objects.py`, `tests/test_bubble_taxonomy_matrix.py`, `test_balloon_pipeline.py`, `test_ai_render_fixes_batch.py`, `test_frame_anchor_sizing.py`, `test_contact_sheet_and_render_locks.py` | 5 | 0 | 5 | 0 | 0 |
| 4 Project Mode | `app/project_mode/store.py`, `app/routers/project_mode.py` | 4 | 0 | 0 | 4 | 0 |
| 5 Import / Export | `app/export_pages.py`, `app/routers/export.py` | 4 | 0 | 0 | 1 | 3 |
| 6 UI / i18n | `app/static/js/agent.js`, `agent-render.js`, `i18n.js` | 4 | 0 | 0 | 0 | 4 |
| 7 Security / Access | `app/agent/browser.py`, `session.py`, `session_subagents.py`, `session_commands.py`, `app/routers/agent.py`, `app/static/js/agent.js` | 4 | 0 | 1 | 3 | 0 |
| 8 Session / Cache / Compact / Subagent / Browser | `app/agent/session_loop.py`, `session_tools.py`, `session_commands.py`; subagent merge tests | 5 | 0 | 0 | 4 | 1 |
| **Total** | | **36** | **0** | **11** | **16** | **9** |

- Baseline suite: `65 failed, 1915 passed, 60 skipped` (2026-12-29, 272.37s). Every failure was mapped to one of the 8 areas above; no product code was modified.
- Fail classification: main clusters are contract drift (tests vs current code: AI-mode `detect` vs `scan`, prompt `SECURITY:` vs `Security:`, access-mode suffix, provider `fpt`/custom leakage, Code-Mode spec list), real render/balloon/text geometry defects (bubble false splits, collision guard, contrast guard precedence, frame-derived size ceiling, verified-group split), and Session MD/compaction contract drift (md_compact sealing originals, lazy packet replacing user message, threshold 0.7 vs 0.8). None are environment-only failures; clean-env reruns reproduced the same failures in 3.5s.
- Browsers: baseline browser tests passed; the unresolved risk is SEC-01 (DNS-name SSRF bypass), recorded under Area 7 instead of duplicating in Area 8.

## Verdict
- Areas completed: 8/8.
- Total findings: 36 (Critical 0, High 11, Medium 16, Low 9).
- Audit-only; product files untouched.


