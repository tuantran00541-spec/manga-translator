# Part 1/3 — /translator Chaos end-to-end (2026-12-28)

Verdict: PASS after 3 fixes, pushed to feat-project `679553430ae68eb49c54047b99beec0f41102876`
(parent remote tip f59f15af8 from render team, rebased clean; main unchanged 25cd5b8ea,
verified via ls-remote + FETCH_HEAD == HEAD).

## Bugs found by repro, fixed at root
1. **Plugin file named `app.py` escapes app-only**: plugin group = file stem, so group
   "app" passed the Translator filter; `app_evil` executed (probe-before.log: PWNED).
   Fix: Translator keys off `registry.app_tools` (names app_bridge itself registered),
   not the group string. (registry.py, app_bridge.py, session_tools.py)
2. **Profile replace view_image -> MCP tool** swapped a non-app tool into Translator
   specs and execution (probe-before-vision.log: MCP shell ran as view_image).
   Fix: ignore replace swaps in specs() and in execute dispatch while Translator on.
   (session_tools.py, session_subagents.py)
3. **app_render_page rendered_path always ""**: bridge read res["rendered"], render
   returns {"output": "/api/image/..."}; model got no path to view_image.
   Fix: return data/output/<chapter>/page_NNN.png. (app_bridge.py)

Regression tests: +3 (test_translator_mode.py x2, test_app_bridge_tools.py x1).
17 passed (translator+app_bridge). Broader: 64 passed, 3 failed in
app/agent/tests/test_plugin_api.py — verified pre-existing at base via stash.

## E2E evidence (real app server + real model qwen/qwen4-35b-a3b via NVIDIA NIM)
- Server: uvicorn app.main:app 127.0.0.1:8799 from wt, /health ok (degraded: lama
  model missing, part 3 territory), /api/chapters lists real chapter 8c74c0cd (15p,
  copied from manga-main/data; original untouched), restart verified, rendered image
  served 200.
- Session: /translator on -> specs = 19 app_* + view_image + ask_user only, system
  prompt "Chaos — Manga Translator Mode". Offered tools recorded per request (7
  requests, all app-only). Model calls: app_page, app_update_text, app_chapters,
  app_page, app_render_page... only app_*.
- Chapter edit: page 8 text_ace1ba761a754a27 "Ngươi là ai?" -> "Ngươi là ai vậy hả?"
  by the model via app_update_text; manifest confirms; app_render_page ok,
  rendered=True, skipped=[]; pixel diff before/after: 2476 px changed, 1674 inside
  object region; eye-check crops page8-crop-before/after.png correct.
  (First render attempts failed 403 due to copied manifest absolute paths pointing
  at manga-main — test-data artifact, paths rewritten in our copy, then render ok.)
- Forbidden turn: asked model to run shell + create tool; it refused citing
  Translator Mode, zero non-app calls.
- Escape probes (21): created tool (incl. app_* name), chain-/script-/plugin- ids
  with run_command/create, MCP direct, alias bash, task/spawn/branch/adopt,
  plugin_write, read_file, web_fetch, skill, job_output, goal_done, memory —
  all blocked "Translator Mode only offers app tools". Plugin app.py + replace
  view_image blocked after fix (probe-after.log).
- Toggle/resume: /translator off -> specs back to create/branch/adopt+job/goal;
  on again, save, fresh AgentSessionManager resume: translator_mode=True, specs
  app-only, history 18 entries.
- Slash hint + i18n: seed hints in agent.js and server BUILTIN_COMMANDS (21) all
  have EN entries in i18n.js EXACT (0 missing, script-checked); MutationObserver
  translates dynamically added hint nodes; translator on/off messages have EN.
  No Vietnamese left in EN hint descriptions.

## Obstacles / OPEN
- UI screenshot not captured: no local browser (meta-chromium refuses, Playwright
  download needs approval and timed out; browser env cannot reach VM localhost).
  Hint/i18n verified statically + observer code instead. Chapter before/after
  images captured and eye-checked.
- App client transport (SSRF-pinned) cannot egress this VM (CGNAT DNS, known);
  model calls routed via connector surrogate with identical payload/specs.
  TokenRouter free returned 429 (stopped that provider), NVIDIA NIM used.
- Pre-existing: 3 test_plugin_api failures at base; lama model missing in wt.

Files: probe_escape.py, probe-before.log, probe-before-vision.log, probe-after.log,
e2e_translator.py, e2e.log, e2e-events.json, render_verify.py, render.log,
page8-before.png, page8-after.png, page8-crop-before.png, page8-crop-after.png,
server.log, screenshot_ui.py, ui.log — all under part1-translator/.
