# Release gate python-tests — FIXED, gate green

- Commit on origin/main: `42df0eaa6` — "fix(agent): make python-tests pass on the Code-Mode surface"
- Gate run 45027537911 on 42df0eaa6: completed/success — source-sanity success (20s), python-tests success (3m16s), windows-sandbox success (1m13s). Verified from `gh` 2026-11-22 ~20:32 +07.

## Root cause (measured)

The suite did NOT genuinely need >15 min, so no timeout increase was needed. Two causes, both from the 1843f9aa4 Code-Mode switch (2026-11-21) and the e619b0054 MCP-taint hardening:

1. **The hang:** `test_mcp_open.py::test_resources_are_listed...` hung forever in `_wait_for_decision` (`Condition.wait`, no timeout). `_mcp_resource` sets `tainted=True` on the 1st call, so the 2nd call asks for approval — and the test never stubbed a decision. Faulthandler stack dump proved it.
2. **33 Code-Mode breakages:** `run_script`, `replace_in_files`, `move_file`, `delete_file` were removed; `read_file`/`edit_file`/`run_command` became library-only (chain- ids); the "hybrid" tools profile is gone; and the system prompt's own worked example called bare `branch()`/`adopt()`, which don't exist in the code sandbox (only `tools.branch`/`tools.adopt`) — a real product bug, not just a test bug.

## Numbers

- 1,207 tests collected. Full suite locally 265.66s on this 1.5-CPU VM (slowest test 12.07s) → ~3m16s on the runner.
- Local result: 1194 passed, 8 skipped, 5 failed — the 5 failures are all `tests/test_api_proxy.py`, failing only on this VM because its DNS resolves `api.openai.com` to blocked CGNAT `198.18.20.143` (rejected by `app/security.py:_check_ip`); the green gate run proves they pass on the runner.

## Diff (4 files, +78/−57, no comments added)

- `app/agent/session_config.py` — restored `EXAMPLE_BRANCH`/`EXAMPLE_ADOPT` to the working `tools.branch()`/`tools.adopt()` form (verbatim from ae12c2a9d, the last green commit); declared the `as_data` parameter on `fan_out` that `_run_call` already honoured.
- `app/agent/tests/test_mcp_open.py` — stubbed `_wait_for_decision` to allow; read assertion expects the new `[UNTRUSTED MCP RESOURCE...]` taint banner.
- `app/agent/tests/test_approvals.py` — ids `c3b1`/`h10b1` → `chain-c3b1`/`chain-h10b1`.
- `tests/test_agent.py` — `MODEL_TOOLS` shrunk to the top-level surface; plan-mode test expects `create`; writing-a-tool test flipped (create asks in ask mode per e619b0054); `.env` test uses `write_file` (denied) instead of deleted `delete_file`; the 2 run_script tests rewritten as `create()` one-offs; `fan_out` rounds test passes `as_data=True` and uses the auto-parsed list instead of `json.loads`; replace test builds a `replace_in_files` tool (glob+read+edit_file, preview 3 places/2 files preserved); move/delete test moves via a one-off tool and reviews the checkpoint diff; four-tools test rewritten to the Code-Mode surface (`specs() == [create, branch, adopt]`); worked-example test passes with the fixed prompt example.

Work done only in scratch worktree `~/workspace/gate-pytest-wt`. `~/workspace/manga-main`, `gate-fix3-wt` (unpushed trim fix), r15 run 45020807227, TMPT watchdog, and PR #85 untouched. No runs cancelled.

## OPEN items

1. **`create()` code bypasses the `.env` permission rule (hardening gap, needs user decision):** probed earlier — `create()` code doing `open('.env','w')` is NOT denied by the rule and actually wrote `.env`, while `write_file`/`edit_file`/`run_command rm` to `.env` are denied. Out of scope for this gate fix; not fixed. User to decide whether to close it.
2. **Per-call timeout coverage dropped:** the old `run_script(timeout=1)` → `"[stopped after 1 s]"` test was removed — `create()` has no timeout parameter; the worker timeout is the fixed `BRANCH_TIMEOUT = 600s` with no short-timeout unit test. No action unless the user wants one.
3. **Note, not a defect:** `fan_out`'s `as_data` is now a declared, user-visible parameter (it was already implemented).
