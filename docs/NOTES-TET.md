# Handoff Notes (2026-10-21)

## Status
- `main` includes the full app, A.I mode, browser extension setup guide, and the Chaos tab (PR #85, merged at `5393d57f`).
- Latest tagged release is still `V0.3.1`; `V0.4.0` has not been tagged yet.
- Models are fetched from the `models-v1` release (see `scripts/install.py`).
- SonarCloud was already red on `main`. Most warnings in `app/agent/` are intentional: the agent executes commands and reads paths chosen by the model, and the router accepts loopback requests only.

## Terminal-Bench 2.1 (current harness, 89 tasks)
"Clean" excludes tasks where the agent accessed benchmark source files.

| Model | Passed | Clean | Old harness |
|---|---|---|---|
| DeepSeek V4.1 Flash (River) | 72 | 71 | 71 |
| Beam (CommandCode) | 64 | 61 | 42/59 |
| DeepSeek, trimmed/handoff/1M | 71 | 71 | 71 |
| DeepSeek, new English prompt | 72 | 71 | |

A/B tests on Beam (2 runs per branch): full toolset `64/61` and `64/63`; shell-only `60/60` and `67/67`; shell with command list `64/61` and `65/61`. Differences were within noise, so the `shell_only` option was removed.
Adding 3 external skills (`karpathy-guidelines`, `systematic-debugging`, `verification-before-completion`): `63/59` and `63/61`, and the agent never read any `SKILL.md` in either run, so listing skills in the prompt had no effect.
Inlining those 3 skills directly into the system prompt (as if the user invoked `/skill`): `66/63` and `62/60`, costing ~20% more input tokens with no net gain over baseline.

Artifacts live in `audit-results/terminal-bench-2-1/` on the `audit-evidence` branch. Each trial contains `events.jsonl.gz`, `result.json`, and `verifier/`.

## River Cost
| Run | USD |
|---|---|
| 39404992762 | 5.35 |
| 39430009322 (shard 1 rerun) | 5.42 |
| 39441430048 | 6.00 |
| 39521835269 (new prompt) | 6.30 |

Total River spend: `$23.07`; remaining balance ~`$1.90`. `max_usd` now caps the entire run, split evenly across shards.

## Known Issues
- CommandCode weekly quota exhausted at `2026-10-21 01:21Z`, resetting `2026-10-24 23:23Z`; the Muse Spark 1.3 run was cancelled as a result.
- Task `sanitize-git-repo` contains dummy tokens that triggered GitHub push protection. `save-evidence` has redacted tokens since commit `6523f472`; older runs are missing shard 1.
- GitHub runners occasionally start without Docker enabled, causing that shard to score 0 tasks. Re-running the job resolves it.
- `/etc/hosts` does not block `github.com`, so the agent can still reach the benchmark repository on GitHub.
- The browser extension popup re-enables after 120 seconds.

## Backlog Ideas
- `dsh` adapter for the DeepSeek harness.
- AIMD backoff relay for HTTP 429 responses (not yet approved).
