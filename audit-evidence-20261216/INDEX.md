# Audit evidence — 2026-12-16 evening archive

Archived 2026-12-16 ~19:40 +07 at the user's order ("dọn disk máy đi mấy cái quan trọng commit lên nhánh audit evidence"). Source: local `~/workspace/` leg directories on the Muse VM. Text/measurement files only (md/json/csv/py/patch) — no images, zips, ONNX weights, or datasets.

## Contents

| Directory | Leg | Contents |
|---|---|---|
| `safety-net-design-20261216/` | Safety-net research + design | Merged REPORT (incl. census + existing-net + raw-trio appendices), raw-trio paired CSVs/JSONs, D2 judge script |
| `invariant-gates-20261216/` | 3 hard principles implementation | REPORT, RESULTS, REGISTRY spec, RESCUE-ABLATION, registry.json (1,519 cases), registry runner + builder |
| `bubble-border-fix-20261216/` | Bubble-border defect sweep + fix | REPORT, 4 chapter scan reports, 1214 second-pass ADDENDUM + BRIEF, gate JSONs |
| `chapter-overnight-20261215/` | Overnight throughput chain | REPORT, run ledger |
| `chapter-random-20261215/` | Random chapter confirmation (DM10G) | REPORT |
| `disk-cleanup-20261216/` | Morning disk cleanup | REPORT + per-batch deletion logs (batch*.json) |
| `d6-factory-20261215/` | D6 exact-alpha factory (in progress at archive time) | FACTORY/CTD/KIUYHA reports as of 2026-12-16; final verdict pending |
| `p0-eval-lock-20261215/` | P0 series-holdout eval lock | REPORT, EVAL-SPEC, locked cases.json, full-run report + analysis, build scripts |
| `harness-research-20261215/` | Harness rounds 1–4 | REPORT + round2/3/4 reports, TONG-KET, research patterns, rig hooks, round-4 summary + hard-case mine |
| `embedding-probe-20261215/` | CTD/LaMa embedding probes | REPORTs + gate CSVs (verdict: KILL both) |
| `engram-transfer-20261215/` | Engram transfer | REPORTs (all branches closed) |
| `dm10ng-gate-20261215/` | DM10NG B/W gate | REPORT + DEPLOY-REPORT (DM10G deployed) |
| `kiuyha-embedding-20261215/` | Kiuyha embedding leg | REPORT (verdict: KILL) |
| `worktree-diffs/` | Uncommitted worktree state at archive time | `git diff HEAD` patches for gate-fix3-wt, main-test-wt, main-latest-wt, pr90-restore-wt, gate-pytest-wt (+ its GATE-FIX-REPORT.md); untracked D6 factory rig text files from fix-main-gates-wt (fonts + plates.tar.gz excluded as binaries, still local) |

## Production state at archive time (2026-12-16)

- Main head: `241b3460b`. Invariant gates pushed `e1ec4d95a` + fix `a962f9ed6`; bubble-border fix `77d5226d8`.
- Release gate on gates fix: 35 failed / 1401 passed (baseline 42 failed before; remaining failures pre-existing Zero-Font font/style + theme-picker).
- Defect Registry: 1,519 cases, runner 1.22s; I-M1 42/42 FN=0 FP=0.
- Raw trio (no rescue): 9.94% P0 slices / 27.81% chapter slices clean end-to-end.
- D6: CTD-D6 KILL (2 reweight rounds exhausted); Kiuyha/LaMa verdicts pending (runs 49791386667, 49772384758).

## Excluded deliberately

- Binary/large evidence stays local: raw-trio-data-v1.zip (892MB), chapter PDFs, contact sheets, D6 dataset manifests (~3MB each), model weights, chapter data.
- Personal (non-project) reports not archived.
