# Real-Manga Benchmark — FINAL REPORT

- Job: user-ordered 2026-11-29 ~19:43 +07 ("lấy máy github chạy theo yêu cầu"). Branch `benchmark/manga-real-ab`, repo `tuantran00541-spec/manga-translator`.
- Headline: **15/15 matrix runs green, 2,373/2,756 regions translated (86.1%), all-in $3.941674. No config is a clear quality winner.** Semantic accuracy is flat across configs (range 0.038). The only both-judges-corroborated quality deltas: E beats A on naturalness (+0.068), A beats B–E on voice and pronoun. Retrieval and adaptive budget contributed nothing measurable — retrieval was never actually exercised (series carry deferred on all 15 runs). **Cost guard breached by $0.44** ($3.941674 vs $3.50); the matrix finished on the user's explicit 2026-11-29 22:38 order ("benchmark chạy hết ma trận rồi mới báo cáo cuối") after the STOP rule fired. Grading cost $0.
- Recommendation from the numbers alone: if one config must ship, **E** (best of the new-prompt configs, only +$0.008 vs A, best semantic + naturalness) — but it still loses to A on voice, pronoun, and recall, so the honest finding is that the new prompt's gains do not clearly beat the baseline.

## 1. What was benchmarked

- **Code tree (NOT main):** `benchmark/manga-real-ab`, base = PR #90 branch head `b2f27f25e` (`fix/render-invariants-20261129`), per the user's 19:44 correction. Stage fixes on top: Stage 0 P1 fixes `9d0b343d2`; Stage 2 toggles/harness `e9e959275`/`313165c0c`; dataset `66fcac60f`; workflow `98783fba3`; cost/usage fix `feb9bb6a9`/`c68b65b89`; cost-gate hardening `1413a47b8` + test follow-up `e51fee00d`; run artifacts `5b768cd90`/`bb5a002d0`/`9c56bd8d2`/`b7a6215b9`/`4cab8bd00`/`f3a571687`; grading `86ca16682`. Matrix ran on head `e51fee00d`.
- **Main received ONLY the workflow file** (user-approved pattern): `e3f60b652` (workflow, 162 insertions) + `d7c3c4b39` (1 line, MiniRouter prices env). Verified: no other main push from this job.
- **Model + provider:** DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`) via MiniRouter, per the proposal. Key from repo GitHub Secret `MINIROUTER_API_KEY` (paid, ~$4 left of $15/month, reset 2026-12-01T00:00:00Z). No TokenRouter secret exists in the repo — no free-lane fallback was available on runners.
- **Authorization:** user blanket approval 2026-11-29 ~19:46 ("Tôi chấp nhận hết các yêu cầu push và chạy workflow rồi nha đừng hỏi lại") + 22:38 standing order (finish the matrix, no intermediate reports/questions, final report only). This blanket approval does NOT override the AI-cost rule in general — this benchmark job itself was the explicit per-run order, and the $3.50 guard was the spend bound.
- **Configs (cumulative, from `benchmark/configs.json`):** A = baseline, all toggles off. B = A + new prompt. C = B + retrieval. D = C + adaptive output budget. E = D + stable prompt prefix. All five ran on the SAME data, SAME model, SAME conditions (native AI-mode job, budget_usd 0.50/run).
- **Artifacts kept:** full `benchmark/` layout persisted in `~/workspace/manga-benchmark/` (`runs/<config>-ch<chapter>/`, `probe-*-ch336/`, `data/`, `grading/`) and as JSONs under `benchmark/runs/` + `benchmark/grading/` on the branch (165 files; images + 8.7 MB manifest.json excluded from git). No intermediate artifact was deleted.

## 2. Full metrics table (per config, 3 chapters)

Recall is exact from run counts (`translated` field). Judge dims are combined means of Decision 1 + Jev (both in §3); n = 25/25/24/24/25 pairs (A/B/C/D/E), cell dims n = 3 cells per config. Token totals are TRUE totals (prompt + completion; reasoning is a subset of completion — STAGE4's "Total tok" column double-counted reasoning and is corrected here; verified firsthand from all 15 `metrics.json`). Retry rate = `translate_retry` calls ÷ all per-call records (stage counts verified firsthand). Latency p50 = mean of per-run p50; p95 = max of per-run p95. Cache hit rate is null everywhere (MiniRouter usage carries no cache tokens — recorded null, never fabricated). Cost = job total (billed); per-call sums understate it by ~35% (see §5).

| Metric | A (baseline) | B (+prompt) | C (+retrieval) | D (+budget) | E (+prefix) |
|---|---|---|---|---|---|
| Translation Recall | 479/547 = **0.876** | 481/554 = 0.868 | 474/558 = 0.849 | 466/548 = 0.850 | 473/549 = 0.862 |
| Semantic Accuracy | 0.872 (0.915 / 0.828) | 0.874 (0.926 / 0.822) | 0.844 (0.880 / 0.809) | 0.867 (0.882 / 0.853) | **0.882** (0.920 / 0.844) |
| Vietnamese Naturalness | 0.690 (0.753 / 0.627) | 0.735 (0.766 / 0.703) | 0.711 (0.728 / 0.694) | 0.718 (0.741 / 0.696) | **0.758** (0.804 / 0.713) |
| Character Voice Consistency | **0.790** (0.927 / 0.653) | 0.702 (0.885 / 0.520) | 0.717 (0.848 / 0.587) | 0.698 (0.830 / 0.567) | 0.751 (0.918 / 0.583) |
| Glossary Accuracy (judge) | 0.812 (0.914 / 0.709) | 0.783 (0.899 / 0.666) | 0.737 (0.866 / 0.607) | 0.824 (0.922 / 0.727) | 0.798 (0.905 / 0.690) |
| Glossary Accuracy (deterministic, all regions) | **1.000** (44/44) | 0.977 (43/44) | **1.000** (46/46) | **1.000** (44/44) | 0.978 (44/45) |
| Pronoun Accuracy | **0.732** (0.871 / 0.593) | 0.635 (0.803 / 0.467) | 0.690 (0.807 / 0.573) | 0.575 (0.603 / 0.547) | 0.666 (0.812 / 0.520) |
| Input (prompt) tokens | 2,902,395 | 2,677,206 | 2,513,050 | 2,692,049 | 2,474,951 |
| Output (completion) tokens | 374,497 | 600,721 | 658,918 | 707,883 | 612,917 |
| Reasoning tokens (subset of output) | 191,419 | 434,641 | 481,931 | 521,872 | 430,072 |
| Total tokens (prompt + completion) | 3,276,892 | 3,277,927 | 3,171,968 | 3,399,932 | 3,087,868 |
| Cache Hit Rate | null | null | null | null | null |
| Retry Rate (retry calls / all calls) | 25.2% (66/262) | 29.6% (82/277) | 28.8% (80/278) | 29.9% (84/281) | 28.6% (79/276) |
| Latency P50 (avg) / P95 (max) | 16.1s / 33.1s | 18.7s / 51.3s | 18.9s / 105.0s | 18.8s / 96.5s | 17.4s / 54.7s |
| Cost per Chapter (matrix $ / 3) | $0.246281 | $0.262344 | $0.262188 | $0.255169 | $0.248908 |
| Cost per Valid Translation | $0.001542 | $0.001636 | $0.001659 | $0.001643 | $0.001579 |

Per-run detail (translated / cost): A — ch336 120/145 $0.177699, ch337 161/178 $0.266539, ch338 198/224 $0.294605; B — 122/145 $0.200445, 160/182 $0.279188, 199/227 $0.307400; C — 118/148 $0.182678, 155/181 $0.292231, 201/229 $0.311655; D — 115/147 $0.171500, 155/178 $0.275781, 196/223 $0.318225; E — 117/147 $0.175956, 153/177 $0.250329, 203/225 $0.320438. Per-config matrix cost: A $0.738843, B $0.787033, C $0.786564, D $0.765506, E $0.746723. Unreadable regions: 16 total (D-ch338 6, E-ch338 10; other 13 runs 0). Base `translate` calls = 191 for every config; `translate_discover` 5–7 per config. Full per-run table (run ids, tokens, latency, blockers) in STAGE3.md.

## 3. Grading method (Stage 4, $0)

- Sample: 123 judge pairs (120 stratified: 8 per config×chapter cell, quotas dialogue 3 / narration 2 / free_text 1 / thought-or-shout 1 / other-role 1; + 3 error-slice extras), deterministic seed 20261130. Eligible = non-empty source AND non-empty translation; `ASURASCANS.COM` watermark excluded. Judges grade source→translation pairs where "source" is the model's own vision reading, not independent ground-truth OCR — a vision misread is invisible to the judges.
- Judges: Decision 1 (Gemini free tier, 110,820 input tokens, paced ~38K/min) + Jev 1.13-free (100milionseek, 104,780 input tokens), 399 scored rows each, 0 null. Per-pair semantic Pearson r(D1, Jev) = 0.30 — weak per-pair agreement; config means agree on headline deltas only. Combined score = mean of the two judges' means; where judges disagree sharply (voice/pronoun cells, gaps 0.23–0.37), both numbers are shown.
- Known judge limits: naturalness is heavily confounded with pronoun register (short ancient-dialogue lines with "tôi"/"cậu ấy"/"bạn" score 0.05–0.14); judge glossary is unreliable (Jev penalizes labels/pen names and decontextualized terms — deterministic check is the primary glossary evidence); skill names alone score low on semantic (judge noise).
- Eye-check: 21 rendered pages at full resolution (A 7, B 3, C 3, D 4, E 4; ≥2 per config, incl. ch338 for D/E). Defect counts (BLOCKER / MAJOR / MINOR): A 0/0/2, B 0/0/3, C 0/0/3, D 0/1/3, E 0/0/5. No BLOCKERs; no duplicate-name renders (PR90 MAJOR class); no text overflow out of bubble/frame. Only MAJOR: D's ch338 p054 — `[LIVE]` chibi art erased entirely. Worst MINORs: A p026 ghost English remnants in shout bubble; B p010 stray "KHÔNG" over art; C p054 black "[LIVE]" across chibi's face; E p047 "TƯƠNG LAI" touches chibi face. Shared class: p054 vertical English edge fragments identical in all 5 configs (clean-stage gap, not config-differentiating).

## 4. A/B attribution (delta → feature → evidence)

| Delta | Quality | Cost | Feature → evidence / verdict |
|---|---|---|---|
| B−A | naturalness +0.045 (both judges up); voice −0.088, pronoun −0.097 (both down); semantic flat (+0.002); recall −0.008 | +$0.048 | **New prompt — attributable, MIXED, not a win.** Prompt tokens −225K but completion +226K / reasoning +243K, total tokens FLAT (3,277,927 vs 3,276,892): the new prompt makes the model reason/write much more, and output tokens cost ~4× input, so cost rises on the same token count. Retry rate up (25.2% → 29.6%). Trades voice/pronoun for naturalness. |
| C−B | semantic −0.030 (both down); naturalness −0.024; recall −0.019; pronoun +0.055 (Jev-driven) | −$0.0005 (flat) | **Retrieval — UNATTRIBUTED.** Series carry deferred on all 15 runs; seed identical/bundled; retrieval/series-memory NOT exercised end-to-end. Deltas are run-to-run noise, not a retrieval effect. |
| D−C | pronoun −0.115 (D1-driven, Jev −0.026); semantic +0.023; glossary-judge +0.087 (not real: deterministic C = D = 1.000) | −$0.021 | **Adaptive budget — UNATTRIBUTED.** Cost DOWN while ALL token classes went UP (prompt +179K, completion +49K, reasoning +40K) — contradicts a token-based saving; within run-to-run noise (probe A varied ±21%). No credible effect on cost or quality. |
| E−D | naturalness +0.040, voice +0.053 (both up); semantic +0.015 (judges disagree); pronoun +0.091 (D1 +0.209, Jev −0.027 — disagree); recall +0.012 | −$0.019 | **Stable prefix — WEAK attribution.** All token classes down (prompt −217K, completion −95K, reasoning −92K), consistent with prefix reuse on ch336/ch337 but contradicted on ch338 (E prompt 987K vs D 949K, UP) and cache_hit_rate is null everywhere. Most corroborated stepwise quality delta, mechanism unproven. |

Net vs A: E is the best new-prompt config (semantic 0.882, naturalness 0.758, recall 0.862, cost $0.746723, only +$0.008 vs A) but still loses to A on voice (0.751 vs 0.790), pronoun (0.666 vs 0.732), and recall (0.862 vs 0.876). B is worst value (highest cost, voice/pronoun down, no quality win). C and D sit between B and E with no attributable feature effect.

## 5. Cost actually spent + guard breach

- Probes: 6 runs, **$0.117005** (A 0.01771, B 0.018632, C 0.01830, D 0.01928, E 0.02169, probe-5 A 0.021393; all 11/13 translated, cost non-null).
- Matrix: 15 runs, **$3.824669**. All-in: **$3.941674 vs $3.50 guard — breached by $0.441674.** No run 403'd (spend stayed under the ~$4 key balance; limit resets 2026-12-01T00:00:00Z).
- Why the projection missed: the E probe + probe-5 recomputation gave slice-linear $3.0226 avg / $3.3620 max → worst all-in $3.4790 (GO, barely, $0.021 headroom). Real full-chapter data then pushed every re-projection over $3.50 (worst all-in $3.76–3.90 after batch 1). Full-chapter cost per slice ran ~35% hotter than the 2-page probes ($0.003405/slice actual vs $0.00253/slice probed) — the 2-page probes covered only 7 dense story slices and missed the per-chapter scan/review/glossary overhead. The brief's STOP rule fired on projection after batch 1 and on every re-projection after; the matrix CONTINUED on the user's explicit 22:38 order, recorded in STAGE3.md with the deviation noted.
- Cost-accounting shape (pre-existing, affects attribution strength): job total exceeds the per-call record sum by $0.26–0.28 per config (~35% of cost — A $0.283361, B $0.260373, C $0.271687, D $0.258985, E $0.264253), because reservation-settled paths record cost without a usage record. The unmetered remainder is LARGER than the cost deltas vs A, so cost attribution is inherently weak. All costs in this report use the job total (billed).
- Grading spend: $0 (free judges only). Total benchmark spend: $3.941674.

## 6. Data provenance

- Series: **Nano Machine, ch336 + ch337 + ch338 ("Epilogue")** — 3 consecutive raw Murim chapters, 61 raw pages, 229 slices (manifest basis) / 217 (current-slicer basis), all local in `data/` (~76 MB). Chosen over Surviving (not Murim; ch2/ch3 unobtainable — asurascans.com 403s VM traffic) and Lookism (modern, 2 chapters). ch336: 16pp/59 slices (downloaded from AsuraScans CDN, 16/16 HTTP 200); ch337: 25pp/93/89, old translation FULL (139 regions); ch338: 20pp/77/69, old translation PARTIAL (59/260).
- series_memory seed: 70 entries (17 names / 4 terms / 21 address / 28 characters) built from the ch337 glossary — one-chapter seed, not multi-chapter accumulated.
- Hard images: 30 copied (33.7 MB), edge coverage **7/9** — #2 pronoun-change ZERO coverage, #9 modern/ancient switch partial only (both OPEN); #3 covered with caveat; #7 uses fixed 2400px y-bands (runner to confirm). Runner must verify the 3 chapter URLs (VM can't) and recount slices under benchmark-branch code.
- Raw images preferred (never translated, never cleaned). Full detail in STAGE1.md.

## 7. P1 list + fix status

From Stage 0 enumeration (P1-1…P1-17) + Stages 2.5/2.6 cost P1s. Full detail in STAGE0.md.

| P1 | Status |
|---|---|
| P1-1 `max_tokens=1000000` on vision path (`clean_review.py`) | FIXED (Stage 0, `9d0b343d2`) |
| P1-2 Duplicate-name render (PR #90 slice test, p1 MAJOR) | OPEN at box level; MITIGATED at translate time. No duplicate-name render observed in the matrix eye-check. |
| P1-3 Twice-drawn SFX translated twice | FIXED (Stage 0) |
| P1-4 Retry matching an already-committed line is doubled, not blanked | OPEN — test conflict with `test_disjoint_repeated_dialogue_is_not_duplicate`; user decision pending. Not a matrix blocker (translate-time dedup edge). |
| P1-5 Deepseek reasoning-effort vision test | ENVIRONMENTAL (VM DNS → CGNAT → SSRF guard); passes on runner. |
| P1-6 Brief's "3 known PR #89 failures" | DID NOT REPRODUCE as described. |
| P1-7 Dead `_shrink_b64_image` | ABSENT on this branch. |
| P1-8 `apply_review_fixes(skip_covered=True)` box-swallowing | FIXED (Stage 0) |
| P1-9 Scan-stage skips (4 tests) | FIXED — stale test expectations (Stage 0) |
| P1-10 `_add_unboxed` line-outside-box test | FIXED (Stage 0) |
| P1-11 Repaint-verify test | FIXED (Stage 0) |
| P1-12 Logos test | OPEN — design conflict (preserve-region exclusion vs logo-freeing path, commit 56d610a15). |
| P1-13 Balloon-group partial loss | FIXED (Stage 0) |
| P1-14 Decider art-screen eligibility | FIXED (Stage 0) |
| P1-15 Kiuyha detector deferral (5 tests) | FIXED (Stage 0) |
| P1-16 `api_proxy` 7 failures | ENVIRONMENTAL (VM DNS → CGNAT → SSRF guard), not code bugs. |
| P1-17 `test_agent.py` sandbox test | FLAKY on this VM, not a code bug. |
| OPEN-COST (Stage 2.5) — MiniRouter cost + per-call usage structurally unrecorded (`tracks_cost=False`, no price source) | FIXED (`feb9bb6a9`/`c68b65b89`): `tracks_cost=True` for minirouter, `usage_calls` + normalizer + `_record_usage_call()`, settle-keeps-known-total, `MANGA_MODEL_PRICES_JSON` fallback. |
| Budget poison (Stage 2.6) — unknown cost poisoned `cost_usd` to None, gate read None as "exhausted" (probe-3: 0 translated, "Hết ngân sách") | FIXED (`1413a47b8`): `_add_cost` skips None; `_reserve_budget` returns cap on unknown total. **Posture change: unknown cost no longer blocks translation anywhere** — the run proceeds and the meter under-counts by the unknown amount; per-call records still show `cost_usd: null` for the affected call(s). Scan/retry/polish fail-closed tests updated to the new posture (`e51fee00d`). Verified by probe-5 (run 46275311689): same `finish_reason=length` truncation recurred, run still translated 11. |

Final test state on the branch: affected files 119 passed / 3 failed (all pre-existing: P1-12, P1-5, P1-4); full `tests/` suite 12 failed / 1344 passed / 8 skipped (run 2; the 2 extra are the retry + polish cost tests, fixed afterwards in `e51fee00d`); `app/agent/tests/` 173 passed / 0 failed (verified by the coordinator — the Stage 2.6 full-suite run covered `tests/` only). Expected failure set: the 10 known ones (P1-12 ×1, P1-16 ×7, P1-5 ×1, P1-4 ×1) + 0–2 flaky render_identity.

## 8. What the numbers say about the features

- **New prompt (B):** trades voice/pronoun for naturalness at +$0.048. Not a win on its own; its value is only as the base for E.
- **Retrieval (C):** no measurable effect in this matrix — untestable here because series carry never ran. Any C−B delta is noise. A retrieval verdict needs a run with carry actually exercised.
- **Adaptive budget (D):** no measurable effect; its cost delta contradicts its token evidence. Unattributed, likely noise.
- **Stable prefix (E):** the only feature with a both-judges quality signal (naturalness + voice up vs D) and the cheapest new-prompt config, but the mechanism (cache/prefix reuse) is unproven — cache tokens are null everywhere and ch338 contradicts the token pattern.
- **Baseline (A):** still the best on recall (0.876), voice (0.790), pronoun (0.732), deterministic glossary (1.000, tied), retry rate (25.2%, lowest), latency (16.1s/33.1s), and second-cheapest ($0.738843). Its weaknesses: worst naturalness (0.690), most untraceable translations (17 empty-source), most modern-pronoun lines are NOT its problem (12, fewest besides D) — its naturalness deficit is phrasing, not pronoun register.

## 9. OPEN items / obstacles

- **OPEN-COST-GUARD:** all-in $3.941674 vs $3.50 guard (+$0.441674). Probe-based projections underestimate full-chapter cost by ~35% per slice. Any future matrix needs a full-chapter (not 2-page) probe for its estimate, or a larger guard.
- **OPEN-RETRIEVAL-UNATTRIBUTED / OPEN-SERIES-CARRY:** series carry deferred on all 15 matrix runs + 6/6 probes (3–18 editorial + 0–8 layout blockers; `series_after` = seed every time). Retrieval's effect is unmeasured. Needs a run with carry actually exercised.
- **OPEN-SEED-FETCH:** `seed_artifact` download fails twice (runs 46282914860, 46284769452): `Artifact not found for name: benchmark-A-ch336` — download-artifact v4 defaults run-id to the current run (no github-token/run-id, `contents: read` only). All 10 remaining runs used the bundled seed (scientifically neutral here since carry defers everywhere). Workflow fix needs github-token + run-id + `actions: read` + a run-id input. $0 spent on the two failed runs.
- **OPEN-COST-UNMETERED:** $0.26–0.28/config (~35% of cost) has no per-call record — exceeds the cost deltas vs A, so cost attribution is inherently weak.
- **OPEN-CACHE:** cache_hit_rate null on all 15 runs + 6 probes (MiniRouter usage carries no cache tokens). Prefix/cache claims are unverifiable from this data.
- **OPEN-PER-CALL-SPLIT:** job total > per-call sum on every run (pre-existing shape); retry/discover split is now diagnosed (stages recorded) but the unmetered remainder is not.
- **OPEN-C-COUNT:** `translated` vs `regions_translated` disagree on 8/15 runs by ±1–2.
- **OPEN-UNREADABLE-IDS:** per-region unreadable IDs not in any artifact; D/E-ch338 losses identified only as cross-config-diff candidates (mostly epilogue/credits art text, slices 47/54/57, plus 2 story losses — slice-58's is a boundary artifact, text visibly translated in renders).
- **OPEN-CH337-SLICES-25-26-28-33:** zero regions in all configs; leftover-text hunt fails with `finish_reason=length`. Eye-check: slices 25/28/33 are action-only (no story text to lose) — wasted calls, not visible recall loss.
- **OPEN-RENDER-SLICE-MAP:** rendered `page_NNN.png` ≠ translate slice N after the empty slices (proven: page_026 shows slice-27 regions). Eye-check labels are rendered-page numbers; exact mapping unverified.
- **OPEN-RAW-GLYPH:** ch338 p047 small glyph raw ground truth unverified (A clean / B,E "2" / D "200" / C "00" + erased art).
- **OPEN-S54-FRAGMENTS:** vertical English edge leftovers identical in all 5 configs — shared clean-stage gap.
- **OPEN-D-CH337-PRONOUN:** D1's D-ch337 pronoun cell 0.19 not corroborated by Jev (0.41); n=3 cells, single-cell outliers dominate — D's pronoun deficit is suggestive, not proven.
- **OPEN-JUDGE-GLOSSARY-GAP / OPEN-JUDGE-AGREEMENT:** judge glossary vs deterministic check differ ~0.20 (Jev); per-pair semantic Pearson r = 0.30; cell gaps to 0.37. Judge scores are not ground truth.
- **OPEN-EMPTY-SOURCE:** A 17 vs D 3 untraceable translations (B 12, C 4, E 5) — legacy prompt records source less often.
- **OPEN-S57-DUPLICATES:** duplicate region entries 8–12 per config (incl. ch338 s57 `[Lv.*]` labels); render impact unverified at label size. A renders "[LV.2 ART1]" once as garbled "[Cấp2 Kỹ1]".
- **OPEN-ADAPTIVE-BUDGET / OPEN-STABLE-PREFIX:** both features' effects unattributed or weakly attributed (see §4).
- **OPEN-REVIEW-LENGTH:** the probe-3 `finish_reason=length` truncation class recurs in probe-5 and E-probe `qc_errors`; carried unchecked on matrix artifacts.
- **OPEN-P1-2 / OPEN-P1-4 / OPEN-P1-12:** still open from Stage 0 (see §7); P1-4 needs the user's call.
- **OPEN-HARD-SET:** the 30 hard images were NOT run (stretch, budget-gated; no headroom after the matrix). Edge cases #2 (pronoun change, zero coverage) and #9 (modern/ancient switch, partial) remain untested.
- **OPEN-EDGE-#2:** pronoun-change mid-chapter example needs a user-supplied chapter/page (no coverage in the dataset).
- **OPEN-TOKENROUTER-SECRET:** no `TOKENROUTER_API_KEY` repo secret exists — a free-lane fallback on runners needs the user to add one.

## 10. Files

- This report: `~/workspace/manga-benchmark/REPORT.md` (also `benchmark/REPORT.md` on the branch).
- Stage notes: `STAGE0.md` (P1s + toggles), `STAGE1.md` (data), `STAGE2.md` (harness), `STAGE2_5.md` (cost recording), `STAGE2_6.md` (cost-gate hardening), `STAGE3.md` (estimate + matrix), `STAGE4.md` (grading + attribution).
- Data + artifacts: `data/` (Nano Machine ch336–338 raw + hard images), `runs/<config>-ch<chapter>/` (15 run artifacts), `probe-*-ch336/` (6 probes), `grading/` (sample.json, d1_scores.jsonl, jev_scores.jsonl, grading scripts).
- Branch: `benchmark/manga-real-ab` (matrix head `e51fee00d`, grading `86ca16682`). Main: workflow-only `e3f60b652` + `d7c3c4b39`.
