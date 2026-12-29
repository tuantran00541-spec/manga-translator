# Qwen4 FPT harness long-run — REPORT (khôi phục 2026-12-29)

Bản gốc ở `/tmp/qwen4-longrun/REPORT.md` mất do VM reset + quota workspace Errno 122 lúc copy. File này khôi phục từ số aggregate đã báo user 2026-12-29 01:56 +07 và `checkpoints.jsonl` cùng thư mục. Metrics per-request phase 1–3 mất, không khôi phục được.

- Model: Qwen4-35B-A3B qua FPT, full access, app `feat-project 55a47caa` export cô lập.
- Thời gian: 23:17 +07 28/12 → 01:55 +07 29/12, active 7.320s = 122 phút, wall ~2h38, VM reset ×3, /tmp ENOSPC ×2, resume từ checkpoint.
- Request: 1.017. Prompt 132.434.012, completion 1.024.907, cached 125.037.312, cache-hit aggregate 94,4%.
- Context peak 421.460, không overflow. Compact 174.928 → 49.102 (−72%), recall sau compact đúng 4/4.
- Latency phase 4 trung bình 6,86s/request, completion ~170 tok/s gồm prefill.
- RAM server 117–173MB, health API 2–6ms.
- Tool mix ghi được: read ~489, create ~286, write ~142, browser 23, goal_done ~23.
- Verdict: PASS có điều kiện môi trường. Điểm yếu harness: session restore sau restart, queue không persist, quota/dung lượng guard, workspace-write shell ghi ngoài workspace, projects.json hỏng reset, SSRF route guard fail-open.
- Fix nhỏ đã regression PASS trong run nhưng chưa push: `expand_command` expand `$1` trong chính `$ARGUMENTS`; `memory.py` atomic tmp+replace + lock. Cần áp lên tip `feat-project` hiện hành, test, commit/push đúng branch.
