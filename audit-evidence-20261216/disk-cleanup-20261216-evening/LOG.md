# Disk cleanup evening 2026-12-16 — log

Baseline (find ~ -xdev -type f): 394,508 files; disk 102G/150G; workspace 112G.

- Batch A: __pycache__/.pyc sweep (excl d6-factory, main-fresh-wt [pytest running], venvs): 200 .pyc files removed; .pytest_cache removed: ./main-fresh-wt/.pytest_cache
- Batch C: bubble-border scratch 146 files; scrapling-test/venv 3041 files (regenerable, leg closed); safety-net raw-trio scratch+smokes 1563 files (REPORT+CSVs archived to branch, zip+full/ kept); agents finished dirs 111 dirs/392 files (>3h old); old logs tb-audit.log + merge-wt6/logs/app.log + manga-main/logs/app.log (2.8MB, Dec 13); ~/.cache/pip 202 files
- Batch D: /tmp pytest-0 old session 4374 files (pytest-1 active kept); jarvis-tool-output >1h 1 files; manga-global-seam tmp 0; evening stage copy 97 files (content on audit-evidence branch 6c4ba7b46)
- Batch B: kiuyha-single-char-round7/work/data-run-48544258071 extracted 20,015 files -> data-run-48544258071.zip (1.1G, verify: entries=20,015==disk, testzip OK) then extracted removed. GH artifact expires 2026-12-17; zip is now the durable local copy.

Final: 369,179 files (find ~ -xdev); disk 100G/150G used, 50G free; workspace 109G. Delta: -25,329 files, ~3G workspace bytes.
