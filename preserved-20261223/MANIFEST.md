# Preserved 2026-12-23 — MANIFEST

Bảo toàn theo lệnh user 2026-12-23 19:49 +07 (clean machine first, important files commit to audit branch),
trước stress test 6. Base audit-evidence 831f85fc1 (stress4), main 4ae9fbf0b.

## Cách khôi phục

- Zip bị split (`.part00`, ...): `cat <zip>.part* > <zip>` rồi `unzip <zip>`.
- Chapter zip → cây `data/raw|processed|output/<id>` + `raw-source/<slug>/` + `pdf/`; copy vào `data/` của worktree app (nguồn: night4b-wt).
- File `*.lock`, `secrets.json`, `work/config/`, decision `imgcache/` (crop regenerable), snapshots audit trung gian KHÔNG có trong zip.
- Kiểm md5 từng part theo bảng dưới trước khi dùng.

## Loại vì khớp secret-pattern (chỉ tên file, không đọc giá trị)

- `/home/hatch/workspace/chaos-newprompt-live2-20261223/reasoning-big.md`

| Zip | Nội dung | File gốc | File trên nhánh | Size (MB) | MD5 | unzip -t |
|---|---|---|---|---|---|---|
| stress-test-5__20ed4cb6.zip | Blossoming Blade ep.4 (stress 5) {"raw": 460, "processed": 462, "output": 227, "raw_source": 230, "pdf": 1, "export": 6, "log_zip": 1} | 1387 | stress-test-5__20ed4cb6.zip.part00 | 24.0 | `d8ddd3fa8d190eee116c3d0e54e288e0` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part01 | 24.0 | `bc7c07000490a349b211b0c26f61c86c` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part02 | 24.0 | `283d5b5ba85b20913a3c20e18a907a54` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part03 | 24.0 | `77a6f99fd9c01487e04f239896ea6b74` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part04 | 24.0 | `f0c96a4b9e6750eea98f142c6ef1bd92` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part05 | 24.0 | `50b67f817416a2fb983d0b42c8458ffc` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part06 | 24.0 | `091ad676069526beb214287e520ab42a` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part07 | 24.0 | `03b5d7858574ddd3296df7c36952c951` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part08 | 24.0 | `130eb627178de933347ae3eb61f32eb0` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part09 | 24.0 | `e6ef77edc334aa8b734412dc594b86ef` | OK |
|  |  |  | stress-test-5__20ed4cb6.zip.part10 | 3.4 | `77f1bcf8901d71238d4f1a3e33fb3300` | OK |
| stress-test-5__ca68cdfe.zip | Witch Hat Atelier ch.4 (stress 5) {"raw": 72, "processed": 97, "output": 37, "raw_source": 36, "pdf": 1, "translation_cache": 724, "evidence_png": 1, "s2_manifest": 1} | 969 | stress-test-5__ca68cdfe.zip.part00 | 24.0 | `6aeaa742b350722ae9120db5709ce835` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part01 | 24.0 | `888bf04582b5e4fccff4475abfa3ac7e` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part02 | 24.0 | `5784d17903a8eda22b80a37575569299` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part03 | 24.0 | `1eb3691e62bffc0c2d5a56d954db5191` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part04 | 24.0 | `d47670b4b55e840b015a675fc658353e` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part05 | 24.0 | `74deacddc673aecf72ab62594757bb7a` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part06 | 24.0 | `073721825c964a29a1674682d34229b4` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part07 | 24.0 | `01d72bef9c63f287f46fea88262782de` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part08 | 24.0 | `b79f1c87ab2cad54e99525b970af15f3` | OK |
|  |  |  | stress-test-5__ca68cdfe.zip.part09 | 11.4 | `78446e60027bb7a3412042ba124032fe` | OK |
| stress5-raw-source-ch5-ch6.zip | BB ep.5-6 + WHA ch.5-6 raw source (downloaded 2026-12-22, unrun) {"blossoming-blade-ch5": 160, "blossoming-blade-ch6": 159, "witch-hat-atelier-ch5": 35, "witch-hat-atelier-ch6": 37} | 391 | stress5-raw-source-ch5-ch6.zip.part00 | 24.0 | `4a7ae1cbcd48124a0f5da1d428885a2f` | OK |
|  |  |  | stress5-raw-source-ch5-ch6.zip.part01 | 17.6 | `8aa589c224e885b4e89fd66d4b4bd1f4` | OK |
| stress5-report-decision-measure-logs.zip | stress5 REPORT+selection+decision(no imgcache)+measure+logs+work(no config/secrets) {"REPORT.md": 1, "selection.md": 1, "decision": 18, "measure": 3, "logs": 13, "work": 20} | 56 | stress5-report-decision-measure-logs.zip | 1.1 | `afcc250b648e78743c2e9f4c04fef446` | OK |
| reports-20261220-23.zip | reports *.md depth<=1 in ~/workspace/*2026122* (63 dirs) {"address-audit-integrate-20261220": 3, "astryx-ui-20261221": 1, "astryx-ui-study-20261220": 1, "bivia-benchmark-20261220": 1, "cache-review-fix-20261221": 11, "chaos-anti-injection-20261223": 5, "chaos-crude-prompt-20261223": 1, "chaos-fix-20261223": 9, "chaos-newprompt-live-20261223": 4, "chaos-newprompt-live2-20261223": 6, "chaos-prompt-cleanup-20261223": 3, "chaos-review-20261223": 2, "chaos-scold-nudges-20261223": 7, "decision2-apps-test-20261220": 2, "deslop-fix-20261221": 2, "deslop-scan-20261220": 3, "dm5s2-removal-20261222": 1, "gate-13f-cleanup-20261220": 2, "gate-review-fix-20261220": 1, "genre-menus-20261221": 1, "harness-dissect-20261223": 3, "harvest-font-dig-20261222": 5, "harvest-glyph-fix-20261220": 6, "harvest-review-fix-20261220": 1, "hybrid-model-hunt-20261222": 11, "inspect-redesign-20261221": 1, "it2-retirement-20261222": 1, "lama-ov-fix-20261220": 2, "lane-hotswap-test-20261220": 12, "main-review-20261222": 6, "manga-reading-prompt-20261220": 5, "menu-prompt-prototype-20261221": 3, "model-dig-20261221": 11, "model-optimize-20261223": 3, "model-optimize-impl-20261223": 3, "mojibake-fix-20261223": 1, "project-lang-menu-20261223": 3, "prompt-sprawl-audit-20261222": 8, "quant-sweep-20261220": 7, "recap-ep3-20261222": 7, "render-checkpoint-20261221": 2, "render-overflow-fix-20261223": 3, "render-total-fix-20261220": 2, "repo-deep-audit-20261221": 68, "review-fix-20261221": 10, "review-fixes-20261223": 10, "review2-20261221": 6, "rust-anything-test-20261220": 11, "rust-lama-io-20261221": 7, "sandbox-network-refuse-20261222": 1, "shape-a-20261221": 3, "shard-graft-20261222": 1, "shard-path-20261222": 2, "speed-adopt-20261221": 15, "speed-scan-20261221": 3, "stress-test-5-20261222": 4, "stress-test-6-20261223": 2, "tiktok-astra-path-20261222": 3, "tiktok-new-series-20261222": 1, "tiktok-optimize-20261222": 3, "tool-usage-measure-20261221": 1, "vm-clean-timing-20261221": 3, "win-bf16-20261221": 1} | 327 | reports-20261220-23.zip | 1.4 | `d63ca9c1f155b249ae6611bd2dd2d6bc` | OK |
| worktree-diffs-20261223.zip | dirty worktree diffs (git diff HEAD) + untracked, 14/38 worktrees {"manga-main": 11, "address-audit-integrate-20261220__wt": 2, "chapter-test-newcode-20261217__wt": 15, "clean-wt": 0, "fix-main-gates-wt": 9, "harvest-glyph-fix-20261220__wt": 0, "main-fresh-wt": 8, "repo-deep-audit-20261221__fix": 0, "repo-deep-audit-20261221__wt": 6, "sizing-frame-anchor-20261218__wt": 0, "speed-adopt-20261221__verify-wt": 10, "speed-adopt-20261221__wt-fragcache": 1, "speed-adopt-20261221__wt-interlinear": 0, "speed-adopt-20261221__wt-lstsq": 0, "speed-adopt-20261221__wt-rust": 0} | 90 | worktree-diffs-20261223.zip | 10.3 | `d1f90d8fe0cc0528c0d04303b0ff991b` | OK |
