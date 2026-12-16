# Dọn đĩa + lưu trữ bằng chứng — tối 2026-12-16

Lệnh user 19:29 +07: "Giờ dọn disk máy đi mấy cái quan trọng commit lên nhánh audit evidence".

## Headline

| Chỉ số | Trước | Sau |
|---|---|---|
| File-count home (`find ~ -xdev -type f`) | 394,508 | **369,179** (−25,329) |
| Đĩa nhà | 102G/150G (48G trống) | 100G/150G (50G trống) |
| Workspace | 112G | 109G |
| Nhánh audit-evidence | `a3a095a42` | **`6c4ba7b46`** (+97 file bằng chứng) |

## Việc 1 — Lưu trữ lên nhánh `audit-evidence`

Nhánh đã tồn tại từ trước (44,225 file / 9.9GB: audit-results, data-train, sft-data, ch338-asura, paddle-only-clean). Tôi commit thêm thư mục `audit-evidence-20261216/` lên đỉnh nhánh bằng plumbing (không checkout 44k file), nội dung cũ nguyên vẹn (tổng 44,322 file sau commit). Verify: `git ls-remote` khớp `6c4ba7b46`; đọc lại INDEX.md + invariant-gates RESULTS.md từ remote thành công.

97 file đã lưu (chỉ text/số liệu, tổng ~4.1MB, đã quét secret — sạch):
- safety-net-design: REPORT hợp nhất + census + existing-net + raw-trio CSV/JSON + judge script
- invariant-gates: REPORT, RESULTS, REGISTRY, RESCUE-ABLATION, registry.json (1,519 ca), registry_result.json, build/run registry scripts
- bubble-border-fix: REPORT + 4 scan chapter + ADDENDUM/BRIEF 1214 + gate JSONs
- chapter-overnight: REPORT + ledger; chapter-random: REPORT
- disk-cleanup sáng: REPORT + batch logs
- d6-factory: FACTORY/CTD/KIUYHA reports (verdict cuối chưa có — D6 đang chạy)
- p0-eval-lock: REPORT, EVAL-SPEC, cases.json khóa, full-run report+analysis, scripts
- harness-research: REPORT + round2/3/4 + TONG-KET + patterns + rig-hooks + round4 summary/mine
- embedding-probe, engram-transfer, dm10ng-gate, kiuyha-embedding: REPORTs + gate CSVs
- worktree-diffs: patch `git diff HEAD` của gate-fix3-wt (71 dòng), main-test-wt (156), main-latest-wt (1,932), pr90-restore-wt (44), gate-pytest-wt (84) + GATE-FIX-REPORT.md; rig D6 untracked từ fix-main-gates-wt (d6-factory.yml + factory/audit/export scripts; fonts + plates.tar.gz là binary — giữ local, ghi trong INDEX)

Kiểm kê worktree (12 cái): mọi HEAD đều có trên remote. Không worktree nào đủ điều kiện remove tối nay (lý do ở OPEN). clean-wt chỉ dirty 2 typechange ONNX (không phải code). manga-main dirty 609 (data, không đụng). lama-d6-wt + fix-main-gates-wt: D6 đang chạy.

## Việc 2 — Dọn đĩa (chi tiết: LOG.md cùng thư mục)

- **Đợt B (lớn nhất):** r7 data-run 20,015 file → `data-run-48544258071.zip` 1.1G (verify entries == số file đĩa, testzip OK) rồi xoá bản extracted. Artifact GH hết hạn 2026-12-17 — zip giờ là bản bền duy nhất.
- **Đợt C:** scrapling-test/venv 3,041 (tái tạo bằng pip, leg đã đóng); safety-net raw-trio scratch+smokes 1,563 (số đã lên nhánh, zip 892MB + full/ giữ); bubble-border scratch 146; agents đã xong 111 thư mục/392 file (>3h); log cũ 3 file; ~/.cache/pip 202.
- **Đợt D:** /tmp pytest-0 cũ 4,374 (pytest-1 đang chạy — giữ); stage copy 97 (đã có trên nhánh).
- **Đợt A:** __pycache__/.pyc 200 file (loại trừ d6-factory, main-fresh-wt đang có pytest chạy, các venv).

Không đụng: kept-items (kiuyha-data-test 19,501 + restore-base 19,315 + base-v1.zip, manga-main/data, bubble-harvest, nano-vi, .git stores), d6-factory-20261215 (54,951 file, D6 đang chạy), main-fresh-wt, manga-main/.venv, dữ liệu chapter/bản dịch, madara-bulk mines.

## OPEN / obstacles (chờ user quyết)

1. **madara-bulk mines 17,093 file** — vẫn chờ xác nhận mines đã tiêu thụ hết vào dataset chưa (OPEN từ sáng, chưa có trả lời).
2. **Worktree dirty cần quyết commit/bỏ:** gate-fix3-wt (mask_builder.py), main-test-wt (6 file), main-latest-wt (19 file UI/downloader), pr90-restore-wt (2 file + 9,791 file dữ liệu chapter), gate-pytest-wt (branch en-vi-pilot-bk). Patch của tất cả đã lưu lên nhánh audit-evidence tối nay nên không mất code dù worktree bị xoá sau này. merge-wt6 sạch nhưng data/ 839M độc nhất → giữ. kiuyha-label-eval-fix-wt sạch+đã push nhưng chứa data chapter → giữ.
3. **d6-factory-20261215 là cây lớn nhất (54,951 file)** — sau verdict D6 có thể nén zip dataset extracted như r7 để giảm thêm ~20-30k file.
4. **~/.local/lib/node_modules 7,056 file** — giữ theo OPEN sáng (tool cài đặt).
5. **main-fresh-wt __pycache__ + .venv pycache** — không quét tối nay vì pytest full-suite đang chạy trong main-fresh-wt; quét sau khi run xong lấy thêm ~2k file.
6. **/tmp/log62.txt** sửa lúc 19:36 +07 (đang có tiến trình ghi) — không đụng.
7. Push nhánh audit-evidence kích hoạt Release gate (check run) — theo brief là chấp nhận được; không dispatch workflow nào khác.
