# preserved-20261229 — audit/evidence 2026-12-28..29

Committed 2026-12-29 (Asia/Saigon) on user instruction to preserve what can go to the audit-evidence branch.
Source: local workspace job dirs `~/workspace/*20261228*` + `*20261229*`. Selection: REPORT/findings/metrics/logs/contact sheets/shots;
bulk renders (`rendered/`,`renders/`,`eye/`), worktrees (`wt/`), videos, model weights/archives excluded;
images >250KB downscaled to max width 1400px JPEG q80 (originals remain in local workspace).
Slash-chip preview (night4b-wt dirty, not user-approved) intentionally NOT included.
Base branch tip before this commit: audit-evidence 079cfea5b0b8e629be745ea2a3daa4c8aa1be740 (preserved up to 2026-12-27).
Total: 464 files, 55.32 MB.

| job | files | MB | report headline / verdict |
|---|---|---|---|
| anchor-cap-delete-20261228 | 22 | 3.96 | Xóa cơ chế lệch anchor + chữ nhỏ hơn box Kiuyha — 2026-12-28 |
| anchor-gate100-20261228 | 15 | 4.63 | Gate >100 lần render thật — anchor/size sau 30c66fb8e — 2026-12-28 |
| ant-text-delete-20261228 | 13 | 1.40 | Xóa cơ chế chữ con kiến + mất thoại — 2026-12-28 |
| chapter-translation-trace-20261228 | 14 | 0.72 | Trace toàn bộ lỗi chạy dịch chapter — feat-project a23068428 |
| decision2-after-fix-20261229 | 11 | 0.82 | Decision 2 sau fix 7c1fadac2 — chấm ảnh render thật, 6 câu đơn giản |
| decision2-manga-audit-20261228 | 52 | 12.45 | Decision 2 manga audit + đối chiếu code — 2026-12-28 |
| disk-cleanup-20261229 | 1 | 0.00 | Disk cleanup 2026-12-29 |
| disk-cleanup-20261229-evening | 1 | 0.00 | Disk cleanup 2026-12-29 tối |
| ds1214-persistent-codebase-audit-20261229 | 24 | 3.66 | DS1214 persistent — audit full codebase manga-translator — 2026-12-29 |
| ds1214-render-trace-20261228 | 15 | 0.83 | DS1214 render outlier trace + fix — 2026-12-28 |
| fix-bugs-two-files-20261229 | 1 | 0.00 | Fix bug 2 file — 2026-12-29 |
| harness-check-20261228-evening | 5 | 0.15 | Harness check — 2026-12-28 evening |
| harness-fix-all-20261228 | 2 | 0.01 | Harness fix-all + i18n/UI + unslop — 2026-12-28 |
| mieruko-ch2p9-lama-trace-20261228 | 10 | 0.36 | LaMa trace manga + webtoon — 2026-12-28 |
| moji-ctd-train-20261229 | 26 | 1.14 | Moji RF-DETR light fine-tune leg — dispatch report (2026-12-29) |
| moji-kiuyha-distill-20261228 | 17 | 1.35 | Moji RF-DETR → Kiuyha distillation — implement + dispatch (2026-12-28) |
| p9-render-gate-20261228 | 15 | 2.30 | Gate toàn ảnh + đầu vào + Pass 1 không nén — 2026-12-28 |
| persistent-mode-20261228 | 27 | 0.61 | Persistent mode (`/persistent`) — implement + test report (2026-12-28) |
| qwen4-harness-longrun-20261228 | 4 | 0.08 | Qwen4 FPT harness long-run — REPORT (khôi phục 2026-12-29) |
| qwen4-harness-video-20261228 | 2 | 0.15 | Video Qwen4 FPT chat thật với harness — 2026-12-28 |
| qwen4-read-showcase-20261229 | 7 | 0.45 | DS1214 free TokenRouter — read showcase + /persistent test dài — 2026-12-29 |
| render-pipeline-trace-20261228 | 5 | 0.26 | code-trace.md; webtoon-measure.md; manga-measure.md |
| slash-chip-full-20261228 | 9 | 0.41 | Slash chip ôm đầy đủ + video gửi/chạy thật toàn bộ lệnh — 2026-12-28 (CHƯA COMMIT, chờ user duyệt) |
| slash-hint-shots-20261228 | 14 | 0.59 | Hint lệnh `/` Chaos EN/VI — 2026-12-28 |
| translator-project-lama-20261228 | 117 | 14.25 | part1-translator/REPORT.md; part1-translator/store/sessions/b4edbd9d1ee84589.md/segment-0001.md; part1-translator/store/sessions/b4edbd9d1ee |
| ui-shots-20261228 | 14 | 0.67 | Ảnh giao diện app thật — 2026-12-28 |
| unslop-ui-gate-20261228 | 8 | 0.38 | Unslop UI gate — 2026-12-28 |
| worst12-fix-20261229 | 13 | 3.69 | Worst-12 Decision2 — trace tận gốc + fix (2026-12-29) |

## Excluded (summary)

- slash-chip-preview-20261228 + night4b-wt dirty slash preview: not user-approved, excluded entirely.
- Bulk dirs: anchor-gate100 rendered/ (~500 pages) + eye/, decision2-after-fix renders/ (160 pages, 52.8MB), persistent-mode wt/, translator-project-lama wt/ (incl. ctd_seg.onnx 18.8MB, ft2_step4000.pt 14.4MB, p0pack.zip 14.8MB).
- Videos: ds1214 stream-timelapse.mp4, qwen4-harness-full.mp4 (4.0MB), ds1214-read-persistent.mp4 (3.0MB), slash-chip-full.mp4 (1.4MB).
- Non-evidence scripts/state (live-home agent runtime, browsers/, .tmp) and oversize raw json rows >2MB where present.
- Originals are NOT deleted; they remain in the local workspace.
