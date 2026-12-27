# preserved-20261227 — reports 20261224-27 + worktree dirty quan trọng

Đóng gói 2026-12-27 19:33 +07 theo lệnh user dọn disk + commit nhánh audit-evidence (nhánh có sẵn, không tạo mới, không đè main).

- Remote audit-evidence verify live trước đóng gói: 5194c9cf39335d69c7450650ea23ee590d4dafb5
- Remote main: 25cd5b8eab483cae2e8eeb683d6a4782eb6046ce
- Zip: preserved-20261227-reports-worktree.zip, 5.7MB, md5 a0aaf8bfb97f5ffada0892de652f0079, sha256 806aaab0c405fa59906c243213bccde09cb04e869a7ec05052fee644e5c3d8e2
- reports-20261224-27/: 768 file docs/code/script/manifest nhỏ từ 49 thư mục 20261224-27 (23.3MB chưa nén), đã loại secret-pattern/badname (secrets.json, state.json), bulk label txt, qwen-audit repo/pylibs copy, manifest json >2MB, ảnh/video/zip/onnx/log/session.
- worktree-dirty/: 75 file (2.0MB) code/test/workflow/report chưa commit từ 40 worktree inventoried (21 sạch, 19 dirty): manga-main 11 test, address-audit, main-fresh 7 app + DIRECTION/REPORT, fix-main-gates d6-factory, speed-adopt fragcache/interlinear/lstsq/harvest-rs (1 bản wt-rust), repo-deep fix/repro, lama eval_gate/train/nextleg-gate, chapter-test review-1214 scripts, chaos AUDIT.md.
- KHÔNG gồm: deletion hàng loạt render-overflow-wt (917 D trên audit/20261226-important — tuyệt đối không commit), models/*.onnx deletion/typechange symlink, ảnh evidence ~537MB chapter-test, plates.tar.gz/font/npz binary, log/lock/dump/tmp scratch, secret/session/cache.
- Manifest chi tiết + sha256 từng file: staging-manifest.json, worktree-manifest.json trong zip.
