# Audit DOWNLOAD/SLICER/SEAM + PROFILE CLEAN — 2027-01-02

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi cụm này: slicer/seam + profile clean. Repo `~/workspace/manga-main`, nhánh `feat-project`, HEAD `a14df763`. Không sửa code app, không commit/push, không chạy chapter dịch, không gọi API (hybrid inpaint ép tắt trong script đo). Luật: SFX/credit preserve nguyên, không tính preserve là lỗi.

**Cảnh báo số tuyệt đối khi đo lại hôm nay:** máy đang có nhiều audit chạy song song, wall đo lại phình ~3,7 lần so với thử nghiệm 26 lát trước (clean wall 342,9s so với 93,0s; segment 4,0 lần, inpaint 3,8 lần — phình đều mọi thành phần). Vì vậy báo cáo dùng **tỉ lệ thành phần** từ đo lại, neo vào **số thật của đêm 31 chapter** trong manifest/job (processing_metrics + stage elapsed) để quy ra phút/chapter. Chỗ nào là ước tính đều ghi rõ.

## Kết luận trước

1. **Seam không phải chỗ ngốn thời gian lớn, nhưng có một khâu đắt bất thường: seam repaint ở review stage.** Chỉ 29/1.570 cut (1,8%) là unsafe, tạo 67 seam mirror trên 31 chapter. Nhưng review stage của 14 chapter có mirror tốn 5,7–61,2s/chapter so với 0,3–0,6s khi không có mirror: tổng phần vượt **407,6s/31 chapter** (đo thật từ job stages), tức ~29s/chapter bị ảnh hưởng, ~6,5s/mirror. Nguyên nhân: `_apply_pending_seam_repaints` chạy `pipeline_fix` **tuần tự từng lát** (apply_review_fixes: đọc ảnh, dựng manual mask, re-inpaint, verify lại, ghi manifest) thay vì song song/batch. Đây là tiết kiệm dễ nhất của cụm seam: song song hoá theo lát hoặc gộp vào clean stage ước giảm ~0,35–0,45 phút/chapter bị ảnh hưởng, ~0,2 phút/chapter tính trung bình 31 chapter (ước tính).
2. **Slicer đắt hơn tưởng tượng và nằm ngoài stage time đã báo.** Đo lại 4 chapter (Monster ch14, Pick ch1/ch22/ch6): slice một chapter tốn **21–33s wall** (số phình do tranh CPU; tỉ lệ mới đáng tin: ghi PNG lát ~45%, content-row-mask ~22%, row-scores ~9%, đọc raw ~7%, text-forbidden guard 0–23%). Stage download trong job đêm ghi ~0s vì source đã tải/cắt sẵn từ trước — chi phí slicer không nằm trong 474,8 phút đã báo, nó bị đẩy sang khâu predownload. Text guard chỉ kích hoạt 2–5 lần/chapter, dời đúng **1 cut/chapter** ở 3 chapter Pick (91–1.401px) và không đổi số unsafe cut; nó mua được "cut không xuyên qua box chữ" cho đúng cut fallback đó, giá 0,8–7,5s/chapter đo phình (raw_boxes 3–15 lượt). Giữ guard nhưng gate hẹp hơn được (xem đề xuất).
3. **Clean stage thật: segment + inpaint chiếm 85% CPU-sum; phần "code phụ" chỉ ~8,5%.** Tổng processing_metrics 1.953 lát/31 chapter: total 13.438s CPU-sum (workers song song nên wall stage nhỏ hơn ~1,9 lần). Segment (CTD deferred) 5.275s (39%), auto-inpaint 6.224s (46%), read 796s (6%), write PNG 415s (3%), phần còn lại (verify+balloon+encode mask+glue) 728s (5,4%). Con số "~1,19s/lát code phụ không mua chất lượng" của thử nghiệm trước, quy ra đêm thật, chỉ là ~0,37s/lát CPU cho verify+balloon+glue cộng 0,21s ghi file — cắt sạch cũng chỉ ~0,2 phút/chapter wall. Muốn clean nhanh hơn phải đụng vào segment fallback và số lượt LaMa, không phải verify/balloon.
4. **Trong segment có hai fallback tốn mà gần như không mua gì trên tập đo:** enhanced+opponent letter mask tốn ~11% thời gian segment (timer) / ablation tắt chúng giảm 26% wall segment mà **mask/letters output giống hệt từng pixel** trên 81 piece của 26 lát. Rotated fallback tốn ~20% segment, tắt đi chỉ mất 1/81 piece safe và 0,4% mask px. Cộng thêm attach bubble mask trong segment (~13% segment) là việc **trùng** với bubble mask đã gắn ở detect stage — segment gắn lại vô điều kiện cho mọi box. Ba khâu này là ứng viên gate/cắt chính của clean, ước tiết kiệm cộng dồn 0,5–0,9 phút/chapter wall (ước tính, xem bảng đề xuất).
5. **Phần giữ nguyên, đừng cắt:** preserve exclusion/restore (~0,1% clean wall — rẻ nhất, mua chất lượng nhiều nhất), smart-fill/router (3.117 vùng smart-fill so với 745 vùng LaMa trong đêm; timer smart-fill ~2s so với LaMa model 228s trên 26 lát), rim guard trong build_cluster_mask (~0,7% wall), closed-flat-island (rẻ, tránh CTD và mask chặt hơn: tắt nó mask phình +5,7%), verify annulus (nửa thời gian verify nhưng verify chỉ 0,4% wall; annulus mua 12/35 residue regions trên 26 lát).
6. **Double-text/mất thoại ở seam còn lại: gần như không còn ca đo được.** Quét 31 chapter: 0 cặp translation trùng nhau ở hai lát kề nhau chồng tọa độ; 0 blocker thuộc seam_owner; residue gần unsafe seam chỉ 1 region; object gần unsafe seam không có translation 21 ca nhưng toàn bộ không có source text (nhiều khả năng là mảnh overlap/SFX, không kết luận mất thoại được). Cái giá seam đang trả là thời gian repaint + global render, không phải lỗi còn sót.

## 1. SLICER/SEAM từng khâu

Dữ liệu nền (đếm thật trên manifest 31 chapter: Monster ch14–18 + Pick ch1–26): 1.953 lát, 1.570 cut nội bộ, **29 unsafe cut (1,8%)**, overlap context tổng 44.544px chiều cao (~1% tổng chiều cao lát), 68 box `overlap_context_only`, 67 seam mirror (đều đã repaint xong), 20 object `overlap_dropped`, 4 box cắt ngang core boundary. Monster ch17–18 source lát vụn nên không có stitch group nào.

| Khâu | Tốn bao nhiêu | Mua được gì | Trùng việc? |
|---|---|---|---|
| Slicer safe-cut (content mask + row scores + find_safe_cut) | Đo lại 4 chapter: content-row-mask ~22% wall slicer, row-scores ~9%, find_safe_cut ~0,03% (92–123 lượt, 0,01s). Ghi PNG lát ~45%, đọc raw ~7% | 98,2% cut rơi vào gutter an toàn, không cần overlap/seam machinery phía sau. Đây là khâu mua gần hết sự yên ổn của seam | Content mask chạy Canny full-res + bản half-res + color deviation 3 lớp trên cùng ảnh; row scores tính riêng. Hai khâu cùng quét toàn bộ pixel strip |
| Text-forbidden rows (Kiuyha guard) | 2–5 lượt gọi/chapter, 3–15 lượt raw_boxes, 0,8–7,5s/chapter đo phình (0–23% wall slicer tùy chapter). Chỉ kích hoạt khi safe-cut thất bại (band rộng, 3 tile/lượt) hoặc cut gần nội dung (band hẹp 1 tile) | Ablation tắt guard trên 4 chapter: số lát/unsafe/overlap **không đổi**, nhưng 1 cut/chapter ở Pick bị dời 91–1.401px khi có guard — tức guard cứu đúng cut fallback khỏi xuyên box chữ. Monster ch14 guard không đổi cut nào | Guard chạy Kiuyha trên band mà detect stage sau đó quét lại toàn lát; derive_bubble_mask trong guard (4–18 lượt) cũng là việc detect làm lại |
| Shared-seam supplemental detect | Chạy lại đủ 31 chapter: 29 attempt (đúng số unsafe cut), wall tổng 58,4s đo phình (~1,9s/chapter trung bình, nhưng dồn vào 16 chapter có unsafe), trả 140 box cho 54 lát consumer, chỉ **2 box thật sự cắt ngang core** | Box ở vùng overlap được detect với context đầy đủ hai phía thay vì bị cắt cụt ở mép lát; là nguồn của 68 box overlap_context_only → 67 mirror. Không có nó, thoại ở 29 cut unsafe sẽ bị detect cụt/mất | 138/140 box supplemental không cắt ngang core — phần lớn trùng box detect thường và bị NMS gộp. Detect strip 1.536px chạy full detect_fast (coarse+page+braille+rotated) cho một dải hẹp |
| Seam mirrors (create) | Đo trên bản sao manifest 31 chapter: tổng 0,07s. Rẻ | 67 mirror giữ chỗ cho thoại overlap, tránh dịch/render hai lần | Không |
| Seam sync overlap/trim (drop_overlapping_letters + enforce invariant + sync mirrors + drop duplicated leading) | Tổng đo lại: 0,12 + 0,20 + 4,41 + 0,20 ≈ 4,9s/31 chapter (sync mirrors chiếm gần hết, một outlier Monster ch15 3,18s). Chạy ở trạng thái đã sync nên số drop = 0 | Trong đêm thật nó đã drop 20 object overlap và trim leading trùng; quét cuối: 0 cặp double-text kề lát còn lại | Bốn hàm cùng quét cặp object kề lát với tiêu chí chồng lấp khác nhau (share≥0,5, IoU>0, same-bubble, leading words) — chồng chéo về ý đồ nhưng mỗi hàm bắt một dạng; chi phí tuyệt đối nhỏ |
| Seam repaint (review) | **407,6s vượt trội/31 chapter đo thật từ stage** (review 421,6s tổng; chapter không mirror chỉ 0,3–0,6s). Tuần tự từng lát, mỗi lát một apply_review_fixes đầy đủ | Xóa mực nguồn trùng ở lát mirror khỏi clean image — không có nó sẽ double-text (chữ EN gốc + bản dịch owner). 67/67 mirror đã repaint xong, residue gần seam còn 1 | Repaint chạy lại verify_cleanup + ghi manifest + invalidate render cho từng lát; nếu gộp rect vào clean stage (manual mask có sẵn trong _write_page_cleanup) sẽ tránh một vòng đọc/ghi/verify riêng |
| Global-seam render | 15/31 chapter có group (chỉ khi có seam_owner hoặc object vượt core), nhưng group = **toàn bộ chapter** 35–74 lát render như một raster tile hoá. group_key một mình đo lại 41s/15 group (hash mọi box/object + digest file, cache lạnh). Tile cache trên đĩa hiện 1,3G. Chi phí render chính nằm trong render stage 161,8 phút, thuộc cụm render | Thoại vượt seam được render một lần ở tọa độ toàn cục, không bị cắt đôi/gấp đôi ở mép lát | 1 mirror kéo cả chapter vào đường global; các lát xa seam vẫn qua tile/crop/digest. Sync seam invalidate render từng lát nhưng group render lại cả nhóm |

Đếm ca còn lại (31 chapter): double-text kề lát đo được **0**; blocker seam_owner **0**; residue gần unsafe seam **1**; object gần unsafe seam thiếu translation **21** nhưng source rỗng toàn bộ (không đủ bằng chứng mất thoại; khả năng cao là mảnh overlap/SFX preserve — không tính là lỗi theo luật SFX/credit). Mirror có translation sau sync: 27/67 (sync chép translation owner sang mirror; global render suppress owner nên không double).

## 2. PROFILE CLEAN theo thành phần (26 lát của thử nghiệm trước)

Đo instrumented monkeypatch, cùng cách dựng clean như `full-raw-vs-app-20270102` (manifest Pass1 state, mask xoá, deferred CTD chạy lại). Wall tổng 342,9s (phình ~3,7 lần do tranh CPU — dùng tỉ lệ). Timer lồng nhau: dòng con nằm trong dòng cha.

| Thành phần | Lượt | % clean wall | Nhận định |
|---|---:|---:|---|
| Inpaint tổng | 15 lát | 69,1% | Trong đó LaMa model 66,5% (29 lượt), smart-fill/ring/surface/gradient cộng ~0,6%, build_cluster_mask+rim guard 0,7%, blend 0,7% |
| Segment tổng | 16 lát | 23,0% | CTD letter_mask 11,8% wall (51% segment), rotated fallback 4,6% (20% segment), attach bubble mask 3,1% (13% segment), enhanced+opponent ~2,5% (11% segment), closed-flat-island 0,4%, solo OBB 0,3% |
| Display-split | 0 lượt | 0% | Chỉ kích hoạt với display trắng lớn; tập này không có ca nào. Đã gate sẵn |
| Screentone | 0 lượt | 0% | Manhwa tắt prioritize_screentone — đường này chết với manhwa, không tốn gì |
| Preserve exclusion/restore/subtract | 412+118 lượt | ~0,1% | Rẻ nhất pipeline, mua nhiều nhất. Không đụng |
| Panel-fill prepare | 70 lượt | 0,5% | Rẻ |
| Verify cleanup | 26 lượt | 0,4% | In-box ~0,2%, annulus ~0,2% (ablation tắt annulus: 0,67s trong 1,36s verify chạy lại; residue giảm 35→23, tức annulus mua 12 region). Không mua chất lượng clean trực tiếp, mua blocker/rescue phía sau |
| Balloon plan | 26 lượt | 1,0% | Lát rỗng tốn ~0; lát có box ~0,22s đo phình. Nằm trong clean wall nhưng phục vụ render; dời stage không tiết kiệm nếu render vẫn cần (prepare_page_balloons chỉ chạy khi chưa có balloons) |
| Ghi clean PNG | 26 lượt | 2,8% | Cộng ghi slice PNG ở slicer và PNG render: 3 lần encode PNG/lát trong đời chapter |
| Đọc ảnh | 26 lượt | 1,2% | Ảnh đã được đọc ở detect stage; clean đọc lại từ đĩa |
| Encode mask + glue | — | <0,1% | Không đáng kể |

Ablation segment (tắt từng fallback, 81 piece trên 26 lát; thứ tự chạy baseline trước nên wall có bias ấm cache, output thì không):

- **Tắt enhanced+opponent:** wall segment −26%, output **giống hệt** (safe 79/79, mask/letters px bằng nhau từng đơn vị). Trên tập này hai fallback không thắng lần nào.
- **Tắt rotated:** wall −25%, safe 79→78, mask −0,4%, letters −0,25%. Mua 1 piece.
- **Tắt flat-island:** wall −13% (flat-island tránh được CTD nên tắt đi lại chậm hơn ở các box khác), mask +5,7%, letters +8,5% — mask kém chặt hơn. Giữ.
- **Tắt attach bubble mask:** wall −39% (có bias thứ tự; timer độc lập cho 13% segment). Bubble mask đã có từ detect; segment chỉ cần gắn lại khi geometry đổi sau segment/split.

Khâu trong clean wall không mua chất lượng clean trực tiếp: verify (0,4%), balloon (1,0%), ghi file (2,8%), đọc lại ảnh (1,2%) — cộng ~5,4% wall trên tập suspect; quy ra đêm thật phần verify+balloon+glue là 5,4% CPU-sum. Cắt hết cũng không đổi cục diện; gate chúng chỉ đáng khi làm cùng lúc với việc khác (ví dụ verify annulus chỉ chạy khi có residue in-box hoặc box chạm mép — nhưng tiết kiệm tuyệt đối ~0,05 phút/chapter).

## 3. Đối chiếu với clean stage thật 104,5 phút/31 chapter

- Stage elapsed cộng từ job: clean **6.272,5s = 104,5 phút** (3,37 phút/chapter), detect 70,6 phút, review 7,0 phút, render 161,8 phút, download ~0 — tổng khớp 474,8 phút đã báo.
- Nhưng **104,5 phút là số thiếu**: Pick ch16/ch22/ch25 clean stage ghi 15,4/0,5/0,5s vì clean đã xong ở lượt chạy trước (resume), Pick ch13 ratio bất thường. Quy processing_metrics của các chapter đó về wall (chia 1,9) thì clean thật ước **~117 phút** (~3,8 phút/chapter). Ai dùng 104,5 để tính ROI sẽ đánh giá thấp clean ~12%.
- processing_metrics CPU-sum 13.438s so với stage wall 6.273s: tỉ lệ 2,14 toàn cục, nhưng từng chapter bình thường tỉ lệ **1,85–1,96** — đúng workers=2 chạy song song gần như không mất mát tranh CPU trong clean (intra_threads=2 × 2 workers = 4 CPU). Phần chênh còn lại là các chapter resume ở trên cộng commit manifest từng lát (load+save manifest 2–3MB dưới lock, parse ~0,16–0,26s/lần đo lại) nằm ngoài processing_metrics nhưng chồng lấp được với worker kia.
- Vì sao segment đêm thật 2,70s/lát CPU trong khi profile serial trước là 0,76s/lát: hai worker tranh CPU/OpenVINO shape compile + tập suspect 26 lát không đại diện (nhiều lát rỗng/skip). Tỉ lệ thành phần trong segment mới là thứ chuyển được, không phải giây tuyệt đối.
- Slicer (~21–33s/chapter đo phình, kể cả khi máy rảnh cũng là hàng chục giây) và seam repaint (407,6s) nằm ngoài clean stage: slicer ở predownload, repaint ở review. Cộng cả ba, "clean thật" của một chapter gồm slice + clean + repaint.

## 4. Đề xuất cắt/gate kèm tiết kiệm

Đơn vị: phút wall/chapter, neo vào clean wall thật ~3,8 phút/chapter (segment ~1,5 phút, inpaint ~1,76 phút, còn lại ~0,54 phút). "Đo thật" = có số đo trực tiếp; "ước" = tỉ lệ đo × stage thật.

| # | Đề xuất | Tiết kiệm | Căn cứ | Rủi ro |
|---|---|---:|---|---|
| 1 | Song song hoá seam repaint theo lát (hoặc gộp rect repaint vào manual-mask của clean stage) | ~0,2 p/ch trung bình; 0,35–0,45 p/ch bị ảnh hưởng | Đo thật: 407,6s vượt trội review/31 ch, chạy tuần tự | Thấp: các lát độc lập; giữ nguyên rect/mask |
| 2 | Gate enhanced+opponent fallback: chỉ chạy khi CTD coverage cực thấp **và** box không phải SFX/preserve, hoặc tắt hẳn cho manhwa rồi đo lại trên chapter thật | 0,16–0,39 p/ch (ước: 11% timer–26% ablation của segment) | Đo thật: ablation output giống hệt trên 81 piece | Trung bình: tập 26 lát suspect chưa phủ hết dạng chữ; cần 1 chapter A/B trước khi tắt hẳn |
| 3 | Siết rotated fallback: chỉ khi box cao/hẹp rõ và CTD gần như mù, bỏ nhánh blind-diagonal cho box vuông | tới 0,30 p/ch (ước: 20% segment) | Đo thật: tắt hẳn chỉ mất 1/81 piece safe | Thấp–trung: chữ nghiêng/dọc hiếm ở manhwa ngang |
| 4 | Không gắn lại bubble mask trong segment khi geometry không đổi so với detect (dùng lại bubble_mask đã có; chỉ derive lại cho piece split/clamp) | ~0,20 p/ch (ước: 13% segment) | Đo thật: attach = 13% segment timer; detect đã gắn | Thấp: phải so geometry + letters mới có thể đổi mask; gate theo geometry đổi |
| 5 | Supplemental seam detect dùng raw 1 lượt + rescue thay vì full detect_fast trên strip | ~0,02–0,05 p/ch trung bình, dồn ở chapter unsafe (ước) | Đo thật: 29 attempt, 138/140 box trùng detect thường | Trung: box seam cần bắt đủ; raw+rescue đã chứng minh bắt gần trọn ở profile detect |
| 6 | Slicer: ghi slice dạng PNG nén thấp hơn/JPEG chất lượng cao cho lát trung gian, hoặc content-mask chỉ chạy half-res | Slicer là ~0,4–0,55 p/ch đo phình; cắt 30–50% của nó ≈ 0,15–0,25 p/ch (ước, ngoài stage đã báo) | Đo thật tỉ lệ: write PNG 45%, content mask 22% wall slicer | Trung: đổi format lát chạm detect/clean downstream; half-res mask có thể đổi cut |
| 7 | Text guard slicer: bỏ nhánh local-verify khi cut đã safe và score gần cut thấp hơn ngưỡng cao hơn; giữ nhánh fallback rộng | 0,02–0,1 p/ch (ước) | Đo thật: guard chỉ dời 1 cut/chapter, Monster không dời cut nào | Thấp: cut safe theo content mask vốn đã tránh mực |
| 8 | Verify annulus chỉ khi in-box có residue hoặc seed chạm mép thật; balloon plan hoãn sang render cho lát không có bubble | ~0,05 p/ch (ước) | Đo thật: verify 0,4% + balloon 1,0% wall suspect | Thấp nhưng lợi nhỏ; làm sau |
| 9 | Global-seam: chỉ đưa lát quanh seam vào group thay vì cả chapter, hoặc cache group_key theo revision | Chưa quy được phút (thuộc render stage); group_key đo lại 2,7s/group cache lạnh | Đo thật: 1 mirror kéo 35–74 lát vào global | Trung–cao: chạm render, cần cụm render quyết |

Không đề xuất cắt: preserve exclusion/restore, smart-fill/router, rim guard, closed-flat-island, safe-cut slicer, seam mirrors/sync (rẻ, và double-text còn lại đo được bằng 0 chính là nhờ chúng), verify in-box.

Tổng tiềm năng cụm này nếu làm 1–4: **~0,9–1,3 phút/chapter** trên clean+review wall ~4,0 phút/chapter (ước tính), chưa kể slicer ngoài stage. Phần lớn đến từ segment fallback + bubble mask trùng + repaint tuần tự — đều là "code chạy lại việc đã làm / chạy phòng thủ quá tay", không phải cắt bảo vệ chất lượng.

## File output

- Report này: `~/workspace/app-optimization-audit-20270102/parts/seam-clean/REPORT.md`
- Số tổng hợp: `results.json` cùng thư mục; số thô: `census31.json`, `seam-census2.json`, `seam-detect-profile.json`, `slicer-profile.json`, `clean-profile-*.json`, `segment-ablation.json`
- Script tái lập: `census31.py`, `seam_census2.py`, `profile_clean.py` (chạy cụm 0–7/7–14/14–20/20–26), `profile_slicer.py`, `profile_seam_detect.py`, `segment_ablation.py` — chạy bằng `.venv` của app, `PYTHONPATH=~/workspace/manga-main`
