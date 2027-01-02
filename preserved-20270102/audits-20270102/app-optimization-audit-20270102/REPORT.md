# Audit tối ưu + gọt app toàn diện — 2027-01-02

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi: read-only/inference local, repo `~/workspace/manga-main`, `feat-project`, HEAD `a14df763`, không sửa code, không commit/push, không chạy chapter dịch mới, không gọi API trả phí. Sáu cụm con chạy song song, report chi tiết ở `parts/` (render, translate, seam-clean, finish-io, concurrency-ui, dead-code). Lưu ý: các cụm đo cùng lúc nên wall-time tuyệt đối hôm nay phình do tranh CPU; report dùng tỉ lệ thành phần neo vào số đêm thật 31 chapter (474,8 phút stage, ~15,3 phút/chapter) và ghi rõ ĐO THẬT / ƯỚC TÍNH.

Luật bất biến áp khi phán quyết: SFX và credit preserve nguyên, không dịch SFX, không tính preserve là lỗi.

## Kết luận trước

App không chậm vì model yếu. Ba thủ phạm lớn nhất đều là code quanh model:

1. **Thuật toán bậc hai ở render/finish**: kiểm chữ ký render của một lát lại deepcopy + JSON-dump toàn chapter (`group_key`), quét lặp nhiều lượt. Đây là khoản tiết kiệm lớn nhất và an toàn nhất: sửa xong không đổi một pixel nào.
2. **Chạy model thừa lượt**: detect 109 lượt inference/22 lát (braille + rotated ra 0 box ròng), clean segment chạy enhanced/opponent/rotated/attach-mask trùng việc, LaMa là phần đắt nhất của clean nhưng smart-fill đã tránh được phần lớn.
3. **Chờ và làm lại**: Pass1 gửi ảnh tuần tự từng turn, checkpoint translate bị discard khi resume cháy ~13% prompt, chapter kế tiếp đứng yên trong lúc chờ API, series-memory không bao giờ settle vì gate blocker nên genre phân loại lại mỗi chapter.

Ngược lại, phần vẽ chữ render, rescue box điểm thấp, smart-fill/router, preserve exclusion, mask grow/fringe và multi-pass cho chữ nhỏ lát dài là code mua chất lượng thật — giữ.

## 1. Bảng xếp hạng tối ưu/gọt theo lợi ích

Tiết kiệm quy về phút/chapter trên nền ~15,3 phút/chapter stage time đêm 31 chapter. “Đo” = số đo trực tiếp; “Ước” = suy từ tỉ lệ đo được, giả định ghi trong report cụm.

| # | Mục | Tiết kiệm | Loại | Rủi ro chất lượng | Độ khó | Bằng chứng |
|---|---|---:|---|---|---|---|
| 1 | `group_key` tính 1 lần/lượt quét + truyền `precomputed_group_key` (render+finish+export) | **1,3–1,5 phút/chapter** (finish riêng ~44s/chapter TB, ~90s chapter seam) | Đo replica + stage thật | Không đổi pixel | Thấp | Finish chapter seam 97,0s vs không seam 6,6s; probe deepcopy+JSON toàn chapter 0,3–0,9s/lần × P lát × nhiều lượt; signature khớp 100%, render_stale chỉ 7 lát/31 chapter |
| 2 | Cache manifest trong render + bỏ deepcopy toàn chapter dưới lock từng lát | **0,9–1,4 phút/chapter** | Đo thành phần | Không đổi pixel | Trung bình | ~8 lần load manifest 3MB + deepcopy pages 0,7–1,2s dưới lock mỗi lát; sàn tuần tự 2,5–3,1s/lát bất kể workers |
| 3 | Gate detect: braille theo bằng chứng UI chưa phủ, tắt rotated cho manhwa ngang, hoãn bubble mask cho box preserve | **~1,3 phút/chapter** (58% detect time) | Đo ablation 22 lát | Thấp trên tập đo: giữ 105/105 box | Thấp–trung bình | Braille 36 lượt/4,36s 0 box ròng; rotated 20 lượt 0 box; coarse+rescue đã 101/105 box ở 0,20s/lát |
| 4 | Gate clean segment: tắt enhanced+opponent, gate rotated, bỏ attach bubble mask trùng detect; song song seam repaint | **0,9–1,3 phút/chapter** | Đo ablation + ước neo stage | Thấp: enhanced/opponent tắt cho output giống hệt pixel 81/81 piece | Thấp–trung bình | Segment 39% CPU-sum clean; seam repaint tuần tự vượt 407,6s/31 chapter |
| 5 | Song song hoá turn Pass1 (gửi ảnh nhiều turn đồng thời trong giới hạn lane) | **50–70s/chapter** latency | Ước từ latency ledger | Trung bình: phụ thuộc giới hạn concurrent của lane (SovInfra chưa verify >2) | Trung bình | Pass1 562 req Pick, 3 lát/req tuần tự, ảnh ~82% prompt; latency API tổng 4.199,9s/26 chapter |
| 6 | Fix checkpoint translate không bị discard khi resume | **19,6s + 24,0k prompt token/chapter** | Đo thật từ ledger offset | Không đổi chất lượng | Trung bình | 4 chapter Pick discard nguyên lượt: 119 req, 624.612 prompt = 12,3% tổng; log 5/5 resume `base_ok=False` cùng code/lane |
| 7 | Hợp nhất finish/editorial/layout/ledger thành một gate; cắt Pass1.5, `screen()`, local CTD review, render guard vestigial; genre 1 lần/series | **0,3–0,7 phút/chapter** + bỏ 31,1% lượt nhắc blocker trùng | Đo + ước (audit QC trước) | Thấp nếu giữ kind riêng thật | Trung bình | 845/2.721 lượt nhắc là nguồn thứ hai của cùng lỗi; retained_ink đếm 2 nguồn 321/321 |
| 8 | Gate rescue-measure render theo flag; tắt font stack khi catalog rỗng; fit bằng prefix-sum; PNG level0/WebP + bỏ tile double-encode | **~0,5–0,8 phút/chapter** cộng dồn | Đo thành phần | Thấp; đổi định dạng ảnh cần kiểm tương thích | Thấp | Font stack ~164ms/lát mà 4.119/4.119 object về ZeroFont; fit đo 307 lần/object; PNG encode 0,24s/lát vs JPEG90 0,013s |
| 9 | Co ảnh Pass1 0,85/0,75 tuyến tính | **33,8k/53,3k prompt token/chapter** | Ước, phải A/B | **Cao nếu chưa A/B**: recall chữ UI nhỏ | Thấp | Ảnh ~82% prompt Pass1, 2,14GB upload/26 chapter; fit ~971 token/MP |
| 10 | Tỉa history Pass2 theo hit-rate + persist cache-mode; sửa series-memory gate để genre/glossary settle | **~14,2k prompt/chapter** gross + hết lật nhãn genre | Ước + đo | Thấp–trung bình | Trung bình | Pass2 overhead system+history gấp 5,8× script thật; `series_memory_deferred` 31/31 chapter |
| 11 | Kẹp workers theo phần cứng server (không theo máy mở UI); giảm OV threads 4→2, cap cv2 | **0–10% phần model** + hết OOM | Ước, cần A/B | Thấp | Thấp | UI gửi `hardwareConcurrency` kẹp 8; VM ~1,5 CPU nhưng code thấy 4 CPU/7,8GB, oversubscribe ~2,7×; log có OOM thật |
| 12 | Sweep tile seam PNG level0 + LRU; nén/xoá ảnh trung gian sau chapter | **300–358MB/chapter seam**, hết leak 1,3GB hiện tại | Đo đĩa | Không | Thấp | Giữ lại ~253MB/chapter; tile LRU 8 entry ~2,6GB, server chết là leak, đêm đó dọn tay 7,5GB |
| 13 | Cắt dead code ~1.800 dòng prod Python | Không đo được phút; giảm bề mặt lỗi | Audit tĩnh có bằng chứng caller | Thấp nếu theo danh sách | Thấp | Module render SFX không ai import 501 dòng, vision client cũ 343, facade 191, hàm test-only ~640 |

**Tổng tiết kiệm khả thi:** cộng các mục an toàn 1–8 cho trần khoảng **6,0–7,5 phút/chapter**, nhưng các mục chồng lấp nhau một phần (group_key/manifest/QC gate cùng nằm ở render+finish; song song Pass1 chồng với overlap clean) và tranh CPU làm số tuyệt đối dao động. Mức thực tế kỳ vọng khi làm hết phần an toàn: **khoảng 4,5–6,0 phút/chapter, tức giảm 30–40%** thời gian chapter hiện tại, chưa kể tiết kiệm token ở mục 6/9/10. Đây là ước tính tổng hợp, không phải số đo của một bản đã sửa.

## 2. Từng cụm — số chính

### 2.1 Render (161,8 phút, 34% stage) — `parts/render/REPORT.md`

- Vẽ chữ không phải thủ phạm: renderer app ~0,35s/lát trung bình ≈ 22s/chapter, khoảng 7% stage render. Render tối thiểu tự viết nhanh gấp ~10× ở tầng vẽ nhưng chỉ tiết kiệm tối đa ~0,3 phút/chapter và mất chất lượng thật: tràn viền bubble gai, chữ nhỏ/lệch hơn; ở UI thẻ/narration hai bên hòa, có chỗ tối thiểu sạch hơn.
- Thủ phạm là `group_key` toàn chapter tính lại từng lát, manifest I/O + deepcopy dưới lock, và PNG encode/double-encode tile seam.
- Chi phí chết: stack chọn font chạy đầy đủ trong khi catalog không có file font, mọi object về ZeroFont; `display_lettering.py` không caller; rescue measure đo 169–189 object trong khi flagged chỉ 8–13; checkpoint render hits = 0/31 chapter lượt đầu.
- Seam không render trùng; cái trùng là signature/encode/load. Ảnh app tái lập pixel-identical output đêm qua 18/20 lát.

### 2.2 Translate/token (104,8 phút) — `parts/translate/REPORT.md`

- Pass1 chiếm 75,6% prompt Pick (88,9% Monster), cache 0,2%/0%: lane SovInfra tạo cache 3,81M token nhưng hit 1/562 call có ảnh, Pass2 text-only hit 208/328. Prompt ordering đã đúng (system đóng băng, ảnh cuối) nên đây là giới hạn provider, không sửa bằng prompt.
- Lãng phí chắc chắn nhất là resume discard (mục 6 bảng trên). Pass2 leak-repair ở Pick 107 call/398.786 prompt so với Monster 4 call — bất thường cần đào predicate. Rescue Pass2 ~72 call/261k prompt mà vẫn missing 63 dòng.
- Genre classify trực tiếp rẻ (1.619 prompt/chapter) nhưng gốc là series-memory không bao giờ settle: genre/setting/glossary phân loại lại và lật nhãn mỗi chapter, phá prefix cache. Semantic cache 0 hit đo được và key chứa story_notes đổi mỗi chapter nên hit xuyên chapter gần như không thể.
- Glossary enforce, background OCR, OCR promotion: 0 token API, giữ; nhưng không có counter nên chưa chứng minh được giá trị — cần thêm 6 counter trước khi gọt tiếp.

### 2.3 Slicer/seam + clean (104,5 phút ghi sổ, thật ~117) — `parts/seam-clean/REPORT.md`

- Seam rẻ trừ repaint: 29/1.570 cut unsafe (1,8%), double-text kề lát còn lại đo được 0, nhưng seam repaint tuần tự làm review chapter có mirror tốn 5,7–61,2s so với 0,3–0,6s.
- Slicer nằm ngoài 474,8 phút đã báo (cắt sẵn lúc predownload): đo lại 21–33s/chapter, ghi PNG lát ~45%. Supplemental seam detect 29 attempt trả 140 box, chỉ 2 box cắt ngang core thật.
- Clean: LaMa 66,5% wall profile, segment 23%, verify 0,4%, balloon 1,0%, ghi PNG 2,8%. Ablation segment cho thấy enhanced+opponent tắt mà output giống hệt pixel.

### 2.4 Finish/export/checkpoint/IO/disk (finish 26,0 phút) — `parts/finish-io/REPORT.md`

- Finish 26 phút chủ yếu là bug `group_key` (mục 1). Nửa sau finish chỉ 1,3–4,5s; series-memory học 0/31 chapter vì chapter nào cũng có blocker.
- Export chapter seam ước 3,5–5 phút: gate load manifest ≥4 lần, editorial/layout quét 2 lần, chữ ký render 3–4 lượt × P lát, stitch re-encode PNG level 6 ~96s/64 lát (level 1: 37s, file +9%). ZIP_STORED là đúng.
- IO: giữ lại ~253MB/chapter, 31 chapter = 7,8GB/đêm. Quota đầy dù df còn 41G vì là quota user/home. Manifest ghi full 2,5MB mỗi commit, ước ~320MB write/chapter.

### 2.5 Concurrency + UI — `parts/concurrency-ui/REPORT.md`

- Nặng nhất: workers lấy theo `navigator.hardwareConcurrency` của máy mở UI, kẹp 8, server không kẹp theo phần cứng của nó. Mở UI từ PC mạnh là 8 page-worker trên VM ~1,5 CPU.
- Mỗi model một session chung, OpenVINO NUM_STREAMS=1: tăng page-worker không tăng thông lượng model, chỉ tranh CPU/RAM và OOM. Overlap clean ∥ Pass2 và OCR nền ∥ Pass1 đã đúng chỗ; chapter kế tiếp đứng yên hoàn toàn trong lúc chờ API.
- UI tab chỉnh sửa vẫn overlay HTML/CSS trên ảnh clean; variant `rendered` vẫn chết (`syncVariant()` ép `"clean"`, `page.rendered` là bool không phải URL). Preview lệch rendered hệ thống: cỡ chữ heuristic 11–34px vs backend fit 8–96px, wrap khác, font rơi về Comic Neue, object backend skip vẫn hiện trong preview.
- Strip ghép mọi lát full-res: chapter mẫu 67 lát = 73,4MB PNG, decode ~379MB, mỗi request ảnh server parse lại manifest tốn 130–310ms CPU, không thumbnail/resize.

### 2.6 Dead code — `parts/dead-code/REPORT.md`

- Cắt được ~1.800 dòng prod Python (~2,1%) không đổi hành vi AI/Project, đã loại trừ phần QC audit trước để không đếm trùng. Danh sách từng hàm ở `parts/dead-code/dead-functions.csv` (88 hàm/class).
- **Bug sống**: `api_proxy.repair_json_object` và `api_proxy.is_tools_limit_error` được gọi nhưng không được import vào `app.api_proxy` — đường rescue JSON hỏng/tools-limit sẽ `AttributeError`.
- Zero-Font StyleDNA chưa nối dây: extractor 183 dòng không caller, `get_active_zero_font_dna()` luôn `None`. Nối thật kèm eye-check hoặc cắt, đừng để im.
- Không dead, đừng cắt nhầm: `kiuyha_legacy.py` 917 dòng là mixin lõi detect; `render_boxes_legacy` phục vụ manifest cũ/editor; agent 17.605 dòng + JS agent vẫn load dù tắt agent mode — đề xuất lazy-load thay vì cắt.

## 3. GIỮ — code mua chất lượng thật, không gọt nhầm

- Detect: coarse multi-pass + rescue box điểm thấp (gần miễn phí, +28 box), NMS, gắn bubble mask một lần ở detect.
- Clean: mask grow/fringe, preserve/skip exclusion, smart-fill/router tránh LaMa, rim guard, flat-island, verify in-box.
- Render: fit trong bubble mask/ellipse/chamber, balanced wrap, stroke/contrast, global-seam group render (vẽ một lần, chia pixel).
- Translate: Pass1 rescue, Pass2 rescue vòng đầu, semantic-cache repair check, glossary enforce, background OCR promotion (chờ counter để chứng minh), lane failover, cap request.
- Seam: safe-cut slicer, seam mirrors/sync chống double-text (đo được 0 double-text còn lại), seam repaint (chỉ cần song song hoá).
- Gate: finish gate duy nhất sau hợp nhất, export gate, series-memory defer (nhưng sửa điều kiện settle), render-commit validation.
- Editor/manual: manual mask/restore, hybrid inpaint opt-in, OCR editor, route editor cũ.

## 4. CẮT / GATE / HẠ HẬU KIỂM — hợp nhất mọi audit

**Cắt ngay, không mất bảo vệ:** Pass1.5 save filter, `screen()` dead, local CTD review, render guard vestigial (13/14 guard dead producer), genre classify mỗi chapter → 1 lần/series, dead code ~1.800 dòng theo danh sách, 2 route deprecated, setting/env/constant chết.

**Gate theo điều kiện:** braille-UI (chỉ khi có bằng chứng UI chưa phủ), rotated fallback (tắt cho manhwa ngang), page windows (theo chiều cao lát), clean segment enhanced/opponent/rotated, rescue-measure render (theo flag), font stack (khi catalog rỗng), workers (kẹp theo CPU/RAM server).

**Hợp nhất:** editorial preflight + layout view + ledger dedup vào finish gate duy nhất; sửa 3 vi phạm luật SFX/credit preserve trong blocker gate (bubble SFX hard-block, `preserve_conflict` chỉ đo geometry, residue SFX nguyên vẹn bị tính retained ink).

**Hạ hậu kiểm:** background OCR toàn chapter → chỉ box skip/trống, leak check 3 lần → 1 lần, annulus verify → khi seed chạm mép, coverage record, token/cache report merge.

**Sửa bug thuật toán trước khi gọt thêm:** `group_key` tính lại từng lát, manifest deepcopy dưới lock, checkpoint translate discard khi resume, `api_proxy` thiếu import, workers theo máy client, tile seam leak khi server chết.

## 5. Thứ tự làm đề xuất

1. **Không đổi pixel, lợi ích lớn nhất:** `group_key` một lần/lượt + cache manifest/bỏ deepcopy (mục 1–2). Kiểm chứng bằng render lại chapter seam và so pixel + thời gian.
2. **Gate model thừa lượt:** detect braille/rotated/mask, clean segment (mục 3–4). Kiểm chứng bằng ablation trên tập lát cũ + một chapter thật eye-check.
3. **Hết làm lại:** checkpoint resume + series-memory settle + genre một lần (mục 6, 10).
4. **Song song đúng chỗ:** Pass1 turn song song trong giới hạn lane đã verify, seam repaint song song, kẹp workers theo server (mục 5, 11).
5. **Gọt nhiễu:** hợp nhất gate blocker + sửa luật preserve + cắt dead code (mục 7, 13).
6. **Cần A/B trước khi đụng:** co ảnh Pass1, đổi định dạng ảnh render/tile, giảm OV threads.

Mọi mục trên là đề xuất chờ user phán; audit này không sửa code. Cây app sạch, HEAD `a14df763` không đổi. Ảnh render so sánh 20 lát ở `parts/render/img/`, số liệu máy đọc được ở `parts/*/results.json` và `parts/dead-code/dead-functions.csv`.
