# Harness Research — Patterns cho Vision Pipeline (Kiuyha / CTD / LaMa / Hayai)

**Ngày:** 2026-12-15 · **Phạm vi:** scaffolding quanh model (không sửa weights) cho manga translator: Kiuyha (frame detector) → CTD (mask) → LaMa/Hayai (clean). **Nguyên tắc:** mọi con số hiệu quả đều kèm nguồn; ước lượng chi phí compute là ước lượng của báo cáo này dựa trên chi phí tương đối của 4 model trong stack, không phải số của paper (được ghi rõ "ước lượng").

## Quan hệ với GOAT goal (đọc trước)

GOAT goal của dự án: 1 slice vào → chỉ Kiuyha tìm khung → CTD tạo mask → LaMa clean, **không code cứu model**. Harness patterns dưới đây đi ngược chiều đó nếu triển khai như lớp cứu vĩnh viễn. Cách dùng đúng theo GOAT:

1. **Harness = máy đo + máy sinh dữ liệu khó**, không phải lớp cứu vĩnh viễn. Mỗi pattern phải sinh ra bằng chứng định lượng (pattern bắt được bao nhiêu lỗi, ở slice nào) để biến thành dữ liệu train cho leg tiếp theo; khi model mạnh lên, pattern phải **tự tắt được bằng ablation** (tắt pattern, gate không tụt → xoá pattern).
2. **Ưu tiên pattern dùng chính model sẵn có** (Kiuyha/CTD tự kiểm tra) hơn pattern thêm model ngoài (VLM judge trả phí) — rẻ hơn và không tạo phụ thuộc mới.
3. Mọi pattern thêm vào đều cần **gate tắt/mở đo được**: chạy gate với pattern ON vs OFF trên cùng bộ slice; chỉ giữ pattern khi số liệu chứng minh nó còn cần.

## Bảng tổng hợp 12 pattern

| # | Pattern | Bằng chứng mạnh nhất (nguồn) | Áp vào stack | Chi phí thêm (ước lượng) | Mức hứa hẹn |
|---|---------|------------------------------|--------------|--------------------------|-------------|
| 1 | Detector-in-the-loop verification (ghost hunt) | Bear manga cleaner: quality check reject → leo thang engine, fail hết → giữ gốc + review list [S17]; Self-Correcting IDP +29pp auto-advance [S10] | Chạy lại Kiuyha+CTD trên ảnh đã clean; còn text → retry/escalate | +1 lượt Kiuyha + 1 lượt CTD/slice (~+10–20% thời gian slice) | ★★★★★ |
| 2 | Cascade rẻ → đắt (smart-fill/Hayai → LaMa → VLM/Agnes) | FrugalGPT: khớp GPT-4 với chi phí giảm tới 98% [S7]; Trust or Escalate: 88.1% case do model rẻ xử lý, tiết kiệm 78.5–87.4% chi phí [S8] | Vùng phẳng → smart-fill; screentone/chi tiết → LaMa; fail gate → Agnes/VLM | Âm: tiết kiệm 40–70% lượt LaMa (ước lượng theo tỉ lệ vùng phẳng) | ★★★★★ |
| 3 | Input conditioning: crop + context padding (LaMa) & SAHI tiling (Kiuyha) | SAHI: AP +5.1–6.8% chỉ inference [S4]; LaMa trên crop ~2s/trang vs 8–10s full-page [S16] | LaMa luôn chạy trên crop vuông + pad context; Kiuyha tiling chọn lọc trên slice cao | Crop: giảm chi phí LaMa 2–4×; SAHI: ×3–6 lượt Kiuyha trên slice được tiling | ★★★★★ |
| 4 | TTA (test-time augmentation) cho Kiuyha + CTD | Moshkov et al. 2020: DSB 0.633→0.644; Mask R-CNN mAP +0.01–0.02 [S1] | Flip ngang/dọc cho Kiuyha (WBF gộp), trung bình soft-mask CTD qua flip | ×2–4 lượt Kiuyha/CTD (2 model rẻ) | ★★★★ |
| 5 | Self-consistency voting / WBF ensemble | WBF ensemble +10% mAP vs single YOLOv7 [S6]; vote agreement 85%/67%/61% theo mức đồng thuận [S13] | Voting giữa các checkpoint Kiuyha (nextleg/dm5s2/NEW5) qua WBF; CTD voting đa ngưỡng | ×N lượt detector (N=2–3); gộp WBF ~0 | ★★★★ |
| 6 | Feedback-guided retry (đổi 1 biến/vòng, tối đa 2 vòng) | Self-Refine: ~+20% tuyệt đối trung bình 7 task [S11]; Towards the Unseen: +10.5% WRA, đỉnh ở vòng 2 [S12] | Fail ghost-check → tăng dilation / hạ mask-threshold / mở crop → clean lại đúng vùng đó | Chỉ vùng fail chạy lại: +5–15% tổng (ước lượng) | ★★★★★ |
| 7 | Critic/verifier model ngoài (VLM judge, quality scorer) | OmniVerifier-TTS: +3.7/+4.3 điểm, 47% thời gian của Best-of-10 [S9] | VLM chấm vùng clean khó (glow/SFX trắng); scorer nhẹ chấm mọi vùng | VLM: đắt, chỉ 5–10% vùng; scorer nhẹ: ~+2–5% | ★★★ |
| 8 | Best-of-N + verifier reranking (LaMa) | OmniVerifier: sequential thắng Best-of-10 với 47% thời gian [S9] | 3 ứng viên LaMa (dilation/crop khác nhau) cho vùng khó, verifier chọn | ×3 LaMa chỉ trên vùng khó (~10% vùng → +20% LaMa tổng) | ★★★ |
| 9 | Selective prediction / abstention (giữ gốc + flag) | Geifman & El-Yaniv: lỗi 2% bảo đảm 99.9% ở ~60% coverage [S14]; EXTRACTCONF: selective risk −70% [S15] | Vùng không chắc → không clean, giữ text gốc + đưa vào review list thay vì clean bừa | ~0 compute; tốn công review người | ★★★★ |
| 10 | Conformal / uncertainty routing (hiệu chỉnh ngưỡng có bảo đảm) | Tayebati et al.: AUROC phát hiện hallucination +22.19%, lỗi hiệu chỉnh −70–85% [S18]; dual-threshold conformal AUC 0.995, coverage >90% [S19] | Hiệu chỉnh ngưỡng ghost-check/cascade bằng calibration set của chapter gate | ~0 lúc chạy (chỉ tốn công hiệu chỉnh offline) | ★★★★ |
| 11 | Chapter-level memory / test-time adaptation nhẹ | Tent: ImageNet-C error 44.0% vs 49.9% baseline [S20]; level-wise multimodal memory cho document dài [S21] | Hồ sơ style/chapter: ngưỡng Kiuyha/CTD tự chỉnh theo phân bố slice đầu chapter; nhớ screentone/font | ~0–2% (thống kê nhẹ); Tent đầy đủ cần backward — không khuyến nghị cho ONNX | ★★★ |
| 12 | Budget-aware scheduling (phân bổ compute theo độ khó) | MSDNet budgeted batch classification [S22]; EcoFrame entropy-gated scheduling [S23] | Ngân sách thời gian/chapter: slice dễ chạy nhanh (Hayai), slice khó dồn LaMa+retry | Âm đến trung tính: tái phân bổ, không tăng tổng | ★★★ |

---

## Chi tiết từng pattern

### 1. Detector-in-the-loop verification — "ghost hunt" sau clean

**Cơ chế:** Sau khi LaMa/Hayai clean xong, chạy lại chính Kiuyha + CTD trên ảnh kết quả. Bất kỳ frame/mask nào còn detect được trong vùng đã clean = ghost text hoặc missed text. Kết quả kiểm tra quyết định: pass → đi tiếp; fail → retry (pattern 6) hoặc escalate (pattern 2) hoặc abstain (pattern 9).

**Bằng chứng:**
- Hệ manga cleaner mã nguồn mở **Bear** (k-omiq/Bear) mô tả đúng vòng này trong production: "An automatic run climbs from Fill to LaMa if the quality check rejects a result. A region no engine passes is left exactly as it was and listed for review" — tức quality-check sau clean là cổng quyết định leo thang engine và abstention [S17].
- **Self-Correcting IDP** (arXiv:2612.09404, pilot production thật trên 172 tài liệu khó, hệ thống tra cứu >2 triệu record): dùng verifier bên ngoài làm feedback để đọc lại field fail — auto-advance tăng **29 điểm phần trăm (88% tương đối)**, anchor exact match tăng **28%** so với cùng reader một lượt [S10]. Bài học chuyển giao: verifier không cần thông minh hơn model chính; nó cần **độc lập** với lỗi của bước trước.
- Thực hành OCR pipeline: confidence của bước downstream thấp hoặc validation fail → tín hiệu quay lại OCR với preprocessing/crop khác, với retry có giới hạn và luật quyết định xác định [S24].

**Áp vào stack (cụ thể):**
- Sau clean mỗi slice: chạy Kiuyha (cùng checkpoint production) + CTD trên ảnh đã clean, giới hạn trong ROI = hợp của các frame đã xử lý, nới thêm biên 16px.
- Tiêu chí fail: (a) Kiuyha tìm thấy frame mới có IoU < 0.3 với mọi frame gốc (missed dialogue/SFX), hoặc (b) CTD mask trong vùng đã clean có diện tích > ngưỡng (ví dụ >0.5% diện tích vùng, hiệu chỉnh bằng pattern 10) — đây là tín hiệu ghost.
- Log mọi fail kèm crop trước/sau → tự động thành hard-case dataset cho leg train Kiuyha/CTD tiếp theo (đúng vòng lặp GOAT: harness sinh dữ liệu, model mạnh lên, harness tắt dần).
- Kiểm tra cả chiều ngược: vùng **ngoài** mask mà pixel thay đổi (ink ngoài frame) — so ảnh gốc vs clean ngoài mask phải giống hệt; lệch = LaMa phá art, fail ngay không cần model.

**Chi phí (ước lượng):** +1 lượt Kiuyha + 1 lượt CTD trên ROI (ROI thường nhỏ hơn slice đầy đủ nên rẻ hơn lượt đầu). Kiuyha/CTD là 2 model rẻ nhất stack; LaMa mới là nút thắt. Ước lượng +10–20% thời gian/slice.

**Rủi ro/giới hạn:** Detector tự kiểm tra chính nó có điểm mù chung: text Kiuyha bỏ sót ở lượt 1 vì lý do cấu trúc (SFX trắng trên nền sáng) có thể vẫn bỏ sót ở lượt kiểm tra. Giảm thiểu: lượt kiểm tra dùng **cấu hình khác** lượt đầu (ngưỡng thấp hơn, TTA flip, hoặc checkpoint khác trong chuỗi nextleg/dm5s2/NEW5) để lỗi không tương quan hoàn toàn. Ghost mờ (glow) có thể dưới ngưỡng CTD — cần ngưỡng hiệu chỉnh riêng cho ghost, chấp nhận false-positive cao hơn ở vòng kiểm tra vì chi phí false-positive chỉ là 1 lượt retry.

### 2. Cascade rẻ → đắt (cost-aware escalation)

**Cơ chế:** Chạy engine rẻ nhất trước; chỉ leo thang khi bằng chứng cho thấy engine rẻ không đủ. Thứ tự trong stack này: smart-fill (vùng phẳng) → Hayai (nhanh) → LaMa (chất lượng) → Agnes/VLM (đắt, hiếm).

**Bằng chứng:**
- **FrugalGPT** (Chen, Zaharia, Zou, arXiv:2305.05176, 2023): cascade học được thứ tự model + ngưỡng chấp nhận theo scorer; khớp hiệu năng model tốt nhất (GPT-4) với **chi phí giảm tới 98%**, hoặc **+4% accuracy cùng chi phí** [S7].
- **Trust or Escalate** (Jung et al., ICLR 2025, arXiv:2407.18370): Cascaded Selective Evaluation bắt đầu bằng model rẻ (Mistral-7B), leo thang khi thiếu tự tin; đạt >80% đồng thuận với người ở ~80% coverage, trong đó **88.1% case do model rẻ xử lý** thay vì GPT-4; tiết kiệm **78.5–87.4%** chi phí API ở cùng mục tiêu đồng thuận [S8].
- **Cascaded Language Models** (Fanconi & van der Schaar, NeurIPS 2025): deferral policy theo confidence + abstention policy leo thang lên người; thắng baseline đơn model ở hầu hết benchmark trong khi giảm chi phí [S25].
- Trong chính domain manga: Bear dùng nguyên tắc "use the lightest engine that can do the job" — Fill cho giấy phẳng, Manga-LaMa khi có screentone/line art, FLUX chỉ cho vùng hiếm không engine nào khôi phục được; lý do ghi rõ: model nặng trên balloon đơn giản "slower and often worse, because it can hallucinate marks where there was only paper" [S17].

**Áp vào stack (cụ thể):**
- Phân loại vùng trước clean bằng thống kê rẻ trên vành ngoài mask (ring 4–8px quanh mask): phương sai màu thấp + không có cạnh (Sobel density thấp) → smart-fill. Có screentone (năng lượng tần số cao đều) hoặc line art → LaMa. Vùng còn lại → Hayai trước, ghost-check (pattern 1) fail thì LaMa.
- Ngưỡng phân loại hiệu chỉnh trên gate set hiện có; ghi lại tỉ lệ vùng theo từng engine để dự báo thời gian chapter.
- Agnes/VLM chỉ nhận vùng đã fail LaMa + retry (pattern 6), dự kiến <5% vùng — khớp ràng buộc quota Agnes đã biết của dự án.

**Chi phí (ước lượng):** Âm. Nếu ~50–60% vùng dialogue nằm trên nền phẳng (balloon trắng — cần đo trên chapter thật để xác nhận), lượt LaMa giảm tương ứng; tổng thời gian clean giảm 40–70% so với LaMa-mọi-vùng. Con số này phải đo, không mặc định.

**Rủi ro/giới hạn:** Bộ phân loại vùng sai → vùng screentone bị smart-fill (lỗi nhìn thấy ngay) hoặc vùng phẳng bị LaMa (chậm + nguy cơ hallucinate vết). Ghost-check sau clean là lưới đỡ cho cả hai chiều. Cascade chỉ tốt bằng scorer/ngưỡng leo thang — ngưỡng đặt tay không hiệu chỉnh sẽ trôi theo từng series; dùng pattern 10 để hiệu chỉnh.

### 3. Input conditioning — crop/context cho LaMa, tiling/multi-scale cho Kiuyha

**Cơ chế:** Không đổi model, đổi **cách đưa ảnh vào model**: cắt đúng vùng + đủ context, đúng thang đo model được train.

**Bằng chứng:**
- **SAHI** (Akyon et al., ICIP 2022, arXiv:2202.06934): cắt ảnh độ phân giải cao thành slice chồng lấp, detect từng slice, gộp toàn cục. Chỉ riêng sliced inference (không fine-tune) tăng AP **6.8% (FCOS), 5.1% (VFNet), 5.3% (TOOD)** trên VisDrone/xView; cộng sliced fine-tuning tăng tích lũy 12.7–14.5% [S4]. Nghiên cứu 2026 về khi nào sliced inference đáng giá (arXiv:2611.12657): trên DOTA (ảnh vượt xa độ phân giải train được), tiles thắng single-pass tốt nhất **4.3–5.6 mAP50**; nhưng trên VisDrone, single-pass train ở độ phân giải cao thắng tiling+gộp box — tức tiling chỉ đáng khi ảnh lớn hơn thang train của model [S5]. ASAHI (arXiv:2604.19233) giảm thời gian inference **20–25%** so với SAHI bằng cách thích ứng số slice theo độ phân giải, đạt mAP50 56.8% VisDrone2019 [S26].
- **LaMa** (Suvorov et al., WACV 2022, arXiv:2109.07161): kiến trúc FFC có receptive field toàn ảnh, train ở 256×256 nhưng generalize lên độ phân giải cao [S27] — nghĩa là LaMa hưởng lợi từ context rộng nhưng không cần toàn trang.
- Thực hành manga cleaner: LaMa chạy trên crop quanh vùng text **~2s/trang vs 8–10s full-page** trên laptop 12-core; webtoon strip cao hưởng lợi nhiều hơn nữa [S16]. Pipeline SAM–LaMa (MDPI AI 2026): crop được pad thành vuông trước khi vào Big-LaMa, mask qua closing + dilation + feathering, kết quả composite lại; pipeline LaMa 1.31s/ảnh so với diffusion 29.60s [S28]. Công cụ Bubble-Text-Remover-GPU: dilation mặc định 5px, tăng 9–13px khi còn viền glyph mờ [S29].

**Áp vào stack (cụ thể):**
- **LaMa/Hayai:** chuẩn hoá một đường crop duy nhất — bounding box của mask + context pad tỉ lệ theo kích thước vùng (ví dụ pad = max(32px, 0.5× cạnh dài vùng), cap 256px), pad thành vuông bằng reflect, chạy model, chỉ composite pixel trong mask đã feather. Sweep pad trên gate set (32/64/128/256) đo ghost + phá art để chọn mặc định theo loại vùng (balloon vs free text vs SFX).
- **Kiuyha:** slice webtoon cao (ví dụ >4000px) hoặc slice có text nhỏ (ước lượng chiều cao glyph < 20px sau resize về imgsz của Kiuyha): chạy thêm lượt tiling 640px overlap 0.25, gộp bằng WBF (pattern 5) với lượt full-slice. Chỉ bật tiling khi thang đo thực tế lệch thang train — đo bằng phân bố kích thước frame trên gate set, đúng bài học của [S5]: tiling bừa trên ảnh vừa thang chỉ tốn compute.
- **CTD:** chạy trên crop quanh frame Kiuyha + pad 15% thay vì toàn slice khi frame nhỏ — mask nét hơn ở cùng ngân sách pixel (cần đo A/B trên gate).

**Chi phí (ước lượng):** Crop LaMa: giảm 2–4× thời gian LaMa so với full-slice (theo [S16] ~4–5×, lấy bảo thủ). Tiling Kiuyha: ×3–6 lượt Kiuyha chỉ trên slice được chọn (Kiuyha rẻ; tổng chapter +5–10%).

**Rủi ro/giới hạn:** Crop quá chặt → LaMa thiếu context, screentone đứt đoạn ở biên mask; crop quá rộng → quay lại chi phí full-page. Tiling sinh box trùng/cắt đôi frame ở biên tile — bắt buộc overlap + gộp WBF/NMS toàn cục, và frame lớn hơn tile sẽ bị cắt (SAHI gốc cảnh báo điều này [S4]) nên luôn giữ lượt full-slice làm nền.

### 4. TTA — test-time augmentation

**Cơ chế:** Chạy model trên nhiều biến đổi của cùng ảnh (flip, xoay, đa thang), biến đổi ngược kết quả rồi gộp (trung bình xác suất / bỏ phiếu).

**Bằng chứng:**
- **Moshkov et al., Scientific Reports 2020** (PMC7081314): TTA đơn giản (flip/xoay + gộp đúng cách) cải thiện đáng kể cả U-Net lẫn Mask R-CNN; đẩy điểm tốt nhất của Data Science Bowl 2018 từ **0.633 lên 0.644**; với Mask R-CNN, delta mAP trung bình **~0.01–0.02** trên mọi split/checkpoint [S1]. Paper cũng ghi nhận TTA chủ yếu sửa biên đối tượng và cứu case không chắc (xoá false positive / thêm true positive còn thiếu), đổi lại tốn thời gian dự đoán theo số augmentation [S1].
- TTA còn cho **ước lượng uncertainty miễn phí**: mức bất đồng giữa các lượt TTA là tín hiệu độ khó dùng cho pattern 10/12 (cùng họ ý tưởng với vote agreement ở [S13]).

**Áp vào stack (cụ thể):**
- **Kiuyha:** flip ngang + flip dọc (2 lượt thêm) — text manga không bất biến theo xoay 90° nên tránh xoay; flip giữ nguyên tính đọc được của khung chữ ở mức hình học (detector tìm khung, không đọc chữ). Gộp 3 lượt bằng WBF (pattern 5). Ưu tiên bật TTA cho lượt **kiểm tra** (pattern 1) và slice khó, không nhất thiết mọi slice.
- **CTD:** trung bình soft-mask qua flip ngang/dọc trước khi threshold — mask biên ổn định hơn, giảm răng cưa; đo bằng mask coverage trên gate (case p17 letter-box đã biết của dự án là ứng viên đo trực tiếp).
- **LaMa:** TTA cho inpainting ít giá trị (đầu ra là ảnh, trung bình nhiều lượt làm mờ screentone) — không khuyến nghị; thay bằng Best-of-N (pattern 8) cho vùng khó.

**Chi phí (ước lượng):** ×3 lượt Kiuyha + ×3 lượt CTD nếu bật toàn bộ; vì 2 model này rẻ hơn LaMa nhiều, tổng chapter +15–30% (ước lượng). Bật chọn lọc (chỉ lượt kiểm tra + slice khó) giảm còn +5–10%.

**Rủi ro/giới hạn:** TTA chỉ giúp khi model gần đúng — lỗi hệ thống (thiếu hẳn lớp SFX trắng trong dữ liệu train) không được cứu bởi flip. Gộp sai cách (NMS thay vì WBF/trung bình) có thể làm tệ hơn single-pass. Mỗi augmentation thêm là chi phí tuyến tính; 8 lượt TTA kiểu D4 đầy đủ là lãng phí cho detector YOLO nhanh nhưng vẫn nhân thời gian.

### 5. Self-consistency voting / ensemble WBF

**Cơ chế:** Nhiều lượt dự đoán độc lập (khác checkpoint, khác augmentation, khác ngưỡng) bỏ phiếu; đồng thuận cao = tin được, chia rẽ = tín hiệu leo thang.

**Bằng chứng:**
- **Weighted Boxes Fusion** (Solovyev et al., arXiv:1910.13302): thay vì loại box như NMS, WBF dùng mọi box đề xuất, tọa độ gộp = trung bình có trọng số confidence; đạt kết quả top ở Open Images/COCO challenge tracks [S6]. Ứng dụng độc lập: ensemble YOLOv7 + WBF cải thiện **10% mAP** so với single model mặc định trên bài toán defect detection [S6b].
- **Self-consistency** gốc (Wang et al., ICLR 2023) cho LLM reasoning; chuyển sang vision: **EvoQuality** (arXiv:2509.25787) dùng pairwise majority voting tự nhất quán để tạo pseudo-label chất lượng ảnh, tăng **31.8% PLCC** zero-shot [S30]. **CascadeMind** (arXiv:2601.19931) đo trực tiếp: case đồng thuận ≥7/8 phiếu đạt **85%** accuracy, phiếu chia rẽ **67%**, hoà phiếu **61%** — mức đồng thuận là tín hiệu độ khó đơn điệu, dùng để route: đồng thuận cao chốt nhanh, chia rẽ leo thang thêm lượt lấy mẫu [S13].

**Áp vào stack (cụ thể):**
- **Kiuyha multi-checkpoint voting:** production đã có chuỗi nextleg → dm5s2 → NEW5. Chạy 2 checkpoint (nextleg + dm5s2) trên slice khó, gộp WBF; frame chỉ 1 checkpoint thấy với confidence thấp → đánh dấu không chắc, đưa vào đường kiểm tra kỹ (CTD crop zoom). Frame cả hai đồng thuận → chốt ngay.
- **CTD multi-threshold voting:** soft-mask threshold ở 3 mức (ví dụ 0.3/0.5/0.7); pixel chỉ vào mask cuối khi ≥2/3 mức đồng ý cho vùng thường, nhưng vùng SFX/glow dùng luật union có kiểm soát — hai luật này phải đo riêng trên gate, không trộn.
- Điểm đồng thuận (số phiếu/3, độ lệch IoU giữa các lượt) ghi vào metadata vùng → đầu vào cho pattern 10 (hiệu chỉnh ngưỡng) và pattern 12 (phân bổ ngân sách).

**Chi phí (ước lượng):** ×2 lượt Kiuyha (checkpoint thứ hai) trên slice chọn lọc; WBF gộp gần như miễn phí. CTD multi-threshold: 0 lượt model thêm (chỉ threshold lại soft-mask đã có) — voting rẻ nhất trong báo cáo này.

**Rủi ro/giới hạn:** Ensemble các checkpoint cùng họ dữ liệu train có lỗi tương quan — voting không cứu điểm mù chung của dữ liệu. WBF cần tune ngưỡng IoU gộp (paper gốc thấy ~0.55 gần tối ưu [S6]); gộp sai làm frame phình (overshoot — chỉ số dự án đã theo dõi). Voting làm tăng recall nhưng có thể giảm precision nếu luật union lỏng.

### 6. Feedback-guided retry — thử lại có định hướng, có giới hạn

**Cơ chế:** Khi verifier báo fail, không chạy lại y hệt; mỗi vòng retry đổi **một biến có tên** dựa trên loại fail, tối đa 2 vòng, hết vòng thì abstain/escalate.

**Bằng chứng:**
- **Self-Refine** (Madaan et al., NeurIPS 2023, arXiv:2303.17651): vòng generate → feedback → refine bằng cùng một model, không train thêm; cải thiện **~20% tuyệt đối trung bình** trên 7 task so với one-step generation [S11]. Bài học chuyển giao không phải con số mà là cấu trúc: feedback phải **chỉ đích danh khuyết điểm + hành động sửa**, và có điều kiện dừng.
- **Towards the Unseen** (ICCV 2021): iterative text recognition với feedback module học từ phân bố lỗi thật; **+10.5% Word Recognition Accuracy** trên IAM ở setup disjoint (từ chưa từng thấy), accuracy đạt đỉnh ở **vòng lặp thứ 2**, chi phí feedback chỉ ~2.19ms/vòng [S12] — bằng chứng trực tiếp trong domain text recognition rằng 1–2 vòng sửa có định hướng là đủ, vòng thêm không còn lợi.
- Self-Correcting IDP giới hạn **3 vòng sửa**, mỗi vòng model thấy lịch sử ứng viên đã thử + verdict để không lặp lại guess đã fail [S10] — nguyên tắc "không thử lại cùng một cấu hình" nên sao chép nguyên văn.

**Áp vào stack (cụ thể):** Bảng luật retry xác định (không dùng LLM quyết định):
- Ghost còn sót (CTD mask trong vùng clean > ngưỡng) → vòng 1: dilation +4px và mask-threshold −0.1, clean lại **chỉ vùng đó** bằng LaMa. Vòng 2: dilation +8px, crop pad ×1.5.
- Frame bị bỏ sót ở lượt kiểm tra (Kiuyha thấy frame mới) → thêm frame đó vào danh sách, chạy CTD + clean như vùng thường.
- Art bị phá ngoài mask (pixel ngoài mask lệch) → thu hẹp mask (erosion 2px), chuyển engine xuống smart-fill nếu vùng phẳng, hoặc giữ gốc + flag nếu vẫn fail.
- Screentone đứt/gãy (heuristic: năng lượng tần số cao trong vùng clean lệch mạnh so với vành ngoài) → đổi crop pad lớn hơn, hoặc chuyển Hayai → LaMa.
- Mọi vòng ghi log: loại fail, biến đã đổi, kết quả — đây là dữ liệu để biết biến nào thật sự cứu được loại lỗi nào, và khi một luật retry không còn cứu được case nào trên gate nữa thì xoá luật (GOAT).

**Chi phí (ước lượng):** Chỉ vùng fail chạy lại; nếu tỉ lệ fail vòng 1 là 10–20% vùng (cần đo), chi phí thêm ~5–15% tổng thời gian clean.

**Rủi ro/giới hạn:** Retry mù (đổi nhiều biến cùng lúc, không giới hạn vòng) biến thành rescue code phình to — đúng thứ GOAT muốn xoá. Kỷ luật bắt buộc: tối đa 2 vòng, 1 biến/vòng, mọi luật retry phải có số liệu cứu-case trên gate; luật không cứu được case nào sau 2 đợt gate thì bị xoá.

### 7. Critic/verifier model ngoài (VLM judge / quality scorer)

**Cơ chế:** Model riêng (không phải model sinh kết quả) chấm chất lượng đầu ra và/hoặc chỉ ra lỗi cụ thể; điểm số điều khiển retry/escalate/abstain.

**Bằng chứng:**
- **OmniVerifier** (ICLR 2026 Oral): verifier generative 7B đạt **0.653 trên ViVerBench, vượt GPT-4o (0.645)**, +8.3 điểm so với base model; vòng lặp sequential verifier→edit (OmniVerifier-TTS) tăng **+3.7 điểm T2I-ReasonBench, +4.3 điểm GenEval++** và thắng Best-of-10 song song trong khi chỉ tốn **47% thời gian** [S9]. Điểm mấu chốt: verifier **sinh ra lời phê bình + chỉ dẫn sửa cụ thể**, không chỉ cho điểm — và sequential sửa-có-định-hướng thắng sinh-nhiều-rồi-chọn.
- **EXTRACTCONF** (document extraction): scorer đa tín hiệu (bất đồng giữa 2 lượt đọc cấu trúc khác nhau + OCR + chất lượng ảnh + layout) đạt **0.928 ROC AUC**, giảm selective risk **70%** so với logprob-mean; dải confidence cao nhất đạt 99.1% accuracy [S15] — mẫu cho scorer nhẹ không cần VLM.

**Áp vào stack (cụ thể):**
- **Scorer nhẹ trước (khuyến nghị):** hàm chấm vùng clean từ tín hiệu đã có sẵn — diện tích ghost-mask (pattern 1), độ lệch pixel ngoài mask, độ lệch thống kê screentone trong/ngoài vùng, điểm đồng thuận voting (pattern 5). Không thêm model nào; đây là verifier "miễn phí" và nên làm trước mọi VLM judge.
- **VLM judge chọn lọc:** chỉ cho vùng mà scorer nhẹ ở vùng xám (không pass rõ, không fail rõ) — dự kiến 5–10% vùng, tập trung ở glow/SFX trắng/free-text trên art phức tạp. VLM nhận crop trước/sau + mask, trả verdict có cấu trúc (pass / ghost / phá-art / tone-gãy) + vị trí lỗi. Verdict điều khiển retry (pattern 6) hoặc Agnes.
- Không dùng VLM chấm mọi vùng: chi phí API + độ trễ phá vỡ ngân sách ~$0.19–0.39/chapter hiện tại của dự án.

**Chi phí (ước lượng):** Scorer nhẹ +2–5% (toàn phép toán ảnh rẻ). VLM judge: 5–10% vùng × 1 call/vùng; cần đo giá thực tế theo lane đang dùng trước khi bật.

**Rủi ro/giới hạn:** VLM judge có điểm mù riêng với screentone manga B/W và SFX stylized (dự án đã ghi nhận lane vision yếu ở SFX stylized khó). Judge sai tự tin nguy hiểm hơn không có judge. Mọi verdict VLM phải được kiểm chứng bằng gate có nhãn người trước khi tin — đo độ đồng thuận judge-vs-người trên mẫu vùng thật, đúng tinh thần Trust or Escalate [S8].

### 8. Best-of-N + verifier reranking cho LaMa

**Cơ chế:** Sinh N ứng viên clean khác nhau cho cùng vùng, verifier (pattern 7) chọn ứng viên tốt nhất thay vì lấy ứng viên đầu tiên.

**Bằng chứng:** OmniVerifier-TTS cho thấy sequential sửa-có-phê-bình thắng Best-of-10 song song với 47% thời gian [S9] — tức Best-of-N thuần là phương án dự phòng khi không có phê bình cụ thể; khi verifier chỉ chấm điểm được (không chỉ được cách sửa), Best-of-N + rerank là cách dùng điểm số đó. Trong inpainting, "ứng viên khác nhau" tạo bằng cách đổi dilation/crop/engine — rẻ và đa dạng thật, không cần sampling ngẫu nhiên.

**Áp vào stack (cụ thể):** Chỉ cho vùng đã fail retry vòng 1 (pattern 6): sinh 3 ứng viên — (a) LaMa dilation+4, (b) LaMa crop pad ×2, (c) Hayai (engine khác hẳn). Scorer nhẹ chấm cả 3 (ghost, phá-art, tone), chọn điểm tốt nhất; cả 3 đều dưới ngưỡng → abstain (pattern 9) hoặc Agnes.

**Chi phí (ước lượng):** ×3 LaMa trên ~5–10% vùng khó → +10–20% tổng thời gian LaMa. Không áp cho vùng thường.

**Rủi ro/giới hạn:** Reranking chỉ tốt bằng scorer; scorer lệch (ví dụ thưởng vùng quá mịn) sẽ chọn ứng viên mờ tone. Đa dạng ứng viên thấp (3 ứng viên gần giống nhau) thì Best-of-N chỉ tốn compute. Cần đo: trên gate, ứng viên được chọn có thật sự tốt hơn ứng viên mặc định không (win-rate), nếu win-rate <60% thì tắt pattern.

### 9. Selective prediction / abstention — giữ gốc thay vì clean bừa

**Cơ chế:** Hệ thống được phép nói "không chắc" ở mức **từng vùng**: vùng không đạt ngưỡng tin cậy thì không clean, giữ nguyên text gốc và đưa vào review list. Thà để text gốc nhìn thấy được còn hơn clean sai phá art hoặc để ghost nửa vời.

**Bằng chứng:**
- **Geifman & El-Yaniv (NeurIPS 2017, arXiv:1705.08500):** selective classifier cho phép đặt mức rủi ro mục tiêu; trên ImageNet đạt **lỗi top-5 2% được bảo đảm với xác suất 99.9% ở ~60% coverage** [S14] — định lượng hoá đánh đổi coverage/risk bằng đường cong risk–coverage.
- Thực hành document AI: quyết định ở mức từng field/vùng (không phải cả tài liệu), coverage = tỉ lệ tự động duyệt, selective risk = tỉ lệ sai trong phần đã duyệt; ngưỡng chọn từ đường cong risk–coverage trên dữ liệu held-out [S31]. Bear áp đúng nguyên tắc này cho manga: vùng không engine nào pass thì "left exactly as it was and listed for review" [S17].

**Áp vào stack (cụ thể):**
- Mỗi vùng có điểm tin cậy tổng hợp (từ pattern 5/7/10). Dưới ngưỡng: giữ gốc, ghi vào review list của chapter kèm lý do (ghost-không-sửa-được / phá-art / tone-gãy / frame-không-chắc).
- Review list là sản phẩm bàn giao thật: người dùng duyệt đúng các vùng máy không chắc thay vì rà cả chapter. Đồng thời review list = hard-case dataset có nhãn (người sửa → nhãn train).
- Báo cáo chapter phải nêu coverage (tỉ lệ vùng tự động clean đạt gate) bên cạnh số vùng abstain — không báo "clean xong 100%" khi thực chất đã abstain.

**Chi phí:** ~0 compute. Chi phí thật là công người duyệt review list — phải giữ abstention rate thấp (mục tiêu <5% vùng) bằng cascade+retry trước khi abstain.

**Rủi ro/giới hạn:** Abstention quá tay biến app thành máy sinh việc cho người. Ngưỡng abstain đặt theo cảm tính sẽ trôi; bắt buộc chọn ngưỡng từ đường cong risk–coverage đo trên gate set (pattern 10). Vùng abstain giữ text gốc nghĩa là bản dịch thiếu vùng đó — render phải biết vùng abstain để không đặt chữ dịch chồng lên text gốc chưa xoá.

### 10. Conformal / uncertainty routing — hiệu chỉnh ngưỡng có bảo đảm thống kê

**Cơ chế:** Dùng một calibration set có nhãn để biến điểm số thô (confidence, diện tích ghost, điểm đồng thuận) thành ngưỡng quyết định có bảo đảm bao phủ (coverage guarantee), thay vì ngưỡng đặt tay.

**Bằng chứng:**
- **Tayebati et al. (arXiv:2502.06884):** learnable conformal abstention cho LLM/VLM — accuracy **+3.2%**, AUROC phát hiện hallucination **+22.19%**, AUARC selective generation **+21.17%**, lỗi hiệu chỉnh giảm **70–85%** so với conformal tĩnh [S18].
- **Dual-threshold conformal** (Kumar et al., arXiv:2502.07255): kết hợp ngưỡng conformal (bảo đảm coverage ≥1−α) với ngưỡng abstention tối ưu theo ROC; AUC **0.993→0.995** dưới nhiễu nặng, coverage **>90%**, abstention tự thích ứng **13.5%→63.4%** theo độ khó môi trường [S19].
- Nền tảng: conformal prediction cho prediction set chứa đáp án đúng với xác suất ≥1−α mà không giả định phân bố (Angelopoulos & Bates, arXiv:2107.07511) [S32]; conformal risk control mở rộng bảo đảm sang loss tuỳ chọn như tỉ lệ false-negative (arXiv:2208.02814) [S33] — đúng dạng bảo đảm dự án cần: "tỉ lệ lost-dialogue ≤ x% với xác suất cao".

**Áp vào stack (cụ thể):**
- Xây calibration set từ gate set hiện có: mỗi vùng có điểm số (ghost-area, vote-agreement, scorer) + nhãn đúng/sai theo gate người. Hiệu chỉnh 3 ngưỡng: (a) ngưỡng ghost-fail cho pattern 1, (b) ngưỡng leo thang cascade pattern 2, (c) ngưỡng abstain pattern 9 — mỗi ngưỡng chọn để đạt mục tiêu rủi ro định trước (ví dụ lost-dialogue ≤1%).
- Hiệu chỉnh lại mỗi khi đổi checkpoint Kiuyha/CTD/LaMa (ngưỡng cũ mất hiệu lực khi model đổi — đây là chi phí vận hành thật của pattern).
- Uncertainty routing: vùng có điểm số nằm trong dải không chắc của conformal set → route sang đường đắt hơn (TTA, Best-of-N, VLM judge) thay vì quyết định cứng.

**Chi phí:** ~0 lúc chạy. Chi phí offline: duy trì calibration set có nhãn (dùng chính gate set + review list đã sửa của pattern 9 — vòng lặp tự nuôi).

**Rủi ro/giới hạn:** Bảo đảm conformal giả định calibration set và dữ liệu chạy **cùng phân bố**; series mới/style mới phá giả định này — cần hiệu chỉnh theo nhóm (manga B/W riêng, manhwa màu riêng, đúng hướng tách pipeline hiện tại của dự án). Calibration set nhỏ (<200 vùng) cho ngưỡng nhiễu. Conformal không sửa được điểm số tệ: nếu scorer không tương quan với lỗi thật, ngưỡng nào cũng vô nghĩa — đo AUC của scorer trước.

### 11. Chapter-level memory / test-time adaptation nhẹ

**Cơ chế:** Chapter là một miền (domain) nhất quán: cùng artist, cùng font, cùng screentone, cùng palette. Tận dụng tính nhất quán đó: học thống kê của chapter từ các slice đầu để chỉnh ngưỡng/route cho các slice sau, thay vì xử lý mỗi slice độc lập như nhau.

**Bằng chứng:**
- **Tent** (Wang et al., ICLR 2021, arXiv:2006.10726): fully test-time adaptation bằng entropy minimization, chỉ cập nhật <1% tham số (thống kê norm + affine); ImageNet-C error **44.0%** so với 49.9% test-time normalization và 50.2% robust training [S20]. Tent đầy đủ cần backward pass — không áp trực tiếp cho ONNX inference; nhưng nguyên tắc "thống kê của miền test tự nó là tín hiệu" chuyển giao được ở dạng nhẹ hơn (xem dưới).
- **Level-wise multimodal memory** (arXiv:2610.18238): cho document dài, giữ một tập compact các trang đại diện đã xử lý làm bộ nhớ để giữ nhất quán toàn cục thay vì xử lý từng trang độc lập; benchmark 250 tài liệu / 11,212 trang [S21]. Thực hành OCR đa trang tương tự: rolling context (1,500 ký tự trang trước + summary cô đọng mỗi 10 trang) giúp trang sau hiểu viết tắt/bảng nối tiếp [S34].

**Áp vào stack (cụ thể — dạng nhẹ, không backward):**
- **Hồ sơ chapter (chapter profile)** tính sau 5 slice đầu: phân bố kích thước frame Kiuyha, tỉ lệ vùng phẳng/screentone, tần số screentone chủ đạo (FFT peak), mức confidence trung bình CTD. Dùng hồ sơ để: (a) chọn ngưỡng ghost/cascade khởi đầu cho chapter thay vì ngưỡng toàn cục, (b) dự báo ngân sách (pattern 12), (c) phát hiện slice lệch miền (flashback đổi style) để route sang đường kỹ hơn.
- **Style memory cho LaMa:** nhớ crop-pad/dilation đã thắng ở các vùng tương tự trong chapter (theo loại vùng) làm mặc định cho vùng sau — giảm số vòng retry.
- **Không** làm Tent-style cập nhật trọng số lúc chạy: stack ONNX + yêu cầu output-equivalence của dự án khiến backward lúc inference là rủi ro không đáng; mọi "học" ở mức thống kê/ngưỡng, tắt được bằng một cờ.

**Chi phí (ước lượng):** +0–2% (thống kê FFT/histogram rẻ). Chi phí thật là độ phức tạp trạng thái: chapter profile phải reset đúng biên chapter, log đầy đủ để tái lập kết quả.

**Rủi ro/giới hạn:** Chapter đổi style giữa chừng (flashback, đổi artist) làm hồ sơ đầu chapter gây hại cho phần sau — cần phát hiện drift và reset hồ sơ. Học ngưỡng từ chính đầu ra của model (không nhãn) có thể tự củng cố lỗi (confirmation bias): hồ sơ chỉ được chỉnh ngưỡng trong biên hẹp quanh ngưỡng đã hiệu chỉnh bằng pattern 10, không tự do.

### 12. Budget-aware scheduling — phân bổ compute theo độ khó

**Cơ chế:** Ngân sách thời gian/compute của chapter là hữu hạn; phân bổ không đều: slice dễ chạy đường rẻ, slice khó nhận phần ngân sách tiết kiệm được (TTA, retry, Best-of-N).

**Bằng chứng:**
- **MSDNet** (Huang et al., arXiv:1703.09844) đặt nền cho **budgeted batch classification**: một ngân sách tính toán cố định cho cả batch được tiêu không đều giữa case dễ/khó để tối đa hoá accuracy trung bình, và anytime classification cho phép xuất kết quả tại bất kỳ thời điểm nào [S22].
- **EcoFrame** (arXiv:2608.03918): entropy-gated budget scheduling — entropy đầu ra dưới ngưỡng thì dừng sớm, trên ngưỡng mới mở rộng ngân sách bằng chứng; case dễ exit ở end-to-end **0.51s** so với **3.47s** cho case cần mở rộng [S23] — định lượng hoá lợi ích dừng sớm theo độ không chắc.
- Early-exit networks nói chung: case tự tin thoát sớm giảm thời gian inference trung bình mà không mất accuracy tương ứng [S35].

**Áp vào stack (cụ thể):**
- Hai lượt chạy chapter: lượt 1 chạy đường rẻ cho mọi slice (Kiuyha single-pass, cascade mặc định, ghost-check). Tính điểm độ khó/slice từ tín hiệu lượt 1 (tỉ lệ vùng fail, vote disagreement, mật độ SFX). Lượt 2 phân bổ ngân sách còn lại cho slice khó nhất trước: TTA + retry sâu + Best-of-N; dừng khi hết ngân sách thời gian chapter (ví dụ mục tiêu 15–20 phút/chapter hiện tại của dự án).
- Slice không có text (Kiuyha 0 frame, confidence cao) bỏ qua toàn bộ clean — early-exit ở mức slice.
- Báo cáo chapter ghi ngân sách đã tiêu theo slice để lần chạy sau dự báo được.

**Chi phí:** Trung tính đến âm: tái phân bổ ngân sách cố định, không tăng tổng. Chi phí là độ phức tạp điều phối 2 lượt + cần điểm độ khó đáng tin (từ pattern 5/10).

**Rủi ro/giới hạn:** Điểm độ khó sai → ngân sách dồn nhầm slice. Lịch 2 lượt làm tăng độ trễ cảm nhận (slice khó xong muộn) — không vấn đề cho batch chapter nhưng không hợp nếu sau này cần preview tương tác. Ngân sách cứng có thể cắt đúng lúc slice cuối khó bất thường; giữ quỹ dự phòng 10%.

---

## Thứ tự triển khai đề xuất (theo giá trị/chi phí)

1. **Pattern 1 + 6 + 9 (vòng kiểm tra–sửa–abstain):** một cụm duy nhất, dùng model sẵn có, bắt lỗi đắt nhất (ghost/missed dialogue), sinh hard-case data. Đây là nền cho mọi pattern khác.
2. **Pattern 2 (cascade):** tiết kiệm compute lớn nhất, mở ngân sách cho các pattern đắt hơn.
3. **Pattern 3 (input conditioning):** chuẩn hoá crop LaMa + tiling chọn lọc Kiuyha — rẻ, hiệu quả đã có số liệu domain.
4. **Pattern 4 + 5 (TTA + WBF voting):** tăng recall Kiuyha/CTD không đụng weights; đồng thời sinh tín hiệu uncertainty.
5. **Pattern 10 (conformal):** hiệu chỉnh mọi ngưỡng ở trên bằng gate set — làm ngay khi có calibration set đủ lớn, không đợi.
6. **Pattern 7/8/11/12:** lớp thứ hai — scorer nhẹ trước VLM; Best-of-N chỉ cho vùng fail; chapter profile dạng nhẹ; scheduling khi thời gian chapter thành nút thắt.

Mỗi pattern khi bật phải qua ablation ON/OFF trên gate: giữ lại chỉ khi số liệu chứng minh còn cần — và mục tiêu dài hạn là tắt dần từng pattern khi leg train tương ứng làm model đủ mạnh (GOAT).

## Nguồn

- [S1] Moshkov et al., "Test-time augmentation for deep learning-based cell segmentation on microscopy images", Scientific Reports 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7081314/
- [S4] Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022, arXiv:2202.06934. https://arxiv.org/abs/2202.06934v4
- [S5] Becker et al., "When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion for Small Object Detection", arXiv:2611.12657. https://arxiv.org/html/2611.12657v3
- [S6] Solovyev, Wang, Gabruseva, "Weighted boxes fusion: Ensembling boxes from different object detection models", arXiv:1910.13302. https://ar5iv.labs.arxiv.org/html/1910.13302
- [S6b] Dehaerne & Dey, "Optimizing YOLOv7 for Semiconductor Defect Detection", arXiv:2302.09565. https://arxiv.org/pdf/2302.09565
- [S7] Chen, Zaharia, Zou, "FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance", arXiv:2305.05176 (2023). https://arxiv.org/abs/2305.05176?context=cs.AI
- [S8] Jung, Brahman, Choi, "Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement", ICLR 2025, arXiv:2407.18370. https://proceedings.iclr.cc/paper_files/paper/2025/file/08dabd5345b37fffcbe335bd578b15a0-Paper-Conference.pdf
- [S9] "Generative Universal Verifier as Multimodal Meta-Reasoner" (OmniVerifier), ICLR 2026 Oral. https://en.papernotes.org/ICLR2026/vlm_reasoning/generative_universal_verifier_as_multimodal_meta-reasoner/
- [S10] "Self-Correcting Extraction from Handwritten Forms via External Verifiers" (Self-Correcting IDP), arXiv:2612.09404. https://arxiv.org/html/2612.09404v1 ; bài viết production: https://nttdata-aivista.com/blog/part-2-inside-the-self-correcting-agent
- [S11] Madaan et al., "Self-Refine: Iterative Refinement with Self-Feedback", NeurIPS 2023, arXiv:2303.17651. https://arxiv.org/html/2303.17651
- [S12] "Towards the Unseen: Iterative Text Recognition by Distilling from Errors", ICCV 2021. https://lacuna.tiptreesystems.com/work/towards-the-unseen-iterative-text-recognition-by-distilling
- [S13] Kawada, "CascadeMind at SemEval-2026 Task 4: A Hybrid Neuro-Symbolic Cascade for Narrative Similarity", arXiv:2601.19931. https://arxiv.org/pdf/2601.19931
- [S14] Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS 2017, arXiv:1705.08500. https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/1705/1705.08500v2.pdf
- [S15] Kumar, "Beyond Logprobs: A Multi-Signal Confidence Engine for LLM-Based Document Field Extraction" (EXTRACTCONF), RobustifAI Workshop IJCAI-ECAI 2026. https://pub-fad10fba280c45dba0823fd585acc08c.r2.dev/pdf/2606.24420.pdf?v=1789260032
- [S16] BulganRdn/manga-text-cleaner (GitHub README: LaMa trên crop ~2s/trang vs 8–10s full-page; ngưỡng CTD thực hành). https://@github.com/BulganRdn/manga-text-cleaner
- [S17] k-omiq/Bear — Manga Cleaner (GitHub README: lightest-engine routing, quality check leo thang Fill→LaMa, vùng fail giữ gốc + review). http://github.com:443/k-omiq/Bear
- [S18] Tayebati et al., "Learning Conformal Abstention Policies for Adaptive Risk Management in Large Language and Vision-Language Models", arXiv:2502.06884. https://ar5iv.labs.arxiv.org/html/2502.06884
- [S19] Kumar et al., "Beyond Confidence: Adaptive Abstention in Dual-Threshold Conformal Prediction for Autonomous System Perception", arXiv:2502.07255. https://arxiv.org/pdf/2502.07255
- [S20] Wang et al., "Tent: Fully Test-Time Adaptation by Entropy Minimization", ICLR 2021, arXiv:2006.10726. https://openreview.net/pdf/4de0af9691a5dcc52de7de756676fded33d037ef.pdf
- [S21] Chen et al., "Heading Hierarchy Reconstruction for Complex and Long Documents with Level-Wise Multimodal Memory", arXiv:2610.18238. https://arxiv.org/html/2610.18238
- [S22] Huang et al., "Multi-Scale Dense Networks for Resource Efficient Image Classification" (MSDNet), arXiv:1703.09844. https://ar5iv.labs.arxiv.org/html/1703.09844
- [S23] Li et al., "When and Where to Look: Adaptive Visual Evidence Scheduling for Efficient Long Video Understanding" (EcoFrame), arXiv:2608.03918. https://arxiv.org/pdf/2608.03918.pdf
- [S24] "Feedback loop from AI to OCR" (thực hành OCR pipeline: confidence/validation fail → re-OCR có giới hạn). https://theneuralbase.com/ocr-for-ai/learn/advanced/feedback-loop-from-ai-to-ocr/
- [S25] Fanconi & van der Schaar, "Cascaded Language Models for Cost-Effective Human–AI Decision-Making", NeurIPS 2025. https://www.proceedings.com/content/085/085713-0388open.pdf
- [S26] Moretti & Jin, "Adaptive Slicing-Assisted Hyper Inference for Enhanced Small Object Detection in High-Resolution Imagery" (ASAHI), arXiv:2604.19233. https://arxiv.org/html/2604.19233v1
- [S27] Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions" (LaMa), WACV 2022, arXiv:2109.07161. http://arxiv.cnoctave.top/pdf/2109.07161
- [S28] "Maskless Selective Object Removal via a Dual-Pipeline Framework with SAM–SDXL and LaMa", AI 2026, 7, 284 (crop vuông + closing/dilation/feathering; LaMa 1.31s vs diffusion 29.60s). https://mdpi-res.com/d_attachment/ai/ai-07-00284/article_deploy/ai-07-00284.pdf?version=1785229621
- [S29] Dharshan-J/Bubble-Text-Remover-GPU (GitHub README: dilation mặc định 5px, 9–13px khi còn viền mờ; crop-inpaint). https://github.com/Dharshan-J/Bubble-Text-Remover-GPU
- [S30] Wen et al., "Self-Evolving Vision-Language Models for Image Quality Assessment via Voting and Ranking" (EvoQuality), arXiv:2509.25787. https://arxiv.org/pdf/2509.25787
- [S31] Arize AI, "What Is Abstention" (selective prediction, coverage/selective risk, risk–coverage curve trong production). https://arize.com/glossary/abstention/
- [S32] Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", arXiv:2107.07511 (trích qua [S33] survey selective decisions). https://thakur-nandan.github.io/learning-stack/decisions/evaluation/selective-decisions/
- [S33] Angelopoulos et al., "Conformal Risk Control", arXiv:2208.02814 (trích qua survey trên). https://thakur-nandan.github.io/learning-stack/decisions/evaluation/selective-decisions/
- [S34] Paperless OCR Enhanced (multi-page rolling context thực hành). https://www.blakemccarn.dev/work/paperless-ocr-enhanced
- [S35] Sixdenier et al., "Early-Exit Neural Architecture Search for Energy-Harvesting Edge Computing" (early-exit giảm compute cho case tự tin). https://markdeutel.github.io/files/paper_mcsoc25_ee.pdf

**Ghi chú trung thực:** Một số nguồn 2026 (arXiv:26xx) là preprint/pilot gần đây, chưa qua kiểm chứng dài hạn như các paper 2017–2023; các con số của chúng được báo cáo nguyên văn từ abstract/kết quả của chính paper, không suy rộng sang manga. Mọi con số "ước lượng" về chi phí trong báo cáo này cần được đo lại trên gate set của dự án trước khi dùng để quyết định.
