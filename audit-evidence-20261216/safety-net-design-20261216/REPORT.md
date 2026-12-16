# LƯỚI BỌC DƯỚI MODEL — Nghiên cứu + Thiết kế (2026-12-16)

**Luận điểm xuất phát (user, 2026-12-16 10:50 +07):** fix lẻ từng lỗi của Kiuyha/CTD/LaMa là vòng luẩn quẩn — fix xong lỗi này, lỗi khác lại xuất hiện; truyện muôn hình vạn trạng nên không thể fix theo từng ca. Sản phẩm ra hồn cần một lớp lưới bọc DƯỚI các model để lỗi không tiếp diễn được nữa. Và nền đo phải là: **đo 3 model kết hợp chạy thô trước**.

**Trạng thái:** hoàn tất cả 3 workstream — census, kiểm kê lưới hiện có, đo judge, và raw trio benchmark (GitHub run `49722252987`).

**Headline:** chạy thô, chỉ **9,94% lát P0** và **27,81% lát chapter thật** sạch end-to-end. Rescue hiện tại gánh **+4,46pp slice-clean với CI chứa 0** — không chứng minh được tốt hơn thô; ở ghost, app không thắng thô, ở viền app còn tệ hơn thô. Lưới mô phỏng gánh bằng rescue nhưng có ý nghĩa thống kê — và bản mô phỏng đó còn là bản *mù* (mở mask không kiểm chứng) gây hại flat. Điểm gãy tương tác lớn nhất nằm ở **mask CTD phủ thiếu thân chữ** (glow halo coverage 0,078) và **chuỗi viền quyết định ở tầng mask** (hỏng viền dự báo đúng 37/37 từ mask trước clean). Lưới đúng phải là **kiểm chứng rồi mới sửa (residual-gated) + cắt viền ở tầng mask** — invariant đặt trước clean, không phải vá sau clean.

---

## 1. Census: vòng luẩn quẩn có thật, đo được

Nguồn đầy đủ: `census.md` (216 dòng). Số chính:

- **38 defect class** (Kiuyha 6 · CTD mask 7 · LaMa/Hayai clean 6 · Translate 6 · Render 6 · App-logic/job 7), **139 primary instances** trên **253 lát/trang của 7 chapter** (0,55 instance/lát). Class lớn nhất: **mask tràn viền bubble M01 = 27** (+6 manual mask M02) — triệu chứng viền tổng 34 bubble trên 5/7 chapter.
- Chỉ **5/19 lát Aoashi sạch hoàn toàn**; Moonlight **0/17 trang sạch tuyệt đối**.
- **6 vòng luẩn quẩn có bằng chứng nhân-quả** (chi tiết census mục 6). Ba vòng chặt nhất:
  1. **Render-loss/re-clean:** chẩn đoán xong ở Busybody (clean_rev > render_rev, tái hiện 2/2) → report tự ghi "cùng họ" ở MLR → tái phát ở 2/2 job dài của Star đêm đó. Phát hiện → chẩn đoán → hoãn fix → tái phát ×3 chapter.
  2. **Ăn viền bubble:** Villainous lát 31 → MLR 17/33 (+28/50 quét sâu) → Star 21/74 lát, survival tới 0,066. Gate sửa viền phủ thiếu đúng ca nặng (66/67/41/23) và làm ghost_new tăng ngược (slice 32: 0,003→0,163). **Mask tràn → ăn viền; siết mask → ghost. Cả hai là bệnh hình dạng mask, và mỗi lần chỉ đo một phía của đánh đổi.**
  3. **Metric mù "lost dialogue 0":** QA báo 0 ở Moonlight/Aoashi/Busybody, quét sâu overturn cả ba bằng artifact độc lập (vắng object "BUT,"/"AH?"/2 hộp đen; Aoashi residue 1→21 defect; Busybody 11 object mất ở render). Metric đếm trên artifact của chính pipeline nên lỗi ở tầng trước object luôn cho số 0 đẹp. Verdict "GIỮ DM10G" dựa trên metric hẹp trong-bubble trong khi bệnh nằm ở hộp đen/narration.

**Kết luận census:** lỗi không phải ngẫu nhiên từng ca. Chúng tập trung ở **điểm nối giữa các tầng** (frame→mask, mask→clean, clean→render, object→metric) và **tái xuất hiện theo cùng cơ chế** qua các chapter. Fix theo ca không chạm được vào cơ chế nối tầng — đó là lý do vòng luẩn quẩn tồn tại.

## 2. Lưới hiện có: 66 cơ chế, thiên về vá, mù ở điểm nối

Nguồn đầy đủ: `existing-net.md` (194 dòng, bảng 66 cơ chế). Số chính:

- **66 cơ chế:** 51 production (37 RESCUE/vòng cứu, chỉ 14 VERIFY thuần), 8 gate offline, 7 harness thí nghiệm chưa ship/đã xoá. Lưới hiện tại là **lưới vá output**, không phải lưới kiểm chứng bất biến.
- **Ba điểm mù cấu trúc:**
  1. **Không verify "toàn slice còn chữ chưa có box"** — mọi verify downstream chỉ kiểm box đã tìm thấy. Bubble bị detector miss vô hình với toàn bộ lưới (Moonlight "BUT," không có box trong manifest).
  2. **Verify hậu-clean dùng chung CTD prob với bước sinh mask** (`still_reads` = prob > threshold) → mù tương quan: trần recall 16–23,5% đã đo ở H4. Ghost mờ lọt qua cả mask lẫn verify. Leftover loop re-clean bằng mask cũ — H4 vòng 3 chứng minh làm ghost tệ đi (+0,45).
  3. **Không verify "art bị phá"** — `verify_cleanup` chỉ đo mực gốc còn sót; docstring tự khai không chứng minh được art tái dựng đúng. Logo/sign/hộp đen bị phá không bị cơ chế nào chặn. VLM judge độc lập (`CLEAN_REVIEW_PROMPT`) tồn tại trong code nhưng **không có caller** — lưới verify độc lập duy nhất đang tắt.
- Điểm mù theo tầng còn: rim guard chỉ hoạt động khi có verified bubble_mask (7/29 box không đo được viền); hai đường trim không nhất quán (manga vẫn gate inside_share — đúng bệnh đã sửa ở manhwa); render guard kiểm ink trong *placement*, không kiểm trong *bubble thật*; undersized không bị chặn (floor chỉ chặn không-vừa); nhân đôi text giữa 2 box chồng nhau không qua seam dedup; re-clean sau render không kích hoạt re-render (không có invariant revision ở finish); mọi gate chất lượng chapter đều chạy *sau* job, trong job không có cổng chặn chapter defect nặng xuất ra.

**Đo bổ sung trong leg này — Gemini Decision 2 judge trên từng lát Star (render cũ, ground truth từ scans+ADDENDUM):**

| Lát | GT viền hỏng | D2 border noul | D2 leftover | D2 overset |
|---|---|---|---|---|
| 2 | 1 | **0,905** | 0,008 | 0,091 |
| 49 | 1 | **0,953** | 0,011 | 0,111 |
| 66 | 1 | **0,949** | 0,014 | 0,028 |
| 51 | 1 | 0,023 ✗ | 0,009 | 0,250 |
| 67 | 1 | 0,146 ✗ | 0,010 | 0,011 |
| 68 | 1 | 0,042 ✗ | 0,009 | 0,028 |
| 7, 9, 36, 47 | 0 | 0,007–0,024 | 0,008–0,011 | 0,012–0,022 |

Border @0,5: **TP=3, FN=3, FP=0, TN=4** (chi phí ~4,2s/lát gồm mạng, 3 câu hỏi/lát). Judge bắt chắc ca **mất bubble hoàn toàn** (0,90+) nhưng trượt ca **viền mỏng/mất đoạn** (51/67/68). Audit số học border-survival bắt cả hai họ (surv 0,545/0,528). **Kết luận đo:** lưới viền phải là audit số học làm chính, judge làm phụ cho ca thảm họa + lớp ngữ nghĩa (ghost đọc được, overset). Không cơ chế đơn lẻ nào phủ hết — lưới phải là chồng invariant độc lập, mỗi invariant một tín hiệu khác nhau (hình học pixel, prob model khác, judge thị giác, sổ sách object).

## 3. Raw trio benchmark — điểm gãy tương tác đo được

Nguồn đầy đủ: `raw-trio/REPORT.md` + CSV paired (367 ca P0, 510 bubble chapter). Định nghĩa thô khóa trước khi chạy: Kiuyha nextleg decode+NMS 1 model; CTD V2 prob>0,3 trong frame (không faint/grow/fringe/rim/A1); LaMa winner 1 lượt, mask nguyên (không DM10G/smart-fill/re-clean). 4 arm/ca: raw / oracle-frame / oracle-mask / net mô phỏng.

**Lát sạch thô end-to-end:** P0 **9,94%** (16/161 lát; case-clean 22,89%). Chapter thật paired **27,81%** (151 lát/510 bubble; loại preserve: 48,21%). Theo stratum P0, raw clean: glow **0%**, SFX 4,44%, screentone 4,55%, flat_dialogue 26,92%. Manga là stratum sụp nhất: Moonlight slice-clean thô 11,76%, Aoashi 10,53% (so Star 69,64%) — một phần do Kiuyha manhwa đo thay route manga production (caveat routing, OPEN).

**Phân rã lỗi theo tầng (paired, bootstrap CI):**
- Δghost do frame Kiuyha = **+4,24** CI [1,77, 6,76]; do mask CTD = **+10,64** CI [8,11, 13,21]. Mask là nút thắt ghost lớn nhất, frame thứ hai.
- CTD IoU raw 0,3285 → oracle-frame 0,4203 (Δ +0,1035): ~1/4 chất lượng mask mất vì frame lỏng (match IoU trung vị 0,5416), phần còn lại là bản thân CTD.
- **Glow halo coverage 0,078** — mask chỉ phủ 7,8% quầng sáng; halo cháy xuyên fill LaMa (mắt xác nhận). SFX: mask chỉ ăn viền nét, thân chữ nằm ngoài mọi mask (kể cả mask oracle bạc) — 89 ca "lama_prior" SFX thực chất là lỗi coverage, không phải LaMa từ chối xoá. Glow còn 29 ca prior thật của LaMa (mask oracle vẫn ghost 43,12).
- Kiuyha lost dialogue 12/133 (9,02%, loại raw-crop theo spec); FP hard-negative 36/92 (39,13%); CTD im lặng (mask 0px) 64 ca, frame oracle vẫn 23 ca.

**Chuỗi viền — tương tác thuần, quyết định ở tầng mask:** hỏng viền 37/37 ca P0 và 33/34 bubble chapter đều có mask∩viền >0; dự báo survival từ mask trước clean đúng 37/37 ở P0, 0 ca bất ngờ; LaMa thô không dựng lại viền (Δ actual−pred −0,0143, CI chứa 0). **Hệ quả thiết kế: invariant viền phải kiểm ở tầng mask TRƯỚC clean (I-M1), không phải audit sau clean.** Chuỗi đầy đủ frame-sát-viền→mask-chạm-viền→hỏng: 20 bubble; 13 bubble frame xa vẫn hỏng vì mask tự bò tới viền.

**Rescue hiện tại gánh bao nhiêu:** +4,46pp slice-clean paired CI [−0,89, +9,82] — **CI chứa 0**. Δghost(app−raw) = +2,72 CI [−0,17, +5,69] (app tốt hơn 54 bubble, tệ hơn 62). Δsurv(app−raw) = −0,0150 CI [−0,0312, −0,0003] — viền app tệ hơn thô (hỏng viền app 46 vs thô 34; manual mask phủ cả bubble). **37 cơ chế rescue production, cộng lại, không chứng minh được tốt hơn chạy thô trên 112 lát paired.** Đây là bằng chứng số học của vòng luẩn quẩn: rescue vá từng ca, không nâng được tỉ lệ sạch hệ thống.

**Lưới mô phỏng (mở mask theo ink lệch nền + cắt viền, clean lại 1 lần):** P0 bắt 283 ca bẩn, cứu 32 (11,31%), slice-clean +5,59pp CI [+2,48, +9,32]; chapter cứu 59/282 bubble, +4,46pp CI [+0,89, +8,04] — bằng rescue và có ý nghĩa thống kê. **Nhưng lưới mù gây hại:** Δghost flat +20,86 CI [+12,23, +29,76] — mở mask mù trên bubble đã sạch làm LaMa tái sinh nét chữ đọc được ("SPLAK", mắt xác nhận). Lưới không cứu được lost/FP (không có frame/mask để sửa) và phần lớn dư ghost SFX/glow sau 1 vòng.

**Kết luận neo thiết kế (mục 4):**
1. Invariant viền + coverage đặt ở **tầng mask, trước clean** — hỏng viền và ghost-glow đều quyết định ở đó, dự báo được trước clean.
2. Sửa phải **residual-gated**: chỉ mở mask vào vùng còn dư ink sau clean thô (kiểm chứng rồi mới sửa), luôn cắt viền khi đo được viền. Mở mask mù = hại flat đã đo.
3. Lưới không thay được model ở lost/FP/coverage-thân-chữ: 45 lost + 36 FP + 89 SFX-coverage cần model/data mạnh hơn (D6, oracle thân chữ SFX) — lưới bắt và chặn xuất bản, không tự sửa được các class này. Số can thiệp của lưới theo class là thước đo đúng để quyết định đầu tư model tiếp theo.
4. Rescue hiện tại nên bị đóng băng mở rộng: nó không thắng thô. Ngân sách sửa lỗi chuyển sang lưới bất biến + model coverage.

## 4. Thiết kế lưới bất biến

### 4.1 Nguyên tắc

1. **Lưới kiểm chứng bất biến, không vá output.** Mỗi tầng xuất ra artifact kèm bằng chứng kiểm được bằng số. Lưới không sửa output của model bằng heuristic mới; nó *phát hiện vi phạm* và kích hoạt sửa có giới hạn (re-mask/re-clean/re-render đúng vùng vi phạm, tối đa N vòng) hoặc chặn xuất bản.
2. **Tín hiệu độc lập với tầng sinh lỗi.** Verify không dùng chung prob/model với bước sinh artifact (bài học still_reads mù tương quan). Mỗi invariant dùng tín hiệu khác họ: hình học pixel (ink/border), model khác (judge D2, detector vòng 2), sổ sách (object↔region↔render đối ứng).
3. **Đo cả hai phía của mọi đánh đổi.** Mọi invariant sửa được phía này phải đo phía ngược (clamp viền ↔ ghost; dilate ↔ art damage) trên cùng lát — vòng luẩn quẩn số 1 sinh ra vì chỉ đo một phía.
4. **Defect registry là gate ship.** Mọi defect từng bắt được (139 instances census + hard-case mines H4/S0/seed0 + P0 367 ca) trở thành case hồi quy vĩnh viễn. Lưới phải bắt 100% case registry (hoặc ghi rõ case nào ngoài phạm vi + lý do) trước khi ship. Defect mới phát hiện ở chapter bất kỳ → vào registry trong ngày, lưới phải bắt được nó ở lần chạy sau.
5. **Lưới là thước đo GOAT.** Số lần lưới phải can thiệp sửa/chapter là metric chính của độ mạnh model. Model mạnh lên → can thiệp → 0, lưới vẫn ở đó nhưng im lặng. Rescue code bị xoá khi can thiệp của lưới ở tầng đó về 0 bền vững — quyết định xoá dựa trên số can thiệp, không dựa cảm tính.

### 4.2 Invariant theo tầng

| Tầng | Invariant (kiểm được bằng số) | Tín hiệu | Vi phạm → sửa có giới hạn |
|---|---|---|---|
| Detect | **I-D1 Coverage toàn slice:** mọi cụm ink giống glyph trên slice đều thuộc ≥1 frame hoặc có disposition preserve/defer có lý do | Ink-component analysis độc lập với YOLO + judge D2 trên crop vùng chưa phủ | Sinh frame bổ sung cho cụm chưa phủ (1 vòng); vẫn không phủ được → blocker |
| Detect | **I-D2 Không frame giả phá art:** frame được authorize clean phải có glyph evidence (CTD seed hoặc ink glyph-like) | CTD seed + hình học component | Defer frame (không clean), không xoá |
| Mask | **I-M1 Border survival dự báo (TRƯỚC clean):** mask∩border-ink = 0 trên mọi bubble có geometry; bubble không geometry → judge D2 border trên crop. Raw trio: hỏng viền dự báo đúng 37/37 từ mask — đây là invariant rẻ nhất và chắc nhất của lưới | Hình học viền (audit hiện có) + D2 | Re-mask clip theo viền (1 vòng), đo lại cả ghost phía ngược |
| Mask | **I-M2 Glyph coverage:** mọi glyph ink trong frame nằm trong mask (residual ink ngoài mask ≤ ngưỡng), đo bằng ink hình học độc lập với CTD prob. Raw trio: Δghost do mask +10,64 — invariant này là đòn bẩy ghost lớn nhất | Ink components vs mask (họ tín hiệu của verifier v1 nhưng ngưỡng học từ registry) | Re-mask mở rộng theo residual (cơ chế A2 đã chứng minh), tối đa 2 vòng |
| Mask | **I-M3 Mask không tràn art/sign:** mask ngoài vùng glyph+halo ≤ ngưỡng; vùng sign/logo/preserve không bị mask phủ | Hình học + phân loại vùng (judge D2 choice: thoại/sign/SFX/preserve) | Thu mask về glyph core; vùng sign → routing preserve |
| Mask | **I-M4 Halo coverage:** vùng quầng sáng quanh glyph (ink lệch nền yếu trong vành quanh mask) phải nằm trong mask hoặc được ghi nhận là glow-risk. Raw trio: halo coverage hiện 0,078 — invariant này đo trực tiếp điểm gãy lớn nhất | Ink lệch nền trong vành (tín hiệu net mô phỏng đã dùng) | Mở mask vào vành halo có dư ink, cắt viền đồng thời (residual-gated, không mở mù) |
| Clean | **I-C1 Ghost = 0 đọc được:** sau clean, không còn chữ gốc đọc được trong bubble — đo bằng residual ink (số học) + judge D2 leftover trên crop từng bubble | Hai tín hiệu độc lập (pixel + judge) | Re-mask theo residual → re-clean (không re-clean mask cũ), tối đa 2 vòng |
| Clean | **I-C2 Art nguyên vẹn:** ngoài mask, ảnh clean ≈ ảnh gốc (MAE ngoài mask ≈ 0); trong mask, không smudge/gradient lạ trên hộp đen/nền phẳng — judge D2 art-damage trên crop | Pixel diff ngoài mask + judge | Re-clean engine khác / smart-fill đúng loại nền; hộp đen → fill phẳng đen verify bằng histogram |
| Clean | **I-C3 Border survival thực tế ≥ ngưỡng** (sector ≥0,8, surv ≥0,95) đo trên ảnh clean | Audit viền hiện có, chạy trong job | Re-mask clip → re-clean vùng đó |
| Translate | **I-T1 Đối ứng 1-1:** mọi region chữ gốc có đúng 1 object dịch (hoặc disposition preserve/skip có lý do); không object dịch nào thiếu region nguồn | Sổ sách manifest (mở rộng editorial preflight xuống pixel: region từ I-D1) | Dịch bổ sung region thiếu; object thừa → loại |
| Translate | **I-T2 Không nhân đôi:** hai object chồng nhau (IoU>0 hoặc cùng bubble) không chứa text trùng đuôi; không có ≥2 object giống hệt trong 1 trang | Hình học box + text similarity | Gán lại text theo bubble (chia lại), dedup |
| Translate | **I-T3 Chính sách thi hành ở mask, không chỉ ở prompt:** vùng preserve (thing-SFX, sign, credits giữ) không bị mask/clean đụng; vùng thoại không bị preserve | Phân loại vùng I-M3 + kiểm mask∩preserve = 0 | Routing lại vùng |
| Render | **I-R1 Ink trong bubble thật:** ink render nằm trong bubble geometry (hoặc placement được phép khi không có geometry, kèm judge D2 overset trên crop) | Hình học bubble + judge | Re-fit thu nhỏ/re-wrap theo bubble_mask thật |
| Render | **I-R2 Kích thước tương xứng gốc:** cỡ chữ render trong [0,5×, 2×] cỡ glyph gốc của region (chặn cả overset lẫn undersized) | Đo glyph gốc vs font render | Re-fit đổi cỡ |
| Render | **I-R3 Không restore âm thầm:** placement fail không được restore ảnh gốc để lại chữ gốc; fail → blocker có disposition | Sổ sách render status | Re-fit vòng 2 với candidate khác; vẫn fail → blocker |
| Job | **I-J1 Revision nhất quán:** finish chỉ đóng khi mọi trang render_revision ≥ clean_revision và rendered=true; stage count = manifest count | Manifest invariant ở finish | Re-render trang stale tự động trước finish |
| Job | **I-J2 Job sống sót lỗi hạ tầng:** manifest-write fail → retry/degraded (ghi manifest rút gọn), không chết mất dữ liệu dịch | Fault injection test | Retry có giới hạn + checkpoint bản dịch tách khỏi manifest |
| Job | **I-J3 Cổng xuất bản:** chapter chỉ xuất PDF khi mọi invariant pass hoặc blocker được ghi rõ trong report kèm lát vi phạm — không xuất lỗi âm thầm | Tổng hợp invariant | Chặn export, báo blocker |

### 4.3 Vòng sửa có giới hạn

- **Kiểm chứng rồi mới sửa (residual-gated) — bài học đắt nhất của raw trio:** lưới mô phỏng mở mask mù gây Δghost flat +20,86 (LaMa tái sinh nét chữ trên bubble đã sạch). Mọi hành động mở mask/re-clean chỉ được kích hoạt khi invariant đo được vi phạm trên output hiện tại (dư ink thật, mask∩viền thật), không sửa phòng ngừa.
- Mỗi invariant vi phạm → đúng 1 hành động sửa xác định (re-mask clip, re-mask residual, re-clean, re-fit, dịch bổ sung), tối đa **2 vòng/invariant/lát**. Hết vòng → blocker (lát bị đánh dấu, chapter xuất kèm báo cáo blocker hoặc chặn tuỳ mức — không bao giờ âm thầm).
- Mọi lần sửa đều đo lại **cả invariant đích lẫn invariant đối nghịch** (I-M1↔I-C1, I-M2↔I-M3, I-R1↔I-R2). Sửa làm invariant đối nghịch vỡ → vòng sửa bị huỷ, escalate blocker.
- Ngân sách: lưới chạy trong job, chi phí mục tiêu ≤ +25% wall-time/chapter (cổng A2 từng fail ở +95–292% vì hunt chạy mọi box; lưới mới gate theo tín hiệu rẻ trước: hình học pixel → chỉ vùng nghi ngờ mới gọi judge/model vòng 2).

### 4.4 Defect registry

- Nguồn: 139 instances census (mỗi instance = 1 case: lát + box + invariant kỳ vọng bắt), P0 lock 367 ca, hard-case mines (H4, S0 disagreement 1.131 cluster, seed0 split, vòng 4: 223 ca), Wudang 41 defect còn lại khi có decomposition.
- Mỗi case ghi: chapter/lát/box, defect class (ID census), invariant phải bắt, ground truth (eye-confirmed hoặc audit-confirmed).
- Gate ship của lưới: recall = 100% trên case thuộc phạm vi invariant đã triển khai; precision đo trên lát sạch (FP rate ghi rõ). Case mới từ chapter tương lai vào registry trước khi fix được tính là xong.

## 5. Kế hoạch triển khai theo giai đoạn

| Giai đoạn | Nội dung | Đầu ra + gate | Chi phí ước tính |
|---|---|---|---|
| G0 | Raw trio benchmark — **xong** (run `49722252987`) | Lát sạch thô 9,94% P0 / 27,81% chapter; điểm gãy: mask coverage + chuỗi viền ở tầng mask; rescue +4,46pp CI chứa 0 | — |
| G1 | Prototype lưới residual-gated trên rig raw-trio sẵn có (chỉ thay `build_fix_mask`): invariant I-M1/I-M4/I-M2 trước clean + I-C1/C3 sau clean, sửa chỉ khi đo vi phạm | Precision/recall từng invariant trên registry; gate: bắt ≥ lưới mù (32/283 P0, 59/282 chapter) mà Δghost flat ≈ 0 (không tái sinh chữ); slice-clean vượt cả thô lẫn app có CI | 1 leg GitHub trên rig sẵn |
| G2 | Mở rộng invariant offline: I-D1, I-M3, I-C2, I-T1/T2, I-R1/R2 trên output 7 chapter census + registry đầy đủ | Recall ≥95% case registry trong phạm vi, FP ghi rõ; wall-time/lát đo thật | Đo offline, không sửa app |
| G3 | Tích hợp vào app job: invariant chạy trong job, blocker thay xuất lỗi âm thầm; I-J1/J2/J3 | Chapter thật chạy qua lưới: defect lọt = 0 trên registry, can thiệp/chapter đo được | Sửa app (leg riêng, cần lệnh) |
| G4 | Xoá rescue theo số can thiệp: tầng nào can thiệp → 0 bền vững qua ≥3 chapter đa dạng thì xoá rescue tầng đó. Raw trio cho thấy rescue hiện tại không thắng thô — ứng viên xoá/đóng băng mở rộng ngay từ G3 | Mỗi lần xoá qua ablation gate như F2 | Theo số đo |

## 6. OPEN items

- **Lưới residual-gated chưa đo** — rig raw-trio sẵn sàng, chỉ thay `build_fix_mask`. Đây là phép đo quyết định tiếp theo (G1).
- **Oracle thân chữ SFX** chưa có: 89 ca SFX "lama_prior" là cận trên lỗi LaMa / cận dưới lỗi coverage; cần oracle thân chữ để tách dứt điểm đầu tư vào CTD-data hay LaMa.
- **Manga routing caveat:** Aoashi/Moonlight đo bằng Kiuyha manhwa nextleg; production route `kiuyha-manga-yolo26s` — số manga gồm khác biệt routing, cần đo lại bằng route đúng trước khi chốt invariant tầng detect cho manga.
- Wudang 41 defect chưa decomposition → chưa vào registry được.
- Aoashi A2/A3, Moonlight #3 (かよちゃん vs かまぼこちゃん), Villainous lát 43 cơ chế downstream — cần soi ảnh gốc để chốt ground truth registry.
- Villainous/Kunon chapter không paired app được (data processed mất) — cần rerun + quyết định user nếu muốn số app đầy đủ.
- Judge D2 chi phí ~4,2s/lát (3 câu) — cần đo chi phí khi gate theo vùng nghi ngờ thay vì mọi lát; ngưỡng border cho ca viền mỏng phải dựa audit số học, judge chỉ phủ ca thảm họa (đã đo mục 2).
- I-D1 (coverage toàn slice) là invariant khó nhất: cần đo precision của ink-component analysis trên art/screentone trước khi tin.
- Gate đỏ có từ trước ngoài phạm vi leg này: Release gate fail trên commit lama-d6 (`49715015571`), `ctd-aft-precision-train` fail 0s không log — thuộc D6 leg, ghi nhận để không lẫn với số raw trio.

## Nguồn

- `census.md`, `existing-net.md` (cùng thư mục), `measure/judge_d2_star.json`
- `~/workspace/bubble-border-fix-20261216/scans/` + `scans-1214/ADDENDUM.md` + `gate/gate3.json`, `gate_extended.json`
- `~/workspace/harness-research-20261215/` (4 vòng), `~/workspace/p0-eval-lock-20261215/`
- `~/memory/topics/manga-pipeline.md`

---

# Phụ lục — Toàn văn các file nghiên cứu

Ba file nghiên cứu nền được gộp nguyên văn vào đây (tiêu đề đã hạ một cấp để giữ cấu trúc): A. Census lỗi · B. Kiểm kê lưới hiện có · C. Raw trio benchmark.


---

## Phụ lục A — Census lỗi (census.md)

## CENSUS LỖI — Manga Translator (kiểm kê defect, 2026-12-16)

Phạm vi: chỉ nghiên cứu từ các nguồn được giao, không sửa code. Mọi số dưới đây trích từ bản gốc các scan/report; chỗ nguồn tự mâu thuẫn hoặc bị vòng kiểm chứng sau đính chính đều ghi rõ.

### 0. Phương pháp đếm và giới hạn bằng chứng

- **Đơn vị đếm chính (primary instance):** 1 dòng defect trong scan/report = 1 instance, gán cho **một** class gốc (tầng sinh lỗi chính) để tổng cộng được. Một dòng có thể mang nhiều triệu chứng (ví dụ vừa ăn viền vừa overset) — triệu chứng phụ ghi ở cột "đóng góp" và ở mục tally triệu chứng (mục 4), **không cộng trùng** vào tổng chính.
- **Mẫu số:** ghi theo từng chapter (lát/trang, box/object, vùng đã dịch) đúng số trong nguồn. Không có mẫu số chung cho mọi class vì nhiều class chỉ đo được ở tầng gate (Kiuyha/CTD rig) — các số gate để riêng ở mục 5.
- **Hai lớp bằng chứng:** quét vòng 1 (2026-12-16) là eye-check full-res từng lát (Star 74/74, MLR 57/57, Aoashi 19/19 + 28 crop, Moonlight 17/17 + 26 crop). ADDENDUM vòng 2 (1214) **không có pixel** (0/74 Star, 0/57 MLR, 0/19 Aoashi, 0/17 Moonlight được xác nhận thị giác) — chỉ đối chiếu artifact (manifest/audit/QA/gate). Vì vậy ADDENDUM dùng để đính chính nhãn/mức và bổ sung defect có số audit, không dùng để phủ định defect thị giác của vòng 1.
- **Đính chính đã áp dụng vào census này:**
- Star: defect "trùng/chia sai HAHAHAHA" nằm ở **slice 41**, không phải 42 (key42 rỗng); câu "CHÚ ƠI!" thuộc **slice 66**, không phải 68; slice 23 nâng từ Nhẹ lên Trung–Nặng (survival 0.523); slice 24/35/69 **mâu thuẫn audit hiện tại** (survival 1.0) — giữ trong tổng scan-claimed nhưng tách khỏi tổng audit-confirmed.
- MLR: nhân đôi thật ở **lát 53**; lát 54 trong báo cáo cũ hiện sạch (2 residue rect là false positive).
- Moonlight: mảnh EN trang 4 là **"FOR 50 YEARS."** (không phải 60); claim "dịch sai KAMABOKO-CHAN" bị ADDENDUM phản bác một phần — OCR nguồn trong manifest là かまぼこちゃん, nên nếu sai thì là lỗi OCR/vision thượng nguồn, chưa chốt được khi chưa soi ảnh gốc p2. Hai defect #1/#2 đã bị đội sửa sau scan (manifest đổi thành `PHÁ HỦY!` / title `ĐIỀU 12⑥ KAYO-CHAN`).
- Nguồn tự mâu thuẫn nhỏ: Villainous ghi "12 blocker" nhưng liệt kê 10 trang `post_inpaint_text_residue` + 4 trang `residue_left` = 14 lượt trang; Moonlight ghi "ghost JP hộp đen 7 vùng" nhưng liệt kê 8 mã (#7, #9, #15, #21, #22, #24, #26, #37). Census trích cả hai con số và dùng số liệt kê được.

### 1. Mẫu số — 7 chapter có quét thị giác đầy đủ + 1 chapter mất dữ liệu

| Chapter | Ngày chạy | Lát/trang | Box / object | Vùng đã dịch | Nguồn số |
|---|---|---:|---|---:|---|
| Kunon ch.31 (manga B/W) | 2026-12-14 | 21 trang | 157 box / 154 object giữ lại | 144 | showcase-manga REPORT |
| Villainous Empress ch.6 (manhwa) | 2026-12-15 (chạy lại) | 55 lát | — | 117 (9 sửa L5) | showcase-20261214 REPORT |
| Busybody Girl ch.29 (manga, Hayai vs LaMa paired) | 2026-12-15 | 10 trang | 114 object | 98 (Hayai) / 95 (LaMa) | showcase-hayai REPORT |
| Max Level Returner ch.117 (manhwa) | 2026-12-15 | 57 lát | — | 42 (148 item L1) | chapter-random REPORT + scan |
| Moonlight Act ch.50 (manga B/W) | 2026-12-15 | 17 trang | — | 107 (122 item L1) | chapter-random REPORT + scan |
| Aoashi ch.404 (manga B/W) | 2026-12-15→16 | 19 lát | 124 box / 123 object | 93 | chapter-overnight REPORT + scan |
| Star of a Supreme Ruler ch.27 (manhwa/webtoon) | 2026-12-15→16 | 74 lát | 112 box / 111 object | 84 | chapter-overnight REPORT + scan |
| **Tổng mẫu quét thị giác** | | **253 lát/trang** | | | |
| The King's Avatar ch.1 (Qwen4) | 2026-12-15 | 58 lát | — | 111 (job chết ở render, dữ liệu bị xóa) | showcase-qwen4 REPORT — **không census thị giác được**, chỉ đếm ở tầng app-logic |

Ngoài mẫu trên: Wudang ch.1 có số tổng hợp lịch sử (defect 158→41 sau 2 vòng fix, lost dialogue 19+→7, 22 "miss" là code gate không phải Kiuyha — manga-pipeline.md) nhưng nguồn được giao không có mẫu số/decomposition, nên để ở mục 8, không cộng vào tổng chính. Các rig gate (Wudang 102 slice, ch124 46 slice, 604 box/4 chapter, eval 331 thoại, P0 367 case) ở mục 5.

### 2. Tổng instances đếm được

**139 primary instances** trên 253 lát/trang của 7 chapter = 138 instance thị giác của 5 tầng model/render (137 đã xác nhận + 1 OPEN của ADDENDUM) + 1 instance render-loss cấp chapter (Busybody trang 7, mục A01). Các occurrence tầng app-logic còn lại (lần job chết/kẹt) đếm riêng ở mục 3.6 theo đơn vị lần-xảy-ra, không cộng chung vào 139.

| Chapter | Instances | /lát-trang | Nặng nhất |
|---|---:|---:|---|
| Moonlight Act ch.50 | 40 (Nặng 11, Trung 15, Nhẹ 14) | 2.35/trang | 0/17 trang sạch tuyệt đối; 7 trang có defect nặng (1,2,4,10,14,15,16) |
| Aoashi ch.404 | 21 (+1 OPEN `DEMIAN CANT!!`) | 1.11/lát | Nặng 5 (S17 ghost, S18 scoreboard, S19 ×3); chỉ 5/19 lát sạch hoàn toàn |
| Star ch.27 | 33 (30 audit-confirmed + 3 tranh chấp audit) | 0.45/lát | 4 bubble mất hẳn (lát 2, 49, 67, 68) |
| Kunon ch.31 | 12 | 0.57/trang | 2 sót EN thật (p10, p17), lost dialogue 0 |
| MLR ch.117 | 12 (trên 12 lát; 45 lát sạch) | 0.21/lát | Viền ăn lát 17/33 mức Cao, nhân đôi lát 53 mức Cao |
| Villainous ch.6 | 11 eye-confirmed (job flag 12 blocker residue, phần lớn dưới ngưỡng đọc được) | 0.20/lát | 1 cụm mất thoại thật (lát 43) |
| Busybody ch.29 | 9 duy nhất theo chapter (render-loss tái hiện 2/2 job) | 0.90/trang | Trang 7 mất render: 11 object đã dịch không tới người đọc |
| **Tổng** | **139** | **0.55/lát-trang** | |

Lưu ý mật độ không so trực tiếp được giữa các chapter: Moonlight/Aoashi được quét crop sâu từng vùng nghi ngờ, Villainous/Kunon là QA showcase (eye-check sheet + crop chọn lọc), nên chapter quét sâu hơn sẽ lộ nhiều defect nhẹ hơn. So sánh công bằng nhất là các class nặng (mất thoại, mất bubble, ghost đọc được, render-loss) — các class này đều được mọi đợt QA chủ đích tìm.

### 3. Bảng census theo tầng sinh lỗi

38 class: Kiuyha detect 6 · CTD mask 7 · LaMa/Hayai clean 6 · Translate LLM 6 · Render 6 · App-logic/job 7. Cột "Primary" cộng được thành 139; cột "Đóng góp/đo ở gate" là số chồng lấn, không cộng.

#### 3.1 Kiuyha detect (tìm khung, không tìm chữ)

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| D01 | Miss hẳn khung/bubble nhỏ, sát mép → chữ gốc sót nguyên, không có object | 2 | Moonlight #31 "BUT," (không có box trong manifest), #20 "AH?" (không có object) — ADDENDUM xác nhận vắng object toàn chapter | Gate e2e: lost dialogue **14/331** (nextleg+F2) vs 17/331 (dm5s2+F2); scratch 87–100/331. Villainous lát 43 nghi rớt downstream chứ không phải miss detect (vòng 4 tái tạo clean sạch) |
| D02 | False box / box giả (art, speed-line, cận cảnh mắt thành khung chữ) | 0 primary chapter | — | Seed0 split: **11/18 ca seed0 là box Kiuyha giả**, chỉ 2 mất chữ thật, 5 tương phản thấp (harness vòng 2). H4 vòng 4: FP là speed-lines + credit/edge marks; precision eye ch124 0.417, Villainous 0/2. Aoashi S10 vùng deferred [266,223,550,429] là cận cảnh mắt, không có chữ |
| D03 | Hình học box sai: quá rộng vượt viền, quá hẹp cắt dòng, chồng nhau ở double-bubble, tách mảnh logo | 0 primary (gán xuống tầng biểu hiện) | — | Đóng góp trực tiếp: Moonlight #5 box phủ nửa bubble; Aoashi #1 mask cắt ngang dòng 3; MLR lát 53 hai box chồng nhau cho 1 double-bubble; Star slice 41 ba object/2 bubble; Busybody "much, everyone!" box chỉ phủ dòng 1/2; MLR lát 5 logo tách "Max"/"Level"/"117"/"11". Post-detector: k2dark-s2 phủ 6/6 gate Wudang ở rig detect nhưng chapter có 0 box — một phần "miss" nằm ở filtering/join sau detector |
| D04 | SFX ↔ shout phân loại sai ở tầng box (SFX thành thoại; shout bị skip) | 2 | MLR lát 22 (chữ bịa "A...!" trong glyph ㅇ của 아), lát 43 (blob "BỐP!" đè glyph 우) | Đóng góp: Moonlight #34 SFX かよちゃん bị coi là text rồi xóa; Aoashi S19 SFX "!!" bị xóa trái chính sách preserve; Busybody ドン ×2 detection skip. SFX rule V4 (2026-12-03): shout có speaker thì dịch, thing-sound mới skip — cả hai chiều đều vi phạm trong mẫu |
| D05 | Sign/logo/graphic bị detect thành text → mask xóa → render chữ phẳng thay thế | 7 | MLR 2 (lát 5 logo chồng lớp, lát 56 logo tẩy dở); Aoashi 4 (S18 scoreboard "ESP 95:02", S15 crest áo → "SERION 1", S10 banner "RNATIONAL CUP" mất chữ E, S10 boards ALKASS phối cảnh bị xóa); Villainous 1 (title bìa chồng logo) | Cộng thêm ở tầng mask/clean: Moonlight title p1/p2, Aoashi S15 screen graphic. Mẫu số: mọi chapter có sign/logo lớn đều dính (5/7 chapter có title/sign defect) |
| D06 | Stratum chữ nhỏ/đơn lẻ/tương phản thấp | 0 primary chapter | — | Gate: stratum single/small **0/13 ở cả hai arm** scratch lẫn production; single-char detection "anchor-blind", fix ở box-stage không phải data. Seed0: 5/18 ca low-contrast |

#### 3.2 CTD mask (vẽ mask trong khung)

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| M01 | Mask auto tràn viền bubble (rim guard tắt ở manhwa hoặc bị reject) → viền/gai/đuôi bubble bị clean lấp mất | **27** | Star 19 bubble (survival 0.412–0.992; lát 24 audit gốc ghi rim guard reject inside_share 0.669); MLR 4 (17, 28, 33, 50 — đều bubble shout); Moonlight 2 (#8, #32); Aoashi 1 (S19, kèm wash art mặt/cỏ); Villainous 1 (lát 31 viền vỡ còn mảnh outline) | Triệu chứng viền tổng: 34 bubble (gồm M02) trên **21/74 lát Star (28.4%)**, 4/57 MLR (7.0%), 5/7 chapter dính — cả manga B/W cũng dính, không riêng manhwa. Quy tắc pipeline đã có từ trước: "Mask only the text region, not the bubble border" |
| M02 | Manual mask hình chữ nhật phủ cả bubble | 6 | Star: lát 2 (survival 0.206), 49 (0.066), 51 (0.545), 68 ×3 box manual (0.528/0.981/0.998) — 4 ca mất viền nặng nhất đều `manual=true` | Cơ chế B trong scan Star; ADDENDUM xác nhận bằng audit. MLR không có manual mask nào (find = 0 file) mà vẫn ăn viền → M01 là bệnh gốc, M02 là khuếch đại |
| M03 | Mask hụt coverage glyph/dòng: cắt ngang dòng, phủ nửa bubble, sót chân chữ/dấu/chấm mực | 10 | Moonlight 4 (#5 nửa bubble, #14/#15 cột JP ngoài dải mask, #39 sót "…"); Aoashi 2 (#1 chân chữ dòng 3, #21 eo bubble); Kunon 1 (p17 chữ tay cursive trong hộp thư); Busybody 3 ("much, everyone!" + 2 đuôi margin) | Đây là gốc của phần lớn ghost đọc được (CL01 triệu chứng ≈33 vùng, mục 4). H4 vòng 3: re-clean bằng LaMa cùng mask làm ghost **+0.45** (helped 4/hurt 14) — đổi engine không sửa được mask hụt |
| M04 | Mask hụt halo/glow: phủ glyph core, quầng sáng nằm ngoài mask → ghost-glow | 1 primary chapter (MLR lát 13 vệt nâu quanh "Giáp Lưỡi Kiếm") | MLR 1 | Đo ở gate là chính: P0 oracle-mask (62 case, 61 usable) — Wudang ghost −8.90 (−34.7%) khi dùng oracle mask, ch124 helped 12/13; uniform dilation chỉ −3.31 (CI chứa 0) → **hình dạng mask là đòn bẩy, không phải LaMa prior**. DM10G (dilation radius 10 + brightness guard) B/W paired 31 trang: ghost 6.55→5.64, fringe 10.01→8.43 — cải thiện nhỏ, không diệt |
| M05 | Mask thừa phủ art/sign/SFX/title/links (overmask vùng không phải thoại) | 2 | Moonlight #34 (SFX lớn bị xóa thành khoảng trắng); Aoashi S15 (score bug + logo màn hình bị xóa không khôi phục) | Đóng góp rộng: mọi ca D05 đều đi qua M05; MLR lát 1 mask chạy trên 4 box links; Moonlight #3 mask title quá rộng xóa chân + rain lines |
| M06 | Mask hụt trên nền đen/hộp đen (coverage bệnh P0 trên nền đen) | 3 | Moonlight #7, #22, #26 (ghost JP trong hộp đen) | Triệu chứng hộp đen Moonlight: 8 vùng ghost JP (#7,9,15,21,22,24,26,37) + 2 hộp EN nguyên (#35); Aoashi S18 scoreboard + S19 hộp đen smudge. Hộp đen là stratum lặp lại nặng nhất của manga B/W |
| M07 | SFX pixel coverage sụp (mask SFX yếu) | 0 primary chapter | — | Gate: SFX pixel coverage **0.218** (sàn chấp nhận ≥0.40–0.42); gốc: data-mix/gradient dominance (synth glow dễ chiếm 31.5% data). Distill-rescue FAIL 3/3 seed, app-stage retention khi tắt rescue **1/29**; D6 real-only arm sụp: glow IoU 0.033 vs champion 0.239, retention 0.31 vs 0.59 |

#### 3.3 LaMa / Hayai clean

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| CL01 | Ghost/residue **đọc được thành chữ gốc** sau clean (triệu chứng; gốc chủ yếu M03/M04/D01) | 1 primary (Star lát 37 "HAHAHAHA~!" vùng object rỗng) | Star 1 | Tally triệu chứng (không cộng): Moonlight 9 vùng chữ gốc sót + 8 vùng ghost JP hộp đen; Aoashi 7 ghost; Kunon 2 EN sót thật; Villainous cụm lát 43; Busybody 3 cụm EN; MLR 0 ghost đọc được trong bubble; Star 0 ngoài các mục đã liệt kê. Tổng triệu chứng ≈33 vùng |
| CL02 | Ghost mờ / retained ink / smudge không đọc thành chữ | 6 | Kunon 5 bubble vệt xám mờ (p5,8,9,10,16) + 1 vòng mờ p0 | Villainous: 12 blocker residue của job, eye-check thấy phần lớn nằm dưới chữ Việt không đọc được — chỉ 2 vết rõ (43, 31). Busybody: 11 residue rect đều không còn chữ đọc được. Đây là class mà metric app báo nhiều nhất nhưng mắt đọc ít nhất — ngược với CL01 |
| CL03 | Hộp đen bị LaMa lấp thành gradient/blob xám, mất hình hộp, chữ trắng trên nền sáng khó đọc | 5 | Moonlight #9, #12, #21, #24, #37 (blob xóa cả mặt trăng/tóc ở #37) | Chỉ Moonlight có hộp narration đen chồng art phức tạp ở mật độ cao (≥8 hộp/chapter) — class này là bệnh theo stratum nền, không phải theo chapter |
| CL04 | Art damage ngoài chữ: wash trắng, smudge, speed-line/rain-line nhòe, screentone vỡ cục bộ | 5 | Busybody Hayai smudge 3 (1 lớn panel SFX trang 1: chroma>25 Hayai 0.56% vs LaMa/orig 0.08% = 7×; 2 nhỏ); Moonlight #3 (vệt xám-trắng xóa chân + rain lines); MLR lát 4 (vệt trắng chạm glyph 다) | Screentone vỡ **diện rộng: 0** ở mọi chapter (Moonlight diff ngoài region MAE ≈0.00 ở 15/17 trang; Kunon PASS; Aoashi tone nguyên) — hỏng art chỉ cục bộ trong vùng mask ăn vào art. Hayai outside-mask MAE cao hơn LaMa 10/10 trang Busybody |
| CL05 | Clean chạy trên box dịch rỗng/skip → xóa mực không render lại (wipe nội dung lẽ ra giữ) | 2 | MLR lát 1: 4 hộp links credits bị tẩy trắng (4 box translation rỗng nhưng mask/clean vẫn chạy — khớp đúng 4 residue rect app báo); Aoashi S19: SFX "!!" bị xóa không có object tương ứng | Cơ chế: skip ở tầng dịch không tắt clean ở tầng mask. Cùng họ: Aoashi S15 screen graphic, Moonlight #34/#36 SFX xóa dở |
| CL06 | Tẩy dở title/logo: clean ăn một phần, residue đọc được, render đè lên | 1 | Moonlight #1 (title 第12条⑥かよちゃん residue JP+EN) | Đóng góp: MLR lát 5/56, Moonlight #3 (⑥ nhân đôi đè residue), Villainous bìa. Title/logo là vùng duy nhất mà cả 3 tầng D05→M05→CL06→R06 nối nhau thành chuỗi |

#### 3.4 Translate LLM

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| T01 | Mất thoại / dịch thiếu ý (region có nhưng dịch rỗng hoặc thiếu mảnh) | 3 (2 + 1 OPEN) | Villainous lát 43: bubble "SURELY YOU DON'T THINK I PLAN TO HURT YOU?" nguyên EN + mảnh "…SHARING LIKE THAT?" — lost-dialogue duy nhất của chapter (1/117 vùng); Moonlight #35: 2 hộp đen "THROUGH THE WINDOW."/"I SAW THEM," object rỗng 801,84–988,742; Aoashi A1 OPEN: S3 `DEMIAN CANT!!` source=translation Latin (có thể là tên riêng — chưa chốt) | Triệu chứng mất thoại toàn mẫu: Villainous 1 cụm; Moonlight 4 vùng (#5 thiếu "50 năm", #20, #31, #35 — trong đó #20/#31 gốc ở D01); Busybody 11 object mất ở tầng render (A01) chứ không ở dịch. Kunon/MLR/Star/Aoashi: 0 mất thoại hội thoại theo eye-check. Metric `lost_dialogue` của app báo 0 ở cả Moonlight lẫn Aoashi — xem A06 |
| T02 | Dịch sai nghĩa/tên | 2 | Kunon: "công tước Kunon" (gốc bá tước/count) p19; "Khoa Đêm" (gốc Knight Course, glossary có cả hai, OCR/LLM chọn nhầm) p19 | Moonlight "KAMABOKO-CHAN" bị ADDENDUM xếp FALSE-POSITIVE khả năng cao (OCR nguồn かまぼこちゃん) — không đếm. Không chapter nào khác phát hiện dịch sai bằng mắt (MLR/Star ghi 0) |
| T03 | Chia/gán text sai bubble (double-bubble chia đuôi, title gộp vào bubble thoại, gán thùy RTL) | 4 | Star slice 41 (bubble trên chứa cả "HAHAHAHA~!", dưới lặp "LẠI NỮA! HAHAHAHA~!"); MLR lát 53 (trên chứa trọn câu, dưới lặp đuôi "CHÍNH LÀ LÒNG THƯƠNG XÓT…"); Moonlight #2 (title "ĐIỀU 12" nhồi vào bubble "DES-TROY!"), #29 (hai thùy đúng RTL gốc nhưng VI dễ đọc ngược) | Triệu chứng nhân đôi/trùng lặp tổng: 4 ca (Star 41, MLR 53, Moonlight #36, Kunon p10 restore+render) — mỗi chapter manhwa/manga đều có ≥1 |
| T04 | Chính sách SFX không nhất quán: EN SFX sót, shout bị skip, thing-sound bị xử lý ngược | 11 | Villainous ~8 (KNOCK, CLICK, SMILE, GRIEF!, WIPE, SUCK!, SWOOSH, STARTLED); Star 2 ("Clang..." lát 19, 70); Moonlight 1 ("*CLOSES*" caption bị skip) | Aoashi: 21 vùng SFX JP preserve trên 10/19 lát (chính sách giữ — không tính defect, trừ "!!" bị xóa ở CL05); MLR/Star SFX Hàn giữ đúng thing-sound toàn chapter. V4 chưa phủ emotion-SFX không có speaker rõ |
| T05 | Credits/title/scanlator/junk chưa dịch (khoảng trống chính sách, không phải model fail) | 5 | Star lát 0 credits + lát 73 thẻ tuyển dụng; Moonlight #13 chú thích scanlator; Aoashi S1 credits (7 preserve region, 0 translated — có chủ đích); Busybody trang 9 scanlator notes dịch một phần lộn xộn | Mọi chapter đều có ≥1 trang credits/junk giữ EN (Villainous bìa + NOTICE, MLR lát 57 thẻ Asura, Star watermark ASURASCANS.COM nhiều lát — OPEN không sửa hàng loạt) |
| T06 | Artifact dấu câu/gạch nối khi dịch | 2 | Aoashi S5 giữ gạch nối "AKU-TSU" khi đã gộp dòng; S13 thừa 3 dấu chấm "AKUTSU......!!" | Mức nhẹ; chỉ Aoashi ghi nhận vì scan soi tới mức này |

#### 3.5 Render

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| R01 | Overset: chữ quá khổ/tràn bubble/đè art/chạm viền | 9 | Moonlight 4 (#17 biển tràn hai phía, #19 tràn ngang đè screentone/nhà — ghi rõ "render không wrap theo bubble_mask", #25 đè mặt/tay, #30 đè speed lines); Aoashi 3 (S19 "Một ngón tay…" font ~3× gốc, "VỪA NÃY," phẩy chạm viền/art, S17 chạm viền gai); Star 2 (lát 51 tràn đáy, lát 53 khối chữ chạm viền) | Triệu chứng overset còn ở MLR 53 (gán T03), Aoashi S19 bubble trái (gán M01), Moonlight #32/#37 (gán M01/CL03). Cả hai chiều fit đều hỏng (R01 + R02 = 19 primary) → fit không neo theo hình học bubble thật |
| R02 | Undersized/clip: chữ tí hon trong bubble lớn, cắt mép, gần không đọc được | 10 | Moonlight 9 (#4,6,11,18,23,27,28,33,38 — "KAYOOOOOO!!" shout lớn thành tí hon); Aoashi 1 (S3 "CHẠY ĐI!" nhỏ lệch phải trong bubble rộng) | Moonlight là chapter duy nhất có undersized hàng loạt (9/107 vùng ≈8.4%) — manga B/W với bubble shout lớn + narration hộp đen là stratum phơi bày class này |
| R03 | Sai vị trí/căn lệch: lệch phải, sai badge, ticker sai dạng, chữ nhỏ lệch trong hộp | 7 | Aoashi 5 (S15 "TRỰC TIẾP" giữa màn hình thay vì badge góc, ticker dọc ngoài mép màn hình, S6 dồn phải sát viền, S19 hộp đen lệch phải nửa trái trống, banner cuối lệch phải); Kunon 2 (p4 hai khối narration sát nhau chạm nét cây, p13 "NHƯNG…" lệch đáy bubble) | Kunon p4 là lỗi layout duy nhất job báo; RTL của Kunon PASS toàn chapter nên R03 ở Kunon là căn lề, không phải thứ tự đọc |
| R04 | Text nhân đôi khi render (nhiều object chồng cùng một câu) | 1 primary | Moonlight #36: 3 object `DAMMIT`→"KHỐN NẠN" chồng nhau sai cỡ/vị trí + SFX JP trùng nghĩa | Triệu chứng trùng lặp: Star 41 + MLR 53 (gán T03 vì gốc ở chia/gán), Kunon p10 (gán R05). Không có gate dedup nào bắt được 3 object giống hệt nhau trong cùng một trang |
| R05 | Restore/skip-on-overset: placement fail → app khôi phục ảnh gốc hoặc bỏ render, để lại chữ gốc/mờ | 2 | Kunon p10: region `placement_overset` → restore gốc "HONESTLY," + bản dịch render ngay dưới (blocker editorial duy nhất của job); Busybody trang 6: chat bubble `below_readable_floor` + `placement_overset` → giữ gốc, bong bóng mờ không đọc được | Đây là cơ chế biến lỗi fit (R01) thành lỗi sót chữ gốc (CL01) — hai class nối nhau. Kunon p10 được ghi là "bệnh cũ của stack" ngay trong showcase đầu tiên |
| R06 | Font/style không khớp: font lệch hệ, glyph Đ gạch dài, chữ phẳng thay logo kim loại/phối cảnh | 2 primary | Moonlight #10 (font Bangers lệch hệ), #40 (font `dialogue.mac-dinh-3` chữ Đ crossbar dài trông như gạch ngang ở cỡ nhỏ — toàn chapter) | Đóng góp: MLR lát 5 số "117" đổi style viết tay, lát 56 chữ thường thay logo kim loại; Aoashi "SERION 1"/"RNATIONAL CUP"/ALKASS phẳng lệch phối cảnh (gán D05). Zero-font render (2026-12-15) là hướng thay thế đã test ngoài app, chưa tích hợp |

#### 3.6 App-logic / job (đơn vị: lần xảy ra, không cộng vào 139)

| ID | Class | Occurrence đếm được | Bằng chứng |
|---|---|---:|---|
| A01 | **Re-clean sau render làm render mất hiệu lực, finish không render lại** (render-loss / render-close kẹt) | **5 job-occurrence / 3 chapter** | Busybody p7: tái hiện **2/2 job** (Hayai clean_rev 4 > render_rev 1; LaMa 3 > 1) — 11 object đã dịch mất khỏi output, API 409. Chapter-random Asura (MLR): trang 0/9 bị skipped + clean_revision lệch → export 409, phải unskip + process + render tay; report ghi "cùng họ lỗi mất trang 7 ở Busybody". Overnight Star: job `ea4acafb` finish pending >20 phút, job `c73060fa` render 73/73 done nhưng finish pending từ 05:43 — manifest trang 0 `render_revision=2` nhưng `rendered=false`, stage đếm 73/73 trong khi manifest có 74 trang nên không bao giờ đóng; PDF phải ghép từ PNG trên đĩa. Cả 2 job dài của Star đều kẹt cùng trạng thái |
| A02 | Manifest-write fatal, không retry/degraded mode | 3 job chết trực tiếp | Qwen4 job `fd9f4fb1` chết ở render khi ghi `manifest.lock` Errno 122 → dữ liệu 111 vùng sau đó bị xóa trong đợt dọn đĩa, không khôi phục được (chapter thay thế `4f7de09f` có 0 bản dịch). Asura job đầu chết ở translate vì manifest backup write (6MB). MangaDex job chết ở render 5/17 cùng quota |
| A03 | Render crash | 1 (đã fix) | `POST /api/render/chapter` TypeError `group_indices(pages_list)` thiếu tham số `index` (export.py:497) trên main `ffe8e48d7`; fix `46a8f2bd8`, tests 20/20 — lỗi app duy nhất trong mẫu đã được fix và push |
| A04 | Job record mất / export fail khi trang stale | 4 | Star job 1 (`2d194ea3`) + job 2 (`ea4acafb`) mất record sau SIGTERM server/coordinator (API 404 sau restart); export `force=true` re-render trang stale chết Errno 122 → HTTP 500; Villainous job 1 runtime restart giết server+relay ở render 37/55 (resume khôi phục sạch); MLR server OOM-kill 1 lần (exit 137) |
| A05 | Quota file-count VM (~503k files, Errno 122 dù còn 43GB trống) giết job | ≥7 lần nổ | Hayai job đầu chết clean 10/10; Qwen4 ×2 job; Asura translate; MangaDex render; Aoashi job đầu chết ở clean 01:16 (workspace 490,003 files); Star export 06:4x. Dọn 490,003→419,820 files (giải phóng 70,183) rồi quota **quay lại cùng đêm** khi file count leo lại |
| A06 | **QA/gate mù điểm**: metric báo sạch trong khi quét sâu tìm thấy defect | 4 chapter bị overturn | Moonlight: QA cũ `lost_dialogue 0` → scan tìm 4 vùng thoại/narration EN sót (ADDENDUM xác nhận vắng object). Aoashi: QA residue **1** → scan 21 defect. MLR: QA đầu 6 nhóm defect → scan 12 (thêm viền 28/50, nhân đôi thật ở 53 không phải 54). Star: QA residue 17 → scan 25 bubble viền + 8 defect khác. Cơ chế mù: `lost_dialogue` đếm object có OCR mà dịch rỗng — bubble bị detector miss không có object nên vô hình với metric. Gate3 sửa viền: chỉ 19 dòng/~15 lát, thiếu slice 67 (ghost risk 0.159) và toàn bộ 66/41/23/20/31/14/28; ghost_new tăng sau fix ở slice 32 (0.003→0.163), 34 (0.01→0.067), 67 (0→0.159) — gate đo survival mà không đo ghost trên ảnh render cuối |
| A07 | Lane/relay/coordinator ops | 5 sự cố | 95× HTTP 429 (1214-free giới hạn concurrency, app 4 worker song song) giết job Asura đầu — relay serialize + retry 429/5xx + normalize `reasoning_effort` mới hết; surrogate credential wiring thẳng vào pinned transport → 401 (3 job Villainous đầu dịch 0 vùng); coordinator trần poll 90 phút phân loại nhầm job Star đang chạy thành timeout → chuyển lane GLM nhầm lúc 04:36:31 (1214-free không chết: 79/97 request 200 trong window); picker MangaDex hỏng User-Agent; relay window Star job1: 55/67 request 200 |

### 4. Tally triệu chứng chéo (không cộng trùng — để thấy class nào người đọc thật sự gặp)

| Triệu chứng người đọc gặp | Số vùng/lát | Chapter |
|---|---:|---|
| Viền bubble bị ăn / mất bubble | 34 bubble (Star 25 trên 21 lát, MLR 4, Moonlight 3, Aoashi 1, Villainous 1) | 5/7 chapter; mất hẳn 4 bubble (Star 2, 49, 67, 68) |
| Chữ gốc sót đọc được (EN/JP/KR) | ≈33 vùng | Moonlight 17 vùng (9 sót + 8 ghost JP hộp đen), Aoashi 7 ghost, Kunon 2, Villainous 1 cụm, Busybody 3, Star 1; MLR 0 trong bubble |
| Mất thoại (người đọc không có bản dịch) | Villainous 1 cụm; Moonlight 4 vùng; Busybody 11 object (trang 7) | 3/7 chapter; 4 chapter còn lại 0 theo eye-check |
| Overset/tràn/đè art | ≥13 vùng | Moonlight 7, Aoashi 5 (3 nặng ở S19), Star 2, MLR 1 |
| Chữ tí hon/undersized | 10 vùng | Moonlight 9, Aoashi 1 |
| Nhân đôi/trùng lặp text | 4 ca | Kunon p10, MLR 53, Star 41, Moonlight #36 (+Aoashi A2 OPEN: 2 object "CHẠY ĐI!") |
| SFX bị xử lý sai (xóa/bịa/đè/blob) | 6 ca | MLR 22, 43; Moonlight #34, #36; Aoashi S19 "!!"; Busybody ドン skip |
| Sign/logo/title bị phá hoặc tẩy dở | ≥10 vùng | Aoashi 5, MLR 2, Moonlight 2 title, Villainous 1, Star credits |
| Hộp đen hỏng (gradient/blob/ghost) | ≥10 hộp | Moonlight 8+, Aoashi 2 |
| Trang mất render / job không đóng | 3 chapter, 5 job | Busybody, MLR (Asura), Star |

### 5. Tỉ lệ đo ở tầng gate/rig (mẫu số riêng, không trộn với census chapter)

| Đo | Số | Nguồn |
|---|---|---|
| Kiuyha lost dialogue (e2e gate) | nextleg+F2 **14/331 (4.2%)**, dm5s2+F2 17/331, scratch 87–100/331; stratum single/small 0/13 | manga-pipeline (F2 gate 2026-12-13, scratch 2026-12-15) |
| Seed0 disease split | 18 ca = **11 false box Kiuyha (61%)**, 5 low-contrast, 2 true-missed CTD | Harness vòng 2 |
| CTD SFX coverage | 0.218 (sàn ≥0.40–0.42) | manga-pipeline (advisor session 3) |
| CTD distill-rescue | FAIL 3/3 seed; retention tắt rescue 1/29 | manga-pipeline |
| P0 oracle-mask | 62 case: Wudang ghost −34.7%, ch124 helped 12/13; dilation đều −3.31 (CI chứa 0) | manga-pipeline (P0 2026-12-15) |
| P0 eval lock | 367 case: glow 40, screentone 22, flat_dialogue 78, sfx_nonglow 135, hard_negative 92 | manga-pipeline |
| DM10G B/W gate | 31 trang paired: ghost 6.55→5.64, fringe 10.01→8.43, wall ×1.012; ca bẫy 001_64 giữ ở 32.06 (≈W0) | manga-pipeline |
| CTD verifier v1/v2 | v1: residue −4.1%, ghost_risk 61→56, fire 77% box; v2: accept 2/604, precision 0.05–0.24 — không ship | Harness vòng 1–2 |
| H4 ghost-hunt | precision eye pooled 0.91, recall 16%, escalation 7.9%; LaMa re-clean cùng mask: ghost +0.45, helped 4/hurt 14 | Harness vòng 3 |
| A2 re-mask + Hayai re-clean | Wudang ghost 24.52→22.65, helped 27/hurt 5; ch124 helped 7/hurt 5; Villainous flagged 2/171, helped 2/hurt 0; wall +292%/+95%/+156%; precision ch124 0.417, Villainous 0/2 — chưa ship vì chi phí hunt | Harness vòng 4 |
| Hayai vs LaMa (Busybody paired) | model time 41,672ms vs 189,800ms (4.55×); residue rect 11 vs 12 (gần trùng); blockers 5 vs 7; outside-mask MAE Hayai cao hơn 10/10 trang | showcase-hayai |
| S0 disagreement | 1,131 cluster hard-case; re-decode 27 box, 0 accept | Harness vòng 2 |
| Mỏ hard-case chính thức | H4 + S0 disagreement + seed0 split; vòng 4: 223 case | Harness 6b/6c |

### 6. VÒNG LUẨN QUẨN — bằng chứng lỗi đã biết/fix/gate rồi tái xuất hiện

#### 6.1 Timeline

| Thời điểm | Sự kiện |
|---|---|
| 2026-12-03 | SFX rule V4 chốt: shout có speaker thì dịch, thing-sound mới skip |
| 2026-12-06 | All-chapters defect pass (15 chapter): còn lại render fixes + text-loss/self-revert; OPEN: seam-duplication, slice-55 split, avatar-overlap |
| 2026-12-11 | CTD V2 combo deploy main (`e24c2d17`) |
| 2026-12-13 | F2 ablation: tắt 9 gate (dedupe, gl_tiny, gl_periodic, aj1, aj2, refine, largetext, lineart, join, tighten), thêm cross-group NMS; glyph gate là killer thật (203 kills) |
| 2026-12-14 | Kiuyha nextleg+F2 deploy (`ad0e9b85d`); LaMa winner opset18 deploy; CTD v4 two-heads FAIL; **Kunon ch.31**: p10 overset→restore EN, p17 CTD mask thiếu chữ tay, 5 ghost mờ — ghi "bệnh cũ của stack", gom vào đợt fix CTD/render chung, không fix lẻ |
| 2026-12-14/15 | CTD distill-rescue FAIL 3/3 seed; 7 deletion candidate không xóa được vì student fail |
| 2026-12-15 sáng | **Villainous ch.6 chạy lại**: mất thoại lát 43, viền vỡ lát 31, 12 blocker residue — ghi "gom vào đợt fix CTD/render chung (cùng bệnh Kunon p10/p17)". **Busybody ch.29**: render-loss trang 7 tái hiện 2/2 engine; Hayai smudge panel SFX |
| 2026-12-15 | Harness vòng 1–4: verifier không ship (accept 2/604), H4 hunt precision 0.91 nhưng re-clean cùng mask tệ đi, A2 re-mask+Hayai chứng minh cơ chế nhưng wall +95–292% nên chưa ship. P0 chốt ghost-glow là bệnh mask-coverage. **DM10G deploy** (`545e0bf1`) |
| 2026-12-15 chiều/tối | **MLR ch.117 + Moonlight ch.50** (confirmation DM10G): QA báo lost 0, ghost đọc được trong bubble 0, verdict "GIỮ DM10G" — đồng thời ghi defect viền 17/33, nhân đôi 54, EN sót hộp đen 4/15/16, và họ bug re-clean-invalidates-render + manifest-write-fatal "chờ lệnh". Qwen4 job chết Errno 122, dữ liệu 111 vùng mất. Render crash `group_indices` được fix + push (`46a8f2bd8`) — lỗi duy nhất được sửa ngay |
| 2026-12-15→16 đêm | **Aoashi + Star**: render-close kẹt tái hiện 2/2 job dài của Star; quota Errno 122 quay lại sau khi dọn; coordinator phân loại nhầm job sống thành timeout |
| 2026-12-16 | Quét sâu 4 chapter: Star 25 bubble viền, Moonlight 40 defect (QA cũ lost 0 bị overturn), Aoashi 21 defect (QA residue 1), MLR thêm viền 28/50. Gate3 sửa viền phủ thiếu + ghost_new tăng ở box ngoài gate |

#### 6.2 Sáu vòng luẩn quẩn có bằng chứng

**Vòng 1 — Ăn viền bubble: biết từ Villainous/Kunon, hoãn fix gộp, bùng nổ ở Star; fix viền lại đẻ ghost.**
Quy tắc "mask only text region, not bubble border" đã nằm trong pipeline rules trước mọi showcase. Villainous lát 31 viền vỡ (2026-12-15) và Kunon p10/p17 được gom vào "đợt fix CTD/render chung" theo lệnh fix-gộp 20:36 — đợt fix đó chưa chạy khi MLR chạy cùng ngày: viền ăn lát 17/33, quét sâu thêm 28/50 cùng họ. Moonlight (#8, #32) và Aoashi (S19) dính ở manga B/W. Star: 21/74 lát, survival thấp nhất 0.066, hai cơ chế cùng lúc (rim guard tắt/reject ở manhwa + manual rect). Khi gate3 thử sửa bằng `protect_bubble_borders`, survival về 1.0 trên box được test nhưng (a) gate chỉ phủ ~15/74 lát, thiếu đúng các ca nặng 66/67/41/23, và (b) ghost_new tăng mạnh ở box lân cận (slice 32: 0.003→0.163; slice 67: 0→0.159) — bảo vệ viền giữ lại xác chữ cũ. **Vòng: mask tràn → ăn viền; siết mask → ghost; cả hai đều là bệnh hình dạng mask, và mỗi lần chỉ đo một phía của đánh đổi.**

**Vòng 2 — Ghost/residue: mọi harness đều chỉ ra mask hụt, nhưng cơ chế sửa đúng không ship được vì chi phí/precision.**
Kunon 5 ghost mờ + p17 mask thiếu (12-14) → distill-rescue FAIL 3 seed → harness vòng 1 verifier −4.1% nhưng fire 77% → vòng 2 verifier v2 accept 2/604 → vòng 3 H4 hunt precision 0.91 nhưng LaMa re-clean cùng mask làm ghost tệ đi (+0.45, helped 4/hurt 14) → vòng 4 A2 re-mask+Hayai sửa thật (Wudang helped 27/hurt 5) nhưng wall +292% và precision sụp ngoài Wudang (ch124 0.417, Villainous 0/2) → không ship. P0 chứng minh oracle mask giảm ghost 34.7% — tức thuốc đã biết tên (mask shape) nhưng chưa có đường đưa vào production. DM10G deploy là dilation đều — chính P0 đo dilation đều chỉ −3.31 (CI chứa 0). Confirmation chapters tuyên bố "ghost đọc được trong bubble = 0" và giữ DM10G; quét sâu hôm sau tìm Moonlight 17 vùng sót/ghost hộp đen + Aoashi 7 ghost — metric confirmation chỉ nhìn trong bubble thoại, bệnh nằm ở hộp đen/narration. **Vòng: đo hẹp → verdict giữ → quét sâu overturn → thuốc đúng (re-mask) vẫn nằm ở shadow.**

**Vòng 3 — Render-loss/re-clean: phát hiện, nhận diện là "cùng họ", vẫn kẹt ở chapter sau.**
Busybody trang 7 mất render, tái hiện 2/2 engine cùng ngày 12-15, nguyên nhân chốt: re-clean sau render hạ cờ rendered, finish không render lại. Cùng ngày, chapter-random gặp lại ở Asura trang 0/9 → export 409, report tự ghi "cùng họ lỗi mất trang 7 ở Busybody", fix "chờ lệnh". Đêm đó Star kẹt render-close ở cả 2 job dài theo đúng cơ chế (trang 0 rendered=false sau re-clean, stage đếm 73/73 ≠ 74 trang), export chết Errno 122, PDF ghép tay từ đĩa. Ba chapter, ba lần, cùng một bất biến bị phá: *trang đã render bị re-clean thì không ai render lại và stage không đóng được*. Lỗi kề bên (manifest-write fatal) cũng lặp: Qwen4 chết + mất 111 vùng dữ liệu, Asura job chết ở manifest backup, Aoashi job chết ở clean — quota dọn 70,183 files rồi quay lại cùng đêm. **Vòng: bug app đã chẩn đoán xong từ lần đầu, nhưng fix bị hoãn theo batch-rule trong khi chapter vẫn chạy tiếp và dính lại.**

**Vòng 4 — "Lost dialogue 0" tự chứng nhận: metric mù với bubble bị miss.**
Villainous mất 1 cụm (lát 43) — vòng 4 tái tạo slice 43 clean sạch, nghi rớt ở seam dedup/deferred downstream, chưa chốt. Kunon p10: overset → restore gốc → EN sót (cơ chế khác, cùng triệu chứng). Moonlight QA báo lost 0; quét sâu: "BUT," không có box, "AH?" không có object, 2 hộp đen object rỗng, "FOR 50 YEARS." mask nửa bubble — 4 vùng mất thoại mà metric không thấy vì `lost_dialogue` chỉ đếm object đã tồn tại. Aoashi QA residue 1 → 21 defect. Busybody: lost_dialogue 0/114 ở tầng object nhưng 11 object không tới người đọc vì render-loss. **Vòng: metric đo trên artifact của chính pipeline (object/box) nên lỗi ở tầng trước object (detect miss, render-loss) luôn cho số 0 đẹp; mỗi đợt QA sâu hơn lại overturn số 0 của đợt trước.**

**Vòng 5 — Nhân đôi/chia sai double-bubble: mỗi chapter một ca, cơ chế không đổi.**
Kunon p10 (restore + render dưới = trùng ý, 12-14) → MLR lát 54 nhân đôi là blocker duy nhất (12-15), quét sâu dời sang lát 53 với 2 box chồng nhau → Star slice 41 ba object cho 2 bubble gốc → Moonlight #36 ba object "KHỐN NẠN" chồng nhau → Aoashi A2 hai object "CHẠY ĐI!" (OPEN). Không có gate nào kiểm tra: hai box chồng nhau + text gán trùng đuôi, hay N object giống hệt trong một trang. **Vòng: lỗi gán text ở double-bubble xuất hiện ở 4/7 chapter mà không có kiểm tra dedup/overlap nào được thêm vào giữa các lần.**

**Vòng 6 — SFX↔shout và sign/logo: chuỗi detect→mask→render phẳng phá vùng lẽ ra phải preserve.**
SFX V4 chốt 12-03. Sau đó: Villainous 8 emotion-SFX sót; MLR SFX Hàn bị đọc thành thoại 2 ca (chữ bịa trong glyph, blob đè glyph); Moonlight SFX bị xóa/trùng nghĩa 2 ca; Aoashi "!!" bị xóa trong khi 21 vùng SFX JP khác được preserve; Busybody ドン bị skip detect. Song song, sign/logo: Villainous bìa chồng logo → MLR logo chồng/tẩy dở 2 ca → Aoashi crest/scoreboard/banner/boards bị xóa rồi render chữ phẳng 4 ca → Moonlight title tẩy dở. Chuỗi chung: Kiuyha bắt khung → CTD mask → clean xóa → render chữ phẳng; không có routing "preserve" nào chặn chuỗi này cho vùng không phải thoại, và clean vẫn chạy cả trên box dịch rỗng (MLR links bị tẩy trắng). **Vòng: chính sách đã viết (V4, thing-sound, signage giữ nguyên) nhưng không có tầng nào thi hành chính sách ở phía mask/clean — chính sách chỉ nằm ở prompt dịch.**

### 7. Ba bằng chứng luẩn quẩn mạnh nhất (xếp theo độ chặt của chuỗi bằng chứng)

1. **Render-loss (Vòng 3):** cùng một cơ chế được chẩn đoán bằng số revision (clean_rev > render_rev) ở Busybody, được report chapter-random tự nhận diện là "cùng họ" trong ngày, rồi tái hiện nguyên trạng ở 2/2 job dài của Star đêm đó với bằng chứng manifest (rendered=false, stage 73/73 ≠ 74). Đây là vòng có bằng chứng nhân-quả đầy đủ nhất: phát hiện → chẩn đoán → hoãn fix → tái phát ×3 chapter.
2. **Ăn viền bubble (Vòng 1):** từ 1 lát Villainous (31) → 2 lát MLR trong QA đầu (17/33) → 4 lát sau quét sâu (thêm 28/50) → 21/74 lát Star với survival đo được tới 0.066; và gate sửa viền cho thấy đánh đổi ngược (ghost_new 0.003→0.163) cùng độ phủ thiếu (thiếu slice 66/67 nặng nhất). Chuỗi cho thấy cả bệnh lẫn thuốc đều đo được, nhưng thuốc chưa từng được đo trên toàn chapter ở cả hai phía của đánh đổi.
3. **Metric mù lost-dialogue (Vòng 4):** QA báo 0 ở Moonlight/Aoashi/Busybody, quét sâu overturn cả ba bằng artifact độc lập (vắng object trong manifest cho "BUT,"/"AH?"/2 hộp đen; 11 object Busybody mất ở render). Vòng này nguy hiểm nhất về mặt hệ thống vì nó làm các vòng khác trông như đã đóng: verdict "GIỮ DM10G" dựa trên metric hẹp (ghost trong bubble) trong khi bệnh nằm ngoài bubble.

### 8. Chưa đếm được / OPEN (không cộng vào tổng)

- **Wudang ch.1:** defect 158→41, lost 19+→7 sau 2 vòng fix; 22 "miss" là code gate. Không có decomposition/mẫu số trong nguồn được giao — 41 defect còn lại chưa phân class được.
- **All-chapters pass 2026-12-06:** seam-duplication, slice-55 split (chờ quyết định detection), avatar-overlap, defect-1 — ghi nhận tồn tại, không có số instances trong nguồn.
- **Aoashi A2/A3:** 2 object "CHẠY ĐI!" ở S3 (có thể là 2 bubble gốc — cần soi ảnh gốc); English lề dọc S2 trong report cũ không thấy object tương ứng. Chưa kết luận.
- **Star watermark ASURASCANS.COM** nhiều lát (OPEN, manual mask đã gỡ một phần) và slice 24/35/69 tranh chấp audit — cần đối chiếu lại row audit gốc của đội.
- **Moonlight #3:** chữ gốc p2 là かよちゃん hay かまぼこちゃん — cần soi ảnh gốc để chốt lỗi OCR hay lỗi dịch.
- **Villainous lát 43:** cơ chế rớt downstream (seam dedup/deferred) là suy luận từ tái tạo vòng 4, chưa có bằng chứng trực tiếp trên production path.
- **SFX preserve:** Aoashi 21 vùng/10 lát, MLR/Star SFX Hàn toàn chapter — giữ theo chính sách, chỉ tính defect khi bị xóa/bịa (đã đếm ở D04/CL05/T04).
- **42000px strip Chromium 131 không paint đáy** và MTA ch5 (82 vùng chưa dịch) — ghi trong pipeline, ngoài mẫu chapter được giao.

### 9. Nguồn

- `~/workspace/bubble-border-fix-20261216/scans/{star-supreme-ruler-ch27,aoashi-ch404,max-level-returner-ch117,moonlight-act-ch50}.md`
- `~/workspace/bubble-border-fix-20261216/scans-1214/ADDENDUM.md`
- `~/workspace/chapter-random-20261215/REPORT.md`, `~/workspace/chapter-overnight-20261215/REPORT.md`
- `~/workspace/showcase-20261214/REPORT.md`, `~/workspace/showcase-manga-20261214/REPORT.md`, `~/workspace/showcase-hayai-20261215/REPORT.md`, `~/workspace/showcase-qwen4-20261215/REPORT.md`
- `~/memory/topics/manga-pipeline.md`
- `~/workspace/harness-research-20261215/TONG-KET-HARNESS.md` (mục 1–7 + phụ lục vòng 1–4)


---

## Phụ lục B — Kiểm kê lưới hiện có (existing-net.md)

## Kiểm kê lưới kiểm tra/cứu hiện có — manga translator

**Ngày:** 2026-12-16 · **Phạm vi:** chỉ nghiên cứu, không sửa code app.
**Nguồn:** harness rounds 1–4 (`~/workspace/harness-research-20261215/`), P0 eval lock (`~/workspace/p0-eval-lock-20261215/`), bubble-border fix (`~/workspace/bubble-border-fix-20261216/scans/*.md` + `gate/gate.json`, `gate3.json`, `gate_extended.json`), DM10G gate (`~/workspace/dm10ng-gate-20261215/REPORT.md`), `~/memory/topics/manga-pipeline.md`, code production `~/workspace/main-fresh-wt/app/` (đọc trực tiếp 2026-12-16).
**Phân loại:** RESCUE = vá/thay output của model · VERIFY = kiểm chứng bất biến, không đổi output (chỉ flag/chặn) · GATE-OFFLINE = chỉ chạy khi eval/train, không chạy trong job thật.

### Headline

**66 cơ chế:** 51 chạy trong job thật (production, gồm 1 dormant) · 8 gate offline · 7 harness thí nghiệm (chưa ship hoặc đã xoá). Trong 51 production: **37 RESCUE/vòng cứu, 14 VERIFY thuần** — lưới hiện tại thiên hẳn về vá output, rất ít kiểm chứng bất biến độc lập. Ba điểm mù cấu trúc lớn nhất:

1. **Không có verify độc lập cho "chữ bị bỏ sót toàn slice"** — mọi verify downstream chỉ kiểm box đã tìm thấy. Bubble "BUT," (Moonlight file 14) không có box trong manifest nên không cơ chế nào nhìn thấy nó.
2. **Verify hậu-clean dùng chung CTD prob với bước sinh mask** (`still_reads` = `_prob > THRESHOLD`) → mù tương quan: recall trần 16–23,5% đã đo ở H4. Ghost mờ/bright-on-white lọt qua cả mask lẫn verify.
3. **Không có verify "art bị phá"** — `verify_cleanup` chỉ đo mực gốc còn sót trong seed; docstring của chính nó ghi: *"Passing this check does not establish that reconstructed artwork is correct."* Logo/sign/hộp đen bị phá (Aoashi 5 ca, Max Level 3 ca, Moonlight 9 ca) không bị cơ chế nào chặn.

---

### Bảng đầy đủ

#### Tầng 0–1: Detect (Kiuyha) — `app/detector/kiuyha_detector.py`, `pipelines/manga.py`

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall đo được | Wall-time | Điểm mù (bằng chứng lọt) |
|---|---|---|---|---|---|---|---|
| 1 | S0 multi-pass: `_coarse_boxes` (halves/chunk) + `page_boxes` (cửa sổ 400px) + `_overview_boxes` (aux 440/315/225) + `_native_aux_boxes` + `_packed_rotated_aux_boxes`, rỗng thì `_rotated_boxes` ±90° | RESCUE | Chạy YOLO nhiều thang/cửa sổ để không sót khung ở slice cao/text nhỏ | Lost dialogue do thang đo lệch, text cắt bởi tile | Baseline F2 gate: lost 10/331 (wudang 3 + kowloon 7) trên rig vòng 1–2 | t_detect wudang 1078s, kowloon 144s (rig F2) | S0 đã bão hoà thông tin: thêm TTA 1.5× lost vẫn 10→10 (sửa 1, phát sinh 1). Bubble nhỏ sát mép vẫn sót: Moonlight "BUT," file 14, "AH?" file 10 — không lượt S0 nào bắt, và không có verify nào sau đó rà lại toàn slice |
| 2 | `_union_coherent` merge raw tuples | RESCUE | Gộp box trùng/chồng từ các lượt S0 thành khung mạch lạc | Box trùng, khung bị cắt đôi ở biên tile | n_pred 554 (base) trên 2 chapter gate | ~0 (hình học) | Union có thể nuốt 2 dialogue kề nhau / phình khung (overshoot +0,097 ở F2 gate). Kiuyha-Embedding bị KILL vì union-merge phá khung bubble (ch124-001_20 mất box "…WHO CAN SAY?") |
| 3 | `_braille_ui_boxes` (opponent-channel canvas cho UI/hologram màu bão hoà) | RESCUE | Cứu text trên panel UI màu mà CTD/YOLO thường mù | Missed text trên UI game/hologram | Không có số gate riêng trong các report đã đọc | +1 lượt canvas/slice khi kích hoạt | Chỉ cứu box đã có raw candidate; text UI không có candidate vẫn mất |
| 4 | White-bubble display protected mask (`_is_white_bubble_display` + `_white_bubble_display_mask`, mask_source=`border_protected_display`) | RESCUE | Box display lớn trên bubble trắng: mask bảo vệ viền thay cho CTD thường | Mask ăn viền bubble display, mất nét outline glyph | Không có số paired riêng | Rẻ (hình học + ink) | Chỉ áp khi `max(bw,bh)≥OVERVIEW_MIN_LONG` và nhận diện đúng white-display; bubble thường không qua đường này |
| 5 | Rotated letter mask fallback (`_rotated_letter_mask`) | RESCUE | CTD thẳng mù với chữ nghiêng/dọc → thử mask xoay, nhận khi letters ≥ max(120, 1,5× thường) | Mask hụt/chặt glyph nghiêng ±90°/chéo | Không có số gate riêng | +1 CTD forward/box nghi ngờ | Ngưỡng nhận 1,5× rất chặt: chữ nghiêng mà mask thường đã bắt được >2/3 thì không cứu phần còn lại |
| 6 | Opponent-channel letter mask (`_opponent_letter_mask`) | RESCUE | Mask kênh đối nghịch cho panel màu bão hoà, nhận khi ≥ max(100, 1,35×) | CTD mù trên nền màu (chữ trắng trên màu) | Không có số gate riêng | +1 forward/box nghi ngờ | Cùng điểm mù ngưỡng như #5; bright-on-white (001_47) vẫn mù ở mọi arm DM10G gate |
| 7 | Enhanced CTD (`_enhanced_letter_mask`: invert/CLAHE khi crop tối, coverage 2–6%) | RESCUE | Probe nền tối: CTD bắt 2–6% → thử tăng cường, nhận khi letters ≥ max(80, 1,4×) | Mask hụt trên art tối | Không có số gate riêng | +1–2 forward/box tối | Chỉ kích hoạt khi median crop <105 và coverage trong [MASKLESS_MIN_COVERAGE, 0,06); box tối mà coverage < ngưỡng dưới thì rơi xuống defer, không probe |
| 8 | Local-ink fallback (`flat_background_ink` + `expand_local_ink`, mask_source=`LOCAL_INK_MASK`) | RESCUE | CTD mask dense/rỗng → lấy ink hình học từ nền phẳng làm mask | Seed rỗng trên nền phẳng | Không có số gate riêng | Rẻ | Chỉ đúng khi nền thật phẳng; nền screentone/art → ink hình học bắt cả art (phải qua glyph gate #9) |
| 9 | Glyph plausibility gate (`_passes_glyph_plausibility`) | VERIFY | Chặn box mà letters không giống glyph (hình học component) | False box trên art (đèn chùm, tóc, hoa văn) | F2 ablation: glyph gate là killer lớn nhất (203 kills) trước khi F2 tắt bớt gate họ hàng | ~0 | Gate hình học không phân biệt được SFX glyph với thoại: Max Level lát 22/43 SFX ㅇ bị đọc thành thoại "A...!"/"BỐP!" — letters plausibly glyph-like nên qua gate |
| 10 | Anti-junk gate (`_passes_anti_junk` + bản manga `_passes_manga_anti_junk`) | VERIFY | Chặn box rác: speckle, icon line-art đơn nét, box quá lớn score thấp | FP box trên art/icon | F2 giữ anti-junk sau ablation (dedupe/gl_tiny/gl_periodic/aj1/aj2/refine/largetext/lineart/join/tighten bị tắt) | ~0 | 11/18 ca seed0 là box Kiuyha giả (vòng 2) — anti-junk không chặn được họ box giả này; chúng qua gate rồi chết ở CTD seed rỗng |
| 11 | Defer/proposal system (`defer_box`: `missing_glyph_mask`, `empty_segmentation`, `insufficient_glyph_components` → `safe_to_inpaint=False`, needs_review) | VERIFY | Abstention: box không có mask glyph tin được thì không cho clean phá, để dành proposal | Clean phá art bởi mask rỗng/rectangle bừa | Seed0 split: 18 ca = 2 true-missed / 5 low-contrast / 11 false-box | ~0 | Defer là ngõ cụt nếu downstream không xử lý: Moonlight file 15 hai hộp đen có object rỗng → EN còn nguyên 100% không dịch; Villainous slice 43 lost cluster nghi rớt ở seam dedup/deferred (vòng 4 OPEN 4) |
| 12 | Split + clamp (`_split_blocks`, `_split_sideways`, `_clamp_to_core`, `_split_shared_union_masks`, waist split) | RESCUE | Cắt box gộp nhiều block thành từng thoại; kẹp mask về core | Hai thoại gộp 1 box, mask tràn core | Không có số paired riêng | ~0 | Double-bubble 2 box chồng nhau không được split đúng: Max Level lát 53 text nhân đôi đuôi câu; Star lát 42 chia text sai 2 bubble — split chạy ở tầng box, lỗi chia text nằm ở tầng gán dịch |
| 13 | Rescue boxes (`_rescue_boxes`: rà vùng chưa được mask coverage phủ, welded words) | RESCUE | Tìm text sót ngoài các box đã giữ bằng coverage + word blobs | Lost dialogue sót sau S0+gates | F2 giữ rescue sau ablation | +CTD trên candidate cứu | Rescue chỉ rà quanh vùng đã có tín hiệu ink; "BUT," Moonlight không được rescue (không có candidate) |
| 14 | Cross-group NMS F2 (`_cross_group_nms`, IoU 0,35 + overlap-share ≥0,5) + `apply_final_nms` cho proposals | VERIFY | Khử trùng toàn cục mọi box S4 | Box nhân đôi cùng 1 thoại | F2 e2e: nextleg+F2 lost 14/331 vs dm5-s2+F2 17/331; gate v2-fixed 6/6 | ~0 | NMS theo IoU không bắt trùng ở tầng text: 2 box khác nhau (IoU thấp) cùng chứa 1 câu vẫn nhân đôi khi render (Max Level 53: 2 box chồng một phần, overlap-share < ngưỡng giết) |

#### Tầng 2: CTD mask — `app/detector/ctd_mask.py` (production V2 combo `e24c2d17`; A1 suppressor S3 + rescue Rb chỉ tồn tại trong rig `tools/ctd-a1-e2e`, **không có trong main**)

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 15 | Multi-scale prob fusion V6-fixed (`probability()`: 1,0× + 0,5× + 0,25× merge coarse, 1,5× cho strip nhỏ; clear-core ≥1,5% thì 1 forward) | RESCUE | Fuse prob đa thang để không sót nét dày/mờ mà 1,0× chỉ thấy viền | Mask hụt glyph lớn/SFX mờ | P0: CTD hiện tại thua oracle −8,90 ghost (Wudang, −34,7%) — fusion vẫn không phủ halo | 1–3 forward/box tuỳ nhánh | Prob mù cấu trúc với bright-on-white và residue mờ: 71/72 GT-ghost bị H4 sót vì "không có nổi 1 residual component (CTD prob không cháy trên residue mờ)" |
| 16 | `_faint_letters` (prob > FAINT 0,12, gần seed ≤ CHAIN×size, component ≤2×size) | RESCUE | Cộng component mờ gần seed vào seed | Glyph nhạt bị threshold 0,3 bỏ | Không có số paired riêng trên main | ~0 (trên prob sẵn) | Component mờ xa seed hoặc >2×size bị bỏ — chính là halo glow và glyph khổng lồ bị box cắt (P0 ca `wudang-001_15-b06`) |
| 17 | `grow` (Lab-distance spread tới bg centres, prune growth chạm art/biên) | RESCUE | Mở seed thành mask phủ outline+fringe mà không tràn art | Fringe/halo sót quanh glyph | P0: dilation đều 16px chỉ −3,31 (CI chứa 0) vs oracle −8,90 → hình dạng grow là đòn bẩy, grow hiện tại chưa đủ | Mask stage là phần nhỏ của wall (clean chiếm đa số) | Grow bị giới hạn bởi seed: seed hụt dòng 3 → mask cắt ngang dòng chữ (Aoashi S17 ghost "IN ON THE GOAL!" còn nửa dưới); seed chỉ phủ nửa bubble → Moonlight "FOR 50 YEARS." còn nguyên nửa dưới |
| 18 | `_fringe` (đuổi vệt mờ dần theo Lab shade, gap ≤ far) | RESCUE | Ăn phần shadow/blur fade quanh letters | Ghost fringe, vệt mờ chân chữ | Fringe metric gate: Hayai 53,14 vs LaMa winner 61,23 (vòng 2) — fringe là bệnh còn lại lớn | ~0 | Fringe chỉ đuổi trong `far` = FRINGE×size quanh region; halo glow vượt tầm này ở lại (P0: residual vành 0–16px = 0,189, far = 0,539) |
| 19 | `_edge_fragments` | RESCUE | Cộng mảnh glyph bị cắt ở biên trên/dưới slice | Chữ cắt bởi mép slice | Không có số riêng | ~0 | Chỉ chạy khi seed chạm biên (`at_edge`) và chỉ 2 biên dọc; chữ cắt ở biên ngang/panel không được cứu |
| 20 | `_plate` (nền plate phẳng dưới chữ: unlike-bg component chứa seed, chặn tràn biên/kích thước) | RESCUE | Phủ trọn plate/bảng dưới text display | Mask hụt nền plate → clean để vệt | Không có số riêng | ~0 | Plate bị reject khi chạm biên crop hoặc under-region sáng (PLATE_LIGHT) — plate lớn/sáng không được phủ, clean để vệt xám (Moonlight hộp đen gradient) |
| 21 | `still_reads` (prob > THRESHOLD trên ảnh clean, > max(40, LEFT_SHARE 0,004×size)) | VERIFY | Hậu kiểm: ảnh đã clean còn đọc được chữ không | Ghost còn đọc được sau clean | H4 đo trần của họ tín hiệu này: recall 0,16 (vòng 3) → 0,235 (vòng 4) | 1 CTD forward/box | **Mù tương quan**: dùng chính CTD prob sinh mask. Residue mờ mà CTD không cháy thì verify cũng không thấy. Đây là trần recall của toàn bộ vòng leftover (#36) |

#### Tầng 3: Lắp mask — `app/detector/mask_builder.py`, `page_processing.py`, `pipelines/manga.py`

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 22 | Destructive authorization (`is_destructive_box_authorized`: chỉ `safe_to_inpaint` hoặc manual sentinel) + rectangle-fallback ban (mask shape lệch → reject, không stretch) | VERIFY | Không cho mask phá huỷ chạy khi không có segmentation tin được | Clean xoá cả bubble/art bằng rectangle | Không có số gate riêng | ~0 | Box được authorize nhưng mask sai nội dung vẫn phá: logo/sign được authorize như text thường (Aoashi crest S15, banner S10) — authorization kiểm "có mask không", không kiểm "mask này có nên phá không" |
| 23 | `_repair_mask_from_ink` (Otsu ink component neo mask ≥20% + gần ≥90%, hoặc nền phẳng quanh component) | RESCUE | Vá mask hụt bằng ink hình học độc lập với CTD prob | Glyph sót ngoài grown mask | Không có số paired riêng trên main | Rẻ (connected components) | Repair đòi component neo vào mask sẵn có; glyph sót hoàn toàn tách rời mask (dòng 3 Aoashi S17 bị mask cắt ngang — phần dưới có neo nên sửa được một phần, nhưng ca seed0 true-missed 2/18 không có neo) không được vá |
| 24 | `adaptive_dilate_mask` (dilate 7–9px; escalate khi border std cao + MAD/share điều kiện) | RESCUE | Giãn mask phủ fringe khi vành quanh mask nhiều texture | Fringe sót sát mask | Không có số riêng | ~0 | Điều kiện escalate cố tình không bắn khi >80% vành là giấy phẳng (tránh ăn viền bubble) → fringe cục bộ ở 1 phía bubble bị bỏ qua |
| 25 | Rim guard clamp trong `build_mask` (clamp mask về eroded interior của verified `bubble_mask`, bảo vệ letter core trong raw interior; **không** gate theo inside_share) | RESCUE | Không cho mask tràn ra ngoài nội thất bubble đã verify | Viền bubble bị ăn (họ lỗi lớn nhất của Star/Max Level) | Gate border-fix: `gate.json` 27 box: hư viền 9→0 sau fix; `gate3.json` 19 box: 6→0. Đổi lại ghost tệ hơn >0,01 ở 8/27 box (gate.json), max ghost_new 0,163 | ~0 (hình học) | Chỉ hoạt động khi có verified `bubble_mask` kind=bubble. `gate_extended.json`: 7/29 box `surv=null` (không đo được viền — free text/không có bubble geometry) → rim guard không có gì để bám. Text sát viền: clamp giữ core nhưng phần glyph ngoài interior vẫn bị cắt → ghost tăng (đánh đổi đã đo) |
| 26 | `protect_bubble_borders` (barrier cuối: zero mọi mask pixel đè lên outline ink đã verify, gồm mở rộng component gai bubble + `_ring_only_ink`) | RESCUE | Chặn mọi đường phá huỷ (clamp/repair/precise/rect neighbour) sơn lên viền | Viền bị ăn bởi bất kỳ đường mask nào | Cùng gate như #25 (survival 0,066–0,61 → 1,0 ở các ca nặng Star 49/67/68) | ~0 | Outline ink nhận diện bằng tương phản với interior median (±60): viền mỏng/mờ/gai dài vượt neighbourhood 41px có thể sót — Star còn 5 lát viền ăn nhẹ/trung sau fix (15, 32, 35, 69 + 23 gai) |
| 27 | Manga `_trim_compact_bubble_masks` (pipelines/manga.py) | RESCUE | Trim mask bubble đóng về eroded interior (đường manga riêng) | Viền bubble manga bị ăn | Không có gate riêng | ~0 | **Không nhất quán với #25**: đường này vẫn gate `inside_share < 0,72 → continue` và `core_share < 0,85 → continue` — đúng kiểu gate mà comment ở mask_builder ghi là đã gây mất viền Star 24/68. Ca text dính viền nhất (cần trim nhất) lại bị gate loại |
| 28 | Manual-mask rim protect (page_processing: `bubble_border_protect_mask` + `_border_ink_components` trên chính manual mask, truyền protect_mask qua inpaint) | RESCUE | Manual mask vẽ cả bubble (rect/ellipse) không được sơn lên outline | Bubble mất hẳn do manual mask (Star 2: survival 0,206; 49: 0,066) | gate3: 2 ca manual nặng nhất survival → 1,0 | ~0 | `_border_ink_components` nhận diện outline dạng vòng trong mask; bubble không có box geometry và outline không khép vòng (bubble mở, bubble đôi) vẫn lọt |
| 29 | Preserve subtract + restore preserve pixels (`subtract_regions_from_mask`, `_restore_preserve_pixels`, `_apply_restore_mask`) | RESCUE | Vùng preserve (SFX thing-sound, credits giữ) không bị clean đụng; pixel gốc được dán lại | Clean phá SFX/art được giữ | Không có số gate riêng | ~0 | Preserve chỉ đúng khi phân loại preserve đúng: SFX thoại bị xếp preserve thì không dịch (Moonlight "*CLOSES*", chú thích EN sót); ngược lại SFX bị xếp text thì bị xoá (Moonlight かよちゃん SFX mất thành khoảng trắng) |

#### Tầng 4: Clean routing + LaMa — `app/inpaint/`

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 30 | Smart-fill routing (`_smart_paint_region`: flat colour → gradient surface → screentone → LaMa; `force_lama` bypass) | RESCUE | Vùng phẳng không đưa LaMa (tránh hallucinate vết trên giấy) | LaMa bịa vết trên bubble trắng, chậm | Nguyên tắc repaint đã chốt; không có số paired riêng trong report đã đọc | Âm (tiết kiệm lượt LaMa) | Phân loại phẳng sai → hộp đen bị smart-fill/LaMa lấp gradient xám (Moonlight 7 hộp đen ghost/gradient: file 4,5,7,10,11,16). Không có verify nào kiểm "hộp đen sau clean có phẳng đen không" |
| 31 | Screentone fill (`try_screentone_fill`: lattice-shift, chặn khi có linework cắt qua) | RESCUE | Lấp hole trên screentone bằng lattice thay LaMa | LaMa rửa lưới chấm | DM10G gate: outside-mask MAE Δ +0,00000; band_grad_ratio 0,908→0,924 | Rẻ hơn LaMa | Chỉ nhận khi nhận diện đúng tone; tone + linework chồng nhau bị từ chối → rơi về LaMa (smudge Hayai trên screentone SFX đã ghi nhận ở Busybody) |
| 32 | DM10G: model-side dilation radius 10 + brightness guard (cap radius 2 khi collar_med ≥180 và collar−far >80) | RESCUE | Giãn mask phía model phủ halo glow; guard chặn ca collar sáng/nền tối làm LaMa tái dựng glyph | Ghost-glow (halo ngoài mask); glyph tái sinh 001_64 | B/W gate 4/4 PASS: ghost 6,55→5,64 (−0,905), fringe 10,01→8,43; 001_64 ghost 61,88→32,06 (≈W0 31,92); s40 23,77 vs 24,41, s80 27,74 vs 28,58. Guard tách sạch: 001_64 delta 197 vs mọi ca glow ≤44 | ×1,012 W0 | Guard chỉ chặn đúng 1 mẫu hình (collar sáng + far tối). 001_64 ở mức W0 vẫn ghost 32 (bệnh mask-coverage CTD, ngoài phạm vi). Seam_out +1,16 là giá band repaint. Dilation đều không thay hình dạng mask (P0: −3,31 CI chứa 0) — halo xa >10px vẫn sót |
| 33 | Legacy rim guard rollback path (collar std ≥55 → bỏ dilation; chỉ khi DM10G tắt) | RESCUE | Chặn dilation băng qua tường tương phản cao (viền trắng/nền đen) | LaMa bleed qua viền | Phase 2a: rim-guard cũ chặn đúng các slice glow (lý do bị thay) | ~0 | Đường rollback giữ nguyên bệnh cũ: bật rollback là glow quay lại |
| 34 | LaMa 2-pass coarse-to-fine refine (hole lớn ≥96px, textured, inner Laplacian <40% context + std <55% → chạy lại inner) | RESCUE | Cứu hole lớn bị LaMa lấp thành "gray soup" mờ | Smudge/blur trên art chi tiết | Không có số paired riêng | +1 lượt LaMa trên hole đạt điều kiện | Điều kiện rất hẹp (mh,mw ≥96, write share ≥0,22, textured_art): smudge trên hole nhỏ/vừa không được refine |
| 35 | `restore_inpaint_sharpness` + `restore_ambient_grain` (finishing còn sống; 5 lớp X3 tone/grain/linework/trim/zeroout đã tắt bằng flag, code còn) | RESCUE | Khôi phục acutance/grain khi output mờ hơn context | Output LaMa mờ, mất grain giấy | X3 ablation: base+X3 s40 40,58 vs winner trần 24,33 — finishing cũ làm tệ đi, đã tắt | Rẻ | Sharpness chỉ khuếch đại detail đã có trong output; detail LaMa không sinh ra thì không khôi phục được |
| 36 | Hybrid AI rescue (`needs_ai_rescue` score ≥0,34 → API inpaint; blur/edge/tone-collapse terms; **mặc định TẮT**, max 3 calls/chapter) | RESCUE | LaMa smudge art chi tiết → leo thang API | Smudge, mất linework, seam gắt | Không có số gate (chưa bật production) | +API call vùng fail | Tắt mặc định nên trong job thật không cứu gì; score đòi base_complexity ≥0,45 và area ≥600px — smudge nhỏ không kích hoạt |

#### Tầng 5: Hậu-clean verify + vòng sửa — `page_processing.py`, `inpaint/cleanup_verification.py`, `ai_mode/job.py`

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 37 | Leftover loop: `leftover_boxes` (still_reads) → re-inpaint, tối đa `LEFTOVER_PASSES=3`, skip preserve/deferred, dedupe `seen` | RESCUE | Box còn đọc được chữ sau clean → clean lại đúng box đó (mask cũ) | Ghost còn nguyên trong box | Rig Hayai dùng leftover×3 làm chuẩn; không có số recall riêng trên production | +1–3 lượt inpaint/box sót | **Re-clean bằng mask cũ**: H4 vòng 3 chứng minh đổi engine/clean lại cùng mask làm ghost +0,45 (helped 4/hurt 14) — gốc là mask hụt, loop này không re-mask nên không sửa được gốc. Trần recall của still_reads (#21) là trần của loop |
| 38 | `verify_cleanup` (retained_source_ink: ink gốc trong seed còn delta ≤8 sau clean; flag khi retained share ≥0,55 (std≥12) hoặc 0,75) | VERIFY | Phát hiện nét gốc chưa bị xoá trong box đã clean | Residue/ghost trong box | Aoashi QA cũ: residue 1 (S19 hộp đen) trong khi quét mắt thấy 7 ghost — verify báo thiếu | Rẻ (so pixel) | Bốn lỗ: (a) chỉ kiểm box `safe_to_inpaint` có seed đúng shape — deferred box bị skip; (b) ngưỡng retained ≥55% bỏ qua ghost một phần (nửa dòng chữ sót ≈ <55% seed → không flag: Aoashi S17, Moonlight S19 smudge); (c) chỉ nhìn trong seed+halo 7px — ink ngoài seed (halo, dòng bị cắt) không được đếm; (d) không kiểm art bị phá (docstring tự khai) |
| 39 | Job-level residue re-verify (`ai_mode/job.py`: sau repaint, đối chiếu residue_regions với evidence mới, `cleanup_verified` chỉ true khi hết residue + không detection_issues) | VERIFY | Không cho job báo "verified" khi residue còn | Báo cáo sạch giả | Không có số riêng | Rẻ | Chỉ tái kiểm region đã bị flag; region chưa từng bị flag bởi #38 thì không vào vòng này |
| 40 | Render-time `uncleaned_source_box` guard (box deferred + retained ink ≥0,75 + mean_diff <2,5 → không render đè, flag review) | VERIFY | Không render chữ Việt đè lên box chưa clean | Chữ Việt chồng chữ gốc chưa xoá | Không có số riêng | Rẻ | Chỉ áp cho object có source box deferred; box clean dở nhưng không deferred (mask hụt thường) vẫn render đè lên ghost (Aoashi S18 "ESP 95:02" trùng E gốc) |
| 41 | `CLEAN_REVIEW_PROMPT` — VLM judge residue (before/after pairs, flag leftover text hoặc erasure damage) | VERIFY (dormant) | Judge thị giác độc lập chấm clean | Ghost + smudge (cả hai phía) | Chưa từng đo | 1 VLM call/sheet nếu bật | **Prompt tồn tại trong `translation/prompts.py` nhưng không có caller nào trong code production** (grep toàn app chỉ thấy định nghĩa). Verify độc lập duy nhất có khả năng bắt cả ghost lẫn art-damage đang nằm chết |

#### Tầng 6: Dịch + editorial — `ai_mode/chapter_flow.py`, `editorial_gate.py`, `ai_mode/seams.py`

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 42 | `is_untranslated_leak` → `translation_language_issue` + needs_review | VERIFY | Dịch còn rò ngôn ngữ gốc/không phải tiếng Việt | EN sót trong bản dịch | Không có số riêng | ~0 | Bắt ngôn ngữ, không bắt nghĩa: "KAMABOKO-CHAN" (sai tên Kayo-chan), thiếu ý "50 năm", thừa dấu chấm/gạch nối (Aoashi #14/#16) đều qua |
| 43 | Editorial preflight (`editorial_preflight`: blocker cho unaccounted story candidate, unresolved cleanup, join/seam/overlap không trace được, untranslated object, source_read_conflict, chapter_coverage_unchecked, auto_restore_unreviewed) | VERIFY | Chặn export khi còn candidate chưa có disposition | Mất thoại do drop ngầm, object chưa dịch | Không có số precision/recall; là gate chặn xuất bản | ~0 | Preflight kiểm **sổ sách** (mọi candidate đã biết đều có disposition), không kiểm **pixel**: candidate mà detector không sinh ra ("BUT,") không tồn tại trong sổ nên không blocker nào bắn. `chapter_coverage_checked` là cờ người/agent đặt, không phải quét pixel độc lập |
| 44 | Seam dedup (`drop_duplicated_leading_text`, `drop_overlapping_letters`, `sync_seam_mirrors`, seam mirrors qua slice) | RESCUE | Khử text nhân đôi ở biên nối slice, đồng bộ mirror | Nhân đôi câu ở seam | Không có số riêng | ~0 | Chỉ xử lý seam mirror/leading text; nhân đôi do 2 box chồng nhau trong cùng slice (Max Level 53, Star 42, Moonlight "KHỐN NẠN"×3) không qua đường seam nên không bị khử |
| 45 | Proposal re-inpaint sau dịch (`_inpaint_proposal_regions` cho box safe_to_inpaint=False có dịch; preserve_and_reinpaint cho art-preserve chồng vùng dịch) | RESCUE | Box deferred nhưng đã dịch → clean bổ sung trước render | Chữ gốc sót dưới bản dịch của box deferred | Không có số riêng | +inpaint vùng proposal | Lỗi nuốt im lặng (`except (ValueError, RuntimeError, OSError): pass`) — re-inpaint fail thì không ai biết. Và re-clean sau render làm mất render (render-loss bug đã tái hiện 2/2: Busybody p7) — không có invariant `render_revision ≥ clean_revision` ở finish |
| 46 | Hallucination block trong chapter flow (`hallucinations_blocked`: item dịch không khớp region → blank + art-preserve region) | VERIFY | Chặn dịch bịa không có nguồn | Text bịa đè art | Không có số riêng | ~0 | Chỉ chặn item bịa hoàn toàn; dịch sai nghĩa trên nguồn thật (KAMABOKO) không bị chặn |

#### Tầng 7: Render — `app/render/`

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 47 | Fit engine (`fit_attempts` nhiều candidate box + `_fit_text` binary search + `_lines_fit_ellipse`/`_lines_fit_spans` theo bubble_mask/chamber) | RESCUE | Thu/xếp chữ vừa khung, wrap theo hình bubble | Overset tràn bubble | Kunon/Villainous showcase render 55/55, 144 regions — nhưng quét mắt sau đó vẫn thấy overset | Render là phần nhỏ so với detect+clean | Fit chỉ đúng bằng geometry đầu vào: region sai/rộng hơn bubble thật → chữ tràn art mà fit vẫn "vừa region" (Aoashi S19 bubble trái chữ tràn ngoài bubble gốc; Moonlight file 10 chữ tràn ngang đè screentone). `attempts=[coords]` khi has_outline — bubble có outline thì chỉ thử 1 box, không thử candidate thu nhỏ |
| 48 | Minimum readable floor (`RENDER_MIN_READABLE_FONT_SIZE`, source floor ratio; không vừa ở floor → ValueError → guard `balloon_overset`/`placement_overset`/`below_readable_floor`, không render) | VERIFY | Không render chữ nhỏ tới mức không đọc được | Chữ tí hon không đọc được | Không có số riêng | ~0 | Floor chặn "quá nhỏ để vừa" nhưng không chặn "quá nhỏ so với gốc": Moonlight 9 ca undersized (chữ tí hon trong bubble lớn, shout "KAYOOOOOO!!" gần không đọc được) đều qua floor vì chúng *vừa* — chỉ là nhỏ hơn gốc nhiều lần. Ngược lại overset quá khổ (Aoashi "Một ngón tay" ~3× gốc) cũng qua vì fit theo region rộng |
| 49 | Placement guards (`no_visible_ink`, `placement_outside_bounds` theo safe_surface/authorized placement, `skipped_collision`, `dedup_frame` IoU≥0,9 cùng text) | VERIFY | Ink render phải nằm trong placement được phép, không đè ink đã đặt, không trùng frame | Chữ đè nhau, chữ ngoài vùng phép, render trùng | Không có số riêng | ~0 | Guard kiểm ink trong *placement* (region/authorized), không kiểm ink trong *bubble thật* khi không có verified outline: chữ đè mặt/tay nhân vật (Moonlight file 11), đè cầu thủ (Aoashi S15 "TRỰC TIẾP") đều nằm trong placement nên qua. Collision chỉ tính ink-vs-ink đã đặt, không tính ink-vs-art |
| 50 | Collision repair (`_fit_around_ink` recomposed, `_clearing_shift` shifted, stacked tries 4 hướng, priority-order retry ≤4 với `_RETRY_TIME_BUDGET_S`) | RESCUE | Chữ va chạm → xếp lại/dời/stacked thay vì bỏ | Mất thoại do skipped_collision | Không có số riêng | Bị chặn bởi retry time budget | Repair dời chữ khỏi ink khác nhưng có thể dời lên art/viền (không có guard art ở bước dời ngoài placement). Hết budget thời gian thì bỏ qua retry — chapter đông object mất lưới này |
| 51 | Typography/size-band + chamber ownership (`size_bands`, `balloon_chambers`, `owning_chamber`, verified_outline) | RESCUE | Chữ trong bubble đôi đặt đúng thùy, cỡ chữ theo band chương | Chữ sai thùy bubble đôi, cỡ chữ lệch hệ | Không có số riêng | ~0 | Chamber chỉ có khi verified outline tồn tại; bubble đôi không verify được outline → gán text theo box chồng nhau (Max Level 53) |

#### Tầng 8: Gate offline (không chạy trong job thật)

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù |
|---|---|---|---|---|---|---|---|
| 52 | Kiuyha F2 e2e gate (`tools/kiuyha-f2-e2e`: lost_dialogue, seed0_text/art, partial, mask_ghost_px, ghost_risk ghost_v3, cover_retained) | GATE-OFFLINE | Chốt deploy detector bằng lost dialogue trên GT604 | Lost dialogue, seed0, ghost risk | GT 604 box/4 chapter; F2 lost 14/331 (nextleg) | 33,7′ wall/8 cell | GT604 chỉ 4 chapter; số production từng đo trên dữ liệu model đã thấy (darkmix6 nhiễm 539/1.197 ảnh holdout — phát hiện ở D6 prep). Gate không đo render/dịch |
| 53 | CTD A1 e2e gate (`tools/ctd-a1-e2e`: seed_px, grown_px, seed0, rescued/suppressed trên prob cache 604 box) | GATE-OFFLINE | So decode CTD (thr/T/rescue Rb/suppressor S3) | Seed0, swelling | Champ grown 13.703.708/seed0 15; v3+A1 11.983.987/13 | 9,8′ wall/12 cell | Đo trên appcopy pin cũ (có `_line_art`/`_reach_cut_letters` mà main đã gỡ) — số không tự chuyển sang production `letter_mask`. Chỉ proxy mask, không có lost-dialogue thật trong rig này |
| 54 | LaMa gate (`eval_gate.py`: synth MAE/pt_mae, template_corr + dark_frac, gate s40 + LO09 \|t\|; chapter ghost/fringe) | GATE-OFFLINE | Chốt checkpoint LaMa | Ghost, screentone hỏng, template tái sinh | Winner s40 24,33/s80 23,70/LO09 0,127 vs base 31,64/31,23/0,139 | 5–6,5′ wall/8 shard | Synth cases không phủ glow thật; ghost_pct bão hoà/đảo ngược trên nền ch124 (P0 OPEN 1) — gate có thể chấm mask flood là tốt |
| 55 | Hayai eval (`app_gates.py`: ghost_pct/resid/fringe/art_grad_ratio/fill_dev/seam_out trên slices_pkg cố định) | GATE-OFFLINE | So clean engine paired tuyệt đối | Ghost, fringe, phá art (art_grad_ratio) | Wudang 102 + ch124 46 slice | Eval-only mode sẵn | Boxes/masks cố định nên không đo được lỗi detect/mask upstream; ch124 gate từng vỡ vì `split_waist_boxes` bị gỡ |
| 56 | P0 series-holdout eval lock (367 ca: glow 40, screentone 22, flat 78, sfx_nonglow 135, hard_negative 92; CTD glyph-core IoU/F1 + retention ≥12/29; LaMa ghost/fringe/screentone Δ; Kiuyha lost; 3 seed, >2σ/<1σ, bootstrap CI) | GATE-OFFLINE | Thước đo duy nhất so arm train, cấm train trên holdout series | Hồi quy theo stratum, nhiễm train | Oracle-mask: Wudang −8,90 CI[−15,16,−3,43]; ch124 −20,45 CI[−31,49,−10,84] | Full run 49539412060 | Oracle là silver (eye-validated), không phải GT alpha thật; glow dựa chủ yếu wudang+ch124; surv/chc/cha nhiễm legacy Kiuyha r7; ghost_pct không dùng được trên nền ch124 — phải dẫn bằng gv3 + mắt |
| 57 | DM10G B/W deploy gate (4 gate đăng ký trước: outside-MAE, ghost thắng W0, không nổ 001_64, wall ≤1,2×) | GATE-OFFLINE | Chốt deploy dilation+guard | Screentone hỏng, glyph tái sinh | 31 trang B/W paired + s40/s80 forced | ×1,012 | Gate B/W dùng box/mask tái tạo (không phải job showcase gốc); seam +1,16 chỉ eye-check crop quyết định, chưa đo seam toàn chapter |
| 58 | Border survival audit (surv/sector/ghost per box, gate.json/gate3.json/gate_extended.json) | GATE-OFFLINE | Đo viền bubble sống sót sau clean | Viền bị ăn | gate 27 box: hư 9→0; gate3 19 box: 6→0; extended 29 box: 7 surv=null, 11 residual ≥0,15 | Rẻ (so pixel viền) | Audit chỉ đo box có bubble geometry đo được; 7/29 extended không đo được (surv=null, residual=1,0 — metric bão hoà ngoài bubble). Audit là đo sau khi job xong, không chặn trong job |
| 59 | Release gate + Live UI smoke (CI) | GATE-OFFLINE | Chặn merge khi test/UI hỏng | Hồi quy code | Baseline 2 fails cũ (palette monochrome, repaint preserve-region) | CI | Green run ≠ pass chất lượng chương; gate không nhìn pixel chapter thật |

#### Harness thí nghiệm — đã đo, chưa ship (tất cả GATE-OFFLINE/shadow)

| # | Cơ chế | Loại | Kiểm/cứu gì | Defect class bắt được | Độ phủ / precision / recall | Wall-time | Điểm mù / lý do không ship |
|---|---|---|---|---|---|---|---|
| 60 | CTD verifier v1 (ink `\|gray−median\|>40` ngoài grown mask → retry hạ thr 0,22/0,14, accept khi residue giảm, ≤2 vòng) | GATE-OFFLINE | Mask tự kiểm glyph coverage rồi retry | Residue/ghost do mask hụt | Residue −4,1% (9,46M→9,06M), ghost_risk 61→56 (sửa 12, phát sinh 7), grown +3,7%, seed0 18→18. Fire 463/604 = 77% | Mask stage ×2,3; tổng wall +~5% | Verifier đếm cả ink art → bắn thừa 77%; seed0 không cứu được bằng hạ threshold. Không ship production; giữ làm teacher/miner |
| 61 | CTD verifier v2 + scorer học được (component scorer prior → GBM LOCO AUC 0,828, P@0,5=0,434 vs prior 0,155) | GATE-OFFLINE | Chấm component uncovered bằng prob thấp + hình học glyph | Residue do component sót | v2 fire 20–30% ✓ nhưng accept 2/604, residue −0,01%, precision 0,05–0,24. GBM accept 12/604 nhưng residue chỉ −0,11% (v1: −4,15%) | ~0 thêm (shadow) | Acceptance tự tham chiếu: đo precision so với `textlike_mask` suy từ chính prior score → scorer học được cũng không thắng cổng. Thiếu nhãn GT thật. Giá trị thật: 619 rejected components + seed0 split làm hard-case |
| 62 | Cascade Hayai→LaMa (verifier ghost_pct > τ → LaMa clean lại) | GATE-OFFLINE (đã xoá) | Leo thang engine khi Hayai fail | Ghost của Hayai | Vòng 1: cascade ghost 23,63 tệ hơn Hayai-only 22,99 (giúp 19/hại 32 slice). Vòng 2: oracle chỉ mua −0,80 ghost (10/127 box); predictor R²=0,10, 0 box qua cổng | Cascade 327s vs Hayai 90s/102 slice | Leo thang lên engine yếu hơn = đốt compute để tệ đi. Vùng Hayai tệ nhất (top15 ghost) winner cũng không cứu được (oracle leo 0 box ở đó) |
| 63 | Kiuyha TTA 1.5× tại S0 | GATE-OFFLINE (đã xoá) | Thêm lượt scale 1,5× merge union | Lost dialogue do thang đo | Lost 10→10 (sửa 1, phát sinh 1), mask_ghost +1,0% | t_detect +27% | S0 đã đa lượt — TTA trùng thông tin. Baseline main tái lập đúng số pin cũ ở vòng 2 |
| 64 | S0 disagreement miner (cluster bất đồng giữa 6 lượt S0 + GT overlap) | GATE-OFFLINE (shadow, GIỮ làm mỏ) | Đào hard-case từ bất đồng lượt | — (máy đào, không sửa output) | 1.131 cluster xuất ra; disagreement rate 79–86% (bão hoà: lượt S0 là chuyên gia rời nhau, singleton đa số) | ~0 compute thêm | Metric đo chuyên môn hoá lượt, không đo uncertainty → không dùng làm cổng được. Sau khi trừ holdout wudang, mỏ còn Kowloon 285 cluster |
| 65 | Targeted native-crop re-decode (<5% box disagreement cao) | GATE-OFFLINE (đã xoá dạng hiện tại) | Crop native đơn để confirm box nghi ngờ | Lost/false box ở vùng bất đồng | 27 box, **0 accept** (11 crop rỗng, 16 không confirm) | Nhỏ | Crop đơn không tái lập ngữ cảnh đa lượt của S0 |
| 66 | Ghost-hunt H4 (Kiuyha∧CTD trên ảnh clean) + A2 re-mask theo residual + Hayai re-clean | GATE-OFFLINE (cơ chế chứng minh, chưa ship) | Detector-in-the-loop: còn text sau clean → re-mask + re-clean | Ghost do mask hụt glyph | Precision eye pooled 0,91 (vòng 3); Wudang A2 Δghost −30,30 CI[−39,61,−21,55], helped 27/hurt 5; A1 (mask cũ) +0,25 ≈ 0 → mask mới là thành phần hoạt tính. Recall 0,235; precision eye ch124 0,417, Villainous 0/2 | Hunt+A2 +292% Wudang / +95% ch124 / +156% Villainous (cổng ≤25% FAIL) | Ba cổng chặn đều ở phía hunt: wall (Kiuyha chạy mọi box thay vì gate sau CTD-comp), escalation Wudang 13,2%, precision ch124 (FP = speed-lines + credit marks; lọc viền bubble loại <1,5% comp — gần như trơ). Trần recall ở CTD prob mù residue mờ (142 missed-GT Wudang vào mỏ) |

> Đếm: mục 1–51 production (51 mục, trong đó #41 dormant, #21 still_reads là VERIFY dùng chung cho #37) · 52–59 gate offline (8) · 60–66 harness (7). Tổng = 66. Production VERIFY thuần: #9, #10, #11, #14, #21, #22, #38, #39, #40, #42, #43, #46, #48, #49 = 14; còn lại 37 là RESCUE hoặc vòng verify-triggered-rescue.

---

### Bản đồ điểm mù theo tầng

#### Tầng Detect (Kiuyha)
- **Mù lớn nhất: không có verify "toàn slice còn chữ chưa có box".** Mọi cơ chế sau detect chỉ nhìn box đã sinh. Bằng chứng: Moonlight "BUT," (file 14) không có box trong manifest; "AH?" (file 10) sót; cột JP dọc file 8/14 ngoài mask. Editorial preflight (#43) kiểm sổ candidate, không quét pixel.
- Box giả qua được anti-junk/glyph gate rồi chết ở seed0 (11/18 seed0 là box giả) — chi phí CTD+clean lãng phí và nguy cơ mask phá art nếu box giả được authorize.
- SFX bị phân loại thành thoại (Max Level 22/43): không có verify phân loại SFX-vs-thoại độc lập; glyph gate chỉ hỏi "có giống glyph không".

#### Tầng CTD mask
- **Mù lớn nhất: mask hụt một phần glyph/dòng mà không cơ chế production nào đo coverage.** Verifier đo coverage (v1/v2/scorer) đều chưa ship. Bằng chứng: Aoashi S17 mask cắt ngang dòng 3; Moonlight "FOR 50 YEARS." mask phủ nửa bubble; P0 chứng minh ghost-glow là bệnh coverage (−34,7% khi oracle mask) — và production không có vòng nào phát hiện coverage hụt trước clean.
- Seed0 true-missed (2/18) + low-contrast (5/18): `_faint_letters` đòi neo gần seed; seed rỗng thì không có gì để neo.
- Flood phía ngược: ch124 5/18 ca CTD flood (M1 gấp 2–3× oracle, quét smear art) — mask quá rộng phá art, và ghost_pct chấm flood là tốt (metric đảo ngược).

#### Tầng lắp mask / rim guard
- **Mù lớn nhất: rim guard chỉ tồn tại khi có verified bubble_mask.** Free text, sign, logo, hộp đen, bubble mở/đôi không có geometry → không bảo vệ. Extended audit 7/29 box không đo được viền.
- Hai đường trim không nhất quán: `mask_builder` bỏ gate inside_share (bài học Star 24/68) nhưng `pipelines/manga._trim_compact_bubble_masks` vẫn gate 0,72/0,85 — đường manga giữ đúng bệnh đã sửa ở đường manhwa.
- Đánh đổi clamp↔ghost đã đo (8/27 box ghost tệ hơn sau fix) nhưng không có verify nào trong job cân hai phía per-box; clamp luôn thắng.

#### Tầng Clean
- **Mù lớn nhất: không verify art bị phá.** Logo/title/sign bị clean xoá rồi render chữ phẳng đè lên (Aoashi crest/banner/boards, Max Level title 5/56, Moonlight title 1/2) — không cơ chế nào hỏi "vùng này có phải logo nên preserve không" sau khi detect đã xếp nó là text.
- Hộp đen: LaMa lấp thành gradient xám/blob (Moonlight 7+ hộp) — smart-fill routing không có nhánh "hộp đen phẳng" được verify; DM10G không liên quan bệnh này.
- Scoreboard/graphic màn hình (Aoashi S18/S15): mask ăn vào graphic không phải thoại; clean không khôi phục được hộp đen/trắng phối cảnh.

#### Tầng hậu-clean verify
- **Mù lớn nhất: verify dùng chung prob với mask (still_reads) + ngưỡng retained 55% bỏ qua ghost một phần.** Kết hợp: ghost nửa dòng, ghost mờ, ghost ngoài seed đều lọt. Aoashi QA tự báo residue 1 trong khi mắt thấy 7 ghost.
- Leftover loop re-clean bằng mask cũ — đã chứng minh (H4 vòng 3) không sửa được gốc mask hụt, thậm chí làm tệ hơn (+0,45).
- VLM judge độc lập (`CLEAN_REVIEW_PROMPT`) tồn tại nhưng không có caller — lưới verify độc lập duy nhất đang tắt.

#### Tầng Dịch / editorial
- **Mù lớn nhất: nhân đôi text giữa 2 box chồng nhau trong cùng slice.** Seam dedup chỉ xử lý seam mirror. Bằng chứng: Max Level 53 (đuôi câu lặp), Star 42, Moonlight "KHỐN NẠN"×3 (3 object chồng).
- Dịch sai nghĩa/thiếu ý không bị bắt (KAMABOKO-CHAN, thiếu "50 năm"): leak-check chỉ kiểm ngôn ngữ.
- Re-inpaint proposal nuốt lỗi im lặng; re-clean sau render không kích hoạt re-render (render-loss bug tái hiện 2/2) — invariant revision không được kiểm ở finish.

#### Tầng Render
- **Mù lớn nhất: guard kiểm ink trong placement, không kiểm ink trong bubble thật / trên art.** Khi region rộng hơn bubble hoặc outline không verify được, chữ tràn art vẫn "clear". Bằng chứng: Aoashi S19 chữ tràn ngoài bubble + font 3×; Moonlight file 10 tràn ngang, file 11 đè mặt/tay.
- Undersized không bị chặn: floor chỉ chặn không-vừa, không chặn nhỏ-hơn-gốc-nhiều-lần (Moonlight 9 ca tí hon).
- Vị trí sai (badge "LIVE" render giữa màn hình, ticker dọc thay vì strip ngang — Aoashi S15) không có verify vị trí so với source letter box ngoài `spills_letter_box` ghi stats (chỉ ghi, không chặn khi frame_source=mask).

#### Tầng hệ thống / gate
- Green run ≠ pass: gate offline đo trên GT hẹp (604 box/4 chapter), pin drift (A1 rig ≠ main), nhiễm holdout từng làm số production lạc quan.
- Manifest-write fail (Errno 122) giết job không retry/degraded mode — lưới không có tầng "job sống sót qua lỗi hạ tầng".
- Mọi gate chất lượng chapter (border audit, eye scan) đều chạy sau khi job xong bởi người/agent quét — trong job không có cổng nào chặn chapter defect nặng xuất ra.

---

### Tổng hợp defect lọt lưới (bằng chứng quét mắt 2026-12-16, 4 chapter)

| Chapter | Tổng defect | Họ lớn nhất | Cơ chế lẽ ra phải bắt |
|---|---|---|---|
| Aoashi ch.404 (19 lát) | 21 mục + SFX giữ 10 lát | Ghost 7, overset 5, sai vị trí 6, sign/logo 5 | #17/#38 (ghost), #47/#48 (overset), #22/#30 (sign) |
| Max Level Returner ch.117 (57 lát) | 12 | Viền bubble 4, title/logo 2, SFX-thành-thoại 2 | #25/#26 (viền, đã fix sau quét), #9 (SFX), #44 (nhân đôi) |
| Moonlight Act ch.50 (17 trang) | 40 (Nặng 11) | Chữ gốc sót 9 vùng + ghost hộp đen 7, undersized 9, viền/art 9, overset 7 | #1/#13 (sót box), #17/#38 (ghost), #48 (undersized), #30 (hộp đen) |
| Star of a Supreme Ruler ch.27 (74 lát) | Viền 15 lát + 7 mục khác | Viền/mất bubble 15 | #25/#26/#28 (đã fix, gate 9→0 và 6→0 hư) |

Mất thoại hội thoại: Aoashi 0, Max Level 0, Star 0 — nhưng Moonlight có 4 vùng thoại/narration EN sót ("BUT,", 2 hộp đen file 15, "AH?") mà QA cũ báo "lost dialogue 0". Đây là bằng chứng trực tiếp rằng lưới hiện tại không đo được lost dialogue thật trong job.

### OPEN / giới hạn của bản kiểm kê này

- Một số cơ chế production không có số paired trong các report đã đọc (ghi "không có số riêng") — độ phủ của chúng chưa từng được đo độc lập; đó tự nó là một điểm mù của lưới.
- Số wall-time production per-mechanism (leftover loop, repair, rim guard) không được tách trong report; chỉ có số rig/gate.
- `CLEAN_REVIEW_PROMPT` không có caller được xác minh bằng grep toàn `app/` tại main-fresh-wt ngày 2026-12-16; nếu caller nằm ngoài `app/` (script ngoài) thì kết luận dormant cần sửa.
- A1 suppressor S3/rescue Rb được xác minh chỉ có trong rig `tools/ctd-a1-e2e`, không có trong `app/detector/ctd_mask.py` main.


---

## Phụ lục C — Raw trio benchmark (raw-trio/REPORT.md)

## RAW TRIO BENCHMARK — Kiuyha → CTD → LaMa chạy thô (2026-12-16)

Lệnh user 2026-12-16 10:53 +07: "đo 3 model khi kết hợp với nhau nhưng chạy thô trước".
Chỉ đo + báo số. Không sửa production config, không deploy.

### Headline

| Chỉ số | Số |
|---|---|
| Lát sạch end-to-end chạy THÔ — P0 lock (161 lát, 367 ca) | **9.94%** (16/161); case-clean 22.89% |
| Lát sạch THÔ — chapter thật, paired (151 lát, 510 bubble) | **27.81%**; bubble-clean 44.71% |
| Rescue hiện tại gánh (app − thô, slice-clean paired, loại bubble preserve) | **+4.46pp** CI [−0.89, +9.82] (n=112 lát) — CI chứa 0 |
| Lưới bất biến mô phỏng (net − thô, cùng điều kiện) | **+4.46pp** CI [+0.89, +8.04] — bằng rescue, có ý nghĩa thống kê |
| P0: net − thô slice-clean | **+5.59pp** CI [+2.48, +9.32] (9.94% → 15.53%) |

Điểm gãy tương tác lớn nhất: **mask của CTD phủ thiếu thân chữ** (glow halo coverage 0.078; SFX mask chỉ ăn viền nét, thân chữ còn nguyên sau clean — mắt xác nhận wudang-001_67-b01). Điểm gãy tương tác thứ hai: **chuỗi frame sát viền → mask chạm viền → LaMa ăn viền** — 100% ca hỏng viền ở P0 (37/37) và 33/34 ở chapter đều có mask∩viền > 0, và dự báo được từ mask trước khi clean (P0: 37/37 đúng, 0 ca bất ngờ).

### Cách đo (định nghĩa THÔ, khóa trước khi chạy)

- **Kiuyha RAW**: `kiuyha-tuned-nextleg.onnx` (md5 `01026e2082a6717a9a1b232313533e01`), decode+NMS conf 0.25, 1 model duy nhất. Không aux model, không overview/halves, không pad box, không merge/split/anti-junk.
- **CTD RAW**: `ctd_seg.onnx` V2 combo (md5 `c06e98fd6c3ba380f8dd7aaab36f6f2c`) qua `ctd_mask.probability()` của app (fusion đa scale là wrapper suy luận của model), mask = prob > 0.3 trên crop có context pad, cắt trong frame. Không faint-letter/grow/fringe/plate, không rim guard, không A1.
- **LaMa RAW**: `lama-winner-a125-opset18.onnx` (md5 `f6066a53e9907c2a4b2284ac71b69cde`), 1 lượt theo nhóm mask, crop = bbox mask + 48, mask giữ nguyên (không DM10G dilation), dán đúng pixel mask (không smart-fill/feather/re-clean).
- **4 arm/ca P0**: raw / oracle_frame (CTD chạy trong bbox(core∪oracle)+8) / oracle_mask (file oracle cho glow; core+halo dilate3+close cắt GT+24 cho phần còn lại) / net (không dùng GT: mở mask tới ink lệch nền >25 + prob CTD ≥0.08 trong dải ≤19px quanh mask thô, cắt dải viền bubble, clean lại 1 lần).
- **Bất biến "sạch"**: không lost; glyph nằm trong frame (core ngoài frame = 0); border survival ≥0.95 và sector xấu nhất ≥0.8 (khi đo được viền); ghost_pct ≤5 trên eval mask neo GT (core∪oracle + thành phần mask chạm dilate(GT,16); chapter: letters ∪ mask∩dilate(letters,16)). Hard-negative sạch = không frame khớp nào vẽ ≥100px mask.
- **Taxonomy** (ưu tiên): lost_kiuyha / frame_induced (raw bẩn, oracle-frame sạch) / ctd_mask (oracle-frame bẩn, oracle-mask sạch) / lama_prior (oracle-mask vẫn bẩn) / fp_hardneg / clean / unclassified_no_oracle (villainous, không có core GT).
- Rig assert md5 3 model mỗi run. Run full cuối: GitHub Actions `49722252987` (main `b8915a0a7`), 6 shard success, 0 lỗi ca. Số local mini-run 5 ca khớp từng số với CI.

### P0 lock — kết quả paired (367 ca, 161 lát)

Taxonomy: lama_prior 172, clean 84, lost_kiuyha 45, fp_hardneg 36, unclassified_no_oracle 14, frame_induced 9, ctd_mask 7.

| Stratum | n | raw clean | net clean | lost | CTD IoU raw → oracle-frame | ghost raw / of / om |
|---|---|---|---|---|---|---|
| flat_dialogue | 78 | 26.92% | 35.90% | 5 | 0.5506 → 0.6172 | 11.72 / 7.80 / 8.93 |
| glow | 40 | 0% | 12.50% | 5 | 0.3054 → 0.3090 | 82.73 / 79.69 / 43.12 |
| sfx_nonglow | 135 | 4.44% | 18.52% | 27 | 0.2862 → 0.4057 | 70.65 / 73.81 / 65.86 |
| screentone | 22 | 4.55% | 9.09% | 8 | 0.3027 → 0.4608 | 59.49 / 42.90 / 39.58 |
| hard_negative | 92 | 60.87% (FP 36/92 = 39.13%) | — | 0 | — | — |

Phân rã ghost (paired, bootstrap CI):
- Δ(oracle-frame − raw) = **−4.24** CI [−6.76, −1.77] (n=326) → frame của Kiuyha gây +4.24 điểm ghost so với frame oracle.
- Δ(oracle-mask − oracle-frame) = **−10.64** CI [−13.21, −8.11] → mask của CTD gây +10.64 điểm ghost so với mask oracle.
- Phần còn lại (ghost với mask oracle = 45.25 trung bình) nằm ở khâu clean/mask-oracle — xem phân rã lama_prior bên dưới, không gán hết cho LaMa.

#### Tầng Kiuyha

- Lost dialogue 18/140 (12.86%); loại raw-crop series (surv/chc/cha/mta/sm, spec OPEN-1 loại khỏi kết luận Kiuyha): lost 12/133 (9.02%) — flat 1, glow 4, screentone 7.
- Core nằm ngoài frame ở 166 ca (đa số phần ngoài rất nhỏ: chỉ 4 ca rớt sạch *duy nhất* vì containment, 2 ca trong số đó phần ngoài ≤1%).
- Match IoU trung vị (ca khớp) 0.5416 — frame thô lỏng, là nguồn của ΔIoU CTD bên dưới.
- Frame cách viền bubble ≤8px: 33 ca (P0 đo được viền).

#### Tầng CTD

- IoU raw 0.3285 vs oracle-frame 0.4203; Δ paired **+0.1035** CI [+0.0835, +0.1245] (n=316) → khoảng 1/4 chất lượng mask mất vì frame, phần còn lại là bản thân CTD.
- **Glow halo coverage 0.0783** — mask chỉ phủ 7.8% quầng sáng. Đây là điểm gãy lớn nhất: mắt thấy halo cháy xuyên qua fill của LaMa (wudang-001_05-b00: ghost 78.48 → net 6.22 khi mask phủ halo).
- Core-miss share trung bình 0.4347 (43% ink core không nằm trong mask — bị kéo bởi SFX/glow).
- CTD im lặng hoàn toàn (mask 0px dù có frame): 64 ca; với frame oracle vẫn 23 ca.
- Overflow neo GT: 51 ca, tổng 46,634px mask tràn ngoài frame chạm vùng GT.
- Mask chạm viền bubble: 42 ca; dự báo survival <0.95 từ mask: 37 ca.

#### Tầng LaMa + phân rã lama_prior (172 ca)

lama_prior không phải một khối "LaMa yếu". Phân rã theo kiểu hỏng của arm oracle-mask:

| Nhóm | n | Cơ chế |
|---|---|---|
| flat_dialogue hỏng viền (om_surv <0.95, ghost ok) | 31 (+1 both) | Mask oracle (core+halo) cũng chạm viền → LaMa dán đè viền. Tương tác mask×viền, net cắt viền sửa được (net_surv = 1.0 ở các ca mẫu). Không phải prior của LaMa. |
| sfx_nonglow hỏng ghost | 89 | Mắt xác nhận (wudang-001_67-b01): mask CTD + mask oracle (core bạc 541px) chỉ phủ viền nét, **thân chữ SFX không nằm trong mask nào** → LaMa không có gì để xóa. gv3 residual >0.6 ở 67/89 (dư cấu trúc thật) nhưng nguyên nhân là coverage của mask/core GT, không phải LaMa từ chối xóa. Net mở mask theo ink lệch nền: Δghost −37.91 CI [−42.18, −33.22], vẫn còn viền trắng sót. |
| glow hỏng ghost | 29 | Mask oracle (file) đưa ghost 79.69 → 43.12 (Δ −36.57 CI [−44.52, −28.49]) nhưng vẫn >5: LaMa fill trên quầng sáng còn dư sáng. Đây là phần prior thật của LaMa trên glow. |
| flat ghost | 11 | Dư ink thật sau mask oracle (gv3>0.6: 7 ca flat). |
| screentone | 10 | Δghost oracle-frame −16.60 (frame là nút thắt chính ở screentone), oracle-mask thêm −3.32 CI chứa 0. |

Screentone damage: art_grad_ratio raw 0.613 vs oracle-mask 0.423 (lý tưởng 1.0) — clean thô làm phẳng screentone mạnh; mask oracle giảm một phần.

#### Chuỗi viền bubble (tương tác 3 model)

- P0 (43 ca đo được viền): hỏng viền 37; **cả 37 đều có mask∩viền >0 và pred_surv <0.95**; 0 ca pred-ok-mà-hỏng. Δ(actual − pred) = −0.0143 CI [−0.0487, +0.0048] → LaMa thô **không dựng lại viền**: survival thực = survival dự báo từ mask. Hỏng viền là quyết định ở tầng mask, dự báo được trước clean.
- Chapter (418 bubble đo được viền): hỏng 34; 33/34 có mask∩viền >0; pred bắt 33/34, báo động giả 16, bất ngờ 1. Chuỗi đầy đủ (frame→viền ≤8px + mask∩viền >0 + hỏng): 20 bubble; frame xa >8px vẫn hỏng: 13 (mask tự bò tới viền); mask∩viền =0 mà hỏng: 1.
- Phân bố survival khi hỏng: P0 16/37 dưới 0.80 (hỏng thật), 9/37 trong [0.90, 0.95) (sát ngưỡng — mắt thấy viền còn nguyên ở ch124-001_20-b01, surv 0.89: LaMa vẽ lại viền nhạt hơn ngưỡng ink 110). Ngưỡng surv ≥0.90 thay 0.95: slice-clean P0 9.94% → 10.56% (không đổi kết luận).

#### Lưới bất biến mô phỏng (net) trên P0

- Bắt (flag): 283 ca raw bẩn. Cứu về sạch: **32 (11.31%)** — lama_prior 18, ctd_mask 5, unclassified 5, frame_induced 4. Slice-clean +5.59pp CI [+2.48, +9.32].
- Không cứu được: lama_prior 154, lost 45, fp 36 — lưới không sửa được lost/FP (không có frame/mask để sửa) và phần lớn dư ghost SFX/glow sau 1 vòng mở mask.
- **Net gây hại ghost ở flat_dialogue**: Δghost(net−raw) = **+20.86** CI [+12.23, +29.76] (n=52); 36/40 ca net-hại-ghost là flat. Mắt xác nhận cơ chế (ch124-001_06-b02, ch124-001_20-b01): raw đã sạch, mask mở rộng mù → LaMa **tái sinh nét chữ** ("SPLAK" đọc được). Net không biến ca sạch thành bẩn ở P0 (0 ca) vì các ca bị hại vốn đã bẩn viền, nhưng ghost tăng thật.
- Kết luận thiết kế: lưới đúng phải là **kiểm chứng rồi mới sửa** — chỉ mở mask vào vùng còn dư ink sau clean thô (residual-gated), cắt viền luôn khi đo được viền. Mở mask mù như bản mô phỏng này hại flat và vẫn thiếu ở glow/SFX.

### Chapter thật — paired thô vs app vs net (510 bubble, 151 lát paired)

Bubble preserve (app cố ý không clean: credits/watermark) = 143/510 (MLR 117, Star 21, Aoashi 5, Moonlight 0) — loại khỏi so sánh app cho công bằng; số thô gồm cả preserve nằm trong `aggregate.json`.

Loại preserve (367 bubble, 112 lát):

| Arm | Bubble-clean | Slice-clean |
|---|---|---|
| Thô | 58.04% | 48.21% |
| App hiện tại (rescue) | 64.58% | 52.68% |
| Thô + net | 70.57% | 52.68% |

- Rescue gánh slice: **+4.46pp** CI [−0.89, +9.82]. Net gánh slice: **+4.46pp** CI [+0.89, +8.04].
- Δghost(app − raw) = +2.72 CI [−0.17, +5.69] (app tốt hơn 54 bubble, tệ hơn 62, hòa 251) → rescue hiện tại **không** thắng thô ở ghost trên bubble nó clean.
- Δsurv(app − raw) = −0.0150 CI [−0.0312, −0.0003] → viền app tệ hơn thô một chút (mask tay phủ cả bubble — đúng nguyên nhân đội chẩn đoán đã kết luận 2026-12-16). Hỏng viền: app 46 vs thô 34 (418 bubble đo được viền).
- Net chapter: flag 282 bubble bẩn, cứu 59; biến sạch→bẩn 3 bubble; hại ghost >5 ở 24 bubble.
- Lost box thô: 47/510 (MLR 25/157 nặng nhất). FP frame thô: 35 (sau guard letters; bản đo đầu 326 là đếm trùng frame tách của cùng chữ).
- Showcase không paired app (data processed đã mất): villainous-ch slice-clean thô 81.82% (55 lát), kunon-ch 76.19% (21 trang) — chỉ đo ghost trên union mask, không so app được.

Theo chapter (loại preserve, slice-clean thô/app/net): Star 69.64/76.79/75.00 (56 lát); MLR 55.00/60.00/55.00 (20 lát); Moonlight 11.76/11.76/17.65 (17 lát, 124 bubble — lát dày, 1 bubble hỏng giết cả lát); Aoashi 10.53/10.53/15.79 (19 lát).

Đối chiếu mắt (scan đội bubble-border-fix 2026-12-16, trang render cuối gồm cả lỗi render/dịch ngoài phạm vi trio): Star eye-clean 70.3%, MLR 78.9%, Aoashi 57.9%, Moonlight 11.8%. Số metric ở đây chặt hơn mắt (ghost ≤5, surv ≥0.95, sector ≥0.8 trên tầng clean): Moonlight khớp mắt (11.76% cả hai), Aoashi metric thấp hơn mắt rõ (10.53% vs 57.9%) — một phần do ngưỡng ghost/viền chặt, một phần render che được dư mờ. Độ nhạy ghost ≤9/≤15: chapter slice-clean thô 27.81% → 31.13% → 33.11% (paired gồm preserve); thứ hạng arm không đổi.

### Trả lời 3 câu hỏi của lệnh đo

1. **Tỉ lệ lát sạch thô end-to-end**: P0 **9.94%** (16/161); chapter thật paired **27.81%** (gồm preserve) / 48.21% (loại preserve, 112 lát). Bubble-clean thô 44.71% (510 bubble).
2. **Điểm gãy tương tác lớn nhất**: coverage của mask CTD trên thân chữ không-phẳng — glow halo 7.8% được phủ, SFX thân chữ nằm ngoài mask (ghost om vẫn 65.86 vì mask oracle bạc cũng hụt thân chữ). Δghost do mask = +10.64 CI [8.11, 13.21], do frame = +4.24 CI [1.77, 6.76]. Chuỗi viền là điểm gãy tương tác thuần túy nhất: hỏng viền 100% qua mask∩viền và dự báo được 100% ở P0 trước clean.
3. **Rescue gánh bao nhiêu / lưới bắt bao nhiêu**: rescue hiện tại +4.46pp slice-clean (CI chứa 0 — không chứng minh được >0 trên 112 lát); lưới mô phỏng +4.46pp (CI [+0.89, +8.04]) và cứu 32/283 ca P0 bị bắt, 59/282 bubble chapter. Lưới hiện tại còn hại flat (+20.86 ghost) — bản lưới đúng (residual-gated + cắt viền) chưa được đo, đây là việc thiết kế tiếp theo.

### Giới hạn + OPEN

- **Manga routing**: Aoashi/Moonlight đo bằng Kiuyha manhwa nextleg theo danh sách model của lệnh đo; production manga route `kiuyha-manga-yolo26s`. Số manga gồm cả khác biệt routing — không tách được trong run này.
- **Oracle SFX yếu**: core bạc (prob/ink) hụt thân chữ SFX → taxonomy lama_prior cho SFX là cận trên của lỗi LaMa, cận dưới của lỗi coverage. Cần oracle thân chữ SFX để tách dứt điểm (OPEN).
- **Villainous P0** không có core GT (12-14 ca unclassified); villainous-ch/kunon-ch không paired app (data processed mất — OPEN từ trước, cần rerun + quyết định của user).
- **Ngưỡng ghost ≤5 / surv ≥0.95 chặt hơn mắt**: đã báo độ nhạy ≤9/≤15 và surv 0.90; thứ hạng arm và các Δ paired không đổi dấu.
- **Rim đo được**: P0 43/78 flat + 3/22 screentone (flood-interior); caption không viền kín không đo được viền — chapter mang phần đo viền chính (418/510).
- **Net chưa tối ưu**: 1 vòng mở mask mù. Thiết kế lưới residual-gated + vòng kiểm chứng lặp là việc của đội safety-net, số ở đây là baseline của lưới mù.
- Gate đỏ có từ trước, ngoài phạm vi: Release gate fail trên commit lama-d6 trước các push raw-trio (run `49715015571`); `ctd-aft-precision-train` fail 0s không log. Push raw-trio chỉ chạm `tools/` + workflow (không app/**, không kích ai-cost).

### File số liệu

- `aggregate.json` — tổng hợp chính (P0/chapter, taxonomy, Δ paired + CI)
- `analysis2.json` — độ nhạy ngưỡng, phân rã ghost theo stratum, pred-vs-actual viền, helped/hurt app-vs-raw
- `per_case.csv` (367 ca), `per_bubble.csv` (510 bubble), `per_slice.csv` (404 lát) — paired theo ca/bubble/lát
- `paired_p0.csv`, `paired_chapters.csv` — bảng paired rút gọn
- `preserve_flags.json` — cờ bubble preserve theo (chapter, slice, box_id)
- `eye/` — sheet mắt quyết định: wudang-001_05-b00 (glow halo), wudang-001_67-b01 (SFX thân chữ ngoài mask), ch124-001_06-b02 + ch124-001_20-b01 (net tái sinh chữ trên flat), mlr-page_002 (SFX chapter: raw sót bóng trắng, net sạch)
- Rig: `rig/raw_trio_rig.py` (+ bản trên main `tools/raw-trio/`), `rig/aggregate.py`, `rig/analyze2.py`, `rig/prep_data.py`. Artifact run `49722252987` trong `full2/`.
