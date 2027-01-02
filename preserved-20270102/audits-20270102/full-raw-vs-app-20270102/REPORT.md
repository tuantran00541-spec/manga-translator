# Full Kiuyha + CTD + LaMa thô vs bản code app — 2027-01-02

Lệnh user nguyên văn: “Thử chạy full kiuyha ctd và lama xem so bản thô với bản code app trên những lát sót chữ đi”

Phạm vi: code `a14df763` nhánh `feat-project`, không sửa code app, không commit/push, không chạy chapter dịch, không gọi API (hybrid inpaint tắt và bị ép tắt trong script). Luật áp khi chấm: SFX/credit preserve nguyên, không tính preserve là lỗi; phía nào clean phá SFX/credit/art thì ghi rõ.

## Kết luận trước

- **Bản thô không đạt chất lượng clean dùng được trên lát có chữ.** Chấm mắt 26 lát (sạch/nhẹ/nặng): thô **9 sạch / 3 nhẹ / 14 nặng**, app **15 sạch / 9 nhẹ / 2 nặng**. Tính điểm sạch=2, nhẹ=1, nặng=0: thô 21/52 (**40%**), app 39/52 (**75%**); thô đạt khoảng **54% điểm của app**. Nhưng 9 lát sạch của thô đều là lát art/không chữ; riêng 17 lát có chữ thô chỉ **0 sạch / 3 nhẹ / 14 nặng**, app **6 sạch / 9 nhẹ / 2 nặng**.
- **Lỗi chí mạng của bản thô không nằm ở Kiuyha hay CTD, mà ở mask không grow/dilate + LaMa chạy mọi box.** Mask CTD thô bám đúng nét chữ, nhưng viền antialias/glow ngoài threshold 0,3 còn nguyên; LaMa tô trắng lên mask nên bubble trắng còn ghost chữ đọc được, hộp UI tối thành vệt trắng, SFX/credit bị xé thành vệt sáng. Đây là bằng chứng trực tiếp rằng mask grow/fringe/rim guard và smart-fill/router của app là bảo vệ thật, không phải code cứu model vô ích.
- **Bản thô còn chậm hơn bản app ở tầng clean.** Tổng 26 lát: thô **172,2s** (trung bình 6,62s/lát, median 7,45s), app **114,6s** (trung bình 4,41s/lát, median 2,35s). Detect+CTD thô nhanh hơn hẳn (0,26s/lát so với detect+segment app 1,59s/lát), nhưng LaMa thô chạy **96 lượt** tốn 165,5s, trong khi app chỉ chạy LaMa **29 lượt** và dùng smart-fill **35 vùng** nên inpaint chỉ 62,1s. Code app ở tầng clean vừa tăng chất lượng vừa giảm thời gian.
- **App vẫn còn lỗi thật**: 2 lát nặng là Monster ch14 p066 còn nguyên dòng “I'M GOING” và Pick ch1 p051 còn bubble trên cùng + 4 hộp UI EN do preserve/skip exclusion giữ lại chữ cần tẩy. Ngoài ra app làm biến dạng SFX “DROOP” thành dạng giống “VROOP” ở Monster ch14 p041, xóa hẳn badge LIVE ở Monster ch14 p006, và verify-cleanup vẫn ghi **35 residue regions** trên tập này.
- **SFX/credit**: bản thô phá SFX/credit ở hầu hết lát có chúng (DROOP, FLINCH, credit/end-card Monster ch14 p066, SFX Hàn Pick ch18 p001/ch5 p031/ch20 p025). App giữ nguyên gần như toàn bộ, trừ hai ca nhẹ nêu trên. Preserve/skip exclusion là khâu mua được nhiều chất lượng nhất so với chi phí.

## Phương pháp

Tập lát: 22 lát của thử nghiệm detect trước (`~/workspace/kiuyha-raw-vs-app-20270102/`) cộng 4 lát retained-ink nặng nhất của Pick Me Up đêm 2027-01-01→02 (ch4 p061: 15 residue regions, ch24 p059: 9, ch21 p019: 8, ch20 p025: 6), tổng **26 lát**.

**A. Bản thô**: Kiuyha `kiuyha-tuned-nextleg.onnx` một lượt, conf 0,25, fast NMS → CTD `ctd_seg.onnx` chạy probability scale 1,0 trên đúng crop từng box, threshold 0,3 (knob `mask.ink_threshold` mặc định), không pad/grow/dilate/fringe/rim guard → LaMa trực tiếp trên crop box + 64px context, composite chỉ pixel trong mask, không smart-fill/router/preserve/verify/repaint. Model LaMa dùng cùng file app đang load (`lama-winner-a125-opset18.onnx`, dynamic, cap cạnh dài 640 như app) để cô lập khác biệt ở code chứ không ở weights; crop +64px context và cap 640 là tham số tối thiểu buộc phải chọn.

**B. Bản code app**: `detect_fast_boxes()` chạy tươi để đo detect; clean chạy đúng `ChapterPipeline._process_page(pre_detected=True)` với trạng thái Pass1 trong manifest (geometry box, `preserve_regions`, `pass1_skip_clean`) nhưng mask/letters bị xóa để deferred CTD segment, preserve exclusion, inpaint router smart-fill/screentone/LaMa + rim guard và verify-cleanup đều chạy lại thật. Thời gian app gồm detect tươi + toàn bộ clean wall (segment, inpaint, verify, balloon plan, ghi file). Không dịch/render, không seam supplemental cấp chapter, không pre-render rescue (thuộc đường render).

Đo thời gian sau warm-up model và các shape LaMa 256/384/512/640; chạy theo cụm 6–7 lát/process vì chạy liền 26 lát bị OOM kill ở lát thứ 10 (session OpenVINO phình bộ nhớ). Số tuyệt đối còn chịu ảnh hưởng biên dịch shape OpenVINO theo crop, nên tỉ lệ và số lượt model đáng tin hơn từng giây lẻ.

Thang chấm mắt: **sạch** = không residue/damage nhìn thấy, preserve nguyên; **nhẹ** = ghost mờ, sót nhãn nhỏ hoặc hư hại UI nhỏ; **nặng** = chữ còn đọc được, vệt trắng/smear rõ, hoặc SFX/credit/art bị phá.

## Thời gian theo tầng (số đo thật, 26 lát)

| Tầng | Thô mean | Thô median | Thô tổng | App mean | App median | App tổng |
|---|---:|---:|---:|---:|---:|---:|
| Kiuyha detect | 0,121 | 0,118 | 3,14 | 0,833 | 0,583 | 21,66 |
| CTD / segment | 0,137 | 0,143 | 3,57 | 0,758 | 0,403 | 19,70 |
| LaMa / inpaint | 6,366 | 7,084 | 165,52 | 2,387 | 0,042 | 62,07 |
| Code phụ clean (verify/balloon/ghi) | 0 | 0 | 0 | ~1,19 | — | ~31,2 |
| **Tổng/lát** | **6,624** | **7,447** | **172,23** | **4,409** | **2,345** | **114,63** |

Số lượt model: thô 100 box → 96 lượt LaMa; app 138 box detect, 137 box manifest, 59 preserve regions, 55 box skip-clean, chỉ 70 box vào inpaint, 60 cluster, 35 smart-fill regions, 25 LaMa regions / 29 lượt model. Median inpaint app gần 0 vì hơn nửa lát được smart-fill hoặc không có box cần tẩy.

## Bảng từng lát

| Lát | Lý do | Box thô/app | t thô/app (s) | Thô | App | Nhận định |
|---|---|---:|---:|---|---|---|
| Monster ch14 p033 | zero-box art | 0/0 | 0,15/0,90 | sạch | sạch | Không chữ, hai phía nguyên trạng |
| Monster ch14 p048 | zero-box art | 0/0 | 0,10/2,64 | sạch | sạch | Không chữ; app tốn detect multi-pass trên lát 5.256px |
| Monster ch14 p041 | DROOP còn EN | 2/2 | 7,20/6,10 | **nặng** | nhẹ | Thô ghost chữ trong bubble + phá DROOP; app bubble sạch nhưng DROOP biến dạng giống “VROOP” |
| Monster ch14 p066 | double-text | 10/14 | 14,00/4,32 | **nặng** | **nặng** | Thô xóa credit/end-card + badge LIVE; app giữ credit nhưng còn nguyên “I'M GOING” |
| Monster ch15 p016 | zero-box art | 0/0 | 0,09/0,56 | sạch | sạch | Không chữ |
| Monster ch16 p065 | zero-box art | 0/0 | 0,10/0,67 | sạch | sạch | Không chữ |
| Monster ch16 p035 | hộp trống | 0/0 | 0,09/0,56 | sạch | sạch | Raw tự trống, lỗi source/slicer |
| Monster ch16 p008 | FLINCH còn EN | 4/5 | 5,11/1,11 | **nặng** | sạch | Thô phá FLINCH + watermark; app giữ SFX, bubble sạch |
| Pick ch1 p029 | zero-box art | 0/0 | 0,13/0,76 | sạch | sạch | Không chữ |
| Pick ch1 p032 | label shield EN | 5/8 | 12,83/13,14 | **nặng** | nhẹ | Thô ghost bubble + label thành vệt đỏ; app bubble sạch, label EN còn nguyên do preserve |
| Pick ch2 p018 | double-text nhẹ | 5/9 | 8,85/4,79 | **nặng** | sạch | Thô hộp UI tối thành vệt trắng; app smart-fill sạch, SFX nguyên |
| Pick ch11 p017 | zero-box art | 0/0 | 0,10/1,62 | sạch | sạch | Không chữ |
| Pick ch15 p001 | zero-box SFX | 1/0 | 2,55/0,80 | nhẹ | sạch | Thô tẩy một phần SFX Hàn thành vệt trắng; app không đụng |
| Pick ch23 p038 | REWARD | 4/5 | 4,95/1,00 | **nặng** | nhẹ | Thô còn REWARD + smear, phá dòng MVP; app sạch trừ dòng MVP EN còn |
| Pick ch5 p044 | zero-box SFX nhỏ | 0/0 | 0,15/0,87 | sạch | sạch | SFX nhỏ cả hai không bắt, preserve nguyên |
| Pick ch8 p025 | zero-box art | 0/0 | 0,12/1,56 | sạch | sạch | Không chữ |
| Pick ch26 p021 | nhãn thẻ | 4/14 | 16,29/11,79 | **nặng** | nhẹ | Thô ghost 3 bubble + hụt nhãn thẻ; app bubble sạch nhưng nhãn thẻ vẫn còn EN do skip/preserve |
| Pick ch1 p051 | lát 5.930px | 13/17 | 18,43/5,34 | **nặng** | **nặng** | Thô vệt trắng 4 hộp UI + ghost SFX; app còn bubble trên + 4 hộp UI EN |
| Pick ch7 p020 | nhãn thẻ nghiêng | 8/9 | 8,75/1,15 | **nặng** | nhẹ | Thô xóa/smear tên thẻ; app giữ tên, narration còn ghost rất mờ |
| Monster ch14 p006 | UI stream | 6/8 | 7,69/5,39 | nhẹ | nhẹ | Thô còn vệt badge LIVE; app xóa hẳn badge LIVE, bubble/chat sạch |
| Pick ch18 p001 | SFX Hàn | 2/5 | 9,75/2,05 | **nặng** | sạch | Thô SFX thành ghost trắng; app nguyên trạng |
| Pick ch5 p031 | missing_translation | 5/9 | 12,43/4,94 | **nặng** | sạch | Thô ghost bubble + phá một SFX; app sạch, SFX nguyên |
| Pick ch4 p061 | retained ink 15 | 11/11 | 11,22/8,24 | **nặng** | nhẹ | Thô nhãn bản đồ thành vệt trắng; app nhãn đen sạch, nhãn trên bản đồ còn residue mờ (9 regions) |
| Pick ch24 p059 | retained ink 9 | 9/9 | 9,94/19,92 | **nặng** | nhẹ | Thô smear nhãn tầng + phá art; app sạch trừ “9TH/8TH” còn một phần |
| Pick ch21 p019 | retained ink 8 | 5/7 | 11,04/8,23 | **nặng** | nhẹ | Thô vệt trắng hộp UI + chữ nhỏ; app sạch trừ chữ phụ nhỏ bên bubble |
| Pick ch20 p025 | retained ink 6 | 6/6 | 10,17/6,19 | **nặng** | sạch | Thô phá SFX + smear chữ phụ; app sạch, SFX nguyên |

## Lỗi thuộc về tầng nào

1. **Detector thiếu box**: chỉ rõ ở nhãn thẻ/UI nhỏ lát dài (Pick ch26 p021 thô hụt 7 nhãn thẻ; badge LIVE Monster ch14 p006). Thoại chính trong bubble thô bắt đủ gần như toàn bộ. Đây là phần multi-pass/rescue của app mua được thật, nhưng detect app tốn gấp ~7 lần thô.
2. **CTD mask thiếu/vụn**: mask thô bám nét nhưng không phủ viền antialias/glow/outline; không grow/fringe thì LaMa để lại ghost đọc được trên bubble trắng và vệt sáng trên nền tối. App segment tốn 0,76s/lát nhưng mua được mask đủ phủ + phân loại fragment/preserve. Đây là bảo vệ thật, không phải vá triệu chứng.
3. **LaMa inpaint kém khi chạy trần**: LaMa không tự hiểu nền phẳng/UI tối; chạy mọi box vừa chậm vừa tạo vệt trắng. Smart-fill/router của app xử lý 35 vùng không cần LaMa và là lý do app nhanh hơn dù nhiều code hơn. Router/smart-fill là bảo vệ thật cả về chất lượng lẫn thời gian.
4. **Code app gây lỗi**: preserve/skip exclusion giữ lại chữ cần tẩy ở Pick ch1 p051 (bubble + UI EN), Pick ch26 p021 (nhãn thẻ EN), Pick ch1 p032 (label EN), Monster ch14 p066 (“I'M GOING”); rim/preserve restore làm biến dạng DROOP và xóa badge LIVE. Đây là mặt trái của policy: bảo vệ SFX/credit tốt nhưng phân loại sai thì chữ thật bị giữ nguyên.
5. **Verify-cleanup** không tự sửa được gì trong đường clean này, chỉ ghi 35 residue regions; giá trị của nó nằm ở blocker/rescue phía sau, không nằm ở chất lượng clean trực tiếp. Phần code phụ clean ~1,19s/lát (verify + balloon plan + ghi file) là chi phí không mua chất lượng clean ngay.

## Kết luận

Pipeline “một lát vào chỉ cần Kiuyha tìm khung, CTD tạo mask, LaMa clean” **chưa đứng được một mình** ở dạng trần: detector thì gần đủ, nhưng mask trần + LaMa trần cho clean nặng ở 14/17 lát có chữ và còn chậm hơn bản app. Khoảng cách không nằm ở số lượng code nói chung, mà ở bốn khâu cụ thể: **mask grow/fringe, preserve/skip exclusion, smart-fill/router tránh LaMa, và multi-pass cho chữ nhỏ lát dài**. Cắt các khâu đó là mất chất lượng thật.

Ngược lại, phần code app đáng cắt/gate vẫn là phần đã chỉ ra ở profile trước: braille-UI và rotated fallback trong detect (0 box ròng), page windows vô điều kiện, và verify/balloon/ghi file trong clean wall. Muốn tiến gần bản thô mà không sập chất lượng thì giữ bốn khâu bảo vệ trên, cắt phần còn lại theo điều kiện lát.

## File output

- Report này: `~/workspace/full-raw-vs-app-20270102/REPORT.md`
- Ảnh so sánh 26 lát (raw | mask thô | clean thô | clean app): `~/workspace/full-raw-vs-app-20270102/img/*.jpg`
- Số đo từng lát: `~/workspace/full-raw-vs-app-20270102/results.json`
- Script tái lập: `~/workspace/full-raw-vs-app-20270102/run_compare.py` (chạy bằng `.venv` của app, `PYTHONPATH=~/workspace/manga-main`, tham số cụm `start end`; chạy 4 cụm 0–7, 7–14, 14–20, 20–26 để tránh OOM)
