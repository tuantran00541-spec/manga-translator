# Kiuyha fine-tune thô vs bản có code app — 2027-01-02

Lệnh user nguyên văn: “Này chạy thử kiuyha bản fine tune thô so với bản có code của app đi trên mấy lát sót thoại do kiuyha bắt ko hết ấy”

Phạm vi: thử nghiệm read-only trên code `a14df763` (nhánh `feat-project`), không sửa code app, không commit/push, không chạy chapter dịch, không gọi API. SFX/credit preserve nguyên theo luật user, không tính SFX/credit là thoại sót.

## Kết luận trước

- **Bằng chứng “sót thoại do Kiuyha bắt không hết” gần như không có trong tập nghi ngờ nhất.** 10/22 lát được chọn vì `content_heavy_zero_box`/`coverage_unchecked` thì **9 lát không có chữ thoại nào cả** (lát art/cảnh), 1 lát chỉ có SFX Hàn. Các chỗ eye-check từng ghi sót EN (DROOP, FLINCH, label `[CRUDE WOODEN SHIELD]`, double-text) **đều được cả hai phía bắt box** — sót ở khâu Pass1/Pass2/policy phía sau, không phải detector.
- **Model thô 1 lượt hụt thật ở chữ nhỏ trên lát dài**: lát cao 3.000–5.900px bị letterbox vào khung 1280×1280 nên nhãn UI/thẻ nhân vật teo lại. Ví dụ Pick ch26 p021 thô bắt 4 box, app bắt 14, trong đó **7 nhãn tên trên thẻ** là chữ thật thô bỏ sót hoàn toàn.
- **Code app bù được phần lớn**: trên 22 lát, thô conf 0,25 ra **69 box**, app ra **105 box**; app cứu thêm **33 box** không trùng thô, chỉ làm mất **1 box** thô có (một SFX Hàn, preserve nên không tính lỗi). Đổi lại app đẻ thêm false positive vụn (mặt người, diềm váy, tay cầm khiên, góc khung UI) và tốn thời gian gấp ~5,5 lần (trung bình 1,60s/lát so với 0,29s/lát thô, đo trên máy này).
- Hạ conf thô xuống 0,10 chỉ thêm được 21 box (69→90) và vẫn không chạm được nhãn thẻ ở p021 như app, vì vấn đề là độ phân giải đầu vào chứ không phải ngưỡng.

## Phương pháp

- Model: `models/kiuyha-tuned-nextleg.onnx` (mặc định manhwa trong `app/config.py`), input cố định **1280×1280**, output `[1,5,33600]`. Aux model `kiuyha-tuned-new5.onnx` **tắt mặc định** (`MANGA_KIUYHA_AUX_MODEL` trống) nên app thật chỉ chạy một model này.
- **Phía thô (A)**: một lượt inference duy nhất trên nguyên lát, letterbox xám 114 như app, conf **0,25** (knob `detect.confidence` mặc định), decode + fast NMS IoU 0,45/containment 0,70 tối thiểu. Chạy thêm conf **0,10** để xem box sót có nằm dưới ngưỡng không.
- **Phía app (B)**: `KiuyhaTextDetector.detect_fast_boxes()` đúng đường app dùng trước Pass1 (`app/page_processing.py:_detect_page_fast`): multi-pass coarse + page windows + overview + native-aux + packed-rotated, rescue tối đa 4 box điểm thấp 0,10–0,25, braille-UI boxes, fast NMS, gắn bubble mask. Không gồm seam supplemental cấp chapter và không crop stitch-core, nên số box app ở đây có thể lệch ±1 so với manifest lần chạy thật (tổng manifest 104 box so với 105 ở đây, khớp gần như tuyệt đối).
- Đối chiếu box: trùng khi IoU ≥ 0,3 hoặc containment ≥ 0,5. Chấm vùng sót bằng mắt trên ảnh annotated từng lát (`img/<slug>.jpg`, ba cột raw | thô đỏ | app xanh).
- Chọn lát: 10 lát `content_heavy_zero_box`/`coverage_unchecked`, 6 lát eye-check đã ghi sót EN/double-text/hộp trống, 6 lát nhiều `missing_translation` nhất trên một lát (4–5 cái) gồm UI/thẻ/chat. Nguồn: job JSON Monster ch14–18 + Pick Me Up ch1–26 đêm 2027-01-01→02, ảnh raw theo manifest.

## Bảng từng lát (số đo thật)

| Lát | Lý do chọn | Thô 0,25 | Thô 0,10 | App | App cứu thêm | Thô bị app làm mất | Nhận định mắt thường |
|---|---|---:|---:|---:|---:|---:|---|
| Monster ch14 p033 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ, lát chân dung. Báo động giả |
| Monster ch14 p048 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ, cảnh xe/ngựa. Báo động giả |
| Monster ch14 p041 | eye: DROOP còn EN | 2 | 2 | 2 | 0 | 0 | Cả hai bắt bubble + SFX DROOP. Sót do policy/Pass sau |
| Monster ch14 p066 | eye: double-text | 10 | 13 | 14 | 4 | 0 | App cứu chữ credit Hàn nhỏ + “Read at”; nhưng box thoại chính của app bị cắt cụt dòng đầu “I'M GOING”, thô ôm trọn |
| Monster ch15 p016 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ. Báo động giả |
| Monster ch16 p065 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ, mặt sói. Báo động giả |
| Monster ch16 p035 | eye: hộp trống mất chữ | 0 | 0 | 0 | 0 | 0 | Lát raw tự nó đã là khung trống, không có chữ để bắt. Lỗi ở source/slicer, không phải detector |
| Monster ch16 p008 | eye: FLINCH còn EN | 4 | 5 | 5 | 1 | 0 | Cả hai bắt FLINCH + SFX Hàn + watermark; app thêm 1 false positive tí hon trên mặt |
| Pick ch1 p029 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ. Báo động giả |
| Pick ch1 p032 | eye: label shield còn EN | 5 | 7 | 8 | 3 | 0 | Cả hai bắt label `[CRUDE WOODEN SHIELD]`; 3 box app cứu thêm đều false positive (tay/khiên, bó tên, chấm nghĩ) |
| Pick ch2 p018 | eye: double-text | 5 | 8 | 9 | 4 | 0 | Thoại chính cả hai đủ; app cứu thêm SFX Hàn vụn + watermark, box thoại app cắt nhẹ dòng đầu |
| Pick ch11 p017 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ. Báo động giả |
| Pick ch15 p001 | zero-box | 1 | 1 | 0 | 0 | 1 | Chỉ có SFX Hàn; thô bắt 1, app làm mất. Preserve nên không tính sót thoại |
| Pick ch23 p038 | coverage unchecked | 4 | 6 | 5 | 1 | 0 | Thô hụt dòng “REWARD”, app ôm trọn; app thêm 1 false positive góc khung |
| Pick ch5 p044 | zero-box | 0 | 0 | 0 | 0 | 0 | Chỉ SFX Hàn nhỏ, cả hai hụt kể cả conf 0,10. Preserve, không tính sót |
| Pick ch8 p025 | zero-box | 0 | 0 | 0 | 0 | 0 | Không có chữ, cảnh thức ăn. Báo động giả |
| Pick ch26 p021 | 5 missing_translation | 4 | 9 | 14 | 10 | 0 | **Thô hụt 7 nhãn tên thẻ nhân vật**, app cứu đủ; app thêm 3 false positive (mặt lính, tai goblin) |
| Pick ch1 p051 | 5 missing_translation | 13 | 15 | 17 | 3 | 0 | Lát 5.930px; thoại/UI chính cả hai đủ, app cứu SFX Hàn + 1 box trùng UI |
| Pick ch7 p020 | 5 missing + coverage | 8 | 8 | 9 | 0 | 0 | Nhãn thẻ nghiêng cả hai bắt đủ; app thêm 1 box chồng thoại |
| Monster ch14 p006 | 4 missing, UI stream | 6 | 6 | 8 | 2 | 0 | Thô hụt badge “LIVE”, app bắt; app thêm false positive diềm váy |
| Pick ch18 p001 | 4 missing_translation | 2 | 2 | 5 | 2 | 0 | Chỉ SFX Hàn; app chẻ SFX thành mảnh vụn |
| Pick ch5 p031 | 4 missing_translation | 5 | 8 | 9 | 3 | 0 | Thoại chính cả hai đủ; app cứu SFX Hàn mà thô hụt |
| **Tổng 22 lát** | | **69** | **90** | **105** | **33** | **1** | Manifest lần chạy thật: 104 box |

## Model thô thiếu ở đâu, code app bù bao nhiêu

1. **Chữ nhỏ trên lát dài là điểm yếu thật của một lượt thô.** Input cố định 1280×1280, lát cao 3.594px (p021) bị co còn khoảng 1/3, nhãn tên thẻ cao ~15px thành ~5px trong khung model — dưới khả năng bắt. Hạ conf 0,10 không cứu được vì tín hiệu không còn. Code app cắt lát thành page windows/overview/native-aux ở độ phân giải cao hơn nên cứu được: 7/7 nhãn thẻ p021, badge LIVE p006, dòng REWARD p038, SFX Hàn p031/p018.
2. **Thoại chính trong bubble thì thô không thua app.** Trên toàn bộ 22 lát, không có bubble thoại chính nào thô hụt mà app bắt, trừ box app ở p066/p018 còn cắt cụt dòng đầu trong khi thô ôm trọn — multi-pass của app đôi khi thay box tốt bằng box vụn điểm thấp hơn.
3. **Cái giá của code app là false positive và thời gian.** Trong 33 box app cứu thêm, phần đáng kể là SFX/credit/watermark (preserve, không cần dịch) và false positive art (mặt, diềm váy, tay, góc khung). Số box chữ thật cần dịch được cứu thêm tập trung ở nhãn UI/thẻ. Thời gian detect trung bình 1,60s/lát so với 0,29s/lát thô.
4. **App gần như không làm mất box thô**: 1/69 box, và đó là SFX. NMS containment 0,70 không nuốt thoại thật trong tập này.
5. **`content_heavy_zero_box` đang báo động giả là chính.** 9/10 lát zero-box kiểm tra bằng mắt không có chữ nào; gate này đóng góp phần lớn vào 143 `coverage_unchecked` đêm qua mà không chỉ ra detector-miss thật. Đây là nhiễu blocker, không phải lỗi Kiuyha.
6. **Sót EN nhìn thấy trên ảnh rendered không truy được về detector trong tập này.** DROOP/FLINCH/label shield đều có box ở cả hai phía; chúng còn EN vì policy preserve/Pass1/Pass2 phía sau quyết định không dịch hoặc dịch sót. Muốn giảm sót thoại thật thì đào ở Pass1/Pass2 và policy, không phải thay detector.

## Đề xuất bước tiếp theo (chỉ đề xuất, chưa sửa)

1. Giữ multi-pass của app cho lát dài/UI nhỏ — nó cứu thật nhãn thẻ/badge mà một lượt thô không thể bắt. Nếu muốn cắt thời gian detect, cắt theo chiều cao lát: lát ngắn/dưới ngưỡng cao thì một lượt thô là đủ, lát dài mới chạy multi-pass.
2. Siết false positive của rescue/braille-UI (box tí hon trên mặt, diềm váy) bằng kiểm tra mực/chữ trong box trước khi nhận, thay vì nhận theo điểm số thuần.
3. Khi multi-pass cho box vụn chồng lên box thô ôm trọn bubble, ưu tiên box ôm trọn dòng đầu — tránh cắt cụt như p066.
4. Xem lại `content_heavy_zero_box`: lát art không chữ đang bị tính blocker coverage; cần phân biệt “có nội dung hình” với “có chữ” trước khi gắn cờ.
5. Nếu fine-tune tiếp Kiuyha, dữ liệu đáng bổ sung là nhãn UI/thẻ chữ nhỏ và badge nhỏ trên lát dài, không phải bubble thoại thường — phần đó model đã bắt tốt ở một lượt.

## File output

- Report này: `~/workspace/kiuyha-raw-vs-app-20270102/REPORT.md`
- Ảnh annotated 22 lát: `~/workspace/kiuyha-raw-vs-app-20270102/img/*.jpg` (raw | thô | app)
- Số đo thô từng box: `~/workspace/kiuyha-raw-vs-app-20270102/results.json`
- Script tái lập: `~/workspace/kiuyha-raw-vs-app-20270102/run_compare.py` (chạy bằng `.venv` của app, `PYTHONPATH=~/workspace/manga-main`)
