# Profile đường detect Kiuyha của app — cái gì ngốn thời gian nhất (2027-01-02)

Lệnh user nguyên văn: “Sao bản thô chỉ mâtd 0.29s mà bản qua app mất tận 1.6s vậy chx kể bản thô gần như bắt gần trọn vẹn rồi cần xem thử cái gì ngốn tg nhất”

Phạm vi: read-only, code `~/workspace/manga-main` nhánh `feat-project` HEAD `a14df763`, cây sạch sau khi đo. Không sửa code app, không commit/push, không chạy chapter, không gọi API. Instrumentation bằng monkeypatch ngoài code app (`profile_detect.py`, `attribution.py`, `ablation2.py` trong thư mục này).

## Kết luận trước

**App chậm hơn thô vì nó chạy model nhiều lần hơn, không phải vì code Python nặng.** Trên đúng 22 lát của thử nghiệm trước, bản thô chạy **22 lượt inference** (1/lát), bản app chạy **109 lượt inference** (trung bình ~5/lát) trên cùng model `kiuyha-tuned-nextleg.onnx`, cùng khung cố định 1280×1280. Mỗi lượt inference tốn khoảng 0,12s bất kể lát có chữ hay không, nên số lượt là gần như toàn bộ câu chuyện: ONNX `session.run` chiếm **13,13s trong tổng ~17,2s** đo instrumented của full app (76%); resize/letterbox 1,20s (7%), gắn bubble mask 1,56s (9%), decode + NMS cộng lại chưa tới 0,04s.

**Hai khâu ngốn nhất lại mua được 0 box trên tập này:**

1. **Braille-UI**: 36 lượt inference, **4,36s** (khâu đơn lẻ tốn nhất, ~26% tổng thời gian detect), **0 box ròng** sau NMS. Nó quét tới 4 vùng UI màu lớn nhất, mỗi vùng 2 lượt (thẳng + xoay 90°), kể cả trên lát art không chữ (Monster ch14 p048: 8 lượt braille trên lát chân dung/cảnh không có chữ nào).
2. **Rotated fallback**: khi coarse+page không tìm thấy box nào, app xoay lát 90° hai chiều và chạy thêm 2 lượt (`kiuyha_detector.py:266-267`). Trên 10 lát rỗng (phần lớn là lát art không chữ) tốn **20 lượt, 2,48s**, **0 box**. Tức lát càng trống càng bị phạt thêm.

Cộng braille + rotated + bubble mask: cắt ba khâu này, giữ nguyên coarse + page windows + rescue, thời gian giảm từ **0,78s/lát xuống 0,33s/lát** mà số box **giữ nguyên 105/105** trên 22 lát. Phần thật sự mua box là **coarse halves + rescue box điểm thấp**: coarse+rescue một mình đã ra 101/105 box ở 0,20s/lát; page windows thêm 4 box cuối (nhãn thẻ/UI nhỏ) với giá +0,12s/lát.

Lưu ý số tuyệt đối: lần đo này máy rảnh hơn lần trước nên thô 0,13s/lát và app 0,78s/lát, khoảng một nửa số 0,29/1,60 của thử nghiệm trước; **tỉ lệ app/thô vẫn ~5,8 lần** và tỉ lệ đó khớp tỉ lệ số lượt inference 109/22 ≈ 5,0 cộng mask/resize. Số tương đối mới là thứ đáng tin.

## Phương pháp

- Đúng 22 lát, đúng model, đúng conf 0,25 của `~/workspace/kiuyha-raw-vs-app-20270102/`. Ảnh nạp sẵn vào RAM (imread đo riêng: median 0,054s/lát, không tính vào detect).
- Warm-up 6 lát trước; timing 2 vòng đầy đủ lấy median từng lát; vòng thứ ba instrumented bóc thành phần (không tính vào timing để tránh overhead monkeypatch). Ablation phụ (`ablation2.py`) cũng warm-up + 2 vòng.
- Môi trường đo thật: ONNX Runtime 1.24.1, provider `OpenVINOExecutionProvider` + `CPUExecutionProvider`, 4 CPU, intra-op threads = 2 (auto profile của app, log `workers=2 intra_threads=2`), aux model tắt (`_aux_session` None) đúng mặc định app. Session load một lần ~0,45s, không load lại mỗi lát.
- Phân loại box cứu thêm so với thô bằng manifest thật: khớp `preserve_regions` = SFX/credit preserve; khớp `text_objects` = chữ thật kèm `vision_kind`; không khớp = false positive/không rõ. SFX/credit preserve không tính là lỗi theo luật user.

## Bảng thành phần thời gian (full app, vòng instrumented, 22 lát)

| Thành phần | Lượt inference | Thời gian | % tổng detect | Box ròng mua được |
|---|---:|---:|---:|---:|
| Coarse (halves/chunk, `kiuyha_legacy.py:359`) | 31 | 3,85s | 22% | nền chính, xem ablation |
| Page windows (`kiuyha_legacy.py:444`) | 22 | 2,69s | 16% | +4 box khi cộng với coarse+rescue |
| Rotated fallback khi rỗng (`kiuyha_legacy.py:342`) | 20 | 2,48s | 14% | **0** |
| Braille-UI (`kiuyha_legacy.py:661`, gọi ở `kiuyha_detector.py:300`) | 36 | 4,36s | 25% | **0** |
| Overview/native-aux/packed-rotated (aux tắt) | 0 | ~0s | 0% | 0 — return ngay |
| Rescue box điểm thấp ≤4 (`kiuyha_detector.py:285-298`) | 0 (dùng lại low pool) | ~0s | 0% | **+28 box** (77→105) |
| Gắn bubble mask (`geometry_nms.py:211`) | — | 1,56s | 9% | không sinh box, chỉ gắn mask |
| Resize/letterbox/canvas (toàn bộ) | — | 1,20s | 7% | — |
| Decode rows + fast NMS | — | 0,03s | <1% | — |
| Phần còn lại (Python, copy, geometry) | — | ~1,0s | ~6% | — |

Tổng instrumented ~17,2s/22 lát. Trong đó riêng `session.run` 13,13s/109 lượt, trung bình 0,12s/lượt — đúng bằng một lượt thô. **Không có khâu Python nào ngốn bất thường**; NMS và decode rẻ đến mức không đáng nhắc. Lãng phí nằm ở *số lượt inference*, đặc biệt các lượt chạy trên lát/vùng không có chữ.

Chi tiết đáng chú ý theo lát: 5 lát tốn nhất đều là lát rỗng hoặc ít chữ bị braille/rotated quét thêm — Monster ch14 p048 (không chữ) 1,95s với 13 lượt inference; Pick ch2 p018 1,72s/13 lượt; Pick ch1 p051 (lát dài 5.930px, 17 box thật) 1,72s/12 lượt; Pick ch11 p017 và ch8 p025 (không chữ) ~1,3s/lát. Ngược lại lát nhiều thoại thường chỉ 2 lượt (coarse + page) và xong trong 0,31–0,57s.

## Bảng ablation (mean/median/p95 giây/lát, 22 lát)

| Mức | Mean | Median | p95 | Box | So với thô |
|---|---:|---:|---:|---:|---|
| L0 thô 1 lượt + NMS | 0,134 | 0,135 | 0,148 | 69 | — |
| Thô + rescue từ low pool của chính nó | 0,133 | 0,125 | — | 88 | +19 box, gần như miễn phí |
| L1 coarse halves/chunk | 0,198 | 0,144 | 0,298 | 77 | +13 box mới, nhưng 7 box thô đổi hình học/không khớp |
| Coarse + rescue | 0,204 | 0,151 | — | 101 | gần trọn kết quả app |
| Page windows + rescue (một mình) | 0,137 | 0,125 | — | 70 | yếu hơn coarse rõ |
| L2 coarse + page (multi-pass, chưa rescue) | 0,466 | 0,477 | 0,582 | 77 | page không thêm box ≥0,25 nào sau NMS |
| L3 + rescue ≤4 | 0,466 | 0,491 | 0,563 | 105 | rescue +28 box, tốn ~0s |
| Coarse + page + rescue (không rotated/braille/mask) | 0,326 | 0,280 | — | **105** | bằng full app |
| L4 + braille-UI | 0,705 | 0,511 | 1,519 | 105 | +0,24s/lát, +0 box |
| L5 full app (+ rotated fallback + bubble mask) | 0,780 | 0,566 | 1,634 | 105 | +0,45s/lát so với coarse+page+rescue, +0 box |

Đọc bảng theo chiều “tiền mua box”: rescue là khâu hời nhất trong app — nó không chạy inference mới, chỉ nhặt tối đa 4 box điểm 0,10–0,25 từ pool coarse/page đã quét sẵn, mà mua 28/36 box chênh lệch so với thô. Coarse halves mua phần lớn còn lại nhờ lát dài được cắt đôi nên chữ nhỏ còn độ phân giải. Page windows chỉ thật sự thêm 4 box (tập trung nhãn thẻ/UI) nhưng tốn 22 lượt inference vì chạy vô điều kiện mọi lát (`kiuyha_detector.py:261-262`, chỉ bỏ qua khi có aux session và lát ngắn — aux tắt mặc định nên điều kiện bỏ qua không bao giờ đúng). Braille và rotated trên tập này là chi phí thuần.

Phân loại 33 box app cứu thêm so với thô (khớp manifest): 26 box nằm trong preserve region (SFX/credit/nhãn thẻ đã stamp preserve — không phải lỗi, nhưng cũng không cần dịch), 3 speech có source, 2 UI có source, 2 SFX có source. Tức phần box “chữ cần dịch” cứu thêm thật chỉ khoảng 5 box trên 22 lát, khớp kết luận thử nghiệm trước: thô bắt gần trọn thoại chính, app hơn ở nhãn UI/thẻ nhỏ.

## Lãng phí cấu trúc (có bằng chứng)

1. **Braille-UI chạy cả trên lát không chữ.** Điều kiện kích hoạt là vùng màu bão hòa lớn chưa được box phủ (`kiuyha_legacy.py:661-706`), không kiểm tra có chữ hay không trước khi quét 2 lượt/vùng, tối đa 4 vùng = 8 lượt/lát. Ba lát art không chữ trong tập này (p048, p017, p025) tốn 6–8 lượt braille mỗi lát.
2. **Rotated fallback phạt lát rỗng.** `if not found` ở `kiuyha_detector.py:266` — lát art không chữ chắc chắn rỗng, chắc chắn bị xoay quét 2 lượt nữa. 10/22 lát dính, 0 box thu về. Khâu này chỉ có ích nếu truyện có chữ dọc/xoay thật; manhwa ngang thông thường gần như không.
3. **Page windows chạy vô điều kiện.** Mọi lát đều thêm 1 lượt page canvas kể cả lát ngắn mà coarse đã phủ đủ độ phân giải; điều kiện skip duy nhất đòi aux session đang bật, mà aux tắt mặc định (`segmenter.py:263-270`). Đây là 22 lượt/22 lát cho 4 box.
4. **Không có lãng phí load/decode lặp đáng kể.** Session load 1 lần ~0,45s cho cả process (detector cache ở `pipeline.py:76-82`), imread 0,054s/lát nằm ngoài detect, blob pack ~0s, decode/NMS ~0,03s tổng. Thread: intra 2 trên 4 CPU; đường chapter thật chạy workers song song (auto profile workers=2) nên tổng thread khớp số CPU, không oversubscription rõ; nhưng đó cũng là lý do detect stage thật chậm hơn phép nhân serial đơn giản (xem dưới).
5. **Bubble mask 1,56s/22 lát (0,07s/lát)** là chi phí Python/CV thật duy nhất đáng kể ngoài inference; nó chạy cho mọi box kể cả box SFX/credit sẽ preserve. Không tách được sâu hơn trong lượt này vì `derive_bubble_mask` là một hàm nguyên khối.

Ngoài phạm vi đo này: đường chapter thật còn shared-seam supplemental detect (`pipeline.py:628-653`, quét thêm strip đường nối lát) và ghi manifest từng lát; hai phần đó nằm trong detect stage thật nhưng không nằm trong `detect_fast_boxes` của một lát.

## Quy đổi ra chapter thật

Đo thật đêm 2027-01-01→02: detect stage **70,6 phút/31 chapter = 2,28 phút/chapter**, trung bình ~63 lát/chapter. Phép nhân serial từ số đo này (0,78s × 63 ≈ 49s/chapter) thấp hơn stage thật, vì stage thật còn seam supplemental, đọc/ghi manifest, và tranh CPU giữa workers song song trên máy 4 CPU — nên chỉ quy đổi theo tỉ lệ, không quy đổi tuyệt đối:

- Cắt braille + rotated fallback + bubble mask (giữ coarse+page+rescue, box không đổi trên tập đo): detect_fast giảm **58%** (0,78→0,33s/lát). Nếu tỉ lệ này giữ nguyên trong stage thật, tiết kiệm ước **~1,3 phút/chapter** (ước tính, phần seam/manifest không giảm theo).
- Cắt thêm page windows (coarse+rescue, mất 4/105 box nhãn nhỏ trên tập đo): giảm **74%** (0,78→0,20s/lát), ước **~1,7 phút/chapter**.
- Chỉ thô + rescue: giảm **83%** (0,78→0,13s/lát), ước **~1,9 phút/chapter**, nhưng mất 17/105 box, gồm nhãn thẻ/UI nhỏ trên lát dài — phần app đang hơn thật.

Detect chỉ là 14,9% tổng stage time của chapter, nên kể cả cắt 58% detect cũng chỉ giảm khoảng 8–9% thời gian chapter. Cái được lớn hơn là độ trễ từng lát và CPU tranh với clean/render chạy song song.

## Đề xuất cắt/giữ theo điều kiện lát (chỉ đề xuất, chưa sửa)

1. **Braille-UI: chỉ chạy khi có bằng chứng UI chưa phủ thật** — ví dụ lát có box UI/chat hoặc vùng màu chứa mực chữ chưa được phủ, thay vì mọi vùng màu lớn. Trên tập này cắt hẳn cũng không mất box; nhưng nó từng được thêm để cứu UI hologram nghiêng, nên gate theo điều kiện an toàn hơn xóa.
2. **Rotated fallback: tắt mặc định cho manhwa ngang**, chỉ bật khi series/format có chữ dọc hoặc khi lát rỗng nhưng có mật độ mực cao bất thường. Lát art rỗng không nên bị phạt 2 lượt.
3. **Page windows: gate theo chiều cao lát** — chỉ chạy khi lát đủ dài để coarse halves làm chữ nhỏ teo (ví dụ cao trên ~2.600px, ngưỡng cần đo thêm trên tập lớn hơn), lát ngắn bỏ qua. 4 box nó mua đều ở lát dài/UI nhỏ.
4. **Giữ coarse + rescue vô điều kiện**: đây là phần mua gần hết box với chi phí thấp nhất; rescue gần như miễn phí.
5. **Bubble mask: hoãn hoặc chỉ gắn cho box sẽ dịch**, bỏ qua box chắc chắn preserve/SFX, nếu downstream cho phép.
6. Nếu muốn giảm nữa: thô+rescue cho lát ngắn, coarse+page+rescue cho lát dài — đúng hướng đề xuất của thử nghiệm trước, giờ có số: lát ngắn tiết kiệm ~0,07s/lát so với coarse+rescue mà box thoại chính không đổi trên tập này.

## File output

- Report này: `~/workspace/kiuyha-detect-profile-20270102/REPORT.md`
- Số đo thô: `profile.json` (ablation L0–L5 + thành phần), `attribution.json` (lượt inference theo khâu từng lát), `ablation2.json` (coarse/page/raw + rescue)
- Script tái lập: `profile_detect.py`, `attribution.py`, `ablation2.py` (chạy bằng `.venv` của app, `PYTHONPATH=~/workspace/manga-main`)
