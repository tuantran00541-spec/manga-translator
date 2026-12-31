# Eye-check ch5 trên after-render — 29 nặng + 22 nhẹ (worker E, 2026-12-30)

## Kết quả chốt

- **Nặng thật còn 28/29** (chỉ p024 hết hẳn). **Nhẹ thật còn 22/22** (không slice nhẹ nào sạch hẳn). Trong 51 slice chấm lại: **28 nặng · 22 nhẹ · 1 sạch (p024)**.
- Nặng còn: p009 p013 p014 p018 p020 p042 p044 p048 p057 p058 p059 p060 p061 p062 p063 p064 p065 p066 p067 p069 p070 p071 p073 p074 p075 p076 p077 p081
- Nhẹ còn: p000 p002 p006 p008 p012 p025 p029 p031 p032 p034 p035 p039 p040 p043 p045 p046 p047 p051 p055 p080 p085 p086
- Nếu 36 slice sạch cũ giữ nguyên (chưa chấm lại trong vòng này) thì toàn ch5 là 37 sạch · 22 nhẹ · 28 nặng /87 — đây là phép cộng điều kiện, không phải eye-check 87 trên after-render.

## Phương pháp / provenance

- Nguồn chấm: `forensic-ch5-gate/after-render/page_*_after.png` (re-render code `32ec4e3` bằng `gate_verify.py`), **không** dùng panel render của sheet. Kiểm chứng: 87/87 sheet trong `forensic-ch5-gate/sheets/` byte-identical với `forensic-ch5/sheets/` cũ — panel render của sheet đúng là render đã lưu trước fix `77433a88`/`32ec4e3`, nên bảng `eye-check-ch5-all87.md` chấm trên bản cũ ở những slice có diff.
- Mở hết 51/51 slice after-render (lưới 3 slice/lô dựng trực tiếp từ after-render, 460px/slice), crop native-width vùng diff cho 15 slice có diff pixel so với render đã lưu (`data/output/5d5ae09b/page_*.png`), và crop 4-way raw|clean|render-lưu|after cho p059.
- Diff pixel (ngưỡng >16) after vs render đã lưu: 36/51 slice **diff = 0px** (ảnh giống hệt bản cũ → verdict cũ còn nguyên theo pixel, mắt xác nhận lại trên after); 15 slice có diff: nặng p014 p024 p048 p059 p064 p071 p074, nhẹ p000 p006 p031 p032 p045 p051 p055 p086.
- Rubric giữ như bảng cũ: SFX Hàn còn nguyên, không có chữ Việt thay thế = **nặng**, kể cả khi guard preserve cố ý giữ raw để tránh đè chữ (fix hết đè/smear ≠ hết chưa dịch). Ngoại lệ như cũ: SFX nhỏ/mờ trên credit (p086), logo title Hàn (p035), mảnh biển (p025) = nhẹ.
- Cảnh báo composite: `gate_verify.py` render từng slice riêng từ clean + text_objects của slice đó, **không** qua global-seam composite của pipeline thật. Slice có overlap (core_y1 > 0, vd p059/p064) vì vậy khác render đã lưu ở dải overlap do thiếu object của slice kề — không phải do fix. Verdict dưới đây là verdict trên file after-render như được giao; output chính thức re-render qua pipeline có thể khác ở dải overlap.

## p059 — trace riêng

- **Trên (SFX 철퍽/찰박, box x90–622 y229–776): after-render KHÔNG còn SFX.** Crop 4-way: raw có SFX, clean đã tẩy sạch, render đã lưu hiện lại nguyên, after-render trống như clean. Pixel trong box: clean↔after diff>16 = **0px**; raw↔clean = 72.467px; render-lưu↔after = 72.467px; render-lưu = raw trong vùng này.
- Nguồn composite của render đã lưu: đây là **dải overlap** — `stitch_core.core_y1 = 768`, SFX nằm y229–776 (gần hết ngoài core của p059). Object gốc thuộc p058 (region x96–616 y2017–2552, source_read `철퍽`, editorial_disposition `preserve`, core p058 kết thúc y2550). Render thật qua global seam (`app/render/global_seam.py: build_global_inputs`) dựng canvas từ core của từng slice: dải y<768 của p059 lấy từ core/clean của p058, nơi SFX được preserve nguyên — rồi cắt slice p059 từ canvas đó nên SFX hiện lại. Không phải clean của p059 hỏng, cũng không phải guard `uncleaned_source_box` (guard đó chỉ paste raw khi retained ≥0,75; ở đây clean đã tẩy, retained thấp). `gate_verify.py` render p059 một mình từ clean của nó nên SFX biến mất. Trong bản stitch cuối cho reader, SFX này xuất hiện một lần từ phần core của p058 (vẫn là SFX Hàn chưa dịch — tính nặng ở p058).
- **Dưới (스윽 → "Sột", box x202–803 y3353–4345): after-render còn nguyên SFX Hàn, chữ "Sột" đã bị guard gỡ** (hết đè chồng như bản lưu). Pixel trong box: raw↔after diff>16 = **0px** (preserve raw nguyên vẹn, gồm undo smear của clean: clean↔after = 986px). Đây là fix `77433a88` hoạt động đúng thiết kế, nhưng SFX vẫn chưa được dịch → **p059 vẫn nặng**.

## Bảng 51 slice

| slice | cũ | diff px vs render lưu | verdict after | bằng chứng mắt trên after-render |
|---|---|---|---|---|
| p009 | nặng | 0 | **nặng** | SFX 흠 còn nguyên cạnh đầu |
| p013 | nặng | 0 | **nặng** | SFX 텁 còn nguyên trên nền hồng |
| p014 | nặng | 4.696 | **nặng** | Crop native: viền trên/trái bubble vẫn mất, "...Ồ, trời ơi." nằm ngoài bubble; diff chỉ là chữ dịch vị trí |
| p018 | nặng | 0 | **nặng** | SFX 음음 còn nguyên; "Vậy thì..." chạm viền phải |
| p020 | nặng | 0 | **nặng** | Box giữa vẫn trống hoàn toàn — tên ESMERALDA RISNERGER vẫn mất trong after-render (translation trong manifest vẫn rỗng; fix echo chỉ ngăn ở run sau) |
| p024 | nặng | 41.252 | **sạch** | Crop native: chữ biển nghiêng theo bảng, nằm trọn trong biển, đọc rõ; bubble vừa |
| p042 | nặng | 0 | **nặng** | Viền bubble dưới đứt đoạn trên/trái, "Cảm ơn cô." chạm viền |
| p044 | nặng | 0 | **nặng** | SFX 스 còn nguyên cạnh tay |
| p048 | nặng | 16.223 | **nặng** | Crop native: "Bíp" đã gỡ (hết đè), nhưng 삐 còn nguyên + mảnh đỏ nhỏ sót sau glyph; SFX chưa dịch |
| p057 | nặng | 0 | **nặng** | SFX 슥 còn nguyên trên sách; chữ bubble lệch xuống |
| p058 | nặng | 0 | **nặng** | SFX 철퍽 còn nguyên (object preserve) |
| p059 | nặng | 79.456 | **nặng** | Trên: SFX đã hết trong after (overlap p058, xem trace); dưới: 스윽 còn nguyên, "Sột" đã gỡ |
| p060 | nặng | 0 | **nặng** | SFX Hàn lớn còn nguyên trên sách, "Rụp" đè mảnh SFX, mảnh sót cạnh "Mò" |
| p061 | nặng | 0 | **nặng** | SFX 으응 còn nguyên, chữ Việt nhỏ chồng ở chân glyph |
| p062 | nặng | 0 | **nặng** | SFX 덜컥 lớn còn nguyên |
| p063 | nặng | 0 | **nặng** | SFX 차차 trên + 악 cạnh mặt còn nguyên |
| p064 | nặng | 16.211 | **nặng** | Nhiều SFX 악/촤악 còn nguyên; diff ở bubble "ÁÁ!!" dải overlap (chữ nhỏ lệch phải trong bubble lớn) — artifact render riêng lẻ, không phải fix |
| p065 | nặng | 0 | **nặng** | Toàn slice SFX 사악/악악 còn nguyên, 0 box |
| p066 | nặng | 0 | **nặng** | SFX 악악 trên + 툭 trên sách còn nguyên |
| p067 | nặng | 0 | **nặng** | SFX 팔랑 còn nguyên trên trang sách |
| p069 | nặng | 0 | **nặng** | 하아 ×3 còn nguyên |
| p070 | nặng | 0 | **nặng** | SFX 슥 còn nguyên |
| p071 | nặng | 25.910 | **nặng** | Crop native: smear đã gỡ, "Sột" đã gỡ, nhưng 슈륵 còn nguyên vẹn — SFX chưa dịch |
| p073 | nặng | 0 | **nặng** | SFX 꾹꾹 còn nguyên trên máy |
| p074 | nặng | 6.418 | **nặng** | Panel hệ thống chữ to/căn giữa hơn (crop native đạt), nhưng SFX 촤/척 dưới còn nguyên |
| p075 | nặng | 0 | **nặng** | SFX 꿀렁 còn nguyên |
| p076 | nặng | 0 | **nặng** | SFX 꿀렁 ×2 còn nguyên |
| p077 | nặng | 0 | **nặng** | SFX 촤악 còn nguyên |
| p081 | nặng | 0 | **nặng** | SFX 끼익 còn nguyên cạnh cửa; chữ bubble dưới chạm viền phải |
| p000 | nhẹ | 22.527 | **nhẹ** | Credit ASURASCANS.COM nguyên vẹn (hết smear), nhưng title Việt nhỏ đè art trái + 4 ô credit trống |
| p002 | nhẹ | 0 | **nhẹ** | Chữ dồn lên trên, nửa dưới bubble trống |
| p006 | nhẹ | 9.635 | **nhẹ** | Crop native: "Nhếch mép" trắng mờ trên nền vàng, khó đọc |
| p008 | nhẹ | 0 | **nhẹ** | Vệt trắng nhỏ phải bubble trên, chữ sát viền |
| p012 | nhẹ | 0 | **nhẹ** | Chữ dồn lên trên, bubble trống nửa dưới |
| p025 | nhẹ | 0 | **nhẹ** | Mảnh biển 실 còn góc trái trên |
| p029 | nhẹ | 0 | **nhẹ** | "Sột" trắng mờ sát mép phải |
| p031 | nhẹ | 3.253 | **nhẹ** | Box trên chữ nhỏ lệch trên, box trống nhiều (box dưới crop native đạt) |
| p032 | nhẹ | 8.156 | **nhẹ** | Crop native: chữ box trên chạm viền trái |
| p034 | nhẹ | 0 | **nhẹ** | "Đương nhiên!" chạm viền trái |
| p035 | nhẹ | 0 | **nhẹ** | Logo title + credit Hàn giữ nguyên (title policy còn mở) |
| p039 | nhẹ | 0 | **nhẹ** | Chữ bubble trên nhỏ, bubble dưới sát viền |
| p040 | nhẹ | 0 | **nhẹ** | "Mình mười bảy." nhỏ lệch trong bubble |
| p043 | nhẹ | 0 | **nhẹ** | Bảng nhỏ cạnh cửa chữ tràn; "Được!" chạm viền |
| p045 | nhẹ | 6.556 | **nhẹ** | "Tại sao?" đã căn giữa hơn (crop native), nhưng khối chữ chính vẫn lệch phải, nhỏ |
| p046 | nhẹ | 0 | **nhẹ** | Chữ lệch phải, nhỏ so với raw |
| p047 | nhẹ | 0 | **nhẹ** | Ghost mờ chữ cũ trong box trên |
| p051 | nhẹ | 17.452 | **nhẹ** | Crop native: chữ bubble đôi chạm viền trái/phải |
| p055 | nhẹ | 5.074 | **nhẹ** | Gáy sách "THE FUNDAMENTALS OF COOKING" tiếng Anh giữ nguyên (bubble trên crop native đạt) |
| p080 | nhẹ | 0 | **nhẹ** | Chữ mini "Of course" vẫn mất; chữ bubble trên nhỏ lệch |
| p085 | nhẹ | 0 | **nhẹ** | Chữ chạm viền phải bubble |
| p086 | nhẹ | 61.462 | **nhẹ** | Credit cuối nguyên vẹn (crop native hết smear), quest panel đạt, nhưng SFX 피링 còn nguyên trên panel |

## Nhận định

- Fix `77433a88` + `32ec4e3` trên after-render chỉ **xóa hẳn 1/29 lỗi nặng** (p024 biển nghiêng). Ở p048/p059/p071 fix gỡ đè chữ/smear đúng thiết kế nhưng để lại SFX Hàn nguyên vẹn — theo rubric SFX chưa dịch thì vẫn nặng, không hạ xuống nhẹ.
- 22/29 nặng là diff = 0px: after-render giống hệt render cũ từng pixel, fix không chạm tới (chủ yếu SFX kiuyha_fast-no-mask / SFX không detect / viền bubble / mất thoại p020). Đây không phải lỗi của sheet cũ — lỗi còn thật trong after-render.
- Chapter 5 theo after-render **chưa đạt** nếu tiêu chí là hết SFX Hàn chưa dịch: 28 nặng còn, tập trung đúng cơ chế SFX đã nêu ở bảng cũ. Chạy chapter tiếp theo bằng cùng pipeline sẽ lặp lại.
