# ADDENDUM — Dò lỗi độc lập vòng 2 (scans-1214)

Ngày thực hiện: 2026-12-16 (khoảng 03:00–03:25, giờ máy).
Vai trò: thợ dò lỗi độc lập vòng 2. **Không sửa code, không sửa chapter, không chạy server, không gọi API dịch.** Chỉ đọc và ghi file này.

---

## 0. GIỚI HẠN PHƯƠNG PHÁP — ĐỌC TRƯỚC KHI XEM BẢNG

### 0.1. Không có xác nhận thị giác bằng pixel

Trong phiên này, công cụ `Read` trên file PNG/JPG **chỉ trả về metadata/placeholder, không trả pixel cho model**. Vì vậy:

- **Tôi KHÔNG thể nói đã nhìn thấy ảnh rendered.** Mọi kết luận dưới đây là **xác nhận bằng artifact** (manifest `text_objects`/`boxes`/`bubble_mask`, `audit.json`, `gate*.json`, QA cũ, REPORT cũ, file scan của đội), không phải bằng mắt.
- **Không có lát nào được xác nhận thị giác**: Star 0/74, MLR 0/57, Aoashi 0/19, Moonlight 0/17.
- **Việc lấy mẫu ngẫu nhiên 1/3 số lát Aoashi/Moonlight bằng mắt CHƯA THỰC HIỆN ĐƯỢC** do giới hạn trên. Không được hiểu phần "phủ artifact" bên dưới là "đã xem ảnh".
- Các lát team ghi là sạch/không lỗi mà không có bằng chứng artifact đối chiếu thì chỉ là **"chưa kiểm chứng độc lập"**, không phải "đã xác nhận sạch".

### 0.2. File ảnh thực sự đã gọi `Read` (nhưng không nhận được pixel)

- `~/workspace/bubble-border-fix-20261216/eye/star/s00.jpg` … `s14.jpg` (đã gọi Read; tool chỉ trả metadata).
- `~/workspace/bubble-border-fix-20261216/eye/aoashi/s16_clean2.jpg` (đã gọi Read; tool chỉ trả metadata).
- Một số ảnh pair sheet/page_001 của MLR dưới `chapter-random-20261215/asura/` đã gọi Read trước khi ngữ cảnh bị cắt; không nhận được pixel và không ghi nhớ chính xác danh sách file — **không tính là đã xem**.
- **Không có file PNG/JPG nào khác được mở thành công ở mức pixel.** Không liệt kê lát nào là "đã xem" theo nghĩa thị giác.

### 0.3. Phạm vi phân tích artifact (không phải thị giác)

- **Star ch.27 (`096c90b2`)**: đọc `scans/star-supreme-ruler-ch27.md`, `scratch/bbdiag/audit.json` (toàn bộ row), `processed/096c90b2/manifest.json` (toàn bộ text object), `gate/gate.json`, `gate/gate3.json`, QA/REPORT cũ trong `chapter-overnight-20261215/chapters/02-asura-1797377105/`.
- **Aoashi ch.404 (`dbb55310`)**: đọc scan, toàn bộ `text_objects` của manifest, QA/REPORT cũ trong `chapter-overnight-20261215/chapters/01-mangadex-1797366088/`.
- **MLR ch.117 (`8fcd491f`)**: đọc scan, toàn bộ `text_objects` manifest, `chapter-random-20261215/work/asura_qa.json`, `REPORT.md`.
- **Moonlight ch.50 (`bc5e1fb1`)**: đọc scan, toàn bộ `text_objects` manifest, `chapter-random-20261215/work/mangadex_qa.json`, `REPORT.md`.
- **Lưu ý biến động**: team đang sửa đồng thời lúc tôi đọc. Manifest/processed của Star, Aoashi, Moonlight đã bị ghi lại trong khoảng 02:57–03:06 (Moonlight key0 đã đổi thành `PHÁ HỦY!` / title `ĐIỀU 12【AKAZUKIN】⑥ KAYO-CHAN`, khác trạng thái scan). Bằng chứng pre-fix chỉ có ở QA/REPORT cũ, `audit.json`, `gate*.json` và asset export/review đóng băng. Mọi kết luận dưới đây ghi rõ nguồn và thời điểm tương đối.

### 0.4. Thang bằng chứng dùng trong bảng

- **CONFIRMED-A**: xác nhận bằng artifact độc lập (manifest/audit/QA/gate), không phải pixel.
- **CONFIRMED-MỘT PHẦN**: artifact xác nhận phần text/vùng lỗi, phần còn lại (ví dụ art bị xóa, chữ tràn viền bao nhiêu) chưa xác nhận được vì không có pixel.
- **CHƯA XÁC MINH**: chỉ có mô tả trong scan của đội; tôi không có pixel để xác nhận/phản bác.
- **MÂU THUẪN ARTIFACT**: artifact hiện tại không khớp mô tả scan (có thể do team đã sửa sau scan, hoặc nhãn lát lệch).
- **FALSE-POSITIVE / SAI NHÃN**: có bằng chứng artifact phản bác hoặc cho thấy mô tả sai.

---

## 1. STAR OF A SUPREME RULER ch.27 (`096c90b2`)

Quy ước: "slice N" team = key N 0-based trong manifest = `page_NNN.png`; `audit.json` ghi slice N+1.

### 1.1. Bảng đối chiếu 21 defect của đội

| Team slice | Team nêu (loại, mức) | Verdict | Bằng chứng / ghi chú |
|---|---|---|---|
| 2 | Mất bubble, chữ trôi, manual rect mask, survival 0.206 — Nặng | CONFIRMED-A | `audit` slice3 `box_5bc00b8a` manual=true surv=0.206 ink=578 thick=0.50; gate3 ghi old surv 0.206/sector 0 → new 1.0. Khớp. |
| 10 | Viền bị ăn, surv 0.846 sector 0.322 — Trung | CONFIRMED-MỘT PHẦN | `audit` slice11 `box_9bcbe2bc` surv=0.846 thick=0.48. Xác nhận surv thấp; sector 0.322 không có trong audit hiện tại. gate.json ghost_new tăng 0→0.011 trên box này. |
| 15 | Viền mỏng mất đoạn, surv 0.992 sector 0.875 — Nhẹ | CONFIRMED-MỘT PHẦN | `audit` slice16 `box_ac2ac6dd` surv=0.992. Sector 0.875 không có trong audit hiện tại. gate.json ghost_new 0.003→0.022. |
| 16 | 2 bubble viền trái/trên bị ăn, chữ chạm mép — Trung | CONFIRMED-MỘT PHẦN | `audit` slice17 `box_fba71bbc` .780 và `box_6ee43b56` .794. Khớp vùng surv thấp; chữ chạm mép chưa xác minh pixel. |
| 23 | "Gai trên bubble ÔÔÔ! bị ăn" — Nhẹ | **CONFIRMED-A nhưng SAI MỨC (new severity)** | `audit` slice24 `box_0ebd905e` manual=false surv=**0.523**, ink=814, thick=0.70. Mất ~48% mực viền — nặng gần bằng slice68 (.528, team xếp Nặng) và slice51 (.545, team xếp Trung). Xem NEW-DEFECT #3. |
| 24 | Audit mask∩viền 312px, rim guard reject inside_share .669 — Trung | MÂU THUẪN ARTIFACT | Trong `audit.json` hiện tại, slice24 (team) = audit slice25 `box_adee9654` surv=1.0, ink=814?/1200+ (bản ghi 1.0), không thấy row nào 312px. Có thể team trích audit ở trạng thái khác; không xác nhận được độc lập. |
| 32 | Viền bị ăn nhẹ surv 0.961 — Nhẹ | CONFIRMED-MỘT PHẦN | `audit` slice33 `box_6b26d0bf` surv=0.961. Đáng chú ý: `box_6339025b` cùng slice33 surv 1.0 nhưng gate.json ghost_new 0.003→**0.163** (rủi ro residue sau fix). |
| 33 | Viền phải bubble dưới bị ăn, chữ ngoài khung — Trung | CONFIRMED-MỘT PHẦN | `audit` slice34 `box_1f5998b9` surv=0.600, thick=0.71; `box_6339025b` cùng slice (mục 33 ở trên) 1.0. Khớp surv thấp. |
| 34 | Mất đoạn viền trên bubble dưới, sector 0.01 — Trung | CONFIRMED-MỘT PHẦN | `audit` slice35 `box_6694313b` surv=0.824, thick=0.75; `box_443ab7d3` .994; `box_178fe789` 1.0. gate.json ghost_new 0.01→0.067. Sector 0.01 không có trong audit hiện tại. |
| 35 | Viền hơi bị ăn — Nhẹ | MÂU THUẪN ARTIFACT | `audit` slice36 `box_4c57b5f8` surv=1.0. Không có bằng chứng surv thấp; có thể lỗi thị giác nhẹ ngoài thang đo. |
| 49 | Mất bubble, manual, surv 0.066 — Nặng | CONFIRMED-A | `audit` slice50 `box_d8c22172` manual=true surv=0.066 ink=696 thick=0.53; gate3 old .066 → new 1.0. |
| 51 | Viền bị ăn surv .545 + chữ tràn đáy bubble dưới — Trung | CONFIRMED-A (phần viền) | `audit` slice52 `box_0b6aaec6` manual=true surv=0.545 thick=0.52; gate3 old .545 → new 1.0, ghost_new tăng 0.046→**0.080**. Phần overset chữ chưa xác minh pixel. |
| 67 | Mất bubble "NÀY CÔ NƯƠNG!" surv 0.61 sector 0 — Nặng | CONFIRMED-A | `audit` slice68 `box_385dbd42` surv=0.610 thick=0.62 manual=false; text manifest key67 = "Này cô nương!" (từ "MISS!"). **gate3.json thiếu slice này**; gate.json ghost_new = 0.159 (old 0) — rủi ro residue cao nhất. |
| 68 | "Bubble mất hẳn CHÚ ƠI! + 2 bubble viền mỏng (surv .528)" — Nặng | **CONFIRMED-A MỘT PHẦN + SAI NHÃN/TRÍCH DẪN** | Slice68 thật có `audit` slice69: `box_22200424` surv=.528 manual=true, `box_cc1ef015` .981 manual=true, `box_1fd395ce` .998 manual=true — khớp 3 bubble/viền mỏng. Nhưng chuỗi **"Chú ơi!" nằm ở key66/page_066** (`audit` slice67 `box_bfbbf54e` surv=.412), không phải page_068. Page68 là "Nhưng sao chú lại đi một mình vậy? Những người khác đâu?". Xem NEW-DEFECT #1. |
| 69 | Manual mask viền hơi bị ăn — Nhẹ | MÂU THUẪN ARTIFACT | `audit` slice70 `box_ef8b2cca` surv=1.0; các box key69 khác (`cc1ef015` .981, `1fd395ce` .998, `22200424` .528) là của page68/audit69. Có thể nhầm hàng; phần "hơi bị ăn" không có số audit ủng hộ. |
| 0 | Credits EN chưa dịch — Trung | CONFIRMED-MỘT PHẦN | Manifest key0 có các object credit Latin giữ nguyên (`GRAVIITY`, `OAKS`, ...); các box credits audit slice1 thick ~6.5–7.9. REPORT cũ cũng ghi credits chưa dịch. Chưa xem pixel. |
| 37 | "HAHAHAHA~!" EN còn — Nhẹ | CONFIRMED-MỘT PHẦN | Manifest key37 có object `text_e3aea07aae6f487b` vùng 660,744–750,820, source/translation rỗng → khớp vùng residue bị bỏ. |
| 42 | Trùng + chia sai: trên "HAHAHAHA~!", dưới "LẠI NỮA! HAHAHAHA~!" — Trung | **CONFIRMED-A nhưng SAI NHÃN SLICE** | Manifest key41/page_041 có 3 object: `text_be1f870b` "YOU WILL NEVER FALL AGAIN! HAHAHAHA~!"→"Công tử sẽ không bao giờ ngã thêm lần nào nữa đâu!", `text_cf831c1b` "AGAIN! HAHAHAHA~!"→"Ha ha ha~!", `text_2c55740e` "DON'T WORRY NOW, SIR CHEON!"→"Bây giờ thì đừng lo nữa, Thiên công tử!". Manifest **key42/page_042 có `text_objects: []`**. Nghĩa là defect chia sai/trùng nằm ở **slice41**, không phải slice42 (lệch 1 nhãn giữa page và audit; xem thêm NEW-DEFECT #2). |
| 51 | Text tràn (overset) — Trung | CHƯA XÁC MINH | Không có pixel/metric layout chữ trong manifest; chỉ xác nhận được border .545. |
| 53 | Chữ chạm viền — Nhẹ | CHƯA XÁC MINH | Không có pixel/metric bounding-box glyph render. |
| 19, 70 | SFX "Clang..." EN còn — Nhẹ (policy dịch) | MÂU THUẪN/ĐÃ ĐỔI | Manifest key19 hiện có translation `XOẢNG...` (không có source_read) — có vẻ đã được xử lý sau scan. Không xác nhận được "Clang..." còn trên ảnh hiện tại. |
| 73 | Quảng cáo tuyển dụng Asura EN — Nhẹ | CHƯA XÁC MINH | Không có pixel/ocr trong manifest cho vùng quảng cáo. |
| Nhiều lát | Watermark ASURASCANS.COM — Nhẹ, OPEN | CHƯA XÁC MINH | Không kiểm chứng được pixel. |
| Negative: lost dialogue 0; ghost EN trong bubble 0; slice61/62 echo "CẢM GIÁC..." không phải trùng | — | CHƯA XÁC MINH THỊ GIÁC | Manifest có object tương ứng ở key61/62; không có pixel để xác nhận echo/ghost. Lost dialogue 0 không thể tự xác nhận nếu không đọc ảnh gốc + rendered. |

### 1.2. NEW-DEFECT Star (xác nhận bằng artifact)

| # | Slice / file | Box / vùng | Loại | Mức | Mô tả cụ thể | Đường sửa đề xuất |
|---|---|---|---|---|---|---|
| S1 | **66** (`page_066.png`; audit slice67) | `box_bfbbf54e`, box (102,412–627,787)/bbox ~(90,440–605,767); text "Chú ơi!" từ "AHJUSSI!" | Mất/ăn viền bubble (bubble còn chữ trôi) | **Nặng** | `audit`: manual=false, surv=**0.412**, ink=1135, thick=0.73, mindist=0 → mất ~59% mực viền, gần bằng các ca Nặng team đã xếp (.206/.066/.61/.528). **Team scan không có slice66** dù `work/apply_star.py` có 66 trong danh sách. | Thêm slice66 vào target fix; bảo vệ vòng viền bubble (rim/border mask) khi inpaint, không để mask CTD tràn viền; re-clean + re-render page66; kiểm tra surv/sector sau fix ≥0.995/≥0.98. |
| S2 | **41** (`page_041.png`; audit slice42) | `box_cf831c1b` (và liên quan `be1f870b` vùng 104,1808–600,2227); text "Ha ha ha~!"/"Công tử..." | Ăn viền + chia sai/trùng text (liên quan defect team ghi slice42) | **Trung** | `audit`: `box_cf831c1b` manual=false surv=**0.755**, ink=862, thick=0.51. Manifest key41 chứa cả 3 object cho 2 bubble gốc; key42 rỗng. Team scan không có row "viền bị ăn" cho slice41 và đặt nhầm defect text sang slice42. | Sửa nhãn slice42→slice41 trong scan; thêm slice41 vào target fix viền (`box_cf831c1b`), preserve border ring; đồng thời gộp/chia lại 2 object text đúng 2 bubble gốc (trên "YOU WILL NEVER FALL AGAIN!" / dưới "HAHAHAHA~!"), không để object "AGAIN! HAHAHAHA~!" chồng lên. |
| S3 | **23** (`page_023.png`; audit slice24) | `box_0ebd905e`; "ÔÔÔÔ!" từ "OHHHH!" | Nâng mức defect viền (team ghi Nhẹ) | **Trung–Nặng** | `audit`: manual=false surv=**0.523**, ink=814, thick=0.70, mindist=0. Mức mất viền tương đương slice68 (.528 = Nặng) và slice51 (.545 = Trung); mô tả "gai trên bubble bị ăn" đánh giá quá nhẹ. | Nâng slice23 lên nhóm ưu tiên sửa viền (cùng 66/68/51/67/49/2); kiểm tra cả gai bubble và vòng viền; re-render và đo lại surv/sector. |
| S4 | **20** (`page_020.png`; audit slice21) | `box_c2f7c42e` surv **.869** ink519 thick .66; `box_84fa8c92` surv **.916** ink705 thick .71; text "Á!" / "Thiên công tử!!" | Ăn viền nhiều bubble | **Trung** | Hai bubble trong cùng slice có surv thấp (.869/.916), manual=false; **team scan không nhắc slice20**, nhưng `apply_star.py` có 20. | Thêm slice20 vào target fix; kiểm tra riêng 2 box, preserve border; re-render và đo lại. |
| S5 | **31** (`page_031.png`; audit slice32) | `box_32190e7d`; "Cầm lấy này!" từ "HERE YOU GO!" | Ăn viền | **Nhẹ–Trung** | `audit`: manual=false surv=**0.913**, ink=721, thick=0.72. Team scan không nhắc slice31; `apply_star.py` có 31. | Thêm slice31 vào target fix viền; kiểm tra sector yếu. |
| S6 | **14** (`page_014.png`; audit slice15) | `box_6fae5e94`; "Cầu này không vững lắm đâu!" từ "THE BRIDGE ISN'T VERY STABLE!" | Ăn viền nhẹ | **Nhẹ** | `audit`: manual=false surv=**0.923**, ink=957, thick=0.75. Team scan không nhắc slice14; `apply_star.py` có 14. | Thêm slice14 vào target fix; kiểm tra viền sau re-clean. |
| S7 | **28** (`page_028.png`; audit slice29) | `box_73adf940`; "Bắt được rồi!" từ "I GOT YOU!" | Ăn viền nhẹ | **Nhẹ** | `audit`: manual=false surv=**0.956**, ink=1404, thick=0.94. Team scan không nhắc slice28; `apply_star.py` có 28. | Thêm slice28 vào target fix; kiểm tra viền mỏng. |

**Ghi chú sửa báo cáo Star (không phải defect hình mới):**
- Slice68: trích dẫn "CHÚ ƠI!" phải chuyển sang slice66; slice68 giữ 3 bubble (.528/.981/.998).
- Slice42 → slice41 cho defect chia sai/trùng "HAHAHAHA"; key42 rỗng.
- Slice23 nâng mức; slice24/35/69 mâu thuẫn với audit hiện tại (cần đối chiếu lại row audit được team dùng, nhiều khả năng lệch nhãn 1).
- `gate3.json` **thiếu slice67** (surv .610, ghost risk .159) và **thiếu toàn bộ các slice team bỏ sót 66/41/23/20/31/14/28**. `gate3` chỉ có 19 dòng (~15 lát: 2,7,9,22,36,47,49,51,52,53,54,60,68,70,71), không phủ hết 74 lát.
- `gate.json` cho thấy ghost_new tăng đáng kể sau fix ở các box không nằm trong gate3 hoặc cần theo dõi: slice32 `box_6339025b` 0.003→**0.163**, slice34 `box_6694313b` 0.01→0.067, slice67 `box_385dbd42` 0→**0.159**, slice15 0.003→0.022, slice10 0→0.011, slice68 `box_22200424` 0→0.021 / `1fd395ce` 0→0.013 / `cc1ef015` 0.002→0.011. Đây là tín hiệu residue/ghost có thể xuất hiện sau fix dù survival=1.0; gate.json chỉ là mô phỏng, không phải ảnh render.

### 1.3. Kết luận Star
- **CONFIRMED-A / một phần:** phần lớn các defect team nêu có số `audit` khớp (2,10,15,16,32,33,34,49,51,67,68 phần 3 bubble, 0,37,41-text), nhưng có 3–4 nhãn/mức lệch.
- **FALSE-POSITIVE/THEO ARTIFACT:** không có bằng chứng phản bác rõ cho defect có số surv thấp; các ca slice24/35/69 không xác nhận được / mâu thuẫn audit hiện tại.
- **NEW-DEFECT:** 7 (S1–S7), trong đó S1 (slice66) và S3 (slice23 nâng mức) là nặng nhất.

---

## 2. AOASHI ch.404 (`dbb55310`)

Quy ước: S1–S19 = manifest key 0–18 = `page_000`–`page_018.png`.

### 2.1. Bảng đối chiếu 21 defect của đội

| # | Slice | Defect team (loại, mức) | Verdict | Bằng chứng / ghi chú |
|---|---|---|---|---|
| 1 | S17 | Ghost EN "IN ON THE GOAL!" dưới VI — Nặng | CHƯA XÁC MINH | QA cũ ghi residue 1 (S19); manifest hiện tại không có object chứa chuỗi này; không có pixel. |
| 2 | S18 | Scoreboard [68,602,586,787] mất box đen/trắng, ghost "95:02", overlay "ESP 95:02" lệch — Nặng | CONFIRMED-MỘT PHẦN | Manifest key17 có `text_6287a4824631449b` vùng 68,602–586,787 translation/source giữ nguyên `ESP 95:02` → xác nhận object Latin còn trong vùng scoreboard; phần art/overlay chưa xem pixel. |
| 3 | S19 | Bubble trái mất viền phải, art mặt/cỏ bị wash trắng, chữ tràn [104,806,484,1399] — Nặng | CHƯA XÁC MINH | Có text object tương ứng trong manifest; không có pixel để xác nhận mất viền/wash art. |
| 4 | S19 | "Một ngón tay..." cỡ ~3× tràn [157,1761,409,1868] — Nặng | CHƯA XÁC MINH | Không có metric glyph bbox trong manifest. |
| 5 | S19 | "VỪA NÃY," quá cỡ, phẩy chạm viền/art — Nặng | CHƯA XÁC MINH | Không có pixel/metric render. |
| 6 | S15 | Crest áo bị xóa thay chữ "SERION 1" — Vừa | CONFIRMED-MỘT PHẦN | Manifest key14 có object `SERION 1` (1069,381–1151,447) source=translation Latin; xác nhận chữ thay thế tồn tại; không xác nhận mức phá art. |
| 7 | S15 | TV score bug + "ALKASS INTERNATIONAL CUP" bị xóa không phục hồi — Vừa | CONFIRMED-MỘT PHẦN | Manifest key9 có `ALKASS INTERNATIONAL CUP` và `ALKASS`; key14 có SERION; không xem pixel TV/top-right. |
| 8 | S15 | "LIVE"→"TRỰC TIẾP" đặt giữa người chơi thay vì badge góc — Vừa | CHƯA XÁC MINH | Có object dịch trong manifest; vị trí tương đối chưa xác minh pixel. |
| 9 | S15 | Ticker dưới "19-YEAR-OLD..."→"19 CẦU THỦ..." dựng dọc, nhỏ, ngoài màn hình — Vừa | CHƯA XÁC MINH | Chưa có pixel/layout render. |
| 10 | S10 | Banner giữa "ERNATIONAL CUP" còn "RNATIONAL CUP" nhỏ, mất chữ E — Vừa | **CONFIRMED-A (phần text)** | Manifest key9 có `text_852163bfb9114d04` vùng 770,595–1168,643 source=translation=`RNATIONAL CUP` — đúng xác nhận mất chữ E so với chuỗi original đội nêu. |
| 11 | S10 | Biển quảng cáo dưới: logo perspective bị xóa thay chữ nhỏ lệch; bảng trái ghost "INTERNATIONAL CUP" — Vừa | CONFIRMED-MỘT PHẦN | Manifest key9 giữ Latin `ALKASS` (22,1702–120,1754) và `ALKASS INTERNATIONAL CUP` (337,1761–508,1889), không thấy object riêng cho "INTERNATIONAL CUP" bảng trái; xác nhận text Latin còn; ghost/art chưa xem pixel. |
| 12 | S1 | Credits EN còn nguyên — Nhẹ (policy) | CONFIRMED-A | Manifest key0 có 9 object credits source/translation rỗng (không dịch) — khớp credits EN chưa xử lý. |
| 13 | S3 | "GO!"→"CHẠY ĐI!" bubble nhỏ lệch phải, phần lớn trống — Nhẹ | CONFIRMED-MỘT PHẦN | Manifest key2 có object `CHẠY ĐI!` ở vùng 545,10–725,115; đồng thời có object thứ hai `CHẠY ĐI!` vùng 559,475–707,575 (xem NEW-DEFECT A2). Đội chỉ nêu 1 vùng; chưa xem pixel để biết là 2 bubble gốc hay trùng. |
| 14 | S5 | "AKU-TSU..."→"ANH AKU-TSU..." thừa gạch nối — Nhẹ | CHƯA XÁC MINH | Có object text; không pixel. |
| 15 | S6 | Bubble dài [507,338,759,562] căn phải, chữ chạm viền phải, trái trống — Nhẹ | CHƯA XÁC MINH | Không có pixel/metric canh lề trong manifest. |
| 16 | S13 | "AKUTSU ...!!!"→"AKUTSU ......!!" thừa dấu chấm — Nhẹ | CHƯA XÁC MINH | Có object text; không pixel. |
| 17 | S17 | "NO FOUL!!"→"KHÔNG PHẠM LỖI!!" chạm viền gai phải; 2 chấm mực residue trái — Nhẹ | CHƯA XÁC MINH | Có object text + preserved SFX; không pixel cho gai/residue. |
| 18 | S19 | Hộp đen "I CAN'T MOVE."→"MÌNH KHÔNG CỬ ĐỘNG NỔI." lệch phải, smudge `retained_source_ink` — Nhẹ | CONFIRMED-MỘT PHẦN | QA cũ có residue S19; manifest có object; chưa xem pixel smudge. |
| 19 | S19 | SFX "!!" trái mặt Ashito bị xóa không render lại — Nhẹ | CHƯA XÁC MINH | Manifest có nhiều object SFX giữ nguyên ở các slice khác; không pixel xác nhận riêng "!!" bị xóa. |
| 20 | S19 | Banner cuối [512,1896,1178,2048] nhỏ lệch phải trên screentone thay vì lớn bên trái; ghost sickle trái — Nhẹ | CHƯA XÁC MINH | Không có pixel. |
| 21 | S19 | Nút nối "VÔ ÍCH RỒI."/"VỪA NÃY," [1230,1010,1260,1050] còn chấm mực đen — Nhẹ | CHƯA XÁC MINH | Không có pixel. |
| SFX | 10 slice | JP SFX được giữ (S3,S4,S6,S7,S8,S13,S14,S17,S18,S19) | CONFIRMED-MỘT PHẦN | Manifest có nhiều object SFX rỗng ở các key tương ứng (2,3,5,6,7,9,12,16,17,18); S14 có SFX lớn không detect theo scan; phù hợp policy giữ SFX JP, nhưng chưa xem pixel. |
| Negatives | S2,S9,S11,S12,S16 sạch; S4,S5,S13,S14 gần sạch; S7 "Suzak"; S10 vùng mắt; S14/S19 repeat | — | CHƯA XÁC MINH THỊ GIÁC | Không có pixel; không thể độc lập xác nhận "sạch" hoặc repeat. |

### 2.2. NEW-DEFECT / OPEN Aoashi

| # | Slice / file | Vùng / object | Loại | Mức | Mô tả | Đường sửa đề xuất |
|---|---|---|---|---|---|---|
| A1 | **S3** (`page_002.png`, key2) | `text_2597ae1a63cb4930` vùng 214,645–412,751 | Thoại/shout còn nguyên tiếng Anh | **Nhẹ–Trung (OPEN)** | Manifest: `source_read`/translation đều là **`DEMIAN CANT!!`** (Latin identical). Team scan không nhắc; REPORT/QA cũ `chapter-overnight-20261215` có ghi chú "s3 'DEMIAN CANT'" còn tiếng Anh. Đây có thể là tên riêng nhân vật (Demian Cant) nên cần xác nhận có chủ đích giữ tên hay phải dịch/phiên âm; nếu là shout tên riêng thì có thể chấp nhận giữ, nhưng hiện manifest coi là object dịch mà không đổi chuỗi. | Mở ảnh S3 kiểm tra ngữ cảnh: nếu là tên riêng thì đánh dấu policy/keep-name; nếu là thoại cần dịch thì dịch và re-render object này. |
| A2 | S3 (`page_002.png`) | `text_...` `CHẠY ĐI!` tại 545,10–725,115 và 559,475–707,575 (2 object) | Nghi trùng text/chia sai bubble | **OPEN — chưa kết luận** | Manifest có **2 object cùng dịch `CHẠY ĐI!`** ở 2 vùng khác nhau; team #13 chỉ nêu 1 vùng [574,18,698,103]. Có thể bản gốc có 2 bubble "GO!" riêng (S3 là trang nhiều shout), khi đó không phải lỗi. | Soi ảnh gốc S3: nếu gốc chỉ 1 "GO!" thì xóa object trùng; nếu 2 "GO!" gốc thì giữ và ghi rõ trong scan. |
| A3 | S2 (key1) | Ghi chú cũ "English ở lề dọc" | OPEN | Nhẹ | REPORT cũ nhắc English ở lề s2; manifest hiện tại không thấy object Latin tương ứng (chỉ có `AOASHI` ở S5 key4). Có thể đã bị bỏ qua/không detect hoặc đã sửa; chưa xem pixel. | Soi lề dọc S2 xác nhận còn chữ EN không. |

### 2.3. Kết luận Aoashi
- Không có defect nào của team bị artifact phản bác rõ; nhiều defect là lỗi thị giác/art không thể xác nhận nếu không xem pixel.
- Defect #10 (mất chữ E "RNATIONAL CUP"), #12 (credits EN), #6/#7/#11 (text Latin còn) được manifest xác nhận phần text.
- **NEW-DEFECT:** 1 xác nhận artifact (A1 `DEMIAN CANT!!`, mức Nhẹ–Trung/OPEN do có thể là tên riêng), 2 OPEN cần soi ảnh (A2, A3).

---

## 3. MAX LEVEL RETURNER ch.117 (`8fcd491f`)

Quy ước: "Lát N" team = manifest key N-1 = `page_{N-1:03d}.png`.

### 3.1. Bảng đối chiếu 12 defect của đội

| Team lát | Defect team (loại, mức) | Verdict | Bằng chứng / ghi chú |
|---|---|---|---|
| 1 | Bottom credits 4 link box bị xóa trắng — Trung | **CONFIRMED-A** | Manifest key0 (page_000) có đúng 4 object rỗng vùng 149,1640–522,1715; 587,1642–925,1708; 570,1797–940,1867; 149,1795–521,1862; QA cũ page1 có 4 residue box cùng tọa độ. Khớp hoàn toàn. |
| 4 | Chữ trắng SFX 다 chạm glyph dưới — Nhẹ | CHƯA XÁC MINH | Không có pixel; manifest có SFX object vùng liên quan. |
| 5 | Title logo giữa bị chồng "MAX LEVEL" xám phẳng lên logo kim loại — Trung–cao | CONFIRMED-MỘT PHẦN | Manifest key4 có các mảnh Latin `Max` (153,614–463,811), `Level` (522,648–779,803), `117` (384,1159–521,1249), `11` (554,1161–597,1237) — phù hợp logo chồng/che; phần thẩm mỹ chưa xem pixel. |
| 13 | "BLADE ARMOUR"→"Giáp Lưỡi Kiếm" còn glow nâu — Nhẹ–trung | CONFIRMED-MỘT PHẦN | Manifest key12 có object BLADE ARMOUR→Giáp Lưỡi Kiếm; residue glow chưa xem pixel. |
| 17 | "KEUU...!"→"KHỰ...!" box 463,206–888,522 gần mất hết viền, chữ trôi — Cao | CONFIRMED-MỘT PHẦN | Manifest key16 có source/translation cặp này; không có pixel xác nhận mất viền. |
| 22 | Glyph ㅇ SFX 아 bị render chữ "A...!" vào trong + clean đục lỗ — Trung | CONFIRMED-MỘT PHẦN | Manifest key21 có `아`→`A...!` (và object SFX liên quan); xác nhận chữ đè lên glyph; chưa xem lỗ clean. |
| 28 | "THIS IS THE END!"→"ĐÂY LÀ KẾT THÚC!" viền trái/trên bị ăn, chữ chạm mép — Trung–cao | CONFIRMED-MỘT PHẦN | Manifest key27 có cặp này; phần viền/chạm mép chưa xem pixel. |
| 33 | "KEUK!!"→"KHỰC!!" box 38,232–355,488 mất viền trên/trái, chữ trôi — Cao | CONFIRMED-MỘT PHẦN | Manifest key32 có cặp này; phần viền chưa xem pixel. |
| 43 | Glyph ㅇ SFX 우 bị blob trắng "BỐP!" che; đốm đỏ residue — Trung | CONFIRMED-MỘT PHẦN | Manifest key42 có translation `BỐP!` (source OCR `OT` có thể là 우); xác nhận SFX bị render đè; chưa xem blob/đốm đỏ. |
| 50 | "KYAAH!!"→"ÁAAAA!!" viền trên bị ăn/mờ, gai trái-trên mất — Trung | CONFIRMED-MỘT PHẦN | Manifest key49 có cặp này; phần viền chưa xem pixel. |
| 53 | Double-bubble dưới: trên chứa cả câu incl "CHÍNH LÀ LÒNG THƯƠNG XÓT...", dưới lặp tail; gốc trên "THE FIRST THINGS..." dưới "WERE MERCY AND COMPASSION." — Cao | CONFIRMED-MỘT PHẦN | Manifest key52 có các mảnh narrative và dấu `......`; cấu trúc object khớp 2 bubble chồng/lặp; chưa xem pixel để xác nhận toàn bộ câu chữ. |
| 56 | Logo cuối y≈2826–3262 kim loại bị xóa thay chữ phẳng; residue logo góc trên-trái + đáy — Trung | CONFIRMED-MỘT PHẦN | Manifest key55 có object `Max Level Returner` vùng 122,2826–782,3262 source=translation Latin phẳng; phần residue chưa xem pixel. |
| Negatives | Lost dialogue 0; ghost EN/KR trong bubble 0; residue L14/16/26/54 là SFX tiếng Hàn policy; L57 card tuyển dụng owner decision; 45 lát sạch | — | CHƯA XÁC MINH THỊ GIÁC (trừ một phần manifest: các object Latin còn lại chỉ là credits/title/logo/`......`; không thấy thoại EN sót trong text object dịch). Không thể xác nhận 45 lát sạch nếu không xem ảnh. |

### 3.2. NEW-DEFECT / OPEN MLR
- **Không tìm thấy NEW-DEFECT mới nào được artifact chứng minh** trong manifest MLR. Các object Latin còn lại chỉ là tên credit (`REPRESSED17`, `JUST JAY`, `EUWEN`), title/logo (`Max`, `Level`, `117`, `11`, `Max Level Returner`) và dấu `......` — đều nằm trong vùng các defect L1/L5/L56 hoặc policy.
- **OPEN (không kết luận là defect):** key15 (lát 16) có object `HIYAT!`→`HẤY-A!` — có thể là tiếng hét/SFX phiên âm khác, cần xem pixel/ngữ cảnh; không đủ cơ sở xếp NEW-DEFECT.
- Team có vẻ đã soát toàn bộ 57 lát (báo 45 lát sạch + 12 defect); tôi **không thể xác nhận thị giác** danh sách sạch, nhưng về artifact không thấy mâu thuẫn.

### 3.3. Kết luận MLR
- Scan MLR có chất lượng bằng chứng tốt nhất: các defect L1, L5, L13, L17, L22, L28, L33, L43, L50, L53, L56 đều khớp object/vùng trong manifest hoặc QA cũ; L4 chỉ là chi tiết thị giác.
- **NEW-DEFECT artifact:** 0 (OPEN: L16 HIYAT/HẤY-A, mức thấp).

---

## 4. MOONLIGHT ACT ch.50 (`bc5e1fb1`)

Quy ước: "trang" team = file `page_{trang-1:03d}.png` = manifest key trang-1. Manifest đã bị team sửa một phần lúc 03:06, nên một số object khác trạng thái scan (ghi rõ bên dưới).

### 4.1. Bảng đối chiếu 40 defect của đội

| # | Trang | Defect team (loại, mức) | Verdict | Bằng chứng / ghi chú |
|---|---|---|---|---|
| 1 | p1 | Title 第12条⑥かよちゃん PART 6 · 5 - KAYO-CHAN còn JP+EN, dịch thiếu — Nặng | CONFIRMED-MỘT PHẦN + ĐÃ ĐỔI | Manifest key0 hiện có 2 object title: `第12条【赤ず DES-TROY!`→`PHÁ HỦY!` (vùng 53,459–236,675) và `5 - KAYO-CHAN`→`ĐIỀU 12【AKAZUKIN】⑥ KAYO-CHAN` (45,455–860,505) — khác trạng thái scan ("ĐIỀU 12DES-TROY!"), tức team đã sửa sau scan hoặc giữa chừng. Artifact xác nhận source JP bị chia/garbled; residue JP/EN trên ảnh hiện tại chưa xem pixel. |
| 2 | p1 | "DES-TROY!" render thành "ĐIỀU 12DES-TROY!" trong bubble object 53,459–236,675, đè tóc/art; vệt trắng — Nặng | CONFIRMED-MỘT PHẦN + ĐÃ ĐỔI | Manifest key0 object `text_e905a66bf79f4401` giờ dịch `PHÁ HỦY!` thay vì `ĐIỀU 12DES-TROY!`; vùng/tọa độ khớp. Có dấu hiệu đã được sửa sau scan; chưa xem pixel để xác nhận hết lỗi. |
| 3 | p2 | Title dưới bị smudge xóa chân/mưa, residue ん, mistranslation "KAMABOKO-CHAN" thay vì Kayo-chan, ⑥ lặp — Nặng | **FALSE-POSITIVE (thành phần mistranslation) / CHƯA XÁC MINH (phần art)** | Manifest key1 OCR nguồn ghi `第12条【赤ずきん】\n⑥かまぼこちゃん` và translation `Điều 12【Akazukin】\n⑥ Kamaboko-chan`. Tức OCR của app đọc là **かまぼこちゃん**, không phải かよちゃん; nếu ảnh gốc đúng là かまぼこちゃん thì "Kamaboko-chan" không phải lỗi dịch. Phần smudge/residue ん chưa xem pixel. Cần soi ảnh gốc p2 để chốt chữ gốc. |
| 4 | p3 | "…-AITED"→"…ĐỢI…" nhỏ trong bubble lớn — Nhẹ | CHƯA XÁC MINH | Có text object; không pixel/metric cỡ chữ. |
| 5 | p4 | Bubble mặt quỷ trái (466,290–547,356) "FOR 50 YEARS." EN còn dưới VI, thiếu "50 năm" — Nặng | CONFIRMED-MỘT PHẦN | Manifest key3 có `text_24ebbfdb135d4245` vùng 466,290–547,356 source `FOR THE MOON-STRUCK`→`Vì kẻ trúng ánh trăng...`; không có object/chữ "50 năm". Artifact xác nhận thiếu nội dung "50 years"; chưa xem pixel xem EN còn nằm dưới không. |
| 6 | p4 | "I'VE WAITED…"→"TA ĐÃ ĐỢI…" chữ nhỏ lệch phải trong bubble lớn — Trung | CHƯA XÁC MINH | Có object dịch; không có pixel/metric layout. |
| 7 | p4 | Hộp đen dưới-trái "KAYO, HAVE YOU TAKEN YOUR BATH?" ghost JP + mép răng cưa — Trung | CHƯA XÁC MINH | Manifest key3 có object/empty liên quan; không xem pixel. |
| 8 | p4 | "AVENGE…!?" mất viền phải, vệt trắng speed lines — Trung | CHƯA XÁC MINH | Không pixel. |
| 9 | p5 | Hai hộp đen giữa gradient xám không phẳng, ghost JP は hộp trái, glyph mờ hộp phải — Trung | CHƯA XÁC MINH | Không pixel. |
| 10 | p5 | "YES, MAMA." sai font Bangers, nhỏ — Nhẹ | CHƯA XÁC MINH | Có object; font chọn trong manifest cần đối chiếu; không pixel. |
| 11 | p6 | Bubble trái "AHAHAAA…" nhỏ — Nhẹ | CHƯA XÁC MINH | Không pixel. |
| 12 | p7 | Hộp đen "THE HUNTER CUT OPEN THE WOLF'S BELLY" vệt xám + blob đen, mất viền box, cong khung cửa — Trung–Nặng | CHƯA XÁC MINH | Không pixel. |
| 13 | p7 | "*KAYO, STOP PUTTING YOUR HAIR IN YOUR MOUTH" EN còn — Nhẹ | CHƯA XÁC MINH | Có text object? Không thể xác nhận pixel; manifest không có Latin object này (có thể object rỗng/không detect). |
| 14 | p7 | Cột JP dọc cạnh mặt Kayo còn đọc được — Nhẹ–Trung | CHƯA XÁC MINH | Không pixel. |
| 15 | p8 | Cột narration đen trái: 2 cột JP dọc còn đọc quanh VI — Trung | CHƯA XÁC MINH | Không pixel. |
| 16 | p8 | Dưới SFX パタン "*CLOSES*" EN còn — Nhẹ | CHƯA XÁC MINH | Manifest key7 có empty object SFX; không pixel. |
| 17 | p9 | Biển お手洗→"Nhà vệ sinh" tràn hai bên đè icon, mất perspective — Trung | CONFIRMED-MỘT PHẦN | Có object dịch trong manifest; tràn/chữ đè chưa xem pixel. |
| 18 | p9 | Caption "*MEN'S WASHROOM*"→"*NHÀ VỆ SINH NAM*" nhỏ biến dạng chạm mép panel — Nhẹ | CHƯA XÁC MINH | Có object; không pixel. |
| 19 | p10 | "I FEEL LIKE LIGHTING…" tràn hai bên lên screentone/nhà, halo trắng — Nặng | CHƯA XÁC MINH | Có object; không pixel/metric tràn. |
| 20 | p10 | Bubble nhỏ "AH?" trái còn EN chưa dịch — Nhẹ–Trung | CONFIRMED-MỘT PHẦN | **Không có object `AH?`/translation trong toàn bộ manifest** — phù hợp detector bỏ sót bubble nhỏ, EN còn nguyên. Chưa xem pixel. |
| 21 | p10 | Hộp đen "…I CAN'T BACK DOWN ANYMORE…" clean vệt xám mất hình box chạm panel mặt, ghost JP cắt qua chữ — Trung | CHƯA XÁC MINH | Không pixel. |
| 22 | p10 | Hộp đen dưới-phải "WE WENT TO A RANDOM HOUSE…" ghost JP outline dưới chữ, glyph mờ cuối — Nhẹ–Trung | CHƯA XÁC MINH | Không pixel. |
| 23 | p10 | "OKAAAY."→"ĐƯỢC THÔIIII." nhỏ — Nhẹ | CHƯA XÁC MINH | Có object; không pixel. |
| 24 | p11 | Hộp đen trên-phải "MAYBE BECAUSE OF THE DRY WINTER NIGHT…" xám sáng chữ trắng khó đọc, ghost JP outline đáy — Trung–Nặng | CHƯA XÁC MINH | Không pixel. |
| 25 | p11 | Hộp dưới-phải "I…I TOLD YOU RIGHT, THAT IT'S GONNA BE A FIRE…" chữ đè mặt/tay, mất viền phải — Trung | CHƯA XÁC MINH | Có object; không pixel. |
| 26 | p11 | Hộp đen "WE COMPLETELY UNDERESTIMATED…" ghost JP mép trên + glyph đáy — Nhẹ–Trung | CHƯA XÁC MINH | Không pixel. |
| 27 | p12 | "KAYOO OOOO!!"→"KAYOOOOOO!!" chữ nhỏ gần như không đọc — Trung | CONFIRMED-MỘT PHẦN | Manifest key11 có `KAYOOOOOO!!` (vùng 416,866–505,918) source=translation Latin; xác nhận object render; cỡ nhỏ chưa xem pixel. |
| 28 | p12 | "THE BOOK!"→"CUỐN SÁCH!" nhỏ — Nhẹ–Trung | CONFIRMED-MỘT PHẦN | Manifest key11 có object `THE BOOK!`→`Cuốn sách!`; chưa xem pixel cỡ chữ. |
| 29 | p12 | Double-lobe dưới-trái: "CHỈ TRONG CHỚP MẮT..." phải + "đã lao vào..." trái đúng RTL gốc nhưng VI đọc ngược; chữ chạm viền lobe phải — Nhẹ | CHƯA XÁC MINH | Có 2 object text trong manifest key11; thứ tự RTL chưa xem pixel. |
| 30 | p13 | "YOU CAN JUST BUY MY BOOK AGAIN." chữ đè speed lines, dòng cắt chữ "SÁCH" — Nhẹ–Trung | CHƯA XÁC MINH | Không pixel. |
| 31 | p14 | "BUT," dưới-phải còn EN, bubble không có box trong manifest (detector miss bubble nhỏ mép) — Nặng | CONFIRMED-A (vắng object) / CHƯA PIXEL | Manifest key13 chỉ có 5 box với bbox null; **không có object `BUT,`** trong toàn chapter → khớp detector bỏ sót; EN còn nguyên chưa xem pixel. |
| 32 | p14 | "I CAN'T… SLEEP…" dưới-trái mất viền đáy, patch trắng; "ĐƯỢC…" tràn dưới viền — Trung | CHƯA XÁC MINH | Manifest key13 có object dịch; border/overflow chưa xem pixel. |
| 33 | p14 | Mép phải "NOOO,"→"KHÔNGGG," nhỏ — Nhẹ | CHƯA XÁC MINH | Có object; không pixel. |
| 34 | p15 | SFX lớn かよちゃん góc trên-phải bị clean xóa trắng, vệt mưa; chỉ render "KAYO-CHAN" EN nhỏ mép phải; mất SFX — Nặng | CHƯA XÁC MINH | Manifest key14 có `KAYO-CHAN` (921,333–987,390); SFX bị xóa/art chưa xem pixel. |
| 35 | p15 | Hai hộp đen trái "THROUGH THE WINDOW." / "I SAW THEM," EN còn + ghost JP dưới, không dịch (object rỗng 801,84–988,742) — Nặng | CONFIRMED-A (vắng translation) / CHƯA PIXEL | Manifest key14 có object rỗng `text_b239bf2e5e264d09` vùng 801,84–988,742 và object rỗng 458,799–629,1162; không có translation cho 2 câu → khớp 2 vùng chưa dịch. |
| 36 | p15 | "DAMMIT"×3 + SFX ちくしょう: "KHỐN NẠN" lặp 3 object lệch cỡ/vị trí; SFX JP trái bị clean dở blob xám; giữa+phải chưa xử lý → lặp JP+VI — Nặng | CONFIRMED-A (3 object) / CHƯA PIXEL | Manifest key14 có đúng 3 object `DAMMIT`→`KHỐN NẠN`: `text_c609...` 838,756–917,790; `text_67cd...` 761,768–738,804 (số liệu gốc manifest); `text_c6c0...` 458,765–629,1162; cộng các object rỗng liên quan. Khớp lỗi lặp 3 lần; tình trạng JP residue chưa xem pixel. |
| 37 | p16 | Hai hộp đen giữa "HURRY UP AND MOONSTRUCK ME." / "DEAR MOON…" blob gradient lớn xóa trăng/tóc, mất hình box; chữ phải tràn box; ghost JP mép; glyph ろ dưới hộp trái — Nặng | CONFIRMED-MỘT PHẦN | Manifest key15 có `HURRY UP AND MOONSTRUCK ME.`→`Mau biến tôi thành kẻ trúng ánh trăng đi.` và `DEAR MOON...`→`Mặt trăng ơi...`, cùng object rỗng 274,742–376,840 và 0,512–247,729; art damage/JP ghost chưa xem pixel. |
| 38 | p17 | "KAYO-CHAN…" dưới-trái nhỏ bị cắt mép bubble/panel, mất đầu — Trung | CHƯA XÁC MINH | Manifest key16 có object; clipping chưa xem pixel. |
| 39 | p17 | "I'M SORRY…" residue "…" mờ dưới render — Nhẹ | CHƯA XÁC MINH | Không pixel. |
| 40 | Toàn chương | Font `dialogue.mac-dinh-3`, chữ Đ gạch ngang dài như nét kẻ chữ nhỏ — Nhẹ | CONFIRMED-MỘT PHẦN (font) / CHƯA PIXEL | Manifest nhiều object `style.font = dialogue.mac-dinh-3`; đánh giá thẩm mỹ chưa xem pixel. |
| Negatives | Old QA "lost dialogue 0"; EN/JP... | **SAI Ở QA CŨ (khớp đội: có 4 vùng EN chưa dịch)** | Manifest không có object cho `AH?`, `BUT,`, `THROUGH THE WINDOW.`, `I SAW THEM,` → QA cũ "lost dialogue 0" không còn đúng; đội đã bắt đúng 4 vùng (#20,#31,#35). |

### 4.2. NEW-DEFECT / FALSE-POSITIVE Moonlight
- **Không phát hiện NEW-DEFECT mới nào được artifact chứng minh** ngoài các vùng đội đã nêu. Các object không có translation còn lại trong manifest đều nằm trong các nhóm đội đã gắn cờ (SFX policy hoặc 4 vùng EN #20/#31/#35) hoặc là fragment/không rõ nghĩa; không đủ cơ sở gọi defect mới khi không xem pixel.
- **FALSE-POSITIVE (thành phần #3):** "mistranslation Kayo-chan→Kamaboko-chan" **không xác nhận được và có bằng chứng ngược**: OCR nguồn trong manifest là `かまぼこちゃん` → translation `Kamaboko-chan` trung thành với nguồn OCR. Cần soi ảnh gốc p2 mới biết OCR đúng hay sai; nếu OCR sai thì đây là lỗi OCR/vision upstream, không phải lỗi dịch, và đội nên ghi đúng root cause.
- **OPEN:** manifest key0 đã bị sửa sau scan (`PHÁ HỦY!`, title `ĐIỀU 12【AKAZUKIN】⑥ KAYO-CHAN`), nên #1/#2 cần được đội kiểm tra lại trên ảnh render mới thay vì dùng mô tả cũ. Các object rỗng key7 (152,1503–246,1542; 79,394–198,554; 148,1321–258,1542), key14 (`text_a40b...`, `text_cb28...`) và key15 (274,742–376,840; 0,512–247,729) nên được soi mắt xác nhận có phải SFX/fragment hợp lệ hay là thoại bị bỏ sót.

### 4.3. Kết luận Moonlight
- Scan Moonlight rất chi tiết và phần lớn được manifest hỗ trợ ở mức text/vùng: #5 thiếu "50 năm", #20/#31/#35 vắng object/translation, #36 có 3 object DAMMIT trùng, #3 có OCR gốc かまぼこちゃん (mâu thuẫn claim mistranslation), #1/#2 đã bị team sửa sau scan.
- **NEW-DEFECT artifact:** 0; **FALSE-POSITIVE:** 1 phần của #3 (mistranslation; chờ soi ảnh gốc); nhiều mục là CHƯA XÁC MINH thị giác.

---

## 5. NHẬN XÉT VỀ CƠ CHẾ FIX VIỀN CỦA ĐỘI (theo gate3.json + audit)

### 5.1. Cơ chế đội nêu có khớp bằng chứng số học không?

Đội nêu 2 nhánh: (A) mask/CTD tràn viền bubble khi manhwa tắt rim guard; (B) manual mask phủ bubble. Đối chiếu `audit.json`:

- **Nhánh B (manual rect mask) được ủng hộ mạnh:** các ca mất viền nặng nhất đều `manual=true`:
  - slice2/audit3 `box_5bc00b8a` manual=true surv .206;
  - slice49/audit50 `box_d8c22172` manual=true surv .066;
  - slice51/audit52 `box_0b6aaec6` manual=true surv .545;
  - slice68/audit69 `box_22200424` manual=true surv .528 (và 2 box mỏng .981/.998 cũng manual=true).
  → Khớp cơ chế mask chữ nhật phủ lên cả viền bubble.
- **Nhánh A (mask CTD tràn viền khi thiếu rim guard) cũng khớp:** các ca surv thấp **manual=false**:
  - slice67/audit68 `box_385dbd42` .610;
  - slice23/audit24 `box_0ebd905e` .523;
  - slice33/audit34 `box_1f5998b9` .600;
  - slice41/audit42 `box_cf831c1b` .755;
  - slice10/audit11 `box_9bcbe2bc` .846; slice16/audit17 .780/.794; slice32/audit33 .961; slice34/audit35 .824; slice20,31,14,28... đều manual=false.
  → Khớp mask/inpaint không được bảo vệ viền.
- **Nhưng cơ chế chưa đủ để giải thích hết:** vì nhánh B chỉ bao các ca manual=true, còn phần lớn ca manual=false (kể cả các ca team bỏ sót hoặc xếp nhẹ) cần rim/border guard thật sự, không chỉ sửa manual mask. Nếu fix chỉ xử lý manual mask thì 66/41/20/31/14/28/23/67 sẽ còn lỗi.

### 5.2. Gate3.json nói gì?

- `gate3.json` là **mô phỏng re-clean** (dùng `protect_bubble_borders` + `_border_ink_components` + `inp.inpaint_mask`, ghi `/tmp/bbdiag/gate/clean_NNN.png`), **không phải ảnh render cuối**. Vì vậy nó chỉ là bằng chứng số học cho cơ chế, không chứng minh output đã đẹp.
- Trên các box được test, gate3 cho surv_new=1.0/sector_new=1.0 (ví dụ slice2 .206→1.0, slice49 .066→1.0, slice51 .545→1.0, slice68 .528→1.0, slice67? **không có trong gate3**), tức **về số học fix khôi phục được mực viền ở các box target**.
- **Phủ sóng gate3 không đủ:** chỉ 19 dòng, phủ các lát 2,7,9,22,36,47,49,51,52,53,54,60,68,70,71 (nhiều box/lát) — **không có 67** (surv .610, ghost risk .159 trong gate.json), **không có 66, 41, 23, 20, 31, 14, 28** (các ca audit thấp team bỏ sót/đánh nhẹ), không có 33/34/35/10/16/17/32/38/42... Do đó không thể nói "fix đã phủ hết chapter" chỉ từ gate3.
- **Tác dụng phụ ghost/residue gia tăng trong mô phỏng:** gate3 ghi ghost_new tăng trên slice51 `box_0b6aaec6` 0.046→**0.080**, slice68 `box_22200424` 0→0.007 / `1fd395ce` 0→0.013 / `cc1ef015` 0.002→0.011, slice2 0→0.001. `gate.json` (bộ test mở rộng) ghi các spike đáng kể: slice32 `box_6339025b` 0.003→**0.163**, slice34 `box_6694313b` 0.01→**0.067**, slice67 `box_385dbd42` 0→**0.159**, slice15 0.003→0.022, slice10 0→0.011, slice68 0→0.021. Tức **bảo vệ viền tốt hơn (surv 1.0) có thể để lại nhiều xác chữ cũ hơn (ghost)**, đặc biệt ở các lát không có trong gate3. Cần đo ghost trên chính ảnh render sau fix, không chỉ surv.
- **Cảnh báo vận hành:** lúc tôi kiểm tra, file output/processed/manifest đang bị ghi lại (Star output page 020/033/067 mtime ~02:59; Aoashi processed ~02:57; Moonlight clean ~03:03–03:06; server log hoạt động 02:56–03:18). Mọi kết luận từ manifest hiện tại có thể đã bị thay đổi bởi các lần fix đang chạy; cần chốt một bản render cố định và đo lại gate/audit trước khi kết luận pass.

---

## 6. TỔNG HỢP NEW-DEFECT VÀ MỨC ĐỘ

### 6.1. Số NEW-DEFECT được artifact xác nhận (chưa có xác nhận pixel)

| Chapter | NEW-DEFECT artifact | Trong đó nặng/ưu tiên | OPEN |
|---|---:|---|---|
| Star ch.27 | **7** (S1–S7) + 3 đính chính nhãn/mức | S1 slice66 (.412, Nặng), S3 slice23 nâng lên Trung–Nặng (.523), S2 slice41 (.755, Trung) | slice24/35/69 mâu thuẫn audit; watermark/quảng cáo/overset không xem được pixel |
| Aoashi ch.404 | **1** (A1) | A1 S3 `DEMIAN CANT!!` Nhẹ–Trung/OPEN do có thể tên riêng | A2 trùng 2 object "CHẠY ĐI!"; A3 English lề S2 |
| MLR ch.117 | **0** | — | L16 HIYAT/HẤY-A; không xác nhận thị giác 45 lát sạch |
| Moonlight ch.50 | **0** | — | #3 mistranslation là FALSE-POSITIVE khả năng cao (OCR かまぼこちゃん); #1/#2 đã bị sửa sau scan; các vùng rỗng cần soi |
| **Tổng** | **8** | — | — |

### 6.2. Ba lỗi mới nặng nhất

1. **Star slice66 (`page_066.png`, audit slice67, `box_bfbbf54e`) — Nặng:** bubble "Chú ơi!" (từ "AHJUSSI!") mất ~59% mực viền (surv .412, ink 1135, thick .73, manual=false); team scan bỏ sót hoàn toàn (trong khi câu "CHÚ ƠI!" lại bị gán nhầm sang slice68). Đề xuất: thêm slice66 vào target fix viền, preserve border ring, re-clean/re-render.
2. **Star slice23 (`page_023.png`, audit slice24, `box_0ebd905e`) — nâng từ Nhẹ lên Trung–Nặng:** "ÔÔÔÔ!" surv **.523**, ink 814, thick .70 — mức ăn viền gần bằng slice68 (.528, Nặng) và slice51 (.545, Trung). Đề xuất: đưa vào nhóm ưu tiên viền, không chỉ vá "gai trên bubble".
3. **Star slice41 (`page_041.png`, audit slice42, `box_cf831c1b`) — Trung:** surv **.755**, ink 862, thick .51, manual=false, và là nơi thực sự chứa lỗi chia sai/trùng "YOU WILL NEVER FALL AGAIN! HAHAHAHA~!" (key42 rỗng) — team lại ghi nhãn slice42 và không ghi nhận viền bị ăn. Đề xuất: thêm slice41 vào fix viền + sửa nhãn slice42→41 + gộp/chia lại 2 object text.

*(Kế cận: Star slice20 hai box .869/.916; Star slice67 surv .610 + ghost risk .159 không có trong gate3; Aoashi S3 `DEMIAN CANT!!`.)*

---

## 7. DANH SÁCH LÁT "ĐÃ XEM" — TRUNG THỰC

Theo nghĩa **mở ảnh và nhìn thấy pixel**: **KHÔNG CÓ LÁT NÀO** (0/74 Star, 0/57 MLR, 0/19 Aoashi, 0/17 Moonlight) vì tool Read chỉ trả metadata. Danh sách file ảnh đã gọi Read nhưng không nhận pixel: `eye/star/s00.jpg`–`s14.jpg`, `eye/aoashi/s16_clean2.jpg`, và một số ảnh MLR pre-summary không nhớ chính xác file.

Theo nghĩa **đã phân tích artifact (manifest/audit/QA/gate), không phải thị giác**:
- **Star:** toàn bộ 74 key/page (0–73) qua manifest + toàn bộ row `audit.json` + gate/gate3; soát kỹ key0, 14, 19, 20, 23, 24, 28, 31, 33, 37, 41, 42, 49, 51, 52, 66, 67, 68, 69, 70.
- **Aoashi:** toàn bộ 19 key (S1–S19) qua manifest + QA/REPORT; soát kỹ S1, S3, S5, S6, S10, S15, S17, S18, S19.
- **MLR:** toàn bộ 57 key qua manifest + QA/REPORT; soát kỹ key0 (L1), key4 (L5), key12 (L13), key15 (L16 OPEN), key16 (L17), key21 (L22), key27 (L28), key32 (L33), key42 (L43), key49 (L50), key52 (L53), key55 (L56).
- **Moonlight:** toàn bộ 17 key qua manifest + QA/REPORT; soát kỹ key0, key1, key3, key7, key9, key10, key11, key12, key13, key14, key15 (các vùng đội gắn cờ và các object rỗng).

**Không được trích dẫn phần này như bằng chứng đã kiểm tra thị giác 74/57/19/17 lát.** Cần một lượt soi ảnh thật (hoặc mở bằng tool có pixel/OCR/layout metric) để chốt các mục CHƯA XÁC MINH, đặc biệt các ca art bị xóa/wash, chữ tràn/chạm viền, ghost JP/EN, và 45 lát MLR được đội báo sạch.
