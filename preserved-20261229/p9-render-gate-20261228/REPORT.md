# Gate toàn ảnh + đầu vào + Pass 1 không nén — 2026-12-28

## Case Mieruko ch2 p9
- Clean thật trên feat-project: source dark trong region 2.046px → clean **0px**, ghost hết.
- Render trước fix: size 40, ink 113×195, **160px ink ngoài bubble**, mask_overflow=true nhưng guard clear.
- Sau fix: size **35**, preferred 35, ink 99×173, **0px ngoài bubble**, guard clear, không mask_overflow.
- Cơ chế gốc: (1) anchored compose fit theo bbox chữ nhật của oval, bỏ hình interior; (2) growth floor bubble=1,0 chặn shrink khi block phình hơn letter block. Fix: compose fit từng pixel ink trong interior mask/ellipse thật (thử anchor/frame/centroid), growth bubble theo sqrt diện tích clamp 0,85–1,35. Test tall-oval repro fail trước (size 41), pass sau; suite mechanism 17/17.

## Gate 693 lát độc lập (200 manga/1.457 object + 493 webtoon/1.094 object)
Baseline `ed3d3a619` (archive tách, không lẫn WIP) vs after4, cùng bộ lát/object, render trên clean có sẵn, không dịch lại:

| Chỉ số | Manga base→after | Webtoon base→after |
|---|---:|---:|
| ink ngoài bubble >50px | 265→**38** | 267→**29** |
| ink ngoài bubble >5% ink | 109→**38** | 129→**24** |
| phình ink_h>1,6 letter_h | 260→**188** | 18→**6** |
| overflow region >20px | 316→**218** | 7→**6** |
| overlap ink | 12→**0** | 4→**0** |
| size median | 32→31 | 68→66 |
| cap_ratio<0,75 | 4→4 | 14→36 |
| ant size≤38 | 980→1114 (thang manga, cap khớp) | 50→67 |
| skipped guard | 2→2 | 21→20 |

Không claim 0 bug: còn outside-bubble 38+24 object >5%, ghost/clean chưa verify, ant webtoon tăng do fit interior thật (đổi tràn lấy nhỏ hơn). Regression: mechanism 17/17; frame/balloon 7 fail có sẵn trên tip sạch (verify stash); reader_first 4 fail có sẵn (rulebook assert), pass15 pass.

## Audit đầu vào (chi tiết INPUT-AUDIT.md)
- Format/profile sai: **0/12 chương**.
- Container None 644/2.551 (25,2%), source_cap thiếu 667 (26,1%), verified thiếu 652 — tầng input lớn nhất, dồn webtoon.
- Letter bị region cắt >10px: 10; region/letter area>2: 514 (webtoon 510); tâm letter lệch region >50px: 136.
- Seam_owner có dịch 49, inked 42/49; duplicate id 0; Hán sót 6, URL 15.
- Cleanup_verified=false 309/693 lát; ghost>200px 45 nhưng clean hỏng thật chỉ 8, còn lại mask chưa verify ôm art.
- Outside-bubble baseline 238 object >5%: cơ chế render 169, input container-None 44, mask-shape 25 → fix đúng tầng render ở trên.

## Pass 1 bỏ nén
- Bỏ cap session 850px + JPEG q75, tile 960×1360 + q88, rescue q90, Pass1.5 q90. Pass 1/session/sheet/rescue/Pass1.5 gửi **PNG lossless kích thước gốc**; header strip cộng trên trang, không che chữ.
- Payload mẫu: manga 1067×1600 PNG b64 1.808.012 ký tự (cũ JPEG850/q75 192.155 byte); webtoon 1200×800 PNG b64 1.766.556 (cũ 94.578 byte).
- Chỉ khi provider trả lỗi giới hạn thật mới co: api_proxy phân loại dimension/size, parse số px provider báo để co đúng số, ladder nhẹ 2048/q90→1536/q82→1024/q72 (bỏ 1024/q68→512/q38), log lý do provider; lỗi số ảnh/body tổng vẫn chia batch trước (ImageLimitExceeded).
- Test tile gốc + PNG lossless roundtrip pass.

## Obstacles / OPEN
- Gate render trên clean stored, chưa clean lại 693 lát bằng code mới (clean p9 chạy thật; ablation LaMa trước đó 292+137 box).
- Decision 2 chưa chấm lại after (không có render lưu từ gate); eye-check contact baseline/after3.
- Container/source_cap thiếu, seam duplicate, cleanup chưa verify, shout/screen/free overflow còn là nợ tầng input/clean.
- PNG gốc lớn: provider giới hạn sẽ kích hoạt co phản ứng; chưa đo live provider từng lane (không trả phí).
- Quota workspace + VM restart làm mất /tmp giữa chừng; gate after4 chạy lại đầy đủ.
