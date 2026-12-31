# Eye-check ch5 — HẾT 87 slice (worker C, 2026-12-30)

Phương pháp: mở hết 87 forensic sheet raw|detect|clean|render (lưới 3 sheet/lô, panel 400px, chữ đọc được), đối chiếu metrics.json từng box, crop native after-render cho slice nghi lỗi (thư mục eye-check-ch5-crops/). Không lấy mẫu.

## Kết quả: sạch 36/87 · lỗi nhẹ 22/87 · lỗi nặng 29/87

- Nặng (29): p009,p013,p014,p018,p020,p024,p042,p044,p048,p057,p058,p059,p060,p061,p062,p063,p064,p065,p066,p067,p069,p070,p071,p073,p074,p075,p076,p077,p081
- Nhẹ (22): p000,p002,p006,p008,p012,p025,p029,p031,p032,p034,p035,p039,p040,p043,p045,p046,p047,p051,p055,p080,p085,p086
- Sạch (36): p001,p003,p004,p005,p007,p010,p011,p015,p016,p017,p019,p021,p022,p023,p026,p027,p028,p030,p033,p036,p037,p038,p041,p049,p050,p052,p053,p054,p056,p068,p072,p078,p079,p082,p083,p084

## Mẫu lỗi chính
1. **SFX Hàn leftover nguyên vẹn là lỗi hệ thống, không phải cá biệt**: 24/29 slice nặng là SFX Hàn còn nguyên. Hai cơ chế: (a) kiuyha_fast box không có CTD mask → translation trống → không clean không render (p013,018,057,058,060,061,064,066,067,069,070,073,074,075,076,077,081...); (b) SFX không được detect chút nào (p009 흠, p044 스, p062 덜컥, p063 차차/악, p065 toàn slice 0 box).
2. **Render chồng lên leftover**: p048 'Bíp' bị 삐 che, p059 'Sột' đè 스윽, p060 'Rụp' đè 럭, p071 'Sột' giữa mảnh 스륵.
3. **p059 đặc biệt**: clean panel ĐÃ xóa 철퍽 nhưng render panel hiện lại nguyên — render không composite từ clean cho box đó (hoặc box bị loại khỏi render nhưng lấy raw). Retained-ink đo raw→clean nên không bắt được lỗi này.
4. **Viền bubble bị clean ăn**: p014 (mất hẳn viền trên, chữ ngoài bubble), p042 (viền đứt đoạn). Forensic không có flag nào cho viền.
5. **Mất thoại**: p020 box 'ESMERALDA RISNERGER.' trống hoàn toàn; p080 chữ mini 'Of course' mất.
6. **Bảng hiệu tràn**: p024 tràn 2 phía + không nghiêng; p043 tràn lên tường.

## Forensic bỏ sót (eye thấy, metrics không flag)
- p009, p044, p062, p063, p065: SFX không detect → không box → không flag (p065: 0 box, flags rỗng, slice đầy SFX).
- p014, p042: mất/đứt viền bubble — không flag.
- p025 mảnh biển Hàn, p080 mini-text mất, p047 ghost mờ — không flag.
- p069: 3x 하아 chỉ 1 box; p064 촤악 không box.
- Ngược lại false-positive: p032 retained_ink 0.216 nhưng clean mắt thấy sạch; p024 retained flag đúng hướng nhưng lỗi thật là chữ tràn bảng chứ không phải leftover.

## Bảng 87 slice
| slice | verdict | mô tả |
|---|---|---|

| p000 | nhẹ | Credit banner: 4 ô credit + ô Discord bị xóa trống, logo ASURASCANS.COM giữ nguyên, title VN đè lên art, mảnh chữ Hàn sót dưới title |
| p001 | sạch | Bubble vừa, clean sạch |
| p002 | nhẹ | Chữ lệch lên trên, nửa dưới bubble trống nhiều (anchor 86px) |
| p003 | sạch | 3 bubble vừa, không leftover |
| p004 | sạch | Bubble đôi + bubble dưới vừa |
| p005 | sạch | Chữ sát viền nhưng trong bubble |
| p006 | nhẹ | SFX 'Nhếch mép' trắng mờ trên nền vàng, khó đọc |
| p007 | sạch | 2 bubble vừa |
| p008 | nhẹ | Vệt trắng nhỏ sót phải bubble trên (clean/render), chữ sát viền phải; bảng cửa ok |
| p009 | nặng | SFX Hàn 흠 còn nguyên cạnh đầu, KHÔNG có box detect — forensic bỏ sót |
| p010 | sạch | 3 bubble vừa |
| p011 | sạch | Bubble vừa (dịch 'sir'→'cô' là lỗi xưng hô, ngoài visual) |
| p012 | nhẹ | Chữ dồn lên trên, bubble trống nửa dưới |
| p013 | nặng | SFX 덜컥 còn nguyên (kiuyha_fast, translation trống) |
| p014 | nặng | Clean xóa mất viền bubble trên: '...Ồ, trời ơi.' nằm ngoài bubble; chữ dưới chạm viền trái. Crop p014-bubble |
| p015 | sạch | 2 bubble gai vừa |
| p016 | sạch | 4 bubble vừa |
| p017 | sạch | Bubble vừa |
| p018 | nặng | SFX 음음- còn nguyên; 'Vậy thì...' chạm/tràn viền phải; chữ bubble đôi nhỏ lệch trái |
| p019 | sạch | 2 box narration vừa |
| p020 | nặng | Box giữa trống hoàn toàn: 'ESMERALDA RISNERGER.' bị clean xóa, translation trống, không render — mất thoại |
| p021 | sạch | 2 box vừa |
| p022 | sạch | 2 box vừa |
| p023 | sạch | 2 box vừa |
| p024 | nặng | Bảng 'PHÒNG HỒ SƠ DI TÍCH BẮC ÂU' tràn khỏi bảng cả 2 phía, không nghiêng theo bảng. Crop p024-sign |
| p025 | nhẹ | Mảnh biển Hàn 실 còn ở góc trái trên, không detect |
| p026 | sạch | SFX 'Két' sạch, bubble vừa |
| p027 | sạch | Bubble vừa |
| p028 | sạch | 3 bubble vừa |
| p029 | nhẹ | SFX 'Sột' trắng mờ sát mép phải |
| p030 | sạch | 3 box vừa |
| p031 | nhẹ | Chữ nhỏ, lệch lên trên, box trống nhiều |
| p032 | nhẹ | Chữ box trên sát cả 2 viền trái/phải (retained flag là false-positive: clean thực tế sạch) |
| p033 | sạch | 3 bubble vừa |
| p034 | nhẹ | 'Đương nhiên!' chạm viền trái bubble |
| p035 | nhẹ | Logo title Hàn + credit Hàn giữ nguyên không dịch (có thể chủ đích giữ logo) |
| p036 | sạch | 2 bubble vừa |
| p037 | sạch | Bubble vừa |
| p038 | sạch | 2 bubble vừa |
| p039 | nhẹ | Chữ bubble trên nhỏ; bubble dưới sát viền |
| p040 | nhẹ | 'Mình mười bảy.' nhỏ, lệch trong bubble |
| p041 | sạch | 3 bubble vừa |
| p042 | nặng | Bubble dưới viền bị clean ăn đứt đoạn trên/trái, 'Cảm ơn cô.' chạm viền phải. Crop p042-bubble |
| p043 | nhẹ | Bảng nhỏ cạnh cửa: chữ tràn khỏi bảng lên tường. Crop p043-sign |
| p044 | nặng | SFX Hàn 스 còn nguyên cạnh tay, KHÔNG detect — forensic bỏ sót |
| p045 | nhẹ | Chữ dồn hẳn sang phải, nhỏ hơn raw nhiều, trống trái lớn |
| p046 | nhẹ | Chữ lệch phải, nhỏ so với raw |
| p047 | nhẹ | Ghost mờ của chữ cũ còn thấy trong box trên sau render |
| p048 | nặng | SFX 삐 còn nguyên, chữ 'Bíp' render bị SFX che gần hết (chỉ lộ góc đỏ); hexagon chữ sát viền. Crop p048-sfx |
| p049 | sạch | Không thoại, art nguyên |
| p050 | sạch | 2 bubble vừa |
| p051 | nhẹ | Chữ sát viền bubble đôi |
| p052 | sạch | Nhãn kệ A-001/A-101 vừa |
| p053 | sạch | 2 bubble vừa |
| p054 | sạch | Bubble vừa |
| p055 | nhẹ | Gáy sách 'THE FUNDAMENTALS OF COOKING' tiếng Anh giữ nguyên |
| p056 | sạch | Bubble vừa |
| p057 | nặng | SFX 슥 còn nguyên trên sách; chữ bubble lệch xuống dưới |
| p058 | nặng | SFX 철퍽 còn nguyên |
| p059 | nặng | Trên: 철퍽 clean đã xóa nhưng RENDER hiện lại nguyên; dưới: 스윽 còn nguyên + 'Sột' đè chồng lên SFX/ngón tay. Crop p059-top/bottom |
| p060 | nặng | SFX 주물 ở giữa còn nguyên; 'Rụp' đè lên SFX 럭 còn sót; mảnh Hàn sót cạnh 'Mò' |
| p061 | nặng | SFX 으응 còn nguyên |
| p062 | nặng | SFX 덜컥 lớn còn nguyên, KHÔNG detect — forensic chỉ flag anchor |
| p063 | nặng | SFX 차차 trên + 악 cạnh mặt còn nguyên, KHÔNG detect |
| p064 | nặng | Nhiều SFX 악/촤악 còn nguyên (chỉ 'ÁÁ!!' được render) |
| p065 | nặng | 0 box: toàn bộ SFX 사악/악악 còn nguyên, forensic không flag gì |
| p066 | nặng | SFX 악 trên + 쿵 trên sách còn nguyên |
| p067 | nặng | SFX 팔랑 còn nguyên trên trang sách |
| p068 | sạch | Slice đen, không thoại |
| p069 | nặng | SFX 하아 x3 còn nguyên (chỉ 1 cái có box) |
| p070 | nặng | SFX 스윽 còn nguyên |
| p071 | nặng | Clean ẩu: mảnh SFX 스륵 còn rõ quanh 'Sột', vệt mờ trên da. Crop p071-sfx |
| p072 | sạch | 3 bubble vừa |
| p073 | nặng | SFX 뚜뚜 còn nguyên trên máy |
| p074 | nặng | SFX 촤 còn nguyên; chữ panel lệch phải nhẹ |
| p075 | nặng | SFX 꿀렁 còn nguyên |
| p076 | nặng | SFX 꿀렁 x2 còn nguyên |
| p077 | nặng | SFX 촤악 còn nguyên |
| p078 | sạch | SFX 'Tuôn' sạch, bubble vừa |
| p079 | sạch | 2 bubble vừa |
| p080 | nhẹ | Chữ mini 'Of course' ngoài bubble dưới bị xóa mất không render; chữ bubble trên nhỏ lệch |
| p081 | nặng | SFX 끼익 còn nguyên cạnh cửa; chữ bubble dưới lệch phải |
| p082 | sạch | Bubble + box vừa |
| p083 | sạch | Box + bubble vừa |
| p084 | sạch | 3 box/bubble vừa (hello lặp p083 là overlap raw, không phải lỗi) |
| p085 | nhẹ | Chữ lệch phải trong bubble |
| p086 | nhẹ | Credit cuối: SFX 파링 còn nguyên, logo Asura bị xóa còn mảnh, chữ lệch phải; quest panel ok |

## Crop native kèm theo (eye-check-ch5-crops/)
p000-credit, p009-sfx, p014-bubble, p020-emptybox, p024-sign, p042-bubble, p043-sign, p048-sfx, p059-top, p059-bottom, p060-sfx, p062-sfx, p065-sfx, p071-sfx, p080-mini, p086-quest, p086-credit — crop từ after-render native 900px (p000: 1532px).

## Verdict gate
Chapter 5 CHƯA đạt: 29/87 slice lỗi nặng, tập trung ở SFX Hàn (cơ chế kiuyha_fast-no-mask + SFX không detect). Thoại bubble thường thì tốt (đa số slice thoại sạch/nhẹ). Chưa nên chạy chapter tiếp theo theo cùng pipeline nếu chưa xử lý cơ chế SFX — chapter sau sẽ lặp đúng lỗi này.
