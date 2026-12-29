# Gate >100 lần render thật — anchor/size sau 30c66fb8e — 2026-12-28

User 07:51 +07: “chưa đủ chắc ăn test trên nhiều lát ảnh hơn đi để xem lại”.
User 07:52 +07: “Ít nhất là phải hơn 100 lần sài không có cái gì hồi quy mới tính”.

## Cách đếm n

Render thật toàn bộ dữ liệu có sẵn, không dịch lại/trả phí, không cherry-pick:

- Genius Professor ch1–4 (`f21d345b/ce2e4778/7eab24c2/b41a284e`): 268 lát.
- Asura murim ch1–4 (`dec558e9/c84a6abe/a5dfed09/2b351178`): 356 lát.
- Tổng **624 lát**, clean đủ 624/624. **493 lát có thoại đã dịch được render thật**;
  131 lát không có object dịch nên không render. **1.094 verdict object độc lập**
  (không đếm lặp cùng case), **1.078 object có size**. Errors render: 0.
- Code mới `30c66fb8e` verify live `git ls-remote` trước quét; baseline `aa0c2d8e5`
  extract archive chạy cùng script/cùng dữ liệu. Sau khi sửa hồi quy tìm thấy,
  quét lại toàn bộ với code đã sửa và commit/push `feat-project`
  **`f59f15af864674eaef64c9eeab6532f417788013`**, main nguyên `25cd5b8ea`.

n = 493 lần dùng lát thật / 1.094 object — vượt gate >100 rõ ràng.

## Hồi quy tìm thấy trong gate và đã xóa cơ chế

Quét đầu trên `30c66fb8e` có **1 hồi quy thật** so baseline: murim ch1 p78 `...`
clear size 200 → **skipped_collision size 48**, chữ chấm nhỏ xíu mép phải.

Trace: punctuation-only source_match = 565 (chấm sized theo glyph height, cap 75).
Nhánh letter-block mới để `base=565` không cap; probe floor=565 fail, preferred
giữ 565, compose trả plan size 317 bị validation loại, object rơi mask-band
fallback size 48. Đã xóa cơ chế preferred không cap: `base` cap ở
`SOURCE_MATCH_MAX_FONT_SIZE=200`, preferred cap theo chiều cao frame
(`app/render/text_renderer.py`). Case p78 về **clear size 200**, anchor Kiuyha.
Regression test mới `test_punctuation_source_match_explosion_is_capped`.

## Số trước/sau (baseline aa0c2d8e5 → code đã sửa f59f15af8)

| Chỉ số | Baseline | Sau |
|---|---:|---:|
| verdict / sized | 1.094 / 1.078 | 1.094 / 1.078 |
| guard clear | 1.056 | 1.052 |
| recomposed | 7 | 10 |
| skipped_collision | 2 | 2 |
| below_readable_floor | 7 | 7 |
| dedup_frame | 9 | 9 |
| low_render_contrast | 11 | 12 |
| stacked | 2 | 2 |
| size median / p10 / p90 | 66 / 49 / 99 | 67 / 44 / 103 |
| size ≤38 | 58 | 55 |
| cap_ratio <0,75 | 7 | 16 |
| ink_w <0,7 letter_w | 199 | 177 |
| ink_h <0,7 letter_h | 503 | 425 |
| ink_w >1,05 region_w | 45 | 17 |
| ink_h >1,05 region_h | 13 | 1 |
| mask_overflow | 0 | 0 |
| \|offset_y Kiuyha\| median / p90 (1.067 object ink overlap region) | 4,0 / 27,5px | **0,5 / 1,5px** |
| \|offset_y Kiuyha\| >50px | 29 | 8 |

Kiểm hồi quy từng object so baseline:

- **Mất thoại mới: 0.** Không object nào clear→skipped/below sau sửa; không object mất size.
- **Lệch anchor tệ hơn: 0** object offset_y >50px và tăng >20px so baseline.
- **Tràn:** ink_h tràn region 13→1, không case tràn cao mới. ink_w tràn 45→17;
  5 case mới theo metric (murim1 p74, murim2 p7, murim4 p3, murim4 p40 ×2)
  eye-check full-res chữ nằm trong bubble/trang — ink đo bằng font default
  nên overestimate so font thật condensed.
- **Double-bubble:** murim ch4 p60 tách hai lobe đúng; recomposed 7→10
  (9 clear→recomposed, 6 recomposed→clear), offset các case recomposed mới
  đều tốt hơn baseline.
- **Chữ nhỏ/phình:** size đổi 957/1.078 object (516 tăng, 441 giảm về letter block).
  cap_ratio<0,75 tăng 7→16 và 13 object mới size≤38: đây là sizing theo letter
  block thay vì phình theo mask frame (vd KHÔNG ĐƯỢC. 200→93 trong region
  416×220; title genius3 p2 84→38). Eye-check không thấy chữ kiến mới, nhưng
  theo metric cap/ant thì đây là thay đổi có chủ đích cần user duyệt mắt.
- **Low contrast mới: 2** (genius1 p11 THOÁT 43→31, murim2 p31 62→47).

Phân tầng offset_y Kiuyha sau sửa (median/p90/>50px): bubble 544 object
0,5/1,5/0; box 130 object 0,5/1,5/0; không container 393 object 0,5/1,5/8;
narration 120 object 0,5/1,5/2; dialogue 547 object 0,5/1,5/5;
thought 281 object 0,5/1,5/0; shout 71 object 0,5/2,0/1.
8 outlier >50px còn lại là joined/seam object (genius2 p72/p73 chữ trùng qua
lát), narration region lệch letter (genius3 p51, genius4 p18 — ink nằm đúng
letter), murim3 p12 recomposed double-lobe, murim4 p39 narration trùng text.

## Eye-check

32 lát đại diện/outlier (bubble lớn chữ ngắn, frame hẹp, narration/box,
double-bubble, thoại dài, size≤38, cap_ratio<0,75, offset outlier, skipped,
stacked, recomposed, shout, system_ui) ở `eye/` full-res JPEG q88 +
`contact-1..4.jpg`. Đã mở xem 4 contact sheet + murim4 p40, murim1 p78 full-res.

Thấy được, không phải hồi quy anchor mới: genius2 p72/p73 chữ joined trùng
qua seam nằm ngoài bubble; genius3 p38 còn tiếng Anh sót do clean; murim3 p12
lobe trên chữ nhỏ; genius3 p2 title chữ nhỏ trong box; murim1 p42 shout frame
hẹp chữ kiến trong bubble nhọn. Các lỗi này có ở baseline/clean, không sinh
bởi vòng anchor.

## Test

Regression frame_anchor + ant_lost + double_bubble + invariant c1/j1/m1/r3 +
containment + seam_double_bubble + waterfall + chapter_flow:
**144 passed, 1 failed pre-existing**
(`test_frame_derived_size_is_a_ceiling...` preferred 48 vs 40, fail sẵn từ
aa0c2d8e5). Test punct mới pass.

## Verdict gate

- **n >100: PASS** — 493 lát / 1.094 object thật độc lập, 8 chapter, 2 series.
- **Anchor/mất thoại/tràn/double-bubble/skipped/below-floor: 0 hồi quy mới**
  sau khi xóa cơ chế punct preferred không cap.
- **Chưa claim “chắc ăn tuyệt đối”**: cap_ratio<0,75 tăng 7→16, 13 object mới
  size≤38, low_render_contrast mới 2 — sizing theo letter block có chủ đích
  nhưng cần mắt user duyệt contact sheet. Chưa rerun Decision 2; lên main vẫn
  chưa sẵn sàng (dịch mean ~0,54, quota seam).

## Obstacles / OPEN

- Ink bbox đo từ composition lines bằng font default, overestimate với font
  condensed thật; 4 object capture mismatch (text trùng `!`/`???`/`......`)
  đã loại khỏi thống kê offset reliable.
- 131/624 lát không có thoại dịch nên không render; kind exclusion
  sfx/title/skip giữ nguyên.
- Joined/seam duplicate genius2 p72/p73, English leftover clean genius3 p38,
  murim3 p12 lobe nhỏ: lỗi cũ ngoài vòng anchor, chưa sửa.
- Chưa rerun gate dịch 4 chapter + Decision 2 sau f59f15af8.

## File

- `scan-fixed.json`, `scan-baseaa0.json`, `scan-new30c.json`, `pages-fixed.json`
- `rendered/` 493 lát render JPEG q88, `eye/` 32 lát chọn, `contact-1..4.jpg`
- `scan_all.py`, log `scan-fixed.log`, `scan-baseaa0.log`, `scan-new30c.log`
