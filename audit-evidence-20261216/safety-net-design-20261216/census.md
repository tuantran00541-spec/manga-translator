# CENSUS LỖI — Manga Translator (kiểm kê defect, 2026-12-16)

Phạm vi: chỉ nghiên cứu từ các nguồn được giao, không sửa code. Mọi số dưới đây trích từ bản gốc các scan/report; chỗ nguồn tự mâu thuẫn hoặc bị vòng kiểm chứng sau đính chính đều ghi rõ.

## 0. Phương pháp đếm và giới hạn bằng chứng

- **Đơn vị đếm chính (primary instance):** 1 dòng defect trong scan/report = 1 instance, gán cho **một** class gốc (tầng sinh lỗi chính) để tổng cộng được. Một dòng có thể mang nhiều triệu chứng (ví dụ vừa ăn viền vừa overset) — triệu chứng phụ ghi ở cột "đóng góp" và ở mục tally triệu chứng (mục 4), **không cộng trùng** vào tổng chính.
- **Mẫu số:** ghi theo từng chapter (lát/trang, box/object, vùng đã dịch) đúng số trong nguồn. Không có mẫu số chung cho mọi class vì nhiều class chỉ đo được ở tầng gate (Kiuyha/CTD rig) — các số gate để riêng ở mục 5.
- **Hai lớp bằng chứng:** quét vòng 1 (2026-12-16) là eye-check full-res từng lát (Star 74/74, MLR 57/57, Aoashi 19/19 + 28 crop, Moonlight 17/17 + 26 crop). ADDENDUM vòng 2 (1214) **không có pixel** (0/74 Star, 0/57 MLR, 0/19 Aoashi, 0/17 Moonlight được xác nhận thị giác) — chỉ đối chiếu artifact (manifest/audit/QA/gate). Vì vậy ADDENDUM dùng để đính chính nhãn/mức và bổ sung defect có số audit, không dùng để phủ định defect thị giác của vòng 1.
- **Đính chính đã áp dụng vào census này:**
- Star: defect "trùng/chia sai HAHAHAHA" nằm ở **slice 41**, không phải 42 (key42 rỗng); câu "CHÚ ƠI!" thuộc **slice 66**, không phải 68; slice 23 nâng từ Nhẹ lên Trung–Nặng (survival 0.523); slice 24/35/69 **mâu thuẫn audit hiện tại** (survival 1.0) — giữ trong tổng scan-claimed nhưng tách khỏi tổng audit-confirmed.
- MLR: nhân đôi thật ở **lát 53**; lát 54 trong báo cáo cũ hiện sạch (2 residue rect là false positive).
- Moonlight: mảnh EN trang 4 là **"FOR 50 YEARS."** (không phải 60); claim "dịch sai KAMABOKO-CHAN" bị ADDENDUM phản bác một phần — OCR nguồn trong manifest là かまぼこちゃん, nên nếu sai thì là lỗi OCR/vision thượng nguồn, chưa chốt được khi chưa soi ảnh gốc p2. Hai defect #1/#2 đã bị đội sửa sau scan (manifest đổi thành `PHÁ HỦY!` / title `ĐIỀU 12⑥ KAYO-CHAN`).
- Nguồn tự mâu thuẫn nhỏ: Villainous ghi "12 blocker" nhưng liệt kê 10 trang `post_inpaint_text_residue` + 4 trang `residue_left` = 14 lượt trang; Moonlight ghi "ghost JP hộp đen 7 vùng" nhưng liệt kê 8 mã (#7, #9, #15, #21, #22, #24, #26, #37). Census trích cả hai con số và dùng số liệt kê được.

## 1. Mẫu số — 7 chapter có quét thị giác đầy đủ + 1 chapter mất dữ liệu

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

## 2. Tổng instances đếm được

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

## 3. Bảng census theo tầng sinh lỗi

38 class: Kiuyha detect 6 · CTD mask 7 · LaMa/Hayai clean 6 · Translate LLM 6 · Render 6 · App-logic/job 7. Cột "Primary" cộng được thành 139; cột "Đóng góp/đo ở gate" là số chồng lấn, không cộng.

### 3.1 Kiuyha detect (tìm khung, không tìm chữ)

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| D01 | Miss hẳn khung/bubble nhỏ, sát mép → chữ gốc sót nguyên, không có object | 2 | Moonlight #31 "BUT," (không có box trong manifest), #20 "AH?" (không có object) — ADDENDUM xác nhận vắng object toàn chapter | Gate e2e: lost dialogue **14/331** (nextleg+F2) vs 17/331 (dm5s2+F2); scratch 87–100/331. Villainous lát 43 nghi rớt downstream chứ không phải miss detect (vòng 4 tái tạo clean sạch) |
| D02 | False box / box giả (art, speed-line, cận cảnh mắt thành khung chữ) | 0 primary chapter | — | Seed0 split: **11/18 ca seed0 là box Kiuyha giả**, chỉ 2 mất chữ thật, 5 tương phản thấp (harness vòng 2). H4 vòng 4: FP là speed-lines + credit/edge marks; precision eye ch124 0.417, Villainous 0/2. Aoashi S10 vùng deferred [266,223,550,429] là cận cảnh mắt, không có chữ |
| D03 | Hình học box sai: quá rộng vượt viền, quá hẹp cắt dòng, chồng nhau ở double-bubble, tách mảnh logo | 0 primary (gán xuống tầng biểu hiện) | — | Đóng góp trực tiếp: Moonlight #5 box phủ nửa bubble; Aoashi #1 mask cắt ngang dòng 3; MLR lát 53 hai box chồng nhau cho 1 double-bubble; Star slice 41 ba object/2 bubble; Busybody "much, everyone!" box chỉ phủ dòng 1/2; MLR lát 5 logo tách "Max"/"Level"/"117"/"11". Post-detector: k2dark-s2 phủ 6/6 gate Wudang ở rig detect nhưng chapter có 0 box — một phần "miss" nằm ở filtering/join sau detector |
| D04 | SFX ↔ shout phân loại sai ở tầng box (SFX thành thoại; shout bị skip) | 2 | MLR lát 22 (chữ bịa "A...!" trong glyph ㅇ của 아), lát 43 (blob "BỐP!" đè glyph 우) | Đóng góp: Moonlight #34 SFX かよちゃん bị coi là text rồi xóa; Aoashi S19 SFX "!!" bị xóa trái chính sách preserve; Busybody ドン ×2 detection skip. SFX rule V4 (2026-12-03): shout có speaker thì dịch, thing-sound mới skip — cả hai chiều đều vi phạm trong mẫu |
| D05 | Sign/logo/graphic bị detect thành text → mask xóa → render chữ phẳng thay thế | 7 | MLR 2 (lát 5 logo chồng lớp, lát 56 logo tẩy dở); Aoashi 4 (S18 scoreboard "ESP 95:02", S15 crest áo → "SERION 1", S10 banner "RNATIONAL CUP" mất chữ E, S10 boards ALKASS phối cảnh bị xóa); Villainous 1 (title bìa chồng logo) | Cộng thêm ở tầng mask/clean: Moonlight title p1/p2, Aoashi S15 screen graphic. Mẫu số: mọi chapter có sign/logo lớn đều dính (5/7 chapter có title/sign defect) |
| D06 | Stratum chữ nhỏ/đơn lẻ/tương phản thấp | 0 primary chapter | — | Gate: stratum single/small **0/13 ở cả hai arm** scratch lẫn production; single-char detection "anchor-blind", fix ở box-stage không phải data. Seed0: 5/18 ca low-contrast |

### 3.2 CTD mask (vẽ mask trong khung)

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| M01 | Mask auto tràn viền bubble (rim guard tắt ở manhwa hoặc bị reject) → viền/gai/đuôi bubble bị clean lấp mất | **27** | Star 19 bubble (survival 0.412–0.992; lát 24 audit gốc ghi rim guard reject inside_share 0.669); MLR 4 (17, 28, 33, 50 — đều bubble shout); Moonlight 2 (#8, #32); Aoashi 1 (S19, kèm wash art mặt/cỏ); Villainous 1 (lát 31 viền vỡ còn mảnh outline) | Triệu chứng viền tổng: 34 bubble (gồm M02) trên **21/74 lát Star (28.4%)**, 4/57 MLR (7.0%), 5/7 chapter dính — cả manga B/W cũng dính, không riêng manhwa. Quy tắc pipeline đã có từ trước: "Mask only the text region, not the bubble border" |
| M02 | Manual mask hình chữ nhật phủ cả bubble | 6 | Star: lát 2 (survival 0.206), 49 (0.066), 51 (0.545), 68 ×3 box manual (0.528/0.981/0.998) — 4 ca mất viền nặng nhất đều `manual=true` | Cơ chế B trong scan Star; ADDENDUM xác nhận bằng audit. MLR không có manual mask nào (find = 0 file) mà vẫn ăn viền → M01 là bệnh gốc, M02 là khuếch đại |
| M03 | Mask hụt coverage glyph/dòng: cắt ngang dòng, phủ nửa bubble, sót chân chữ/dấu/chấm mực | 10 | Moonlight 4 (#5 nửa bubble, #14/#15 cột JP ngoài dải mask, #39 sót "…"); Aoashi 2 (#1 chân chữ dòng 3, #21 eo bubble); Kunon 1 (p17 chữ tay cursive trong hộp thư); Busybody 3 ("much, everyone!" + 2 đuôi margin) | Đây là gốc của phần lớn ghost đọc được (CL01 triệu chứng ≈33 vùng, mục 4). H4 vòng 3: re-clean bằng LaMa cùng mask làm ghost **+0.45** (helped 4/hurt 14) — đổi engine không sửa được mask hụt |
| M04 | Mask hụt halo/glow: phủ glyph core, quầng sáng nằm ngoài mask → ghost-glow | 1 primary chapter (MLR lát 13 vệt nâu quanh "Giáp Lưỡi Kiếm") | MLR 1 | Đo ở gate là chính: P0 oracle-mask (62 case, 61 usable) — Wudang ghost −8.90 (−34.7%) khi dùng oracle mask, ch124 helped 12/13; uniform dilation chỉ −3.31 (CI chứa 0) → **hình dạng mask là đòn bẩy, không phải LaMa prior**. DM10G (dilation radius 10 + brightness guard) B/W paired 31 trang: ghost 6.55→5.64, fringe 10.01→8.43 — cải thiện nhỏ, không diệt |
| M05 | Mask thừa phủ art/sign/SFX/title/links (overmask vùng không phải thoại) | 2 | Moonlight #34 (SFX lớn bị xóa thành khoảng trắng); Aoashi S15 (score bug + logo màn hình bị xóa không khôi phục) | Đóng góp rộng: mọi ca D05 đều đi qua M05; MLR lát 1 mask chạy trên 4 box links; Moonlight #3 mask title quá rộng xóa chân + rain lines |
| M06 | Mask hụt trên nền đen/hộp đen (coverage bệnh P0 trên nền đen) | 3 | Moonlight #7, #22, #26 (ghost JP trong hộp đen) | Triệu chứng hộp đen Moonlight: 8 vùng ghost JP (#7,9,15,21,22,24,26,37) + 2 hộp EN nguyên (#35); Aoashi S18 scoreboard + S19 hộp đen smudge. Hộp đen là stratum lặp lại nặng nhất của manga B/W |
| M07 | SFX pixel coverage sụp (mask SFX yếu) | 0 primary chapter | — | Gate: SFX pixel coverage **0.218** (sàn chấp nhận ≥0.40–0.42); gốc: data-mix/gradient dominance (synth glow dễ chiếm 31.5% data). Distill-rescue FAIL 3/3 seed, app-stage retention khi tắt rescue **1/29**; D6 real-only arm sụp: glow IoU 0.033 vs champion 0.239, retention 0.31 vs 0.59 |

### 3.3 LaMa / Hayai clean

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| CL01 | Ghost/residue **đọc được thành chữ gốc** sau clean (triệu chứng; gốc chủ yếu M03/M04/D01) | 1 primary (Star lát 37 "HAHAHAHA~!" vùng object rỗng) | Star 1 | Tally triệu chứng (không cộng): Moonlight 9 vùng chữ gốc sót + 8 vùng ghost JP hộp đen; Aoashi 7 ghost; Kunon 2 EN sót thật; Villainous cụm lát 43; Busybody 3 cụm EN; MLR 0 ghost đọc được trong bubble; Star 0 ngoài các mục đã liệt kê. Tổng triệu chứng ≈33 vùng |
| CL02 | Ghost mờ / retained ink / smudge không đọc thành chữ | 6 | Kunon 5 bubble vệt xám mờ (p5,8,9,10,16) + 1 vòng mờ p0 | Villainous: 12 blocker residue của job, eye-check thấy phần lớn nằm dưới chữ Việt không đọc được — chỉ 2 vết rõ (43, 31). Busybody: 11 residue rect đều không còn chữ đọc được. Đây là class mà metric app báo nhiều nhất nhưng mắt đọc ít nhất — ngược với CL01 |
| CL03 | Hộp đen bị LaMa lấp thành gradient/blob xám, mất hình hộp, chữ trắng trên nền sáng khó đọc | 5 | Moonlight #9, #12, #21, #24, #37 (blob xóa cả mặt trăng/tóc ở #37) | Chỉ Moonlight có hộp narration đen chồng art phức tạp ở mật độ cao (≥8 hộp/chapter) — class này là bệnh theo stratum nền, không phải theo chapter |
| CL04 | Art damage ngoài chữ: wash trắng, smudge, speed-line/rain-line nhòe, screentone vỡ cục bộ | 5 | Busybody Hayai smudge 3 (1 lớn panel SFX trang 1: chroma>25 Hayai 0.56% vs LaMa/orig 0.08% = 7×; 2 nhỏ); Moonlight #3 (vệt xám-trắng xóa chân + rain lines); MLR lát 4 (vệt trắng chạm glyph 다) | Screentone vỡ **diện rộng: 0** ở mọi chapter (Moonlight diff ngoài region MAE ≈0.00 ở 15/17 trang; Kunon PASS; Aoashi tone nguyên) — hỏng art chỉ cục bộ trong vùng mask ăn vào art. Hayai outside-mask MAE cao hơn LaMa 10/10 trang Busybody |
| CL05 | Clean chạy trên box dịch rỗng/skip → xóa mực không render lại (wipe nội dung lẽ ra giữ) | 2 | MLR lát 1: 4 hộp links credits bị tẩy trắng (4 box translation rỗng nhưng mask/clean vẫn chạy — khớp đúng 4 residue rect app báo); Aoashi S19: SFX "!!" bị xóa không có object tương ứng | Cơ chế: skip ở tầng dịch không tắt clean ở tầng mask. Cùng họ: Aoashi S15 screen graphic, Moonlight #34/#36 SFX xóa dở |
| CL06 | Tẩy dở title/logo: clean ăn một phần, residue đọc được, render đè lên | 1 | Moonlight #1 (title 第12条⑥かよちゃん residue JP+EN) | Đóng góp: MLR lát 5/56, Moonlight #3 (⑥ nhân đôi đè residue), Villainous bìa. Title/logo là vùng duy nhất mà cả 3 tầng D05→M05→CL06→R06 nối nhau thành chuỗi |

### 3.4 Translate LLM

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| T01 | Mất thoại / dịch thiếu ý (region có nhưng dịch rỗng hoặc thiếu mảnh) | 3 (2 + 1 OPEN) | Villainous lát 43: bubble "SURELY YOU DON'T THINK I PLAN TO HURT YOU?" nguyên EN + mảnh "…SHARING LIKE THAT?" — lost-dialogue duy nhất của chapter (1/117 vùng); Moonlight #35: 2 hộp đen "THROUGH THE WINDOW."/"I SAW THEM," object rỗng 801,84–988,742; Aoashi A1 OPEN: S3 `DEMIAN CANT!!` source=translation Latin (có thể là tên riêng — chưa chốt) | Triệu chứng mất thoại toàn mẫu: Villainous 1 cụm; Moonlight 4 vùng (#5 thiếu "50 năm", #20, #31, #35 — trong đó #20/#31 gốc ở D01); Busybody 11 object mất ở tầng render (A01) chứ không ở dịch. Kunon/MLR/Star/Aoashi: 0 mất thoại hội thoại theo eye-check. Metric `lost_dialogue` của app báo 0 ở cả Moonlight lẫn Aoashi — xem A06 |
| T02 | Dịch sai nghĩa/tên | 2 | Kunon: "công tước Kunon" (gốc bá tước/count) p19; "Khoa Đêm" (gốc Knight Course, glossary có cả hai, OCR/LLM chọn nhầm) p19 | Moonlight "KAMABOKO-CHAN" bị ADDENDUM xếp FALSE-POSITIVE khả năng cao (OCR nguồn かまぼこちゃん) — không đếm. Không chapter nào khác phát hiện dịch sai bằng mắt (MLR/Star ghi 0) |
| T03 | Chia/gán text sai bubble (double-bubble chia đuôi, title gộp vào bubble thoại, gán thùy RTL) | 4 | Star slice 41 (bubble trên chứa cả "HAHAHAHA~!", dưới lặp "LẠI NỮA! HAHAHAHA~!"); MLR lát 53 (trên chứa trọn câu, dưới lặp đuôi "CHÍNH LÀ LÒNG THƯƠNG XÓT…"); Moonlight #2 (title "ĐIỀU 12" nhồi vào bubble "DES-TROY!"), #29 (hai thùy đúng RTL gốc nhưng VI dễ đọc ngược) | Triệu chứng nhân đôi/trùng lặp tổng: 4 ca (Star 41, MLR 53, Moonlight #36, Kunon p10 restore+render) — mỗi chapter manhwa/manga đều có ≥1 |
| T04 | Chính sách SFX không nhất quán: EN SFX sót, shout bị skip, thing-sound bị xử lý ngược | 11 | Villainous ~8 (KNOCK, CLICK, SMILE, GRIEF!, WIPE, SUCK!, SWOOSH, STARTLED); Star 2 ("Clang..." lát 19, 70); Moonlight 1 ("*CLOSES*" caption bị skip) | Aoashi: 21 vùng SFX JP preserve trên 10/19 lát (chính sách giữ — không tính defect, trừ "!!" bị xóa ở CL05); MLR/Star SFX Hàn giữ đúng thing-sound toàn chapter. V4 chưa phủ emotion-SFX không có speaker rõ |
| T05 | Credits/title/scanlator/junk chưa dịch (khoảng trống chính sách, không phải model fail) | 5 | Star lát 0 credits + lát 73 thẻ tuyển dụng; Moonlight #13 chú thích scanlator; Aoashi S1 credits (7 preserve region, 0 translated — có chủ đích); Busybody trang 9 scanlator notes dịch một phần lộn xộn | Mọi chapter đều có ≥1 trang credits/junk giữ EN (Villainous bìa + NOTICE, MLR lát 57 thẻ Asura, Star watermark ASURASCANS.COM nhiều lát — OPEN không sửa hàng loạt) |
| T06 | Artifact dấu câu/gạch nối khi dịch | 2 | Aoashi S5 giữ gạch nối "AKU-TSU" khi đã gộp dòng; S13 thừa 3 dấu chấm "AKUTSU......!!" | Mức nhẹ; chỉ Aoashi ghi nhận vì scan soi tới mức này |

### 3.5 Render

| ID | Class | Primary | Chapter / bằng chứng | Đóng góp / đo ở gate |
|---|---|---:|---|---|
| R01 | Overset: chữ quá khổ/tràn bubble/đè art/chạm viền | 9 | Moonlight 4 (#17 biển tràn hai phía, #19 tràn ngang đè screentone/nhà — ghi rõ "render không wrap theo bubble_mask", #25 đè mặt/tay, #30 đè speed lines); Aoashi 3 (S19 "Một ngón tay…" font ~3× gốc, "VỪA NÃY," phẩy chạm viền/art, S17 chạm viền gai); Star 2 (lát 51 tràn đáy, lát 53 khối chữ chạm viền) | Triệu chứng overset còn ở MLR 53 (gán T03), Aoashi S19 bubble trái (gán M01), Moonlight #32/#37 (gán M01/CL03). Cả hai chiều fit đều hỏng (R01 + R02 = 19 primary) → fit không neo theo hình học bubble thật |
| R02 | Undersized/clip: chữ tí hon trong bubble lớn, cắt mép, gần không đọc được | 10 | Moonlight 9 (#4,6,11,18,23,27,28,33,38 — "KAYOOOOOO!!" shout lớn thành tí hon); Aoashi 1 (S3 "CHẠY ĐI!" nhỏ lệch phải trong bubble rộng) | Moonlight là chapter duy nhất có undersized hàng loạt (9/107 vùng ≈8.4%) — manga B/W với bubble shout lớn + narration hộp đen là stratum phơi bày class này |
| R03 | Sai vị trí/căn lệch: lệch phải, sai badge, ticker sai dạng, chữ nhỏ lệch trong hộp | 7 | Aoashi 5 (S15 "TRỰC TIẾP" giữa màn hình thay vì badge góc, ticker dọc ngoài mép màn hình, S6 dồn phải sát viền, S19 hộp đen lệch phải nửa trái trống, banner cuối lệch phải); Kunon 2 (p4 hai khối narration sát nhau chạm nét cây, p13 "NHƯNG…" lệch đáy bubble) | Kunon p4 là lỗi layout duy nhất job báo; RTL của Kunon PASS toàn chapter nên R03 ở Kunon là căn lề, không phải thứ tự đọc |
| R04 | Text nhân đôi khi render (nhiều object chồng cùng một câu) | 1 primary | Moonlight #36: 3 object `DAMMIT`→"KHỐN NẠN" chồng nhau sai cỡ/vị trí + SFX JP trùng nghĩa | Triệu chứng trùng lặp: Star 41 + MLR 53 (gán T03 vì gốc ở chia/gán), Kunon p10 (gán R05). Không có gate dedup nào bắt được 3 object giống hệt nhau trong cùng một trang |
| R05 | Restore/skip-on-overset: placement fail → app khôi phục ảnh gốc hoặc bỏ render, để lại chữ gốc/mờ | 2 | Kunon p10: region `placement_overset` → restore gốc "HONESTLY," + bản dịch render ngay dưới (blocker editorial duy nhất của job); Busybody trang 6: chat bubble `below_readable_floor` + `placement_overset` → giữ gốc, bong bóng mờ không đọc được | Đây là cơ chế biến lỗi fit (R01) thành lỗi sót chữ gốc (CL01) — hai class nối nhau. Kunon p10 được ghi là "bệnh cũ của stack" ngay trong showcase đầu tiên |
| R06 | Font/style không khớp: font lệch hệ, glyph Đ gạch dài, chữ phẳng thay logo kim loại/phối cảnh | 2 primary | Moonlight #10 (font Bangers lệch hệ), #40 (font `dialogue.mac-dinh-3` chữ Đ crossbar dài trông như gạch ngang ở cỡ nhỏ — toàn chapter) | Đóng góp: MLR lát 5 số "117" đổi style viết tay, lát 56 chữ thường thay logo kim loại; Aoashi "SERION 1"/"RNATIONAL CUP"/ALKASS phẳng lệch phối cảnh (gán D05). Zero-font render (2026-12-15) là hướng thay thế đã test ngoài app, chưa tích hợp |

### 3.6 App-logic / job (đơn vị: lần xảy ra, không cộng vào 139)

| ID | Class | Occurrence đếm được | Bằng chứng |
|---|---|---:|---|
| A01 | **Re-clean sau render làm render mất hiệu lực, finish không render lại** (render-loss / render-close kẹt) | **5 job-occurrence / 3 chapter** | Busybody p7: tái hiện **2/2 job** (Hayai clean_rev 4 > render_rev 1; LaMa 3 > 1) — 11 object đã dịch mất khỏi output, API 409. Chapter-random Asura (MLR): trang 0/9 bị skipped + clean_revision lệch → export 409, phải unskip + process + render tay; report ghi "cùng họ lỗi mất trang 7 ở Busybody". Overnight Star: job `ea4acafb` finish pending >20 phút, job `c73060fa` render 73/73 done nhưng finish pending từ 05:43 — manifest trang 0 `render_revision=2` nhưng `rendered=false`, stage đếm 73/73 trong khi manifest có 74 trang nên không bao giờ đóng; PDF phải ghép từ PNG trên đĩa. Cả 2 job dài của Star đều kẹt cùng trạng thái |
| A02 | Manifest-write fatal, không retry/degraded mode | 3 job chết trực tiếp | Qwen4 job `fd9f4fb1` chết ở render khi ghi `manifest.lock` Errno 122 → dữ liệu 111 vùng sau đó bị xóa trong đợt dọn đĩa, không khôi phục được (chapter thay thế `4f7de09f` có 0 bản dịch). Asura job đầu chết ở translate vì manifest backup write (6MB). MangaDex job chết ở render 5/17 cùng quota |
| A03 | Render crash | 1 (đã fix) | `POST /api/render/chapter` TypeError `group_indices(pages_list)` thiếu tham số `index` (export.py:497) trên main `ffe8e48d7`; fix `46a8f2bd8`, tests 20/20 — lỗi app duy nhất trong mẫu đã được fix và push |
| A04 | Job record mất / export fail khi trang stale | 4 | Star job 1 (`2d194ea3`) + job 2 (`ea4acafb`) mất record sau SIGTERM server/coordinator (API 404 sau restart); export `force=true` re-render trang stale chết Errno 122 → HTTP 500; Villainous job 1 runtime restart giết server+relay ở render 37/55 (resume khôi phục sạch); MLR server OOM-kill 1 lần (exit 137) |
| A05 | Quota file-count VM (~503k files, Errno 122 dù còn 43GB trống) giết job | ≥7 lần nổ | Hayai job đầu chết clean 10/10; Qwen4 ×2 job; Asura translate; MangaDex render; Aoashi job đầu chết ở clean 01:16 (workspace 490,003 files); Star export 06:4x. Dọn 490,003→419,820 files (giải phóng 70,183) rồi quota **quay lại cùng đêm** khi file count leo lại |
| A06 | **QA/gate mù điểm**: metric báo sạch trong khi quét sâu tìm thấy defect | 4 chapter bị overturn | Moonlight: QA cũ `lost_dialogue 0` → scan tìm 4 vùng thoại/narration EN sót (ADDENDUM xác nhận vắng object). Aoashi: QA residue **1** → scan 21 defect. MLR: QA đầu 6 nhóm defect → scan 12 (thêm viền 28/50, nhân đôi thật ở 53 không phải 54). Star: QA residue 17 → scan 25 bubble viền + 8 defect khác. Cơ chế mù: `lost_dialogue` đếm object có OCR mà dịch rỗng — bubble bị detector miss không có object nên vô hình với metric. Gate3 sửa viền: chỉ 19 dòng/~15 lát, thiếu slice 67 (ghost risk 0.159) và toàn bộ 66/41/23/20/31/14/28; ghost_new tăng sau fix ở slice 32 (0.003→0.163), 34 (0.01→0.067), 67 (0→0.159) — gate đo survival mà không đo ghost trên ảnh render cuối |
| A07 | Lane/relay/coordinator ops | 5 sự cố | 95× HTTP 429 (1214-free giới hạn concurrency, app 4 worker song song) giết job Asura đầu — relay serialize + retry 429/5xx + normalize `reasoning_effort` mới hết; surrogate credential wiring thẳng vào pinned transport → 401 (3 job Villainous đầu dịch 0 vùng); coordinator trần poll 90 phút phân loại nhầm job Star đang chạy thành timeout → chuyển lane GLM nhầm lúc 04:36:31 (1214-free không chết: 79/97 request 200 trong window); picker MangaDex hỏng User-Agent; relay window Star job1: 55/67 request 200 |

## 4. Tally triệu chứng chéo (không cộng trùng — để thấy class nào người đọc thật sự gặp)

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

## 5. Tỉ lệ đo ở tầng gate/rig (mẫu số riêng, không trộn với census chapter)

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

## 6. VÒNG LUẨN QUẨN — bằng chứng lỗi đã biết/fix/gate rồi tái xuất hiện

### 6.1 Timeline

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

### 6.2 Sáu vòng luẩn quẩn có bằng chứng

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

## 7. Ba bằng chứng luẩn quẩn mạnh nhất (xếp theo độ chặt của chuỗi bằng chứng)

1. **Render-loss (Vòng 3):** cùng một cơ chế được chẩn đoán bằng số revision (clean_rev > render_rev) ở Busybody, được report chapter-random tự nhận diện là "cùng họ" trong ngày, rồi tái hiện nguyên trạng ở 2/2 job dài của Star đêm đó với bằng chứng manifest (rendered=false, stage 73/73 ≠ 74). Đây là vòng có bằng chứng nhân-quả đầy đủ nhất: phát hiện → chẩn đoán → hoãn fix → tái phát ×3 chapter.
2. **Ăn viền bubble (Vòng 1):** từ 1 lát Villainous (31) → 2 lát MLR trong QA đầu (17/33) → 4 lát sau quét sâu (thêm 28/50) → 21/74 lát Star với survival đo được tới 0.066; và gate sửa viền cho thấy đánh đổi ngược (ghost_new 0.003→0.163) cùng độ phủ thiếu (thiếu slice 66/67 nặng nhất). Chuỗi cho thấy cả bệnh lẫn thuốc đều đo được, nhưng thuốc chưa từng được đo trên toàn chapter ở cả hai phía của đánh đổi.
3. **Metric mù lost-dialogue (Vòng 4):** QA báo 0 ở Moonlight/Aoashi/Busybody, quét sâu overturn cả ba bằng artifact độc lập (vắng object trong manifest cho "BUT,"/"AH?"/2 hộp đen; 11 object Busybody mất ở render). Vòng này nguy hiểm nhất về mặt hệ thống vì nó làm các vòng khác trông như đã đóng: verdict "GIỮ DM10G" dựa trên metric hẹp (ghost trong bubble) trong khi bệnh nằm ngoài bubble.

## 8. Chưa đếm được / OPEN (không cộng vào tổng)

- **Wudang ch.1:** defect 158→41, lost 19+→7 sau 2 vòng fix; 22 "miss" là code gate. Không có decomposition/mẫu số trong nguồn được giao — 41 defect còn lại chưa phân class được.
- **All-chapters pass 2026-12-06:** seam-duplication, slice-55 split (chờ quyết định detection), avatar-overlap, defect-1 — ghi nhận tồn tại, không có số instances trong nguồn.
- **Aoashi A2/A3:** 2 object "CHẠY ĐI!" ở S3 (có thể là 2 bubble gốc — cần soi ảnh gốc); English lề dọc S2 trong report cũ không thấy object tương ứng. Chưa kết luận.
- **Star watermark ASURASCANS.COM** nhiều lát (OPEN, manual mask đã gỡ một phần) và slice 24/35/69 tranh chấp audit — cần đối chiếu lại row audit gốc của đội.
- **Moonlight #3:** chữ gốc p2 là かよちゃん hay かまぼこちゃん — cần soi ảnh gốc để chốt lỗi OCR hay lỗi dịch.
- **Villainous lát 43:** cơ chế rớt downstream (seam dedup/deferred) là suy luận từ tái tạo vòng 4, chưa có bằng chứng trực tiếp trên production path.
- **SFX preserve:** Aoashi 21 vùng/10 lát, MLR/Star SFX Hàn toàn chapter — giữ theo chính sách, chỉ tính defect khi bị xóa/bịa (đã đếm ở D04/CL05/T04).
- **42000px strip Chromium 131 không paint đáy** và MTA ch5 (82 vùng chưa dịch) — ghi trong pipeline, ngoài mẫu chapter được giao.

## 9. Nguồn

- `~/workspace/bubble-border-fix-20261216/scans/{star-supreme-ruler-ch27,aoashi-ch404,max-level-returner-ch117,moonlight-act-ch50}.md`
- `~/workspace/bubble-border-fix-20261216/scans-1214/ADDENDUM.md`
- `~/workspace/chapter-random-20261215/REPORT.md`, `~/workspace/chapter-overnight-20261215/REPORT.md`
- `~/workspace/showcase-20261214/REPORT.md`, `~/workspace/showcase-manga-20261214/REPORT.md`, `~/workspace/showcase-hayai-20261215/REPORT.md`, `~/workspace/showcase-qwen4-20261215/REPORT.md`
- `~/memory/topics/manga-pipeline.md`
- `~/workspace/harness-research-20261215/TONG-KET-HARNESS.md` (mục 1–7 + phụ lục vòng 1–4)
