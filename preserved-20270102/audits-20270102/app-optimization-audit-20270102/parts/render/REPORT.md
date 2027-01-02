# Audit RENDER — app vs render tối thiểu, profile theo thành phần, render thừa — 2027-01-02

Lệnh user nguyên văn: “Còn gì chx so nữa không so cho hết đi để moi ra xem app cần tối ưu với gọt lại gì nữa”

Phạm vi: read-only, repo `~/workspace/manga-main`, nhánh `feat-project`, HEAD `a14df763` (verify cây sạch đầu/cuối audit). Không sửa code app, không commit/push, không chạy chapter dịch, không gọi API. Renderer app chạy qua `_render_snapshot` trên ảnh clean copy trong RAM (không gọi `render_page` nên không ghi manifest/output thật); instrumentation bằng monkeypatch/wrapper ngoài code app. Dữ liệu: Monster ch14–18 + Pick Me Up ch1–26 (31 chapter, 1.953 lát, render stage 161,8 phút = 5,22 phút/chapter, finish 26,0 phút). Luật áp khi chấm: SFX/credit preserve nguyên, không tính preserve là lỗi.

Điều kiện đo: máy 4 CPU, load ~3/4 trong lúc đo (cụm audit khác chạy song song) nên thời gian tuyệt đối là cận trên; tỉ lệ giữa các thành phần và số lần gọi là phần đáng tin. Đã đọc `blocker-qc-audit-20270102/REPORT.md` và `full-raw-vs-app-20270102/REPORT.md` để không làm lại (blocker/QC và clean thô vs app không lặp ở đây).

## Kết luận trước

- **Vẽ chữ không phải chỗ ngốn thời gian.** Snapshot vẽ thật của app trung bình **0,84s/lát** trên tập 20 lát nặng object (6,25 object/lát so với trung bình chapter 2,11), quy về lát trung bình khoảng **0,35s/lát ≈ 22s/chapter**. Render tối thiểu tự viết (PIL, fit đơn giản, cùng font ZeroFont) **0,083s/lát** trên cùng tập — nhanh gấp ~10 lần ở tầng vẽ, nhưng tầng vẽ chỉ chiếm khoảng 7% stage render. Cắt renderer về tối thiểu tiết kiệm tối đa ~0,3 phút/chapter và mất chất lượng thật ở bubble/spiky (mục 2).
- **Thủ phạm số 1: `group_key` toàn chapter bị tính lại cho từng lát.** Khi chapter có dù chỉ 1 object qua seam/mirror (15/31 chapter), `group_indices` trả về **toàn bộ 35–74 lát của chapter** (vì `source_page` là cả dải truyện), và mỗi lần probe signature của 1 lát lại deepcopy + JSON-dump toàn bộ object/box của cả chapter: **0,3–0,9s/lần** (min đo được). Hệ quả đo thật: probe toàn chapter grouped mất **15–51s/lượt quét**, finish grouped trung bình **97,0s/chapter** so với ungrouped **6,6s**; finish dài không phải re-render (signature khớp 100%, render_stale chỉ 7 lát/31 chapter) mà là 2–3 lượt quét probe. Riêng trong render stage, checkpoint quét signature toàn chapter khoảng 4 lần/lát sau khi render xong.
- **Thủ phạm số 2: manifest I/O + deepcopy dưới lock, từng lát một (chapter ungrouped).** Mỗi lát ungrouped nạp manifest 3MB khoảng **8 lần** (`_manifest`/`load_manifest_raw` ~0,22s/lần, phần lớn giữ manifest lock) và `_load_render_snapshot` **deepcopy toàn bộ pages của chapter** (0,7–1,2s) dưới lock cho mỗi lát. Sàn thời gian bị khóa tuần tự khoảng 2,5–3,1s/lát bất kể workers=2, vì phần còn lại cũng Python/GIL-bound.
- **Thủ phạm số 3: PNG encode + decode lặp.** Encode PNG level 1 **0,24s/lát** (1,24MB/lát), decode clean 0,11s, decode raw 0,09s; chapter grouped còn encode tile PNG level 0 rồi encode lại từng lát PNG level 1 (double-encode). JPEG q90 đo được 0,013s và 260KB/lát.
- **Phần code render mua chất lượng thật**: inset/partition double-bubble, balanced wrap + cap theo cỡ chữ nguồn (chữ app to và đều hơn, ít chạm viền spiky), contrast/stroke tự chọn, seam global vẽ một lần qua đường nối. **Phần không mua gì trong cấu hình hiện tại**: toàn bộ stack chọn font (visual match, typography groups, balloon chambers, stabilize) — catalog font không có file nào, `default.ttf` không tồn tại, 4.119/4.119 object kết thúc ở font `default`/ZeroFont, `font_match.reason=auto_guide` 4.092/4.119 — nhưng vẫn tốn ~163ms/lát trên tập đo. `display_lettering.py` (313 dòng) không có caller nào trong app, chỉ test gọi.
- **Render thừa**: checkpoint hits/adopted = **0/31 chapter** ở lượt chạy đầu (không có gì để skip, nhưng vẫn trả tiền quét); finish re-render stale chỉ 7 lát cả đêm, không đáng kể; seam không render trùng trong một lượt (global raster cache theo group_key), cái trùng là **signature/group_key tính lại hàng trăm lần** và checkpoint quét trùng 2 lần/lát (rep + group) cộng refresh quét lại toàn chapter.

## 1. Tập 20 lát và lý do chọn

Quét 1.558 lát có bản dịch của 31 chapter, chấm theo role/container/overlap/độ dài/preserve/seam rồi chọn phủ các dạng thật tồn tại trong dữ liệu. Lưu ý dữ liệu không có object xoay nghiêng (`rotation` = 0 ở 4.119/4.119 object đã dịch), không có container `spiky`/`display` riêng (bubble 2.638, không container 982, box 499; role dialogue 2.269, system_ui 683, shout 579, narration 310, thought 278) — shout trong bubble gai là dạng display gần nhất có thật.

| Lát | Lý do chọn | Object dịch |
|---|---|---:|
| Monster ch14 p005 | bubble thường 1 thoại | 1 |
| Monster ch14 p013 | bubble thường 2 thoại | 2 |
| Pick ch20 p039 | double-bubble chồng nhau + shout 4 | 6 |
| Pick ch14 p015 | dày 12 object dialogue/UI/narration | 12 |
| Pick ch3 p047 | shout 6 + thoại dài 128 ký tự, lát cao 4.807px | 9 |
| Pick ch11 p037 | shout 5 thuần bubble | 5 |
| Pick ch2 p073 | system_ui 19, chữ nhỏ dày (thẻ nhân vật) | 19 |
| Pick ch4 p061 | system_ui 11, residue 15 (nhãn bản đồ) | 11 |
| Monster ch15 p005 | UI 8 + dialogue, overlap, chữ nhỏ (chapter grouped) | 10 |
| Pick ch3 p038 | narration box 4 | 4 |
| Pick ch6 p021 | narration/thought/dialogue trong box, dài 103 | 6 |
| Pick ch4 p021 | thought 5, dài 117 | 5 |
| Pick ch25 p045 | bản dịch dài nhất 218 ký tự | 4 |
| Pick ch26 p028 | dialogue dài 156 trong bubble | 3 |
| Pick ch1 p035 | region cao-hẹp ×2 (dọc), dialogue+UI | 9 |
| Pick ch17 p029 | chữ nhỏ ×5 + cao-hẹp + shout, SFX Hàn preserve | 7 |
| Pick ch25 p064 | preserve 22 vùng + UI nhỏ | 5 |
| Monster ch14 p066 | preserve 12, credit/end-card, ca double-text đã biết | 2 |
| Pick ch1 p051 | lát cao nhất 5.930px, seam mirror, preserve 9 | 6 |
| Monster ch15 p006 | seam mirror ×5 (chapter grouped) | 1 (+5 mirror) |

Ảnh so sánh clean | tối thiểu | app từng lát: `img/*.jpg` (crop vùng object, panel 380px).

## 2. Renderer app vs render tối thiểu

Render tối thiểu tự viết trong script thử nghiệm (không sửa app): lấy `letter_bounds`/`region` nguyên trạng (không inset/partition/grow), greedy wrap theo `draw.textlength`, binary-search cỡ chữ 8..cap×1,2, màu đen/trắng theo median nền, căn giữa, không stroke, bỏ object preserve/seam-mirror/joined. Hai biến thể font: cùng ZeroFont với app (so layout công bằng) và DejaVuSans-Bold hệ thống (so chi phí raster font thật).

### Thời gian (20 lát, chạy 1; chạy 2 cache ấm trong ngoặc)

| | Mean/lát | Median/lát | Tổng 20 lát |
|---|---:|---:|---:|
| App snapshot (refresh màu + resolve font + vẽ) | 0,84s (0,46s) | 0,73s | 16,8s |
| Tối thiểu ZeroFont | 0,083s | 0,083s | 1,65s |
| Tối thiểu DejaVu | 0,144s | 0,075s | 2,88s |
| PNG encode level 1 (ảnh app) | 0,30s | 0,28s | 6,0s |

Tập chọn nặng object gấp ~3 lần lát trung bình nên số/lát cao hơn mặt bằng chapter; tỉ lệ app:tối thiểu ≈ 10:1 ở tầng vẽ là số dùng được. Kiểm chứng tính đúng của phép tái lập: ảnh app snapshot trùng **pixel-identical** với output render đêm qua ở 18/20 lát; 2 lát lệch là lát seam grouped (Pick ch1 p051 lệch 0,22% pixel, Monster ch15 p006 lệch 0,51%) vì production vẽ global qua seam còn snapshot vẽ từng lát — đúng kỳ vọng, và lộ ra một điểm: snapshot từng lát của app **vẽ cả seam mirror** (hexagon dưới ở Monster ch15 p006) trong khi bản tối thiểu bỏ mirror như global; nếu đường per-slice từng chạy trên chapter có mirror thì sẽ double-text, hiện tại group toàn chapter che mất lỗi này.

### Chấm mắt (vị trí / cỡ / xuống dòng / tràn / cắt chữ)

- **Bubble thường**: app thắng rõ. Monster ch14 p005 app cỡ 78, xuống 2 dòng cân, lấp bubble; tối thiểu cỡ 63 một dòng nằm thấp. Cỡ chữ app trung vị ~36 so với tối thiểu ~32 trên tập đo, và đều hơn giữa các bubble cùng lát nhờ cap theo cỡ nguồn + size band.
- **Shout/spiky**: app thắng ở inset+fit — Pick ch3 p047 tối thiểu tràn/chạm viền gai ở 2 bubble ("HAI NGƯỜI CÙNG PHÍA VỚI" lòi phải, "KHÔNG" chạm mép), app nằm gọn và to hơn. Nhưng app không thắng tuyệt đối: Pick ch20 p039 bubble đen "CÔ, PHÁP SƯ MỚI ĐẾN, CŨNG VÀO!" app bị cắt chữ C ở mép trái, tối thiểu vừa; "YVOLKA" cả hai đều cắt Y vì box bắt đầu trong thùy dưới.
- **Double-bubble**: cả hai đều đặt đúng thùy nhờ letter_bounds; partition của app không tạo khác biệt nhìn thấy trên tập này ngoài cỡ chữ.
- **UI nhỏ/thẻ**: hòa, có chỗ tối thiểu sạch hơn. Pick ch2 p073 gần như giống hệt; app xuống 3 dòng "CHẾT/TRONG/CHIẾN ĐẤU" ở 2 thẻ (box bị inset hẹp lại) trong khi tối thiểu 2 dòng đều khắp lưới thẻ. Pick ch25 p064 giống hệt.
- **Narration/thought box, thoại dài**: hòa. Pick ch3 p038, ch4 p021, ch25 p045 (218 ký tự) hai bên gần như trùng; app có 1 widow "CẦN." đứng riêng dòng ở ch25 p045, tối thiểu không.
- **Preserve/SFX/credit**: cả hai giữ nguyên (cùng luật bỏ object preserve). Monster ch14 p066 cả hai đều vẽ đè lên "I'M GOING" còn sót — lỗi clean/preserve, không phải renderer; app 1 dòng gọn hơn tối thiểu 2 dòng chồng chữ A. Pick ch17 p029 app bỏ im lặng 4 object "〰" không vẽ được bằng ZeroFont (chỉ log warning, không blocker — đúng lỗ surface đã nêu ở audit blocker), tối thiểu vẽ chúng thành vệt sóng nhỏ trên art SFX.
- **Màu/tương phản**: không ca nào chữ chìm nền ở cả hai; stroke tự động của app không tạo khác biệt nhìn thấy trên tập này vì nền bubble/box đa số phẳng.

Kết luận tầng vẽ: code app mua **cỡ chữ to/đều + không chạm viền bubble gai + xuống dòng cân**; ở UI/box/narration nó không mua gì hơn bản tối thiểu. Cái giá 10× thời gian vẽ là thật nhưng tầng vẽ nhỏ; gọt renderer về tối thiểu là cắt nhầm chỗ.

## 3. Profile renderer app theo thành phần

Monkeypatch timer trên 20 lát × 2 lượt app (số cộng dồn, hàm lồng nhau nên không cộng ngang được; cProfile ở `work/cprofile.txt`):

| Thành phần | Tổng | Lần gọi | ms/lần | Nhận định |
|---|---:|---:|---:|---|
| `render_text_objects` (vẽ) | 7,86s | 40 | 196 | |
| `_fit_text_in_box` | 5,63s | 250 object | 22,5/object | 72% thời gian vẽ |
| `_measure_w`/`measure_line_ink` | 5,29s | 76.626 | 0,069 | **307 lần đo/object** |
| `ZeroFont.getbbox` | 4,62s | 79.922 | 0,058 | đo bằng bbox phân tích, không cache chéo size |
| `PIL draw.text` (raster thật) | 2,63s | 1.168 | 2,25 | gồm cả minimal |
| `_rasterize_line_mask` (cache miss) | 2,05s | 421 | 4,86 | ZeroFont Python/numpy ss=2, Rust native không có (`HAVE_RS=False`) |
| `_resolve_snapshot_fonts` | 6,54s | 40 | 164 | kết quả cuối luôn default |
| `resolve_groups` (typography) | 2,02s | 40 | 51 | gồm `balloon_chambers` 0,63s/8 lần |
| `match_font` (visual) | 1,90s | 200 | 9,5 | trích ink xong mới biết không có font ứng viên |
| `refresh_page_source_colors` | 3,31s | 40 | 83 | chủ yếu decode raw + sample vài box thiếu profile |
| `_resolve_colors_and_stroke` | 0,78s | 250 | 3,1 | median/std numpy trên crop |
| `_resolve_target_box` | 0,06s | 258 | 0,23 | partition/inset rẻ |
| `drawable` (glyph check) | 0,03s | 258 | 0,11 | rẻ |
| `get_font_object` | 0,07s | 1.950 | 0,03 | cache face theo size hoạt động |

Ba điểm cấu trúc:

1. **Fit đo quá tay**: balanced-wrap DP đo mọi span từ (O(n²) span) ở mỗi size binary-search (~7 size/object), mỗi lần đo là một `getbbox` phân tích trên chuỗi span. 307 lần đo/object để chọn 1 cỡ chữ. ZeroFont có `getlength` dạng công thức (units × aspect) rẻ hơn nhiều và DP dùng prefix-sum độ rộng từ sẽ giảm còn O(n) lần đo/size.
2. **Resolve font là chi phí chết trong cấu hình hiện tại**: không file font nào trong catalog, `default.ttf` thiếu, mọi object về ZeroFont; nhưng `match_font` vẫn trích source ink cho object ngoài bubble rồi mới kiểm tra danh sách ứng viên rỗng, `resolve_groups` vẫn chạy verified-outline + balloon chambers để thống nhất font giữa các thùy double-bubble — thống nhất một font duy nhất. Bật lại khi có font thật thì có ý nghĩa; hiện tại là ~40% thời gian snapshot.
3. **Raster ZeroFont Python thuần**: 4,9ms/dòng cache-miss, ss=2. Bản tối thiểu DejaVu cho thấy font TTF thật không nhanh hơn ở tầng này (median tương đương) vì fit/đo mới là phần nặng, raster chỉ ~1/3 thời gian vẽ. Bật Rust native (`zero_font_native`) hoặc cache mask theo (text,size) xuyên chapter là hướng đúng nếu muốn cắt raster, không phải đổi font.

Ngoài snapshot, đơn vị orchestration đo riêng:

| Đơn vị | Đo thật |
|---|---|
| `load_manifest_raw` (3MB) | 0,22–0,27s/lần |
| `json.dumps` manifest | 0,10–0,17s/lần (save thật còn fragment-cache + fsync + backup rotate) |
| deepcopy toàn bộ pages | 0,65–1,43s/lần |
| deepcopy 1 page | 0,015–0,036s |
| `group_key` toàn chapter | min 0,30s (47 lát) – 0,90s (64 lát) |
| signature 1 lát grouped / ungrouped | ~0,5–0,85s / ~0,007s |
| probe signature toàn chapter grouped | 15–51s/lượt quét |
| `finish_blockers` 1 lượt: grouped 35 lát / ungrouped 67 lát | 17,9s / 4,5s |
| rescue measure toàn chapter | 13,2–15,1s (169–189 object) |
| PNG encode level1 / level0 / JPEG90 | 0,24s / 0,12s / 0,013s mỗi lát |
| decode clean / raw | 0,11s / 0,09s mỗi lát |
| `content_digest` cold / warm | 0,002–0,035s / ~0 (stat-memoized, hoạt động tốt) |
| `chapter_size_bands` | ~0,001s (không phải vấn đề) |

Mô phỏng render global thật Pick ch10 (35 lát grouped, mirror đúng đường `render_commit` trừ ghi manifest): tổng lõi **40,4s** gồm build canvas tile 13,8s (decode clean+raw từng lát, paste), vẽ snapshot 7,6s, lưu tile PNG0 5,7s, stage từng lát PNG1 song song 8,7s, deepcopy snapshot 1,1s, signature/group_key/commit-stamp ~3,0s. Stage render thật của chapter này là 132s; phần chênh chủ yếu là các lượt quét checkpoint signature sau render (~12s/lượt × ~4) cộng rescue/ensure/loads. Đối chiếu 31 chapter: render/lát grouped 4,23s, ungrouped 5,26s; finish grouped 97,0s, ungrouped 6,6s; hồi quy finish ≈ 6,6 + 0,028×(số lát)² nếu grouped (R²=0,92) — dấu vân tay của group_key tính lại theo từng lát.

## 4. Render thừa

- **Signature/checkpoint skip**: cơ chế đúng (probe khớp stored 64/64, 47/47 và mẫu 8/8 ở 4 chapter; artifact current 100%) nhưng lượt chạy đầu không có gì để skip: checkpoint hits/adopted = 0 cả 31 chapter, misses = toàn bộ lát. Cái giá phải trả là các lượt quét: prepare (rẻ khi chưa render vì `rendered=False` thoát sớm), rồi sau render `checkpoint_current_pages` chạy **2 lần/lát** (một lần trong `_render_one` cho rep, một lần trong `_run_group` cho members — chapter grouped là quét toàn chapter 2 lần), cộng `_refresh_render_checkpoint` quét toàn chapter lần nữa. Mỗi lần quét grouped = 2 signature/lát (probe current + build entry) × group_key toàn chapter.
- **Finish re-render stale**: chỉ 7 lát/31 chapter (Monster ch17/18, Pick ch14/15/24, đều `rendered_false` do render error, đều chapter ungrouped), tốn cỡ vài chục giây cả đêm và vẫn stale sau re-render. Không phải chỗ ngốn; finish dài là probe signature (mục 3), và finish gọi `finish_blockers` 2 lượt (enforce + đếm) nên probe toàn chapter 2 lần, chưa kể editorial preflight.
- **Seam render trùng**: không trùng trong một lượt chạy — group vẽ một lần, raster cache theo group_key, commit cache thêm key hậu-commit. Trùng nằm ở encode: tile PNG level 0 lưu xuống cache rồi stage lại từng lát PNG level 1 (Pick ch10: 5,7s + 8,7s), và ở signature: group_key tính lại ở snapshot, commit-check, stamp từng lát (phần stamp đã dùng chung 1 key — mẫu đúng), checkpoint và finish thì không dùng chung.
- **Rescue measure thừa**: đo mực sót cho mọi object đã dịch (169–189/chapter, 13–15s) trong khi object có flag deferred/residue chỉ 8–13; would-rescue có flag 2–5, không flag 0–1. Lát sạch không được đóng dấu `rescue_attempted` (chỉ lát đã rescue mới đóng: 0–2 lát/chapter) nên resume/re-render đo lại từ đầu. Chapter grouped đỡ hơn vì rescue chỉ chạy rep + member có flag.
- **Manifest load thừa**: đường ungrouped mỗi lát nạp manifest ~8 lần và deepcopy toàn chapter 1 lần dưới lock; `ensure_objects` nạp thêm 1 lần/lát dù text_objects đã có (deepcopy+ensure 67 lát = 1,9s, phần lớn là deepcopy của script đo; chi phí thật là lượt load dưới lock).

## 5. Kết luận và đề xuất tối ưu

Code render mua chất lượng thật ở: **fit cân dòng + cap cỡ nguồn + inset/partition** (bubble/shout đẹp hơn tối thiểu rõ), **seam global** (chữ qua đường nối vẽ một lần, mirror không double), **contrast/stroke tự chọn** (rẻ, giữ), **signature/checkpoint** (đúng, resume không render lại lát đã xong — giá trị ở lượt chạy lại, không phải lượt đầu). Không mua gì hiện tại: **stack chọn font** khi catalog rỗng, **display_lettering** dead code, **probe signature lặp** và **manifest load/deepcopy lặp** — đây là gọt được mà không đụng chất lượng ảnh.

Tiết kiệm ước tính theo phút/chapter (baseline render 5,22 + finish 0,84 phút/chapter; phân biệt đo thật/ước tính):

| # | Đề xuất | Cơ sở | Tiết kiệm |
|---|---|---|---:|
| 1 | Tính `group_key` **một lần/lượt quét** rồi truyền `precomputed_group_key` vào mọi probe signature (API đã hỗ trợ; commit-stamp đã làm mẫu). Áp cho checkpoint scans + finish 2 lượt + needs-render | Đo thật: probe grouped 15–51s/lượt, finish grouped thừa ~90s/chapter so với ungrouped | **~0,6 phút/chapter** ở finish + **~0,7–0,9** ở render (ước tính từ số lượt quét; tổng ~1,3–1,5) |
| 2 | Thu hẹp seam group về lát thật sự liên quan seam (owner/mirror/crossing ±1) thay vì toàn chapter; hoặc cache group_key theo revision manifest | Đo thật: group = 35–74 lát chỉ vì 2–10 mirror/chapter | Gộp với #1, phần còn lại chủ yếu giảm canvas/tile; ước tính thêm 0,1–0,3 |
| 3 | Cache manifest trong job (invalidate khi save), snapshot chỉ deepcopy page + group pages, bỏ load lặp trong checkpoint/rescue/ensure | Đo thật: 8 load × 0,22s + deepcopy 0,7–1,2s dưới lock mỗi lát ungrouped | **~0,9–1,4 phút/chapter** (ước tính, chủ yếu chapter ungrouped) |
| 4 | Bỏ checkpoint quét trùng: gộp rep+group thành 1, refresh chỉ quét lát vừa đổi; hoặc tin stamp của commit, không probe lại | Đo thật: 1 lượt quét grouped ~12–48s | Gộp trong #1; nếu làm cả hai, #1+#4 là trần của nhóm signature |
| 5 | Gate rescue measure theo flag deferred/residue + đóng dấu lát sạch | Đo thật: 13–15s/chapter, would-rescue không flag 0–1/6 | **~0,15–0,2 phút/chapter** ungrouped, đổi lấy nguy cơ sót 1 ca uncleaned không flag như Pick ch1 |
| 6 | Tắt stack chọn font khi catalog không có font file (match/groups/chambers/stabilize), bật lại khi có font | Đo thật: ~164ms/lát snapshot, kết quả luôn default | **~0,1–0,17 phút/chapter** |
| 7 | Fit bằng `getlength` + prefix-sum thay DP đo span; cache độ rộng từ theo size | Đo thật: fit 22,5ms/object, 307 lần đo/object | **~0,15 phút/chapter** |
| 8 | Output PNG level 0 hoặc WebP/JPEG cho bản render trung gian; bỏ tile PNG0 (giữ RAM/mmap) | Đo thật: PNG1 0,24s vs PNG0 0,12s vs JPEG 0,013s mỗi lát; tile double-encode ~5,7s/chapter grouped | **~0,13–0,24 phút/chapter** + giảm disk ~5× nếu JPEG/WebP (cần quyết định format export) |
| 9 | `refresh_page_source_colors`: chỉ decode raw khi thật sự thiếu profile, cache raw theo lát | Đo thật: 83ms/lát | ~0,05–0,08 phút/chapter |
| 10 | Xóa `display_lettering.py` + `lettering_plane/layout_plan` nếu không có kế hoạch bật (chỉ test gọi) | Đọc code | 0 phút chạy; giảm bề mặt bảo trì |

Tổng trần thực tế nếu làm #1+#3+#5+#6+#7+#8: khoảng **2,7–3,6 phút/chapter** trên tổng render+finish 6,06 phút/chapter — tức cắt được gần một nửa mà không đổi một pixel nào, vì toàn bộ phần cắt nằm ở probe/load/encode/đo-lặp chứ không nằm ở vẽ. Phần vẽ thật (snapshot + raster) chỉ ~0,4 phút/chapter; muốn cắt sâu hơn nữa phải đụng chất lượng (fit tối thiểu, bỏ seam global) và số đo ở mục 2 cho thấy không đáng.

## File output

- Report này: `~/workspace/app-optimization-audit-20270102/parts/render/REPORT.md`
- Ảnh so sánh 20 lát (clean | tối thiểu | app): `~/workspace/app-optimization-audit-20270102/parts/render/img/*.jpg`
- Số đo tổng hợp: `~/workspace/app-optimization-audit-20270102/parts/render/results.json`
- Script tái lập: `select.py` (chọn lát), `run_audit.py` (app vs tối thiểu + timers, `NO_PROFILE=1` để bỏ cProfile), `orch.py`/`orch2.py` (đơn vị orchestration), `global_sim.py` (mô phỏng render global Pick ch10) — chạy bằng `.venv` của app với `PYTHONPATH=~/workspace/manga-main`
