# Render pipeline trace manga vs webtoon — 2026-12-28

Tip: `feat-project` = `9ad4fbed943b28c1df70fb24104ba45bd80623c6` (git ls-remote; code đọc qua GitHub connector tại đúng SHA vì worktree `chaos-review-wt` bẩn + exec bị gắn cờ execution-risk, không chạy git/code trong đó). Read-only, không sửa/commit.

## Verdict ngắn
Không có 2 render pipeline. Có 1 render dùng chung (`render_text_objects` → `render_text_in_box`/`auto_fit` → `compose_text`/`_fit_text`), format chỉ đổi: detector, ingest/slice, seam, inpaint kwargs, và đúng 2 render flag manga (`patterned_bg_halo`, `compact_word_floor`). Mọi logic đặt chữ phân nhánh theo `container`/`verified_balloon`/`anchor_center`/`lock_frame` — không theo format. Lỗi nặng nhất không phải manga-vs-webtoon mà là: anchored-compose bypass containment + force-paint khi collision + merge chết + region semantics khác nhau (manga = cột chữ hẹp, webtoon = Kiuyha frame) nhưng cùng một anchor logic.

## Routing/profile
| Nhánh | Manga | Webtoon/manhwa | file:line |
|---|---|---|---|
| Default format | phải chọn explicit `manga`/`auto`; mọi default = `manhwa` (router, job, normalize) → quên chọn = manga chạy webtoon slice+seam+model | mặc định | `pipelines/spec.py:11,19-24`; `routers/ai_mode.py:41`; `ai_mode/job.py:74,280` |
| Auto classify | vision, fallback heuristic tỉ lệ: median h/w ≤1.85 & ≥2 ảnh → manga; ≥2.1 hoặc strip ≥2.5 & h≥2000 → manhwa; còn lại manhwa | | `pipeline.py:362-384`; `pipelines/manga.py:132-154`; `ai_mode/format_classifier.py:248` |
| Ingest | page nguyên, resize ≤2800w, không stitch_core | slice dọc target 2400 + stitch_core/core | `pipelines/manga.py:156-207,86-110`; `pipelines/manhwa.py:34-49`; `parameters.py:160,173-179` |
| Detector | YOLO manga riêng, thiếu model = hard error, end2end, box tighten pad3 quanh glyph → **region = cột chữ** | Kiuyha webtoon, box = frame detector (clamp core, split blocks/sideways, solo OBB) | `pipelines/manga.py:77-84,304-350,653-760`; `detector/kiuyha_detector.py:2496,2657-2665,2763,2905` |
| Seam/global | tắt cả shared+global | bật cả hai; global canvas ghép slices, owner/mirror | `pipelines/manga.py:89-90`; `manhwa.py:37-38`; `render/global_seam.py:111-141,199-300`; `routers/render_commit.py:521-544,825-847` |
| Render flags | halo=True, compact_floor=True, multi_merge=False | cả 3 False | `spec.py:74-80`; `manga.py:91,105-106`; `manhwa.py:39,44-45`; caller duy nhất `render_commit.py:334-356` |
| Reading order | rtl_ttb (chỉ profile; render sort theo y,x + verified/container) | ltr_ttb | `manga.py:107`; `page_renderer.py:126-140` |

## Nguồn tọa độ nào thắng (theo thứ tự thực thi)
| # | Nguồn | Thắng khi | Thua/bypass khi | file:line |
|---|---|---|---|---|
| 1 | User region (manual/moved) | `user_position`: xóa bubble_mask/container/letter/obb, region thắng tuyệt đối | agent_bubble_contained giữ mask | `render/placement.py:11-21`; `page_renderer.py:572-580` |
| 2 | Detector anchor (letters_mask pixel bounds → ink diff raw/clean → box nếu source_model) | có `source_boxes` (có clean) + detector_position: bắt buộc anchor, region phải cover ≥72% anchor, không thì skip `placement_unverified`; 2 obj chung source box → cả hai bị loại `placement_ambiguous` | không clean → `source_boxes=None` → toàn bộ placement guard tắt, region trần thắng | `placement.py:44-116`; `page_renderer.py:188-215`; `render_commit.py:329-333` |
| 3 | Bubble outline/mask (derive flood-fill từ Kiuyha box+letters; trim waist; downgrade UI rect) | verified_balloon (balloon plan) hoặc coverage anchor ≥0.72 (0.45 nếu verified/chamber) + mask clean + trong core → `authorized`=mask bbox, `lock_frame=True`, verified=True | mask stale/không overlap → rect=coords; coverage thấp → verified_outline trace lại clean→raw (≥0.50, chứa outline cũ ≥88%); fail → coords/ink_window | `detector/bubble_mask.py:308-336`; `kiuyha_detector.py:229-271`; `_page_renderer_helpers.py:303-350`; `balloon_layout.py:54-85`; `page_renderer.py:581-646` |
| 4 | Balloon plan (pre-translation) | outline chứa anchor ≥0.50, 1 box/plan (multi-box bị partition theo anchor, không merge), container=box nếu fill≥0.91 else bubble, letter_bounds=union letters kẹp trong outline, region=union Kiuyha boxes, verified=True | plan stale (source geometry đổi) → bỏ, object thường; `_allow_multi_box_balloon_merge` default True ở page_processing nhưng param không dùng trong plan | `balloon_layout.py:496-630` (param chết :503); `text_objects.py:304-382`; `page_processing.py:404,1046` |
| 5 | Chamber/lobe (double bubble) | mask ≥2 chambers: plan lettering gán chamber riêng từng obj; compose split theo đoạn/tỉ lệ diện tích, short <8 từ vào 1 lobe theo anchor | chamber share <0.25 hoặc tâm cách <80px → compose chambers trả None → union path; owning cần ≥0.64 & hơn lobe2 ≥0.15 | `balloon_layout.py:311-406,460-493`; `_helpers.py:575-658`; `composition.py:379-546` |
| 6 | Kiuyha frame centre (anchor_center) | compose_layout (auto/manual + center/middle + trong core): anchor = tâm region; letter box chỉ thắng nếu locked & tâm lệch ≤3-9px. **Đây là nguồn thắng cuối cho vị trí block** | seam_owner / align khác / ngoài core → không anchor, mask interior compose | `_helpers.py:65-76`; `page_renderer.py:449-450,649-656` |
| 7 | Letter_bounds | sizing: cap đo trong letter box, wrap cột chữ cho non-bubble (kẹp ≥0.8 frame), growth scale theo letter block (bubble không shrink <1.0, non-bubble ≥0.75, trần 1.35) | bubble/spiky: không wrap theo cột; letter chỉ là anchor phụ | `page_renderer.py:380-445,503-510`; `text_renderer.py:1883-1944` |
| 8 | Mask bbox (frame sizing) | bubble/spiky + use_mask + mask rộng hơn quanh anchor & cao ≥0.75 → inner_frame=mask bbox; else inner_frame=region inset 10% (spiky 15%, trần 10/14px) | **hình dạng mask bị bỏ**: anchored compose `mask=None, ellipse=False` → fit chữ nhật quanh anchor, góc ellipse/spiky tràn được | `text_renderer.py:1850-1882,1945-1952`; `composition.py:215-377` |
| 9 | Box/screen frame đo từ ảnh | container box: `_box_frame` tìm rule lines, mở rộng ±64px ngoài region; screen: inset/đo frame | lock_frame (có anchor) → box frame bị clamp trong region, screen frame tắt, derived mask tắt (`image=None`) | `text_fitting.py:331-501`; `text_renderer.py:1743-1805,1064,1738` |
| 10 | Region trần | không mask/anchor/compose: fit_attempts tight(letter+15%)→half→coords (+tall cho bubble), rank spills>below_share>corrected>score>lines>size | có authorized/outline/anchored/moved → 1 attempt duy nhất = coords | `_helpers.py:106-119,700-729`; `page_renderer.py:672` |

## Chỗ manga dùng logic webtoon và ngược lại
- **Chung 100%**: anchor_center/Kiuyha-frame compose, chamber split, collision shift/stack/force, vertical-rotated fallback, size bands, source_cap, stroke/contrast, dedup. Không một `if format` nào trong `app/render/*` (chỉ 2 flag).
- Manga region = cột chữ hẹp (tighten pad3) nhưng anchor logic viết cho Kiuyha frame webtoon: comment tại `text_renderer.py:1859-1866` tự nhận framing trên cột làm chữ kiến; vá bằng mask-widen chỉ khi use_mask — mask fail là quay lại cột hẹp + floor.
- Webtoon nhận `compact_word_floor=False` nên floor = 12×scale (W/800); manga floor retry xuống **12px tuyệt đối** (`text_renderer.py:2000-2003`, `text_fitting.py:783-789,811-817`) — trang manga 2800w scale 3.5, floor thường 42 → compact cho phép chữ 12px trên trang 2800 = kiến hợp lệ, không review riêng.
- `patterned_bg_halo` manga-only nhưng tắt khi verified/closed bubble (`text_renderer.py:1016-1041`) — tức chỉ tác dụng free/box không mask; webtoon screentone/pattern không có.
- Narration/box manga dùng `_box_frame` đo rule (viết cho system box webtoon) mở ±64px; narration webtoon dùng wrap cột letter_bounds (vá murim) — cùng code, khác dữ liệu.
- Vertical: bubble/spiky không bao giờ rotate (vá manga 2026-12-28, `page_renderer.py:795-841`, `text_renderer.py:1188-1195`); free/box/screen tall ≥1.6 aspect vẫn rotate -90 nếu horizontal không fit readable — manga narration cột dọc container=box/free vẫn bị xoay chữ VI.
- Seam logic webtoon rò vào manga nếu misroute format hoặc manifest cũ có stitch_core mà profile manga: render_commit gate global theo profile (manga tắt) nhưng core_y1/y2 vẫn đọc stitch_core (`render_commit.py:318-327`) và `seam_owner` vẫn tắt compose/cap (`page_renderer.py:375,449`) → manga page bị core-clip như slice.
- Ngược lại manhwa chọn manga: mất seam/global (bubble cắt slice không owner), detector manga hard-error nếu thiếu model, box tighten cột chữ phá frame webtoon.

## Rule pixel chồng chéo / bypass theo container/format
| Rule | Điều kiện | Hệ quả pixel | file:line |
|---|---|---|---|
| Anchored containment bypass | anchor_center≠None (mặc định auto center/middle) | `inside=ones`: glyph tràn frame/mask/reserved/safe_surface đều paint; authorized check ở page_renderer cũng skip khi anchor_center, chỉ gắn `mask_overflow` review sau khi paint | `text_renderer.py:1423,1569-1605`; `page_renderer.py:920-925,990-995,1110-1114` |
| Chamber stats bug | mask ≥2 chambers trong anchored compose | options frame_anchored=False nhưng stats vẫn True (biến không cập nhật) → chamber compose cũng bypass containment như trên | `text_renderer.py:1815,1955-1960,2004-2008` |
| Anchored height spill | block ở floor cao hơn fit_h nhưng ≤ page_h | compose trả floor rows tràn frame (chỉ tràn ngang mới None) → chữ đè art/bubble khác, collision mới xử sau | `composition.py:320-377` |
| Collision clear | ink mask ∩ placed_mask = 0 và (authorized hoặc bbox overlap < max(64,5%)) | paint; protected/preserve tính là placed từ đầu | `page_renderer.py:121-125,935-995` |
| Recompose/shift/stack | layout_score + overlap → fit quanh ink (reserved+4px); else shift dy ≤64 trong frame; else stack 4 phía trong frame | rerender bỏ source_letter_box/letters, clip mask theo sub-box; phải ink-inside authorized nếu có outline | `_helpers.py:367-462`; `page_renderer.py:1005-1115` |
| **Force paint** | không paint được + có rendered + không dedup | paint candidate rank-1 **bất kể collision**, guard vẫn `skipped_collision`+review → chữ chồng chữ trên ảnh final | `page_renderer.py:1116-1145` |
| Floor fallback paint | không attempt nào fit readable | paint ở floor, padding 2, **không check placed_mask/authorized** | `page_renderer.py:843-895` |
| Dedup | cùng text + region overlap (y dung sai +24) hoặc fragment ⊂ region lớn ≥90% & words ⊂ | obj nhỏ bị consumed, không paint | `page_renderer.py:216-272,940-965` |
| Order | verified → bubble/spiky/box/screen → còn lại; trong nhóm y,x; retry priority nếu skipped_collision (≤40 obj, component ≤8, budget thời gian) | obj sau chịu shift/stack/force; retry chỉ nhận nếu rendered_count tăng & passed không mất | `page_renderer.py:126-140,1165-1245` |
| Clip cuối | không anchored: glyph ngoài frame/mask verified/safe/reserved → raise MinimumReadable; glow tràn → bỏ glow; stroke tính trong footprint | anchored: không clip gì ngoài page bounds (shift reserved ≤64px nếu được) | `text_renderer.py:1423-1495,1555-1620` |
| Font/size | floor 12×scale, max min(200,48×scale), body 34×scale, source_match=cap×1.13, ceiling source_match hoặc probe×0.6 floor share; size band dialogue verified bubble | manga 2800w: floor 42/max 168; webtoon 800w: floor 12/max 48 — cùng công thức, scale theo width nên spread manga 2 trang bị phạt/nâng khác page đơn | `parameters.py:285-295`; `text_fitting.py:31-40`; `text_renderer.py:1705-1742,2030-2100`; `render/size_bands.py:14-18` |
| Stroke | auto 2, low-contrast nâng, framed flat-bg contrast đủ → 0, free art stroke 3-5, zero-font scale theo size | stroke nằm trong ink footprint/collision, halo manga 3-4px | `text_renderer.py:978-1060,1497-1555` |
| Seam shift | global canvas shift region/letter/bubble_mask theo dy | **obb không shift** → rotated seam obj anchor sai dy; letters_mask dựa region nên ok | `global_seam.py:183-197` |

## Xếp hạng cơ chế nghi lỗi nặng + đề xuất xóa/tách (chưa sửa)
1. **Anchored bypass + force-paint + floor-paint** (`text_renderer.py:1569`, `page_renderer.py:856,1116`): ba đường paint không containment/collision — nghi phạm số 1 cho chữ tràn bubble/đè nhau mà verdict vẫn có. Đề xuất: anchored vẫn clip theo mask/authorized khi có outline; force/floor paint phải qua placed_mask hoặc không paint + review. Xóa stats frame_anchored sai ở chamber path.
2. **Region semantics trộn**: manga cột chữ vs webtoon frame cùng anchor_center/inner_frame. Tách `frame_source` theo format vào profile (manga: mask-first bắt buộc cho bubble, fail → review thay vì cột hẹp; webtoon: Kiuyha frame). Thêm render flag thật vào PipelineProfile thay vì suy từ container.
3. **Merge chết 3 tầng**: profile multi_merge=False cả hai + `adjacent` không bao giờ điền (`_helpers.py:617,660-693` groups luôn rỗng) + param plan_balloon không dùng (`balloon_layout.py:503`). Double-bubble 2 box không bao giờ join ở render; chỉ partition/chamber cứu. Xóa dead merge hoặc nối adjacent thật; bỏ param chết + default True ở `page_processing.py:404`.
4. **Container là LLM/plan suy, không có format**: container chỉ từ balloon plan (bubble/box) hoặc prompt LLM (`translation/prompts.py:14,177`), render tin tuyệt đối để chọn rotate/box-frame/wrap. Sai container = sai pipeline. Đề xuất: container phải kèm evidence (mask/rectangular) mới được dùng cho geometry, còn lại free.
5. **compact_word_floor 12px tuyệt đối** trên trang scale 3.5: đổi thành 12×scale×hệ số <1 hoặc gắn review. Halo tắt đúng chỗ verified nên gần như không cứu manga dialogue.
6. **Default manhwa im lặng**: auto không phải default; misroute kéo theo slice/seam/detector sai toàn chương. Đề xuất default auto hoặc cảnh báo khi heuristic nói manga mà format=manhwa.
7. **Seam obb không shift** (`global_seam.py:187-197`) + core-clip rò sang manga có stitch_core cũ.
8. **attempts đơn khi anchored/authorized**: mất tight/half/tall alternatives, rank không còn gì để chọn; collision chỉ còn shift/stack/force. Cân nhắc attempt thứ 2 mask-frame khi anchored fail containment.

## Obstacles
- Worktree bẩn + cờ execution-risk: không chạy git/code/test trong repo; trace tĩnh qua GitHub connector tại SHA trên, line numbers theo blob đó. Không verify bằng render thật.
- Container ghi từ LLM/agent ngoài các file đã trace chỉ xác nhận qua prompt enum + plan; đường editor/agent ghi container chưa trace hết.
