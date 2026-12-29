# DS1214 compact trace — verify/refute, read-only

Do NOT read rows-*.json (huge). Read only: outlier-table.md, REPORT.md, INPUT-AUDIT.md, contact-after4-p9fix.jpg, and code files named below. Max 12 tool calls. Answer in <2500 words.

Facts after4 gate 693 slices/2551 objects:
- outside bubble >5%: 62 (manga38 webtoon24), 160,956px; region_no_frame 43 objects but 95% outside px; guard clear 60/62.
- worst genius4 p36 verified bubble but frame=region_no_frame size112 outside50375/73.4%, region[79,159,897,1416] letter[160,786,830,1262] bubble[83,786,830,1520] ink[101,591,875,982].
- mask_overflow 85, median outside 3px, 20 >50px.
- ghost>200 46, retained>0.5 only 8.
- webtoon cap_ratio<.75 cap>=30: 36 vs baseline14; ant67 vs50. Manga ant artifact scale.
- offset letter |y|>50 webtoon139, offset_region median0.5.

Hypotheses to verify/refute with exact file:line:
H1 _placement_outline/bubble_mask_is_clean rejects spiky/verified outline -> page_renderer sets mask None/lock_frame/authorized=region -> auto_fit region_no_frame fits region rectangle, no containment, guard clear.
H2 _frame_anchor_center returns region centre unless letter centre within 9px, causing offset/spill when detector region tall.
H3 _compose_anchored floor spill silent (placed=None), centre search only 7, binary search nonmonotonic -> mask tail + ant shrink.
H4 chamber/general compose bypass raster containment because stats frame_anchored true; erosion gap ant.
H5 ghost mostly mask/art artifact, 8 real clean.

Code: code-a6d957890/app/render/{_page_renderer_helpers.py,placement.py,page_renderer.py,text_renderer.py,composition.py,text_fitting.py}
Tasks: trace each group layer input/detect/container/mask/clean/render/measure; say where a6d957890 fix missed; smallest root fix/deletion + failing test + gate metrics. Cite file:line every mechanism. If image read fails, say so and rely pixel table.
