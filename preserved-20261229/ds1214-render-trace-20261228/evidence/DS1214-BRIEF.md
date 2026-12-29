# DS1214 trace brief — render fix a6d957890 không ổn

User verdict: contact-after3 vẫn tràn/ghost/chữ nhỏ rõ. Không tin mô tả ảnh nếu không đối chiếu pixel/code.

Evidence in this directory:
- contact-after3-p9fix.jpg, contact-baseline-ed3d3a619.jpg, p9-panel-before-after.jpg
- REPORT.md, INPUT-AUDIT.md, outlier-table.md
- summary/rows baseline, after3, after4 (693 slices, 2551 translated objects)
- commit-a6d957890.patch
- code-a6d957890/app/render/{composition,text_renderer,page_renderer}.py exact commit files

Verified gate after4:
- manga outside bubble >5%: 38; webtoon 24. mask_overflow manga 68, webtoon 17.
- outside>5 frame_source: manga region_no_frame 20, mask 17; webtoon region_no_frame 23, mask 1.
- Worst genius4 p36: container=bubble verified=True but frame=region_no_frame, size 97→112, outside 37426→50375 (73.37%), cap_ratio 1.425, region [79,159,897,1416], letter [160,786,830,1262], bubble [83,786,830,1520], ink [101,591,875,982].
- Many worst rows unchanged baseline→after4 and frame=region_no_frame.
- Ghost maxcomp still >100 in manga 18, webtoon 21; many container None / mask embracing art.
- Ant webtoon 50→67, cap_ratio<0.75 (source_cap>=30) 14→36.

Task, read-only, do not edit:
1. Read images if tool supports, but every visual claim must cite outlier-table/rows or code. Say explicitly if image read fails.
2. Trace each living outlier group to true layer: input/detect/container/mask/clean/render/measure. Cite exact file:line in code-a6d957890 and mechanism.
3. Explain why a6d957890 missed region_no_frame and why some sizes increased / outside worsened.
4. Distinguish metric artifact vs eye-visible defect, especially ghost, ant manga, outside when bubble_bbox/mask is wrong, seam copies.
5. Propose smallest root fix / mechanism deletion, with failing tests first and gate metrics that must not regress. No downstream patch compensating broken input unless justified.
6. Rank fixes by impact/risk. Include OPEN/uncertain.

Output structured markdown. No generic advice.
