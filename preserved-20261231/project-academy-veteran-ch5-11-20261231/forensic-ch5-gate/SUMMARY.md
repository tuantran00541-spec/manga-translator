# Forensic compare — chapter `5d5ae09b`

- Slices processed: **87** / manifest pages 87
- Boxes: **200**  mask_source: {'text_segmenter': 162, 'closed_flat_island': 9, 'kiuyha_fast': 26, 'border_protected_display': 3}
- Sheets: `sheets/page_*.jpg` (raw|detect|clean|render), native crops: 16 in `crops/`
- Missing artifacts: {'box_without_bubble_outline_rect_only': 64, 'box_without_ctd_letters_mask': 26}

## Flag counts (per box)

- `bubble_rect_only`: 64
- `empty_translation_with_source`: 36
- `no_ctd_letters_mask`: 26
- `letter_bounds==box_no_ink_evidence`: 26
- `letters_outside_letter_bounds>=5%`: 14
- `letters_outside_bubble>=5%`: 12
- `anchor_delta>=60px`: 10
- `retained_ink>=0.20`: 5

## Worst retained-ink boxes (letters px still identical raw->clean)

| page#box | mask_source | ink_px | retained_ratio | mean_diff_box | source_read | translation |
|---|---|---|---|---|---|---|
| p059#0 | text_segmenter | 1499 | 0.7472 | 0.12 | 스윽 | Sột |
| p059#3 | text_segmenter | 85 | 0.4235 | 0.11 |  |  |
| p048#3 | text_segmenter | 10305 | 0.423 | 3.84 | 삐 | Bíp |
| p024#0 | text_segmenter | 84382 | 0.2831 | 19.74 | NORTHERN EUROPEAN RUINS RECORDS ROOM | PHÒNG HỒ SƠ DI TÍCH BẮC ÂU |
| p032#0 | closed_flat_island | 19746 | 0.2164 | 23.36 | I'D BETTER BE CAREFUL FOR NOW. | Trước mắt mình phải cẩn thận. |
| p029#1 | text_segmenter | 6388 | 0.1101 | 25.26 | 슥 | Sột |
| p082#1 | text_segmenter | 3010 | 0.096 | 6.96 | AH. | À. |
| p026#2 | text_segmenter | 4884 | 0.094 | 25.12 | 끼익 | Két |
| p006#2 | text_segmenter | 16266 | 0.089 | 15.19 | 씨익 | Nhếch mép |
| p000#0 | text_segmenter | 20950 | 0.0855 | 41.35 | 아칼데미 고인물이
되나 합니다 | Thành cao thủ học viện |
| p043#0 | text_segmenter | 3987 | 0.075 | 10.7 | OKAY! | Được! |
| p086#8 | text_segmenter | 19694 | 0.0749 | 30.54 | ASURASCANS.COM |  |
| p042#1 | closed_flat_island | 11324 | 0.0631 | 19.59 | Haha... THANK YOU. | Haha... Cảm ơn cô. |
| p060#2 | text_segmenter | 2798 | 0.06 | 19.23 | 럭 | Rụp |
| p071#0 | text_segmenter | 13068 | 0.0578 | 8.63 | 스륵 | Sột |

## Slice table

| page | size | boxes | clean_outside_boxes_px | render_outside_regions_px | flags |
|---|---|---|---|---|---|
| 0 | 1532x1024 | 9 | 0 | 0 | bubble_rect_onlyx6, empty_translation_with_sourcex6, letters_outside_letter_bounds>=5%x1, letters_outside_bubble>=5%x1 |
| 1 | 900x3382 | 1 | 0 | 0 |  |
| 2 | 900x2400 | 1 | 0 | 0 | anchor_delta>=60pxx1 |
| 3 | 900x3058 | 3 | 0 | 0 | bubble_rect_onlyx1 |
| 4 | 900x2760 | 3 | 469 | 0 |  |
| 5 | 900x2083 | 1 | 0 | 0 |  |
| 6 | 900x2398 | 3 | 0 | 0 | letters_outside_bubble>=5%x1 |
| 7 | 900x2730 | 2 | 0 | 0 |  |
| 8 | 900x2400 | 5 | 0 | 0 | anchor_delta>=60pxx2, letters_outside_letter_bounds>=5%x1, bubble_rect_onlyx2 |
| 9 | 900x2469 | 2 | 0 | 0 |  |
| 10 | 900x3087 | 3 | 5 | 0 | bubble_rect_onlyx1, letters_outside_letter_bounds>=5%x1 |
| 11 | 900x2400 | 1 | 0 | 0 |  |
| 12 | 900x3218 | 1 | 0 | 0 |  |
| 13 | 900x2042 | 2 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 14 | 900x4057 | 2 | 0 | 0 | bubble_rect_onlyx1 |
| 15 | 900x3354 | 2 | 0 | 0 |  |
| 16 | 900x3148 | 4 | 0 | 0 | letters_outside_letter_bounds>=5%x1, anchor_delta>=60pxx1 |
| 17 | 900x2115 | 1 | 0 | 0 |  |
| 18 | 900x5259 | 5 | 0 | 0 | anchor_delta>=60pxx2, bubble_rect_onlyx2, no_ctd_letters_maskx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 19 | 900x2400 | 2 | 0 | 0 |  |
| 20 | 900x4380 | 3 | 0 | 0 | empty_translation_with_sourcex1 |
| 21 | 900x2687 | 2 | 0 | 0 |  |
| 22 | 900x2760 | 2 | 0 | 0 |  |
| 23 | 900x2408 | 2 | 0 | 0 |  |
| 24 | 900x2400 | 2 | 0 | 0 | retained_ink>=0.20x1 |
| 25 | 900x2400 | 1 | 0 | 0 |  |
| 26 | 900x2619 | 3 | 6 | 0 | bubble_rect_onlyx1 |
| 27 | 900x1028 | 1 | 0 | 0 |  |
| 28 | 900x4083 | 3 | 0 | 0 |  |
| 29 | 900x2400 | 2 | 0 | 0 | bubble_rect_onlyx1 |
| 30 | 900x2757 | 3 | 0 | 0 |  |
| 31 | 900x2400 | 2 | 0 | 0 |  |
| 32 | 900x2215 | 2 | 0 | 0 | retained_ink>=0.20x1, letters_outside_bubble>=5%x1 |
| 33 | 900x2400 | 3 | 0 | 0 |  |
| 34 | 900x2400 | 1 | 0 | 0 |  |
| 35 | 900x2040 | 2 | 0 | 0 | no_ctd_letters_maskx2, bubble_rect_onlyx2, empty_translation_with_sourcex2, letter_bounds==box_no_ink_evidencex2 |
| 36 | 900x2558 | 2 | 0 | 0 |  |
| 37 | 900x2040 | 1 | 0 | 0 |  |
| 38 | 900x2728 | 2 | 0 | 0 | anchor_delta>=60pxx1 |
| 39 | 900x2950 | 2 | 0 | 0 | letters_outside_bubble>=5%x1 |
| 40 | 900x2672 | 2 | 0 | 0 |  |
| 41 | 900x2694 | 3 | 0 | 0 | letters_outside_letter_bounds>=5%x1 |
| 42 | 900x3860 | 3 | 0 | 0 | letters_outside_bubble>=5%x1 |
| 43 | 900x2252 | 3 | 0 | 39 | letters_outside_bubble>=5%x1 |
| 44 | 900x2400 | 2 | 0 | 0 |  |
| 45 | 900x1453 | 2 | 0 | 0 | bubble_rect_onlyx2 |
| 46 | 900x3208 | 1 | 0 | 0 | bubble_rect_onlyx1 |
| 47 | 900x4194 | 2 | 0 | 0 |  |
| 48 | 900x2400 | 4 | 20 | 0 | letters_outside_bubble>=5%x1, bubble_rect_onlyx1, retained_ink>=0.20x1 |
| 49 | 900x3800 | 0 | 0 | 0 |  |
| 50 | 900x3793 | 2 | 0 | 0 |  |
| 51 | 900x4096 | 3 | 0 | 0 | letters_outside_letter_bounds>=5%x1, anchor_delta>=60pxx1, letters_outside_bubble>=5%x1 |
| 52 | 900x1878 | 2 | 0 | 0 |  |
| 53 | 900x2760 | 2 | 0 | 0 | bubble_rect_onlyx1 |
| 54 | 900x2735 | 1 | 0 | 0 |  |
| 55 | 900x3292 | 2 | 0 | 0 |  |
| 56 | 900x2161 | 1 | 0 | 0 |  |
| 57 | 900x2400 | 2 | 0 | 0 | anchor_delta>=60pxx1, no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 58 | 900x3318 | 2 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 59 | 900x4524 | 4 | 0 | 0 | bubble_rect_onlyx4, retained_ink>=0.20x2, letters_outside_letter_bounds>=5%x2, no_ctd_letters_maskx1, letter_bounds==box_no_ink_evidencex1 |
| 60 | 900x3178 | 3 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx3, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 61 | 900x2187 | 3 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 62 | 900x1888 | 1 | 0 | 0 | anchor_delta>=60pxx1 |
| 63 | 900x2822 | 1 | 0 | 0 | letters_outside_bubble>=5%x1 |
| 64 | 900x5031 | 3 | 413 | 490 | no_ctd_letters_maskx3, bubble_rect_onlyx2, empty_translation_with_sourcex2, letter_bounds==box_no_ink_evidencex3 |
| 65 | 900x3438 | 0 | 0 | 0 |  |
| 66 | 900x3528 | 1 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 67 | 900x2760 | 1 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 68 | 900x972 | 0 | 0 | 0 |  |
| 69 | 900x3178 | 1 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 70 | 900x2055 | 1 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 71 | 900x3277 | 1 | 13 | 0 | letters_outside_letter_bounds>=5%x1, letters_outside_bubble>=5%x1 |
| 72 | 900x4694 | 3 | 14 | 0 | bubble_rect_onlyx2, letters_outside_letter_bounds>=5%x1 |
| 73 | 900x1769 | 2 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 74 | 900x5266 | 4 | 0 | 0 | bubble_rect_onlyx4, no_ctd_letters_maskx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 75 | 900x2400 | 1 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 76 | 900x2760 | 4 | 0 | 0 | no_ctd_letters_maskx2, bubble_rect_onlyx2, empty_translation_with_sourcex2, letter_bounds==box_no_ink_evidencex2 |
| 77 | 900x2760 | 2 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 78 | 900x4096 | 3 | 54 | 0 | letters_outside_letter_bounds>=5%x1, letters_outside_bubble>=5%x1, bubble_rect_onlyx1 |
| 79 | 900x2676 | 2 | 0 | 0 |  |
| 80 | 900x3790 | 4 | 2 | 0 | letters_outside_bubble>=5%x1, no_ctd_letters_maskx1, bubble_rect_onlyx2, letter_bounds==box_no_ink_evidencex1 |
| 81 | 900x2741 | 3 | 0 | 0 | no_ctd_letters_maskx1, bubble_rect_onlyx1, empty_translation_with_sourcex1, letter_bounds==box_no_ink_evidencex1 |
| 82 | 900x2107 | 2 | 0 | 0 |  |
| 83 | 900x3142 | 2 | 58 | 58 | no_ctd_letters_maskx1, letter_bounds==box_no_ink_evidencex1 |
| 84 | 900x5911 | 3 | 0 | 0 |  |
| 85 | 900x2712 | 1 | 0 | 0 |  |
| 86 | 900x3887 | 11 | 0 | 0 | bubble_rect_onlyx10, letters_outside_letter_bounds>=5%x3, empty_translation_with_sourcex8, no_ctd_letters_maskx1, letter_bounds==box_no_ink_evidencex1 |
