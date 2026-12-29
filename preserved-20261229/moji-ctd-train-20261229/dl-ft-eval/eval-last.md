## Moji finetune eval (candidate vs orig, same rig)

- thresholds from val234 sweep (pre-registered): {'candidate': 0.45, 'orig': 0.4}; val AP50~ cand 0.6526 vs orig 0.1501; AP50:95~ cand 0.4085 vs orig 0.0647
- audit371 sliced cand: matched 120 covered 220 precision 0.3582 sfx [32, 62]/89 dialogue [56, 100]/130 single/small 0/13 area_med 1.214 unseen_fp 215 3935.2ms/page
- audit371 sliced orig: matched 88 covered 261 precision 0.1905 sfx [38, 63]/89 dialogue [5, 124]/130 single/small 1/13 area_med 1.023 unseen_fp 374 3735.9ms/page
- audit371 whole cand matched 9 precision 0.1552; orig matched 16 precision 0.1333
- Wudang gate cand sliced 6/6 (covered 6/6) whole 5/6; orig sliced 4/6 whole 2/6
- bars: {'wudang_sliced_ge_4of6': True, 'wudang_whole_ge_4of6': True, 'single_small_gt_0': False, 'precision_gt_0.174': True, 'matched_ge_orig_sliced': True, 'area_median_near_1_0.7_1.4': True, 'all': False}
