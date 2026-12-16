# Harness round 4 — crop-ROI hunt + re-mask paired arms

## ch124 — DONE
- boxes 128 flagged 12 esc 0.0938 precGT 0.5833 recGT 0.1207
- wall overhead hunt 80.21% hunt+A2 95.14%
- helped 7 hurt 5 A2-A0 boot {'n': 12, 'mean': -6.099, 'median': -2.84, 'ci_lo': -12.557, 'ci_hi': -0.407} A2-A1 boot {'n': 12, 'mean': -3.113, 'median': -0.815, 'ci_lo': -7.549, 'ci_hi': 0.98}
- gate: esc=True wall=False a2>a0=True a2>a1=False hurt<=helped=True fringe=True precision_eye=PENDING_AUDIT
- A0: ghost 38.86 fringe 58.8 resid 0.441 residue_px 1857965.8
- A1: ghost 38.83 fringe 58.84 resid 0.441 residue_px 1856576.2
- A2: ghost 39.0 fringe 58.65 resid 0.441 residue_px 1864713.4
- A3: ghost 39.44 fringe 60.03 resid 0.443 residue_px 1886006.5
- MANHWA_PROFILE paired: {'n': 128, 'mean_d_ghost_lama_minus_hayai': 1.578, 'mean_d_fringe_lama_minus_hayai': 9.659, 'lama_better_boxes': 26, 'hayai_better_boxes': 74} wall {'hayai': 140.0, 'lama': 486.7, 'lama_over_hayai': 3.477}
```json
{
 "experiment": "round4 crop-ROI hunt + remask paired arms A0-A3",
 "chapter": "ch124",
 "status": "DONE",
 "models": {
  "kiuyha": "kiuyha_ch124.onnx (native)",
  "ctd": "ctd_ch124.onnx (native)",
  "villainous_layout": ""
 },
 "counts": {
  "slices": 46,
  "boxes": 128,
  "flagged": 12,
  "gt_ghost_boxes": 58,
  "gt_eval_boxes": 62,
  "missed_gt": 51,
  "helped": 7,
  "hurt": 5
 },
 "mine_counts": {
  "flagged_true": 0,
  "flagged_false": 0,
  "remask_helped": 7,
  "remask_hurt": 5,
  "missed_gt": 51,
  "flip": 0
 },
 "mine_schema": "round3 hard_cases {candidates, missed_gt_ghost} + case_type/gt_overlap/arm outcomes/mask_growth/bubble_edge_filtered; eye_audit.csv round3 cols + additions",
 "hunt_definitions_gt": {
  "ctd_raw_outside": {
   "candidates": 99,
   "A": 50,
   "precision": 0.5051,
   "recall": 0.8621,
   "escalation_rate": 0.7734
  },
  "ctd_filt_outside": {
   "candidates": 96,
   "A": 49,
   "precision": 0.5104,
   "recall": 0.8448,
   "escalation_rate": 0.75
  },
  "hunt_raw_kiuyha_and_raw": {
   "candidates": 12,
   "A": 7,
   "precision": 0.5833,
   "recall": 0.1207,
   "escalation_rate": 0.0938
  },
  "hunt_filt_PRIMARY": {
   "candidates": 12,
   "A": 7,
   "precision": 0.5833,
   "recall": 0.1207,
   "escalation_rate": 0.0938
  }
 },
 "hunt_definitions_gt_eval": {
  "ctd_raw_outside": {
   "candidates": 99,
   "A": 54,
   "precision": 0.5455,
   "recall": 0.871,
   "escalation_rate": 0.7734
  },
  "ctd_filt_outside": {
   "candidates": 96,
   "A": 53,
   "precision": 0.5521,
   "recall": 0.8548,
   "escalation_rate": 0.75
  },
  "hunt_filt_PRIMARY": {
   "candidates": 12,
   "A": 11,
   "precision": 0.9167,
   "recall": 0.1774,
   "escalation_rate": 0.0938
  }
 },
 "edge_filter_effect": {
  "raw_textlike_outside_comps": 438,
  "edge_rejected_comps": 6,
  "round3_reference": {
   "ctd_only_eye_precision": 0.11,
   "advisor_eye_precision": 0.91
  }
 },
 "precision_gt": 0.5833,
 "recall_gt": 0.1207,
 "escalation_rate": 0.0938,
 "arms_slice_eval": {
  "A0": {
   "slices": 46,
   "ghost_pct_inkw": 38.86,
   "fringe_pct_inkw": 58.8,
   "resid_mean_inkw": 0.441,
   "residue_px_total": 1857965.8
  },
  "A1": {
   "slices": 46,
   "ghost_pct_inkw": 38.83,
   "fringe_pct_inkw": 58.84,
   "resid_mean_inkw": 0.441,
   "residue_px_total": 1856576.2
  },
  "A2": {
   "slices": 46,
   "ghost_pct_inkw": 39.0,
   "fringe_pct_inkw": 58.65,
   "resid_mean_inkw": 0.441,
   "residue_px_total": 1864713.4
  },
  "A3": {
   "slices": 46,
   "ghost_pct_inkw": 39.44,
   "fringe_pct_inkw": 60.03,
   "resid_mean_inkw": 0.443,
   "residue_px_total": 1886006.5
  },
  "LAMA_FULL": {
   "slices": 46,
   "ghost_pct_inkw": 41.8,
   "fringe_pct_inkw": 65.47,
   "resid_mean_inkw": 0.453,
   "residue_px_total": 1994370.1
  }
 },
 "paired_flagged_boxes": {
  "A1": {
   "n": 12,
   "mean_d_ghost": -2.986,
   "helped": 1,
   "hurt": 1,
   "mean_d_fringe": -2.509,
   "mean_d_residpx": -19.3
  },
  "A2": {
   "n": 12,
   "mean_d_ghost": -6.099,
   "helped": 7,
   "hurt": 5,
   "mean_d_fringe": -10.158,
   "mean_d_residpx": 472.9
  },
  "A3": {
   "n": 12,
   "mean_d_ghost": 1.733,
   "helped": 3,
   "hurt": 8,
   "mean_d_fringe": 8.093,
   "mean_d_residpx": 1894.4
  }
 },
 "bootstrap": {
  "A2_minus_A0_ghost": {
   "n": 12,
   "mean": -6.099,
   "median": -2.84,
   "ci_lo": -12.557,
   "ci_hi": -0.407
  },
  "A2_minus_A1_ghost": {
   "n": 12,
   "mean": -3.113,
   "median": -0.815,
   "ci_lo": -7.549,
   "ci_hi": 0.98
  },
  "A1_minus_A0_ghost": {
   "n": 12,
   "mean": -2.986,
   "median": 0.0,
   "ci_lo": -9.158,
   "ci_hi": 0.214
  },
  "A3_minus_A0_ghost": {
   "n": 12,
   "mean": 1.733,
   "median": 4.29,
   "ci_lo": -5.669,
   "ci_hi": 7.917
  }
 },
 "mask_growth": {
  "mean_px": 2612.1,
  "max_px": 15568,
  "mean_ratio": 0.138,
  "swelling_gt3x": 0
 },
 "wall_sec": {
  "hayai": 140.0,
  "lama_ref": 486.7,
  "hunt": 112.3,
  "a1": 23.1,
  "a2": 20.9,
  "a3": 68.2
 },
 "wall_overhead_pct": {
  "hunt_only": 80.21,
  "hunt_plus_A2": 95.14
 },
 "gate": {
  "precision_eye_min": 0.7,
  "precision_eye": null,
  "precision_eye_status": "PENDING_EYE_AUDIT",
  "precision_gt_proxy": 0.5833,
  "precision_gt_pass": false,
  "escalation": 0.0938,
  "escalation_pass": true,
  "wall_overhead_pct": 95.14,
  "wall_pass": false,
  "a2_beats_a0": true,
  "a2_beats_a1": false,
  "helped": 7,
  "hurt": 5,
  "hurt_le_helped": true,
  "d_fringe_a2_a0_mean": -10.158,
  "fringe_pass": true
 },
 "manhwa_profile": {
  "hayai": {
   "slices": 46,
   "ghost_pct_inkw": 38.86,
   "fringe_pct_inkw": 58.8,
   "resid_mean_inkw": 0.441,
   "residue_px_total": 1857965.8
  },
  "lama_winner": {
   "slices": 46,
   "ghost_pct_inkw": 41.8,
   "fringe_pct_inkw": 65.47,
   "resid_mean_inkw": 0.453,
   "residue_px_total": 1994370.1
  },
  "note": "A0 slice agg uses comp_eval; LAMA_FULL uses legacy comp. Per-box paired deltas below use old mask for both.",
  "per_box_paired": {
   "n": 128,
   "mean_d_ghost_lama_minus_hayai": 1.578,
   "mean_d_fringe_lama_minus_hayai": 9.659,
   "lama_better_boxes": 26,
   "hayai_better_boxes": 74
  },
  "wall_sec": {
   "hayai": 140.0,
   "lama": 486.7,
   "lama_over_hayai": 3.477
  }
 },
 "eye_files": [
  "eye/flag_001_02_b001.jpg",
  "eye/flag_001_05_b002.jpg",
  "eye/flag_001_12_b001.jpg",
  "eye/flag_001_37_b001.jpg",
  "eye/flag_001_37_b002.jpg",
  "eye/flag_001_37_b005.jpg",
  "eye/flag_001_38_b000.jpg",
  "eye/flag_001_52_b001.jpg",
  "eye/flag_001_76_b001.jpg",
  "eye/flag_001_76_b002.jpg",
  "eye/flag_001_81_b006.jpg",
  "eye/flag_001_81_b007.jpg",
  "eye/flag_001_01_b004.jpg",
  "eye/flag_001_03_b002.jpg",
  "eye/flag_001_04_b001.jpg",
  "eye/flag_001_04_b002.jpg",
  "eye/flag_001_04_b003.jpg",
  "eye/flag_001_05_b001.jpg",
  "eye/flag_001_06_b001.jpg",
  "eye/flag_001_14_b000.jpg",
  "eye/flag_001_15_b000.jpg",
  "eye/flag_001_15_b002.jpg",
  "eye/flag_001_20_b002.jpg",
  "eye/flag_001_33_b000.jpg",
  "eye/flag_001_36_b001.jpg",
  "eye/flag_001_36_b002.jpg",
  "eye/flag_001_37_b000.jpg",
  "eye/flag_001_37_b003.jpg",
  "eye/flag_001_37_b004.jpg",
  "eye/flag_001_37_b006.jpg",
  "eye/flag_001_37_b007.jpg",
  "eye/flag_001_38_b001.jpg",
  "eye/flag_001_38_b002.jpg",
  "eye/flag_001_41_b000.jpg",
  "eye/flag_001_41_b001.jpg",
  "eye/flag_001_42_b000.jpg",
  "eye/flag_001_42_b001.jpg",
  "eye/flag_001_45_b000.jpg",
  "eye/flag_001_46_b001.jpg",
  "eye/flag_001_46_b003.jpg",
  "eye/flag_001_49_b000.jpg",
  "eye/flag_001_50_b001.jpg",
  "eye/flag_001_52_b000.jpg",
  "eye/flag_001_52_b002.jpg",
  "eye/flag_001_54_b000.jpg",
  "eye/flag_001_54_b002.jpg",
  "eye/flag_001_54_b003.jpg",
  "eye/flag_001_56_b001.jpg",
  "eye/flag_001_62_b000.jpg",
  "eye/flag_001_62_b002.jpg",
  "eye/flag_001_62_b003.jpg",
  "eye/flag_001_64_b000.jpg",
  "eye/flag_001_68_b002.jpg",
  "eye/flag_001_69_b000.jpg",
  "eye/flag_001_70_b001.jpg",
  "eye/flag_001_72_b000.jpg",
  "eye/flag_001_72_b001.jpg",
  "eye/flag_001_72_b002.jpg",
  "eye/flag_001_72_b003.jpg",
  "eye/flag_001_73_b000.jpg",
  "eye/flag_001_74_b000.jpg",
  "eye/flag_001_78_b002.jpg",
  "eye/flag_001_80_b001.jpg"
 ],
 "eye_coverage": {
  "flagged": 12,
  "eye_written": 63,
  "eye_cap": 400
 },
 "params": {
  "crop_pad": 32,
  "prob_thr": 0.35,
  "comp_thr": 0.5,
  "outside_frac_min": 0.5,
  "grown_tol_dilate": 2,
  "remask_dilate": 2,
  "edge_rules": {
   "R1": [
    6.0,
    0.45
   ],
   "R2": [
    0.55,
    3.5
   ],
   "R3": 0.22,
   "R4": 8.0
  },
  "gt_ghost_pct": 10.0,
  "bootstrap_n": 2000
 }
}
```
## villainous — SKIPPED_ASSET_MISSING
```json
{
 "experiment": "round4 remask-hunt",
 "chapter": "villainous",
 "status": "SKIPPED_ASSET_MISSING",
 "note": "harness-exp4-villainous.zip not present; re-dispatch villainous cell when the data release lands."
}
```
## wudang — DONE
- boxes 242 flagged 32 esc 0.1322 precGT 0.875 recGT 0.2353
- wall overhead hunt 270.12% hunt+A2 291.55%
- helped 27 hurt 5 A2-A0 boot {'n': 32, 'mean': -30.295, 'median': -29.715, 'ci_lo': -39.612, 'ci_hi': -21.546} A2-A1 boot {'n': 32, 'mean': -30.544, 'median': -29.17, 'ci_lo': -39.688, 'ci_hi': -21.981}
- gate: esc=False wall=False a2>a0=True a2>a1=True hurt<=helped=True fringe=True precision_eye=PENDING_AUDIT
- A0: ghost 24.52 fringe 53.29 resid 0.305 residue_px 1318186.6
- A1: ghost 24.53 fringe 53.31 resid 0.305 residue_px 1318446.3
- A2: ghost 22.65 fringe 49.95 resid 0.287 residue_px 1217818.4
- A3: ghost 24.56 fringe 53.99 resid 0.303 residue_px 1320143.0
```json
{
 "experiment": "round4 crop-ROI hunt + remask paired arms A0-A3",
 "chapter": "wudang",
 "status": "DONE",
 "models": {
  "kiuyha": "kiuyha_wudang.onnx (native)",
  "ctd": "ctd_wudang.onnx (native)",
  "villainous_layout": ""
 },
 "counts": {
  "slices": 102,
  "boxes": 242,
  "flagged": 32,
  "gt_ghost_boxes": 119,
  "gt_eval_boxes": 121,
  "missed_gt": 91,
  "helped": 27,
  "hurt": 5
 },
 "mine_counts": {
  "flagged_true": 0,
  "flagged_false": 0,
  "remask_helped": 27,
  "remask_hurt": 5,
  "missed_gt": 91,
  "flip": 0
 },
 "mine_schema": "round3 hard_cases {candidates, missed_gt_ghost} + case_type/gt_overlap/arm outcomes/mask_growth/bubble_edge_filtered; eye_audit.csv round3 cols + additions",
 "hunt_definitions_gt": {
  "ctd_raw_outside": {
   "candidates": 47,
   "A": 39,
   "precision": 0.8298,
   "recall": 0.3277,
   "escalation_rate": 0.1942
  },
  "ctd_filt_outside": {
   "candidates": 47,
   "A": 39,
   "precision": 0.8298,
   "recall": 0.3277,
   "escalation_rate": 0.1942
  },
  "hunt_raw_kiuyha_and_raw": {
   "candidates": 32,
   "A": 28,
   "precision": 0.875,
   "recall": 0.2353,
   "escalation_rate": 0.1322
  },
  "hunt_filt_PRIMARY": {
   "candidates": 32,
   "A": 28,
   "precision": 0.875,
   "recall": 0.2353,
   "escalation_rate": 0.1322
  }
 },
 "hunt_definitions_gt_eval": {
  "ctd_raw_outside": {
   "candidates": 47,
   "A": 41,
   "precision": 0.8723,
   "recall": 0.3388,
   "escalation_rate": 0.1942
  },
  "ctd_filt_outside": {
   "candidates": 47,
   "A": 41,
   "precision": 0.8723,
   "recall": 0.3388,
   "escalation_rate": 0.1942
  },
  "hunt_filt_PRIMARY": {
   "candidates": 32,
   "A": 30,
   "precision": 0.9375,
   "recall": 0.2479,
   "escalation_rate": 0.1322
  }
 },
 "edge_filter_effect": {
  "raw_textlike_outside_comps": 207,
  "edge_rejected_comps": 1,
  "round3_reference": {
   "ctd_only_eye_precision": 0.11,
   "advisor_eye_precision": 0.91
  }
 },
 "precision_gt": 0.875,
 "recall_gt": 0.2353,
 "escalation_rate": 0.1322,
 "arms_slice_eval": {
  "A0": {
   "slices": 102,
   "ghost_pct_inkw": 24.52,
   "fringe_pct_inkw": 53.29,
   "resid_mean_inkw": 0.305,
   "residue_px_total": 1318186.6
  },
  "A1": {
   "slices": 102,
   "ghost_pct_inkw": 24.53,
   "fringe_pct_inkw": 53.31,
   "resid_mean_inkw": 0.305,
   "residue_px_total": 1318446.3
  },
  "A2": {
   "slices": 102,
   "ghost_pct_inkw": 22.65,
   "fringe_pct_inkw": 49.95,
   "resid_mean_inkw": 0.287,
   "residue_px_total": 1217818.4
  },
  "A3": {
   "slices": 102,
   "ghost_pct_inkw": 24.56,
   "fringe_pct_inkw": 53.99,
   "resid_mean_inkw": 0.303,
   "residue_px_total": 1320143.0
  },
  "LAMA_FULL": {
   "slices": 102,
   "ghost_pct_inkw": 25.03,
   "fringe_pct_inkw": 60.19,
   "resid_mean_inkw": 0.294,
   "residue_px_total": 1318511.2
  }
 },
 "paired_flagged_boxes": {
  "A1": {
   "n": 32,
   "mean_d_ghost": 0.248,
   "helped": 1,
   "hurt": 2,
   "mean_d_fringe": 0.291,
   "mean_d_residpx": 8.2
  },
  "A2": {
   "n": 32,
   "mean_d_ghost": -30.295,
   "helped": 27,
   "hurt": 5,
   "mean_d_fringe": -31.501,
   "mean_d_residpx": -3155.7
  },
  "A3": {
   "n": 32,
   "mean_d_ghost": 3.08,
   "helped": 9,
   "hurt": 15,
   "mean_d_fringe": 6.332,
   "mean_d_residpx": 61.6
  }
 },
 "bootstrap": {
  "A2_minus_A0_ghost": {
   "n": 32,
   "mean": -30.295,
   "median": -29.715,
   "ci_lo": -39.612,
   "ci_hi": -21.546
  },
  "A2_minus_A1_ghost": {
   "n": 32,
   "mean": -30.544,
   "median": -29.17,
   "ci_lo": -39.688,
   "ci_hi": -21.981
  },
  "A1_minus_A0_ghost": {
   "n": 32,
   "mean": 0.248,
   "median": 0.0,
   "ci_lo": -0.08,
   "ci_hi": 0.811
  },
  "A3_minus_A0_ghost": {
   "n": 32,
   "mean": 3.08,
   "median": 0.23,
   "ci_lo": -0.347,
   "ci_hi": 7.13
  }
 },
 "mask_growth": {
  "mean_px": 6192.5,
  "max_px": 28251,
  "mean_ratio": 4.322,
  "swelling_gt3x": 7
 },
 "wall_sec": {
  "hayai": 67.9,
  "lama_ref": 250.9,
  "hunt": 183.4,
  "a1": 9.0,
  "a2": 14.5,
  "a3": 28.4
 },
 "wall_overhead_pct": {
  "hunt_only": 270.12,
  "hunt_plus_A2": 291.55
 },
 "gate": {
  "precision_eye_min": 0.7,
  "precision_eye": null,
  "precision_eye_status": "PENDING_EYE_AUDIT",
  "precision_gt_proxy": 0.875,
  "precision_gt_pass": true,
  "escalation": 0.1322,
  "escalation_pass": false,
  "wall_overhead_pct": 291.55,
  "wall_pass": false,
  "a2_beats_a0": true,
  "a2_beats_a1": true,
  "helped": 27,
  "hurt": 5,
  "hurt_le_helped": true,
  "d_fringe_a2_a0_mean": -31.501,
  "fringe_pass": true
 },
 "manhwa_profile": null,
 "eye_files": [
  "eye/flag_000_00_b002.jpg",
  "eye/flag_001_100_b002.jpg",
  "eye/flag_001_11_b003.jpg",
  "eye/flag_001_15_b004.jpg",
  "eye/flag_001_16_b001.jpg",
  "eye/flag_001_16_b003.jpg",
  "eye/flag_001_16_b004.jpg",
  "eye/flag_001_17_b003.jpg",
  "eye/flag_001_27_b002.jpg",
  "eye/flag_001_36_b000.jpg",
  "eye/flag_001_39_b003.jpg",
  "eye/flag_001_39_b004.jpg",
  "eye/flag_001_39_b005.jpg",
  "eye/flag_001_40_b000.jpg",
  "eye/flag_001_53_b002.jpg",
  "eye/flag_001_53_b004.jpg",
  "eye/flag_001_64_b001.jpg",
  "eye/flag_001_64_b002.jpg",
  "eye/flag_001_65_b001.jpg",
  "eye/flag_001_67_b001.jpg",
  "eye/flag_001_70_b000.jpg",
  "eye/flag_001_70_b002.jpg",
  "eye/flag_001_70_b003.jpg",
  "eye/flag_001_71_b002.jpg",
  "eye/flag_001_77_b000.jpg",
  "eye/flag_001_78_b000.jpg",
  "eye/flag_001_79_b003.jpg",
  "eye/flag_001_81_b001.jpg",
  "eye/flag_001_82_b001.jpg",
  "eye/flag_001_82_b002.jpg",
  "eye/flag_001_83_b004.jpg",
  "eye/flag_001_83_b005.jpg",
  "eye/flag_000_00_b004.jpg",
  "eye/flag_000_00_b005.jpg",
  "eye/flag_001_00_b002.jpg",
  "eye/flag_001_00_b003.jpg",
  "eye/flag_001_00_b004.jpg",
  "eye/flag_001_02_b002.jpg",
  "eye/flag_001_02_b003.jpg",
  "eye/flag_001_10_b000.jpg",
  "eye/flag_001_10_b001.jpg",
  "eye/flag_001_100_b001.jpg",
  "eye/flag_001_14_b000.jpg",
  "eye/flag_001_14_b001.jpg",
  "eye/flag_001_14_b002.jpg",
  "eye/flag_001_15_b001.jpg",
  "eye/flag_001_15_b002.jpg",
  "eye/flag_001_15_b003.jpg",
  "eye/flag_001_15_b006.jpg",
  "eye/flag_001_16_b002.jpg",
  "eye/flag_001_16_b005.jpg",
  "eye/flag_001_17_b000.jpg",
  "eye/flag_001_17_b002.jpg",
  "eye/flag_001_18_b002.jpg",
  "eye/flag_001_18_b003.jpg",
  "eye/flag_001_19_b002.jpg",
  "eye/flag_001_21_b001.jpg",
  "eye/flag_001_25_b001.jpg",
  "eye/flag_001_25_b002.jpg",
  "eye/flag_001_25_b003.jpg",
  "eye/flag_001_27_b000.jpg",
  "eye/flag_001_27_b004.jpg",
  "eye/flag_001_28_b000.jpg",
  "eye/flag_001_28_b001.jpg",
  "eye/flag_001_31_b000.jpg",
  "eye/flag_001_32_b000.jpg",
  "eye/flag_001_33_b000.jpg",
  "eye/flag_001_35_b001.jpg",
  "eye/flag_001_35_b002.jpg",
  "eye/flag_001_35_b005.jpg",
  "eye/flag_001_35_b007.jpg",
  "eye/flag_001_36_b001.jpg",
  "eye/flag_001_39_b000.jpg",
  "eye/flag_001_39_b001.jpg",
  "eye/flag_001_40_b001.jpg",
  "eye/flag_001_41_b000.jpg",
  "eye/flag_001_45_b001.jpg",
  "eye/flag_001_46_b000.jpg",
  "eye/flag_001_48_b001.jpg",
  "eye/flag_001_48_b002.jpg",
  "eye/flag_001_48_b003.jpg",
  "eye/flag_001_48_b004.jpg",
  "eye/flag_001_50_b001.jpg",
  "eye/flag_001_52_b000.jpg",
  "eye/flag_001_52_b001.jpg",
  "eye/flag_001_53_b000.jpg",
  "eye/flag_001_53_b003.jpg",
  "eye/flag_001_54_b000.jpg",
  "eye/flag_001_54_b001.jpg",
  "eye/flag_001_55_b002.jpg",
  "eye/flag_001_55_b003.jpg",
  "eye/flag_001_56_b000.jpg",
  "eye/flag_001_56_b001.jpg",
  "eye/flag_001_56_b005.jpg",
  "eye/flag_001_58_b000.jpg",
  "eye/flag_001_58_b001.jpg",
  "eye/flag_001_60_b000.jpg",
  "eye/flag_001_61_b001.jpg",
  "eye/flag_001_61_b003.jpg",
  "eye/flag_001_67_b000.jpg",
  "eye/flag_001_67_b002.jpg",
  "eye/flag_001_67_b003.jpg",
  "eye/flag_001_73_b000.jpg",
  "eye/flag_001_73_b002.jpg",
  "eye/flag_001_75_b000.jpg",
  "eye/flag_001_76_b002.jpg",
  "eye/flag_001_76_b003.jpg",
  "eye/flag_001_79_b001.jpg",
  "eye/flag_001_79_b002.jpg",
  "eye/flag_001_79_b004.jpg",
  "eye/flag_001_81_b002.jpg",
  "eye/flag_001_81_b003.jpg",
  "eye/flag_001_81_b004.jpg",
  "eye/flag_001_82_b003.jpg",
  "eye/flag_001_89_b000.jpg",
  "eye/flag_001_89_b001.jpg",
  "eye/flag_001_
```
