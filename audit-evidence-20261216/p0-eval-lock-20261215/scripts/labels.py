# Eye labels from contact sheets pool_00..13, rest_00..02, vill_00..02, villrest_00, raw_00..06
# Format: (series, slice, box_idx) -> (stratum, subtype, eye_note)
# stratum: glow | sfx_nonglow | flat_dialogue | screentone | hard_negative | exclude_fragment

LABELS = {}

def L(series, entries, stratum, subtype=""):
    for sl, b in entries:
        LABELS[(series, sl, b)] = (stratum, subtype)

# ---------- ch124 ----------
L("ch124", [("001_36.png",2),("001_37.png",0),("001_37.png",2),("001_37.png",4),("001_37.png",5),
            ("001_37.png",6),("001_37.png",7),("001_38.png",0),("001_38.png",1),("001_38.png",2)],
  "glow", "cyan-red chromatic SFX, luminous halo")
L("ch124", [("001_41.png",1),("001_42.png",0)], "glow", "pink-white soft glow SFX")
L("ch124", [("001_45.png",0),("001_47.png",0),("001_49.png",0)], "glow", "pale gold glow script on white (low contrast)")
L("ch124", [("001_46.png",1),("001_46.png",3)], "glow", "gold glow SFX on art")
L("ch124", [("001_36.png",0)], "glow", "red glow dialogue in dark bubble")
L("ch124", [("001_64.png",0)], "glow", "white glow laughter on night sky")
L("ch124", [("001_01.png",4),("001_04.png",1),("001_04.png",3),("001_05.png",1),("001_06.png",1),
            ("001_12.png",1),("001_14.png",0),("001_36.png",1),("001_37.png",1),("001_41.png",0),
            ("001_52.png",2),("001_54.png",2),("001_54.png",3),("001_72.png",0),("001_72.png",1),
            ("001_76.png",1),("001_76.png",2),("001_78.png",2),("001_04.png",2)],
  "sfx_nonglow", "hard outline/gradient SFX")
L("ch124", [("001_54.png",0),("001_62.png",0),("001_62.png",2),("001_69.png",0),("001_70.png",1),
            ("001_00.png",0),("001_01.png",2),("001_01.png",3),("001_02.png",0),("001_03.png",1),
            ("001_06.png",2),("001_09.png",1),("001_12.png",0),("001_15.png",0),("001_20.png",1),
            ("001_26.png",1),("001_30.png",0),("001_46.png",0),("001_52.png",0),("001_52.png",1),
            ("001_69.png",1),("001_70.png",0),("001_74.png",1),("001_76.png",0),("001_78.png",0),
            ("001_78.png",1),("001_80.png",0)],
  "flat_dialogue", "bubble dialogue")
L("ch124", [("001_03.png",2),("001_15.png",2),("001_20.png",2),("001_33.png",0),("001_42.png",1),
            ("001_50.png",1),("001_56.png",1),("001_73.png",0),("001_80.png",1),("001_62.png",3),
            ("001_68.png",2),("001_38.png",3)],
  "hard_negative", "scanlation watermark banner (non-story text)")
L("ch124", [("001_05.png",2),("001_72.png",2),("001_72.png",3),("001_74.png",0),("001_37.png",3)],
  "hard_negative", "false box on art (chandelier/bubble-tail/props)")
L("ch124", [("001_81.png",6),("001_81.png",7)], "hard_negative", "credits page text")

# ---------- wudang ----------
L("wudang", [("001_00.png",2),("001_00.png",3),("001_00.png",4),("001_02.png",2),("001_02.png",3)],
  "glow", "white glyph, blue luminous halo")
L("wudang", [("001_04.png",0),("001_05.png",0),("001_05.png",1),("001_05.png",2),("001_33.png",0),
             ("001_56.png",0),("001_76.png",0),("001_91.png",4)],
  "glow", "white brush text, red glow (dark bubble/narration)")
L("wudang", [("001_10.png",0),("001_10.png",1)], "glow", "narration text, blue outer glow on starfield")
L("wudang", [("001_15.png",1),("001_15.png",6),("001_16.png",5)], "glow", "white SFX, blue glow fringe")
L("wudang", [("001_21.png",1)], "glow", "dark glyph, pink-red glow halo")
L("wudang", [("001_45.png",1)], "glow", "yellow lightning SFX, glow halo")
L("wudang", [("001_46.png",0)], "glow", "white brush text, red glow (partial line at box edge)")
L("wudang", [("001_48.png",3)], "glow", "red SFX, soft luminous white outline")
L("wudang", [("001_60.png",0)], "glow", "blue SFX, strong blue glow halo")
L("wudang", [("001_93.png",2)], "glow", "red SFX, pink motion-glow trails on white")
L("wudang", [("001_11.png",3),("001_14.png",0),("001_14.png",1),("001_14.png",2),("001_15.png",2),
             ("001_15.png",4),("001_16.png",1),("001_16.png",2),("001_16.png",3),("001_16.png",4),
             ("001_17.png",3),("001_18.png",1),("001_18.png",2),("001_19.png",2),("001_25.png",1),
             ("001_25.png",2),("001_25.png",3),("001_27.png",2),("001_28.png",0),("001_28.png",1),
             ("001_31.png",0),("001_32.png",0),("001_35.png",5),("001_35.png",7),("001_36.png",1),
             ("001_36.png",0),("001_39.png",0),("001_39.png",1),("001_39.png",3),("001_39.png",4),
             ("001_40.png",0),("001_40.png",1),("001_41.png",0),("001_48.png",1),("001_48.png",2),
             ("001_48.png",4),("001_50.png",1),("001_52.png",0),("001_54.png",0),("001_55.png",2),
             ("001_55.png",3),("001_56.png",1),("001_58.png",0),("001_58.png",1),("001_61.png",1),
             ("001_61.png",3),("001_64.png",1),("001_64.png",2),("001_65.png",1),("001_65.png",2),
             ("001_67.png",0),("001_67.png",1),("001_67.png",3),("001_69.png",0),("001_69.png",1),
             ("001_70.png",3),("001_71.png",2),("001_73.png",2),("001_75.png",0),("001_76.png",2),
             ("001_76.png",3),("001_77.png",0),("001_78.png",0),("001_78.png",2),("001_79.png",1),
             ("001_79.png",2),("001_79.png",3),("001_79.png",4),("001_80.png",1),("001_81.png",1),
             ("001_81.png",2),("001_81.png",3),("001_81.png",4),("001_82.png",1),("001_82.png",2),
             ("001_82.png",3),("001_83.png",5),("001_89.png",0),("001_89.png",1),("001_94.png",0),
             ("001_97.png",1),("001_13.png",0),("001_15.png",3)],
  "sfx_nonglow", "hard white-outline SFX")
L("wudang", [("001_17.png",0),("001_27.png",0),("001_50.png",0),("001_00.png",0),("001_16.png",0),
             ("001_83.png",0),("001_95.png",0),("001_96.png",0),("001_70.png",2)],
  "flat_dialogue", "bubble/caption dialogue")
L("wudang", [("000_00.png",2),("000_00.png",4),("001_100.png",1),("001_100.png",2),("001_100.png",4)],
  "hard_negative", "credits/logo text")
L("wudang", [("000_00.png",3),("000_00.png",5),("001_17.png",2),("001_35.png",2),("001_52.png",1),
             ("001_27.png",4),("001_27.png",5)],
  "hard_negative", "false box on art / punctuation fragment")
L("wudang", [("001_18.png",3),("001_35.png",1),("001_39.png",5),("001_53.png",0),("001_53.png",2),
             ("001_53.png",3),("001_53.png",4),("001_54.png",1),("001_56.png",5),("001_67.png",2),
             ("001_70.png",0),("001_73.png",0),("001_83.png",4),("001_93.png",1),("001_96.png",2),
             ("001_96.png",3)],
  "exclude_fragment", "box cuts giant glyph; fragment only")

# ---------- villainous ----------
L("villainous", [("001_17.png",2),("001_20.png",1),("001_30.png",1),("001_32.png",3),("001_33.png",2),
                 ("001_34.png",0),("001_37.png",4),("001_41.png",1),("001_42.png",2),("001_42.png",3),
                 ("001_42.png",8),("001_44.png",5)],
  "sfx_nonglow", "flat SFX lettering")
L("villainous", [("001_20.png",0),("001_22.png",1),("001_37.png",2),("001_40.png",0),("001_15.png",1),
                 ("001_19.png",0),("001_33.png",0),("001_44.png",4)],
  "flat_dialogue", "bubble dialogue")
L("villainous", [("000_00.png",2),("000_00.png",3),("000_00.png",4),("000_00.png",5),("000_00.png",6),
                 ("000_00.png",7),("000_00.png",9),("000_00.png",10)],
  "hard_negative", "credits page text")
L("villainous", [("000_00.png",11),("001_00.png",2),("001_00.png",3),("001_02.png",3),("001_21.png",1),
                 ("001_42.png",1),("001_42.png",6),("001_48.png",4),("001_12.png",0)],
  "hard_negative", "false box on art (ornament/bow/bubble-tail/pattern)")

# ---------- kunon (manga B/W, mined from showcase pages) ----------
L("kunon", [("002.png",10),("004.png",0),("004.png",1),("004.png",5),("005.png",5),
            ("001.png",3),("011.png",13),("012.png",10),("012.png",4)],
  "screentone", "text/SFX over screentone or tone art")
L("kunon", [("001.png",5),("004.png",11),("005.png",8),("011.png",14),("012.png",8),("013.png",1)],
  "sfx_nonglow", "B/W SFX, hard edge")
L("kunon", [("000.png",15),("001.png",6),("001.png",8),("001.png",11),("002.png",2),("002.png",5),
            ("003.png",3),("003.png",11),("004.png",6),("005.png",9),("006.png",2),("006.png",3),
            ("007.png",4),("008.png",4),("008.png",14)],
  "flat_dialogue", "bubble dialogue (000b15 = white-on-black chapter title)")
L("kunon", [("000.png",9),("000.png",10),("000.png",11),("000.png",13),("001.png",1),("001.png",9),
            ("001.png",13),("003.png",5),("003.png",8),("004.png",2),("005.png",6),("005.png",12),
            ("005.png",16),("008.png",5),("008.png",9),("008.png",15),("011.png",9),("012.png",6),
            ("012.png",16)],
  "hard_negative", "false box on tone art / scanlation watermark")

# ---------- busybody (manga B/W) ----------
L("busybody", [("000.png",12),("000.png",13),("000.png",15),("000.png",17),("000.png",18),
               ("000.png",19),("001.png",20),("001.png",21),("006.png",11),("006.png",30),
               ("007.png",3),("008.png",5)],
  "screentone", "SFX/text over dot screentone")
L("busybody", [("001.png",2),("001.png",3),("001.png",5),("005.png",14),("006.png",15),
               ("007.png",7),("008.png",14)],
  "sfx_nonglow", "B/W SFX on white")
L("busybody", [("000.png",2),("000.png",5),("000.png",11),("001.png",4),("001.png",6),
               ("001.png",11),("001.png",12),("002.png",5),("002.png",10),("003.png",3),
               ("004.png",10),("005.png",1),("006.png",5),("007.png",4),("008.png",11)],
  "flat_dialogue", "bubble dialogue")
L("busybody", [("000.png",3),("000.png",8),("001.png",0),("001.png",8),("001.png",17),
               ("002.png",6),("002.png",13),("003.png",20),("003.png",23),("004.png",3),
               ("004.png",4),("005.png",10),("006.png",13),("006.png",33),("007.png",11),
               ("007.png",13),("007.png",14),("008.png",6),("008.png",7),("008.png",12)],
  "hard_negative", "false box on art/tone, empty bubble")

# ---------- raw crops (ctd-eval-v1) ----------
RAW = {
 "chc-000_2_glow_x2": ("glow", "watermark glow text (AsuraScans)"),
 "chc-003_4_sfx_x2": ("glow", "dark glyph, white glow halo (reclassified from sfx)"),
 "chc-007_2_narration_x2": ("glow", "cyan glow system-window narration"),
 "surv-002_9_glow_x2": ("glow", "white katakana, cyan glow"),
 "surv-006_30_glow_x2": ("glow", "white katakana, gold glow"),
 "surv-009_11_glow_x2": ("glow", "white katakana, pink glow on red"),
 "surv-010_1_glow_x2": ("glow", "pale glow katakana on art"),
 "cha-006_15_dialogue_x2": ("flat_dialogue", "outline dialogue on art"),
 "chc-003_11_dialogue_x2": ("flat_dialogue", "bubble dialogue (partial)"),
 "surv-000_0_dialogue_x2": ("exclude_fragment", "crop shows bubble edge only, no glyph"),
 "surv-000_1_dialogue_x2": ("exclude_fragment", "crop shows bubble edge only, no glyph"),
 "cha-018_3_sfx_x2": ("sfx_nonglow", "outline SFX"),
 "chc-003_10_sfx_x2": ("sfx_nonglow", "flat SFX"),
 "chc-007_7_sfx_x2": ("sfx_nonglow", "metallic SFX"),
 "chc-007_8_sfx_x2": ("sfx_nonglow", "SFX"),
 "surv-002_32_sfx_x2": ("sfx_nonglow", "katakana SFX"),
 "surv-002_3_sfx_x2": ("sfx_nonglow", "katakana SFX on screen art"),
 "surv-004_24_sfx_x2": ("sfx_nonglow", "katakana SFX"),
 "control_screentone": ("hard_negative", "synthetic dot tone, no text (orig54)"),
 "tone_screentone_s20": ("screentone", "synthetic control"),
 "tone_screentone_s80": ("screentone", "synthetic control"),
 "tone_screentone_only": ("screentone", "synthetic control, no text"),
 "tone_lattice_only": ("hard_negative", "synthetic lattice, no text"),
 "hay_a_mta_ch2_p001_s001_b00": ("flat_dialogue", "bubble dialogue, clean GT mask"),
 "hay_a_mta_ch4_p001_s048_b00": ("flat_dialogue", "bubble dialogue, clean GT mask"),
 "hay_a_mta_ch5_p001_s100_b00": ("screentone", "dialogue on dark diagonal-tone bubble"),
 "hay_a_sm_ch1_p039_s005_b06": ("sfx_nonglow", "hayai pair crop"),
}
