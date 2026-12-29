## Moji -> CTD dataset build (gate before train)

- v5 base train/val: 6233/332 (val groups ['7e9a22e3', '8c74c0cd', 'daea4930'], unchanged: True)
- Moji added kept/dropped: 1421/45 of 1466; by label {'bubble': 827, 'sfx': 204, 'free': 256, 'box': 98, 'diegetic': 36}; by size {'single_small': 154, 'medium': 411, 'large': 496, 'small': 360}
- dropped reasons: {'pad_ring_text': 45}
- HN kept/dropped: 1/127 of 128; {'ink_present_unverified': 127}
- merged train/val: 7655/332; train by type {'title': 116, 'sfx': 1729, 'dialogue': 1760, 'thought': 242, 'shout': 223, 'unknown': 2610, 'narration': 259, 'system_ui': 402, 'free_text': 303, 'dark_threat': 3, 'skill_name': 5, 'whisper': 2, 'hardneg': 1}
- coverage mean/median/p90: 0.1895/0.1827/0.2575; solid S3 kept 0; method {'blackhat15': 186, 'otsu2': 886, 'tophat15': 195, 'tophat25': 46, 'blackhat25': 26, 'otsu1': 82}; polarity {'dark_on_light': 939, 'light_on_dark': 426, 'mid': 56}
- effective repeat by label {'bubble': 434.5, 'sfx': 441.0, 'free': 405.0, 'box': 100.5, 'diegetic': 38.0} (bubble share 0.3062)
- leak: {'train_val_group_overlap': [], 'val_entries_unchanged': True, 'moji_val_chapter_kept': 0}
- GATE PASS: {'kept>=500': True, 'sfx_kept>=100': True, 'single_small_kept>=60': True, 'solid_s3_kept==0': True, 'coverage_median_0.03_0.45': True, 'coverage_p90<=0.65': True, 'bubble_effective_share<=0.35': True, 'leak0': True, 'val332_unchanged': True, 'accounted_1466': True, 'hn_accounted_128': True}
