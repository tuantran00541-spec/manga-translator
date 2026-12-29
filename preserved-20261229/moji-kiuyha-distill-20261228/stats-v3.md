## Moji distill dataset stats (gate before train)

- base train/val images: 4574/234; old positives train 8309, val 347
- teacher images processed: 4574, ROIs 10382, pos raw 2272 -> dedup 2169
- ADDED Moji-tightened positives: 1466 (15.0% of final, cap 1466); by class {'sfx': 221, 'free': 258, 'box': 101, 'bubble': 850, 'diegetic': 36}; by size {'small': 375, 'medium': 423, 'single_small': 163, 'large': 505}; SFX 221, single/small 163
- hard negatives: 128 (cap 200)
- leak: chapter overlap [], filename overlap 0, hash overlap 0, val modified: no
- tight_ratio median 0.3164 (1.0 would mean container passed through); w/h median 161.0x90.0; fragment share (maxdim<=32) 0.0095
