## Moji distill dataset stats (gate before train)

- base train/val images: 4574/234; old positives train 8309, val 347
- teacher images processed: 4574, ROIs 10382, pos raw 2429 -> dedup 2305
- ADDED Moji-tightened positives: 1466 (15.0% of final, cap 1466); by class {'sfx': 220, 'free': 256, 'box': 128, 'bubble': 838, 'diegetic': 24}; by size {'small': 372, 'medium': 437, 'single_small': 155, 'large': 502}; SFX 220, single/small 155
- hard negatives: 128 (cap 200)
- leak: chapter overlap [], filename overlap 0, hash overlap 0, val modified: no
- tight_ratio median 0.3186 (1.0 would mean container passed through); w/h median 164.0x87.0; fragment share (maxdim<=32) 0.0089
