## Moji distill dataset stats (gate before train)

- base train/val images: 4574/234; old positives train 8309, val 347
- teacher images processed: 4574, ROIs 10382, pos raw 7848 -> dedup 7629
- ADDED Moji-tightened positives: 3561 (30.0% of final, cap 3561); by class {'sfx': 596, 'free': 386, 'bubble': 2383, 'box': 164, 'diegetic': 32}; by size {'single_small': 2439, 'small': 394, 'large': 394, 'medium': 334}; SFX 596, single/small 2439
- hard negatives: 108 (cap 200)
- leak: chapter overlap [], filename overlap 0, hash overlap 0, val modified: no
- tight_ratio median 0.0111 (1.0 would mean container passed through)
