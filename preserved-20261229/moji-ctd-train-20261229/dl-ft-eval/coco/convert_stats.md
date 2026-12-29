## Moji finetune converter stats (gate before train)

- base train/val 4574/234, old positives 8309/347, chapters 49/3 overlap []
- delta added 1466 over 1188 touched crops, HN 128 (zero ann); added by Moji class {'sfx': 221, 'free': 258, 'box': 101, 'bubble': 850, 'diegetic': 36}
- COCO full train (4702, 9775) valid (234, 347); subset train (1316, 3686) valid (234, 347)
- boxes old {'n': 8309, 'w_med': 229.0, 'h_med': 141.0, 'aspect_med': 1.555, 'by_size': {'medium': 2113, 'large': 4068, 'small': 1466, 'single_small': 662}, 'single_small': 662}
- boxes added {'n': 1466, 'w_med': 161.0, 'h_med': 90.0, 'aspect_med': 1.934, 'by_size': {'small': 375, 'medium': 423, 'single_small': 163, 'large': 505}, 'single_small': 163}
- boxes subset-old-on-touched {'n': 2220, 'w_med': 223.0, 'h_med': 123.0, 'aspect_med': 1.547, 'by_size': {'medium': 577, 'large': 1043, 'small': 444, 'single_small': 156}, 'single_small': 156}
- train image h/w median 1.0 (direct square resize, same as Moji inference geometry)
- leak: chapter/filename/hash overlap 0, val untouched, banned tokens 0
- category id=1 name=text -> label index 0 (rfdetr enumerate order)
