## Kiuyha embedded eval — moji-s1-best (moji-distill eiou imgsz1280 e5)

Model: `moji-s1-best.onnx` (md5 `3727ab2f1c7b23a60fd471a3ec35cf76`) · audit conf 0.45 · gate conf 0.25 · aux=on

| Gate | Value | Bar | Verdict |
|---|---|---|---|
| S0 raw recall | 126/371 | >= 129 | FAIL |
| S4 app recall | 104/371 | >= 112 | FAIL |
| single/small S4 | 0/13 | > 0 | FAIL |
| single/small S0 | 1/13 | >= 2 | FAIL |
| SFX S4 | 16 | >= 22 | FAIL |
| dialogue S4 | 56 | >= 54 | PASS |
| S4 precision | 0.266 | >= 0.336 | FAIL |
| Wudang gate IoU>=0.5 | 2/6 | >= 5/6 | FAIL |

S0 covered 228/371 · S4 covered 234/371 · S4 boxes 391 · gate meanIoU 0.362 · shout IoU [0.465, 0.059] · signed area err mean 4.566 (shout 8.514)

| Wudang gate instance | IoU | cover | signed area err | conf |
|---|---|---|---|---|
| 001_37 shout-spiky `BROTHER!!` | 0.465 | 1.0 | 1.152 | 0.384 |
| 001_37 shout-spiky `B-BROTHER!!` | 0.059 | 1.0 | 15.875 | 0.425 |
| 001_43 white-on-dark `YOU'LL ALL DIE.` | 0.486 | 1.0 | 1.057 | 0.559 |
| 001_54 red-display `I'LL NEVER FORGIVE YOU!` | 0.539 | 1.0 | 0.854 | 0.705 |
| 001_70 truncated-redgrad `NOW, WHO'S NEXT?` | 0.118 | 1.0 | 7.473 | 0.649 |
| 001_90 white-on-dark `YOU DON'T NEED ANY OF THEM.` | 0.505 | 1.0 | 0.982 | 0.686 |

| Baseline (shipped boxes, same slices) | gate IoU | shout IoU | signed area err (shout) |
|---|---|---|---|
| k2dark-s2 | 4/6 | [0.448, 0.404] | 1.353 |
| new5 | 4/6 | [0.47, 0.48] | 1.105 |

Notes: mined-NEG + `ready` bar items are not computable in this rig (need NEG regions / contact-sheet scoring) — measured post-run. S4 uses the current main app detector + CTD; historical NEW5 S4=107 was measured on the older audit code, so read S4 against the control row too.
