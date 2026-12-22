# Preserved chapters stress test 4 — MANIFEST

Chapter data bảo toàn từ stress-test-4-20261219/wt (Blossoming Blade ch.1-3 + Witch Hat Atelier ch.1-3, chạy 2026-12-19 21:30 → 2026-12-20), commit 2026-12-22 theo lệnh user trước stress test 12:00.

## Cách khôi phục

- Zip bị split (`.part00`, ...): `cat <zip>.part* > <zip>` rồi `unzip <zip>` → cây `data/raw|processed|output/<id>` + `raw-source/<slug>/` (trang gốc) + `pdf/`; copy vào `data/` của worktree app.
- File `*.lock` trong data gốc bị loại khỏi zip (rỗng, không phải dữ liệu).
- Kiểm md5 từng part theo bảng dưới trước khi dùng.

| Chapter | Series / chương | raw | raw-source | clean (processed, recursive) | output | File gốc | File trên nhánh | Size (MB) | MD5 | unzip -t |
|---|---|---|---|---|---|---|---|---|---|---|
| 45e8756f | Blossoming Blade ch.1 (stress 4) | 0 | 181 | 822 | 182 | 1186 | stress-test-4-wt__45e8756f.zip.part00 | 24.0 | `309586731fc73bf9a5c6f367d7e21dae` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part01 | 24.0 | `94e438910dc97f49a242a0e898cd5f6e` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part02 | 24.0 | `f7d2a1c731c43e6cd9e655ce7b5b2614` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part03 | 24.0 | `536339c9515afaff19b8faa032fed650` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part04 | 24.0 | `dd16672fdeec2fc0454088613f28bb40` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part05 | 24.0 | `dfa767697d7316c801006ee9cff8df29` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part06 | 24.0 | `be52173e6875448c68612567da57ceb3` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part07 | 24.0 | `43a7f70a728a987f358d8edad001ae64` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__45e8756f.zip.part08 | 17.4 | `1af4aedcc1988c05857ea075e0131c2e` | OK |
| def4987e | Blossoming Blade ch.2 (stress 4) | 0 | 146 | 921 | 147 | 1215 | stress-test-4-wt__def4987e.zip.part00 | 24.0 | `199cb490968dc68bc18c12a271bff405` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__def4987e.zip.part01 | 24.0 | `f45b795f146822a417c81ddee1570be7` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__def4987e.zip.part02 | 24.0 | `dd47d2d7bcafc8d17c89667ccc98aea8` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__def4987e.zip.part03 | 24.0 | `708828d8f0b110bc2aa5705fbe264003` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__def4987e.zip.part04 | 24.0 | `bef310fe871b2e453d8c00c767d2a6b6` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__def4987e.zip.part05 | 24.0 | `b29acef50f54b16eb0d890729b62f38a` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__def4987e.zip.part06 | 13.5 | `0319ffd3b7028c059dbaa416c920feb9` | OK |
| 7ff345bb | Blossoming Blade ch.3 (stress 4) | 0 | 163 | 649 | 164 | 977 | stress-test-4-wt__7ff345bb.zip.part00 | 24.0 | `8480782f1160ee95f01a1d988341bb01` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7ff345bb.zip.part01 | 24.0 | `31374062c325ef18a929dff41781a43c` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7ff345bb.zip.part02 | 24.0 | `75aa3f8ac6eaf9e507c77126a8df065d` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7ff345bb.zip.part03 | 24.0 | `5127375ddddb4d8b9c4832a9b7978fdc` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7ff345bb.zip.part04 | 24.0 | `10cc0d71e943553efb0d2e0fc4ced2d3` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7ff345bb.zip.part05 | 5.2 | `ee861c328fc00b619be6b0e42a0649f4` | OK |
| 7f384a6a | Witch Hat Atelier ch.1 (stress 4) | 132 | 66 | 954 | 67 | 1220 | stress-test-4-wt__7f384a6a.zip.part00 | 24.0 | `9a0911c43f2a988d46e2f41bdce6198e` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part01 | 24.0 | `b0123d2a8a9d4a1b7ac1f48156d50118` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part02 | 24.0 | `bdf297cf250c1983ba9bd66ffd8f9015` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part03 | 24.0 | `7373ea93be682347eaa66b995729aabc` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part04 | 24.0 | `2ab5bde46e5b97ade5139fac4de15107` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part05 | 24.0 | `bfd6bddf4ef6bd701d21bc8ee23db185` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part06 | 24.0 | `60f0fd3d000e3037a0b2fb9442626696` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part07 | 24.0 | `4e6df8117d2b8ba8546a6322cf7d4296` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part08 | 24.0 | `b1e53f7a28847d40a308e9a6244889fc` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part09 | 24.0 | `26c1aeb4198b95d5bbeb4750529a4c21` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part10 | 24.0 | `5066163822f59ce99f73aeed89436482` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part11 | 24.0 | `775faf3458bf5f342b263447ad6ae267` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part12 | 24.0 | `cd64f50826e6072025570496e9b3bd99` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7f384a6a.zip.part13 | 0.2 | `fd168a8912264a9dcb04298fff427601` | OK |
| 7c996f8f | Witch Hat Atelier ch.2 (stress 4) | 74 | 37 | 539 | 38 | 689 | stress-test-4-wt__7c996f8f.zip.part00 | 24.0 | `c36e9304cf39c0f07afaa52b1bb386a4` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7c996f8f.zip.part01 | 24.0 | `ab7c6a5474ff21257cf2a12fb75af07f` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7c996f8f.zip.part02 | 24.0 | `7196e6db10c82f81c5aa1ec9639783ea` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7c996f8f.zip.part03 | 24.0 | `6b5fdce99dc1603adb1e8bb8b0babb6a` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7c996f8f.zip.part04 | 24.0 | `722b0d25b60205892b89821195fb6c87` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7c996f8f.zip.part05 | 24.0 | `c41a6f0b6f57808d701f51e9859dbf52` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__7c996f8f.zip.part06 | 20.8 | `a868016b6bc4b97e8c93a0899953cb08` | OK |
| ad3a6edd | Witch Hat Atelier ch.3 (stress 4) | 64 | 32 | 573 | 33 | 703 | stress-test-4-wt__ad3a6edd.zip.part00 | 24.0 | `12043d44b95824ab8f601ffe48fd8c23` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__ad3a6edd.zip.part01 | 24.0 | `bd9873700f0349b4869ab6629d48c23f` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__ad3a6edd.zip.part02 | 24.0 | `1ae1246dce2b60fa3caf587391dc6783` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__ad3a6edd.zip.part03 | 24.0 | `9a2a3bb00a2ea93b4c5766521d5af59a` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__ad3a6edd.zip.part04 | 24.0 | `4fab4e36b9089b5b03d9f89aa5be323e` | OK |
|  |  |  |  |  |  |  | stress-test-4-wt__ad3a6edd.zip.part05 | 13.8 | `7c217b882d5d1e4d7d17d7d52e62b348` | OK |
| extra | REPORT+selection+measure+logs |  |  |  |  | 101 | stress4-report-measure-logs.zip | 0.2 | `61d105098f6363f9ab1de6a1ab24eb8f` | OK |
