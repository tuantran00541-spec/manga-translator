# Preserved chapters 2026-12-19 — MANIFEST

Chapter data bảo toàn từ reader-first-test-20261218/wt (stress test 3 + validation reruns + Frieren Reader-First test), chuẩn bị stress test tối 2026-12-19 21:30.

## Cách khôi phục

- Zip thường: `unzip <zip>` → ra cây `data/processed/<id>`, `data/output/<id>`, `data/raw/<id>` (+ `pdf/` chứa PDF chương nếu có); copy vào `data/` của worktree app.
- Zip bị split (`.part00`, `.part01`, ...): ghép trước: `cat <zip>.part* > <zip>` rồi unzip như trên.
- Kiểm md5 từng file theo bảng dưới trước khi dùng.

| Chapter | Series / chương | raw | clean (processed) | output | File gốc | File trên nhánh | Size (MB) | MD5 | unzip -t |
|---|---|---|---|---|---|---|---|---|---|
| 05d758d9 | Frieren ch.1 (Reader-First test) | 52 | 354 | 27 | 434 | reader-first-test-wt__05d758d9.zip.part00 | 24.0 | `0e931856d530bfca0bef852a060e9d18` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part01 | 24.0 | `08d2b36681c42e6e27edfc46b2c49733` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part02 | 24.0 | `a62c2e6a254802a24a612798aed9d00b` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part03 | 24.0 | `85de4e5eb702271ce6182c7e16318138` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part04 | 24.0 | `fae6b656e4b3e21027a85797bc7e33fc` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part05 | 24.0 | `0b2f1c69e4a4bf6f2af0171a5ef56f65` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part06 | 24.0 | `65ac64f32970236a454f666fce665074` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part07 | 24.0 | `edb868d92af8eb6372e3ba19e7dcca10` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part08 | 24.0 | `0b3390ef311ea9b87c3180ee317030cf` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part09 | 24.0 | `79e3f397247ff2453692ddbc8973d2e8` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part10 | 24.0 | `0387ac8d9e51433d1b9a70abb4b4547c` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part11 | 24.0 | `50e88c3d9eb00ce7795e6f9cc13c9ef1` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part12 | 24.0 | `911a3374fa7704654998c2be096c8814` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part13 | 24.0 | `d1461e769c700a2eb649ff3f0ea13d57` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part14 | 24.0 | `6c7f21a903946b5d077d5436a7169151` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part15 | 24.0 | `93bef62f37fb935c6c4f7077eec93e1b` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part16 | 24.0 | `216c21dbfd8d2bcb7e965b2aac2c8d3f` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part17 | 24.0 | `f24d8274f7b932c3280bac3a427d1274` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part18 | 24.0 | `2a7d8686b8ef3dd818907db7de26af07` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part19 | 24.0 | `6696604d4e3eabb4ee4bcd79b1547d0b` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part20 | 24.0 | `c004adf8ce6a28d77b74f1a3c14647a3` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part21 | 24.0 | `e29a65373e1ca00e2eab547c228a38bb` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part22 | 24.0 | `dae34f74f1ca18079d122872afb93ed2` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part23 | 24.0 | `8ca6c7d1c5b7e7faab6037e8a8fa01a7` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part24 | 24.0 | `356778ee1533807954261ec02136ae07` | OK |
|  |  |  |  |  |  | reader-first-test-wt__05d758d9.zip.part25 | 13.6 | `7950a27ef0987b8ef36fc0c5277309e0` | OK |
| 5fb4d99e | Nano Machine ch.1 (stress 3) | 80 | 468 | 57 | 606 | reader-first-test-wt__5fb4d99e.zip.part00 | 24.0 | `041f4831ba676e30a9c56b2e8e404e0d` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part01 | 24.0 | `ee6a72fd45f72c5048a9f0dfcc702cd0` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part02 | 24.0 | `0e2530f62c6498abd7de86d7853d5200` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part03 | 24.0 | `1cc961dbdf9bd7251707db0258f7f649` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part04 | 24.0 | `330f96eb6fd1193a20805294168e1002` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part05 | 24.0 | `5e900c16b374f23d239d350ede9d819e` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part06 | 24.0 | `f0c7a11612258f94adaa5a715402e341` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part07 | 24.0 | `58fb6bab5401bc6ce260eebcc0ba96eb` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part08 | 24.0 | `90fee079716499e0149e7f33f34d5c25` | OK |
|  |  |  |  |  |  | reader-first-test-wt__5fb4d99e.zip.part09 | 15.4 | `f0899f458025cf45b63fde8c0eae1ac2` | OK |
| ce06d7e7 | Nano Machine ch.2 (stress 3) | 46 | 517 | 37 | 601 | reader-first-test-wt__ce06d7e7.zip.part00 | 24.0 | `6323e12c79cb03511580b68267c115c8` | OK |
|  |  |  |  |  |  | reader-first-test-wt__ce06d7e7.zip.part01 | 24.0 | `05240489be93e5fa4a96965d5e8f0791` | OK |
|  |  |  |  |  |  | reader-first-test-wt__ce06d7e7.zip.part02 | 24.0 | `e891076d83538e0600215c73e0f450a8` | OK |
|  |  |  |  |  |  | reader-first-test-wt__ce06d7e7.zip.part03 | 24.0 | `d15e981466d9e8be34ceffeca5aec400` | OK |
|  |  |  |  |  |  | reader-first-test-wt__ce06d7e7.zip.part04 | 24.0 | `99fb7bd183db2757d3389dac2f8c2451` | OK |
|  |  |  |  |  |  | reader-first-test-wt__ce06d7e7.zip.part05 | 21.0 | `0b0cdda609c4d3831e0f2783cdfeead7` | OK |
| 7e9f9f06 | Nano Machine ch.3 (stress 3) | 58 | 488 | 40 | 587 | reader-first-test-wt__7e9f9f06.zip.part00 | 24.0 | `503e375b2f3e58c715984ad58ae18f51` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7e9f9f06.zip.part01 | 24.0 | `315726adb0347a0f45806d8a84d627ec` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7e9f9f06.zip.part02 | 24.0 | `2df9cb93bda18d0a5d94ef29e896c9b6` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7e9f9f06.zip.part03 | 24.0 | `74fbf901bf3b8728ca54adf0801b2fa7` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7e9f9f06.zip.part04 | 24.0 | `d5c7c2f6c2938aed9987e7efecae160a` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7e9f9f06.zip.part05 | 19.5 | `3e3617895a8deb2196191ecac2e74b5d` | OK |
| 13c23181 | Dandadan ch.1 (stress 3) | 134 | 1108 | 68 | 1311 | reader-first-test-wt__13c23181.zip.part00 | 24.0 | `bdc561605d752fd99f33c00bb47f1914` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part01 | 24.0 | `7f612369aff5123ef2fa2ac7dd9d0539` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part02 | 24.0 | `516124c59e237ceed298f710ba143aa4` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part03 | 24.0 | `2d4ab21529e92b1cfd03b56f0f2e9176` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part04 | 24.0 | `0fa00f4347ab0ca4d7ffa0c9e9e4fc88` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part05 | 24.0 | `e035753655860546958f0e364b2d2198` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part06 | 24.0 | `c3ad237236d76baea31950b53ceb6006` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part07 | 24.0 | `4a948ef4dc780d822d308b01a4b7b977` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part08 | 24.0 | `9cfbd744fa0c61dad6993197daa5cd8e` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part09 | 24.0 | `4f4b9722d2f18820c87e649f8829fefa` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part10 | 24.0 | `ba227c2a8e6d835edf57ac95674b6149` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part11 | 24.0 | `679d8af6f468fafb7697fd267e782d91` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part12 | 24.0 | `b1719577fe1c6655e4499adc0d87b634` | OK |
|  |  |  |  |  |  | reader-first-test-wt__13c23181.zip.part13 | 1.8 | `c09e822f344e16ce78aefa7394464456` | OK |
| fc2a4f63 | Dandadan ch.2 (stress 3) | 100 | 879 | 51 | 1031 | reader-first-test-wt__fc2a4f63.zip.part00 | 24.0 | `48ca87fe2161a96b21800c2d91e0a4d0` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part01 | 24.0 | `775563f62f830efa8180b7aea73897e8` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part02 | 24.0 | `81c4bd4cc9cdf04deccde3a7b600cd0c` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part03 | 24.0 | `1de12514e352b4b6d2f25452dc78b1e9` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part04 | 24.0 | `264cdaf8967d77767f03d9e4af2eba53` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part05 | 24.0 | `a98b63d17b616248756d9729fa32289d` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part06 | 24.0 | `013c2cfa4070d9e335d346d0b2461e34` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part07 | 24.0 | `dd769491a8c154955d0cc0dddf483351` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part08 | 24.0 | `a7024465e60d0bdf4cba9d63ecfbbc94` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part09 | 24.0 | `0db7d430b05b67458cc70bee7ea18931` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part10 | 24.0 | `93ffdabffaf00320ad1255b0c82c4aa0` | OK |
|  |  |  |  |  |  | reader-first-test-wt__fc2a4f63.zip.part11 | 12.0 | `826cfba87f03828cd59f6c4b311ed3db` | OK |
| 7d8e9639 | Dandadan ch.3 (stress 3) | 80 | 759 | 41 | 881 | reader-first-test-wt__7d8e9639.zip.part00 | 24.0 | `5ffbd05a55e80c13e1c18213bd577496` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part01 | 24.0 | `853b6a80aff69c3fe346cf7d1034abd9` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part02 | 24.0 | `3d3bab50f4b39022ce56e3a552083c2b` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part03 | 24.0 | `38c02edbd4721a36585724a93000cd63` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part04 | 24.0 | `0bbb0c6bcce48d4dabe7c9a608e5b438` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part05 | 24.0 | `a4e6aed2dee39288184e463d344626bf` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part06 | 24.0 | `7faf751fddb343c527f3b2f570916226` | OK |
|  |  |  |  |  |  | reader-first-test-wt__7d8e9639.zip.part07 | 13.5 | `9a9e04ff3de3b40430b73437a95bef3e` | OK |
| bb9f8197 | Nano Machine ch.1 (validate rerun) | 80 | 460 | 57 | 598 | reader-first-test-wt__bb9f8197.zip.part00 | 24.0 | `7f9145b5e3f4245d0f3dd0ef97c811be` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part01 | 24.0 | `2b1f2e8dea42e7a6d9abd852450573c5` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part02 | 24.0 | `75e9df3102edd6f2cb3a61759da95e8e` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part03 | 24.0 | `49f041916110696331804f04170068b3` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part04 | 24.0 | `08cf7698fc3add14b374a3f1b5dfcb3b` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part05 | 24.0 | `f6360660ec5f43a2fd19beffb89191cb` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part06 | 24.0 | `895d03a8cde71fddbfab7b9189e0b9b9` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part07 | 24.0 | `4667fcb91d767ac52e1869853f5919f5` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part08 | 24.0 | `998757a7f37c13c0eb653ca0aabecd12` | OK |
|  |  |  |  |  |  | reader-first-test-wt__bb9f8197.zip.part09 | 12.9 | `06001f382a915169a2938eb993aa6bc2` | OK |
| 853d743a | Dandadan ch.1 (validate rerun) | 134 | 1101 | 68 | 1304 | reader-first-test-wt__853d743a.zip.part00 | 24.0 | `a6737a0b77765fcb5fdde5a667b9bd43` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part01 | 24.0 | `423452d5c424586a905703486502b1a8` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part02 | 24.0 | `1ecb6d3056438c6597986d1ed3e84076` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part03 | 24.0 | `a5599195d529a686fc2d86a5c1bb7b75` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part04 | 24.0 | `26ed29c93bbb7bbc26c30b3d9f50b657` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part05 | 24.0 | `88e2de9ef6dd7bf03812c27c28d298d3` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part06 | 24.0 | `887aeaab7f3799a5dbd50cc8e426d85f` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part07 | 24.0 | `e03a522831ddafc8c1ca6a29aad48bda` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part08 | 24.0 | `600322593a86eaf0ae83ee8e315bf9a4` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part09 | 24.0 | `8efe22642a4e25e20a8f770391fe285d` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part10 | 24.0 | `0768731f2b362ac1d66ecf505aa2ce56` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part11 | 24.0 | `61c678bcdacd8c7c087cb3cfc535646c` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part12 | 24.0 | `32c3ab3c28bbb0913d7234a323e6bd94` | OK |
|  |  |  |  |  |  | reader-first-test-wt__853d743a.zip.part13 | 2.7 | `31752f029f6e2cca5649df7252dcd73c` | OK |

## Bỏ qua (không đủ bộ)

- `1116a8c6` Dandadan ch.1 (26n e2e): interrupted ở clean 37/67, output 0 file.
- `4fde6db4`: cancelled, output 0 file.
- `7d5a943e`, `b87ed807`, `c363fc5c`: manifest-only shells, không job, output 0 file.
- `a1b2c3d6`, `ch1`: thư mục rác, không manifest.
