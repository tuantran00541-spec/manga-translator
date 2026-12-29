# Ablation LaMa manga+webtoon, tip 9ad4fbed9 (2026-12-28)
Method: stored boxes/masks, no re-detection, CPU lama-winner-a125 dynamic.
Manga d04b98ab+62826b2f 36pp/292 boxes/ink 1,030,073. Webtoon c3d5f6fc+6dc19ccc
39 slices/137 boxes/ink 520,397. Metrics = part3-lama bench.py (retained ink
|clean-raw|<=24; damage changed>30 outside dilated letters in box+24; border =
changed on protect mask). Variants via kwargs/env/monkeypatch in bench scripts
only; wt read-only, no commit. RSS peak manga 1,389MB, webtoon 1,403MB.
App routing: manga 261 clusters -> smart_fill 245, LaMa 24 regions/27 runs,
screentone 3; webtoon 117 clusters -> smart 115, LaMa 6, telea 2.

## Manga (ret% / ret px / dmg / border / retbad>5% / s-per-page)
app 1.324/13636/1653/2330/22/3.00 | raw 0.575/5925/8617/14642/12/16.18
stored(+old reclean) 1.288/13267/12014/13321/18 | reclean_sim 1.158/11924/22715/28591/21/2.47
no_clamp(=rim_off, coupled) 0.639/6583/12486/22412/13/3.56
clamp_off_rim_on = clamp_fb70 = clamp_fb85 = clamp_fb90 = app EXACTLY (all px)
no_smart(force LaMa) 1.111/11442/1473/1761/20/12.37
no_flat_rim 1.202/12379/1457/2024/21/3.38 | no_screentone 1.323/13630/1624/2257/22/2.94
no_dm10g 1.373/14142/1548/2395/23/3.00 | kernel1 1.329/13690/1446/2255/23/3.04
kernel5 1.322/13617/2016/2664/21/3.12 | crop_pad16 1.296/13345/1639/2500/22/2.15
crop_pad96 1.364/14055/2434/2439/23/5.14 | no_fft_snap 1.325/13652/1665/2362/22/2.88
combo k1+pad16+no_flat_rim 1.181/12165/1311/2048/22/2.16
Clamp coverage: 0 boxes <70%, 7 <85%, 42 <100%, min 71.4% (worst retained
boxes cov 71-82%: ddff cov80.2% ret2808/4939, p22 cov81.5% ret2040/12364).
Strata app ret/dmg: bubble152 6481/238, small95 2514/170, no_bubble45
4641/1245, screentone8 890/867, art87 10513/1462, black_oval0, sfx31 750/149,
narration75 6597/1405. Raw bubble ret1200, no_bubble dmg8084.

## Webtoon (manhwa profile app = kernel7, escalation on, dm10g/screentone off)
app 2.807/14610/560/662/19/0.90 | raw 1.399/7282/1464/5203/6/12.63
stored 1.992/10366/2116/3555/15 | reclean_sim 2.773/14431/4790/4993/19/1.23
manga_profile 2.874/14956/425/1109/19/0.69 | no_smart 2.681/13951/4/15/18/12.52
no_flat_rim 2.676/13924/4/453/17/3.89 | kernel3 2.907/15130/556/838/20/0.78
kernel5 2.810/14625/456/764/19/0.89 | dm10g_on ~app | screentone_on 2.719/14149/988/1190/18
no_escalation = app | clamp_off_rim_on = app EXACTLY | rim_off 3.400/17696/73597/34651/20/2.47
crop_pad16 2.808/14612/1002/1006/19/0.68
Clamp coverage webtoon: 0 <70%, 3 <85%, min 71.0%.
Strata app ret/dmg: bubble94 13671/163, small30 851/393, no_bubble13 88/4,
screentone7 1026/0, art3 617/0, black_oval52 4227/556, sfx19 2810/0,
narration5 38/1. Rim_off damage: small 43799, black_oval 72568, sfx 16246.

## Verdicts (frequency x harm)
1. Compact clamp DEAD given rim barrier (both formats, exact-identical clean
   with clamp off + rim on; fb70/85/90 never change a pixel). Ghost blamed on
   clamp is rim-barrier veto. Remove clamp or keep as no-op; do NOT ship
   coverage fallback. mask_builder.py:691 build_mask, 781-896 compact path;
   rim coupling bubble_rim_guard_enabled(clamp) mask_builder.py:783,909.
2. Rim barrier KEEP both: manga off ret-7053 but dmg+10833/border+20082;
   webtoon off ret+3086 AND dmg+73037. mask_builder.py:488,610.
3. Flat-bubble fill + broken-rim reconstruct REMOVE/disable candidate both:
   manga off ret-1257 dmg-196 (+0.38s/pg); webtoon off ret-686 dmg-556
   (560->4, ~all damage) but 0.90->3.89s/pg. lama_inpainter.py:552,662,1457.
   Smart-fill router overall: LaMa-everything better both axes (manga
   ret-2194 dmg-180; webtoon ret-659 dmg-556) at 4-14x time: keep router for
   speed, fix flat path first.
4. Reclean (residual-gated, target arm sim) REMOVE/gate hard: manga
   ret-1712 dmg+21062; webtoon ret-179 dmg+4230. Stored confirms direction.
   page_processing.py:212,894-945; cleanup_verification.py:84-85,207.
   Sim excludes detector-candidate + page-rescue arms (would add more).
5. Manga combo candidate k1+pad16+no_flat_rim: ret-1471 dmg-342 faster
   (2.16 vs 3.00s/pg). Individually kernel1 dmg-207/ret+54, pad16
   ret-291/faster. Webtoon pad16 dmg+442 (format-specific, do not share);
   webtoon kernel5 dmg-104/ret+15 candidate, kernel3 ret+520 no.
6. DM10G keep manga (off ret+506); webtoon neutral (6 LaMa regions).
   lama_inpainter.py:84,1629. Screentone: manga neutral (3 regions),
   webtoon ON harmful (ret-461 dmg+428): keep format split. FFT snap neutral.
   Escalation webtoon neutral. Grow/fringe/plate legacy: stored masks, knob
   grow_mode=0 dead, not benchable without re-detection.
7. Cross-profile: manga kwargs on webtoon ret+346 dmg-135 faster (mixed,
   border+447). Manhwa-default fallback risk = kernel7+escalation+no dm10g/
   screentone on manga: not directly run (chot som); components measured:
   kernel5 dmg+363, no_dm10g ret+506, no_screentone ~0 => manga misrouted to
   manhwa profile expected worse ghost+damage. Routing: spec.py:14,44-60
   defaults manhwa; pipelines/__init__.py:35-47 fallback manhwa;
   page_processing.py:524-526 legacy caller default MANHWA;
   pipeline_masks.py:715, ai_mode/chapter_flow.py:441 resolve from manifest.
   Shared: Inpainter.inpaint lama_inpainter.py:910, build_mask, smart paint,
   LaMa dynamic 1820/1850, reclean. Format-specific: profile kwargs only
   (manga.py MANGA_PROFILE k3/dm10g/screentone/no-escalation; manhwa.py
   MANHWA_PROFILE spec defaults k7/escalation) + ingest slicing/seam/render.

## Obstacles
- Workspace EDQUOT at start: rows/summary/scripts in /tmp/ablation-out/;
  ablation.py copy in workspace ablation/ (pre-quota), summary/report copied
  back if quota allows. No panels (quota + chot som).
- reclean_sim = target-residual arm only; black_oval manga n=0, webtoon
  art n=3/screentone n=7 thin; stored clean = old pipeline+reclean, not
  paired-current. Timing CPU-shared VM, relative only.
