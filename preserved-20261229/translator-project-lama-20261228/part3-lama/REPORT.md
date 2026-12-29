# Part 3/4 — LaMa raw vs app: mask/clean mechanisms (2026-12-28)

Verdict: app clean is NOT raw mask+LaMa with bloat on top — it is a
smart-fill-first router (294/311 clusters flat/gradient/screentone fill,
25 LaMa regions) that trades ghost for art protection and speed
(6x faster than raw LaMa-everything). The top ghost source was the
bubble-border rim guard vetoing letter ink itself. Fixed + pushed:
**cb1caa78b** on feat-project (main 25cd5b8ea untouched, FETCH_HEAD
verified). Manga retained ink 18,508 -> 13,636 px (-26%), art damage
1,853 -> 1,653 px; manhwa retained 7,743 -> 7,211 px, damage 0.

## Data / method
- Bench A (Mieruko-chan ch1-3, 48pp, 275 authorized boxes + manhwa
  c3d5f6fc 14pp/57 boxes): appdata lived in /tmp/part2, lost on VM
  restart mid-run; aggregate numbers below from captured log output,
  panels lost. Ghost metric there was tone-contaminated (see below).
- Bench B (surviving, full rows in out/bench-rows.json): manga
  d04b98ab 24pp + 62826b2f 12pp = 292 boxes, manhwa c3d5f6fc 14pp =
  57 boxes, stored detector boxes/masks (no re-detection), CPU LaMa
  lama-winner-a125 dynamic. Variants: raw (stored mask + single LaMa
  per cluster, write mask only), app (profile inpaint_kwargs),
  ablations no_dm10g / kernel3 / no_screentone / no_flat_rim /
  no_clamp, stored_clean (app + leftover reclean passes).
- Metrics per box: retained ink = letter-ink px with |clean-raw|<=24
  (ghost leftover), damage = changed px >30 gray outside dilated
  letters of all boxes within box+24px, border damage = changed px on
  bubble_border_protect_mask. Ghost% (ink still contrast vs ring bg)
  is tone-contaminated on screentone/thought boxes — retained% is the
  trustworthy ghost number.
- Strata (bench B manga): bubble 152, bubble_small 95, no_bubble 45,
  art_overlap 87, screentone_or_art 8, sfx/shout 31,
  narration_thought 75, black_oval 3 (thin — Mieruko bench A had 15:
  app ghost 2.47% = raw 2.50%, border damage 0 vs raw 107).
- Mask expansion: raw mask/letters 1.48x manga, 1.51x manhwa;
  app build_mask near box/letters 1.79x / 1.84x.

## Bench B headline (manga 292 boxes, ink 1,030,073 px)
| variant | retained% | ret px | damage | border dmg | retbad>5% | time |
|---|---|---|---|---|---|---|
| raw | 0.575 | 5,925 | 8,617 | 33,687 | 12 | 14.9s/pg all |
| app (before fix) | 1.797 | 18,508 | 1,853 | 6,514 | 24 | 2.46s/pg all |
| app (after fix) | 1.324 | 13,636 | 1,653 | 2,330* | 22 | 105s/50pg |
| no_dm10g | 1.861 | 19,173 | 1,712 | 6,603 | 26 | |
| kernel3 | 1.801 | 18,550 | 1,591 | 6,224 | 25 | |
| no_screentone | 1.795 | 18,486 | 1,786 | 6,401 | 24 | |
| no_flat_rim | 1.826 | 18,812 | 1,517 | 5,659 | 24 | +31s/36pg |
| no_clamp | 0.634 | 6,528 | 15,195 | 45,693 | 12 | |
| stored_clean (+reclean) | 1.288 | 13,267 | 12,014 | 27,767 | 18 | |

*border metric uses the (now smaller) protect mask; damage is the
comparable column. Manhwa 57 boxes: raw retained 1.163% dmg 414;
app 2.684% -> 2.499% after fix, dmg 0 both; stored 1.662% dmg 707.
RSS peak 1,256 MB bench process (LaMa session + page buffers).

Bench A (Mieruko, ghost% tone-contaminated, damage valid): manga
275 boxes raw ghost 10.41% dmg 7,032 border 31,017; app 12.38%
dmg 3,447 border 6,675; kernel3 ghost 12.35% dmg 2,806; no_clamp
ghost 10.35% dmg 14,255 border 47,013; stored ghost 10.57%
dmg 22,226 border 39,993. App 1.22s/pg vs raw 5.46s/pg (975x1400).

## Mechanism trace (what expands mask / eats art / leaves ghost)
1. CTD letter_mask: grow_mode knob default 0 = seed (prob>0.3 +
   faint-letter chaining) + 1px dilate. Legacy grow/fringe/plate
   (reach 0.6, fringe, plate fill) is DEAD unless knob=1 — already
   removed in effect, no action. _cap_mask_ratio 2.5x and
   _clamp_to_core bound mask bloat at detect time.
2. closed_flat_island (135/292 manga boxes): flat-region ink mask,
   median fill. Retained 0, damage 0. Keep — best mechanism.
3. build_mask: repair-from-ink (Otsu components near mask, +5x5
   fringe), adaptive dilate (manga kernel 5, textured -> 3x3 shrink
   since escalation off; manhwa kernel 7 + escalation to 9),
   precise-ink 5x5 halo, compact clamp to eroded bubble interior,
   final rim barrier protect_bubble_borders.
4. Rim barrier (THE ghost source): bubble_border_band geodesic
   growth through contrast ink touching the ring; thin-stroke
   exemption swallowed dense interior text (band 24-37k px on a
   newspaper panel); sibling boxes sharing one bubble each exempted
   only their own letters. Census: 30,601 letter px blocked by
   protect mask, 6 boxes >20% letters blocked, worst 87% blocked /
   91% ink retained (eye-confirmed newspaper ghost; no_clamp cleaned
   it but ate panel frame). FIXED cb1caa78b: letters_union exemption
   + drop thin term. Blocked letters 30,601 -> 0.
5. Compact clamp: letters outside coarse bubble interior clipped
   (ddff box still 2,808/4,939 ink retained after fix — interior
   shape sparse/wrong for narration panel). OPEN, see below.
6. Smart routing before LaMa: screentone lattice fill (expands write
   mask to white halo band; only 3 regions, ablation ~neutral:
   retained -22px, damage -67px without it — keep, unproven either
   way at n=3), smart/ring flat fill, gradient surface, flat-bubble
   interior fill + rim-speck skip, broken-rim reconstruction
   (paints stroke back; no_flat_rim: retained +304, damage -336,
   +31s — keep for speed+ghost), Telea specks, panel grid fill,
   border-protected display paint.
7. LaMa path: DM10G model-side dilation radius 10 (brightness guard
   -> 2) — write mask unchanged, model sees halo. Ablation: ghost
   +665px retained without it, damage -141. KEEP.
   Dynamic single crop <=640 side, FFT-snap canvas, reflect pad;
   tiled only >640 textured (1 region bench A, 0 bench B); 2-pass
   refine for large textured holes; restore_inpaint_sharpness
   (inside mask only); blend_painted seam diffusion + rim alpha
   (never alters ~mask when feather=False; manual feather bleeds
   MANUAL_FEATHER_RADIUS outside mask by design).
8. Leftover reclean (page_processing, 2 rounds + page rescue):
   stored_clean vs app: retained -5,241px but damage +10,161px,
   border +21,253px (bench B); bench A damage +18,779. Residual
   boxes inherit bubble_mask and are rim-clipped, yet still the
   most destructive layer per ghost px removed. OPEN.
9. Manual mask path: inpaint_mask component dilation scale-clipped
   MANUAL_MIN/MAX, protect mask passed through. Not benched
   (no manual masks in data).

## Fix shipped (cb1caa78b, feat-project)
- mask_builder: letters_union pre-placed; band exempts all letter
  px; geodesic growth drops thin-stroke term.
- manga profile mask_dilate_kernel_size 5 -> 3 (paired: retained
  +42px, damage -262, border -290 bench B; ghost -145, damage -641
  bench A).
- Regression test sibling-band exemption (test_invariant_m1).
- Suites: compact/bubble/ctd/clustering/mask_geometry 53 passed;
  manga_pipeline 23; cleanup safety/audit, double-bubble, seam,
  inpaint realism/padding/context/human_redrawer, f8 rescue,
  grouping 102 passed; ant_lost/frame_anchor/invariant c1/r3/
  deep_audit 53 passed + 1 FAILED
  test_frame_anchor_sizing::test_frame_derived_size_is_a_ceiling
  (pre-existing: fails on clean tree too, verified via stash).
- Eye-check: d04b p01 narration panels clean, art intact;
  p14 newspaper ghost before -> faded partial after (crop in out/).

## Obstacles / OPEN
- VM restart wiped /tmp: Mieruko appdata + bench A rows/panels lost;
  bench B on manga-main/data substituted. Workspace disk quota was
  ~0 at start (EDQUOT), opened later; all evidence now in
  part3-lama/ (19MB, 52 files in out/).
- OPEN clamp coverage: compact clamp clips letters outside coarse
  interior (worst box still 57% ink retained). Candidate: fall back
  to unclamped mask when letter coverage of clamped mask < ~70%,
  rim barrier still guards outline. Needs paired bench before ship.
- OPEN reclean destructiveness: +10k damage px for -5.2k retained
  px. Candidate: gate page-rescue/reclean by border-damage budget
  or require residual share higher. Not changed (mất thoại risk).
- OPEN black_oval/screentone strata thin in bench B (3/8 boxes);
  bench A numbers quoted instead.
- Screentone priority, flat/rim, DM10G kept on numbers above;
  grow/fringe/plate already dead (grow_mode=0), code still present
  for knob=1 rollback — removal is a separate cleanup decision.
