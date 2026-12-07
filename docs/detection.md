# Text detection

`app/detector/kiuyha_detector.py` finds where text is; `app/detector/ctd_mask.py` decides which pixels to erase.

1. [Kiuyha/Manga-Bubble-YOLO](https://huggingface.co/Kiuyha/Manga-Bubble-YOLO)
   (YOLO26n, 2.4 M parameters, trained at 1280 on manga incl. English and
   Vietnamese fan translations) finds text boxes in packed passes: evenly spaced
   near-native tiles (skipping blank tiles and redundant single-window
   `page_boxes` passes when aux tiles cover the slice), page-scale columns for
   big stylised captions, plus targeted recall probes for dark-background
   inverted text, UI braille / opponent-color hologram cards, and ±45°/90°
   rotated lettering. Boxes are padded and merged across passes.
2. Each padded box goes through the mask head of
   [comic-text-detector](https://github.com/dmMaze/comic-text-detector) with
   adaptive scale gating (skipping redundant 0.5× on tiny `< 96 px` strips and
   1.0× on huge `>= 480 px` crops), `INTER_CUBIC` upscaling, `BORDER_REPLICATE`
   padding, and coarse-probability merging (`min_coarse=0.32`) to preserve faded
   SFX strokes. The letters it reads are grown by a thin outline (12 % of the
   letter height, so a white stroke round the letters goes too) and then, pixel
   by pixel, into smooth pixels unlike the colours round the box: glow and
   shadow.
   The letter height is the median line height of the model's surest pixels,
   so glowing captions whose letters weld into one blob still get a reach as
   tall as their letters. A blur fading from the letters into a flat
   background is followed until it stops fading, and a mark the model reads
   faintly (horizontal or vertical) joins the letters.
   Letters on a small dark plate closed inside the box, such as a scanlator
   badge, are erased with the plate; paper-light plates (bubbles, caption
   boxes) are never taken.
   Growth that runs off the box or keeps going is art touching the letters
   and is dropped. Connected double/triple bubbles and stepped rectangular boxes
   are recursively split via `find_waist` (verified across 19 bubble shapes),
   and collinear slanted text blocks are joined by a 16-spike PCA-oriented star
   with wall-stop to attach a tilted OBB (`angle_deg`) for rotated rendering.
3. After inpainting, the same model looks inside every erased block; a block
   where it still reads letters gets one more pass with a fresh mask. For
   verified speech/shout bubbles, pass-2 recovery also checks inside the eroded
   bubble interior via `bubble_mask_crop` to catch missed upper/edge lines.
   Kiuyha does not run again.

LaMa fills each crop in one dynamic pass up to a **640 px** long side (`fill.lama_side = 640`)
with 5-smooth FFT dimension bucketing, texture-aware dilation (`1–2 px` on textured
artwork, `1–4 px` on smooth fills), and a narrowed `24 px` tile seam band. A hole
ringed by one colour, of any shade (white or non-white), is filled flat instead of
by LaMa. On Windows with `onnxruntime-directml`, Kiuyha, CTD, and LaMa automatically
run on DirectML GPU/iGPU with identical FP32 output.

One image always gives one mask: the background colours are clustered with
k-means++, whose random draws are seeded, so a page cleaned twice gives the same
pixels (checked on two runner CPUs).

## The CTD model

`scripts/export_ctd_onnx.py` turns the released `comictextdetector.pt.onnx`
into `models/ctd_seg.onnx`:

- 43 % of its weights are denormal floats, which made every CPU convolution
  crawl (35 s per 1024² tile); they are zeroed (1.2 s, masks unchanged).
- Its stride-2 transposed convolutions are rewritten exactly as a 3×3
  convolution into four phases and a pixel shuffle.
- Only the mask output is kept, and the input size is free (multiples of 64).

The largest difference from the original is 1e-6; the masks agree on every
pixel.

## Evidence

Whole real chapters through the app on a 4-core GitHub runner, two page
workers, results on the `audit-evidence` branch:

| Chapter | Slices | Text blocks | Time | Text left |
| --- | --- | --- | --- | --- |
| The World After the End 254 (webtoon) | 68 | 167 | 418 s | none |
| Youngest Scion of the Mages 137 (webtoon) | 52 | 145 | 332 s | none |

The first chapter took 418 s and 446 s on two different runner CPUs, and the
sampled slices matched pixel for pixel. A.I mode on Shadow Slave ch.1 (135
slices) leaves no text blocking the export.

When the masks replaced the hand-tuned rules, both cleaners ran on the same
runner (flow bench):

| Chapter | Pages | Old rules | CTD masks | Story text left |
| --- | --- | --- | --- | --- |
| The Hero Cannot Rest 1 (webtoon) | 36 | 763 s | 562 s | none; the old rules missed a glowing title |
| Oneshot on MangaDex (manga, coloured characters) | 39 | 301 s | 382 s | none in either |

On labelled synthetic tiles, the CTD mask inside Kiuyha boxes erases 73.7 %
of what has to go at 73.1 % precision, against 65.4 % at 43.1 % for the old
rules, which painted over 2.3× the text. What is left is watermarks and site
banners. Stylised sound effects are mostly kept as art. On large manga pages with heavy black
art the new path can still take a stroke of art that Kiuyha boxed as text;
the restore brush puts it back.

Tried and dropped: training a small UNet from scratch on synthetic lettering
(too slow on CPU to beat a pretrained model), letting the mask spread through
white top-hat strokes (it followed art as readily as glow), a CRF refinement
(no gain), rescaling each block to a 64 px letter height (worse than the two
fixed scales), and the previous YOLOv8m text segmenter.
