# ctd-rs

Production Rust kernels for the CTD mask path (Shape A adoption; study:
`rust-lama-io-20261221/REPORT.md` §5). Python keeps the ORT sessions
(`make_session`); this crate owns the CPU kernels around them behind one
PyO3 crossing each. Numpy buffers are read zero-copy through the buffer
protocol; outputs go into caller-owned buffers wherever the API allows.

## API

| Function | Semantics | Parity |
|---|---|---|
| `ctd_post(img, page_w, page_h, bx1, by1, bx2, by2, prob, threshold, ring, reach_k, outline, edge, chain, fringe_k, fringe_near, fringe_fade, fringe_tol, fringe_flat_share, fringe_ink_share) -> (grown_bytes, seed_bytes, size)` | Fused `letter_mask` post chain: faint letters → ring bg → text size → grow → edge fragments → plate | tolerance-class: seed IoU 1.0, grown IoU 0.958–0.990 on the 14 recorded cases |
| `CtdPostSession().post(...)` (same args) | Same, with scratch buffers (`lab`, `dmap`, `lchan`) reused across calls | same |
| `distance_min_into(a, centers, out) -> 0` | `_distance`: sqrt of min squared LAB distance to k-means centres | **bit-identical** to numpy |
| `blob_pack_into(img, out, h, w) -> 0` | BGR HWC u8 → RGB NCHW f32 /255 into caller's f32 buffer | **bit-exact** vs `(transpose/255).astype(f32)` |
| `merge_coarse_prob_into(sharp, coarse, out, threshold, min_coarse) -> 0` | `_merge_coarse_prob`: `where(fill, coarse, sharp)`, `fill=(sharp<t)&((coarse>=mc)|((coarse>=t)&(sharp>=0.08)))` | **bit-identical** to numpy |
| `png_encode(img, h, w, channels=3) -> bytes` | BGR u8 (3ch) or gray u8 (1ch) → PNG, png-crate Fast compression + adaptive min-sum filter | decode pixel-exact; byte delta vs cv2 PNG-1 is image-dependent (measured +17.9% on a colour 690×1280 page at 7.8× encode speed, −8.5% on its gray version at 10.3×; the study's +1.6% was over a 146-page set) |
| `rs_threads() -> int` | Shared rayon pool size (diagnostics) | — |

Knob arguments to `ctd_post` mirror `app/detector/ctd_mask.py` module
constants (`THRESHOLD`, `RING`, `REACH`, `OUTLINE`, `EDGE`, `CHAIN`,
`FRINGE`, `FRINGE_NEAR`, `FRINGE_FADE`, `FRINGE_TOLERANCE`,
`FRINGE_FLAT_SHARE`, `FRINGE_INK_SHARE`) so Python stays the single
source of tuning truth. `img` is the full page (BGR u8, contiguous);
`prob` is the crop probability map (f32, `(by2-by1)×(bx2-bx1)`).

## Why ctd_post is not bit-identical

LAB is computed in float sRGB/D65 (cv2 `COLOR_BGR2LAB` is fixed-point,
≤~1 unit off); `distanceTransform` is an exact Felzenszwalb EDT (cv2
`DIST_L2` mask-3 approximates); ellipse dilates become EDT disks (≤1px
ring difference); k-means uses an own xorshift k-means++ stream
(cv2.kmeans RNG differs, so centres differ slightly). The fused chain
therefore needs the chapter e2e defect gate before adoption, unlike the
bit-exact kernels above. Scratch is pooled (~24 B/px vs ~66 B/px Python
transient), so peak RSS is a design constant.

## Threading

One global rayon pool, built once on first use:

- size = `MANGA_RS_THREADS` if set and parseable (≥1),
- else `min(4, available_parallelism)`.

ORT intra-op threads are a separate pool owned by `make_session`; the
cap of 4 keeps the two from oversubscribing the machine (the parallel
fraction of the post chain saturates around 2–4 threads anyway — EDT,
BFS/CC and k-means are sequential). Every parallel kernel runs inside
`pool().install(...)`. The GIL is held during calls (inputs are borrowed
buffer views); parallelism is internal to Rust.

## Build

```sh
# into the app venv (maturin, abi3-py311 wheel pattern like harvest-rs)
cd rust/ctd-rs
maturin develop --release        # with the target venv active
```

Parity/bench script: `shape-a-20261221/parity/parity_ctd_rs.py` (study
workspace) — compares every kernel against production Python, prints a
table and writes JSON next to itself.
