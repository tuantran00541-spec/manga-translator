# harvest-rs

Native (Rust/PyO3) ports of the harvest/render hot loops in
`app/render/harvest_font.py`. The Python implementations remain the source of
truth: `app/render/harvest_native.py` prefers this module when it is
importable and falls back to Python on absence, on any native error, or when
`MANGA_HARVEST_RS=0`.

Ports:

- Stamp kernel (`render_glyph_alpha` default lane + `_stroke_alpha`):
  tolerance parity. cv2 LINE_AA stamps are reproduced from per-radius
  double-blend templates (`src/templates.rs`, generated from OpenCV 4.10.0 by
  `gen_templates2.py` — regenerate and re-run the parity tests on any cv2
  upgrade). Radii above 64 raise in Rust and fall back to Python.
- `_trace_skeleton`: bit-identical. `_merged_strokes` defaults to the
  sorted (deterministic) start order — the 2026-12-21 visual gate judged it
  equal-or-better than set-order pairing on every fidelity glyph it changes
  (g161 repaired from a garbled blob to a clean E; worst case -0.04 source
  IoU on a diagonal fragment, visually near-identical). Set-order
  replication (CPython set iteration, verified against CPython 3.12,
  bit-identical to the Python original) remains available via
  `MANGA_HARVEST_RS_SORTED=0`.
- `_render_ellipse` densify/seed/field: bit-identical (cv2 distance
  transform and resize stay in Python).
- `_split_word_chars_dp` cuts: bit-identical.

## Build

One abi3 wheel per OS/arch serves CPython >= 3.11:

```sh
pip install maturin
maturin build --release          # wheel in target/wheels/
maturin develop --release        # install into the active venv
```

Windows builds run on the `Harvest RS Windows` workflow
(`.github/workflows/harvest-rs-windows.yml`, manual dispatch), which builds
the wheel on windows-latest and runs `tests/test_harvest_rs_parity.py`.

Parity evidence and adoption gates: speed-scan 2026-12-21 rust report
(1404 skeletons, 1149 glyphs, 289 words, 289 fidelity glyphs recorded from
Witch Hat ch.1). Float op-order parity is x86-64 verified; run the parity
suite per platform before shipping a wheel for a new platform.
