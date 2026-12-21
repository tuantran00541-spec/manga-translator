"""Parity + fallback tests for the normal-equations quadratic solver.

``_lstsq_small`` replaces ``np.linalg.lstsq`` at the two 6-column
quadratic-design call sites in ``smart_fill_surface`` and
``smart_fill_gradient_surface``. The contract pinned here:

- Well-conditioned systems: coefficients/predictions match the SVD
  lstsq oracle to float precision; rounded surface values differ by
  at most one intensity level.
- Rank-deficient / near-singular systems: the solver falls back to
  ``np.linalg.lstsq`` so the minimum-norm solution (and therefore the
  previous behavior) is preserved exactly.
- The fast path must actually be taken for ordinary ring geometry
  (a silent always-fallback would erase the speedup).
"""
import numpy as np
import pytest

from app.inpaint.smart_fill import (
    _lstsq_small,
    quadratic_design,
    smart_fill_gradient_surface,
    smart_fill_surface,
)


def _oracle(design, values):
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return coef


def _random_ring_design(rng, n, width=200, height=160):
    xs = rng.integers(0, width, size=n)
    ys = rng.integers(0, height, size=n)
    return quadratic_design(xs, ys, width, height)


@pytest.mark.parametrize("n", [24, 48, 200, 2000])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_well_conditioned_matches_oracle(n, seed):
    rng = np.random.default_rng(seed)
    design = _random_ring_design(rng, n)
    true_coef = rng.normal(0, 30, size=(6, 3)).astype(np.float32)
    values = (design @ true_coef + rng.normal(0, 1.5, size=(n, 3))).astype(np.float32)

    got = _lstsq_small(design, values)
    want = _oracle(design, values)

    assert got.shape == want.shape == (6, 3)
    assert got.dtype == design.dtype
    # Predictions (what the surface is built from) agree to well under
    # half an intensity level, so rint can flip by at most 1 LSB.
    pred_got = design.astype(np.float64) @ got.astype(np.float64)
    pred_want = design.astype(np.float64) @ want.astype(np.float64)
    assert float(np.abs(pred_got - pred_want).max()) < 0.05
    assert int(np.abs(np.rint(pred_got) - np.rint(pred_want)).max()) <= 1


def test_exact_quadratic_recovery():
    rng = np.random.default_rng(3)
    design = _random_ring_design(rng, 300)
    true_coef = np.array(
        [[200.0, 190.0, 180.0], [12.0, -8.0, 4.0], [-20.0, 15.0, 9.0],
         [5.0, -3.0, 2.0], [7.0, 1.0, -4.0], [-6.0, 2.0, 3.0]], dtype=np.float32)
    values = (design @ true_coef).astype(np.float32)
    got = _lstsq_small(design, values)
    assert np.allclose(got, true_coef, atol=1e-3)


def test_fast_path_avoids_lstsq(monkeypatch):
    calls = []
    real = np.linalg.lstsq

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    rng = np.random.default_rng(1)
    design = _random_ring_design(rng, 200)
    values = rng.normal(200, 5, size=(200, 3)).astype(np.float32)
    _lstsq_small(design, values)
    assert calls == []


def test_rank_deficient_line_falls_back_to_min_norm(monkeypatch):
    calls = []
    real = np.linalg.lstsq

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    # All ring points on one horizontal line: y, xy, y^2 columns are
    # constant multiples -> Gram matrix singular.
    xs = np.arange(0, 120, 2)
    ys = np.full_like(xs, 40)
    design = quadratic_design(xs, ys, 200, 160)
    rng = np.random.default_rng(5)
    values = (180 + rng.normal(0, 1, size=(len(xs), 3))).astype(np.float32)

    got = _lstsq_small(design, values)
    want = _oracle(design, values)
    assert calls, "rank-deficient system must fall back to lstsq"
    assert np.array_equal(got, want)


def test_rank_deficient_repeated_point_falls_back():
    xs = np.full(30, 50)
    ys = np.full(30, 50)
    design = quadratic_design(xs, ys, 200, 160)
    values = np.tile(np.array([[200.0, 200.0, 200.0]], dtype=np.float32), (30, 1))
    got = _lstsq_small(design, values)
    want = _oracle(design, values)
    assert np.array_equal(got, want)
    assert np.all(np.isfinite(got))


def test_fewer_rows_than_columns_falls_back():
    design = _random_ring_design(np.random.default_rng(9), 4)
    values = np.full((4, 3), 128.0, dtype=np.float32)
    got = _lstsq_small(design, values)
    want = _oracle(design, values)
    assert np.array_equal(got, want)


def test_near_singular_thin_ring_predictions_match_oracle():
    # Ring squeezed to a 2px-tall strip: quadratic terms in y are
    # nearly degenerate. Either the guard falls back or the solution
    # must still reproduce oracle predictions on the data span.
    rng = np.random.default_rng(11)
    xs = rng.integers(0, 200, size=400)
    ys = rng.integers(79, 81, size=400)
    design = quadratic_design(xs, ys, 200, 160)
    values = (190 + rng.normal(0, 1, size=(400, 3))).astype(np.float32)
    got = _lstsq_small(design, values)
    want = _oracle(design, values)
    pred_got = design.astype(np.float64) @ got.astype(np.float64)
    pred_want = design.astype(np.float64) @ want.astype(np.float64)
    assert float(np.abs(pred_got - pred_want).max()) < 0.05
    assert np.all(np.isfinite(got))


def test_zero_weight_rows_match_oracle():
    # Gradient IRLS passes design*w_sqrt; rows with (near-)zero weight
    # must not perturb the solution away from the oracle's.
    rng = np.random.default_rng(13)
    design = _random_ring_design(rng, 300)
    values = (design @ rng.normal(0, 20, size=(6, 3))).astype(np.float32)
    weights = np.ones(300, dtype=np.float32)
    weights[::3] = 0.0
    w_sqrt = np.sqrt(weights)[:, None]
    got = _lstsq_small(design * w_sqrt, values * w_sqrt)
    want = _oracle(design * w_sqrt, values * w_sqrt)
    pred_got = design.astype(np.float64) @ got.astype(np.float64)
    pred_want = design.astype(np.float64) @ want.astype(np.float64)
    assert float(np.abs(pred_got - pred_want).max()) < 0.05


def test_all_zero_design_falls_back():
    design = np.zeros((40, 6), dtype=np.float32)
    values = np.full((40, 3), 90.0, dtype=np.float32)
    got = _lstsq_small(design, values)
    want = _oracle(design, values)
    assert np.array_equal(got, want)


def _gradient_crop(seed=0):
    """Smooth quadratic BGR background with a dark blob under the mask."""
    rng = np.random.default_rng(seed)
    h, w = 160, 200
    ys, xs = np.mgrid[0:h, 0:w]
    design = quadratic_design(xs.ravel(), ys.ravel(), w, h)
    coef = np.array(
        [[205.0, 195.0, 185.0], [18.0, 12.0, 6.0], [-14.0, -10.0, -4.0],
         [6.0, 4.0, 2.0], [3.0, 2.0, 1.0], [-5.0, -3.0, -1.0]], dtype=np.float32)
    crop = (design @ coef).reshape(h, w, 3)
    crop += rng.normal(0, 0.4, size=crop.shape).astype(np.float32)
    crop = np.clip(np.rint(crop), 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[60:100, 70:130] = 255
    # Ink strictly inside the mask so the ring sees only the smooth
    # gradient (no Canny edges on ring pixels).
    crop[70:90, 85:115] = 30
    return crop, mask


def _surface_with_solver(monkeypatch, solver, crop, mask):
    import app.inpaint.smart_fill as sf

    monkeypatch.setattr(sf, "_lstsq_small", solver)
    fill = np.median(crop[mask == 0], axis=0).astype(np.uint8)
    return sf.smart_fill_surface(crop, mask, fill)


def test_surface_output_within_one_lsb_of_oracle(monkeypatch):
    crop, mask = _gradient_crop()
    got = _surface_with_solver(monkeypatch, _lstsq_small, crop, mask)
    want = _surface_with_solver(
        monkeypatch, lambda d, v: _oracle(d, v), crop, mask)
    assert (got is None) == (want is None)
    assert got is not None
    delta = np.abs(got.astype(np.int16) - want.astype(np.int16))
    assert int(delta.max()) <= 1


def test_gradient_surface_output_within_one_lsb_of_oracle(monkeypatch):
    import app.inpaint.smart_fill as sf

    crop, mask = _gradient_crop()
    monkeypatch.setattr(sf, "_lstsq_small", _lstsq_small)
    got = sf.smart_fill_gradient_surface(crop, mask)
    monkeypatch.setattr(sf, "_lstsq_small", lambda d, v: _oracle(d, v))
    want = sf.smart_fill_gradient_surface(crop, mask)
    assert (got is None) == (want is None)
    assert got is not None
    delta = np.abs(got.astype(np.int16) - want.astype(np.int16))
    assert int(delta.max()) <= 1


def test_surface_rejection_parity_on_noisy_ring(monkeypatch):
    # A ring that cannot fit a smooth surface must be rejected by both
    # solvers (route parity: None vs array must not flip).
    rng = np.random.default_rng(17)
    crop = rng.integers(0, 256, size=(160, 200, 3), dtype=np.uint8)
    mask = np.zeros((160, 200), dtype=np.uint8)
    mask[60:100, 70:130] = 255
    got = _surface_with_solver(monkeypatch, _lstsq_small, crop, mask)
    want = _surface_with_solver(
        monkeypatch, lambda d, v: _oracle(d, v), crop, mask)
    assert (got is None) == (want is None)
