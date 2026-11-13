"""Checks of the EXP-021 feature builders, calibration split and residual screen."""

import numpy as np

from ams_ecal.benchmarks import fair_baseline_multiscale_utility as fb


def toy_grids(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grids = np.zeros((n, 18, 72))
    for i in range(n):
        centre = rng.integers(20, 52)
        for layer in range(18):
            width = rng.uniform(2, 6)
            cells = np.clip(np.round(rng.normal(centre, width, rng.integers(5, 40))).astype(int), 0, 71)
            np.add.at(grids[i, layer], cells, rng.exponential(1.0, len(cells)))
    return grids


def test_per_layer_width_and_core_are_nonnegative_and_bounded():
    grids = toy_grids(20, 1)
    width, core = fb.per_layer_width_and_core(grids)
    assert width.shape == core.shape == (20, 18)
    assert np.all(width >= 0)
    assert np.all((core >= 0) & (core <= 1.0 + 1e-9))


def test_zero_energy_layer_gives_zero_width_and_core():
    grids = np.zeros((3, 18, 72))
    grids[:, 0] = 1.0  # only layer 0 has energy
    width, core = fb.per_layer_width_and_core(grids)
    np.testing.assert_allclose(width[:, 1:], 0.0)
    np.testing.assert_allclose(core[:, 1:], 0.0)


def test_concentration_is_one_for_a_single_occupied_box_and_decreases_as_it_spreads():
    grids = np.zeros((1, 1, 72))
    grids[0, 0, 10] = 5.0
    conc_k1 = fb.concentration_by_layer(grids, 1)[0, 0]
    np.testing.assert_allclose(conc_k1, 1.0)
    grids2 = np.zeros((1, 1, 72))
    grids2[0, 0, [10, 40]] = 5.0  # two far-apart equal cells: always separate boxes up to k=8
    conc2 = fb.concentration_by_layer(grids2, 4)[0, 0]
    assert conc2 < conc_k1


def test_view_half_columns_respects_the_view_mask():
    grids = toy_grids(5, 2)
    measures_x = np.array([True, False] * 9)  # alternate, like the real geometry's superlayers
    cols = fb.view_half_columns(grids, measures_x)
    assert set(fb.B0_PLUS_NAMES) <= set(cols)
    for name in fb.B2_EXTRA_NAMES:
        assert name in cols and cols[name].shape == (5,)
    # x-only energy changes must not move the y-view's width (independence of the mask)
    grids_more_x = grids.copy()
    grids_more_x[:, 0] *= 5.0  # layer 0 measures x under this mask
    cols2 = fb.view_half_columns(grids_more_x, measures_x)
    np.testing.assert_allclose(cols2["y_front_width"], cols["y_front_width"])
    assert not np.allclose(cols2["x_front_width"], cols["x_front_width"])


def test_calibration_split_is_half_and_disjoint_and_reproducible():
    cal, main = fb.calibration_split(401, seed=5)
    assert cal.sum() + main.sum() == 401
    assert not np.any(cal & main)
    cal2, _ = fb.calibration_split(401, seed=5)
    np.testing.assert_array_equal(cal, cal2)


def test_ks_distance_is_zero_for_identical_samples_and_one_for_separated_ones():
    a = np.linspace(0, 1, 50)
    assert fb._ks_distance(a, a) == 0.0
    b = np.linspace(5, 6, 50)
    assert fb._ks_distance(a, b) == 1.0


def test_holm_is_monotone_and_at_least_as_large_as_raw_p():
    raw = [0.001, 0.2, 0.03, 0.5]
    adjusted = fb._holm(raw)
    assert all(a >= r for a, r in zip(adjusted, raw, strict=True))
    assert all(0.0 <= a <= 1.0 for a in adjusted)


def test_residual_screen_finds_no_signal_when_the_extra_columns_are_pure_noise():
    rng = np.random.default_rng(3)
    n = 400
    b0_plus = rng.normal(size=(n, 5))
    extra = rng.normal(size=(n, 2))  # independent of b0_plus and of the label
    y = rng.integers(0, 2, n)
    out = fb.residual_screen(b0_plus, extra, y, seed=7, permutations=300)
    assert out["reading"] == "none detected at this size"
    assert min(out["p_value_holm"]) > 0.01


def test_residual_screen_detects_a_planted_class_difference():
    rng = np.random.default_rng(4)
    n = 400
    b0_plus = rng.normal(size=(n, 5))
    y = rng.integers(0, 2, n)
    extra = rng.normal(size=(n, 2))
    extra[:, 0] += 2.0 * y  # a strong, label-correlated residual signal
    out = fb.residual_screen(b0_plus, extra, y, seed=7, permutations=300)
    assert out["reading"] == "residual class information present"
    assert out["p_value_holm"][0] <= 0.05
