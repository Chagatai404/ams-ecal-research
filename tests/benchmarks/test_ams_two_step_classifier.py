"""Controlled cases for the two-step classifier: inputs, stresses, thresholds and one synthetic run."""

import numpy as np
import pytest

from ams_ecal.benchmarks import ams_shower_variables as asv
from ams_ecal.benchmarks import ams_two_step_classifier as t
from ams_ecal.multiscale_estimators.em_scaling_surrogate import layer_measures_x


def showers(n: int, width: float, peak: float, seed: int, spread: float = 2.5) -> np.ndarray:
    """Vertical showers: gamma-like depth profile, Laplace lateral shape, 5 % cell noise; about 1e4 MeV visible."""

    rng = np.random.default_rng(seed)
    layer, cell = np.arange(18), np.arange(72) + 0.5
    centre, peaks = rng.uniform(30, 42, (n, 1, 1)), rng.normal(peak, 1.0, (n, 1))
    depth = np.exp(-0.5 * ((layer - peaks) / spread) ** 2)[..., None]
    w = width * rng.lognormal(0, 0.1, (n, 1, 1))
    lateral = np.exp(-np.abs(cell - centre) / w)
    grids = depth * lateral / lateral.sum(2, keepdims=True) * rng.lognormal(0, 0.05, (n, 18, 72))
    return 1e4 * grids / grids.sum((1, 2), keepdims=True)


def as_sample(grids: np.ndarray) -> dict[str, np.ndarray]:
    n = len(grids)
    return {"plain": grids, "saturated": grids, "primary_energy_gev": np.full(n, 700.0), "truth_occurred": np.ones(n, bool), "truth_z_mm": np.full(n, 5.0), "truth_pi0_gamma_energy_mev": np.full(n, 1e5)}


def test_fiducial_follows_the_ams_border_rule() -> None:
    x, zero = np.array([0.0, 320.0, 330.0, 320.0]), np.zeros(4)
    theta, phi = np.array([0.0, 0.0, 0.0, np.arctan(20 / 166.5)]), np.full(4, np.pi)
    assert t.ams_fiducial(x, zero, theta, phi).tolist() == [True, False, False, True]


def test_core_shift_changes_r3_by_the_requested_amount_and_keeps_layer_energy() -> None:
    grids = showers(5, 1.0, 9, 1)
    axis = asv.fit_shower_axis(grids, layer_measures_x())
    before = asv.fraction_within_cells(grids, axis, 3)
    for shift in (-t.PROTON_CORE_SHIFT, t.ELECTRON_CORE_SHIFT):
        moved = t.move_core_energy(grids, shift)
        np.testing.assert_allclose(moved.sum(2), grids.sum(2))
        np.testing.assert_allclose(asv.fraction_within_cells(moved, axis, 3), before + shift, atol=1e-9)
    assert (moved >= 0).all()


def test_core_shift_leaves_empty_and_single_cell_layers_alone() -> None:
    grids = np.zeros((1, 18, 72))
    grids[0, 3, 20] = 5.0
    np.testing.assert_array_equal(t.move_core_energy(grids, -0.027), grids)


def test_pair_distance_by_hand() -> None:
    grids = np.zeros((1, 18, 72))
    grids[0, 0, [10, 14]] = [1.0, 3.0]
    assert t.pair_distance_by_layer(grids)[0, 0] == pytest.approx(2 * 0.25 * 0.75 * 4)
    assert t.pair_distance_by_layer(grids)[0, 1] == 0


def test_threshold_counts_electrons_lost_in_the_first_step() -> None:
    scores = np.r_[np.full(5, -np.inf), np.arange(95.0)]
    cut = t.threshold_at(scores, 0.90)
    assert t.passing(scores, cut).mean() == pytest.approx(0.90)
    assert not t.passing(scores, t.threshold_at(scores, 0.97))[:5].any()


def test_arms_contain_the_reference_and_have_the_expected_size() -> None:
    inputs = t.arm_inputs(showers(4, 1.0, 9, 2))
    sizes = {k: v.shape[1] for k, v in inputs.items()}
    assert sizes == {"A": 37, "B": 37 + 72, "B1": 55, "B5": 55, "B9": 55, "B17": 55, "C": 37 + 16 + 4, "S": 38, "A_r": 55}
    for v in inputs.values():
        np.testing.assert_array_equal(v[:, :37], inputs["A"])


def test_energy_scale_recovers_a_known_response() -> None:
    grids = showers(200, 1.0, 9, 3) * np.random.default_rng(0).uniform(0.5, 8, (200, 1, 1))
    truth = t.reconstructed_energy(grids, np.array([14.0, 1.2]))
    np.testing.assert_allclose(t.fit_energy_scale(grids, truth), [14.0, 1.2], rtol=1e-4)


def test_too_few_surviving_protons_stops_before_training() -> None:
    grids = t.respond(as_sample(np.concatenate([showers(150, 1.0, 9, 4), showers(150, 1.0, 14, 5)])))
    y = np.r_[np.ones(150, int), np.zeros(150, int)]
    result = t.analyse(grids, y, as_sample(showers(20, 1.0, 9, 6)), as_sample(showers(20, 1.0, 14, 7)), bootstraps=1)
    assert "not trained" in result["outcome"] and "arms" not in result


def test_synthetic_run_rejects_wide_protons_with_the_same_depth_profile() -> None:
    grids = t.respond(as_sample(np.concatenate([showers(250, 0.8, 9, 8), showers(250, 1.6, 9, 9)])))
    y = np.r_[np.ones(250, int), np.zeros(250, int)]
    result = t.analyse(grids, y, as_sample(showers(100, 0.8, 9, 10)), as_sample(showers(100, 1.6, 9, 11)), bootstraps=1)
    assert result["training"]["protons_after_step1"] >= t.MINIMUM_SURVIVORS  # same depth profile; only the 0.5 MeV threshold tells step 1 about the width
    assert all(a["at_0.90"]["passing"] <= 4 for a in result["arms"].values())
    assert result["arms"]["A"]["against_A_at_0.90"]["paired_exact_p"] == 1.0
    assert not result["arms"]["A"]["useful_by_rule"]
