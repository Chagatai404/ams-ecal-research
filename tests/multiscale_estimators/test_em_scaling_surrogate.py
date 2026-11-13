"""Checks of the EXP-020 measure, the shell-shuffle surrogate, the statistics and the readout projection."""

from pathlib import Path

import numpy as np
import pytest

from ams_ecal.electron_model.em_production import PROJECT_ROOT
from ams_ecal.multiscale_estimators import em_scaling_surrogate as es
from ams_ecal.multiscale_estimators import multiscale_3d as m3
from ams_ecal.multiscale_estimators import multiscale_3d_real_controls as rc


def shower_like(n_voxels: int, seed: int, spread: float = 6.0):
    rng = np.random.default_rng(seed)
    ix = np.clip(rng.normal(108, spread, 4 * n_voxels), 0, 215).astype(np.int64)
    iy = np.clip(rng.normal(108, spread, 4 * n_voxels), 0, 215).astype(np.int64)
    iz = rng.integers(0, 36, 4 * n_voxels)
    flat = np.unique((iz * 216 + iy) * 216 + ix)[:n_voxels]
    x, y, z = m3.unravel(flat)
    return x, y, z, rng.exponential(1.0, len(flat)) + 0.01


def shells(ix, iy, energy, ring_mm=es.RING_MM_PRIMARY, axis=None):
    ax = es.shower_axis(ix, iy, energy) if axis is None else axis
    ring = np.floor(np.hypot(es._CENTRE[ix] - ax[0], es._CENTRE[iy] - ax[1]) / ring_mm).astype(int)
    return ring, ax


# --- surrogate invariants ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("per_layer", [False, True])
def test_shell_shuffle_keeps_occupancy_energies_and_shell_content(per_layer):
    ix, iy, iz, e = shower_like(3000, 1)
    sx, sy, sz, se = es.shell_shuffle(ix, iy, iz, e, np.random.default_rng(2), per_layer_axis=per_layer)
    flat = (sz * 216 + sy) * 216 + sx
    assert len(np.unique(flat)) == len(flat) == len(e)  # no two deposits share a voxel
    np.testing.assert_allclose(np.sort(se), np.sort(e))  # energy multiset
    np.testing.assert_allclose(np.bincount(sz, se, 36), np.bincount(iz, e, 36))  # longitudinal profile
    if not per_layer:
        ring_r, ax = shells(ix, iy, e)
        ring_s, _ = shells(sx, sy, se, axis=ax)  # the rings of the ORIGINAL axis
        key_r, key_s = iz * 1000 + ring_r, sz * 1000 + ring_s
        for k in np.unique(key_r):
            np.testing.assert_allclose(np.sort(se[key_s == k]), np.sort(e[key_r == k]))


def test_smooth_event_and_its_surrogates_are_exchangeable_with_a_fixed_axis():
    """Amendment A3: with a fixed (entry-point) axis, a shell-shuffled event shows no structure relative to its surrogates."""
    offsets = rc.grid_offsets()[:2]
    qi = es.q_index(2.0)
    deltas = []
    for seed in range(12):
        ix, iy, iz, e = shower_like(3000, 100 + seed)
        rng = np.random.default_rng(seed)
        axis = (0.0, 0.0)
        smooth = es.shell_shuffle(ix, iy, iz, e, rng, axis=axis)
        y = es.log_measures(*smooth, offsets)
        ys = np.mean([es.log_measures(*es.shell_shuffle(*smooth, rng, axis=axis), offsets) for _ in range(4)], axis=0)
        deltas.append(y[qi] - ys[qi])
    deltas = np.array(deltas)
    mean, se = deltas.mean(axis=0), deltas.std(axis=0, ddof=1) / np.sqrt(len(deltas))
    assert np.all(np.abs(mean[:4]) < 4 * se[:4] + 1e-3)


def test_known_bias_a_structureless_steep_core_gives_positive_delta_that_grows_with_ring_width():
    """Amendment A5: the shell shuffle flattens the radial gradient inside each ring, so a shower with NO azimuthal or branch
    structure still gives Delta_2 > 0, larger for wider rings. This documents the bias; it is not a desired property."""
    offsets = rc.grid_offsets()[:2]
    qi = es.q_index(2.0)
    rng = np.random.default_rng(21)
    deltas = {1.5: [], 3.0: []}
    for _ in range(6):
        n = 40_000
        r = rng.exponential(4.0, n)  # steep core, mm
        phi = rng.random(n) * 2 * np.pi  # isotropic in azimuth: no structure
        ix = np.clip(np.floor((r * np.cos(phi) + 324.0) / 3.0), 0, 215).astype(np.int64)
        iy = np.clip(np.floor((r * np.sin(phi) + 324.0) / 3.0), 0, 215).astype(np.int64)
        ev = m3._event_from_hits(ix, iy, rng.integers(0, 36, n))
        y = es.log_measures(*ev, offsets)
        for ring, values in deltas.items():
            ys = np.mean([es.log_measures(*es.shell_shuffle(*ev, rng, ring_mm=ring, axis=(0.0, 0.0)), offsets) for _ in range(2)], axis=0)
            values.append(y[qi, 0] - ys[qi, 0])
    d3, d15 = np.mean(deltas[3.0]), np.mean(deltas[1.5])
    assert d3 > 0.01
    assert d3 > d15


def test_event_record_runs_with_the_entry_axis_and_records_the_centroid_offset():
    ix, iy, iz, e = shower_like(800, 9)
    ev = es.EventInput(ix, iy, iz, e, seed=1, axis=(1.5, 1.5))
    rec = es.event_record(ev, rc.grid_offsets()[:1], es.layer_measures_x(), readout=True)
    assert rec["y_real"].shape == rec["y_surr_primary"].shape == (len(es.Q_VALUES), len(es.SCALE_INDICES))
    assert np.isfinite(rec["centroid_offset_mm"]) and rec["centroid_offset_mm"] < 3.0
    assert rec["view_x_real"].shape == (len(es.Q_VALUES), len(es.READOUT_BOX_CELLS))


def test_surrogate_moves_deposits_and_is_reproducible():
    ix, iy, iz, e = shower_like(2000, 3)
    a = es.shell_shuffle(ix, iy, iz, e, np.random.default_rng(5))
    b = es.shell_shuffle(ix, iy, iz, e, np.random.default_rng(5))
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)
    assert np.mean((a[0] != ix) | (a[1] != iy)) > 0.5


def test_planted_azimuthal_clustering_raises_z2_over_its_surrogate():
    ix, iy, iz, e = shower_like(6000, 7, spread=10.0)
    rng = np.random.default_rng(8)
    clustered = es.shell_shuffle(ix, iy, iz, e, rng, azimuth_density=es.azimuthal_cascade(rng, 0.8))
    offsets = rc.grid_offsets()[:2]
    y_c = es.log_measures(*clustered, offsets)
    y_s = np.mean([es.log_measures(*es.shell_shuffle(*clustered, rng), offsets) for _ in range(3)], axis=0)
    qi = es.q_index(2.0)
    # 9-27 mm: below the 30 mm spread of this toy shower. At 54 mm and above one box holds the whole cross-section, so
    # azimuthal structure is invisible there by construction (a limit of what the surrogate test can see).
    assert np.all(y_c[qi, 0:4] > y_s[qi, 0:4])


def test_azimuthal_cascade_is_a_density_and_uniform_at_one_half():
    rng = np.random.default_rng(0)
    phi = np.linspace(-np.pi, np.pi, 100_001)[:-1]
    g = es.azimuthal_cascade(rng, 0.7)(phi)
    assert np.all(g > 0)
    assert np.isclose(g.mean(), 1.0, rtol=1e-3)
    np.testing.assert_allclose(es.azimuthal_cascade(rng, 0.5)(phi), 1.0)


# --- the measure and local slopes --------------------------------------------------------------------------------------------


def test_single_voxel_event_has_zero_log_measures():
    y = es.log_measures(np.array([100]), np.array([100]), np.array([5]), np.array([3.0]), rc.grid_offsets())
    np.testing.assert_allclose(y, 0.0, atol=1e-12)


def test_local_dimensions_invert_an_exact_power_law():
    d_true = {0.0: 2.5, 0.5: 2.3, 1.0: 2.1, 2.0: 1.8, 3.0: 1.6}
    ln_eps = np.log(es.SIDE_MM)
    y = np.empty((len(es.Q_VALUES), len(es.SIDE_MM)))
    for k, q in enumerate(es.Q_VALUES):
        y[k] = -d_true[q] * ln_eps if q == 1.0 else (q - 1.0) * d_true[q] * ln_eps + 0.3
    d = es.local_dimensions(y)
    for k, q in enumerate(es.Q_VALUES):
        np.testing.assert_allclose(d[k], d_true[q])


def test_uniform_cube_recovers_three_well_above_saturation():
    ev = es.known_measures(np.random.default_rng(11), 200_000)["uniform_cube_D3"]
    d = es.local_dimensions(es.log_measures(*ev, rc.grid_offsets()[:2]))
    assert abs(d[es.q_index(2.0), 1] - 3.0) < 0.15  # 12 -> 18 mm


# --- statistics ------------------------------------------------------------------------------------------------------------


def test_structure_detected_needs_two_adjacent_scales_of_one_sign():
    lo = np.array([0.1, -0.1, 0.2, -0.1, 0.0, 0.0])
    assert es.structure_detected(lo, lo + 0.05) == (False, 0)
    lo2 = np.array([-0.1, 0.1, 0.2, -0.1, 0.0, 0.0])
    assert es.structure_detected(lo2, lo2 + 0.05) == (True, 1)
    hi3 = np.array([0.1, -0.1, -0.2, 0.1, -0.1, 0.1])
    assert es.structure_detected(hi3 - 0.05, hi3) == (True, -1)


def test_bootstrap_interval_brackets_the_mean_of_a_null_sample():
    rng = np.random.default_rng(3)
    values = rng.normal(0.0, 1.0, size=(400, 2, 3))
    mean, lo, hi = es.bootstrap_mean(values, rng, draws=500)
    assert np.all(lo < mean) and np.all(mean < hi)
    assert np.all(lo < 0.2) and np.all(hi > -0.2)


def test_plateau_test_accepts_equal_slopes_and_rejects_a_drift():
    rng = np.random.default_rng(4)
    flat = rng.normal(2.0, 0.1, size=(500, 5))
    assert es.plateau_test(flat, rng, range(5))["p_value"] > 0.01
    assert es.plateau_test(flat + np.linspace(0.0, 0.3, 5), rng, range(5))["p_value"] < 1e-6


# --- readout geometry ----------------------------------------------------------------------------------------------------------


def test_projection_conserves_energy_and_uses_the_view_of_each_layer():
    measures_x = es.layer_measures_x()
    assert measures_x.sum() == 8 and (~measures_x).sum() == 10  # 4 superlayers measure x, 5 measure y
    ix, iy, iz, e = np.array([0, 215]), np.array([215, 0]), np.array([0, 35]), np.array([1.0, 2.0])
    grid = es.project_to_readout(ix, iy, iz, e, measures_x)
    assert np.isclose(grid.sum(), 3.0)
    assert grid[0, 0 if measures_x[0] else 71] == 1.0


def test_view_measures_of_one_and_two_equal_cells():
    grid = np.zeros((18, 72))
    rows = np.zeros(18, dtype=bool)
    rows[0] = True
    grid[0, 10] = 5.0
    np.testing.assert_allclose(es.view_log_measures(grid, rows)[es.q_index(2.0)], 0.0, atol=1e-12)
    grid[0, 40] = 5.0
    y2 = es.view_log_measures(grid, rows)
    assert np.isclose(y2[es.q_index(1.0), 0], np.log(2.0))
    assert np.isclose(y2[es.q_index(2.0), 0], np.log(0.5))


SAMPLE = PROJECT_ROOT / "data" / "geant4_electron_sample" / "baseline" / "E10GeV" / "events.npz"


@pytest.mark.skipif(not Path(SAMPLE).is_file(), reason="development electron sample not present")
def test_projection_of_real_fine_voxels_matches_the_stored_all_material_grid():
    with np.load(SAMPLE) as data:
        offsets, index, edep = data["fine_offsets"], data["fine_index"], data["fine_edep_mev"]
        deposit = data["deposit_grid_mev"]
    measures_x = es.layer_measures_x()
    for event in range(3):
        start, stop = offsets[event : event + 2]
        ix, iy, iz = m3.unravel(index[start:stop].astype(np.int64))
        grid = es.project_to_readout(ix, iy, iz, edep[start:stop].astype(float), measures_x)
        np.testing.assert_allclose(grid, deposit[event], rtol=1e-4, atol=1e-3)


def test_sealed_sets_are_refused():
    from ams_ecal.validation import sample_definitions as sd

    with pytest.raises(sd.SampleError):
        es.source_directory("electron_sealed", 100.0)
    with pytest.raises(sd.SampleError):
        es.load_events(es.Source("x", Path("data/geant4_electron_sealed/sealed/E100GeV"), 100.0, 1), with_fibre=False)
