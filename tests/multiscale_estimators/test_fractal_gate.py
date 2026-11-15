import numpy as np

from ams_ecal.multiscale_estimators import fractal_gate as fg

N_QUANTA = 20_000


def _mean_xi(generator, n_events=6, seed=0):
    rng = np.random.default_rng(seed)
    cat = fg.random_catalogue(fg.BASE, 4 * N_QUANTA, rng)
    return np.mean([fg.landy_szalay(*generator(rng), cat) for _ in range(n_events)], axis=0)


def test_voxelize_conserves_energy():
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-50, 50, 5000), rng.uniform(-50, 50, 5000), rng.uniform(1, 150, 5000)])
    e = fg.deposit_energies(5000, rng)
    _, summed = fg.voxelize(pts, e)
    assert np.isclose(summed.sum(), e.sum())  # all points inside the mesh


def test_structureless_against_own_envelope_has_small_xi():
    xi = _mean_xi(lambda rng: fg.structureless(fg.BASE, N_QUANTA, rng))
    assert np.all(np.abs(xi) < 0.05)


def test_hierarchical_excess_exceeds_structureless():
    xi_s = _mean_xi(lambda rng: fg.structureless(fg.BASE, N_QUANTA, rng))
    xi_h = _mean_xi(lambda rng: fg.hierarchical(fg.BASE, N_QUANTA, rng, 1.5))
    assert xi_h[0] > xi_s[0] + 0.2


def _fake_fit(z):
    ok = {"params": [1.0, 1.0, 0.0], "chi2": 1.0}
    return {"excess_z_at_rmin": z, "power": ok, "power_cutoff": ok, "exponential": {"params": [1.0, 1.0, 0.0], "chi2": 100.0}}


def test_decide_no_excess_below_threshold():
    assert fg.decide(_fake_fit(fg.EXCESS_Z - 0.1)) == "no excess"
    assert fg.decide(_fake_fit(fg.EXCESS_Z + 5)) == "FOR (scale-free)"


def test_window_drops_bins_above_rmax():
    rng = np.random.default_rng(3)
    xi_events = 0.5 * fg.R_MID_MM ** -1.0 + 0.01 * rng.standard_normal((8, len(fg.R_MID_MM)))
    full = fg.fit_models(xi_events, np.random.default_rng(0))
    win = fg.fit_models(xi_events, np.random.default_rng(0), r_fit_max_mm=25.0)
    assert full["r_fit_bins"] == len(fg.R_MID_MM)
    assert win["r_fit_bins"] == int(np.sum(fg.R_MID_MM <= 25.0)) < full["r_fit_bins"]
    assert len(win["xi"]) == len(fg.R_MID_MM)  # xi itself and the smallest-bin excess are unchanged
    assert win["excess_z_at_rmin"] == full["excess_z_at_rmin"]
