"""Review check of the EXP-022 synthetic gate (2026-11-23). Synthetic only, DEVELOPMENT, not a registered test.

Two questions about ``ams_ecal.multiscale_estimators.fractal_gate``:

1. Normalisation. ``landy_szalay`` normalises DD and RR with self-pairs removed but DR with them kept. Under the null this
   predicts xi = 2 * sum(p_i^2) in every distance bin (p_i = voxel energy fractions). Compared on the structureless control.
2. Isolation ladder for the hierarchical (Soneira-Peebles) control, same construction as ``fractal_gate.hierarchical``:
   (a) clusters in an empty box, continuous points, uniform randoms;  (b') clusters on the shower envelope with the gate's
   bare-envelope catalogue;  (b) the same with a catalogue drawn from the control's own one-point density (cluster offsets
   shuffled onto newly drawn centres);  (c) as (b), then both voxelized at 3 mm with lognormal energies.
   Log-log slope of xi over 2-25 mm against the nominal 3 - D.

Limits: one realisation, 20-30 top clusters (the gate uses about 1,000), no error bars, the gate's ``fit_models``/``decide``
are NOT run, and the own-density catalogue redraws the cluster centres (matched in distribution only). It can show that
the control and catalogue are faulty; it cannot measure how much the voxels contribute under the gate's decision rule.

    uv run python results/decision_checks/2026-11-23_exp022_gate_review_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ams_ecal.multiscale_estimators import fractal_gate as g

OUT = Path(__file__).with_suffix(".json")
SEED = 20261123
EDGES = np.geomspace(1.0, 64.0, 13)
MID = np.sqrt(EDGES[1:] * EDGES[:-1])


def _pairs(t1: cKDTree, t2: cKDTree, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    return np.diff(np.asarray(t1.count_neighbors(t2, EDGES, weights=(w1, w2), cumulative=True), float))


def landy_szalay(d: np.ndarray, wd: np.ndarray, r: np.ndarray, wr: np.ndarray) -> np.ndarray:
    """Same normalisation as the gate (DD, RR without self-pairs; DR with all pairs)."""
    td, tr = cKDTree(d), cKDTree(r)
    dd = _pairs(td, td, wd, wd) / (wd.sum() ** 2 - np.sum(wd**2))
    rr = _pairs(tr, tr, wr, wr) / (wr.sum() ** 2 - np.sum(wr**2))
    dr = _pairs(td, tr, wd, wr) / (wd.sum() * wr.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return (dd - 2 * dr + rr) / rr


def hierarchy(rng: np.random.Generator, centres: np.ndarray, dim: float, top: float = 30.0, branching: int = 4, levels: int = 5):
    lam = branching ** (1 / dim)
    pts, idx, radius = centres, np.arange(len(centres)), top
    for _ in range(levels):
        radius /= lam
        off = rng.normal(size=(len(pts), branching, 3))
        off *= (radius * rng.random((len(pts), branching, 1)) ** (1 / 3)) / np.linalg.norm(off, axis=2, keepdims=True)
        pts = (pts[:, None, :] + off).reshape(-1, 3)
        idx = np.repeat(idx, branching)
    return pts, idx


def slope(xi: np.ndarray, lo: float = 2.0, hi: float = 25.0) -> float:
    m = (MID >= lo) & (MID <= hi) & np.isfinite(xi) & (xi > 0)
    return float(-np.polyfit(np.log(MID[m]), np.log(xi[m]), 1)[0]) if m.sum() >= 3 else float("nan")


def main() -> None:
    rng = np.random.default_rng(SEED)
    env = g.Envelope()
    out: dict = {"what": __doc__.split("\n")[0], "r_mid_mm": MID.tolist(), "seed": SEED}

    # 1. normalisation bias on the gate's own estimator and catalogue
    cat = g.random_catalogue(env, 195_885, rng)
    bias = {}
    makers = [
        ("S0_structureless", lambda: g.structureless(env, 195_885, rng)),
        ("H_D2.0", lambda: g.hierarchical(env, 1_064_771, rng, 2.0)),
    ]
    for name, make in makers:
        xi, p2 = [], []
        for _ in range(3):
            pos, e = make()
            p = e / e.sum()
            p2.append(float(np.sum(p**2)))
            xi.append(g.landy_szalay(pos, e, cat))
        bias[name] = {"mean_xi_by_bin": np.mean(xi, axis=0).tolist(), "two_sum_p2": 2 * float(np.mean(p2))}
    out["normalisation_bias"] = bias

    # 2. isolation ladder
    ladder = {}
    for dim in (1.5, 2.0, 2.5):
        lam = 4 ** (1 / dim)
        box = 600.0
        d, _ = hierarchy(rng, rng.random((20, 3)) * box, dim)
        ran = rng.random((2 * len(d), 3)) * box
        xa = landy_szalay(d, np.ones(len(d)), ran, np.ones(len(ran)))
        c = env.sample(30, rng)
        d, idx = hierarchy(rng, c, dim)
        off = d - c[idx]
        own = env.sample(30, rng)[rng.integers(0, 30, len(d))] + off[rng.permutation(len(d))]
        xb = landy_szalay(d, np.ones(len(d)), own, np.ones(len(d)))
        bare = env.sample(len(d), rng)
        xb_bare = landy_szalay(d, np.ones(len(d)), bare, np.ones(len(d)))
        vd, ed = g.voxelize(d, g.deposit_energies(len(d), rng))
        vr, er = g.voxelize(own, np.ones(len(own)))
        xc = landy_szalay(vd, ed, vr, er)
        steps = {
            "a_box_continuous": xa,
            "b_prime_bare_envelope_catalogue": xb_bare,
            "b_own_density_catalogue": xb,
            "c_own_density_voxels_3mm": xc,
        }
        ladder[f"D{dim}"] = {
            "nominal_slope": 3 - dim,
            "level_radii_mm": (30 / lam ** np.arange(1, 6)).tolist(),
            **{
                k: {"xi": np.nan_to_num(v, nan=-999.0).tolist(), "slope_2_25mm": slope(v), "negative_bins": int(np.sum(v < 0))}
                for k, v in steps.items()
            },
        }
    out["ladder"] = ladder
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in ladder.items():
        print(k, "nominal", v["nominal_slope"], {s: round(v[s]["slope_2_25mm"], 2) for s in v if isinstance(v[s], dict)})
    for k, v in bias.items():
        print(k, "xi bins 0/5/9:", [round(v["mean_xi_by_bin"][i], 4) for i in (0, 5, 9)], "2 sum p^2:", round(v["two_sum_p2"], 4))


if __name__ == "__main__":
    main()
