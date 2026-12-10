"""Step 1 (approved 2026-12-08, EXPLORATORY, existing events): apply a published AMS ECAL electron selection to our Geant4 events.

Source: D. Crespo Roces, PhD thesis (PDF pages). Cut formulas pp. 72-75; second parameter set p. 90 footnote 9; AMS-simulation set p. 93
footnote 10. References WITHOUT the tracker E/p cut, because we have no tracker: Table 5.5 (p. 72) and Table 7.1 (p. 117).

FIXED BEFORE THE FIRST RUN
- Events: electrons 200 and 400 GeV (300 each), protons 500 GeV (1,000), normal incidence, entry inside one central cell. No fiducial cut
  is needed. Denominator = ALL protons, including those that cross without interacting, as in the thesis (preselected events).
- Primary response: fibre saturation e_s = 260 MeV (EXP-017), then every cell below the hit threshold T set to zero.
- Hit threshold T: NOT taken from any pass rate. Crespo p. 93: requiring more than 39 MeV per hit removes 45 % of the hits. T is the value
  for which our 200 and 400 GeV electrons give N(> 39 MeV) / N(> T) = 0.55. 39 MeV is converted with our electron energy scale.
- Energy: E_rec = k V / (1 - alpha f), V = visible energy, f = V_last_layer / V; RearLeak = alpha f (Crespo p. 84: missing energy linear in
  the last-layer fraction). k and alpha are fitted on electrons of 200, 400 and 800 GeV. Electrons are scored with constants from the other
  half of the events (even/odd); protons with constants from all electrons. The cuts use E_rec, not the beam energy.
- ShowerMax = depth of the centre of the layer with the most energy, in cm (axis of Fig. 5.15a). "log" = natural log (reproduces the
  dashed lines in Figs. 5.15a and 5.16a).
- Energy/Hit = deposited energy on the electron scale (without leakage) / number of hits. Moliere = energy of cells whose centre is
  within 2 cm of the fitted axis, per view, over the total.
- Parameter set p. 90 with Table 7.1 is the primary comparison; set pp. 72-75 goes with Table 5.5.
- STOP RULE (approved plan): if the 200 GeV electron pass rate after all four cuts is more than 10 points from the published value, our
  version of the cuts is wrong and the proton result is not interpreted. Published value used: 86.53 % (180 GeV, Table 7.1, no E/p) instead
  of the plan's 85.5 %, which includes E/p. 400 GeV has no published counterpart and is reported only.
- Sensitivities, reported and never used to choose: T scan, no saturation, partial cells, E_rec in Energy/Hit, the other parameter sets.

Run: python 2026-12-08_crespo_cuts_on_our_events.py C:/Users/ASUS/ams-ecal-qml/data
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ams_ecal.benchmarks import ams_shower_variables as asv  # noqa: E402
from ams_ecal.detector.geometry import load_geometry  # noqa: E402
from ams_ecal.detector.readout_response import apply_fibre_saturation  # noqa: E402
from ams_ecal.detector.transport_geometry import FibreLayout  # noqa: E402
from ams_ecal.geant4_simulation.geant4_backend import GEOMETRY_CONFIG  # noqa: E402
from ams_ecal.multiscale_estimators.em_scaling_surrogate import layer_measures_x  # noqa: E402

CUTS = ("ShowerMax", "RearLeak", "Energy/Hit", "Moliere")
A = (7.803, 3.61, 2.55, 0.71)
SETS = {  # b of ShowerMax, a1 of RearLeak, a0 of Energy/Hit, Moliere threshold
    "p90_footnote9": ((32.66, 2.300, 1.727, 0.242), 0.0209, 0.093147, 0.957),
    "pp72-75_footnotes3-6": ((32.66, 2.143, 1.727, 0.242), 0.0195, 0.093147, 0.955),
    "p93_footnote10_AMS_simulation": ((32.66, 2.143, 1.727, 0.242), 0.030, 0.1541, 0.957),
}
PUBLISHED = {
    "table7.1_electron_180GeV_cumulative": {"Feb": [0.9627, 0.9478, 0.9361, 0.8653], "Aug": [0.9564, 0.9426, 0.9208, 0.8001]},
    "table7.1_proton_400GeV_cumulative": {"Feb": [0.4789, 0.2573, 0.0396, 0.0130], "Aug": [0.4919, 0.2040, 0.0451, 0.0141]},
    "table5.5_electron_250GeV": {"each_first": [0.9357, 0.8647, 0.9878, 0.9312], "cumulative": [0.9357, 0.8598, 0.8492, 0.8030]},
    "fig5.48_electron_250GeV_mean_rms": {
        "data": {"ShowerMax_cm": [8.851, 0.9669], "RearLeak": [0.1349, 0.03365], "EnergyPerHit_39MeV": [1.495, 0.09251], "Moliere_39MeV": [0.9867, 0.003845]},
        "ams_simulation": {"ShowerMax_cm": [8.755, 1.042], "RearLeak": [0.1241, 0.04345], "EnergyPerHit_39MeV": [1.507, 0.09662], "Moliere_39MeV": [0.9865, 0.00342]},
    },
}
HIT_MEV, HIT_RATIO, SATURATION_MEV, STOP_POINTS = 39.0, 0.55, 260.0, 0.10
MX = layer_measures_x()


def load(path: Path) -> dict:
    """Plain and saturated grids of one batch; the re-summed plain grid must agree with the stored one."""

    geometry = load_geometry(GEOMETRY_CONFIG)
    fibre_layer, fibre_cell = FibreLayout(geometry).readout_lookup(geometry.number_of_superlayers)
    b = np.load(path)
    stored = b["readout_grid_mev"].astype(float)
    offsets, ids, edep = b["fibre_offsets"], b["fibre_ids"], b["fibre_edep_mev"].astype(float)
    event = np.repeat(np.arange(len(stored)), np.diff(offsets))
    layer, cell = fibre_layer[ids], fibre_cell[ids]
    ok = (layer >= 0) & (cell >= 0) & (layer < asv.LAYERS)
    flat = (event[ok] * asv.LAYERS + layer[ok]) * asv.CELLS + cell[ok]
    plain, saturated = (np.bincount(flat, w[ok], stored.size).reshape(stored.shape) for w in (edep, apply_fibre_saturation(edep, SATURATION_MEV)))
    worst = np.abs(plain - stored).max() / stored.max()
    if worst > 1e-4:
        raise RuntimeError(f"fibre re-sum differs from the stored grid by {worst:.2e}")
    return {"plain": stored, "sat": saturated, "entry": (b["entry_x_mm"], b["entry_y_mm"]), "interacted": b["truth_occurred"].astype(bool)}


def threshold(grids: np.ndarray, t_mev: float) -> np.ndarray:
    return np.where(grids > t_mev, grids, 0.0)


def calibrate(parts: list[tuple[float, np.ndarray]]) -> tuple[float, float]:
    """(k, alpha) from V / E = (1 - alpha f) / k, least squares; V in GeV."""

    f = np.concatenate([g[:, -1].sum(1) / g.sum((1, 2)) for _, g in parts])
    y = np.concatenate([g.sum((1, 2)) / 1e3 / e for e, g in parts])
    slope, intercept = np.polyfit(f, y, 1)
    return 1 / intercept, -slope / intercept


def hit_threshold(parts: list[np.ndarray], hit_visible_mev: float) -> float:
    cells = np.concatenate([g.ravel() for g in parts])
    target = (cells > hit_visible_mev).sum() / HIT_RATIO
    return float(brentq(lambda t: (cells > t).sum() - target, 1e-4, hit_visible_mev, xtol=1e-4))


def variables(g: np.ndarray, k: np.ndarray, alpha: np.ndarray, partial: bool = False, hit_numerator: str = "deposited") -> dict:
    total = g.sum((1, 2))
    safe = np.where(total > 0, total, 1.0)
    leak = alpha * g[:, -1].sum(1) / safe
    deposited = k * total / 1e3
    energy = deposited / np.clip(1 - leak, 0.05, None)
    hits = np.maximum((g > 0).sum((1, 2)), 1)
    axis = asv.fit_shower_axis(g, MX)
    return {
        "E": energy,
        "ShowerMax": asv.maximum_depth_cm(g),
        "RearLeak": leak,
        "Energy/Hit": (deposited if hit_numerator == "deposited" else energy) / hits,
        "Moliere": asv.fraction_within_distance(g, axis, 20.0, partial),
        "hits": hits,
    }


def passes(v: dict, parameters: tuple) -> np.ndarray:
    (b0, b1, b2, b3), leak1, hit0, moliere = parameters
    e = np.maximum(v["E"], 1e-3)
    low = np.log(e * 1e3 / A[0]) - A[1] - A[2] * e ** -A[3]
    high = np.log(e * 1e3 / b0) + b1 + np.exp(b2 - b3 * e)
    return np.column_stack(
        [
            (v["ShowerMax"] > low) & (v["ShowerMax"] < high),
            v["RearLeak"] < 0.1 + leak1 * np.log(e),
            v["Energy/Hit"] > hit0 + 2.538e-3 * e,
            v["Moliere"] > moliere,
        ]
    )


def summary(p: np.ndarray) -> dict:
    n, cumulative = len(p), np.logical_and.accumulate(p, axis=1)
    k = int(cumulative[:, -1].sum())
    interval = [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]
    return {"n": n, "each_first": p.mean(0).tolist(), "cumulative": cumulative.mean(0).tolist(), "passing": k, "final_95_interval": interval}


def run(e_raw: dict, p_raw: np.ndarray, t: float, parameters: tuple, **options) -> dict:
    electrons = {e: threshold(g, t) for e, g in e_raw.items()}
    halves = [calibrate([(e, g[1 - h :: 2]) for e, g in electrons.items()]) for h in (0, 1)]  # constants for events of parity h
    out, means = {"T_mev": t}, {}
    for e in (200, 400):
        parity = np.arange(len(electrons[e])) % 2
        k, alpha = (np.array([halves[0][j], halves[1][j]])[parity] for j in (0, 1))
        v = variables(electrons[e], k, alpha, **options)
        out[f"electron_{e}"] = summary(passes(v, parameters))
        means[e] = {name: [float(v[name].mean()), float(v[name].std())] for name in ("E", "ShowerMax", "RearLeak", "Energy/Hit", "Moliere", "hits")}
    k, alpha = calibrate(list(electrons.items()))
    v = variables(threshold(p_raw, t), k, alpha, **options)
    out["proton_500"] = summary(passes(v, parameters))
    out["proton_500_passing_index"] = np.flatnonzero(passes(v, parameters).all(1)).tolist()
    out["calibration_k_alpha"], out["electron_mean_rms"] = [k, alpha], means
    return out


def main() -> None:
    data = Path(sys.argv[1])
    e_parts = {e: load(data / f"geant4_highenergy_pilot_electron/pilot/E{e}GeV/events.npz") for e in (200, 400, 800)}
    protons = load(data / "geant4_highenergy_pilot_proton/pilot/E500GeV/events.npz")
    result: dict = {"label": "EXPLORATORY; existing events", "cuts": CUTS, "published": PUBLISHED}
    thresholds = {}
    for response in ("sat", "plain"):
        k0, _ = calibrate([(e, p[response]) for e, p in e_parts.items()])
        thresholds[response] = (HIT_MEV / k0, hit_threshold([e_parts[e][response] for e in (200, 400)], HIT_MEV / k0))
    result["hit_threshold_visible_mev"] = {r: {"39MeV": a, "T": b} for r, (a, b) in thresholds.items()}
    grids = {r: ({e: p[r] for e, p in e_parts.items()}, protons[r]) for r in ("sat", "plain")}
    t = thresholds["sat"][1]
    primary = run(*grids["sat"], t, SETS["p90_footnote9"])
    result["primary"] = primary
    result["at_39MeV_for_fig5.48"] = run(*grids["sat"], thresholds["sat"][0], SETS["p90_footnote9"])["electron_mean_rms"]

    final = primary["electron_200"]["cumulative"][-1]
    result["stop_rule"] = {"ours": final, "published": 0.8653, "difference": final - 0.8653, "passed": bool(abs(final - 0.8653) <= STOP_POINTS)}
    result["sensitivity"] = {
        "no_saturation": run(*grids["plain"], thresholds["plain"][1], SETS["p90_footnote9"]),
        "partial_cells": run(*grids["sat"], t, SETS["p90_footnote9"], partial=True),
        "hit_energy_with_leakage": run(*grids["sat"], t, SETS["p90_footnote9"], hit_numerator="reconstructed"),
        **{f"set_{name}": run(*grids["sat"], t, s) for name, s in SETS.items() if name != "p90_footnote9"},
        **{f"T_{value}": run(*grids["sat"], value, SETS["p90_footnote9"]) for value in (0.1, 0.3, 0.5, 0.75, 1.0, 1.5)},
    }
    # axis check: fitted minus true position, in cells, normal incidence
    x, y = e_parts[200]["entry"]
    true = np.where(MX, x[:, None], y[:, None]) / asv.CELL_PITCH_MM + asv.CELLS / 2
    error = asv.fit_shower_axis(threshold(grids["sat"][0][200], t), MX) - true
    result["axis_error_mm_electron_200"] = {"mean": float(error.mean() * 9), "rms": float(error.std() * 9)}
    passing = np.array(primary["proton_500_passing_index"], int)
    result["protons_interacting_fraction"] = float(protons["interacted"].mean())
    result["passing_protons_that_interacted"] = int(protons["interacted"][passing].sum())
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=1))

    def line(name: str, r: dict) -> None:
        print(f"{name:34} " + "  ".join(f"{p}:" + "/".join(f"{100 * c:.1f}" for c in r[p]["cumulative"]) for p in ("electron_200", "electron_400", "proton_500")), r["proton_500"]["passing"])

    print("cumulative pass rates in %:", " > ".join(CUTS))
    print("published e 180 GeV 96.3/94.8/93.6/86.5 (Feb) 95.6/94.3/92.1/80.0 (Aug); p 400 GeV 47.9/25.7/4.0/1.3 (Feb) 49.2/20.4/4.5/1.4 (Aug)")
    print("thresholds", result["hit_threshold_visible_mev"], "k, alpha", primary["calibration_k_alpha"])
    line("PRIMARY", primary)
    for name, r in result["sensitivity"].items():
        line(name, r)
    for key in ("stop_rule", "axis_error_mm_electron_200", "at_39MeV_for_fig5.48", "protons_interacting_fraction", "passing_protons_that_interacted"):
        print(key, result[key])
    print("primary electron means", primary["electron_mean_rms"], "\nproton interval", primary["proton_500"]["final_95_interval"], "each first", primary["proton_500"]["each_first"])


if __name__ == "__main__":
    main()
