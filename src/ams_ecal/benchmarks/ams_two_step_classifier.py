"""Two-step electron/proton classifier after S. Li et al., Radiat. Detect. Technol. Methods 8 (2024) 1614, and what extra distances add.

EXPLORATORY: all events belong to samples examined before, except the extra training protons and electrons. Written before any second-step
model was evaluated. The evaluation sample is read only with ``--open-evaluation``; without it the code runs on a split of the training
sample. ``--count-survivors`` computes only the step-2 gate, with and without the extra training electrons.

Rules
- Training: pilot electrons and protons plus the extra training protons and electrons. Evaluation: powered sample. AMS fiducial cut
  (Vagelli pp. 88-89).
- Range: 400 < E_rec < 2000 GeV, the range both samples cover. E_rec = V (k0 + k1 ln V) / (1 - alpha f_last), alpha = 13.4 % / 3.9 %
  (Crespo p. 85), k0 and k1 fitted on the pilot electrons (50-2000 GeV).
- Nominal response: fibre saturation 260 MeV, then cells at or below 0.5 MeV set to zero.
- Step 1: r_i only, all protons in the range; cut at 99 % electron efficiency on out-of-fold training scores.
- Step 2: trained on the training events that pass step 1 out of fold. At least 100 such protons, otherwise no arm is trained.
- Arms (same events, same model settings): A = sigma_i, r3_i, sigma_shower. B = A + fractions within 1, 5, 9, 17 cells. B1, B5, B9, B17 = A + one
  of them. C = A + concentration at 9-72 mm and mean pair distance, per view and depth half. S = A + one slope of ln(fraction) against
  ln(cells). A_r = A + r_i, because Li et al. p. 1616 say both "longitudinal and lateral variables" and "sigma_i, r3_i, sigma_shower".
- Score threshold per arm: the value at which 90 % (65 %) of ALL evaluation electrons in the range pass both steps. Headline: protons passing.
- Rule (approved 2026-12-08): an arm is useful if fewer protons pass at 90 % than in A AND no stress moves its electron efficiency by more than
  1 percentage point at the fixed nominal threshold. B against A is the primary comparison. The paired exact test and the bootstrap over
  training events are reported so that a difference of a few protons is not read as a gain.

Stress tests, applied to evaluation events with the models and thresholds unchanged
- proton_core_plus / minus: r3 of protons moved by 0.044 in every layer, in both directions. Size (corrected 2026-12-17, before any stress was
  run): OUR simulation minus ISS flight in layer 14, 800-1131 GeV, for protons that pass step 1: 0.861 +- 0.009 (n = 16) against 0.817 +- 0.002
  (Li et al. Fig. 5a, digitised). Li et al. count layers from 1 (Fig. 1a caption, "the third layer"), so r3_14 is index 13 here. Their plotted
  protons have the shape of step-1 survivors, not of all protons (layer 14: sd 0.034, none below 0.7); this is inferred, not stated. In layer 3
  (Fig. 1a, flight 0.628 +- 0.007) our difference is compatible with zero and AMS's own has the opposite sign of its layer-14 value (-0.04 against
  +0.03), so one shift for every layer is a simplification and both directions are run. Earlier sizes: 0.030 both ways (2026-12-11, built on a
  wrong statement that Li et al. do not give their layer numbering) and -0.027 (AMS's own layer-14 difference).
  Energy moves from the three central cells to the rest of the layer in proportion to what is there.
- electron_core_plus / minus: the same for electrons by 0.007, the LARGEST of our measured per-bin differences to flight (0.0044-0.0072,
  Wang et al. Fig. 5a), in both directions. A maximum residual difference as in Fermi-LAT arXiv:1704.07195 Sec. VI (was 0.006, the mean).
- photoelectrons 10 and 8 per MIP, the two published AMS values (Kounine et al. 2017 p. 111; Cervelli et al., IEEE TNS 57 (2010) 561);
  no saturation; readout-threshold scan 0.1-1.5 MeV around the nominal 0.5 MeV (the AMS threshold is unpublished), reported as the spread
  of results as in AMS PRL 113, 221102 and Vagelli 2014 Sec. 4.4 (pp. 109-110: the spread of repeated analyses is the systematic estimate).
  In the 1-point rule the threshold enters as that spread (RMS of the scan's electron-efficiency shifts); every other stress enters with its
  own shift (researcher's decision 2026-12-11). A rough statistical part of the scan, sqrt(events changing status) / events, is reported.
  (Amended 2026-12-11 by the researcher before any stress was run: was 5 p.e. and thresholds 0 and 1 MeV, which had no source.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import beta, binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from ams_ecal.benchmarks import ams_shower_variables as asv
from ams_ecal.benchmarks import fair_baseline_multiscale_utility as fb
from ams_ecal.benchmarks import incremental_multiscale_classifier as imc
from ams_ecal.detector.readout_response import (
    apply_fibre_saturation,
    photoelectron_smearing,
)
from ams_ecal.multiscale_estimators.em_scaling_surrogate import layer_measures_x
from ams_ecal.multiscale_estimators.realistic_regime_analysis import projected_axis

SEED = 20261209
ALPHA_LEAKAGE = 0.134 / 0.039
ENERGY_RANGE_GEV = (400.0, 2000.0)
SATURATION_MEV, THRESHOLD_MEV = 260.0, 0.5
STEP1_EFFICIENCY, EFFICIENCIES = 0.99, (0.90, 0.65)
MINIMUM_SURVIVORS = 100
MAXIMUM_EFFICIENCY_SHIFT = 0.01
PROTON_CORE_SHIFT, ELECTRON_CORE_SHIFT = 0.044, 0.007
PHOTOELECTRONS_PER_MIP = (10.0, 8.0)
THRESHOLD_SCAN_MEV = (0.1, 0.3, 0.75, 1.0, 1.5)
EXTRA_WIDTHS = (1, 5, 9, 17)
BOOTSTRAPS = 20
THREADS = 2
TRUTH_KEYS = ("primary_energy_gev", "primary_theta_rad", "primary_phi_rad", "entry_x_mm", "entry_y_mm", "truth_occurred", "truth_z_mm", "truth_pi0_gamma_energy_mev")


# --- events --------------------------------------------------------------------------------------------------------------------------


def ams_fiducial(x: np.ndarray, y: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Axis inside the ECAL at top and bottom, and not inside the last cell at both (Vagelli pp. 88-89)."""

    top, bottom = (np.max(np.abs(np.stack(projected_axis(x, y, theta, phi, z))), axis=0) for z in (0.0, 166.5))
    return (top <= 324) & (bottom <= 324) & ~((top > 315) & (bottom > 315))


def load_sample(directories: list[Path]) -> dict[str, np.ndarray]:
    """Fiducial events with the plain and the saturated grid (no threshold)."""

    from ams_ecal.detector.geometry import load_geometry
    from ams_ecal.detector.transport_geometry import FibreLayout
    from ams_ecal.geant4_simulation.geant4_backend import GEOMETRY_CONFIG

    geometry = load_geometry(GEOMETRY_CONFIG)
    fibre_layer, fibre_cell = FibreLayout(geometry).readout_lookup(geometry.number_of_superlayers)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in (*TRUTH_KEYS, "plain", "saturated")}
    files = [f for d in directories for f in sorted(Path(d).rglob("events.npz"))]
    if not files:
        raise FileNotFoundError(f"no events.npz below {directories}")
    for path in files:
        b = np.load(path)
        keep = ams_fiducial(*(b[k] for k in ("entry_x_mm", "entry_y_mm", "primary_theta_rad", "primary_phi_rad")))
        stored = b["readout_grid_mev"].astype(float)
        event = np.repeat(np.arange(len(stored)), np.diff(b["fibre_offsets"]))
        ids, edep = b["fibre_ids"], b["fibre_edep_mev"].astype(float)
        layer, cell = fibre_layer[ids], fibre_cell[ids]
        ok = (layer >= 0) & (cell >= 0) & (layer < asv.LAYERS)
        flat = (event[ok] * asv.LAYERS + layer[ok]) * asv.CELLS + cell[ok]
        resummed, saturated = (np.bincount(flat, w[ok], stored.size).reshape(stored.shape) for w in (edep, apply_fibre_saturation(edep, SATURATION_MEV)))
        if np.abs(resummed - stored).max() > 1e-4 * stored.max():
            raise RuntimeError(f"{path}: fibre sums do not reproduce the stored grid")
        for k in TRUTH_KEYS:
            parts[k].append(b[k][keep])
        parts["plain"].append(stored[keep])
        parts["saturated"].append(saturated[keep])
    return {k: np.concatenate(v) for k, v in parts.items()}


def respond(sample: dict[str, np.ndarray], saturation: bool = True, threshold: float = THRESHOLD_MEV, pe_per_mip: float | None = None, seed: int = 0) -> np.ndarray:
    grids = sample["saturated" if saturation else "plain"]
    if pe_per_mip is not None:
        grids = photoelectron_smearing(grids, pe_per_mip, np.random.default_rng([SEED, seed, int(pe_per_mip)]))
    return np.where(grids > threshold, grids, 0.0)


def move_core_energy(grids: np.ndarray, shift: float) -> np.ndarray:
    """Change r3 by ``shift`` in every layer at constant layer energy (negative = wider shower); layers without any energy outside the
    three central cells are unchanged."""

    axis = asv.fit_shower_axis(grids, layer_measures_x())
    inside = np.abs(np.arange(asv.CELLS) - np.floor(axis)[..., None]) <= 1
    layer = grids.sum(2)
    r3 = np.divide((grids * inside).sum(2), layer, out=np.ones_like(layer), where=layer > 0)
    movable = (r3 > 0) & (r3 < 1)
    target = np.clip(r3 + shift, 0.0, 1.0)
    scale_in = np.where(movable, target / np.where(movable, r3, 1.0), 1.0)
    scale_out = np.where(movable, (1 - target) / np.where(movable, 1 - r3, 1.0), 1.0)
    return grids * np.where(inside, scale_in[..., None], scale_out[..., None])


def visible_and_last(grids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = grids.sum((1, 2))
    return total / 1e3, np.divide(grids[:, -1].sum(1), total, out=np.zeros_like(total), where=total > 0)


def fit_energy_scale(grids: np.ndarray, truth_gev: np.ndarray) -> np.ndarray:
    v, f = visible_and_last(grids)
    return least_squares(lambda q: v * (q[0] + q[1] * np.log(v)) / (1 - ALPHA_LEAKAGE * f) / truth_gev - 1, (15.0, 0.1), loss="soft_l1", f_scale=0.05).x


def reconstructed_energy(grids: np.ndarray, scale: np.ndarray) -> np.ndarray:
    v, f = visible_and_last(grids)
    v = np.maximum(v, 1e-6)
    return v * (scale[0] + scale[1] * np.log(v)) / np.clip(1 - ALPHA_LEAKAGE * f, 0.05, None)


# --- inputs --------------------------------------------------------------------------------------------------------------------------


def pair_distance_by_layer(grids: np.ndarray) -> np.ndarray:
    """sum_ab p_a p_b |a - b| inside each layer, in cells (p = share of the layer energy): twice the sum of F (1 - F) over cell edges."""

    layer = grids.sum(2, keepdims=True)
    cumulative = np.cumsum(np.divide(grids, layer, out=np.zeros_like(grids), where=layer > 0), axis=2)
    return 2 * (cumulative * (1 - cumulative))[..., :-1].sum(2)


def arm_inputs(grids: np.ndarray) -> dict[str, np.ndarray]:
    mx = layer_measures_x()
    axis = asv.fit_shower_axis(grids, mx)
    layer = grids.sum(2)
    fractions = {w: asv.fraction_within_cells(grids, axis, w) for w in (1, 3, 5, 9, 17)}
    a = np.column_stack([asv.layer_widths(grids, axis), fractions[3], asv.shower_spread(grids, axis)])
    columns = fb.view_half_columns(grids, mx)
    pairs, distance = [], pair_distance_by_layer(grids)
    for view in (mx, ~mx):
        for _, half in fb.HALVES:
            chosen = np.zeros(asv.LAYERS, bool)
            chosen[half] = True
            pairs.append(fb._combine(distance, layer, chosen & view))
    total = np.maximum(layer.sum(1), 1e-12)
    event_fraction = np.column_stack([(np.nan_to_num(fractions[w]) * layer).sum(1) / total for w in (1, 3, 5, 9, 17)])
    x = np.log([1, 3, 5, 9, 17])
    slope = np.log(np.maximum(event_fraction, 1e-6)) @ (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return {
        "A": a,
        "B": np.column_stack([a, *(fractions[w] for w in EXTRA_WIDTHS)]),
        **{f"B{w}": np.column_stack([a, fractions[w]]) for w in EXTRA_WIDTHS},
        "C": np.column_stack([a, *(columns[n] for n in fb.B2_EXTRA_NAMES), *pairs]),
        "S": np.column_stack([a, slope]),
        "A_r": np.column_stack([a, asv.layer_fractions(grids)]),
    }


# --- models --------------------------------------------------------------------------------------------------------------------------


def fit(x: np.ndarray, y: np.ndarray) -> HistGradientBoostingClassifier:
    with threadpool_limits(limits=THREADS):
        return HistGradientBoostingClassifier(**imc.HGB_SETTINGS, random_state=SEED).fit(x, y, sample_weight=compute_sample_weight("balanced", y))


def score(model: HistGradientBoostingClassifier, x: np.ndarray) -> np.ndarray:
    with threadpool_limits(limits=THREADS):
        return model.decision_function(x)


def first_step(grids: np.ndarray, y: np.ndarray, fold_seed: int = SEED) -> tuple[HistGradientBoostingClassifier, float, np.ndarray]:
    """(model fitted on all training events, cut, out-of-fold pass flags of the training events). Only ``survivor_count`` changes
    ``fold_seed``, to show how much the count moves with the fold split; the analysis uses SEED."""

    x = asv.layer_fractions(grids)
    oof = np.empty(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(x, y):
        oof[b] = score(fit(x[a], y[a]), x[b])
    cut = float(np.quantile(oof[y == 1], 1 - STEP1_EFFICIENCY))
    return fit(x, y), cut, oof >= cut


def combined_score(step1: tuple, model: HistGradientBoostingClassifier, grids: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Second-step score; minus infinity for events that fail the first step."""

    return np.where(score(step1[0], asv.layer_fractions(grids)) >= step1[1], score(model, x), -np.inf)


def threshold_at(electron_scores: np.ndarray, efficiency: float) -> float:
    """Largest threshold that at least ``efficiency`` of ALL electrons pass; minus infinity means the first step already loses too many."""

    return float(np.sort(electron_scores)[::-1][int(np.ceil(efficiency * len(electron_scores))) - 1])


def passing(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.isfinite(scores) & (scores >= threshold)


def count_summary(passed: np.ndarray) -> dict[str, Any]:
    k, n = int(passed.sum()), len(passed)
    return {"passing": k, "of": n, "interval_95": [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]}


# --- analysis ------------------------------------------------------------------------------------------------------------------------


def analyse(train_grids: np.ndarray, train_y: np.ndarray, electrons: dict[str, np.ndarray], protons: dict[str, np.ndarray], bootstraps: int = BOOTSTRAPS) -> dict[str, Any]:
    """``train_grids`` must be in the nominal response (``respond``): the evaluation events are put through it here. ``electrons`` and
    ``protons`` are evaluation events already restricted to the energy range."""

    step1 = first_step(train_grids, train_y)
    survivors = step1[2]
    result: dict[str, Any] = {
        "training": {"electrons": int((train_y == 1).sum()), "protons": int((train_y == 0).sum()), "electrons_after_step1": int((survivors & (train_y == 1)).sum()), "protons_after_step1": int((survivors & (train_y == 0)).sum())}
    }
    if result["training"]["protons_after_step1"] < MINIMUM_SURVIVORS:
        result["outcome"] = f"fewer than {MINIMUM_SURVIVORS} surviving training protons: step 3 not trained"
        return result
    x_train, y = arm_inputs(train_grids[survivors]), train_y[survivors]
    models = {arm: fit(x, y) for arm, x in x_train.items()}

    nominal = {"e": respond(electrons, seed=1), "p": respond(protons, seed=2)}
    stresses = {
        "proton_core_plus": {"e": nominal["e"], "p": move_core_energy(nominal["p"], PROTON_CORE_SHIFT)},
        "proton_core_minus": {"e": nominal["e"], "p": move_core_energy(nominal["p"], -PROTON_CORE_SHIFT)},
        "electron_core_plus": {"e": move_core_energy(nominal["e"], ELECTRON_CORE_SHIFT), "p": nominal["p"]},
        "electron_core_minus": {"e": move_core_energy(nominal["e"], -ELECTRON_CORE_SHIFT), "p": nominal["p"]},
    }
    options_by_stress = {f"pe{n:g}": {"pe_per_mip": n} for n in PHOTOELECTRONS_PER_MIP} | {"no_saturation": {"saturation": False}}
    options_by_stress |= {f"threshold_{v:g}": {"threshold": v} for v in THRESHOLD_SCAN_MEV}
    for name, options in options_by_stress.items():
        stresses[name] = {"e": respond(electrons, seed=1, **options), "p": respond(protons, seed=2, **options)}

    def scores(grids: dict[str, np.ndarray], fitted: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
        inputs = {c: arm_inputs(g) for c, g in grids.items()}
        return {arm: {c: combined_score(step1, m, grids[c], inputs[c][arm]) for c in grids} for arm, m in fitted.items()}

    base = scores(nominal, models)
    thresholds = {arm: {f: threshold_at(s["e"], f) for f in EFFICIENCIES} for arm, s in base.items()}
    passed = {arm: {f: passing(s["p"], thresholds[arm][f]) for f in EFFICIENCIES} for arm, s in base.items()}
    first = {c: score(step1[0], asv.layer_fractions(g)) >= step1[1] for c, g in nominal.items()}
    result["evaluation"] = {"electrons": len(nominal["e"]), "protons": len(nominal["p"]), "step1_electron_efficiency": float(first["e"].mean()), "protons_after_step1": int(first["p"].sum())}
    stressed = {name: scores(g, models) for name, g in stresses.items()}
    arms: dict[str, Any] = {}
    for arm in models:
        entry: dict[str, Any] = {"inputs": x_train[arm].shape[1], "stress": {}}
        for f in EFFICIENCIES:
            entry[f"at_{f:.2f}"] = count_summary(passed[arm][f])
            for factor in (0.95, 1.05):  # AMS convention: move the working point by 5 %
                g = min(f * factor, 0.99)
                entry[f"at_{f:.2f}"][f"passing_at_{g:.3f}"] = int(passing(base[arm]["p"], threshold_at(base[arm]["e"], g)).sum())
        fewer, more = (int((x & ~z).sum()) for x, z in ((passed["A"][0.90], passed[arm][0.90]), (passed[arm][0.90], passed["A"][0.90])))
        entry["against_A_at_0.90"] = {"rejected_only_by_this_arm": fewer, "rejected_only_by_A": more, "paired_exact_p": float(binomtest(fewer, fewer + more).pvalue) if fewer + more else 1.0}
        for name, s in stressed.items():
            t = thresholds[arm][0.90]
            entry["stress"][name] = {"electron_efficiency_shift": float(passing(s[arm]["e"], t).mean() - passing(base[arm]["e"], t).mean()), "protons_passing": int(passing(s[arm]["p"], t).sum())}
        scan_names = [f"threshold_{v:g}" for v in THRESHOLD_SCAN_MEV]
        scan = [entry["stress"][n]["electron_efficiency_shift"] for n in scan_names]
        entry["threshold_scan_electron_shift_rms"] = float(np.sqrt(np.mean(np.square(scan))))
        changed = [int((passing(stressed[n][arm]["e"], thresholds[arm][0.90]) != passing(base[arm]["e"], thresholds[arm][0.90])).sum()) for n in scan_names]
        entry["threshold_scan_statistical_rms"] = float(np.sqrt(np.mean([c / len(base[arm]["e"]) ** 2 for c in changed])))
        others = [abs(v["electron_efficiency_shift"]) for n, v in entry["stress"].items() if n not in scan_names]
        entry["largest_electron_shift"] = max([*others, entry["threshold_scan_electron_shift_rms"]])
        entry["useful_by_rule"] = bool(entry["at_0.90"]["passing"] < int(passed["A"][0.90].sum()) and entry["largest_electron_shift"] <= MAXIMUM_EFFICIENCY_SHIFT)
        arms[arm] = entry

    rng = np.random.default_rng([SEED, 7])
    inputs = {c: arm_inputs(g) for c, g in nominal.items()}
    replicates: dict[str, list[int]] = {arm: [] for arm in models}
    for _ in range(bootstraps):
        rows = np.concatenate([rng.choice(np.flatnonzero(y == c), (y == c).sum()) for c in (0, 1)])
        for arm, x in x_train.items():
            m = fit(x[rows], y[rows])
            s = {c: combined_score(step1, m, nominal[c], inputs[c][arm]) for c in nominal}
            replicates[arm].append(int(passing(s["p"], threshold_at(s["e"], 0.90)).sum()))
    for arm, values in replicates.items():
        difference = np.array(values) - np.array(replicates["A"])
        arms[arm]["bootstrap_over_training"] = {"passing_at_0.90": values, "difference_to_A_mean_sd": [float(difference.mean()), float(difference.std(ddof=1))] if len(values) > 1 else None}
    result["arms"] = arms

    energy = electrons["primary_energy_gev"]
    share = protons["truth_pi0_gamma_energy_mev"] / 1e3 / protons["primary_energy_gev"]
    interacted = protons["truth_occurred"].astype(bool)
    groups = {"all_interacting": interacted, "after_step1": first["p"] & interacted, "passing_A_at_0.90": passed["A"][0.90] & interacted}
    result["physics"] = {
        "proton_truth_medians": {n: {"count": int(m.sum()), "first_interaction_mm": float(np.median(protons["truth_z_mm"][m])), "pi0_energy_share": float(np.median(share[m]))} for n, m in groups.items() if m.any()},
        "electron_efficiency_of_A_by_true_energy": {f"{lo}-{hi}": float(passing(base["A"]["e"], thresholds["A"][0.90])[(energy >= lo) & (energy < hi)].mean()) for lo, hi in ((400, 600), (600, 800), (800, 1200), (1200, 2000)) if ((energy >= lo) & (energy < hi)).any()},
    }
    return result


def in_range(sample: dict[str, np.ndarray], scale: np.ndarray) -> dict[str, np.ndarray]:
    e = reconstructed_energy(respond(sample), scale)
    keep = (e > ENERGY_RANGE_GEV[0]) & (e < ENERGY_RANGE_GEV[1])
    return {k: v[keep] for k, v in sample.items()}


def training_samples(data: Path, extra_electrons: bool = True) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """(electrons, protons, energy scale), training events in the energy range. The energy scale is fitted on the pilot electrons alone
    (50-2000 GeV), as before; the extra training electrons (400-2000 GeV only, decided 2026-12-09 before the final count) are added to the
    training events, not to the fit, so that adding them changes only the classifier's training set."""

    pilot = data / "geant4_realistic_regime_pilot_electron"
    pilot_electrons = load_sample([pilot])
    scale = fit_energy_scale(respond(pilot_electrons), pilot_electrons["primary_energy_gev"])
    extra = data / "geant4_realistic_regime_training_electron"
    electrons = load_sample([pilot, extra]) if extra_electrons and extra.exists() else pilot_electrons
    protons = load_sample([p for p in (data / "geant4_realistic_regime_pilot_proton", data / "geant4_realistic_regime_training_proton") if p.exists()])
    return in_range(electrons, scale), in_range(protons, scale), scale


def survivor_count(electrons: dict[str, np.ndarray], protons: dict[str, np.ndarray], other_fold_seeds: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)) -> dict[str, Any]:
    """The step-2 gate on the full training sample, exactly as the analysis computes it (fold seed SEED), plus the counts with other fold
    seeds to show the spread. Reads no evaluation event."""

    grids = np.concatenate([respond(electrons), respond(protons)])
    y = np.r_[np.ones(len(electrons["plain"]), int), np.zeros(len(protons["plain"]), int)]
    counts = {seed: int((first_step(grids, y, seed)[2] & (y == 0)).sum()) for seed in (SEED, *other_fold_seeds)}
    others = [counts[s] for s in other_fold_seeds]
    return {"electrons": len(electrons["plain"]), "protons": len(protons["plain"]), "surviving_protons": counts[SEED], "gate_passed": counts[SEED] >= MINIMUM_SURVIVORS,
            "other_fold_seeds": {str(s): counts[s] for s in other_fold_seeds}, "other_fold_seeds_min_median_max": [min(others), float(np.median(others)), max(others)]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--open-evaluation", action="store_true", help="use the powered sample; without it a split of the training sample")
    parser.add_argument("--count-survivors", action="store_true", help="only the step-2 gate on the full training sample, with and without the extra training electrons; reads no evaluation event")
    args = parser.parse_args(argv)
    if args.count_survivors:
        if args.open_evaluation:
            raise SystemExit("--count-survivors reads no evaluation event; do not combine it with --open-evaluation")
        result = {"label": "EXPLORATORY", "minimum_survivors": MINIMUM_SURVIVORS, "fold_seed": SEED, "step1_electron_efficiency": STEP1_EFFICIENCY}
        for name, extra in (("with_extra_training_electrons", True), ("pilot_electrons_only", False)):
            electrons, protons, scale = training_samples(args.data, extra)
            result["energy_scale_k0_k1"] = scale.tolist()
            result[name] = survivor_count(electrons, protons)
            print(name, json.dumps(result[name]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
        return
    electrons, protons, scale = training_samples(args.data)
    if args.open_evaluation:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists: the evaluation sample is evaluated once")
        test_e, test_p = (in_range(load_sample([args.data / f"geant4_realistic_regime_powered_{c}"]), scale) for c in ("electron", "proton"))
    else:
        rng = np.random.default_rng([SEED, 1])
        held_out = [rng.random(len(s["primary_energy_gev"])) < 0.3 for s in (electrons, protons)]
        test_e, test_p = ({k: v[m] for k, v in s.items()} for s, m in zip((electrons, protons), held_out, strict=True))
        electrons, protons = ({k: v[~m] for k, v in s.items()} for s, m in zip((electrons, protons), held_out, strict=True))
    grids = np.concatenate([respond(electrons), respond(protons)])
    y = np.r_[np.ones(len(electrons["plain"]), int), np.zeros(len(protons["plain"]), int)]
    result = {"label": "EXPLORATORY", "evaluation_sample": "powered" if args.open_evaluation else "30 % of the training sample (code check only, not a result)", "energy_scale_k0_k1": scale.tolist(), **analyse(grids, y, test_e, test_p)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=1))


if __name__ == "__main__":
    main()
